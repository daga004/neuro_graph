"""vlm_step044 -- does on-device preprocessing cost accuracy? PAIRED, on the full val split.

Section 62: the deployed frame is 77.7 ms, of which the HF processor is 67.8 ms (87%) and the
network 8.0 ms. Moving preprocessing onto the card gives 7.16 ms (10.9x) but is not pixel-equivalent
(max|diff| 0.537 -- the processor's multi-stage LANCZOS has no torch kernel), so step043 withheld its
accuracy: 0.666 vs 0.684 at n=500 UNPAIRED, SE ~2.9 pp, unresolvable. This arm resolves it.

ACCURACY (paired): every val image goes through EVERY path in one process, same compiled student.
  proc = reference AutoProcessor pixels; gpu_bilin = step043's gpu arm verbatim (uint8 upload,
  bilinear+antialias, rescale, normalize); gpu_bicub = same with bicubic+antialias, the closest torch
  kernel in the 10-13 probe (max|diff| 0.17-0.25 vs bilinear 0.36-0.50). Per gpu path vs proc:
  b = proc right & gpu wrong, c = reverse; delta = (c-b)/n, SE = sqrt(b+c-(c-b)^2/n)/n, exact McNemar.

LATENCY (section 49: R >= 5, median with MIN-MAX): R passes per arm over the first --n_lat images.
proc runs from DISK (step043's disk arm); gpu paths from pre-decoded uint8 in RAM (a camera hands
over raw frames). Two frame clocks: to-prefill (comparable to section 62's FRAME) and full decision
(adds the 10-way label scoring section 62 left out). Maxima over EVERY frame of EVERY pass (sec. 61).

PRE-REGISTERED, per gpu path, written before any draw (margin +-1.0 pp, 95% CI):
  CI inside [-1.0, +1.0]  -> ACCURACY-EQUIVALENT at +-1 pp. Its frame time is quotable as the
                             deployment latency, named "on-device preprocessing".
  CI upper bound < 0      -> COSTS ACCURACY. Report delta with CI; latency stays a FLOOR.
  otherwise               -> INCONCLUSIVE at this n. Report delta with CI; nothing promoted.
  Prediction stability: any pred flip across the R latency repeats is reported (step043 vs step042
  disagreed on 2/500 under the same build -- section 62, unexplained).
The efficiency claim (21.28M params, 42.6 MB bf16, 8.00x fewer bytes) is counted and not at stake.

Reproduce (5060ti, card ALONE):
  cd ~/sgnnet_bench && SGN_SLOT=5060ti_cuda PYTHONPATH=vlm_libs venv/bin/python3 \
    scripts/frontier/vlm_step044_paired_preproc.py
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from scripts.frontier.vlm_eval import LABELS, WNID2LABEL, VLMEval, mcnemar_exact, sample_images
from scripts.frontier.vlm_width import build_width_student, n_params

parser = argparse.ArgumentParser()
P = parser.add_argument
P("--model", default="HuggingFaceTB/SmolVLM-256M-Instruct"); P("--student_depth", type=int, default=6)
P("--ratio", type=float, default=0.25); P("--dtype", default="bf16"); P("--seed", type=int, default=42)
P("--ckpt", default="vlm_step023_mlp_r0.25_r0.25_e50_t9352_n500_d6.pt"); P("--tag_suffix", default="")
P("--n_acc", type=int, default=3925, help="full val; sample_images balances, so slightly fewer return")
P("--n_lat", type=int, default=500); P("--repeats", type=int, default=5); P("--warmup", type=int, default=20)
P("--margin_pp", type=float, default=1.0); P("--smoke_test", action="store_true")
args = parser.parse_args()
if args.smoke_test:
    args.n_acc, args.n_lat, args.repeats, args.warmup = 30, 10, 2, 3

GPU_MODES = {"gpu_bilin": "bilinear", "gpu_bicub": "bicubic"}
ARMS = ["proc", *GPU_MODES]
SLOT = os.environ.get("SGN_SLOT", "local")
OUT = ROOT / "results" / "frontier" / (f"vlm_step044_paired_preproc_{args.dtype}_n{args.n_acc}"
                                       f"_r{args.repeats}{args.tag_suffix}__{SLOT}.json")
DATA, CKPT = ROOT / "data" / "imagenette2-320", ROOT / "results" / "frontier" / args.ckpt
DTYPE = {"fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
sync = torch.cuda.synchronize if DEVICE.type == "cuda" else (lambda: None)


def stat(xs):  # median with MIN-MAX, section 49
    s, n = sorted(xs), len(xs)
    return {"median": s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2, "min": s[0], "max": s[-1]}


def build():
    """Deployed build-once protocol, mirroring vlm_step040.build: compile BEFORE set_layers."""
    m = AutoModelForImageTextToText.from_pretrained(args.model, dtype=DTYPE)
    ev = VLMEval(m.eval().to(DEVICE), AutoProcessor.from_pretrained(args.model), DEVICE)
    ev.m.model.vision_model = torch.compile(ev.m.model.vision_model, dynamic=False)
    ev.m.model.text_model = torch.compile(ev.m.model.text_model, dynamic=False)
    st = build_width_student(ev, args.student_depth,
                             int(round(ev.full[0].mlp.fc1.out_features * args.ratio)), "cpu")
    st.load_state_dict(torch.load(CKPT, map_location="cpu"))
    ev.set_layers(st.to(DEVICE).to(DTYPE))
    return ev, st


def load_u8(path):
    img = Image.open(path).convert("RGB"); return img, torch.from_numpy(np.asarray(img).copy())


class Paths:
    """Fixed text batch built once (fixed prompt, nosplit -> 64 image tokens, bit-identical ids)."""

    def __init__(self, ev, probe):
        ip = ev.p.image_processor
        f = ev.p(text=ev.prompt, images=[probe], return_tensors="pt", do_image_splitting=False)
        self.fixed = {k: v.to(DEVICE) for k, v in f.items()}
        self.hw, self.scale = tuple(f["pixel_values"].shape[-2:]), float(ip.rescale_factor)
        mk = lambda v: torch.tensor(v, device=DEVICE).view(1, -1, 1, 1)
        self.mean, self.std, self.ev = mk(ip.image_mean), mk(ip.image_std), ev

    def batch(self, arm, img, u8):
        if arm == "proc":
            b = self.ev.p(text=self.ev.prompt, images=[img], return_tensors="pt", do_image_splitting=False)
            return {k: v.to(DEVICE) for k, v in b.items()}
        x = u8.to(DEVICE, non_blocking=True).permute(2, 0, 1)[None].float()
        x = F.interpolate(x, size=self.hw, mode=GPU_MODES[arm], align_corners=False, antialias=True)
        b = dict(self.fixed)
        b["pixel_values"] = (((x * self.scale) - self.mean) / self.std)[None]
        return b


def predict(ev, b):
    """-> (pred, choose_ms). choose = 10-way label scoring AFTER prefill; step043's FRAME excluded it."""
    feats, _ = ev.encode(b)
    emb, _ = ev.merge(b, feats)
    t0 = time.perf_counter()
    _, pred, pre_ms = ev.forward(emb)
    return pred, (time.perf_counter() - t0) * 1000 - pre_ms


def paired(right, n):
    out = {}
    for arm in GPU_MODES:
        b = sum(r and not g for r, g in zip(right["proc"], right[arm]))
        c = sum(g and not r for r, g in zip(right["proc"], right[arm]))
        d, se = (c - b) / n, math.sqrt(max(b + c - (c - b) ** 2 / n, 0)) / n
        lo, hi, m = 100 * (d - 1.96 * se), 100 * (d + 1.96 * se), args.margin_pp
        verdict = ("ACCURACY-EQUIVALENT" if -m <= lo and hi <= m else
                   "COSTS ACCURACY" if hi < 0 else "INCONCLUSIVE")
        out[arm] = {"b_proc_only": b, "c_gpu_only": c, "delta_pp": 100 * d, "ci95_pp": [lo, hi],
                    "mcnemar_p": mcnemar_exact(b, c), "verdict": verdict}
    return out


def latency(ev, paths, arm, val):
    """One pass. Frame = decode (proc arm only) -> pixels -> model -> pred, sync-bracketed."""
    pre = None if arm == "proc" else [load_u8(p) for p, _ in val]
    frames, preds, choose = [], [], []
    for i, (path, _) in enumerate(val):
        sync(); t0 = time.perf_counter()
        img, u8 = load_u8(path) if pre is None else pre[i]
        pred, ch = predict(ev, paths.batch(arm, img, u8))
        sync(); frames.append((time.perf_counter() - t0) * 1000)
        preds.append(pred); choose.append(ch)
    return frames, preds, [f - c for f, c in zip(frames, choose)]


def main():
    print(f"{'=' * 78}\nvlm_step044 paired preprocessing  device={DEVICE}  n_acc={args.n_acc}  "
          f"n_lat={args.n_lat}  R={args.repeats}", flush=True)
    assert CKPT.exists(), f"missing student checkpoint: {CKPT}"
    val = sample_images(DATA / "val", args.n_acc, seed=args.seed)
    ev, st = build()
    paths = Paths(ev, Image.open(val[0][0]).convert("RGB"))
    for path, _ in val[:args.warmup]:
        img, u8 = load_u8(path)
        for arm in ARMS:
            predict(ev, paths.batch(arm, img, u8))
    right = {a: [] for a in ARMS}
    for path, wnid in val:
        img, u8 = load_u8(path)
        for arm in ARMS:
            right[arm].append(LABELS[predict(ev, paths.batch(arm, img, u8))[0]] == WNID2LABEL[wnid])
    n = len(val)
    top1 = {a: sum(r) / n for a, r in right.items()}
    pr = paired(right, n)
    print("  top1 " + "  ".join(f"{a} {t:.4f}" for a, t in top1.items()) + f"   (n={n})", flush=True)
    for arm, r in pr.items():
        print(f"  {arm} vs proc: b={r['b_proc_only']} c={r['c_gpu_only']}  delta {r['delta_pp']:+.2f} pp  "
              f"CI95 [{r['ci95_pp'][0]:+.2f}, {r['ci95_pp'][1]:+.2f}]  McNemar p {r['mcnemar_p']:.3g}  "
              f"-> {r['verdict']}", flush=True)
    lat = {}
    for arm in ARMS:
        runs = [latency(ev, paths, arm, val[:args.n_lat]) for _ in range(args.repeats)]
        allf = [f for r in runs for f in r[0]]
        flips = sum(len({r[1][i] for r in runs}) > 1 for i in range(len(runs[0][1])))
        lat[arm] = {"pass_median_ms": stat([stat(r[0])["median"] for r in runs]), "frame_ms_all": stat(allf),
                    "prefill_frame_pass_median_ms": stat([stat(r[2])["median"] for r in runs]),
                    "prefill_frame_ms_all": stat([f for r in runs for f in r[2]]), "pred_flips_across_repeats": flips,
                    "per_pass_frames": [r[0] for r in runs], "per_pass_prefill_frames": [r[2] for r in runs]}
        pm, fa, pp = lat[arm]["pass_median_ms"], lat[arm]["frame_ms_all"], lat[arm]["prefill_frame_pass_median_ms"]
        print(f"  {arm:9s} FRAME pass-median {pm['median']:.2f} ({pm['min']:.2f}-{pm['max']:.2f}) R={args.repeats}  "
              f"max {fa['max']:.2f} | to-prefill {pp['median']:.2f} ({pp['min']:.2f}-{pp['max']:.2f}) max {lat[arm]['prefill_frame_ms_all']['max']:.2f}  flips {flips}", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"step": "vlm_step044", "n_acc": n, "n_lat": args.n_lat, "repeats": args.repeats,
                               "seed": args.seed, "ckpt": args.ckpt, "dtype": args.dtype, "mode": "compile",
                               "n_params": n_params(st), "margin_pp": args.margin_pp, "top1": top1,
                               "paired": pr, "latency": lat, "right": right}, indent=1, default=str))
    print(f"-> {OUT}", flush=True)


if __name__ == "__main__":
    main()
