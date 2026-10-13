"""vlm_step045 -- the decision step. Label scoring is 84% of the deployed frame; how much of it is needed?

Section 63: with accuracy-equivalent bicubic on-device preprocessing a decision costs 45.3 ms, ~38 ms
of it `VLMEval.choose` (one teacher-forced forward per label, 10 sequential passes after prefill). Six
labels are ONE token, so their pass computes logits `range(len(ids) - 1)` never reads: 6 of 10 passes
are dead compute. All 10 first tokens are distinct (checked 10-13), so prefill's logits can rank them.

Three decisions, same prefill, same image, same compiled student, gpu_bicub pixels (section 63):
  full   -- `choose` verbatim (reference)
  skip1  -- `choose` minus the dead passes: single-token label score = lp0[id], identical arithmetic.
            EXACT BY CONSTRUCTION -- must agree with full on every image.
  first  -- argmax of lp0 over the 10 first tokens, zero extra passes. NOT exact: the 4 two-token labels
            (' ten'+'ch', ' spring'+'er', ' cass'+'ette', ' chains'+'aw') lose token 2 and normalisation.

PRE-REGISTERED, before any draw:
  skip1 != full on ANY image -> BUG, skip1 arm VOID. Otherwise its latency is a free, exact win.
  first vs full, paired, margin +-1.0 pp on the 95% CI of the delta:
    CI inside [-1, +1] -> ACCURACY-EQUIVALENT: decision costs ~prefill only.
    CI upper < 0       -> COSTS ACCURACY: report delta; skip1 stands as the deployed decision.
    otherwise          -> INCONCLUSIVE.
Latency: R=5 passes x n_lat=500 per decision (section 49), MIN-MAX, maxima over all frames (section 61).

Reproduce (5060ti, card ALONE):
  cd ~/sgnnet_bench && SGN_SLOT=5060ti_cuda PYTHONPATH=vlm_libs venv/bin/python3 \
    scripts/frontier/vlm_step045_decision_head.py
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
P("--n_acc", type=int, default=3925); P("--n_lat", type=int, default=500); P("--repeats", type=int, default=5)
P("--warmup", type=int, default=20); P("--margin_pp", type=float, default=1.0); P("--smoke_test", action="store_true")
args = parser.parse_args()
if args.smoke_test:
    args.n_acc, args.n_lat, args.repeats, args.warmup = 30, 10, 2, 3

MODES = ["full", "skip1", "first"]
SLOT = os.environ.get("SGN_SLOT", "local")
OUT = ROOT / "results" / "frontier" / (f"vlm_step045_decision_head_{args.dtype}_n{args.n_acc}"
                                       f"_r{args.repeats}{args.tag_suffix}__{SLOT}.json")
DATA, CKPT = ROOT / "data" / "imagenette2-320", ROOT / "results" / "frontier" / args.ckpt
DTYPE = {"fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
sync = torch.cuda.synchronize if DEVICE.type == "cuda" else (lambda: None)


def stat(xs):  # median with MIN-MAX, section 49
    s, n = sorted(xs), len(xs)
    return {"median": s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2, "min": s[0], "max": s[-1]}


def build():
    """Deployed build-once protocol, as vlm_step040/044."""
    m = AutoModelForImageTextToText.from_pretrained(args.model, dtype=DTYPE)
    ev = VLMEval(m.eval().to(DEVICE), AutoProcessor.from_pretrained(args.model), DEVICE)
    ev.m.model.vision_model = torch.compile(ev.m.model.vision_model, dynamic=False)
    ev.m.model.text_model = torch.compile(ev.m.model.text_model, dynamic=False)
    st = build_width_student(ev, args.student_depth,
                             int(round(ev.full[0].mlp.fc1.out_features * args.ratio)), "cpu")
    st.load_state_dict(torch.load(CKPT, map_location="cpu"))
    ev.set_layers(st.to(DEVICE).to(DTYPE))
    return ev, st


class Bicubic:
    """vlm_step044's gpu_bicub path verbatim: uint8 upload, bicubic+antialias, rescale, normalize."""

    def __init__(self, ev, probe):
        ip = ev.p.image_processor
        f = ev.p(text=ev.prompt, images=[probe], return_tensors="pt", do_image_splitting=False)
        self.fixed = {k: v.to(DEVICE) for k, v in f.items()}
        self.hw, self.scale = tuple(f["pixel_values"].shape[-2:]), float(ip.rescale_factor)
        mk = lambda v: torch.tensor(v, device=DEVICE).view(1, -1, 1, 1)
        self.mean, self.std = mk(ip.image_mean), mk(ip.image_std)

    def __call__(self, u8):
        x = u8.to(DEVICE, non_blocking=True).permute(2, 0, 1)[None].float()
        x = F.interpolate(x, size=self.hw, mode="bicubic", align_corners=False, antialias=True)
        return {**self.fixed, "pixel_values": (((x * self.scale) - self.mean) / self.std)[None]}


load_u8 = lambda path: torch.from_numpy(np.asarray(Image.open(path).convert("RGB")).copy())


def prefill(ev, b):
    """encode -> merge -> prefill, as VLMEval.forward does, but returning the cache instead of choosing."""
    feats, _ = ev.encode(b)
    emb, _ = ev.merge(b, feats)
    with torch.no_grad():
        o = ev.m.model.text_model(inputs_embeds=emb, attention_mask=torch.ones(
            emb.shape[:2], dtype=torch.long, device=DEVICE), use_cache=True)
        logits = ev.m.lm_head(o.last_hidden_state[:, -1])[0].float()
    return logits, o.past_key_values, emb.shape[1]


def decide(ev, logits, past, plen, mode):
    """`VLMEval.choose` with the two cheaper variants. full/skip1 share every line of arithmetic."""
    lp0 = logits.log_softmax(-1)
    if mode == "first":
        return int(torch.stack([lp0[ids[0]] for ids in ev.label_ids]).argmax())
    out = []
    for ids in ev.label_ids:
        if mode == "skip1" and len(ids) == 1:  # identical value: choose adds sum(()) == 0, divides by 1
            out.append(float(lp0[ids[0]]) / 1); continue
        with torch.no_grad():
            o = ev.m.model.text_model(
                inputs_embeds=ev.m.get_input_embeddings()(ids[None]), past_key_values=past,
                attention_mask=torch.ones(1, plen + len(ids), dtype=torch.long, device=DEVICE), use_cache=True)
            lg = ev.m.lm_head(o.last_hidden_state)[0].float().log_softmax(-1)
        s = lp0[ids[0]] + sum(lg[i, ids[i + 1]] for i in range(len(ids) - 1))
        out.append(float(s) / len(ids))
        past.crop(plen)
    return int(torch.tensor(out).argmax())


def paired(right, n, ref, arm):
    b = sum(r and not g for r, g in zip(right[ref], right[arm]))
    c = sum(g and not r for r, g in zip(right[ref], right[arm]))
    d, se = (c - b) / n, math.sqrt(max(b + c - (c - b) ** 2 / n, 0)) / n
    lo, hi, m = 100 * (d - 1.96 * se), 100 * (d + 1.96 * se), args.margin_pp
    v = "ACCURACY-EQUIVALENT" if -m <= lo and hi <= m else "COSTS ACCURACY" if hi < 0 else "INCONCLUSIVE"
    return {"b_ref_only": b, "c_arm_only": c, "delta_pp": 100 * d, "ci95_pp": [lo, hi],
            "mcnemar_p": mcnemar_exact(b, c), "verdict": v}


def main():
    print(f"{'=' * 78}\nvlm_step045 decision head  device={DEVICE}  n_acc={args.n_acc}  "
          f"n_lat={args.n_lat}  R={args.repeats}", flush=True)
    assert CKPT.exists(), f"missing student checkpoint: {CKPT}"; val = sample_images(DATA / "val", args.n_acc, seed=args.seed)
    ev, st = build()
    pix = Bicubic(ev, Image.open(val[0][0]).convert("RGB"))
    for path, _ in val[:args.warmup]:
        lg, past, plen = prefill(ev, pix(load_u8(path)))
        for mode in MODES:
            decide(ev, lg, past, plen, mode)
    preds, right = {m: [] for m in MODES}, {m: [] for m in MODES}
    for path, wnid in val:  # one prefill per image; `first` and `skip1` before `full` (crop restores plen)
        lg, past, plen = prefill(ev, pix(load_u8(path)))
        for mode in ("first", "skip1", "full"):
            p = decide(ev, lg, past, plen, mode)
            preds[mode].append(p); right[mode].append(LABELS[p] == WNID2LABEL[wnid])
    n = len(val); top1 = {m: sum(r) / n for m, r in right.items()}
    skip_dis = sum(a != b for a, b in zip(preds["skip1"], preds["full"]))
    pr = paired(right, n, "full", "first")
    print("  top1 " + "  ".join(f"{m} {t:.4f}" for m, t in top1.items()) + f"   (n={n})", flush=True)
    print(f"  skip1 vs full: {skip_dis}/{n} disagreements -> " + ("EXACT" if skip_dis == 0 else "BUG, skip1 VOID"))
    print(f"  first vs full: b={pr['b_ref_only']} c={pr['c_arm_only']}  delta {pr['delta_pp']:+.2f} pp  "
          f"CI95 [{pr['ci95_pp'][0]:+.2f}, {pr['ci95_pp'][1]:+.2f}]  McNemar p {pr['mcnemar_p']:.3g}  "
          f"-> {pr['verdict']}", flush=True)
    lat, raw = {}, [load_u8(p) for p, _ in val[:args.n_lat]]
    for mode in MODES:
        frames, dec = [], []
        for _ in range(args.repeats):
            fr, de = [], []
            for u8 in raw:
                sync(); t0 = time.perf_counter()
                lg, past, plen = prefill(ev, pix(u8))
                sync(); t1 = time.perf_counter()
                decide(ev, lg, past, plen, mode)
                sync(); t2 = time.perf_counter()
                fr.append((t2 - t0) * 1000); de.append((t2 - t1) * 1000)
            frames.append(fr); dec.append(de)
        lat[mode] = {"frame_pass_median_ms": stat([stat(f)["median"] for f in frames]),
                     "frame_ms_all": stat([x for f in frames for x in f]),
                     "decision_pass_median_ms": stat([stat(d)["median"] for d in dec]),
                     "decision_ms_all": stat([x for d in dec for x in d]), "per_pass_frames": frames}
        fp, fa, dp = lat[mode]["frame_pass_median_ms"], lat[mode]["frame_ms_all"], lat[mode]["decision_pass_median_ms"]
        print(f"  {mode:5s} FRAME {fp['median']:.2f} ({fp['min']:.2f}-{fp['max']:.2f}) R={args.repeats} max {fa['max']:.2f}"
              f" | decision {dp['median']:.2f} ({dp['min']:.2f}-{dp['max']:.2f})", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True); OUT.write_text(json.dumps({"step": "vlm_step045", "n_acc": n, "n_lat": args.n_lat, "repeats": args.repeats,
                               "seed": args.seed, "ckpt": args.ckpt, "dtype": args.dtype, "pixels": "gpu_bicub",
                               "n_params": n_params(st), "margin_pp": args.margin_pp, "top1": top1,
                               "skip1_disagreements": skip_dis, "paired_first_vs_full": pr, "latency": lat,
                               "preds": preds}, indent=1, default=str))
    print(f"-> {OUT}", flush=True)


if __name__ == "__main__":
    main()
