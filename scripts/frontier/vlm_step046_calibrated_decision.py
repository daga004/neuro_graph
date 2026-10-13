"""vlm_step046 -- a CALIBRATED zero-pass decision. Both of section 64's decision rules are biased.

Section 64: first-token argmax beat `choose` by +3.49 pp (paired, n=3869) at 0.13 ms, but neither rule is
calibrated: `choose` predicts chainsaw 1054x for 386 true images (length normalisation rewards a
near-certain token 2), first-token predicts springer 676x and tench 18x (' spring' is a common word
piece, ' ten' is not). A per-label prior is the shared defect. Contextual calibration (Zhao et al. 2021,
"Calibrate Before Use") estimates that prior from CONTENT-FREE inputs and divides it out:
  prior = mean over {black, white, mid-gray} images of softmax(first-token logits over the 10 labels)
  first_cc: argmax_k  log p(k | x) - log prior(k)
Uses NO labels and NO val images; one forward per content-free image at build time, ~0 ms per frame.

Everything runs on section 63/64's deployed path: gpu_bicub pixels, compiled student, one prefill.
Per image the script SAVES the 10 first-token logprobs and the 4 second-token logprobs, so `full`,
`first`, `first_cc` and any later rule are recomputable offline without a GPU.

PRE-REGISTERED, primary = first_cc vs first, paired, 95% CI on the delta, margin 1.0 pp:
  CI lower > +1.0            -> SUPERIOR beyond margin: first_cc becomes the deployed decision.
  CI lower > 0 (not above)   -> BETTER within margin: deploy first_cc, report the gain as small.
  CI inside [-1, +1], spans 0 -> EQUIVALENT: calibration buys nothing; keep first (simpler).
  CI upper < 0               -> WORSE: calibration hurts; keep first.
  anything else              -> INCONCLUSIVE.
Secondary, reported, not gating: first_cc vs full; full recomputed offline must reproduce section 64's
top1 0.6826 to 4 digits (a reproduction check on the saved logprobs -- mismatch voids the offline path).
Latency: first_cc R=5 x n_lat=500 (section 49), MIN-MAX, maxima over all frames (section 61).

Reproduce (5060ti, card ALONE):
  cd ~/sgnnet_bench && SGN_SLOT=5060ti_cuda PYTHONPATH=vlm_libs venv/bin/python3 \
    scripts/frontier/vlm_step046_calibrated_decision.py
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

SLOT = os.environ.get("SGN_SLOT", "local")
OUT = ROOT / "results" / "frontier" / (f"vlm_step046_calibrated_decision_{args.dtype}_n{args.n_acc}"
                                       f"_r{args.repeats}{args.tag_suffix}__{SLOT}.json")
DATA, CKPT = ROOT / "data" / "imagenette2-320", ROOT / "results" / "frontier" / args.ckpt
DTYPE = {"fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
sync = torch.cuda.synchronize if DEVICE.type == "cuda" else (lambda: None)
load_u8 = lambda path: torch.from_numpy(np.asarray(Image.open(path).convert("RGB")).copy())


def stat(xs):  # median with MIN-MAX, section 49
    s, n = sorted(xs), len(xs)
    return {"median": s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2, "min": s[0], "max": s[-1]}


def build():
    """Deployed build-once protocol, as vlm_step040/044/045."""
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
    """vlm_step044/045's gpu_bicub path verbatim."""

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


def label_logprobs(ev, b, second=True):
    """-> (lp_first[10], lp_second{k: float} for 2-token labels). Same arithmetic as VLMEval.choose."""
    feats, _ = ev.encode(b)
    emb, _ = ev.merge(b, feats)
    with torch.no_grad():
        o = ev.m.model.text_model(inputs_embeds=emb, attention_mask=torch.ones(
            emb.shape[:2], dtype=torch.long, device=DEVICE), use_cache=True)
        lp0 = ev.m.lm_head(o.last_hidden_state[:, -1])[0].float().log_softmax(-1)
    first = torch.stack([lp0[ids[0]] for ids in ev.label_ids])
    sec, past, plen = {}, o.past_key_values, emb.shape[1]
    for k, ids in enumerate(ev.label_ids):
        if not second or len(ids) == 1:
            continue
        assert len(ids) == 2, "offline full-scoring assumes labels of at most 2 tokens"
        with torch.no_grad():
            o2 = ev.m.model.text_model(inputs_embeds=ev.m.get_input_embeddings()(ids[None]), past_key_values=past,
                                       attention_mask=torch.ones(1, plen + 2, dtype=torch.long, device=DEVICE),
                                       use_cache=True)
            sec[k] = float(ev.m.lm_head(o2.last_hidden_state)[0].float().log_softmax(-1)[0, ids[1]])
        past.crop(plen)
    return first, sec


def decisions(first, sec, log_prior):
    """All rules from saved logprobs. full == choose: (lp_first + lp_second) / len, argmax."""
    full = [float((first[k] + sec[k]) / 2) if k in sec else float(first[k]) for k in range(len(first))]
    return {"full": int(np.argmax(full)), "first": int(np.argmax(first)),
            "first_cc": int(np.argmax(np.asarray(first) - log_prior))}


def paired(right, n, ref, arm):
    b = sum(r and not g for r, g in zip(right[ref], right[arm]))
    c = sum(g and not r for r, g in zip(right[ref], right[arm]))
    d, se = (c - b) / n, math.sqrt(max(b + c - (c - b) ** 2 / n, 0)) / n
    lo, hi, m = 100 * (d - 1.96 * se), 100 * (d + 1.96 * se), args.margin_pp
    v = ("SUPERIOR beyond margin" if lo > m else "BETTER within margin" if lo > 0 else
         "EQUIVALENT" if -m <= lo and hi <= m else "WORSE" if hi < 0 else "INCONCLUSIVE")
    return {"b_ref_only": b, "c_arm_only": c, "delta_pp": 100 * d, "ci95_pp": [lo, hi],
            "mcnemar_p": mcnemar_exact(b, c), "verdict": v}


def main():
    print(f"{'=' * 78}\nvlm_step046 calibrated decision  device={DEVICE}  n_acc={args.n_acc}  R={args.repeats}", flush=True)
    assert CKPT.exists(), f"missing student checkpoint: {CKPT}"; val = sample_images(DATA / "val", args.n_acc, seed=args.seed)
    ev, st = build()
    pix = Bicubic(ev, Image.open(val[0][0]).convert("RGB"))
    for path, _ in val[:args.warmup]:
        label_logprobs(ev, pix(load_u8(path)))
    cf = {nm: torch.full((512, 512, 3), v, dtype=torch.uint8) for nm, v in (("black", 0), ("white", 255), ("gray", 128))}
    cf_p = {nm: label_logprobs(ev, pix(u8), second=False)[0].softmax(-1).cpu().numpy() for nm, u8 in cf.items()}
    prior = np.mean(list(cf_p.values()), axis=0)
    print("  content-free prior " + " ".join(f"{l} {p:.3f}" for l, p in zip(LABELS, prior)), flush=True)
    log_prior, saved, right = np.log(prior), [], {"full": [], "first": [], "first_cc": []}
    for path, wnid in val:
        first, sec = label_logprobs(ev, pix(load_u8(path)))
        first = first.cpu().numpy()
        saved.append({"first": first.tolist(), "second": sec})
        for r, p in decisions(first, sec, log_prior).items():
            right[r].append(LABELS[p] == WNID2LABEL[wnid])
    n = len(val); top1 = {r: sum(v) / n for r, v in right.items()}
    pr = {"first_cc_vs_first": paired(right, n, "first", "first_cc"), "first_cc_vs_full": paired(right, n, "full", "first_cc")}
    print("  top1 " + "  ".join(f"{r} {t:.4f}" for r, t in top1.items()) + f"   (n={n}; section 64 full 0.6826, first 0.7175)")
    for k, r in pr.items():
        print(f"  {k}: b={r['b_ref_only']} c={r['c_arm_only']}  delta {r['delta_pp']:+.2f} pp  CI95 "
              f"[{r['ci95_pp'][0]:+.2f}, {r['ci95_pp'][1]:+.2f}]  McNemar p {r['mcnemar_p']:.3g}  -> {r['verdict']}", flush=True)
    raw, frames = [load_u8(p) for p, _ in val[:args.n_lat]], []
    for _ in range(args.repeats):
        fr = []
        for u8 in raw:
            sync(); t0 = time.perf_counter()
            first, _ = label_logprobs(ev, pix(u8), second=False)
            int((first - torch.as_tensor(log_prior, device=first.device, dtype=first.dtype)).argmax())
            sync(); fr.append((time.perf_counter() - t0) * 1000)
        frames.append(fr)
    lat = {"frame_pass_median_ms": stat([stat(f)["median"] for f in frames]),
           "frame_ms_all": stat([x for f in frames for x in f]), "per_pass_frames": frames}
    fp = lat["frame_pass_median_ms"]
    print(f"  first_cc FRAME {fp['median']:.2f} ({fp['min']:.2f}-{fp['max']:.2f}) R={args.repeats} "
          f"max {lat['frame_ms_all']['max']:.2f}", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True); OUT.write_text(json.dumps({
        "step": "vlm_step046", "n_acc": n, "n_lat": args.n_lat, "repeats": args.repeats, "seed": args.seed,
        "ckpt": args.ckpt, "dtype": args.dtype, "pixels": "gpu_bicub", "n_params": n_params(st),
        "margin_pp": args.margin_pp, "content_free_probs": {k: v.tolist() for k, v in cf_p.items()},
        "prior": prior.tolist(), "top1": top1, "paired": pr, "latency": lat, "labels": LABELS,
        "truth": [LABELS.index(WNID2LABEL[w]) for _, w in val], "logprobs": saved}, indent=1, default=str))
    print(f"-> {OUT}", flush=True)


if __name__ == "__main__":
    main()
