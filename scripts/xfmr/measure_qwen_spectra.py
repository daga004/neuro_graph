"""Measure effective rank of Qwen2.5-0.5B block-23 maps — the load-bearing fact
behind the structured-vs-lowrank boundary.

Crossover sweep (structured_vs_lowrank_rank_sweep.py) showed Monarch beats low-rank
ONLY at eff_rank >~ 0.9*D. Claim "no learned sublayer is that flat" was cited
(Linformer), not measured. This measures it directly, so the boundary is CONFIRMED:

  1. FFN empirical linear part: best least-squares W (min ||Y - X W^T||) on the cached
     (h_in, y*) distill target. This is the exact object the students approximated.
  2. Attention weight matrices q/k/v/o_proj of block 23.

Report participation-ratio effective rank pr = (sum s)^2 / sum s^2, and k@90% energy.

  d_env/bin/python3 scripts/xfmr/measure_qwen_spectra.py
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from src.data.llm_ffn_extractor import read_store

MODEL = "Qwen/Qwen2.5-0.5B"
LAYER = 23
D = 896


def spectrum_stats(s: torch.Tensor) -> dict:
    s = s.abs().double()
    pr = float((s.sum() ** 2) / (s ** 2).sum())          # participation ratio
    energy = torch.cumsum(s ** 2, 0) / (s ** 2).sum()
    k90 = int((energy < 0.90).sum().item()) + 1
    k99 = int((energy < 0.99).sum().item()) + 1
    return {"dim": len(s), "pr_eff_rank": round(pr, 1),
            "pr_frac": round(pr / len(s), 3), "k90": k90, "k99": k99,
            "s_max": round(float(s[0]), 3), "s_min": round(float(s[-1]), 5)}


def empirical_ffn_map(device: str) -> dict:
    """Best least-squares linear W for the cached FFN distill target, then its SVD.
    W^T = (X^T X + eps I)^-1 X^T Y ; the exact target the low-rank/Monarch students fit."""
    h, y = read_store("data/store_qwen_blk23.h5", "train")
    X, Y = h.to(device).double(), y.to(device).double()
    XtX = X.T @ X
    XtY = X.T @ Y
    eps = 1e-3 * torch.trace(XtX) / D
    Wt = torch.linalg.solve(XtX + eps * torch.eye(D, device=device, dtype=torch.double), XtY)
    s = torch.linalg.svdvals(Wt)                         # W and W^T share singular values
    resid = (Y - X @ Wt)
    rel_mse = float((resid.pow(2).mean() / Y.pow(2).mean()))
    st = spectrum_stats(s)
    st["lstsq_rel_mse"] = round(rel_mse, 4)              # linear ceiling on this target
    return st


def attn_weight_spectra(device: str) -> dict:
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32)
    attn = model.model.layers[LAYER].self_attn
    out = {}
    for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
        W = getattr(attn, name).weight.detach().to(device).double()
        s = torch.linalg.svdvals(W)
        out[name] = {"shape": list(W.shape), **spectrum_stats(s)}
    return out


def main():
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    # SVD on MPS is flaky for large mats; force CPU for the algebra.
    dev = "cpu"
    result = {"model": MODEL, "layer": LAYER, "D": D,
              "crossover_ref": "Monarch beats low-rank only at pr_eff_rank >~ 0.9*D",
              "ffn_empirical_linear": empirical_ffn_map(dev),
              "attn_weights": attn_weight_spectra(dev)}
    Path("results/xfmr").mkdir(parents=True, exist_ok=True)
    Path("results/xfmr/qwen_blk23_spectra.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
