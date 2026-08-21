"""T0: does STRUCTURED near-linear (Monarch) beat iso-param LOW-RANK, and WHERE?

The FFN kills (GLAM, step989, Monarch) all lost to low-rank because the FFN
linear part is LOW-effective-rank — Eckart-Young makes low-rank optimal there.
This script maps the boundary the kills imply: fit both students to a synthetic
linear target with a CONTROLLED singular spectrum (concentrated -> flat) and find
the crossover. Prediction: low-rank dominates when the target spectrum is
concentrated; Monarch (full-rank structured) overtakes as the spectrum flattens.

Self-contained, reproducible: owns its configs, no HF model, no cached store.
  d_env/bin/python3 scripts/xfmr/structured_vs_lowrank_rank_sweep.py
  d_env/bin/python3 scripts/xfmr/structured_vs_lowrank_rank_sweep.py --smoke_test

Both students are EXACTLY iso-param at D=896: Monarch(28x32)=54,656; low-rank r30=54,656.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

import torch
import torch.nn.functional as F

from src.sgnnet.model_monarch import MonarchLinear

D = 896
M_BLK, N_BLK, RANK = 28, 32, 30           # iso-param: D*(m+n)+D == 2*D*r+D == 54,656
DECAYS = [0.0, 0.25, 0.5, 1.0, 2.0]       # spectrum: 0=flat/full-rank .. 2=concentrated


def make_target(decay: float, seed: int) -> torch.Tensor:
    """W = U diag(s) V^T, s_i=(i+1)^-decay. decay=0 -> flat (full rank)."""
    g = torch.Generator().manual_seed(seed)
    U, _ = torch.linalg.qr(torch.randn(D, D, generator=g))
    V, _ = torch.linalg.qr(torch.randn(D, D, generator=g))
    i = torch.arange(D, dtype=torch.float32)
    s = (i + 1.0) ** (-decay)
    s = s / s.mean()                       # normalise scale so MSE comparable across decays
    return U @ torch.diag(s) @ V.T, s


def eff_rank(s: torch.Tensor) -> float:
    """Participation ratio (sum s)^2 / sum s^2 — effective rank of the spectrum."""
    return float((s.sum() ** 2) / (s ** 2).sum())


def build(arm: str, seed: int) -> torch.nn.Module:
    if arm == "monarch":
        return MonarchLinear(D, M_BLK, N_BLK, bias=False, seed=seed)
    return torch.nn.Sequential(torch.nn.Linear(D, RANK, bias=False),
                               torch.nn.Linear(RANK, D, bias=False))


def fit_eval(arm, W, seed, n_train, n_val, epochs, device):
    g = torch.Generator().manual_seed(seed + 100)
    xtr = torch.randn(n_train, D, generator=g)
    xva = torch.randn(n_val, D, generator=g)
    ytr, yva = xtr @ W.T, xva @ W.T
    student = build(arm, seed).to(device)
    xtr, ytr, xva, yva = (t.to(device) for t in (xtr, ytr, xva, yva))
    opt = torch.optim.Adam(student.parameters(), lr=1e-3)
    n, bs = n_train, 512
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            loss = F.mse_loss(student(xtr[idx]), ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        pred = student(xva)
        cos = F.cosine_similarity(pred, yva, dim=-1).mean().item()
        rel_mse = (F.mse_loss(pred, yva) / yva.pow(2).mean()).item()
    return cos, rel_mse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--n_train", type=int, default=8000)
    ap.add_argument("--n_val", type=int, default=2000)
    ap.add_argument("--device", default=None)
    ap.add_argument("--smoke_test", action="store_true")
    ap.add_argument("--tag", default="struct_vs_lowrank")
    args = ap.parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available()
                             else "mps" if torch.backends.mps.is_available() else "cpu")
    if args.smoke_test:
        args.epochs, args.n_train, args.n_val, args.seeds = 3, 512, 128, [42]

    rows = []
    for decay in DECAYS:
        er = None
        agg = {"monarch": [], "lowrank": []}
        for seed in args.seeds:
            W, s = make_target(decay, seed)
            er = eff_rank(s)
            for arm in ("monarch", "lowrank"):
                cos, rmse = fit_eval(arm, W, seed, args.n_train, args.n_val,
                                     args.epochs, device)
                agg[arm].append((cos, rmse))
        row = {"decay": decay, "eff_rank": round(er, 1)}
        for arm in ("monarch", "lowrank"):
            c = [a[0] for a in agg[arm]]; r = [a[1] for a in agg[arm]]
            row[f"{arm}_cos"] = round(st.mean(c), 4)
            row[f"{arm}_cos_sd"] = round(st.pstdev(c), 4)
            row[f"{arm}_relmse"] = round(st.mean(r), 4)
        row["winner"] = "monarch" if row["monarch_cos"] > row["lowrank_cos"] else "lowrank"
        rows.append(row)
        print(json.dumps(row))

    Path("results/xfmr").mkdir(parents=True, exist_ok=True)
    out = f"results/xfmr/{args.tag}.json"
    Path(out).write_text(json.dumps(
        {"D": D, "monarch_params": D * (M_BLK + N_BLK),
         "lowrank_params": 2 * D * RANK, "rows": rows}, indent=2))
    print(f"[done] -> {out}")


if __name__ == "__main__":
    main()
