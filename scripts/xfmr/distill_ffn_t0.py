"""T0 rejection filter: distill one FFN block into a GLAM student (or Linear ctrl).

Pipeline (transformer_ffn_distillation_plan.md): cache block I/O once -> fit
student by MSE to y* on cached tensors (teacher gone) -> splice + score ΔPPL.
Start small (WikiText-2 slice); scale only on a green result.

Usage:
  d_env/bin/python3 scripts/xfmr/distill_ffn_t0.py --smoke_test
  d_env/bin/python3 scripts/xfmr/distill_ffn_t0.py --arm glam --P 128 --M 16
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from src.data.llm_ffn_extractor import collect_ffn_io, write_store, read_store
from src.data.llm_ffn_splice import splice_and_score
from src.sgnnet.model_glam import GLAMNet
from src.sgnnet.model_monarch import MonarchLinear

MODEL = "Qwen/Qwen2.5-0.5B"
D_MODEL = 896
SMOKE_TEXTS = [f"The quick brown fox number {i} jumps over the lazy dog near the "
               f"river bank while the sun sets slowly behind distant hills."
               for i in range(24)]


def load_texts(n_train: int, n_val: int, smoke: bool) -> tuple[list, list]:
    if smoke:
        return SMOKE_TEXTS, SMOKE_TEXTS[:8]
    from datasets import load_dataset
    ds = load_dataset("wikitext", "wikitext-2-raw-v1")
    tr = [t for t in ds["train"]["text"] if len(t.strip()) > 40][:n_train]
    va = [t for t in ds["validation"]["text"] if len(t.strip()) > 40][:n_val]
    return tr, va


def build_student(arm: str, P: int, M: int, d_out: int, seed: int,
                  across: str = "concat", rank: int = 18,
                  m: int = 28, n: int = 32) -> torch.nn.Module:
    if arm == "linear":
        return torch.nn.Linear(D_MODEL, D_MODEL)
    if arm == "lowrank":
        # iso-param kill-control for collapsed-readout GLAM: U(D,r) . V(r,D).
        # params = 2*D*r + D. This is the HONEST control for across=add.
        return torch.nn.Sequential(
            torch.nn.Linear(D_MODEL, rank, bias=False),
            torch.nn.Linear(rank, D_MODEL))
    if arm == "monarch":
        # full-rank structured map, params = D*(m+n)+D. m*n must == D_MODEL.
        return MonarchLinear(D_MODEL, m, n, bias=True, seed=seed)
    return GLAMNet(in_dim=D_MODEL, n_out=D_MODEL, L=1, P=P, d_out=d_out, M=M,
                   G=P, gsz=2, within_op="mul", across_op=across, seed=seed)


def fit(student, h_in, y, epochs, device, bs=512, lr=1e-3):
    student = student.to(device)
    opt = torch.optim.Adam(student.parameters(), lr=lr)
    h_in, y = h_in.to(device), y.to(device)
    n = len(h_in)
    for ep in range(epochs):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            pred = student(h_in[idx])
            loss = F.mse_loss(pred, y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    return student


@torch.no_grad()
def recon_metrics(student, h_in, y, device):
    pred = student.to(device)(h_in.to(device))
    y = y.to(device)
    mse = F.mse_loss(pred, y).item()
    cos = F.cosine_similarity(pred, y, dim=-1).mean().item()
    return mse, cos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["glam", "linear", "lowrank", "monarch"], default="glam")
    ap.add_argument("--rank", type=int, default=18)
    ap.add_argument("--m", type=int, default=28)
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--layer", type=int, default=23)
    ap.add_argument("--P", type=int, default=128)
    ap.add_argument("--M", type=int, default=16)
    ap.add_argument("--d_out", type=int, default=8)
    ap.add_argument("--across", choices=["concat", "add"], default="concat")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--n_train", type=int, default=2000)
    ap.add_argument("--n_val", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default=None)
    ap.add_argument("--store", default="data/store_qwen_blk23.h5")
    ap.add_argument("--no_ppl", action="store_true")
    ap.add_argument("--tag", default="xfmr_ffn_t0")
    ap.add_argument("--smoke_test", action="store_true")
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available()
                            else "mps" if torch.backends.mps.is_available() else "cpu")
    if args.smoke_test:
        args.epochs, args.store = 3, "data/store_qwen_smoke.h5"

    store = Path(args.store)
    if not store.exists():
        tr, va = load_texts(args.n_train, args.n_val, args.smoke_test)
        h_tr, y_tr = collect_ffn_io(MODEL, args.layer, tr, device=device)
        h_va, y_va = collect_ffn_io(MODEL, args.layer, va, device=device)
        write_store(str(store), (h_tr, y_tr), (h_va, y_va))
        print(f"[cache] train {tuple(h_tr.shape)} val {tuple(h_va.shape)} -> {store}")
    h_tr, y_tr = read_store(str(store), "train")
    h_va, y_va = read_store(str(store), "val")

    student = build_student(args.arm, args.P, args.M, args.d_out, args.seed,
                            args.across, args.rank, args.m, args.n)
    n_params = sum(p.numel() for p in student.parameters())
    student = fit(student, h_tr, y_tr, args.epochs, device)
    mse, cos = recon_metrics(student, h_va, y_va, device)

    ppl_orig = ppl_new = None
    if not args.no_ppl:
        _, va = load_texts(args.n_train, args.n_val, args.smoke_test)
        ppl_orig, ppl_new = splice_and_score(MODEL, args.layer, student, va, device=device)

    ffn_params = 3 * D_MODEL * (4864)
    result = dict(arm=args.arm, layer=args.layer, P=args.P, M=args.M,
                  d_out=args.d_out, across=args.across, rank=args.rank,
                  m=args.m, n=args.n, params=n_params,
                  ffn_params=ffn_params, compress=round(ffn_params / n_params, 2),
                  val_mse=round(mse, 5), val_cos=round(cos, 4), ppl_orig=ppl_orig,
                  ppl_spliced=ppl_new, n_train=len(h_tr), n_val=len(h_va), seed=args.seed)
    Path("results/xfmr").mkdir(parents=True, exist_ok=True)
    sfx = (f"_r{args.rank}" if args.arm == "lowrank"
           else f"_{args.m}x{args.n}" if args.arm == "monarch" else "")
    out = f"results/xfmr/{args.tag}__{args.arm}_{args.across}_P{args.P}_M{args.M}_d{args.d_out}{sfx}_s{args.seed}.json"
    Path(out).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
