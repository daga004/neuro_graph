"""Monarch linear layer — structured sub-quadratic dense map (Dao et al. 2022).

A square D=m*n Monarch matrix = block-diag(R) . permutation . block-diag(L):
  R: m blocks each (n x n)   -> m*n^2 params
  L: n blocks each (m x m)   -> n*m^2 params
  total = D*(m+n) params, FULL RANK (unlike low-rank U.V, which caps rank).

Test target (transformer_ffn_distillation_plan.md): does approximating the FFN's
linear part with a full-rank STRUCTURED map beat an iso-param DENSE LOW-RANK map?
Low-rank is Eckart-Young optimal for a FIXED rank; Monarch spends the same params
keeping full rank via sparsity. The FFN linear part's effective rank decides.

Forward (x: [B, D], D=m*n):
  x -> [B, m, n]  (m groups of n)
  R per group     (n -> n)          : einsum bmn,mkn->bmk
  transpose       [B, n, m]         : the fixed permutation
  L per group     (m -> m)          : einsum bnm,nkm->bnk
  reshape         [B, D]
"""
from __future__ import annotations

import torch
import torch.nn as nn


class MonarchLinear(nn.Module):
    def __init__(self, dim: int, m: int, n: int, bias: bool = True,
                 seed: int = 0) -> None:
        super().__init__()
        assert m * n == dim, f"m*n ({m}*{n}) must equal dim ({dim})"
        self.dim, self.m, self.n = dim, m, n
        g = torch.Generator().manual_seed(seed)
        # R: m blocks (n x n); L: n blocks (m x m). Std chosen so composed gain ~1:
        #   Var(out) ~ n*std_R^2 * m*std_L^2 * Var(in) = 1 with the choices below.
        self.R = nn.Parameter(torch.randn(m, n, n, generator=g) / (n ** 0.5))
        self.L = nn.Parameter(torch.randn(n, m, m, generator=g) / (m ** 0.5))
        self.bias = nn.Parameter(torch.zeros(dim)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        x = x.view(B, self.m, self.n)
        x = torch.einsum("bmn,mkn->bmk", x, self.R)   # R per group: n->n
        x = x.transpose(1, 2).contiguous()            # [B, n, m]  permutation
        x = torch.einsum("bnm,nkm->bnk", x, self.L)   # L per group: m->m
        x = x.reshape(B, self.dim)
        if self.bias is not None:
            x = x + self.bias
        return x

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
