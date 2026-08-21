# cw_energy002 — break-even curve for live-cos phase MAC on 5060ti.
# cw_energy001 killed the one-hot LUT read on GPU. Open question (user): compute
# cos DIRECTLY (SFU transcendental) instead of a LUT, amortized over G angle-adds
# per single cos. Break-even model: per-tap cost = E_add + E_cos/G, crosses the
# mul line at N* = E_cos / (E_mul - E_add). This sweeps G to MEASURE that curve
# and pin E_cos (accurate tl.cos vs fast __nv_fast_cosf) — the one unmeasured term.
#
# Kernel (kernels._mac_cos): sum G int angle-adds, then ONE cos, repeat K/G times.
# Iso-work: every G gives the same K taps + same HBM loads; only cos-count = K/G
# and add-count change. So the curve isolates the cos amortization, not bandwidth.
# NOTE: cos(sum-of-angles) is not the dot product — this is an ENERGY microbench
# of the "G adds + 1 cos" instruction pattern, not a correctness test.
#
# Reproduce: scp microbench_energy.py to <work_dir> root, this dir + the sibling
#   cw_energy001_fused_lut/kernels.py reachable, then
#   venv/bin/python3 experiments/cw_energy002_cos_breakeven/cw_energy002.py \
#     --m 1048576 --k 256 --iters 200
import argparse
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))            # engine root
sys.path.insert(0, os.path.join(HERE, "..", "cw_energy001_fused_lut"))  # kernels
from microbench_energy import PowerSampler, idle_power, timed  # noqa: E402
from kernels import R, HAVE_FAST, run_mul, run_cos            # noqa: E402

E_MUL, E_ADD = 1.1, 0.4  # Horowitz 45nm fp16 pJ (energy_model.py reference)


def bench(fn, macs, iters, idle):
    el, w = timed(fn, iters)
    dyn = max(w - idle, 0.0)
    return dyn * el / (macs * iters) * 1e12  # pJ per tap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=1 << 20)
    ap.add_argument("--k", type=int, default=256)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--device", default="cuda")  # tm injects; asserted below
    args = ap.parse_args()
    assert torch.cuda.is_available(), "CUDA required (5060ti)"
    dev = "cuda"
    M, K = args.m, args.k
    macs = M * K
    scale = 2 * math.pi / R
    groups = [g for g in (1, 2, 4, 8, 16, 32, 64, 128, 256) if K % g == 0 and g <= K]
    print(f"GPU: {torch.cuda.get_device_name(0)}  M={M} K={K}  "
          f"MACs/iter={macs/1e9:.2f}G  R={R}  fast_cos={HAVE_FAST}")

    torch.manual_seed(0)
    x = torch.randn(M * K, device=dev, dtype=torch.float16)
    w = torch.randn(M * K, device=dev, dtype=torch.float16)
    th = torch.randint(0, R, (M * K,), device=dev, dtype=torch.int32)
    ph = torch.randint(0, R, (M * K,), device=dev, dtype=torch.int32)
    out = torch.empty(M, device=dev, dtype=torch.float32)

    idle = idle_power()
    print(f"idle power: {idle:.1f} W\n")

    pj_mul = bench(lambda: run_mul(x, w, out, M, K), macs, args.iters, idle)
    print(f"  mul (cuda-core fp16 mul+acc)   {pj_mul:8.3f} pJ/tap  [baseline line]\n")

    variants = [("cos-accurate", False)]
    if HAVE_FAST:
        variants.append(("cos-fast", True))

    results = {}
    for name, fast in variants:
        print(f"  {name}:")
        row = []
        for g in groups:
            pj = bench(lambda g=g, fast=fast: run_cos(th, ph, out, M, K, scale,
                                                      g=g, fast=fast),
                       macs, args.iters, idle)
            row.append((g, pj))
            mark = "WIN" if pj < pj_mul else ""
            print(f"    G={g:4d}  {pj:8.3f} pJ/tap  {mark}")
        results[name] = row

    print("\n=== BREAK-EVEN ===")
    print(f"mul baseline = {pj_mul:.3f} pJ/tap")
    for name, row in results.items():
        # fit E_cos from two Gs via pj = E_add_eff + E_cos/G: solve on smallest/largest
        (g0, p0), (g1, p1) = row[0], row[-1]
        e_cos = (p0 - p1) / (1.0 / g0 - 1.0 / g1) if g0 != g1 else float("nan")
        floor = p1 - e_cos / g1
        nstar = e_cos / (pj_mul - floor) if pj_mul > floor else float("inf")
        cross = next((g for g, p in row if p < pj_mul), None)
        print(f"{name}: measured E_cos~{e_cos:.2f} pJ, add-floor~{floor:.2f} pJ/tap, "
              f"N*~{nstar:.1f} adds/cos -> first G beating mul: {cross}")
    print("Model N* = E_cos/(E_mul-E_add) with Horowitz E_mul=1.1,E_add=0.4 -> "
          "compare measured vs analytic.")


if __name__ == "__main__":
    main()
