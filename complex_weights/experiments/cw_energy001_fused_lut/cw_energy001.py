# cw_energy001 — measure the TRUE fused phase-addition compute trade on 5060ti.
# Closes the E_LUT gap that parked the energy branch: energy_model.py swept E_LUT
# as a free 0.1-5pJ knob (spans 2.73x win -> 0.28x loss); microbench_energy.py
# could not pin it (global-gather LUT = memory-bound artifact, its own WARNING).
# Here a Triton kernel keeps the R=16 cos-LUT register-resident and reuses it
# across a long K-reduction, so we measure the ALU op, not bandwidth.
#
# Paths (iso-work, same loads, same reduction length K, CUDA-core not tensor):
#   mul   : acc += x*w                          -> E_mul(cuda-core)
#   phase : acc += cos_lut[(theta+phi)&15]      -> E_phase (int-add + reg-LUT + acc)
# phase uses one-hot register gather (Triton has no scalar reg-indexed read) ->
# CONSERVATIVE upper bound on phase ALU cost. If phase still competes, real
# indexed-LUT hardware wins by more. Reports pJ/MAC both paths + ratio -> feeds
# energy_model.py's E_LUT directly. Also prints tensor-core fp16 MAC for context
# (the existing 'mul already ~1.2pJ' verdict lives on THAT path, not this one).
#
# Reproduce: scp microbench_energy.py to <work_dir> root, this dir to
#   <work_dir>/experiments/cw_energy001_fused_lut/, then
#   venv/bin/python3 experiments/cw_energy001_fused_lut/cw_energy001.py \
#     --m 1048576 --k 256 --iters 300
import argparse
import math
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from microbench_energy import PowerSampler, idle_power, timed  # noqa: E402
from kernels import R, run_mul, run_phase  # noqa: E402


def bench_path(fn, macs, iters, idle):
    el, w = timed(fn, iters)
    dyn = max(w - idle, 0.0)
    j = dyn * el
    pj_mac = j / (macs * iters) * 1e12
    return pj_mac, el, w, dyn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=1 << 20)   # output rows (parallel)
    ap.add_argument("--k", type=int, default=256)        # reduction length
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--device", default="cuda")  # tm injects; CUDA asserted below
    args = ap.parse_args()
    assert torch.cuda.is_available(), "CUDA required (5060ti)"
    dev = "cuda"
    M, K = args.m, args.k
    macs = M * K
    print(f"GPU: {torch.cuda.get_device_name(0)}  M={M} K={K}  "
          f"MACs/iter={macs/1e9:.2f}G  R={R}")

    torch.manual_seed(0)
    x = torch.randn(M * K, device=dev, dtype=torch.float16)
    w = torch.randn(M * K, device=dev, dtype=torch.float16)
    th = torch.randint(0, R, (M * K,), device=dev, dtype=torch.int32)
    ph = torch.randint(0, R, (M * K,), device=dev, dtype=torch.int32)
    lut = torch.cos(2 * math.pi * torch.arange(R, device=dev) / R).float()
    out = torch.empty(M, device=dev, dtype=torch.float32)

    # correctness: phase path == reference one-hot reduction on a small slice
    run_phase(th, ph, lut, out, M, K)
    ref = lut[(th.view(M, K)[:4] + ph.view(M, K)[:4]) & (R - 1)].sum(1)
    torch.cuda.synchronize()
    assert torch.allclose(out[:4], ref, atol=1e-2), (out[:4], ref)
    print("phase kernel correctness: OK")

    idle = idle_power()
    print(f"idle power: {idle:.1f} W\n")

    pj_mul, e1, w1, d1 = bench_path(
        lambda: run_mul(x, w, out, M, K), macs, args.iters, idle)
    print(f"  mul   (cuda-core fp16 mul+acc)   t={e1:6.3f}s dyn={d1:5.1f}W  "
          f"{pj_mul:8.4f} pJ/MAC")
    pj_ph, e2, w2, d2 = bench_path(
        lambda: run_phase(th, ph, lut, out, M, K), macs, args.iters, idle)
    print(f"  phase (int-add + reg-LUT + acc)  t={e2:6.3f}s dyn={d2:5.1f}W  "
          f"{pj_ph:8.4f} pJ/MAC")

    # tensor-core context (the existing verdict's mul path)
    n = 4096
    a = torch.randn(n, n, device=dev, dtype=torch.float16)
    b = torch.randn(n, n, device=dev, dtype=torch.float16)
    tc_macs = n * n * n
    pj_tc, *_ = bench_path(lambda: torch.mm(a, b), tc_macs, args.iters, idle)

    print(f"\n  tensor-core fp16 MAC (context)   {pj_tc:8.4f} pJ/MAC")
    print("\n=== VERDICT ===")
    ratio = pj_mul / pj_ph if pj_ph > 0 else float("inf")
    print(f"E_mul(cuda-core) = {pj_mul:.4f} pJ | E_phase = {pj_ph:.4f} pJ "
          f"(conservative, one-hot reg gather)")
    print(f"phase/mul compute win (CUDA-core path) = {ratio:.2f}x "
          f"({'phase CHEAPER' if ratio > 1 else 'phase COSTLIER'})")
    print(f"vs tensor-core mul {pj_tc:.4f} pJ: phase is "
          f"{pj_tc/pj_ph:.2f}x the tensor-core mul cost")
    print("Implied E_LUT for energy_model.py = E_phase - int_add - acc "
          "(subtract Horowitz add_int16 0.05 + add_fp16 0.4).")


if __name__ == "__main__":
    main()
