# cw_energy003 — compute-bound ALU-isolated op energy. Answers the structural
# question the memory-bound benches could not: on GPU CUDA cores, does deleting
# the multiply save ANY compute energy? Compares FMA vs add vs L1-adder vs shift.
# Hypotheses: (1) FMA ~= ADD -> GPU already fuses the mul free, nothing to reclaim;
# (2) L1 >= FMA -> "multiply-free" AdderNet is COSTLIER on GPU (its win is ASIC).
#
# Reproduce: scp microbench_energy.py to <work_dir> root, this dir to
#   <work_dir>/experiments/cw_energy003_alu_isolated/, then
#   venv/bin/python3 experiments/cw_energy003_alu_isolated/cw_energy003.py \
#     --m 1048576 --reuse 8192 --iters 200
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from microbench_energy import PowerSampler, idle_power, timed  # noqa: E402
from alu_kernels import run_alu                                # noqa: E402

OPS = [("MAC  (acc+=a*b, fused FMA)", 0),
       ("ADD  (acc+=a+b, phase proxy)", 1),
       ("L1   (acc+=|a-b|, AdderNet)", 2),
       ("SHIFT(acc+=a*2^k)", 3)]


def bench(fn, ops, iters, idle):
    el, w = timed(fn, iters)
    dyn = max(w - idle, 0.0)
    return dyn * el / (ops * iters) * 1e12  # pJ per op


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=1 << 20)
    ap.add_argument("--reuse", type=int, default=8192)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    assert torch.cuda.is_available(), "CUDA required (5060ti)"
    dev = "cuda"
    M, RE = args.m, args.reuse
    ops = M * RE
    print(f"GPU: {torch.cuda.get_device_name(0)}  M={M} REUSE={RE}  "
          f"ops/iter={ops/1e9:.2f}G  (compute-bound, no loads in loop)")
    out = torch.empty(M, device=dev, dtype=torch.float32)

    idle = idle_power()
    print(f"idle power: {idle:.1f} W\n")

    res = {}
    for name, op in OPS:
        pj = bench(lambda op=op: run_alu(out, M, op, RE), ops, args.iters, idle)
        res[name] = pj
        print(f"  {name:32s} {pj:8.4f} pJ/op")

    mac = res["MAC  (acc+=a*b, fused FMA)"]
    print("\n=== VERDICT ===")
    for name, pj in res.items():
        print(f"  {name:32s} {pj/mac:6.2f}x MAC")
    print("\nFMA~=ADD -> GPU fuses the mul free, no compute energy to reclaim.")
    print("L1>=MAC  -> multiply-free (AdderNet) is COSTLIER on GPU; win is ASIC-only.")


if __name__ == "__main__":
    main()
