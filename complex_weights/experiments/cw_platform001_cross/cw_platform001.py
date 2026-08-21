# cw_platform001 — portable cross-platform record of the phase-addition op.
# The Triton benches (cw_energy001/002/003) pinned ENERGY on the 5060 Ti only —
# Triton is CUDA-only. This is the portable torch counterpart: identical work on
# mac-CPU / mac-MPS / 5060-CUDA so we have phase-vs-mul on RECORD for every box
# we own, before the branch is parked. Uniform metric = GMAC/s (throughput) and
# the phase/mul slowdown ratio. Energy stays on record from cw_energy00{1,2,3}.
#
# Op under test = a K-tap dot-product reduction [M,K] -> [M], three ways with
# IDENTICAL memory traffic (only the per-tap op differs):
#   mul     : (x*w).sum(K)                       — the multiply we'd delete
#   phaseLUT: cos_lut[(theta+phi) % R].sum(K)    — root-of-unity table read
#   livecos : cos((theta+phi)*scale).sum(K)      — SFU transcendental, no table
# NOTE cos(sum) != dot product; this benches the op-pattern throughput, not
# correctness (accuracy is on record separately on the testbed).
#
# Reproduce:
#   mac-CPU : /Users/dhiraj/.virtualenvs/word-tree/bin/python cw_platform001.py --device cpu
#   mac-MPS : /Users/dhiraj/.virtualenvs/word-tree/bin/python cw_platform001.py --device mps
#   5060    : (on box) venv/bin/python3 cw_platform001.py --device cuda
import argparse
import time

import torch

R = 16                         # roots of unity -> 4-bit angle codes
SCALE = 2.0 * 3.141592653589793 / R


def sync(dev):
    if dev == "cuda":
        torch.cuda.synchronize()
    elif dev == "mps":
        torch.mps.synchronize()


def bench(fn, dev, macs, iters, warmup=5):
    for _ in range(warmup):
        fn()
    sync(dev)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    sync(dev)
    el = time.perf_counter() - t0
    return macs * iters / el / 1e9, el / iters * 1e3  # GMAC/s, ms/iter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--m", type=int, default=1 << 16)
    ap.add_argument("--k", type=int, default=256)
    ap.add_argument("--iters", type=int, default=50)
    args = ap.parse_args()

    dev = args.device
    if dev == "cuda":
        assert torch.cuda.is_available(), "CUDA requested, not available"
    if dev == "mps":
        assert torch.backends.mps.is_available(), "MPS requested, not available"
    M, K = args.m, args.k
    macs = M * K

    name = {"cuda": torch.cuda.get_device_name(0) if dev == "cuda" else "",
            "mps": "Apple MPS", "cpu": "Apple CPU (torch)"}.get(dev, dev)
    print(f"device={dev}  {name}  M={M} K={K}  MACs/iter={macs/1e6:.1f}M  "
          f"iters={args.iters}  torch={torch.__version__}")

    g = torch.Generator(device="cpu").manual_seed(0)
    x = torch.randn(M, K, generator=g).to(dev)
    w = torch.randn(M, K, generator=g).to(dev)
    theta = torch.randint(0, R, (M, K), generator=g).to(dev)
    phi = torch.randint(0, R, (M, K), generator=g).to(dev)
    ang = torch.arange(R, dtype=torch.float32, device=dev) * SCALE
    lut = torch.cos(ang)

    def mul():
        return (x * w).sum(dim=1)

    def phase_lut():
        idx = (theta + phi) % R
        return lut[idx].sum(dim=1)

    def live_cos():
        return torch.cos((theta + phi).float() * SCALE).sum(dim=1)

    ops = [("mul     (x*w)", mul),
           ("phaseLUT(cos_lut[t+p])", phase_lut),
           ("livecos (cos((t+p)s))", live_cos)]

    res = {}
    for label, fn in ops:
        gmac, ms = bench(fn, dev, macs, args.iters)
        res[label] = gmac
        print(f"  {label:26s} {gmac:9.2f} GMAC/s  {ms:8.3f} ms/iter")

    base = res["mul     (x*w)"]
    print("\n=== phase/mul slowdown ===")
    for label, gmac in res.items():
        print(f"  {label:26s} {base/gmac:6.2f}x slower than mul"
              if gmac else "  n/a")


if __name__ == "__main__":
    main()
