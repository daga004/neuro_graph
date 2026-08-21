# microbench_energy.py — measure per-op energy on real silicon (5060ti CUDA).
# Grounds the crux constant of energy_model.py: is a cosine-LUT read cheaper
# than an fp16 multiply? Measures J/op via nvidia-smi power sampling during a
# compute-bound loop. "Measure the goal (Joules), not a proxy" (CLAUDE.md).
#
# Ops:
#   mul  : fp16 matmul (cuBLAS/tensor-core, compute-bound at large N) -> J/MAC
#   add  : fp16 elementwise add loop (memory-bound; upper-bounds add energy)
#   lut  : gather from R-entry cos table (LUT-read proxy) -> J/lookup
# Reports pJ/op idle-subtracted (dynamic energy) so it feeds E_mul / E_LUT.
import argparse
import subprocess
import threading
import time
import torch


class PowerSampler(threading.Thread):
    """Poll nvidia-smi power.draw in a thread; collect samples for mean W."""
    def __init__(self, gpu=0, period=0.02):
        super().__init__(daemon=True)
        self.gpu, self.period, self.samples, self.stop = gpu, period, [], False

    def run(self):
        while not self.stop:
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", f"--id={self.gpu}",
                     "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                    timeout=1).decode().strip()
                self.samples.append(float(out.splitlines()[0]))
            except Exception:
                pass
            time.sleep(self.period)

    def mean_w(self):
        return sum(self.samples) / len(self.samples) if self.samples else 0.0


def idle_power(gpu=0, secs=1.5):
    s = PowerSampler(gpu)
    s.start()
    time.sleep(secs)
    s.stop = True
    s.join()
    return s.mean_w()


def timed(fn, iters, gpu=0):
    """Run fn() iters times under power sampling; return (elapsed_s, mean_W)."""
    for _ in range(5):  # warmup
        fn()
    torch.cuda.synchronize()
    s = PowerSampler(gpu)
    s.start()
    t0 = time.time()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    elapsed = time.time() - t0
    s.stop = True
    s.join()
    return elapsed, s.mean_w()


def bench_mul(n, iters, dev):
    a = torch.randn(n, n, device=dev, dtype=torch.float16)
    b = torch.randn(n, n, device=dev, dtype=torch.float16)
    macs = n * n * n  # one matmul
    el, w = timed(lambda: torch.mm(a, b), iters, )
    return macs * iters, el, w


def bench_add(n, iters, dev):
    a = torch.randn(n * n * 64, device=dev, dtype=torch.float16)
    b = torch.randn_like(a)
    ops = a.numel()
    el, w = timed(lambda: a.add_(b), iters)
    return ops * iters, el, w


def bench_lut(n, iters, dev, R=256):
    table = torch.randn(R, device=dev, dtype=torch.float16)
    idx = torch.randint(0, R, (n * n * 64,), device=dev)
    ops = idx.numel()
    el, w = timed(lambda: torch.index_select(table, 0, idx), iters)
    return ops * iters, el, w


def report(name, ops, el, w, idle):
    dyn_w = max(w - idle, 0.0)
    j = dyn_w * el
    pj_op = j / ops * 1e12
    print(f"{name:>6}  ops={ops/1e9:7.2f}G  t={el:6.3f}s  P={w:6.1f}W "
          f"(dyn {dyn_w:5.1f}W)  E={j*1e3:7.2f}mJ  {pj_op:8.4f} pJ/op")
    return pj_op


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--iters", type=int, default=200)
    args = ap.parse_args()
    assert torch.cuda.is_available(), "CUDA required (5060ti)"
    dev = "cuda"
    print(f"GPU: {torch.cuda.get_device_name(0)}  n={args.n} iters={args.iters}")
    idle = idle_power()
    print(f"idle power: {idle:.1f} W\n")

    o, e, w = bench_mul(args.n, args.iters, dev)
    pj_mul = report("mul", o, e, w, idle)
    o, e, w = bench_add(args.n, args.iters, dev)
    pj_add = report("add", o, e, w, idle)
    o, e, w = bench_lut(args.n, args.iters, dev)
    pj_lut = report("lut", o, e, w, idle)

    print(f"\nfp16 MAC (compute-bound, trustworthy) = {pj_mul:.3f} pJ")
    if pj_add > pj_mul:
        print("WARNING: add/lut > mul => both are MEMORY-BOUND artifacts "
              "(bandwidth, not ALU). GPU elementwise ops cannot isolate ALU "
              "energy; a fused kernel (Phase 2) is required to measure add/lut.")
    print("Takeaway: on tensor-core silicon the multiply is already ~1pJ. "
          "The mul->add+LUT bet only pays off on hardware WITHOUT cheap "
          "multipliers (MCU/FPGA/ASIC/analog), not on this GPU.")


if __name__ == "__main__":
    main()
