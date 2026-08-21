# cw_gpu001 — GPU free-lunch ladder: execution-layer levers on EfficientVGG.
# The CNN deploy path is fp32 eager NCHW. This bench stacks zero-accuracy-cost
# levers (R0 fp32 eager -> R1 +channels_last -> R2 +bf16 autocast -> R3
# +torch.compile max-autotune) on the step037 arch pair (GA5 depthwise vs
# Dense-ctrl) and records ms/inf, GMAC/s, peak mem, J/inf per (arch, rung).
# Prior: step037 on MPS fp32 eager -> "MACs PREDICT latency". Question here:
# does that hold on CUDA once tensor cores are fed?
#
# Reproduce:
#   smoke (mac): /Users/dhiraj/.virtualenvs/word-tree/bin/python cw_gpu001.py \
#                  --device cpu --repeats 3 --warmup 1
#   box (5060): venv python cw_gpu001.py --device cuda --slot 5060ti_cuda
# Deps: scripts/cnn_distiller/model_efficient_vgg.py importable from repo root
# (script self-locates root = parents[3]; fallback: scp model file next to this).
import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve()
ROOT = HERE.parents[3]  # .../neuro_graph
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE.parent))  # fallback: model file scp'd alongside
try:
    from scripts.cnn_distiller.model_efficient_vgg import EfficientVGG, count_macs
except ImportError:  # box fallback layout
    from model_efficient_vgg import EfficientVGG, count_macs

ARCHS = {  # step037 configs, unchanged, for continuity with the MPS prior
    "GA5_dw": dict(channels=(48, 96, 384), dw_kernel=3, expansion=2,
                   use_side_branch=False, use_crelu_block3=True),
    "Dense_ctrl": dict(channels=(64, 128, 256), dw_kernel=3, expansion=2,
                       use_side_branch=True, use_crelu_block3=False),
}
RUNGS = ["R0_fp32_eager", "R1_channels_last", "R2_bf16_autocast", "R3_compile"]


class PowerSampler(threading.Thread):
    """Poll nvidia-smi power.draw for mean W (microbench_energy.py pattern)."""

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


def idle_power(secs=1.5):
    s = PowerSampler()
    s.start()
    time.sleep(secs)
    s.stop = True
    s.join()
    return s.mean_w()


def sync(dev):
    if dev == "cuda":
        torch.cuda.synchronize()
    elif dev == "mps":
        torch.mps.synchronize()


def bench_cell(model, x, dev, rung, repeats, warmup):
    """Apply rung levers cumulatively; return metrics dict."""
    model = model.to(dev).eval()
    if rung >= 1:
        model = model.to(memory_format=torch.channels_last)
        x = x.to(memory_format=torch.channels_last)
    if rung >= 3:
        model = torch.compile(model, mode="max-autotune")
    use_ac = rung >= 2
    ac_dev = "cuda" if dev == "cuda" else "cpu"

    def fwd():
        with torch.no_grad():
            if use_ac:
                with torch.autocast(device_type=ac_dev, dtype=torch.bfloat16):
                    return model(x)
            return model(x)

    for _ in range(warmup):
        fwd()
    sync(dev)
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
        sampler = PowerSampler()
        sampler.start()
    t0 = time.perf_counter()
    for _ in range(repeats):
        fwd()
    sync(dev)
    el = time.perf_counter() - t0
    out = dict(ms_per_inf=el / repeats * 1e3)
    if dev == "cuda":
        sampler.stop = True
        sampler.join()
        out["mean_w"] = sampler.mean_w()
        out["peak_mem_mb"] = torch.cuda.max_memory_allocated() / 1e6
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--repeats", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--slot", default="local")
    args = ap.parse_args()
    dev = args.device
    torch.manual_seed(0)
    idle = idle_power() if dev == "cuda" else 0.0
    name = torch.cuda.get_device_name(0) if dev == "cuda" else dev
    print(f"cw_gpu001 device={dev} ({name}) B={args.batch} "
          f"repeats={args.repeats} torch={torch.__version__} idle={idle:.1f}W")

    results = {}
    for aname, cfg in ARCHS.items():
        model = EfficientVGG(**cfg)
        macs = count_macs(model) * args.batch  # per forward at B
        params = sum(p.numel() for p in model.parameters())
        print(f"\n{aname}: {params:,d} params, {macs/args.batch/1e6:.1f}M MACs/img")
        x = torch.randn(args.batch, 3, 224, 224, device=dev)
        results[aname] = dict(params=params, macs_per_img=macs // args.batch, rungs={})
        for i, rname in enumerate(RUNGS):
            try:
                m = bench_cell(EfficientVGG(**cfg), x, dev, i,
                               args.repeats, args.warmup)
            except Exception as e:  # record lever failure, keep ladder alive
                print(f"  {rname:18s} FAILED: {type(e).__name__}: {e}")
                results[aname]["rungs"][rname] = dict(error=str(e))
                continue
            m["gmacs_per_s"] = macs / (m["ms_per_inf"] / 1e3) / 1e9
            if "mean_w" in m:
                dyn_w = max(m["mean_w"] - idle, 0.0)
                m["j_per_inf"] = dyn_w * m["ms_per_inf"] / 1e3
            results[aname]["rungs"][rname] = m
            extra = (f"  {m.get('j_per_inf', float('nan'))*1e3:7.2f} mJ/inf"
                     f"  peak={m.get('peak_mem_mb', 0):7.1f}MB"
                     if dev == "cuda" else "")
            print(f"  {rname:18s} {m['ms_per_inf']:8.3f} ms/inf"
                  f"  {m['gmacs_per_s']:8.1f} GMAC/s{extra}")

    for aname, r in results.items():
        r0 = r["rungs"].get(RUNGS[0], {}).get("ms_per_inf")
        r3 = r["rungs"].get(RUNGS[-1], {}).get("ms_per_inf")
        if r0 and r3:
            print(f"{aname}: R0->R3 speedup {r0/r3:.2f}x")

    out_dir = ROOT / "results" if (ROOT / "results").is_dir() else HERE.parent
    out = out_dir / f"cw_gpu001_freelunch__{args.slot}.json"
    out.write_text(json.dumps(dict(config=vars(args), idle_w=idle,
                                   results=results), indent=2))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
