"""seg_step027: at iso-GMAC, does ENERGY rank the block family the same way wall-clock does?

WHY NOW. seg_step024 + seg_step026 CONFIRMED across two backends that MACs misprice these five nets:
at iso-GMAC (+-1%) the b32 fwd+bwd spread is 3.44x on CUDA and ~3.9x on MPS. That kills MACs as a
budget variable. But the stated goal is MEMORY FOOTPRINT AND ENERGY, and joules have never been
measured anywhere in this line — every "efficiency" claim so far is a proxy. Wall-clock is a proxy
too: a net can be slow because it idles the SMs (launch-bound) or because it saturates them
(compute-bound), and those two have OPPOSITE energy signatures at equal time.

THE PRE-REGISTERED BRANCHES. `sep` is 3.43x slower than `e8` at b32 fwd+bwd on CUDA.
  (a) ENERGY TRACKS TIME (J ratio ~ 3x+, power similar across cells) -> time is a sound energy proxy,
      the paper can keep quoting wall-clock, and `sep` is bad on every axis but params.
  (b) ENERGY DECOUPLES (J ratio <= ~1.5x while time is 3.43x, i.e. `sep` draws far LESS power) ->
      `sep` is launch-bound and idling the card. It is slow but CHEAP, which reverses its verdict for
      a battery-powered drone and makes wall-clock an actively misleading efficiency proxy. This is
      the more interesting outcome and it is the one the depthwise-dispatch mechanism predicts.
  (c) anything in between -> report, claim nothing.

WHAT IS MEASURED. Sustained loops (not single iterations) so the power sampler sees a steady state:
power.draw is polled off-thread at ~10 Hz and integrated over the window. Joules per iteration =
integral / iters. Reported BOTH gross and net-of-idle: idle draw is measured before the run and
subtracted, because a drone's SoC pays the idle term regardless of which net it runs, so net-of-idle
is the number that actually discriminates architectures.

WIDTHS ARE READ FROM THE seg_step024 RESULT, never re-solved — same rule as seg_step026, so all three
steps compare identical nets. Exits rather than guessing if the file is missing.

CUDA ONLY. nvidia-smi is the only power source available here; on any other device this exits rather
than emitting a number it cannot defend.

Output: results/seg/seg_step027_{TAG}__{SLOT}.json
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

# Same remote-slot escape hatch as seg_step026: the 5060ti's shared venv has a torchvision built
# against a mismatched CUDA, and that venv must never be modified. Private copy staged at <ROOT>/site.
_SITE = ROOT / "site"
if _SITE.is_dir():
    sys.path.insert(0, str(_SITE))

import torch

from scripts.seg.seg_blocks import build_block_stack
from scripts.seg.seg_encoders import SegNet
from scripts.seg.seg_eval import count_macs
from scripts.seg.seg_power import (PowerSampler, aggregate_reps, card_state,
                                   clocks_sm, idle_watts)

LEAN = ("d4", "d8", "d16")
CELLS = ["e8", "vgg", "sep", "ir", "cnx"]

parser = argparse.ArgumentParser()
parser.add_argument("--cells", nargs="+", default=CELLS)
parser.add_argument("--widths_from", default="results/seg/seg_step024_t0__mini_mps.json")
parser.add_argument("--batches", type=int, nargs="+", default=[1, 32])
parser.add_argument("--window", type=float, default=12.0, help="seconds of sustained load per cell/mode")
parser.add_argument("--warmup", type=float, default=3.0)
parser.add_argument("--hz", type=float, default=10.0, help="power sampling rate")
parser.add_argument("--device", default="auto")
parser.add_argument("--student_arm", default="E8")
parser.add_argument("--res", type=int, default=128)
parser.add_argument("--k", type=int, default=2)
parser.add_argument("--c_mid", type=int, default=64)
parser.add_argument("--reps", type=int, default=3, help="independent windows per (cell,batch,mode); reported as median + min-max spread")
parser.add_argument("--tag", default="t0")
args = parser.parse_args()

DEVICE = torch.device("cuda") if args.device == "auto" else torch.device(args.device)
SLOT = os.environ.get("SGN_SLOT", "local")
OUT = ROOT / "results" / "seg" / f"seg_step027_{args.tag}__{SLOT}.json"

if DEVICE.type != "cuda":
    sys.exit(f"seg_step027 needs cuda for power.draw; got {DEVICE}. Refusing to fake joules.")

wpath = ROOT / args.widths_from
if not wpath.exists():
    sys.exit(f"widths file missing: {wpath}\nrun seg_step024 first; widths must not be re-solved here")
WIDTHS = json.loads(wpath.read_text())["widths"]


def build(cell):
    torch.manual_seed(42)
    net = SegNet(args.student_arm, k=args.k, c_mid=args.c_mid, branches=LEAN, gap="none")
    if cell != "e8":
        want = next(m.in_channels for m in net.mfpm.modules() if isinstance(m, torch.nn.Conv2d))
        enc, c_out = build_block_stack(cell, WIDTHS[cell])
        if c_out != want:
            raise ValueError(f"{cell}: encoder out {c_out} != pyramid input {want}")
        net.enc = enc
    return net.to(DEVICE)


def measure(net, bs: int, backward: bool, idle_w: float) -> dict:
    x = torch.randn(bs, 3, args.res, args.res, device=DEVICE)
    opt = torch.optim.Adam(net.parameters(), lr=1e-4) if backward else None
    net.train() if backward else net.eval()

    def one():
        if backward:
            opt.zero_grad(set_to_none=True)
            net(x).square().mean().backward()
            opt.step()
        else:
            with torch.no_grad():
                net(x)

    t_end = time.perf_counter() + args.warmup
    while time.perf_counter() < t_end:
        one()
    torch.cuda.synchronize()

    sampler = PowerSampler(args.hz)
    sampler.start()
    t0 = time.perf_counter()
    iters = 0
    while time.perf_counter() - t0 < args.window:
        one()
        iters += 1
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    joules, mean_w, n = sampler.stop()

    return {"iters": iters, "elapsed_s": round(elapsed, 3),
            "ms_per_iter": round(elapsed / iters * 1000, 3),
            "mean_w": round(mean_w, 2), "n_power_samples": n,
            "j_per_iter": round(joules / iters, 6),
            "j_per_iter_net": round(max(mean_w - idle_w, 0.0) * elapsed / iters, 6)}


def main():
    cardname = torch.cuda.get_device_name(0)
    order = (["e8"] if "e8" in args.cells else []) + [c for c in args.cells if c != "e8"]
    state = card_state(cardname)
    idle_w = idle_watts(3.0)
    print(f"\n{'='*78}\nseg_step027 block ENERGY  cells={order}  device={DEVICE}  slot={SLOT}\n"
          f"  widths from {args.widths_from}\n  idle draw: {idle_w:.2f} W\n  card: {state}\n{'='*78}",
          flush=True)

    cells = {}
    for cell in order:
        net = build(cell)
        rec = {"width": WIDTHS.get(cell, 1.0),
               "n_params": sum(p.numel() for p in net.parameters() if p.requires_grad),
               "gmacs": round(count_macs(net, args.res) / 1e9, 4), "energy": {}}
        for bs in args.batches:
            for mode, bw in (("fwd", False), ("fwd_bwd", True)):
                reps = []
                for _ in range(args.reps):
                    w = measure(net, bs, bw, idle_w)
                    w["sm_clock"] = clocks_sm()
                    # exclude own CUDA context; only a FOREIGN pid is a co-tenant
                    apps = card_state(cardname).get("compute_apps", [])
                    w["compute_apps"] = [a for a in apps if a.split(",")[0].strip() != str(os.getpid())]
                    reps.append(w)
                m = aggregate_reps(reps)
                rec["energy"][f"b{bs}_{mode}"] = m
                flag = "  !! CONTAMINATED" if m["contaminated"] else ""
                print(f"  {cell:4s} b{bs:<3d} {mode:8s} {m['ms_per_iter']:8.3f} ms  "
                      f"{m['mean_w']:6.2f} W  {m['j_per_iter']*1000:9.4f} mJ/it  "
                      f"(net {m['j_per_iter_net']*1000:9.4f})  x{args.reps}{flag}", flush=True)
        cells[cell] = rec
        del net

    base = cells.get("e8")
    keys = list(next(iter(cells.values()))["energy"])
    for kk in keys:
        print(f"\n-- {kk} --\n{'cell':6s} {'GMAC':>7s} {'ms':>9s} {'W':>7s} "
              f"{'mJ/it':>10s} {'t_ratio':>8s} {'J_ratio':>8s} {'Jnet_ratio':>11s}")
        for cell, c in cells.items():
            m = c["energy"][kk]
            tr = m["ms_per_iter"] / base["energy"][kk]["ms_per_iter"] if base else float("nan")
            jr = m["j_per_iter"] / base["energy"][kk]["j_per_iter"] if base else float("nan")
            jn = (m["j_per_iter_net"] / base["energy"][kk]["j_per_iter_net"]
                  if base and base["energy"][kk]["j_per_iter_net"] else float("nan"))
            m["t_ratio_vs_e8"], m["j_ratio_vs_e8"], m["j_net_ratio_vs_e8"] = (
                round(tr, 3), round(jr, 3), round(jn, 3))
            print(f"{cell:6s} {c['gmacs']:7.4f} {m['ms_per_iter']:9.3f} {m['mean_w']:7.2f} "
                  f"{m['j_per_iter']*1000:10.4f} {tr:7.2f}x {jr:7.2f}x {jn:10.2f}x")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"step": "seg_step027", "device": str(DEVICE), "slot": SLOT,
                               "res": args.res, "window_s": args.window, "hz": args.hz, "reps": args.reps,
                               "idle_w": idle_w, "widths_from": args.widths_from,
                               "card_state": state, "cells": cells}, indent=2))
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()
