"""seg_step026: is seg_step024's 3.9x iso-GMAC wall-clock spread architectural, or MPS-specific?

WHY NOW. seg_step024 CONFIRMED that at iso-GMAC (+-1%) mean wall-clock per run spans 297s -> 1155s
on mini_mps, i.e. MACs misprice these five nets by up to 3.9x, with `sep` the MAC-cheapest block per
layer and the slowest net built from it. That is the strongest claim in the seg line and it currently
rests on ONE device. The write-up (learnings/concepts/seg_block_family_iso_gmac.md) states the
replication as required before the claim enters the paper, so this is that replication.

THE PREDICTION THAT MAKES IT FALSIFIABLE. The proposed mechanism is kernel-launch overhead: depthwise
convs are tiny ops with fixed dispatch cost, and `sep`'s solved width (3.26) multiplies HOW MANY of
them run. If that is the whole story, a CUDA card which amortises dispatch better should COMPRESS
sep's penalty markedly. If the ratio survives at ~4x on CUDA the effect is architectural and the
paper claim stands as written. Both outcomes are worth having; only the current one-device version
is unpublishable.

WHY NO TRAINING. This measures time per step, not accuracy — seg_step024 already has the accuracy.
Dropping the training loop drops the teacher, and the teacher checkpoint is slot-tagged to mini_mps
(teacher_E2_e60_seed42__mini_mps.pt), which is the single thing that blocks the rest of this line
from moving to CUDA. So this step can cross devices where a paired accuracy cell could not.

WIDTHS ARE READ FROM THE seg_step024 RESULT, never re-solved. Re-bisecting on a different device
could land on different integer channel counts and quietly compare different nets. If the widths file
is missing this exits rather than guessing.

MEASURED. Forward-only (deployment) and forward+backward (what seg_step024's 297s..1155s actually
were), at b1 and b32. b32 is the training batch (seg_eval.BATCH). b1 is the deployment number and is
the FRAGILE one under co-tenancy — seg_step015/021's method lesson was that contention corrupts the
fixed term, so card state is recorded alongside every result and b1 is not to be quoted from a shared
card.

Output: results/seg/seg_step026_{TAG}__{SLOT}.json
"""
from __future__ import annotations
import argparse, json, os, statistics, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

# Remote-slot escape hatch. The 5060ti's shared venv has a torchvision built against CUDA 13.0 while
# its torch is cu128, so `import torchvision` raises there — and that venv must never be modified.
# A private, matching torchvision is staged at <ROOT>/site on that box; this picks it up when the
# directory exists and is a no-op everywhere else. Nothing on the timing path actually USES
# torchvision (vgg16 is for the sliced init, fasterrcnn for the teacher; every cell here is scratch
# and there is no teacher) — the dependency is import-time only, via seg_common.
_SITE = ROOT / "site"
if _SITE.is_dir():
    sys.path.insert(0, str(_SITE))

import torch

from scripts.seg.seg_blocks import build_block_stack
from scripts.seg.seg_encoders import SegNet
from scripts.seg.seg_eval import count_macs

LEAN = ("d4", "d8", "d16")
CELLS = ["e8", "vgg", "sep", "ir", "cnx"]

parser = argparse.ArgumentParser()
parser.add_argument("--cells", nargs="+", default=CELLS)
parser.add_argument("--widths_from", default="results/seg/seg_step024_t0__mini_mps.json",
                    help="seg_step024 result; widths are READ, never re-solved (see docstring)")
parser.add_argument("--batches", type=int, nargs="+", default=[1, 32])
parser.add_argument("--iters", type=int, default=50, help="timed iterations after warmup")
parser.add_argument("--warmup", type=int, default=10)
parser.add_argument("--device", default="auto")
parser.add_argument("--student_arm", default="E8")
parser.add_argument("--res", type=int, default=128)
parser.add_argument("--k", type=int, default=2)
parser.add_argument("--c_mid", type=int, default=64)
parser.add_argument("--tag", default="t0")
args = parser.parse_args()

DEVICE = (
    torch.device("cuda") if torch.cuda.is_available()
    else torch.device("mps") if torch.backends.mps.is_available()
    else torch.device("cpu")
) if args.device == "auto" else torch.device(args.device)
SLOT = os.environ.get("SGN_SLOT", "local")
OUT = ROOT / "results" / "seg" / f"seg_step026_{args.tag}__{SLOT}.json"

wpath = ROOT / args.widths_from
if not wpath.exists():
    sys.exit(f"widths file missing: {wpath}\nrun seg_step024 first; widths must not be re-solved here")
WIDTHS = json.loads(wpath.read_text())["widths"]


def sync():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    elif DEVICE.type == "mps":
        torch.mps.synchronize()


def card_state() -> dict:
    """Co-tenancy snapshot. seg_step015's lesson: a latency number without card state is not evidence."""
    if DEVICE.type != "cuda":
        return {"device": DEVICE.type, "note": "no co-tenancy probe outside cuda"}
    try:
        q = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        procs = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10)
        return {"device": "cuda", "name": torch.cuda.get_device_name(0),
                "gpu": q.stdout.strip(), "compute_apps": procs.stdout.strip().splitlines()}
    except Exception as e:                                  # probe must never sink the measurement
        return {"device": "cuda", "probe_error": repr(e)}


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


def time_ms(net, bs: int, backward: bool) -> tuple[float, float]:
    """Median and IQR-ish spread of ms/iter. Median, not mean: a single scheduler hiccup on a shared
    card skews a mean and this number decides a paper claim."""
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

    for _ in range(args.warmup):
        one()
    sync()
    ts = []
    for _ in range(args.iters):
        t0 = time.perf_counter()
        one()
        sync()
        ts.append((time.perf_counter() - t0) * 1000)
    ts.sort()
    return statistics.median(ts), ts[int(0.9 * len(ts))] - ts[int(0.1 * len(ts))]


def main():
    order = (["e8"] if "e8" in args.cells else []) + [c for c in args.cells if c != "e8"]
    state = card_state()
    print(f"\n{'='*74}\nseg_step026 block timing  cells={order}  device={DEVICE}  slot={SLOT}\n"
          f"  widths from {args.widths_from}\n  card: {state}\n{'='*74}", flush=True)

    cells = {}
    for cell in order:
        net = build(cell)
        rec = {"width": WIDTHS.get(cell, 1.0),
               "n_params": sum(p.numel() for p in net.parameters() if p.requires_grad),
               "gmacs": round(count_macs(net, args.res) / 1e9, 4), "timing": {}}
        for bs in args.batches:
            for mode, bw in (("fwd", False), ("fwd_bwd", True)):
                med, spread = time_ms(net, bs, bw)
                rec["timing"][f"b{bs}_{mode}"] = {"ms": round(med, 3), "p90_p10": round(spread, 3)}
                print(f"  {cell:4s} b{bs:<3d} {mode:8s} {med:9.3f} ms  (p90-p10 {spread:.3f})",
                      flush=True)
        cells[cell] = rec
        del net

    base = cells.get("e8")
    print(f"\n{'cell':6s} {'width':>6s} {'GMAC':>7s} {'params':>10s}", end="")
    keys = list(next(iter(cells.values()))["timing"])
    for kk in keys:
        print(f" {kk:>16s}", end="")
    print()
    for cell, c in cells.items():
        print(f"{cell:6s} {c['width']:6.3f} {c['gmacs']:7.4f} {c['n_params']:10,}", end="")
        for kk in keys:
            ms = c["timing"][kk]["ms"]
            r = ms / base["timing"][kk]["ms"] if base else float("nan")
            c["timing"][kk]["ratio_vs_e8"] = round(r, 3)
            print(f" {ms:8.2f}/{r:5.2f}x", end="")
        print()

    if base:
        # The headline the paper needs: worst mispricing at a budget held flat to +-1%.
        for kk in keys:
            rs = [c["timing"][kk]["ratio_vs_e8"] for c in cells.values()]
            print(f"  {kk:16s} iso-GMAC spread = {max(rs)/min(rs):.2f}x "
                  f"(slowest {max(rs):.2f}x, fastest {min(rs):.2f}x)")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"step": "seg_step026", "device": str(DEVICE), "slot": SLOT,
                               "res": args.res, "iters": args.iters, "warmup": args.warmup,
                               "widths_from": args.widths_from, "card_state": state,
                               "cells": cells}, indent=2))
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()
