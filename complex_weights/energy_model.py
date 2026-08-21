# energy_model.py — analytical energy upside of phase-addition conv vs real conv.
#
# NOT a training run. Pure op-count x published pJ/op. Decides go/no-go on the
# energy thesis BEFORE building the Phase-2 custom kernel (README science/systems
# split): accuracy runs say nothing about energy; this bounds the ceiling.
#
# Per connection (one MAC):
#   real  conv:  y += w * x            = 1 mul + 1 accumulate-add
#   phase conv:  y += cos(theta+phi)   = 1 index-add (theta+phi, mod-R free via
#                                         integer overflow) + 1 LUT read + 1 acc-add
# So the compute trade is  mul  ->  (index-add + LUT read).
# Second, bigger lever: 4-bit phase weights -> less weight-memory moved.
#
# Energy figures: Horowitz, "Computing's Energy Problem", ISSCC 2014, 45nm.
#   fp32 mul 3.7pJ  add 0.9pJ | fp16 mul 1.1pJ add 0.4pJ
#   int32 mul 3.1pJ add 0.1pJ | int8 add 0.03pJ
#   SRAM(8KB) read ~5pJ/word | DRAM read ~640pJ/word(32b) => ~160pJ/byte, ~1.3pJ/B SRAM.
# All are 45nm; ratios (mul/add) are process-robust, absolute pJ scales down at
# smaller nodes but the RATIO is what the thesis rides on.
import argparse
import math

# pJ per op (Horowitz 2014, 45nm)
PJ = {
    "mul_fp32": 3.7, "add_fp32": 0.9,
    "mul_fp16": 1.1, "add_fp16": 0.4,
    "mul_int32": 3.1, "add_int32": 0.1, "add_int8": 0.03,
    "add_int16": 0.05,  # interpolated
}
# memory pJ per byte moved (weight fetch). Two regimes; tiny net reuses weights
# across all HxW pixels so SRAM-resident is realistic, DRAM is worst case.
MEM_PJ_PER_BYTE = {"sram": 0.65, "dram": 160.0}


def conv_shapes(width=16, size=128, in_ch=3):
    """Per-layer (ic, oc, k, out_H, out_W) for TinySegNet — derived analytically
    from models.py (kept in sync by hand; 6 phase-swappable convs + 1x1 head).
    2 downsamples (e1,e2 stride2) then 2 upsamples (bilinear x2)."""
    w, w2, s = width, width * 2, size
    layers = [
        (in_ch, w,  3, s,     s),       # e0  stride1
        (w,     w,  3, s//2,  s//2),    # e1  stride2 -> /2
        (w,     w2, 3, s//4,  s//4),    # e2  stride2 -> /4
        (w2,    w2, 3, s//4,  s//4),    # mid stride1
        (w2,    w,  3, s//2,  s//2),    # d1  after up1 x2
        (w,     w,  3, s,     s),       # d2  after up2 x2
        (w,     1,  1, s,     s),       # head 1x1
    ]
    rows = []
    for ic, oc, k, oh, ow in layers:
        rows.append({"macs": oc * ic * k * k * oh * ow,
                     "params": oc * ic * k * k,
                     "out_elems": oc * oh * ow})
    return rows


def real_energy(rows, mem="sram", dtype="fp16"):
    """Standard conv: MAC = mul+add at dtype; weights = 2 bytes (fp16) fetched once."""
    e_mac = PJ[f"mul_{dtype}"] + PJ[f"add_{dtype}"]
    bytes_per_w = 2 if dtype == "fp16" else 4
    compute = sum(r["macs"] for r in rows) * e_mac
    weight_mem = sum(r["params"] for r in rows) * bytes_per_w * MEM_PJ_PER_BYTE[mem]
    return compute, weight_mem


def phase_energy(rows, R=16, e_lut=1.0, mem="sram", idx="add_int16", acc="add_fp16"):
    """Deploy kernel: MAC = index-add + LUT read + accumulate-add.
    idx-add is integer (phase index in [0,R), overflow gives mod-R free).
    Weight = log2(R) bits/phase -> bytes = log2(R)/8."""
    e_mac = PJ[idx] + e_lut + PJ[acc]
    bits = math.log2(R)
    bytes_per_w = bits / 8.0
    compute = sum(r["macs"] for r in rows) * e_mac
    weight_mem = sum(r["params"] for r in rows) * bytes_per_w * MEM_PJ_PER_BYTE[mem]
    return compute, weight_mem


def fmt(pj):
    """pJ -> human. uJ above 1e6 pJ, else nJ."""
    return f"{pj/1e6:.2f} uJ" if pj >= 1e6 else f"{pj/1e3:.1f} nJ"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--mem", choices=["sram", "dram"], default="sram")
    args = ap.parse_args()

    rows = conv_shapes(args.width, args.size)
    tot_macs = sum(r["macs"] for r in rows)
    tot_params = sum(r["params"] for r in rows)
    print(f"TinySegNet width={args.width} size={args.size}  "
          f"convs={len(rows)}  MACs={tot_macs/1e6:.2f}M  params={tot_params}")
    print(f"memory regime: {args.mem} ({MEM_PJ_PER_BYTE[args.mem]} pJ/byte)\n")

    rc, rm = real_energy(rows, mem=args.mem)
    print(f"REAL (fp16 mul+add):  compute={fmt(rc)}  weight-mem={fmt(rm)}  "
          f"total={fmt(rc+rm)}")
    print(f"  per-MAC = {PJ['mul_fp16']+PJ['add_fp16']:.2f} pJ\n")

    print("PHASE deploy kernel — sweep precision R x LUT cost:")
    print(f"{'R':>4} {'bits':>5} {'E_LUT':>6} {'cmp':>10} {'wmem':>10} {'total':>10} "
          f"{'cmp x':>7} {'tot x':>7}")
    for R in (256, 32, 16, 8):
        for e_lut in (0.1, 1.0, 5.0):
            pc, pm = phase_energy(rows, R=R, e_lut=e_lut, mem=args.mem)
            print(f"{R:>4} {math.log2(R):>5.0f} {e_lut:>6.1f} {fmt(pc):>10} "
                  f"{fmt(pm):>10} {fmt(pc+pm):>10} "
                  f"{rc/pc:>6.2f}x {(rc+rm)/(pc+pm):>6.2f}x")
    print("\ncmp x = compute-energy win (mul->add+LUT). tot x = incl weight-mem.")
    print("Crux: compute win hinges on E_LUT; memory win is robust (4-bit weights).")


if __name__ == "__main__":
    main()
