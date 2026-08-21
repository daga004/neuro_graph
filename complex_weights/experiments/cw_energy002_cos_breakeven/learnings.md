# cw_energy002 — learnings (live-cos break-even curve)

5060ti, direct ssh (exclusive GPU, idle 13.4W subtracted). M=2^20, K=256,
200 iters. Kernel: sum G int angle-adds, then ONE cos, repeat K/G. Sweep G,
accurate `tl.cos` vs fast `__nv_fast_cosf`. pJ/tap = dyn_J/(M*K*iters).

## Results (pJ/tap)

| G | cos-accurate | cos-fast |
|---|---|---|
| 1 | 6440 | 5381 |
| 2 | 5616 | 5506 |
| 4 | 4975 | 5111 |
| **8** | **4413 (min)** | **4551 (min)** |
| 16 | 4416 | 5021 |
| 32 | 4662 | 5145 |
| 64 | 5976 | 6098 |
| 128 | 6172 | 6335 |
| 256 | 6235 | 6337 |

mul (cuda-core fp16 mul+acc) baseline = **1509.8 pJ/tap**.

## Verdicts

1. **No break-even at any G — live-cos loses on GPU.** Best case G=8 = 4413 pJ/tap
   = **2.9x the mul baseline**. With cw_energy001 (one-hot LUT 4.2x costlier),
   BOTH GPU realizations of phase-addition are now measured losers. CONFIRMED.
2. **Break-even model REFUTED as a GPU description.** Predicted per-tap =
   E_add + E_cos/G, monotone-decreasing to a 2*E_add floor. Actual curve is
   **U-shaped**: amortization helps G=1->8, then RISES G>=16. Mechanism: the
   "adds" are not free here — each is 2 HBM loads (memory-bound) on a serial
   angle-sum dependency chain, and large G shrinks the outer K/G loop -> kills
   ILP. Optimal G~8; the analytic add-floor is never approached. (The clean
   N*=E_cos/(E_mul-E_add) formula holds only where adds are register-cheap and
   independent — i.e. NOT a memory-bound GPU conv.)
3. **Lower-precision cos does NOT rescue it.** fast_cosf ~= accurate (5381 vs
   6440 @ G=1; near-equal at mid-G). Low precision cuts operand bytes, not the
   SFU transcendental. Refutes the "cheap low-precision cos" hope directly.
4. **Caveat (unchanged):** memory-bound regime (mul=1510 not 1.1pJ ALU). Honest
   RELATIVE comparison of GPU-realizable paths; does not pin ASIC costs. For a
   memory-bound real conv layer (loads activations) this regime is arguably
   representative, though.

## Reframe answers (user)

- "cos at lower precision?" -> no gain; fast~=accurate, both ~3x over mul.
- "more accuracy at iso-energy (bigger receptive field)?" -> does NOT unlock on
  GPU: per-MAC energy does not drop (phase 3-4x COSTLIER every path), so no
  energy surplus to spend on more MACs. The iso-energy-more-accuracy objective
  survives ONLY on LUT-native hardware (FPGA BRAM / ASIC), where the LUT read is
  ~free and you'd use the LUT (never live cos).

## Decision
Energy branch closed on GPU on BOTH axes (LUT read + live cos, amortized).
No further GPU energy experiment warranted. The only open path is a hardware
build (FPGA/ASIC) — outside this box. Standing complex_weights wins remain
accuracy (-1pp iso-param) and 4-bit quant (-4.5pp); neither needs the energy claim.
