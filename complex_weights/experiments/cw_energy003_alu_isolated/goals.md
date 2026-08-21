# cw_energy003 — compute-bound ALU-isolated op energy

## Hypothesis
Every prior energy bench (cw_energy001/002, microbench) was MEMORY-bound: 1 op
per 2 HBM loads → measured bandwidth, not the add-vs-mul ALU trade. Isolate the
ALU by keeping operands in registers, reused REUSE times, NO loads in the hot
loop → arithmetic intensity → ∞ → compute-bound. Test two structural claims:
1. **FMA ≈ ADD** — `acc+=a*b` is one fused instruction ≈ `acc+=a`, so deleting
   the multiply on GPU saves ZERO compute energy (nothing to reclaim).
2. **L1 ≥ MAC** — AdderNet's `|a-b|` = sub+abs+add (2–3 instr) > one FMA, so
   "multiply-free" is COSTLIER on GPU; its published win is an ASIC gate claim.

## What we measure
pJ/op for MAC(FMA) / ADD / L1(AdderNet) / SHIFT(mul-by-2^k), idle-subtracted,
compute-bound. Ratio to MAC.

## Success criteria
Either direction is informative. Confirming FMA≈ADD and L1≥MAC closes the
"replace mul with add for energy" thesis on GPU structurally (not just for phase).

## Non-goal
Not correctness. Pure instruction-pattern energy microbench.
