# cw_energy002 — live-cos break-even curve

## Hypothesis
Live SFU cos (no LUT) sidesteps cw_energy001's "no cheap indexed-register LUT"
wall. Per-tap cost = E_add + E_cos/G where G = angle-adds amortized per one cos.
Sweeping G traces a curve that crosses the mul baseline at N* = E_cos/(E_mul-E_add).
Analytic N* ~ 3 (fast cos ~2pJ) to ~12 (accurate cos ~8pJ).

## What we measure
- E_cos (accurate tl.cos vs fast __nv_fast_cosf) — the one unmeasured term.
- The full pJ/tap vs G curve for both cos variants + mul baseline line.
- Empirical N* (first G beating mul) vs the analytic prediction.

## Success criteria
- Curve is monotone-decreasing in G, asymptoting to a ~2*E_add add-floor.
- Some finite G beats mul -> live-cos amortization is a real GPU lever (reopens a
  narrow path); OR no G beats mul even at G=256 -> transcendental too costly even
  amortized, live-cos also dead on GPU, matching the LUT verdict.
- Either way: E_cos pinned, N* confirmed or refuted against the model.

## Non-goal
Not a correctness test. cos(sum-of-angles) != dot product; this benches the
"G adds + 1 cos" instruction-pattern energy only.
