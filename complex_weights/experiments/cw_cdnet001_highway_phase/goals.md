# cw_cdnet001 — highway phase-conv on real CDnet2014

## Hypothesis
Phase-addition conv (complex unit-weights, multiply→phase-addition) preserves
segmentation information at iso-parameter budget on REAL data, matching the
synthetic-task result (full-phase lost only 0.78pp F). 4-bit root-of-unity
weight quantization (R=16) should stay within ~1pp of fp32 real (8× weight
compression), matching the synthetic quantization cliff finding.

## Setup
- Scene: CDnet2014 baseline/highway (frames 470–1700, 1231 labeled).
- Split: 200 random train frames, rest (~1031) test. size=128, 800 steps.
- Net: TinySegNet width=16 (~24K params). Masked BCE + masked F-measure
  (ignore GT codes 85=unknown, 170=non-ROI; shadow 50→bg).
- 3 configs: BASELINE real / FULL PHASE continuous / FULL PHASE 4-bit.

## Expected outcome
- BASELINE F ≈ 0.90+ (highway is easy scene).
- FULL PHASE cont within −1pp of baseline.
- FULL PHASE 4-bit within −1 to −2pp of baseline.

## Success criteria
- Phase-addition validated on real data if dF(cont) ≥ −1.5pp.
- Quantization validated if dF(4-bit) ≥ −2.5pp.
- Failure (large gap) → phase conv is synthetic-only artifact; investigate why
  real texture/gradients break phase coherence.
