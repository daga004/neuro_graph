# cw_sparse005 — learnings (COMBINE: phase x sparse, 2x2)

Real net vs all-6 phase (continuous), full vs random@k=13 sparse. CDnet highway,
1600 steps, train-n 200, 4 seeds, determinism ON, lr 3e-3.

## Results (mean ± std, 4 seeds)

| config | F | ΔF vs baseline | std |
|---|---|---|---|
| BASELINE real full | 0.9897 | — | 0.0026 |
| real + sparse k13 | 0.9878 | −0.18pp | 0.0017 |
| PHASE full | 0.9834 | −0.63pp | 0.0008 |
| PHASE + sparse k13 | 0.9674 | −2.22pp | 0.0027 |

## Verdict: levers do NOT compound — super-additive penalty CONFIRMED (n=4)

- Δphase alone = −0.63pp; Δsparse alone = −0.18pp → additive prediction −0.81pp
  (F≈0.9816). Actual PHASE+sparse = 0.9674 = −2.22pp.
- **Interaction term = actual − additive = −1.41pp** — ~7× the sparse-alone cost,
  far past the ±0.3pp orthogonality bar. NOT orthogonal.
- The hypothesis (different nominal signal paths → additive) is REFUTED. The
  compounding rule bites: phase + sparse co-adapt destructively.

## Why they cancel — HYPOTHESIS

Phase-conv parameters (θ) are entangled: every output = Σ cos(θ+φ) couples ALL
input phases coherently. Sparse per-batch update assumes neuron updates are
near-independent (freeze 90% of channels/batch, converge the drips). That
assumption holds for real convs (−0.18pp) but BREAKS for phase: freezing most
channels each batch prevents the coherent phase co-adaptation the net needs, so
the phase net — which already trains more delicately — is starved. Prediction:
phase net has a HIGHER k-knee than the real net (needs more update coverage).
Test in cw_sparse006 (phase-net k-sweep).

## Note

PHASE full here = −0.63pp (tighter than cdnet001's ≈−1.0pp; determinism + seeds,
std 0.0008). Iso-param preserved (23745 real / 23873 phase).

## Next (cw_sparse006)

Phase-net k-sweep: PHASE at k ∈ {13, 26, 64, full} (random). Does raising update
coverage recover phase+sparse toward additive? If phase@k=64 ≈ PHASE-full, the
co-adaptation story is CONFIRMED and the combined lever needs k≥~50% on phase.
If even k=64 stays depressed, cancellation is deeper than coverage.
