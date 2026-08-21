# RESULTS (3 seeds, highway 128px, 800 steps)
| Config | F | dF |
|---|---|---|
| BASELINE real | 0.9906 +/-0.0004 | — |
| PHASE cont    | 0.9794 +/-0.0018 | -0.0112 |
| R=16 hard     | 0.6587 +/-0.2977 | -0.3319 |
| R=16 anneal   | 0.6783 +/-0.3331 | -0.3123 |
| R=8  hard     | 0.6402 +/-0.3723 | -0.3503 |
| R=8  anneal   | 0.4619 +/-0.3157 | -0.5287 |

## Verdict — geometric R-annealing FALSIFIED (this schedule)
- Anneal ~ hard at R=16 (+2pp, within noise); anneal WORSE at R=8. No rescue.
- Variance still enormous (std 0.30-0.37) -> bimodal per-seed collapse (some
  seeds ~0.9, some ~0.15). Not a clean capacity cliff (would be low-variance
  monotonic), not fixed by gradual root-tightening either.
- Points to seed/init-dependent optimization death under STE quantization.
- PHASE cont replicated again (-1.12pp) — core claim rock solid across 3 runs.
- Next cw_cdnet004: lower LR for STE path (3e-3 likely too hot) + more seeds to
  test if LR is the trainability knob. If still bimodal -> park quant as fragile
  future-work; core energy claim does not depend on it.

---

# cw_cdnet003 — R-annealing: trainability vs capacity for phase quantization

## Hypothesis
cw_cdnet002 showed root-of-unity quantization collapse is a TRAINABILITY
failure (high seed variance, non-monotonic in bits), not a capacity cliff.
If true, geometric R-annealing (train near-continuous R0=256, tighten to target
R over the schedule, hard-lock at end) should recover F close to continuous at
the SAME target R that hard STE craters. If anneal does NOT help, capacity is
the real limit.

## Setup
- CDnet2014 highway, 128px, 200 train/1031 test, 800 steps, 3 seeds.
- 6 configs: BASELINE, PHASE cont, R=16 hard, R=16 anneal, R=8 hard, R=8 anneal.
- Anneal: n_roots = round(256*(target/256)^(step/(steps-1))), floored at target.

## Expected outcome
- R=16 anneal >> R=16 hard (recover to within ~2-3pp of continuous).
- Variance drops sharply vs hard (stable across seeds).

## Success criteria
- Trainability CONFIRMED if anneal dF improves >= +10pp over hard at same R AND
  std shrinks. Then 4-bit phase weights are viable with proper QAT schedule ->
  supports precision-as-hyperparameter thesis + 8x weight compression claim.
- If anneal ~ hard -> capacity cliff; quantization thesis needs rethink (STALE).
