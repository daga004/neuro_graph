# cw_sparse002 — learnings (hybrid sampled-greedy)

Real net, CDnet highway, 1600 steps, train-n 200, 2 seeds, k=13 fixed, vary pool.

## Results (mean ± std, 2 seeds)

| config | F | ΔF vs FULL | std |
|---|---|---|---|
| FULL (129) | 0.9912 | — | 0.0007 |
| sg pool=39 | 0.9869 | −0.43pp | 0.0024 |
| random (pool=13) | 0.9861 | −0.51pp | 0.0015 |
| gnorm (pool=N) | 0.9858 | −0.53pp | 0.0009 |
| sg pool=64 | 0.9856 | −0.56pp | 0.0018 |
| rrobin | 0.9792 | −1.20pp | 0.0079 |
| sg pool=26 | 0.9629 | −2.83pp | 0.0168 |

## Headline: sparse001's "roundrobin > gradnorm" DID NOT REPLICATE — it was noise.

Same config+seed gave different F across the two experiments (rrobin seed0:
0.9713 here vs 0.9893 in sparse001). Cause = **cudnn nondeterminism** (conv
backward atomics, ~1pp run-to-run drift). At k=13 that noise (~0.7pp) ≳ the
policy gaps. Pooled over both experiments, k=13: rrobin 0.9834 ≈ gnorm 0.9842.

## Verdicts

1. **Selection policy is ~a WASH at k=13 — CORRECTED.** random ≈ gnorm ≈
   sampgreedy(39/64), all within noise. The coverage-vs-greed distinction
   dissolves at this k; what matters is just updating ~10% neurons/batch. The
   sparse001 greedy-starvation story is UNSUPPORTED (noise, n=2).
2. **Hybrid sampgreedy gives no clear win** over plain random/gnorm. Small pool
   (26) is actively UNSTABLE (std 0.017; one seed craters to 0.9461) — narrow
   greedy-in-pool amplifies bad draws. Not worth it.
3. Robust result = the **sparsity mechanism** (update ~10%/batch ≈ FULL−0.5pp),
   not the policy. Policy is second-order and below the n=2 noise floor.

## Method fixes applied

- cdnet_runner.py now sets cudnn.deterministic + use_deterministic_algorithms →
  bit-reproducibility per (seed, config). Restores the reproducibility mandate AND
  makes sub-1pp policy comparisons trustworthy. (This engine change is why
  sparse003 numbers will not bit-match sparse001/002 — those ran nondeterministic.)

## Next (cw_sparse003)

- Determinism ON + 4 seeds, k=13, policies {random, gnorm, sg pool=39}: confirm
  policy is a wash cleanly (or find a real >noise gap). Cheap tiebreak.
- If wash CONFIRMED: carry SIMPLEST policy (random) forward; stop tuning policy.
- Then push the sparsity knob (k sweep 5–20%) and combine winner with phase conv.
