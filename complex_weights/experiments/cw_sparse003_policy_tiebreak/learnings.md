# cw_sparse003 — learnings (policy tiebreak under DETERMINISM)

Real net, CDnet highway, 1600 steps, train-n 200, **4 seeds**, k=13 fixed.
cudnn.deterministic + use_deterministic_algorithms ON → bit-reproducible per
(seed,config). seed0 rrobin=0.9810 bit-matches the manual full run. F-measure.

## Results (mean ± std, 4 seeds)

| config | F | ΔF vs FULL | std |
|---|---|---|---|
| FULL (129) | 0.9897 | — | 0.0026 |
| k=13 random | 0.9878 | −0.18pp | 0.0017 |
| k=13 sg pool=39 | 0.9872 | −0.24pp | 0.0019 |
| k=13 rrobin | 0.9858 | −0.38pp | 0.0030 |
| k=13 gnorm | 0.9847 | −0.50pp | 0.0026 |

## Verdicts

1. **Policy is a WASH at k=13 — CONFIRMED (n=4, determinism ON).** Spread
   random→gnorm = 0.31pp; every pairwise gap ≲ 2×std. No policy clears the
   pre-registered >0.5pp bar. The sparse001 "roundrobin > gradnorm" headline is
   dead a second time (rrobin only 3rd here). Coverage-vs-greed distinction does
   not survive at 10% neurons/batch.
2. **Carry `random` forward — DECIDED.** Nominally best AND simplest AND lowest
   std (0.0017). Stop tuning selection policy; it is second-order below noise.
3. **gnorm nominally worst** (−0.50pp), consistent with the greedy-starvation
   direction, but magnitude is within noise → stays HYPOTHESIS, not CONFIRMED.
4. **Sparsity mechanism robust:** update ~10% neurons/batch costs only −0.18pp
   (random) vs full backprop at fixed step budget.

## Infra (cost 2 false-"done" runs — id14, id16)

tm runs `cd <work_dir> && <py> <script_path>` with script_path relative to
project_dir → the script must exist at that SAME relative path on the box, and
self-locate the engine via `sys.path.insert(0, <two dirs up>)` (python's
sys.path[0] is the script dir, not work_dir). tm falsely marks such crashes
"done"; local run.log is empty (output tees to remote
`<work_dir>/logs/<step>__<slot>.log`). Verify the remote log on fast finishes.
Details in FINDINGS.md.

## Next (cw_sparse004)

- **k-sweep with random policy**, determinism ON, 4 seeds: FULL vs random at
  k ∈ {3, 6, 13, 26, 64} (≈2%, 5%, 10%, 20%, 50% of N=129). Map the sparsity
  Pareto knee — how few neurons/batch before F craters?
- THEN combine winner (random @ chosen k) with phase conv (staged plan: one
  thing at a time first, then compound).
