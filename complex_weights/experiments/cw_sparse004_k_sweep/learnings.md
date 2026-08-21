# cw_sparse004 — learnings (sparsity knob k-sweep, random policy)

Real net, CDnet highway, 1600 steps, train-n 200, 4 seeds, determinism ON.
random selection policy (decided by sparse003). N=129 conv channels. F-measure.

## Results (mean ± std, 4 seeds)

| k | %N | F | ΔF vs FULL | std |
|---|---|---|---|---|
| FULL (129) | 100 | 0.9897 | — | 0.0026 |
| k=64 | 50 | 0.9904 | +0.08pp | 0.0012 |
| k=26 | 20 | 0.9882 | −0.15pp | 0.0013 |
| k=13 | 10 | 0.9878 | −0.18pp | 0.0017 |
| k=6 | 5 | 0.9830 | −0.66pp | 0.0022 |
| k=3 | 2 | 0.9793 | −1.03pp | 0.0025 |

## Verdicts

1. **Clean monotone k→F curve — CONFIRMED (n=4).** Sparse per-batch update
   degrades gracefully. Knee at **k=13 (10%)**: −0.18pp, statistically tied with
   k=26/50%. Below the knee it falls off faster: k=6 −0.66pp, k=3 −1.03pp.
2. **k=13 (10%) = carry-forward setting — DECIDED.** Smallest k within the 0.3pp
   bar of FULL. k=6 (5%) breaks it. random@k=13 bit-reproduces sparse003
   (0.9878±0.0017) → engine determinism holds across experiments.
3. **k=64 (50%) ≥ FULL (+0.08pp, within noise) — mild regularization.** Updating
   only half the channels/batch matches full backprop; std also tighter
   (0.0012 vs 0.0026). Sparse update is a light regularizer at high k.
4. **Energy relevance:** k=13 does ~10% of the per-batch weight writes /
   optimizer updates of full backprop at ~iso-accuracy — a *training-time*
   memory/energy lever (fewer gradient writes), complementary to the inference
   levers (phase-add, 4-bit). Matches the stubborn goal (memory+energy).

## Next (cw_sparse005 — the combine)

Staged plan payoff: combine random@k=13 sparse update WITH phase conv (multiply→
add). One-thing-at-a-time is done (policy, k both isolated). Now compound:
BASELINE real+full · PHASE+full · real+sparse(k13) · **PHASE+sparse(k13)**.
Question: are the two levers orthogonal (phase = signal-path change; sparse =
which params move) or do they cancel? Compounding rule: name signal paths —
phase modifies the conv forward math; sparse restricts the update set. Different
mechanisms → expect additive, but isolation ablation present in the 2x2.
