# cw_sparse001 — learnings (sparse per-batch neuron update, isolation scout)

Real net (no phase), CDnet highway, 1600 steps, train-n 200, 2 seeds. N=129 neurons
(conv output channels). Masked F-measure.

## Results (mean ± std over 2 seeds)

| config | F | ΔF vs FULL | std |
|---|---|---|---|
| FULL (all 129) | 0.9910 | — | 0.0015 |
| k=13 (10%) roundrobin | 0.9875 | **−0.35pp** | 0.0018 |
| k=64 (50%) gradnorm | 0.9860 | −0.50pp | 0.0026 |
| k=13 (10%) gradnorm | 0.9825 | −0.84pp | 0.0003 |
| k=1 roundrobin | 0.9707 | −2.03pp | 0.0043 |
| k=1 gradnorm | 0.9656 | −2.53pp | 0.0005 |

## Verdicts

1. **Sparse per-batch update is viable — CONFIRMED (n=2).** 10% neurons/batch
   round-robin holds F within −0.35pp of full backprop at fixed step budget. Even
   k=1 (1 neuron/batch, ~12 updates each over 1600 steps) holds 97%. Graceful
   degradation with a usable knee near k≈13 (10%).

> **RETRACTED by cw_sparse002 (2026-08-17):** verdict 2 below did NOT replicate.
> Same config+seed gave different F across experiments — cudnn nondeterminism
> (~1pp drift) ≳ the policy gaps. Pooled k=13: rrobin ≈ gnorm. Policy is a WASH
> at k=13, not a rrobin win. n=2 too small under nondeterministic convs. Determinism
> now enabled in the engine. Verdict 1 (sparsity viable, ~10%/batch ≈ FULL) STANDS.

2. **roundrobin > gradnorm at EVERY k — hypothesis REFUTED (CONFIRMED n=2).** The
   guiding-philosophy hypothesis (greedy top-k by gradient norm = "minimum change
   closest to goal" should win) is FALSE here. Deterministic cyclic drip beats greedy
   at k=1 (−2.03 vs −2.53), k=13 (−0.35 vs −0.84); rrobin@10% even beats gnorm@50%
   (−0.35 vs −0.50). Selection policy dominates k.

## Why gnorm loses — HYPOTHESIS

Greedy top-k re-selects the same high-gradient channels batch after batch (early /
high-loss layers), starving low-gradient-but-necessary neurons — myopic coordinate
descent stuck in a subspace. roundrobin guarantees every neuron its turn → full
coverage of the coordinate set → converges better. **Coverage beats greed.** Adam
stale-moment caveat compounds this: repeatedly reverting then re-stepping the same
neurons accumulates stale first/second moments.

## Next

- **cw_sparse002** — de-starve gnorm: (a) gradnorm with a per-neuron staleness bonus
  (age since last update) so coverage is enforced; or (b) reset Adam moments on
  revert to remove the stale-moment confound and re-test pure gradnorm vs rrobin.
  Isolate whether gnorm's loss is starvation (coverage) or stale moments.
- Push the knee: k=6 (5%), k=3 rrobin — where does rrobin break?
- THEN combine winner (rrobin drip) with phase conv (staged plan: one thing first).
