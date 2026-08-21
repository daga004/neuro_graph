# cw_sparse002 — hybrid sampled-greedy neuron selection

## Question
sparse001 found roundrobin > gradnorm (greedy starves low-grad neurons). Does a
**random candidate pool + greedy-within-pool** recover greedy's exploitation while
buying coverage from the random draw?

## Mechanism (the ONE variable = candidate-pool size)
Fix k=13 (the 10% knee from sparse001). Each batch: draw a random pool of `pool`
neurons, take greedy top-k by grad norm within it. pool interpolates:
- pool=k=13  → pure random (no greed)
- pool=N=129 → pure gradnorm (no coverage)
- 13<pool<129 → hybrid.

## Sweep (7 configs, all k=13, real net, no phase)
FULL (anchor) · rrobin (sparse001 winner) · random (pool=13) · gnorm (pool=N) ·
sampgreedy pool=26 (2k) · pool=39 (3k) · pool=64 (~N/2). 1600 steps, 2 seeds.

## Hypotheses
1. sampgreedy at moderate pool (26–39) > pure gnorm — random pool de-starves greedy.
   If TRUE, starvation was the cause of gnorm's sparse001 loss.
2. random (pool=13) ≈ rrobin — isolates whether rrobin's win was *cyclic coverage*
   specifically or just *not being greedy*. If random ≈ rrobin, non-greed is enough.
3. Best-case: some pool beats rrobin (coverage + exploitation > pure coverage).

## Success criteria
- Clean 7/7 run (select() logic already smoke-verified on box).
- F-vs-pool curve; locate any pool that beats rrobin's −0.35pp.
- Verdict on WHY gnorm lost (starvation vs greed-itself) → picks the policy to carry
  into the phase-combination stage.
