# Goals: seg_step026_block_timing

**Reason:** seg_step024's headline claim (MACs misprice iso-GMAC nets by 3.9x wall-clock) rests on mini_mps alone; replicate on CUDA to test whether the spread is kernel-launch overhead (should compress) or architectural (should hold ~4x) before it enters the paper

## Hypothesis

The spread is **kernel-launch overhead**, not arithmetic. Depthwise convs are tiny ops with a fixed
dispatch cost, and `sep`'s solved width (3.26) multiplies *how many* of them run. MACs cannot see a
per-op fixed term, so they price `sep` as free.

Context: seg_step024 held 5 encoder block families at iso-GMAC (±1%) and saw mean wall-clock per
training run span **297s → 1155s**, with `sep` — the MAC-*cheapest* block per layer — producing the
*slowest* net. `learnings/concepts/seg_block_family_iso_gmac.md` already records this CUDA
replication as required before the claim enters the paper.

## Expected outcome

Two mutually exclusive predictions, both informative — that is why the step is worth running:

- **If launch-bound:** CUDA amortises dispatch far better than MPS, so `sep`'s penalty **compresses
  markedly** (≤2× vs `e8` on fwd+bwd). The seg_step024 number is then a *device* fact, and the paper
  claim must be restated as device-dependent — the same shape as seg_step015/021's
  latency-slot-dependence lesson.
- **If architectural:** the ratio **survives at ~3–4×**. The claim stands as written and generalises
  across two very different backends, which is a stronger result than the single-device version.

MPS reference (seg_step024 s/run, ratio vs `e8`): e8 1.00×, vgg 1.48×, cnx 1.99×, ir 2.31×,
**sep 3.89×**.

## Success criteria

Not "a number goes up" — the step succeeds if it **discriminates** between the two predictions:

1. All 5 cells time cleanly at b1 and b32, fwd and fwd+bwd, on CUDA.
2. GMACs printed per cell match seg_step024's to 4dp, confirming widths were *read* from
   `results/seg/seg_step024_t0__mini_mps.json` and not re-solved — so these are the same nets.
3. `card_state` shows no co-tenant compute apps. Per seg_step015's method lesson, a b1 latency number
   from a shared card is not evidence and will be discarded rather than reported.
4. The `sep`/`e8` fwd+bwd ratio lands clearly inside one prediction or the other. A result in the
   ambiguous middle (~2.5×) gets reported as inconclusive, not spun either way.

## What this deliberately does NOT measure

No training, no accuracy — seg_step024 has those. Dropping the training loop drops the teacher, whose
checkpoint is slot-tagged `__mini_mps`; that tag is exactly what blocks paired accuracy cells from
moving to CUDA. Timing has no such constraint, so this step can cross devices where an accuracy cell
could not.

**Joules are still not measured.** Wall-clock is a proxy for energy, not energy. That gap stays open
until a card with zero co-tenants is available.
