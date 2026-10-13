# SGNNET Experiment Queue — Historical Archive Part 7

*Archived from EXPERIMENT_QUEUE.md on 2026-09-13 (200-line rule split). Sections: continuation of part 6.*

---
*(continued from part 6)*

slicing E2's convs, so student channel j IS teacher channel j by construction. Hint =
`MSE(s_enc, t_enc[:, :128])`, β=1, zero extra params, no projection to confound it.

1. **CONFIRMED — hint = +3.67pp over logit KD** (n=10 paired seeds 42–51, sd 1.08, sem 0.34,
   t=10.77, df=9, **p<1e-5, 10/10 positive**); vs the no-KD control **+5.18pp** (sem 0.59, t=8.74).
   Largest effect in the seg line and the first to clear the ±2pp floor unaided.
2. **CONFIRMED — the student REACHES the teacher.** H1 0.2644 ±0.0056 vs teacher 0.2650, at 0.8757
   GMAC / 851,816 par: 3.7× fewer MACs, 2.6× fewer params, **zero extra student params** (the hint
   is a training-time loss term, so inference is byte-identical to S0). The 5.2pp deficit is closed,
   not halved. **This is the drone target: 1 GMAC-class student at teacher accuracy.**
3. **CONFIRMED — the hint kills the seed noise too:** sd ±0.0056 vs ±0.0121 (logit KD) / ±0.0162
   (none), 2.9× tighter. The ±2pp floor is a property of under-constrained training, not the task.
4. **CONFIRMED — no code-path confound:** H0 repro cell seed42 = 0.2181, bit-matches seg_step008 a2
   seed42 from the cached-logits path, so H1 pairs directly against the existing a2/S0 cells.
5. **HYPOTHESIS — alignment vs generic regularisation.** Discriminator = seg_step011 below.

Artifacts: `logs/seg_step010_feature_hint__mini_mps.log`,
`results/seg/seg_step010_H{0,1}_b*_seed4*|5[01]*__mini_mps.json`. Write-up:
`learnings/concepts/seg_distillation.md` (split out of `seg_coarse_heatmap.md` at the 200-line cap).

**seg_step011 hint mechanism — DONE (mini_mps, 15 cells, 4475s, failures=none).** Is the +3.67pp from *channel
alignment* (the sliced init making student channel j = teacher channel j) or is `MSE(features)` just
a generic regulariser? Arms, 5 seeds each: (a) H1 β=1 aligned [have, 10 seeds]; (b) **shuffled** —
hint against a fixed random permutation of the teacher's first 128 channels, identical statistics,
alignment destroyed; (c) β ∈ {0.25, 4} to check whether the effect is flat in β like α was.
Pre-registered: if shuffled ties H1, alignment is dead and the claim becomes "feature-MSE
regularises"; if shuffled falls back toward a2 (0.2276), alignment is the mechanism. Given the H1
sd of 0.0056, 5 seeds gives sem ≈0.25pp — enough to separate 0.2644 from 0.2276 many times over.

Result (all 15 cells, paired on seeds 42–46 vs β=1 aligned = 0.2649 ±0.0081):
1. **CONFIRMED — alignment is NOT the mechanism.** Shuffled 0.2596 ±0.0121 = **−0.53pp, sd 1.48,
   t=−0.80, 2/5 = NULL**, while shuffled−a2 = **+3.11pp** (sem 0.77, t=4.02, 5/5). Pre-registered
   "shuffled ties H1" branch fires; the seg_step010 alignment HYPOTHESIS is **falsified**. Result
   unchanged, explanation changed: matching the teacher's feature *distribution* is what constrains.
2. **CONFIRMED — flat in β over 16×.** β 0.25/1/4 = 0.2675 / 0.2649 / 0.2602, a 0.73pp spread, no
   trend. Second knobless mechanism in this line (α was the first, step008). No tuning needed.
3. **Robustness:** all four hint variants inside 0.2596–0.2675, every one +3.1–3.9pp over logit KD
   and +4.6–5.3pp over no-KD. Survives a 16× weight sweep AND deliberate target scrambling.
4. **Method:** pre-registration prevented re-reading the null as "alignment helps a little".
5. **Tooling lesson:** `--smoke_test` skips `fit()`, so it cannot validate loss-path edits — a
   `perm`/`ch_perm` name collision killed 5 cells in 17s. Verify loss changes with `--epochs 1`.
Write-up: `learnings/concepts/seg_feature_hint.md` (010+011 split out of `seg_distillation.md`).

**seg_step014 iterated distillation — DONE (mini_mps, 1 teacher run + 5 cells, failures=none).**
**CONFIRMED NULL — the hint saturates at the student's capacity; teacher quality is NOT the binding
constraint.** E7←E10+hint (teacher 0.2884) = 0.2659 ±0.0046 vs E7←E2 (teacher 0.2650) = 0.2649:
paired **+0.10pp, sd 0.59, sem 0.26, t=+0.38, 2/5** — a null. A teacher **+2.34pp better bought
+0.10pp**. Pre-registered branch (b) fires: no third round, iteration does not compound. Consequence
for the whole line: seg_step013's ≈1pp/octave is a **student-capacity law, not a supervision law** —
supervision is saturated, so **MACs are the only remaining lever at this student size**, and the
1 GMAC ceiling costs the confirmed 1.45pp. Caveat: the teacher checkpoint is E10 *seed 42* (0.2884),
E10's best seed vs its 0.2795 arm mean, so the teacher advantage was if anything overstated — which
only strengthens the null. Determinism check passed: the `--save_ckpt` run reported best_mAP=0.2884,
identical to step013's E10 seed42 cell, so the checkpoint is that exact model. Pre-registration below.

**seg_step014 pre-registration (kept for audit):** seg_step013 showed **the student beats its teacher** (E10 0.2795 vs E2 0.2650), so
the obvious question is whether that compounds: use the E10+hint student as the *teacher* for an E7
student at the fixed 0.8757G drone budget. This is the only lever identified so far that improves the
drone-budget model **without spending a single extra inference MAC** — teacher cost is training-time
only. Arms, 5 seeds: E7 student, β=1 hint, teacher = E10+hint checkpoint (0.2795); control is the
existing E7←E2 hint cells (0.2644, same seeds 42–46). Pre-registered: (a) if R2 beats 0.2644 by
≥1pp, **teacher quality is a live lever at fixed student cost** and iteration should be pushed to a
third round; (b) if it is null, **the hint saturates at the student's capacity** — supervision
quality is not the binding constraint, and seg_step013's ~1pp/octave is a *student-capacity* law
rather than a supervision law, which would make MACs the only remaining lever in this line.
Requires `--save_ckpt` (added to the driver, checkpoint save+reload validated with a real
`--epochs 1` run per the step011 lesson).

**seg_step020 — DONE (mini_mps, 10 cells, 2981s, failures=none). Literal pre-registered verdict:
branch (b). But the B clause decided it on noise — flagged for the user, NOT overturned.**
Floor (random init) bal 0.6122 / spec 0.9479. Per seed, dec05 vs dec00:
dS +0.1096 / +0.0542 / +0.1422 / +0.1419 / +0.1572 -> **mean +0.1210, sd 0.0412, t=+6.57, 5/5
positive**. dB +0.0482 / +0.0338 / -0.1303 / -0.0760 / +0.0540 -> **mean -0.0141, sd 0.0839,
t=-0.38, 3/5 positive**.
**The specialisation claim is CONFIRMED and is not marginal:** +0.121 is 2.4x the +0.05 threshold at
t=6.57 with every seed positive. **The balance clause is what fired branch (b)**, via a -0.0141
point estimate whose t is -0.38 — i.e. **indistinguishable from zero, not evidence of harm**. The
rule was written as `dB >= 0`, a sign test on a knife-edge, and a noisy null lands on the wrong side
of it half the time by construction. **That is a defect in my rule specification, found only after
seeing the data, so the rule as written STANDS and the recorded verdict is (b).** I am not
rewriting a pre-registered rule to reach the answer I now prefer. Flagged for the user to decide:
the disambiguating test is an **equivalence** check on B (is dB within a pre-set indifference band?)
rather than a sign test, which is what the clause meant — "decor must not kill a channel" — and
neither arm shows gate death (both ~0.7 balance, *above* the 0.61 random-init floor).
**Independent of the verdict, the K-channel design finding stands: training collapses
specialisation** from the 0.9479 random floor to 0.4750-0.5960 without decor, and decor holds it at
0.6232-0.7056. Two random projections start near-uncorrelated; supervision drives both channels
onto the same evidence. The penalty slows that, it does not create structure.

**seg_step020 K-channel explainability — the last open claim for anti-Hebbian decorrelation —
pre-registration retained below for audit.** Decorrelation is a **CONFIRMED NULL on mAP** (7 paired
seeds, `seg_coarse_heatmap.md`), and it was kept only on the explicit condition that *"the K-channel
explainability it was built for is measured and earns it — that is now the only open claim, and it
needs its own metric, not mAP."* This measures it. `seg_step010_feature_hint.py --arm H1` at the
frozen E7/H1 config, `--decor_lambda 0.05` vs `0.0`, seeds 42-46 paired, `--save_ckpt` with the new
`--ckpt_suffix` (the old ckpt name keyed only on arm/epochs/seed/slot, so a loss-term sweep would
have silently overwritten its own cells — fixed generally, empty default, `load_teacher()`
untouched). Analysis is offline in `scripts/seg/seg_step020_kchannel.py` so the metric can be
re-run on the same checkpoints without retraining.
**Metric, fixed before any checkpoint exists.** Per class c, over val cells the teacher marks
positive for c, using the K=2 pre-max channel logits:
- **balance** B_c = min(p, 1-p) x 2 where p = fraction of those cells whose argmax over K is
  channel 0. 1.0 = both channels used, 0.0 = one channel dead (the gate-death failure mode).
- **specialisation** S_c = 1 - |pearson(ch0, ch1)| over those cells. This is the actual claim:
  decorrelation exists to make the K channels encode *distinct* sub-patterns, so an operator can
  read "which sub-pattern fired" off the argmax. Report mean over the 4 classes, paired per seed.
- **floor control:** the same two numbers on an untrained random-init E7, so a high S is not read
  as structure when it is just noise being uncorrelated.
**Pre-registered rule:** (a) decor beats no-decor by **mean dS >= +0.05 AND t >= 2.78** (p<0.05,
df=4) **and does not reduce B** -> the mechanism earns its keep on explainability despite the mAP
null, and stays in the paper as an interpretability feature; (b) **anything else** -> decorrelation
is a **CONFIRMED NULL on both of its claims** and is dropped from the architecture. Note (b) is the
expected outcome given five prior nulls; the run exists to close the claim, not to rescue it, and
the threshold is set where it was set because an effect too small to see at n=5 is too small to sell
as an operator-facing feature.
**Floor measured BEFORE the checkpoints landed (smoke test, random-init E7, 32 val images):
balance 0.5579, spec 0.9533.** Recorded now so it cannot be claimed as hindsight. It matters for
reading the result: an untrained net is *already* 0.95 specialised, because two random projections
of the same features are near-uncorrelated by default. So there is only **0.047 of headroom above
the floor**, i.e. **less than the pre-registered +0.05 threshold** — under this metric branch (a) is
essentially unreachable *upward*. That does not invalidate the rule; it reframes what the run can
show. The informative direction is now **downward**: training normally *destroys* specialisation
(both channels converge on the same evidence), and the live question is whether decorrelation
**preserves** it. dS is still the right statistic and the rule stands as written; if both arms land
far below 0.95 the honest report is "training collapses the K channels and decor does/does not slow
it", which is a finding about the K-channel design itself, not only about the penalty.
**Dry run on the first completed pair (seed 42 only, `--tag dryrun`, run at 6/10 cells to validate
the script against real checkpoints): floor spec 0.9479, dec05 0.7056, dec00 0.5960 -> dS +0.1096,
dB +0.0482.** **NO VERDICT — n=1.** Recorded because it is exactly the downward pattern predicted
above and the prediction was logged first: training *does* collapse specialisation from the 0.95
random-init floor, and decorrelation appears to slow the collapse rather than raise S above floor.
If that holds over 5 pairs it clears the +0.05 threshold, so branch (a) is live after all — but the
seed-to-seed sd is completely unknown at n=1 and this line must not be cited until the sweep ends.
The dry run also caught a real defect: with sd=0 at n=1 the t-statistic is +inf and the script
printed a branch verdict off one seed. Fixed generally — it now refuses to name a branch below the
5 pairs the df=4 rule was registered at.

**seg_step021 — DONE (5060ti_cuda, free card, 6 arms, b1+b32). The step019 re-run. It OVERTURNS
step019's latency branch (a); the memory result stands bit-identical.** Same command, same arms,
`--tag step021_clean`, co-tenant idle at 804 MiB / **0% util** (step019 ran against 13006 MiB at
100%). Clean b1: E9 **0.376** / E7 **0.428** / E11 0.420 / E12 0.406 / E10 0.645 / E2 0.758 ms —
against step019's contaminated 2.553–3.012, so **the co-tenant inflated the fixed term ~6×, exactly
the bias direction the HYPOTHESIS tag flagged.** **E9/E7 = 0.878×, i.e. E9 is 12% FASTER than E7**,
failing the pre-registered ≥0.95× branch-(a) rule; E9's p90 (0.386) sits below E7's p10 (0.426), so
this is outside noise. Script verdict: b1 E2/E7 = 1.7708× = **48.0% of the 3.6912× MAC ratio ->
branch b, partially compute-bound**; b32 2.6236× = 71.1% -> branch b. Fit over the six clean points:
**0.129 ms/GMAC, intercept ≈0.342 ms — 80% of E7's b1 is fixed overhead** (63% on MPS). Consequences:
**"b1 flat below 1 GMAC" was an MPS measurement-resolution artifact, not a property of the ladder**,
and **step015's "E9 is Pareto-dominated by E7" does not hold on CUDA** — with E9's −1.69pp (step013)
it becomes an accuracy/latency trade that is live again for a drone at batch 1. **Memory is
bit-identical to step019** (4/12/10/12/19/27 MB), confirming the per-process claim made at the time.
Result `results/seg/seg_step015_step021_clean__5060ti_cuda.json`; write-up
`learnings/concepts/seg_latency_slot_dependence.md` (split out at the 200-line cap, with a retraction
pointer left in `seg_latency_pareto.md`). **Method lesson: a branch that fires under a known bias
pointing the same way is not evidence** — and note the b32 column was fine under contention (69% vs
71%), so contention corrupts the *fixed* term and batch-1 numbers are the fragile ones. Any future b1
timing must record card state alongside the result.

**seg_step024 encoder block family at iso-GMAC — DONE (mini_mps, 2026-08-17,
`scripts/seg/seg_step024_blocks.py --tag t0`, log `logs/seg/seg_step024_blocks_t0__mini_mps.log`,
result `results/seg/seg_step024_t0__mini_mps.json`, 15,846s).**
5 cells x 5 seeds x 60ep. First time the ENCODER BLOCK has been varied in this line — E0-E12 are
all VGG-shaped dense 3x3, an inherited constraint, never a measured choice. Blocks live in the new
`scripts/seg/seg_blocks.py`; the driver swaps `SegNet.enc` rather than adding arms, so nothing in
`seg_encoders.py` changes.
**The init confound dictates the design.** The sliced ImageNet init is worth +4.26pp (seg_step003) and
no family here can inherit it (no VGG counterpart to a 7x7 depthwise kernel), so every cell is SCRATCH
and the paired base is `e8` = the lean architecture at random init — never `lean` itself. This answers
"best family at scratch" only; a winner still needs an init found for it.
Iso-GMAC not iso-width: each family's interior width is bisected onto e8's 0.8450G, so a cheap block
is spent on width instead of banked (comparing at iso-width is E4, already a LOSS). Cells landed at
+1.1 / +0.8 / -0.9 / +0.2% of budget — the residual is integer channel quantisation, not a solver bug.
Cells: `e8` (base, ties to seg_step022), `vgg` (same dense 3x3 in this harness, differing ONLY by a
residual on the c->c repeats, so vgg-e8 isolates the skip), `sep` (w=3.26), `ir` (MobileNetV2 inverted
residual, w=0.92), `cnx` (ConvNeXt 7x7 dw + 4x MLP, w=0.40). Held fixed: reps [2,2,3], stride 8,
encoder out PINNED at 128ch so the feature hint is identical across cells, `lean` pyramid, E2 teacher,
arm H1, 60ep, seeds 42-46. Bar +1.2pp over `e8`, same as seg_step022; cheaper-and-neutral = Pareto win.

| cell | width | mean | +- | d_pp | params | GMAC | s/run | verdict |
|---|---|---|---|---|---|---|---|---|
| e8 | 1.000 | 0.2516 | .0070 | base | 731,624 | 0.8450 | 297 | BASE |
| vgg | 0.859 | 0.2562 | .0066 | +0.46 | 711,835 | 0.8546 | 441 | WIN(pareto) |
| sep | 3.261 | 0.2546 | .0115 | +0.30 | 457,383 | 0.8517 | 1155 | WIN(pareto) |
| ir | 0.919 | 0.2430 | .0063 | -0.86 | 676,476 | 0.8375 | 686 | WIN(pareto) |
| cnx | 0.402 | 0.2674 | .0082 | +1.58 | 902,554 | 0.8467 | 591 | **WIN** |

**Finding 1 — `cnx` CONFIRMED, the first outright WIN in this line since the feature hint
(seg_step010).** +1.58pp clears the pre-registered bar. It costs +23% params (902,554 vs 731,624) at
the same GMAC, so it is an accuracy end of the frontier, not a free lunch. The frontier now has two
ends at one budget: `sep` for memory (-37% params, +0.30pp) and `cnx` for accuracy (+1.58pp, +23%
