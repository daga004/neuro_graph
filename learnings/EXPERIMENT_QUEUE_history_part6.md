# SGNNET Experiment Queue — Historical Archive Part 6

*Archived from EXPERIMENT_QUEUE.md on 2026-09-13 (200-line rule split). Sections: continuation of part 5.*

---
*(continued from part 5)*

`model_glam_merge.py`, `scripts/glam/glam_step008_merge_t0.py`.

**glam_step009 GAP-gate rung — DONE (T0 3-seed, CONFIRMED, 2026-08-14). Residual-gate law REFUTED.**
FgSegNet_v2's `x*(1+GAP(shallow))` on the LOC head. S0 control 64.14 ±0.24 (reproduces step007 LOC d8
64.12 exactly); S1 residual unbounded 62.73 (−1.41); S2 S1+learned scale 62.81 (−1.33); S3 bounded
`sigmoid(GAP)`, no residual, 64.28 (+0.14, noise). S1/S3 both +0 params → no capacity confound.
**Boundedness is the surviving ingredient; the residual wrapper does NOT rescue an unbounded gate.**
`scripts/glam/glam_step009_gap_gate_t0.py`, `results/glam/glam_step009_*.json`.

**glam_step010 CReLU/RReLU rung — DONE (T0 3-seed, CONFIRMED, 2026-08-14). All 4 arms KILLED.**
Sign-phase rank-doubling at iso-param (readout dominates, so CReLU d_out=k costs ReLU d_out=2k — both
ReLU points already measured in step007). CReLU d4 63.25 vs ReLU d8 64.12 (−0.87); CReLU d8 64.81 vs
ReLU d16 66.27 (−1.46); MIX d8 64.57 (−1.70); RReLU 64.15 ≈ leaky 64.21 (inert) but `zero_frac` 0.000
vs plain-ReLU 0.398–0.41 → **pure energy loss**. CReLU's `zero_frac=0.500` sits on 2× activations →
absolute nonzeros unchanged, no energy win either. `scripts/glam/glam_step010_crelu_t0.py`.

**glam generality/novelty measurement — DONE (T0, 2026-08-17). Readout add-on DEMOTED; LOC backbone GENERAL.**
User asked: is weight-RReLU a general discovery or overfit? Two-axis falsification, both fire.
(A) novelty vs pruning (Imagenette C=10 R1 s0.9 T0 3-seed): one-shot prune 92.98 / hard-mask+STE 96.77 / ours-anneal
96.62. Ours beats naive prune +3.6pp (≠plain pruning) BUT hard-from-start ties ours → **anneal INERT**, reduces to
known straight-through/LTP pruning. (B) C-over-param confound (T0 seed42): s0.9 Δ = −0.22(Imagenette C10) / −1.79
(CIFAR10 C10) / **−5.78pp (CIFAR100 C100)** → free-compress was rank-≤C over-param harvesting, C-FRAGILE.
Resolving control — LOC vs param-matched plain Linear(25088,C): Imagenette 96.97 vs 97.02 @5.3× / CIFAR10 85.60 vs
86.86 @5.3× / CIFAR100 63.97 vs 65.33 @6.0× → **locality+merge = STABLE 5–6× param cut at ≤1.4pp across C=10..100**
incl. rank-loaded C=100 where the add-on collapsed. VERDICT: general win = the BACKBONE, not the readout trick.
T1 3-seed CIFAR100 CONFIRMED: LOC 63.70 ±0.15 vs plain Linear 65.78 ±0.17 = **−2.08pp @ 6.0× param cut**. Param
FACTOR C-stable (~5–6×); accuracy COST scales with difficulty (≈0pp Imagenette → −2.08pp CIFAR100). Genuine Pareto
tradeoff, not free on hard tasks.

**responsibility→params (the /goal) — DONE (T1 A/B + T0 all-4-candidates, 2026-08-17). CONFIRMED, split verdict.**
T1 5-ordering (75ep/50%) HOLDS split, sharper: A Δrdout −0.10→−5.97pp; B param× 3.44→6.03 (k-indep arithmetic) but acc-cost grows −0.10→−2.20pp@k100 = Pareto tradeoff. **All 4 top candidates swept vs k — only A tracks responsibility.** (C) activation RReLU→hard-ReLU (5-ord T0): hard-ReLU infer accuracy-FREE (Δact +0.00→−0.34pp), zero_frac 0.27–0.47 ≤ ~0.50 plain-ReLU baseline & flat in k → responsibility-INDEPENDENT free hardness, no energy lever; data `ktraj_t0act_seed{0..4}`. (D) ΔW-proj graph (5-ord T0): param-free base=CHANCE (≈1/k), ΔW-proj mandatory (+31→+59pp non-monotonic peak k10), body params k-fixed ~33K; DW 33.9%@k100 ≪ LOC 63% ≪ Linear 65% → makes graph work but backbone B stronger; data `ktraj_t0dw_seed{0..4}`. Scripts `scratchpad/ktraj.py` (--mode full/act), `scratchpad/ktraj_dw.py`.
User: is param-collapse driven by model responsibility (# classes k), not dataset? "Collapsing responsibility collapses
params — fair? test both approaches." Random k-class CIFAR100 subsets, features fixed, only k varies; nested-ordering
trajectory (`scratchpad/ktraj.py`, 5 random class permutations, cumulative k=2,5,10,20,40,70,100) removes per-draw
variance. **(A) readout weight-sparsity IS responsibility-driven:** Δrdout(s0.9) −0.70pp(k=2)→−5.42pp(k=100); free
readout compression = rank-≤k over-param headroom shrinking as k grows → FAIR for A. **(B) LOC backbone is
responsibility-INDEPENDENT:** Δbb≈0 at every k (−0.40..+0.31 noise); param× 3.4→6.0 = arithmetic feature-dim ratio
25088/4096≈6.1, not k. A collapses class-dim (responsibility-coupled, C-fragile); B collapses feature-dim (free, ~0
cost, general win). Data `results/glam/ktraj_t0_seed{0..4}__*.json`. See concept glam_readout_sparsity_generality.md.
Concept `learnings/concepts/glam_readout_sparsity_generality.md`; baseline `scratchpad/linprobe.py`.

**glam_step010b weight-RReLU on WEIGHTS rung — DONE (T2 3-seed paper-bound, CONFIRMED, 2026-08-15). WINNER (regime-specific; see generality above).**
T2 (150ep/100%): R0 dense reproduces champion EXACTLY 97.68 ±0.04 (97.63/97.71/97.71); R1 det s0.9
**97.39 ±0.08 (−0.29pp) @ 10,506 eff-par = 4.5× readout compress** (0.0396%→0.0088% FC), real zeros;
R2 rand 97.42 ±0.15 ties R1 → randomization neutral, killed on parsimony. Paper-bound deliverable.
T1 detail below:
Distinct from step010 (RReLU on *activations*, killed): this gates the LOC champion's param-dominant readout
`Linear(4096,10)` weights by a train-soft / infer-HARD randomized-leaky magnitude threshold (`src/sgnnet/weight_leaky.py`,
`LeakyPrunedLinear`). Global magnitude quantile at sparsity s; train `w_eff=w·gate`, gate=1 above τ else leaky α
(log-anneal 1→1e-3, STE); infer gate=hard {0,1} → **real zeros**. R0 dense 97.16 ±0.14 / 47,370 par.
**Winner R1 det s0.9: 96.94 ±0.06 (−0.22pp, inside noise) @ 10,506 eff-par = 4.5× readout compress**, 0.0396%→0.0088% FC.
Break-point = s0.9 (monotonic knee): s0.95 −0.73pp, s0.97 −1.18pp — ≤0.5pp budget holds only at 0.9.
**Randomization DEAD**: R1(det) ties-or-beats R2(rand) at every s (T0's n=1 rand edge was noise) → kill R2 arm.
Infer-hard leg (the novel, previously-unvalidated leg) VALIDATED for the first time. Contrast: magnitude-sparsity
holds where low-rank readout crashed (step008 ro32=0.558) → sparsity beats low-rank for the C=10-bound readout.
`scripts/glam/glam_step010_weight_rrelu_t0.py`, `results/glam/glam_step010_*_t1_seed*__mini_mps.json`.

**seg_step001 coarse heat-map baseline — DONE (T0 single seed 42, mini_mps, 2026-08-14).**
Drone reframe: detection → coarse segmentation, 128px in / 16×16 out, C=4 × K=2, ceiling 1 GMAC/frame.
Teacher-distilled (cached fasterrcnn, 2000/500). B0 baseline mAP 0.2084 / 7,226,312 par / **4.898 GMAC**;
B1 +anti-Hebbian decor λ=0.05 mAP **0.2200 (+1.16pp at IDENTICAL params & MACs)**, up on all 4 classes —
looked like the first non-null decorrelation result ever — **SETTLED by seg_step006: NULL. That
+1.16pp was one seed inside a ±2pp noise floor; 7 paired seeds give mean +0.80pp (mps-only +0.32pp).
See the seg_step006 DONE block.** B2 no M_FPM 0.2022 (−0.62pp) but −1.32M par / −0.34 GMAC and **beats B0 on
person/vehicle/animal**, loses only on the `object` catch-all → pyramid likely not earning its 7%
(HYPOTHESIS). **CONFIRMED (measured by forward hook): all arms 4.6–4.9 GMAC ≈ 5× over the drone ceiling;
head is free (16K par, ~4 MMAC) → 100% of the cut must come from the encoder.** Infra CONFIRMED:
`fasterrcnn_mobilenet_v3_large_fpn` HANGS on MPS (0% CPU, no error) → `--teacher_device cpu`.
`scripts/seg/seg_step001_coarse_heatmap.py`, `concepts/seg_coarse_heatmap.md`.

**seg_step002 encoder FLOP levers — DONE (T0, 3 seeds 42/43/44, mini_mps, 2026-08-14).** 6 arms, one
orthogonal lever each, all ending at stride 8 so the head is untouched; 18 cells, no failures.
E0 VGG b1–4 **pretrained** 4.898 G / 7.23 M / **0.2378 ±0.0155** (pretrained ref) · E1 same shape
**random init** 4.898 G / 8.96 M / **0.1439 ±0.0049** (scratch ref) · E2 drop block4 3.232 G / 2.20 M /
0.2349 ±0.0066 · E3 width 0.5× 1.331 G / 2.63 M / 0.1467 ±0.0085 · E4 separable **0.896 G** / 2.20 M /
0.1343 ±0.0142 · E5 stride-2 stem 2.611 G / 8.96 M / 0.1477 ±0.0106. Scratch arms read vs **E1 only**
(pretrained weights exist only for unmodified VGG shapes). **CONFIRMED: ImageNet init = +9.4pp (~6σ),
10–30× any architecture lever → the drone budget is initialisation-limited, not FLOP-limited.**
**CONFIRMED: block4 is dead weight at 16×16** (−0.29pp for −34% MACs / −70% par / −22% wall-time).
**CONFIRMED: width 4× over-provisioned** (E3 +0.28pp at 3.7× fewer MACs). **CONFIRMED: all three cheap
levers ~free — E4 alone is under the 1 GMAC ceiling.** Noise floor: pretrained/frozen arm ±1.55pp (the
noisy one), scratch ±0.49–1.42pp → future pretrained levers need >~3pp. Caveat: scratch arms peak at
ep16–20 = **epoch-limited, so every scratch number is a lower bound**. Next = seg_step003, distil E2
(pretrained) into an E3/E4-shaped student — the step605 K=1 soft-KD move; architecture is solved, init
is not. `scripts/seg/seg_encoders.py`, `scripts/seg/seg_step002_encoder_flops.py`.

**seg_step003 sliced pretrained init — DONE (T0, 3 seeds, mini_mps, 6 cells, 437s, no failures,
2026-08-14).** Distillation was the planned way to hand a cheap architecture the +9.4pp init; **slicing is
cheaper** — copy the first `width` fraction of every pretrained VGG conv's output filters (and matching
input channels of the next conv). Filter order in VGG is arbitrary → "first k" is unbiased, not selection.
No teacher pass, no extra loss, no extra training: init only. E3 width 0.5× random init 1.331 G / 2.63 M /
0.1467 ±0.0085 · **E6 width 0.5× sliced init 1.331 G / 2.63 M / 0.1893 ±0.0103** · **E7 = E6 + drop block4
0.876 G / 0.85 M / 0.1920 ±0.0085**. **CONFIRMED: slicing buys +4.26pp (~4σ) at byte-identical params,
MACs and wall-time** — E6 is shape-identical to E3, the *only* variable is the init; recovers ~45% of the
9.4pp gap free, and is the first mechanism in this line that buys accuracy without buying compute.
**CONFIRMED: the two free levers compound cleanly on top of it** — E7 matches E6 (+0.27pp, inside noise) at
1.5× fewer MACs / 3.1× fewer params, despite both levers sharing the encoder signal path (Compounding Rule
risk did not materialise). **Standing Pareto: E0 ref 4.898 G / 7.23 M / 0.2378 vs E7 0.876 G (5.6× less) /
0.85 M (8.5× less) / 0.1920 (−4.6pp) — under the 1 GMAC drone ceiling.** The −4.6pp is an **upper bound**:
E7 peaks at ep16–19, still improving at the 20-ep budget end, while pretrained arms peak ep10–14. Next =
seg_step004 (1) 60-ep budget rerun of E7/E2 — cheapest, must precede any ceiling claim; (2) distil E2→E7
only if a real gap survives; (3) slice-ratio sweep width 0.25/0.75. Same script, `--arm E6/E7`.

**seg_step004 60-epoch budget rerun — DONE (T0, E7+E2 × 3 seeds, mini_mps, 6 cells, 1494s, no
failures, 2026-08-14).** Every step002/003 arm peaked at the 20-ep budget end, so the E7 gap was an
upper bound. E2 0.2349 ±0.0066 → **0.2597 ±0.0037** (+2.48pp) · E7 0.1920 ±0.0085 → **0.2079 ±0.0122**
(+1.59pp). **CONFIRMED: the epoch-limit caveat is resolved and did not favour the cheap arm** — both
arms now peak ep20–29, well inside the 60-ep budget, and the E2−E7 gap **widens 4.29pp → 5.18pp**.
E7's deficit is real init/capacity loss, not a budget artifact. Promotes distillation from
conditional to next experiment; also upgrades the teacher (E2 @60ep 0.2597 > E0 ref 0.2378 @20ep).
Next = distil E2→E7.

**seg_step005 slot control — DONE (2026-08-14). RETRACTION: my earlier "CONFIRMED: SLOT IS A
VARIABLE" tag was wrong and rested on n=1 pair (B0 s42: 0.2084 mps vs 0.2304 cpu, +2.20pp).** With
all three pairs the B0 cpu−mps deltas are **+2.20 / −1.90 / +1.19 (mean +0.50pp, mixed signs)** —
no systematic slot effect. The perfect mps/cpu separation of seg_step001's cells was coincidence at
n=3 unpaired. Cross-slot comparison remains bad practice but does not by itself void prior results.
`logs/seg_step005_device__mini_cpu.log`.

**seg_step006 paired decorrelation — DONE (2026-08-14, 8 cells, 1047s, mini_mps, failures=none).**
Two CONFIRMED results, both method-level:

1. **Anti-Hebbian decorrelation is a NULL on mAP (7 paired seeds).** Paired B1−B0, same slot/seed:
   mps +1.16 / −1.41 / +1.58 / −0.24 / +0.49 (s42–s46), cpu +3.21 / +0.78. **Mean +0.80pp over 7
   pairs (5/7 positive); mps-only mean +0.32pp over 5** — inside the noise floor below. Matches
   every prior test (A4b ≈ A4, step003 S2 −0.30pp). Keep only if the K-channel *explainability* it
   was built for is measured and earns it; that needs its own metric, not mAP.
2. **The run-to-run noise floor on this task is ~±2pp.** B0 mini_mps, 5 seeds: 0.2084 / 0.2616 /
   0.2302 / 0.2206 / 0.2424 = **0.2326 ±0.0203**. Every 3-seed bar earlier in this line understates
   noise. Sliced-init (+4.26pp) is ~2σ and survives; **no delta under ~2pp is readable at n=3.**
   Budget ≥5 seeds for all future seg cells. Method lesson: do not stamp CONFIRMED on n=1.

`logs/seg_step006_decor_paired__mini_mps.log`, `results/seg/seg_step001_B{0,1}_t0pair_seed4*__mini_mps.json`.

**seg_step007 E2→E7 soft-KD distillation — DONE (2026-08-14, 10 cells, 2097s, mini_mps, failures=none).**
Teacher E2 @60ep cached once (0.2650), students S1 (KD) / S0 (control) × seeds 42–46, α=0.5 T=2.0,
sigmoid-KD (multi-label head). Student = **0.8757 GMAC / 851,816 par — inside the 1 GMAC drone ceiling**.

1. **HYPOTHESIS — soft-KD is worth ~+1.7pp, NOT confirmed.** S1 0.2307 ±0.0151 vs S0 0.2141 ±0.0136;
   paired **+2.99 / +2.98 / +2.71 / +1.09 / −1.44 → mean +1.67 ±1.91pp**. The spread is the full ±2pp
   floor and one pair is negative. Settling it needs ~15 seeds or a bigger mechanism (higher α,
   feature-level term, stronger teacher). Gap to teacher remains −3.4pp.
2. **Method (second floor confirmation):** at n=3 this read as a clean +2.9pp; the last two seeds
   dropped it to +1.67 ±1.91. **Do not read a seg delta before all seeds are in.**
3. **CONFIRMED — new script is not a confound.** Cached teacher reproduces seg_step004 E2 s42 exactly
   and all three overlapping S0 controls bit-match their seg_step004 E7 twins (same mAP + best_ep).

`logs/seg_step007_distill__mini_mps.log`, `results/seg/seg_step007_S{0,1}_t0kd_seed4*__mini_mps.json`.

**seg_step008 KD strength sweep — DONE (2026-08-14, 10 cells, 1819s, mini_mps, failures=none).**
Same script, α ∈ {2.0, 8.0} × seeds 42–46, compared against the seg_step007 S0 controls (α=0 arm).

| α | student mAP (5 seeds) | paired vs same-seed S0 |
|---|---|---|
| 0.5 (step007) | 0.2307 ±0.0151 | +1.67 ±1.91 |
| 2.0 | 0.2285 ±0.0134 | +1.44 ±1.74 |
| 8.0 | 0.2292 ±0.0066 | +1.51 ±1.59 |
| 0 (S0 control) | 0.2141 ±0.0136 | — |

1. **CONFIRMED — the KD effect is FLAT in α over a 16× range.** 0.5 / 2.0 / 8.0 give +1.67 / +1.44 /
   +1.51pp, indistinguishable. The three arms are therefore *replicates*, not a sweep, and the
   "turn KD up until it clears the floor" plan is dead — there is no strength knob to turn.
2. **CONFIRMED — the noise is SEED-level, not run-level.** Seed 42 is good for KD at every α
   (+2.99/+2.21/+3.96), seed 46 bad at every α (−1.44/+0.37/−0.16). Averaging the 3 α replicates
   within a seed does not shrink the spread. **Only more seeds can settle a seg delta**; re-running
   the same seed is wasted compute. This sharpens seg_step006's ±2pp floor into a mechanism.
3. **HYPOTHESIS — soft-KD is worth ~+1.5pp.** Pooled 15 paired deltas: mean +1.54pp, 12/15 positive.
   Controls are shared across arms, so the honest n is 5: per-seed means +3.05 / +2.73 / +0.94 /
   +1.38 / −0.41 = **+1.54 ±1.41pp, t=2.45, df=4, p≈0.07**. Positive, not yet significant.

`logs/seg_step008_kd_alpha__mini_mps.log`, `results/seg/seg_step007_S1_a{2,8}_seed4*__mini_mps.json`.

**seg_step009 KD seed extension — DONE (mini_mps, 10 cells, 1798s, failures=none).** S1 α=2.0 + S0
controls, seeds 47–51, pooled with 42–46 for n=10 paired. Pre-registered prediction ("sem ~0.6pp →
p≈0.03") **met exactly**: sem 0.58, p≈0.029.

1. **CONFIRMED — soft-KD = +1.51pp.** Paired deltas +2.21 / +3.20 / −1.05 / +2.49 / +0.37 / +3.51 /
   +1.71 / −1.48 / +3.60 / +0.55; sd 1.84, sem 0.58, t=2.60, df=9, **p≈0.029**, 8/10 positive.
   S1 0.2276 ±0.0121 vs S0 0.2125 ±0.0162. Resolves the step007/008 HYPOTHESIS tags (both point
   estimates agree within 0.2pp). First significant effect in the seg line.
2. Cost of a +1.5pp claim on this task = 30 student cells (~95 min). Price of admission for every
   future seg lever of this size.
3. Pareto unchanged: 0.8757 GMAC / 851,816 par (inside 1 GMAC drone ceiling) at 0.2276 vs teacher
   3.2324 G / 2,195,656 par at 0.2650. KD recovers 1.5 of the 5.2pp deficit — halves, not closes.

`logs/seg_step009_kd_seeds__mini_mps.log`, `results/seg/seg_step007_S{0,1}_*_seed4[7-9]|5[01]*.json`.

**seg_step010 feature hint — DONE (mini_mps, 11 cells, 2979s, failures=none).** α is flat (step008),
so the logit channel is saturated; next orthogonal channel is the *features*. FitNets normally needs
a learned projection (student 128ch vs teacher 256ch) — here it does NOT, because E7 is built by
