# SGNNET Experiment Queue — Historical Archive Part 5

*Archived from EXPERIMENT_QUEUE.md on 2026-09-13 (200-line rule split). Sections: GPU execution-layer levers (CNN deploy); FINAL EFFICIENCY CONFIG (2026-04-11); GLAM.*

---
## GPU execution-layer levers (CNN deploy) — cw_gpu001 DONE (2026-08-20)

**cw_gpu001 free-lunch ladder (5060 Ti CUDA, EfficientVGG, B=32).** DONE.
`complex_weights/experiments/cw_gpu001_freelunch/`. Deploy path was fp32-eager NCHW
= leaving ~2× wall / ~2× energy / ~4.6× peak-mem free. **torch.compile is the single
load-bearing lever** (R0→R3 2.37× GA5 / 2.06× Dense; 186→41 MB). channels_last +
bf16-autocast in EAGER HURT — net is launch-bound at this size, only fusion pays.
MACs still predict CUDA latency (Dense/GA5 wall 1.50× vs MAC 1.42×, matches MPS
prior) → depthwise GA line's MAC currency VALID on real CUDA; step037 open Q closed.

**Next (queued, not launched):**
- **cw_gpu002** int8 IMMA + 2:4 sparsity on the R3-compiled baseline (needs
  fine-tune + accuracy eval). Only rungs left after the R3 win.
- **Deploy/paper Pareto must use R3-compiled numbers**, not fp32-eager (champion GPU
  latency/energy/memory ~2×/2×/4.6× better than currently claimed).
- **Accuracy-at-iso-energy:** compile frees ~2× energy → spend on wider EfficientVGG
  at old energy budget, measure accuracy gain (keep depthwise — dense 1.5× costlier).

---

## FINAL EFFICIENCY CONFIG (2026-04-11) — step199

**95.52% @ 0.98M routing MACs — both ≤1% FLOPs AND ≤1% params met simultaneously.**
⚠️ **FLOPs clarification (2026-04-14 audit):** 0.98M = routing-only message-passing MACs (N×K_iter×K_hh×D×2). True per-sample FLOPs ≈ 6.5M (incl seed gather K_in=50, AH suppression, normalize, readout). VGG FC = 123M → real ratio ≈ **19× fewer FLOPs** (not 116×). Paper must label "message-passing MACs". Cross-check with ncu (step800).

| Param | Value |
|-------|-------|
| N | 2048 |
| D | 16 |
| K_hh | 2 (K_local=1, K_random=1) |
| K_iter | 5 |
| K_in | 25 |
| n_groups | 256 (max(8, N//8)) |
| alpha_ahebb | 1.0 |
| alpha_reflect | 0.5 |
| alpha_turing | 0.0 |
| mode | dynamic_z_geo |
| beam_size | 16 |
| geo_gamma | 0.5 |
| K_phase | 8 |
| norm_mode | l2 |
| encoding_mode | fourier |
| seed | 42 |
| epochs | 150 (best_ep=136) |
| data | 100% Imagenette |

**Results:**

| Metric | Value | vs VGG16 FC |
|--------|-------|-------------|
| Accuracy | 95.52% | +0.52pp |
| FLOPs | 0.98M | **0.79%** |
| Params | **34,976** | **0.029%** (CONFIRMED — 67K was STALE pre-spatial-precomputation refactor) |

**Efficiency frontier (D=16, K_hh=2 family):**

| Step | N | K_iter | FLOPs | FLOPs% | Accuracy | Note |
|------|---|--------|-------|--------|----------|------|
| step199 | 2048 | 5 | 0.98M | 0.79% | 95.52% | **Final efficiency config** |
| step195 | 2048 | 6 | 1.18M | 0.95% | 96.08% | First ≤1% FLOPs hit |
| step205 | 4096 | 5 | 1.97M | 1.59% | 97.17% | D=16 record |
| step209 | 8192 | 5 | 3.93M | 3.18% | 97.17% | D=16 ceiling confirmed |
| step89 | 4096 | 12 | 38.8M | 31.4% | 97.86% | Project best (D=64) |

Script: `scripts/train_step199_n2048_d16_khh2_kiter5_tier2.py`
Result: `results/train_step199_n2048_d16_khh2_kiter5_tier2.json`
Eval: `scripts/eval_efficiency_config.py`

---

**GA rule (STRICT):** Every new experiment base = ALL confirmed winners from all prior generations.
**Calibration rule:** When base changes generation/scale, run 40-50ep param sweep BEFORE full 150ep runs.
**Critical Findings:** See [EXPERIMENT_QUEUE_CRITICAL_FINDINGS.md](EXPERIMENT_QUEUE_CRITICAL_FINDINGS.md)

**Key principle (2026-04-10):** N=1024 winners ARE wins even if no scale to N=4096. If mechanisms push N=1024 toward 96%+, massive efficiency gain (4-6× fewer FLOPs than N=4096). Stop dismissing N=1024 results.

---

## GLAM — new layer type (parallel line, 2026-08-13)

Spec: `learnings/concepts/glam_grouped_multiplicative_routing.md`. Model `src/sgnnet/model_glam.py`,
script `scripts/glam/glam_step001_ablation_t0.py`. Standing goal: param/energy on full Pareto table.

**glam_step001 T0 ladder — DONE (mini_cpu, 20ep/50%, seed42). SCOUT ONLY, nothing rejected.**
n=1 on a degenerate 6–8K-param model; all arms ≪ 94% Ref_dw because the model is tiny, so absolute
numbers and −pp gaps carry little signal. Ordering: A1 locality 0.6494 ≈ A3 0.6482 > A2 mul 0.5445 >
A8 depth 0.4769 > A4/A4b/A5 selectivity ~0.42 > A7det anneal 0.3896. **No arm KILLED** — user flagged
(2026-08-13) that rejecting on this small a set is premature; do proper due diligence first.

**glam_step002 width sweep + multi-seed op ablation — DONE (mini_cpu, 20ep/50%). Root cause of the
step001 degeneracy = an 8-dim terminal straw (GLAMNet forced last-layer `add`); fixed with
`collapse_last=False`, layers stay wide. Full results in the concept file "T0 COMPETITIVE RESULTS".**

**CONFIRMED (T0, 3 seeds, clean control):**
- **P0 DONE — locality (A1) reaches the ceiling.** Shared-pool per-channel proj (M=16, 49→8) + wide
  readout = **96.96% ±0.10pp @ 47,370 params (0.040% FC)**. Pareto-dominates FFN-head (93.2% @
  1.11M, +3.8pp at 23× fewer params) and beats SGNNET champion (95.95%). Sits at D=16 feature
  ceiling 97.30%. Width sweep 96.4–97.4% over 47K–469K. **New efficient-DL primitive.**
- **P2 DONE (op) — mul<add<loc, multi-seed non-overlapping.** A2 mul net-negative & compounds with
  depth (−2.1pp L=1 → −7.5pp L=2, gate-death holds); A3 add neutral (−0.11pp). Mul NOT KILLED (may
  earn an energy/interaction axis) but buys no accuracy. Depth doesn't help at ceiling (L=1≈L=2).

**T1 validation — DONE (mini_cpu, 75ep/50%, 3 seeds). WIN HOLDS up the tier ladder.**
- 47K champ (L=1 d=8 M=16) = **97.15 ±0.13** (97.17/96.99/97.30) — T0 was 96.96, +0.19pp, no
  compression erosion. 189K (L=1 d=32 M=16) = 97.22 ±0.10 (97.35/97.22/97.10), flat = ceiling.
- Both hold above T0 (96.96) and crush FFN-head (93.2%). Efficiency result survives tier bump.

**T2 validation — DONE (mini_cpu, 150ep/100%, 3 seeds). PAPER-BOUND. TIER-COMPLETE.**
- 47K champ = **97.68 ±0.05** (97.63/97.71/97.71). Ladder 96.96→97.15→97.68, headline STRENGTHENS
  (+0.53pp T1→T2, opposite of usual compression). Pareto-dominates FFN-head (+4.5pp @ 23× fewer
  params) and SGNNET champion (95.95%, +1.73pp). **/goal deliverable tier-complete.**

**Mechanism 2 selectivity — DONE (step003 T0 3-seed).** S0 loc=96.96, S1 +affinity |cos|=96.89
(−0.07 neutral), S2 +anti-Hebbian=96.66 (−0.30). Affinity neutral (not dead); payoff = dormancy,
invisible on saturated ceiling. CONFIRMED (T0).

**User's key×value combine — DONE (step004 T0 3-seed). SIGMOID is the mechanism.** KV
sigmoid(key)·value = 96.91(M34)/96.84(M64) ties additive locality; PV raw key·value = 93.0/93.5
collapses to FFN ceiling. Once-per-layer sigmoid gate lifts +3.9pp, does NOT die (gate-death boundary
confirmed). My earlier A2 "mul negative" tested wrong (symmetric) variant. `model_glam_keyval.py`.

**Depth-below-ceiling on CIFAR-10 — DONE (step005 T0 3-seed, mini). DECISIVE, my hypothesis FALSIFIED.**
CIFAR-10 VGG16 features (real headroom). Within-tier anchor LIN=`nn.Linear(25088,10)`:
- LIN dense 86.90±0.18 @ 250,890 | LOC locality 85.66±0.04 @ 47,370 (−1.24 vs dense, 5.3× fewer params)
- KV sigmoid(key)·val 85.77±0.15 @ 54,570 (+0.11 vs LOC = NOISE, +15% params → Pareto-dominated)
- LOCL2 depth L=2 84.83±0.23 @ 48,522 (−0.83 vs LOC → depth HURTS)
**Verdict:** headroom present, mechanisms STILL neutral/negative — "needs headroom to differentiate"
FALSIFIED. Locality (mechanism 1) is the ENTIRE algorithm on BOTH saturated (Imagenette, matches
ceiling) and headroom (CIFAR, −1.24pp @ 5.3× fewer params) tasks. KV no advance; depth REJECTED.
Script `scripts/glam/glam_step005_cifar_depth_t0.py`.

**Mechanism 4 (slope anneal / energy) — DONE (step006, T0 3-seed, CONFIRMED — LAST open GLAM arm):**
GLAM-LOC champion, log-linear slope 1.0→1e-5 vs constant-0.01 CTRL, scored on activation-zero fraction.
CTRL 96.96±0.12 @ zero_frac 0.398; A7DET 96.81±0.03 @ 0.410; A7RAND 96.86±0.08 @ 0.410. Anneal lifts
dormancy only +1.2pp (far below plain-ReLU ~0.52 ref) at −0.10/−0.15pp acc → **FAILS its energy gate;
no Joules run warranted.** Script `scripts/glam/glam_step006_slope_anneal_energy_t0.py`.
**GLAM now fully characterized: all 4 user mechanisms tested & faithfully implemented — locality
VALIDATED (T0→T1→T2 97.68%), mechanisms 2/3/4 + depth NEUTRAL-or-negative. Locality = entire algorithm;
shipped primitive = shared-pool structured FC-head replacement. This is the "best version" to scale
(PAPER_CAMPAIGN.md, recorded plan; scaling runs after 2-day iteration).**

**SCALE-INVARIANCE CONFIRMED (step007, T1 3-seed, VGG16 backbone, on-disk no-download):** locality-vs-dense
gap FLAT across 10× class count. CIFAR-10 (10cls): dense 87.06±0.11 vs LOC 85.53±0.07 = −1.53pp @ 5.3×
fewer params. CIFAR-100 (100cls): dense 65.28±0.11 vs LOC 63.69±0.11 = −1.59pp @ 6× fewer params. Gap
Δ −0.06pp over 10× classes → **locality costs constant ~1.5pp for 5–6× param saving; does NOT widen with
scale** (the PAPER_CAMPAIGN R2 claim, done early on disk). **METHODOLOGY: T0/20ep FLATTERS structured vs
dense head (dense under-trained at 20ep — at CIFAR-100 T0 LOC 64.12 *beat* dense 63.54, reversed at T1);
LOC-vs-dense valid only at T1+.** Retro-corrects step005 CIFAR-10 T0 −1.24pp → honest T1 −1.53pp. Script
`scripts/glam/glam_step007_cifar100_scale_t0.py` (+step005 --epochs 75).

**BACKBONE-INVARIANCE CONFIRMED (T1 3-seed, on-disk):** store_resnet18.h5 = ResNet-18 conv feats
(25088-dim, Imagenette 10cls). Dense LIN 98.38±0.05 vs LOC 98.24±0.15 = −0.14pp @ 5.3× fewer params.
VGG16-tuned champion transfers to ResNet-18 within noise. **Full 2-backbone × 3-dataset matrix: gap tracks
feature HEADROOM not backbone/class-count** — saturated (Imagenette) ≈0, headroom (CIFAR) ~1.5pp. Backbone
invariance holds; class-count "invariance" was T1-only — see T2 below. Ran via glam_step005 with
`--store data/store_resnet18.h5 --epochs 75`.

**T2 OVERTURNS class-count scale-invariance (step005/007 T2, 150ep/100%, 3-seed, paper-grade CONFIRMED):**
CIFAR-10 dense 88.11±0.06 vs LOC 86.64±0.10 = −1.47pp @ 5.3× fewer; CIFAR-100 dense 68.49±0.08 vs LOC
65.35±0.40 = −3.14pp @ 6× fewer. **Gap WIDENS with class count at full budget (−1.47→−3.14pp), NOT flat.**
T1 flat-gap = reduced-budget artifact (50%data/75ep, unsaturated); at full budget dense's 2.5M capacity
pays off at 100cls, LOC's fixed 416K pool bottlenecks. **METHODOLOGY: reduced-budget tiers understate
LOC-vs-dense gap at high class count; scale-invariance claims REQUIRE T2.**

**CAPACITY-SCALING PROBE — gap STRUCTURAL, not capacity (step007 CIFAR-100 T2, 3-seed, CONFIRMED, DONE):**
| config | params | mean% | gap | Δ prev |
| LOC d_out=8 (champ) | 416K | 65.35±0.40 | −3.14 | — |
| LOC d_out=16 | 832K | 66.27±0.09 | −2.22 | +0.92 (2× params) |
| LOC d_out=32 | 1.66M | 66.44±0.30 | −2.05 | +0.17 (2× more) |
| LOC d_out=16 M=64 | 870K | 66.26±0.12 | −2.23 | +0.00 (M inert) |
Widening LOC only PARTLY recovers the gap, log-diminishing: 4× params → +1.09pp then flat; at 1.66M
(2/3 of dense 2.5M) still −2.05pp. **M floor-only (diversity inert).** 100-cls gap is STRUCTURAL — shared
pool compresses 25088 → P·d_out bottleneck (4096–16384) before class readout; dense is full-rank 25088→100.
Widening bottleneck toward dense erases the param win. **Honest paper story: genuine compression↔accuracy
tradeoff — locality near-free at 10cls (~1.5pp), structural ~2pp at 100cls capacity can't buy back.**
Capacity-scaling direction CLOSED. Logs `logs/glam/glam_step007_capD*`, results `glam_step007_LOC_capD*`.

**CIFAR-10 CONTROL — residual is class-count-dependent (step005 T2, 3-seed, CONFIRMED, DONE):** same
d_out sweep at 10cls (dense 88.11 @ 250K): d_out=8 86.64 (47K, −1.47) → 16 86.98 (95K, −1.13) → 32 87.45
(189K, −0.66). At 10cls capacity KEEPS closing (−1.47→−0.66, still moving, NOT saturated → ~0 extrapolated);
at 100cls SATURATES at ~2pp floor. **Residual gap capacity-recoverable at low C, STRUCTURAL floor at high
C.** Two matched T2 3-seed frontiers in hand. GLAM fully characterized on all on-disk levers; next = deferred
large-dataset campaign (carry the frontier, sweep d_out). Logs `logs/glam/glam_step005_c10capD*`.

**glam_step008 information-MERGING rung — DONE (T0 3-seed, CONFIRMED, 2026-08-14). DIRECTION TERMINATED.**
Can explicit cross-chunk merge recover the −3.14pp CIFAR-100 gap? 5 clean negatives (Ref = LOC ≈0.640 T0):
M=32/64 flat (0.6364/0.6391); additive low-rank merge neutral (readout absorbs it — linear-redundant);
bilinear 2nd-order q⊙k −1.0pp (0.6303, overfits); pre-chunk merge −0.5pp (0.6353); low-rank readout
CRASHES (ro32=0.558, ro16=0.497 — 100-way needs rank≈C). **The merge already lives inside the concat→dense
readout; cannot be made cheaper (readout is param-dominant, rank-bound by C) or richer (bilinear overfits).**
