# 01 — Section Structure (NeurIPS 9-page + appendix)

Word budgets ≈ NeurIPS 2-column-equivalent; HTML version mirrors this skeleton.

## §0 Abstract (~180 words)

Beat structure: (1) the quest — replace dense layers with cheap structure;
(2) three positive artifacts with headline numbers; (3) the twist — same
methodology falsifies four widely-assumed frontiers; (4) the map is the
contribution; (5) everything reproducible, one script per number.

## §1 Introduction (~1 page) — "wins are published, boundaries are not"

- Hook: parameter-efficient replacements (low-rank, butterfly/Monarch, sparse,
  multiply-free) each claim wins in their home regime; nobody publishes the
  regime map. Practitioners inherit survivor bias.
- Our program: one invariant harness (frozen backbone → head-only training →
  full Pareto row: acc/params/FLOPs/wall/mem/J), tiered seeds, kill-gates.
- Contributions C1–C5 (from 00_PLAN).
- Figure 1: program map (all threads, green=confirmed win, red=killed).

## §2 Methodology: the kill-gate harness (~0.75 page)

- Invariant comparator rules: iso-param first, iso-FLOP second, wall-clock gate
  before any GPU spend; linear-probe + random-feature nulls mandatory.
- Tier ladder: T0 (1 seed, envelope), T1 (n=3), T2 (multi-seed + std) —
  promotion only on surviving the tier below.
- Claim tags: CONFIRMED / HYPOTHESIS / KILLED; negative results retained.
- Red-team stage: independent adversarial review before build (used on
  dot-cross, §6).
- Figure 2: pipeline diagram (mermaid).

## §3 Positive artifacts (~2.5 pages)

### 3.1 SGNNET: learning in routing, not weights
- Architecture: fixed random sparse connectivity (K_in=25 of 25088, K_hh=2
  Watts-Strogatz); no learned edge weights — learned = W_pos geometry + θ
  (34,976 total); "learning shapes the energy landscape, not the connectome."
- Novel primitive: anti-Hebbian displacement ΔW_ij = (W_i−W_j)/‖·‖ on S^{D-1}
  as a *supervised* routing signal; c_ij=Z_j·ΔW_ij, Z_agg=Σ Z_j|c_ij| (prior-
  art table: Földiák 1990, Pehlevan 2015/2018, Liu 2017, Capsules 2017; §7).
- Headline: 96.38%±0.18 @ 34,976 params = 0.029% of dense head (119.5M @
  ~95.0%): +1.38pp, measured 1.85M FLOPs = 0.75% (ncu), 5.26× wall-clock,
  lowest peak-mem. Ceiling: 97.24 @ D=16 (97.68 aug), 97.86 @ D=64/529K.
- Honesty anchor: linear probe 97.12% @ 250,890 — printed alongside; canonical
  loses acc to probe, wins params/mem; N=4096+ configs beat it.
- The isolation result (single most persuasive number): frozen random
  projection + mean-pool = 13.35% (chance); + routing = 97.30%; concat
  control 95.75% @ 40K → routing itself carries ~+79pp.
- Load-bearing walls (each ablated): F.normalize (−50/−71pp), ΔW geometry
  (−76.6pp), AH prerequisite (−73pp), mean-pool vs attention (−60/−67pp,
  caveat: not param-matched); θ neutral — simplifies out.
- Gate-death theorem: normalization makes multiplicative gates invisible;
  g^K attenuation kills all 8 gate variants tried.
- K_iter = dominant analytic FLOPs term; K=1 KD student: ~0.20M routing MACs
  = 0.16% @ 95.95% (step605); KD mechanism = soft labels, not trajectory.
- Table 1: Pareto rows. Figure 3: acc-vs-params scatter (log x).

### 3.2 LOC/GLAM: shared-pool locality head
- Champion (L=1 d=8 M=16) tier ladder: T0 96.96±0.10 → T1 97.15±0.13 →
  **T2 97.68%±0.05 @ 47,370 = 0.040%** — beats the 250K linear probe (97.12)
  at 5.3× fewer params; new no-aug Pareto front: 34,976/96.38 →
  47,370/97.68 → 529K/97.86.
- Mechanism ablated clean: locality/shared-pool VALIDATED; selectivity,
  multiplicative mixing, slope-anneal all NEUTRAL; depth REJECTED.
- Honesty: param-matched plain Linear ties LOC at C=10 (97.02 vs 96.97 T0);
  at C=100 LOC loses −2.08pp @ 6× cut — the win is real only where readout
  rank ≤ C is affordable; feeds §4.2.
- Frontier discipline: CIFAR-100 (step007 T2): d_out 8/16/32 →
  65.35/66.27/66.44 @ 416K/832K/1.66M (−3.14/−2.22/−2.05pp) — structural
  (readout = 97% of params, rank-C bottleneck); T1 flat-gap overturned at T2.
- Clean negatives mapping the frontier: M inert, channel-merge (additive
  redundant / bilinear −1.0pp), low-rank readout crash ro=32 −8pp / ro=16
  −14pp, readout-prune add-on demoted (C-fragile).

### 3.3 Distillation transfers the win to vanilla MLPs
- GLNN-style: teacher → MLP h=37 student 97.81% vs scratch 97.71% (~928K
  params, Imagenette); soft-KD ≡ hard-CE (+0.06pp ±0.15) — labels, not dark
  knowledge, at this scale.
- Asymmetry (honest): SGNNET is a good KD *student*, poor *teacher* at tiny
  student scale (MLP h=2: 70.50 → 9.86, −60.6pp) — uncalibrated geometry
  probabilities (H).

### 3.4 PhaseConv: multiply-free accuracy survives; 4-bit weights work
- w=e^{iθ}: unit-mag complex mul = phase addition. CDnet2014 highway,
  TinySegNet 24K, iso-param: −1.07pp (0.9794 vs 0.9902, n=3).
- 4-bit (R=16 roots, STE): −4.5pp, std 0.003 — collapse was LR not capacity
  (3e-3→3e-4 kills bimodality). Non-monotonic bit-cliff (R=16 > R=32 > R=8);
  optimal-LR∝1/R hypothesis stated, unrun (honesty).

## §4 The boundary map (~2.5 pages) — four falsified frontiers

### 4.1 Rank: structure loses below participation-ratio ~0.9
- Iso-param (53,760) Monarch vs low-rank, D=896, synthetic targets swept by
  effective rank: Monarch wins ONLY at eff_rank=896 (cos .2548 vs .1814);
  low-rank wins at 810.7/462.8/33.1/2.5 (up to .9702 vs .6308).
- Real transformer sublayers measured (Qwen2.5-0.5B block 23 SVD): FFN distill
  target PR = 0.296 → deep low-rank regime. Structure is solving a problem
  real sublayers don't have.
- Corroborating kill: SGNNET as GPT-2 FFN replacement — cos 0.19–0.21 at 4×
  FLOPs vs low-rank ref 0.581. Figure 4: crossover curve.

### 4.2 Class count: readout rank is irreducible at C
- Scale-invariance holds at 10 classes, breaks at 100; low-rank readout crash
  quantifies it. Mechanism: shared-pool bottleneck vs full-rank dense readout.
- Scale-transfer compression: mechanism gains +5–8pp @ N=1024 → +0.1–0.9pp @
  N=4096; compounding interference (weighted_neg + W_proj = null).

### 4.3 Modality: routing gains are vision-spatial; seeding is not
- ESC-50 audio (step964): sphere *seeding* +19pp over linear (K0 60.75% vs
  41.75%) but iterative *routing* hurts (K5 56.00%, −4.75pp) — the boundary
  cuts through the architecture, not the dataset. NIFTY50 time-series:
  near-random (all 4 models). Text: −0.9 to −2pp, monotone under tuning.
  GPT-2 FFN: killed (§4.1). Routing gains confined to 2D-spatial features —
  stated as scope, not apologized for.

### 4.4 Hardware: on GPUs, FMA is the cheapest op there is
- ALU-isolated (registers-only hot loop): FMA 2.06 pJ; ADD 4.2×; L1/AdderNet
  6.4×; SHIFT 8.15×. The mul→add energy premise is *inverted* on GPU.
- Phase best-case fused register-LUT kernel: 8784.5 vs 2096.7 pJ/MAC (4.2×);
  live-cos U-curve min 2.9× @ G=8. Cross-platform throughput: 4.71×/3.76×/
  3.74× slower (Apple CPU/MPS/CUDA) — structural: no cheap indexed-LUT
  primitive on general-purpose vector HW. Value only on LUT-native HW
  (FPGA/ASIC/analog/in-memory). Figure 5: energy bars.
- Aside with teeth: torch.compile alone = 2× wall / 2× energy / 4.6× peak-mem
  free — any efficiency paper not compiling its baseline overstates its win.

## §5 Case study: killing a design in one day (dot-cross) (~0.5 page)

- Proposal: dot+cross bilinear stages. Killed pre-GPU by exact analysis:
  f(−x)=f(x) even parity (function on RP^{n-1}, zero linear component);
  width doubling 1024→260K @ L=8; Taylor claim false (exact identities exist);
  int8 claim falsified (kurtosis 3→5.9e4); wall-clock gate vs dense GEMM.
- Cost: zero GPU-hours. Prior art found in the same pass (QPU CVPR 2020 ≈
  exact match). The harness is the artifact. Figure 6: kill timeline.

## §6 Related work (~0.5 page)
Structured (Monarch/butterfly), low-rank/LoRA, sparse training (RigL/lottery),
multiply-free (AdderNet/ShiftAdd/DeepShift), routing (Capsules, MoE),
anti-Hebbian (Földiák, Pehlevan), KD (Hinton, GLNN), efficiency measurement.

## §7 Limitations & future work (~0.25 page)
From 00_PLAN gaps list, verbatim honesty.

## Appendix
A: full results tables + seeds. B: SGNNET update equations. C: energy kernel
details. D: dot-cross proofs. E: reproducibility manifest (script per number).
