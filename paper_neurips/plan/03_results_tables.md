# 03 — Canonical Results (single source of truth for paper + HTML)

Status column: C=CONFIRMED, H=HYPOTHESIS, K=KILLED, N=NOVELTY-CHECKED.
`?` = number to re-verify via digest agents before HTML freeze.

## A. Imagenette head replacement (frozen VGG16 features, 25088-d)

| ID | Model | Acc | Params | FLOPs | Seeds | St |
|---|---|---|---|---|---|---|
| anchor | VGG16 FC head (dense) | ~95.0% | 119.5M | 123.6M=100% | — | C |
| step401 | Linear probe (150ep) | 97.12% | 250,890 | — | 1 | C |
| step978 | RandProj+mean-pool (no routing) | 13.35% | ~40K | — | multi | C |
| step978 | + routing (N2048 ΔW+aug) | 97.30% | 67K raw | — | multi | C |
| step978 | concat control | 95.75% | ~40K | — | multi | C |
| step887 | **SGNNET canonical** (N2048 D16 K2/5, ΔW) | **96.38%±0.18** | **34,976** | 1.85M ncu=0.75% | 3 | C |
| step199 | SGNNET AH-only (pre-ΔW) | 95.52% | 34,976 | 0.98M analytic | 1 | C |
| step265 | D=16 ceiling (N4096, K_iter=4) | 97.24% (best 97.35) | 69,792 | 1.05M MACs | 2 | C |
| step276/287 | D=16 + hflip aug (N4096) | **97.68%** | 69,792 | — | 1 | C |
| step89-A | D=64 project best | **97.86%** | 529K | 38.8M=31.4% | 1 | C |
| step605 | K=1 KD student | 95.95% | 34,976 | ~0.20M=0.16% | 1 | C |
| glam T0 | LOC champion (L1 d8 M16) | 96.96%±0.10 | 47,370=0.040% | — | 3 | C |
| glam T1 | LOC champion | 97.15%±0.13 | 47,370 | — | 3 | C |
| glam T2 | **LOC champion (paper tier)** | **97.68%±0.05** | 47,370 | — | 3 | C |
| glam T2 | LOC + weight-prune s=0.9 readout | 97.39%±0.08 | 10,506 eff | — | 3 | C |
| glnn step603 | MLP h=37 distilled | **97.81%** | ~928K | — | — | C |
| glnn step603 | MLP h=37 scratch | 97.71% | ~928K | — | — | C |
| kd step977 | soft-KD vs hard-CE | +0.06pp±0.15 | — | — | 5 | C |

FLOPs honesty: analytic routing-only 0.98M (0.79%); **ncu-measured 1.85M
(0.75%) = headline**; full audit ≈6.5M @ K_in=50 assumption (cite, superseded
by measurement). Wall-clock B=32: K=1 12.7µs vs VGG_FC 66.7µs (5.26×); Linear
2.0µs. Peak-mem: SGNNET 477MiB lowest (bench_step810). Canonical beats dense
head +1.38pp but NOT linear probe (−0.74pp) — print both; probe beaten by
LOC T2 (97.68 @ 5.3× fewer params), step205/step265/aug/step89 configs.
No-aug Pareto front: 34,976/96.38 → 47,370/97.68 → 529K/97.86 (step205
69,792/97.17 and aug 69,792/97.68 now dominated by LOC T2 — plot, off-front).
LOC honesty: param-matched plain Linear(25088→C) control TIES LOC on
Imagenette T0 (97.02 vs 96.97, seed 42); C100 T1 3-seed: Linear 65.78±0.17
vs LOC 63.70±0.15 = −2.08pp @ 6.0× cut. Structured readout ≈ plain linear
at C=10; loses at C=100 (readout-rank boundary). Readout-prune add-on
DEMOTED 2026-08-17: anneal inert vs hard-STE, C-fragile (−5.78pp @ C=100).

## B. SGNNET ablation walls (Δ vs full model)

| Wall | Δ | St |
|---|---|---|
| remove F.normalize (unit sphere) | −50 / −71pp (step129) | C |
| remove ΔW geometry (random dirs) | −76.56pp T0 (step883); −62.41pp CIFAR (step915) | C |
| bare SmallWorld, no AH | −73pp (step218) | C |
| |c_ij| signed→abs | −1.83 T0 / −0.59 T1 | C |
| remove reflection (α_r=0) | −1.32 T0 / −0.51 T1 | C |
| remove θ | +0.15 T1 — NEUTRAL, simplifies out | C |
| mean-pool → attention pool | −60 / −67pp (~10× params; param-matched not run) | C |
| K_iter | dominant analytic FLOPs term (3·N·K_hh·D·K_iter) | C |
| gate-death | g^K: all 8 multiplicative gates die (0.7⁸=0.058) | C |

Architecture: K_in=25/25088, K_hh=2 (Watts-Strogatz 1 local + 1 random),
K_iter=5, D=16. Connectivity FROZEN at init; LEARNED = W_pos 32,768 + θ 2,048
+ W_out 160 = 34,976. Canonical update = ΔW-proj: ΔW_ij=(W_i−W_j)/‖·‖,
c_ij=Z_j·ΔW_ij, Z_agg=Σ Z_j|c_ij|. Seed variance 3.6× lower vs AH-only
(step760, 10.2σ). Router dense+non-selective (jaccard 1.0, sep 0.0, step967):
"collective refinement", not per-class subgraphs.

## C. Scale/class-count boundary

| ID | Setting | Result | St |
|---|---|---|---|
| cifar10 | SGNNET vs linear probe | −5.67pp±0.12 (80.57 vs 86.24) | C |
| cifar100 | SGNNET vs dense | −29pp structural | C |
| step007 | LOC C100 d_out=8 | 65.35% @ 416K (−3.14pp) | C |
| step007 | LOC C100 d_out=16 | 66.27% @ 832K (−2.22pp) | C |
| step007 | LOC C100 d_out=32 | 66.44% @ 1.66M (−2.05pp) | C |
| step008 | low-rank readout ro=32 (C100 T0) | 55.8% (−8pp) | C |
| step008 | low-rank readout ro=16 (C100 T0) | 49.7% (−14pp) | C |
| step007 | M pool-size 16→64 (C100 T2) | 66.26 vs 66.27 — INERT | C |
| step008 | channel-merge additive low-rank | neutral (readout absorbs) | C |
| step008 | channel-merge bilinear q⊙k | −1.0pp (overfits) | C |
| step005/7 | LOC−dense gap T1→T2 | C10 −1.47pp; C100 −1.59→**−3.14pp** WIDENS | C |
| step007 | C10 d_out 8/16/32 control | −1.47/−1.13/−0.66 — keeps closing @ C=10 | C |
| glam T1 | ResNet-18 backbone control | dense 98.38 vs LOC 98.24 (−0.14pp @ 5.3×) | C |
| scale | mech gains N=1024 → N=4096 | +5–8pp → +0.1–0.9pp | C/H |
| scale | weighted_neg + W_proj combined | null (interference) | C |

GLAM mechanism verdicts: locality/shared-pool VALIDATED (M·D² pool, M≪G·n,
frozen quota-sampled assignment); selectivity NEUTRAL (−0.07/−0.30);
multiplicative mixing NEUTRAL (add ties, mul −2.1pp); slope-anneal
NEUTRAL-negative (fails energy gate); depth REJECTED (step005). Readout =
86% of champion params (97% @ C100): P·d_out·C — the rank-C bottleneck.

## D. Modality boundary

| ID | Setting | Result | St |
|---|---|---|---|
| step964 | ESC-50: Linear 41.75 / MLP 54.50 / **K0 60.75** / K5 56.00 | seed +19pp GOOD; routing −4.75pp HURTS | C |
| nifty50 | time-series (ts_step030, 4 models) | all 49.8–50.2% dir-acc, near-random | C |
| step405/410/411 | SST-2 / AG News | −0.9 to −2pp, all tune-downs monotonically worse | C |
| gpt2-ffn | SGNNET as FFN, 4× FLOPs (step989) | cos 0.19–0.21 vs lowrank 0.581 — founding vision retired | K |

Boundary refined: geometry *seeding* transfers to audio (+19pp); iterative
*routing* is vision-spatial only (K∈{4,5} optimum vision, K=0 optimum audio).

## E. Rank boundary (struct_vs_lowrank.json, D=896, 53,760 params each)

| eff_rank | monarch cos | lowrank cos | winner |
|---|---|---|---|
| 896.0 | 0.2548±.0005 | 0.1814±.0003 | monarch |
| 810.7 | 0.2610±.0005 | 0.3892±.0009 | lowrank |
| 462.8 | 0.3465±.0012 | 0.7125±.0010 | lowrank |
| 33.1 | 0.5889±.0016 | 0.9651±.0006 | lowrank |
| 2.5 | 0.6308±.0030 | 0.9702±.0007 | lowrank |

Real target: Qwen2.5-0.5B block-23 FFN map, participation ratio **0.296** →
deep low-rank regime. Crossover ≈ eff_rank/D ∈ (0.905, 1.0].

Method (structured_vs_lowrank_rank_sweep.py, 124 lines, self-contained):
synthetic targets W = U diag(s) Vᵀ, random-orthogonal U,V (QR), spectrum
s_i=(i+1)^−decay mean-normalized, decay∈{0,.25,.5,1,2} walks participation-
ratio eff_rank (Σs)²/Σs² through 896→810.7→462.8→33.1→2.5. Students
iso-param 53,760: Monarch(28×32, no bias) vs Linear(896→30→896, no bias).
Noiseless y=xWᵀ, 8000/2000 rows, Adam lr=1e-3, bs 512, 40ep, seeds 42/43/44.
cos = mean per-row cosine(pred, target) on val (direction-only).

Real-FFN distill (Qwen2.5-0.5B blk23, WikiText-2, ppl_orig 17.17, 3 seeds):
| Student | Params | cos | ppl spliced | St |
|---|---|---|---|---|
| low-rank r30 | 54,656 (239×) | **0.9458±.0000** | **26.06** | C |
| Monarch 28×32 | 54,656 | 0.9308±.0001 (~150σ worse) | 27.63 | K |
| low-rank r18 | 33,152 (394×) | 0.9362±.0001 | 26.96 | C |
| GLAM add-d32 | ~33K | 0.9298±.0002 (~30σ worse) | 27.45 | K |
| low-rank r5 | 9,856 (1327×) | 0.9031 | 31.00 | C |

Monarch @ 54K loses even to low-rank r18 @ 33K. Spectra (qwen_blk23):
FFN pr_frac **0.296**; q 0.437; o 0.554; k 0.668; v 0.807 (dim 128, GQA) —
NO map in the block reaches the ≳0.9 crossover. lstsq linear-fit ceiling
rel_mse 0.0548.

## F. PhaseConv (CDnet2014 highway, TinySegNet ~24K, masked F-measure)

| ID | Setting | Result | St |
|---|---|---|---|
| cdnet001-3 | continuous phase iso-param | 0.9794 vs 0.9902 (−1.07pp, std .17pp) | C n=3 |
| cdnet005 | R=16 (4-bit), lr3e-4, 1600 st | 0.9463 (−4.5pp), std .003 | C |
| cdnet004 | collapse cause | LR not capacity (std .30→.02 @ 3e-4) | C |
| cdnet005 | bit-cliff order | R=16 > R=32 > R=8 (non-monotonic) | C |
| cdnet006 | optimal LR ∝ 1/R | not run | H |

## G. Energy / hardware (5060 Ti unless noted)

| ID | Measurement | Result | St |
|---|---|---|---|
| cw_energy003 | ALU-isolated pJ/op | FMA **2.06** cheapest; ADD 4.2×; L1 6.4×; SHIFT 8.15× | C |
| cw_energy001 | fused register-LUT phase | 8784.5 vs mul 2096.7 pJ/MAC (4.2×) | C |
| cw_energy002 | live-cos amortized | U-curve, best 2.9× @ G=8 | C |
| cw_platform001 | phase/mul slowdown | CPU 4.71× / MPS 3.76× / CUDA 3.74× | C |
| analytic | E_LUT ceiling | 2.73× best-case @ 0.1pJ (GPU doesn't provide) | C |
| microbench | fp16 tensor-core MAC | 1.23 pJ | C |
| cw_gpu001 | torch.compile free lunch | 2× wall / 2× energy / 4.6× peak-mem | C |

Verdict: phase = hardware-co-design bet (FPGA/ASIC/analog/in-mem only).

## H. Dot-cross design kill (2026-08-22, zero GPU-h)

| Check | Finding |
|---|---|
| Parity | bilinear+scale-inv ⇒ f(−x)=f(x), function on RP^{n-1} |
| Width | dot+cross doubles/stage: 1024 → 260,104 @ L=8 |
| Taylor claim | unnecessary (exact: cos=dot/(|a||b|+ε), sin=|cross|/…) & false |
| int8/fp8 | kurtosis 3 → 5.9e4 with LN — falsified |
| Prior art | QPU (CVPR 2020, arXiv:1912.07791) near-exact; CGENN; PHM; Snake |
| Salvage | L≤3 residual bilinear, odd/linear skip α≈1e-2, squared features |

## I. Novelty check (claim 8, lit search 2026-04-15)

Anti-Hebbian displacement ΔW=W_pos[i]−W_pos[j] on S^{D-1} as supervised
routing: NO prior art. Nearest: Földiák 1990 (unsup decorrelation), Pehlevan
2015/2018 (similarity matching), Liu 2017 (hyperspherical, no routing),
Capsules 2017 (routes TO agreement — inverted), HyperGRL 2512.24062.

FROZEN 2026-08-22 after digest agents 1–3. Remaining unknowns carried as
stated approximations: glnn step603 seed count (cite without n), pruned-VGG
@35K and MLP @1.85M-FLOPs comparators (not run — Limitations).
