# 04 — Source Audit: corrections from manuscript-draft digest (2026-08-22)

Digest of learnings/paper/ drafts (newest: sec6 2026-06-18; audit 2026-06-12
declares "ALL PAPER ACTION ITEMS COMPLETE"). These SUPERSEDE stale numbers in
00–03. Apply before HTML freeze.

## Headline re-keying (CRITICAL)

| Quantity | Stale (in 00–03) | Canonical (drafts/audit) |
|---|---|---|
| SGNNET canonical result | 97.86% @ 529K | **96.38%±0.18 @ 34,976 params** (step887, 3 seeds 96.23/96.28/96.64) |
| 97.86% role | headline | D=64 CEILING (step89: N4096 D64 K_hh4 K_iter12, 38.8M FLOPs) |
| VGG16 FC head | 123.6M params, ~93.5% | **119.5M params, 123.6M FLOPs, ~95.0%** |
| Param ratio | 233× | 34,976 = **0.029%** of 119.5M (3417×) |
| Dense comparison | +4.36pp | **+1.38pp** (96.38 vs ~95.0), strict Pareto 4/5 dims (loses peak-mem) |
| FLOPs | 0.98M=0.79% | analytic 0.98M=0.79%; **ncu-validated 1.85M=0.75%** (step800); K=1: 0.20M=0.16% |
| Wall-clock | — | 12.7µs vs 66.7µs = **5.26×** (B=32, 5060Ti); 4.7× with torch.compile (step500) |
| Title (drafts v0.3) | — | "Surpassing Dense Classifier Accuracy at 0.16% Compute via Iterative Routing on Random Graphs" |
| Params formula | — | ≈33·N @ D=16: W_pos 32,768 + θ 2,048 + W_out 160 |
| VGG FC formula | — | 25088×4096 + 4096×4096 + 4096×1000 = 119.5M |

## Canonical mechanism (sec_dw_proj — strongest section, use as-is)

ΔW_ij = (W_i−W_j)/‖W_i−W_j‖; c_ij = Z_j·ΔW_ij; Z_agg = Σ_j Z_j·|c_ij|.
Ablations (T0/T1): geometry −76.56/—; |c_ij| −1.83/−0.59; reflection
−1.32/−0.51; θ −0.71/+0.15 (neutral). CIFAR-10 removal −62.41pp (step915).
ΔW removal 62–77pp (steps 883, 915). AH prerequisite: bare SmallWorld −73pp
(step218). Framing: "collective refinement toward class-discriminative
consensus", not per-class subgraph routing (step967: jaccard 1.0, sep 0.0).

## Numbers to ADD to 03 tables

- Baselines (step401): Lin 96.92, MLP_64 97.20, MLP_2 46.98, RandProj 10.04.
- Matched-FLOPs MLP h=37 (step403b): 98.09% @1.857M FLOPs, 928K params (26×
  SGNNET params) — MLP wins acc, loses params 26×. CONFLICT: audit says 97.71.
- GNN (step404): GCN 48.9 / GAT 48.7 / GIN 15.5 (or 15.3) — SGNNET +47pp.
- FFN heads (ffn_step001–003): 93.04/92.79/92.31 @ ~1.14–1.19M params —
  ceiling ≈93% mixing/activation-independent.
- step978: RandProj+mean-pool **13.35%**; concat 95.75% @40K; SGNNET 97.30%
  (N2048+ΔW+aug) = +1.55pp over concat, +79pp over mean-pool.
- Scaling fits: Imagenette acc≈14.3·log₂N+19.4 (R²=.989); CIFAR-10 +1.4pp per
  2×N (R²=.97), N16384 T2 **84.66±0.06** (gap −1.58pp), parity extrapolation
  N≈65,536 @12.7% FLOPs. CIFAR-100: N2048 35.40 → N8192 48.34 (+3.5pp/2×N),
  parity needs N>500K → structural capacity gap (D=16 → ~2D=32 directions
  vs 100 classes).
- ESC-50 step964: Linear 41.75 / MLP_matched 54.50 / K0 **60.75** / K5 56.00
  → seed projection +19pp GOOD, routing −4.75pp HURTS. Modality bar data:
  Imagenette +1.38 / CIFAR-10 −2.69 (N8192; −1.58 @N16384) / CIFAR-100
  −24.21 / ESC-50 +19.0 (K0) / text −1–2 (step407/410) / NIFTY50 null.
- GLNN asymmetry (step621): SGNNET as KD student GOOD (step605 95.95% @0.16%),
  as teacher POOR: MLP_large 97.53→97.35 (−0.18), MLP_tiny 70.50→**9.86**
  (−60.64pp). Mechanism: uncalibrated routing-geometry probabilities (H).
- Dead-end catalog: 28 rows (8 gate-death, 9 dynamic, 5 external losses, 6
  scale-transfer) + PhaseGate 16+ kills + K-means init kill (step992: −1.83/
  −3.11pp) + step982 aug kill (−24.62pp). Counts conflict 27 vs 30+ — recount.
- D>K_hh principle: (D16,K2) beats (D8,K4) +2.60pp iso-FLOPs (steps 186–191).
- Gate-death theorem: g^K attenuation 0.7⁸=0.058, 0.5⁵=0.031.
- Seed variance halved by ΔW-proj: ±0.43 (step199) → ±0.18 (step887/760).
- Program scale: **~943 experiments**, 9-category failure taxonomy.

## Conflicts to resolve (pick / label before freeze)

| Quantity | A | B | Resolution |
|---|---|---|---|
| step605 acc | 96.38/96.36 | 95.95 (bench_step608) | use 95.95 (sec3+sec5+baselines) |
| N2048 Imagenette | 96.38 (ΔW, step887) | 95.52 (pre-ΔW, sec6 §9.2) | label configs |
| MLP h=37 | 98.09 | 97.71 | verify vs digger-1; label FLOPs-matched |
| CIFAR-10 N16384 | 82.85 T1 | 84.66±0.06 T2 | use T2 |
| CIFAR-100 N4096 | 40.57 (sec5 T1?) | 44.62 (step614, sec6) | label tiers |
| abs() ablation | −0.59 (step886) | −0.64 (step939) | either, cite both |
| exp count | 213 | ~943 | ~943 |
| Frankle & "Carlin" | typo | → **Carbin** | fix |

## Structure implications

- sec1b Resonant/Turing/beam machinery: α_turing=0 everywhere → dead code;
  demote to appendix. Canonical update = ΔW-proj (sec_dw_proj).
- GPT-2 FFN founding hypothesis RETIRED (step989 cos 0.19 < 0.5 gate) — write
  as tested negative, not future work.
- Genuinely open threads: step990 additive-dynamic + step991 Hebbian rewiring
  (never launched) → Limitations. Also: N≥16384, per-R LR map, CDnet scenes.
- Citations needed (build .bib from scratch — no arXiv IDs in drafts):
  Frankle&Carbin 19, Evci 20 RigL, Kipf&Welling 17, Veličković 18, Hamilton
  17, Li 18 oversmoothing, Bronstein 21, Rahimi&Recht 07, Achlioptas 03
  (sparse JL — fixes wrong per-neuron JL claim in sec1), Watts&Strogatz 98,
  Jacobs 91, Shazeer 17, Hinton 15, Heeger 92, Martinetz&Schulten 91 (Neural
  Gas — REQUIRED differentiation), Kohonen 90 (SOM — same), Krizhevsky 09,
  Piczak 15, Simonyan&Zisserman 14, + QPU CVPR20 arXiv:1912.07791 (dot-cross).
- Reusable verbatim sentences: "tale of two computational regimes" opening;
  "learning does not require dense, learned connectivity"; "the learning
  signal shapes the energy landscape of this dynamical system, not the
  connectome itself"; "collective refinement" reframing; §8.5 honest-negative
  scope sentence.
- Figure adds from outline: D-vs-K_hh tradeoff, gate-death g^K diagram,
  dead-ends taxonomy, modality bar chart ("where routing helps").
