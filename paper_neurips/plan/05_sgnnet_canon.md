# 05 — SGNNET Canon (digger-1 digest: report + findings logs, 2026-08-22)

Authoritative resolutions for every SGNNET number in the paper. Supersedes
conflicting rows in 03/04. Digger found 16 internal contradictions (C1–C17);
resolutions frozen below.

## Frozen headline block (use verbatim in paper)

| Quantity | Value | Provenance |
|---|---|---|
| Dense anchor | VGG16 FC head **~95.0%**, 119.5M params, 123.6M FLOPs | drafts sec1–5 (93.5% in old log = REJECTED) |
| Canonical SGNNET | **96.38% ± 0.18** @ **34,976** params (0.029%) | step887, seeds 96.23/96.28/96.64, T2 |
| FLOPs (headline) | **1.85M measured = 0.75%** (ncu) | step800 |
| FLOPs (analytic) | 0.98M routing-only MACs = 0.79% — footnote only | sec1b formula |
| FLOPs (full audit) | ≈6.5M @ K_in=50 assumption — cite in honesty box | 2026-04-14 audit |
| K=1 KD student | **95.95%** @ 34,976, ~0.20M routing MACs (0.16% analytic) | step605/bench_step608 |
| Wall-clock | K=1 **12.7µs** vs VGG_FC 66.7µs = **5.26×** (B=32, 5060Ti) | bench_step608 |
| Peak-mem | SGNNET 477MiB lowest of all models incl. Linear 528MiB | bench_step810 |
| D=16 ceiling | mean **97.24** / best 97.35 (N=4096, **K_iter=4**, T2) | step265 |
| D=16 + aug record | **97.68%** @ 69,792 params (N=4096) | step276/287 |
| D=64 project best | **97.86%** @ 529K, 38.8M FLOPs (31.4%) | step89-A |
| Linear probe (null) | **97.12%** @ 250,890 (150ep) | step401 |
| torch.compile | max-autotune 8.38× vs eager; K5 0.154ms | bench_step811/830 |

**Honesty framing (mandatory):** canonical SGNNET beats the dense FC head
(+1.38pp, 3417× fewer params) but NOT the linear probe (−0.74pp); it beats the
probe on params (7.2×) and peak-mem, loses wall-clock 3.4×. Configs that beat
the probe: step205 97.17 @ 69,792; aug 97.68; step89 97.86. Print all three
comparisons; hiding the probe is the survivor-bias sin the paper indicts.

## Contradiction resolutions (C# = digger-1 numbering)

| C# | Issue | Resolution |
|---|---|---|
| C1 | VGG FC 93.5 vs 95.0 | 95.0 (manuscript-wide) |
| C2 | FLOPs 0.98M/1.85M/6.5M | measured 1.85M headline; honesty box cites all 3 |
| C3 | 0.16% FLOPs paired with 96.38% in abstract | never pair; 0.16% belongs to K=1 @ 95.95 |
| C4 | "K_iter ~80% of FLOPs" | drop %; say "dominant analytic term, FLOPs_routing = 3NK_hhDK_iter" |
| C5 | step978 control 40K vs 26K; SGNNET side 67K | concat @40K; SGNNET @67K (N=2048 raw) — label "not param-matched" |
| C6 | D=16 ceiling ×4 values | 97.24 mean (step265); aug 97.68; retire 97.17 |
| C7 | K_iter=4 "killed" vs record | killed verdict = pre-ΔW artifact; K4≥K5 under ΔW-proj (step262/265) |
| C8 | K_hh=1 "−5pp" vs "−0.74pp" | −0.74pp @ K_iter=5 ΔW (step885); −5pp was K_iter=8 AH-only |
| C9 | "K=5 universal optimum" | narrow: K∈{4,5} optimum on vision; K=0 optimum on audio |
| C10 | ESC-50 verdict stale | step964 supersedes step926: K0 60.75 vs Linear 41.75 = **+19pp**; routing −4.75pp. Reframe: seeding transfers, routing doesn't |
| C11 | K_in 25 vs 15 vs 50 | canonical 25 @ N≤2048; 15 @ N≥8192 (both datasets, B30); audit's 50 = wrong assumption |
| C12/13 | CIFAR-10 dupes | N=8192 83.58; canonical 80.57±0.12 (step980, 3 seeds); recompute crossover margin vs 80.57 → h=16 +0.18pp |
| C14/15 | Two AH formulas, two ΔW formulas | sec1b wpos-suppression + sec_dw_proj scalar c_ij AUTHORITATIVE; sec_theory paraphrases wrong |
| C16 | "~943 experiments" predates 2 months of work | say "943+ (as of 2026-04; program ran to 2026-08)" |
| C17 | claims.md stale NOT-STARTED rows | ignore claims.md status; sec3 §8 DONE rows correct. Still open: pruned-VGG @ 35K params; MLP @ 1.85M FLOPs |

## Mechanism claims for paper body (from B-table, all CONFIRMED)

- **B3 (+79pp isolation):** randproj+mean-pool 13.35% → +routing 97.30%
  (step978). Info IS in projections (concat 95.75%) but collapses w/o routing.
- **B6 gate-death theorem:** F.normalize(g·v)=F.normalize(v); g^K: 0.7⁸=0.058.
  Kills all 8 multiplicative-gate variants. B42: softmax mass-preserving gates
  NOT closed — open.
- **B9–B11 ΔW:** geometry essential (−76.56pp step883; −62.41pp CIFAR step915);
  |c| and reflection load-bearing; θ neutral (+0.15 T1) — simplifies out;
  variance 3.6× lower (step760, 10.2σ).
- **B13 D>K_hh iso-FLOPs:** +2.60pp; e^{D/2} fixed points (D=16 → 2,981).
- **B14 K-floor is N-dependent:** K=4 killed@N=2048 → +2.75pp viable@N=8192.
- **B12 over-smoothing K≥8** dataset-independent (steps 916/919, −15 to −75pp).
- **B18 MLP bottleneck:** h<16 collapses (h=8 45.8% → h=16 80.75% CIFAR);
  graph routing bypasses via N parallel K_in-fan-in nodes.
- **B19 GNNs fail:** GCN 48.9/GAT 48.7/GIN 15.3 vs 95.52 matched-everything.
- **B23/24 router is dense+non-selective, SMOOTHS not amplifies:** jaccard 1.0,
  separation 0.0 (step967); routing gain always negative (step951); seed Fisher
  dominant. Frame as "collective refinement", never per-class subgraphs.
- **B15 KD mechanism:** soft-label KD enables K=1; trajectory matching adds
  +0.03pp; pure-trajectory collapses to 15.54%.
- **B17 KD asymmetry:** good student (step603 +0.10pp), poor teacher at tiny
  scale (MLP h=2: 70.50 → 9.86).
- **B25 ΔW headroom shrinks with N:** +24pp @N=128 → +1.6pp @N=2048.
- **B36 novelty:** AH displacement as live routing signal — no prior art
  (Földiák/Pehlevan/Liu/Capsules/HyperGRL all differ).
- **B37 founding vision retired:** FFN swap cos 0.187 @ 4× FLOPs (step989);
  xfmr_ffn_t0 low-rank Pareto-dominates ~30σ (2026-08-18).

## Architecture facts (for §3.1 + Appendix B; source sec1b + sec_dw_proj)

- Pipeline: seed (Fourier enc + K_in=25 block-local gather, +9.83pp = largest
  single win) → K_iter=5 routing on S^{D-1} → masked mean-pool readout
  (sparsity 0.9, learned class directions W_out).
- LEARNED: W_pos (N+N_out)×D = 32,768 + θ 2,048 + W_out 160 = 34,976.
  FROZEN: conn_in, conn_hh (Watts-Strogatz, K_local=1+K_random=1), C mask.
  "No learned edge weights anywhere" — but W_pos geometry IS learned; phrase as
  "learning shapes the energy landscape, not the connectome".
- Canonical update = ΔW-proj: ΔW_ij=(W_i−W_j)/‖·‖, c_ij=Z_j·ΔW_ij,
  Z_agg=Σ Z_j|c_ij|; + leaky reflection α_r=0.5; ΔW tensor computed once per
  forward (1/5 of one routing step).
- Dead config in canon: α_turing=0 (beam/resonant machinery OFF) → appendix.
- Tiers: T0 20ep/50% (Spearman ρ=0.80 scout), T1 75ep/50%, T2 150ep/100%.
  Trained on VGG16 soft labels T=1 ≈ hard CE (peak 0.9998, B16).
- Params ≈ 33·N @ D=16. Cost fixed pre-training by (N,K_hh,D,K_iter,K_in).

## 03-fix checklist (apply before freeze)

- [x] anchor row → 95.0% / 119.5M params / 123.6M FLOPs
- [x] Linear probe → 97.12 @ 250,890 (step401 150ep)
- [x] add step887 canonical row; step89 FLOPs → 38.8M=31.4% (NOT 0.98M)
- [x] step199 → 95.52 AH-only pre-ΔW @ 34,976
- [x] MLP_37 params 37K → ~928K
- [x] section B: K_hh=2; "connectivity frozen, W_pos learned"; AH exact deltas
- [x] section D: ESC-50 step964 reframe rows
- Program scale: 943+ experiments, 2026-04-04 → 2026-08-18, step22b→step989,
  27 cataloged dead-ends / 6 failure classes, 8 datasets, 3 hardware targets.
