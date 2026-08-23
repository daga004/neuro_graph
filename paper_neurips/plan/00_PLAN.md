# NeurIPS Paper Plan — "The Price of Structure"

**Working title:** The Price of Structure: A Measured Map of When Sparse, Structured,
and Multiply-Free Layers Beat Dense Ones
**Subtitle:** Positive artifacts and falsified boundaries from a kill-gated research program
**Venue:** NeurIPS main track (analysis/empirical) or Datasets & Benchmarks. Backup: TMLR.
**Author:** Dhiraj (IndraAstra). **Date opened:** 2026-08-22.
**Plan files:** 00_PLAN (this), 01_structure.md, 02_figures.md, 03_results_tables.md.

## One-line thesis

Structured replacements for dense layers win exactly where the target map is
high-participation-rank, FC-heavy, and judged at the head — and lose everywhere else;
we map both regimes with measured accuracy, params, FLOPs, wall-clock, and Joules.

## Why this is NeurIPS-worthy (positioning)

1. **Positive artifacts, not just ablations:** three trained-from-scratch heads that
   Pareto-dominate dense FC on vision (SGNNET 96.38%±0.18 @ 34,976 params = 0.029%,
   +1.38pp over dense head, ceiling 97.86% @ 529K; LOC T2 97.68%±0.05 @ 47,370 = 0.04%;
   GLNN-distilled MLP 97.81% exceeding scratch). One novel primitive with a
   completed no-prior-art search (anti-Hebbian ΔW routing on S^{D-1}).
   Honesty anchor: the 250K-param linear probe scores 97.12% — printed, not hidden;
   canonical SGNNET beats it on params 7.2× and peak-mem, larger configs beat it on acc.
2. **Boundary results with mechanisms, not anecdotes:** four falsified frontiers
   (rank, class-count, modality, hardware), each with the causal mechanism identified
   and a measured crossover — the field publishes wins; the map of where wins are
   impossible is the scarcer good.
3. **Methodology as contribution:** the kill-gate pipeline (envelope → iso-param null
   → tiered T0/T1/T2 multi-seed → wall-clock gate → adversarial red-team) killed a
   full architecture proposal (dot-cross) in one day at zero GPU cost. Reproducible:
   every number ships with its step-ID script.
4. Honesty economics: every claim tagged CONFIRMED/HYPOTHESIS/KILLED with n-seed
   variance. Negative results retained in scope (audio, time-series, text).

## Contribution list (abstract bullets)

- C1 (artifact): random-graph routing head — fixed random connectivity, learning in
  routing dynamics not weights (+79pp routing-isolation result), novel anti-Hebbian
  displacement routing primitive.
- C2 (artifact): shared-pool locality head — accuracy/param Pareto frontier of the
  VGG16 FC head, champion T2 97.68%±0.05 @ 47,370 params.
- C3 (artifact): phase-addition conv — multiply→add holds accuracy iso-param (−1.07pp,
  n=3) and survives 4-bit weights (−4.5pp); energy value is hardware-conditional.
- C4 (map): the four boundaries — (i) participation-rank crossover ≥~0.9 for
  structured-vs-low-rank, real transformer sublayers sit at 0.296; (ii) readout rank
  irreducible at class count C; (iii) routing gains are modality-specific (vision
  spatial structure); (iv) on commodity GPUs FMA is the cheapest op — every
  multiply-free scheme measured costs 4–8× more energy.
- C5 (method): the kill-gate pipeline + one-day design-kill case study (dot-cross:
  exact even-parity proof f(−x)=f(x), width-doubling contradiction, Taylor-claim
  falsification).

## Claim → evidence map (provenance = step IDs, see 03_results_tables.md)

| Claim | Evidence | Status |
|---|---|---|
| C1 accuracy | step887 (3 seeds), step89-A, step978, step800 ncu, step760 | CONFIRMED multi-seed |
| C1 novelty | lit search 2026-04-15, 5-paper gap table | NOVEL |
| C2 frontier | glam-t0-verdict, step007 capacity sweep, 4 clean negatives | CONFIRMED |
| C3 accuracy | cw_cdnet001–005 | CONFIRMED n=3 |
| C3 energy verdict | cw_energy001–003, cw_platform001 | CONFIRMED (GPU kill) |
| C4-i rank boundary | structured_vs_lowrank_rank_sweep (Qwen2.5-0.5B blk23 SVD), step989 | CONFIRMED |
| C4-ii readout rank | GLAM low-rank readout kill (ro=16/32 crash) | CONFIRMED |
| C4-iii modality | ESC-50, NIFTY50 ts_step030, text negative | CONFIRMED |
| C4-iv hardware | cw_energy003 pJ table, cw_platform001, cw_gpu001 | CONFIRMED |
| C5 case study | dot-cross 5-agent analysis 2026-08-22, numeric proofs | CONFIRMED |

## Known gaps (Limitations section — state, do not hide)

- Scale rungs R2/R3 (ImageNet-100/1k, AlexNet/ResNet backbones) planned, NOT run.
- Param-matched attention-readout ablation open (current claim scoped to our setup).
- CDnet scene-independence blocked (host unreachable); highway-only.
- Compounding-interference magnitudes are N=1024 single-budget (HYPOTHESIS at N≥2048).
- Per-R learning-rate map for the true bit-cliff (cw_cdnet006) not run.
- Softmax mass-preserving gates not closed by gate-death theorem (B42, untested).
- step990 additive-dynamic + step991 Hebbian rewiring designed, never launched.

## Build pipeline for deliverables

1. Plans (these files) — DONE when 01–03 written.
2. Opus red-team pass: verify every number in 03 against source docs; fix.
3. Single-file HTML paper (paper_neurips/paper.html → artifact): captivating,
   size-efficient — inline SVG charts, mermaid for diagrams, no external assets.
4. Graphiti few-shot distillation: 3 episodes (thesis+claims, numbers, boundaries)
   group_id=dhiraj.

## Style invariants

- Every number carries provenance (step ID) and seed count.
- KILLED results get equal typographic weight to CONFIRMED wins.
- No claim outside measured scope (vision heads; GPU hardware; stated datasets).
