# Readout weight-sparsity (glam_step010b) — generality / novelty measurement

**Question (user):** is weight-RReLU-on-readout a *general* step-improvement, or overfit to one
problem type? Measured via two falsification axes — both fire. **Verdict: over-parameterization
harvesting, regime-specific. NOT a general new mechanism.** CONFIRMED (T0 3-seed A-axis; T0
seed-42 C-axis, monotonic).

## Method under test
`src/sgnnet/weight_leaky.py::LeakyPrunedLinear` gates LOC champion readout `Linear(4096,C)`
weights by global magnitude quantile at sparsity `s`; train soft-leaky (log-anneal slope
1→1e-3, STE), infer HARD {0,1} = real zeros. Imagenette C=10 headline: s0.9 = −0.22pp @ 4.5×
readout compress.

## Axis A — novelty vs plain pruning (Imagenette C=10, R1 s0.9, T0 20ep/50%, seeds 42/43/44)
Zero-code baselines via `--a0/--a1` slope endpoints (slope≡gate multiplier).

| arm | flags | acc% | read |
|---|---|---|---|
| one-shot magnitude prune (train dense) | a0=a1=1.0 | 92.98 ±1.23 | naive |
| hard-from-start (mask+STE ep0) | a0=a1=1e-3 | 96.77 ±0.15 | — |
| OURS leaky-anneal | a0=1.0 a1=1e-3 | 96.62 ±0.14 | ties hard-start |

- **PARTIAL PASS.** Ours beats naive one-shot prune **+3.6pp** → method ≠ plain magnitude
  pruning. ✓ CONFIRMED.
- **But the anneal is INERT** — hard-from-start (96.77) ties/beats ours (96.62). The mechanism
  reduces to "STE training under a fixed hard magnitude mask" = established straight-through /
  learned-threshold pruning (LTP). The leaky-anneal schedule adds nothing → **no NEW mechanism**.
  CONFIRMED. Kill the anneal on parsimony; keep hard-mask-from-start.

## Axis B — is the "free compression" a C=10 over-param artifact? (T0 20ep/50%, seed 42)

| dataset | C | R0 dense | s0.9 Δ | s0.95 Δ | s0.97 Δ |
|---|---|---|---|---|---|
| Imagenette | 10 | 97.68 | −0.22 | −0.73 | −1.18 |
| CIFAR10 | 10 | 85.60 | −1.79 | −2.75 | −5.16 |
| CIFAR100 | 100 | 63.97 | **−5.78** | −10.95 | −14.85 |

- **FAILS.** The s0.9 break-point does NOT hold as the readout becomes rank-loaded. −0.22pp
  (Imagenette) → −5.78pp (C=100). CONFIRMED, monotonic in `s` at every C.
- Penalty tracks **how hard the readout works** (∝ dense R0 headroom), not C alone: two C=10
  datasets differ (Imagenette −0.22 vs CIFAR10 −1.79) because Imagenette's 10 easy classes leave
  `Linear(4096,10)` far more over-parameterized than CIFAR10's harder 10.
- R2 (randomized) ties R1 (det) at every (C,s) → **randomization dead confirmed a 3rd time.**

## What this means
The 4.5× "near-free" readout compression on Imagenette was **harvesting the rank-≤C
over-parameterization** of a wide `Linear(4096,10)` readout on an easy task — not a general
property of the mechanism. It is a **legitimate deployment win in that regime** (VGG16 FC-head on
10-class Imagenette IS exactly such a regime — the paper's vehicle), but it is **not a new
discovery that gives a general step-improvement in DL**. As soon as the readout carries real rank
load (more classes / harder task), the compression costs accuracy proportionally.

The general parameter-efficiency win via **locality + information merging** is the **LOC/GLAM
backbone itself** (97.68% @ 47K params, Pareto-dominant) — the readout weight-sparsity is a
regime-specific bonus stacked on top, not the discovery. Generality effort should target the
backbone mechanism, not this add-on. See [[glam_results_imagenette]], [[glam_grouped_multiplicative_routing]].

## Responsibility → params (the /goal): random k-class subsets of CIFAR100
**Q (user):** is param-collapse driven by model *responsibility* (# classes k), not the dataset?
"Collapsing responsibility collapses params — fair?" Test both approaches. Same CIFAR100
features throughout; only k varies (random draws, labels remapped 0..k-1). T0 20ep/50%/seed42.

| k | LOC R0 | R1 s0.9 | Δrdout | plain LIN | param× | Δbb |
|---|---|---|---|---|---|---|
| 10 (draw s0) | 92.90 | 91.50 | −1.40 | 92.60 | 5.3× | +0.30 |
| 10 (draw s1) | 88.10 | 84.60 | −3.50 | 87.80 | 5.3× | +0.30 |
| 50 (draw s0) | 72.88 | 69.22 | −3.66 | 74.06 | 5.9× | −1.18 |
| 100 (full)   | 63.97 | 58.19 | −5.78 | 65.33 | 6.0× | −1.36 |

- **Approach A (readout weight-sparsity) = responsibility mechanism, PARTIAL YES.** Δrdout
  penalty grows with k (−1.40 → −5.78): fewer classes ⇒ `Linear(4096,k)` is rank-≤k
  over-parameterized ⇒ more compressible near-free. Collapsing responsibility DOES collapse the
  compressible-readout budget. **Caveat CONFIRMED:** the two k=10 draws differ (−1.40 vs −3.50),
  so raw k is confounded by per-class difficulty — the readout penalty tracks *how hard the
  readout works* (headroom), of which k is only one driver. Fair to say "fewer classes ⇒ more
  free readout compression"; NOT fair to attribute it to k alone.
- **Approach B (LOC backbone) = k-INDEPENDENT param FACTOR.** param× stays 5.3–6.0× across the
  whole k-axis; the backbone compresses the *feature* dim (25088→4096), not the *class* dim, so
  its param saving does not depend on responsibility. Only the accuracy cost (Δbb) grows with
  difficulty (+0.3 easy → −1.36 at k=100). So the two mechanisms answer the /goal oppositely:
  responsibility collapses **A's** budget but not **B's** factor.
### Nested-ordering trajectory — 5 random orderings, cumulative k (draw-confound removed)
`ktraj.py`, T0 20ep/50%, 5 seeds = 5 random class permutations, prefixes k=2,5,10,20,40,70,100
(each k ⊇ smaller). mean±std over orderings; std tightens as k grows (fewer draws to vary).

| k | LOC R0 | R1 s0.9 | Δrdout | plainLIN | Δbb | param× |
|---|---|---|---|---|---|---|
| 2 | 97.10±2.27 | 96.40 | −0.70 | 97.20 | −0.10 | 3.44 |
| 5 | 93.52 | 92.08 | −1.44 | 93.84 | −0.32 | 4.67 |
| 10 | 88.74 | 87.62 | −1.12 | 88.72 | +0.02 | 5.30 |
| 20 | 83.25 | 81.82 | −1.43 | 83.65 | −0.40 | 5.68 |
| 40 | 75.68 | 72.71 | −2.96 | 75.91 | −0.23 | 5.89 |
| 70 | 69.17 | 64.80 | −4.37 | 69.07 | +0.10 | 5.99 |
| 100 | 63.71±0.33 | 58.28±0.11 | −5.42 | 63.39±0.18 | +0.31 | 6.03 |

**CONFIRMED (5-ordering T0):** the /goal answer splits by approach.
- **A (readout-sparsity) IS responsibility-driven.** Δrdout −0.70 → −5.42pp as k grows (one k=10
  dip, within std). The near-free readout compression is the rank-≤k over-param headroom of
  `Linear(4096,k)`, which shrinks as responsibility k rises. **"Collapsing responsibility collapses
  the compressible-readout budget" = FAIR for A.**
- **B (LOC backbone) is responsibility-INDEPENDENT.** Δbb ≈0 at every k (−0.40…+0.31, all noise):
  backbone matches plain linear at all k, a free param cut. Its param× (3.44→6.03) rises only by
  the **arithmetic** feature-dim ratio 25088/4096≈6.1 — not by responsibility. B collapses
  *feature*-dim params; k does not drive it. **NOT fair to call B's saving responsibility-driven.**

Bottom line: A collapses the **class-dim** (responsibility-coupled, C-fragile — same axis as the
Axis-B C-sweep above); B collapses the **feature-dim** (responsibility-free, ~0 acc cost, the
general win). Data `results/glam/ktraj_t0_seed{0..4}__*.json`; subset draws
`results/glam/{glam_step010,linprobe}_*sub*`. Both stores CIFAR100, features fixed, only k varies.

### T1 promotion (paper-bound) — 5 orderings, 75ep/50%
Same nested-ordering trajectory promoted to T1 for the paper. CONFIRMS the T0 split, sharper.

| k | LOC R0 | R1 s0.9 | Δrdout | plainLIN | Δbb | param× |
|---|---|---|---|---|---|---|
| 2 | 97.20±2.01 | 97.10 | −0.10 | 97.30 | −0.10 | 3.44 |
| 5 | 93.44 | 92.88 | −0.56 | 94.24 | −0.80 | 4.67 |
| 10 | 89.00 | 87.36 | −1.64 | 89.04 | −0.04 | 5.30 |
| 20 | 83.25 | 81.19 | −2.06 | 83.88 | −0.63 | 5.68 |
| 40 | 75.76 | 71.59 | −4.17 | 76.51 | −0.75 | 5.89 |
| 70 | 68.88±0.92 | 63.33 | −5.55 | 70.28 | −1.41 | 5.99 |
| 100 | 63.17±0.20 | 57.19±0.17 | −5.97 | 65.37±0.28 | −2.20 | 6.03 |

**CONFIRMED (5-ordering T1):**
- **A responsibility-driven, sharper:** Δrdout −0.10 → −5.97pp, cleanly monotonic (T0 k=10 dip gone).
- **B: param SAVING responsibility-INDEPENDENT (param× 3.44→6.03 = arithmetic 25088/4096, identical
  to T0), but accuracy COST now grows with k** — Δbb −0.10 → −2.20pp at k=100 (vs ~0 at T0). More
  epochs (75 vs 20) let plain `Linear(25088,k)` exploit its 6× params on the hard high-k tasks;
  matches the standalone backbone T1 result (LOC vs Linear C=100 = −2.08pp). So B is a genuine
  Pareto tradeoff at high k (6× params for ~2pp), NOT a free lunch — but the *param factor* itself
  is still k-independent. A's readout budget genuinely collapses with responsibility; B's feature
  compression is fixed-factor and only its accuracy price tracks difficulty.

Data `results/glam/ktraj_t1_seed{0..4}__*.json`.

### Approach C — activation RReLU→hard-ReLU (energy arm, 5 orderings, T0 20ep/50%)
Coverage of the third top candidate (user Q: were all candidates swept vs responsibility?). Anneal
GLAM leaky slope 1.0→1e-5 log-linear over training; infer HARD ReLU (real zeros). Score = Δacc vs
LOC R0 dense + activation zero-fraction (energy proxy).

| k | LOC R0 | ACT hard | Δact | zero_frac |
|---|---|---|---|---|
| 2 | 97.10±2.27 | 97.10 | +0.00 | 0.474±0.03 |
| 10 | 88.74 | 88.78 | +0.04 | 0.318±0.02 |
| 40 | 75.68 | 75.58 | −0.10 | 0.268±0.01 |
| 100 | 63.71±0.32 | 63.37±0.44 | −0.34 | 0.322±0.01 |

- **Hard-ReLU inference is accuracy-FREE at every k** (Δact +0.00 → −0.34pp; noise). The
  train-soft/infer-hard schedule buys real zeros at essentially no cost even at k=100. CONFIRMED T0.
- **But zero_frac 0.27–0.47 sits AT/BELOW the ~0.50–0.52 plain-norm→ReLU baseline** — the anneal does
  NOT push sparsity above what plain ReLU already gives. Energy arm earns no *extra* zeros.
- **Activation sparsity is responsibility-INDEPENDENT** — zero_frac does not rise with k (falls 0.47→0.27
  then flat). Unlike A's class-dim budget, activation zeros do not track responsibility. Verdict: free
  hardness (safe to ship real zeros), not a responsibility lever. Data `results/glam/ktraj_t0act_seed{0..4}__*.json`.

### Approach D — ΔW-proj / anti-Hebbian graph routing (5 orderings, T0 20ep/50%)
Fourth top candidate. SGNNET_SmallWorld graph: base = param-free neighbour-sum route vs ΔW-proj
(`Z_nb·proj_coeff.abs()`, the +1.49pp survivor). dw body params k-fixed (~33K); readout ∝ k.

| k | BASE (param-free) | DW (ΔW-proj) | Δdw | dw_par |
|---|---|---|---|---|
| 2 | 52.30±2.11 | 96.40±3.75 | +44.10 | 34,848 |
| 10 | 19.60±2.94 | 78.60±3.05 | +59.00 | 34,976 |
| 40 | 6.78±0.86 | 53.05±1.91 | +46.27 | 35,456 |
| 100 | 2.88±0.14 | 33.86±0.14 | +30.98 | 36,416 |

- **Base param-free route = pure CHANCE at every k** (≈1/k). Bare graph without learned routing is
  dead; ΔW-proj is MANDATORY, not an increment. CONFIRMED T0 5-seed.
- **Δdw is not a responsibility→param lever:** dw body params k-independent (~33K, only readout ∝ k,
  like B); benefit non-monotonic (peaks +59pp@k10, falls to +31@k100 — difficulty, not k-linear).
- **Graph ≪ LOC at high k:** DW 33.9%@k100 ≪ LOC R0 63% ≪ Linear 65%. ΔW-proj makes the graph *work*,
  but backbone B is the stronger efficient arch here. Data `results/glam/ktraj_t0dw_seed{0..4}__*.json`.

## Backbone IS general (the resolving control) — LOC vs param-matched plain Linear(25088,C)
Same T0 recipe (20ep/50%/seed42/AdamW+OneCycle). LOC = GLAMNet L1 P512 d_out8 M16 (locality +
shared-pool merge front-end, then Linear(4096,C)). Plain = dense `Linear(25088,C)`.

| dataset | C | LOC acc% | LOC par | LIN acc% | LIN par | Δacc | param× |
|---|---|---|---|---|---|---|---|
| Imagenette | 10 | 96.97 | 47,370 | 97.02 | 250,890 | −0.05 | 5.3× |
| CIFAR10 | 10 | 85.60 | 47,370 | 86.86 | 250,890 | −1.26 | 5.3× |
| CIFAR100 | 100 | 63.97 | 416,100 | 65.33 | 2,508,900 | −1.36 | **6.0×** |

- **The locality+merge backbone gives a STABLE 5–6× param cut across the whole C-axis and
  difficulty range** — including rank-loaded C=100 where the readout weight-sparsity add-on
  collapsed (−5.78pp). **CONFIRMED T1 3-seed on the decisive C=100 case: LOC 63.70 ±0.15 vs plain
  Linear 65.78 ±0.17 = −2.08pp @ 6.0× param cut** (75ep/50%). The param-reduction FACTOR is
  C-stable (~5–6×); the accuracy COST scales with task difficulty: ≈0pp (Imagenette easy, readout
  over-param) → −2.08pp (CIFAR100 hard). A genuine Pareto tradeoff, not a free lunch on hard tasks.
- **Contrast is the whole point:** the add-on's benefit is C-fragile (−0.22→−5.78pp); the
  backbone's tradeoff is C-stable. The GENERAL parameter-efficiency discovery via locality +
  information merging is the **backbone**, not the readout trick. This is what the /goal names.
- Baseline script `scratchpad/linprobe.py`; LOC via `--arm R0`. Results
  `results/glam/linprobe_lin{img,c10,c100}_*.json`, `glam_step010_R0_t0imgloc_*`.

## Scripts / data
`scripts/glam/glam_step010_weight_rrelu_t0.py` (--sweep --store <h5> --a0/--a1). Stores:
data/store.h5 (Imagenette), data/store_cifar10.h5, data/store_cifar100.h5. Result JSONs:
`results/glam/glam_step010_*_t0{oneshot,hardstart,anneal,c10,c100}_*.json`.
