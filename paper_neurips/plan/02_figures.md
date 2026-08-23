# 02 — Figures Spec (full visual expression)

Every figure: data source pinned, sketch included, HTML rendering = inline SVG
or mermaid (native in artifact). No raster images — size efficiency.

## F1 — Program map (§1). Mermaid flowchart.

```mermaid
flowchart LR
  Q[Replace dense layers\nwith cheap structure?] --> V[Vision heads]
  Q --> X[Transformer sublayers]
  Q --> E[Energy / multiply-free]
  Q --> D[New designs]
  V --> S[SGNNET routing\n96.38% @ 0.03% params]:::win
  V --> L[LOC locality\n96.96% @ 0.04% params]:::win
  V --> G[GLNN→MLP distill\n97.81% > scratch]:::win
  V --> C100[CIFAR-100\n−2pp structural]:::edge
  X --> RB[Rank boundary\nPR<0.9 → low-rank wins]:::kill
  X --> GPT[GPT-2 FFN swap\ncos 0.19 vs 0.58]:::kill
  E --> PA[Phase accuracy\n−1.07pp iso-param]:::win
  E --> PQ[4-bit phase\n−4.5pp]:::win
  E --> EN[GPU energy\nFMA cheapest, 4–8×]:::kill
  D --> DC[dot-cross\nkilled in 1 day, 0 GPU-h]:::kill
  V --> AUD[Audio: seeding +19pp,\nrouting −4.75pp]:::edge
  V --> MOD[TS/Text\nno transfer]:::kill
  classDef win fill:#1a7f37,color:#fff
  classDef kill fill:#b91c1c,color:#fff
  classDef edge fill:#b45309,color:#fff
```

## F2 — Kill-gate pipeline (§2). Mermaid.

```mermaid
flowchart TD
  I[Idea] --> EV[Envelope math\nparity, width, rank]
  EV -->|fails| K1[KILLED — 0 GPU-h]
  EV --> N[Nulls: linear probe,\nrandom features, iso-param]
  N -->|no gap| K2[KILLED]
  N --> T0[T0: 1 seed]
  T0 --> T1[T1: n=3 + std]
  T1 --> T2[T2: multi-seed,\nfull Pareto row]
  T2 --> RT[Adversarial red-team]
  RT --> P[CONFIRMED claim\n+ script per number]
```

## F3 — Pareto scatter: accuracy vs params, Imagenette head (§3). Inline SVG.

Log-x scatter. Points (params, acc, label) — canon per 05:
| Point | Params | Acc | Role |
|---|---|---|---|
| VGG16 FC head | 119.5M | ~95.0% | dense anchor |
| Linear probe | 250,890 | 97.12% | null |
| RandProj concat ctrl | ~40K | 95.75% | null (not param-matched) |
| LOC champion T2 | 47,370 | 97.68%±0.05 | C2 headline |
| GLNN MLP h=37 student | ~928K | 97.81% | C3 |
| SGNNET canonical (step887) | 34,976 | 96.38% | C1 headline |
| SGNNET K=1 KD (step605) | 34,976 | 95.95% | C1 cheapest |
| SGNNET step205 (N4096) | 69,792 | 97.17% | C1 |
| SGNNET +aug (step276/287) | 69,792 | 97.68% | C1 (mark aug) |
| SGNNET step89-A (D=64) | 529K | 97.86% | C1 ceiling |
No-aug Pareto front: 34,976/96.38 → 47,370/97.68 → 529K/97.86 (step205
69,792/97.17 and aug 69,792/97.68 now dominated — plot off-front, grey).
Dashed y=95.0 dense line; dotted y=97.12 probe line (honesty anchor).
Second panel (small): FLOPs axis — ncu 1.85M (0.75% @ 96.38%), ~0.20M
(0.16% analytic @ 95.95%).

## F4 — Rank boundary crossover (§4.1). Inline SVG line chart.

x = eff_rank (log): 2.5, 33.1, 462.8, 810.7, 896. y = cos sim to target.
lowrank: .9702, .9651, .7125, .3892, .1814 | monarch: .6308, .5889, .3465,
.261, .2548. Crossing between 810.7 and 896 → shade "structure wins" sliver
right of ~0.9·D; arrow marking real FFN target PR=0.296·D deep in low-rank
zone. This is the money figure.

## F5 — Energy bars (§4.4). Inline SVG horizontal bars, log or linear pJ.

Panel A (ALU-isolated pJ/op, 5060 Ti): FMA 2.06 | ADD 8.7 | L1/AdderNet 13.2
| SHIFT 16.8 (values = ratio×2.06; verify exact pJ from cw_energy003).
Panel B (pJ/MAC fused): mul 2096.7 | phase-LUT 8784.5 | live-cos best 2.9×.
Panel C (throughput slowdown ×): Apple CPU 4.71 | MPS 3.76 | CUDA 3.74.
Caption: "the multiply you want to delete is already the cheapest thing."

## F6 — Bit-cliff (§3.4). Inline SVG small line chart.

x = bits/weight (continuous, 5(R=32), 4(R=16), 3(R=8)); y = F-measure.
Continuous .9794, R=16 .9463, R=32 < R=16, R=8 craters @ lr3e-4 (get exact
R=32/R=8 numbers from cdnet005 via digest or mark approx). Two lines: lr3e-3
(collapse, std bars huge) vs lr3e-4 (stable) — shows optimization-not-capacity.

## F7 — Dot-cross kill timeline (§5). Mermaid timeline or simple flow.

```mermaid
timeline
  title One day, zero GPU-hours
  Morning : Proposal — dot+cross bilinear stages
  Midday : Parity proof f(−x)=f(x) : Width doubling 1024→260K
  Afternoon : Taylor claim false : int8 kurtosis 3→5.9e4
  Evening : Prior art QPU CVPR-2020 : VERDICT — killed
```

## F8 — Routing isolation waterfall (§3.1). Inline SVG.

Bars: random-proj+mean-pool 13.35% (chance line) → +routing 97.30% (@67K) →
concat control 95.75% (@40K, not param-matched — label both). Big bracket
"+79pp = the routing signal". Simplest, most persuasive visual in the paper —
consider promoting to Figure 1 inset.

## Tables (typeset, not figures)

- T1 master Pareto (§3): all F3 rows + FLOPs/wall/mem where measured.
- T2 walls/ablations (§3.1): F.normalize, anti-Hebbian sign, pooling — Δpp.
- T3 boundary summary (§4): boundary | evidence | crossover | status. 4 rows.
- T4 prior-art gap (§3.1/§7): 5 papers × what differs (Földiák 1990, Pehlevan
  2015/2018, Liu 2017 hyperspherical, Capsules 2017 route-TO-agreement,
  HyperGRL 2512.24062).
- T5 negative-results ledger (appendix): every KILLED claim, one row each.

## HTML rendering rules

- Charts: hand-written SVG (~1–2KB each), currentColor strokes, CSS vars for
  theme; no chart lib. Mermaid only where topology > precision (F1, F2, F7).
- Every number in a figure hover-titles its step ID (provenance affordance).
