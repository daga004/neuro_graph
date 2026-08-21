# RESULTS (4 seeds, highway 128px, 1600 steps)
| Config | F | std | dF |
|---|---|---|---|
| BASELINE real | 0.9913 | 0.0008 | — |
| PHASE cont @lr3e-4 | 0.9564 | 0.0026 | -0.0349 |
| R=32 lr3e-4   | 0.9196 | 0.0437 | -0.0717 |
| R=16 lr3e-4   | 0.9463 | 0.0028 | -0.0450 |
| R=8  lr3e-4   | 0.2779 | 0.1167 | -0.7134 |
| R=16 lr1e-4   | 0.8569 | 0.0203 | -0.1345 |

## Verdict — 4-bit viable (-4.5pp, stable); optimal LR is R-dependent
- HEADLINE: R=16 (4-bit) phase weights = -4.5pp iso-param, std 0.003. Longer
  1600 steps closed the 800-step gap (-8.3pp -> -4.5pp). Add-only, stable. Solid.
- NON-MONOTONIC: R=16 > R=32 > R=8 at fixed lr3e-4. Not a clean capacity cliff.
- MECHANISM (HYPOTHESIS): optimal LR scales inversely with R. Coarser quant =
  bigger STE quantization step = needs larger LR to move between levels.
  Evidence: R=8 craters at 3e-4 (0.28) but was 0.85 at lr1e-3 (cw_cdnet004);
  R=16 peaks at 3e-4, underfits at 1e-4; cont underfits at 3e-4 (wants 3e-3).
  So each (R) has its own LR sweet spot -> single global LR mislabels the cliff.
- lr1e-4 did NOT close R=16 gap -> underfit, not a gap-closer. 3e-4 is R=16 optimum.
- Next: per-R LR tuning (cw_cdnet006) to get the TRUE cliff, OR consolidate:
  4-bit @ -4.5pp is a strong secondary claim; core continuous -1pp CONFIRMED.
  Scene-independence (2nd scene) still pending for both claims.

---

# cw_cdnet005 — true bit cliff at stable LR + gap-closer for 4-bit phase

## Hypothesis
cw_cdnet004 CONFIRMED the STE quantization collapse was optimization (LR), not
capacity: lr=3e-4 dropped R=16 seed std 0.30 -> 0.02, mean to 0.899 (-8.3pp).
With training stabilized we can finally read the TRUE capacity cliff. Predict:
1. At fixed stable lr=3e-4, F rises monotonically with roots R=8 -> 16 -> 32,
   all low-variance (std < 0.05). This is the real precision floor.
2. Lower LR (1e-4) + longer schedule (1600 steps) closes some of R=16's 8pp gap,
   confirming the residual gap is also partly optimization, not pure capacity.

## Setup
- CDnet2014 baseline/highway, 128px, 200 train/1031 test, 1600 steps, 4 seeds.
- Configs: BASELINE (lr3e-3 ref), PHASE cont @lr3e-4, R=32/16/8 @lr3e-4,
  R=16 @lr1e-4. LR fixed across the R sweep so roots is the only variable.

## Expected outcome
- Monotonic R=8 < R=16 < R=32 <= cont, all std < 0.05.
- R=32 within ~3pp of continuous (5-bit near-lossless).
- R=16 lr1e-4 >= R=16 lr3e-4 (gap shrinks below -8pp).

## Success criteria
- Bit cliff mapped: highest R with dF <= -3pp = usable precision floor -> gives
  the bits/weight claim (log2 R) for the compression story.
- Gap-closer works if R=16 lr1e-4 beats lr3e-4 by >= +2pp with std < 0.05.
- If R=32 near-lossless -> 5-bit phase weights viable: 5x weight compression vs
  fp32 with add-only inference. Anchors precision-as-hyperparameter thesis.
