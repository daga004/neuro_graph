# RESULTS (3 seeds, highway 128px, 800 steps)
| Config | F | dF |
|---|---|---|
| BASELINE real  | 0.9902 +/-0.0005 | — |
| PHASE cont     | 0.9794 +/-0.0017 | -0.0107 |
| PHASE R=64 6b  | 0.9177 +/-0.0784 | -0.0725 |
| PHASE R=32 5b  | 0.7801 +/-0.1819 | -0.2100 |
| PHASE R=16 4b  | 0.6983 +/-0.2075 | -0.2918 |
| PHASE R=8  3b  | 0.7566 +/-0.0823 | -0.2336 |

## Verdict
- Phase-addition CONFIRMED (n=3): -1.07pp iso-param, std 0.17pp. Paper claim solid.
- Quantization collapse = TRAINABILITY not capacity (HYPOTHESIS->supported):
  quantized std 0.08-0.21 (baseline 0.0005) + non-monotonic (R=8 mean > R=16).
  Capacity cliff would be low-variance monotonic. Naive STE unstable on real data.
  Synthetic R=16-holds was easy-task luck (now STALE for real data).
- Next: R-annealing (cw_cdnet003) to test if capacity suffices once optimization
  is stabilized.

---

# cw_cdnet002 — highway 3-seed replication + real-data bit-cliff sweep

## Hypothesis
1. cw_cdnet001's continuous phase-addition result (-0.99pp vs real baseline)
   replicates across 3 seeds -> promote CONFIRMED (n=3).
2. The 4-bit collapse (-22pp) is a genuine real-data bit cliff, not seed noise.
   Sweeping R=64/32/16/8 locates where phase precision starts to bite on real
   texture (synthetic held down to R=16; real should break earlier).

## Setup
- CDnet2014 baseline/highway, 128px, 200 train / 1031 test, 800 steps.
- 6 configs x 3 seeds: BASELINE real, PHASE cont, PHASE R=64/32/16/8.
- Report F mean+/-std per config; dF vs baseline mean.

## Expected outcome
- PHASE cont: dF around -1pp, std small -> CONFIRMED.
- R=64/32: near-continuous. R=16: large drop (repro of -22pp). R=8: worse.

## Success criteria
- CONFIRMED phase-addition if PHASE cont dF >= -1.5pp AND std < 0.5pp.
- Bit cliff mapped: identify highest R with dF <= -2pp (usable precision floor).
- If R=64/32 also crater -> collapse is STE trainability, not capacity.
