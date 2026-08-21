# Learnings: cw_cdnet001_highway_phase

## Results (1 seed, CDnet2014 baseline/highway, 128px, 200 train / 1031 test, 800 steps)
| Config | F | dF | params |
|---|---|---|---|
| BASELINE real   | 0.9916 | —        | 23745 |
| FULL PHASE cont | 0.9817 | -0.0099  | 23873 |
| FULL PHASE 4-bit| 0.7690 | -0.2225  | 23873 |

## Match hypothesis?
- **Phase-addition preserves info on REAL data: CONFIRMED (1 seed).** Full-phase
  (every conv mul->phase-addition) loses only 0.99pp F at iso-param. Matches the
  synthetic result (-0.78pp). Core idea generalizes off synthetic.
- **4-bit roots-of-unity on real data: HYPOTHESIS FALSIFIED (as-is).** Expected
  within ~2.5pp (synthetic R=16 held to ~0.97pp). Actual -22.25pp — craters.
  Real highway needs finer phase precision than synthetic blobs, OR STE+800-step
  schedule can't train R=16 here.

## Conclusions
- The multiply->add (phasor) substitution is functionally sound on real
  segmentation, not a synthetic artifact. This is the load-bearing claim for the
  energy thesis; it survives real data.
- Quantization is the fragile axis. Synthetic over-optimistic about how few phase
  bits suffice. Precision-as-hyperparameter thesis needs real-data calibration.

## Next steps
1. Seed-replicate cont result (3 seeds) -> promote CONFIRMED from n=1.
2. Diagnose 4-bit collapse: (a) R-anneal (start continuous, tighten R over
   training) to test trainability-vs-capacity; (b) R sweep {64,32,16,8} on real
   to find the real-data bit cliff; (c) per-layer 4-bit (quantize only late
   layers) to locate where precision bites.
3. Add a second scene (e.g. pedestrians / PETS) to check scene-dependence.
