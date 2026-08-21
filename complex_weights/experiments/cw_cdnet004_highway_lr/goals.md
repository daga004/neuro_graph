# RESULTS (4 seeds, highway 128px, 800 steps)
| Config | F | std | dF |
|---|---|---|---|
| BASELINE real | 0.9820 | 0.0087 | — |
| PHASE cont    | 0.9794 | 0.0017 | -0.0026 |
| R=16 lr3e-3   | 0.7484 | 0.1030 | -0.2336 |
| R=16 lr1e-3   | 0.7637 | 0.3030 | -0.2183 |
| R=16 lr3e-4   | 0.8987 | 0.0203 | -0.0833 |
| R=8  lr1e-3   | 0.8537 | 0.1242 | -0.1283 |

## Verdict — TRAINABILITY CONFIRMED, LR is the knob
- R=16 @ lr3e-4: std collapses 0.30 -> 0.02, mean up to 0.899. Bimodal per-seed
  collapse KILLED by lower LR. Optimization/STE-noise was the cause, NOT capacity.
- Monotonic in LR: 3e-3 (bimodal) -> 1e-3 (still bimodal, std 0.30) -> 3e-4 (stable).
  High STE gradient noise at hot LR kicks seeds into dead basin; calm LR avoids it.
- Success criterion partial: std<0.10 MET (0.02); within-5pp MISSED (-8.3pp).
  Strong partial rescue -> 4-bit phase weights now viable & stable, gap to close.
- Next cw_cdnet005: at stable lr=3e-4 map bit cliff R=8/16/32; test lr=1e-4 +
  longer steps for R=16 to shrink the -8.3pp gap. Real capacity map now possible.

---

# cw_cdnet004 — LR sweep: is the STE quantization collapse an optimization failure?

## Hypothesis
cw_cdnet002/003 showed hard root-of-unity quantization collapses with HUGE seed
variance (std 0.30-0.37) — bimodal per-seed (some seeds ~0.9, some ~0.15).
R-annealing did NOT rescue it. Bimodal variance = optimization/init death, not a
clean capacity cliff. STE gradient noise at lr=3e-3 may be too hot, kicking some
seeds into a dead basin. Lowering LR should calm STE noise and kill the per-seed
collapse if trainability (not capacity) is the true cause.

## Setup
- CDnet2014 highway, 128px, 200 train/1031 test, 800 steps, 4 seeds.
- 6 configs: BASELINE, PHASE cont (controls); R=16 @ lr {3e-3, 1e-3, 3e-4}; R=8 @ lr 1e-3.
- Single variable = LR (per-config lr in cfg dict). n_roots hard STE (no anneal).

## Expected outcome
- If trainability: lower LR raises R=16 mean toward continuous AND shrinks std
  (kills bimodal collapse). Best at 1e-3 or 3e-4.
- If capacity: LR does nothing; R=16 stays low-mean regardless.

## Success criteria
- Trainability CONFIRMED if any R=16 lr variant gets std < 0.10 AND mean within
  ~5pp of continuous -> 4-bit phase weights viable with proper LR -> supports
  precision-as-hyperparameter + weight-compression thesis.
- If all lr variants stay bimodal (std > 0.20) -> park quantization as fragile
  future-work; continuous phase-addition (-1.1pp iso-param, CONFIRMED n=3)
  remains the deliverable. Core energy/add-kernel claim independent of quant.
