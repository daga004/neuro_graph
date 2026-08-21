# cw_sparse005 — combine phase-addition x sparse per-batch update (2x2)

## Hypothesis
The two efficiency levers are ORTHOGONAL and compound ~additively. Signal paths:
phase = conv FORWARD math change (multiply→add, sum cos(θ+φ)); sparse = restricts
WHICH params move per batch. Different mechanisms → gate-death/co-adaptation
cancellation should NOT apply. Expected PHASE+sparse ≈ baseline + Δphase + Δsparse.

## Configs (4 seeds, determinism ON, lr 3e-3, all-6 layers phase continuous)
BASELINE real full · real+sparse(k13) · PHASE full · PHASE+sparse(k13)

## Priors (isolated)
- Δphase (continuous, all-6): ≈ −1.0pp iso-param (cdnet001-003)
- Δsparse (random@k=13, 10%): −0.18pp (sparse003/004)

## Expected outcome
PHASE+sparse ≈ −1.1 to −1.2pp vs baseline. If it craters far below additive →
levers cancel (revisit compounding). If ≈ additive → both stack cleanly: a
multiply→add conv trained with 10% weight-writes/batch at ~iso-accuracy.

## Success criteria
- |actual − additive prediction| < ~0.3pp across 4 seeds → orthogonal CONFIRMED.
- PHASE+sparse within ~1.2pp of baseline → the combined efficiency story holds.

## Reproduce
scp cdnet_runner.py + deps to <work_dir> root, this script to
<work_dir>/experiments/cw_sparse005_phase_combine/, then:
  venv/bin/python3 experiments/cw_sparse005_phase_combine/cw_sparse005.py \
    --scene <highway> --steps 1600 --train-n 200 --seeds 4
