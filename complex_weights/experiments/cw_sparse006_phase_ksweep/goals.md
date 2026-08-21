# cw_sparse006 — phase-net k-sweep (mechanism probe for sparse005 cancellation)

## Hypothesis
sparse005 found PHASE+sparse@k13 = -2.22pp vs -0.81pp additive prediction
(interaction -1.41pp). HYPOTHESIS: phase theta are entangled (output = sum
cos(theta+phi) couples all input phases), so restricting to 10% channel-writes/
batch starves the coherent-phase co-adaptation. Prediction: the phase net has a
HIGHER k-knee than the real net (real knee = k13, sparse004). Raising k should
recover PHASE+sparse toward PHASE-full.

## Configs (4 seeds, determinism ON, lr 3e-3, all-6 phase continuous)
PHASE full · PHASE+sparse(k13,10%) · +sparse(k26,20%) · +sparse(k64,50%)

## Priors
- PHASE full = -0.63pp vs real baseline (sparse005)
- PHASE + sparse k13 = -2.22pp (sparse005) — the anomaly
- Real net: k13 knee -0.18pp, k64 +0.08pp (sparse004)

## Expected outcome / success criteria
- If PHASE+sparse recovers monotonically toward PHASE-full as k rises, and
  k64 approx PHASE-full (within ~0.3pp) -> co-adaptation CONFIRMED: phase needs
  >=~50% update coverage; combined lever viable only at high k.
- If even k64 stays far depressed (~ -1.5pp+ below PHASE-full) -> cancellation
  is deeper than update-coverage; sparse update fundamentally incompatible with
  phase training. Kill the combine.

## Reproduce
scp cdnet_runner.py + deps to <work_dir> root, this script to
<work_dir>/experiments/cw_sparse006_phase_ksweep/, then:
  venv/bin/python3 experiments/cw_sparse006_phase_ksweep/cw_sparse006.py \
    --scene <highway> --steps 1600 --train-n 200 --seeds 4
