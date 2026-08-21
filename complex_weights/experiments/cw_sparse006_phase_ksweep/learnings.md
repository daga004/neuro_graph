# cw_sparse006 — learnings (phase-net k-sweep; mechanism probe for sparse005)

All-6 phase (continuous), random policy, CDnet highway, 1600 steps, train-n 200,
4 seeds, determinism ON, lr 3e-3. N=129 channels. Probes sparse005's −1.41pp
phase×sparse super-additive penalty.

## Results (mean ± std, 4 seeds)

| config | %N | F | ΔF vs PHASE-full | std |
|---|---|---|---|---|
| PHASE full | 100 | 0.9834 | — | 0.0008 |
| PHASE + sparse k13 | 10 | 0.9674 | −1.60pp | 0.0027 |
| PHASE + sparse k26 | 20 | 0.9748 | −0.86pp | 0.0021 |
| PHASE + sparse k64 | 50 | 0.9811 | −0.23pp | 0.0009 |

## Verdict: co-adaptation hypothesis CONFIRMED (n=4)

- Monotone recovery: raising update coverage recovers phase+sparse toward
  PHASE-full. At k64 (50%) only −0.23pp off — within the 0.3pp bar.
- **Phase k-knee = k64 (50%), ~5× the real net's k13 (10%).** Real net
  (sparse004): k13 −0.18pp, k26 −0.15pp, k64 +0.08pp — tolerates 10%. Phase net
  needs 50%. Direct confirmation: phase θ are entangled (output = Σcos(θ+φ)
  couples all input phases), so freezing 90% channels/batch starves the coherent
  phase co-adaptation. Real convs update near-independently; phase does not.
- Interaction term collapses with k: at k13 = −1.41pp (sparse005), at k64 the
  combined lever vs real baseline = 0.9811 = −0.86pp, additive prediction
  (phase −0.63 + sparse-on-real@k64 +0.08 = −0.55pp) → interaction only −0.31pp.
  Near-orthogonal at high k; the destructive cancellation is a low-k artifact.

## Meaning for the combine

The two efficiency levers CAN stack, but ONLY at high update coverage on the
phase net (k≥~50%). At 10% (the real-net setting) they crater. So the combined
efficiency story is asymmetric: phase-add gives the inference-time multiply→add
win; sparse per-batch update gives a training-time write-reduction win, but on
a phase net that write-reduction is capped at ~50% (not 10%), halving the
sparse benefit vs the real net.

## Next options

1. Accept: report the two levers as viable-but-not-freely-stackable — phase
   needs k=50%, real net k=10%. Honest Pareto: don't claim 10% writes on phase.
2. Diagnostic (if pursuing): is the k-knee a stale-Adam-moment artifact? Sparse
   revert leaves optimizer moments updated for frozen channels; phase's coupled
   loss surface may punish that harder. Test: reset moment for reverted channels
   (updater option) → does phase k-knee drop toward 10%? Only worth it if the
   combine is load-bearing for the paper.
