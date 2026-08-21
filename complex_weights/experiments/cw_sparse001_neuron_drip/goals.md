# cw_sparse001 — sparse per-batch neuron update (ISOLATION scout)

## Mechanism (the ONE variable)
Per batch, only **k of N=129 neurons** (conv output channels: filter+bias) change;
the rest are held at their pre-step values. Optimizer-agnostic, EXACT (snapshot →
opt.step() → revert unselected channels). Real net only — **no phase**, so sparse
update is the sole variable vs the FULL control.

Two selection policies:
- **roundrobin** — deterministic drip: batch t touches neurons (t..t+k) mod N.
  "minimize change slowly, structurally."
- **gradnorm** — greedy top-k by per-neuron gradient norm = the minimum change that
  moves closest to the goal (greedy coordinate descent at neuron granularity).

## Sweep
FULL (all 129, control) · k=1 rrobin · k=1 gnorm · k=13 (10%) rrobin ·
k=13 gnorm · k=64 (50%) gnorm. 1600 steps, train-n 200, 2 seeds, CDnet highway.

## Hypothesis
1. gnorm ≥ rrobin at equal k (spends the batch's update budget on the neurons that
   most reduce loss). CONFIRM/REFUTE.
2. F degrades gracefully as k↓ at fixed step budget — the accuracy-vs-sparsity curve
   has a usable knee (some k << 129 nearly matches FULL). If even k=64 gnorm craters,
   the mechanism costs too much per fixed step budget → reconsider.

## Success criteria
- Mechanism runs clean 6/6 (already smoke-verified: loss descends, no crash).
- Produce the F-vs-k curve + rrobin-vs-gnorm delta with n=2 seed spread.
- Decision: is there a k where drip ≈ FULL? does greedy beat cyclic? → informs
  whether/how to combine with phase next.

## Notes
- k=1 → each neuron updates only ~12× over 1600 steps; low is expected. Comparison is
  at FIXED step budget (does restricting change/batch hurt convergence).
- Adam moment caveat: reverting unselected VALUES leaves stale moment state for those
  channels (documented, acceptable for a first scout).
