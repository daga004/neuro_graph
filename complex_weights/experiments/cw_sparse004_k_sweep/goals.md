# cw_sparse004 — sparsity knob k-sweep (random policy)

## Hypothesis
Sparse per-batch update degrades gracefully with k (neurons/batch). random @
k=13 cost only −0.18pp (sparse003). Sweeping k down should reveal a Pareto knee
where F craters as coverage per neuron drops too low over 1600 steps.

## Configs (random policy, 4 seeds, determinism ON)
FULL(129) · k=3 (2%) · k=6 (5%) · k=13 (10%) · k=26 (20%) · k=64 (50%)

## Expected outcome
Monotone-ish: F rises with k, saturating near FULL by k≈26–64. Knee somewhere
k=3–13. k=3 may crater (each neuron updated ~37× over 1600 steps).

## Success criteria
- Clean monotone k→F curve locating the knee → pick smallest k within ~0.3pp of
  FULL as the carry-forward sparsity setting for the phase-conv combine.
- If even k=3 holds near FULL → sparsity is nearly free; push lower next.

## Reproduce
scp cdnet_runner.py + deps to <work_dir> root, this script to
<work_dir>/experiments/cw_sparse004_k_sweep/, then:
  venv/bin/python3 experiments/cw_sparse004_k_sweep/cw_sparse004.py \
    --scene <highway> --steps 1600 --train-n 200 --seeds 4
