# cw_sparse004 — sparsity knob k-sweep, random policy (decided by sparse003).
# Policy is a wash at k=13; random carried forward (best+simplest+lowest std).
# Now map the sparsity Pareto knee: how few neurons/batch before F craters?
# N=129 conv output channels. k = neurons updated per batch. Determinism ON,
# 4 seeds, bit-reproducible per (seed,config).
# Reproduce: scp cdnet_runner.py + deps to <work_dir>, this script to
#   <work_dir>/experiments/cw_sparse004_k_sweep/, then
#   venv/bin/python3 experiments/cw_sparse004_k_sweep/cw_sparse004.py \
#     --scene <highway> --steps 1600 --train-n 200 --seeds 4
import os
import sys
# self-locate the engine (2 dirs up = work_dir root) regardless of cwd/how launched
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from cdnet_runner import sweep, parse_args

RAND = lambda k: dict(variant="real", sparse_k=k, sparse_policy="random")
CONFIGS = [
    ("FULL (all 129)   ", dict(variant="real")),
    ("k=3   (2%)       ", RAND(3)),
    ("k=6   (5%)       ", RAND(6)),
    ("k=13  (10%)      ", RAND(13)),
    ("k=26  (20%)      ", RAND(26)),
    ("k=64  (50%)      ", RAND(64)),
]

if __name__ == "__main__":
    sweep(CONFIGS, parse_args())
