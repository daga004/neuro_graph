# cw_sparse003 — policy tiebreak under DETERMINISM (real net, no phase).
# sparse002 showed policy differences at k=13 sat below cudnn noise (~0.7pp) and
# sparse001's rrobin-win did not replicate. Engine now runs deterministic convs.
# 4 seeds, fixed k=13, compare the surviving policies. Question: is policy a true
# WASH, or is there a real >noise gap once run-to-run drift is removed?
# Reproduce: scp cdnet_runner.py + deps to <work_dir>, this script to
#   <work_dir>/experiments/cw_sparse003_policy_tiebreak/, then
#   venv/bin/python3 experiments/cw_sparse003_policy_tiebreak/cw_sparse003.py \
#     --scene <highway> --steps 1600 --train-n 200 --seeds 4
import os
import sys
# self-locate the engine (2 dirs up = work_dir root) regardless of cwd/how launched
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from cdnet_runner import sweep, parse_args

CONFIGS = [
    ("FULL (all 129)   ", dict(variant="real")),
    ("k=13 rrobin      ", dict(variant="real", sparse_k=13, sparse_policy="roundrobin")),
    ("k=13 random      ", dict(variant="real", sparse_k=13, sparse_policy="random")),
    ("k=13 gnorm       ", dict(variant="real", sparse_k=13, sparse_policy="gradnorm")),
    ("k=13 sg pool=39  ", dict(variant="real", sparse_k=13, sparse_policy="sampgreedy", sparse_pool=39)),
]

if __name__ == "__main__":
    sweep(CONFIGS, parse_args())
