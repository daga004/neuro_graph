# cw_sparse001 — sparse per-batch neuron update, ISOLATION scout (real net, no phase).
# Sweep k (neurons updated/batch) x policy (roundrobin drip vs gradnorm greedy).
# Reproduce: scp this + cdnet_runner.py + sparse_update.py to box work_dir, then
#   python cw_sparse001.py --scene <highway> --steps 1600 --train-n 200 --seeds 2
# RESULT (2 seeds): FULL 0.9910; k=13 rrobin -0.35pp (near-free); rrobin > gnorm at
# every k (greedy starves low-grad neurons; coverage beats greed). See learnings.md.
from cdnet_runner import sweep, parse_args

CONFIGS = [
    ("FULL (all 129)   ", dict(variant="real")),
    ("k=1  roundrobin  ", dict(variant="real", sparse_k=1,  sparse_policy="roundrobin")),
    ("k=1  gradnorm    ", dict(variant="real", sparse_k=1,  sparse_policy="gradnorm")),
    ("k=13 (10%) rrobin", dict(variant="real", sparse_k=13, sparse_policy="roundrobin")),
    ("k=13 (10%) gnorm ", dict(variant="real", sparse_k=13, sparse_policy="gradnorm")),
    ("k=64 (50%) gnorm ", dict(variant="real", sparse_k=64, sparse_policy="gradnorm")),
]

if __name__ == "__main__":
    sweep(CONFIGS, parse_args())
