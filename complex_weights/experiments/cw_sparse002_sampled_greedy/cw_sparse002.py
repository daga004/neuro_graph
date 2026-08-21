# cw_sparse002 — hybrid sampled-greedy neuron selection (real net, no phase).
# Fix k=13 (the 10% knee from sparse001); sweep the random candidate-pool size.
# pool=k -> pure random ; pool=N -> pure gradnorm ; between -> hybrid (random pool
# for coverage, greedy top-k within it for exploitation). Tests whether a random
# pool DE-STARVES greedy (isolates whether sparse001's gnorm loss was starvation).
# Reproduce: scp this + cdnet_runner.py + sparse_update.py to box work_dir, then
#   python cw_sparse002.py --scene <highway> --steps 1600 --train-n 200 --seeds 2
from cdnet_runner import sweep, parse_args

CONFIGS = [
    ("FULL (all 129)   ", dict(variant="real")),
    ("k=13 rrobin      ", dict(variant="real", sparse_k=13, sparse_policy="roundrobin")),
    ("k=13 random      ", dict(variant="real", sparse_k=13, sparse_policy="random")),
    ("k=13 gnorm(pool=N)", dict(variant="real", sparse_k=13, sparse_policy="gradnorm")),
    ("k=13 sg pool=26  ", dict(variant="real", sparse_k=13, sparse_policy="sampgreedy", sparse_pool=26)),
    ("k=13 sg pool=39  ", dict(variant="real", sparse_k=13, sparse_policy="sampgreedy", sparse_pool=39)),
    ("k=13 sg pool=64  ", dict(variant="real", sparse_k=13, sparse_policy="sampgreedy", sparse_pool=64)),
]

if __name__ == "__main__":
    sweep(CONFIGS, parse_args())
