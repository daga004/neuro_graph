# cw_sparse006 — phase-net k-sweep. Mechanism probe for sparse005's -1.41pp
# super-additive penalty (phase x sparse cancel). If phase net has a HIGHER
# k-knee than the real net (real knee = k=13, sparse004), raising update
# coverage should recover PHASE+sparse toward PHASE-full (-0.63pp). Tests the
# co-adaptation hypothesis: phase theta are entangled -> freezing 90% channels/
# batch starves coherent-phase training.
# All 6 layers phase, continuous (n_roots=0), random policy. Determinism ON,
# 4 seeds, lr 3e-3. k in {13,26,64,full} (10/20/50/100% of N=129).
# Reproduce: scp cdnet_runner.py + deps to <work_dir> root, this script to
#   <work_dir>/experiments/cw_sparse006_phase_ksweep/, then
#   venv/bin/python3 experiments/cw_sparse006_phase_ksweep/cw_sparse006.py \
#     --scene <highway> --steps 1600 --train-n 200 --seeds 4
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from cdnet_runner import sweep, parse_args

ALL6 = (0, 1, 2, 3, 4, 5)
PH = lambda **kw: dict(variant="real", swap_layers=ALL6, **kw)
CONFIGS = [
    ("PHASE full          ", PH()),
    ("PHASE + sparse k13  ", PH(sparse_k=13, sparse_policy="random")),
    ("PHASE + sparse k26  ", PH(sparse_k=26, sparse_policy="random")),
    ("PHASE + sparse k64  ", PH(sparse_k=64, sparse_policy="random")),
]

if __name__ == "__main__":
    sweep(CONFIGS, parse_args())
