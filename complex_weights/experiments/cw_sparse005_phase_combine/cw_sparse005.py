# cw_sparse005 — the COMBINE: phase-addition conv x sparse per-batch update.
# Both levers isolated: phase = −1pp iso-param (cdnet001-003); sparse random@k=13
# = −0.18pp (sparse003/004). Now compound as a 2x2 to test orthogonality.
#   phase modifies the conv FORWARD math (multiply->add, sum cos(theta+phi));
#   sparse restricts WHICH params move per batch. Different signal paths ->
#   expect ~additive. The 2x2 IS the isolation ablation (compounding rule).
# All 6 layers phase; continuous (n_roots=0); random@k=13 (N=129, 10%).
# Determinism ON, 4 seeds. lr default 3e-3 (continuous phase wants it; FINDINGS).
# Reproduce: scp cdnet_runner.py + deps to <work_dir> root, this script to
#   <work_dir>/experiments/cw_sparse005_phase_combine/, then
#   venv/bin/python3 experiments/cw_sparse005_phase_combine/cw_sparse005.py \
#     --scene <highway> --steps 1600 --train-n 200 --seeds 4
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from cdnet_runner import sweep, parse_args

ALL6 = (0, 1, 2, 3, 4, 5)
SPARSE = dict(sparse_k=13, sparse_policy="random")
CONFIGS = [
    ("BASELINE real full  ", dict(variant="real")),
    ("real + sparse k13   ", dict(variant="real", **SPARSE)),
    ("PHASE  full         ", dict(variant="real", swap_layers=ALL6)),
    ("PHASE  + sparse k13  ", dict(variant="real", swap_layers=ALL6, **SPARSE)),
]

if __name__ == "__main__":
    sweep(CONFIGS, parse_args())
