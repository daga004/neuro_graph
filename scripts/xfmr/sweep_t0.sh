#!/usr/bin/env bash
# T0 FFN-distill sweep on Qwen2.5-0.5B block-23, WikiText-2 slice.
# Caches (h_in,y*) once (first run builds data/store_qwen_blk23.h5), grid reuses it.
# Honest levers: across=add + small d_out shrink the readout (the uncompressible mass).
set -u
cd "$(dirname "$0")/../.."
PY="d_env/bin/python3"
export PYTHONPATH=.
run() { echo "=== $* ==="; $PY scripts/xfmr/distill_ffn_t0.py --n_train 2000 --n_val 200 --epochs 30 "$@"; }

# Kill-control: param-matched dense readout
run --arm linear
# GLAM concat (big readout) — d_out sweep
run --arm glam --across concat --P 128 --M 16 --d_out 8
run --arm glam --across concat --P 128 --M 16 --d_out 4
run --arm glam --across concat --P 128 --M 16 --d_out 2
# GLAM add (collapsed readout = honest compression) — d_out sweep
run --arm glam --across add --P 128 --M 16 --d_out 32
run --arm glam --across add --P 128 --M 16 --d_out 8
echo "=== SWEEP DONE ==="
