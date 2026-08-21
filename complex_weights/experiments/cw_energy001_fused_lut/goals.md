# cw_energy001 — pin E_LUT with a fused register-resident kernel

## Why now
The energy branch was parked, not closed. Verdict "LOW upside on GPU" rests on
E_LUT, which was NEVER measured — energy_model.py swept it 0.1-5pJ (that range
spans a 2.73x win to a 0.28x loss) and microbench_energy.py could not pin it
because bench_lut gathered from a GLOBAL tensor (HBM-bound artifact, its own
WARNING). A real R=16 LUT is 64 bytes, register-resident. This is the missing
measurement, before any further branch decision.

## Hypothesis
With the cos-LUT register-resident and reused across a long K-reduction (real
phase-conv arithmetic intensity), the fused phase path (int-add + reg-LUT + acc)
costs LESS per MAC than a CUDA-core fp16 mul+acc. The naive microbench's
memory-bound LUT overstated E_LUT by ~1000x.

## Method
Triton kernel, two paths, iso-work (same M,K, same loads, same reduction):
mul = acc+=x*w ; phase = acc+=cos_lut[(theta+phi)&15]. CUDA-core (NOT tensor-
core — existing verdict already covers tensor-core mul ~1.2pJ). J/MAC via
nvidia-smi dynamic-power sampling, idle-subtracted. phase uses one-hot register
gather -> CONSERVATIVE upper bound on phase ALU cost.

## Success criteria
- Correctness assert passes (phase kernel == reference reduction).
- Get a real pJ/MAC for both paths on 5060ti, idle-subtracted, stable dyn-W.
- Compute phase/mul ratio -> pins E_LUT for energy_model.py.
  - ratio > 1 (phase cheaper on CUDA-core) -> branch REOPENS, justifies JAX/XLA
    (step 2) then custom CUDA (step 3). Even conservative one-hot winning is strong.
  - ratio < 1 even register-resident -> "LOW upside on GPU" upgrades HYPOTHESIS
    -> CONFIRMED; branch closes honestly (with the measurement it lacked).

## Reproduce
scp microbench_energy.py to <work_dir> root, this dir to
<work_dir>/experiments/cw_energy001_fused_lut/, then:
  venv/bin/python3 experiments/cw_energy001_fused_lut/cw_energy001.py \
    --m 1048576 --k 256 --iters 300
