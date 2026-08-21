# cw_energy001 — learnings (fused register-LUT kernel; pin E_LUT)

Triton fused MAC-reduction, two ALU paths, iso-work, 5060ti. M=2^20, K=256,
300 iters. J/MAC via nvidia-smi dynamic-power sampling, idle 19.8W subtracted.

## Results

| path | pJ/MAC | dyn W |
|---|---|---|
| mul (cuda-core fp16 mul+acc) | 2096.7 | 72.9 |
| phase (int-add + reg-LUT + acc, one-hot R=16) | 8784.5 | 116.5 |
| tensor-core fp16 MAC (context) | 4.7 | — |

phase/mul = 0.24x -> **phase 4.2x COSTLIER on the CUDA-core path.**
Correctness assert passed (kernel == reference reduction).

## Verdict: "phase-addition does NOT win on GPU" upgrades HYPOTHESIS -> CONFIRMED, with mechanism

My pre-run hypothesis (naive microbench overstated E_LUT ~1000x; fusion rescues
it) is **REFUTED**. Fusing into one kernel did not help — phase stays 4.2x
costlier. NEW, concrete mechanism:

**A SIMT GPU has no cheap per-lane indexed-register LUT primitive.** Triton/SIMT
cannot express a single-cycle indexed-register read, so the R-entry cos table
must be realized either as (a) a global/shared-memory gather (memory-bound, the
naive microbench's 2400pJ artifact) or (b) a one-hot select over R lanes =
**O(R) ALU ops per tap** (here 16x vs one mul). Both lose to a native multiply.
The analytical 2.73x ceiling (energy_model.py) assumed E_LUT ~0.1pJ — a cost the
GPU hardware simply does not provide. This is the measured basis for the
standing "hardware-co-design bet" verdict: phase-addition needs LUT-native
hardware (FPGA BRAM, ASIC, analog / in-memory), not a general-purpose SIMT GPU.

**JAX/XLA is moot for this question** — XLA lowers a gather to the same SIMT
primitives; it cannot conjure an indexed-register LUT the ISA lacks. Step-2 JAX
comparison dropped (buys nothing for the LUT-primitive wall).

## Confounds (honest scope — this does NOT pin the ASIC E_LUT)

1. **Still memory-bound.** E_mul=2096 pJ/MAC is bandwidth, not the ~1.1pJ ALU
   mul — the kernel streams x,w from HBM every tap (1 MAC / 2 loads). No operand
   reuse -> GPU hides ALU energy behind memory, same as before. A compute-bound
   tiled kernel (register operand reuse) would lower both absolutes.
2. **One-hot LUT tax (16x).** Most of the 4.2x. Unfixable on GPU (see mechanism).
3. **int32 operands (4B) vs fp16 (2B)** — 2x bytes in the memory-bound regime.

So this answers "loses on GPU, and WHY," NOT "what is the real 0.1pJ-LUT ASIC
win." Pinning the latter needs FPGA/ASIC (BRAM LUT) — outside this box. That is
the true Phase-2, and it is a HARDWARE build, not a software measurement.

## Decision

Energy branch closes honestly. Standing wins remain accuracy (-1pp iso-param)
and quantization (4-bit, -4.5pp) — neither needs the energy claim. The energy
upside is real ONLY on LUT-native hardware; not demonstrable, and now measured
as NOT achievable, on this GPU (SIMT primitive wall). No further GPU energy
experiment will change this — stop here unless/until FPGA/ASIC access.
