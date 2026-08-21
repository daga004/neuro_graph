# cw_gpu001 — learnings (GPU free-lunch ladder, 5060 Ti CUDA)

Ran on RTX 5060 Ti (torch 2.11.0+cu128), B=32, repeats=200, idle 5.5W.
EfficientVGG arch pair from step037. Metrics per (arch, rung): ms/inf, GMAC/s,
J/inf (nvidia-smi idle-sub), peak CUDA mem. Random weights (throughput/energy only).

## Results

| arch | rung | ms/inf | GMAC/s | mJ/inf | peak MB |
|---|---|---|---|---|---|
| GA5_dw (141M) | R0 fp32 eager | 4.110 | 1100 | 155 | 186 |
| | R1 +channels_last | 4.586 | 986 | 452 | 283 |
| | R2 +bf16 autocast | 4.345 | 1041 | 217 | 322 |
| | **R3 +torch.compile** | **1.732** | **2610** | **85** | **41** |
| Dense_ctrl (201M) | R0 fp32 eager | 5.346 | 1202 | 446 | 237 |
| | R1 +channels_last | 5.986 | 1073 | 543 | 359 |
| | R2 +bf16 autocast | 5.944 | 1081 | 391 | 410 |
| | **R3 +torch.compile** | **2.590** | **2480** | **174** | **41** |

## Verdicts (CONFIRMED — measured, one lever per rung)

1. **torch.compile is the single load-bearing lever.** R0→R3 = **2.37× (GA5) /
   2.06× (Dense)** wall-time, and it wins EVERY axis at once: fastest, lowest
   energy (GA5 155→85 mJ, 1.8×), and **4.6× smaller peak mem (186→41 MB)** via
   fusion killing intermediate buffers. The current fp32-eager deploy path leaves
   ~2× wall-time + ~2× energy + ~4× memory on the table for free.

2. **channels_last and bf16-autocast in EAGER are NON-levers here — they HURT.**
   R1/R2 are slower than R0 and draw more energy. The net is tiny + depthwise
   (low arithmetic intensity) → **launch-bound, not compute/bandwidth-bound at
   B=32**, so eager layout/precision changes add overhead without a payoff. Only
   fusion (compile) helps, and compile picks its own layout/precision internally.
   Corrects the naive "stack channels_last + AMP" recipe for small nets.

3. **MACs still ~predict CUDA latency at this scale — depthwise thesis does NOT
   reverse.** Dense/GA5 wall ratio at R3 = 2.590/1.732 = **1.50×**, vs MAC ratio
   1.42× — matches the MPS step037 prior (1.51×). The low-MAC depthwise GA5 IS the
   faster model on real CUDA too. The meditation-005 memory-bound POC (8.2× fewer
   MACs → 2.7× slower) does NOT reproduce at these EfficientVGG sizes. Closes the
   step037 open question: **the GA line's MAC currency is valid on 5060 Ti CUDA.**

## Next
- Deferred rungs now justified by R3 win: int8 IMMA + 2:4 sparsity (need
  fine-tune + accuracy eval) as cw_gpu002, on the R3-compiled baseline.
- Deploy/paper Pareto: report R3-compiled numbers, not fp32-eager. The champion's
  real GPU latency/energy/memory is ~2×/2×/4.6× better than currently claimed.
- Accuracy push (iso-energy): compile frees ~2× energy → spend on capacity (wider
  EfficientVGG) at the OLD energy budget; measure accuracy gain. Dense stays 1.5×
  costlier so keep depthwise for the capacity spend.
