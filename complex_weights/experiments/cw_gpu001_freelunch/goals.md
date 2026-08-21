# cw_gpu001 — GPU free-lunch ladder (EfficientVGG execution layer)

## Hypothesis
The CNN deploy path (fp32 eager NCHW) leaves large wall-time/energy on the table on
the 5060 Ti. Stacking zero-accuracy-cost execution levers — channels_last → bf16
autocast → torch.compile(max-autotune) — recovers a big fraction (expect ≥2× ms/inf
at R3 vs R0). Secondary hypothesis: once tensor cores are fed (R1+), the dense-conv
control closes or inverts its wall-time gap vs the depthwise GA5, i.e. the GA line's
MAC-currency may mislead on CUDA even though it predicted latency on MPS.

## Prior on record
bench_cnn_step037 (mini_mps, fp32 eager): dense 1.42× MACs → 1.51× slower wall
→ "MACs PREDICT latency" on MPS. CUDA + tensor-core rungs never measured.

## What we measure
Both archs (GA5 dw 141.3M MACs / Dense-ctrl 200.8M MACs, step037 configs) × rungs:
R0 fp32 eager NCHW · R1 +channels_last · R2 +bf16 autocast · R3 +torch.compile.
Per cell: ms/inf @ B=32, GMAC/s, peak CUDA mem, J/inf (nvidia-smi power, idle-sub).
Random weights (throughput/energy need no checkpoint). Inference only.

## Expected outcome
R3 ≥2× faster than R0 at ~equal accuracy-relevant math (bf16 known safe from
bench_step802). Dense/GA5 wall ratio at R3 < the 1.51× MPS prior.

## Success criteria
Per-rung Δms/ΔJ table, CONFIRMED (one lever per rung). Decision output:
(a) which levers go into deploy/paper Pareto; (b) dense-vs-depthwise verdict at R3
→ whether accuracy push happens on GA line or dense tensor-core arch (RepVGG-style).
