# cw_platform001 — cross-platform record of phase-addition op

## Hypothesis
Triton energy benches (cw_energy001/002/003) pinned pJ on the 5060 Ti ONLY
(Triton = CUDA-only). Before parking the branch, put phase-vs-mul on RECORD for
every box we own — mac-CPU, mac-MPS, 5060-CUDA — with one portable torch script,
identical work, so the cross-platform picture is documented, not assumed.

## What we measure
K-tap dot-product [M,K]->[M] three ways, identical memory traffic, only per-tap
op differs: mul (x*w) / phaseLUT (cos_lut[(t+p)%R]) / livecos (cos((t+p)*scale)).
Metric = GMAC/s throughput + phase/mul slowdown per platform.

## Success criteria
Documentation, not a win test. Either phase loses on all owned HW (confirms the
branch is GPU/CPU-dead, win only on LUT-native reconfigurable HW) or some platform
rewards it (reopens a narrow path). Record either way.

## Non-goal
Not correctness (cos(sum)!=dot). Not energy (pJ already on record for 5060 via
cw_energy00{1,2,3}); mac lacks a clean power rail without sudo powermetrics.
