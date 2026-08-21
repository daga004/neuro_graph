# cw_platform001 — learnings (cross-platform phase-addition record)

Portable torch microbench (no Triton). K-tap dot-product [M=65536,K=256]->[M],
identical memory traffic, only per-tap op differs. 50 iters, 5 warmup,
device-synced. mul baseline is elementwise (memory-bound), so absolute GMAC/s is
low — the **slowdown ratio** is the record (fair: same traffic, op-only delta).

## Throughput (GMAC/s) + phase/mul slowdown

| platform | torch | mul GMAC/s | phaseLUT | livecos |
|---|---|---|---|---|
| Apple CPU (M-series, torch) | 2.12.1 | 13.12 | 2.79 = **4.71× slower** | 2.73 = **4.80×** |
| Apple MPS (M-series GPU) | 2.12.1 | 15.48 | 4.12 = **3.76× slower** | 4.34 = **3.56×** |
| RTX 5060 Ti CUDA (torch) | 2.11.0 | 26.75 | 7.14 = **3.74× slower** | 7.17 = **3.73×** |

## Energy (pJ/MAC) — 5060 Ti only, from cw_energy00{1,2,3} (Triton)

| bench | result |
|---|---|
| cw_energy001 fused register-LUT | phase 8784.5 vs mul 2096.7 = **4.2× costlier** |
| cw_energy002 live-cos amortized | min **2.9× costlier** @ G=8 (U-shaped, no break-even) |
| cw_energy003 ALU-isolated | MAC(FMA) 2.06 pJ = cheapest; ADD 4.2×, L1 6.4×, SHIFT 8.15× |

## Verdicts (CONFIRMED — the parking record)

1. **Phase-addition / root-of-unity loses on EVERY platform we own.** Throughput
   3.5–4.8× slower on all three (CPU, MPS, CUDA); energy 4.2× costlier where a
   clean rail exists (5060). No owned hardware rewards it. CONFIRMED.
2. **The "CPU-friendly LUT" hope is WEAKER than argued.** Earlier I claimed CPU's
   cheap L1 gather could let phase win on CPU. Measured: CPU is the WORST platform
   for phase (4.71×). torch's gather is a vectorized op that breaks SIMD lanes, not
   a cheap scalar L1 load — so even the CPU vectorized path punishes the table
   read. The win is not "CPU vs GPU"; it is "LUT-native datapath vs any
   general-purpose SIMD/SIMT box." Corrects the earlier CPU-first framing.
3. **Consistency across wildly different HW is the strong evidence.** Apple unified
   memory, Apple GPU, and discrete NVIDIA all land 3.5–4.8× — a stable structural
   penalty (the cos/gather has no cheap primitive on general-purpose vector HW),
   not a per-box quirk. Only reconfigurable HW (FPGA BRAM LUT / ASIC) removes it.

## Decision
Branch parked with a complete owned-hardware record. The only open path is an
FPGA/ASIC build (queue: Future / parking lot). Standing complex-weight wins that
do NOT need the energy claim remain: accuracy −1pp iso-param, 4-bit quant −4.5pp.
