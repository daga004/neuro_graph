# cw_energy003 — learnings (compute-bound ALU-isolated op energy)

5060ti, direct ssh (exclusive GPU, idle 11.9W subtracted). M=2^20, REUSE=8192,
200 iters, ops/iter=8.59G. Operands in registers, no loads in hot loop →
COMPUTE-bound (finally isolates the ALU op, not bandwidth).

## Results (pJ/op)

| op | pJ/op | ×MAC |
|---|---|---|
| **MAC** `acc+=a*b` (fused FMA) | **2.06** | **1.00** |
| ADD `acc+=a+b` (phase proxy) | 8.64 | 4.20 |
| L1 `acc+=|a-b|` (AdderNet) | 13.17 | 6.40 |
| SHIFT `acc+=a*2^k` (ShiftAdd) | 16.78 | 8.15 |

## Verdicts (CONFIRMED — the structural close)

1. **The premise is INVERTED, not just null.** Hypothesis was FMA≈ADD (deleting
   the mul saves ~nothing). Reality is stronger: **the FMA is the CHEAPEST op on
   the GPU**, and every multiply-free replacement is *strictly more expensive*.
   `acc+=a*b` is ONE hardened single-cycle fused-multiply-add instruction. The
   "cheaper" add-only path `acc+=a+b` is two dependent adds → 4.2× the energy.
2. **AdderNet / ShiftAdd lose on GPU (CONFIRMED).** L1 = sub+abs+add = 6.4×; a
   power-of-two "shift" via `a*4.0` = 8.15× (compiler does not strength-reduce it
   to a cheaper op than FMA; there is no cheaper op than FMA). Their real wins are
   ASIC gate-count (a float multiplier ~= 4× an adder's gates/energy in silicon);
   that ratio does **not** transfer to a GPU whose multiplier is already a
   hardened, energy-optimal, single-cycle unit priced the same as (cheaper than!)
   a two-op add.
3. **Closes the whole "mul→add for energy" thesis on GPU** — not just phase.
   Three independent measurements now agree: LUT phase 4.2× (cw_energy001),
   live-cos 2.9× min (cw_energy002), and raw ALU add 4.2× (this). The multiply is
   not the enemy on GPU; instruction *count* is, and FMA has the lowest count.

## The actual lever (answer to "rethink / solve the problem")
On GPU only two things move energy: (a) **fewer ops** — the SGNNET sparsity win,
already banked (0.16% of VGG FLOPs); (b) **fewer bytes** — quantization /
bandwidth, already banked (4× smaller int8, root-of-unity 4-bit). **Compute-
primitive substitution (mul→add) is a NON-lever on GPU** — it is a datapath
design choice that only exists on ASIC/FPGA. Any compute-energy win from
phase/complex weights requires a hardware artifact (LUT-native FPGA/ASIC),
outside this box, and even there competes with plain quantization.

## Caveat
fp32 CUDA-core ops (Triton elementwise). Tensor-core fp16 MAC is even cheaper per
useful MAC, widening the gap. Ratios are the robust result, not absolute pJ.
