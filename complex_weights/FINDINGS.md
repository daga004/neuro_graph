# complex_weights — findings (cw_cdnet001–005)

Real-data validation of phase-addition (multiply→add) conv on CDnet2014
baseline/highway. TinySegNet ~24K params, masked F-measure, 128px, 5060ti CUDA.
Iso-parameter: BASELINE (real conv) vs PHASE (all 6 layers phase) — same param
budget (23745 vs 23873, +0.5% from θ vs weight tensors).

## Headline claims

| Claim | Result | Tag |
|---|---|---|
| Phase-addition preserves accuracy (iso-param, continuous θ) | **−1.07pp** (0.9794 vs 0.9902 baseline), std 0.17pp | **CONFIRMED n=3** |
| 4-bit phase weights (R=16 roots) viable + stable | **−4.5pp** (0.9463), std 0.003, lr3e-4/1600 steps | **CONFIRMED** |
| Quantization collapse was optimization (LR), not capacity | R=16 seed std 0.30→0.02 by dropping lr 3e-3→3e-4 | **CONFIRMED** |

Continuous phase-addition replicated 3× (cdnet001/002/003) at ≈−1pp. This is
the load-bearing science claim: multiply→add conv holds information at iso-param
on real segmentation.

## The quantization arc (cdnet002→005)

Root-of-unity quantization: θ rounded to nearest of R roots via STE
(log₂R bits/weight). Path to a stable low-bit result:

1. **cdnet002** naive STE, lr3e-3: R=16 collapses to 0.70±0.21 (bimodal). Read
   as "trainability not capacity" (high variance, non-monotonic in bits).
2. **cdnet003** geometric R-annealing (256→target): FALSIFIED — no rescue,
   anneal≈hard at R=16, worse at R=8, std stays 0.30–0.37.
3. **cdnet004** LR sweep: **the fix.** lr3e-4 kills bimodal collapse
   (R=16 std 0.30→0.02, mean 0.899). Optimization was the cause. CONFIRMED.
4. **cdnet005** bit-cliff at stable LR + longer 1600 steps: R=16 → **−4.5pp**,
   std 0.003 (gap closed from −8.3pp). But NON-MONOTONIC: R=16 > R=32 > R=8.

## Open mechanism (HYPOTHESIS): optimal LR scales inversely with R

Coarser quantization = larger STE step = needs larger LR to move between levels.
Evidence: R=8 craters at lr3e-4 (0.28) but was 0.85 at lr1e-3 (cdnet004); R=16
peaks at lr3e-4, underfits at 1e-4; continuous underfits at lr3e-4 (wants 3e-3).
A single global LR therefore mislabels the true bit-cliff — per-R LR tuning
(cw_cdnet006) would map the real precision floor. Not yet run.

## Not conflated (per README science-vs-systems split)

All numbers above are ACCURACY only. `phaseconv.py` computes Re(S) exactly via
real convs — faithful for accuracy, says nothing about energy. Joules/bytes
claim still lives only in the deferred Phase-2 custom add-kernel.

## Pending / future work

- **Scene-independence:** all results are highway-only. A 2nd/3rd CDnet scene
  (office, pedestrians) blocked — official CDnet host (jacarini /
  changedetection.net) unreachable from box; no CDnet-format mirror on HF/GitHub
  without creds. Needs a working mirror URL or Kaggle creds. FLAGGED.
- **Per-R LR tuning (cw_cdnet006):** true bit-cliff once each R uses its own LR.
- **Phase 2:** custom add-kernel, measure Joules vs real conv at iso-accuracy.
- **GPU execution levers (cw_gpu001, DONE 2026-08-20):** on 5060 Ti, `torch.compile`
  alone gives 2×wall / 2×energy / 4.6×peak-mem free on EfficientVGG; channels_last +
  bf16-eager HURT (launch-bound tiny nets). MACs still predict CUDA latency → GA
  depthwise line valid. Deploy/paper Pareto must cite R3-compiled numbers. Next =
  cw_gpu002 int8 IMMA + 2:4 on the compiled baseline. See
  `experiments/cw_gpu001_freelunch/learnings.md`.

## Energy scoping (energy_model.py + microbench_energy.py) — go/no-go

Question: is the energy upside big enough to fund the Phase-2 kernel? Answer:
**modest and hardware-dependent — LOW upside on GPU.** Evidence:

1. **Analytical (energy_model.py, Horowitz 45nm pJ):** "mul→add" is really
   **mul → (int-add + cos-LUT read)**. Whole thesis collapses to E_LUT:
   - E_LUT 0.1pJ → **2.73×** compute win (best case, register-file LUT)
   - E_LUT 1.0pJ → **1.03×** (wash) | E_LUT 5pJ → **0.28×** (worse)
   Ceiling ~2.7×, NOT the 10–30× the "delete all multiplies" framing implies —
   you swap the mul for add+lookup, lookup can cost as much as the mul.
2. **4-bit-weight memory lever is DEAD at this net size.** 23K params reused
   over 87.6M MACs → weight-memory ≤6% of total even in DRAM regime. Memory
   savings only bite for param-heavy nets, and there it's a *quantization* win
   (any 4-bit scheme gets it), not phase-specific.
3. **Real 5060ti (microbench_energy.py):** fp16 tensor-core MAC = **1.23 pJ**
   (compute-bound, trustworthy). The multiply you'd delete is ALREADY ~1pJ on
   modern silicon. Elementwise add/lut came out memory-bound (1492/2400 pJ/op) —
   bandwidth, not ALU: GPU cannot isolate ALU-op energy without a fused kernel.
4. **Fused Triton kernel (cw_energy001, the missing deciding test):** built the
   register-resident-LUT kernel the naive microbench lacked. Result: phase =
   **8784.5 pJ/MAC vs mul 2096.7** → phase **4.2× COSTLIER**, even with the LUT
   loaded once into registers and reused. My "microbench overstated E_LUT ~1000×;
   fusion rescues it" hypothesis is **REFUTED**. Mechanism (CONFIRMED): **a SIMT
   GPU has no cheap indexed-register LUT primitive** — the R-entry table is
   realized either as a memory gather (memory-bound) or a one-hot O(R) select
   (16× ALU tax at R=16). Both lose to a native mul. XLA/JAX lowers a gather to
   the same primitives → **would not change this** (step-2 dropped). Caveat: run
   is still memory-bound (no operand reuse) + one-hot tax, so it does NOT pin the
   *ASIC* E_LUT — but it definitively answers "does phase win on GPU" = **NO**.
5. **Live-cos amortized (cw_energy002):** compute cos DIRECTLY (SFU), amortized
   over G angle-adds per cos, sweep G∈[1,256]. No G beats mul. Curve is U-shaped
   (min **2.9× costlier** @ G=8), not the monotone-to-add-floor the break-even
   model predicts — the "adds" aren't free (2 HBM loads each, serial chain, big G
   kills ILP). Lower-precision `fast_cosf` ≈ accurate. Break-even model REFUTED as
   a GPU description.
6. **Compute-bound ALU-isolated (cw_energy003, the structural close):** registers
   reused, NO loads in hot loop → isolates the pure ALU op. **MAC(FMA) 2.06 pJ =
   cheapest.** ADD `a+b` **4.2×**, L1/AdderNet **6.4×**, SHIFT **8.15×**. The
   premise is **INVERTED**: FMA is a hardened single-cycle op; every multiply-free
   replacement is *strictly more* instructions → more energy. AdderNet/ShiftAdd
   wins are ASIC gate-count (float mul ≈4× adder gates); that ratio does NOT
   transfer to a GPU whose multiplier is already energy-optimal. Closes the whole
   "mul→add for energy" thesis on GPU, not just phase.
7. **Cross-platform throughput record (cw_platform001, portable torch):** same
   K-tap op on every box we own. phase/mul slowdown: **Apple CPU 4.71×, Apple MPS
   3.76×, 5060 CUDA 3.74×** (livecos ~same). Phase loses on ALL owned hardware, on
   throughput as well as energy. Note: CPU is the WORST (4.71×) — torch's gather
   is a SIMD-breaking vectorized op, not a cheap scalar L1 load, so the earlier
   "CPU-friendly LUT could win" framing is REFUTED. Penalty is stable across Apple
   unified-memory, Apple GPU, and discrete NVIDIA → structural (no cheap LUT
   primitive on general-purpose vector HW), removed only by reconfigurable HW.

**Verdict (CONFIRMED, was HYPOTHESIS):** phase-addition is a **hardware-co-design
bet**, not a GPU-speedup — now measured, not guessed. The analytical 2.73×
ceiling assumed E_LUT ~0.1pJ, a cost GPU hardware does not provide. Real value
only on LUT-native hardware without cheap multipliers (FPGA BRAM/ASIC/analog/
in-memory). No further GPU energy experiment will change this. The standing wins
are the *accuracy* result (−1pp iso-param) and the *quantization* result (4-bit,
−4.5pp) — neither needs the energy claim.

## Infra notes (box)

- Real data: `/home/indra/data/DeepFTSG/src/datasets/test/CD2014/DATASET/baseline/highway`
  (1700 frames, temporalROI 470-1700). NOT `sgnnet_bench/data/cdnet` (empty).
- Model deps (`models.py`, `phaseconv.py`, `cdnet.py`) live in
  `/home/indra/sgnnet_bench/`; scp alongside `cdnet_runner.py` + `sparse_update.py`.
- **Reproducibility (MANDATORY):** each experiment = its own git-tracked script
  `experiments/<step>/<step>.py` that owns its configs and imports the stable
  engine `cdnet_runner.py` (`sweep`, `run`; supports per-config `lr`, `anneal_to`,
  `sparse_*`). NEVER edit engine configs per run. Run via tm slot `5060ti_cuda`.
  Legacy `train_cdnet.py` retired (engine extracted to `cdnet_runner.py`).
- **tm remote layout (GOTCHA — cost 2 false-"done" runs, id14/16):** tm runs
  `cd <work_dir> && <py> <script_path> ...` where `<script_path>` is the path
  passed to `tm submit` (relative to project_dir). On the box the script must
  exist at that SAME relative path: scp engine+deps (`cdnet_runner.py`,
  `sparse_update.py`, `models.py`, `phaseconv.py`, `cdnet.py`) to work_dir ROOT,
  AND the experiment script to `<work_dir>/experiments/<step>/`. Python's
  `sys.path[0]` = the script's dir, not work_dir → the script self-locates the
  engine with `sys.path.insert(0, <two dirs up>)` before importing cdnet_runner.
  tm marks a run "done" even when the pane dies instantly (file-not-found /
  ImportError); the LOCAL `run.log` stays empty because output tees to the remote
  fallback `<work_dir>/logs/<step>__<slot>.log`. Always verify that remote log,
  not tm status, when a run finishes suspiciously fast (<~1 min).
