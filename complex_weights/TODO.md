# complex_weights — TODO / progress

Living checklist. Detail in FINDINGS.md; per-run in experiments/<step>/goals.md.

## DONE
- [x] P0a/b synthetic sanity + full-phase ceiling — phase holds iso-param.
- [x] cw_cdnet001 — real CDnet highway, phase-addition vs real baseline (−0.99pp).
- [x] cw_cdnet002 — 3-seed replication + bit sweep R=64/32/16/8. Phase CONFIRMED
      n=3 (−1.07pp). Quant collapse read as trainability.
- [x] cw_cdnet003 — geometric R-annealing. FALSIFIED (no rescue).
- [x] cw_cdnet004 — LR sweep. lr3e-4 kills bimodal collapse (std 0.30→0.02).
      Trainability CONFIRMED, not capacity.
- [x] cw_cdnet005 — bit-cliff at stable LR + 1600 steps. R=16 4-bit −4.5pp
      std 0.003. Non-monotonic → optimal LR is R-dependent (HYPOTHESIS).
- [x] Consolidation writeup — FINDINGS.md + README roadmap updated.
- [x] Graphiti memories logged (cdnet003/004/005, group_id dhiraj).

## NEXT (unblocked, pick when resuming)
- [ ] cw_cdnet006 per-R LR tuning — R=8@1e-3, R=16@3e-4, R=32/64@≤1e-4; map TRUE
      bit-cliff + confirm inverse LR↔R law. Gives bits/weight compression claim.
- [ ] P1 log-magnitude 2nd channel — carry magnitude as log (product→sum) so
      non-unit weights work; phase-native propagation (no re-lift each layer).

## BLOCKED
- [ ] Scene-independence (office / pedestrians) — needs a 2nd CDnet scene.
      Official host (jacarini / changedetection.net) UNREACHABLE from box; no
      CDnet-format mirror on HF/GitHub without creds. Unblock via: working mirror
      URL, or Kaggle creds (~/.kaggle/kaggle.json on box).

## ENERGY SCOPING — DONE (go/no-go answered)
- [x] energy_model.py — analytical: ceiling ~2.7× compute, wash at E_LUT=1pJ,
      4-bit memory lever dead at 23K params. Upside is LUT-cost-limited.
- [x] microbench_energy.py on 5060ti — fp16 tensor-core MAC = 1.23pJ (multiply
      already ~1pJ). Elementwise add/lut memory-bound → GPU can't isolate ALU
      energy without a fused kernel. See FINDINGS "Energy scoping".
- VERDICT: phase-addition is a HARDWARE-CO-DESIGN bet (MCU/FPGA/ASIC/analog),
  NOT a GPU energy win. Standing claims (−1pp accuracy, 4-bit quant) don't need
  the energy claim. => do NOT fund Phase-2 GPU kernel for the current paper.

## DEFERRED (Phase 2 — only if pivoting to hardware-co-design)
- [ ] Custom CUDA/JAX add+LUT kernel — ONLY buys a real add/lut ALU energy
      number; on GPU the ceiling is ~2.7× and fragile. Revisit only if targeting
      non-GPU silicon where multipliers are expensive.
