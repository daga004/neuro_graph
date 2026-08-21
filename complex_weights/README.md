# complex_weights — multiply-as-addition via complex phase

Goal: energy-efficient DL. Replace multiplies with additions using Euler:
unit-magnitude complex multiply = **phase addition**. Vehicle = foreground
segmentation (FgSegNet_v2 family). Win on params + compute, hold accuracy.

## The one idea
w = exp(iθ), x lifted to z = exp(iφ). Then w·z = exp(i(θ+φ)) — multiply → add.
Conv accumulates phasors, project real: `y = Σ cos(θ+φ) = Re(Σ exp(i(θ+φ)))`.
Cosine is not ad-hoc — it is Re() of the phasor sum.

## Science vs systems (do not conflate)
- **Science (Phase 0):** does phase-addition preserve information at iso-param?
  PyTorch reference (`phaseconv.py`) computes Re(S) EXACTLY but via real convs
  (multiplies under the hood). Faithful for ACCURACY. Says nothing about energy.
- **Systems (Phase 2):** add-not-mul + LUT phases + integer-overflow rotation,
  measured as Joules/bytes on 5060ti. The energy claim lives only here.

## Files
- `phaseconv.py` — `PhaseConv2d` (variant real|phase), `encode_phase` (wrap=overflow-rotate).
- `models.py` — `TinySegNet`, per-layer real↔phase swap.
- `data.py` — synthetic foreground task (fast proxy) + F-measure.
- `train.py` — baseline vs single-layer swap; `--sweep` scans all 6 layers.

## Roadmap
- **P0a/b** synthetic sanity + full-phase ceiling. ✔ DONE (phase holds at iso-param).
- **P0c** real data CDnet2014 highway, F-measure vs real. ✔ **CONFIRMED −1.07pp n=3** (see FINDINGS.md).
- **P1** quantize θ to R roots → low-bit weights. ✔ **4-bit viable −4.5pp** (LR was the collapse cause). Per-R LR tuning + scene-independence PENDING.
- **P1** log-magnitude 2nd channel (mag product→sum); phase-native propagation. TODO.
- **P2** energy scoping DONE (`energy_model.py`, `microbench_energy.py`):
  ceiling ~2.7× compute, fragile (wash at 1pJ LUT); GPU MAC already ~1.2pJ.
  **Verdict: hardware-co-design bet (MCU/FPGA/ASIC/analog), not a GPU win.**
  Custom add-kernel deferred unless pivoting to non-GPU silicon. See FINDINGS.md.

See `FINDINGS.md` for the cw_cdnet001–005 result table + quantization arc.

## Evidence tags (CONFIRMED / HYPOTHESIS / STALE) per neuro_graph tenet.
