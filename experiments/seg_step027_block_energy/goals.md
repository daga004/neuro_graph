# Goals: seg_step027_block_energy

**Reason:** Wall-clock mispricing is now two-backend CONFIRMED (seg_step024 MPS, seg_step026 CUDA),
but joules — the axis the efficiency goal actually names — have never been measured anywhere in this
line. Every "efficient" claim to date rests on a proxy.

## Hypothesis

Wall-clock is itself a proxy for energy, and a bad one in exactly the regime this family occupies. A
net can be slow because it **idles** the SMs (launch-bound: many tiny depthwise kernels, fixed
dispatch cost each) or because it **saturates** them (compute-bound). At equal wall-clock those two
have opposite energy signatures. seg_step026's mechanism story for `sep` is launch-bound, so `sep`
should draw markedly less power than `e8` while being 3.43x slower.

## Expected outcome

Joules per iteration at b1 and b32, forward and forward+backward, for all five iso-GMAC cells, both
gross and net-of-idle. Idle draw measured separately and subtracted, because a drone's SoC pays the
idle term regardless of which net runs — net-of-idle is what discriminates architectures.

## Success criteria — PRE-REGISTERED BRANCHES

Judged on `sep`/`e8` at b32 fwd+bwd, where the time ratio is a known 3.43x:

- **(a) Energy tracks time** — J ratio >= ~3x, mean watts similar across cells. Time is a sound
  energy proxy, the paper may keep quoting wall-clock, and `sep` is bad on every axis except params.
- **(b) Energy decouples** — J ratio <= ~1.5x while time stays 3.43x, i.e. `sep` draws far less
  power. `sep` is slow but CHEAP; its verdict reverses for a battery-powered drone, and wall-clock
  becomes an actively misleading efficiency proxy. This is what the launch-bound mechanism predicts
  and it is the more consequential result.
- **(c) Anything in between** — report the numbers, claim nothing, do not pick a branch post hoc.

Admissibility gates, inherited from seg_step015/026:
1. `card_state.compute_apps` empty at launch, else the power figures are co-tenanted and void.
2. Widths READ from `results/seg/seg_step024_t0__mini_mps.json`; GMACs must match seg_step024 to 4dp,
   proving the same nets are being compared and nothing was re-solved on a different device.
3. >= 100 power samples per window, else the integral is undersampled and that cell is not quotable.
4. Report medians and sample counts, never bare means.

## Non-goals

No training, no accuracy. seg_step024 already has accuracy; this is energy at fixed architecture.
Joules are not compared across devices — MPS has no equivalent probe, so this is a CUDA-only claim.

## t1 re-run pre-registration (2026-08-20, seg_step027b)

t0 was one sustained window per condition (gate 4 PARTIAL: no spreads). t1 adds `--reps 3`:
3 independent windows per (cell, batch, mode), reported as **median + min-max spread + per-rep
values**. Per-window guard: `card_state()` after EACH window; any non-empty `compute_apps` marks
that condition `contaminated: true` (recorded, not aborted). `clocks.sm` captured per window to
settle any clock-drift question. This closes gate 4 in full and hardens gate 1 to per-window.

Judged on — decided BEFORE the run:
- **(t1-a) Reproduction.** t1 medians reproduce t0 to within the t1 spread at b32 (026<->027 agreed
  to <=0.12% at b32; expect the same). If a cell's t0 value falls outside its own t1 min-max, the
  single-window t0 number was not stable and must be requoted from the median.
- **(t1-b) cnx@b1 decoupling.** t0 showed cnx@b1 fwd J_ratio 2.34x < t_ratio 2.46x — the lone
  favourable decoupling, a HYPOTHESIS on a 5% margin. Promote to CONFIRMED only if median
  J_ratio < median t_ratio with NON-OVERLAPPING spreads. Overlapping -> stays HYPOTHESIS. Reversed
  -> killed.
- **(t1-c) Cleanliness.** Every window's `compute_apps` empty (no `contaminated` condition). Any
  contaminated condition voids that condition's medians, not the whole run.
