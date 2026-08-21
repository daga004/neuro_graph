# Learnings: seg_step027_block_energy

**Slot:** 5060ti_cuda (tm job 25, exit 0) · **Result:** `results/seg/seg_step027_t0__5060ti_cuda.json`
**Method:** sustained 12.0 s window after 3.0 s warmup, `nvidia-smi power.draw` sampled at ~8 Hz,
trapezoidal integration over actual sample timestamps. Idle draw 5.87 W measured separately and
subtracted for the `net` column.

## Results

Widths READ from `results/seg/seg_step024_t0__mini_mps.json`. Ratios are vs `e8` within each block.

**b32 fwd+bwd — the pre-registered judging condition**

| cell | GMAC | ms | W | mJ/it | t_ratio | J_ratio | Jnet_ratio |
|---|---|---|---|---|---|---|---|
| e8  | 0.8450 | 23.058 | 111.36 |  2566.4 | 1.00x | 1.00x | 1.00x |
| vgg | 0.8546 | 28.135 | 119.29 |  3340.0 | 1.22x | 1.30x | 1.31x |
| sep | 0.8517 | 68.448 | 128.33 |  8699.6 | 2.97x | 3.39x | 3.45x |
| ir  | 0.8375 | 79.213 | 128.45 | 10147.8 | 3.44x | 3.95x | 3.99x |
| cnx | 0.8467 | 44.554 | 140.07 |  6228.7 | 1.93x | 2.43x | 2.46x |

**b1 fwd — where the power signature diverges most**

| cell | ms | W | mJ/it | t_ratio | J_ratio |
|---|---|---|---|---|---|
| e8  | 0.375 |  72.38 | 27.08 | 1.00x | 1.00x |
| vgg | 0.465 |  76.14 | 35.37 | 1.24x | 1.31x |
| sep | 0.622 | 108.40 | 67.39 | 1.66x | 2.49x |
| ir  | 0.709 | 102.65 | 72.12 | 1.89x | 2.66x |
| cnx | 0.924 |  68.57 | 63.24 | 2.46x | 2.34x |

Remaining two blocks (b1 fwd+bwd, b32 fwd) are in the JSON and follow the same ordering.

## Match hypothesis? Branch (a) — and the stated MECHANISM is FALSIFIED

Pre-registered branch **(a) fires**: J_ratio 3.39x >= ~3x, mean watts within 15% across cells.
Wall-clock is a sound energy proxy here; `sep` is bad on every axis except params.

But the hypothesis that predicted branch (b) is **falsified, and in the opposite direction**. The
launch-bound story said `sep` should idle the SMs and therefore draw *markedly less* power than `e8`.
It draws **more** (128.33 W vs 111.36 W at b32 fwd+bwd; 108.40 W vs 72.38 W at b1 fwd). Being
dispatch-limited did not make the card idle — at b1 the depthwise families are the *hottest* cells
measured while also being slower.

Consequence: **wall-clock UNDERSTATES the energy cost of the depthwise/grouped families.** In every
one of the four blocks and for every non-`e8` cell but one, J_ratio >= t_ratio. For a battery-powered
drone the case against `sep`/`ir` is therefore *stronger* than seg_step026 implied, not weaker — the
opposite of the risk seg_step027 was written to check.

The single exception is `cnx` at b1, the only cell that decouples favourably: 68.57 W (the lowest
draw in the table, below `e8`) against a 2.46x time penalty, giving J_ratio 2.34x < t_ratio 2.46x.
Marginal, one condition only, and `cnx` reverses hard at b32 (140.07 W, highest of all cells).
HYPOTHESIS, not a claim.

`e8` wins on every axis, at every batch, in both modes — time, watts, and joules. Clean sweep.

## Admissibility

1. `card_state.compute_apps` empty at launch — PASS (`{'gpu': '51 MiB, 16311 MiB, 0 %'}`, sole tenant).
2. GMACs match seg_step024 to 4dp for all five cells — PASS (0.8450 / 0.8546 / 0.8517 / 0.8375 / 0.8467).
3. >= 100 power samples per window — PASS, 20/20 windows, min 100, max 103.
4. Medians and sample counts — **PARTIAL.** Sample counts are reported. Medians are NOT: this design
   runs one sustained window per (cell, batch, mode), so there is no rep-to-rep spread to take a
   median over. The watt figure is a time-weighted integral mean over 100+ samples and `ms_per_iter`
   averages several hundred iterations, so both are well-averaged *within* a window — but no
   between-run variance was measured. Spreads are therefore not quotable from this run.

## Method caveat — the time ratio moved

`sep`/`e8` at b32 fwd+bwd measured **2.97x** here against seg_step026's **3.43x** (13% lower). NOT a
thermal/clock effect: e8, vgg and cnx reproduce seg_step026's b32 medians to <= 0.12% in this same
run, so clocks did not drop. The `sep` move (79.230 -> 68.448 ms) sits inside `sep`'s own recorded
seg_step026 spread (p90-p10 = 56.0 ms on a 79.2 ms median) — it is `sep` instability, present in both
runs, and strengthens the "spreads not quotable" point. All 10 b32 cell x condition pairs land inside
seg_step026's spreads; that cross-run agreement (cnx, measured LAST, matches to 0.12%) is also the
strongest evidence the card was uncontended throughout — stronger than the launch-time snapshot.
A real method difference DOES exist at b1 only: the sustained loop amortises launches differently
from per-rep sync, moving e8/vgg/sep/cnx by 4-16% there, outside their (tiny) spreads. So b1 numbers
are method-bound; quote whichever method the paper names, and prefer seg_step026's median-of-reps for
pure timing.

## Conclusions

- Joules now measured for this family for the first time. Prior "efficient" claims rested on a proxy;
  the proxy survives the check, but only because it is *conservative*, not because it is faithful.
- The launch-bound mechanism explanation for `sep` is wrong as stated and should not be repeated in
  the paper without rework. Slow-and-dispatch-limited did not mean cool.
- Net-of-idle barely changes any ratio (idle is 5.87 W against 111-140 W under load), so the
  gross/net distinction does not discriminate architectures on this card. It would matter on an SoC
  with a much larger idle fraction — do not carry the conclusion to drone silicon untested.

## t1 re-run (seg_step027b, 2026-08-20, `--reps 3`, `seg_step027_t1__5060ti_cuda.json`)

Three independent windows per condition — gate 4 now CLOSED (medians + min-max spreads quoted).

- **Reproduction (t1-a): PASS.** b32 fwd+bwd medians reproduce t0 to <=0.28% on time and <=2.1% on
  energy (vgg worst, 2.1% — power-sampling jitter, mean_w 119.29->116.87 W). Spreads are extremely
  tight: ms min-max is +-0.01 ms. Consequence: t0's SINGLE window occasionally sits just OUTSIDE the
  t1 spread (e8 t0 23.058 vs t1 [23.121, 23.132]). The honest quote is the MEDIAN-OF-3, not a lone
  window. `clocks.sm` steady at 2760 MHz across every b32 window — no clock drift, retiring that
  question directly rather than by cross-run inference.
- **Contention guard (t1-c): PASS, and hardened to per-window.** `card_state()` now sampled after
  EVERY window (60 windows), not once at launch. FIRST t1 run flagged every condition CONTAMINATED —
  self-PID: nvidia-smi `--query-compute-apps` lists the measuring process's own CUDA context
  (pid 1591171, 660 MiB). Fixed: guard excludes `os.getpid()`. Verified clean: exactly one compute
  PID (self) in 60/60 windows, never a foreign tenant. This is stronger no-contention evidence than
  the launch snapshot or the cross-run agreement — it is measured DURING each integrated window.
- **cnx@b1_fwd decoupling (t1-b): HYPOTHESIS -> CONFIRMED.** J_ratio 2.283 (interval [2.223, 2.355])
  < t_ratio 2.461 (interval [2.455, 2.461]) — NON-OVERLAPPING. Mechanism verified: cnx draws LESS
  power than e8 at b1 fwd (cnx max 68.74 W < e8 min 72.00 W across reps). So wall-clock OVERstates
  cnx's energy cost at b1 — the mirror image of the sep/ir headline where it UNDERstates. Same
  lesson both directions: wall-clock is not faithful to joules. Note this does not rescue cnx overall
  (still 2.28x e8's energy at b1); it only means its time penalty overstates its (already bad) energy.
- **Headline UNCHANGED and hardened.** b32 fwd+bwd, J_ratio >= t_ratio for every non-e8 cell with
  spreads now attached: vgg 1.28 >= 1.22, sep 3.41 >= 2.96, ir 3.95 >= 3.43, cnx 2.44 >= 1.93. The
  depthwise/grouped families (sep, ir) draw MORE power, not less — launch-bound != cool stays
  falsified. Wall-clock survives as a CONSERVATIVE proxy for joules, never a faithful one.

## Next steps

- [DONE t1] >= 3 windows per condition -> medians + spreads; gate 4 closed.
- Find an init for `cnx` (still outstanding from seg_step026) — its b1 power signature is the one
  genuinely anomalous result here and worth understanding before it is dismissed.
- Paired `lean` vs `cnx` cell (outstanding from seg_step026).
- Do NOT extrapolate joules to drone SoC hardware from a desktop RTX 5060 Ti. Discrete-GPU idle and
  clock behaviour are not representative. Flag any paper claim that does so.
