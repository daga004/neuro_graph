# SGNNET Experiment Queue — Historical Archive Part 8

*Archived from EXPERIMENT_QUEUE.md on 2026-09-13 (200-line rule split). Sections: continuation of part 7.*

---
*(continued from part 7)*

params). **`ir` is DOMINATED** — `sep` beats it on both axes (+1.16pp and 32% fewer params), so the
Pareto tag its -0.86pp/-8%-params earns under the rule is technically true and practically dead.
Inverted residuals expand INSIDE the block, so at iso-GMAC the budget goes to hidden width a 16x16
grid cannot use.

**Finding 2 — MACs are the WRONG BUDGET VARIABLE, and this is the bigger result for the paper.** At
iso-GMAC within +-1%, mean wall-clock per run spans 297s -> 1155s, a **3.9x range**. `sep` is the
MAC-cheapest block per layer and the SLOWEST net built from it: depthwise convs are kernel-launch
bound, not arithmetic bound. Any "efficient architecture" claim priced in MACs is unfalsifiable
against a 3.9x hidden term. This is the same lesson as seg_step015/021 (latency is slot-dependent)
arriving from the opposite direction — there the confound was the card, here it is the block. Tag
CONFIRMED for wall-clock on mini_mps; JOULES ARE NOT MEASURED and the ordering may differ on a card
with different launch overhead, so a 5060ti replication is required before this goes in the paper.

**Finding 3 (free, from `vgg` - `e8`) — the residual alone is +0.46pp at NEGATIVE cost** (711,835 vs
731,624 params; the width solver shrank the interior to pay for it). Below the bar, so NEUTRAL on
accuracy, but it is strictly the better default. Every remaining VGG-shaped arm in this line should
carry a skip on its c->c repeats.

**Cross-step HYPOTHESIS worth chasing: `cnx` AT SCRATCH (0.2674) BEATS seg_step022's `lean` WITH the
sliced ImageNet init (0.2618), at lower GMAC (0.8467 vs 0.8450 — parity) .** If it holds, the +4.26pp
init advantage that dictated this step's whole design is not insurmountable by architecture. NOT
CONFIRMED: the two numbers come from different harnesses (different stem, different run), so they are
not paired. A paired `lean`-vs-`cnx` cell is needed before this is claimed anywhere.
**Seed-spread caveat:** `sep` nearly doubled its spread (+-0.0115 vs `e8`'s +-0.0070). Wide depthwise
stacks at scratch are less stable, which matters because scratch is exactly this step's regime.
**Convergence:** best_ep means 37-45 across cells, all well inside 60 epochs; no cell was truncated.

**Follow-on (needs go-ahead):** find an init for `cnx` — the question this step explicitly deferred.
It cannot slice VGG, so the options are self-supervised pretraining on the same imagenette pool, or
distilling the encoder from the E2 teacher before the seg head is attached.

**seg_step026 block timing on CUDA — DONE (5060ti_cuda, 2026-08-19,
`scripts/seg/seg_step026_block_timing.py`, log
`logs/seg_step026_block_timing__5060ti_cuda.log`, result
`results/seg/seg_step026_t0__5060ti_cuda.json`).**
The 5060ti replication seg_step024's Finding 2 demanded. Timing only — no training. Widths **read**
from `results/seg/seg_step024_t0__mini_mps.json`; GMACs match to 4dp
(0.8450/0.8546/0.8517/0.8375/0.8467), which is the check that the read happened. Card idle at launch
(`compute_apps: []`, 48/16311 MiB, 0% util), so b1 is admissible under the seg_step015 rule.

| cell | GMAC | b1_fwd | b1_fwd_bwd | b32_fwd | b32_fwd_bwd |
|---|---|---|---|---|---|
| e8 | 0.8450 | 0.39 / 1.00x | 1.63 / 1.00x | 6.92 / 1.00x | 23.07 / 1.00x |
| vgg | 0.8546 | 0.48 / 1.24x | 1.81 / 1.12x | 9.26 / 1.34x | 28.13 / 1.22x |
| sep | 0.8517 | 0.63 / 1.62x | 2.53 / 1.56x | 26.11 / 3.77x | 79.23 / 3.43x |
| ir | 0.8375 | 0.84 / 2.16x | 4.91 / 3.02x | 32.29 / 4.67x | 79.44 / 3.44x |
| cnx | 0.8467 | 0.95 / 2.43x | 2.84 / 1.74x | 15.16 / 2.19x | 44.61 / 1.93x |

**CONFIRMED — MACs misprice compute on CUDA too.** goals.md pre-registered two branches: architectural
(ratio survives at ~3-4x) vs launch-bound (compresses to <=2x). At b32 fwd+bwd — the batch behind
seg_step024's 297s->1155s — `sep`/`e8` = **3.43x on CUDA vs 3.89x on MPS**. Architectural branch,
unambiguously; no third run needed. A card that amortises dispatch far better than MPS does NOT rescue
`sep`; the penalty is arithmetic intensity of wide depthwise stacks, not launch overhead. Two-backend
confirmation clears seg_step024 Finding 2 for the paper. **Joules still NOT measured** — that is the
axis the goal actually cares about and remains the open follow-on.

**Variance caveat.** `sep` b32_fwd_bwd p90-p10 = 56.0 ms on a 79.2 ms median; `ir` b32_fwd_bwd 48.9 ms
on 79.4 ms; `ir` b1_fwd p90-p10 = 2.261 ms, LARGER than its own 0.844 ms median. Card was idle, so
this is allocator/autotune jitter, not co-tenancy. Table reports medians. **`ir` b1 is not quotable.**

**Method note.** `tm` reported this job `done` with the artifact absent and the controller-local
`run.log` empty; the run had actually succeeded and only the reporting was broken. Five
training-manager defects of one class (controller reports success it never verified; loses information
at the local<->remote boundary) were found and patched. Result was written `*__local.json` because the
launcher never exported `SGN_SLOT`; retagged `5060ti_cuda` with a `slot_note` recording provenance,
not silently renamed.

**seg_step027 block ENERGY on CUDA — DONE (5060ti_cuda, tm job 25 exit 0, 2026-08-19,
`scripts/seg/seg_step027_block_energy.py` + `scripts/seg/seg_power.py`, result
`results/seg/seg_step027_t0__5060ti_cuda.json`).**
Joules per iteration for the five iso-GMAC cells — the axis the efficiency goal actually names, never
measured anywhere in this line before. Sustained 12.0 s window after 3.0 s warmup, `nvidia-smi
power.draw` at ~8 Hz, trapezoidal integration over real sample timestamps; idle 5.87 W subtracted for
the net column. Widths **read** from seg_step024; GMACs match to 4dp. Card sole tenant
(`compute_apps: []`). 20/20 windows carry >= 100 power samples (min 100, max 103).

| cell | b32 fwd+bwd ms | W | mJ/it | t_ratio | J_ratio | Jnet_ratio |
|---|---|---|---|---|---|---|
| e8 | 23.058 | 111.36 | 2566.4 | 1.00x | 1.00x | 1.00x |
| vgg | 28.135 | 119.29 | 3340.0 | 1.22x | 1.30x | 1.31x |
| sep | 68.448 | 128.33 | 8699.6 | 2.97x | 3.39x | 3.45x |
| ir | 79.213 | 128.45 | 10147.8 | 3.44x | 3.95x | 3.99x |
| cnx | 44.554 | 140.07 | 6228.7 | 1.93x | 2.43x | 2.46x |

**Pre-registered branch (a) fires — but the MECHANISM is FALSIFIED.** goals.md predicted branch (b):
if `sep` is launch-bound it idles the SMs and should draw *markedly less* power than `e8` while
staying ~3.4x slower, which would reverse its verdict for a battery drone. It draws **more** — 128.33 W
vs 111.36 W at b32 fwd+bwd, and 108.40 W vs 72.38 W at b1 fwd, where the depthwise families are the
hottest cells measured. Dispatch-limited did not mean cool. So **wall-clock UNDERSTATES the energy
cost of the depthwise/grouped families**: J_ratio >= t_ratio in every block for every non-`e8` cell
but one. The drone case against `sep`/`ir` is *stronger* than seg_step026 implied, not weaker — the
opposite of the risk this step was written to check. `e8` sweeps every axis at every batch in both
modes. Wall-clock survives as a proxy only because it is conservative, not because it is faithful.

Lone exception, **CONFIRMED by t1** (was HYPOTHESIS): `cnx` at b1 fwd decouples favourably — below
`e8` in power, J_ratio 2.283 [2.223, 2.355] < t_ratio 2.461 [2.455, 2.461], non-overlapping (t1
`--reps 3`); `cnx` max 68.74 W < `e8` min 72.00 W. Wall-clock *overstates* `cnx` energy at b1 — mirror
of the `sep`/`ir` understatement. Reverses hard at b32 (140.90 W, hottest cell); does not rescue `cnx`
overall (still 2.28x `e8` energy at b1).

**Gate 4 CLOSED by seg_step027b t1** (5060ti_cuda, tm job 26 exit 0, 2026-08-20, `--reps 3`,
`results/seg/seg_step027_t1__5060ti_cuda.json`). 3 windows per (cell, batch, mode): b32 medians
reproduce t0 to <=0.28% (time) / <=2.1% (energy), spreads now quotable and tight (ms +-0.01 ms),
`clocks.sm` steady 2760 MHz (no drift). Quote median-of-3, not a single window. Contention guard
hardened to per-window `card_state` (60/60 windows clean; first t1 run's CONTAMINATED flag was
self-PID, now excluded via `os.getpid()`).

**Method caveat — the time ratio moved.** `sep`/`e8` b32 fwd+bwd = **2.97x here vs seg_step026's
3.43x** (13% lower). Not thermal: e8/vgg/cnx reproduce seg_step026's b32 medians to <= 0.12% in this
same run, and the `sep` move sits inside its own seg_step026 p90-p10 (56.0 ms on 79.2 ms) — `sep`
instability, present in both runs. All 10 b32 pairs land inside seg_step026 spreads; cnx, measured
last, matching to 0.12% is also the strongest no-contention evidence for the whole run. b1 IS
method-bound (sustained loop vs per-rep sync moves e8/vgg/sep/cnx 4-16%, outside spreads). Quote
whichever method the paper names; prefer seg_step026's median-of-reps for pure timing.

**Scope limit.** Net-of-idle barely moves any ratio (5.87 W idle against 111-140 W under load), so
gross/net does not discriminate architectures on this card. That would not hold on an SoC with a large
idle fraction. **Do NOT extrapolate these joules to drone silicon** — discrete-GPU idle and clock
behaviour are not representative. Flag any paper claim that does.

**seg_step022/023 M_FPM pyramid — DONE (mini_mps, 2026-08-16, `scripts/seg/seg_step022_pyramid.py
--tag t0`, log `logs/seg/seg_step022_pyramid_t0__mini_mps.log`).** 8 cells x 5 seeds x 60ep, E2->E7, arm H1
(alpha=2.0 beta=1.0), 128px/16x16 held fixed. **Why now: seg_step014's CONFIRMED NULL** (a better teacher
buys nothing) **means the binding constraint is the student's CAPACITY**, so reallocating it inside the
1 GMAC ceiling is the lever — and the pyramid is the only part of the net that is a design choice rather
than a slice of VGG. 022 = branch ablation (`no_pool`/`no_d1`/`no_d4`/`no_d8`/`no_d16`); each drop frees
~111K params and 0.029 GMAC (0.8757 -> 0.8472G), and at a 16x16 grid a rate-16 kernel already spans the
whole map so `d16` is a candidate for pure cost. 023 = **true global context**: `M_FPM.pool` is a 1x1 conv
on a 3x3 max-pool, i.e. LOCAL despite its name, so there was no image-level vector anywhere in this net —
`gap_cat` adds one by GAP+concat for **+8,896 params and +0.0001 GMAC**. `gap_se` feeds the SAME vector in
multiplicatively and is a **pre-registered CONTROL, not a second bet**: gate-death (steps 873-916) and
GLAM T0 (mul hurts, add neutral) both predict cat >= se, and an se win falsifies both on a dense spatial
task. Bar **+1.2pp** (~2 sigma of the hint arm's +-0.56pp seed spread, seg_step011); a cell within +-1.2pp
at LOWER cost is scored WIN(pareto). Enabling refactor verified INERT twice — `seg_train.py` extraction
and the MFPM rewrite each reproduce seg_step010 bit-identically (best_mAP=0.1056 @ep1, same per-class AP,
same 851,816p / 0.8757G); MFPM state_dict keys unchanged so existing checkpoints still load.

**RESULT (40 runs, 3.4h).** Control VALID: `full` = 0.2649 ±0.0081, reproducing seg_step010's H1
(0.2644) and sitting at the E2 teacher (0.2650). Cells, Δpp vs full:
`no_pool` **+0.22** (842,920p / 0.8735G) · `no_d1` −0.41 (740,520p / 0.8472G) · `no_d16` −1.14 ·
`no_d8` −1.60 · `no_d4` **−2.09** · `gap_cat` −0.12 · `gap_se` +0.32 (±0.0121).
**No cell cleared the +1.2pp bar — 022 and 023 are both NULL for accuracy, and the whole answer is
on the cost axis.** (1) **`pool` is dead weight — CONFIRMED**: dropping the 1x1-on-maxpool branch is
+0.22pp at −8,896p, i.e. free in both directions; it never was a pyramid branch. (2) **`d1` is nearly
free — CONFIRMED Pareto win**: −0.41pp buys −111,296p (−13% of the student) and −0.0285 GMAC.
(3) **Ablation order is NOT monotonic in dilation rate** (d4 −2.09 > d8 −1.60 > d16 −1.14 > d1 −0.41):
the MIDDLE of the cascade carries the work, not the widest receptive field. HYPOTHESIS —
depth-of-cascade matters more than rate coverage; the clean test is a same-depth/different-rate cell
this design does not contain. (4) `no_d16` at −1.14pp is UNDER the bar, so the pre-registered "d16 is
pure cost at 16x16" prediction is **NOT supported** — scoring it WIN(pareto) would be reading the bar,
not the data. (5) Secondary HYPOTHESIS: the three LOSS cells halved the seed spread (±0.0040-0.0048 vs
±0.0081), consistent with losing a degree of freedom rather than losing signal at random.
**seg_step023 — TRUE GLOBAL CONTEXT IS A NULL, both ways.** `gap_cat` −0.12pp and `gap_se` +0.32pp are
both inside noise. The gate-death theorem and GLAM T0 predicted cat >= se; observed se >= cat by
+0.44pp, which is well inside `gap_se`'s own ±0.0121 spread (the widest in the run), so **neither the
prediction nor its falsification is supported — this is an underpowered tie, not a result.** What IS
CONFIRMED: at a 16x16 grid an image-level vector adds nothing for 8,896p, in either polarity. Most
economical reading (HYPOTHESIS): the d4->d8->d16 cascade already spans the map, so a GAP vector is
redundant rather than useless in principle.
**Actionable: a `no_pool + no_d1` student is the new default candidate at 731,624p / 0.8450G, ~14%
params and 3.5% MACs off E7 for ~0.2pp.** MEASURED in t1 (2026-08-17, 10 runs): `lean` = 0.2618
±0.0056 vs `full` 0.2649 ±0.0081, **-0.31pp at 731,624p / 0.8450G — WIN(pareto)**. The Compounding
Rule check passes: naive sum of the two t0 deltas is -0.19pp (no_pool +0.22, no_d1 -0.41), observed
-0.31pp, a 0.12pp gap well inside either cell's seed spread. **CONFIRMED: `pool` and `d1` drops are
additive; lean is adopted as the new default student.** (The t1 process finished all 10 runs but its
JSON write died with EPERM during the volume fault; the file was rebuilt verbatim from the log —
`elapsed_s` and per-class finals are unrecoverable, noted in the file.)
Results `results/seg/seg_step022_t0__mini_mps.json` + `..._t1__mini_mps.json`;
write-up `learnings/concepts/seg_mfpm_pyramid.md`
(split out of `seg_encoder_levers.md` at the 200-line cap, pointer left behind).

**seg_step019 — DONE (5060ti_cuda, 6 arms, b1+b32). Memory branch (b); latency branch (a) —
RETRACTED by seg_step021 above, which re-ran it on a free card.**
b1 peak mem: E9 4 / **E7 12** / E11 10 / **E12 12** / E10 19 / E2 27 MB. **E12/E7 = 1.00x -> branch
(b): memory is flat to allocation too.** With latency (step016) and accuracy (step017/018) already
flat, **the seg ladder has no architectural headroom left below 1 GMAC** — only the budget moves any
metric. Also **falsifies the MPS 53-vs-45 MB hint** that E12 was heavier: that was the driver pool,
as declared. b1 latency: E9 2.553 / E7 2.670 / E11 2.662 / E12 2.644 / E10 2.893 / E2 3.012 ms ->
**E9/E7 = 0.956x, branch (a)**: the flat-below-1-GMAC floor generalises to CUDA, and the cpu-derived
branch-(b) prior was wrong (E12 is 1.01x E7 here, not 1.32x faster). **Caveat, and it is why this is
tagged HYPOTHESIS not CONFIRMED: PID 204307 was co-resident, contention inflates the fixed term, and
that biases toward the branch that fired.** Memory is unaffected (per-process counter). Needs one
re-run on a free GPU. b32 is the clean half: 0.233/0.511/0.492/0.509/0.916/1.307 ms/frame, E2/E7 =
2.56x vs 3.69x MACs (69%, matching MPS's 74%) — **at batch 32 MACs do buy throughput on both slots.**
Ran via `--no_pretrained` (new bench-only flag) on `~/solarflare/venv/bin/python`; the shared
`~/sgnnet_bench/venv` has a torch-cu128 / torchvision-cu130 mismatch and was **not** touched.

**seg_step019 pre-registration (retained for audit) — was QUEUED (5060ti_cuda, ~3 min).**
Script `scripts/seg/seg_step015_latency.py` with a new bench-only `--no_pretrained` flag (sliced/pre
