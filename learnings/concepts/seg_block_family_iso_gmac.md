# Encoder block family at a fixed MAC budget (seg_step024)

**Status:** CONFIRMED for accuracy on mini_mps, scratch regime only. Wall-clock CONFIRMED on
two backends (seg_step026). Energy measured on CUDA (seg_step027) — wall-clock is a *conservative*
proxy for joules, not a faithful one.
**Result:** `results/seg/seg_step024_t0__mini_mps.json` · **Code:** `scripts/seg/seg_blocks.py`,
`scripts/seg/seg_step024_blocks.py` · **Queue entry:** `learnings/EXPERIMENT_QUEUE.md`

## Why the step existed

Every seg arm E0–E12 is a VGG-shaped stack of dense 3×3 convs. That was inherited from FgSegNet_v2,
never measured. seg_step014 (CONFIRMED NULL: a better teacher buys nothing) had already shown the
binding constraint is the student's capacity, and seg_step022 closed the head side. The encoder block
was the last unexamined design choice inside the 1 GMAC drone ceiling.

## The two design decisions that make the numbers readable

**Everything is scratch, and the base is `e8`.** The sliced ImageNet init is worth +4.26pp
(seg_step003) — larger than any architecture lever measured in this line. No non-VGG family can
inherit that slice: there is no VGG counterpart to a 7×7 depthwise kernel. Reading `cnx` against the
pretrained `lean` would report *family + init* as one number, dominated by init. So every cell is
random-init and the paired base is `e8`, the lean architecture at random init.

**Iso-GMAC, not iso-width.** Separable and inverted-residual blocks are several times cheaper per
layer. Comparing them at E8's channel counts just measures a smaller net — that is arm E4, already a
LOSS. Each family's interior width is bisected onto e8's 0.8450 GMAC, so a cheap block is *spent* on
width rather than banked. Cells landed within ±1.1% of budget; the residual is integer channel
quantisation in `max(8, int(round(c * width)))`, not a solver defect.

Held fixed: 3 stages, reps [2,2,3], stride 8, dense 3×3 stem (depthwise is degenerate at 3 input
channels), **encoder output pinned at 128 channels** so the seg_step010 feature hint — which reads
`t_enc[:, :C_student]` — is byte-identical across cells. E2 teacher, arm H1, 128px→16×16, 60ep,
seeds 42–46.

## Results

| cell | block | width | mean | ± | Δpp | params | GMAC | s/run |
|---|---|---|---|---|---|---|---|---|
| e8 | dense 3×3, no skip | 1.000 | 0.2516 | .0070 | base | 731,624 | 0.8450 | 297 |
| vgg | dense 3×3 + residual | 0.859 | 0.2562 | .0066 | +0.46 | 711,835 | 0.8546 | 441 |
| sep | dw3×3 → pw1×1 | 3.261 | 0.2546 | .0115 | +0.30 | 457,383 | 0.8517 | 1155 |
| ir | MobileNetV2 inv. residual | 0.919 | 0.2430 | .0063 | −0.86 | 676,476 | 0.8375 | 686 |
| **cnx** | ConvNeXt dw7×7 + 4× MLP | 0.402 | **0.2674** | .0082 | **+1.58** | 902,554 | 0.8467 | 591 |

Bar: +1.2pp over `e8` (~2σ of the hint arm's seed spread).

### `cnx` wins, but buys accuracy with memory

+1.58pp clears the bar — the first outright WIN in this line since the feature hint (seg_step010).
It is not free: +23% params at the same GMAC. What it demonstrates is that a large *depthwise*
receptive field is the cheapest way to buy accuracy at a 16×16 grid, which is the opposite trade to
the dilated pyramid seg_step022 measured — dilation widens the receptive field of a *dense* kernel and
was worth nothing; widening it depthwise, with the saved budget spent on an MLP, is worth 1.58pp.

The frontier now has **two ends at one budget**, and the drone deployment picks by which resource is
actually scarce:
- **`sep` for memory** — −37% params, +0.30pp. Same compute, same accuracy, a third less weight.
- **`cnx` for accuracy** — +1.58pp, +23% params.

### `ir` is dominated — record it so it is not retried

`sep` beats `ir` on **both** axes: +1.16pp and 32% fewer params. The WIN(pareto) tag `ir` earns from
the verdict rule (cheaper than base, inside the bar) is technically correct and practically dead.
Mechanism: the inverted residual expands *inside* the block, so at iso-GMAC the budget is spent on
hidden width that a 16×16 output grid cannot use. Expansion-inside-block is the wrong shape for a
coarse-grid task.

### The residual alone is +0.46pp at negative cost

`vgg` and `e8` are the same dense 3×3 shape in the same harness, differing **only** by a skip on the
c→c repeats — so `vgg − e8` isolates the skip connection. +0.46pp, and *cheaper* (711,835 vs 731,624
params, because the width solver shrank the interior to pay for the residual's MACs). Below the bar,
so NEUTRAL on accuracy, but strictly the better default. Every remaining VGG-shaped arm in this line
should carry a skip on its c→c repeats.

## The finding that matters most: MACs are the wrong budget variable

At iso-GMAC within ±1%, mean wall-clock per run spans **297s → 1155s — a 3.9× range**.

`sep` is the MAC-cheapest block per layer and produces the **slowest net of the five**. Depthwise
convolutions are kernel-launch bound, not arithmetic bound: each one is a tiny op with fixed dispatch
overhead, and the width solver's `w=3.26` multiplies *how many* of them run. The MAC count cannot see
this, so it prices `sep` as free.

Consequence for the paper: **any "efficient architecture" claim priced in MACs is unfalsifiable
against a 3.9× hidden term.** This is the same lesson as seg_step015/021 (see
`seg_latency_slot_dependence.md`) reached from the opposite direction — there the confound was the
card, here it is the block, and both corrupt the same axis.

**Limits, stated plainly.** Wall-clock is CONFIRMED on two backends, not one — the 5060ti
replication the earlier version of this section demanded has run (seg_step026). Joules have now been
measured too (seg_step027, CUDA only); see below. What remains unmeasured is any of this on drone
silicon, and between-run variance on the energy figures.

**seg_step026 — CUDA replication, CONFIRMED.** Same five cells, widths *read* from seg_step024 (GMACs
match to 4dp: 0.8450/0.8546/0.8517/0.8375/0.8467), so nothing was re-solved. Card was clean at launch
(`compute_apps: []`, 48/16311 MiB, 0% util), so the small-batch numbers are admissible under the
seg_step015 rule. At b32 fwd+bwd — the batch that produced seg_step024's 297s→1155s — `sep`/`e8` is
**3.43× on CUDA vs 3.89× on MPS**. That lands in goals.md's *architectural* branch ("ratio survives at
~3–4×"), not the *launch-bound* branch ("compresses to ≤2×"). A card that amortises dispatch far
better than MPS did not rescue `sep`. The MACs-misprice-compute claim therefore generalises across two
very different backends and is quotable in the paper.

Full iso-GMAC spreads on CUDA: b1_fwd 2.43×, b1_fwd_bwd 3.02×, b32_fwd 4.67×, b32_fwd_bwd 3.44×.

**Variance caveat on the CUDA run.** Two cells are noisy enough to constrain what may be quoted:
`sep` b32_fwd_bwd p90−p10 = 56.0 ms on a 79.2 ms median, `ir` b32_fwd_bwd p90−p10 = 48.9 ms on 79.4 ms,
and `ir` b1_fwd p90−p10 = 2.261 ms *exceeds* its own 0.844 ms median. The card was idle, so this is
allocator/autotune jitter, not co-tenancy. Medians (not means) are what the table reports and what the
3.43× is computed from. **`ir` b1 numbers are not quotable at all.**

**Slot-tag provenance.** The run tagged its own output `__local` because `launch_slot.sh` did not
export `SGN_SLOT` (a training-manager bug, since fixed). The result was retagged `5060ti_cuda` from
the tm queue entry, corroborated by `card_state.name = NVIDIA GeForce RTX 5060 Ti`. Recorded in the
JSON's `slot_note` rather than silently renamed.

**seg_step027 — energy on CUDA. Branch (a), and the launch-bound mechanism is FALSIFIED.**
Joules per iteration for the same five cells, widths again *read* from seg_step024 (GMACs match to
4dp), card sole tenant, 20/20 windows with >= 100 power samples. At b32 fwd+bwd:

| cell | ms | W | mJ/it | t_ratio | J_ratio | Jnet_ratio |
|---|---|---|---|---|---|---|
| e8 | 23.058 | 111.36 | 2566.4 | 1.00x | 1.00x | 1.00x |
| vgg | 28.135 | 119.29 | 3340.0 | 1.22x | 1.30x | 1.31x |
| sep | 68.448 | 128.33 | 8699.6 | 2.97x | 3.39x | 3.45x |
| ir | 79.213 | 128.45 | 10147.8 | 3.44x | 3.95x | 3.99x |
| cnx | 44.554 | 140.07 | 6228.7 | 1.93x | 2.43x | 2.46x |

The pre-registered prediction was that `sep`, being launch-bound, would *idle* the SMs and draw
markedly less power than `e8` — which would have made it slow-but-cheap and reversed its verdict for a
battery drone. It draws **more**: 128.33 W vs 111.36 W here, and 108.40 W vs 72.38 W at b1 fwd, where
the depthwise families are the hottest cells in the table. **Do not repeat the launch-bound
explanation for `sep` in the paper without rework.** The practical consequence runs the other way from
the risk being tested: J_ratio >= t_ratio in every block for every non-`e8` cell but one, so
**wall-clock understates the energy cost of the depthwise/grouped families** and the drone case
against `sep`/`ir` is stronger than timing alone suggested. `e8` sweeps every axis in every condition.

**Energy caveats, binding on what may be quoted.** (i) t0 was one window per condition; **seg_step027b
t1 (`--reps 3`) closed this** — b32 medians reproduce t0 to <=0.28% (time) / <=2.1% (energy), spreads
now quotable and extremely tight (ms +-0.01 ms), `clocks.sm` steady 2760 MHz (no drift). Quote the
median-of-3, not a single window: t1 spreads are tight enough that t0's lone window sometimes falls
just outside. Per-window `card_state` confirmed the card clean in 60/60 windows (self-PID excluded). (ii) The `sep`/`e8` time ratio reads **2.97x here vs seg_step026's 3.43x**
— not thermal (e8/vgg/cnx reproduce seg_step026's b32 medians to <= 0.12% in the same run) but `sep`
instability: the move sits inside `sep`'s own seg_step026 p90-p10 (56.0 ms on 79.2 ms). All 10 b32
pairs land inside seg_step026 spreads, which is also the strongest no-contention evidence for the run.
b1 is genuinely method-bound (sustained loop vs per-rep sync, 4-16% shifts); pure timing should quote
seg_step026's median-of-reps. (iii) Net-of-idle barely moves any ratio (5.87 W against 111-140 W
under load), so gross/net does not discriminate architectures *on this card* — it would on an SoC with
a large idle fraction. **These joules must not be extrapolated to drone silicon**; discrete-GPU idle
and clock behaviour are not representative. (iv) `cnx` at b1 fwd is the lone favourable decoupling
and reverses at b32 — **CONFIRMED by t1**: J_ratio 2.283 [2.223, 2.355] < t_ratio 2.461 [2.455,
2.461], non-overlapping; `cnx` draws less power than `e8` (max 68.74 W < `e8` min 72.00 W). Wall-clock
*overstates* `cnx`'s energy at b1 — mirror image of the `sep`/`ir` understatement. Does not rescue
`cnx` (still 2.28x `e8` energy); only its time penalty overstates its already-poor energy.

## Open, not claimed

**`cnx` at scratch (0.2674) beats seg_step022's `lean` with the sliced ImageNet init (0.2618), at
equal GMAC.** If it holds, the +4.26pp init advantage that dictated this step's entire design is not
insurmountable by architecture — which would be a substantially larger claim than the one this step
set out to make. It is **NOT CONFIRMED**: the two numbers come from different harnesses (different
stem, different run) and are not seed-paired. A paired `lean`-vs-`cnx` cell settles it.

**Finding `cnx` an init** is the question this step deliberately deferred. It cannot slice VGG. The
two options that do not require a download are self-supervised pretraining on the existing imagenette
pool, or distilling the encoder from the E2 teacher before the seg head is attached.

**Seed-spread caveat.** `sep` nearly doubled its spread (±0.0115 vs `e8`'s ±0.0070). Wide depthwise
stacks at scratch are less stable — which matters, because scratch is exactly the regime this step
measures. Convergence was fine everywhere: best_ep means 37–45, all inside 60 epochs, no truncation.
