# SGNNET Experiment Queue — Historical Archive Part 9

*Archived from EXPERIMENT_QUEUE.md on 2026-09-13 (200-line rule split). Sections: continuation of part 8.*

---
*(continued from part 8)*

arms rebuilt as `shaped` at IDENTICAL shapes — GMAC verified bit-equal locally: E7 0.8757, E11
0.8461, E12 0.8164 — because weight *values* cannot change latency or peak memory; never for a
training script). The 5060ti has no cached vgg16 checkpoint and this avoids a 553 MB copy. Arms
`E9,E7,E11,E12,E10,E2` at b1/b32. Two things are being closed at once, both keyed on the **cheapest**
arm per the step015 method lesson, and both fixed **before the run**:
- **(1) MEMORY — the last unmeasured Pareto column below 1 GMAC.** MPS reports a driver-wide pool
  (all arms read 45–53 MB, declared *not a result*); CUDA `max_memory_allocated` is per-process, so
  it is valid even with the teammate's PID 204307 co-resident. Rule: **(a)** E12 peak ≥ 1.10× E7 ->
  memory breaks the E7/E11/E12 tie the same way params did, E7 wins the operating point on a third
  axis; **(b)** within ±10% -> **memory is flat to allocation too**, and with latency (step016) and
  accuracy (step017/018) already flat, the seg ladder has **no architectural headroom left below
  1 GMAC** — only the budget itself moves any metric.
- **(2) LATENCY — tests `seg_latency_pareto.md`'s standing HYPOTHESIS** that the dispatch-bound /
  flat-below-1-GMAC finding is *stronger* on faster silicon. Rule: **(a)** E9 (0.26 G) ≥ 0.95× E7's
  b1 ms -> the floor generalises, CONFIRMED cross-slot, MAC reduction below 1 G buys no time on any
  slot; **(b)** E9 ≤ 0.85× E7 -> the floor is **MPS-specific**, MACs do buy time on CUDA, and the
  drone conclusion becomes slot-dependent — which would matter, since the drone will not ship on an
  M-series GPU; **(c)** 0.85–0.95× -> inconclusive, report as such.
**Prior evidence that (b) is live, recorded before the run so it is not hindsight:** the local
shape-check pass above ran on **cpu** and there E12 is **1.32× FASTER** than E7 (2.876 vs 3.795 ms),
the exact opposite of the MPS ordering (E12 1.065× slower). Conv count already behaves differently
off MPS, so branch (b) is the honest prior, not (a). Joules stay blocked regardless — power
telemetry is device-wide and would read the teammate's job.

**seg_step018 E12 seed extension — DONE (mini_mps, 5 cells, 1567s, failures=none). Branch (b).**
**CONFIRMED NULL at n=10: mean +0.38pp, sd 0.67, t=+1.79, 7/10 positive** — under the +0.5pp bar and
well under the t>=2.26 the rule required. E7 0.2644 vs E12 0.2682 over the same 10 seeds. Extending
the sample **halved the effect** (+0.55 -> +0.38pp) while barely moving t (+1.59 -> +1.79), which is
what regression to the mean looks like: the n=5 read was a favourable draw, not a small true effect
being under-powered. Had branch (a) been called on the n=5 mean, this line would now carry a
"width beats depth at iso-cost" claim its own extension does not support.
**The result, stated positively: accuracy-per-MAC at ~0.9 GMAC is FLAT TO ARCHITECTURE.** Combined
with E11 (-0.31pp, n=5), 3 / 4 / 7 convs at matched MACs all land inside the post-hint noise floor.
VGG's depth is not load-bearing *and* width does not substitute for it — the budget, not its
allocation, is what sets accuracy here. **E7 remains the operating point** and now wins on the
tiebreak it always had: same accuracy, same b1 latency, **0.85M params vs E12's 1.09M (-22%)**.
**Consequence for the seg line:** with latency retired below 1 GMAC (step016) and now allocation
retired at ~0.9 G (step017/018), the ladder is at a genuine ceiling on every axis measured so far.
The remaining headroom is **memory and Joules**, both still unmeasured and both blocked on the 5060ti.
Results: `results/seg/seg_step010_H1_a_e12_seed4[7-9]__mini_mps.json`, `..._seed5[01]__...`.

**seg_step018 pre-registration (retained for audit) — QUEUED (mini_mps, 5 seeds).**
seg_step017 came back with E11 a clean branch-(b) null (mean **-0.31pp**, sd 1.20, t=-0.57, 2/5
positive) but E12 **on the line**: mean **+0.55pp** (sd 0.77, **t=+1.59**, 4/5 positive, deltas
+1.06/+0.17/+1.61/+0.15/-0.26). That crosses the pre-registered +0.5pp branch-(a) threshold while
**failing significance at n=5** (t=1.59 vs the 2.78 needed for p<0.05 at df=4). Declaring branch (a)
off a mean that its own spread does not support would be exactly the post-hoc move pre-registration
exists to prevent, so the call is **deferred, not made**, and the sample is extended instead. E7's
hint baseline **already has seeds 47-51**, so only E12 needs running — the pairing stays exact and
the extension costs 5 cells, not 10. **No re-analysis of 42-46 alone will be reported as a verdict.**
**Pre-registered rule at the full n=10** (fixed now, before any of 47-51 exists): (a) **mean >=
+0.5pp AND t >= 2.26** (p<0.05, df=9) -> depth is NOT load-bearing, width reallocation wins at
iso-cost, operating point moves off E7 — **and it is still bought with +30% params (1.09M vs 0.85M)
and must be reported on the Pareto table, not as a free lunch**; (b) **anything else** -> null,
allocation at ~0.9G is flat to architecture, E7 stays the operating point and the seg line's
remaining headroom is only memory/Joules. Note the asymmetry is deliberate: the marginal n=5 result
is currently *favourable*, so the burden is put on the favourable branch.

**seg_step017 depth-vs-width at iso-latency — DONE (mini_mps, 10 cells, 3103s, failures=none).**
**E11 = branch (b), CONFIRMED null.** Paired vs E7 on the same seeds 42-46: -1.06 / -1.88 / +0.98 /
-0.31 / +0.73 -> mean **-0.31pp**, sd 1.20, **t=-0.57**, 2/5 positive. Inside the +/-0.56pp post-hint
noise floor, so 4 convs at w0.75 buys nothing on accuracy — and it carries **+30% params** (1.11M vs
0.85M) at the same latency, so E11 is not tied with E7, it is **Pareto-dominated**.
**E12 = deferred to seg_step018, NOT called.** Mean +0.55pp but t=+1.59 at n=5; see the block above.
Reported here so the number is on record without a verdict attached to it.
Results: `results/seg/seg_step010_H1_a_e11_seed4*__mini_mps.json`, `..._a_e12_seed4*...`.

**seg_step017 pre-registration (retained for audit) — QUEUED (mini_mps, H1 hint, 5 seeds x 2 arms).**
seg_step016 retired latency as a selection criterion below 1 GMAC (everything from 0.26G to 0.88G
lands in 0.81-0.96 ms at b1), which **removes the reason E11/E12 were blocked from accuracy runs**
and simultaneously makes them the only free sample points on the one surviving axis: **accuracy at
iso-cost**. E7 / E11 / E12 are within 8% on MACs and within 6.5% on b1 latency but allocate that
budget completely differently — 7 convs at w0.5 vs 4 at w0.75 vs 3 at w1.0 — so this asks whether
VGG's depth is load-bearing or whether the same cost buys more accuracy as width. Config is
seg_step010's H1 exactly (hint beta=1, logit KD alpha=2, T=2, 60ep, sliced init, E2 teacher), so the
**E7 baseline is the existing 0.2644 +/-0.0056 on seeds 42-46** and only E11/E12 need running; paired
per seed. Hint path validated on E11 with a real 1-epoch run (student 192ch vs teacher 256ch slice
works, artifact deleted) per the step011 lesson that --smoke_test misses the real path.
**Pre-registered decision rule** on the better of E11/E12 vs E7, using the post-hint noise floor
(+/-0.56pp, so +/-0.5pp is readable at n=5): (a) **>= +0.5pp** -> depth is NOT load-bearing, width
reallocation wins at iso-cost, and the operating point moves off E7; (b) **within +/-0.5pp** ->
allocation is neutral and **accuracy-per-MAC at ~0.9G is flat to architecture**, which would mean the
ladder is at a genuine ceiling and the seg line's remaining headroom is only memory/Joules;
(c) **both <= -0.5pp** -> VGG's 7-conv depth IS load-bearing and cannot be traded for width.
**Stated confound, not discovered later:** E11/E12 carry ~1.11M/1.09M params against E7's 0.85M, so a
branch-(a) win is bought with **+30% params** and must be reported on the Pareto table, not as a free
lunch. Branch (b) is the likeliest and the least interesting, which is why the rule is written before
the numbers.

**seg_step016 dispatch-count lever — DONE (mini_mps, 6 cells, 200 reps each, failures=none).**
**Pre-registered branch (c) fires — the prediction is FALSIFIED, and it was this project's own
prediction.** At iso-MAC (within 8%) inside the same 3-block stride-8 stack, b1 ms/frame: **E7
(7 convs, 0.8757G) 0.855**, E11 (4 convs, 0.8461G) 0.871 (**1.018x**), E12 (3 convs, 0.8164G) 0.910
(**1.065x SLOWER**). The rule needed E12 <= 0.65 ms to confirm and called >= 0.79 ms a falsification.
Cutting kernel launches 2.3x bought nothing and cost 6.5%. **CONFIRMED: step015's 0.51 ms fixed term
is per-MODEL, not per-launch** — it lives in the Python/dispatch entry and MPS graph submission for
the whole forward, so no fusing or thinning of convs can reach it; the step015 fit stands, its
per-launch *interpretation* was an unlabelled HYPOTHESIS stated too confidently and is retracted in
`seg_latency_pareto.md`. **Larger CONFIRMED result: b1 latency is architecture-independent below
~1 GMAC on this slot** — pooling both runs, every arm from 0.26G to 0.88G lands in **0.81-0.96 ms**
(E9 0.958, E7 0.810/0.855, E11 0.871, E12 0.910), a 3.3x MAC range and 2.3x conv-count range
compressed into 1.18x of time; only E10 (1.87G, 1.209) and E2 (3.23G, 1.617) climb out. **There is a
~0.85 ms floor and E7 sits on it**, now confirmed from two directions: narrower is slower (E9),
fatter-and-shallower is slower (E11/E12). **Consequence: below ~1 GMAC, further MAC reduction buys
no wall-time at all** — both proxies this line has optimised (MACs, then dispatch count) are
exhausted for latency, and the remaining levers are accuracy-per-MAC at ~0.9G plus the still-unmeasured
memory/Joules. E12's 53 MB vs 45 MB read is NOT a memory result (MPS counter is a driver-wide pool).
No accuracy runs launched for E11/E12, per the rule. Method: keying the rule on the extreme arm (the
step015 lesson) worked — refuted a claim this project authored for the price of one 2-minute latency
run instead of five training seeds. Original pre-registration below.

**seg_step016 pre-registration (kept for audit) — QUEUED (mini_mps, latency-only first).** Tests the prediction
`seg_latency_pareto.md` went **on record** for: with 63% of E7's batch-1 latency being fixed
per-launch cost, **dispatch count and not width is the remaining lever**, so fewer/fatter kernels at
iso-MAC should beat E7 — the opposite of what the MAC objective recommends. Two new arms trade depth
for width inside the same 3-block, stride-8 stack (head and 16×16 grid untouched, only the encoder
differs): **E11** = w0.75 reps [1,1,2] → **4 convs, 0.8461 GMAC**; **E12** = w1.0 reps [1,1,1] →
**3 convs, 0.8164 GMAC**; both against **E7** = w0.5 reps [2,2,3] → **7 convs, 0.8757 GMAC**. All
three within 8% on MACs, so conv COUNT is the only variable that moves much. Latency is measured
*first*, with `seg_step015_latency.py --arms E7,E11,E12` — it is the cheap falsification, and there
is no reason to spend training time on an accuracy run for an arm that is not faster.
**Pre-registered decision rule, keyed on E12 (the fewest-conv arm)** per the step015 method lesson
that a fixed-cost effect shows up first on the extreme arm, not the middling pair. E7 = 0.810 ms at
b1 with 0.51 ms fixed; if that fixed cost is genuinely per-launch it is ~0.073 ms/conv, so 3 convs
should cost ~0.22 ms fixed → predicted E12 ≈ 0.52 ms, ~1.55×. Branches on measured E12 b1 ms/frame:
(a) **≤ 0.65 ms** (≥1.25× faster than E7) → **prediction CONFIRMED**, dispatch count is the lever,
and the seg line should optimise launches rather than MACs from here; (b) **0.65–0.79 ms** → partial,
the fixed cost is only partly per-conv; (c) **≥ 0.79 ms** (within 4% of E7, or slower) →
**prediction FALSIFIED** — the 0.51 ms is per-*model* overhead (Python/dispatch entry, MPS graph
submission), not per-conv, no reordering of convs can reach it, and `seg_latency_pareto.md`'s
on-record claim must be retracted in that file. Branch (c) is the one written to hurt us.
Prerequisite DONE: the `reps` kwarg forced `build_vgg_sliced` to pair source and destination convs
**by block** instead of positionally — verified that E7/E9/E10 rebuild **bit-exactly** against the
old positional path, so no prior seg result is disturbed. Correction on the way in: the arms were
hand-estimated at 0.7007G/0.632G encoder MACs; measured is 0.739G/0.709G — the estimate under-counted
block 3, and the measured numbers are what the rule above uses.

**seg_step015 latency Pareto — DONE (mini_mps, 8 cells, 200 reps each, failures=none).** Pre-registered
**branch (b) fires**: latency(E2)/latency(E7) = **1.99× at b1 / 2.72× at b32** vs a 3.6912× MAC ratio
(54% / 74%) — **partially compute-bound, the 1 GMAC ceiling is directionally right but overstated**.
b1 ms/frame: E9 0.958, **E7 0.810**, E10 1.209, E2 1.617 (p10/p90 within ±5%). Two CONFIRMED results:
(i) fitting `latency = fixed + slope·MACs` over E7/E10/E2 gives **fixed = 0.51 ms = 63% of E7's
batch-1 latency** (36% at b32) — the seg-line instance of step608's dispatch-bound finding, worst in
the drone's own batch-1 regime; (ii) **E9 is Pareto-dominated by E7** — 3.32× fewer MACs yet **1.18×
SLOWER** at b1, sitting 0.36 ms *above* the fitted line, and step013 already had it at −1.69pp. First
outright Pareto kill in the seg line, invisible to the MAC proxy that called E9 the cheapest arm.
Bounds step013 rather than overturning it: **E7 is the wall-time floor of this ladder at b1**. Next
lever is **dispatch count, not width** (fewer/fatter kernels) — the opposite of what MACs recommend.
NOT measured, flagged so it is not mistaken for a result: **memory** (MPS `driver_allocated_memory()`
is a driver-wide pool — every arm read an identical 53 MB / 1119 MB, so the column is unmeasured on
this slot) and **Joules** (needs nvidia-smi telemetry, 5060ti blocked by teammate job). Method lesson:
the rule keyed on E2/E7 and fired the middling branch, while the real finding came from E9, an arm the
rule never named — **key latency rules on the cheapest arm**, where a fixed-cost floor shows first.
Write-up: `learnings/concepts/seg_latency_pareto.md`. Original pre-registration below.

**seg_step015 pre-registration (kept for audit):** Every seg result so far is mAP + MACs. MACs are a **proxy**, and
bench_step608 already CONFIRMED this codebase can be dispatch-bound rather than FLOP-bound, so
"0.8757 GMAC fits the drone ceiling" does not establish that the model is fast or small in RAM.
Measures the arm ladder (E9 / E7 / E10 / E2) on wall-time per frame (**batch 1** — a drone runs one
frame at a time — and batch 32) plus peak memory and params, random weights (architecture alone sets
latency; no training needed). Joules deferred: it needs `nvidia-smi` power telemetry, so it is
5060ti-only and currently blocked. **Pre-registered decision rule**, keyed on measured
latency(E2)/latency(E7) against the MAC ratio **3.6917×**: (a) ratio ≥ 3.0× → MACs predict latency,
the 1 GMAC ceiling is a sound objective and seg_step013's law transfers to real time; (b) ratio
1.5–3.0× → partially compute-bound, the ceiling is directionally right but overstated;
(c) ratio ≤ 1.5× → **MACs do not predict latency on this stack**, the drone objective has been the
wrong one, and the whole seg line needs re-reading against wall-time. Branch (c) is the one written
to hurt us. Reported as the full Pareto table the project charter requires, not a single number.

**seg_step013 slice-ratio sweep WITH the hint — DONE (mini_mps, 10 cells, failures=none).**
Paired vs E7+hint (0.2644) on seeds 42–46: **E9** (w0.25, 0.2636G, 375K par) = 0.2480 ±0.0096,
**−1.69pp** (sd 0.69, t=−5.49, 0/5); **E10** (w0.75, 1.8653G, 1.55M par) = 0.2795 ±0.0053,
**+1.45pp** (sd 1.02, t=+3.19, 5/5). Verdicts: (i) neither E9 branch fires cleanly — −1.69pp is
between the "≤1pp" and ">2pp" thresholds, so the honest read is **width is NOT free under the hint**
(contrast seg_step002, where 0.5× width was free without it); (ii) branch (c) fires and it is the
one written to hurt us — **CONFIRMED the 1 GMAC drone ceiling is binding, worth ~1.45pp**;
(iii) three points give **≈1.0–1.4pp per octave of MACs** (0.95 E9→E7, 1.38 E7→E10) — a shallow
straight line with **no knee**, so E7 is not a sweet spot, just a budget choice; (iv) E10 **beats the
teacher** (0.2650) by +1.45pp at 1.87G vs the teacher's 3.23G. Original pre-registration below.

**seg_step013 pre-registration (kept for audit):** The hint is now confirmed knobless (step011) and architecture-general (step012), so the
remaining drone lever is width. Arms, β=1 hint, 5 seeds each: **E9** = sliced width 0.25, 3 blocks
(**0.2636 GMAC** — 3.3× under E7, 3.8× under the 1G ceiling) and **E10** = sliced width 0.75
(1.8653 GMAC, *over* the ceiling). E7 (0.8757G, 0.2644 mAP) is the incumbent middle point.
Pre-registered: (a) if E9 lands within ~1pp of E7, **the ceiling is not binding and the drone budget
should be cut to ~0.26G** — width is nearly free under the hint, mirroring seg_step002's finding that
0.5× width was free without it; (b) if E9 drops >2pp, width is the first lever the hint cannot
rescue and E7 is at the knee; (c) E10 exists only to bound the top — if it fails to beat E7 by >1pp,
**the 1G ceiling costs nothing** and no future work should trade MACs for accuracy in this line.
Note (c) is falsifiable in the direction that would hurt us: a big E10 win means the drone budget is
