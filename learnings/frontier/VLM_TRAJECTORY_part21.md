# VLM trajectory — part 21

§§1–48 in parts 1–14, §§49–50 part15, §§51–52 part16, §§53–54 part17, §55 part18, §§56/58/59 part19,
§§57/60/61 part20.

---

## 62. vlm_step043 — the FRAME, not the model. **87% of a deployed frame is the HF image processor on the CPU. The network is 10%.**

§58 found ~93% of a 500-image pass unaccounted host work and flagged that `e2e 6.76 ms` was MODEL-ONLY
yet quoted as a drone number throughout §§44–56. step043 itemizes the frame. Same student
(21.28M params, step023 ckpt), same 500 images, card verified ALONE (waiter required 3 empty checks;
co-tenant chain ended 19:33, no other writes 19:36–19:48). Two independent processes: `--mode compile`
(§57/§61's deployed build-once protocol) and `--mode eager` (pre-registered default).

**Script change before the run (back-compatible):** the script ran EAGER while the deployed protocol
is COMPILED, so its frame budget would have added a model time no drone runs to real preprocessing.
`--mode compile` mirrors `vlm_step040.build` exactly; default stays eager so the 09-25 smoke reproduces.

**Compile, n=500, per-frame median (MIN–MAX), ms:**

| arm | decode | proc | h2d | tower | prefill | FRAME | top1 |
|---|---|---|---|---|---|---|---|
| disk | 1.26 | **67.83** (28.4–97.3) | 0.59 | 3.98 | 4.05 | **77.74** (38.4–106.8) | 0.684 |
| ram | 0.00 | **65.39** (27.7–89.7) | 1.89 | 3.98 | 4.04 | 75.37 (35.8–98.3) | 0.684 |
| gpu | 0.00 | 0.00 | 0.15 | 3.42 | 3.59 | **7.16** (7.11–8.30) | 0.666 |

Eager (same table, other process): disk FRAME 83.47 (44.2–190.0), proc 67.64, prefill **11.12**;
gpu FRAME 13.80 (13.7–14.7); top1 disk 0.688 / gpu 0.674.

**What the frame actually costs (compile, disk = what a JPEG harness pays):** 77.7 ms ≈ **13 fps**.
`proc` — `AutoProcessor` resize + rescale + normalize + tokenize on the CPU — is 67.8 ms = **87%**. The
network (tower + prefill) is 8.0 ms = 10%. JPEG decode is 1.3 ms; pre-decoding (ram arm) saves 2.4 ms,
so **decode is not the cost — the processor is.** `6.76 ms` was a model number; the frame is ~11× it.

**The proc number is robust where single draws usually are not (§49):** four independent measurements
(2 arms × 2 processes) read 67.83 / 65.39 / 67.64 / 65.51 ms, spread 3.4%. The order-of-magnitude
claim — preprocessing ≈ 8× the network — stands on that. Exact ms for the paper still want R≥5.

**gpu arm — uint8 upload + on-device resize/normalize:** frame **7.16 ms ≈ 140 fps, 10.9× the disk
arm**, max 8.30 ms (tightest tail of any arm). Preprocessing falls 69.7 → 0.15 ms. **NOT EQUIVALENT,
as pre-registered:** max|diff| 0.537 vs processor pixels (tol 0.01). The probe (queue row) showed the
processor's multi-stage LANCZOS cannot be cloned by any torch kernel — even PIL two-stage misses by
0.03–0.16. So **the 7.16 ms is a latency FLOOR and the accuracy claim is WITHHELD.** Its own top1:
0.666 vs 0.684 compile (−1.8 pp), 0.674 vs 0.688 eager (−1.4 pp). Unpaired SE at n=500 is ~2.9 pp,
so the deficit is not distinguishable from zero — and not distinguishable from 3 pp either. HYPOTHESIS.

**Compile vs eager, read off two processes (HYPOTHESIS, n=1 each):** compile cuts prefill 11.1 → 4.05 ms
(2.7×) but tower is *slower* compiled, 3.98 vs 3.31 ms. Eager prefill shows ≥100 ms excursions
(max 117.5 / 156.0 ms, disk/ram); compiled prefill max 4.94 ms. Frame-level compile saves ~6 ms of ~80.

**Open discrepancy:** compiled top1 here is 0.684; step042 (same build, same 500 images) read 0.688 on
all 216 passes. 2 of 500 images flip between the two harnesses. Not explained. HYPOTHESIS.

**AMENDED by §63:** every FRAME in this section stops at prefill and omits the 10-way label scoring
that produces the answer (~38–39 ms). Read them as *to-prefill* frames.

**Smoke lesson (§51 again):** the n=20 compile smoke read disk model-only 19.2 ms; n=500 reads 8.0 ms.

### What this changes for the drone

The efficiency claim (21.28M params, 42.6 MB bf16, 8.00× fewer bytes) is untouched — counted, not timed.
The **latency sentence** changes: a drone fed by this harness runs at ~13 fps, and pruning the network
further cannot move that past ~15 fps, because the network is 10% of the frame. **The next 10× is in
the pipeline, not the model.** The gpu path already shows it (7.16 ms), pending one thing: proof that
its accuracy cost is zero. That is a paired comparison, not a resampler clone.

Paper may write, arm named: *"7.16 ms per frame with on-device preprocessing (latency floor; accuracy
under that preprocessing not yet established)"* or *"77.7 ms per frame through the reference HF
processor, of which the network is 8.0 ms."* **Never `6.76 ms` unqualified.**

---

## 63. vlm_step044 — paired, full val. **Bicubic on-device preprocessing is ACCURACY-EQUIVALENT. The label scoring §62 left out is now 84% of the frame.**

§62 left the gpu path's accuracy unresolvable (0.666 vs 0.684, n=500 unpaired, SE ~2.9 pp). step044 runs
every val image (n=3869 after class balancing) through three pixel paths in ONE process, same compiled
student, then R=5 latency passes per arm at n=500 (§49). Card ALONE (empty×3 guard; no other writes
19:56–20:21). Pre-registered margin ±1.0 pp on the 95% CI of the paired delta.

| path vs proc | b (proc only) | c (gpu only) | Δ top1 | 95% CI | McNemar p | verdict |
|---|---|---|---|---|---|---|
| gpu_bilin (step043's arm) | 166 | 115 | −1.32 pp | [−2.17, −0.47] | 0.0028 | **COSTS ACCURACY** |
| gpu_bicub | 67 | 62 | −0.13 pp | [−0.70, +0.45] | 0.725 | **ACCURACY-EQUIVALENT** |

top1: proc 0.6839, gpu_bilin 0.6707, gpu_bicub 0.6826. **The resampling kernel is the whole effect:**
bilinear costs 1.3 pp, bicubic+antialias costs nothing measurable, at identical latency. step043's gpu arm
did cost accuracy — its unpaired 1.8 pp read was the right sign, and only pairing could show it.
Pixel equivalence was the wrong gate: bicubic still misses the processor by 0.17–0.25 max|diff|.

**Latency, R=5, pass-median (MIN–MAX across passes), ms; maxima over all 2,500 frames per arm:**

| arm | to-prefill | max | full decision | max | label scoring (median) |
|---|---|---|---|---|---|
| proc (disk) | 74.86 (67.72–76.10) | 101.35 | 114.10 (106.95–115.15) | **443.50** | 39.15 |
| gpu_bilin | 7.28 (7.27–7.29) | 8.57 | 45.20 (45.16–45.30) | 48.37 | 37.92 |
| gpu_bicub | 7.32 (7.31–7.34) | 8.56 | **45.29** (45.22–45.50) | 54.53 | 38.01 |

No pred flips across repeats in any arm (0/500 × 3). to-prefill gpu 7.32 replicates §62's 7.16.

**Deployment number, now quotable, arm named:** *on-device bicubic preprocessing, compiled student:
45.3 ms per decision (~22 fps), accuracy-equivalent to the reference processor (Δ −0.13 pp, 95% CI
[−0.70, +0.45], n=3869 paired).* Versus the reference path at 114.1 ms that is **2.5×**, not §62's 10.9×.
10.9× is real on the to-prefill clock (74.86 → 7.32 ms, 10.2× here) — but a drone needs the answer.

**Where the frame went:** label scoring is ~38 ms on every arm — 10 sequential teacher-forced passes,
one per label, after prefill. On the gpu path it is **84% of the decision** (38.0 of 45.3 ms); the
network forward is 16%. The bottleneck moved twice in two experiments: processor (§62) → label scoring.

**Excursions on the full-decision clock (HYPOTHESIS, §53):** proc arm drew 2 label-scoring stalls in
2,500 frames (360 / 355 ms extra; pass 2 img 47, pass 4 img 105); gpu arms 0 in 5,000. §61's bound —
0 ≥50 ms excursions in 100,000 frames — was measured on the **to-prefill** clock and does not cover the
decision step. Two events in one arm is a pattern for the next cell, not a finding.

### Next

Label scoring is the next 7×: a decision that costs one forward instead of eleven. Candidates, cheapest
first — (a) **first-token classification**: `lp0` is already computed in `choose()`; if the 10 labels'
first tokens are distinct, argmax over 10 logits costs ~0 ms. Needs a paired accuracy test against full
scoring, same margin. (b) one batched pass over all 10 continuations. (c) a linear head on the prefill
state (trained; violates "no training" scope of this line, so last). Queued as vlm_step045.

---

## 64. vlm_step045 — the decision step. **Six of ten label passes were dead compute, and the zero-pass decision is MORE accurate: +3.49 pp.**

§63 left label scoring at ~38 ms, 84% of the decision. `VLMEval.choose` runs one teacher-forced forward
per label; six labels are a single token, so six passes compute logits that `range(len(ids) - 1)` never
reads. All ten first tokens are distinct. Three decisions, one prefill per image, gpu_bicub pixels,
compiled student, n=3869 paired, card ALONE (empty×3 guard, no other writes from 20:24 IST):

| decision | top1 | vs full | decision ms, R=5 | FRAME ms, R=5 | frame max (2,500) |
|---|---|---|---|---|---|
| full (`choose`) | 0.6826 | — | 38.05 (38.04–38.07) | 45.35 (45.34–45.37) | 48.88 |
| skip1 (dead passes cut) | 0.6826 | **0/3869 disagree — EXACT** | 15.71 (15.71–15.72) | 23.00 (23.00–23.01) | 24.22 |
| first (first-token argmax) | **0.7175** | **+3.49 pp** [+2.53, +4.45], p 1.3e-12 | 0.13 | **7.43** (7.42–7.44) | 8.03 |

`full` top1 0.6826 equals §63's gpu_bicub 0.6826 to four digits — same images, same path, independent process.

**skip1** is the pre-registered free win: same predictions on every image, decision 2.4× cheaper.

**first** fell OUTSIDE the pre-registered branches. The margin was written for equivalence (CI inside
±1 pp) or a cost (CI upper < 0); a CI wholly above +1 pp was not a branch, and the script printed
INCONCLUSIVE. Reported here as what it is: a paired superiority result, b=115 / c=250, from a test
whose direction was not predicted. The test is clean; the direction is a surprise.

**Why (HYPOTHESIS — per-class counts, no ablation yet):**

| class | full | first | Δ pp | preds full / first (true ≈390) |
|---|---|---|---|---|
| tench (2 tok) | 0.217 | 0.036 | −18.1 | 159 / 18 |
| springer (2 tok) | 0.480 | 0.832 | +35.2 | 326 / 676 |
| cassette (2 tok) | 0.619 | 0.560 | −5.9 | 329 / 256 |
| chainsaw (2 tok) | 0.922 | 0.863 | −6.0 | **1054** / 643 |
| golf / pump | .625 / .651 | .740 / .724 | +11.5 / +7.4 | 261 / 316, 309 / 447 |

`choose` divides by label length, so a 2-token label whose second token is near-certain (' chains'→'aw')
pays about half the first-token penalty: **chainsaw is predicted 1054 times for 386 true images.**
First-token scoring has the opposite bias — ' spring' is a common word piece (676 preds), ' ten' is
not (tench collapses to 3.6%). Neither rule is calibrated; first-token's miscalibration costs less.
Single-token classes all gain (+0.8 to +11.5 pp), since they stop losing to the inflated chainsaw.

### Deployment chain, every link paired on the same 3869 images

reference processor + `choose`: **114.1 ms, 0.684** (§63) → bicubic on-device, Δ −0.13 pp n.s. (§63)
→ first-token decision, Δ +3.49 pp (§64): **7.43 ms per decision (~135 fps), top1 0.7175.**
**15.4× faster and +3.4 pp more accurate, same 21.28M-param student, no retraining.** Quote the
chain with both links; the two deltas come from separate paired tests and are not one test.

Frame max 8.03 ms over 2,500 decisions. The 360 ms label-scoring stalls of §63 cannot occur: there is
no label scoring left.

### Next

Both decision rules are miscalibrated, so a calibrated one should beat both. Contextual calibration
(Zhao et al. 2021): estimate the label prior from a content-free input (blank image) once at build
time, divide it out of the first-token probabilities. Uses no labels, costs one forward per build and
~0 ms per frame. Queued as vlm_step046 with the same paired protocol and the same margin, with a
superiority branch written in this time.

---

## 65. vlm_step046 — contextual calibration. **Buys nothing; first-token argmax stays the deployed decision.**

Prior from black/white/gray images (no labels): pump .430, chainsaw .349, golf .114, tench .000. n=3869
paired, card ALONE. Saved logprobs reproduce §64 exactly offline (full 0.6826, first 0.7175).

| vs | b | c | Δ | 95% CI | p | pre-registered branch |
|---|---|---|---|---|---|---|
| first_cc vs first | 386 | 371 | −0.39 pp | [−1.78, +1.01] | 0.61 | INCONCLUSIVE → **keep first** |
| first_cc vs full | 264 | 384 | +3.10 pp | [+1.82, +4.39] | 2.8e-6 | SUPERIOR beyond margin |

Calibration flips 757 of 3869 predictions and nets zero. A ~0 content-free prior on tench turns into a
large boost (HYPOTHESIS: blank images are not neutral for this student). first_cc frame 7.48 ms, max 11.84.
**Decision-rule tuning stops here (stopping rule):** the decision already costs 0.13 ms, and any further
rule picked on these saved logprobs would be selected on the evaluation set. Logprobs stay on disk.

§66 onward → part22.
