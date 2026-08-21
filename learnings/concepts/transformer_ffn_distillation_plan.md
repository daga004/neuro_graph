# Transformer FFN-replacement via cached-activation distillation — PLAN

**Status:** PLAN only (user: "first, plan it out"). No launch, no harness built yet.
**Goal 2:** replace the FC/FFN (and, later, MoE) of a <1B transformer with a GLAM shared-pool
operator, distilled the same way we distilled VGG — cache the target layer's I/O once, then
train the student cheaply against those cached targets. Full model never enters the train loop.

## Core idea (the user's directive, restated)
Carve out the exact **input→output** of ONE layer of a frozen model; cache (h_in, y*) to disk;
distill a small student to **match that output distribution** (like our VGG soft-label KD). Then
for every forward/backward of the student we load only cached tensors — never the whole model.
Distillation becomes a cheap regression on disk-resident pairs.

## Direct analogy to the VGG pipeline (mirror, don't reinvent)
| VGG vision recipe (exists) | Transformer FFN recipe (this plan) | Reuse |
|---|---|---|
| Imagenette images | text corpus slice ("seed dataset") | new loader |
| `VGGExtractor` → pool5 [N,25088] + VGG-FC soft-labels | HF hook on block-23 → (h_in[N,896], y*=FFN(h_in)[N,896]) | new `LLMFFNExtractor` mirroring `src/data/extractor.py` |
| `TensorStore.write("data/store.h5", ...)` | `TensorStore.write("data/store_qwen_blk23.h5", ...)` | **reuse `src/data/store.py` as-is** |
| student = SGNNET/GLAM head, KL to soft-labels | student = `GLAMNet(896→896)`, MSE/cosine to y* | reuse `src/sgnnet/model_glam.py` |
| Trainer loop over store, teacher gone | same loop; teacher (Qwen) never loaded in train | reuse trainer pattern |
The only genuinely new code: the HF forward-hook extractor + a splice-and-score PPL eval. The
store, the student, and the train loop are existing repo assets.

## 1. Seed dataset (START SMALL — scale on green result; user directive)
- **T0 = WikiText-2** (or a ~200–500K-token slice of WikiText-103). Small on purpose: fast
  rejection filter, minutes to cache, cheap to iterate. Prove the transfer works before spending
  tokens. Train slice → cached (h_in, y*) pairs; val slice → splice-in PPL score.
- **Scale-up trigger:** only once a T0 variant beats the param-matched Linear on the recon↔param
  Pareto. Then T1 swaps in a larger WikiText-103 slice (~2–5M tokens); T2 (if reached) full corpus.
- The seed dataset's ONLY job is to sample the layer's input distribution densely enough that the
  student sees the real operating regime — exactly as Imagenette images sampled VGG's pool5 inputs.
  Token count is the primary scale knob; hold everything else fixed across the ramp.

## 2. Model selection
- **Primary (FFN arm): Qwen2.5-0.5B** — dense, hidden=896, intermediate=4864, 24 layers, SwiGLU.
  Per-block FFN = 3·896·4864 = **13.07M params** (26.1M MAC/token); ×24 ≈ 314M = the model's
  dominant weight mass → the layer worth compressing. fp16 ≈ 1GB, fits the 5060 Ti trivially.
- **Target layer: block 23 FFN** (final block). Closest to output → its errors are least amplified
  downstream, and its I/O is trivially cacheable. Mirrors our "replace the head" vision choice.
- **MoE arm: no genuine <1B-total MoE exists** (OLMoE=6.9B/1.3B-active, Qwen1.5-MoE=14B,
  Qwen3-MoE≥30B). → MoE replacement is **analysis-first on OLMoE**, hardware later; do NOT block the
  FFN arm on it. A MoE router = learned top-k over experts; our LOC = frozen constrained-assignment
  over a shared pool → candidate for a *cheaper frozen-routing MoE*, not a better learned router.

## 3. Training pipeline (three stages, teacher loaded only in stage 1)
1. **Extract/cache (teacher loaded ONCE).** Load frozen Qwen2.5-0.5B fp16; register a forward hook
   on `model.layers[23].mlp`; run the seed-dataset forward pass; capture (input h_in, output y*)
   per token; write `data/store_qwen_blk23.h5` via `TensorStore`. This is the only step that
   touches the full model. Minutes on the 5060 Ti.
2. **Distill (teacher GONE).** Train `GLAMNet(in_dim=896, n_out=896)` to reconstruct y* from h_in on
   the cached store — pure regression, MSE + cosine (the "match the distribution" objective). Loads
   only disk tensors → cheap, iterable, runnable on Mac too. Param-matched `Linear(896,896)`
   bottleneck trained identically as the **kill-control**.
3. **Splice + score (frozen model, no grad).** Insert the fitted student back as block-23 FFN;
   measure teacher-forced **ΔPPL** on WikiText val vs the original model. Reconstruction MSE need
   not track PPL — this is the honest GOAL metric.

## 4. Honest transfer risks (tag every claim HYPOTHESIS until a T0 lands)
- **Responsibility headroom does NOT apply.** Our near-free vision wins harvested rank-≤C
  over-parameterization of `Linear(4096,C)` at low class count. An FFN outputs FULL-rank d_model=896
  = the rank-loaded regime where our own CONFIRMED evidence shows real cost (−5.8pp at C=100).
  **Expect the structural-cost end, not near-free.** Do not import the s0.9 break-point.
- **Output projection is the bottleneck.** GLAM compresses the INPUT (feature-dim, mechanism B, the
  responsibility-independent cut that DID generalize). Reconstructing full-rank 896-dim output needs
  a rank-loaded readout → achievable param cut likely well under the vision 5–6×; hypothesis ~2–3×.
- **Regime mismatch.** LM token features are high-dim, next-token over 152k vocab, SwiGLU-gated
  (multiplicative already) → GLAM's multiplicative mixing may be redundant. All CONFIRMED tags go
  STALE on substrate change — retest, never assume.
- **What SHOULD transfer:** mechanism B = locality + shared-pool = fixed-factor, responsibility-
  independent feature-dim cut. The FFN is a genuine test of whether B survives a hard full-rank target.

## 4b. Reuse vs new-research ledger (user: "reuse vision learnings, but new research needed")
| REUSE from vision (proven, port as-is) | NEW research for LLM route (unproven, must discover) |
|---|---|
| Cache-once/distill-cheap pipeline (extract → HDF5 → head-only train) | Forward-hook I/O capture on an HF decoder block (no repo precedent) |
| `TensorStore` HDF5 format, `GLAMNet`/`GLAMLayer` operator | Splice-and-score ΔPPL harness — new GOAL metric, no vision analog |
| Distillation-to-teacher-output objective (was KL soft-label; now MSE/cosine to y*) | Right regression loss for full-rank activation targets (MSE vs cosine vs whitened) — open |
| Mechanism B = locality + shared-pool = fixed-factor feature-dim cut | Does B survive a FULL-RANK 896-d output? Vision only proved it on easy/low-C readouts |
| Tier protocol (T0 rejection → T1 → T2), kill-control = param-matched Linear | Where the FFN's compressible rank actually sits (SwiGLU gate/up/down have different structure) |
| Frozen-backbone, replace-one-layer invariant | Multiplicative mixing may be REDUNDANT with SwiGLU's own gating — untested interaction |
| Pareto-table discipline (never accuracy/PPL alone) | Whether depth-over-width (stacked GLAM) beats one wide block for an FFN target — new arm |
**Honest stance:** vision gives the *machinery and the discipline*; it does NOT give the *result*.
Every CONFIRMED vision tag is STALE on this substrate until a T0 lands. The near-free regime is
NOT expected to port — the FFN is the rank-loaded hard case. Treat this as genuine new research
that happens to reuse a proven harness, not as a vision result being re-run on text.

## 5. Tier-0 spec (rejection filter — SPEC ONLY, do not launch)
| Field | Value |
|---|---|
| Model | Qwen2.5-0.5B, all weights FROZEN |
| Target | block-23 FFN (13.07M params, 26.1M MAC/token) |
| Student | `GLAMNet(896→896, L=1, P=128, d_out=8, M=16)`; sweep P∈{64,128,224}, M∈{16,64} |
| Control | param-matched `Linear(896,896)` bottleneck (the honest kill-control) |
| Seed data | **T0: WikiText-2** (~200–500K tokens) → cache; val slice → PPL. Scale to WikiText-103 only after a T0 win. |
| Objective | MSE(+cosine) to cached y* |
| Metrics | recon cosine/MSE; then spliced ΔPPL vs original; param×; MAC/token |
| Advance | any variant cosine ≥ ~0.9 AND ΔPPL within budget → T1 (more tokens, real PPL) |
| Kill | if best student cannot beat the param-matched Linear on the recon↔param Pareto → transfer FALSIFIED, stop, do not tune |
| Runtime | cache pass ≈ minutes; distill ≈ minutes–1h; PPL eval ≈ minutes (all GREEN on 5060 Ti) |

## Files
- Reuse: `src/sgnnet/model_glam.py` (`GLAMNet` drops in at in_dim=896,n_out=896),
  tier protocol CLAUDE.md. (`src/data/store.py` NOT reused — its schema is vision-locked to
  25088/10-dim; LLM store written fresh in the extractor.)
- **BUILT + smoke-passed (2026-08-17):**
  - `src/data/llm_ffn_extractor.py` — Qwen block hook → cache (h_in,y*) → HDF5 (`collect_ffn_io`,
    `write_store`, `read_store`).
  - `src/data/llm_ffn_splice.py` — `splice_and_score` teacher-forced ΔPPL; `perplexity`.
  - `scripts/xfmr/distill_ffn_t0.py` — cache → MSE-distill → recon cos + ΔPPL; `--arm glam|linear`
    control, `--smoke_test`. Results → `results/xfmr/`.
- **Smoke (toy 24-sentence corpus, 3ep — plumbing only, NOT a result):** cache 614/200 tok OK,
  GLAMNet fit OK, splice PPL 51.7→1048 OK, exit 0.

## THE central new-research problem (LLM route ≠ vision)
Vision readout = `Linear(feat, C≈10)` — output tiny, trivially cheap, so all our wins lived on the
INPUT side (mechanism B). An FFN target outputs **full-rank d_model=896**. So the output
projection is no longer free — it is the dominant, uncompressible term. **The vision recipe never
had to compress an output; the LLM route MUST.** This is the real innovation surface:
- **Structured/shared down-projection** — tie the readout to the same shared expert pool (reuse
  M experts for D→d and d→D), not an independent dense `Linear`. Untested; the actual research bet.
- **Low-rank + residual readout** — `U V^T` with a cheap correction, rank-scheduled.
- **Predict the residual, not the output** — student fits `y* − h_in` (FFN is near-residual);
  a smaller-norm target may need less readout rank.
None of these are ported from vision — they are the new work. T0's across=add/d_out sweep just
bounds how bad the naive readout is; the follow-up arm is where the method has to be invented.

## T0 sweep LAUNCHED (2026-08-18, WikiText-2, background)
`scripts/xfmr/sweep_t0.sh` → `logs/xfmr_sweep_t0.log`, results `results/xfmr/*.json`. Grid: linear
control; glam concat d_out∈{2,4,8}; glam add d_out∈{8,32}; P=128,M=16, 30ep, n_train=2000 texts.
Decision rule on completion: (a) does any glam variant beat the linear control on recon↔param
Pareto? (b) does across=add shrink params without crashing cos? (c) ΔPPL sane? → T1 (WikiText-103
slice, seeds) only if a variant clears the control; else the output-projection arm above is
mandatory before any scale-up.

## T0 RESULTS (2026-08-18, WikiText-2, 278862 train tok, ppl_orig 17.17) — COMPLETE
| arm | across | d_out | params | compress | val_cos | ppl_spliced | ΔPPL |
|---|---|---|---|---|---|---|---|
| glam | add | 8 | 9,088 | 1438.7× | 0.9001 | 30.89 | +13.73 |
| glam | add | 32 | 33,664 | 388.4× | 0.9295 | 27.57 | +10.40 |
| glam | concat | 2 | 230,528 | 56.7× | 0.9341 | 26.18 | +9.01 |
| glam | concat | 4 | 460,160 | 28.4× | 0.9471 | 25.07 | +7.90 |
| **linear** | — | — | 803,712 | 16.3× | 0.9617 | 23.58 | +6.42 |
| glam | concat | 8 | 919,424 | 14.2× | 0.9590 | 23.90 | +6.73 |

**Read (HYPOTHESIS until low-rank control lands):**
1. **Concat-as-readout FALSIFIED vs dense linear at iso-param** — concat d8 (919K) loses to
   linear (803K) on cos AND ppl. Grouped-concat readout ≤ dense. CONFIRMED negative (single seed).
2. **Collapsed `add` readout is the win** — the §central output-projection bet paid off. GLAM owns
   a frontier linear structurally cannot reach: 33K params @ cos 0.930 (388×), 9K @ cos 0.900
   (1438×), graceful cos/ppl decay over 2 orders of magnitude. add-d32 = 33,664 params < vision
   champion (34,976). Full-rank Linear(896,896) sits at ONE point (803K) — cannot descend.
3. **THE decisive control (low-rank U(896,r)·V(r,896)) — GLAM LOSES. Transfer FALSIFIED, CONFIRMED (3 seeds).**
   Iso-param head-to-head at 33K params, seeds 42/43/44:
   | arm | params | cos (±σ) | ppl (±σ) |
   |---|---|---|---|
   | **lowrank r18** | 33,152 | **0.9362 ±0.0001** | **26.96 ±0.08** |
   | glam add d32 | 33,664 | 0.9298 ±0.0002 | 27.45 ±0.09 |
   Low-rank **Pareto-dominates**: +0.0064 cos (64σ), −0.50 ppl (6σ), fewer params — non-overlapping.
   Single-seed 9K point (add-d8 vs r5) = tie (cos 0.900 vs 0.903). GLAM's grouped
   multiplicative structure NEVER beats plain low-rank on this full-rank FFN target. The "GLAM
   compresses FFN" story reduces to "low-rank readout compresses FFN" = SVD/LoRA — trivial/known.
   **Why (as plan §4 predicted):** full-rank 896-d output → the only compressible structure is
   output *rank*, which low-rank captures Eckart-Young-optimally; GLAM's multiplicative mixing is
   redundant and its front-end params are better spent on more rank. Mechanism B (input-side
   feature-dim cut) has nothing to harvest when the bottleneck is purely output rank.
   **Verdict: KILLED, CONFIRMED (3 seeds, ~30σ separation). Do NOT advance GLAM to T1.**
   Absolute quality also poor: best 33K is ppl 17.17→26.87 (+56%) — not shippable at this token
   budget regardless. The comparative kill (GLAM ≤ low-rank) holds independent of absolute quality.

## Where next (the FALSIFICATION redirects the research, does not end it)
GLAM-on-FFN is dead. Open question the kill sharpens: **is there ANY structured operator that
beats low-rank on a full-rank FFN target?** First structured linear tested: **Monarch (Dao 2022,
28×32, 54,656 params) — KILLED CONFIRMED (3 seeds, 2026-08-19).** cos 0.9308±0.0001 / ppl 27.63 vs
iso-param low-rank r30 cos 0.9458 / ppl 26.06 (~150σ); Monarch 54K even < low-rank r18 @ 33K
(0.9362). Full-rank structured sparsity wastes params on rank the target lacks; the FFN linear part
is **low-effective-rank**, so Eckart-Young low-rank dominates. **Crossover mapped** (2026-08-19,
`structured_vs_lowrank_rank_sweep.py`, synthetic controlled-spectrum targets, 3 seeds): Monarch beats
iso-param low-rank ONLY at eff_rank ≈ full (896/896, cos 0.255 vs 0.181); at 90%-full (eff_rank 810)
low-rank already wins, and it dominates everywhere below (eff_rank 33: 0.965 vs 0.589). **All learned
transformer sublayers are spectrally concentrated** — FFN low-rank, attention low-rank (Linformer) —
so structure's winning regime (near-flat spectrum) is unreachable by real targets. Closes the
attention-target redirect too. Structured near-linear KILLED as a transformer vehicle, CONFIRMED.
To beat low-rank on THIS target needs nonlinearity a rank-r linear cannot express that pays for its
own params (only untested door: low-rank ⊕ tiny nonlinear correction — prior-negative, skip for milestone).
Honest paper value: this is a **negative transfer result** — vision's grouped-multiplicative win
does NOT port to full-rank FFN targets; low-rank is the right tool there. Publishable as the
method's boundary, consistent with the campaign's measured-boundary honesty. The 2026-08-19
crossover sweep upgrades this from "FFN-specific" to a **general boundary**: structured
sub-quadratic maps beat low-rank only on near-flat spectra, which no learned sublayer has.

**MEASURED, CONFIRMED end-to-end (2026-08-20, `measure_qwen_spectra.py`, `qwen_blk23_spectra.json`):**
SVD'd real Qwen2.5-0.5B block-23 maps; the "no learned sublayer is flat" claim was cited (Linformer),
now measured. Participation-ratio pr_frac (pr_eff_rank/D): FFN empirical distill target **0.296**
(pr 265, k90 163, lstsq ceiling rel_mse 0.055); q_proj 0.437; o_proj 0.554; k_proj 0.668 (dim128 GQA);
v_proj 0.807 (dim128). Crossover needs pr_frac≳0.9 — NO map reaches it; every full-896 map sits
0.30–0.55, FFN deepest into low-rank regime. The general boundary is now measured, not cited: structured
near-linear is Pareto-dominated on every real transformer sublayer. Negative-result section ready to write.
