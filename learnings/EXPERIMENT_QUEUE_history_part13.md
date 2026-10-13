# SGNNET Experiment Queue — Historical Archive Part 13

*Archived from EXPERIMENT_QUEUE.md on 2026-09-13 (200-line rule split). Sections: ROUTE line.*

---
*(continued from part 12)*

- **step938** (mini_cpu T0): Refractory neurons. Ref=93.89%. A_β07_αr2=−1.94pp KILL. B_β05_αr1=−0.03pp NEUTRAL. C_β09_αr1=−0.28pp NEUTRAL. T1 queued for B+C.
- **step952 smoke test** (local 2ep): Init correct — Ref/A_shared/D_node all start ~0.86, PR=2.29 stable. Script ready.

**Recently completed (session 24→25):**
- **step928** (studio_mps T0): ESC-50 architecture tuning. **A_D8 (D=8,K_in=25)=36.25% best** (−11.5pp vs Linear 47.75%). D=4 KILL (−16pp), K_in=50 KILL (−18pp). D=8 narrows gap 3pp vs D=16 but gap remains huge. Audio negative confirmed; vision scope stands.
- **step925** (studio_mps T0, re-run for A_k15): **K_in=15 WINS at N=8192: A_k15=78.84% vs Ref_k25=77.97% (+0.87pp).** step914 N=8192 table CONFIRMED VALID (used K_in=15). CIFAR-10 K_in crossover: K_in=25 best at N=2048, NEUTRAL at N=4096, K_in=15 best at N=8192. Same pattern as Imagenette but shifted higher.

---

**Historical archive (continued):** [EXPERIMENT_QUEUE_history_part3.md](EXPERIMENT_QUEUE_history_part3.md) and [EXPERIMENT_QUEUE_history_part4.md](EXPERIMENT_QUEUE_history_part4.md) — Priority Queue, CNN, Dynamic Routing, AH Era archived 2026-05-13.

## ROUTE line — input-dependent layer program (locality goal, 2026-08-29)
Goal: reasoning mechanism exploiting locality → small clients sync only task-relevant weights (school-server thesis). Metric = accuracy + MI(class;program) + resident bytes + LRU hit-rate isolated vs random.

- [x] **route_step001** T0 DONE 2026-08-29 (mini_mps, 20ep/50%/seed42, 3.74M params, block 132K, VGG16 feats). `scripts/route_step001_layer_program_t0.py` + `scripts/route_locality.py`
  | arm | best | Δ | meanT | minH(nats) | MI(cls;prog) / shuf | distinct mods/sample | LRU2 hit iso/rnd |
  |---|---|---|---|---|---|---|---|
  | fixed4 | 97.27 | — | 4 | 0 | 0 | 4.0 | 0.00/0.00 |
  | shuffle4 | 97.22 | −0.05 | 4 | 0 | 0 | 4.0 | 0.00/0.00 |
  | soft4 | 97.22 | −0.05 | 4 | 1.18 | 1.08/0.04 | 1.12 | 0.97/0.90 |
  | route4 | 97.02 | −0.25 | 4 | 1.29 | 1.39/0.06 | 1.30 | 0.97/0.84 |
  | route8 | 97.07 | −0.20 | 8 | 1.27 | 1.78/0.29 | 1.64 | 0.95/0.87 |
  | act8 | 97.22 | −0.05 | **1.02** | 1.15 | 1.17/0.10 | 1.64 | 0.95/0.87 |
  Verdict: **WIN (pre-registered)** — route4 −0.25pp ≥ −0.3, no collapse (minH 1.29 of ln4=1.39). Task-locality CONFIRMED: MI 1.39 nats (H(cls)=2.30) vs 0.06 shuffled; resident set 1.3/4 blocks; isolated-stream hit-rate 0.97 vs 0.84 random. Caveats (HYPOTHESIS): (a) task trivially shallow — act8 halts at T≈1 with no loss, shuffle4 lossless → Imagenette-on-VGG needs no depth; routing = per-class specialist pick, not sequencing; (b) programs mostly (m,m,m,m) repeats → order/composition untested; (c) 1 seed.
  Next: route_step002 — task needing depth (CIFAR-10 raw / TinyImageNet feats or synthetic compositional task) so order+count matter; 3 seeds; measure sync bytes under class-switch schedule.

- [x] **route_step002** T0 DONE 2026-08-29 (Tiny-ImageNet-200 VGG16 pool5, 20ep/50%, seeds 42/43/44, mini_mps). `scripts/route_step002_layer_program_t0.py`
  | arm | best (3 seeds) | Δ | meanT | minH | MI / shuf (bias-corr) | mods/sample | LRU2 hit iso/rnd |
  |---|---|---|---|---|---|---|---|
  | fixed4 | 47.50±0.37 | — | 4 | 0 | 0 | 4.00 | 0.00/0.00 |
  | route4 | 47.32±0.46 | −0.18 | 4 | 1.32 | 1.42/0.88 (0.54) | 1.74 | 0.81/0.73 |
  | route8 | 46.78±0.38 | −0.72 | 8 | 1.16 | 3.15/2.81 (0.34) | 2.37 | 0.78/0.74 |
  | act8 | **47.87±0.37** | **+0.37** | **1.29** | 0.78 | 1.09/0.92 (0.17) | 2.63 | 0.73/0.72 |
  CONFIRMED (3 seeds): router trainable, no collapse; act8 ≥ fixed4 with T≈1.3 → ~3× fewer resident block-bytes per sample at +0.37pp (Pareto win on memory). Depth-needed hypothesis FAILED again: VGG pool5 feats shallow even at 200 classes (act halts T≈1.3, LIN 47.9 ≈ fixed4 47.5). Locality weaker than Imagenette: bias-corrected MI 0.54 nats of H=5.3; isolated-vs-random hit gain +8pp (vs +13pp step001). HYPOTHESIS: 200 classes / 4 modules → many classes share modules; need library M≫4 or hierarchical class structure for strong locality. Note: sync_mb metric counts total reloads over val stream (fixed = all misses under cap 2); per-sample normalisation TODO.
  Next: route_step003 — raw-pixel / token task where depth matters (CIFAR-10 raw pixels, or LM on small corpus) + M=16 library, cap=4; then client-server sim (per-student class-stream schedule, server holds M blocks, measure sync bytes/session).

- [x] **route_step003** T0 DONE 2026-08-29 (CIFAR-100 RAW pixels, M=8 blocks 526K, D=256, cap 4, 20ep/50%, seeds 42/43/44, mini_mps). `scripts/route_step003_cifar100_raw_t0.py` + `scripts/route_model.py`
  | arm | best (3 seeds) | Δ vs fixed8 | meanT | mods/sample | minH | MI fine bias-corr (H=4.6) | MI coarse bias-corr (H=3.0) | hit iso/rnd |
  |---|---|---|---|---|---|---|---|---|
  | fixed4 | 25.10±0.38 | −0.50 | 4 | 4 | 0 | 0 | 0 | 1.00/1.00 |
  | fixed8 | 25.60±0.40 | — | 8 | 8 | 0 | 0 | 0 | 0.00/0.00 |
  | route4 | 24.22±0.24 | −1.38 | 4 | 2.06 | 1.70 | 0.28 | 0.24 | 0.81/0.76 |
  | route8 | 24.63±0.17 | −0.97 | 8 | 3.16 | 1.69 | 0.10 | 0.10 | 0.79/0.76 |
  | act8 | 23.02±0.17 | −2.58 | 4.11 | 2.84 | 1.56 | 0.14 | 0.12 | 0.84/0.81 |
  Verdict: **pre-registered WIN FAILED** (needed ≥ fixed8 −0.5pp AND coarse MI > 0.3). Depth now used (fixed8 > fixed4 +0.5pp; ACT runs T≈4) but routing costs 1–2.6pp and locality ≈ 0 (coarse MI 0.24 nats of 3.0; iso-vs-random hit +5pp). No collapse (minH 1.7 of ln8=2.08). CONFIRMED 3 seeds: on depth-requiring substrate, free order/count/repeat routing v0 loses to fixed stack and does not learn class-locality. HYPOTHESIS why: raw-pixel classes not separable at stream entry, so router (linear on h_t) has no class signal to route on → routes on low-level stats; locality needs semantic input (features) or deeper routing. Line status: locality mechanism WORKS on feature substrates (001/002), NOT on raw pixels (003). Combined implication for goal: put routing AFTER a shared frozen encoder (client-resident), library = late blocks — matches step002 act8 memory win.
  Next (if pursued): route_step004 = frozen small encoder (e.g. ResNet18 feats store_resnet18.h5 / VGG) + M=16 late-block library + ACT, 3 seeds; then session simulator for sync bytes.

### route_sim_school (Tiny-IN act8, 1 seed, 1200 queries/student, 6 lessons × 5 classes, peer-first LRU) — DONE 2026-08-29
Bug fixed first: `route_model.py` wrote `prog` for halted samples (post-halt dummy picks) → sim sync bytes inflated ~10×, meanT read 8.0. step001/002/003 locality stats unaffected (`locality_stats` masks −1). Old JSONs → `results/route/stale_progbug/`.

| M/cap | val | meanT | hit | server MB/student N=1→4→16→64 | peer MB/student (N≥4) | fixed-stack server MB N=1→64 |
|---|---|---|---|---|---|---|
| 4/2 | 46.25 | 1.0 | 0.72–0.75 | 176 → 35 → 1.2 → 0.03 | 123–167 | 2.1 → 135 |
| 8/2 | 46.84 | 1.0 | 0.41–0.43 | 362 → 122 → 18.6 → 1.5 | 247–373 | 4.2 → 270 |
| 16/4 | 46.42 | 1.0 | 0.42–0.46 | 340 → 128 → 16.4 → 1.3 | 236–359 | 8.5 → 541 |

- CONFIRMED (sim): server egress/student falls ~100–5000× from N=1→64 with peer-first fetch; fixed-stack egress grows linearly in N. Bottleneck thesis holds in simulator.
- Hit-rate > cap/M in all cases (0.74 vs 0.5; 0.41 vs 0.25; 0.43 vs 0.25) → lesson-level locality present but weak; per-query sync ≈ 0.15–0.3 MB (≈0.3–0.6 block/query).
- CAVEAT: ACT collapses to T=1 (1 block/query) on Tiny-IN — routing = per-query block select, not program. Break-even vs full-stack resident: ~40–1000 queries/student at N=1; always better at N≥16.
- Small-HW proxy (1 CPU thread, B=1): block 13–14µs, proj 45–55µs → latency dominated by D_IN=25088 proj, not library.
- HYPOTHESIS: cap ≥ classes_per_lesson-working-set would push hit ≥0.9; sim optimistic (peer always available, no bandwidth model).

### route_lm001 — LM substrate, training-free FFN-group locality (Qwen2.5-0.5B, AG News 4 topics, 400 docs, 1 seed) — DONE 2026-08-29, FAIL
Script `scripts/route_lm001_qwen_ffn_locality_t0.py` (+`route_lm_lib.py`). FFN neurons → G co-activation groups (k-means, 200 calib docs); per doc keep groups covering ρ of down-proj mass; per-layer LRU cap.

| G/ρ/cap | PPL full→restricted | active frac | hit iso/rnd | Jaccard within/between |
|---|---|---|---|---|
| 64/0.90/16 | 27.91 → 84.51 | 0.45 | 0.53/0.52 | 0.906/0.882 |
| 64/0.95/32 | 27.91 → 43.85 | 0.58 | 0.82/0.82 | 0.914/0.894 |
| 128/0.90/32 | 27.91 → 82.52 | 0.40 | 0.58/0.57 | 0.891/0.865 |

- CONFIRMED (negative): dense pretrained FFN has no doc/topic-level block locality — active sets ~90% shared across topics, hit iso ≈ rnd; dropping 10% mass costs 1.6–3× PPL. Training-free "contextual sparsity at block granularity" is not a sync-able library.
- HYPOTHESIS: locality must be trained in (MoE-style expert library w/ topic-grouped data, or step001-style program routing on top of frozen LM) — same lesson as step003 (routing on raw input fails; route late/semantic blocks). Next: route_lm002 = frozen Qwen + trainable late-block library with ACT, topic-grouped stream.

### route_mesh — REAL localhost P2P mesh (tracker + N peer processes, real block bytes over TCP) — DONE 2026-08-29
`scripts/route_mesh/` (proto/tracker/peer/run). Blocks = actual Tiny-IN act8 M=4 lib weights (0.528 MB), replay of school schedule (6 lessons × 100 queries, cap 2). Trace from `route_sim_school.py --trace_out`.

| N | hit | server MB total (/student) | peer MB/student | peer_fail (stale index → server fallback) | fixed-stack server MB |
|---|---|---|---|---|---|
| 1 | 0.79 | 67.0 (67.0) | 0 | 0 | 2.1 |
| 4 | 0.74 | 104.5 (26.1) | 57.8 | 236 | 8.5 |
| 16 | 0.74 | 57.0 (3.6) | 79.0 | 1388 | 33.8 |

- CONFIRMED (real sockets): server egress/student falls 19× N=1→16 with peer-first fetch; matches simulator trend (176→1.2 over 1200 queries). Wall ≤0.7 s for 16 concurrent peers on localhost (transport not bottleneck).
- Gap vs sim: peer_fail from stale who-has index (eviction races) → extra server fetches; fix = DROP-before-evict + retry next peer (v1.1).
- Not done: real RPi/phone device (none on hand); WAN/bandwidth model.

### route_mesh_client_infer — end-to-end lab client on constrained CPU (2026-08-29) DONE
Real model inference (Tiny-IN act8 M=4 trace, B=1, 1 CPU thread) where blocks arrive as bytes over the
real mesh (tracker on localhost), deserialized into `Block` modules on miss, LRU cap 2. 600 queries, 6 lessons.
| acc | latency mean/p95 | fetch stall total | hit | server MB | resident weights | +cache | full stack | peak RSS |
|---|---|---|---|---|---|---|---|---|
| 0.413 (=val on lesson classes) | 12.0 / 13.3 ms (h5 row read dominates; block call 14µs) | 0.08 s | 0.788 | 67.0 | 12.96 MB (proj 12.9) | 14.0 MB | 15.1 MB | 310 MB (torch runtime) |
CONFIRMED (localhost, CPU 1-thread proxy): full route→fetch→execute→halt→head loop runs on client with only
proj+router+head + C blocks resident; fetch stall <1% of wall. Gap: proj (25088×128) = 86% of resident bytes —
int8 or low-rank proj is next lever; no real RPi/phone measured.

### route_lm002 — frozen Qwen2.5-0.5B + trainable block library, per-token router (2026-08-29) DONE — WIN FAILED (locality)
AG News 4000/800 docs, maxlen 64, M=8, LRU cap 3, LR 1e-4, 3 epochs, 3 seeds.
| arm | PPL | mean_T | mods/doc | Jac within/between | hit iso/rnd |
|---|---|---|---|---|---|
| base (frozen) | 30.57±0.26 | – | – | – | – |
| fixed4 | 24.65±0.31 | 4.00 | 4.00 | 1/1 | 0.749 |
| act8 | 24.97±0.26 (+1.3% vs fixed4 ✓) | 4.24 | 6.03 ✗ (> M/2) | 0.70/0.69 | 0.425/0.423 ✗ |
CONFIRMED: library helps (−19% PPL vs frozen base); adaptive routing costs ≤1.3% PPL. CONFIRMED negative: per-token
routing → each doc touches 6/8 modules, zero topic locality (Δhit 0.003). HYPOTHESIS: locality needs doc-level
router input → route_lm003.

### route_lm003 — doc-level router (router input = doc mean hidden) (2026-08-29) DONE — WIN FAILED (router collapse)
| arm | PPL | mean_T | mods/doc | Jac within/between | hit iso/rnd | usage_minH |
|---|---|---|---|---|---|---|
| fixed4 | 24.65±0.31 | 4.00 | 4.00 | 1/1 | 0.749 | – |
| act8 doc-router | 24.82±0.31 (+0.7% ✓) | 3.97 | 1.15 ✓ | 0.85/0.83 | 0.974/0.967 (Δ0.007 ✗) | 0.00 |
CONFIRMED: doc-context router collapses — usage entropy 0 at every step = same single module for every doc
(one block applied ~4× per doc). Locality trivially high, topic-conditional locality zero. Bias balance (γ=1e-3)
too weak against near-identical doc-mean inputs. HYPOTHESIS next: topic-supervised / contrastive router loss, or
load-balance aux loss — LM locality still not demonstrated; end-to-end LM demo remains blocked.

### route_lm004 — doc router + Switch load-balance aux (β=0.1) (2026-08-29) DONE — LOCALITY CONFIRMED, PPL +4.3% (WIN thresh 3%)
| arm | PPL | mean_T | mods/doc | Jac within/between | hit iso/rnd | usage_minH |
|---|---|---|---|---|---|---|
| fixed4 (lm002) | 24.65±0.31 | 4.00 | 4.00 | 1/1 | 0.749 | – |
| act8 doc+balance | 25.71±0.28 (+4.3% ✗) | 4.14 | 1.19 ✓ | 0.26/0.11 | 0.619/0.406 (Δ0.21 ✓) | 1.55 |
CONFIRMED (3 seeds): first LM-substrate topic locality — within-topic Jaccard 2.4× between; LRU(cap 3) hit +21pp
under topic isolation. Each doc uses ~1 block repeated ~4× (recurrent program). Cost: +4.3% PPL vs fixed4 (+1.3pp
over WIN thresh), −16% vs frozen base. HYPOTHESIS: β sweep (0.03) or longer training recovers PPL. Unblocks
end-to-end LM demo: replay lm004 doc programs through route_mesh (module sets per doc, block 25.7 MB fp32).

### route_lm004 β=0.03 sweep (2026-08-29) DONE — PPL 25.45±0.25 (+3.3% vs fixed4, at WIN thresh), locality held
mods/doc 1.34, Jac within/between 0.30/0.14, hit iso/rnd 0.665/0.488 (Δ0.18), meanT 4.19, minH 1.22. CONFIRMED β 0.1→0.03
recovers 1pp PPL at no locality cost. Traces: results/route/route_lm004_trace_b0.03_s{42,43,44}.pt

### route_mesh_lm — LM doc programs (lm004 β=0.03 s42) through REAL localhost mesh (2026-08-29) DONE
M=8, block 25.7 MB fp32, cap 3, 1 topic/lesson, 6 lessons × 100 queries.
| N | hit | server MB total | /student | peer MB/student | fixed-stack MB |
|---|---|---|---|---|---|
| 1 | 0.661 | 6635 | 6635 | 0 | 206 |
| 4 | 0.697 | 6480 | 1620 | 4172 | 823 |
| 16 | 0.683 | 3292 | 206 | 5841 | 3292 |
CONFIRMED end-to-end LM path: Qwen→doc router→block fetch over sockets→LRU. Server egress/student falls 32× N=1→16;
crosses fixed-stack at N=16 (sim predicts further drop at 64 — running). Caveat: fp32 blocks 25.7 MB — per-doc
switching cost high; int8 (6.4 MB) + doc-batching needed for WAN. Resident 3/8 blocks = 77 MB vs 206 MB.
N=64 LM replay HUNG (parent idle, all 64 peers gone after ~10 min; 64×25.7 MB GETs on localhost) — killed. Mesh
v1.1 TODO: DROP-before-evict, peer timeout/retry, chunked transfer. N=64 covered by sim only (HYPOTHESIS for real mesh).

### route_mesh_client_numpy — torch-free client + int8 blocks over real mesh (2026-08-29) DONE
Script: `scripts/route_mesh/client_numpy.py --prep --trace results/route/route_trace_M4_seed42.pt` (act8 M=4 Tiny-IN, cap 2, 600 q).
Client process imports numpy + mesh only (asserted `torch not in sys.modules`). Blocks served as per-tensor symmetric int8.
| variant | acc | latency ms | stall s | hit | server MB | block MB | resident MB | peak RSS MB |
|---|---|---|---|---|---|---|---|---|
| int8 | 0.415 | 0.157 | 0.035 | 0.788 | 16.8 | 0.132 | 12.96 | **110.6** |
| fp32 | 0.413 | 0.157 | 0.042 | 0.788 | 67.0 | 0.528 | 12.96 | 113.5 |
Torch client (client_infer): 12 ms (h5-bound), RSS 310 MB. **CONFIRMED:** int8 lossless here (Δacc +0.2pp, 1 seed), 4× less server traffic; numpy runtime RSS 110 MB (2.8× under torch floor; ~100 MB numpy/python floor remains). Applies to LM blocks by construction: 25.7→6.4 MB (int8 accuracy on LM NOT measured — HYPOTHESIS).
Results: `results/route/route_mesh_client_numpy_M4_cap2_seed42__mini_mps.json`.
