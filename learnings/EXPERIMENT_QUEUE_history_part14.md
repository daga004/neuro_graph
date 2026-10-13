# SGNNET Experiment Queue — Historical Archive Part 14

*Archived from EXPERIMENT_QUEUE.md on 2026-09-13 (200-line rule split). Sections: route_qa003.*

---
### route_mesh v1.1 — N=64 real replay (2026-08-29) DONE
Fixes: accepted sockets inherited listener 0.5 s timeout → idle ctrl channels closed (root cause of N=64 hang/crashes, CONFIRMED: 36/64 peers died `ConnectionError('closed')` before fix); DROP announced before evict; peer-fetch 10 s timeout; crash-safe peer procs (never hang on dead peer); RLIMIT_NOFILE raised.
Tiny-IN act8 M=4 cap2 (0.53 MB blocks), 600 q/student:
| N | hit | server MB/student | peer MB/student | fixed-stack MB | wall s |
|---|---|---|---|---|---|
| 1 | 0.788 | 67.0 | 0 | 2.1 | 0.1 |
| 4 | 0.735 | 19.0 | 64.9 | 8.4 | 0.1 |
| 16 | 0.739 | 2.9 | 79.7 | 33.8 | 0.5 |
| 64 | 0.733 | 0.47 | 84.2 | 135.1 | 1.7 |
CONFIRMED: server egress/student falls 143× from N=1→64 (torrent-style); at N≥16 below fixed-stack. Cost: peer egress ~84 MB/student LAN.
LM (lm004 β=0.03 s42, M=8, 25.7 MB fp32 blocks, cap 3, 1 topic/lesson) real replay after v1.1 (N=64: all 64 peers finished; N=16: 15/16 — one ctrl 30 s timeout, since removed):
| N | hit | server MB/student | peer MB/student | fixed-stack MB/student | wall s |
|---|---|---|---|---|---|
| 1 | 0.661 | 6635 | 0 | 206 | 1.6 |
| 4 | 0.697 | 1382 | 4410 | 206 | 2.4 |
| 16 | 0.683 | 159 | 5887 | 206 | 14.7 |
| 64 | 0.705 | 32.5 | 5456 | 206 | 85.2 |
CONFIRMED: no server bottleneck at N=64 (server/student 204× below N=1, 6.3× below fixed-stack). Peer LAN traffic 5.5 GB/student/600 docs at fp32 — int8 (lm005) cuts 4×; still LAN-only scale. Results `results/route/route_mesh_lm_M8_cap3_cpl1_seed42__mini_mps.json`.

### route_lm005 — int8 LM blocks (Qwen2.5-0.5B wikitext doc-routed, M=8 cap3) — DONE 2026-08-29 — CONFIRMED WIN
Script: `scripts/route_lm005_int8_lm_blocks_t0.py` (lm004 + per-tensor symmetric int8 fake-quant of lib). Pre-reg WIN: ΔPPL ≤ +0.5% and |Δhit_iso| ≤ 0.02, 3 seeds.

| seed | PPL fp32→int8 | Δ | hit_iso fp32→int8 | hit_rnd | mods/doc |
|---|---|---|---|---|---|
| 42 | 25.340→25.339 | −0.003% | 0.726→0.726 | 0.537 | 1.22 |
| 43 | 25.739→25.740 | +0.004% | 0.669→0.669 | 0.497 | 1.34 |
| 44 | 25.272→25.272 | −0.000% | 0.601→0.601 | 0.432 | 1.46 |

Verdict: int8 lossless on LM blocks (|ΔPPL| < 0.005%, routing programs bit-identical → hit rates unchanged). Closes gap (c). Block 25.7 MB fp32 → 6.4 MB int8. Traces `results/route/route_lm005_trace_s{42,43,44}.pt`.

### route_qa001 — bAbI retrieval→routing→answer stack (Qwen2.5-0.5B, M=8, K=4, cap3) — DONE 2026-08-29 — CONFIRMED WIN
Script: `scripts/route_qa001_babi_reasoning_stack_t0.py`. Tasks 1,2,3,6,15,16 (= lessons), 2-hop lexical retrieval K=4 sentences, layer program on last-token hidden, exact answer-token acc. 900 train / 200 val per task, 10 ep, 3 seeds.

| arm | acc % | int8 acc % | hit_iso | hit_rnd | mods/query | T |
|---|---|---|---|---|---|---|
| base (frozen hidden, linear) | 4.97±0.34 | — | — | — | — | — |
| fixed4 | 46.64±1.40 | 46.61 | 0.749 | 0.749 | 4.00 | 4.00 |
| act8 | **48.17±1.07** | 48.14 | **0.776** | 0.492 | 3.08 | 5.41 |

Pre-reg WIN (act8 ≥ fixed4−2pp, > base+10pp, hit gap ≥0.05, mods ≤ M/2, |Δint8| ≤1pp): all met. Per seed act8 49.1/46.7/48.8; hit_iso .674/.877/.776 vs rnd ~.49. Jaccard within-task .75 vs between .33 → lesson-locality of reasoning programs. Closes gap (b): retrieval→multi-hop routing→answer stack exists end-to-end. Caveat (HYPOTHESIS): absolute acc low (~48%) — single-token exact match on frozen 0.5B hidden, 10 ep; upper bound not probed. Traces `results/route/route_qa001_trace_s{S}.pt`.

### route_qa002 — qa001 ceiling probe (40 ep, lr 3e-4; 3 seeds) — DONE 2026-08-29
| arm | qa001 10ep | qa002 40ep | Δ |
|---|---|---|---|
| fixed4 | 46.64±1.40 | 49.89±1.38 | +3.25 |
| act8 | 48.17±1.07 | 50.31±0.94 [51.2,49.0,50.7] | +2.14 |
act8 int8 50.28 (lossless), hit iso/rnd .861/.467, mods 1.92. Pre-reg +3pp on act8 NOT met → ~50% is frozen-hidden/probe limit, not budget. **CONFIRMED** (budget 4× isolated). Locality sharpens with training (hit .776→.861, mods 3.08→1.92).

### route_port001 — full-stack 1-thread portability envelope (Apple M4 Pro aarch64, s42, 300 q) — DONE 2026-08-29 — FAIL
fp32: acc 48.0, backbone 46.9 ms/q, lib 7.2 ms, RSS 4038 MB. int8 dynamic per-tensor (qnnpack): acc 35.3 (agreement 38.7%) FAIL, 234.6 ms/q (qnnpack < Accelerate fp32), RSS peak 2671/now 2058/loaded 1357 MB. Analytic bytes: backbone int8lin+fp16emb 766 MB, lib int8 51 MB. Diagnosis → port002.

### route_port002 — per-channel int8 backbone (s42, 300 q) — DONE 2026-08-29
| arm | acc | Δ vs fp32 48.0 | ms/q backbone | verdict |
|---|---|---|---|---|
| wonly_pc (weight-only per-channel, fp32 act, fake) | 47.33 | −0.67pp | 44 (fp32 kernels) | PASS |
| dyn_pc (qnnpack dynamic per-channel) | 38.67 | −9.33pp | 230 | FAIL |
**CONFIRMED**: activation quant (not weight quant) breaks Qwen-0.5B. Device path = weight-only int8 (llama.cpp Q8_0 style); resident bytes analytic 766 MB backbone + 51 MB lib. Real int8 weight-only kernel speed on device still unmeasured (gap a).

### route_port003 — TORCH-FREE client: llama.cpp Q8_0 backbone + numpy prog (1 thread, aarch64 M4, s42, 300 q) — DONE 2026-08-29
Prep check: llama.cpp LAST-pooled hidden vs HF hidden_states[-1]: cos ≥0.9993, tokenizer identical. Bytes: GGUF Q8_0 531 MB, prog.npz 188 MB (lib int8 51 + head int8 136).
| arm | acc | ms backbone | ms prog(numpy) | RSS after llm | RSS steady |
|---|---|---|---|---|---|
| repack=1 (aarch64 extra bufts) | 48.67 | 117 | 50 | 1295 | 1581 |
| repack=0 (mmap only) | 47.67 | 129 | 48 | 794 | 1625 |
fp32 torch ref 48.0 → acc **PASS** (pre-reg ≥45.3). RSS **MISS** (<1000 pre-reg): llama.cpp CPU allocates +545 MB (=151936×896×4) once any ubatch ≥32 tokens (HYPOTHESIS: ggml large-batch path buffer); n_ubatch<prompt breaks pooled embed (cos .05) → no cheap fix. mmap=0 same RSS → not file pages. Verdict: end-to-end torch-free client CONFIRMED works on real int8 weight-only kernels; envelope 1.6 GB RSS / ~170 ms per query at 1 thread. Fits RPi4 (2 GB+) / phone; actual device still unmeasured. llama-cpp-python 0.3.35 (CPU, no Metal) added to d_env.
**port003 addendum (2026-08-29) — RSS <1 GB PASS.** Root cause of +545 MB: llama-cpp-python `embed()` clears KV per n_batch chunk, so small ubatch broke pooling; bypass = `--ubatch <32`: `llm.eval(tokens)` (keeps KV across chunks) + `llama_get_embeddings_ith(-1)`, pooling NONE. cos vs default 0.9977.
| ubatch | acc | ms backbone | ms prog | RSS after llm | RSS steady | PASS |
|---|---|---|---|---|---|---|
| 31 | 47.33 | 289 | 52 | 662 | **942** | yes |
| 16 | 48.67 | 238 | 50 | 653 | **924** | yes |
Trade: chunked prefill ~2× slower backbone (~290 ms/q @1 thread vs 129). Full client envelope now CONFIRMED: <1 GB RSS, 719 MB on disk, 2 deps, ~300 ms/query 1 thread aarch64. Results `results/route/route_port003_M8_K4_thr1_rp0_mm1_ub{16,31}_n50_seed42__mini_cpu.json`.

### route_mesh on bAbI reasoning trace (qa001 s42, M=8, block 25.7 MB fp32, 6 lessons × 100 q, 1 task/lesson) — DONE 2026-08-30
Real localhost P2P mesh replay (tracker + block server + N peer processes). Trace: mean 3.5 distinct blocks/query; tasks 1/15 use 2–3 blocks, tasks 2/3/6/16 use 5–6; blocks 0,1,4 shared by ≥4 tasks.
| cap | hit N=1/64 | server MB/student N=16 | N=64 | peer MB/student N=64 | fixed-stack MB/student |
|---|---|---|---|---|---|
| 2 | .20/.15 | 1702 | 100 | 40022 | 206 |
| 3 | .41/.35 | 931 | 159 | 33255 | 206 |
| 4 | .66/.68 | 408 | 87 | 16191 | 206 |
| 5 | .93/.90 | 96 | 28 | 5139 | 206 |
CONFIRMED: (1) cache-hit works only when cap ≥ per-task working set (~5 of 8 blocks on bAbI); (2) server egress at N=64 cap5 = 28 MB/student, 7.4× below fixed-stack, flat-to-falling in N (no bottleneck); (3) BUT total traffic (peer 5.1 GB/student/600 q) ≫ fixed-stack 206 MB once — locality on bAbI act-program is WEAK: router shares blocks 0/1/4 across tasks, never halts (mean_T 8). Verdict: mesh mechanism validated end-to-end on reasoning stack; Δ vs ship-everything baseline positive only for server egress, negative for total bytes. Need task-specialized routing (HYPOTHESIS: aux locality loss / topic-conditioned router) for mesh to win outright. Results `results/route/route_mesh_qa_M8_cap{2,3,4,5}_cpl1_seed42__mini_cpu.json`, logs `logs/route_mesh_qa_cap*_s42.log`.

## route_qa003 — bAbI act8 + module-set sparsity aux (T0, s42, 2026-08-30)
Script `scripts/route_qa003_babi_setsparse_t0.py`. L_set = mean_b Σ_m max_t P_t[b,m]. Pre-reg WIN: acc ≥ ctrl−2pp AND mods/q ≤2.5 AND hit_iso(cap3) ≥.85.
| λ_set | acc | mods/query | hit iso/rnd (cap3) | verdict |
|---|---|---|---|---|
| 0 (ctrl) | 48.75 | 3.25 | .71/.55 | — |
| 0.03 | 48.0 | 2.02 | .80/.56 | miss hit |
| 0.1 | 47.83 | 1.26 | .95/.85 | WIN |
| 0.3 | 48.67 | 1.06 | .99/.98 | **WIN** (−0.08pp) |
λ0.3 lib collapse: only blocks {0,1,4,5} used, mostly 0 & 4 (t0→{0}, t1→{0,4}, t2→{4,1}, t3→{4,0}, t4→{0}, t5→{4}). CONFIRMED (1 seed): set-sparsity aux shrinks working set 3.25→1.06 blocks at ≤0.1pp acc cost. HYPOTHESIS: router-level task specialization = why hit_iso≈hit_rnd (each task uses 1 block).

### mesh replay on qa003 traces (real localhost P2P, M=8, block 25.7 MB fp32, 6 lessons×100 q)
| trace | cap | hit N=1 / N=64 | server MB N=1 | server MB/student N=64 | peer MB/student N=64 |
|---|---|---|---|---|---|
| qa001 λ0 | 5 | .90/.93 | — | 28 | 5139 |
| λ0.1 | 1 | .62/.56 | 7252 | 180 | 825 |
| λ0.1 | 2 | .74/.76 | 4963 | 38 | 4645 |
| λ0.3 | 1 | .84/.81 | 2520 | 95 | 2885 |
| λ0.3 | 2 | **.997/.960** | **51** | 35 | **618** |
CONFIRMED: λ0.3 cap2 → N=1 single client fetches 51 MB total (2 blocks) vs ship-all 206 MB (4×), vs ship-used-4-blocks 103 MB (2×); resident cache 2/8 blocks. Peer bytes 618 MB/student (8.3× < qa001 cap5) but total bytes @N=64 (653 MB) still > ship-all 206 — multi-student churn from lesson switches; int8 blocks (6.4 MB) would put it at ~163 MB. HYPOTHESIS: churn mostly peers re-fetching block 0/4 on lesson switch; LRU cap3 would ~eliminate (untested). Logs `logs/route_mesh_qa003l{0.1,0.3}_cap{1,2}_s42.log`.
NEXT: qa003 λ0.3 seeds 43,44 (pre-reg 3-seed) — RUNNING.
qa003 3-seed (42–44) DONE: λ0 acc 48.11±0.63, 3.01±0.22 mods/q, hit_iso .787±.078 | λ0.3 acc 47.50±1.21 (−0.61pp, within noise), 1.03±0.03 mods/q, hit_iso .994±.003. **CONFIRMED (3 seeds): set-sparsity aux → ~1 block/query at no significant acc cost.**

### mesh replay λ0.3 trace — cap3 + int8 blocks (2026-08-30, `run.py --int8` added, back-compat)
int8 block 6.43 MB (fp32 25.7). cpl1 = 1 task/lesson (matches earlier table); cpl5 = 5 tasks mixed/lesson.
| cfg | hit N=1/N=64 | total MB N=1 | server+peer MB/student N=64 | ship-all int8 | ship-used(4 blk) int8 |
|---|---|---|---|---|---|
| cpl1 cap2 int8 | .997/.960 | **12.9** | 5.3+158 = 163 | 51 | 26 |
| cpl1 cap3 int8 | .997/.988 | **12.9** | 2.2+47 = **49** | 51 | 26 |
| cpl1 cap3 fp32 | .997/.988 | 51 | 14+183 = 197 | 206 | 103 |
| cpl5 cap2 int8 | .927/.906 | 296 | 3+381 = 384 | 51 | 26 |
| cpl5 cap3 int8 | .979/.983 | 84 | 2+65 = 67 | 51 | 26 |
CONFIRMED: single client (N=1, cpl1) fetches 12.9 MB = 4× < ship-all, 2× < ship-used; server egress/student falls monotonically with N (2.2 MB @64) — no server bottleneck. Multi-student total bytes: cap3 int8 ≈ parity with ship-all (49 vs 51), still 1.9× > ship-used — churn is peer re-fetch on lesson switch. STRUCTURAL (not a bug): with library collapsed to 4 used blocks (26 MB int8), "ship-used" is already tiny; mesh cannot beat it on bytes at M=8. Mesh wins on bytes only when used-library ≫ cache (needs bigger M / more tasks — HYPOTHESIS, requires larger task suite). Mesh's confirmed wins: resident memory 3/8 blocks, flat server egress, single-client cold-start bytes.
