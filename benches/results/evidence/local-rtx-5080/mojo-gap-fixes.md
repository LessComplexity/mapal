# Mojo gap fixes 1–5 — what changed and how it measured (2026-11-29 → 30)

The fixes [`mojo-gaps.md`](mojo-gaps.md) proposed, built one measured step at a time (steps 1–2 in order; then the GPU
items and the CPU steps in parallel trees, merged), each with an adversarial review. Then the end check: the same timed
round as [`mojo.md`](mojo.md) on the merged tree — fresh bundles, Mapal at 30 runs a program, every existing competitor
re-timed, the MAX and hand-Mojo legs in the same session, then the CPU harnesses (2026-11-30 03:34–05:49). Every value
gate passed (suite and model scale; differential 128 / 128); no Mojo leg failed. Base `d671a479`, all changes uncommitted.

Two kinds of evidence, kept apart:
- **Controlled (decides each rung):** each step's ON / OFF A/B in one session, ABBA, Mapal at 30 runs, value gates, a
  95 % bootstrap interval and Mann–Whitney p, the SASS / asm explanation — in each step's document (links below).
- **End check (what the merged tree does now):** this session against the first round's, a day apart. Small shifts in
  it can be session drift; a row's code changed only where its emitted text differs.

## Results against Mojo (end check)

| | before (`mojo.md`) | after |
| --- | --- | --- |
| GPU rows with a like-for-like Mojo leg: Mapal faster / no clear difference / slower (interval + Mann–Whitney) | 58 / 5 / 45 | **61 / 4 / 43** |
| GPU suite, the published rule, every leg incl. Mojo: faster / level / slower | 27 / 41 / 52 | **32 / 43 / 45** |
| GPU suite, the published rule, without the Mojo legs | 45 / 40 / 35 | **48 / 43 / 29** |
| Mapal's own time, before ÷ after (127 rows) | — | faster on 77, no clear change on 40, slower on 8 (2 without samples) |

[`mojo-endcheck/delta.md`](mojo-endcheck/delta.md) has every row; [`mojo-endcheck/mojo-gpu.md`](mojo-endcheck/mojo-gpu.md)
and [`mojo-endcheck/matrix.md`](mojo-endcheck/matrix.md) this session's tables.

### GPU rows the fixes targeted

Mapal ÷ the fastest Mojo / MAX leg (below 1 = Mapal faster); Mapal before ÷ after with its interval.

| row | Mapal before → after ms | before ÷ after [95 %] | vs Mojo before → after | from |
| --- | --- | --- | --- | --- |
| conv_2048_5 | 0.0676 → 0.0184 | 3.67 [3.55, 3.73] | 1.48 → **0.40** | step 1 `window-tile` |
| fir_4194304_16 | 0.0460 → 0.0172 | 2.68 [2.52, 2.76] | 1.06 → **0.39** | step 1 |
| ewconvew_2048_5 | 0.0782 → 0.0301 | 2.60 [2.50, 2.66] | 1.73 → **0.65** | step 1 (+ `clock-fence`) |
| firew_rowsum_2048x2048_16 | 0.0523 → 0.0238 | 2.20 [2.07, 2.22] | 1.77 → **0.83** | step 1 |
| gen_1024_512_256 | 6.72 → 4.36 | 1.54 [1.52, 1.59] | 1.56 → 1.01 | steps 2–3 (`k-groups`, `unit-numbers`) |
| prefill_1024_512_256 | 6.73 → 4.38 | 1.54 [1.53, 1.55] | 1.56 → 1.02 | steps 2–3 |
| causal_1024_256 | 12.54 → 8.51 | 1.47 [1.47, 1.48] | 1.57 → 1.05 | steps 2–3 |
| decode_1024_256 | 8.62 → 6.88 | 1.25 [1.25, 1.26] | 1.42 → 1.12 | step 2 |
| LLM layer rows (b1 / b8 / b32 decode, prefill, block) | | 1.05–1.14 on most | e.g. dec_b8_l2048_bf16kv 1.03 → 0.98, blkpre_tf32 1.15 → 1.06 | `split-skip`, `stream-regs`, `distinct-price` |

The stencil wins are wall time with Mapal's inputs L2-warm and Mojo's flushed (the suite's harness); at equal L2 state
Mapal's conv / FIR kernels were still 1.3–1.6× slower than Mojo's after step 1 ([`window-tiles.md`](window-tiles.md)).

### CPU (end check; Mojo ÷ Mapal, above 1 = Mapal faster)

| workload | before (`mojo.md`) | after [95 %] | NumPy ÷ Mapal after |
| --- | --- | --- | --- |
| matmul 1024² | 0.35 | 0.44 [0.42, 0.47] | 1.30 |
| matmul 2048² | 0.55 | 0.68 [0.68, 0.69] | 1.57 |
| matmul 4096² (Mapal 35.5 → 21.2 ms) | 0.49 | 0.82 [0.81, 0.82] | 1.06 |
| networks 512 / 1024 | 0.36–0.42 | 0.42–0.58 | 1.21–1.61 |
| 2-layer network 2048 | 0.65 | 0.91 [0.91, 0.92] | 1.45 |
| 4-layer network 2048 | 0.68 | **1.03 [1.03, 1.04]** | 1.60 |
| transpose, one thread | 0.68 | **1.07 [1.03, 1.09]** | |
| conv2d, one thread | 1.49 | 1.52 [1.48, 1.54] | |
| FIR / saxpy / sum, one thread | 0.96 / 0.96 / 0.89 | 0.98 / 1.02 / 0.92 | |
| FIR / conv2d / transpose / gather, whole machine | 1.35 / 1.07 / 1.46 / 1.72 | 1.78 / 1.17 / 1.56 / 1.89 | |
| sum / saxpy, whole machine | 0.38 / 0.99 | 0.41 / 0.96 (no clear difference) | |

Mapal now beats NumPy (OpenBLAS) on every matmul and network row; Modular's CPU matmul still leads at ≤ 2048.

## What was built (each with its OFF arm and replay line)

| step | rungs / facts | controlled result | document |
| --- | --- | --- | --- |
| 1 window tiles | mapal-ir `TileSite::distinct` (an operand's distinct footprint: windows, radix digits), `CategoryIr::clock_epoch`; rungs `window-tile`, `distinct-price`, `clock-fence` (on: the user's call) | stencils 2.2–3.6× ON vs OFF | [`window-tiles.md`](window-tiles.md) |
| 2 fill along k | `k-groups` (in-block k-groups + smem tree for an under-filled one-cell fold), an honest one-cell price, `place::warm_sites` through `tile_plan_post` (a residence misprice the review found) | decode 1.24–1.27×, causal-class 1.05–1.07× | [`fill-along-k.md`](fill-along-k.md) |
| GPU: spill pricing | `Gpu::reg_alloc_unit`, `Gpu::reg_cap` / `blocks_for_regs` (ptxas's cap, matched on 61 points); `stream-regs` | b32 decode / prefill 1.01–1.04×; `distinct-price` now wins on b32 L8192 (still mixed on 2 rows) | [`stream-regs.md`](stream-regs.md) |
| GPU: split-KV | mapal-ir one-row stream groups; `lane-stream` (admitted, never cheaper on this part: null), `split-skip` (masked windows split) | b1 LLM decode 1.03–1.15×; vs MAX f32 dec_b1_l8192 0.97 → 1.03 | [`lane-stream.md`](lane-stream.md) |
| 3 host issue | `unit-numbers` (a cell reading numbers joins a unit; `footprint_plan` of a whole fold's captured reads), `host-issue` (`DeviceCost::host_launch_ns` in row-slice and row-split decisions) | causal / prefill / gen 1.38–1.40× (7 → 5 launches a step) | [`host-issue.md`](host-issue.md) |
| task-graph bug | mapal-ir `algo/path_dag.rs`: path_plan never forms a cycle (scalar components cut by stage; clock fences by topo position); two host deadlocks fixed in review | correctness: in release builds 7 tasks of `llama_tiny_readable` were silently skipped (pre-existing) | `path-dag/` |
| 4 CPU matmul | `panel-split`, `pack-deps`, `core-lanes` (+ `core-shared`), `line-align`, `panel-kc` (off: loses), `TargetProfile::smt`, runtime topology; per-task pinning (`mapal_par_core_lanes`, a per-process core map + a cross-process core lock) | mm2048 1.25×, nn 512 1.28–1.40×, pinned vs unpinned 1.25–1.53× | [`cpu-tiled-matmul.md`](cpu-tiled-matmul.md) |
| 5 CPU index / layout | `unsigned-div` (`BoundsProof::dividend_range`), `move-nest`, `window-ssa`, `width-fence` | transpose 1.29×, FIR 1.03× (one thread) | [`cpu-index-layout.md`](cpu-index-layout.md) |

Bugs found and fixed on the way: the pack-deps registration cycle (a hang; review of step 4), core-lanes' off-by-one
(lane 31 on the host's sibling), the static pinning that piled concurrent Mapal processes onto the same CPUs (the full
test run's 600 s timeouts), a pinned host after a host-run core-lanes task, the path_plan cycle and two pre-existing
host deadlocks, the residence misprice of epilogue projections.

## Regressions (end check, Mapal before ÷ after < 1 with the interval below 1)

| row | before ÷ after | cause |
| --- | --- | --- |
| ew_4096 | 0.197 | `clock-fence` (the user's decision): Mapal no longer recomputes the inputs made before `time` inside the timed kernel |
| pj_m16_n4096_k4096 | 0.874 [0.859, 0.951] | the site table's tuned pick was reverted by its confirmation run: pairs 1.003 / 0.793 / 1.358 (median 1.003, "revert"), where the first round's kept it (0.929). Noise in the confirmation step, not slower code — open |
| llm_dec_b32_l2048_f8w | 0.979 | `distinct-price`'s remaining mixed row (`stream-regs.md`) — open |
| pj_m128_n6144_k4096_tf32 | 0.970 [0.958, 0.982] | code changed (candidate set); not explained — open |
| llm_dec_b1_l8192_bf16 / _bf16kv | 0.982 / 0.986 | code changed; not explained — open |
| pj_m1_n4096_k14336, llm_dec_b32_l2048_bf16w | 0.990 / 0.995 | code changed; within 1 % — open |
| CPU whole machine (vs the CPU track's static pinning) | FIR 3.46 → 1.78, transpose 2.75 → 1.56, conv2d 2.07 → 1.17, sum 0.71 → 0.41 (Mojo ÷ Mapal) | per-task pinning pins only compute-bound core-lanes tasks; the memory-bound shapes ran faster pinned for life. `MAPAL_PIN=claim` (each process pins to CPUs it locks, so concurrent programs split them) recovers them alone on the machine (claim ÷ default 0.58–0.71) — not the default; the user's call |

## Open

- Whether `MAPAL_PIN=claim` becomes the default (recovers the memory-bound whole-machine CPU rows; each process locks
  the CPUs it pins in `/dev/shm`).
- The open regressions above; the confirmation step's noise on site tables.
- Still behind Mojo: step loops 1.01–1.12 (decode at its 4-launch host floor), the TF32 GEMMs (cuBLAS), LLM bf16 rows
  (MAX), the 4096-wide attention / softmax rows, CPU matmul at ≤ 2048 and the whole-machine sum.
- Not built: row slices with a tile member (`lsm_32_8192`), the causal guard facts, a shared-memory staged window kernel,
  an order-free whole fold split into lane partials, the CPU register tile 6×4.
- Raw output under `.claude/raw-evidence/local-rtx-5080/{window-tiles,fill-along-k,stream-regs,lane-stream,host-issue,
  path-dag,cpu-tiled-matmul,cpu-index-layout,pin-task,mojo-gap-fixes-endcheck}/` — not archived to a release yet.
