# 2026-11-29 — Mapal vs Mojo / MAX (GPU + CPU), and why Mapal is slower where it is

Previous log: `2026-11-28-honest-results-split-archmap-ci.md`.

## Live state at close

| What | State | Resume / inspect |
| --- | --- | --- |
| Branch | `main` at `d671a479`; everything below **uncommitted** (the user commits) | `git status --short` |
| Mojo toolchain | `~/.cache/mapal/venv-mojo`: torch 2.11.0+cu130, modular 26.7.0 (Mojo 1.2.0), threadpoolctl; the competitor venv `venv-torch-cu130` untouched | `~/.cache/mapal/venv-mojo/bin/mojo --version` |
| Bundles at HEAD | `target/mojo-round/{bS,bM}` (suite + model scale; harness files copied in after the agents' edits) | `ls target/mojo-round` |
| Hand-Mojo builds | `~/.cache/mapal/mojo-build` (59 programs) | `MOJO_BUILD_ONLY=1 … benches/gpu/mojo_bench.py 1 vals <stems>` |
| Raw output | `.claude/raw-evidence/local-rtx-5080/mojo-competitor-legs/` (resS, resM, max*, mojo*, cpu/) — **not archived** (`archive_raw.sh` uploads to a release: waits for the user's go) | `ls .claude/raw-evidence/local-rtx-5080/mojo-competitor-legs` |
| Results page | https://claude.ai/artifact/PcRtcP4wrNBgiLtaxZbE3S (Data type, 4 fixed CSV sources; the user shared it by link) | ArtifactData `get data/users/me/check` |
| Running jobs / rentals | none | — |
| Scratch (session-only) | agents' evidence (SASS, traces) under the session scratchpad `mojo/gaps/`, `mojo/max-*`, `mojo/mojo-*`; `mojo/ref/modular` (Modular repo clone, read-only) | — |

## Landed (uncommitted)

- Competitor legs: `benches/gpu/max_legs.py`, `max_llm.py` (MAX graph: `max`, `max-cg`, `max-x3(-cg)`, `max-bf16`, `max-cg-bf16`, `-np1`), `benches/gpu/mojo/*.mojo` + `mojo_bench.py` (hand Mojo: `mojo`, `mojo-cublas`, `mojo-tf32`), `benches/shapes/shapes_mojo.mojo`, `benches/matmul/mojo_matmul.mojo`, `benches/nn/nn_mojo.mojo`.
- Harness: `comp_bench.py` (MAX family, realized `prec=`, `samples=` on every comp line, the `-np1` label), `integrated_bundle.sh` (ships the MAX modules), `comp_run.sh` (`MOJO_LEGS` harness), `cpu_shapes.sh` / `shapes_summary.py` (`mojo-1t` / `mojo-mt`), `cpu_numpy_mt.sh` (`mojo-32` / `-32p` / `-64`, `THREAD_SET`, a threadpoolctl fallback). `cpu_matmul.sh` (superseded) left at HEAD.
- `benches/local/matrix.py`: a comp leg's precision is its printed `prec=`; families `max`, `mojo`; a bf16-storage row with its own bf16 legs keeps its twins' too. The published matrix rebuilds byte-identical (634 / 634).
- `benches/local/mojo_report.py`: a view over matrix.py's rows + stats.py's interval and Mann–Whitney.
- Evidence: `benches/results/evidence/local-rtx-5080/mojo.md` (results), `mojo-gaps.md` (diagnosis), `mojo/` (this session's matrix, `mojo-gpu.{md,json}`, CPU summaries and samples).
- OpenSpec change `mojo-competitor-legs` (tasks 4.5 archive raw, 4.6 archive the change: open). Memory: `test-protocol-from-handoff`.

## Decisions (the user's)

- Use the handoff's protocol exactly (`model_scale_run.sh` over bS / bM with every existing leg re-timed, `comp_run.sh` for another venv, `matrix.py`; CPU `cpu_shapes.sh` 31 cycles, `cpu_numpy_mt.sh` 21) — no parallel protocol.
- Mapal GPU reps raised to 30 (`PROBE_REPS=30`) for tight intervals; every comparison judged by interval + Mann–Whitney; the suite's null-or-5 % band shown beside it.
- Publish the results page; then diagnose why Mapal is slower and where the pipeline lost each optimization, CPU and GPU.

## Results (timed 2026-11-29 01:53–03:56)

- GPU, 110 of 127 programs with a like-for-like Mojo leg: Mapal faster 58, no clear difference 5, slower 45 (2 cells no interval). Suite counts this session: 45 / 40 / 35 without Mojo → 27 / 41 / 52 with it; a Mojo leg is the fastest competitor on 47 rows.
- Mojo wins: step loops 1.42–1.57× (a Mojo host loop vs a PyTorch Python loop before), 1-channel stencils 1.06–1.77× (3.5–4.4× at equal L2 state), TF32 GEMMs via cuBLAS 1.01–1.25×, f32 attention / big rows via cuBLAS 1.05–1.12×, LLM bf16 via MAX (19 of 25).
- Mapal wins: bf16 projections vs Modular's kernels (14 of 16), M = 1 f32 projections, f32 GEMMs vs MAX's 3×TF32 path (not vs cuBLAS from Mojo, which would be about level).
- MAX facts: f32 matmuls / attention run TF32 with no opt-out on sm_120; MAX 26.7 gives wrong values on `blkdec_b1_l4096` (+ bf16 twins) unless one decode partition.
- CPU: Modular's matmul 0.35–0.68× of Mapal's time on every whole-machine matmul / network (~8.5 TFLOP/s at 2048²); shapes mixed (Mapal conv2d 1.49× one thread; Mojo transpose 1.47× one thread; whole machine Mapal faster on FIR / transpose / gather, Mojo on sum).

## Diagnosis (`mojo-gaps.md`; 38 claims confirmed, 10 plausible, 1 refuted)

Twelve root causes: under-filled sites never split along the fold axis; no distinct-footprint fact (window operands, radix batches); host issue not priced; epilogue groups disqualify placement; atomic split + zero instead of a ticket; no realized-rate properties (rules price at peak); tensor / stream codegen (TF32 schedule, cvt.rna, no ldmatrix, no runtime-range cp.async); bf16-only matrix streams; scalar row units / cells; CPU tiled-matmul partition and pack (the micro-kernel is at 95 % of a core's peak); no CPU topology / affinity; CPU index arithmetic and layout (signed div/rem, flat move counter, 8-byte slot alignment).

## Open

- **Fix order** (proposed, not started): the distinct-footprint fact + register-blocked window kernel; fill-along-k for under-filled sites (K/V GEMV, split-KV decode); host issue as a priced resource; CPU matmul partition / pack / affinity; unsigned div/rem + move-site loop nest + slot alignment; then the tensor-tile items.
- Re-time the stencils with a matched Mapal L2 flush; interleave (ABBA) the 4096³ f32 rows with their Mojo legs.
- `archive_raw.sh` for this round (user's go); archive the OpenSpec change after review.
- Verifier's uncovered rows: `llm_pre_t2048_tf32` / `blkpre_tf32` (FFMA attention: bf16-only streams), `lsm_4_32768`, CPU nn at width 512, conv2d whole-machine scaling.
- Pre-existing: 6 failing tests in `benches/gpu/test_harness.py` (same with HEAD's harness files), the two dead drift rows.
