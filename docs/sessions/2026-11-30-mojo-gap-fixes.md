# 2026-11-29 → 30 — Mojo comparison, gap diagnosis, fixes 1–5, merge, end check

Previous log: `2026-11-29-mojo-comparison-and-gaps.md` (the Mojo competitor legs, the first timed round, the diagnosis).
This log covers everything after it and is the handoff: read it first.

## Read this first

- **State:** everything since `d671a479` is **uncommitted** in the main tree (198 paths: 130 modified, 1 deleted, 67
  new). It builds, rustfmt / file-size / archmap checks pass, the full workspace tests passed on the merged tree (the one
  failure they found is fixed and re-tested), and the end check ran on the final code. Nothing is running. No rentals.
- **The user commits** (identity: Sapir Shemer, see memory `commit-identity`). Nothing was committed or pushed.
- **Waiting on the user:** (1) whether `MAPAL_PIN=claim` becomes the CPU pinning default, (2) whether to archive this
  round's raw output to a GitHub release (`benches/gpu/archive_raw.sh`, publishes), (3) the commit itself.
- **Next work, if the user says go:** explain or fix the end check's regressions (below), then the not-built items.

## Live state

| What | State | Inspect / resume |
| --- | --- | --- |
| Branch | `main` at `d671a479`, tracking `origin/main`; all work uncommitted | `git status --short`, `git diff --stat` |
| Worktrees | none (the three parallel trees were merged into main and removed) | `git worktree list` |
| Release binaries | built from the final tree: `target/release/{mapal, examples/emit, libmapal_rt.a}` (2026-11-30 03:34) | `cargo build --release -p mapal-cli -p mapal-rt`; `-p mapal-backend-llvm --example emit` |
| Bundles | first round `target/mojo-round/{bS,bM}`; end check `target/mojo-endcheck/{bS,bM}` | — |
| Venvs | `~/.cache/mapal/venv-mojo` (torch 2.11.0+cu130, modular / MAX 26.7.0, Mojo 1.2.0, threadpoolctl; NumPy 2.5.5 + OpenBLAS 0.3.34 — the CPU harnesses' PYTHON); `~/.cache/mapal/venv-torch-cu130` (the competitor venv, untouched) | `~/.cache/mapal/venv-mojo/bin/mojo --version` |
| Hand-Mojo builds | `~/.cache/mapal/mojo-build` (59 programs) | `MOJO_BUILD_ONLY=1 … benches/gpu/mojo_bench.py 1 vals <stems>` |
| Raw output (local, not in git, **not archived**) | `.claude/raw-evidence/local-rtx-5080/`: `mojo-competitor-legs/` (first round + `dev/`: the leg agents' kernel captures and precision evidence), `mojo-gaps/` (diagnosis: SASS dumps, CUPTI traces, probes — the paths `mojo-gaps.md` cites as "scratchpad" now live here), `window-tiles/`, `window-tiles-review/`, `fill-along-k/`, `stream-regs/`, `lane-stream/`, `host-issue/`, `path-dag/`, `cpu-tiled-matmul/`, `cpu-index-layout/`, `pin-task/`, `mojo-gap-fixes-endcheck/` (end check + `scripts/` + `claude_md_rows.json`) | `ls .claude/raw-evidence/local-rtx-5080/` |
| Round scripts (preserved) | `.claude/raw-evidence/local-rtx-5080/mojo-gap-fixes-endcheck/scripts/`: `bundle2.sh`, `run_gpu2.sh`, `run_cpu2.sh`, `endcheck.sh` (the end check), `bundle.sh` / `run_gpu.sh` / `run_cpu.sh` (first round), `merge_wt.py` (three-way worktree merge), `fork_cpu_track.sh`, the workflow scripts (`tracks*.js`, `gpu_par.js`), `page/` (the page's CSVs and HTML) | they hard-code the old session scratchpad for the bench lock (`…/scratchpad/mojo/round/bench.lock`): set `BENCH_LOCK` to any shared file |
| Results page | https://claude.ai/artifact/PcRtcP4wrNBgiLtaxZbE3S — Data type, version 4: after-fixes GPU / CPU charts, a before → after table, the suite counts; the user shared it by link. Its sources: `gpu_rows` (before), `gpu_rows_after`, `cpu_shapes(_after)`, `cpu_mt(_after)`, `suite_counts`, `delta` (fixed CSV uploads) | update with the Artifact tool (`ArtifactData` on `datasets/*` and `files/index.html`; read the doc's version first) |
| Modular reference clone | was in the session scratchpad (`ref/modular`, nightly `ea24d4001038`); re-clone read-only if needed: `git clone --depth 1 https://github.com/modular/modular` | — |
| `/dev/shm` | empty `mapal-core-*.lock` / `mapal-cpu-*.lock` files from per-task pinning and claim-mode tests; no lock is held after a process exits; gone at reboot | `ls /dev/shm/mapal-*` |
| CPU | clocks still capped at 4.5 GHz by the user | `sensors \| grep Tctl` |

## What happened, in order (times +08)

1. **Mojo comparison** (2026-11-29 01:53–05:37, previous log): legs `max*` (MAX graph), `mojo*` (hand Mojo), CPU Mojo legs;
   first timed round; results page; diagnosis `mojo-gaps.md` (7 investigators + adversarial verifier: 38 confirmed / 10
   plausible / 1 refuted).
2. **User:** "do 1 through 5, measure each step on the way". Steps 1 (window tiles, done 09:12) and 2 (fill along k, done
   15:15 with its review) ran sequentially in main, each implement → adversarial review.
3. **User (after 9 h):** parallelize; clock fence on by default. Forked the CPU steps (4–5) into a worktree
   (`/mnt/data/Personal/mapal-cpu-track`) from main's exact state at 15:49 (snapshot = merge base).
4. **The GPU agent answered the user's "status + eta?" message itself and did nothing** (≈ 80 min lost). Relaunched with
   "status messages are for the main session — keep working" in every agent brief (do this in every future workflow).
5. **User:** split-KV stays in; parallelize further. The GPU work was re-split at 17:32 into three parallel agents: stream
   spill pricing + split-KV (main tree), host issue (worktree `mapal-gpu-host`), the path_plan cycle (worktree
   `mapal-pathplan`), each implement → review. All finished by 23:50.
6. **Merge** (00:00–00:30): `merge_wt.py` three-way per file against the 15:49 snapshot; conflicts only where two tracks
   appended to the same lists (`gpu_arms.rs` rung list → 185 names, `device_rounds.rs`, `rung_replay.tsv`, testgen
   `mod.rs`, `unit_kernel.rs`'s rung label → `flow{}{}{}{}`), resolved keeping both; the replay counts assertion set from
   the run (195 / 86 / 19 / 23 = base + each track's additions exactly); the archmap pages regenerated from the merged
   `map.json`. Worktrees verified fully merged and removed.
7. **Full workspace tests** on the merged tree: 186 binaries, 1,887 passed, 1 failed — the CPU track's static pinning
   piled concurrent processes onto the same CPUs (emulated runs timed out at 600 s; `MAPAL_PIN=0` passed in 255 s).
8. **Per-task pinning** (00:45–03:00, implement → review): pin a lane only while it runs a compute-bound core-lanes task,
   restore its mask after, never pin the host; the review added a cross-process core lock and fixed a pinned host.
   mapal-rt + backend suites 613 / 613 under parallel load.
9. **End check** (03:34–05:49): `endcheck.sh` — fresh bundles, `PROBE_REPS=30 model_scale_run.sh` over bS / bM with every
   existing leg, the MAX / hand-Mojo legs via `comp_run.sh` in the same session, then `cpu_shapes.sh` (31 cycles) and
   `cpu_numpy_mt.sh` (21 cycles). Every value gate passed (differential 128 / 128); no Mojo leg failed.
10. Reports: `mojo-gap-fixes.md`, `mojo-endcheck/` (matrix, mojo-gpu, delta), page version 4, this log.

## What landed (uncommitted)

### New rungs (18; each has an OFF arm `--gpu-off=<name>` — host rungs too, the emitter's switch; all allowed by
default, the rule decides)

| rung | step | what | document |
| --- | --- | --- | --- |
| `window-tile` | 1 | register-blocked GPU window kernel (R × V cells a thread, taps unrolled, each distinct element loaded once) | `window-tiles.md` |
| `distinct-price` | 1 | pricing reads each operand's distinct elements (still mixed on 2 decode rows) | `window-tiles.md`, `stream-regs.md` |
| `clock-fence` | 1 | no map fusion / in-cell closed form across a clock read (on: the user's call) | `window-tiles.md` |
| `k-groups` | 2 | under-filled one-cell fold split into k-groups + smem tree inside the block | `fill-along-k.md` |
| `stream-regs` | GPU | stream unroll / residency planned against `Gpu::reg_cap` (no spill) | `stream-regs.md` |
| `lane-stream` | GPU | split-KV layout for one-query rows (admitted, never cheaper on the 5080: null) | `lane-stream.md` |
| `split-skip` | GPU | masked stream windows split over blocks | `lane-stream.md` |
| `unit-numbers` | 3 | a cell reading numbers joins a flow unit (host numbers by value) | `host-issue.md` |
| `host-issue` | 3 | `DeviceCost::host_launch_ns` in row-slice / row-split decisions (no text change on the 5080) | `host-issue.md` |
| `panel-split` | 4 | CPU tile site cut along the reused operand's column panels; per-lane packs | `cpu-tiled-matmul.md` |
| `pack-deps` | 4 | a pack waits only on writers of its bytes | `cpu-tiled-matmul.md` |
| `core-lanes`, `core-shared` | 4 / pin fix | one lane a physical core for compute-bound tiles (panel-split / shared-pack) | `cpu-tiled-matmul.md` |
| `line-align` | 4 | frame arrays on cache lines | `cpu-tiled-matmul.md` |
| `panel-kc` | 4 | k-blocking inside a panel slice — the rule declines (it loses where it fires) | `cpu-tiled-matmul.md` |
| `unsigned-div` | 5 | `/` `%` by a positive constant unsigned where `bounds_proof` proves ≥ 0 (host and device) | `cpu-index-layout.md` |
| `move-nest` | 5 | move panel as a panel-digit loop nest | `cpu-index-layout.md` |
| `window-ssa` | 5 | FIR window accumulators as SSA vectors | `cpu-index-layout.md` |

Runtime arms (env): `MAPAL_PIN=0` (no pinning), `static` (the old per-process pin), `local` (per-task without the
cross-process lock), `claim` (per-process pin to CPUs locked in `/dev/shm`); `MAPAL_WIDTH_FENCE` (width fence).

### New facts / properties

- mapal-ir: `TileSite::distinct` / `coords` / `distinct_of` (`algo/distinct.rs`), `TileSite::row_reuse` /
  `sliding_runs` (moved from the backend's `reuse.rs`, now deleted), `CategoryIr::clock_epoch`, one-row stream groups
  (`algo/stream.rs`), `footprint_plan` of a whole fold's captured reads, `slot_byte_sources` (`access.rs`),
  `BoundsProof::dividend_range`, `algo/path_dag.rs` (path_plan acyclic: scalar components cut by stage, clock fences by
  topo position; `PathPlan::repair`).
- TargetProfile / Gpu: `Gpu::reg_alloc_unit`, `reg_cap`, `blocks_for_regs`, `DeviceCost::host_launch_ns`,
  `TargetProfile::smt`, `cores()`, `panel_kc`.
- Runtime (`mapal-rt`): `topo.rs` (sysfs topology, cores-first domain-major lane order, per-task pin with a per-process
  core map and a cross-process core lock), `mapal_par_core_lanes`, the width fence.
- Backend: `window_plan` / `WinTile` / `Kernel::window_cells`, `kgroup_fit`, `Stream::plan_regs`, `func/stream/lanes.rs`,
  `place::warm_sites` through `tile_plan_post` (a residence misprice fixed in step 2's review).

### Harness and reports

`benches/gpu/{comp_bench.py, max_legs.py, max_llm.py, mojo_bench.py, mojo/*.mojo, intent.py, evidence.py, regcap.py}`,
`benches/local/{matrix.py, mojo_report.py, mojo_delta.py, comp_run.sh (MOJO_LEGS), cpu_shapes.sh, cpu_numpy_mt.sh,
shapes_summary.py}`, `benches/{shapes/shapes_mojo.mojo, matmul/mojo_matmul.mojo, nn/nn_mojo.mojo}`. Evidence under
`benches/results/evidence/local-rtx-5080/`: `mojo.md`, `mojo-gaps.md`, `mojo-gap-fixes.md` (summary + end check), the
per-step documents in the rung table, and `mojo/`, `mojo-endcheck/`, per-step tables. OpenSpec changes
`mojo-competitor-legs`, `mojo-gap-fixes`. `docs/architecture/map.json` + the regenerated map pages.
`docs/components/runtime/suggestions.md` (+8 lines from the pin agent). Not touched: README, CLAUDE.md, the published
`matrix.json`.

## Results

End check (2026-11-30) against the first round (2026-11-29), same protocol; full tables in `mojo-gap-fixes.md` and
`mojo-endcheck/delta.md`:

| | before | after |
| --- | --- | --- |
| GPU vs the fastest Mojo / MAX leg (faster / no clear difference / slower) | 58 / 5 / 45 | 61 / 4 / 43 |
| GPU suite rule, every leg incl. Mojo | 27 / 41 / 52 | 32 / 43 / 45 |
| GPU suite rule, without Mojo | 45 / 40 / 35 | 48 / 43 / 29 |
| Mapal's own time, before ÷ after | — | faster 77, no clear change 40, slower 8 |
| Stencils vs Mojo (conv / fir / ewconvew / firew) | 1.48 / 1.06 / 1.73 / 1.77 | 0.40 / 0.39 / 0.65 / 0.83 |
| Step loops vs Mojo (decode / causal / prefill / gen) | 1.42 / 1.57 / 1.56 / 1.56 | 1.12 / 1.05 / 1.02 / 1.01 |
| CPU matmul vs Mojo (Mojo ÷ Mapal, 1024 / 2048 / 4096) | 0.35 / 0.55 / 0.49 | 0.44 / 0.68 / 0.82 |
| CPU 4-layer network 2048 vs Mojo | 0.68 | 1.03 (Mapal faster) |
| CPU transpose one thread vs Mojo | 0.68 | 1.07 (Mapal faster) |

Controlled per-step A/Bs (same session, ON vs OFF): stencils 2.2–3.6×; decode 1.24–1.27×; causal / prefill / gen
1.38–1.40× (`unit-numbers`); b32 decode 1.01–1.04× (`stream-regs`); b1 LLM decode 1.03–1.15× (`split-skip`); mm2048 1.25×
(`panel-split`); nn 512 1.28–1.40× (`pack-deps`); transpose 1.29× (`move-nest`); pinned vs unpinned matmul 1.25–1.53×.

## Decisions (the user's)

- 2026-11-29: run the handoff's test protocol exactly (memory `test-protocol-from-handoff`); Mapal at `PROBE_REPS=30`;
  every comparison judged by interval + Mann–Whitney.
- Publish the results page (done; the user shared it).
- Do fixes 1–5, measuring each step; keep split-KV in; parallelize where useful.
- `clock-fence` on by default (ew_4096 now reads its pre-timer inputs, 5× slower, like every competitor).

## Open

**For the user:**
- `MAPAL_PIN=claim` as default? Per-task pinning (the default now) gave back the memory-bound whole-machine gains the
  static pin had (Mojo ÷ Mapal: FIR 3.46 → 1.78, transpose 2.75 → 1.56, conv2d 2.07 → 1.17, sum 0.71 → 0.41); `claim`
  recovers them alone on the machine (claim ÷ default 0.58–0.71) and splits CPUs between concurrent processes by locks.
- Archive the raw output (`RAW_ALL=1 benches/gpu/archive_raw.sh …`, redact usernames / paths; appends
  `RAW-manifest.tsv`) — publishes to a GitHub release.
- Commit (the user's identity).

**Regressions to explain or fix** (end check, Mapal slower than before with the interval below 1):
- `pj_m16_n4096_k4096` 0.874 [0.859, 0.951]: the site table's tuned pick was reverted by its confirmation run (pairs
  1.003 / 0.793 / 1.358, median 1.003 → revert; the first round kept it at 0.929). The confirmation step's noise, not
  slower code — a confirmation-protocol fix (more pairs, or interleaving) is the lead.
- `pj_m128_n6144_k4096_tf32` 0.970, `llm_dec_b1_l8192_bf16` / `_bf16kv` 0.982 / 0.986, `pj_m1_n4096_k14336` 0.990,
  `llm_dec_b32_l2048_bf16w` 0.995: code changed (emitted text differs); not explained.
- `llm_dec_b32_l2048_f8w` 0.979: `distinct-price`'s remaining mixed rows (also `b8_l2048_bf16` 0.997); what separates
  L2048 from L8192 is open (`stream-regs.md`).

**Not built / partial:** row slices with a tile member (`lsm_32_8192`), the causal guard facts (tile_plan_post on a
guard arm comparing a lane index with a captured counter), a multi-row trip state's row folds on the device
(`host-issue.md`), a shared-memory staged window kernel (stencil kernels still 1.3–1.6× behind Mojo at equal L2 state),
TF32 piece walk / realized-rate properties / ticketed fixup (`mojo-gaps.md` root causes 5–8), lane-split order-free whole
folds and the ~1.6 µs DAG hops (CPU sum), the CPU 6×4 register tile, `llvm.assume` on slice bounds, huge-page alignment,
first-call cold placement on the CPU, a "free CPUs" property for pinning.

**Reconcile (supercharge `end`, not done this session):**
- `docs/components/{ir,backend-llvm,backend-nvptx,runtime}/IMPLEMENTATION.md` rows for the new facts, rungs and runtime
  symbols above (drift-check passes only because the new symbols have no rows yet); `ARCHITECTURE.md` / `STATUS.md`
  where a component's model changed (runtime pinning; path_plan's DAG guarantee).
- The 15 proposed CLAUDE.md facts-catalog rows (full text:
  `.claude/raw-evidence/local-rtx-5080/mojo-gap-fixes-endcheck/claude_md_rows.json`): `TileSite::distinct`,
  `row_reuse` / `sliding_runs`, `clock_epoch`, `window_fit`, `k-groups`, `path_plan` (DAG), `footprint_plan`,
  host-issue's `host_launch_ns`, `reg_alloc_unit` / `reg_cap`, one-row `stream_plan` groups, `stream-regs`,
  `slot_byte_sources`, `bounds_proof.dividend_range`, `TargetProfile::smt` / `cores` / `panel_kc`, the runtime topology /
  width fence. The user decides CLAUDE.md edits.
- `graphify` update (graph is from 2026-10-22); gbrain has no brain configured (skip capture).
- Drift check: 2 pre-existing dead rows only (`profile.rs:RungOff`, `func/mod.rs:checkpoint_injection`).

**Pre-existing, seen this session:** 6 failing tests in `benches/gpu/test_harness.py` (identical with HEAD's harness
files); topo_order hoists an inlined callee that reads only pre-t0 data before t0 (`path-dag` review; an inliner /
ordering change, the user's call); the readable Llama's CPU builds now emit the parallel form (their plans were cyclic
before and fell back to sequential).

## How to resume

```bash
cd /mnt/data/Personal/mapal
git status --short | wc -l                       # 198 expected before the user's commit
CARGO_BUILD_JOBS=12 nice -n 19 cargo build --release -p mapal-cli -p mapal-rt
CARGO_BUILD_JOBS=12 nice -n 19 cargo build --release -p mapal-backend-llvm --example emit
# tests (bounded; leave CPUs 0-7 for timing; never also pass --release to test_par.py)
CARGO_BUILD_JOBS=12 RUST_TEST_THREADS=12 nice -n 19 taskset -c 8-31,40-63 python3 benches/local/test_par.py --logs <dir> --workspace
# A/B one rung on the GPU (only the programs whose text moves), then time them ABBA
benches/local/gpu_changed.sh <out> --off <rung>
BENCH_LOCK=<lock> LADDER=1 LOCAL_GPU=<out> TORCH_PY=~/.cache/mapal/venv-torch-cu130/bin/python benches/local/gpu_run.sh <out>/bundle
# the whole round again (copy the scripts somewhere, set the lock path inside them)
S=.claude/raw-evidence/local-rtx-5080/mojo-gap-fixes-endcheck/scripts; bash $S/endcheck.sh
# reports from a round's files (bash, not zsh: the file lists must word-split)
bash -c 'python3 benches/local/matrix.py --out <dir> --skip "llm_kv[xn]_" rtx-5080=<files@commit,…>'
python3 benches/local/mojo_report.py <dir>/matrix.json <out.md> <out.json> <results files…>
python3 benches/local/mojo_delta.py <before mojo-gpu.json> <after mojo-gpu.json> <out.md> <out.json> --before <res…> --after <res…>
# CPU (PYTHON = the official NumPy wheel)
PYTHON=~/.cache/mapal/venv-mojo/bin/python CYCLES=31 bash benches/local/cpu_shapes.sh <dir>
PYTHON=~/.cache/mapal/venv-mojo/bin/python CYCLES=21 bash benches/local/cpu_numpy_mt.sh <dir>
```

## OpenSpec snapshot

| change | tasks | status |
| --- | --- | --- |
| `mojo-gap-fixes` | 7 / 9 | in progress (open: step 2's split-KV marked partial; archive after the user's review) |
| `mojo-competitor-legs` | 15 / 17 | in progress (open: raw archive, archive the change) |
| `optimize-ordered-smallm-gpu`, `benchmark-large-composed-gpu-workloads`, `eliminate-unmaterialized-gpu-allocations` | 6/7, 6/15, 12/15 | older, untouched |

## Lessons (process)

- Workflow agents can see the user's mid-turn messages: every brief must say status / ETA questions are for the main
  session.
- zsh does not word-split `$VAR` lists: run multi-file commands under `bash -c` (several report commands failed once).
- `benches/local/test_par.py` already passes `--release`; adding it again aborts the run.
- `rsync` is not installed: use `tar -cf - … | tar -xf -`.
- Parallel trees: fork from a known-stable state, keep a snapshot as the merge base, merge three-way per file
  (`merge_wt.py`), set count assertions from a test run, regenerate generated docs instead of resolving them.
- A static, per-process CPU pin breaks concurrent processes (test runners): placement belongs to the task.
