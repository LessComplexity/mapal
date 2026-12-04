# CPU tiled matmul: partition, pack, topology, affinity (cpu-track step 4, 2026-11-29)

Follows [`mojo-gaps.md`](mojo-gaps.md) "CPU matrix multiply and networks" (root causes 10–11). Threadripper 9970X
(32 cores, SMT 2, 1 MiB L2 a core, 4 CCDs of 32 MiB L3). Tables: [`cpu-tiled-matmul/`](cpu-tiled-matmul/); raw logs
and binaries under `.claude/raw-evidence/local-rtx-5080/cpu-tiled-matmul/` (not in git; `archive_raw.sh` not run:
it pushes).

## Result (protocol of record: `cpu_numpy_mt.sh`, CYCLES=21, Mojo legs in the same session)

Step 4's run (static pins); the run after `pin-task` is [below](#pin-task-pinning-is-the-tasks-placement-2026-11-30).

Mojo ÷ Mapal, each side at its better of 32 / 64 threads (Mojo's best is its pinned one-worker-a-core pool),
ratio of medians, 95 % bootstrap interval, Mann–Whitney p ([`numpy-mt-step4.md`](cpu-tiled-matmul/numpy-mt-step4.md)):

| workload | Mapal ms before (mojo.md) | Mapal ms now | Mojo ms | Mojo ÷ Mapal before | Mojo ÷ Mapal now |
| --- | ---: | ---: | ---: | ---: | --- |
| matmul 1024² | 0.829 | 0.622 | 0.292 | 0.35 | 0.47 [0.45, 0.50] |
| matmul 2048² | 3.688 | 2.851 | 2.009 | 0.55 | 0.70 [0.69, 0.71] |
| matmul 4096² | 35.547 | 20.758 | 17.388 | 0.49 | 0.84 [0.83, 0.84] |
| 2-layer 512 | – | 0.264 | 0.139 | 0.36 | 0.53 [0.49, 0.61] |
| 4-layer 512 | – | 0.477 | 0.266 | 0.36 | 0.56 [0.54, 0.58] |
| 2-layer 1024 | – | 1.120 | 0.574 | – | 0.51 [0.51, 0.53] |
| 4-layer 1024 | – | 2.217 | 1.315 | – | 0.59 [0.59, 0.61] |
| 2-layer 2048 | – | 5.077 | 4.753 | – | 0.94 [0.92, 0.94] |
| 4-layer 2048 | – | 9.576 | 10.089 | – | 1.05 [1.05, 1.07] (Mapal faster) |

NumPy (OpenBLAS) ÷ Mapal: 1.09–1.96, Mapal faster on every row. Value gate: every leg within 1e-5 of NumPy.

## What changed (each with its OFF arm)

| rung | what | OFF arm |
| --- | --- | --- |
| `panel-split` | A packed tile site (`b` row-invariant: `TileSite::row_reuse(B) = Invariant`) dispatched across lanes is cut along `b`'s column panels: the slice space is panel-major (`u = jt·rows + i`, quantum one register block, two pieces a lane); each slice packs the panels it consumes into its own thread's buffer (`mapal_rt_lane_buf`) in its prologue and runs the unchanged i-regions over its rows. No pack task, no shared packed buffer. Rule: `panels ≥ TargetProfile::cores()`. | `--gpu-off=panel-split` |
| `pack-deps` | A separate pack task (sites the split declines) waits only on the tasks writing the bytes it reads (`access_plan` writes against the new `slot_byte_sources`), not on every dependency of its tile task. | `--gpu-off=pack-deps` |
| `core-lanes` | A panel-split tile whose one-lane roofline is compute-bound registers `width = cores − 1` (review fix; the step had `cores`) — its lanes and the host one a physical core; `TargetProfile::smt`, new, from sysfs). The runtime cuts a width-`W` task's pieces for its `W` lanes. | `--gpu-off=core-lanes` |
| `pin-cores` → `pin-task` (runtime) | `mapal-rt` reads the topology (sysfs siblings, L3 `shared_cpu_list`, the process mask) when the pool is made; a lane runs on the `k`-th CPU of a cores-first, domain-major order (the host first) **only while it runs a task registered core-lanes** (`mapal_par_core_lanes`), its own mask back when it leaves the task (`topo.rs`; was: every lane pinned at pool creation, for life — [pin-task](#pin-task-pinning-is-the-tasks-placement-2026-11-30)). | `MAPAL_PIN=0`; `MAPAL_PIN=local` no cross-process core locks; `MAPAL_PIN=static` the step-4 pins (A/B only) |
| `core-shared` (pin-task) | The `core-lanes` rule on a shared-pack tile too (`b` packed once by its pack task): the same micro-kernel, the same one-lane roofline test — fires on mm1024, nn*_512, nn*_1024. | `--gpu-off=core-shared` |
| `line-align` | The parallel frame puts every bulk array on a cache line (`L1d.line_bytes`) and is allocated at that alignment. | `--gpu-off=line-align` |
| `panel-kc` | k-blocking inside a panel slice at `TargetProfile::panel_kc` (half a core's L2 ÷ one panel row): **default off** — it loses where it fires (below). | `--gpu-on=panel-kc` forces it |

## Intent vs realized (the evidence pass)

- Intent (data movement): each panel is packed by the lane that consumes it, at most twice over the grid (two pieces
  a lane at `panels ≥ cores`); `b` crosses L3 → L2 once a slice, not once a row block (2048², 32 lanes: 32 × 512 KiB
  against 128 × 16 MiB); no pack task, no frame pack field. Realized: the emitted registration is
  `mapal_par_task(.., n = 32 · 2048 units, quantum 4, oversub 2, width 32)` (2048², 64-lane profile; width 31 after the review's `core-lanes` fix), no
  `@task6_pack`; the asm of `@task6` keeps the micro-kernel (40 zmm FMAs, 10 broadcasts, one prefetch, as the
  row-major slice's) and calls `mapal_rt_lane_buf`; the frame has no pack field. Property test
  `crates/backends/llvm/tests/panel_split.rs`: 40 generated sites (`testgen/panels.rs`: ragged panels, row tails,
  offsets, transposed `a`, seeds, chained layers, f64) — the registration, the lane buffer, no pack task, the line-aligned
  frame, and the interpreter's bits at 1 / 2 / 4 lanes and two forced slice sizes that straddle panels; the OFF arms
  give the same bits; a forced `panel-kc` case past one k-block too.
- Timeline (`MAPAL_TRACE_SLICES=1`, new measurement tracer in `mapal-rt`): the cost the split leaves is the first,
  cold pass over `a` and `b` written by the generators on other CCDs — quarter-panel slices at 1024² run 185–410 µs
  in the first wave and 120–140 µs in the second; a warm second call (scratch probe, both operands just read) runs
  the split at **0.31 ms at 1024² and 2.08 ms at 2048² — Mojo's 0.293 / 2.03** — against the shared pack's 0.71 /
  3.62. Mojo times its fourth call, Mapal its first (the harness boundary note); the remaining gap at ≤ 2048 is that
  boundary plus the cold placement, not the kernel.
- Mixed result → missing fact: the split forced on at 16 / 8 panels (1024², 512) lost in the first call (0.86 vs 0.62,
  0.62 vs 0.30 ms): each panel packed by 4–8 slices from cold remote lines. The separating fact is panels per core
  (`TargetProfile::cores`, new `smt`): the rule admits `panels ≥ cores`; below it the shared pack with `pack-deps`
  runs.
- A dev-loop pitfall found and fixed in the method: emitting under `taskset` reads the dispatch profile of the CPUs the
  emitter may use (16 lanes under the build cores) — the emission must run unpinned, as the harness does.

## A/B (ABBA not yet in this run: 15 cycles, one process a sample; [`ab-step4.md`](cpu-tiled-matmul/ab-step4.md))

OFF ÷ ON at each arm's better thread count (> 1: ON faster). Equal-text rows are null by construction; on them this
run showed a 2–3 % bias toward the later arm (ON always ran first), so only effects beyond ±3 % are read.

| arm | mm1024 | mm2048 | mm4096 | nn2 512 | nn4 512 | nn2 1024 | nn4 1024 | nn2 2048 | nn4 2048 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all off + `MAPAL_PIN=0` | 1.27 | 1.28 | 1.72 | 1.49 | 1.54 | 1.39 | 1.36 | 1.42 | 1.53 |
| `MAPAL_PIN=0` | 1.14 | 1.37 | 1.33 | 1.23 | 1.15 | 1.22 | 1.17 | 1.54 | 1.52 |
| `panel-split` off | = | 1.21 | 1.49 | = | = | = | = | 1.44 | 1.42 |
| `pack-deps` off | 1.08 | = | = | 1.23 | 1.27 | 1.20 | 1.23 | = | = |
| `core-lanes` off (64 executors) | = | 1.21 | 1.22 | = | = | = | = | 1.17 | 1.21 |
| `line-align` off | null | null | null | null | null | null | null | null | null |

`=`: equal text. `core-lanes` at 32 executors is the pool (null by behaviour). `line-align` moves nothing on the
whole machine beyond the bias (its one-thread effect: [`cpu-index-layout.md`](cpu-index-layout.md)). All listed
ratios p < 0.02.

## Open

- `panel-kc` loses where it fires (4096², 32 lanes: 26.8 vs 20.8 ms whole-K panel): the KC nest's trio (its `a`
  packed per row block and k-block, partial sums parked in `out`) costs more than the whole-K panel's L2 misses. The
  realization's cost is not explained by asm yet; default off, the replay line is `open`. 4096² stays at 0.84× Mojo.
- First-call cold placement: the generators write `a` / `b` row ranges on every CCD; each panel slice then reads all
  of `a` and its panel of `b` across the fabric. Producer → consumer placement (which lane writes what the consumer
  reads) is not a fact yet.
- The register tile (`tile_i` 4 → 6, 24 accumulators) is not changed (2–3 % on one core, `tile_i` is shared by the
  conv and FIR rungs and the slice quantum).
- The loaded-core L3 bandwidth property is not added: with the split, a panel's slab stays in L2 where it fits (the
  L2 property decides), so no current rule needs it.
- The machine model (ADR-0050) has no panel-split schedule.

## Adversarial review (2026-11-29)

- **Correctness bug found and fixed: `pack-deps` could make the registration cyclic (the program hangs).** A pack
  waited on every task writing `b`'s storage class, including one that runs after the product: an in-place `Update`
  of `b` reading the product (`mut c <- b; c[7] <- y[3]`, 256² straight-line program) registered `pack → update →
  product → pack` (`14→6, 6→4, 4→14`); the ON binary hung (timeout), the OFF arm and the oracle agreed. Fix
  (`func/drive/parallel.rs::pack_writers`): only the tile task's transitive predecessors can make the bytes it reads,
  so the writers are taken among them. `testgen/panels.rs` now draws that update (`update`), and
  `tests/panel_split.rs` asserts every registration is acyclic and runs each binary under a deadline; against the
  pre-fix filter the test fails on its fourth draw ("cyclic registration").
- Test strengthened: the default face (FMA, free order — what the benchmarks compile) is now value-checked too (it
  had only the exact face); `MAPAL_PANEL_SEED` / `MAPAL_PANEL_CASES` draw other sets (seeds 7 and 201, 48 cases each,
  pass); the split site's registration is found by the task that takes the lane buffer (the `n == units` match took
  another task on a new draw — a test false positive, the emission was right: the site ran inline, `kind 0`).
- Re-measured (ABBA, 30 cycles, 64 threads, final-tree arms; [`review-ab.md`](cpu-tiled-matmul/review-ab.md)):
  `panel-split` mm2048 **1.25 [1.24, 1.28]** (step: 1.21); `pack-deps` nn2_512 **1.28 [1.21, 1.37]**, nn4_512
  **1.40 [1.34, 1.49]**; **mm1024 0.98 [0.89, 1.11] — the step's mm1024 `pack-deps` gain (1.08 [1.00, 1.22], before
  ABBA) does not reproduce**; equal-text rows null (0.96–1.05).
- `core-lanes` realizes 33 executors on 32 cores, not one a core: the fence admits lanes `0..W` **and the host**, and
  with `W = cores` lane 31 sits on entry 32 of the order — the host's core's sibling. Trace (mm2048,
  `MAPAL_TRACE_SLICES=1`): the panel task's slices ran on CPUs 0–31 and 32; core 0's two executors took 3.55 and
  3.60 ms for one piece each where a CCD-0 core ran four pieces in 4.0 ms. The run's tail is still the cold
  CCD-3 first slices (4.7–4.99 ms), so the cost of the doubled core is bounded by that. **Fixed: `W = cores − 1`**
  (the host counted as an executor; `func/drive/parallel.rs`). ABBA, 30 cycles, 64 threads, the same binaries with
  only the registered width changed ([`review-ab-width.md`](cpu-tiled-matmul/review-ab-width.md); `cores − 1` ÷
  `cores`, < 1: the fix faster): mm4096 **0.97 [0.95, 0.97]** p<0.001, mm2048 1.00 [0.98, 1.02], nn2_2048 1.00
  [0.99, 1.02], nn4_2048 1.00 [0.98, 1.01] — a win on the largest row, null elsewhere, no loser.
- Not addressed by the review: the replay lines of the CPU rungs carry no condition (`-`), so `rung_rules_replay`
  counts them without re-pricing the rule at the cited site (the GPU rungs' `win=` / `kg=` do); the pinning runtime
  pins every process to the same first CPUs of its mask (two concurrent Mapal processes, or a parallel test runner's
  binaries, share them; a library embedding `mapal-rt` has its calling thread pinned for life — fixed by `pin-task`,
  below); the GPU safety net
  (host-side pinning and the frame layout move every GPU program's host text or runtime) was not run.

## pin-task: pinning is the task's placement (2026-11-30)

**The bug.** `pin-cores` pinned every Mapal process's host and pool lanes, at pool creation, to the first CPUs of
its mask, so concurrent processes shared those CPUs for life. On the merged tree the full workspace test run failed
at llvm placement `cand_made_places_generated_prompt_heads`: its emulated runs (`MAPAL_PAR=2`) put every process's
two lanes on the order's first two CPUs, and four runs passed 600 s (`MAPAL_PIN=0`: 255 s).

**The fix.**

- Registration: the backend marks a core-lanes task with `mapal_par_core_lanes(h, idx)` after its `mapal_par_task`,
  declared only where emitted (every other module's text is byte-identical).
- Runtime (`mapal-rt` `topo.rs`): a lane is pinned only while it runs a marked task, to its slot of the order (the
  host entry 0, worker `ℓ` entry `ℓ + 1`), claimed in a process-wide core map (another pool's lane on a claimed slot
  takes the first free core; a slot past the cores holds nothing). It gets its own mask back when it leaves the
  task: a task that is not core-lanes, a park, the host's wait returning. Nothing else is pinned, and never the
  host's spine. The topology is read when the pool is made.
- `core-shared` (new rung, OFF `--gpu-off=core-shared`): the core-lanes rule on shared-pack tiles too.
- Arms: `MAPAL_PIN=0` pins nothing; `MAPAL_PIN=static` is step 4's pinning (A/B only); `MAPAL_PIN=claim` is a
  candidate (Open).

**Intent vs realized** (`MAPAL_TRACE_SLICES`, new fields `pin` = held CPU, `place` = µs the placement took):

- mm2048, 64 lanes: the panel task's 63 slices ran pinned on 32 distinct CPUs, 0–31 (`pin` = the executing CPU);
  every other task unpinned; placement 3–6 µs a lane (median), 25–54 µs max.
- Variants rejected on evidence:
  - **Topology read by the first hold.** Every lane of the task waited on the sysfs read: `place` 670–820 µs, mm2048
    3.6–3.8 ms against 2.85 static. Fixed by reading it at pool creation.
  - **Holding the CPU the OS woke the lane on** (no migration). nn4_2048's 32 panels a layer were read into 54
    (CCD, panel) pairs, against 37–38 on the slots (adjacent slices go to adjacent lanes, and the domain-major order
    keeps those in one L3 domain). Four layers 10.3 against 9.9 ms, so: the slots.
  - **"Unstacking"** a lane the OS woke onto another lane's CPU (move once, mask back, no pin). No effect: mm1024
    still had 11–21 stacked slice pairs. A stacked lane is queued behind the running one and cannot run its own
    placement.
  - **Keeping a hold while the worker sleeps.** Null: keep ÷ default 0.98–1.06, every interval spanning 1
    ([`pin-task-keep-ab.md`](cpu-tiled-matmul/pin-task-keep-ab.md)).

**Tests.** `benches/local/test_par.py -p mapal-rt -p mapal-backend-llvm` (six binaries at once,
`RUST_TEST_THREADS=12`, the default arm, no `MAPAL_PIN`): 72 binaries, 612 tests, 0 failed, wall 2136 s. The
placement binary took 417 s; `cand_made_places_generated_prompt_heads` ok.

New tests:

- `mapal-rt/tests/pin_task.rs`: two pooled programs running at once. No slice outside the core-lanes task runs
  pinned; that task's lanes sit on distinct cores in each run; the host after each wait, and every thread once the
  pool sleeps, has its mask back. Negative control: on `static` the plain tasks run pinned on CPUs both programs
  share. On `claim`: disjoint CPUs.
- `topo` unit tests.
- `panel_split.rs`: marks only on packed tile tasks; the `core-lanes` / `core-shared` OFF arms; a fixed panel-split
  and a fixed shared-pack core-lanes site, values against the interpreter at 1 / 2 / 4 lanes, pinned and with
  `MAPAL_PIN=0`.

**A/B** (same session, ABBA, 21 cycles, best of 32 / 64; arm ÷ default, > 1 = the default faster;
[`pin-task-ab.md`](cpu-tiled-matmul/pin-task-ab.md)):

| row | `MAPAL_PIN=0` | `static` (step 4) | `core-shared` off |
| --- | --- | --- | --- |
| mm1024 | 1.25 [1.17, 1.33] p<0.001 | 1.04 [0.95, 1.07] null | 1.13 [1.03, 1.19] p=0.002 |
| mm2048 | 1.37 [1.34, 1.46] p<0.001 | 0.97 [0.96, 1.00] p=0.008 | = |
| mm4096 | 1.37 [1.36, 1.41] p<0.001 | 0.99 [0.98, 1.00] null | = |
| 2-layer 512 | 0.96 [0.85, 1.02] null | **0.74 [0.67, 0.78] p<0.001** | 0.94 [0.85, 1.03] null |
| 4-layer 512 | 1.12 [1.01, 1.25] p=0.002 | **0.88 [0.79, 0.92] p<0.001** | 1.07 [0.97, 1.22] null |
| 2-layer 1024 | 1.15 [1.11, 1.21] p<0.001 | 0.94 [0.89, 1.00] p=0.005 | 1.20 [1.12, 1.25] p<0.001 |
| 4-layer 1024 | 1.16 [1.12, 1.21] p<0.001 | 1.04 [0.99, 1.06] null | 1.15 [1.09, 1.22] p<0.001 |
| 2-layer 2048 | 1.44 [1.40, 1.52] p<0.001 | 0.99 [0.98, 1.00] null | = |
| 4-layer 2048 | 1.53 [1.49, 1.57] p<0.001 | 0.98 [0.98, 0.99] p<0.001 | = |

`=`: equal text (null by construction, measured 0.99–1.01).

**Protocol of record** (`cpu_numpy_mt.sh`, CYCLES=21; [`numpy-mt-pin-task.md`](cpu-tiled-matmul/numpy-mt-pin-task.md),
gate: every leg within 1e-3 of NumPy, max rel 0). Mojo ÷ Mapal, each at its better thread count:

| workload | Mapal ms | step 4 | now |
| --- | ---: | --- | --- |
| matmul 1024² | 0.643 | 0.47 [0.45, 0.50] | 0.45 [0.42, 0.46] |
| matmul 2048² | 2.952 | 0.70 [0.69, 0.71] | 0.68 [0.68, 0.69] |
| matmul 4096² | 21.296 | 0.84 [0.83, 0.84] | 0.81 [0.81, 0.82] |
| 2-layer 512 | 0.331 | 0.53 [0.49, 0.61] | 0.46 [0.43, 0.49] |
| 4-layer 512 | 0.526 | 0.56 [0.54, 0.58] | 0.51 [0.46, 0.54] |
| 2-layer 1024 | 1.230 | 0.51 [0.51, 0.53] | 0.47 [0.46, 0.49] |
| 4-layer 1024 | 2.172 | 0.59 [0.59, 0.61] | 0.61 [0.58, 0.62] |
| 2-layer 2048 | 5.213 | 0.94 [0.92, 0.94] | 0.91 [0.91, 0.92] |
| 4-layer 2048 | 9.773 | 1.05 [1.05, 1.07] | 1.03 [1.02, 1.04] (Mapal faster) |

Mojo's own times did not move (mm1024 0.289 against 0.292 ms, mm2048 2.007 against 2.009). The rows within 2–4 %
of step 4 are within the cross-session drift step 5 recorded; the A/B above is the same-session comparison. NumPy ÷
Mapal 1.06–1.73, Mapal faster on every row.

**Safety net** (`cpu_shapes.sh`, CYCLES=31;
[`shapes-pin-task.md`](cpu-index-layout/shapes-pin-task.md)): the one-thread legs are unchanged (pinned by the
harness). The whole-machine rows lost step 4's pins, because none of their tasks is core-lanes. Same-session ABBA,
31 cycles, 64 lanes ([`pin-task-shapes-ab.md`](cpu-tiled-matmul/pin-task-shapes-ab.md)), static ÷ default:

- FIR 0.61 [0.53, 0.70], sum 0.67 [0.60, 0.76], transpose 0.66 [0.56, 0.72], all p<0.001;
- conv2d, saxpy and gather null;
- `MAPAL_PIN=0` ÷ default null on all six (equal behaviour).

Whole machine against Mojo, now (step 5): FIR 1.63 (3.46), transpose 1.57 (2.75), sum 0.38 (0.71), conv2d 1.07
(2.07), gather 1.85 (1.93), saxpy 0.96 (0.81).

**Decisions.**

- `pin-task` replaces `pin-cores` as the default: it removes the cross-process pile-up (the test run and
  `pin_task.rs`) and keeps the core-lanes rows' gains over OFF. On mm2048 and nn4_2048 it is within 2–3 % of
  static.
- `core-shared` on. Its usage difference: mm1024's whole-pool shared-pack tile, unpinned at 64 lanes, ran on 48–60
  CPUs with 8–23 slice pairs time-sharing a CPU (a mass wake stacking lanes), its slowest slice 450–529 µs against
  192–235 µs with every lane on its own CPU. Realized with `core-shared` (three traces each): the tile's 128 slices
  ran pinned on 31–32 CPUs, one a core, with 0 stacked pairs, slowest slice 218–247 µs, span 496–597 µs. Off: 256
  slices on 47–59 CPUs, 2–10 stacked pairs, slowest 239–448 µs, span 573–704 µs.

## Open (pin-task)

- **Sub-millisecond programs and whole-machine memory-bound shapes lose step 4's pins**: 2-layer 512 0.74,
  4-layer 512 0.88; FIR / sum / transpose 0.61–0.67 of the default. Their tasks run unpinned, and a mass wake stacks
  lanes. The first core-lanes task also pays each lane's move to its slot (`place` up to 48 µs in nn2_512's first
  layer), and a layer boundary takes 24–56 µs against 12–20 static. Only a mask set before the wake prevents the
  stacking, which means a pin held across the park: the hazard this fix removes for programs sharing the machine.
- **Candidate: `MAPAL_PIN=claim`** (an arm, not the default). Step 4's pins, but each on a CPU the process claims
  across processes with a non-blocking `flock` on one lock file a CPU (`/dev/shm`, released by the kernel when the
  process ends). Alone on the machine (ABBA, 64 lanes, [`pin-task-claim-ab.md`](cpu-tiled-matmul/pin-task-claim-ab.md)),
  claim ÷ default (static in brackets):

  | row | claim | static |
  | --- | --- | --- |
  | FIR | 0.58 [0.50, 0.68] | 0.50 |
  | sum | 0.71 [0.59, 0.95] | 0.63 |
  | transpose | 0.66 [0.60, 0.74] | 0.63 |
  | 2-layer 512 | 0.82 [0.76, 0.92] | 0.73 |
  | 2-layer 1024 | 0.91 [0.88, 0.99] | 0.89 |
  | the rest | null | |

  Two concurrent programs get disjoint CPUs (`pin_task.rs`). The placement test binary alone passes on both arms
  (claim 263 s, default 270 s). Not adopted: it makes pinning a process decision
  again (an embedding library's calling thread pinned for life; an idle long-lived process keeps its CPUs), which
  this fix's design excludes by default. Its remaining gap to static (FIR, sum, 2-layer 512) is not explained yet;
  the pool-start claims are the first candidate.
- ~~Concurrent core-lanes tasks of two processes still share slot CPUs while both run~~ — closed by the review's
  cross-process core locks ([below](#review-of-pin-task-2026-11-30)).
- A machine without SMT: `core-lanes` declines (`cores = lanes`), so nothing is pinned there now (step 4 pinned
  every lane). Not measured.
- GPU programs' host lanes are no longer pinned (no core-lanes task on a GPU profile), which is their runtime before
  step 4. The GPU safety net was not run.

## Review of pin-task (2026-11-30)

**Found and fixed** (`mapal-rt`):

- **The host stayed pinned after a host-pinned core-lanes task.** `mapal_par_run_pinned` placed the host for a
  core-lanes task but never released it, so the spine ran on the held CPU until its next wait. The same applied to a
  one-slice core-lanes task the completion ran inline. It now releases when the task returns. No benchmark row
  takes this path: no marked task is host-pinned in the nine `.ll` files.
- **Concurrent processes' core-lanes tasks shared the order's first cores.** Within a process, holds claimed
  distinct cores. Across processes, each one's tile tasks took the same slot CPUs while both ran (a parallel test
  runner's matmul programs). Now each physical core has a lock file (`/dev/shm/mapal-core-<key>.lock`, `key` the
  core's first sibling, the same in every process). A hold takes a non-blocking `flock` on it for its length: the
  slot's core first, else the next free core of the order, else none (the lane runs unpinned). The kernel drops a
  process's locks when it exits. OFF arm: `MAPAL_PIN=local`, the pre-review behaviour.
- **Small fixes:**
  - A thread that ends while holding (unwound out of its wait) gives its core claim and lock back (a `Drop` on the
    thread-local).
  - A saved mask the kernel refuses at release falls back to every CPU, so the thread is never left on the held CPU.
  - `trace.rs` called `sched_getcpu` unconditionally, so non-Linux builds failed to link. It is now Linux-only (-1
    elsewhere).

**Tests.** `pin_task.rs` adds:

- a host-pinned core-lanes task in each run, checking the host's mask right after `mapal_par_run_pinned`. This
  check fails on the unfixed runtime;
- per-slice `CLOCK_MONOTONIC` windows. The two programs' held core-lanes slices that overlap in time must sit on
  distinct physical cores;
- a negative control: under `local`, the two programs share cores at the same time;
- tolerance for another process holding every core. Under parallel test load a core-lanes slice may run on its
  own mask instead of a single CPU, but never on a partial one.

New `topo` unit test: a core held elsewhere is skipped and left unclaimed. `pin_task` passed 3 runs in a row.

The full suite under `test_par.py -p mapal-rt -p mapal-backend-llvm` (6 binaries at once, `RUST_TEST_THREADS=12`,
default arm) passed: 72 binaries, 613 tests, 0 failed, wall 1955 s (2136 s before the review). The placement binary
took 356 s (417 s before) and `cand_made_places_generated_prompt_heads` passed. `panel_split` took 349 s (277 s
before; alone on a shared machine, 579 s), so it is noisy and its time is not a finding.

**A/B** (ABBA, bench + box locks; raw: `.claude/raw-evidence/local-rtx-5080/pin-task/review/`;
[`pin-task-review-ab.md`](cpu-tiled-matmul/pin-task-review-ab.md)):

- **The release fix, 64 lanes, 15 cycles** (arm ÷ default):
  - `MAPAL_PIN=0`: mm2048 1.37 [1.26, 1.55], mm4096 1.39 [1.36, 1.42], nn4_2048 1.56 [1.44, 1.72];
  - static: mm2048 0.94 [0.91, 0.97], mm4096 and nn4_2048 null;
  - nn2_512: off null, static 0.75 [0.69, 0.83].

  The core-lanes gains over OFF hold. The gap to static is the same open item as before.
- **Cross-process locks, alone, 64 lanes, 15 cycles**, local ÷ default: mm2048 0.98 [0.95, 1.01], nn4_2048 0.99
  [0.95, 1.01], nn2_512 0.99 [0.89, 1.10]. All null: the locks cost nothing measurable.
- **Two copies running at once, 16 lanes each, 11 cycles** (both processes' samples):

  | row | local ÷ default | `MAPAL_PIN=0` ÷ default |
  | --- | --- | --- |
  | mm2048 | 2.12 [1.92, 2.24] | 1.40 [1.36, 1.45] |
  | mm4096 | 1.96 [1.92, 1.98] | 1.41 [1.39, 1.46] |
  | nn4_2048 | 1.94 [1.88, 1.99] | 1.45 [1.40, 1.59] |

  Without the locks, both programs' tile tasks sit on the same 16 cores, two threads to a CPU with 16 cores idle.
  With them, each program holds its own 16 cores.
- **Two copies at 32 lanes each** (every CPU busy): local ÷ default mm4096 0.97 [0.92, 0.99] p=0.009 and nn4_2048
  null; off null on both. The first program holds every core and the second runs unpinned. Its tile tasks then
  share the cores' FMA units with the first program either way: two threads to a core, by SMT under the locks or by
  time-slicing without them. So the total is the same.

**Still open after the review:** the memory-bound and sub-millisecond rows' loss to static, the `claim` decision,
machines without SMT, and the GPU safety net, as listed above.

