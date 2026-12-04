# Per-task CPU placement (2026-12-04)

Threadripper 9970X (32 cores, SMT 2, four 32 MiB L3 domains of 8 cores), alone on the machine (the user's desktop
idle; no GPU work). Replaces the global `MAPAL_PIN` mode as the default and closes `mojo-gap-backlog` d6 / d7.
Raw output: `.claude/raw-evidence/local-rtx-5080/per-task-placement/` (not in git). Design:
[ADR-0054](../../../../docs/decisions/ADR-0054-per-task-cpu-placement.md).

## 1. The fact (written before the rule)

**Question.** Pinning every lane for life (`claim` / `static`) took 0.58–0.71 of the per-task default's time on FIR,
transpose, conv2d and sum, but slowed whole-machine saxpy (backlog d6). What separates them?

**Instruments.** `MAPAL_TRACE_SLICES` (each slice's CPU, start, end; now also the host-run tasks' slices and the
CPU the pool was made on); a `perf_event_open` counter (no `perf` on this box:
`.claude/sprints/open-work/per-task-placement/pcount.c`) for the Zen 5 data-cache fills by source (PMCx044:
own L2, own CCX, **another CCX's cache** = a cross-domain fill, DRAM); `taskset` confinements; the analyzer
`tr.py` (span, CPUs, L3 domains, stacked pairs = two slices of the task on one CPU at once, SMT pairs, the
share of the task's elements whose same-index producer element was written in the slice's own domain).

**Finding 1 — where a narrow task's bytes live, not the CPU it is pinned to.** saxpy, transpose and conv2d time a
width-7 task (7 lanes and the host: one domain's cores), bandwidth-bound, 8–12 MB working set (under one 32 MB L3).
The whole process confined to one domain (`taskset -c 8-15,40-47`, 8 lanes) against the 64-lane default, 15
interleaved runs ([raw `dommask/`]):

| row | one domain, lanes pinned | one domain, lanes free in it | whole machine (default) | free ÷ pinned |
| --- | ---: | ---: | ---: | --- |
| saxpy | 0.0369 | 0.0377 | 0.1189 | 1.02 [0.93, 1.29] null |
| transpose | 0.1173 | 0.1195 | 0.2396 | 1.02 [0.82, 1.30] null |
| conv2d | 0.0342 | 0.0318 | 0.1507 | 0.93 [0.86, 1.28] null |
| sum | 0.0356 | 0.0368 | 0.0734 | 1.03 [0.98, 1.13] null |

One domain is 2.0–4.4× faster than the default; pinning each lane to a CPU inside it adds nothing. The
counters say why: the default's saxpy fills 133–184 k lines (9–12 MB, its whole working set) from **another
CCX's cache**; with its lanes, its producers and its frame in one domain, 3.6–4.6 k ([raw `fills/`]).

**Finding 2 — the static / claim order puts the lanes in domain 0; the frame's first touch is wherever the process
started.** `static` / `claim` pin lane `ℓ` to entry `ℓ + 1` of a domain-major order that starts at CPU 0. The frame
(`mapal_rt_alloc`'s `reside`) is faulted by the host *before* the pool exists, on whatever CPU `exec` put it. claim's
saxpy is bimodal for exactly that reason: pool made on CPU 0 / 3 (domain 0) → 5–80 k cross-CCX fills, 0.066–0.089
ms; on CPU 12 / 17 → 159–173 k, 0.14–0.17 ms. That is d6's "saxpy regressed under pinning": its earlier probe
(`taskset` to CPUs 8–31,40–63: 0.048 against 0.161 ms) moved the frame *and* the lanes into one domain together; the
desktop's load on domain 0 (CPUs 1–4 at 2.5–4.8 % busy over 5 s today) is not what separated them.

**Finding 3 — the scheduler pulls the host to the preferred cores.** `amd-pstate` ranks cores
(`acpi_cppc/highest_perf`, prefcore enabled): CPUs 1 / 3 rank 241, domain 0's cores 211–241, domains 1 and 3 166. A
lone busy thread (the host's spine, and the desktop) is pulled there. Anchoring the order at the domain the pool was
made in (prototype `aclaim`) put sum's producers in domain 1–3 while the host ran its fold on domain 0 in 12 / 12
runs: 9 / 12 slow (0.12 against 0.036 ms) — the three fast ones were the runs whose pool was made in domain 0
([raw `trace-reduce2/`]). The order must start at the domain the host's spine runs in: the one holding the
highest-ranked cores.

**Finding 4 — a task wider than a domain needs one lane a CPU.** FIR's timed task is 42 lanes (compute-bound: 64
taps). Unpinned, a mass wake puts its 64 slices on 24–38 CPUs (stacked pairs 0–3, the waker's domain crowded);
masked per domain (prototype `domain`) on 13–40; pinned one lane a CPU (claim) on 41–43 CPUs, 0 stacked. claim ÷ old
default 0.54–0.63, domain masks 0.66–0.94 ([raw `trace-domain/`, `probe-domain/`]).

**Finding 5 — a bandwidth-bound task larger than a domain's L3 wants every domain's fabric link.** saxpy at 4 M
(48 MB, width 15) and 1 M (12 MB, width 7), 15 interleaved runs each ([raw `spread/`]): lanes spread over four
domains ÷ confined to one or two: 0.90 [0.83, 0.96] at 48 MB, 2.92 [2.51, 3.62] at 12 MB.

**The fact.** A task's time on this machine is set by (a) whether its lanes run in the L3 domain that holds its
bytes — its producers' and its frame's — and whether the host, which runs where the scheduler's core ranking puts
it, reads from there; (b) for a task wider than a domain, whether each lane has its own CPU when it is woken; (c) for
a bandwidth-bound task larger than one domain's L3, how many domains' links it uses. saxpy and FIR / transpose /
conv2d / sum were never separated by pinning as such: static and claim happened to satisfy (a) for the programs
whose host and frame landed in domain 0 and not for the others, and satisfied (b) for all.

**The rule that follows.** Lanes keep a home CPU each (no stacking, no migration per task), on an order that starts
at the domain of the highest-ranked cores (where the host runs), the frame faulted there too; a bandwidth-bound
task whose bytes exceed that domain's L3 spreads its lanes over the domains instead; the cross-process core locks
partition the homes; nothing moves for a task too short to pay a move. Prototype `pclaim` (homes + preferred anchor +
first touch in the anchor), ABBA, 11 cycles, 64 lanes, ÷ the old per-task default ([raw `probe-pclaim/`]):

| row | claim | anchored at the pool's domain (`aclaim`) | **anchored at the ranked domain (`pclaim`)** |
| --- | --- | --- | --- |
| saxpy | 1.46 [0.42, 1.63] null | 0.45 [0.32, 0.50] | **0.30 [0.25, 0.37]** |
| FIR | 0.54 [0.44, 0.68] | 0.63 [0.50, 0.81] | **0.60 [0.47, 0.75]** |
| transpose | 0.78 [0.59, 0.91] | 0.57 [0.45, 0.73] | **0.58 [0.43, 0.66]** |
| conv2d | 0.99 null | 0.46 [0.36, 0.98] | **0.42 [0.30, 0.61]** |
| sum | 0.67 [0.50, 0.78] | 1.75 [0.49, 1.98] null | **0.51 [0.39, 0.58]** |
| gather | 0.99 null | 0.89 [0.69, 0.99] | **0.93 [0.72, 1.00]** |

## 2. The rule as built (ADR-0054)

| piece | where | what |
| --- | --- | --- |
| descriptor | `crates/backends/llvm/src/func/drive.rs` `task_desc` / `task_bytes`, emitted in `func/drive/parallel.rs` | `mapal_par_place(h, idx, ns, bytes, flags)` for every split task the roofline estimates: `ns` the width rule's serial estimate, `bytes` the working set (`TileSite::distinct_whole`, or each `footprint_plan` read edge's `Edge::distinct` — a mapal-ir query over `distinct_of` — + the output; or the `residence_plan` working set of the output, whichever is larger), bit 0 compute-bound (flops at the lane's FMA rate past the distinct bytes at its stream rate; §7). Rung `place-desc` (`--gpu-off=place-desc`). `mapal_par_core_lanes` unchanged (bit 1). |
| machine | `crates/mapal-rt/src/topo.rs` `read_cpus`, `ranked`, `place_order`, `lock_key` / `unlock_key` | rank = `cpu_capacity` then `acpi_cppc/highest_perf`; domains by best rank, cores by rank, cores first; L3 bytes a domain; the memory nodes the CPUs span (`Order::nodes`, §7); per-core locks refcounted in the process |
| homes, per-task lanes, grace | `crates/mapal-rt/src/place.rs` `assign`, `spread_perm`, `spreads`, `pays_move`, `PlaceState::{new, start, enter, parking, idle}`, `first_touch` | homes claimed with the pool, a worker on its home core's CPUs from its start; prefix or spread lanes per task (seed: `run.rs`; fence: `Pool::may_take`); a lost home re-taken, or moved for a task whose share pays two migrations (the pool's own measured migration, `migrate_ns`, §7); 20 ms idle gives the lock back; the frame's first touch in the anchor domain on a one-node process (`touch_cpus`, §7) |
| load view | `crates/mapal-rt/src/load.rs` | `/proc/stat` window from the pool's start, read by a parking lane when 250 ms old, own lanes' thread CPU time subtracted; ≥ 50 % other work: not a home |
| arms | `MAPAL_PIN=task` / `local` / `static` / `claim` / `0`; `MAPAL_PLACE_{SPREAD=0\|force, TOUCH=0, LOAD=0, MASK=cpu, ANCHOR=first}` | measurement only |

**Tests.** `mapal-rt` unit tests (`place_tests.rs`: this box's ranked order and homes, a hybrid P/E part, one uniform
domain, held cores and busy CPUs skipped, spread interleaving, the spread and move rules, the load view's arithmetic;
`topo_tests.rs`); `crates/mapal-rt/tests/pin_task.rs` `default_homes_partition_cores_across_programs` (two processes:
every worker on one home core for every plain slice, the two programs' homes in use at once on distinct cores, the
host never left narrowed, every home lock free past the grace) beside the `task` / `local` / `claim` / `static`
checks; `crates/backends/llvm/tests/task_place.rs` (generated map chains and window programs and a saxpy ladder: 189
descriptors, 42 compute-bound — each after its split registration, `ns > 0`, bytes ≥ its outputs, the OFF arm the
same text without them; values bit-equal to the interpreter under the default, forced spread, `task`, `0` and two
lanes).

## 3. Realized

One-CPU against core masks (ABBA, 15 cycles, ÷ core masks): saxpy 0.92 [0.63, 1.14], FIR 1.22 [1.00, 1.38], transpose
1.00, conv2d 0.92, sum 1.02, gather 0.99 — null; core masks kept (a lane whose CPU the host or other work takes runs
on the sibling). Spread on the 48 MB saxpy (ABBA, 21 cycles): no spread ÷ spread 1.09 [1.03, 1.18]; the old default ÷
the new on it 0.96 [0.91, 1.00] (null) and on the 12 MB one 2.59 [1.79, 3.19] ([raw `probe-spread2/`]).

**Intent vs realized** (the final build, 6 runs a row, `MAPAL_TRACE_SLICES` + the fill counters, [raw `realized/`]):

| row | intent | realized, default | realized, old default (`task`) |
| --- | --- | --- | --- |
| saxpy (width 7, 12 MB) | its lanes, producers and frame in the ranked domain; no move | domain 0 in 5 / 6 runs (one spilled a lane), affinity 1.00 in 5 / 6, cross-CCX fills 1.5–5.5 k (one 27 k), lane placement ≤ 2.7 µs, span median 51 µs | 4 domains, affinity 0.29–0.66, fills 76–198 k, span 95 µs |
| FIR (width 42, compute) | one lane a CPU at wake, cores first | 32–41 CPUs, 0 stacked pairs in 6 / 6, span 111 µs [102, 118] | 20–35 CPUs, 0–2 stacked, span 143 µs [128, 199] |
| transpose (width 7) | as saxpy | domain 0 in 3 / 6, affinity 0.92–1.00, fills 29–56 k, span 109 µs | affinity 0.35–0.64, fills 51–111 k, span 283 µs |
| sum (host fold) | its producers in the domain the host runs in | fold in domain 0 in 5 / 6 (the sixth: the host not yet pulled there), fills 2–5 k (70 k), span 37 µs | fills 47–97 k, span 88 µs |
| two processes | homes on distinct cores; the host never narrowed; locks free after the grace | `pin_task.rs` `default_homes_partition_cores_across_programs`: passes | — |

## 4. Protocol results (same session, quiet machine)

**Value gates first.** Both protocol scripts' gates passed (every leg agrees with Mapal's one-thread values; the
whole-machine legs byte-equal); every placement arm (`default`, `task`, `claim`, `0`) at 32 and 64 lanes printed the
one-lane values byte for byte on all 15 binaries ([raw `round/gate.txt`]: no line).

**The arms, ABBA on the protocol's own binaries** (one process a sample, the arm order alternating; ratio of medians
arm ÷ new default, 95 % bootstrap interval, Mann–Whitney p; > 1 = the new default faster;
[raw `round/ab-shapes/ab.md`, `round/ab-mt/ab.md`]):

| row (lanes) | old default `task` | `claim` | `0` |
| --- | --- | --- | --- |
| saxpy (64) | **2.80** [2.56, 3.11] | **4.36** [3.26, 4.90] | **2.77** [2.52, 3.09] |
| FIR (64) | **1.36** [1.19, 1.73] | 1.11 [0.96, 1.24] null | **1.45** [1.28, 1.84] |
| transpose (64) | **2.01** [1.85, 2.21] | **1.49** [1.24, 1.61] | **1.87** [1.77, 1.99] |
| conv2d (64) | **2.11** [1.84, 2.46] | **2.67** [2.38, 3.02] | **1.99** [1.72, 2.47] |
| sum (64) | **1.99** [1.71, 2.50] | **1.72** [1.42, 1.81] | **1.89** [1.65, 2.06] |
| gather (64) | 1.04 [0.98, 1.15] null | 1.00 null | 1.02 [0.98, 1.14] null |
| matmul 1024² (best of 32 / 64) | **1.42** [1.34, 1.53] | **1.16** [1.11, 1.22] | **1.28** [1.21, 1.46] |
| matmul 2048² | **1.12** [1.10, 1.15] | 1.02 [0.98, 1.04] null | **1.42** [1.38, 1.54] |
| matmul 4096² | 1.00 [0.99, 1.01] null | 0.99 [0.98, 1.00] p = 0.040 (re-run, 21 cycles: 0.99 [0.99, 1.00] p = 0.148, null) | **1.40** [1.38, 1.43] |
| 2-layer 512 | **2.66** [2.48, 2.80] | 1.06 [0.99, 1.10] null | **1.35** [1.26, 1.46] |
| 4-layer 512 | **1.89** [1.79, 2.03] | 1.05 [0.98, 1.10] null | **1.34** [1.20, 1.43] |
| 2-layer 1024 | **1.26** [1.17, 1.29] | **1.14** [1.03, 1.19] | **1.31** [1.23, 1.35] |
| 4-layer 1024 | **1.09** [1.07, 1.12] | **1.08** [1.05, 1.12] | **1.15** [1.13, 1.17] |
| 2-layer 2048 | **1.07** [1.05, 1.09] | 1.01 null | **1.48** [1.44, 1.57] |
| 4-layer 2048 | **1.04** [1.03, 1.05] | 1.00 null | **1.55** [1.52, 1.65] |

The new default wins or ties on every row against every arm — the saxpy-like rows (saxpy, conv2d, transpose) and the
FIR-like (FIR, sum, the networks) alike. What explains each decisive difference is §1 / §3: the narrow rows' bytes in
one domain (cross-CCX fills down 2× on transpose, 20–60× on saxpy and sum), FIR's lanes one a CPU (0 stacked), the networks' and matmul's small layers
woken on their homes with no per-task move (`task` holds each core-lanes lane per task: `place` up to 48 µs a layer,
cpu-tiled-matmul "Open"). gather's timed task carries no descriptor (a data-dependent read: no `cell_plan` estimate)
and reads `x` at random: null on every arm.

**Protocol of record** (`cpu_shapes.sh`, 31 cycles; `cpu_numpy_mt.sh`, 21 cycles; [raw `round/shapes/summary.md`,
`round/mt/summary.md`]). Whole machine, Mojo ÷ Mapal now (the pin-task default's, from the 2026-11-30 handoff, in
brackets): FIR **3.07** (1.63), transpose **3.38** (1.57), conv2d **2.60** (1.07), saxpy **2.54** (0.96), sum **0.80**
(0.38), gather 1.47 (1.85; Mojo's own gather is 0.5655 ms here, Mapal 0.2869 against 0.2799 in the arm A/B: not a
Mapal change). Matmul / networks, Mojo ÷ Mapal (Mojo's best, its pinned pool): 1024² 0.51, 2048² 0.70, 4096² 0.83,
2-layer 512 0.52, 4-layer 512 0.54, 2-layer 1024 0.49, 4-layer 1024 0.54, 2-layer 2048 0.92, 4-layer 2048 1.04 — the
remaining gaps are the register tile and `panel-kc` (backlog d2, d8), not placement; NumPy ÷ Mapal 1.08–1.78, Mapal
faster on every row.

## 5. The parallel-load check

`benches/local/test_par.py --logs … -p mapal-rt -p mapal-backend-llvm` under the brief's wrapper
(`systemd-run … nice -n 19 taskset -c 8-31,40-63`, `CARGO_BUILD_JOBS=24 RUST_TEST_THREADS=24`): 76 binaries, 654
tests passed, wall 2387 s (the thermal guard held binaries 3554 s), **no timeout**; the placement test that the static
pins pushed past 600 s ran 430 s. One binary failed: `sme_rung`'s byte-identity of the hand-measured `apple-m4-sme`
profile against `apple-m` (the descriptor appeared on a profile whose dispatch fact is not per lane). Fixed — a
descriptor needs the width rule's own per-lane fact (`lanes ≥ 2`), so a hand-measured profile's text is what it was —
and `sme_rung` + `task_place` re-run: pass. The full run was not repeated after that one-line gate.

## 6. Open

- **The load view is not measured live.** Today's busiest CPUs (1–4, the desktop) sit at 2.5–4.8 %, far under the
  50 % that takes a CPU out of the homes, and a sub-second benchmark process never reaches its first 250 ms window;
  the view is unit-tested only. A long-running program beside a CPU hog is the experiment.
- **The host is not placed.** In 1 / 6 sum runs the host ran its fold before the scheduler pulled it into the ranked
  domain (70 k cross-CCX fills, 109 µs against 37). A host-run task with bulk reads could move the host into the
  anchor domain for its length — needs a descriptor on `Seq` tasks (none estimated today).
- **Producer → consumer affinity is by construction, not tracked.** Narrow chains share the ranked domain because
  every narrow task is a prefix of the same order; a narrow consumer of a whole-pool producer reads 3/4 of its bytes
  remotely. Not seen in the suite; the dependency edges already registered are where the runtime would read it.
- The 48 MB saxpy: spread wins 1.09 over no spread, and ties the old default (0.96 [0.91, 1.00]); its generators
  (32 MB, exactly one L3) do not spread.
- A machine without SMT, a hybrid part and a single-domain part are unit-tested on synthetic topologies only.
- **A split task's slices are counted in cells, not work** (found by §7's realized check, pre-existing): a row
  fold's task of 4,096 rows runs as one slice (`⌈n / 4096⌉`), whatever its registered width — `pt_rowsum_4096`'s
  1.4 ms row sum on one lane. The descriptor's `ns` already carries the work; a grain from it (slices of at least a
  few µs each) is the generic direction. It changes every split task's slicing, so it needs the CPU protocols and
  the GPU suite again; not attempted here.
- The GPU suite: see §7 (run once on the reviewed tree).

## 7. Review fixes (2026-12-04)

Raw: `.claude/raw-evidence/local-rtx-5080/review-fixes/` (not in git).

**The compute flag reads the distinct bytes.** The descriptor's bit 0 compared the flops with the roofline's bytes:
a tile site's dense panels (`rows·k`: FIR's 64 taps counted 64 times, 260 B an output against 128 flops) or a
cell site's reads one element each. FIR's timed task was flagged bandwidth-bound and conv2d's (a 1024 × 1024 × 9
tile record, its image counted as `rows·k + k·c` = 37 KB) compute-bound — §1 says the opposite of both. The flag
now compares the flops with the distinct bytes the descriptor carries (`task_desc`): FIR 474 µs of flops against
71 µs of bytes at one lane (compute), conv2d 66.7 against 71.2 µs (bandwidth). `task_place` asserts it: saxpy's
every task 0, a 64-tap FIR's window 1 (the base emitter: 0), a 2-tap FIR's 0.

**The distinct elements of a cell site's read are a mapal-ir query.** `Reach::distinct` (`algo/distinct.rs`:
`distinct_of` over the reach's coordinates at the consumer's cell count) is stored on each `footprint_plan` edge
(`Edge::distinct`); `task_bytes` reads it instead of its own hull. Property test
`crates/mapal-rewrite/tests/footprint_distinct.rs`: 128 generated programs (device chains, windows with strides and
dilations, convolutions, step loops), 3,515 edges; every affine edge (915) against its addresses enumerated cell by
cell and tap by tap — equal in 915 / 915, 3 under the hull (strided reads).

**What moved.** 482 committed programs, base emitter (this tree before the fixes) against the new one:
`x86-64-v3` and `rtx-5080` 481 / 481 identical (`examples/vector.mapal` refused by both); `native` 431 identical,
50 differ in descriptor flags only (no byte count changed: the IR count equals the old hull on every committed
program). In 32 programs a task's spread decision on this box changes (`spreads`: flag 0, bytes past the 32 MiB
anchor L3, `2 ≤ width < 64`; [raw `spread-changes.txt`]): the row folds, softmax rows, attention, prefill and LLM
prefill tasks (dense-undercounted, now bandwidth-bound) spread their lanes; `pt_fir_4194304_16` and
`pt_firew_rowsum` (width 41, 32.0 MiB) stop spreading; `examples/llama.mapal` (weights from files) spreads its
48–124 MiB projections. The other 18 (among them the protocol's `fir_1048576` 0 → 1 and `conv2d_1024` 1 → 0) are
null by construction: the runtime reads the flag only in `spreads`, whose bytes condition (8.4 MB against 32 MiB)
is false on both sides.
Values: the 31 timed-region programs' outputs are equal under both emissions (one run each, [raw `flag-ab/gate/`];
`pt_rowsum_16384_xabs` ran past 300 s on both and is not compared).

**Timed: the moved programs, base text against new** (both linked with this tree's runtime; `native`; whole machine,
64 lanes; ABBA, 11 cycles, one process a sample; ratio of medians base ÷ new, 95 % bootstrap interval, Mann–Whitney
p; [raw `flag-ab/ab/ab.md`]). 23 programs: 22 show no clear difference — attention 1.00–1.01, row sums 0.99–1.01,
softmax rows 1.00–1.01, prefill 0.99, LLM prefill 0.99–1.00 (the two bf16 variants 0.82 [0.68, 1.08] and 0.90 [0.69,
1.20]: bimodal runs on both arms), `pt_fir_4194304_16` 1.03 [0.96, 1.06], `pt_firew_rowsum` 1.00; one is faster on
the new text, `pt_rowsum_4096_xabs` 1.02 [1.00, 1.03] p = 0.011. Not timed: the six `pt_llm_blkpre_t2048*`
(30–110 s a run; the moved tasks are about 2 ms of estimated serial work in each), `pt_rowsum_8192_xabs` (90 s) and
`pt_rowsum_16384_xabs` (over 300 s), and `examples/llama.mapal` (it reads weight files and has no timer).

**Why it is null — realized** (`MAPAL_TRACE_SLICES`, 3 runs an arm, [raw `flag-ab/realized/`]). The tasks whose
flag turned from 1 to 0 run as **one slice** under both texts: `pt_rowsum_4096`'s task 8 (4,096 rows, width 9)
is one `[0, 4096)` slice of 1.4 ms, and so are `pt_softmax_rows_4096`'s task 11 (7.3 ms) and `pt_attn_4096_64`'s
task 17 (7.4 ms). The runtime slices a split task by cells (`mapal_par_task`: at most `⌈n / 4096⌉` calls), and a
row fold's cell is a whole row. With one slice there is nothing to spread. The same holds under `MAPAL_PIN=task`
and `MAPAL_PIN=0`, so it predates ADR-0054 (§6). `pt_fir_4194304_16`'s 41-lane task covers all four domains either
way: the ranked prefix's 41 entries span them, as the spread does (42 lanes, domains 0–3, spans 274–299 µs on both).
`pt_rowsum_4096_xabs`'s 2 % is not explained by its moved task: that task is one 1.36 ms slice on both arms, 9.4 s
into the run. No decision rests on it.

**The migration cost is measured by the pool.** `pays_move` read a constant (45 µs, one probe). Each worker now
times its own move onto its home as it starts (the `sched_setaffinity` that takes it off its CPU, all workers at
once); the pool's cost is the 90th percentile of those moves (`migrate_ns`), 45 µs only where none moved.
`MAPAL_TRACE_SLICES` reports each as `trace move`. This box, 30 pools (saxpy, FIR, transpose, 10 runs each, 61–62
moves a pool): per-move median 12.0 µs (5.0–261.6), the pool's 90th percentile 13.1–28.5 µs, median 15.0
([raw `migration/`]). Replayed in `place_tests.rs` `the_cited_migration_measurements_replay`: saxpy's 10 µs share
moves nowhere; FIR's 55 µs share now moves a lost home's lane at the measured cost (the probe's 45 µs did not). A
quiet run loses no home, so no protocol row changes; the "two migrations" threshold itself is still a model.

**Anchored first touch only on one memory node.** `Order::nodes` (the nodes the process's CPUs span, from
`/sys/devices/system/node/node<N>/cpulist`); `touch_cpus` anchors the frame's first write only when it is 1. On a
multi-node part the first write would also place every frame page on the anchor's node, against D4's spread — not
measured (this box is one node), so such a part keeps the OS's first touch. Unit test
`the_first_touch_is_anchored_on_one_node_only` (this box; the same box with two domains on a second node).

**The GPU suite, once, on the reviewed tree** (the safety net: GPU programs' host lanes now get homes, and the
`rtx-5080` profile's host carries descriptors for its CPU split tasks; `gpu_bundle.sh` + `gpu_run.sh`, `TORCH=0
COMP=0`, [raw `gpu-suite/`]): `box_run rc=0`; probe value gate 0 programs failed; 300 / 300 value-bound checks within
bound; evidence 12,734 checks, 198 mismatches — the same (stem, rung, check) set as the last full suite
(`effect-arms/full-review`, before ADR-0054). Against that run (sessions apart, not an A/B: a regression screen),
no row is slower beyond its null (largest: `fir_4194304_16` 1.05, null 6.1 %); the host-heavy rows ran faster —
`prefill_1024_512_256` 0.87, `gen_1024_512_256` 0.88, `causal_1024_256` 0.90, `rt_mlp2_2048` 0.90,
`decode_1024_256` 0.95 — consistent with the host lanes' homes, not established by this comparison
([raw `gpu-suite/vs-effect-arms.md`]). The suite's emission is unchanged by the fixes (`rtx-5080` 481 / 481).

**Tests on the reviewed tree.** `mapal-rt` 42 unit tests (new: `the_migration_cost_is_measured_by_the_pool`,
`the_cited_migration_measurements_replay`, `the_first_touch_is_anchored_on_one_node_only`) and `pin_task` 3 / 3
(alone; run beside a 64-lane program that held most cores, `default_homes_partition_cores_across_programs` saw two
workers on one core's two siblings — `assign`'s sibling round when other processes hold the cores, the test's
core-count guard reading the machine rather than the free cores); `nextest` over `mapal-ir`, `mapal-rewrite`,
`mapal-lower`, `mapal-interp`, `mapal-check`, `mapal-syntax`, `mapal-rt`: 1,302 passed, 3 skipped;
`test_par.py -p mapal-backend-llvm -p mapal-backend-cuda` (release): 77 binaries, 778 tests, 0 failed
([raw `test-par/`]).
