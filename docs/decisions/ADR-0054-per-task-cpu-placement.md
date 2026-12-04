# ADR-0054: Per-task CPU placement — homes on the ranked order, a descriptor per task

Date: 2026-12-04 · Status: **proposed — implemented as the default, for the user's review** (the brief: replace the
global `MAPAL_PIN` default rather than flip it to `claim`; backlog d6 / d7). Evidence: [`per-task-placement.md`](../../benches/results/evidence/local-rtx-5080/per-task-placement.md).
Supersedes: the `pin-task` default (`mapal_par_core_lanes` as the only placement fact; it stays as the
`MAPAL_PIN=task` arm). Builds on: ADR-0050 (the machine model: hardware as placement facts), the dispatch width rule
(`DispatchCost::width`), `footprint_plan`, `residence_plan`.

## Context

Until now the compiler handed the runtime one bit per task — `mapal_par_core_lanes`: pin each lane to its own core
while it runs a compute-bound tile — and every other task ran where the OS put it. Pinning every lane for life
(`claim` / `static`) took 0.58–0.71 of that default's time on FIR, transpose, conv2d and sum, but not on saxpy
(d6). The evidence (§1 of the evidence page) separates them by three facts, none of them "pin or not":

1. **Where a task's bytes live.** A narrow bandwidth-bound task (width ≤ one domain's cores, working set ≤ one
   L3) runs 2.0–4.4× faster with its lanes, its producers' lanes and its frame in one L3 domain; pinning each lane to
   a CPU inside that domain adds nothing (null). `static` / `claim` put the lanes in domain 0, the frame where `exec`
   started the process — bimodal saxpy, 5–80 k against 159–173 k cross-CCX fills.
2. **Where the scheduler runs the host.** A preferred-core scheduler (`amd-pstate` prefcore: the 9970X's domain-0
   cores rank 211–241, the others 166–201) pulls the lone host thread to the top-ranked cores; a host fold reads
   locally only if the producers ran in *that* domain.
3. **A task wider than a domain needs one lane a CPU at wake.** FIR's 42 lanes: 41–43 CPUs pinned, 24–38 free,
   13–40 masked per domain; 0.54–0.63 of the old default only pinned.
4. **A bandwidth-bound task larger than one L3 wants every domain's link** (48 MB: spread 0.90 of confined; 12 MB:
   confined 2.9× faster).

## Decision

**D1 — the descriptor (compiler).** Every split task the roofline estimates registers
`mapal_par_place(h, idx, ns, bytes, flags)`: `ns` its serial time at one lane (`FnEmit::serial_ns`, the width
rule's estimate), `bytes` its working set — its distinct bytes (`TileSite::distinct_whole` for a tile site; for a
cell site its output plus each `footprint_plan` read edge's `Edge::distinct`, the producer elements its cells reach,
a mapal-ir query over `distinct_of`: a window's run once, a strided read its points, a law none) or the
`residence_plan` working set of its output, whichever is larger — and `flags` bit 0 compute-bound (its flops at the
lane's FMA rate past its distinct bytes at the lane's stream rate: what it streams once a window's re-reads hit in
cache — a 64-tap FIR compute-bound, a 3×3 convolution not; review 2026-12-04: the roofline's dense bytes, which count
each tap, had them the other way round). `mapal_par_core_lanes` stays (bit 1: one lane a core).
The lanes that pay are the registration's `width`, unchanged. No new estimate: the roofline's inputs and two existing
facts. Rung `place-desc` (`--gpu-off=place-desc`: no descriptor).

**D2 — the machine (runtime, read once with the pool).** The process mask, each CPU's core (sibling list), L3
domain and its size (`cache/index3`), and its rank: `cpu_capacity` (a hybrid part's core types) then
`acpi_cppc/highest_perf` (the preferred-core ranking). Domains are ordered by their best rank, cores within a domain
by rank, cores first then siblings ([`topo::ranked`]); equal ranks keep today's order.

**D3 — homes.** When the pool is made, each worker lane gets a home: the next entry of the ranked order (entry 0 is
the host's), skipping a core another process holds (the per-core `flock` of `pin-task`, refcounted per process) and a
CPU the load view calls busy. The worker masks itself to its home core's CPUs (both SMT siblings: a lane whose CPU the
host or other work takes runs on the sibling; one-CPU masks measured null against it) as it starts — before any task,
so no task pays the move — and keeps it across parks while the pool is in use. A woken lane is already on its own
core (finding 3); lanes `0..W` of a narrow task are the ranked domain's cores, where its producers ran and where the
host reads (findings 1, 2).

**D4 — per task, at dispatch.** A task's lanes are the order's prefix (`0..width`, as before) unless it is
bandwidth-bound and its working set exceeds the anchor domain's L3: then the lanes interleave over the domains
(`spread_perm`; the width fence admits them; finding 4). A lane whose home was lost — another process took the core
while it slept, or the load view turned it busy — moves to a new home only for a task whose share pays two
migrations (`ns / lanes ≥ 2 × m`). `m` is the machine's, measured by the pool itself: the 90th percentile of its
workers' moves onto their homes as they start (each the `sched_setaffinity` that took the thread off its CPU, all at
once — as a lost home's lanes move; `place.rs` `migrate_ns`; `MAPAL_TRACE_SLICES` reports each as `trace move`);
45 µs, the `pin-task` probe's upper end of 17–45 µs, only where no worker moved. A shorter task runs the lane on the
process's mask. A known-short task never moves a lane.

**D5 — idle.** A lane parked 20 ms (`GRACE`) gives its core's lock back to other processes and keeps its mask (a
sleeping thread's mask costs nothing); its next task re-takes the lock with one `flock`.

**D6 — the host** is never pinned outside a task: it runs where the scheduler puts it (finding 2: the ranked
domain), held only for a core-lanes task as before. The frame's first touch (`mapal_rt_alloc` / `mapal_rt_frame_alloc`
of ≥ 1 MiB in a pooled process) runs with the calling thread masked to the anchor domain when it is elsewhere, its
mask restored after: the runtime's own task, so the frame's lines start where the narrow tasks and the host read them.
Only where the process's CPUs span one memory node (`/sys/devices/system/node/node<N>/cpulist`; `touch_cpus`): there
the first write also places each page on the writer's node, and anchoring every frame would put all of a spread
task's bytes (D4) on one node's memory. That case is not measured (the 9970X is one node), so a process over
several nodes keeps the OS's first touch — where the frame is allocated — as before this ADR.

**D7 — the load view.** Each CPU's share of time other work held, from `/proc/stat`: a window started with the pool
and read by a parking lane once it is 250 ms old (never on a task's path, never per task), this process's lanes'
thread CPU time subtracted. A CPU other work held ≥ 50 % of the window is not a home (moving a lane to another domain
costs it its bytes' locality — 0.35–0.5 of the local rate — so only a CPU with less than half left is worse).

**D8 — elsewhere.** Non-Linux: no placement (every lane where the OS puts it). Future: macOS QoS classes, Windows CPU
sets — the same descriptor, the platform's own mechanism.

**D9 — arms (measurement only).** `MAPAL_PIN=task` (the default before this), `local`, `static`, `claim`, `0`;
`MAPAL_PLACE_SPREAD=0` / `=force`, `MAPAL_PLACE_TOUCH=0`, `MAPAL_PLACE_LOAD=0`, `MAPAL_PLACE_MASK=cpu` (one-CPU
homes), `MAPAL_PLACE_ANCHOR=first` (the order unranked). The default is the rule.

## Consequences

- Programs alone on the machine: the shape rows 0.39–0.55 of the old default's time and every matmul / network row
  0.37–0.98 (§4 of the evidence page); two processes partition cores (`pin_task.rs`); an idle process's cores are
  free after 20 ms.
- Worker threads keep a one-core mask across tasks; an embedding application's own threads (the host) are never
  left narrowed.
- Placement no longer depends on which CPU `exec` started the process on (the order is ranked, the frame touched in
  the anchor), which removes most of the run-to-run bimodality of the whole-machine rows.

## Alternatives rejected

- **`claim` as the default** (d7): pins the host for life (embedding), keeps an idle process's CPUs, anchors at CPU 0
  rather than where the data and the host are; saxpy 1.46–1.72× the old default's time.
- **Masks per L3 domain** (prototype `domain`): wins the narrow rows but not FIR (13–40 CPUs for 42 lanes).
- **Anchoring at the domain the pool was made in** (prototype `aclaim`): the host's fold ran in the ranked domain
  anyway (12 / 12 runs), 9 / 12 slow.
- **A per-task hold for every task** (`pin-task` extended): a migration per lane per task (17–45 µs) on
  sub-millisecond tasks.
- **A busy-share threshold read from since-boot counters**: reflects history, not the current load.

## What would falsify it

- A part where the ranked domain is not where the scheduler runs a lone thread (no asym packing yet ranks differ):
  the host's folds would read remotely — `MAPAL_PLACE_ANCHOR=first` against the default on that part.
- A program whose narrow bandwidth-bound tasks read bytes a wide task spread over all domains: prefix lanes in one
  domain read 3/4 of them remotely (the consumer's working set includes them only through `residence_plan`).
- Concurrent processes oversubscribing the cores: homes run out, the rest float — measured only for two processes.
- A part with several memory nodes: the frame is touched where allocated (D6) and a spread task's lanes still span
  every domain (D4) whatever node holds its pages — neither measured; the node count is read (`Order::nodes`).
- The move rule's threshold (two migrations) is a model: the migration cost is measured, the "two" is not — no A/B
  has timed a lost home's lane moved against floating.
