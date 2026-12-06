# Runtime — model → code

Functor from [`ARCHITECTURE.md`](ARCHITECTURE.md) to `crates/mapal-rt/src/lib.rs`.
One file; symbol names are exact.

| Model | `file:symbol` | State |
| --- | --- | --- |
| `RunGraph` (registration form) | `lib.rs:TaskBuild`, `Run::build: Mutex<Vec<TaskBuild>>` | built |
| `RunGraph` (executing form) | `lib.rs:TaskRt`, `Run::tasks: OnceLock<Box<[TaskRt]>>` | built |
| `seal` | `lib.rs:Run::seal`, `Run::launched` (`tasks.get().is_some()`) | built |
| `Frame` | `Run::frame: AtomicPtr<u8>` | built |
| `WorkItem` | `lib.rs:Work` | built |
| `slice` | `lib.rs:slice_ranges` | built |
| `assign` | `lib.rs:Run::schedule`, `Placement::Seed` | built |
| `deliver` | `lib.rs:Pool::enqueue` + `Pool::notify_lane` | built |
| `inline?` | `Run::schedule`'s `ranges.len() == 1` arm + `Run::run_inline` | built |
| `retire` | `lib.rs:Run::retire` (unlock, **then** publish `Done`) | built |
| `HostSpine` / `PoolLane(i)` | `WORKER_LANE`, `Pool::worker_loop`, `Run::help_until` | built |
| lane wake `Trm` | `lib.rs:LanePark { epoch, wake }`, one per lane | built |
| completion bump `Trm` | `Run::bump`, `Run::epoch: AtomicU64`, `Run::gate: Mutex<()>` | built |
| host spin | `Run::help_until`'s bounded spin, budget from `spin_iters` | built |
| one executor per lane | `Pool::new` → `with_workers(threads, threads - 1)` | built |
| trap flag | `Run::trap: AtomicU64`, `mapal_par_trap`, `check_trap` | built |
| watermark | `TaskRt::watermark`, `mapal_par_watermark` | built |
| arena | `lib.rs:ARENA`, `mapal_rt_alloc`, `reside` | built |

## Boundary (the emitted ABI)

`mapal_par_begin` · `_task` · `_dep` · `_pin` · `_launch` · `_wait` · `_run_pinned` ·
`_check` · `_trap` · `_watermark` · `_finish`. Declared once in
`crates/backends/llvm/src/module.rs` and emitted by `func/drive.rs`.

## Instruments

| Tool | Prices |
| --- | --- |
| `examples/dispatch_cost.rs` | one dispatch with no kernel under it; pinned vs pooled vs nested |
| `examples/handoff_floor.rs` | the wave round trip alone — spin vs spin-then-park vs parked |

## Levers, not design

`MAPAL_PAR` (executor count, **including the host** since S50), `MAPAL_SLICE`
(`slice_override`), `MAPAL_SPIN` (`spin_iters`). Each documents at its site that it
exists to falsify a sizing model, not to configure a build.

## Added 2026-12-05 — placement (ADR-0054, proposed)

Per-worker homes on the ranked machine order, a descriptor per task; `MAPAL_PIN=task` is the old default kept as an arm.

| Model | `file:symbol` | State |
| --- | --- | --- |
| machine: CPUs, cores, L3 domains, rank | `crates/mapal-rt/src/topo.rs:ranked`, `crates/mapal-rt/src/topo.rs:place_order`, `crates/mapal-rt/src/topo.rs:hold_order`, `crates/mapal-rt/src/topo.rs:domain_of`, `crates/mapal-rt/src/topo.rs:cpu_list`, `crates/mapal-rt/src/topo.rs:PinMode` | built |
| per-core cross-process claims (`flock`) | `crates/mapal-rt/src/topo.rs:lock_key`, `crates/mapal-rt/src/topo.rs:unlock_key` | built |
| placement model (homes, grace park, task assignment) | `crates/mapal-rt/src/place.rs:PlaceState`, `crates/mapal-rt/src/place.rs:assign`, `crates/mapal-rt/src/place.rs:spread_perm`, `crates/mapal-rt/src/place.rs:spreads`, `crates/mapal-rt/src/place.rs:parking`, `crates/mapal-rt/src/place.rs:idle` | built |
| a lane moves only for a task whose share pays two migrations (the pool's measured cost) | `crates/mapal-rt/src/place.rs:pays_move`, `crates/mapal-rt/src/place.rs:migrate_ns` | built |
| first touch in the anchor domain (one memory node only) | `crates/mapal-rt/src/place.rs:first_touch`, `crates/mapal-rt/src/place.rs:touch_cpus`, `crates/mapal-rt/src/place.rs:core_cpus` | built |
| load view (`/proc/stat` window, own lanes subtracted) | `crates/mapal-rt/src/load.rs:parse_stat`, `crates/mapal-rt/src/load.rs:refresh`, `crates/mapal-rt/src/load.rs:busy` | built |
| descriptor entry point | `crates/mapal-rt/src/par.rs:mapal_par_place` | built |
| seeding and spread rank | `crates/mapal-rt/src/run.rs:schedule`, `crates/mapal-rt/src/pool.rs:may_take`, `crates/mapal-rt/src/pool.rs:worker_loop` | built |
| clock-order hold / release | `crates/mapal-rt/src/par.rs:mapal_par_hold`, `crates/mapal-rt/src/par.rs:mapal_par_release` | built |
| slice trace (`MAPAL_TRACE_SLICES`: CPU, lane, interval, moves) | `crates/mapal-rt/src/trace.rs:moved` | built |

## Added 2026-12-05 — the host topology as numbers (ADR-0055 D5.1)

| Model | `file:symbol` | State |
| --- | --- | --- |
| the topology ADR-0054's placement reads, for a machine translation (one reader) | `crates/mapal-rt/src/host.rs:host_topology`, `crates/mapal-rt/src/host.rs:HostTopology`, `crates/mapal-rt/src/host.rs:topology_of` | built |
