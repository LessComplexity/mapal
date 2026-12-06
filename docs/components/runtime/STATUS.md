# Runtime — status

Reconciled 2026-08-10 (S50). Code: `crates/mapal-rt/src/lib.rs`. Gate: 21 tests in-file,
plus every workspace suite that runs a compiled program.

## 2026-12-05 update — the host topology as numbers

- `mapal_rt::host_topology()` (`host.rs`) gives the topology the placement reads — CPUs, cores, SMT, L3 domains and bytes, memory nodes, rank range — to a machine translation; the compiler's detected profile carries it (`TargetProfile::host`). One reader of the host; the placement code itself is unchanged and still decides from its own order (re-expressing it on the machine graph is ADR-0055 D5.4).
- `pin_task` `default_homes_partition_cores_across_programs` polled a fixed 50 ms against a 20 ms grace and failed under load; it now polls to a 5 s deadline.

## 2026-12-05 update (reconcile)

- Placement changed (ADR-0054, proposed, the default): each worker has a home core on the ranked CPU order, claimed across processes by per-core locks; per task a descriptor (`mapal_par_place`) chooses the lanes; `MAPAL_PIN=task` is the old default kept as an arm. `MAPAL_PIN=claim` is not the default (the 2026-11-30 open item is resolved).
- The migration cost a lane pays is the pool's own measured 90th percentile of start moves (`migrate_ns`); 45 us where none moved. ADR-0054 stays proposed until the user reviews it.

## Built

- [x] Task DAG execution: register → seal → launch → wait → finish
- [x] Deps, pinning, host-spine pinned execution, trap flag, watermarks
- [x] Compile-time slice sizing honoured (`slice_elems`, `oversub`, `width`)
- [x] Work stealing, and the heterogeneity tolerance it buys (S33)
- [x] **Per-lane wake** — a dispatch wakes only the lanes it filled (S50 P0b)
- [x] **Lock-free completion** — `execute` takes no lock; every slice but the last is
      one atomic (S50 P2)
- [x] **Host spin before parking**, budget zero when oversubscribed (S50 P1)
- [x] **One executor per lane**, host included (S50 P1)
- [x] **One-slice tasks run inline**, never queued (S50 P3)

## Not built / refuted

- [ ] **Spinning workers — REFUTED, do not retry as specified.** 0.80–0.93× on real
      shapes; `handoff_floor` over-predicted because it gave every thread work every
      wave. See `performance/s50c-p1-spinning-workers-refuted.md`.
- [ ] Persistent kernel / static per-lane schedule with a counter barrier — the
      structural end state; not designed.
- [ ] `Work` still carries an `Arc<Run>` (one atomic pair per slice); `take_any`'s miss
      path still locks every lane.
- [ ] `path_plan_is_acyclic` in the backend is still load-bearing — `path_plan` does not
      guarantee a DAG for every shape, only for the sibling-merge class S49 fixed.

## Needs work

| Item | Where | Note |
| --- | --- | --- |
| `raptorlake` dispatch economics | `backend-llvm/profile.rs` | owed; box unreachable at S50 close, rule inert there |
| `dispatch_ns` tracks the RUNTIME, not the machine | same | re-derive whenever the handoff changes; recipe in `performance/s50e-*.md` §2 |
| ARCHITECTURE §4 rules have no automated pin | here | rules 1–6 are prose; rule 1 was violated and only found by a spinning host |

## Where to dig

| Question | Doc |
| --- | --- |
| what a dispatch costs, and why | `performance/s49b-the-dispatch-price.md` |
| the nested-run deletion | `performance/s50-p0-the-nested-runs.md` |
| the shared lock | `performance/s50b-p2-the-shared-lock.md` |
| spinning, refuted | `performance/s50c-p1-spinning-workers-refuted.md` |
| the dispatch threshold | `performance/s50d-*.md`, `s50e-*.md` |
| the design that produced all of it | `plans/plan-s50-scheduler-handoff.md` |
