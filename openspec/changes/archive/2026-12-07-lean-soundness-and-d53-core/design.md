# Design — Lean-driven placement soundness & ADR-0055 D5.3 core

## 1. Model delta (`Dat` and `Trn`, `docs/components/place/ARCHITECTURE.md`)

### New / extended `Dat` objects

| Object | Base / Extension | Semantics |
| --- | --- | --- |
| `CheckMode` | new enum on `map::check` | `Strict` (hard `(C1)` on every place, exact laws) vs `CacheSoft` (hard `(C1)` on `Mgmt::Explicit`; `Mgmt::Cache` with `backing` allows overflow as miss traffic priced by `eval_map`) |
| `Renaming` | new value-merging map (`map/rename.rs`) | `to: Vec<ValueId>` mapping old `Flow` values to renamed values; `is_merge(flow)` checks Lean's `Merges`: only inputs may share an image |
| `MapCost` | new evaluation output (`map/eval.rs`) | `{ span_ns, compute_ns, move_ns, contention_ns, miss_ns, total_ns, peak_bytes, moves_bytes, misses }` — contention-aware physical cost of a `Map` on a `Machine` |
| `PeriodicMap` | new loop template (`map/loop_map.rs`) | `{ body, body_map, carried, ii, depth, init_moves, drain_moves }` — pipelined modulo schedule whose `unfold(n)` yields a Law-1/Law-4-valid `Flow` + `Map` for any `n >= 1` |
| `ExpandedSite` | output of `schedule_to_map` (`map/expand.rs`) | `{ flow, map, ends }` — concrete `Map` expansion of an ADR-0050 `(Site, Schedule, Declared)` on a `Machine` |
| `ZeroKind::KeepPerInstance` | extends `graph::ZeroKind` | cache `keep.cyclic < instances` makes `room == 0`, violating Lean `room_pos` |
| `Site::alias_ab` | extends `schedule::Site` | `bool` (default `false`): operands `a` and `b` are the same `FlowValue` (`PMap.rename_valid`), counting shared working set once in `eval.rs` |

### New / changed `Trn` morphisms

| Morphism | Signature | Partiality | Semantics |
| --- | --- | --- | --- |
| `Map::dur` | `Map → Time` | total, deduced | `max(ops.end, moves.end, stays.to)` — explicit `(B3)` upper bound matching Lean `PMap.dur` |
| `check_with` | `Flow × Machine × Map × CheckMode → Violation*` | total | Law 1, Law 4 (strict or cache-soft), Law 5 (`d == 0` not `Busy`-blocked; read stays sourced); `check` calls `check_with(..., Strict)` |
| `check_goes` | `Flow × Machine × Map × Ends → Violation*` | total | Lean `PMap.Goes`: `WF` (`s.to <= dur`, move bounds, `lo <= hi`), `(B1)` input starts, `(B2)` every output including passthroughs holds to `dur` |
| `Flow::rename` / `Map::rename` | `Flow × Renaming → Flow?` / `Map × Flow × Renaming → Map?` | partial (`None` if non-input merged or bytes mismatch) | Lean `Flow.rename` / `PMap.rename`: merges aliased inputs, preserving validity and taking room once (`PMap.rename_valid`) |
| `Map::then` (repaired) | `Map × Flow × Map × Flow × link × Machine × move_ticks → Map?` | partial | Rejects non-input `vg` (`g.producer(vg).is_some()`); merges **all** `s.from == 0` stays at each `(v, q)`; reuses an already-resident stay at `target` before gluing; checks `(C1)` before extending a dead stay across `[s.to, s0)`; deduplicates glues by `(vf, target)` |
| `Map::tighten` | `Flow × Machine × Map → Map` | total (on valid finite maps) | Constructive Lean Proposition 8.1 (`advance` loop): reduces start times until Law 5 holds, preserving Laws 1 & 4 and never increasing `dur` |
| `place` / `place_with` (upgraded) | `Flow × Machine × Ends × Clock × PlaceOpts → Map?` | partial | Tracks time-aware intervals per place instance, frees each stay at last use (after its final reader or result delivery), stops moving a value at the earliest hop its reader reaches |
| `eval_map` | `Flow × Machine × Map × Bound → MapCost` | total | Sweeps interval boundaries of `Map`; prices compute, moves, shared-bus bandwidth contention, and `Mgmt::Cache` overflow misses against `Machine` facts |
| `place_best` | `Flow × Machine × Ends × Bound → (Map, MapCost)?` | partial | Generates valid candidate maps (multi-seed, single-worker vs parallel, eager-free vs resident, optional fresh-timed fusion candidates), tightens each, returns the minimum `eval_map` candidate |
| `PeriodicMap::unfold` | `PeriodicMap × usize → (Flow, Map)?` | partial (`n == 0` or invalid modulo `(C1)/(C2)`) | Unfolds `n` pipelined trips with initiation interval `ii`, staggered across `depth` ring slots, clearing Law 1 & Law 4 |
| `schedule_to_map` | `Machine × Site × Schedule × Declared × Bound → ExpandedSite?` | partial | Expands an ADR-0050 `Schedule` onto concrete tile ops, disjoint `E_SUB`/`E_GROUP` executor slices per concurrent CTA (`per_unit`), `smem` ring stays on `(E_UNIT, sm)` honoring `CapacityGroup`, and pipelined `k`-panel moves |

## 2. §3 Consolidation check

- **No parallel machine or map types:** `PeriodicMap` compiles straight to `Map` (`unfold`); `schedule_to_map` lowers existing `Schedule` straight into `Map` on the same `Machine`; `eval_map` reads the same `Machine` facts (`Machine::cost`, `Place::mgmt`, `Reach`, `Mover`) without introducing a second hardware description; `Site::alias_ab` extends `Site` rather than spawning a second site struct.
- **One reach rule, one move deduction:** `place`, `place_best`, `tighten`, `eval_map`, `schedule_to_map`, and `check_with` all call `Machine::{reaches, joins, moves, room, covers, near}` directly.

## 3. §4.5 Coherence laws

1. **Placement honesty (Law 1):** Every op's reads/writes have sourced stays at reached places; `place` freeing stays only frees *after* all readers and moves out of the stay have finished; `schedule_to_map` connects `DRAM/L2 -> SMEM -> REGS` via existing machine `MoveEdge`s.
2. **Transmission well-typing (`P4`, `joins`):** Every synthesized move in `Map::then`, `place`, `PeriodicMap`, and `schedule_to_map` uses `instance_chain` / `Machine::moves` verified by `joins`.
3. **Deduce, don't store:** `Map::dur` is deduced from ops/moves/stays; `MapCost` is deduced from `(Flow, Machine, Map)`; move edges remain deduced from `backing` + `movers`.
4. **One source of truth across Lean, Paper, and Rust:** `formal/mapal-place/` checks the mathematical core (zero `sorry`, standard axioms); `paper.tex` and `category-ir.md` state only what Lean proves (marking unmechanized parts explicitly); Rust property tests verify every theorem on generated flows × generated machines.

## 4. Analytical & statistical benchmarking methodology (`benches/local/bench_ab.py`)

Replacing fixed-`X`-run timing with a 4-stage protocol:
- **Stage 0 (Exact identity gate):** Compare emitted text / artifact hashes first; equal bytes ⇒ exact null.
- **Stage 1 (Paired ABBA + stationarity / A/A guard):** Interleave `A, B, B, A` blocks (cancelling linear thermal/clock drift inside each pair), run split-half A/A equivalence and Spearman drift checks + IQR bimodality diagnostics; mark `DISTURBED` if stationarity fails.
- **Stage 2 (Group-sequential alpha-spent stopping + TOST ROPE):** Sample in blocks (`N_min` to `N_max`) with Pocock/O'Brien–Fleming alpha spending (`α_total = 0.05`) on exact Wilcoxon signed-rank `p` + Hodges–Lehmann CI (`benches/gpu/paired.py`). Stop early for `FASTER`/`SLOWER` (spent-α `p < α_k`, CI outside ROPE) or `EQUIVALENT` (TOST: 95% CI wholly inside `[1 - δ, 1 + δ]`). If `N_max` hits without decision, report `INCONCLUSIVE` plus analytical `N_req` from observed paired log-variance.
- **Stage 3 (Multiple-testing correction):** Benjamini–Hochberg FDR (`q < 0.05`) across all suite workloads.
- **Stage 4 (Analytical mechanism counters):** Pair wall-time verdicts with deterministic structural counters (map span, bytes moved, peak occupancy, `eval_map` ns, compile µs).
