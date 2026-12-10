# Placement — model → code

Functor from [`ARCHITECTURE.md`](ARCHITECTURE.md) to `crates/mapal-place` and the backend's translations.
A row is `built` only when its symbol exists and a test names it.

| Model | `file:symbol` | State |
| --- | --- | --- |
| `Machine`, `Exec`, `Place`, `Reach`, `Mover`, `Op`, `Dispatch` | `crates/mapal-place/src/machine.rs:Machine` | built |
| `Fact`, `Src`, `Bound` | `crates/mapal-place/src/fact.rs:Fact` | built |
| owner edge | `crates/mapal-place/src/machine.rs:Place::direct` (set by `crates/backends/llvm/src/place/machine.rs:machine_of`, `crates/mapal-place/tests/toy/mod.rs:machine`) | built |
| `ExecAt`, `PlaceAt`, `ReachEdge`, `MoveEdge`, `Issuer` | `crates/mapal-place/src/graph.rs:ExecAt`, `:PlaceAt`, `:ReachEdge`, `:MoveEdge`, `:Issuer` | built |
| `GraphError` | `crates/mapal-place/src/graph/check.rs:GraphError` (with `IdKind`, `ZeroKind`) | built |
| `instances`, `up`, `covers`, `owner`, `room`, `reach_edges`, `reaches`, `near`, `moves`, `joins`, `path` | `crates/mapal-place/src/graph.rs:Machine::{instances, up, covers, owner, room, reach_edges, reaches, near, moves, joins, path}` (tests: `tests/graph.rs`, `tests/graph_props.rs`) | built |
| `check` (the graph, incl. `ZeroKind::KeepPerInstance` rejecting `keep.cyclic / instances == 0`) | `crates/mapal-place/src/graph/check.rs:Machine::check` (test: `tests/graph.rs:check_rejects_cache_whose_keep_per_instance_rounds_to_zero`) | built |
| the machine generator (test support, shared with part B) | `crates/mapal-place/tests/gen/mod.rs:machines`, `:machines_with`, `:Knobs` | built |
| `Flow`, `Value`, `FlowOp`, `FlowError` | `crates/mapal-place/src/map/flow.rs:Flow`, `:Value`, `:FlowOp`, `:FlowError` (`Flow::{check, producer, inputs, outputs, depends, independent, then, then_ids}`; tests: `tests/laws/hand.rs`) | built |
| `Map`, `OpAt`, `Stay`, `MoveAt`, `Violation`, `Law` | `crates/mapal-place/src/map.rs:Map`, `:OpAt`, `:Stay`, `:MoveAt`, `:Violation`, `:Law` (`Violation::law`) | built |
| `check`, `check_with`, `CheckMode::{Strict, CacheSoft}` (laws 1, 4, 5) | `crates/mapal-place/src/map/check.rs:check`, `:check_with`, `:CheckMode` (`d > 0` busy guard + sourced reads in `could_start`; tests: `tests/laws/soundness.rs`) | built |
| `Map::then`, `Map::restrict`, `Map::span`, `Map::dur` (law 2) | `crates/mapal-place/src/map/compose.rs:Map::{then, restrict, span, dur, empty}`, `:instance_chain` (multi-stay merge, aliased-link glue dedup, `(C1)`-guarded dead-stay extension, `g.producer(vg)` guard; tests: `tests/laws/soundness.rs`) | built |
| the laws as property tests (generated flows × generated machines) | `crates/mapal-place/tests/laws.rs` over `tests/laws/`: `paths.rs`, `composition.rs`, `naturality.rs`, `capacity.rs`, `independence.rs`, `hand.rs`; instruments `flows.rs:progs`, `common.rs:place_with` (the crate's `place` with `UnitClock` and `Ends::at(root)`; the test placer `placer.rs` is gone), `exec.rs:{eval, execute}`, `rewrite.rs:{rename, fuse, merge}`; `ends.rs` | built |
| the GPU's translation | `crates/backends/llvm/src/place/machine.rs:machine_of` | built |
| the CPU's translation | `crates/backends/llvm/src/place/machine_cpu.rs:cpu_machine` (returned by `machine.rs:machine_of` for a profile with no device; tests: `place/tests_cpu.rs`) | built |
| the host topology the CPU's translation reads (ADR-0054's reader) | `crates/mapal-rt/src/host.rs:host_topology`, `:HostTopology` (arithmetic `:topology_of`; tests `host_tests.rs`); in the profile `crates/backends/llvm/src/profile/facts.rs:HostTopo` as `profile/target.rs:TargetProfile::host`, filled by `profile/detect.rs:host_topo` | built |
| where a value's bytes are (drift map D2.4) | `crates/mapal-ir/src/residence.rs:ResidencePlan::{bytes, working_set, has_bytes}` (no level named); the place, `crates/backends/llvm/src/place/residence.rs:lives_in`, `:backing_reads` | built |
| the schedule, the evaluator, the search, reuse, the LRU simulation (ADR-0050 D3–D5) | `crates/mapal-place/src/schedule.rs:Schedule`, `crates/mapal-place/src/eval.rs:evaluate`, `crates/mapal-place/src/search.rs:search`, `crates/mapal-place/src/reuse.rs:reads`, `crates/mapal-place/src/lru.rs:lru_bytes` | built |

## The bridge (2026-12-05)

`ARCHITECTURE.md` §5; `openspec/changes/archive/2026-12-06-ir-map-bridge` parts I, P, B and the review. No emission path calls any of it.

| Model | `file:symbol` | State |
| --- | --- | --- |
| `FlowPlan`, `FlowValue`, `FlowStep` (with `epoch`, the clock reads before it, and `clocks`, the reads it is), `FlowKind`, `LoopFlow` | `crates/mapal-ir/src/flow_plan.rs:FlowPlan`, `:FlowValue`, `:FlowStep`, `:FlowKind`, `:LoopFlow` (`FlowPlan::all_loops`) | built |
| `flow_plan` (stored like `residence_plan`) | `crates/mapal-ir/src/flow_plan.rs:CategoryIr::flow_plan`; stored in `crates/mapal-ir/src/facts.rs:FuncFacts::flow_plan` | built |
| the invariants, on every generator family raw and rewritten and on `examples/` + `benches/algorithms/`; every IR dependence ordered (a graph walk sharing no code with the fact) | `crates/mapal-ir/src/flow_plan.rs:FlowPlan::check`; tests `crates/mapal-rewrite/tests/flow_plan.rs:every_family_raw_and_rewritten`, `:examples_and_committed_algorithms` (oracle `:makers`, `:gate_conds`) | built |
| values through views; a made tuple's components nobody projects are the tuple's own bytes when something reads it whole | `crates/mapal-ir/src/flow_plan.rs:Ctx::roots`, `Ctx::own`, `Ctx::bytes` (`ty_extent`; `Iota` 0); test `crates/mapal-rewrite/tests/flow_plan/hand.rs:a_tuple_read_whole_keeps_the_bytes_of_a_component_nobody_projects`, `:a_call_returning_a_tuple_writes_a_value_a_component` | built |
| a gated arm's work reads its condition (`guard_plan`; transitively through the sites its arms fire), except work the arm owns outside the loop its guard is in | `crates/mapal-ir/src/flow_plan.rs:Ctx::gates`, `Ctx::gate`; test `crates/mapal-rewrite/tests/flow_plan/hand.rs:a_gated_arm_reads_its_condition` | built |
| a loop is one step; its body one trip with the back edge cut; `carried` leaf by leaf of the state's type; `trips` from `trip_split` | `crates/mapal-ir/src/flow_plan.rs:Ctx::regions`, `Ctx::leaves`, `Ctx::begins`, `Ctx::nexts`; tests `hand.rs:a_loop_carrying_an_array_is_one_step_with_a_one_trip_body`, `:a_tuple_state_carries_each_component_to_its_own_next`, `:fused_loops_are_one_step_with_a_flattened_body` | built |
| work (`static_plan`'s accounting, else cells written) | `crates/mapal-ir/src/flow_plan.rs:Ctx::raw`; `crates/mapal-ir/src/algo/statics.rs:CategoryIr::step_work` | built |
| the clock epoch of a step, and the clock reads a step is | `crates/mapal-ir/src/flow_plan.rs:FlowStep::epoch`, `:FlowStep::clocks` (`CategoryIr::reads_clock`; a loop: its members that read); test `crates/mapal-rewrite/tests/flow_plan/hand.rs:a_clock_read_is_a_fence_the_dataflow_does_not_draw` | built |
| a value of zero bytes only orders (law 1: no stay, no move: `Violation::Shape`; a read of it asks the producer's end: `Causality`; a write nothing; law 5 counts it within reach from the producer's end, from 0 for an input; `check_ends`, `Map::then`, `Map::restrict`, `place` carry it with no stay) | `crates/mapal-place/src/map/check.rs:shape`, `:paths`, `:could_start`; `crates/mapal-place/src/map/ends.rs:check_ends`; `crates/mapal-place/src/map/compose.rs:Map::then`; `crates/mapal-place/src/map/place_state.rs:St::avail`, `:plan_writes`; tests `crates/mapal-place/tests/laws/zero.rs` (hand cases), the flow generator's `zero_pm` (`crates/mapal-place/tests/laws/flows.rs:FlowKnobs`) over every law | built |
| clock fences are dependences (`F_k` the `k`-th read writes and every step of epoch `k` reads; `C_{k,j}` each other step of epoch `k - 1` writes and the read reads: one value a writer) | `crates/backends/llvm/src/place/flow.rs:flow_of`, `:FlowIndex::fences`; tests `crates/backends/llvm/tests/map_bridge.rs:work_between_two_clock_reads_runs_between_them_in_every_map`, `:every_map_of_the_clock_reading_family_keeps_every_step_on_its_side` | built; a step that reads what the read makes is not fenced before it (a loop holding a read: a step after it can have the loop's epoch) |
| `Ends`, `check_ends`, `Violation::Misplaced`, `Violation::Lost` | `crates/mapal-place/src/map/ends.rs:Ends`, `:check_ends` (its own fixed point `:from_ends`: an input's bytes begin at its end and nowhere else); `crates/mapal-place/src/map.rs:Violation`; tests `crates/mapal-place/tests/laws/ends.rs:a_map_off_its_ends_is_misplaced_or_lost`, `:an_input_that_also_begins_elsewhere_is_misplaced`, `:a_value_that_is_input_and_result_meets_the_input_rule_only` | built |
| `Clock`, `UnitClock`, `FactClock` (`CANNOT_RUN`: an instance with no row) | `crates/mapal-place/src/map/clock.rs:Clock`, `:UnitClock`, `:FactClock` (`FactClock::reach_time`: the quickest reach edge for the bytes), `:CANNOT_RUN`; tests `ends.rs:a_fact_clock_carry_grows_with_bytes_and_is_at_least_one`, `:a_faster_bound_is_never_slower`, `:a_faster_bound_is_never_slower_where_a_place_is_reached_two_ways`, `:a_fact_clock_run_grows_with_work_and_with_the_instance`, `:an_instance_with_no_row_at_or_under_it_cannot_run`, `:an_edge_with_no_rate_cannot_be_timed` | built |
| `place` (a map constructor: time-aware stay freeing, earliest-reached-hop, post-pass `tighten`, law 5 by construction, ends met, durations from the clock) | `crates/mapal-place/src/map/place.rs:place`, `:place_with`, `:PlaceOpts` (`keep_stays: false` default, `true` legacy); helpers `crates/mapal-place/src/map/place_state.rs:St`, `:apply_chain`, `:bring`, `:plan_writes`, `:earliest`; tests: `ends.rs:place_frees_stays_to_fit_tight_memory_where_legacy_mode_fails`, `d53.rs:place_stops_at_earliest_reached_hop_instead_of_pushing_deeper` | built |
| `flow_of` and the tables back (the flow's values after `FlowIndex::values` are the fences) | `crates/backends/llvm/src/place/flow.rs:flow_of`, `:FlowIndex`; test `crates/backends/llvm/tests/map_bridge.rs:the_flow_of_every_plan_is_a_flow` | built |
| the home memory of each translation | `crates/backends/llvm/src/place/flow.rs:home_of` (CPU `crates/backends/llvm/src/place/machine_cpu.rs:RAM`, GPU `crates/backends/llvm/src/place/facts.rs:HOST`), `:device_of` (GPU `facts.rs:DRAM`) | built |
| `map_of` (the bridge) | `crates/backends/llvm/src/place/flow.rs:map_of`, `:map_in`, `:map_on`, `:Mapped`, `:Why`; tests `map_bridge.rs:every_function_has_a_map_on_every_machine_with_its_data_at_home` (every registry machine, results at home), `:every_function_has_a_map_on_every_machine_with_its_inputs_at_home_and_results_on_the_device`, `:every_function_has_a_map_on_every_machine_with_its_data_on_the_device`, `:a_gpu_machine_has_a_way_from_the_device_back_to_the_host` | built; the GPU translation's link carries bytes both ways: `crates/backends/llvm/src/place/machine.rs` movers `link` (`host → dram`) and `link.d2h` (`dram → host`, the same facts) |
| a loop is its body composed with itself (two trips, law 1) | `crates/backends/llvm/tests/map_bridge.rs:a_loop_body_composed_with_itself_has_no_law_1_violation` | built |
| a readable map of a real program | `crates/backends/llvm/tests/map_bridge.rs:the_map_of_fir_on_the_host_and_on_an_rtx_5080` | built |

## Cases that corrected the model's first wording (2026-12-05)

The first wording of `ARCHITECTURE.md` §4 admitted or rejected each of these wrongly. The model now says what the
code does (left column: the first wording; middle: the rule as it stands), and a hand-written case pins each.

| First wording | The rule | Case (`crates/mapal-place/tests/laws/hand.rs`, `tests/graph.rs`) |
| --- | --- | --- |
| law 1: a stay has a source when a move into it leaves a stay that covers the move | the source stay must itself be sourced (a least fixed point) | `a_cycle_of_zero_length_moves_is_no_source` |
| law 1: a stay beginning at its producer's end is sourced | only at a place instance the producer's executor reaches | `a_producers_stay_at_a_place_it_does_not_reach_has_no_source` |
| law 1: nothing is asked of a move whose source holds no bytes | no violation; the literal run copies nothing | `a_move_with_nothing_at_its_source_copies_nothing` |
| law 5: "could have started at `t`" from `ready(o)` | every read stays through `[t, t + d)` | `a_read_must_stay_through_the_whole_operation_to_start_earlier` |
| law 5: room only at `t + d`, for "one of `o`'s writes" | every place a write first stays, from `t + d` to its stay's end, all of `o`'s writes there together | `room_that_a_later_arrival_takes_is_a_reason_too`, `every_place_a_write_first_stays_is_a_room_reason`, `an_operations_writes_take_room_together` |
| law 5: another operation "runs during" the window | one of positive length (as `Busy` counts) | `an_instant_operation_is_no_reason_to_wait` |
| `check`: "a reach bandwidth ≤ 0" | both of a reach's rates ≤ 0 (one rate 0 means "not stated") | `check_reports_a_reach_without_bandwidth_or_with_negative_latency` |

## Lean 4 soundness fixes & ADR-0055 D5.3 core (2026-12-07)

`ARCHITECTURE.md` §4–§5; `openspec/changes/archive/2026-12-07-lean-soundness-and-d53-core`. No shipped emission path reads a `Map` yet (`rules.rs:machine_place` stays `false`).

| Model | `file:symbol` | State |
| --- | --- | --- |
| `CheckMode::{Strict, CacheSoft}`, `check_with`, `check_goes` (`PMap.Goes` incl. passthrough `(B2)`), move-place/interval bounds | `crates/mapal-place/src/map/check.rs:check_with`, `crates/mapal-place/src/map/ends.rs:check_goes`, `:check_ends`; tests `tests/laws/soundness.rs`, `tests/laws/ends.rs` | built |
| `Renaming`, `Flow::rename`, `Map::rename` (`PMap.rename_valid`), `Site::alias_ab` | `crates/mapal-place/src/map/rename.rs:Renaming`, `crates/mapal-place/src/schedule.rs:Site::alias_ab`, `crates/mapal-place/src/eval.rs`, `crates/backends/llvm/src/place/site.rs`; tests `tests/laws/d53.rs` | built |
| `Map::tighten` (constructive Proposition 8.1) | `crates/mapal-place/src/map/tighten.rs:Map::tighten`; tests `tests/laws/d53.rs:tighten_restores_law5_after_then_and_restrict_without_growing_dur` | built |
| `eval_map`, `MapCost`, `place_best`, `place_best_with` (contention- & soft-cache-miss-aware map search) | `crates/mapal-place/src/map/eval.rs:eval_map`, `:MapCost`, `crates/mapal-place/src/map/search.rs:place_best`, `:place_best_with`; tests `tests/laws/d53.rs` | built |
| `PeriodicMap` (`unfold(n)`, `check`) — modulo-scheduled pipelined loops beating `β^n` | `crates/mapal-place/src/map/loop_map.rs:PeriodicMap`; tests `tests/laws/d53.rs`, `crates/backends/llvm/tests/place_expand.rs` | built |
| `schedule_to_map`, `ExpandedSite` (ADR-0050 `Schedule` → ADR-0055 `Map` + `PeriodicMap`) | `crates/mapal-place/src/map/expand.rs:schedule_to_map`, `:ExpandedSite`; tests `tests/laws/d53.rs`, `crates/backends/llvm/tests/place_expand.rs` (5 real GPU profiles) | built |
| Lean 4 mechanization (4.36.0 core, no Mathlib, 0 `sorry`, standard axioms only — 59 checked theorems incl. `ZeroByte`, `Merge`, `Periodic`) | `formal/mapal-place/Mapal/*.lean`, `formal/mapal-place/Check.lean` | built |
| Adaptive group-sequential ABBA benchmark harness & deterministic placement bench | `benches/local/bench_ab.py`, `crates/backends/llvm/examples/place_bench.rs`; evidence `benches/results/evidence/local-rtx-5080/lean-soundness-d53.md` | built |
