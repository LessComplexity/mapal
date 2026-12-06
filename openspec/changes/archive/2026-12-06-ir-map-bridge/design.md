# Design — the bridge from a program's IR to a map

Model: `docs/components/place/ARCHITECTURE.md` (§1 – §4 the graph and the laws, **§5 the bridge**). This file adds
what an implementer needs. Three parts: **I** the IR fact, **P** the map constructor, **B** the bridge. Where this
file and the model disagree, or a rule cannot be met, show the smallest example in your report: do not bend a test.

## Rules for every part — read these first

**A timed measurement is running on this machine while you work** (GPU programs pinned to CPUs 0–7, for hours).
Disturbing it costs a night. So:

- Every cargo command runs through `bash -c` inside this cap, and nothing else may build or test:

  ```bash
  # heavy (mapal-ir, mapal-rewrite, the backend): default target dir
  bash -c 'W="systemd-run --user --scope -q -p MemoryMax=32G -p CPUQuota=800% -p AllowedCPUs=8-15,40-47 -- nice -n 19 env CARGO_BUILD_JOBS=8 RUST_TEST_THREADS=8 MAPAL_TEST_JOBS=4 MAPAL_TESTGEN_JOBS=4 CUDA_VISIBLE_DEVICES="; $W cargo nextest run --release --profile quick --no-fail-fast -p <crate> ...'
  # light (mapal-place alone): its own target dir
  bash -c 'L="systemd-run --user --scope -q -p MemoryMax=16G -p CPUQuota=600% -p AllowedCPUs=8-15,40-47 -- nice -n 19 env CARGO_TARGET_DIR=target/place-laws CARGO_BUILD_JOBS=6 RUST_TEST_THREADS=6"; $L cargo test -p mapal-place --test graph --test graph_props --test laws'
  ```

  `CUDA_VISIBLE_DEVICES=` (empty) is part of the cap: **no test may touch the GPU**. Tests that need the device skip;
  the planner runs them when the measurement is over. Never run `nvidia-smi` in a loop, a `benches/` script, or
  anything on CPUs 0–7. `crates/mapal-place/tests/search.rs` takes over ten minutes in a debug build: do not run it
  in debug (the heavy command runs it in release).
- Do not touch: `crates/mapal-rt/`, `benches/`, `target/machine-graph-ab/`, `target/base-tree/`,
  `target/base-emit/`, `.claude/`. Do not commit, push, branch or `git add`.
- **No emitted text may change**: nothing in an emission path may call the new code. It is read by tests (and by
  whoever asks for a map), never by the emitter.
- No new code in `mapal-place` reads `ExecKind`, a name or a label. No code file over 1,000 lines; tests in their own
  files. `cargo fmt --all` on what you touched.
- Wait for a long command with ONE blocking call; read its tail once.
- Report: what was built, each test command with pass / fail counts, every deviation with its reason, findings in
  existing code with `file:line`, what is open, and rows for `docs/components/place/IMPLEMENTATION.md`.

## I — the IR fact `flow_plan` (`crates/mapal-ir`)

`crates/mapal-ir/src/flow_plan.rs` (new; the fact stored like `residence_plan`: `crates/mapal-ir/src/facts.rs`,
`crates/mapal-ir/src/residence.rs` are the pattern):

```rust
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlowValue { pub object: ObjectId, pub bytes: u64 }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlowKind { Morphism(MorphismId), Loop(usize) }        // Loop: index into FlowPlan::loops
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlowStep { pub kind: FlowKind, pub reads: Vec<usize>, pub writes: Vec<usize>, pub work: u64 }
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoopFlow {
    pub merge: ObjectId,                 // the loop's first merge object: its identity
    pub body: FlowPlan,                  // one trip, back edges cut
    pub carried: Vec<(usize, usize)>,    // in `body`: (the value a trip begins with, the value it leaves for the next)
    pub trips: Option<u64>,              // where `trip_split` counts the loop
}
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FlowPlan { pub values: Vec<FlowValue>, pub steps: Vec<FlowStep>, pub loops: Vec<LoopFlow> }
impl FlowPlan { pub fn check(&self) -> Result<(), String>; }   // the invariants below, for tests and debug assertions
impl CategoryIr { pub fn flow_plan(&self, f: FuncId) -> FlowPlan; }
```

Semantics (model §5): values are the function's objects that are not products; a product is a view. Steps are the
morphisms that are not views (`Pair`, `Proj` of a product), in `topo_order`. A step reads the values its source
reaches through views and writes the values its target reaches through views — for arrays as `access_plan`'s
`reads` / `writes` give them (`read_values`, `slot_byte_sources` are the existing helpers); numbers and tokens by
the graph's edges, so every dependence the IR has is a dependence of the flow. Bytes: an array its elements × count
(the arithmetic `residence_plan` does: share it, do not copy it), a number its width, a bool 1, a token 0, an index
domain (`Iota`) 0. Work: the number of cells a step writes (1 for a number); where `static_plan`'s work accounting
already gives a morphism's steps, use that instead and say which you used.

Loops (`loop_structure`, `loop_plan`): the members of one canonical loop become **one** step of the enclosing plan
(`FlowKind::Loop`): it reads the values its members read that are made outside it, and writes the values made
inside it that the outside reads. Its `body` is the plan of one trip — the members as steps with the `LoopBack`
edges cut: the merge objects are values with no writer (what the trip begins with), `carried` pairs each with the
value that feeds its back edge. A nested loop is a loop of the body. `trips` from `trip_split` where counted.

Invariants (`FlowPlan::check`, for the plan and every body): acyclic in `steps` order — a step reads only values no
step writes, or values an earlier step writes; a value has at most one writing step; no step reads what it writes;
every index in range; `carried` pairs are (a value with no writer, any value).

Use the facts that exist (`access_plan`, `emission_plan`, `loop_structure`, `loop_plan`, `topo_order`,
`trip_split`). If one of them cannot give what a rule needs, report the gap; do not re-derive a fact privately.

Tests — `crates/mapal-rewrite/tests/flow_plan.rs` (where IR facts are tested on real programs; the generator is
`crates/mapal-rewrite/tests/testgen/`): `FlowPlan::check` holds for every program of **every generator family**,
raw and rewritten (bounded cases a family; count the programs, the loops and the nested loops seen and assert the
counts are not zero); hand-written programs with their expected plan: a chain, a fan-out, a guard (both arms are
steps), an in-place `Update` (two values), a `map` with a capture, a loop carrying an array (one loop step; the
body's `carried`), a nested loop, a call, a program with an effect (the token is a 0-byte dependence). Gate:
`-p mapal-ir -p mapal-rewrite` (heavy command).

## P — the map constructor (`crates/mapal-place`)

`crates/mapal-place/src/map/ends.rs`, `map/clock.rs`, `map/place.rs` (new; exported from `lib.rs`):

```rust
pub struct Ends { pub inputs: Vec<PlaceAt>, pub results: Vec<PlaceAt> }   // per Flow::inputs() / Flow::outputs(), in order
impl Ends { pub fn at(flow: &Flow, home: PlaceAt) -> Ends; }               // every input and result at one instance
pub fn check_ends(flow: &Flow, m: &Machine, map: &Map, ends: &Ends) -> Vec<Violation>;
// new variants: Violation::Misplaced { value }, Violation::Lost { value } — both Law::Paths

pub trait Clock {
    fn run(&self, m: &Machine, exec: ExecAt, work: u64) -> Time;            // an operation of `work` on this instance
    fn carry(&self, m: &Machine, e: MoveEdge, bytes: u64) -> Option<Time>;  // None: this edge cannot be timed
}
pub struct UnitClock;                       // work + 1, bytes + 1
pub struct FactClock { pub bound: Bound }   // ticks are picoseconds

pub fn place(flow: &Flow, m: &Machine, ends: &Ends, clock: &dyn Clock, seed: u64) -> Option<Map>;
```

- `check_ends` (model §5): an input's first stay (the one that begins at 0) is at `ends.inputs[i]` — `Misplaced`
  otherwise, also when it has none; a result has a *sourced* stay at `ends.results[i]` that holds at `map.span()`
  (`from ≤ span ≤ to`, and `to ≥ span`) — `Lost` otherwise. A value that is both an input and a result (nobody
  reads it) need only meet the input rule.
- `place`: start from the reference placer of `crates/mapal-place/tests/laws/placer.rs` (event-driven, law 5 by
  construction) and move it into the crate; it stays independent of `map/check.rs` (it may share nothing that
  decides a law beyond the graph's own `reaches`, `near`, `joins`, `path`, `room`). Changes: workers are the
  instances of `dispatch.unit` (at most 8 are used: say so in the doc) — plus, where no operation row is issued at
  or under the dispatch unit, the levels that issue a row, as now; inputs begin at their `ends`; after the last
  operation every result is brought to its end along `path` (a result already there stays); durations from the
  `Clock`; an edge the clock cannot time is not used; `None` when some operation has no worker that can have every
  operand in reach, or a result cannot reach its end. `seed` varies the worker choice as now (0: the first that
  fits earliest).
- `FactClock`: `run` — `work` flops over the best rate of the operation rows issued at or under the instance's
  level (`Op::rate` is flops a dispatch unit a clock; `Machine::ghz(bound)`), per instance; no row: `None`-like —
  return `Time::MAX / 4` so the placer avoids it, and document it. `carry` — a hardware edge: the cache side's
  `Reach` (bandwidth `bytes_per_ns`, else `total_bytes_per_ns`; plus `latency_ns`); a mover edge: its own facts
  (`MoverKind::Bulk { copy_ns .. }`, `Link { bytes_per_ns .. }`, `Lane { bytes .. }` with the destination's or
  source's `Reach`), through `Machine::cost` (`crates/mapal-place/src/machine/cost.rs`: the ADR-0050 primitives)
  where it already derives that primitive — read that file first and reuse it; no new table of numbers. `Fact`s
  are read at `bound` (`rate()` / `cost()`). Durations are at least 1 tick.

Tests: the law suite (`tests/laws.rs`) runs on the crate's `place` with `UnitClock` and `Ends::at(root)` and
still passes with its floors (the old test placer file is deleted, not kept beside); `tests/laws/ends.rs`: `place`
meets the ends on generated flows × machines (256 cases, floor); mutations — move a result's last stay off its end
(`Lost`), start an input elsewhere (`Misplaced`); a machine with a far memory nobody reaches as the home: inputs
come over the mover, results go back (hand-written, on `gen::hand`); `FactClock` on the toy machine: `carry` grows
with bytes, `run` with work, both at least 1, a faster bound never slower. Gate: the light command plus
`cargo test -p mapal-place --lib` in the same cap.

## B — the bridge (`crates/backends/llvm/src/place/`)

`crates/backends/llvm/src/place/flow.rs` (new):

```rust
/// The flow of a plan in the map's terms, and the tables back to the IR.
pub struct FlowIndex { pub values: Vec<ObjectId>, pub ops: Vec<mapal_ir::FlowKind> }
pub fn flow_of(plan: &mapal_ir::FlowPlan) -> (mapal_place::map::Flow, FlowIndex);
/// Where a program's data is before it runs and where its results go on this profile's machine.
pub fn home_of(p: &TargetProfile, m: &Machine) -> PlaceAt;      // the CPU machine's `ram`; the GPU machine's `host`
pub struct Mapped { pub flow: mapal_place::map::Flow, pub index: FlowIndex, pub machine: Machine, pub ends: Ends, pub map: Map }
/// The bridge: a map of `f` on the profile's machine graph, inputs and results at its home. None: no map exists.
pub fn map_of(ir: &CategoryIr, f: FuncId, p: &TargetProfile) -> Option<Mapped>;
```

`home_of` is the one piece of translation knowledge (place ids of each translation: `facts.rs` `HOST`, the CPU
machine's `ram` id — export a constant from `machine_cpu.rs`). If a GPU machine has no move edge from its device
memory back to `host` (results cannot return), that is a finding about the translation: add the edge only if the
profile carries its facts (the link's own bandwidth), else report it and test what does work.

Tests — `crates/backends/llvm/tests/map_bridge.rs` (GPU hidden; the generator as the other backend tests include
it): for a bounded sample of **every generator family** plus `examples/*.mapal`, raw and rewritten, × the machine
of every registry profile (CPU and GPU): `flow_of(flow_plan)` passes `Flow::check`; `map_of` is `Some`;
`map::check` and `check_ends` are empty; counts per family and per machine asserted non-zero. Loops: for each loop
of a program, the body's map composed with itself over `carried` (`Map::then`) has no law-1 violation (two
trips). One readable test prints the map of `examples/fir.mapal` on the detected host and on `rtx-5080` (operations,
where each value stays, the moves) — paste that output in the report. Where a real program has no map on a real
machine, that is the finding this test exists for: report the program, the machine and the reason; do not filter it
away. Gate: `-p mapal-backend-llvm -p mapal-place -p mapal-ir -p mapal-rewrite` (heavy command), `cargo fmt --all
--check`, `scripts/check_file_size.sh`.
