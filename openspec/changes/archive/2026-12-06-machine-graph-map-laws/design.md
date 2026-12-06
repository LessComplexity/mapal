# Design — the machine graph, the CPU on it, the map's laws

The model (objects, morphisms, the five laws) is `docs/components/place/ARCHITECTURE.md`; this file adds only what
an implementer needs beyond it. Three parts: **A** graph, **B** map and laws, **C** the CPU's translation and the
residence fact. Where this file and the model disagree, stop and report: do not pick one silently.

Rules for every part:

- No new code reads `ExecKind`, a level's or place's `name`, or `Machine::label`. Ids and edges only.
- No code file over 1,000 lines (`scripts/check_file_size.sh`); tests in their own modules / files.
- `cargo fmt --all` before handing off. No commit, no push.
- Each part flips its rows in `docs/components/place/IMPLEMENTATION.md` from `planned` to `built` with the exact
  `path:symbol`, and ticks its tasks in `tasks.md`.
- A real machine translation that fails `Machine::check` is a finding: fix the translation when the fact is wrong,
  report it otherwise. Never weaken a check to make a machine pass.
- Report at the end: what was built, the test commands run with their pass counts, every deviation from this
  design with its reason, and what is left open.

Commands (the machine overheats and freezes when oversubscribed; always inside the cap):

```bash
# light: mapal-place alone, in its own target dir (does not wait on another agent's build lock)
L="systemd-run --user --scope -q -p MemoryMax=16G -p CPUQuota=600% -- nice -n 19 env CARGO_TARGET_DIR=target/place-laws CARGO_BUILD_JOBS=6 RUST_TEST_THREADS=6"
$L cargo test -p mapal-place
# heavy: anything that builds the backend
W="systemd-run --user --scope -q -p MemoryMax=48G -p CPUQuota=1400% -p AllowedCPUs=8-15,40-47 -- nice -n 19 env CARGO_BUILD_JOBS=14 RUST_TEST_THREADS=14"
$W cargo nextest run --release --profile quick --no-fail-fast -p <crate> ...
```

Wait for a long command with one blocking call and read its summary once (tail / grep), never the full log.

## A — the graph (`crates/mapal-place`)

**A1. One stored fact.** `Place` gains `pub direct: bool` — "the owning level addresses this place directly: its
reach edge, with no cost of its own (the cost is in the operation rows and pipes)". Set it in every constructor in
the workspace: the GPU translation (`crates/backends/llvm/src/place/machine.rs`: `regs`, `smem`, `tmem` true;
`l2`, `dram`, `host` false), the toy machine (`crates/mapal-place/tests/toy/mod.rs`: `regs`, `smem` true; `l2`
false). The ADR-0050 evaluator does not read it; `Machine::rows` does not list it; no evaluator output may change
(`cargo test -p mapal-place` and the backend's `place` tests / `place_replay` pass unchanged).

**A2. `crates/mapal-place/src/graph.rs`** (new; exported from `lib.rs`):

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ExecAt { pub level: ExecId, pub index: u64 }
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PlaceAt { pub place: PlaceId, pub index: u64 }
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReachEdge { pub from: ExecId, pub to: PlaceId, pub facts: Option<Reach> } // None: the owner edge
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Issuer { Hardware, Mover(usize) }
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MoveEdge { pub from: PlaceId, pub to: PlaceId, pub by: Issuer }
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GraphError { /* one variant per reported defect, carrying the ids; impl Display */ }

impl Machine {
    pub fn instances(&self, e: ExecId) -> u64;
    pub fn is_above(&self, a: ExecId, b: ExecId) -> bool;        // `a` is an ancestor-or-self level of `b`
    pub fn up(&self, x: ExecAt, to: ExecId) -> Option<ExecAt>;
    pub fn covers(&self, a: ExecAt, b: ExecAt) -> bool;
    pub fn place_instances(&self, p: PlaceId) -> u64;            // owners × (a cache's instances, else 1)
    pub fn owner(&self, q: PlaceAt) -> ExecAt;
    pub fn room(&self, p: PlaceId) -> u64;
    pub fn reach_edges(&self, p: PlaceId) -> Vec<ReachEdge>;
    pub fn reaches(&self, x: ExecAt, q: PlaceAt) -> bool;
    pub fn near(&self, x: ExecAt, p: PlaceId) -> Option<PlaceAt>;
    pub fn moves(&self) -> Vec<MoveEdge>;
    pub fn joins(&self, e: MoveEdge, a: PlaceAt, b: PlaceAt) -> bool;
    pub fn path(&self, from: PlaceId, to: PlaceId) -> Option<Vec<MoveEdge>>;
    pub fn check(&self) -> Vec<GraphError>;
}
```

Details the model leaves to the code:

- A cache's `InstanceMap::Executor { per }` counts dispatch units (`dispatch.unit`) *within the owner instance*:
  local instance = (the unit's index − the owner's first unit) / `per`. It needs the dispatch-unit level at or
  below the cache's `exec` level, and `per × cache.instances ≥` units an owner holds: `check` reports either
  failing. For `x` above the unit level, `x` reaches every local instance some unit under `x` (and under the
  owner) maps to.
- `near` for `InstanceMap::Address` returns local instance 0 (every instance is reached; the first is taken); for
  `Executor` it needs `x` at or below the unit level; it returns `Some(q)` only when `reaches(x, q)`.
- `joins` for a mover: candidates for the issuer instance are the ancestor of each owner at the issuer level and
  the first descendant of each owner at the issuer level; the edge joins when one candidate covers both owners.
- `path`: breadth-first over `moves()`; `Some(vec![])` for `from == to`.

**A3. Tests.** Unit tests on the toy machine (`crates/mapal-place/tests/graph.rs`): instance counts; `up` /
`covers`; a lane reaches its own registers and its unit's scratchpad, not another unit's; a place with no edge is
reached by nobody; each instance map; `moves` from `backing` (both directions) and from movers; `joins`; `path`;
`check` is empty on the toy machine and reports each `GraphError` variant on a machine mutated to have exactly that
defect (one test a variant).

A machine generator in `crates/mapal-place/tests/gen/mod.rs` (shared with part B; proptest strategies): a level
tree of 1–5 levels that is a chain or has a second branch under the root; `per_parent` 1–6; 2–7 places — direct
scratchpads on random levels, caches with each instance map and backing chains, one large explicit root memory
reached directly by at least one level that issues an operation row (so every flow has a map), sometimes a far
memory nobody reaches, joined to the root memory by a mover the root issues; movers between places with random
issuer levels; one operation row for each of 1–2 "worker" levels; `dispatch.unit` valid for every `Executor` map;
`ExecKind`s assigned arbitrarily. Every generated machine passes `check`.

Property tests (`crates/mapal-place/tests/graph_props.rs`, ≥ 256 cases each): `check` is empty; `near(x, p) =
Some(q)` implies `reaches(x, q)`; `covers` is symmetric and `up` composes; every edge of `path` is in `moves()` and
consecutive edges chain; `reaches`, `near`, `moves`, `joins`, `path`, `check` give the same answers after every
`kind`, `name` and `label` is replaced (no kind is read).

## B — the map and its laws (`crates/mapal-place`)

**B1. `crates/mapal-place/src/map.rs`** (split into `map/flow.rs`, `map/check.rs`, `map/compose.rs` as size asks;
exported from `lib.rs`):

```rust
pub type ValueId = usize;
pub type FlowOpId = usize;
pub type Time = u64;
pub struct Value { pub bytes: u64 }
pub struct FlowOp { pub reads: Vec<ValueId>, pub writes: Vec<ValueId>, pub work: u64 }
pub struct Flow { pub values: Vec<Value>, pub ops: Vec<FlowOp> }
pub enum FlowError { Id { .. }, TwoWriters { value: ValueId }, SelfRead { op: FlowOpId, value: ValueId }, Cycle }
impl Flow {
    pub fn check(&self) -> Result<(), FlowError>;
    pub fn producer(&self, v: ValueId) -> Option<FlowOpId>;
    pub fn inputs(&self) -> Vec<ValueId>;
    pub fn outputs(&self) -> Vec<ValueId>;
    pub fn depends(&self, a: FlowOpId, b: FlowOpId) -> bool;
    pub fn independent(&self, a: FlowOpId, b: FlowOpId) -> bool;
    /// `g ∘ f`: for each `(vf, vg)` in `link`, `f`'s value `vf` is `g`'s input `vg` and keeps `f`'s id;
    /// `g`'s other values follow `f`'s in `g`'s order; `g`'s operations follow `f`'s.
    pub fn then(&self, g: &Flow, link: &[(ValueId, ValueId)]) -> Flow;
}
pub struct OpAt { pub exec: ExecAt, pub start: Time, pub end: Time }
pub struct Stay { pub at: PlaceAt, pub from: Time, pub to: Time }     // the bytes are there during [from, to)
pub struct MoveAt { pub value: ValueId, pub from: PlaceAt, pub to: PlaceAt, pub start: Time, pub end: Time }
pub struct Map { pub ops: Vec<OpAt>, pub stays: Vec<Vec<Stay>>, pub moves: Vec<MoveAt> }
pub enum Law { Paths, Composition, Naturality, Capacity, Independence }
pub enum Violation {
    Shape(String),
    Unreached { op: FlowOpId, value: ValueId }, Unwritten { op: FlowOpId, value: ValueId },
    Causality { op: FlowOpId, value: ValueId }, Unsourced { value: ValueId, stay: usize }, NoEdge { mv: usize },
    Over { place: PlaceAt, at: Time, bytes: u64, room: u64 }, Busy { a: FlowOpId, b: FlowOpId },
    Needless { op: FlowOpId },
}
impl Violation { pub fn law(&self) -> Option<Law>; }                  // Shape: None
pub fn check(flow: &Flow, m: &Machine, map: &Map) -> Vec<Violation>;
impl Map {
    pub fn empty() -> Map;
    pub fn span(&self) -> Time;
    pub fn then(&self, f: &Flow, next: &Map, g: &Flow, link: &[(ValueId, ValueId)], m: &Machine,
                move_ticks: &dyn Fn(MoveEdge, u64) -> Time) -> Option<Map>;
    pub fn restrict(&self, flow: &Flow, keep: &[FlowOpId]) -> (Flow, Map);
}
```

The laws are the model's §4, exactly. Details:

- `Over`: evaluated at every stay's `from`; a value with two overlapping stays at one instance counts once; one
  violation per place instance (the first time).
- `Busy`: intervals of positive length that intersect, on executor instances that cover one another.
- `Map::then`: "where the first map leaves a value" is its stay with the latest `to` (the last such in the list);
  "where the second expects it" is its first stay that begins at 0. Same instance: the two stays become one. Else
  the glue: moves along `m.path`, one after another from `self.span()`, intermediate instances chosen as the first
  instance of the intermediate place that the edge `joins` to the current one (candidates: instances whose owner
  covers the source's or the destination's owner); `None` when no chain of joined instances exists. All links'
  glue runs from `self.span()`; the shift is `self.span()` plus the longest link's glue. A true input of `g`
  (not linked) has its initial stay extended back to 0. The result's vectors are the concatenations (first's, glue,
  second's), so that `then` is associative on chains whose links join adjacent maps.
- `Map::restrict`: `keep` is dependence-closed (a kept operation's producers are kept); values are those the kept
  operations read or write, renumbered in order; their stays and moves are kept as they are.

**B2. Test support** (`crates/mapal-place/tests/laws/`, each file under the cap). These are test instruments:
nothing here is a cost model or a placement rule of the compiler.

- `flows.rs`: generated flows — 1–12 operations in layers, 1–3 reads from inputs or earlier values, 1–2 writes,
  bytes 1–4096, work 0–1000; chains, fan-out, fan-in, independent paths. Every flow passes `Flow::check`.
- `placer.rs`: a deterministic reference placer `place(flow, machine, seed) -> Map`. Workers are instances (at
  most 8 a level) of every level that issues an operation row. Operations in a seeded topological order; a worker
  by the seed; each read brought within reach by moves along `path` into a reached place with room, else read
  from the root memory; each write to the nearest reached place with room, else the root memory; stays last to
  the end of the map (nothing is freed); an operation starts at its earliest fit (law 5's rule). An operation
  takes `work + 1` ticks, a move `bytes + 1`. On a generated machine it always returns a map.
- `exec.rs`: `eval(flow, funs) -> Vec<u64>` (a value is a hash of its operation's function, the write's position
  and the read values; an input a hash of its id) and `execute(flow, machine, map, funs) -> Result<Vec<u64>,
  String>` — the literal run: bytes exist only where a stay with a source holds them; a move copies what is at
  its `from` when it starts; an operation reads each value from a place instance its executor reaches that holds
  it at `start`, and fails when there is none.
- `rewrite.rs`: the meaning-keeping rewrites on a flow with its functions — rename (a permutation of ids), fuse
  (an operation into the only reader of its one result), merge (two operations with the same function and reads)
  — and each one's action on a map, partial where the map does not allow it (fuse: both on one executor instance
  with nothing on a covering instance between them; merge: every reader of the dropped results reaches a stay of
  the kept ones).

**B3. The laws as property tests** (`crates/mapal-place/tests/laws.rs` + `tests/laws/`, generated flows ×
generated machines, ≥ 256 cases each; a test that is vacuous on most cases counts and asserts its hits):

1. *Paths*: `check(flow, m, place(..))` is empty. Each mutation of a valid map yields exactly the violation it
   should and `execute` fails or differs where the law says bytes are missing: drop a move (`Unsourced`), move a
   stay to an instance the reader does not reach (`Unreached`), drop a write's stay (`Unwritten`), start a reader
   before its producer ends (`Causality`), a move over a non-edge or between unjoined instances (`NoEdge`).
2. *Composition*: for `f`, `g` and links from `f`'s outputs to `g`'s inputs, `place(f).then(place(g))` is `Some`
   on machines where the root memory joins every place used, has no law-1 violation, has span `span(f) + glue +
   span(g)`, and executes to `eval(f.then(g))`'s outputs when it has no `Over`; `then` is associative on chains
   with adjacent links and `Map::empty()` is its identity; `restrict` to a dependence-closed prefix has no law-1
   or law-4 violation and executes to that prefix's values. A hand-written case shows law 5 is not preserved by
   `then` (the seam) nor by `restrict`.
3. *Naturality*: for each rewrite `r`, `place(r(F))` and (where defined) `r`'s action on `place(F)` have no law-1
   or law-4 violation and execute to the same outputs as `eval(F)` (outputs matched through `r`). Faithfulness:
   every map with no violation executes to `eval(flow)`.
4. *Capacity*: shrinking a used place's room below what a valid map holds there gives `Over` at that instance;
   two operations forced onto covering instances at one time give `Busy`.
5. *Independence*: no `Needless` on `place(..)`; delaying one operation of a valid map (and everything that
   depends on it) by one tick with no new reason gives `Needless` for it; two independent operations on two free
   workers may share a time (a hand-written case where they do), and on one worker one waits with no violation.
   A hand-written case exercises the room reason (an operation that waits because its write's place is full).

## C — the CPU's translation and the residence fact (`crates/backends/llvm`, `crates/mapal-rt`, `crates/mapal-ir`)

**C1. The host topology, one reader.** `crates/mapal-rt/src/host.rs` (new, `pub`): 

```rust
/// ADR-0055 D5.1: the topology the runtime reads for placement (ADR-0054), as numbers a machine translation takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostTopology {
    pub cpus: u64, pub cores: u64, pub smt: u64,          // logical CPUs the process may run on; their cores; CPUs a core
    pub domains: u64, pub domain_cores: (u64, u64),       // L3 domains; fewest and most cores a domain
    pub l3_bytes: u64,                                    // one domain's L3 (0: unread)
    pub nodes: u64, pub rank: (u32, u32),                 // memory nodes; lowest and highest core rank (0: unread)
}
pub fn host_topology() -> Option<HostTopology>;           // from topo::read_cpus(); None where that is None
```

A pure function from `&[Cpu]` does the arithmetic and is unit-tested on hand-written CPU lists (a 4-domain part
with unequal ranks, an SMT part, a one-domain part, unread L3). The runtime's own placement code is not touched.

**C2. The profile carries what the host read.** `TargetProfile` gains `pub host: Option<HostTopo>` (a `Copy`
struct beside `L1d` in `crates/backends/llvm/src/profile/facts.rs`: `l3_bytes`, `l3_cores` (cores a domain),
`domains`, `nodes`, `queried: bool`). Hand-written profiles state `None`; the detected Linux profile
(`profile/detect.rs`) fills it from `mapal_rt::host_topology()` with `queried: true`. No emitted text reads it
(check: no golden, snapshot or emitted comment changes).

**C3. `machine_of` returns a graph for a CPU profile.** `crates/backends/llvm/src/place/machine_cpu.rs` (new):
`pub(super) fn cpu_machine(p: &TargetProfile) -> Machine`; `machine_of` returns it when the profile has no device.
Built from the profile's facts only — a number the profile does not carry is a `Fact::nominal` with a wide
interval and a reason, never a value presented as measured or queried; a fact with no honest nominal is left out
(`pipes`, `prims`, `atomics` empty; no SME row yet — list it as open). Source of a geometry fact: `Src::Queried`
when `p.host` says `queried`, else `Src::Declared("the profile")`; the dispatch probe's numbers are
`Src::Measured("host dispatch probe")`.

- Levels: `machine` (1) → `core` (`p.cores()`, else nominal 1 in [1, 1024]: "bound at load, ADR-0055 D4") →
  `thread` (`smt`) → `vector` (1) → `lane` (`vec_bytes / 4`). `dispatch.unit` = `core`.
- Places: `vregs` (owner `thread`, `vec_regs × vec_bytes`, explicit, `direct`); `l1d` (owner `core`, a cache,
  when `p.l1d` is known; backing `l2`); `l2` (a cache: owner `core` when `l2_cores == 1`, else owner `machine`
  with `Executor { per: l2_cores }`; backing `l3` or `ram`); `l3` (when `p.host` gives it: owner `machine`,
  `instances = domains`, `Executor { per: l3_cores }`; backing `ram`); `ram` (owner `machine`, explicit, not
  direct; capacity nominal: not read). Each cache and `ram` has a reach edge from `core`: `ram`'s bandwidth is
  the dispatch probe's `bytes_per_ns` where measured; every other bandwidth and latency nominal. A cache's cyclic
  keep is nominal at its size (no keep sweep on a CPU yet).
- One operation row: the FMA lane (`1 × 1 × 1`, issued by `lane`, operands and accumulator in `vregs`, one operand
  also from the innermost cache), its rate the dispatch probe's `flops_per_ns` a core where measured (the model's
  clock for a CPU machine is declared 1 GHz: rates are per ns), else nominal.
- Movers: the vector load (innermost cache → `vregs`) and store (`vregs` → innermost cache), issued by `thread`,
  mirroring how the GPU translation states its lane load.
- Dispatch: the pool — `Start::Stagger` (the host wakes lanes in turn), one `Plain` launch at the probe's
  `dispatch_ns` where measured; everything else nominal or absent.

Every existing caller of `machine_of` / `place::search::machine` behaves exactly as before for a CPU profile; where
a caller relied on `None`, it now says why it stops: no lowering is declared for a CPU machine's rows yet
(ADR-0055 D5.3). `machine_place` stays off.

Tests (`crates/backends/llvm/src/place/tests.rs` is 879 lines: add a new test module file): `Machine::check` is
empty for the machine of **every** profile in the registry, GPU and host, and of the detected host when there is
one; the CPU machine of the detected host has an `l3` place whose instances × `per` cover its cores; no numeric
fact of a hand-written host profile's machine is `Measured` or `Queried` unless the profile carries it; `rows()` of
the detected host's machine prints (the marked rows are the CPU calibration work list — paste the list in the
report); the GPU machines' `rows()` are unchanged by part A.

**C4. The residence fact names no level (drift map D2.4).** `crates/mapal-ir/src/residence.rs`: remove
`enum Residence` and `ResidencePlan::at`; keep `bytes` and `working_set`; add `has_bytes(o) -> bool` (the old
`Chip` case is `!has_bytes`). Reword the module doc: the fact is the bytes and the peak live bytes over the
value's interval; where they live is the machine's. Backend: one helper in `crates/backends/llvm/src/place/`
(new small file) —

```rust
/// Where `o`'s bytes are when its reader runs: `cache` while its working set fits `room`, else the cache's
/// backing place; `None` for a value with no array bytes (it is in the reader's registers).
pub(crate) fn lives_in(m: &Machine, res: &ResidencePlan, o: ObjectId, cache: PlaceId, room: u64) -> Option<PlaceId>
```

— and every reader of `Residence::*` (`place/site.rs`, `func/resident/emit_site.rs`, `func/flow/emit_unit.rs`,
`func/flow/slices.rs`, `func/stream/choice.rs`; `crates/mapal-rewrite/tests/residence_plan.rs`) goes through it or
through `working_set`, **with the capacity each site passes today, unchanged**. Two sites pass the measured keep
and three the nominal L2 size: keep that as it is and list the five sites in the report (unifying them changes
decisions and needs an A/B). The device's machine comes from the memo `place::search::machine`. **No emitted text
may change**: the backend's golden, snapshot and `place_replay` tests pass with no snapshot update, and
`python3 benches/local/suite_diff.py <scratch dir> --base HEAD` reports no differing program (run it once, capped;
if it cannot run here, say so and rely on the goldens). If identity cannot be kept, stop part C4 and report.

Gate for part C: `$W cargo nextest run --release --profile quick --no-fail-fast -p mapal-ir -p mapal-rt
-p mapal-place -p mapal-backend-llvm -p mapal-rewrite`, `cargo fmt --all --check`, `scripts/check_file_size.sh`.
