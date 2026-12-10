# Placement — `mapal-place`

Intent: [ADR-0050](../../decisions/ADR-0050-the-machine-model-placement-by-one-cost-model.md) as amended by
[ADR-0055](../../decisions/ADR-0055-compilation-is-the-map-onto-the-machine-graph.md). A machine is one graph;
compiling is giving a map of the dataflow onto it; the map has five laws. This file is the model; the code that
realizes each row is in [`IMPLEMENTATION.md`](IMPLEMENTATION.md).

Created 2026-12-05. Before it the crate had no component folder: ADR-0050 and the crate's own module docs were its
only description. The evaluator, the search, reuse and the LRU simulation (ADR-0050 D3–D5) are unchanged by this
file and are described by their module docs; the sections below state what ADR-0055 adds.

The crate depends on nothing (no `mapal-ir`): it reads a machine and a neutral description of the dataflow
(`Flow`). Whoever sees the IR builds the `Flow` (§5: the IR fact `flow_plan`, converted where both are visible).
This keeps the crate usable by the runtime (ADR-0055 D4).

## 1. `Dat` — the objects

| Object | Semantics |
| --- | --- |
| `Machine` | ADR-0050 D2, existing: executor **levels** in a tree (`Exec`, `per_parent` instances under each parent instance), places, capacity groups, unit resources, pipes, operation rows, movers, dispatch. Every number a `Fact` (value, interval, source). `label` is display only |
| `ExecAt { level, index }` | one executor **instance**: the `index`-th instance of its level on the whole machine, `index < instances(level)`. Instance `i` of a level is child `i % per_parent` of instance `i / per_parent` of the parent level |
| `PlaceAt { place, index }` | one place **instance**. A place has one *owner* instance per instance of its `exec` level; an explicit place has one instance per owner (`index` = the owner's index); a cache has `cache.instances` instances per owner (`index = owner · cache.instances + local`) |
| reach edge | executor level → place (ADR-0055 D1): an explicit `Reach` in `Place::reach` (bandwidth, latency, granule), or the **owner edge** of a place with `Place::direct` — the owning level addresses it with no cost of its own (registers, a scratchpad: the cost is in the operation rows and pipes) |
| `MoveEdge { from, to, by }` | place → place (ADR-0055 D1). Derived, never stored twice: `Place::backing` gives a hardware edge in both directions (a miss fills `backing → place`, an eviction writes `place → backing`; `by: Issuer::Hardware`); each `Mover` gives one edge `from → to` (`by: Issuer::Mover(i)`) |
| `GraphError` | one way a `Machine` is not a well-formed graph (including `ZeroKind::KeepPerInstance` when a cache's `keep.cyclic < instances`, which would give `room == 0`) |
| `Flow` (`map::Flow`; the crate root's `Flow` is the evaluator's) | the dataflow as the map reads it: values (bytes) and operations (the values each reads and writes, its work). A DAG; a value is written by at most one operation. **A value of zero bytes** (a token, an index domain, a clock fence) holds nothing: it only orders. Ordered-port IR graphs (`CategoryIr`, Lean `OFlow`) erase operand order/multiplicity to `Flow` soundly for placement (`OFlow.eval_ordered`); algebraic rewrites stay on `CategoryIr` |
| `Renaming` | a value-merging map `to: ValueId*` for aliasing (`PMap.rename_valid`): only inputs may share an image, preserving validity and counting merged room once |
| `Map` | ADR-0055 D2: per operation an executor instance and an interval (`OpAt`); per value its stays — a place instance and an interval each (`Stay`); the moves (`MoveAt`: a value from one place instance to another over an interval). Time is `u64` ticks; `Map::dur` is `max(ops.end, moves.end, stays.to)` (the `(B3)` bound) |
| `CheckMode` | `Strict` (hard `(C1)` on every place) or `CacheSoft` (hard `(C1)` on `Mgmt::Explicit`; `Mgmt::Cache` with `backing` prices excess over `keep` as miss traffic) |
| `MapCost` | contention-aware physical evaluation of a `Map` on a `Machine`: span, compute, move, contention and cache-miss time, peak occupancy and moved bytes |
| `PeriodicMap` | a pipelined loop schedule `(body, body_map, carried, ii, depth, init_moves, drain_moves)` whose `unfold(n)` yields a Law-1/Law-4-valid `Map` with cross-iteration overlap |
| `Violation` | one place where a `Map` breaks a law (`Violation::law()` names it) |

No object names a kind of hardware. `ExecKind` (existing) labels a level's role for the ADR-0050 evaluator's
lookups; nothing in §2 below reads it, and no new code may.

## 2. `Trn` — the morphisms

**The graph** (`graph.rs`). All total unless marked.

| Morphism | Signature | Partiality | Semantics |
| --- | --- | --- | --- |
| `instances` | `Machine × ExecId → u64` | total | instances of a level on the machine: the product of `per_parent.v` from the level to its root |
| `up` | `Machine × ExecAt × ExecId → ExecAt?` | partial | the ancestor instance at a level (`x` itself for its own level); none when the level is not an ancestor-or-self level |
| `covers` | `Machine × ExecAt × ExecAt → bool` | total | the two instances are on one root path: one is the other's ancestor-or-self |
| `owner` | `Machine × PlaceAt → ExecAt` | total | the owner instance of a place instance |
| `room` | `Machine × PlaceId → u64` | total | bytes one instance holds: an explicit place its `capacity.v`; a cache its measured cyclic keep ÷ its instances (the keep, never the nominal size) |
| `reach_edges` | `Machine × PlaceId → ReachEdge*` | total | the explicit edges and, for a `direct` place, the owner edge from `place.exec` |
| `reaches` | `Machine × ExecAt × PlaceAt → bool` | total | **the instance rule**: some reach edge of the place leaves a level on one root path (in the level tree) with `x.level`, and the instances agree — explicit place: `covers(x, owner(q))`; cache: `covers(x, owner(q))` and `q`'s local index is one its instance map gives `x` (`One`: 0; `Address`: any; `Executor { per }`: `u / per` for a dispatch unit `u` at, above or under `x`, counted within the owner) |
| `near` | `Machine × ExecAt × PlaceId → PlaceAt?` | partial | the one instance of a place `x` uses when the place's owner level is `x.level` or above it and the instance map gives one; none otherwise |
| `moves` | `Machine → MoveEdge*` | total, **deduced** | the move edges (object table) |
| `joins` | `Machine × MoveEdge × PlaceAt × PlaceAt → bool` | total | the edge connects these two instances: hardware — `covers(owner(a), owner(b))`; a mover — some instance of its `issuer` level covers both owners |
| `path` | `Machine × PlaceId × PlaceId → MoveEdge*?` | partial | a shortest sequence of move edges from one place to another (empty for the same place); none when there is none |
| `check` | `Machine → GraphError*` | total | well-formedness (below); empty means a graph |

`check` reports: an id out of range (executor parent, a place's `exec` / `backing`, a `Reach::from`, a mover's ends
and issuer, an operation's `exec` and homes, `dispatch.unit`, a capacity group's or resource's place); a parent not
listed before its child; `per_parent`, a capacity, a cache's instances, line, cyclic keep, per-instance cyclic keep (`keep.cyclic < instances`), or an `Executor { per }`
of 0; a fact whose value is outside its own interval; a backing chain that returns to its start; a mover from a
place to itself; a reach edge with neither of its two rates positive (one may be left unstated as 0), or a negative latency; a reach edge from a level that is on no root path with the place's owner level; and a place no executor can ever use — neither
reached (an explicit edge or `direct`) nor joined by move edges, transitively, to a reached place.

**The map** (`map.rs`).

| Morphism | Signature | Partiality | Semantics |
| --- | --- | --- | --- |
| `Flow::check` | `Flow → FlowError?` | total | ids in range; a value written at most once; no operation reads what it writes; acyclic |
| `producer`, `inputs`, `outputs`, `depends`, `independent` | on `Flow` | total | the writer of a value; values no operation writes / reads; `a` transitively reads what `b` writes; neither depends on the other |
| `Flow::then` | `Flow × Flow × (ValueId, ValueId)* → Flow` | total | `g ∘ f`: `f`'s value is `g`'s input for each link; `g`'s other ids follow `f`'s |
| `Flow::rename`, `Map::rename` | `Flow × Renaming → Flow?` / `Map × Flow × Renaming → Map?` | partial | merges aliased inputs (`Merges`: no non-input merged, equal bytes); preserves validity and takes merged room once (`PMap.rename_valid`) |
| `check`, `check_with` | `Flow × Machine × Map [× CheckMode] → Violation*` | total | **the laws 1, 4, 5 and the map's shape** (§4); `Strict` checks hard `(C1)` everywhere, `CacheSoft` treats `Mgmt::Cache` `keep` as soft no-miss capacity |
| `Map::span`, `Map::dur` | `Map → Time` | total | `span`: last end of an operation or a move; `dur`: last end of an operation, move or stay (`(B3)` bound) |
| `Map::then` | `Map × Map × … → Map?` | partial | the map of `g ∘ f` from maps of `f` and `g` (§4, law 2); none when a link names a non-input of `g`, a linked value has no valid leaving stay without breaking `(C1)`, or no path joins its instances |
| `Map::restrict` | `Map × Flow × ops → (Flow, Map)` | total | the sub-flow of a dependence-closed set of operations and the map's part on it |
| `Map::tighten` | `Flow × Machine × Map → Map` | total | constructive Proposition 8.1: advances operations until Law 5 holds, preserving Laws 1 and 4 and never increasing `dur` |
| `eval_map` | `Flow × Machine × Map × Bound → MapCost` | total | contention-aware physical cost over concurrent intervals of `Map`, including `Mgmt::Cache` overflow misses to `backing` |
| `place_best` | `Flow × Machine × Ends × Bound → (Map, MapCost)?` | partial | generates valid candidate maps, tightens each, and selects the minimum `eval_map` candidate |
| `PeriodicMap::unfold` | `PeriodicMap × usize → (Flow, Map)?` | partial | unfolds `n >= 1` pipelined loop trips at initiation interval `ii` and ring `depth` into a Law-1/Law-4-valid `Map` |
| `schedule_to_map` | `Machine × Site × Schedule × Declared × Bound → ExpandedSite?` | partial | expands an ADR-0050 `Schedule` onto a concrete `Map` on `Machine` with disjoint sub-executor slices per concurrent slot (`per_unit`) |

## 3. `Loc` and `Trm`

Compile time only, one process: no `Loc` or `Trm` of its own. The model *describes* locations (places, executors)
and transmissions (reach, move edges) of the target; that is its data, not its deployment.

## 4. Composition rules — the five laws (ADR-0055 D2)

`check` returns no violation exactly when the map has the right shape (one `OpAt` an operation, one stay list a
value, every id and instance index in range, no interval that ends before it starts) and:

1. **Edges go to paths.** For every operation `o`:
   - *read* of `v`: one stay of `v` covers `[o.start, o.end)` at a place instance `o.exec` reaches
     (`Unreached` otherwise; an operation of no length needs the stay to hold its instant), and `o.start` is not
     before `v`'s producer ends (`Causality` — a consequence, reported beside the others: a read before its
     producer ends is always also `Unreached` or reads an `Unsourced` stay);
   - *write* of `v`: a stay of `v` begins at `o.end` at a place instance `o.exec` reaches (`Unwritten`).
   Every stay has a source (`Unsourced` otherwise), and "has a source" is the least such property — bytes do not
   appear out of a cycle of moves: the stay begins at its value's producer's end **at a place instance the
   producer's executor reaches**; or its value is an input and it begins at 0; or a move of that value into its
   place instance ends when it begins and a stay **that itself has a source** at the move's `from` covers the
   move's interval. Every move runs over a move edge of the graph that joins its two instances (`NoEdge`).
   *A value of zero bytes has no bytes to be anywhere:* it has no stay and no move in a map (`Shape` otherwise);
   reading it asks only that the reader start at or after its producer's end (`Causality`), writing it asks
   nothing, and law 5 counts it within reach from its producer's end on. A token therefore orders effects without
   travelling.
   Two things this law leaves to the map. *The ends are the map's own:* an input may begin at 0 at any place
   instance, and a result nobody reads may be dropped the moment it is written (a stay of no length); a caller
   that knows where the inputs are and where the results must be adds that as a condition on the first and last
   configuration (§5). *A move of a value that is not at its `from` carries nothing:* no violation — nothing can
   read what it did not bring — only waste the cost shows.
2. **Composition.** `Map::then` of a map of `f` and a map of `g` requires every linked `vg` to be an input of `g`
   (`g.producer(vg).is_none()`). It shifts the second map past `self`'s boundary plus the glue, and merges **every**
   stay of `vg` beginning at `0` at a target place instance with an existing stay of `vf` at that instance (preferring
   one already holding to `self.span()`, or extending a stay only when `(C1)` allows it across `[s.to, s0)`), emitting
   deduplicated glue moves per `(vf, target)` along `path` only where no stay already resides at `target`. Then: it has
   no law-1 violation when the two maps have none; its span is `span(f) + glue + span(g)`; associativity holds on
   valid boundary-respecting maps (`check_goes`, including when the middle map has duration 0) and the empty map is its
   identity; law 4 holds wherever the bytes the first map leaves and the second's fit together — checked, never assumed.
   `Map::restrict` of a map with no law-1 or law-4 violation has none on any dependence-closed set. Law 5 is **not**
   preserved by `then` or `restrict` (the seam is a wait no resource explains; a removed operation was another's reason):
   it is restored by `Map::tighten` or the placer on the whole flow.
3. **Naturality.** A rewrite of the flow that keeps its meaning (renaming; fusing an operation into the only
   reader of its result; merging two equal deterministic operations) has an action on maps, and the two ways round the
   square give maps of the rewritten flow that compute the same outputs (and on any `DepClosed` sub-flows keeping a
   value of equal meaning, across distinct machines — `Cocone.lean`). The witness is execution: a map with no
   law-1 violation, executed literally, computes what the flow computes with no machine (`Faithful.lean`, mechanized).
   **Fusion clock caveat (`Fusion.lean`):** lifting fusion onto an existing map stretches the fused op over
   `[start(a), end(b))`, including any idle gap `[end(a), start(b))`, so it need not respect a `Clock` or Law 5; a
   cost-driven placer prices fused candidates by re-scheduling them fresh rather than via `PMap.fuse`.
4. **Capacity.** At every instant the bytes of the **distinct** values staying at a place instance are at most its `room`
   (`Over` — counted once per value, never per stay), and operations of positive length on executor instances that cover
   one another do not overlap (`Busy`). In `CheckMode::CacheSoft`, `Mgmt::Explicit` places keep hard `(C1)` while
   `Mgmt::Cache` places with `backing` treat `room = keep` as no-miss capacity and price excess bytes as `backing` misses
   in `eval_map`.
5. **Independence is kept.** An operation waits only for a reason the graph shows. Let `d = o.end − o.start`.
   `o` could have started at `t` when all three hold: every read has a **sourced** stay at a place instance `o.exec`
   reaches that covers `[t, t + d)` (the bytes are within reach for the whole run, not only at its start); when `d > 0`,
   no other operation of positive length on an executor instance that covers `o.exec` overlaps `[t, t + d)` (an instant
   operation `d = 0` overlaps nothing, matching `Busy` and Lean `Tight.lean`); and no place instance where one of `o`'s
   writes first stays would be over its room with that write there from `t + d` until its stay now ends. A map breaks
   the law (`Needless`) when `o` could have started at some `t < o.start`. Law 5 is an active-schedule property
   (restorable by `Map::tighten`, Proposition 8.1), **not** a TCB correctness requirement: hardware schedules with
   deliberate occupancy throttling or warp barriers are verified by Laws 1 and 4 (`check_with(..., CacheSoft)`).

Coherence (FRAMEWORK §4.5) this component must keep: the move edges are deduced from `backing` and `movers`, never
stored beside them; the reach rule is one function, used by the checker and by every placer; a backend's
translation (`machine_of`) is the only target-specific input.

## 5. The bridge from a program (ADR-0055 D5.3, first step; added 2026-12-05)

§1 – §4 state the map for a `Flow` someone hands over. This section states where the `Flow` of a real program comes
from, where a real program's data begins and ends, and how a map of it is made. Nothing here decides anything in
the shipped compiler: no emitted text reads a map.

| Object | Semantics |
| --- | --- |
| `FlowPlan` (`mapal-ir`, a stored fact: `CategoryIr::flow_plan`) | the dataflow of one function as a placement reads it. **Values**: the objects that are not products (a product is a view: `emission_plan`), each with its bytes (an array its elements, a number its width, a token none). **Steps**, in `topo_order`: each morphism that is not a view (`Pair`, `Proj`), with the values it reads and writes — through views, as `access_plan` gives them — and its work; each canonical loop collapsed to **one** step (it reads what its members read from outside the loop, writes what the outside reads from it). **Loops**: per collapsed loop, the `FlowPlan` of one trip of its body (back edges cut) and the `carried` pairs (the value a trip begins with, the value the trip leaves for the next), with the trip count where `trip_split` knows it |
| `Ends { inputs, results }` | where the bytes of a flow are before it runs and where its results must be after: a place instance per input and per result |
| `Clock` | how long an operation takes on an executor level and a move takes over an edge. `FactClock`: read off the machine's own facts at one `Bound` (the operation rows' rates, `Machine::cost` for loads, copies and stores, else the edge's `Reach`); `UnitClock`: `work + 1` and `bytes + 1` ticks, for tests |
| `Violation::Misplaced { value }`, `Violation::Lost { value }` | the ends are not met (law 1) |

| Morphism | Signature | Partiality | Semantics |
| --- | --- | --- | --- |
| `flow_plan` | `CategoryIr × FuncId → FlowPlan` | total | the fact above; besides the graph's edges, the work a gated guard's arms fire reads the guard's condition (`guard_plan`: it must not run before the comparison), and each step carries its `clock_epoch`. Invariants (tested on every generated program, raw and rewritten): acyclic; a value has at most one writing step; no step reads what it writes; a step reads only inputs and values of earlier steps |
| `flow_of` | `FlowPlan → Flow × index` | total | the same flow in the map's terms, with the tables back to objects and morphisms (in the backend today: the one crate that sees both). **Clock fences become dependences**: a step of epoch `e` (`FlowStep::epoch`: the clock reads before it) reads a zero-byte fence the `e`-th clock read writes, and the next clock read reads a zero-byte value of its own that each step of epoch `e` writes (one value a step: a value has one writer) — so no map runs work on the wrong side of a clock read. A step the data already orders against that read draws no fence: a loop that holds a clock read stands in the epoch before it, and what reads the loop's result is ordered by that result |
| `check_ends`, `check_goes` | `Flow × Machine × Map × Ends → Violation*` | total | `check_ends`: each input's first stay is at its given instance from 0 (`Misplaced`) and each produced result has a sourced stay at its given instance holding at `span` (`Lost`); `check_goes` additionally checks `(B3)` (`s.to <= dur`), move bounds, and passthrough input-results holding to `dur` |
| `place` | `Flow × Machine × Ends × Clock → Map?` | partial | **a time-aware map constructor**: operations in dependence order on instances of the dispatch unit, each operand kept or brought within reach along `path` (stopping at the earliest reached hop), each result written to the nearest reached place with time-aware room, stays freed after last use (after final reader / move / delivery), results brought to their ends, every wait explained (law 5). The map it returns has no violation of `check` or `check_ends` |
| `map_of` | `CategoryIr × FuncId × TargetProfile → (Flow, Machine, Map)?` | partial | the bridge: `flow_plan`, `machine_of`, the machine's home memory for both ends (a translation states it: the CPU's `ram`, the GPU machine's `host`), `place` with the `FactClock` |

Rules:

- **A loop is its body composed with itself** (law 2): the map of `n` trips is `Map::then` of the body's map `n − 1`
  times over `carried`; the glue is the moves of the carried state, none where a trip leaves it where the next
  reads it. Tested on the loops of generated programs for two trips. How the trip count binds late (ADR-0055 D4)
  is open.
- **A guard's arms are both placed**; one runs. Capacity is therefore checked for the worst case.
- **A call is one step** of the caller's flow; the callee has its own `FlowPlan`. A loop inside a loop is always this
  case: lowering makes the inner loop a function, so a body's plan has no loop of its own.
- **An in-place update is two values** (the array before, the array after) that a map may keep at one place
  instance: the stay of the first ends where the stay of the second begins, and no move is needed.

## 6. Open

- Wiring `place_best` / `eval_map` into a shipped backend decision (`rules.rs` `machine_place` stays off until an
  end-to-end A/B matches or beats the rule table, ADR-0055 D5.3).
- One graph holding the host and a device together (two executor subtrees under one root, the link a move edge):
  the rules above are stated for it (`joins` by an issuer covering both owners); no translation builds it yet, and
  the ADR-0050 evaluator's lookups by level role do not read it.
- Loops of unknown trip count (`trips: None`) and staged compile/load/dispatch binding (ADR-0055 D4).
- CPU calibration (`Machine::rows` marked rows) and SME rows in `machine_cpu.rs`.
- Full Lean mechanization of the `FactClock` / `eval_map` contention model and default-float-face bounds.
