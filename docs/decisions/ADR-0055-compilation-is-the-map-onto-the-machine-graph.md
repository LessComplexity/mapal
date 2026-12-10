# ADR-0055: Compilation is the map of the category IR onto the machine graph — one graph for every kind of hardware, one map, bound in stages

Date: 2026-12-05 · Status: **accepted** (stated by the user, 2026-12-05; this record writes it down). Amends:
[ADR-0050](ADR-0050-the-machine-model-placement-by-one-cost-model.md) (D1, D2, D5, D6 and the order of its later
steps). Touches: [ADR-0054](ADR-0054-per-task-cpu-placement.md) (its runtime topology becomes an instance of this
graph), [ADR-0046](ADR-0046-math-builtins-and-target-realizations.md) (operations a target declares).
Work list: [`docs/drift-map.md`](../drift-map.md) D1, D2, D3.

## Context

ADR-0050 decided that compilation places the dataflow on a machine described by facts, with one evaluator and one
search. Three things were left unsaid, and the code drifted where they were:

1. **The machine was still described by kind.** The shipped description is a two-variant choice, a CPU or a GPU, the
   GPU in one vendor's terms; the open description of ADR-0050 covers matrix products on one vendor's GPUs and is
   switched off; the CPU has no description in it. The CPU placement of ADR-0054 reads its own, private topology.
2. **What the map is was not stated**, only that there is one. Without its laws nothing checks that a placement is a
   faithful image of the program, and a backend cannot translate it mechanically.
3. **When the map is computed was not stated.** ADR-0050 places at compile time against one machine's numbers. Two
   run-time mechanisms grew beside it (a device module picks among candidate kernels when it loads; the CPU runtime
   places tasks at dispatch), neither described as the same map.

The user's statement (2026-12-05), which this ADR records:

> Strip CPU / GPU from "core": both are cores with different ranks, parameters and connections to memories. Strip
> L1 / L2 / L3: those are storage locations with bandwidth and connections. A link from a core to a memory carries
> distance (latency); another kind of link carries data movement (storage → RAM → L3 → L2 → L1; a GPU core → its
> memories → VRAM), and links hold bandwidth and other facts. This represents FPGAs and ASICs without hard-coding
> them. We map the dataflow graph onto the machine graph: that is how we compile. It is the category IR's natural
> transformation onto the machine graph, computed on the category IR, so the backend connector translates it
> directly. It also translates dynamic facts: the same machine comes in different sizes (9970X / 9975WX / 9960X), all
> the same but for the numbers; this can be one executable that maps at run time using those generic facts.

## Decision

**D1 — One machine graph; no kinds.** A machine is a graph with two sorts of node and two sorts of edge, and nothing
else distinguishes one piece of hardware from another:

- **Executors** — anything that computes: a CPU core, an SMT thread, a GPU's unit, group or lane, an FPGA's pipeline
  stage, an ASIC's array. An executor has a rank and parameters (rates per operation, widths, modes) and the
  **operations** it offers, as rows (ADR-0050 D2; ADR-0046 for builtins).
- **Places** — anything that holds bytes: registers, a cache level, shared memory, RAM, VRAM, a file, a block RAM,
  an SRAM. A place has a capacity and its own behaviour (explicitly addressed, or a cache with its measured
  hit-against-distance curve).
- **Reach edges**, executor → place: the executor can use bytes that are there. The edge carries the distance —
  latency — and the bandwidth and transaction size of that use.
- **Move edges**, place → place: bytes can go from one to the other (storage → RAM → L3 → L2 → L1; host RAM → VRAM;
  a link between machines). The edge carries bandwidth, latency, who issues the move (the program, the hardware, a
  copy engine) and its granule.

"CPU", "GPU", "L2", "NUMA node", "FPGA" are names of subgraphs, for people; no decision reads them. ADR-0050 D2's
executors, places, movers and dispatch are this graph; where D2 or the code says more than this (a kind
discriminator, a device-query shape, level names such as chip / L2 / DRAM in `residence_plan`), this ADR governs. Every
fact keeps its provenance and interval (ADR-0050).

**D2 — Compilation is the map.** The category IR is a graph of values (objects) and operations (morphisms).
Compiling a program is giving a map from it onto the machine graph:

- each value → the place, or sequence of places over time, where its bytes live;
- each operation → the executor that runs it, the operation row that realizes it, and when;
- each edge of the dataflow (an operation reads or writes a value) → a path in the machine graph: a reach edge when
  the executor already reaches the value's place, otherwise move edges that bring the bytes within reach.

The map is the **schedule** of ADR-0050 D3, stated as a structure-preserving map. It must satisfy laws, each a
checked property (generated programs × generated machine graphs):

1. **Edges go to paths.** Every read and write has a path; a value read by an operation is, at that time, in a place
   its executor reaches. No path means the candidate is not a map.
2. **Composition.** The map of a composed flow is the composition of the maps of its parts: placing `f` then `g`
   means the same as placing `g ∘ f`, and its span is bounded above subadditively by `dur(f) + dur(g) + glue`
   (tightening and periodic pipelining can strictly beat the sum). This is what lets work merge into one
   kernel or split across executors without a separate notion of fusion.
3. **Naturality — rewrites commute with the map.** The IR's laws (the rewrites that preserve meaning) do not change
   what the placed program computes: mapping then rewriting equals rewriting then mapping **in meaning** (`run_G`),
   within the stated bound (ADR-0049) — not equality of histories, since a rewrite exists to change where and when
   work runs. A placement that changes values is not a placement.
4. **Capacity.** At every time, the distinct values' bytes mapped to a place fit it (`C1`, with soft-cache overflow
   priced separately in `CacheSoft` mode); the work mapped to an executor fits its resources (`C2`, covering
   non-zero-duration operations). Occupancy is derived from the map, never assumed.
5. **Independence is kept (active schedule).** The map is tight: no operation can start strictly earlier with its
   reads sourced, its writes fitting room, and its executor free. Operations the IR proves independent therefore
   share time whenever resources allow; the map never orders what the dataflow does not, except through a resource
   the machine graph shows they share.

**The best map** is the one of least predicted cost, by the one evaluator (ADR-0050 D4), over candidates generated
from the two graphs (D5 there). The cost of a mapped edge is read off the machine edges it uses: latency, bandwidth,
the cache curve of the place.

**D3 — Computed on the category IR; the backend translates.** The map is computed by target-independent code that
sees the IR's facts and a machine graph, and nothing else (`mapal-place`). A backend supplies two things: its
machine graph (declared, queried or measured), and a **translation** of a finished map into its language. A backend
makes no placement decision. Decisions that today live in a backend and read only IR facts and machine facts —
host or device, residency, grouping, CPU lane placement — are parts of the map and move there. A new target is a
graph and a translation; an FPGA or an ASIC declares its graph from its design.

**D4 — The map is bound in stages; one executable serves a family of machines.** A machine fact has a time at which
it becomes known:

| known at | examples | the map does |
| --- | --- | --- |
| compile time (the family) | the graph's shape, which operations exist, the instruction set | fixes structure: which candidates exist, the code of each |
| load time (this part) | how many executors, capacities, bandwidths, ranks — the numbers that differ between a 9970X, a 9975WX and a 9960X, or between two GPUs of one family | chooses among candidates and sets their parameters |
| dispatch time (this moment) | which executors are free, where each value's bytes are now, the load | places each piece of work |

The compiler evaluates what it can and leaves the rest as an **unresolved map**: the remaining choices, with the
cost terms that decide them, expressed over facts not yet known. The executable carries that — not a table of
choices per part — and the runtime finishes the map with the **same evaluator** over the same graph, given the
facts as they arrive. A compile for one exact machine is the special case where everything is known early. The
candidate kernels a device module picks from at load, and ADR-0054's placement of tasks at dispatch, are this
mechanism and are re-expressed in it; ADR-0054's private topology becomes the runtime's instance of the machine
graph, and "where a value's bytes are" becomes a fact on that graph that placement reads directly.

What may vary inside one executable is bounded by what was compiled: a family shares shape and operations. A
machine outside the family needs another compile (or falls back to the portable candidates).

**D5 — Order of work** (replaces the order of ADR-0050's "later steps"; the drift map carries the items):

1. The CPU as a machine graph — the cheapest proof that the description is not GPU-shaped (drift map D1.6, D3.5),
   starting from the topology ADR-0054 already reads.
2. The laws of D2 as property tests over generated programs and generated machine graphs.
3. Widen the mapped site from matrix products to cells, folds, windows, streamed units and loops; switch the
   evaluator on class by class as it matches or beats the rule table; retire rule flags as they become either a
   coordinate of the map or a machine fact (drift map D3).
4. The staged binding of D4: the unresolved map in the executable, the evaluator in the runtime.
5. Move hardware vocabulary out of the IR and the kind discriminator out of the profile (drift map D2, D1.5).
6. Then new targets, each as a graph and a translation.

## What does not change

ADR-0050's evaluator, search, provenance and evidence rules; "hardware is physical properties, never a name";
correctness as the flow and the bound (ADR-0049); the source stays the same on every target.

## Alternatives rejected

| Alternative | Why not |
| --- | --- |
| Keep describing machines by kind, with a model per kind | Every new kind is new code paths; an FPGA or ASIC has no kind to fall under. |
| Leave the map informal ("one mapping") | Nothing checks a placement is faithful; backends keep deciding. |
| A separate runtime placer with its own description | Two descriptions of one machine drift apart (it already happened once, ADR-0054). |
| One executable per part, or a table of choices per part | The parts of a family differ in numbers only; a table by part is hardware by name. |
| Decide everything at run time | Structure and code generation are far cheaper early; only late facts are bound late. |

## What would falsify it

A real target that cannot be written as executors, places, reach edges and move edges without a kind-specific
escape; a placement decision that needs a fact the graph cannot hold; a staged map whose run-time part costs more
than the difference between the parts it serves; a law of D2 that a correct, faster placement must break.

## Open

- The exact statement of the map in the category IR's own terms (`docs/spec/category-ir.md`): which functor, between
  which categories, and naturality with respect to which family of rewrites. D2 states the laws operationally; the
  formal statement is owed.
  *2026-12-05: stated in `docs/spec/category-ir.md` §8.6; D5.1 and D5.2 landed the same day (`docs/components/place/STATUS.md`).*
  *2026-12-06: mechanized in Lean 4 (4.36.0 core, zero `sorry`, standard axioms only) in `formal/mapal-place/`
  including `ZeroByte`, `Merge` (CSE + `fuse` clock gap), and `Periodic` (pipelined periodic loops beating `β^n`);
  D5.3 core capabilities (`Renaming`/`Site::alias_ab`, time-aware stay freeing & earliest-hop placement,
  constructive `Map::tighten`, contention/cache-miss-aware `eval_map` + `place_best`, `PeriodicMap`, and
  `schedule_to_map`) landed in `mapal-place` and `backends/llvm/src/place`.*
- The form of the unresolved map in an executable, and the cost of evaluating it at load and at dispatch (D5.4).
- How a value's current place is tracked at run time cheaply enough to be read at dispatch (D5.4).
- Switching shipped emission (`machine_place: false` in `rules.rs`) to translate finished `Map`s directly.
- Caches: `CheckMode::CacheSoft` and `eval_map` separate backed-cache soft capacity overflow (priced as DRAM miss
  traffic) from hard capacity limits; integrating measured hit-distance curves into `MapCost` for full-program
  search remains part of D5.3–D5.4.
