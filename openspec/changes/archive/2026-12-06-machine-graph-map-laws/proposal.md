# The machine graph, the CPU on it, and the map's laws (ADR-0055 D5.1, D5.2)

## Why

ADR-0055 (accepted 2026-12-05, amends ADR-0050) says a machine is one graph of executors, places, reach edges and
move edges, and compiling is the map of the dataflow onto it, with five laws. The drift map records where the code
is not that: the machine model has no CPU (D1.6, D3.5), the map and its laws are not stated in code, and the IR
names hardware levels (`Chip` / `L2` / `Dram` in `residence_plan`, D2.4).

## What changes

1. `mapal-place`: the graph view of `Machine` (instances, the reach rule, move edges, paths, well-formedness) —
   no kinds read. One stored fact added: `Place::direct` (the owner edge).
2. `mapal-place`: `Flow`, `Map`, the checker of laws 1, 4, 5, composition (`Map::then`, `Map::restrict`), and the
   five laws as property tests over generated flows × generated machine graphs.
3. The LLVM backend: `machine_of` returns a graph for a CPU profile, from the profile's facts and — for the
   detected host — the topology ADR-0054's runtime already reads (one reader, made public in `mapal-rt`).
4. `mapal-ir`: `residence_plan` keeps bytes and the working set only; the level names leave the IR and the backend
   reads the place from the machine graph (drift map D2.4). No emitted text changes.

Model: `docs/components/place/ARCHITECTURE.md`. Details per part: `design.md`.

## What does not change

The ADR-0050 evaluator and search, every shipped decision, every emitted program (text identical), the runtime's
placement decisions (ADR-0054's code still decides from its own order; re-expressing it on the graph is ADR-0055
D5.4).

## Not in this change

The `Flow` of a real program (the IR adaptor), `Schedule` → `Map`, the evaluator on a CPU machine, one graph
holding host and device, the staged binding (ADR-0055 D4), D2.1 – D2.3, D1.1 – D1.5.
