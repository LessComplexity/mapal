# The bridge from a program's IR to a map on the machine graph (ADR-0055 D5.3, first step)

## Why

`machine-graph-map-laws` built the two ends — the machine graph, and what a valid map of a dataflow onto it must
satisfy — but nothing turns a real program's IR into the dataflow the map reads, and nothing makes a map of a real
program. The user asked for that bridge.

## What changes

1. `mapal-ir`: a stored fact `flow_plan` — the dataflow of a function as a placement reads it (values with bytes,
   steps with what they read and write, each loop one step with its body's flow for one trip).
2. `mapal-place`: the ends of a map as conditions (`Ends`, `check_ends`), durations read off the machine's facts
   (`Clock`), and a map constructor in the crate (`place`), moved from the test instruments.
3. The LLVM backend: `flow_of` and `map_of` — the map of a program on its profile's machine graph, CPU or GPU —
   property-tested over generated programs × every registry machine.

Model: `docs/components/place/ARCHITECTURE.md` §5. Details: `design.md`.

## What does not change

No emitted text, no shipped decision, nothing in `crates/mapal-rt`. `place` builds a valid map, not the best one.
