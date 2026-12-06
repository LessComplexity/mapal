# Tasks

## I — the IR fact
- [x] I1 `CategoryIr::flow_plan` (stored), `FlowPlan`, `FlowStep`, `FlowValue`, `LoopFlow`
- [x] I2 invariants over every generated program family, raw and rewritten; hand-written cases

## P — the map constructor
- [x] P1 `Ends`, `check_ends` (`Misplaced`, `Lost`)
- [x] P2 `Clock`, `UnitClock`, `FactClock`
- [x] P3 `place` in the crate; the law tests run on it; ends and clock tests

## B — the bridge
- [x] B1 `flow_of`, `map_of`, the home memory of each translation
- [x] B2 generated programs × every registry machine: the flow is a flow, the map is a map, the ends are met; loops composed for two trips

## Review and close
- [x] One agent reviews the whole diff, fixes what it finds, runs the gate (GPU hidden)
- [x] Emitted text against the base once more; the workspace suite with the GPU visible once the timed runs are over
- [x] Reconcile docs; drift check; session log
