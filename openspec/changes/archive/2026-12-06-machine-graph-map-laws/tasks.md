# Tasks

## A — the graph (mapal-place)
- [x] A1 `Place::direct`, set in every constructor; evaluator outputs unchanged
- [x] A2 `graph.rs`: instances, `up`, `covers`, `owner`, `room`, `reach_edges`, `reaches`, `near`, `moves`, `joins`, `path`, `check`
- [x] A3 unit tests on the toy machine; the machine generator; graph property tests (no kind read)

## B — the map and its laws (mapal-place)
- [x] B1 `Flow`, `Map`, `check` (laws 1, 4, 5), `Map::then`, `Map::restrict`
- [x] B2 test support: flows, the reference placer, literal execution, rewrites and their action on maps
- [x] B3 the five laws as property tests, with mutation tests per violation

## C — the CPU's translation and the residence fact
- [x] C1 `mapal_rt::host_topology` (one reader of the host topology)
- [x] C2 `TargetProfile::host`, filled by the detected Linux profile
- [x] C3 `machine_of` returns a graph for a CPU profile; `check` empty for every registry profile (open: every GPU profile without tensor memory lists `tmem` with capacity 0)
- [x] C4 `residence_plan` names no level; the backend reads the place from the machine; emitted text identical

## Review and close
- [x] One review of the whole diff (model, laws' soundness, vacuity, provenance, identity); its must-fix items fixed
- [x] Quick suite on the final tree; fmt; file size; archmap; guide
- [x] Reconcile: `docs/components/place/{ARCHITECTURE,IMPLEMENTATION}.md`, component and root `STATUS.md`, `docs/architecture/map.json`, `docs/drift-map.md` rows (D1.6, D2.4, D3.5), `docs/spec/category-ir.md` (the map's formal statement), CLAUDE.md catalog (D2.7)
- [x] Section 4.5 review recorded; supercharge drift check; session log
