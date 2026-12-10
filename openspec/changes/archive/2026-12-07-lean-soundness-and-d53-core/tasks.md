# Tasks

## 1. Model & soundness fixes (`mapal-place`)
- [x] S1 Update `docs/components/place/ARCHITECTURE.md` before code (model first)
- [x] S2 Fix `graph/check.rs` (`keep.cyclic < instances` -> `room == 0`) with failing test first
- [x] S3 Fix `map/check.rs` (`d == 0` Law 5 busy alignment, `sourced` check in `could_start`, `CheckMode::{Strict, CacheSoft}`) with failing tests first
- [x] S4 Fix `map/compose.rs` (multi-stay merge, `(B3)`/`dur` & safe dead-stay extension, reuse resident stay before gluing, aliased-link glue dedup, `g.producer(vg)` guard) + `map/ends.rs` (`check_goes`, move bounds) + `tests/laws/rewrite.rs` (`bytes == 0`, `holds` semantics)

## 2. D5.3 core capabilities (`mapal-place` + `backends/llvm/src/place`)
- [x] D1 `map/rename.rs`: `Renaming`, `Flow::rename`, `Map::rename` (`PMap.rename_valid`) + `Site::alias_ab` in `schedule.rs`/`eval.rs`/`site.rs`
- [x] D2 `map/place.rs`: time-aware stay freeing (flip pinned `ends.rs:637` test!) + stop-at-earliest-reached-hop
- [x] D3 `map/tighten.rs`: constructive `Map::tighten` (Proposition 8.1) with property tests
- [x] D4 `map/eval.rs` & `map/search.rs`: contention-aware `eval_map` + candidate-choosing `place_best` (subadditivity property tests)
- [x] D5 `map/loop_map.rs` & `map/expand.rs`: `PeriodicMap` (`unfold(n)`) + `schedule_to_map` (`Schedule -> Map`) verified on real GPU & toy machines

## 3. Lean 4 mechanization (`formal/mapal-place/`)
- [x] L1 Import `mapal-lean` into `formal/mapal-place/` and verify `lake build && lake env lean Check.lean`
- [x] L2 Add `Mapal/ZeroByte.lean` (zero-byte tokens & clock fences: causality, faithfulness, compose, tightening)
- [x] L3 Add `Mapal/Merge.lean` (CSE `PMap.merge_valid` + `PMap.fuse_clock_gap` characterization)
- [x] L4 Add `Mapal/Periodic.lean` (pipelined periodic loop `unfold_valid` + strict speedup over `β^n`)
- [x] L5 Wire new theorems into `Mapal.lean` and `Check.lean`, verify 0 `sorry` and clean axioms

## 4. Paper, specs, and ADRs
- [x] P1 Update `docs/papers/map-onto-the-machine-graph/paper.tex` (and `README.md`) with all Lean corrections + new theorems
- [x] P2 Update `docs/spec/category-ir.md` (§8.6 & §9.4) and `docs/decisions/ADR-0055-...md`

## 5. Adaptive statistical benchmark & measurements
- [x] B1 Implement `benches/local/bench_ab.py` (structural gate, ABBA stationarity/A/A guard, alpha-spent sequential Hodges–Lehmann + TOST ROPE + BH-FDR + analytical `N_req`) + self-test (Monte Carlo Type I error & TOST calibration)
- [x] B2 Run quiet-machine measurements (emitted text identity, `place` old vs new vs `place_best`, `PeriodicMap` vs `β^n`, compile-time check) and write `benches/results/evidence/local-rtx-5080/lean-soundness-d53.md`

## 6. Reconcile, review, verify, and archive
- [x] R1 Reconcile `docs/components/place/{IMPLEMENTATION,STATUS}.md`, `docs/STATUS.md`, `docs/drift-map.md`, `docs/architecture/map.json`, write `docs/components/place/reviews/review-lean-soundness-d53.md`
- [x] R2 Run capped test suites, `archmap.py --check`, `guide.py --check`, `check_file_size.sh`, `slow_tests.py --check`, `drift-check.sh`
- [x] R3 Archive OpenSpec change
