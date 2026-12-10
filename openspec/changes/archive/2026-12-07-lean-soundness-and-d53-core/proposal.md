# Lean-driven placement soundness, D5.3 core capabilities, paper alignment, and adaptive statistical benchmarking

## Why

The Lean 4.36.0 machine-checked proofs of Mapal's placement theory (`formal/mapal-place/`) surfaced concrete
soundness gaps in `mapal-place` (`Map::then` multi-stay merging, `(B3)` stay bounds / dead-stay extension, aliased
link deduplication, `room == 0` in `Machine::check`, zero-length op Law 4 / Law 5 alignment, `Rw::act` zero-byte
handling), corrected the categorical formulation in `paper.tex` and `category-ir.md` §8.6 / §9.4 (free gs-monoidal
ordered-port flows, `PMap.rename_valid` aliasing, Prop 7.5's clock caveat, `Cocone` open-subflow naturality), and
defined the exact invariants needed for ADR-0055 D5.3 (stay freeing, early-hop stopping, constructive tightening,
cache soft-capacity vs explicit hard-capacity, contention-aware `eval_map`, candidate-choosing `place_best`,
`Schedule -> Map` expansion, and pipelined `PeriodicMap` loops).

In addition, fixed-N timing runs conflate underpowered noise with true equivalence and fail to control false
discoveries across multi-workload suites. This change introduces an analytically and statistically principled
adaptive sequential ABBA benchmark harness (`benches/local/bench_ab.py`) with structural identity gating, A/A
stationarity checks, alpha-spent sequential Hodges–Lehmann intervals, TOST equivalence (ROPE), and Benjamini–Hochberg
FDR control, and measures the new placement capabilities with it.

## What changes

1. **Soundness fixes (`mapal-place`):** `Machine::check` (`keep.cyclic < instances`), `map/check.rs` (`d == 0` Law 5
   alignment + `sourced` reads + `CheckMode::{Strict, CacheSoft}`), `map/compose.rs` (multi-stay merge, boundary
   stay safety, aliased-link glue dedup, `g.producer(vg).is_none()` check, `Map::dur()`), `map/ends.rs` (`check_goes`
   and full shape guards), `tests/laws/rewrite.rs` (`bytes == 0` + `holds` semantics).
2. **D5.3 core (`mapal-place` + `backends/llvm/src/place`):**
   - `map/rename.rs`: `Renaming`, `Flow::rename`, `Map::rename` (`PMap.rename_valid`); `Site::alias_ab` for self-products.
   - `map/place.rs`: time-aware stay freeing at last use + stop-at-earliest-reached-hop.
   - `map/tighten.rs`: constructive `Map::tighten` (Lean Proposition 8.1).
   - `map/eval.rs` & `map/search.rs`: contention-aware `eval_map` (with `CacheSoft` miss pricing) and candidate-choosing `place_best`.
   - `map/loop_map.rs` & `map/expand.rs`: `PeriodicMap` pipelined loops (`unfold(n)`) and `schedule_to_map` (`Schedule -> Map`) with SM sub-executor slicing.
3. **Lean 4 formalization (`formal/mapal-place/`):** import verified Lean 4.36.0 proofs and add machine-checked
   theorems for zero-byte tokens/clock fences (`ZeroByte.lean`), CSE merge & fusion clock-gap (`Merge.lean`), and
   periodic/pipelined loop unfolding (`Periodic.lean`), verified with `lake build && lake env lean Check.lean`.
4. **Paper & spec sync:** update `docs/papers/map-onto-the-machine-graph/paper.tex`, `docs/spec/category-ir.md`
   §8.6 / §9.4, `docs/components/place/ARCHITECTURE.md`, `IMPLEMENTATION.md`, `STATUS.md`, `ADR-0055`, `docs/STATUS.md`,
   and `docs/drift-map.md`.
5. **Adaptive statistical benchmark (`benches/local/bench_ab.py` + measurements):** implement and validate the
   adaptive sequential ABBA benchmark engine and measure placement quality + compile-time cost + emitted-text identity.

## What does not change

Shipped codegen rules (`rules.rs` `machine_place: false`) and `crates/mapal-rt` stay untouched so no shipped program's
emitted binary regresses; uncommitted macOS CI archive fix and Zed editor files in the working tree are left intact.
