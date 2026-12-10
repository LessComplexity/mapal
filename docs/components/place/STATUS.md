# Component: place

Status: mechanized in Lean 4 + tested across real CPU/GPU profiles (D5.1, D5.2, D5.3 core); **not yet read by any shipped decision (`machine_place: false`)**
Last updated: 2026-12-07
Model: [`ARCHITECTURE.md`](ARCHITECTURE.md) · Code map: [`IMPLEMENTATION.md`](IMPLEMENTATION.md) ·
Formal proofs: [`formal/mapal-place/`](../../../formal/mapal-place/) ·
Evidence: [`lean-soundness-d53.md`](../../../benches/results/evidence/local-rtx-5080/lean-soundness-d53.md) ·
Decisions: ADR-0050, ADR-0055

## 2026-12-07 — Lean 4 mechanization, 8 soundness fixes, and ADR-0055 D5.3 core

Landed:

- **Lean 4 mechanization (`formal/mapal-place/`):** imported the 48-theorem core formalization and added 3 core-only
  modules (`Mapal/ZeroByte.lean`, `Mapal/Merge.lean`, `Mapal/Periodic.lean` — 59 checked theorems total, Lean 4.36.0
  core, no Mathlib, 0 `sorry`, standard axioms only). Updated `docs/papers/map-onto-the-machine-graph/paper.tex`,
  `docs/spec/category-ir.md` (§8.6, §9.4), and `ADR-0055`.
- **8 soundness bugs reproduced (failing tests first) and fixed:** `Machine::check` rejecting `keep.cyclic / instances == 0`;
  `map::check` Law 5 `d > 0` busy guard + sourced-stay requirement + `CheckMode::{Strict, CacheSoft}`; `Map::then`
  using `dur()`, rejecting non-input targets, merging all `from == 0` stays at a place, deduplicating aliased glues,
  reusing resident stays, `(C1)`-guarding dead-stay extension, handling 0-tick glues; `check_ends` move/interval bounds
  + `check_goes` enforcing passthrough `(B2)`.
- **ADR-0055 D5.3 core:** `Renaming` (`Flow::rename`, `Map::rename`) + `Site::alias_ab`; time-aware stay freeing
  (`keep_stays: false`, unlocking tight-memory feasibility on 28/30 vs 20/30 real program cases) + earliest-reached-hop
  (2.0–3.0× fewer GPU moves, up to 3.57× lower makespan after catching and fixing a `from.max(t.front)` stall during
  the evidence pass); constructive `Map::tighten` (0 Law 5 violations across all 30 cases); contention/soft-cache-aware
  `eval_map` + `place_best` (11/30 strict wins, 0 regressions); `PeriodicMap` (`unfold(n)`) + `schedule_to_map`
  (1.15×–2.06× pipelined speedup over sequential `β^16` across 5 real GPU profiles with 0 violations).
- **Adaptive statistical benchmark (`benches/local/bench_ab.py`):** 5-stage protocol (Stage 0 digest gate, Stage 1 ABBA
  + stationarity/drift/IQR guards, Stage 2 Kim–DeMets alpha-spent group-sequential Wilcoxon + exact Hodges–Lehmann CI +
  TOST ROPE + analytical `N_req`, Stage 3 BH-FDR & Holm–Bonferroni, Stage 4 mechanism coupling), calibrated via Monte
  Carlo self-test and measured on quiet hardware (`Tctl` 36.5–39.8 °C).

## 2026-12-05 — the machine graph and the map's laws (ADR-0055 D5.1, D5.2)

Landed:

- The graph view of `Machine`: executor and place instances, the reach rule per instance, move edges deduced from
  `backing` and `movers`, paths, and `Machine::check` (a well-formed graph). No kind, name or label is read.
- `map::Flow`, `Map`, and `map::check` — laws 1 (paths), 4 (capacity) and 5 (independence) of ADR-0055 D2;
  `Map::then` / `Map::restrict` — law 2; naturality (law 3) through literal execution and three rewrites.
- The laws as property tests over generated flows × generated machine graphs (46 tests, 256 cases a property, hit
  floors asserted; a reference placer that shares no deciding code with the checker).
- The CPU has a machine graph (`backend-llvm` `place/machine_cpu.rs`); every registry profile's machine, CPU and
  GPU, passes `Machine::check`.

**The bridge from a program (ADR-0055 D5.3, first step), same day.** A real program now has a checked map on its
machine graph: the IR fact `flow_plan`, the map constructor `map::place` with the ends of a program's data
(`Ends`, `check_ends`) and durations off the machine's facts (`FactClock`), and `map_of` in the backend. Every
function of every generator family and of `examples/` has a map with its data at home on every registry machine,
CPU and GPU, and each passes `map::check` and `check_ends`; loop bodies compose for two trips. A value of zero
bytes only orders (a token does not travel); clock fences are dependences; a GPU machine has the move edge back
to the host. Its limits are in `ARCHITECTURE.md` §6: the constructor builds a valid map, not the best — it never
ends a stay early, makes wasted moves on deep hierarchies, and a GPU machine has no host executor.

What the review found and fixed (each with a test that failed first): an executor on a second branch reached the
wrong cache instances; three ways law 5 rejected a valid map or missed a needless wait; `Map::then` dropping a
stay; the literal run failing on valid maps; faithfulness tested only on the placer's own maps. The model's first
wording was wrong in four places; `ARCHITECTURE.md` §4 now says what the code does.

Open (also `ARCHITECTURE.md` §5):

- No shipped decision reads a map: candidates and the one evaluator over a `Map`, and `Schedule` → `Map`, are owed
  (ADR-0055 D5.3, the rest of it).
- The CPU machine's rates are mostly nominal: no CPU calibration. `Machine::rows` of the detected host lists the
  marked facts — that list is the calibration work. No SME row. No lowering for a CPU machine's rows, so the
  ADR-0050 evaluator does not run on it.
- One graph holding the host and a device (the link a move edge); the evaluator's lookups by level role.
- `tests/search.rs` (older) takes 12–26 minutes in a debug build; the gate runs it in release.
