# Review — Lean 4 soundness fixes, ADR-0055 D5.3 core, and adaptive ABBA harness

2026-12-07. Checks the built change (`openspec/changes/archive/2026-12-07-lean-soundness-and-d53-core`) against FRAMEWORK §4.5, the
model in `../ARCHITECTURE.md`, and the mechanized proofs in `../../../formal/mapal-place/`.

## Coherence laws

- [x] 1. Placement honesty — all new placement, tightening, evaluation, periodic-unfolding, and schedule-expansion
  logic runs in the compiler process (`crates/mapal-place`, `crates/backends/llvm/src/place`). No runtime code in
  `crates/mapal-rt` changed, and shipped emission (`rules.rs:machine_place`) remains `false`.
- [x] 2. Transmission well-typing — new public interfaces (`CheckMode`, `Renaming`, `MapCost`, `PeriodicMap`,
  `ExpandedSite`, `Site::alias_ab`) are plain data types in `mapal-place`; `backends/llvm/src/place/site.rs` sets
  `alias_ab: site.a.slot == site.b.slot` directly from IR slot identity.
- [x] 3. Placement totality — `place` defaults to time-aware freeing (`keep_stays: false`) and falls back cleanly if
  needed; `schedule_to_map` returns `Option<ExpandedSite>` and verifies cleanly across all 5 real GPU profiles
  (`rtx-5080`, `h100`, `a100`, `rtx-4090`, `rtx-3090`).
- [x] 4. Dependency mediation — zero-byte tokens and clock fences are mechanized in `formal/mapal-place/Mapal/ZeroByte.lean`
  (causality, faithfulness, composition, tightening); `check_goes` enforces full `PMap.Goes` including passthrough
  `(B2)`; `Map::then` rejects non-input targets and deduplicates aliased-link glues.
- [x] 5. Composition soundness — `Map::then` uses `self.dur()`, merges all `from == 0` stays at a place, reuses
  resident stays before gluing, and guards dead-stay extension with `(C1)` capacity. `PeriodicMap::unfold(n)` is
  proved sound in `formal/mapal-place/Mapal/Periodic.lean` (`unfold_valid`, `unfold_dur_lt_seq`, `example_speedup`)
  and verified in Rust across 5 GPU profiles under `CheckMode::CacheSoft`.
- [x] 6. runsAt is a relation — `schedule_to_map` maps multi-slot SM concurrency (`per_unit >= 2`) onto disjoint
  sub-executor instances strictly below the SM level so `(C2)` holds without collapsing concurrent warps/blocks.

## Modeling & Lean-to-Rust alignment checks

- **Model first:** `docs/components/place/ARCHITECTURE.md` was updated before code changes; `paper.tex`, `category-ir.md`
  (§8.6, §9.4), and `ADR-0055` match the exact Lean theorems and Rust checks.
- **Failing tests first:** all 8 Lean-audit soundness bugs were reproduced by failing unit tests (`tests/graph.rs`,
  `tests/laws/soundness.rs`, `tests/laws/ends.rs`) before applying fixes.
- **Evidence pass caught a real regression before hand-off:** running `place_bench --report` across 15 real programs
  revealed a 1.9×–2.5× makespan regression on multi-input GPU flows caused by `apply_chain` starting moves at
  `from.max(t.front)` instead of `from`. Fixing that single stall turned all four affected GPU workloads into
  1.07×–3.57× wins (0 regressions across all 30 cases; tight-memory feasibility 20/30 → 28/30).
- **Honest verification boundaries:**
  - *Mechanized in Lean 4 (59/59 theorems, 0 `sorry`, standard axioms only):* `Faithful`, `Compose`, `Tight`,
    `Natural`, `Placed`, `Fusion`, `Ordered`, `Rename`, `Strict`, `ZeroByte`, `Merge`, `Periodic`.
  - *Property-tested in Rust (141/141 `mapal-place` tests + `map_bridge` 9/9 + `place_expand` 1/1):* concrete
    placer (`place`, `place_best`), `FactClock`, `eval_map`, `schedule_to_map`, and real-program IR bridge.
  - *LaTeX paper:* `paper.tex` is structurally checked (balanced braces/environments, all 35 `\ref` and 4 `\cite`
    resolve), not TeX-compiled (`pdflatex`/`tectonic` are not installed on this host).

## Open items carried forward

- Switch shipped emission (`rules.rs:machine_place: false`) site class by site class once full A/B GPU/CPU hardware
  evidence passes.
- ADR-0055 D5.4: unresolved staged maps in executables and runtime evaluation at load/dispatch.
- Calibrate CPU machine rows (`Machine::rows`) beyond nominal values.
