# rewrite — implementation map

> The functor DESIGN.md ("Categorical model") → code (ADR-0017). Rows updated WITH
> the model and the code, in the same change (FRAMEWORK §6.3). S57 (2026-10-21): loop replay now reconstructs required acyclic route payloads from the existing canonical driver plan; see the `reconstruct_loop` row and five `loop_routes` regressions below. Previously: 2026-07-26 · S34 (`map(id) → id` read the Return writer only and deleted trapping bodies — the P0; `is_pure` is now the crate-wide purity predicate, shared by DCE and the identity law). Previously 2026-07-25 · S29 (`TimeMs` replay arm — identity only, no pass plans it). Previously 2026-07-24 · S27b (`LiftLoops` shipped after Inline; R-LF/R-LM plan+replay; matmul4 reaches `tile_plan`). Previously S27 (Inline default-first; loop-bearing-callee guard; cap 256; body Call stripping).

## Objects (Dat) → code

| Object | Form / shape | Realized at | State |
| --- | --- | --- | --- |
| `RewritePlan` (alias?/constify?/drop/fuse?/inline?/lift?) | product of 6 plan channels | `crates/mapal-rewrite/src/plan.rs:RewritePlan` | built |
| `FusionSpec` | product (f, g) | `plan.rs:FusionSpec` | built |
| `LiftSpec` / `LiftKind` | product (kind, counter, count, captures, body cone/result); sum {Fold(acc, seed), Map} | `plan.rs:{LiftSpec,LiftKind}` | built |
| `RewriteResult` | product (ir, report) — `Debug` only (CategoryIr not Clone) | `src/driver.rs:RewriteResult` | built |
| `RewriteReport` (rounds, applied*, skipped_non_canonical) | product; `applied` = cumulative (PassId × ℕ) in first-fire order | `driver.rs:RewriteReport` | built |
| `PassId` | discrete cat {Inline, LiftLoops, ConstFold, Cse, Dce, MapFusion} | `driver.rs:PassId` | built |
| `ReplayError` | sum (NonCanonicalLoop) | `src/replay.rs:ReplayError` | built |
| `NaturalityLaw` / `NATURALITY_LAWS` | layer-2 rule table, data only, all `Planned` | `src/naturality.rs` | built (no pass) |
| `INLINE_MAX_BODY` | ℕ policy constant (256 — S27, was 64; recorded, perf-tunable, never semantics-bearing) | `src/inline.rs:INLINE_MAX_BODY` | built |
| Guard-owned target set (S55) | derived `ObjectId → ()` membership over gated `GuardSite` arm ownership and owned loop decide/advance/exit targets; no stored ownership model | `src/equations.rs:analyze_const_fold` (`guarded_work`), from `mapal_ir::CategoryIr::{guard_plan,loop_plan}` | built |

## Morphisms / passes (Trn) → code

| Pass | Signature | Realized at | State |
| --- | --- | --- | --- |
| `analyze_const_fold` | `&CategoryIr → RewritePlan` (layer 3: oracle-exact folds, integer/bool identities, proj∘pack, index-of-const, **index∘update L-a (ADR-0021 §3: const equal in-bounds indices ⇒ alias to the Update value operand)**, phi-select; P1/P2 + token guard in `forward`; **S55: excludes targets owned by gated `GuardSite` arms, derived from `CategoryIr::guard_plan` plus owned loop driver cones from `CategoryIr::loop_plan`, so folding/forwarding cannot detach guarded trap or loop dependencies**) | `src/equations.rs:analyze_const_fold` | built |
| `analyze_cse` | `&CategoryIr → RewritePlan` (layer 4: value numbering, BTreeMap string keys, positions not id bits; excludes non-Temporary/token/SCC/internal-pack; **no constant dedup** — P1, headroom) | `src/graph_rewrites.rs:analyze_cse` | built |
| `analyze_dce` | `&CategoryIr → RewritePlan` (layer 4: backward liveness from keep-roots {Returns, SCC objects (RW11), non-pure results (R4), LoopExit targets}; pure-only removal — conservative as-built) | `src/graph_rewrites.rs:analyze_dce` | built |
| `analyze_map_fusion` | `&CategoryIr → RewritePlan` (layer 1: out-degree-1 Map∘Map with loop-free + single-full-writer bodies (P3); map(id) → alias under P1/P2. **S34: `is_identity_body` quantifies over the body's WHOLE morphism set** — Return writer `Output(param)` *and* every other owned morphism `Output`/`Pair`/`is_pure`; a body that also traps denotes `id ∘ trap : A ⇀ A`, not `id_A`) | `src/functor_laws.rs:{analyze_map_fusion,is_identity_body}` | built |
| `analyze_inline` | `&CategoryIr → RewritePlan` (mark a `Call` site iff callee morphisms ≤ `INLINE_MAX_BODY` ∧ callee ≠ entry ∧ **callee loop-free** (`loop_structure(g).is_empty()` — nested-SCC prevention, S27) ∧ no `Call` cycle; Calls inside Map/Fold body fns ARE planned (graph-wide walk); the Map/Fold morphisms themselves never elaborated. **S27: in the default `rewrite()` list, first**) | `src/inline.rs:analyze_inline` | built |
| `analyze_lift` | `&CategoryIr → RewritePlan` (consume `loop_plan`; R-LF/R-LM exact two-component state, const `K >= 1`, 0/+1 counter, pure/token-free cone, exact exit; map additionally one identity `Update`, c-free value, `n == K`; `covers_loop_body` rejects unselected decide/advance work before whole-SCC replacement; key `lift` by merge) | `src/lift.rs:analyze_lift` | built |
| `replay` | `(&CategoryIr, &RewritePlan) ⇀ CategoryIr` (recipe classification §1.1; **S29: `TimeMs` rebuilt via `fb.time_ms(feed(src))` — the bare token source, `dest` unused, exactly the `Print` shape**; loop quartet facts delegated to `mapal_ir::CategoryIr::loop_plan`; fused and lifted body synthesis; lift replay mints count object + `Iota`, captured Map/Fold, marks old SCC/routes complete; call substitution via `inline_call`/`inline_return`; fn-level DCE via post-plan reference liveness) | `src/replay.rs:replay` (+ `synthesize_lifted_body`, `reconstruct_lifted_loop`, `emit_lifted_return`) | built |
| `reconstruct_loop` | canonical `LoopPlan` plus `RewritePlan` → rebuilt loop; include SCC objects and targets in existing decide/advance orders, process their global object-topological suborder through `reconstruct_a` before consuming route feeders; preserve alias/drop/internal-pack/constify handling | `src/replay.rs:{reconstruct_loop,reconstruct_a}` | built; S57 route-payload repair |
| `rewrite` / `rewrite_with` | `CategoryIr → RewriteResult` (by-value; default fixpoint `Inline→LiftLoops→ConstFold→Cse→Dce→MapFusion`, `MAX_ROUNDS=32`; non-canonical ⇒ whole-graph identity; validate debug-asserted per replay) | `src/driver.rs:rewrite{,_with}` | built |

## Test / harness → code

| Item | Realized at |
| --- | --- |
| testgen (random Core programs over the public builder; closed+open, default+trap_free; Update, multi-loop, `LiftFold`, `LiftMap` with `K >= 1` — feeds P5–P7) | `tests/testgen/mod.rs` |
| identity anchor (10 examples, byte-equal + validate + lint; two-loop rewritable pin; RW8 nested-loop decline) | `tests/identity.rs` |
| R1 property battery (per-pass + full; determinism; idempotence) + §8.5 adversarial — per-pass list includes `Inline` and `LiftLoops` | `tests/property.rs` |
| example goldens (interp-exact + rewritten Mermaid + report snapshots) | `tests/golden.rs` + `tests/snapshots/` |
| per-rule micros (P1/P2/P3 pins, DCE/CSE exclusions, fusion shapes) | `tests/micro.rs`, `tests/const_fold.rs` |
| inline strip pins (policy guards, substitution shapes, duplication, determinism/idempotence) + raw-vs-inlined proptest suites | `tests/inline.rs` |
| R-LF/R-LM positives, every v1 rejection, zero-trip pin, and matmul4 zero-Call/zero-SCC Map-with-Fold acceptance | `tests/lift.rs`, `tests/inline.rs` |
| LLVM tiled acceptance and 1,280 generated differential lift coverage | `crates/backends/llvm/tests/differential.rs` |
| Acyclic route payload replay: forced empty plan, each pass/full pipeline, zero/multiple trips, printed effects, computed payload/constify, sequential loops and guarded traps | `tests/loop_routes.rs` (five tests; all fail before S57 repair) |
| bench | `benches/rewrite_scale.rs` |

## Notes / divergences

**S34 — the identity law was checked at the wrong scope.** `map(id) → id` asked only what the
body *returns*. But the oracle evaluates a body's whole graph — which is precisely why
`analyze_dce` pins impure dead cones live (R4) — so a body returning its parameter while also
computing `x / x` denotes `id ∘ trap`, a **partial** morphism. Eliminating that map deleted the
trap: `Trapped(DivZero)` → `Done(0)`. The two halves of the crate now agree by construction —
`graph_rewrites::is_pure` is `pub(crate)` and both DCE ("may this dead cone go?") and the
identity law ("does this body denote `id`?") read the same list, because they are the same
question. Cost: a body containing `Widen`/`Iota`/`Fill` (total, but outside `is_pure`) no
longer forwards. Admitting them is a separate, testable change; refusing a legal rewrite costs
an optimization, allowing an illegal one costs R1. Full account:
`plans/plan-s34-identity-map-trap.md`.

**S29 — `TimeMs` needed one line of code and no rule.** The clock read is excluded from every
pass by predicates that already existed: `graph_rewrites.rs:is_pure` is an allow-list (`TimeMs`
falls to `false`, so its target is a DCE keep-root), `ty_contains_token` on the `(IoToken, f64)`
target stops CSE (`graph_rewrites.rs:analyze_cse`), forwarding (`equations.rs:forward`) and
lifting (`lift.rs:analyze_loop` rejects any token-bearing SCC object), and
`graph_rewrites.rs:reads_packed_source` returns `false` for it, matching replay's bare-token
feed. So the only new code is `replay/emit.rs:emit_op`'s `TimeMs` arm — without it a rewritten
clock-bearing program would hit the `unreachable!` fallthrough. Coverage gap, recorded not
papered over: testgen emits no clock read, and both S29 `time` fixtures
(`differential_time_bracket` in `crates/backends/llvm/tests/differential.rs`,
`time_bracket_fences_the_tasks_it_brackets` in `crates/backends/llvm/tests/golden_ll.rs`)
emit from `lower_src` **without** `rewrite` — so **no test replays a `TimeMs` today**; the arm
is reachable only through `emit --rewrite` on a timed program.
Cheapest close when it matters: one `identity.rs` case asserting a bracketed program survives
`rewrite` byte-identically. A testgen `Step::Time` is only worth it if a rule ever wants to
reason about token order.

DESIGN as-built deltas are recorded in DESIGN §3.1/§3.2/§4.1/§5/§11 and the shipped plan. S12: conservative DCE, no constant dedup, Debug-only `RewriteResult`, cumulative report, per-merge exit attribution. S27 made Inline default-first. S27b adds LiftLoops immediately after it; fixpoint interleaving is load-bearing for matmul4.

## Added 2026-12-05 — replay, CSE and fusion under guard ownership

| Morphism | Signature | Realizing code | State |
| --- | --- | --- | --- |
| loop replay retires the complete driver region | a fold whose trip overwrites its accumulator without reading it lifts instead of panicking replay | `crates/mapal-rewrite/src/replay/loops.rs:reconstruct_lifted_loop` | built |
| CSE value scope with arm stamps | a pair merges only when its representative is complete before every consumer of the value it replaces in `topo_order`; objects are keyed by the stamps of every arm unused-line writer; two objects meeting in `guard_scope`'s shared key key apart when their `arm_traps` stamps differ | `crates/mapal-rewrite/src/graph_rewrites.rs:value_scope`, `crates/mapal-rewrite/src/graph_rewrites.rs:guard_scope` | built |
| `analyze_map_fusion` under G5 | a producer written in other arms than its consumer (`arm_at` differs) fuses only when total (`traps_where_written`) | `crates/mapal-rewrite/src/functor_laws.rs:analyze_map_fusion` | built |
