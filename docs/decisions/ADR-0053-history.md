# ADR-0053 — history

Moved verbatim out of [ADR-0053](ADR-0053-effectful-guard-arms.md) on 2026-12-05: step narratives, "as landed" logs, review ledgers and passages the later decisions superseded (text that calls L1414 an error, a withdrawn G3, the original six-step plan, the panel appendix, the draft questions). Nothing here is the current decision; the ADR is. Each block names the original line range (of the 1,603-line file before this move) and why it was moved.

## Original lines 3-16: Status paragraph (as it stood)

Date: 2026-12-02 · Status: **accepted for slice 1** (2026-12-02, by the user: slice 1 as drafted, its step 1 — the
guard ownership fix — with its own evidence pass; Q1 (a), Q2 (a), Q3 (b), written into D2, D3, D5 and D10 below; Q4
not asked, slice 2 next as recommended). Step 1 landed 2026-12-04 (section "Step 1 as landed"); step 2, the IR's
token `Phi`, landed 2026-12-04 (section "Step 2 as landed"). The user's rule on guard arms (2026-12-04: arm membership
is lexical) supersedes Q2: L1414 is a warning, and step 2b, the **arm stamp** that closes G3, landed 2026-12-04
(section "Step 2b as landed"). Step 3, the lowering of statement guards, landed 2026-12-04 (section "Step 3 as
landed"): snippet 1 prints `1`. Steps 4–6 — the backends, the one-line guard with chained arrows, the tests and docs —
landed 2026-12-04 (section "Steps 4–6 as landed"): snippet 2 prints `7`. Slice 1 is complete; what each decision
became is the ledger at the end of that section. G5 is decided (the user, 2026-12-04: work written before a guard
runs where written, the lexical reading) and landed (section "G5 decided"); a loop's leaving arm keeps its exception
(an arm's value flows out; bindings stay inside). The designer's rules of 2026-12-04 on the guide's forms — an arm
writes a `mut` declared before its guard, the arrow back is a statement, a `mut` read after its loop holds its final
value — landed 2026-12-05 (section "The guide's forms"): they bring forward slice 2's "assigning an enclosing `mut`"
and replace D3's "a one-line guard never jumps" and slice 3's reading of `-> loop` in an arm.

## Original lines 39-43: Context: the refusal of a token Phi as it stood

loop's arms print today. A token `Phi` is refused in four places: `FnBuilder::phi` (`builder/core_ops.rs`,
`IrError::TokenInPhi`), `validate/flow_checks.rs:check_tokens` (`TokenInPhi`, `TokenNotLinear`),
`validate.rs:edge_type_ok` (the `Operation::Phi` case, `!ty_contains_token`) and the seal twin
`builder/seal_checks.rs:check_token_linearity`; the lowering adds L1404.


## Original lines 44-66: Context: what the panel found broken (pre-step-1 state)

What the panel found broken today (probes kept with the panel's notes, `.claude/sprints/effectful-guard-arms/critic-*`,
reproduced on the release build; step 1 pins them as tests).
Each one breaks the premise "the existing ownership fact already keeps an arm's effects in the arm", so this ADR
changes that fact rather than relying on it:

1. **Nested re-close cascade.** `guard_structure_compute`'s RE-CLOSE counts a consumer as covered only if it is in
   the arm's own list after subtraction (or behind an owned loop handle). A consumer that subtraction just moved into a
   nested site is "uncovered", so its producer is dropped and runs unconditionally. `nested_reclose.mapal`
   (`100 / d -> q` read by an inner condition and an inner arm, outer arm not taken) traps under `--interp`, raw and
   compiled. With tokens, the producer dropped is the last effect before a nested guard: `"a"` would print when its
   arm is not taken.
2. **Sinks are never owned.** `guard_arm` refuses any morphism whose target has no consumer. A dead `10 / z -> q;`
   in an untaken arm traps (`deadtrap.mapal`). Lowering always emits the value projection of `TimeMs`, `Read` and an
   effectful `Call` (`emit/exprs.rs:emit_time`, `emit_read`); when that value is unused, the effect itself has an
   unowned consumer and would run in both arms.
3. **A printing loop in a value-guard arm runs when the arm is not taken.** `scan.rs:scan_stmt` skips loops
   (`StmtKind::Loop(_) => {}`), so L1404 never fires, and the loop's exit token is read after the guard:
   `looppr_arm_false.mapal` prints `0 1 2 0` with the arm not taken.
4. **The loop fork's consumer whitelist.** `is_loop_fork` accepts only `Pair | TimeMs` consumers; a no-argument
   effectful call takes the bare token through `Call`, so `() -> hi;` as the first statement of a jump arm fails
   with `seal failed: TokenNotLinear` (`loopcall.mapal`).
5. **ConstFold never folds a token `Phi`** (`mapal-rewrite/src/equations.rs`: `alias_fires` requires
   `!ty_contains_token(winner)`): a constant condition stays a run-time branch.

## Original lines 125-129: D3: the jump bullet (L1409 for a one-line jump) and its supersession note

- A jump (`-> loop`, `-> :label`) in its block is **L1409** (the existing `RoutingGuardArms` code, new text): with no
  other arm the loop would fall through on the other case, which is ADR-0012's undecided "break". Write both arms.
  **Superseded 2026-12-04 by the designer** (section "The guide's forms"): the arrow back is a statement, a
  one-line guard may hold it, and the block ends when the arm is not taken.
  `-> ret` in its block is L1405, as in every arm until slice 3.

## Original lines 174-175: D5: the L1304 / L1409 and L1408 rows as they stood

| `-> loop` / `-> :label` outside the routing guard; a jump in a one-line guard | L1304 / L1409 | "only the loop body's last guard jumps" / D3 |
| assigning an enclosing `mut` in an arm (until slice 2), a block run once in it included | L1408 | "an arm cannot assign the enclosing `mut` `k` yet: give the guard a value and assign it after — `c -> { -true-> k + 1; -false-> k; } -> k;`" |

## Original lines 270-291: D7: G3 - not in step 1 (withdrawn attribution, closed by step 2b)

- **G3 — not in step 1** (history; closed by step 2b above). The gap is wider than a dead trap-capable line: *any*
  unused binding that reads arm work —
  a total one too (`100 / d -> q; q + 1 -> x; q * 2`, `x` unused) — is a consumer no arm owns, so the arm's
  trap-capable producer (`q`) leaves the arm with it and an untaken arm traps (pinned:
  `a_dead_total_line_keeps_its_producer_out_until_attributed`, beside
  `dead_arm_work_runs_where_written_until_attributed`). Q2's "total lines are dropped" covers only lines that read
  nothing the arm computes, and widening L1414 to unused *trap-capable* values does not cover a total line. Step 1
  built G3 (forward absorption of dead work that reads the arm, pulling its dead
  producers, availability by dataflow ancestry, shared constants counted only where the arm or the `Phi` reads them)
  and withdrew it: every attribution of dead work by the dataflow alone changed under a rewrite that preserves
  meaning, and with it whether a trap fires — the rewrite property tests (`eval ∘ rewrite = eval`) found each:
  `LiftLoops` (a dead loop is a unit, its lifted map is not; a deferred `LoopEnter` moves positions), `Inline` (a
  callee that ignores its argument cuts the dead chain's link to the arm), the static fold (a computed operand
  becomes a constant), `ConstFold`'s `x * 0`, and CSE. A dead consumer of an arm's work therefore keeps that work out
  of the arm, as before step 1. What would close it generically: attribution that rewrites preserve — the lowering
  stamps each morphism's arm (a side table carried by replay like `inlined_at`), or gated work that fires at its own
  topo position under its site's recorded choice — or widening Q2's L1414 to every unused trap-capable value in an
  arm (which leaves the total-line case above), or (d) absorbing only dead cones that hold no trap-capable morphism
  (running them is unobservable, so no rewrite that keeps meaning can flip a trap through them — but a dead loop is
  trap-capable raw and its lifted fold is not, so `LiftLoops` would need the same answer for both), or having lowering
  drop every unused total line in an arm (Q2 extended). Step 2's token walk (G2) does not depend on it: token chains
  are never cut by a rewrite.

## Original lines 306-335: D7: G5 clock epochs, with the open case since closed by G5 decided

- **G5 — Clock epochs** (the clock-order hand-off, review round 2's finding 2). Work an arm holds that is written
  before a clock read its `Phi` is after (a lower `clock_epoch`) leaves the arm and runs where it is written — fired at
  the `Phi`, it would be timed in the later bracket — unless it could then trap or not end: a morphism of that epoch in
  its cone within the arm's transitive work that may trap wherever it runs (`alone_local_trap`: an integer `/` `%` by
  anything but a constant other than 0 and −1 or a divisor the alone proof ranges outside both
  (`BoundsProof::divisor_total`), an `Index` the alone proof does not hold, an `Update`, a read, a call,
  loop machinery; a map or fold by `fn_trap_alone`). Legality first: such work stays and is timed in the arm's
  bracket. Two stored facts serve it: `bounds_alone(f)` (the bounds proof no guard arm's condition narrows; a body's
  captures seeded from its owner's alone proof — it never reads `guard_structure`, so ownership may ask it) and
  `fn_trap_alone()`. Stated cost: pre-read work that only an arm after the read uses runs whether or not that arm is
  taken (it is no arm's), so adding a clock read can make an untaken arm's total work run (review probe `g5_untaken`:
  3–4 ms wall on base, 16–18 ms with G5, the same output) — the clock-order specification's choice of epoch over
  laziness. Open: trap-capable pre-read work G1 keeps in an arm (shared by a nested site's arms) fires at the `Phi`,
  after the read, where base ran it before the read (and trapped there on an untaken arm). Firing it at its own
  position under its arm's condition, where that condition is computed no later, would keep both; it is the
  execution mechanism G3's option (b) needs too (interpreter, emitter branch at the work's position, `path_plan`'s
  `fired_at`), not a step-1 fact. **Step 2b: the stamp does not close this.** The work is written before the guard,
  so its stamp correctly says it is no arm's; it is in the arm only by the consumer closure's laziness (plan-s39:
  pre-guard work only an arm reads is that arm's). Two ways close it, both the user's to choose: run such work where
  it is written, trap included (the lexical reading of the user's rule applied to pre-guard work: one line in
  `guard_epoch` — exempt from leaving only work stamped in the arm; it flips `pre_read_work_leaves_its_arm_unless_it_
  can_trap` and `shared_pre_read_work_keeps_its_epoch_when_total`, base's behaviour before step 1), or the
  fire-at-its-own-position mechanism above (keeps laziness and epochs). Trap-capable work stamped *in* an arm before
  a clock read in that arm needs the mechanism either way; no lowered program has one before step 3 (L1404 refuses a
  clock read in a value arm). **The same laziness, clock or not** (review of step 2b, `b9f`): trap-capable work
  written before a guard and read only by an arm's *unused* line (`10 / z -> q;` before the guard, `-true-> { q + 1
  -> w; 1 }`, `w` unused) is now that arm's by the consumer closure, as a *live* read already made it (`b9`'s `g`,
  `-true-> q + 1`, prints 2 on base and now): untaken, it no longer traps — base (no stamp: the unused reader was no
  arm's) trapped. The lexical reading (option (a) above) would flip both back to trapping where written; it is the
  same user decision as G5, not a separate rule.

## Original lines 573-1283: Step narratives: steps 1, 2 (+ two reviews), 2b (+ two reviews), 3 (+ review), 4-6, slice review, G5 decided

## Step 1 as landed (2026-12-04)

- **Ownership** (`mapal-ir/src/algo/guard_own.rs`, `guard_structure`): G1 (inner-first, subtraction of nested sites'
  *final* lists, re-close through the transitive cover) with its limit (only what must be gated stays: trap-capable
  shared work and what reads it; total shared work runs where written), G4 and G5 (D7). G3 was built and withdrawn
  (D7: no rewrite-stable attribution of dead work by the dataflow). Sites come nested-first (each after every site
  nested in its arms; the topo order of their `Phi`). The loop units and the live set stay in `algo/guard.rs` with
  the flags.
- **Flags** (`guard_plan`): `GuardSite::enclosed` (downward, outer sites first: a site in a gated arm whose work reads
  gated work or sits under a narrowing condition, through nested sites and the sites inside loops an arm owns);
  `gated()` includes it; flags are inherited from sites nested through owned loops too. A debug postcondition: one
  owning arm per morphism, and gated work is read only by gated work (no morphism outside every gated site's own
  lists and owned loops reads what a gated site fires, but the owning `Phi` through its triple) — the general form
  that also sees a site that lost its encloser. `effects`, G2 and the token postcondition are step 2's.
- **New stored facts** for G5: `bounds_alone(f)` and `fn_trap_alone()` (`algo/bounds/compute.rs`, `algo/guard.rs`);
  `BoundsProof::divisor_total` (each integer `/` `%`'s divisor range where it runs, recorded beside the dividend's):
  a divisor the alone proof ranges outside {0, −1} is total, so G1's limit and G5 let that work run where it is
  written (review probe `a11`: a fold `% (13 + z)`, `z ∈ {0, 5}`, written before a clock read and shared by a
  nested site's arms after it, is timed before the read again).
- **`path_plan`**: P0 (D7). P1 / P2 are step 2's.
- **Consumers audited** against the new lists and `enclosed`: the interpreter, the LLVM emitter (host branch, task
  walks, `hostpar`, the arena's `gated_use`, `retain`, GPU `placement`), `path_plan` (`fired_at`, `together`, the
  host-read waits), `write_delta`, `unchanged_plan`, `trip_split`, `ConstFold`'s transitive arm work (nested-first
  order kept), DCE's roots and verdict-cone pin, CSE's value scope, `bounds_proof`'s narrowing (more work in arms
  narrows more, and work G5 moves out is not narrowed), `tile_plan` / `stream_plan` on bodies (no clock, unchanged
  rules). All read the own lists of every gated site, so nested sites gated by `enclosed` are covered with no code of
  their own. Two changes: the CUDA C emitter, which keeps loop-touching sites strict, now keeps their enclosers strict
  too (G1 leaves an encloser's work for the strict nested site to read in the flat walk); and CSE merges a value only
  within its guard scope (`graph_rewrites.rs` `guard_scope`: the gated site whose arm owns it, or none) — a
  pre-existing hole the property tests' seeds found: a dead division every walk runs merged with the same division in
  a gated arm and then fired only with the arm (`Trapped` raw, `Done` rewritten; the base code fails the same seeds).
  Equal work in the two arms of one site merges where the site runs once per walk; a site in a loop body keys each
  arm apart (merged, the value left the body and ran before a loop of no trips).
- **Rewrites, review round** (pre-existing holes of the same class, each `Trapped` rewritten where raw gives the
  value): `LiftLoops` (`mapal-rewrite/src/lift.rs`) copies the loop-invariant work a gated arm of a body site owns
  into the lifted body with its site — never a capture the fold computes before its first trip — and drops it
  outside (`LiftSpec::moved`); a gated site's `Phi` outside the loop stays a captured value (cloned, its trapping
  arm became a capture); a gated in-body arm that owns a loop refuses the lift. CSE's loop-arm key above. Both found
  by generated programs (a reviewer's generator; `testgen::guard_nest` now draws loops whose body guards on the
  counter, checked rewritten against the model). `LiftLoops` also drops outside the invariant work it clones into
  the body when only the loop read it (`LiftSpec::moved`): left there, the dead copy kept reading an enclosing arm's
  `100 / d`, so the arm no longer owned it and an untaken arm trapped (a generated program with sibling guards; DCE
  keeps such a cone, its verdict pin). CSE merges a pair only when its representative is complete before every
  consumer of the value it replaces in `topo_order` (what replay walks): after `Inline` the first-created of two
  equal values can come later by source position (two identical helpers inlined into two ungated arms panicked
  replay, `feeder … is not mapped`; pinned by `cse_merges_only_in_replay_order`). The same generator's three
  remaining mismatches (of 300) had
  another cause, now fixed: a body function `Inline` leaves shared by several fold sites recorded one trap position
  for all of them (`emit.rs:parallel_body_sites` assumed one site per body), so a trap was delivered at the last
  site's checkpoint, after earlier prints (two of them on base too). A trap-capable body sites at several positions
  run now records the running site's position: each such site's task stores it in a thread-local register
  (`@mapal_site`, set before the site runs, read only on the trap path) when the body's closure holds a check the
  emitter records (`frame.rs:records_trap`: an integer `/` `%` by anything but a non-zero literal, an unproven
  `Index`, an `Update`) — the module of a program without such a body is byte-identical (`llama` included). 300 of
  300 agree with the model.
- **Compile time**: `bounds_proof`'s per-`Phi` arm re-evaluation (`Eval::under`) cloned the function's whole range
  map; it now reads through an overlay, and pins are a hash map (same ranges, same proofs). G1 gives more work a
  context, which made guard-dense functions quadratic (400 chained guards three deep: 7.9 s base, 21 s with G1);
  at base level on the final tree (7.4 s against 7.3–7.6 s). `examples/llama.mapal` compiles 3–4% slower than base,
  in the LLVM stage, not localized to one rule (evidence doc, section 4).
- **Sibling sites** (review of G1's limit): a nested site whose arms read work the arm keeps keeps its `Phi` in the
  arm (D7 G1), so it is `enclosed`; the review's probes `r1`–`r8`, `a6` give the oracle's value on every walk
  (`guard_own/siblings.rs`, `differential/guards.rs`), and `testgen::guard_nest` draws sibling guards bound in a
  block and read by later guards (their conditions on parameters, their arms on the block's division) and divisions
  total by their range.
- **Open, recorded**: trap-capable pre-read work shared by a nested site's arms fires at the `Phi`, after the clock
  read (D7 G5; pinned: `shared_pre_read_work_keeps_its_epoch_when_total`). (Closed by the G5 decision: such work runs
  where written; the test is now `shared_pre_read_work_keeps_its_epoch`.) A labeled inner loop is lowered as a call
  (`f:inner(q, s)`), so an invariant only its in-body arm reads is a call argument, evaluated whenever the enclosing
  arm runs (`a5c`; the unlabeled loop gives the untaken-arm answer): pinned by
  `a_labeled_inner_loop_reads_its_invariant_at_the_call` until ownership reaches through the lowering's call (a
  callee fact "this parameter is read only under that gated arm", or labeled loops lowered in-function).
- **Probes**: `nesttrap`, `nesttrap2`, `nestcascade`, `nested_reclose`, `nestgated` give the untaken-arm answer on
  the interpreter (raw, rewritten, static + rewritten: `mapal-rewrite/tests/guard_own.rs`; the CLI's `run --interp`
  never rewrites) and compiled raw and rewritten (`-O0`, `-O2`: `backends/llvm/tests/differential/guards.rs`; the CLI
  `run`, `run --no-rewrite`, `mapal test`). `deadtrap.mapal` (`10 / z -> q;`, `q` unused, `z` from before the
  guard) still traps: its graph is the line written before the guard (D7 G3), so it is Q2's L1414, step 3. A dead
  line that reads an arm value (`10 / x -> q;`, the "Partiality boundaries" row) traps too until G3 has a
  rewrite-stable form (D7). (Both closed by step 2b's arm stamp.)
- **Clock order**: the two tests clock-order left ignored for this step pass un-ignored (G5); a gated host `Phi`'s arm
  work no longer sits in a task the emitter leaves empty (P0; `clock_order` checks it on its generated programs and
  `a_host_phi_runs_its_arm_on_the_host` — both fail with P0 off). No race was observed before P0 (the host waited for
  the empty task before the branch): the defect was a plan the emitter did not follow.
- **Evidence** (`benches/results/evidence/local-rtx-5080/effect-arms/ownership.md`): with G1's limit no suite
  program, cell face or committed program moves (482 programs, both targets, byte-identical to the base emitter);
  null by construction. The review's shapes are listed there (the 4M-cell nested map keeps its device kernel).

## Step 2 as landed (2026-12-04)

- **I1** (`builder/core_ops.rs` `FnBuilder::phi`): the `TokenInPhi` refusal is gone; `validate.rs:edge_type_ok` types a
  token-bearing `Phi` like any other (the typing golden's row flips: "Phi token admitted"). `IrError::TokenInPhi` /
  `IrViolation::TokenInPhi` are renamed `TokenPhiNotJoin`: a token-bearing `Phi` whose source is not the builder's
  triple (three `Pair { arity: 3 }`, slots 0–2, read by the `Phi` alone) or whose triple no two walks met at.
- **I4′** as twins: seal `builder/token_forks.rs` (`check_token_linearity` calls it; `is_loop_fork` is gone) and
  validate `validate/token_forks.rs` (`check_tokens` keeps the I4b sink rule and calls it), no code shared. A walk
  follows each token-bearing object's single token consumer, jumps over a resolved fork to its meet's `Phi`, and over
  a loop from its `LoopEnter` to the loop's single token-carrying exit (exit attribution stops at a `LoopExit`,
  ADR-0052: reached from the merge without crossing one); it stops at slot 0 / 1 of a `Phi` triple, at a `LoopBack`,
  at a `LoopExit` leaving the fork's SCC, or stuck. Forks are resolved downstream-first — seal: a reverse Kahn order
  of the token edges, back edges aside; validate: a depth-first post-order — so a walk meets only resolved forks and
  nothing recurses (J1); a fork on a cycle of token edges is `TokenNotLinear`. Every existing graph validates
  unchanged (the 878 core tests, every committed program, the suite: below).
- **I3** (`EffectEscapesArm`), checked at each meet on both arms: the non-token out-edges of an arm's token objects
  (its walk, the nested forks' arms, the loops it steps over) and everything downstream of them reach a token-bearing
  object only inside that arm and never the function's output — and, added in landing, **no value is computed from
  both arms' results** (a dead `ms_a + ms_b` after the meet would run in neither arm: the two arms' cones must be
  disjoint).
- **G2** (`algo/guard_walk.rs`, seeding in `algo/guard_own.rs` `guard_arm_raw`). An arm's walk objects are the
  token-bearing objects upstream of its slot's token (through token-carrying edges, back edges aside) and not
  upstream of the other slot's; its seeds are every in-edge of those objects (the token operations, their threading
  and co-writers, nested meets, a loop's machinery) and the cone of every non-token result they have, with the
  co-writers of the products in it. The cone is part of the seed, not G3's: it reads what only the arm writes (the
  dead `Proj 1` of `-> time -> t;` would otherwise read an unwritten pair in the flat walk), so it cannot run
  anywhere else; a rewrite cannot cut a token chain, and a cone part a rewrite detaches is dead work G3 already
  describes. A seed in a loop the arm owns joins as its unit (the handle seeded); in the loop enclosing the site, one
  by one. Seeds are pinned: re-close never drops one (`debug_assert` where nested sites cover), and G5 keeps them
  (an effect is the arm's whatever its clock epoch: `"a"; -> time; …` in one arm keeps `"a"` in the arm).
- **`GuardArm::effects`**, as landed: the arm's transitive own work holds a morphism whose source and target both
  carry the token — every token operation, the token's `Pair` / `Proj`, a nested token `Phi`, a token loop's
  handle, and the boundary edge of a token slot. So both arms of every token `Phi` act (a missing case passes the
  token and is an arm too), every token `Phi` is gated, and backends see one shape. Inherited upward like
  `can_trap`; `gated()` = `enclosed || effects || can_trap || heavy || cond_reads`.
- **Postcondition** (`guard_plan_check`, debug builds; `guard_walk.rs` `guard_token_check`): every token `Phi` is a
  gated site, and each token operation writing one of an arm's walk objects lies in that arm's transitive work (own
  list, nested sites', owned loops' members) and not the other arm's. The generated-program property checks the same
  from outside, by forward reach to the arms' slots (`mapal-rewrite/tests/token_phi.rs`).
- **`path_plan`** (the host-spine half moves to `algo/path_spine.rs`; `paths.rs` 961 → 787 lines). **P1**:
  `host_site` — each gated site whose arms act: its `Phi` and its arms' work, through the gated sites and owned loops
  in it (`site_work`, as P0) — joins `is_host` and the host-value fixpoint, and is excluded from `is_clock`,
  `is_read` and `loop_of`: an arm's clock and read are checkpoints, not launch tasks; a loop in an acting arm has no
  `Seq` task. **P2**: a checkpoint's trap wait is computed at its run position (`run_pos`: the outermost gated `Phi`
  that fires it), its `at` as before.
- **`fence_clocks`**: no change. A clock in an arm is a cut; `seg` never decreases along an edge, so the `Phi` (fed by
  the arm's token after the clock) follows it and the work written after the guard follows the `Phi`
  (`token_phi/facts.rs` `a_seed_written_before_its_arms_clock_stays`; `clock_fence.rs` lowers source, which cannot
  build a token `Phi` before step 3).
- **Interpreter**: one exclusion, by O5 — a site whose arms act is never speculated (`speculate`, a condition the
  default face decides: it ran the other arm aside, file reads and clock included, into a discarded log). No other
  change: gated token sites fire as any gated site.
- **Tests**: `mapal-ir/tests/token_phi.rs` (prints, clock with dead and used milliseconds, read, nested, a value
  match, guards in a loop body and its jump arm — the three-consumer routing fork —, a loop in an arm, an effectful
  call of an outlined loop with a guard in its body; `EffectEscapesArm` by a clock value after the meet and by a value
  of both arms; `TokenNotLinear`; P1, P2); `builder/tests/token_phis.rs` (seal and validate refuse the same corrupted
  graphs: an escaping value, a foreign triple, a second reader of an arm's token); `mapal-rewrite/tests/token_phi.rs`
  with `testgen/effect_graphs.rs` (generated builder graphs: guards on `x > k`, `x == k` or a clock read, missing
  cases, three-way matches, nesting to depth three, counted loops with guards in the body and the jump arm, loops in
  arms, effectful helper calls, clocks with dropped / dead / printed milliseconds, failing reads; each run against
  the ADR's model, raw, under each rewrite pass alone and the full rewrite). Switching off G2, P1, P2, `effects` in
  `gated()`, the re-close pin or G5's seed keep each fails tests.
- **Found, pre-existing, open**: the order of a pure trap against an effect follows `topo_order`'s placement, not
  the source order: `Inline` keeps the callee's source positions on copied work (a trap written after a call runs
  before the inlined callee's failing read: raw `ReadFailed`, rewritten `Trapped`, no guard involved; pinned
  `inline_moves_a_trap_before_an_inlined_read`), and a `LoopEnter` is deferred until nothing else is ready (a trap
  written after a loop — a printing loop today, an arm's loop now — runs before it). The generated property compares a
  stopped run as one class (trap or failed read; `Done` exactly); 140 run–arm pairs of its 3000 programs swap the
  two. The
  generic direction: order inlined work at its call site (`text_pos`, as `fence_clocks` does) and key the deferral by
  source order; both move the topo order of existing programs, so they are not step 2's.
- **Evidence** (`benches/results/evidence/local-rtx-5080/effect-arms/token-phi.md`): no suite program, cell face or
  committed program moves against the step-1 emitter (`gpu_changed.sh`: same=45; 481 committed programs
  byte-identical on x86-64-v3 and rtx-5080) — no program builds a token `Phi`; `llama` and the 400-guard probe
  compile in the same time.

### Review of step 2 (2026-12-04)

- **G2 read before write (found by review, fixed).** An arm's dead line computed from its effect's result may read a
  value no ancestor of the `Phi` writes: `s` from a pure loop written before the guard and printed after it (its
  `LoopEnter` deferred past the `Phi`), `x > 7` written after the guard. The arm fires at the `Phi`, so the oracle
  read it unwritten (probes p3, p4a, p4b). Fixed by one stored, graph-local fact and one ordering rule: `token_arms`
  (`TokenArms { work, inputs }`: each arm's seeds, which `guard_structure` now reads instead of recomputing them, and
  what they read from outside), and `topo_order` places a token `Phi`'s triple after every input (Kahn; the clock
  fences carry the same edges). A function without a token `Phi` has no `token_arms` and keeps its order.
- **I3 tightened (twins).** A cone that reads a value downstream of its meet (`ms_b - ms_a` with a later clock, a
  dead guard over a post-meet clock: probes p1, p1b, p2) is `EffectEscapesArm` in seal (`before_meet`) and
  `validate` (`reads_after`): it would run after the meet, and the ordering rule above would have a cycle. Lowering
  never builds it.
- **A guard among an arm's seeds is `enclosed`** (found by the extended generator): a pure guard on the arm's clock
  reading (`(ms >= 0.0) -> { s } else { x }`, dead) has its `Phi` in the arm but, ungated, its arms are eager work;
  in a loop body a dead value is in no cone of the loop, so its driver never ran them and the arm's `Phi` read
  unwritten slots (raw interpreter panic). It fires with the arm now.
- **P2 over owned loops (found by review, fixed).** `fired_at` (so `run_pos` and every trap position and checkpoint
  wait keyed on it) covers the members of the loops a gated arm owns — the `Phi` drives them from the handle — through
  `path_spine`'s `site_work`, from each outermost gated site. Probe p5 (a print in the arm's loop before a trapping
  loop the condition waits for) now waits for that loop's task; before, it waited for nothing.
- **Deferred loops enter after their inputs (found by the extended generator; pre-existing, no guard needed).** `s1`;
  `s2` from `s1`; a loop whose entry state is ready at once and whose jump arm prints `s2`: deferred `LoopEnter`s
  were released first-ready-first, so the printing loop ran before `s2` was written (raw interpreter panic; `Inline`
  and `Dce` could not replay it). The next `LoopEnter` released is now the first deferred one whose loop's inputs
  (`algo/topo_gates.rs` `loop_inputs`: what its region reads from outside, graph-local) are complete — the head of
  the queue wherever that holds, so no committed program's order moved.
- **Postcondition** (`guard_plan_check`, debug): gated work reads from outside only what `topo_order` places before
  the outermost gated `Phi` that fires it (a merge's `LoopBack` aside: the trip before). Every existing test holds it.
- **Not done**: a checkpoint inside an arm-owned loop still marks a task as waited for later host reads (the rule
  reads own lists); no shape was found where a later host read depends on it — every direct reader of a task's object
  is emitted at that object's release, before the arm's loop — so the change was not kept untested.
- **Tests**: `mapal-ir` `tests/token_phi` (the probes' shapes: a token `Phi` follows its arms' inputs, the I3 refusals,
  P2 in an arm's loop, a guard on an arm's clock enclosed, a loop entered after the loops it reads) and
  `builder/tests/token_phis.rs` (the after-meet twin); `mapal-rewrite` `tests/token_phi/probes.rs` (each shape under
  the interpreter, raw, each pass alone and the full rewrite). The generated property also checks P2's waits and the
  late-read rule, and draws chained sums, trapping ones outside arms (printed where written: work only one arm reads
  is that arm's), guards and values on them, and dead lines mixing an arm's clock with a sum: 3000 programs pass
  (31795 token sites, 528011 gated-checkpoint checks; 214 stopped runs swap a trap and a failed read, the
  pre-existing order above). Switching off each rule (the input gate, the loop-entry gate, `enclosed` for seeds, seal's
  and `validate`'s I3 halves, P2 over loops) fails tests.
- **Evidence**: no suite program, cell face or committed program moves against the step-1 emitter (`gpu_changed.sh`:
  same=45; 481 committed programs byte-identical on both targets), so nothing is timed; `llama` and the 400-guard
  probe compile in the same time (14.45 s vs 14.34 s, 7.66 s vs 7.70 s, medians of 6, ranges overlapping).

### Review of step 2, second round (2026-12-04)

- **An arm's dead line in a loop body read a later phase (found by review, fixed).** In a loop body a token `Phi` is
  in `loop_plan`'s decide cone (its token reaches the exit route), but what its arms' dead lines read — `w = i * 7`
  read only by both arms' dead guards, the carried `s2 = s + i` an arm's dead line divides by — was placed by the
  backward reach from the routes, which never sees those lines: in the advance cone, computed after the driver fired
  the arm. The interpreter read it unwritten (q2-loop: panic) or the last trip's value (q2f, q2g: a division by zero
  missed, `Done` where the flat twin traps). `topo_order`'s input gate and the late-read postcondition both model the
  flat walk, so neither saw it. Fixed in the fact: the decide fixpoint follows the same edges as the gate (a token
  `Phi`'s triple reads `TokenArms::inputs`). The work that fires at a `Phi` without being upstream of it is, today,
  exactly G2's seeds (a pure arm's dead lines are not its work: G3 is not landed), so `token_arms` is the one source
  both orders read; when step 3 stamps dead lines into pure arms (L1414's total case is dropped, not stamped) they
  must join that fact, and both orders follow. The postcondition (`guard_plan_check`, debug) also checks the trip's
  phase: work a decide-cone `Phi` fires reads nothing of the same loop's advance cone. A decide-cone input is now
  computed on the exit trip too, as a pure arm's live input always was (the arm may run on that trip).
- **I3: a loop's exit is after every meet in its body (found by review, fixed).** The exit reads the merge, not the
  `Phi`, so a value computed after the loop from its exit (`d = i_out * i_out`) was not "downstream of the meet": an
  arm in the body reading it sealed (q1b), the interpreter read it unwritten and replay failed. Both twins now count
  what a loop whose body — what its merge reaches before any `LoopExit` — holds the meet writes on leaving as after
  the meet (`exits_around` in seal, `loop_outs` in `validate`), with a corrupted-graph twin test. Builder-only:
  lowering's scoping cannot build it.
- **The clock fence yields to the gate (found by review, fixed).** An arm's input written after a clock read the
  `Phi` precedes (p3's shape with `-> time` between the guard and `x > 7`: no edge from the meet, so I3 admits it)
  put the gate (the `Phi` after the input) against the fence (the input after the clock): a debug assertion in every
  fact reading `topo_order`, and in release the clock left its segment. The alternative — refusing it in I3 — needs
  source positions in seal and in `validate` after `Inline` moves them; instead the fence takes dataflow first:
  `fence_caps` (`algo/topo_gates.rs`) caps each morphism's segment one below every cut it must precede through
  `order_preds` (gate edges included; a loop's members share their least), in the function (`fence_clocks`) and in a
  trip (`fence_trips`). Without a gate, work upstream of a cut is written before it, so no cap is below its own
  segment and every order the old assertion accepted is unchanged; the input runs before the clock, the clock keeps
  its place. Builder-only today, like p3.
- **The generated property draws the shape (found by review: it could not).** Body values `w` — `v * a + b`, or a
  loop's running value `r + i` carried to the next trip — that arms' dead guards on a clock reading read (`{ w } else
  { w }`, sometimes both arms' only readers) or divide by (`n / (w - k)`, directly in an arm, so it traps where its
  arm runs with `w = k`; in a loop body nested in an arm a dead line is the loop's dead work, run on continuing trips
  only — ADR-0016 — which the model does not follow). `w` is total: a trap-capable shared value's position follows
  laziness rules (G5) the model does not encode, so the trap sits in the arm's own dead line, as in q2f / q2g. The
  late-read check also checks the trip's phase. With the decide-cone rule off, 1500 programs fail on the phase
  check and, with that check off too, on the interpreter (read before write); with it on, 3000 pass (962 with an
  arm's dead line reading a body value in a loop body, 17 where it is both arms' only reader, 705 dividing).
- **Evidence**: no suite program, cell face or committed program moves against the step-1 emitter (`gpu_changed.sh`:
  same=45; 481 committed programs byte-identical on both targets): nothing timed; `llama` and the 400-guard probe
  compile in the same time (14.24 s vs 14.28 s, 7.80 s vs 7.53 s, ranges overlapping).

## Step 2b as landed (2026-12-04): the arm stamp

The user's rule (arm membership is lexical; section "The user's rule on guard arms") and their choice of D7 option (b)
for G3, built in slice 1:

- **The stamp** (`mapal-ir/src/stamp.rs`): `CategoryIr::arm_at(m)` — the guard arms `m` is written in, a path of
  `ArmKey { site, arm }`, outermost first — and `CategoryIr::guard_site(phi)`, side tables on the graph beside
  `inlined_at` (`CategoryIr::stamp(m)` gives all three to a copy). The lowering enters an arm around each arm's
  lines and closes the site at its `Phi` (`emit/guards.rs`: a bool guard; a value match's case `i` in the earlier
  sites' false arms and its own true arm, the default in every site's false arm); a labeled loop's outlined function
  resumes the enclosing arms after it is built.
- **The fact** (`algo/arm_lines.rs`, stored): `arm_lines(f)` — per lowered guard's `Phi`, each arm's unused lines
  (stamped with the arm at any depth, reaching no root) and what they read from outside. Read by `guard_structure`
  (seeded and pinned, D7 G3), `guard_plan` (`enclosed`), `topo_waits` (so `topo_order` and `loop_plan`), CSE, the
  static fold, `LiftLoops`, unroll and the interpreter's static cone. Postcondition (debug, `guard_plan`): every
  morphism stamped with an arm of a site its function still closes that may trap or not end wherever it runs
  (`traps_alone`, a loop) lies in that arm's transitive work.
- **Rewrites** (D8, "The arm stamp through every rewrite"): each copy of a body names its sites afresh; inlining puts
  the callee's body in the call's arms; unroll copies a body site's held arm work into each trip's arm; `LiftLoops`
  copies a body site's unused lines into the lifted body; CSE keeps an unused line in its arm; the static fold
  evaluates and drops a decided guard's lines with it; DCE keeps a trap-capable line, gated.
- **G3 closed**: `deadtotal1` (`f(false, 0)`) prints 7, `g3_gap` 6, `deadtrap` 6, `deadtrap_sem` 2, on the
  interpreter (raw, rewritten, static) and compiled (`-O0` / `-O2`, raw and rewritten; the CLI on x86-64-v3 and
  rtx-5080). The step-1 pins flip (`dead_arm_work_runs_only_with_its_arm`,
  `a_dead_total_line_keeps_its_producer_in_its_arm`). Taken, each line runs on match and traps.
- **L1414 is a warning** (`mapal-check/src/unused_arm.rs`): "`x` is never used: it is computed whenever its arm is
  taken (and only then); use it or delete it", one per unused binding; `mapal run` reports it and runs (the CLI fails
  only on a check *error* now). No committed program draws it.
- **G5 not closed by the stamp** (D7 G5, last paragraph): its open case is pre-guard work, which the stamp correctly
  calls no arm's; closing it is the user's choice between the lexical reading for pre-guard work (one line, two
  step-1 tests flip) and the fire-at-its-own-position mechanism. Pinned as before
  (`shared_pre_read_work_keeps_its_epoch_when_total`, `pre_read_work_leaves_its_arm_unless_it_can_trap`). (The user
  chose the lexical reading; section "G5 decided".)
- **A loop's routing arms** (the routing guard is not a `Phi` site, so the stamp does not place their lines): an
  unused line already runs only on its own arm's trips — a jump arm's in the advance cone (ADR-0016), on the trips
  that continue and not on the exit trip; an exit arm's deferred after the loop (`emit/loop_exits.rs:defer_exit_arm`),
  once, on the exit trip, never on a continuing trip (reading a value written before the routing guard, it reads the
  exit trip's). (Corrected by the second review of step 2b: this bullet said an exit arm's line ran on continuing
  trips; the reviewer's `q1`, `q1c`–`q1f`, `q1x`, `q1y` show it does not, in every CLI mode and in-process walk.)
  Pinned by `guard_own::stamp::routing_arm_lines_run_on_their_arm_s_trips` (each division traps on one trip: every
  walk traps when that trip is its arm's, prints 3 otherwise). **Still pre-existing**: a5 / a5b / a5c (a labeled
  inner loop lowered as a call) are unchanged.
- **Generated programs** (`testgen::guard_nest`): unused lines in arms at every depth — a division, a total line
  reading the block's binding, a helper call that ignores its first argument (inlined, the line's link to the arm is
  cut), a dead nested guard — with the model "an untaken arm runs none of its lines, a taken one runs them all";
  raw, rewritten and static against the model, compiled against the interpreter.
- **Evidence** (`benches/results/evidence/local-rtx-5080/effect-arms/stamp.md`): no suite program, cell face or
  committed program moves against the step-2 emitter (same=45; 481 byte-identical on both targets): nothing timed.
  `llama` and the 400-guard probe compile in the same time.

### Review of step 2b (2026-12-04)

- **Blocker — a guard the loop does not move, its arm's line reading the trip** (`o6b`: in a loop body, `(d > 0) ->
  { -true-> { k * 3 - 1 -> u; 3 } -false-> 4; } -> w`). Dataflow made the `Phi` loop-invariant (it reads `d` and
  constants), while the stamp's wait ordered it after the trip's `k`: the interpreter panicked, the rewrite's replay
  panicked ("feeder … is not mapped"), the raw build printed 0, and a nested variant (`o3`, `o4`) exhausted memory in
  every mode; base was right. Fixed by the facts (D7 G3): `loop_plan`'s variant set follows the waits, so the `Phi`
  and its triple are the loop's body and run each trip — the interpreter's driver, the replay, unroll, `LiftLoops`,
  guard ownership's loop units and the emitter all read that body; `arm_lines` inputs are what the arm reads from
  outside by the stamp (without it, an outer arm holding the loop waited on the loop's state and its `Phi` joined the
  loop: the reviewer's `gen3` `p6`); G2's `TokenArms::inputs` likewise leave out the body of a loop an arm holds (its
  `LoopEnter` in the arm's work: the walk does not reach the loop's advance cone, so the old inputs named it, and the
  variant rule pulled the outer token `Phi` into the loop — the generated token-guard property, program 20, debug
  postcondition "re-close would drop G2 seed"); `loop_inputs` and `fence_trips` count the `Phi` in its loop (three
  loops: the third ran before the second's result; a clock in the trip: the site's condition moved past the loop).
  Each rule switched off fails its probe (`guard_own::trip_lines`, `testgen::trip_probes`) or the token property.
- **Generator** (`testgen::guard_nest`): a loop's in-body guard may be on a value the loop does not move
  (`NestTail::Loop::on`), every arm in a loop body may read the trip's counter and running sum (`NestVal::Trip`) in its
  value, binding, unused lines and nested guards, and the loop may be a labeled block. With the variant rule or the
  outside-inputs rule off, the property fails.
- **`b9f`** (D7 G5, last paragraph): trap-capable pre-guard work only an unused arm line reads is now lazy like a live
  read — recorded there, the user's G5 decision. (Decided lexical: both run where written; section "G5 decided".)
- **D8** corrected: CSE keys unused lines by stamp; trap-capable live work stays in its arm through `guard_scope`,
  checked by `guard_stamp_check`.
- **Pre-existing, not the stamp's**: loop-invariant work in a loop body runs once ahead of the loop, so a trap-capable
  invariant (`s + 10 / e -> s;` in the body, or a whole in-body guard on invariant values) traps on a loop of zero
  trips (base too). Under the lexical rule the body never ran; changing it is a language decision (laziness of
  invariant work, ADR-0016 / S12), left open.
- **Evidence** (`benches/results/evidence/local-rtx-5080/effect-arms/stamp.md` section 5): no suite program, cell face
  or committed program moves against the step-2b emitter (same=45; 654 + 308 byte-identical on both targets):
  nothing timed; compile time unchanged. The reviewer's `gen3` (400 programs × 6 modes; 57 failed before) and `gen2`
  (300 × 4) agree throughout, as do the `oom/` and `p/` probes in every mode.

### Second review of step 2b (2026-12-04)

- **Blocker — twin unused lines in the two arms of one site** (`s3`: `(e, e) -> p1; 10 / p1.1 -> u1;` in the true
  arm and `(e, e) -> p2; 10 / p2.1 -> u2;` in the false arm; `s2b`: `(e, e) -> hdiv -> u` in each, the argument pack
  after `Inline`; `t1`: `ConstFold` decides a nested guard, then CSE). CSE's stamp key reached only an object with
  one op writer (`op_edge`); a pack is written by its `Pair`s, and `guard_scope` gives both arms of a site outside a
  loop one key (step 1: exactly one arm runs equal live work either way). The false arm's pack merged into the true
  arm's, which only that arm fires: the rewritten graph read it unwritten (the interpreter panicked; compiled code
  divided by a slot never written, a random `div_zero` on a program that prints 0); base was right. Fixed in CSE: an
  object is keyed by the stamps of every writer that is an arm's unused line (`arm_lines`), a pack's `Pair`s
  included, so an unused line and its cone merge only within the arm it is written in. Total live work keeps
  `guard_scope`'s key (merged, the value is read in both arms and runs before the `Phi`, unobservably). Probes
  `testgen::twin_probes` (`s3`, `s2b`, `t1`, `s2g`, and live twins that may trap) on every walk
  (`guard_own::stamp::twin_unused_packs_and_calls_stay_in_their_arm`) and compiled
  (`differential_twin_unused_lines_stay_in_their_arm`, `-O0` / `-O2`, raw and rewritten). With the rule reduced to
  the op writer, the probe test and the generated property fail (read before write).
- **Found while fixing it — live twins that may trap**: the step-2b D8 text said `guard_scope` keeps an arm's live
  work that may trap in its arm; it merges it across the site's two arms (`d / e -> a` in one arm, `d / e -> b` in the
  other: `b` aliased to `a`, run before the `Phi`), and `guard_plan`'s debug postcondition fired ("`Div` writing `a`,
  written in arm 0 …, may trap and runs outside it"). Values agree (exactly one arm would have run it), but the
  stamp's rule is that such work never leaves its arm. New stored fact `arm_traps(f)` (`algo/arm_lines.rs`, tested in
  `tests/algos/arm_stamp.rs`): the morphisms stamped with an arm of a site the function still closes that may trap
  wherever they run; the postcondition and CSE both read it, CSE keying such work by its stamp. With the key off,
  the probe (`twin_live_divisions`) and the generated property fail in debug on the postcondition.
- **The generator draws it** (`testgen::guard_nest`, the twin helpers in `guard_nest/twins.rs`): a guard's two arms,
  where both are blocks, may hold twins (30% of guards: the first arm's unused lines read from the parameters, the same
  text in both, and the same binding `d / p` on a parameter), a block's binding may divide `d`, and a pack line
  `(a, b) -> p; 10 / p.1 -> u`. Before, the shape came up about once in 20,000 programs (the reviewer's 30,000-case
  run failed at program 11663; a scan found 14160 too); of the default 192 programs, 68 now hold twin unused lines and
  89 twin bindings, and the property fails at the default count with either rule off (the pack rule: read before
  write; the trap rule: the debug postcondition).
- **Routing arms** (minor): the step-2b bullet said an exit arm's unused line ran on continuing trips; it does not
  (corrected above, pinned by `routing_arm_lines_run_on_their_arm_s_trips`).
- **CLI `--interp`** (minor): `mapal run --interp` interprets the front end's IR — no rewrite and no static fold — so
  `--interp`, `--interp --no-rewrite` and `--interp --static=off` are one mode, and no CLI sweep interprets the
  rewritten graph (how the blocker passed every CLI interpreter row). The probe sets also run in-process on the raw,
  rewritten and statically folded then rewritten graphs (the `arms()` walks of `guard_own`), and the evidence names
  the CLI interpreter rows "raw IR".

## Step 3 as landed (2026-12-04): statement guards

Snippet 1 prints `1` (and `0` with `v = -5`) under `--interp`, compiled at `-O0` / `-O2`, raw, rewritten and
statically folded, on x86-64-v3 and the rtx-5080 profile; the other arm's print never runs.

- **Lowering** (`mapal-lower/src/emit/effect_guards.rs`, called from `emit/guards.rs` for a bool guard and a value
  match — integer and string discriminants, ADR-0052): every arm is lowered from the token before the guard (`t0`),
  in a child scope and its arm stamp; what it leaves — its value, if any, and its last token — is an `ArmOut`.
  `join_arms` classifies **by the token**: no arm moved it → today's value `Phi` (the same graph as before for every
  program that lowered); one moved it → the right-folded `Phi` over the arms' tokens through the `self.phi` wrapper
  (type recorded, derives-from-merge tag propagated), each `Phi` closing its site in the earlier sites' false arms as
  the value fold does, and `self.token` is the join. A case no arm names passes `t0` (Q1 (a)). A printing loop in an
  arm moves the token, so it acts (hole 3: L1404 in a guard whose value flows on, a statement otherwise).
- **The needed-value flag** (D2): `emit_stage` decides it for the guard stage — the chain continues, or it ends a
  chain in a value position (a function's or a body's return, `RetValue`, an arm's or a `seq`'s tail whose value is
  read); otherwise it is a statement guard. A new `ChainCtx::HeadlessStmt` (seeded like `HeadlessSeed`, value unused)
  carries it into an arm's tail in a statement guard, a `seq`'s statements and a `seq`'s tail whose value is unused;
  `exit_chain_value_all` passes `HeadlessSeed` for a headed exit chain too (a headed chain ignores the seed: the same
  graph), so a guard ending a loop exit's value gives a value.
- **Diagnostics**: L1404 narrowed to an arm that acts where the value flows on ("an arm that acts cannot give the
  guard's value yet: act inside the arm, use the value after the guard", at the arm's first effect — the scan now
  descends into loops for the span) and an effect in a parallel fanout branch of an arm (kept: ADR-0003); **L1410**
  ("this arm gives no value, but the guard's value is used …"); **L1413** ("this guard neither acts nor gives a value
  …", reworded in the review: no arm acts
  and an arm gives no value or a case is unnamed — a pure statement guard whose every arm gives a value stays legal,
  its value dead); L1401 only where the value flows on (new text), a `-_->` alone in a bool guard still L1401
  (ATK-15a); **L1405 through loops** (a `-> ret` in a loop in an arm — before, T0101 at check; the once-hint test
  `a_phi_arm_error_in_a_block_run_once_says_it_runs_once` now meets L1405 first, hint included). L1414 (step 2b,
  `mapal-check`) warns on an unused named value in a statement guard's arm as in any arm; the line runs on match.
- **Typing unchanged**: arms unify, a tail-less block arm is `Unknown`. Consequence: a statement guard whose discarded
  tails have different types (`-true-> { …; v * 2 } -false-> 1.5;`) is still a typing error (L1203), though their
  values are discarded.
- **LLVM** (D9's first bullet, brought forward from step 4 so the snippet runs compiled): a gated `Phi` whose target
  lowers to no type (`IoToken`) stores nothing; the branch and the arms' own lists in it are its meaning. The
  `.ll` of snippet 1: `br i1 %t0, label %bb1, label %bb2`, each `@mapal_print_i32` in its own block.
- **A fact bug the generated programs found (G2, `algo/guard_walk.rs`)**: the token walk's cone of an arm's
  non-token results (a printing loop's exit value) followed an unused line into the body of a *later* loop of the arm
  (`(k + i) -> p;` in its jump arm, the loop's result unused) and took that line's co-writer, a `Pair` reading the
  loop's state — so `token_arms.inputs` named that loop's merge: the `Phi` waited on the loop's state while the loop
  fired at the `Phi`. `guard_structure` never ended (an 8 GiB allocation), the interpreter read a route before it was
  built, the rewrite's replay panicked ("feeder … is not mapped"). Now a loop whose body the cone enters — one that
  neither holds the guard nor is held by a loop the walk already holds or by another such loop — joins the arm's walk
  work by its `LoopEnter`: the arm
  holds it whole and its body is no input (I3: it is computed from the arm's effect results). Only functions with a
  token `Phi` see it. Probes `loop_cone`, `loop_cone_nested`; the fact test
  `an_arm_holds_a_loop_its_effect_results_reach`; the generator draws two loops in a row whose second reads the
  first's result in an unused line (74 of the default 192 programs). With the rule off, the probes, the fact test and
  the generated property at its default count fail.
- **Pre-existing, found by the compiled differential (not a statement guard's)**: pure trap-capable work written
  after a loop runs before it — `topo_order` releases a `LoopEnter` only when nothing else is ready — so a program
  whose `100 / b` follows a printing loop traps before the loop prints, in the oracle's order and compiled alike
  (base too: `tvo4`, no guard at all). It is the carried trap-vs-effect order item; the compiled law for a trapping
  generated program is that its output is a prefix of the model's (never an event the model does not have, never out
  of order), exact for every program that ends normally and for every probe.
- **Not in this step**: the one-line guard (step 5), the CUDA C / Verilog refusals and the GPU device-site check
  (step 4), ConstFold of a decided token `Phi` (slice 2: snippet-shaped constant conditions stay run-time branches).
- **Evidence** (`benches/results/evidence/local-rtx-5080/effect-arms/statement-guards.md`): no suite program, cell
  face or committed program moves against the step-2b emitter (same=45; 654 + 308 byte-identical on both targets):
  nothing timed; compile time unchanged (no committed function has a token `Phi`). The 29 probes agree in process,
  compiled (`-O0` / `-O2`, raw, rewritten, static) and through the CLI on x86-64-v3 and rtx-5080; 10,000 generated
  statement-guard programs agree with the model (3,000 in a debug build), 300 compiled; no launch task of any probe
  holds an arm's print or read.

### Review of step 3 (2026-12-04)

Five findings, each reproduced with the reviewer's probes (`review-lowering/p/`) before a fix; four fixed, one
recorded.

- **Blocker — a block run once in an arm assigned an enclosing `mut` past the arm.** `:once { k * 2 -> k; }` in a
  statement guard's arm was accepted (the scan skipped every loop statement, run-once blocks included) and its
  `rebind_existing` rewrote the enclosing binding: the untaken arm's assignment was seen after the guard and by the
  sibling arm (b14, b22), could trap (b23), and an indexed update leaked the same way (b21); a routing guard's state
  leaked through a run-once block in a guard before it (b25). Fixed twice over:
  - `scan_stmt` scans a block run once (`labels::Shape::Once`) as the arm's own steps — its rebinds and indexed
    updates are the arm's (L1408 until slice 2), its `-> ret` is L1405, its effects place L1404. The scan now knows
    the names the arm declares (`mut k <- …`, `-> mut k`) in the scopes open at each point, so rebinding one is no
    enclosing assignment (`PhiArmScan::locals`). This also removes a pre-existing false L1408: an arm declaring its
    own `mut k` beside an enclosing `k` and rebinding it.
  - `emit_guard_arm` lowers every arm from a snapshot of the scope before the guard and restores it after (as routing
    arms do), so nothing an arm binds, rebinds or poisons is visible to a sibling arm or after the guard. The names a
    loop in some arm carried (LD9 poison marks, `ScopeStack::poisoned_since`) are poisoned after the guard
    (`join_arms`), as after the loop itself.
  The value-guard form (b12) was the same leak on the base build; it is L1408 now too.
- **A loop in one arm carrying an enclosing `mut` poisoned it for the sibling arm** (b15, b17: a false L1107). Fixed
  by the same snapshot: the sibling arm reads the value before the guard; after the guard the name is unreadable
  (L1107), as before.
- **An exit arm ending in an acting statement guard met the value-position L1404 text** (c05). Fixed by D4's first
  option: `defer_exit_arm` defers a bare-value terminal ending in a headed guard (`guard_tail`) — its value is unread
  — and lowers it as a statement guard once after the loop: c05 prints `3 2 1 zero`. A value flowing on from such a
  guard (`… } -> r`) keeps the value-position L1404. Nothing reads a bare-value exit (no binding; a loop is no
  function's return), so `exit_chain_value_all` lowers its chain as a statement too (`HeadlessStmt`): a headless
  guard terminal, which reads the routing condition and is not deferred, now meets the exit-arm text ("an effect in a
  loop exit arm that cannot run after its loop"); a pure one lowers to the same value `Phi`. This also corrects the
  step-3 bullet above ("a guard ending a loop exit's value gives a value"). No suite or committed program has such an
  exit arm (no text moved).
- **L1413's message said "does nothing"** for an arm holding a trap-capable unused line (k01), which runs on match and
  may trap. D2's definition (by the token) stands; the message now says what holds: the guard neither acts nor gives
  a value. L1408's message is D5's.
- **The trap-vs-effect order also hits statement guards** (g01: a division after a guard whose arm runs a printing
  loop traps before the loop prints; g02 the same with no guard; a guard whose arm acts by a call keeps O4's order).
  Not fixed here: it is the open `topo_order` decision (a `LoopEnter` released only when nothing else is ready);
  pinned by `differential_trap_after_an_acting_guard_keeps_the_open_order` so the decision flips it.
- **Tests**: `mapal-lower` `rejection::arm_scopes` (L1408 through run-once blocks in statement and value guards,
  nested, with `seq`, an indexed update, a loop's counter; L1405 in a run-once block; the arm's own names; the
  sibling read and the poison after the guard; L1413's text; exit arms ending in a statement guard); probes
  `testgen::effect_probes::scopes` (7: sibling reads, own names, exit-arm statement guards with an untaken
  division), run in process and compiled; the generator draws blocks run once in arms (some assigning `m`: L1408,
  the property checks the refusal), `go`'s `mut m` read in arms while a sibling arm's loop carries it, a block's own
  `m` rebound, and loop exit arms ending in a statement guard. Each rule switched off fails its tests (scan of
  run-once blocks, own names, per-arm restore, poison after the guard, the exit-arm deferral).
- **Found, not fixed (pre-existing, loops not guards)**: a loop's carried-set discovery (`collect_loop_assigns`) does
  not know a block's own names either, so a run-once block in a loop body declaring its own `mut m` beside an
  enclosing `m` makes the loop carry the enclosing `m` and poison it (a false L1107 after the loop, base too;
  `step3r/p/loopshadow.mapal`). The scan's `locals` is the generic direction; it changes loops' carried sets, so it
  needs its own evidence pass.

## Steps 4–6 as landed (2026-12-04): backends, the one-line guard, tests and docs

Snippet 2 prints `7` (and nothing with `s = 4`) under `--interp`, compiled raw and rewritten, on x86-64-v3 and the
rtx-5080 profile. No suite program, cell face or committed program moves (same=45; 652 + 308 committed emits
byte-identical to the step-3 emitter on both targets; the editor fixture now writes the new forms, which the old
emitter cannot read): nothing to time.

**Step 4 — backends.**

- **LLVM**: the erased-target `Phi` landed with step 3; unchanged.
- **CUDA C** (`backends/cuda/src/func/walk.rs`): `FnEmit::emit` refuses a function holding an acting site (either
  arm's `effects`) with `EmitError::Unsupported` ("a guard whose arm acts"), and the `Phi` stores nothing for a target
  that lowers to no C type, gated or strict. Test `an_acting_guard_is_unsupported` (a statement guard, a value match,
  one nested in a pure arm; a pure gated guard still emits a branch). With the refusal off the emitter writes snippet 1
  correctly (both prints inside a C `if`); the refusal stands because this emitter keeps loop-touching gated sites
  strict, where an untaken arm's print would run.
- **Verilog**: `mapal-backend-verilog` is a one-line stub crate with no emitter, so no path meets a token `Phi`;
  nothing to refuse. D9's bullet holds for when an emitter lands.
- **GPU** (no code change; verified): an acting arm is host code. A device-resident condition is read back
  (`mapal_gpu_d2h`) before the `br`; a device site an acting arm owns launches inside the branch, and a host array only
  it reads (`"w.bin" -> read`) is pinned and uploaded (`mapal_gpu_pin`, `mapal_gpu_h2d`) inside it too; the false
  arm moves nothing. Placement needs no gated fact for this: the emitter's walk emits a gated arm's own list — the
  launch, pin, upload and read-back are in it — in its branch (`guard_plan`), so nothing is re-derived. On the RTX
  5080 (`mm_arm`, `mm_read_arm`, `arm_site` and their flips: 1M-cell matmuls and folds) the GPU build prints what the
  CPU build prints; the runtime trace counts 1 launch and no upload when the arm is not taken, 2 launches and one
  upload when it is. Test `differential_acting_arm_device_site_moves_only_in_its_branch` (a 128×128×128 product
  deciding the guard, a second one over a read array in the arm; emulated, two modes, raw and rewritten) checks the
  host text's positions and the emulator's counts. **Finding (not a mismatch of launches or uploads):** the arm's
  device buffers are members of the function's entry arena (`entry-arena`: every buffer no death frees, the gated
  ones included, is placed in the one allocation made at entry), so the `mapal_gpu_alloc` in the branch finds its
  slot filled: an untaken arm costs no launch, copy or allocation call, but its buffers' bytes are reserved (4 MiB
  in `mm_arm`). That is the rung's rule for every gated device buffer, pure heavy arms included; whether gated
  buffers should allocate in their branch instead is left to the user (memory against an allocation per call).
- **Value and order** on the GPU profile: the statement-guard probes built for rtx-5080
  (`differential_statement_guard_probes_gpu_build`) and sampled generated programs
  (`differential_generated_guards_gpu_build`) print the model's output.

**Step 5 — the one-line guard and chained arrows.**

- **ADR-0010, amended** (`mapal-syntax/src/lexer.rs`, `one_line_gate`): beside the statement-initial gate, a guard
  arrow is lexed where the previous token ends an operand (`TokenKind::ends_operand`: a name, a literal, `true` /
  `false`, `)`, `]` — never `}`), at least one space or tab and nothing else (no newline, no comment) separate it
  from the `-`, the discriminant is tight, and only spaces or tabs separate the `->` from a `{`. `s -3-> {`,
  `(c) -true-> {`, `xs[i] -"a"-> {`, `s -3->{` are guards; `s-3->{`, `s -3-> x`, `a - 3 -> {`, `a-1->c`, `s` then
  `-3-> {` on the next line, `s -3->` with the `{` on the next line keep their readings. The named wart:
  `x -1-> { … }` (a space before the minus, none after) was `(x - 1)` into a block stage and is now a one-line guard;
  where the old reading continued its chain it is L1411. The statement-initial gate never fires after an operand,
  so a source with no guard arrow after an operand reads as before: the corpus pin
  (`no_committed_source_reads_differently`) finds none in 593 committed sources (examples, benches, test fixtures,
  the editor fixture, the docs' code blocks) but the three that write the new form on purpose, and a one-off sweep
  over 2,269 program strings of the Rust tests found none either (3,640 guard arrows).
- **Parser** (`parser/guards.rs`, `parser/chains.rs`): no new node. A guard arrow after an operand parses a
  `StageKind::Guard` stage whose `arrow_span` is its first arm's guard lexeme (`Stage::is_one_line_guard`), each arm a
  block; an arrow right after an arm's `}` on that `}`'s line is the next arm (Q3 (b): one statement guard). It is a
  chain stage like any other, so `x -> log -3-> { … }` reads the chain so far. **P0016** (new): a one-line guard as a
  stage of a guard arm's chain payload ("put this arm in a block"). **P0004** gains hints: an arrow after a one-line
  guard's `}` on a later line ("its next arm follows its `}` on the same line"), an arrow at a statement start inside
  its block ("for several cases write `s -> { -3-> { … } -_-> { … } }`, or chain the arrows on the `}`'s line"), an
  arrow after any other `}` on its line ("bind it first: `… -> m; m -3-> { … }`").
- **Lowering** (`mapal-lower/src/one_line.rs`, run before the label checks so a routing check never reads a one-line
  guard as a loop's guard): **L1412** for a first arrow `-_->`; **L1409** (new text) for an arm that jumps; **L1411**
  for a stage after it (`emit_stage` says it too where the value is needed: a function's result, `-> ret`).
  Otherwise it is the block form: the lowered operations of `s -3-> { … }` and `s -> { -3-> { … } }`, of chained
  arrows and of their block, are identical (tests). L1405, L1408, L1413, L1402 and L1403 hold as in the block form.
- **Formatter** (`format.rs`): the arrow stays after its operand with one space each side, the block is multiline,
  and each chained arrow is written on the closing `}`'s line (`} -false-> {`) — the layout that round-trips, since a
  chained arrow on the next line is P0004. Idempotent and token-identical (`format_source`'s re-lex check).
- **LSP / editors**: hover on a one-line arrow (`Analysis::guard_at`): "runs the block only when `s` is 3; otherwise
  nothing happens" (chained: "exactly one runs, a case no arrow names does nothing"). The Vim grammar's string-arm
  rule gains the one-line context (an operand, spaces, the arrow, `{`); TextMate's guard rules are contextless. The
  editor fixture writes a chained string one-liner and an integer one-liner; `editors/test.sh` passes both editors.
- **Exit arms** (found by step 6's value-print law): a loop's exit arm whose terminal ends in a print or an effectful
  call (`(c) -> { … } -> println;`, or just `(i + 2) -> println;`) is deferred like a guard tail, a statement run once
  after the loop. Before, L1404 "an effect in a loop exit arm that cannot run after its loop", on the base build too.
  No committed program has one (no text moved).

**Step 6 — tests and docs.**

- **IR level**: `Step::EffectGuard` (`testgen/mod.rs`, built by `testgen/effect_dag.rs` at the closed effectful
  `main`'s print points, after the prints of intermediates): on a pool `Bool`, each arm prints up to two pool scalars
  (of the whole DAG: arrays, maps, folds, calls, loops), one arm may own a division (its value printed), the false arm
  may be missing. `effect_guard_prog_strategy` draws one to three after the ordinary steps (the other strategies'
  draws are unchanged). Property (`property.rs` `closed_effect_guards`, `closed_effect_guards_trap_free`): the
  rewrite battery per pass and whole, and the law **untaken arms never act** — the program means its straight-line
  twin running only each guard's chosen arm (the arms read from a build that prints each condition). 60 of 64 drawn
  programs build a token `Phi`; compiled against the interpreter (`differential_generated_effect_guard_dags`).
- **Found by it (open, G5):** in a builder graph, which carries no arm stamp, work written before a guard that only
  an arm and dead code read runs by the consumer closure — the dead reader (a pack's unread component feeding an
  unused add) keeps an out-of-bounds `Index` out of the untaken arm, so the raw graph traps; DCE removes the reader,
  the `Index` becomes the arm's, and the rewritten graph ends normally. A lowered program stamps its lines and runs
  such work where it is written in both (checked: the same shape in source traps raw and compiled). Pinned by
  `pre_guard_work_a_dead_line_reads_is_g5s_open_case` (it flips with the G5 decision); where the pool may trap the
  generator's arms print only values `main` printed before the guard. (Flipped and the filter lifted by the G5
  decision; section "G5 decided".)
- **Surface level** (`testgen/effect_arms/forms.rs`): the step-3 generator's programs written in the forms the ADR
  equates, each against the one model — **one-line ≡ block** (every guard whose first arm names a case, chained
  arrows included), **a guard of prints ≡ a value guard, then a print** (a new drawn shape: every case named, each arm
  one print), **a constant condition ≡ the chosen arm** (every scrutinee made a literal; the model runs the arm it
  picks). Raw, rewritten and statically folded (`generated_forms_mean_the_block_form`), compiled at `-O0` / `-O2`
  (`differential_generated_guard_forms`) and, sampled, the GPU build (`differential_generated_guards_gpu_build`).
  Of the default 192 programs: 157 with one-line guards, 146 chained, 94 with a guard of prints, 159 with constant
  scrutinees. `mapal fmt` is idempotent and token-identical on every form.
- **Boundaries**: `mapal-lower` `rejection::one_line_guards` (L1409 before the routing guard, as the body's last step
  and to a label; L1411 for a stage after it, a chained pair going on, `-> ret` and a function's result; L1412; L1405;
  L1408; L1413; L1402 / L1403 on chained arms; one-line ≡ block by lowered operations; one-line guards before the
  routing guard, in the jump arm and in the exit arm); `mapal-syntax` `one_line_guard` (the gate's readings, the
  stage shapes, P0004's three hints, P0016, the formatter's layouts, the corpus pin); `mapal-lsp`
  `one_line_guard_arrows_say_when_their_block_runs`; CUDA `an_acting_guard_is_unsupported`.
- **Docs**: `docs/syntax.md` — the guard row, two new rows (a statement guard; the one-line guard and its chained
  arrows) and a section "Guards that act" (an example that formats and runs, the rules and every code). The CLAUDE.md
  rows, `docs/**/STATUS.md` / `IMPLEMENTATION.md` and the spec patches are the user's (reconcile rows of the report).

**The ledger: each decision as landed.**

| decision | as landed | where it changed, or what is deferred |
| --- | --- | --- |
| D1 meaning (O1–O6) | landed: exactly one arm's effects, in order, between its neighbours | O4's trap-vs-effect order is the open `topo_order` decision (a trap written after a loop can come first; pinned by `differential_trap_after_an_acting_guard_keeps_the_open_order`) |
| D2 statement guards | landed (step 3) | typing still unifies discarded arm tails (L1203; open) |
| D3 one-line guard | landed, with chained arrows (Q3 (b)) | its value form stays refused (L1411) |
| D4 loops, labeled loops | landed | an exit arm ending in a print now defers (step 5); a labeled inner loop's call argument (a5c) open |
| D5 codes | landed: L1404 narrowed, L1405, L1408, L1409 new text, L1410–L1413, L1414 a warning (the user's rule) | P0016 added for a one-line guard in an arm's chain |
| D6 IR (I1, I3, I4′) | landed (step 2) | slice 2 builds `(IoToken, V)` |
| D7 facts (G1–G5, P0–P2, `enclosed`, the stamp) | landed (steps 1, 2, 2b; G5 decided lexical and landed, section "G5 decided") | a `Phi` with no stamp (a builder that makes no arm scopes) keeps the consumer closure's laziness, where a dead reader decides it; zero-trip loop-invariant traps (pre-existing) |
| D8 rewrites | landed: CSE scope and stamp keys, LiftLoops, Inline per-site trap position | ConstFold of a decided token `Phi`: slice 2 |
| D9 backends | landed: LLVM erased `Phi`, CUDA refusal, GPU verified | Verilog has no emitter (nothing to refuse); gated device buffers reserved in the entry arena (user decision); pinned dispatch of gated bulk work: slice 2 |
| D10 surface | landed: lexer gate (ADR-0010 amended above), parser, formatter, LSP hover, editor grammars, `docs/syntax.md` | headless statements seeded from the scrutinee: later |
| slice 2 | deferred | arms that give a value and act, arms assigning an enclosing `mut`, pinned dispatch, ConstFold of a token `Phi` |
| slice 3 | deferred | `-> ret` from an arm, mid-body jumps |

### Slice review (2026-12-04)

Six findings, all checked against the tree; five fixed, one answered in the docs.

- **The effect-guard DAG property was flaky** (`closed_effect_guards`, about one failure in 20,000 draws): an arm's
  division took its operands from the whole pool, so an out-of-bounds `Index` written before the guard reached the
  untaken arm through the divisor and a dead pack, and the raw and rewritten graphs split (the G5 builder-graph case
  above). Re-running at 4,000 cases found the same class in `closed_effect_guards_trap_free`: helpers and map bodies
  keep default-mode traps in a `trap_free` program (`declare_scalar_bodies`), and Inline brought a helper's dead
  `Fill` into `main` as a dead reader outside the arm. Fixed in the generator: wherever the pool may trap (`!trap_free`,
  or scalar bodies with steps), an arm's prints and its division's operands read only values `main` printed before the
  guard. Pinned by `an_arms_division_reads_only_printed_values` and
  `a_trap_free_programs_helper_may_trap_before_a_guard` (each also shows the unfiltered build still splits: G5).
- **The property's case count**: `ProptestConfig::with_cases(48)` ignores `PROPTEST_CASES`, so the step-6 "1,000
  cases" run was 48. The block now reads `MAPAL_PROPERTY_CASES`, then `PROPTEST_CASES`, default 48.
- **Formatting**: three slice files were not `cargo fmt`-clean; formatted.
- **A loop's leaving arm**: its last binding is the loop's result, seen after the loop — the one exception to the
  user's rule, now stated in D4 and `docs/syntax.md` (a user decision whether the rule should also cover it; kept,
  2026-12-04: an arm's value flows out, bindings stay inside).
- **A shared body's trap predicate** (`frame.rs` `records_trap`) re-stated the emitter's constant-divisor credit. Now
  one predicate, `body_records_trap` (with `div_zero_live`, which `ops.rs`' emission reads too), and `record_trap`
  asserts in debug that every trap it emits is one the predicate names, so a site's `@mapal_site` store and its body
  cannot disagree.
- **D10's table** named ADR-0052 for the statement-guard and one-line rows (now ADR-0053), and each of P0004's three
  one-line hints drew a second, misleading P0115 on the block its recovery reads; the parser now suppresses P0115 on
  the block right after a stray guard arrow that drew P0004 (`after_stray_arrow`).

## G5 decided (2026-12-04): work written before a guard runs where written

The user's decision (`USER-DECISIONS.md`, "After slice 1"): a line above a guard belongs to the enclosing scope — it
runs there whether or not the arm that reads it is taken, and if it can trap it may trap there; the compiler may
still move into an arm, or skip, work that cannot trap and has no effect. And a loop's leaving arm keeps its exception,
read as "an arm's value flows out" (D4); bindings made in an arm stay inside it.

- **Ownership** (`mapal-ir/src/algo/guard_own.rs`, `guard_fence`, D7 G5): per arm of a lowered guard (its `Phi`
  closes a stamped site), after the hierarchy subtraction and before the clock epochs, every own-level morphism the
  stamp places outside the arm that may trap or not end wherever it runs leaves the arm — `OwnCx::traps_here` (the
  alone judgment: `alone_local_trap` under `bounds_alone`, a map or fold by `fn_trap_alone`, a call, a loop by its
  handle; a member of the loop enclosing the site judged by its own operation), and a nested site's `Phi` whose final
  work (transitively) holds such a morphism (`guard_site_traps_outside`): fired with the arm, that site's work would
  run only when the arm is taken. Re-close then drops what only the fenced work read. Seeds (G2) and unused lines
  (G3) are the arm's by construction and never fenced. The work runs at its own place in the order, so it also stays
  before a later clock read (the open case of G5's clock epochs is closed). A `Phi` without a stamp (a builder that
  makes no arm scopes) keeps the consumer closure's laziness.
- **Rewrites** (D8): `MapFusion` fuses a producer written in other arms than its consumer only when the producer is
  total (`CategoryIr::traps_where_written`, the same judgment as a public query over the stored `bounds_alone` and
  `fn_trap_alone`): fused, a producer written before a guard ran only with the arm (switched off, the pinned
  `map_fusion_keeps_a_map_that_may_trap_where_written` gives `7` rewritten where the raw program traps). The other
  rewrites keep the stamp and the judgment (Inline: the callee's body in the call's arms; CSE: guard scope and trap
  stamps; LiftLoops: a lifted body's stamps relative to the loop).
- **Pinned tests flipped**: `work_before_a_guard_a_dead_line_reads_runs_where_written` (was
  `pre_guard_work_a_dead_line_reads_is_g5s_open_case`: raw and rewritten both trap now),
  `an_arms_division_by_work_before_the_guard_traps_where_written`,
  `a_trap_free_programs_helper_traps_where_its_call_is_written` (raw and Inline both trap),
  `pre_read_work_runs_where_written_even_if_it_can_trap` (was `pre_read_work_leaves_its_arm_unless_it_can_trap`),
  `shared_pre_read_work_keeps_its_epoch` (was `…_when_total`), clock-order's
  `work_written_before_a_read_runs_there_trap_capable_or_not` and `work_a_gated_arm_reads_after_a_clock_fence_is_held`
  (`bad` runs before the fence, no arm's; a value arm's task no longer straddles a fence, so the generated clock
  programs' census no longer requires one — any that appears is still checked), and `a_host_phi_runs_its_arm_on_the_host`
  (the outermost site is the outermost *gated* one: `one`'s total site runs where written); in the LLVM backend's
  `clock_order/native.rs`, `a_pinned_arm_runs_after_the_read_its_phi_is_after` (the arm holds no work written before
  `t0`; `bad` runs before it), `work_after_a_clock_loop_is_released_after_it` (the guard programs' arm reads `bad`,
  no arm's) and `a_gated_arm_traps_at_its_phi_natively` (`bad` is now written in the arm it traps in: placed ahead of
  the loop by `topo_order`, fired at the `Phi` after it — the `fired_at` shape this pins). New: `guard_own::lexical`
  (`b9`'s live read and `b9f`'s unused-line read of `10 / z` before a guard trap on every walk with `z = 0`; the map
  fusion case).
- **Generators**: `testgen::effect_dag` stamps its guards as the lowering does and its arms read the whole pool (the
  filter that kept them to printed values is lifted, `GuardBuild::Unfiltered` removed); the core generator's `Phi`
  steps (`Phi`, `PhiTrapArm`, the loop body's guard) are stamped too — without it, a pool guard's arm lazily skipped a
  pre-guard `Index` the straight-line twin's law runs (found at 4,000 cases: 3,873 passed first; kept in
  `property.proptest-regressions`). `testgen::guard_nest` draws bare tail guards (`NestTail::Guard::bare`): the
  condition does not read the block's binding `q`, only the true arm does, and the block has no other reader of it;
  the model runs `q` where written (677 of 1,000 programs hold one).
- **Evidence, each rule switched off**: the ownership fence off fails nine pinned tests (the flips above and
  `guard_own::lexical`) and `generated_nested_guards_take_only_their_arm` (`nest59/raw: Done(-4), want a trap`); the
  map-fusion fence off fails `map_fusion_keeps_a_map_that_may_trap_where_written` (`rw: Done(7)`).
- **Evidence, properties**: `MAPAL_PROPERTY_CASES=4000` — `closed_default`, `closed_trap_free`, `open_default`,
  `open_trap_free`, `closed_effect_guards`, `closed_effect_guards_trap_free` pass (each pass alone, Inline included,
  and the whole rewrite, against the raw graph; the effect guards also against the straight-line twin of the chosen
  arms); `MAPAL_GUARD_CASES=1000` nested-guard programs pass raw, rewritten and statically folded.
- **Evidence, emitted text** (base: this tree with both rules switched off, `target/base-emit/g5-off/emit`):

| what | arms | result |
| --- | --- | --- |
| suite (35 programs) + 2 cells × 5 faces, rtx-5080 host and device text | G5 vs off (`gpu_changed.sh … --base-emit`) | same=45: nothing to time |
| 327 timed programs, x86-64-v3 and rtx-5080 | G5 vs off | 654/654 byte-identical |
| 155 other committed programs, both targets | G5 vs off | 308/308 byte-identical; `examples/vector.mapal` errors on both arms (as before) |
| compile time, `emit --rewrite --target=x86-64-v3`, CPUs 8–15, interleaved off/new/new/off, 8 runs each | G5 vs off | `llama` 13.73 s (13.54–14.95) vs 13.98 s (13.64–15.43), ratio 0.98 [0.94, 1.01], Mann–Whitney p = 0.17; 400-guard probe 8.04 s (7.81–8.39) vs 7.94 s (7.40–8.28), ratio 1.01 [0.99, 1.05], p = 0.19: null |

  No committed program writes trap-capable work before a guard that only one arm reads, so nothing moved and nothing
  was timed. Raw output: `.claude/raw-evidence/local-rtx-5080/g5-lexical/`.


## Original lines 1327-1330: Guide forms: a lowering bug the generated programs found

- **A lowering bug the generated programs found**: the token after a `print` / clock read / `read` in a loop was not
  marked as varying with the loop, so the result of an effectful call that followed it (an inner loop's call, a
  helper) with loop-invariant arguments was read after the loop as it stood — an object of the loop's body read
  from outside it (the interpreter: "read before write"). The effects now propagate the mark (`emit/exprs.rs`).

## Original lines 1346-1360: Guide forms: "Not done, said plainly" (as it stood; replaced by "What is open")

**Not done, said plainly.**

- (Narrowed by the review below: steps after the deciding guard are the routing form, and the flag form keeps its
  bounds proof; `trip_split` still does not count it.)
  The flag form is a canonical loop (one merge, a `loop_plan`: checked on every generated program) but its
  continue condition is a `Phi` (or a projection of a packed join), and its next state merges "written" and
  "kept": `trip_split` and `bounds_proof` are not shown to count or range such a loop, and nothing here makes them.
  The generic direction is a rewrite, not a lowering special case: a value read only by an edge that fires under
  `c` may read `Phi(a, b, c)` as `a` (the back edge under the flag, the exit under its negation), which turns a
  flag whose arrows all stand under one condition into the routing form. Open.
- A nested loop's leaving arm that binds (`-false-> s -> d;` inside another loop): the arm's steps run after the
  call in a scope of their own, so `d` is not seen after the loop (L1101). Write the result to a `mut`.
- Returning from a flag-form loop (L1405), and an arm that both acts and gives the guard's value (L1404).
- ConstFold of a decided token `Phi`, the CUDA C / Verilog backends: as in slice 1 (no change here).


## Original lines 1361-1445: Guide forms: tests, evidence and the review ledger

**Tests.** `mapal-lower` `rejection/guide_forms.rs` (both sides of each boundary, values on the interpreter) and
the rejection tests of the narrowed codes, flipped where the form became legal; `mapal-rewrite`
`testgen_guide_forms` — 256 generated programs by default (`testgen/guide_forms.rs`: arm writes, one-arm routing
guards with the arrow anywhere in the arm, the leaving-arm form, flags, arrows to enclosing labels, loops in arms
and in each other, counters reset or declared in place) against a model that runs the designer's rule directly:
raw, rewritten, statically folded; every loop canonical; `mapal fmt` idempotent; the one-arm loop the IR of its
two-arm twin and counted / proven as the leaving-arm twin; `mapal-backend-llvm` `differential::guide_forms`
(`-O0` / `-O2`, raw / rewritten / static); `mapal-lsp` `tests/guide_forms.rs` (no diagnostic on the guide's
programs, the compiler's own on what stays illegal, an arrow back resolves to its label, a write to its `mut`);
`mapal-syntax` `one_line_guard.rs` (the formatter keeps the shapes and the `;` that ends a guard before an arrow);
the editors' shared fixture (`editors/test/fixture.mapal`: 918 tokens, Vim syntax, TextMate grammar and server).
`testgen/effect_arms.rs` no longer expects L1408: an arm's write to `m` is modeled.

**Evidence** (`benches/results/evidence/local-rtx-5080/effect-arms/guide-forms.md`): no suite program, cell face or
committed program moves against the emitter this work started from; nothing timed.

### Review of the guide's forms (2026-12-05, later the same day)

A review of the section above found six things; what changed for each.

- **`-> loop` with no `loop { … }` around it was accepted and did nothing.** It set a flag no block owns. It is
  **L1505** now wherever it stands — the top of a function, a guard arm, either arm of a two-arm guard, a block run
  once, a helper — like its labeled twin `-> :b` with no block `:b` (`labels::check`; before this work the arm cases
  were L1409).
- **The arrow back after a guard's `}` needs no `;`.** It carries no value, so the chained reading was always an
  error (L1304). The parser ends the guard's chain there (`parse_chain`: `->` followed by `loop` or `:name` straight
  after a guard's `}`), and the formatter prints the arrow at the step's indent. A `;` written there stays.
- **Steps after the deciding guard are the routing-guard loop** (`mapal-lower` `normal.rs`). `loop { S; (c) -true-> {
  A; -> loop; } B; }` runs `S; A; B` and goes round where `c` holds, `S; B` and leaves where it does not, so before
  typing the block is rewritten with `B` at the end of the arm and in a leaving arm of its own: the canonical loop,
  the same IR as that two-arm form written by hand (spans aside), counted by `trip_split` and proven by
  `bounds_proof` like the one-arm loop. Left as written (the flag form) where the readings could differ in scope or
  a block would be written twice: the guard has a leaving arm; a step after it is a block, a loop, a return or an
  arrow; the arm declares a name a later step mentions; the last step after it binds a name (a leaving arm's last
  binding names the loop's result — a name made by a step of the body is the block's own, L1101 after the loop).
- **The flag form keeps its bounds proof** (`mapal-ir` `algo/bounds/merge_steps.rs`). A counter stepped inside a
  guard arm hands the next trip a merge — the stepped value where the arm ran, its own where it did not. Each leaf
  is still affine in the trip's view, under the conditions on the way to it; `bounds_proof` ranges the slot as the
  init's range grown by each stepping leaf's `bound + step` (a leaf that is the view adds nothing). So
  `(i < n) -true-> { … xs[i] …; i + 1 -> i; (ok) -true-> { -> loop; } }` reads `xs[i]` with no trap guard, as the
  routing form does. **Still open:** `trip_split` does not count a flag-form loop — its trips are decided by the
  inner condition, and where that is itself a bound on the counter nothing derives the count yet.
- **A nested loop shared its array by copying it.** Every nested loop is a function (above), and a call passed and
  returned the array by value: the callee copied it on entry and into the output on exit — with a second returned
  value, on every inner trip. Three changes, none of them about nested loops by name:
  `CategoryIr::carry_through` (new fact, `mapal-ir` `algo/carry_through.rs`): the output positions of a function
  that are an input array carried through its loop — every trip handing on a version of it (cells written, a
  merge of versions, a call that carries it through in turn), nothing else reading the slot. The LLVM backend's ABI over it
  (`func/frame/carry.rs`): the callee leaves such a position in the argument's buffer and writes nothing there in
  `%out`; a caller whose argument is dead after the call (the rule an in-place `Update` follows: `writes_in_place`,
  `LastUsePlan`) passes its own buffer and reads the result in it, else it passes the output's storage filled with
  the argument — the one copy the facts require. And a loop's exit into `%out` no longer forces the trip's products
  to hold their arrays by value (`plan_views`). Evidence: `guide-forms.md`, "A nested loop shares its array".
- **A block no trip can change** — L1502 (it writes no `mut` declared outside it) and L1503 (its continue condition
  reads nothing it writes) — stays an error: the designer's rule gives it a meaning (one trip, or no end), and
  neither is a program anyone means. The messages say so; the table below lists them.

Two lowering bugs the generated programs found on the way, both in a leaving arm's steps (they run once, after the
loop, on its exit): a `mut` they write was unreadable after the loop when the loop itself kept no value of it (L1107
on a legal program), and a write under a guard there merged with a value from inside the loop where the exit should
have carried it (an invalid graph once the name was read). The exit now carries what those steps write as well as
what they read, and a name they write holds that value after the loop (`emit/loop_exits.rs` `exit_with_reads`).

Tests added by the review: `mapal-lower` `rejection/guide_forms.rs` (steps after the guard are the two-arm twin's
IR; a name made by such a step is unseen after the loop; a leaving arm's writes; a block no trip can change) and
`chains_guards.rs` (`-> loop` outside a loop, five placements); `mapal-rewrite` `testgen_guide_forms` (the counted
loop in five spellings: counted and proven with steps after the guard, proven with the arrow in a nested guard)
and `testgen_nest_arrays` (192 generated nests sharing arrays by default, the fact's boundaries by hand);
`mapal-backend-llvm` `differential::nest_arrays` (64 by default: values at `-O0` / `-O2` with the `by-ref` rung on
and off, and the movement intent); `mapal-lsp` and `mapal-syntax` tests for the two diagnostics and the formatter.
Not closed: an independent read of the array placed after a later write of the same trip still forces a copy (the
rule an `Update` already had); a call in a guard arm of a flag-form loop is not in place.

| code | what stays illegal after the review |
| --- | --- |
| L1505 | an arrow back with no block of its label around it: `-> loop` outside every `loop { … }`, `-> :name` outside `:name` |
| L1304 | an arrow back chained onto a value (`x -> loop;`); one no guard arm stands before (reached on every trip) |
| L1409 | a guard naming every case, each arm reaching the arrow back to one block, outside every other arm |
| L1501 | a keyword loop no arrow back names |
| L1502 | a block with an arrow back that writes no `mut` declared outside it (every trip the same) |
| L1503 | a block whose continue condition reads nothing a trip writes (one trip, or no end) |
| L1405 | `-> ret` in an arm that is not a routing guard's leaving arm (a flag-form loop cannot return) |
| L1107 | a `mut` read after a loop whose exit cannot carry it: a headless leaving arm, a nested loop that returns |
| L1101 | a name made inside an arm, read after its guard; a nested loop's leaving-arm binding read after the loop |


## Original lines 1446-1468: The first slice - the original six-step plan

## The first slice — both snippets end to end

1. **Ownership fixes for pure guards** (G1, G3, G4, `enclosed`), its own commit and evidence pass, because it changes
   facts — and so host text, and outcomes from `Trapped` to `Done` — for existing programs with nested or dead arm
   work.
2. **The IR admits the token `Phi`**: I1, I4′, I3 in the builder, seal and validate twins; G2, `effects`, `gated()`;
   P1, P2; the `fence_clocks` check. Hole 4 sealed.
3. **Lowering of statement guards** (bool and value match): token snapshot per arm, classification by tokens, missing
   cases, the needed-value flag, L1404 narrowed, L1410 / L1413, L1405 through loops (L1414, a warning, landed in step
   2b, `mapal-check`). Snippet 1
   prints `1`. Landed 2026-12-04 (section "Step 3 as landed"), with the LLVM erased-target `Phi` of step 4.
4. **Backends** (landed 2026-12-04, "Steps 4–6 as landed"): the LLVM erased-target `Phi`, the CUDA C refusal, Verilog `Unsupported`, the GPU check of a device
   site in an acting arm.
5. **The one-line guard** (landed 2026-12-04), after the parallel string-arm / label lexer work lands: the lexer gate, the parser stage,
   the formatter rule, chained arrows as one statement guard (Q3 (b)), L1409 / L1411 / L1412, LSP and editor
   fixtures. Snippet 2 prints `7`.
6. **Docs** (landed 2026-12-04 but for the rows only the user edits): `docs/syntax.md`, this ADR, the CLAUDE.md `guard_plan` and `path_plan` rows, the spec patches below.

Later slices: **slice 2** — arms that give a value and act (`(IoToken, V)`), arms that assign an enclosing `mut`,
pinned-task dispatch of gated bulk work inside the branch, `ConstFold` of a decided token `Phi`; **slice 3** — `-> ret`
from an arm and mid-body jumps (the rest of the block becomes the other arms' continuation), after the labels work and
ADR-0012's break decision. Order: Q4 was not asked; slice 2 next, as recommended, until the user says otherwise.


## Original lines 1532-1560: Appendix - panel critique points

## Appendix — panel critique points and where this draft resolves them

| critique point (critic) | resolution |
| --- | --- |
| RE-CLOSE drops producers consumed only by nested arms; effects leak (all three, fatal) | G1 + `enclosed` (D7) |
| sinks never owned: dead yields run in both arms; dead traps fire in untaken arms (semantics, ir-facts) | G2 + G3 + G4; G3 by the arm stamp (step 2b), so nothing is unattributable |
| the dead-sink rule cannot see arm membership of `1 / z -> q` (surface, fatal) | agreed for the dataflow: step 2b records it (the lowering's stamp, carried by every rewrite); L1414 is a warning |
| effect classification misses loops in arms (surface, fatal) | classification by token snapshot (D10 Lowering); L1405 scans into loops |
| seal left out; a third refusal in `edge_type_ok` (semantics, surface) | I4′ / I3 as seal + validate twins, `edge_type_ok` included (D6) |
| exclusivity underspecified; `Call` / `TimeMs` consumers; three-consumer forks (semantics, ir-facts) | I4′'s recursive walk rule, any consumer kind; fixes `loopcall.mapal` |
| validate depending on `guard_structure` (semantics) | I4′ is graph-local (SCCs only) |
| ConstFold does not fold a token `Phi` (semantics) | acknowledged; slice 2 with the I4′ argument (D8) |
| nested pure gated sites and arm-owned loops left as launch tasks (semantics) | P1 covers the transitive arm work |
| checkpoint watermark at the print vs the oracle firing at the `Phi` (ir-facts, surface) | P2 |
| one-liner as a routing guard undefined (semantics) | L1409 until ADR-0012's break is decided (D3) |
| lexer: next-line arms misread as one-liners; `x -1-> { … }` fanout re-lexed (semantics, ir-facts) | same-line gate + `{` lookahead + no one-liner as an arm-chain stage; the fanout case named as a wart, a continuation becomes L1411 (D10) |
| `s -3-> x` silently arithmetic once one-liners exist (surface) | unchanged reading, normalized to `s - 3 -> x` by the formatter; brace-less form rejected |
| chained arrows `c -true-> {…} -false-> {…}` undefined (surface) | Q3 (b): one statement guard, in slice 1 (D3, D10) |
| headless arm statements seeding; bare-marker exception (ir-facts, surface) | not in slice 1 (L1301 stays) |
| needed-value flag misses block tails (ir-facts, surface) | passed down (D2) |
| `-> ret` in a loop exit nested in an arm (surface) | L1405 via the scan into loops (D5) |
| arrays through `(W, [T; n])` (semantics) | slice 2, with the residual-type alias rules named (D9) |
| parallelism lost inside acting arms; `V` becomes a host value (semantics, ir-facts) | slice 1 states it; slice 2's pinned dispatch inside the branch (D9); a host-written `V` is a host value by design, its bulk readers pinned tasks that still run as `Split` |
| no check that effects end up gated (ir-facts) | the D7 postcondition + generated property + differential |
| "null by construction" false once ownership is fixed (ir-facts, surface) | step 1 has its own evidence pass; null applies to steps 2–6 only |
| main `placement()` does not read `gated` (surface) | slice-1 GPU verification of launch / upload placement, fixed from facts if it fails (D9) |
| test property vs ADR-0049 (semantics) | integers exact; floats on the exact development face, else order + bound |
| `i < 4` not a proof for a signed index (surface) | the test uses `i >= 0 && i < 4` |


## Original lines 1586-1603: Questions as the draft put them

## Questions as the draft put them

- **Q1 — Missing cases in a statement guard block.** (a) Allowed: a missing pole or `-_->` does nothing, and the
  one-line guard is literally the block's one-arm case (recommended). (b) Blocks stay exhaustive; only the one-line
  guard has an implicit "nothing", and `-false-> {}` must be written.
- **Q2 — An unused value in an arm that reads nothing the arm computes** (`-true-> { 1 / z -> q; "x" -> println; }`,
  `q` never read; the graph cannot tell it from the same line before the guard). (a) A lowering error L1414 when it
  can trap (integer `/` `%`, indexing, update, a call); total ones are dropped as dead code (recommended; existing
  sources with such a line in a pure arm become errors instead of trapping). (b) It runs where its operands are,
  whether or not the arm runs, with a warning. (c) The compiler keeps it in the arm through a new IR operation
  `after : (T × U) → T` threaded by the lowering, which every rewrite and backend must learn.
- **Q3 — Chained one-line arrows as an if/else**: `c -true-> { … } -false-> { … }`, `s -3-> { … } -4-> { … }`.
  (a) Not now: P0004 with a hint to write the guard block; the lexer already emits a guard after `}`, so it can be added
  later without breaking anything (recommended). (b) In slice 1: consecutive one-line arrows on one scrutinee form one
  statement guard.
- **Q4 — After slice 1.** (a) Slice 2 first: arms that give a value and act, `mut` assignment in arms, parallel
  dispatch of heavy arm work, folding decided effectful guards (recommended). (b) Slice 3 first: `-> ret` and mid-body
  jumps from arms, together with the labels work and ADR-0012's break question.
