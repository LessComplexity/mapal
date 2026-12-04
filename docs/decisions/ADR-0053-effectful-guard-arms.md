# ADR-0053: Guard arms that act — effects in guard arms, statement guards and the one-line guard

Date: 2026-12-02 · Status: **slice 1 accepted and landed** (the user, 2026-12-02: slice 1 as drafted, Q1 (a), Q3 (b); 2026-12-04:
the lexical rule on guard arms, G5 decided, the loop's leaving-arm exception kept; 2026-12-05: the guide's forms).
Slice 1 is complete: ownership (step 1), the IR's token `Phi` (step 2), the arm stamp (step 2b), statement guards
(step 3), backends, the one-line guard with chained arrows, tests and docs (steps 4-6), G5, and the guide's forms
(an arm writes an enclosing `mut`, the arrow back is a statement, a `mut` read after its loop holds its final value).
Arm membership is **lexical**; an unused value in an arm is the **warning** L1414. **Open:** slice 2 (an arm that acts
and gives the guard's value, pinned-task dispatch of gated bulk work, `ConstFold` of a decided token `Phi`), slice 3
(`-> ret` from an arm), and the items under "What is open". How each step landed, with its review ledgers, is the
history: [ADR-0053-history.md](ADR-0053-history.md).
Supersedes: ADR-0013's clause "tokens may not pass through `Phi` (both branches compute)".
Amends: ADR-0010 (a second guard-arrow context gate, for the one-line guard).
Refines: ADR-0045 D8 (a `read` inside an effectful arm runs in the arm, never as a launch-time task).
Builds on: ADR-0003 (effects are sequential context, never fanout), ADR-0016 (guard-first loops), ADR-0019 (`seq`),
ADR-0049 (correctness is the flow and the bound), category-ir §4.4 / §4.6 (plan-s39: the condition gates the arms).

## Context

Two forms the user's post shows as the language's syntax fail today on `main` (`d671a479`), `mapal run --interp`:

| program | today |
| --- | --- |
| `fn main() { 5 -> v; (v > 0) -> { -true-> { 1 -> println; } -false-> { 0 -> println; } } }` | `error[L1404] (lower) effectful operation in a Phi-position arm` (`mapal-lower/src/emit/guards.rs:check_phi_arm`) |
| `fn main() { 3 -> s; s -3-> { 7 -> println; } }` ("run the flow only when `s` is 3") | `error[P0115]`: the ADR-0010 gate lexes `s - 3 -> {`, then an anonymous block stage |

What already exists. Since plan-s39 a builder `Phi` is not "compute both, select": `guard_structure`
(`mapal-ir/src/algo/guard.rs`) gives each arm its exclusive work, `GuardSite::gated()` (`algo.rs`) decides whether
that work runs only when picked, and every consumer reads `guard_plan(f).filter(GuardSite::gated)` — the interpreter
(`mapal-interp/src/eval.rs`: `EvalCtx::new`, the `Operation::Phi` arm fires the chosen arm's own-list), the LLVM
emitter (`backends/llvm/src/func/core.rs` `FnEmit::new`, `func/ops.rs` `Operation::Phi` → branch + own-list),
`path_plan`, `ConstFold`, `DCE`. Loop routing arms already fork the world token (`emit/loops.rs:emit_routing_guard`
snapshots `self.token` per arm; `is_loop_fork` in `builder/seal_checks.rs` and `validate/flow_checks.rs`), so a
loop's arms print today. Before this ADR a token `Phi` was refused (builder, validate, seal and the lowering's L1404);
D6 admits it as one fork's meet (`TokenPhiNotJoin` is the refusal for any other token `Phi`).

## Decision

### D1 — Meaning

A guard denotes the copair of its arms in Kleisli(IO) (category-ir §2.3, §4.6): the token fork is `split`, the gated
join is the copair. Operationally, six rules:

| # | rule |
| --- | --- |
| O1 | **Scrutinee first.** The scrutinee's chain, including its own effects (`x -> log -3-> { … }`), completes before any event of any arm. |
| O2 | **Exactly one arm.** The chosen arm's events happen; no event of another arm ever happens — no print, clock read, file read (a missing file in an untaken arm is not an error), trap or divergence. |
| O3 | **Source order inside the arm.** The arm's effects happen in source order (the token thread). A trap in the arm lands among them by source position (`topo_order`'s tie-break restricted to the arm's own work: the order the interpreter fires `GuardArm::own`). |
| O4 | **Between its neighbours.** Every effect before the guard precedes the arm's; every effect after the guard follows them. The guard is one step of the trace. |
| O5 | **An arm that acts is never speculated** — legality, like a trap-capable arm; no cost argument buys it. |
| O6 | **Pure work stays the compiler's** (ADR-0049 D2): outside arms, and total pure work inside them, has no position in the trace. A cheap total arm may still be computed both ways and selected; that is unobservable. |

Device traps (`trap_cell_plan`, rung `device-trap`) are raised at the next *executed* checkpoint; a print in an
untaken arm is not one.

What an arm may hold:

| in an arm | slice | how |
| --- | --- | --- |
| `print` / `println`, the clock (`-> time`), `read` | 1 | token operations on the arm's token walk |
| a call of an effectful function | 1 | token-threaded call; its whole trace is spliced at the call |
| `seq { … }`, a canonical loop (printing or not), nested guards and one-line guards with effects | 1 | composition; a loop joins its arm whole through its `LoopEnter` handle (plan-s40) |
| traps (`/` `%` on integers, index, update, a failing `read`) | already | gated by `can_trap`; this ADR closes holes 1–2 |
| a file write | — | no write builtin exists; any future token operation joins by being token-threaded, with no guard-specific code |
| an arm that gives a value **and** acts (`-true-> { "clamped" -> println; hi }`) | 2 | meaning fixed now: the effects, then the tail is the guard's value (`(IoToken, T)` join) |
| assigning an enclosing `mut` in an arm (L1408 until 2026-12-05) | landed ("The guide's forms") | one more component of the same join, per assigned name |
| `-> ret` from an arm; `-> loop` / `-> :label` from an arm that is not the loop's routing guard | 3 | the rest of the enclosing block becomes the other arms' continuation; needs the labels work and ADR-0012's open "break" question |

### D2 — Arms without a value; statement guards

A guard's value is **needed** exactly when its chain continues (`… } -> r`, `-> println`, `-> ret`) or when it is the
tail of a block whose value is needed. Otherwise it is a **statement guard**. The flag is passed down: the tail of a
Unit function body, an arm block's tail inside a statement guard, and the tail of a `seq` whose value is unused are
statement positions (today `emit_arm_value_inner` lowers every block tail as a value; that changes).

- In a statement guard an arm may be a block with no tail; it denotes `IO<()>`. A tail an arm does have is computed
  only when the arm runs and is discarded.
- A needed value requires a value from every arm, of one type (new **L1410**), and every case covered (L1401, new
  text in D5).
- **Missing cases in a statement guard** (a single `-true->`, a value match without `-_->`): an empty arm — nothing
  happens when it is picked (decided, Q1 (a)). A guard in value position still needs every case (L1401).
- A statement guard none of whose arms acts and whose arms give no value does nothing (today a `TypeMismatch`):
  new **L1413**. A statement guard whose pure arms do give values stays legal as today (its value is dead).

### D3 — The one-line guard

`e -D-> { block }` means "run the block only when `e` matches `D`; otherwise nothing". It is the statement guard with
one arm: `s -3-> { … }` ≡ `s -> { -3-> { … } -_-> {} }`; `c -true-> { … }` ≡ `c -> { -true-> { … } -false-> {} }`;
`-false->` and string discriminants (once the parallel lexer work lands) likewise.

- It never gives a value. A continuing chain (`s -3-> { … } -> r;`) is **L1411** with the fix-it
  `s -> { -3-> 7; -_-> 0; } -> r;`. A tail in its block is discarded, as in every statement guard.
- `e -_-> { … }` is **L1412** ("`-_->` alone always runs: write the block without the guard").
- A jump in its block: the arrow back (`-> loop`, `-> :label`) is a statement and a one-line guard may hold it; the
  block ends when the arm is not taken (the designer, 2026-12-04; section "The guide's forms"). L1409 is left for a
  guard naming every case each of whose arms reaches the arrow back. `-> ret` in its block is L1405, as in every arm
  until slice 3.
- The payload is a block. The brace-less `s -3-> "three" -> println;` is not admitted (see D10, alternatives).
- Headless statements inside the block keep today's rule (L1301): `s -3-> { s -> println; }`, not
  `{ -> println; }`. Seeding them from the scrutinee (ADR-0019 pin a) is a later, separate extension.
- Chained one-line arrows on one scrutinee (`c -true-> { … } -false-> { … }`, `s -3-> { … } -4-> { … }`) form **one
  statement guard** whose arms are the arrows, in order (decided, Q3 (b), in slice 1): `c -true-> { A } -false-> { B }`
  ≡ `c -> { -true-> { A } -false-> { B } }`; a case no arrow names does nothing, as in every statement guard. Each
  arrow follows the previous block's `}` on the same line; a chain never gives a value (L1411).

### D4 — In loops and labeled loops

A guard is a step of the loop body; ADR-0016 places it by where its token goes, with no new rule:

- before the routing guard → in the decide cone: it runs on every trip it is reached, the exit trip included (like
  countdown's in-body `println`);
- inside the routing guard's continue arm → the advance set: only on trips that continue;
- inside an exit arm → `emit/loop_exits.rs:defer_exit_arm` runs it once after the loop, or the existing L1404
  exit-arm text where it cannot defer. A bare-value exit arm whose terminal ends in a guard (`-false-> { (n == 0) ->
  { … } }`) binds nothing, so the guard's value is unread: a statement guard, deferred (step 3 review; before, it was
  lowered for its value and an acting arm met the value-position L1404).

`:outer { … -> :outer; }` (ADR-0012, being implemented in parallel) is a loop: the same holds. A one-line guard is an
ordinary body statement, never a routing guard (D3).

The user's rule (nothing an arm creates is visible outside it) has one exception, older than this ADR (ADR-0016's
loop protocol): a loop's leaving arm's last binding is the loop's result and is seen after the loop
(`-false-> s -> t;`, or a block leaving arm whose last line binds `t`). Reachability holds there: every run that gets
past the loop ran its leaving arm. Its other bindings stay the arm's (L1101 after the loop), and a statement guard's
arms leak nothing (slice review, 2026-12-04). **Kept by the user (2026-12-04)**, exactly as stated above: the leaving
arm's last binding is the one binding that leaves an arm (a value guard's arm value likewise flows out as the guard's
result); every other binding made in an arm stays inside it. Since 2026-12-05 a `mut` read after the loop is the
second way to take a result out (the guide's forms, below); both stay legal.

### D5 — What stays illegal, and how it is said

| case | code | message (draft) |
| --- | --- | --- |
| an effect in a `map` / `fold` body, arms included | L1605 | "a map's cells run in parallel and on the GPU, where nothing prints: compute the value in the map, print after it" |
| an effect in a fanout branch, arms included (ADR-0003) | T0201 | unchanged; the lowering keeps a rejection for an effect in a fanout inside an arm so `--interp` rejects it too |
| an effect in a top-level binding | L1806 | unchanged |
| slice 1: an arm that acts in a guard whose value is needed | L1404 (narrowed) | "an arm that acts cannot give the guard's value yet: act inside the arm, use the value after the guard" (removed in slice 2) |
| an arm with no value where the value is needed | L1410 | "this arm gives no value, but the guard's value flows into `r`" + hint |
| a missing case where the value is needed | L1401 (text) | "the guard's value flows on, so every case needs an arm: add `-false->` (or `-_->`)" |
| a one-line guard used as a value / `-_->` one-liner | L1411 / L1412 | D3 |
| a statement guard that neither acts nor gives a value | L1413 | "this guard neither acts nor gives a value: no arm prints, reads, times or calls an effectful function, and not every arm ends in a value — act in an arm, or give every arm a value and use it" (as landed, step 3 review: an unused line in an arm, even one that may trap, does not make the guard act, so "does nothing" was inaccurate) |
| `-> ret` in an arm, including a loop's exit arm nested in an arm (until slice 3) | L1405 | "an arm cannot return yet: give the guard a value and return it after" |
| `-> loop` / `-> :label`: an arrow back chained onto a value or reached on every trip; a guard every arm of which continues its block; one with no block of its label around it; a block no trip can change | L1304 / L1409 / L1505 / L1502, L1503 | the guide's-forms table below; L1505 covers every `-> loop` outside a keyword loop; L1502 / L1503 say "would run once or never end" |
| assigning an enclosing `mut` in an arm | L1408 | **retired 2026-12-05**: nothing raises it (an arm may write a `mut` declared before its guard) |
| an unused value in an arm (any: it reads the arm's work or not, it can trap or not) | L1414, a **warning** | (the user's rule, 2026-12-04, superseding Q2 (a)'s error) "`q` is never used: it is computed whenever its arm is taken (and only then); use it or delete it". The line runs on match like every line of the arm (the arm stamp, step 2b); the program is accepted. One warning per unused binding, at the last line of an unused chain (`100 / d -> q; q + 1 -> x;`, `x` unused: one warning, at `x`). Reported by `mapal-check` over the lowered graph's `arm_lines` (the lowering's result cannot carry a warning) |

### D6 — IR: the token passes a gated `Phi`

**I1 — Admission.** `Phi : (T × T × Bool) → T` admits a token-bearing `T` when its source is the builder's three-`Pair`
triple. Slice 1 builds `T = IoToken` (statement guards); slice 2 builds `T = (IoToken, V)`, token first, the order
`emit_exit_arm` already packs. **One `Phi` over the pair, never a token `Phi` beside a value `Phi`**: a `read` or an
effectful call yields `(W, x)` whose projections would feed two sites, and neither site's consumer closure would own
the operation. No new operation, no new object kind.

**I4′ — Token exclusivity** (replaces "linear, except the loop fork"). A token-bearing object's token consumers (out
edges whose target carries the token, of any operation: `Pair`, `TimeMs`, `Call`, `LoopEnter`, …) are one, or they
split. A *token walk* from a consumer follows the unique token consumer of each token-bearing object it reaches,
resolves a nested fork recursively to its meet and continues from there, and steps over a loop SCC from its entry to
its token-carrying exit. The consumers are legal iff their walks combine into one walk: two walks combine at a `Phi`
triple when one ends at its slot-0 `Pair` and the other at its slot-1 `Pair` (the combined walk continues from the
`Phi`), and, as the last step only, a walk reaching a `LoopBack` into the object's SCC combines with one reaching a
`LoopExit` out of it (today's loop fork, its base case). A value match's `n + 1` consumers and a guard in a jump arm
(three consumers: two arm entries and the exit route) both combine. A token-bearing `Phi` that is not a triple or not
such a meet is `TokenPhiNotJoin` (the renamed `TokenInPhi`). The rule is graph-local: it reads Tarjan SCCs only (as
`is_loop_fork` does), never `guard_structure` or `loop_plan`, so seal can run it before `check_loops` and `validate`
stays an independent re-derivation.

**I3 — Containment.** The non-token result of a token operation on an arm's walk (the clock's milliseconds, a read's
array, an effectful call's result) and everything computed from it reach the world after the meet only through that
arm's slot, or die — and is computed in the arm: never from both arms' results, never with a value written after
the meet (downstream of its `Phi`, back edges aside, or of what a loop whose body holds the meet writes on leaving).
Escaping is `EffectEscapesArm`. Lowering never builds it (arm scopes are popped); I3 catches a builder or rewrite
bug. With D7's ordering rule (a token `Phi` follows everything its arms' seeds read from outside) it makes the
seeding in D7 exact: a dead line of an arm may still read a value no ancestor of the `Phi` writes — a loop's result
the program prints later, a value written after the guard — and only the ordering puts it first (step-2 review: I3
alone did not); in a loop body `loop_plan`'s decide cone follows the same edges, and an input written after a clock
the `Phi` precedes runs before that clock (the fence yields to the gate; step-2 review, second round).

Enforced as twins, as today ("seal Ok ⇒ validate empty"): `builder/seal_checks.rs` (`check_token_linearity` →
`is_exclusive_fork`, a new `builder/token_forks.rs`) and `validate/flow_checks.rs:check_tokens` + `validate.rs:edge_type_ok`
(an independent `validate/token_forks.rs`). `FnBuilder::phi` drops its `TokenInPhi` refusal. No graph built today
contains a token `Phi`, and the widened consumer kinds only accept graphs refused before, so every existing graph
validates unchanged — and `loopcall.mapal` (hole 4) seals.

### D7 — Facts (all in `mapal-ir`, stored on the graph as today; no backend re-derives them)

**`guard_structure` — ownership** (`algo/guard.rs`; the ownership code moves to a new `algo/guard_own.rs` to keep
both files under 1,000 lines):

- **G1 — Hierarchy.** Sites are finalized inner-first (topo order of their `Phi`, as today). An arm subtracts the
  *final* own lists of the sites nested in it (transitively), not their raw lists, so work a nested site's re-close
  drops stays with the enclosing arm. RE-CLOSE counts a consumer as covered when it is owned by this arm, by a nested
  site whose `Phi` this arm still owns (transitively), or by a loop unit whose handle this arm owns. Fixes hole 1.
  **G1's limit — gate only what must be gated** (step 1 review). Of the work an arm keeps only because sites nested
  in it read it (what a re-close blind to the nested sites drops), what may trap or not end where it is written
  (the alone facts below, a loop) stays, with whatever reads it, and so does a nested site's `Phi` whose site's work
  (its arms, the sites and loops in them) may trap or reads work the arm keeps — hoisted, that site would lose its
  encloser, run in the flat walk and read the kept work before the arm writes it (review of step 1: `b -> { -true->
  q; … }` beside a kept `10 / z -> q` panicked the interpreter and gave wrong values compiled); the rest
  is total and reads only work available
  outside the arm, so it runs where it is written, as before step 1 — a task, a split, a device cell. Kept strictly,
  a 4M-cell map both arms of a nested site read became sequential host code in the branch (no device kernel; 3 ms
  → 51 ms when the arm is taken, faster when not): a heavy-arm policy question that slice 2's pinned dispatch
  answers for every gated bulk op alike, not one step 1's correctness fix should change.
- **G2 — Token seeding.** For a token-bearing `Phi`, each arm's token walk (I4′) — its token operations, the `Pair` /
  `Proj` edges threading the token, nested meets, the handles of token-carrying loop units — seeds the arm before
  consumer closure. I4′ makes the walk the arm's alone; RE-CLOSE never drops a seed (`debug_assert`). The seeds and
  what they read from outside are one stored, graph-local fact (`token_arms`: `TokenArms { work, inputs }`), and
  `topo_order` places a token `Phi` after every input (its triple waits for them; the clock fences keep the order):
  the arms fire at the `Phi`. Where the cone of the walk's non-token results enters the body of a loop the walk does
  not step over (an unused line in a later loop of the arm reading a printing loop's result), that loop — unless it
  holds the guard, or a loop the walk holds or another such loop holds it — joins the walk by its `LoopEnter`: the
  arm holds it whole and its
  body is no input (I3: it is computed from the arm's effect results; step 3, found by the generated programs). A pure guard among the seeds (on the arm's clock reading or read array) is `enclosed`:
  only the arm runs its `Phi`, and when it dies in the arm its eager arms would run in the flat walk alone — a loop
  body's driver runs its cones, which a dead value is in none of.
- **G3 — Dead cones, by the arm stamp** (step 2b; the user's rule of 2026-12-04, option (b) below). Arm membership
  is lexical: everything written after a guard arrow is that arm's flow and runs only when the arm is taken; it may
  read values of enclosing scopes; nothing it creates is visible outside it. The lowering records, for every
  morphism, the arms it is written in from its scope stack (`CategoryIr::arm_at`: a path of `(site, arm)`,
  outermost first; each lowered `Phi` closes its site, `CategoryIr::guard_site`), a side table on the graph carried
  like `inlined_at`. `arm_lines(f)` (stored, graph-local) gives each lowered guard's **unused lines**: morphisms
  stamped with an arm (at any depth) none of whose results reaches a root. Ownership seeds each arm with its lines
  beside its boundary edge (pinned like G2's seeds: no clock epoch or G1-limit hoist moves one out — out of the arm,
  a line would run at its own place in the order, which can follow the `Phi` that fires its readers), so an unused
  line — trap-capable or total — and the arm work it reads run only with the arm (hole 2; `deadtrap`, `g3_gap`,
  `deadtotal1`). A dead guard written in an arm is `enclosed` (its eager arms would run in the flat walk alone);
  `topo_order` places a `Phi` after what its lines read from outside (`topo_waits`, as for G2), and `loop_plan`'s
  decide cone follows the same edges. "From outside" is by the stamp: an object a morphism written in the arm writes
  is the arm's own (its lines', or its live work's — upstream of the `Phi`, a loop the arm holds included), never a
  wait. A `Phi` whose arms' lines read a loop's trip state is that loop's: `loop_plan`'s variant set follows the waits
  (a triple waiting on a variant object is variant), so a guard written in a loop body whose condition and values the
  loop does not move — dataflow alone makes its `Phi` invariant — runs each trip, its arm's lines reading that trip's
  state; the deferred-loop gate's regions (`loop_inputs`) and a trip's clock fence (`fence_trips`) count it in the
  loop the same way (review of step 2b). Dead work no stamp places (written outside every arm; a builder graph) is
  no arm's, as before.
- **G4 — Units.** A loop unit's join test refuses observable sinks only (`Return` / `Output` targets); dead
  `Temporary` sinks of members are G3's.
- **G5 — decided: work written before a guard runs where written** (the user, 2026-12-04, the lexical reading; landed:
  section "G5 decided"). A line above a guard belongs to the enclosing scope: it runs there whether or not the arm
  that reads it is taken, and if it may trap it may trap there. A lowered guard's arm (its stamp's site) holds no work
  its stamp places outside the arm that may trap or not end wherever it runs (`OwnCx::traps_here`: the alone judgment
  below, a loop by its handle, a nested site's `Phi` whose work holds such a morphism) — `guard_fence` in
  `algo/guard_own.rs`, applied per arm after the hierarchy subtraction and before the clock epochs, so such work also
  stays before a later clock read (the clock fence). Total work may still run lazily with an arm (unobservable), and
  the clock epochs below still move total pre-read work out. No rewrite moves such work into an arm: map fusion fuses
  a producer written in other arms than its consumer only when the producer is total
  (`CategoryIr::traps_where_written`, the same judgment as a query). A `Phi` no lowered guard closes carries no stamp
  (a builder that does not call `new_guard_site` / `enter_arm` / `closing_site`): its arms keep the consumer closure's
  laziness, and there a dead reader still decides it (DCE can drop a trap); the generators stamp their guards. The
  history below (the clock epochs and the open case they left) stands as written; the open case is closed by this
  decision.
- **G5 — clock epochs.** Work an arm holds that is written before a clock read its `Phi` is after (a lower
  `clock_epoch`) leaves the arm and runs where it is written, unless it may trap or not end wherever it runs
  (`alone_local_trap`, over `bounds_alone` and `fn_trap_alone`; a divisor in `BoundsProof::divisor_total` is total):
  legality first, such work stays and is timed in the arm's bracket. Under the lexical decision above, trap-capable
  work written before a guard runs where written, so it also precedes a later clock read. Closed for lowered or stamped
  graphs; a `Phi` no lowered guard closes keeps the consumer closure's laziness.

**`guard_plan` — flags** (`algo.rs:GuardArm`, `GuardSite`; `algo/guard.rs:guard_plan_compute`):

- **`GuardArm::effects`**: the arm's transitive own work holds `Print`, `TimeMs`, `Read`, a token-threading `Call`,
  or a token-carrying loop handle; inherited upward like `can_trap` / `heavy`.
- **`GuardSite::enclosed`**: the site's `Phi` lies in the transitive own work of a gated arm and its work must fire
  with that arm — it is gated by its own flags, its work (nested sites' and owned loops' included) reads work only a
  gated site fires (G1 keeps trap-capable shared work in the enclosing arm), or an enclosing arm's condition narrows
  it (`cond_reads` up the chain), or its `Phi` is a G2 seed (a guard on the arm's effect results); computed in a
  downward pass (outer sites first) after the upward pass. A total,
  light site that reads only work every walk runs stays ungated: its arms are eager, as before step 1.
- **`gated()` = `effects || can_trap || heavy || cond_reads || enclosed`**, legality first. Every consumer that
  filters on `gated()` now gates acting arms with no code of its own.
- **Postcondition** (`debug_assert` in `guard_plan_compute`, and a generated-program property): every token
  operation on a walk between a fork and its meet lies in exactly one gated arm's transitive own work, and every
  token-bearing `Phi` is a gated site. The interpreter cannot see a violation (its token is the output log,
  `RValue::Token`, so an ungated print vanishes when the other slot is selected) but compiled code prints it; the
  differential tests and this check catch it. And (step-2 review) gated work reads from outside only what `topo_order`
  places before the outermost gated `Phi` that fires it — where every walk runs it.

**`path_plan`** (`algo/paths.rs:path_plan_compute`):

- **P0 — A gated host `Phi` fires its arms on the host** (step 1, the clock-order hand-off). A gated site whose `Phi`
  the host runs (its condition a host value, or the `Phi` inside a host loop) has its arms' transitive work — nested
  sites' and owned loops' whole — on the host spine: the emitter emits that work inside the `Phi`'s branch on the
  host, so `path_plan` no longer drafts it into a launch-dispatched task that the emitter leaves empty (the host then
  read task objects without a wait), and its reads of task objects wait like every host read. P1 adds the read and
  clock overrides acting arms need.
- **P1 — An acting site runs on the host spine.** `host_site_member` (beside `host_loop_member`): for each gated site
  with `effects`, its `Phi`, every arm's transitive own work (nested sites included) and the members of every
  arm-owned loop unit. It joins `is_host` and overrides `is_read` (ADR-0045 D8's launch-time read task), `is_clock`
  (plan-s33b's clock task), `is_scalar` and `loop_of` for those morphisms: an untaken arm opens no file and reads no
  clock. Today a gated morphism of a host `Phi` falls into a launch-dispatched scalar task — before its condition
  exists.
- **P2 — Gated checkpoints wait where the oracle runs them.** A checkpoint inside gated arm work — an arm-owned
  loop's members included, which the `Phi` drives from its handle — waits as if it stood
  at the topo position of its outermost enclosing gated `Phi` (`checkpoint_wait(m, point)`), because the oracle fires
  arm work at the `Phi`: a task trap whose site lies between the arm's print and the `Phi` must be delivered first, as
  in the oracle. Gated checkpoints keep not marking tasks as waited for later ones (existing).

Facts that do not change, and why:

| fact | why |
| --- | --- |
| `loop_plan` | a guard in a body lands in the decide or advance cone by reachability from the routes (D4); that reach goes through a token `Phi`'s triple to its arms' inputs (`token_arms`, the gate `topo_order` keeps), so what an arm's dead lines read is computed in the `Phi`'s phase — corrected in the step-2 review's second round: "does not change" was wrong for those inputs |
| `access_plan` | a token reads and writes no bytes; an `(IoToken, V)` value's storage class is `V`'s, as `Read`'s pair already is |
| `last_use_plan` | arm-only values die in the arm, as for today's gated arms; the arena already filters gated uses (`resident/arena.rs` `gated_use`) |
| `bounds_proof` | a condition narrows its arm's own work (`cond_bounds`); G1 and G3 keep more work in arms, so it proves more, never less |
| `static_plan`, `unchanged_plan`, `call_keep` | a value with the token in its cone is never static or unchanged (`inputs` holds the token) |
| `trip_split` | already refuses trips whose state carries a token |
| `trap_cell_plan` | a checkpoint is an executed print / clock / host trap / exit / device-to-host copy |
| `emission_plan`, `residence_plan`, `precision_plan`, tile / unit / stream plans | bodies stay token-free; an `IoToken` `Phi` erases |

One check, not a change: a `time` inside an arm and `algo/loops.rs:fence_clocks` (`is_cut`). If segment assignment
cannot place the `Phi` after its arm's clock, `is_cut` skips a clock on a token walk that enters a `Phi` triple
(a linear walk, mirroring the loop exclusion). Pinned by a `clock_fence.rs` case either way.

### D8 — Rewrites

**The arm stamp (step 2b) through every rewrite.** The replay copies each morphism's stamp with it
(`FnBuilder::copying(ir.stamp(m))`), and every copy of a body names its sites afresh (a function's replay, an inlined
callee, an unrolled trip, a synthesized body), so two copies of one body never share a site: `Inline` puts the
callee's body in the call's arms (`enter_call`); `Unroll` copies each trip in the loop's arms (`enter_trip`) and builds
a body site's arm work no cone of the loop holds — loop-invariant work a gated in-body arm owns, the arms' unused
lines — in each trip's own arm, never once outside the trips; `LiftLoops` copies a body site's unused lines into the
lifted body with their site, the body's stamps relative to the loop (`enter_body`), the `Map` / `Fold` in the loop's
arms; `MapFusion` copies each body afresh; the precision store's body copies and inserted roundings keep their
source's arms. `CSE` keys an arm's unused lines and its work that may trap wherever it runs by their stamp — every
writer of the object, a pack's `Pair`s included (second review of step 2b): merged out of their arm they would run
where it is not taken, gain readers outside it, or (live work that may trap, merged with its twin in the site's other
arm under `guard_scope`'s shared key) run before the `Phi`. The work that may trap is the stored fact `arm_traps(f)`
(the morphisms stamped with an arm of a site the function still closes that `traps_alone` under `bounds_alone`), which
`guard_plan`'s postcondition `guard_stamp_check` (debug builds) reads too; the fact asks the alone proof only where a
stamped `Div` / `Mod` / `Index` needs it, and CSE asks the fact only where two objects meet in `guard_scope`'s shared
key, keying them apart when their trap stamps differ (an earlier `traps_alone` key asked it for every function each
round, `llama` +4% compile time, and was removed in step 2b; asking `arm_traps` of every function cost the same, so
the review's fix asks it lazily; the review found `guard_scope` alone did not keep such work in its arm:
`guard_scope` merges an arm's own work across the site's two arms where the site runs once per walk, each arm apart in
a loop body). Total work keeps its existing key (a merged value read in both arms runs before the `Phi`,
unobservably). `ConstFold` drops the losing
arm's transitive own work, which now holds its unused lines; the winner's stamp entries for the decided site are
inert (no `Phi` closes it). The static fold's evaluation cone includes a `Phi`'s unused lines (`static_cone`: the
`Phi` fires them; one reading a run-time value keeps the guard for the run) and drops them with the decided guard
(`drop_cones`). `DCE` deletes an unused line only when it is pure and total (its existing rule); a trap-capable one
stays, gated. G5 (decided, the lexical reading): `MapFusion` fuses a producer map written in other arms than its
consumer (`arm_at` differs) only when the producer is total (`CategoryIr::traps_where_written`): the fused map sits
in the consumer's arms, so a producer written before a guard that may trap would run only with the arm.

`ConstFold` keeps refusing token winners in slice 1 (snippet 2 is a run-time branch on a constant: correct, not
folded). Slice 2 folds a decided token `Phi`: forward its target to the winner's token and delete the triple and the
loser's own work, token operations included, in one plan — then the fork keeps one consumer and the winner's last
token one consumer, so I4′ holds after re-seal. `DCE` already roots every gated `Phi` and every token chain; with G3,
a dead reader of arm work no longer changes the arm's verdict, so the plan-s40 verdict-cone pin (`analyze_dce`,
find [5]) is needed only for dead work G3 cannot attribute. `CSE` never merges token producers. Inline and unroll copy
builder triples whole; facts are recomputed on the rewritten graph, so G2/G3 apply after inlining.

### D9 — Backends

- **Interpreter / oracle**: no code change. `EvalCtx::new` gates every `gated()` site; the `Phi` handler fires the
  chosen arm's own list in topo order and selects the staged token (a token `Phi` selects one arm's log).
- **LLVM, CPU host**: `func/ops.rs` `Operation::Phi`, gated branch — store nothing when the target lowers to no type
  (`IoToken`). The branch, the own-list emission inside it and the per-morphism checkpoint call exist; "emission
  position in the block is the ordering the token models" (`func/ops/misc.rs:emit_time_ms`). Slice 2 stores the
  residual component of `(IoToken, V)`, and for an array `V` also teaches `frame/views.rs`, `resident/plan.rs` and
  `resident/cell_of.rs`'s `Phi` alias rules the residual type.
- **GPU (NVPTX through the same LLVM backend)**: device code never acts — bodies, cells and sites are token-free
  (`TokenInBody`, L1605) — so an acting arm is always host code. What moves to the host: the acting site's `Phi` and
  its arms (P1); a device-resident condition, by one scalar device-to-host copy at the `Phi` (already a checkpoint,
  device traps raised there); a device value an arm prints, copied inside the branch; the clock's GPU sync
  (`emit_time_ms`), inside the branch. A device site owned by an arm (the main `placement()` does not read `gated`, so
  a gated tile site can be device-placed) must launch inside the branch, and its uploads and allocations must not be
  hoisted out of it: slice 1 verifies this on one GPU program; a mismatch is fixed in `ResidentPlan` from the gated
  facts, never re-derived.
- **CUDA C emitter** (`backends/cuda/src/func.rs`): it emits some gated sites strictly (both arms); for an `effects`
  site it returns `EmitError::Unsupported`, and `func/walk.rs`'s `Phi` skips an erased target. **Verilog**:
  `Unsupported` for a token `Phi`.
- **What stays parallel, what becomes ordered** (ADR-0003). Effects stay sequential context: one token, fanout
  branches still may not act. All pure work outside an acting guard stays parallel (tasks, `Split` sites, device
  launches, the scrutinee's computation). Inside an acting arm, work runs after the condition, inside the branch; in
  slice 1 a bulk op there runs sequentially on the host, which is today's behaviour for every gated bulk op
  (`paths.rs` ponytail "sequential guarded maps"). Slice 2 removes that limit generically: a bulk op owned by a gated
  arm of a host-spine `Phi` becomes a **pinned task** (`Task::pinned`, `mapal_par_run_pinned`, the mechanism
  `host_read_bulk` already uses) whose `run_at` is inside the branch — a `Split` over the cores or a device launch,
  dispatched by the host only when the arm runs. That also restores parallelism to today's heavy pure arms.

### D10 — Surface

- **Lexer** (`mapal-syntax/src/lexer.rs:try_guard_arrow`; amends ADR-0010). A second gate beside the statement-initial
  one: lex a guard arrow when the previous token ends an operand (`Ident`, `Int`, `Float`, `Str`, `true`, `false`,
  `)`, `]` — not `}`), only spaces or tabs separate it from the `-` (never a newline), the discriminant is tight (as
  today), and the next non-space byte after `->` is `{`. So `s -3-> {` is a guard; `s-3->{`, `s -3-> x`, `a - 3 -> {`,
  `a-1->c`, statement-initial `-7->x;` keep today's readings, and an arm on the next line is never a one-liner.
  Accepted wart, named in the amendment: `x -1-> { … }` (space before the minus, none after) was `(x - 1)` into a block
  stage and is now a one-line guard. The formatter never writes it (it writes `x - 1 -> {`), the committed corpus has
  none (pinned by a corpus test: every committed `.mapal` / `.flow` lexes identically), and where the old reading
  continued its chain (`… } -> r;`) it becomes L1411, not a silent change.
- **Parser** (`parser/chains.rs`). A `Guard` token after an operand end parses a one-arm stage,
  `StageKind::Guard(vec![arm])` with a block payload — no new AST node, so `mapal-check` (T0201), typing, the effect and
  loop scans and the LSP walk see it. It is a statement: it may end a statement chain or a block's tail, never be a
  stage of a guard arm's chain payload (P-error: "put this arm in a block"), so an arm list can never be misread as a
  nested one-liner. A guard arrow right after a one-liner's `}` on the same line is that statement's next arm (Q3 (b):
  the chain is one statement guard); after any other `}` it keeps today's handling, with a P0004 hint "bind the value
  first: `… -> m; m -3-> { … }`". A guard arrow at statement start inside the one-liner's block is P0004 with the hint "for
  several cases write `s -> { -3-> …; -_-> …; }`".
- **Formatter** (`format.rs`, where every `Guard` forces a newline). A `Guard` whose previous token is an operand end
  stays on its line with one space each side; the block is multiline, as CLAUDE.md requires. `format_source`'s re-lex
  check (F0001) catches a wrong rule.

  ```flow
  fn main() {
      3 -> s;
      s -3-> {
          7 -> println;
      }
  }
  ```

- **Lowering** (`emit/guards.rs` → a new `emit/effect_guards.rs`). Snapshot `t0 = self.token`; for each arm restore
  `self.token = t0`, push a scope, emit the arm, record its final token. **Classify by the tokens, not by a scan**: if
  no arm changed the token, take today's path (identical IR for every program that lowers today); otherwise build the
  right-folded `Phi` chain over the arms' tokens through the `self.phi` wrapper (type recorded, derives-from-merge tag
  propagated) and set `self.token` to the join. A missing case passes `t0` into its slot. This sees loops in arms, so
  hole 3's program becomes L1404 (a value guard with an acting arm) in slice 1 and works in slice 2. `scan_phi_arm`
  descends into loops (`effect_block` does) for diagnostic spans and for L1405 on a loop exit arm's `-> ret`.
  `check_phi_arm` stops returning L1404 for statement guards. Typing (`typing/walk.rs:guard`, `arm_value`): a block
  arm with no tail is `Unit`; arms unify; an all-`Unit` guard is `Unit`.
- **LSP / editors**: hover on a one-line arrow ("runs the block only when `s` is 3"); the new diagnostics; the VS Code
  and nvim grammars already match `-D->` without context; `editors/test/fixture.mapal` gains the forms.
- **`docs/syntax.md`**: the guard row becomes "a guard: exactly one arm runs; its arms may print, read and call
  effectful functions, in order with the code around it", plus two rows:

  | form | what it says | decision |
  | --- | --- | --- |
  | `(c) -> { -true-> { "yes" -> println; } -false-> { "no" -> println; } }` | a guard as a statement: only the chosen arm's effects happen, after everything before the guard and before everything after it | ADR-0053 |
  | `s -3-> { 7 -> println; }` | a one-line guard: the block runs only when `s` is 3; otherwise nothing happens | ADR-0053 |

## The interpreter

Unchanged code; it stays the reference semantics. Its outcomes change where holes 1–2 made an untaken arm trap
(`Trapped` → `Done`), which is the documented meaning ("exactly one arm runs").

## Tests

**Snippets, end to end** — interpreter, LLVM CPU at `-O0` / `-O2` raw and rewritten, GPU profile on the local RTX box:
snippet 1 → `1` (with `v = -5` → `0`); snippet 2 → `7` (with `s = 4` → nothing).

**Order**: `"a"`, a guard printing `"b"`, `"c"` or `"d"`, then `"e"` → `a b c e` / `a d e`; an effectful call in the
scrutinee chain before the arm's effects; an effectful callee called from an arm; `seq` in an arm; nested three deep,
every combination; a value match with five acting arms; a statement value match with a missing case (Q1).

**Partiality boundaries** (`mapal-interp/tests/traps.rs`, `divergence.rs`, `read_builtin.rs`, then the LLVM
`differential` harness):

| program | outcome |
| --- | --- |
| untaken arm: `100 / d -> q; q -> println;` (d = 0) | `Done`, no output from the arm |
| taken arm: `"a" -> println; 100 / d -> q; q -> println;` | `a`, then `Trapped(DivZero)` |
| untaken arm reading a missing file | exit 0; taken: the arm's earlier prints, then exit 103 |
| untaken arm holding a loop that never exits | `Done`; taken: the arm's earlier prints, then `Diverged` |
| untaken arm: `-> time -> t;` with `t` unused | the clock is not read (fact: `TimeMs` in the arm's own work) |
| untaken arm: `x -> show;` (effectful, result discarded) | no output |
| `nested_reclose.mapal`, `nesttrap.mapal`, dead `10 / x -> q;` reading an arm value | `Done` (today they trap) |
| dead `10 / z -> q;` reading only pre-guard values | untaken: `Done`; taken: `Trapped(DivZero)` — the line runs on match (step 2b); warning L1414 |
| `(i >= 0 && i < 4) -true-> { xs[i] -> println; }`, `i = 9` | `Done`; `bounds_proof.proven` holds for the index |

**Loops**: countdown with `n -2-> { "two" -> println; }` before the routing guard (printed on the exit trip too), in
the jump arm (not on the exit trip), in the exit arm (once, after the loop); `() -> hi;` first in a jump arm (seals;
hole 4); labeled-loop variants once labels land; L1409 for a one-liner that jumps.

**IR** (`mapal-ir`): seal and validate accept every lowered shape and reject, as twins: two token consumers no
selector separates (`TokenNotLinear`), a token `Phi` that is not a meet (`TokenPhiNotJoin`), a yield escaping its arm
(`EffectEscapesArm`); twin-agreement property. `guard_plan`: `effects` set and inherited, `enclosed`, the
postcondition. `path_plan`: no task contains an acting site's work; an arm's clock and read stay on the spine; P2's
wait point. `builder/tests/tokens_calls.rs`'s `TokenInPhi` test flips.

**Rejection tests flip to acceptance** with the regression they guarded stated positively:
`rejection/chains_guards.rs:l1404_guard_arm_effectful`, `rejection/seq_regressions.rs:l1404_effectful_seq_in_phi_arm`
("the seq's effect runs only when its arm is taken"), `atk_03_effectful_call_in_phi_arm_rejected` (statement form);
`l1404_effectful_fanout_in_phi_arm` stays rejected.

**Generated programs** (`crates/mapal-rewrite/tests/testgen/`, not designed on these cases):

- IR level: `Step::EffectGuard` beside `Step::PhiTrapArm` (`mod.rs`), placed at the print points of the closed `main`
  (`script.rs`): a random condition; each arm 0–2 prints of integer pool values; optional arm-owned trap-capable work,
  a dead clock or yield, a nested `EffectGuard`, an effectful helper call; the one-arm shape (one side passes the token
  through); inside generated loop bodies before the routing guard and in the jump arm.
- Surface level: a new `testgen/effect_arms.rs` rendering source — statement guards, one-line guards, missing cases,
  loops, nesting to depth 3 — with laws: one-line ≡ block form; a guard of single prints ≡ a value guard then a print;
  a constant condition ≡ the chosen arm inlined; `mapal fmt` idempotent and token-identical.
- Properties: seal and validate clean; the D7 postcondition; `eval ∘ rewrite = eval` on stdout bytes and outcome;
  compiled = interpreter on stdout bytes and outcome. Integer values compare exactly; a float is printed only on the
  exact development face, otherwise the gate compares event order and checks each value against its bound
  (ADR-0049 D3). Parallel under `MAPAL_TESTGEN_JOBS`, same draws and counters; coverage counters non-zero.

**Syntax**: lexer goldens (`s -3-> {` → `Ident Guard LBrace`; the unchanged readings of D10; a newline before `-3->`);
the corpus lex test; formatter goldens and `mapal fmt --check` on every new fixture; LSP diagnostic snapshots.

## The guide's forms (2026-12-05): an arm writes a `mut`, the arrow back is a statement, values after a loop

The designer's rules of 2026-12-04 (drift-map D8.1 / D8.2 / D8.4 / D8.5; D8.6 on ordering is unchanged by them).
The guide's programs `docs/guide/programs/{carry-out,countdown,labels}.mapal` print their recorded outputs (`1`;
`3 2 1`; `10`) under `--interp` and compiled, raw and rewritten, on x86-64-v3 and the rtx-5080 profile; they left
`PENDING` in `docs/tools/guide.py`.

- **An arm writes a `mut` declared before its guard** (D8.2; slice 2's row, brought forward). What an arm wrote is
  read off the scope it leaves (`ScopeStack::written_since`: the bindings of the frames around the arm whose *write*
  is another than before the guard — writing the value a name already holds is a write), so a write in a nested
  guard, a block run once, a `seq`, an indexed update, a loop's exit and the arrow back's flag are one case. After
  the guard the name holds the merge of "written" and "kept": one more component of the guard's join
  (`emit/effect_guards.rs` `join_arms`) beside its value and its token. One component is the `Phi` itself (the same
  graph as before for every guard that wrote nothing); several are packed in each arm — a case that does not write a
  name passes its value before the guard — and one `Phi` joins the packs, so a site is still closed by one `Phi`
  and `gated()` gates the arm's work as before. A statement guard acts when an arm writes (L1413's text says so). A
  name **made** inside an arm stays the arm's (L1101 after the guard). **L1408 is retired**: nothing raises it.
- **The arrow back is a statement** (D8.4): `-> loop;` / `-> :label;` says its block has another trip. Two
  lowerings, one meaning (`labels::routing`):
  - *the routing guard* — the block's last step is a guard over `true` / `false` and every arrow back to the block
    stands among the steps of one of its arms (anywhere among them: steps after the arrow still run; or through a
    trailing inner loop's leaving arm, ADR-0012). That arm continues, the other — written, the leaving arm, or not,
    the one-arm guard — leaves. This is the canonical loop of before, unchanged: the one-arm loop lowers to the IR
    of its two-arm twin (`-false-> {}`), spans aside, so `loop_plan`, `trip_split` and `bounds_proof` read it as
    they read the leaving-arm form (tests below);
  - *the flag* — any other placement (a nested guard, a guard that is not the last step, an integer or string
    match, several arms, an inner block's arrow to this one): the trip's steps run whole with the block's flag
    false at its start; each arrow back to it sets it (`labels::flag_name`, a name no identifier spells, written
    like any `mut`: the guards' joins merge it); the loop goes round with the trip's last values iff it is set.
    One `LoopMerge`, one `LoopBack`, one `LoopExit`: a canonical loop whose continue condition is "an arrow back
    was reached". Reaching it twice sets it twice: once.
  An inner block's arrow to an enclosing label writes that block's flag, which the inner loop carries and hands
  back like any `mut`. **One canonical loop a function**: a loop nested in another is lowered as a function of its
  own, called where it stands (ADR-0012's outlining, for every nested loop now — its leaving arm's steps run after
  the call; without one it leaves with its state), so nested loops share `mut`s and the token through the call.
  The one nested shape of before, an inner loop whose leaving arm returns, stays in place.
- **A `mut` read after its loop holds its final value** (D8.5). The loop's exit carries the assigned names the code
  after it reads (`live::live_after`: a second run of the liveness equations over every name, with scopes — a name
  an arm writes counts as read at its guard, since the merge reads the value before it); the names are rebound to
  the exit's parts, so the read depends on the loop. A loop none of whose names is read after it exits as before
  (every committed program: same text). **The leaving-arm form stays** (the user, 2026-12-04): `-false-> x ->
  name;` names the loop's result; where the code after the loop also reads a `mut`, the arm runs after the loop on
  an exit that carries both (`defer_exit_arm`).
- **After the review of the guide's forms** (the same day): steps after a one-arm deciding guard move into its arms before
  typing (`normal.rs`), so the routing-guard loop is the same IR as its two-arm twin; L1505 covers every `-> loop`
  outside a keyword loop; an arrow back after a guard's `}` is a step; `bounds_proof` ranges a carried counter through
  guard merges; a callee leaves a carried-through array in its argument's buffer (`carry_through`), so nested loops share
  arrays without copies.

**What stays illegal, and how it is said.**

| code | before | now |
| --- | --- | --- |
| L1408 | an arm assigning an enclosing `mut` | retired |
| L1409 | a one-line guard that jumps; a jump from a nested guard; integer / string routing arms; a block run once whose guard jumps | only: a guard naming every case each of whose arms reaches the arrow back to one block, outside every other arm ("its block would never end") |
| L1304 | a jump with steps after it; a jump before its arm's last step; a loop leaving with `-> :outer` not last in a routing arm; a chained or unconditional jump | only: an arrow back chained onto a value (`x -> loop;`), and one no guard arm stands before ("reached on every trip"). (Until the review below, also one straight after a guard's `}` with no `;`.) |
| L1407 | a routing guard that is not the body's last step | only: a leaving arm with no terminal (that guard is the flag form now) |
| L1107 | every `mut` a loop assigned, read after it | only where the exit cannot carry the name: a headless leaving arm (`-false-> -> c;`), a nested loop that returns |
| L1504 | every nested loop but `-> ret` exits; shared `mut`s; a loop in a printing loop | only for the nested loop that stays in place (its leaving arm returns): sharing a `mut` or the token with its outer loop; and `-> ret` in a loop that stands as its own function |
| L1405 | `-> ret` in a guard arm | unchanged — and it is what a `-> ret` in an arm of a guard that is no routing guard (the flag form) draws: read the `mut` after the loop and return there |
| L1404 | an arm that acts and gives the guard's value | unchanged (slice 2) |
| L1413 | a statement guard that neither acts nor gives a value | unchanged; a write of a `mut` declared before the guard is acting |

## What is open

- **Slice 2**: an arm that acts and gives the guard's value (L1404 stays until then); `(IoToken, V)` joins and the
  residual-type alias rules for array `V`; pinned-task dispatch of gated bulk work inside the branch (an acting arm's bulk
  work is sequential host code today); `ConstFold` of a decided token `Phi`.
- **Slice 3**: `-> ret` from an arm and mid-body jumps (L1405), after ADR-0012's break decision. Returning from a
  flag-form loop is the same item.
- **`trip_split` on flag-form loops**: the flag form is a canonical loop, but `trip_split` is not shown to count one;
  the generic direction is a rewrite (a value read only by an edge that fires under `c` may read `Phi(a, b, c)` as `a`).
  Also open: an independent read placed after a write, and calls in guard arms of flag-form loops.
- **A nested loop's leaving arm that binds** (`-false-> s -> d;` inside another loop): `d` is not seen after the loop
  (L1101); write the result to a `mut`.
- **Backends**: an acting guard site is `Unsupported` in the CUDA C++ crate; Verilog has no emitter.
- **Spec patches (the user's)**: `docs/spec/category-ir.md` 4.6, `docs/spec/mapal-as-implemented.md` 2.4 / 3.2, HANDOFF 4.1,
  the ADR-0010 pointer to the second gate and the `x -1-> {` wart, the ADR-0013 superseded-clause pointer.
- **Measured, not closed**: llama compile time +3-4% from the ownership work.

## Evidence pass (CLAUDE.md)

- Step 1 changes codegen only where an arm shares trap-capable work with a site nested in it, or a gated in-body arm
  holds loop-invariant work a rewrite moved (as landed: no suite or committed program — G1's limit leaves total shared
  work where it was). Intent per changed program: the morphisms the old cascade or the sink refusal left ungated are
  emitted inside their arm's branch block; nested sites that read them are branches; no new host↔device copy or
  allocation; device text unchanged except where a morphism that became gated stopped being a device cell (each
  listed). `benches/local/gpu_changed.sh` names the changed suite programs; they are timed ABBA on
  the local box, the full suite runs once, and each timing difference cites its SASS / host-text cause.
- Steps 2–6 change no existing program: none builds a token `Phi`, the widened I4′ accepts only graphs refused before,
  and P1 / P2 apply only to acting sites and gated checkpoints, which do not exist today. `gpu_changed.sh` must report
  zero changed programs (null by construction); the full suite runs once as the safety net.
- New programs: every `@mapal_print*` / `@mapal_time_ms` / `@mapal_read` call of an arm is dominated by its branch
  block; no task function contains acting-site work; no copy or allocation for an arm-only operand outside its branch
  — checked on the `.ll`, PTX and the `path_plan` dump.

## Consequences

- Plain guards and loop guards share one meaning; the two snippets work as written.
- Bugs that predate this work are fixed: the nested re-close cascade, rewrites moving a loop body's gated arm work
  out of its arm (`LiftLoops`, CSE), and (step 3) a printing loop in a value-guard arm running when not taken (an error
  until slice 2). Dead arm work running unconditionally is not (G3, D7: closed by the arm stamp, step 2b).
- Ownership gets more code: a fixpoint of closure, seeding, the nested-blind re-close of G1's limit. The
  postcondition, the generated programs and the interpreter-vs-compiled differential guard it.
- In slice 1 an acting arm's bulk work is sequential host code; slice 2's pinned dispatch is the generic fix.
- Cost (estimate): `mapal-ir` ~450 lines (forks and containment ×2 twins, ownership, flags, `path_plan`),
  `mapal-lower` ~250, `mapal-syntax` ~120, check / LSP ~30, backends ~40, tests ~650. New modules
  (`algo/guard_own.rs`, `builder/token_forks.rs`, `validate/token_forks.rs`, `emit/effect_guards.rs`) keep every file
  under 1,000 lines (`paths.rs` is at 759).

## Alternatives rejected

- **A token `Phi` beside a value `Phi`**: shared arm work belongs to neither site and runs speculatively.
- **A new region morphism** (`Cond { then, else }`): every fact would learn a new kind; the gated `Phi` already
  realizes §4.6.
- **Keeping `guard_structure` unchanged** (two of the three panel designs): holes 1–2 make effects leak out of arms.
- **Classifying an acting arm by a syntax scan**: the scan misses loops (hole 3); the token snapshot cannot.
- **Validate reading `guard_structure` for I4′**: couples the independent check to the facts it checks, and seal runs
  it before loops are validated.
- **An `if` / `when` keyword**: the guard arrow already says it (the user's rule: no keyword existing forms express).
- **The brace-less one-liner `s -3-> "three" -> println;`**: it would turn the unformatted `s -3-> x` from arithmetic
  into a guard and widen the lexer gate to every operand; the block keeps the gate to `{`.
- **Escaping arm bindings** (`seq`-style): a name bound in an arm has no value on the path that did not run.
- **Executing a decided constant guard at compile time in slice 1**: correct without it; ConstFold's token refusal is
  lifted in slice 2 with the I4′ argument (D8).

## What would falsify it

A program where the interpreter and compiled code disagree on the order of events, or where an untaken arm's effect,
trap or divergence is observable, after G1–G4 — then ownership is still not the arm's, and the missing case becomes a
fact (or Q2's anchoring option). A suite program that slows down beyond null under step 1 with no SASS explanation
other than "work moved into a branch" — then gated bulk dispatch (slice 2) moves ahead of the rest.

## Spec impact

`docs/syntax.md` (D10); `docs/spec/category-ir.md` §4.6 (realized: the token fork is `split`, the gated join the
copair); `docs/spec/mapal-as-implemented.md` §2.4 (the L1404 sentence) and its §3.2 guard row; `components/lower/DESIGN.md`
L-code catalogue (L1404 narrowed, L1409 new text, L1410–L1414); `components/syntax/DESIGN.md` §5 (the second gate);
ADR-0013 (the superseded clause, pointer here); ADR-0010 (amendment pointer and the named wart); ADR-0045 D8
(refinement pointer); HANDOFF §4.1 "Phi lowering: pure branches only"; CLAUDE.md facts rows for `guard_plan` (`effects`,
`enclosed`, G1–G4) and `path_plan` (P1, P2). patched? `docs/syntax.md` yes (steps 4–6), `components/lower/DESIGN.md`
L-codes yes (step 3; L1411 / L1412 / P0016 rows are reconcile rows); the rest are the user's to patch.

## The user's answers (2026-12-02)

- **Q1 (a)**: missing cases in a statement guard are allowed; the one-line guard is the block's one-arm case; a guard
  in value position still needs every case (L1401).
- **Q2 (a)** (superseded 2026-12-04, below): an unused line in an arm that reads nothing the arm computes is L1414
  when it can trap (integer `/` `%`, indexing, update, a call); total ones are dropped as dead code.
- **Q3 (b)**: chained one-line arrows on one scrutinee form one statement guard, in slice 1 (not the draft's
  recommendation).
- **Q4**: not asked; the draft's recommendation (slice 2 next) stands until the user says otherwise.

## The user's rule on guard arms (2026-12-04, binding)

In the user's words: "everything after guard is a flow to executed on match — so `-true-> 1 -> y;` if passes will
execute `1 -> y;` meaning y = 1. If guarded by arm, y is only in the scope it is declared, to use outside, will need to
be declared in a prior scope. For reachability analysis, a scope that is guarded can either use values from other
scopes, any value created inside a guarded scope can be used ONLY within it, otherwise we won't be able to prove
reachability in the compiler in a faithful manner."

So arm membership is **lexical**: every statement written in an arm is that arm's flow and runs only on match; it may
read values from enclosing scopes; nothing it creates is visible outside the arm (to use a value outside, declare it
in a prior scope, e.g. a `mut`, and assign it in the arm). Confirmed the same day ("1, stamp now and L1414 becomes a
warning"): G3 is closed by D7 option (b)'s stamp — the lowering records each operation's arm from the scope and every
rewrite preserves it — so an unused line in an arm, trap-capable or not, runs only when its arm runs; **Q2 is
superseded**: L1414 is a warning (an unused value in an arm), the line runs on match like any other arm line.

- **G5 (2026-12-04)**: work written before a guard runs where written (the lexical reading); the compiler may still move
  or skip work that cannot trap and has no effect.
- **Loop leaving arms (2026-12-04)**: the documented exception stays: the leaving arm's last binding names the loop's
  result and is seen after the loop; every other binding made in an arm stays inside it.
- **L1414 (2026-12-04)**: a warning, not an error (supersedes Q2).

## History

Step narratives, review ledgers and the passages this record superseded: [ADR-0053-history.md](ADR-0053-history.md).
