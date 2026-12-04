# Clock order: inlined work stays inside its clock bracket

## Why

The path-dag review (`benches/results/evidence/local-rtx-5080/path-dag/review.tsv`, row "pre-existing, NOT fixed: an
inlined callee") found that in `t0; (a, r) -> square -> c; t1`, with `a` made before `t0`, the inlined `square` map runs
before `t0` (`t1 - t0` = 0.0006 ms) in `topo_order`, and so in every walk (the sequential emitter, the interpreter,
`path_plan`, `clock_epoch`). `fence_clocks` keys each morphism on its own source position; an inlined copy keeps the
callee body's positions (above `main`), so the copy counts as written before every clock of `main`. The mirror case
(a helper written below `main`, called before `t0`) is pushed after `t1`, its consumers with it.

## What changes

- **mapal-ir: an inlined copy's call sites** (`CategoryIr::inlined_at`, `CategoryIr::text_pos`): every morphism an
  inlining copies carries the call sites it was copied through, outermost first; its text position is that chain
  followed by its own `loc.start`, compared lexicographically — where the program's text runs it. The builder stamps
  it (`FnBuilder::enter_call` / `copying` / `inline_scope`); the replayer carries it through every rewrite round and
  composes it at each inlined call (nested calls too); the precision store's in-place edits copy it.
- **`fence_clocks` keys on `text_pos`** (the existing `clock-fence` machinery, no parallel mechanism): the cuts and
  each morphism's own segment compare text positions, so an inlined callee's work sits in the bracket of its call
  site, and a clock read inside an inlined callee cuts at its place in the callee. `path_plan`'s host-spine clock
  wait compares the same positions. A function without inlined copies keeps its order byte for byte.
- **Property test over generated programs**: inlined calls (nested, helpers written above and below `main`, clock
  reads inside helpers) between clock reads; every walk (`topo_order`, `clock_epoch`, `path_plan`) keeps each call's
  work inside its bracket, on the lowered, rewritten and statically folded arms; values equal the interpreter's.

- **Review round: every walk, not only `topo_order`'s keys.** The independent review found work still leaving its
  bracket, each case pre-existing:
  - *A clock read inside a loop* was no cut at all: Kahn released it with its token at the trip's start, so
    `examples/llama.mapal`'s decode loop read `now` before the trip's `forward` (every printed time the previous
    token's). `fence_clocks` now also cuts each trip (`fence_trips`): the loop's work written before the read runs
    before it, the work after it after; and work the loop does not read, written after its first read (after the
    loop), runs after the loop instead of before its enter (the deferral rule).
  - *CSE across a read*: two inlined copies of one helper on the same arguments (a warm-up, then the timed call) share
    one body and were one value — the timed bracket measured nothing. CSE keys a value and a pack by its clock epoch
    under the rung (`analyze_cse_fenced`, `RewriteOpts::clock_fence`); views still merge across (one view, one device
    copy). The pack too: kept from an earlier bracket, it became a later guard arm's only earlier member and the
    arm's task straddled the read.
  - *GPU launch groups*: a `flow` unit launches at its first member, an epilogue chain at its site, a linear site
    table at its latest term, a `horizontal` group and a `calls` chain at their last member — none read the clock.
    Under the rung, a launch takes members of one clock epoch only (`FnEmit::one_epoch`), and a clock read or a loop
    reading it closes a sequence's group, chain and the zero hoist (`FnEmit::reads_clock`). The OFF arm
    (`--gpu-off=clock-fence`) is all of these across a read.
  - *Tests*: the generator adds a helper called again on the same arguments (a warm-up before the first read, a repeat
    in a later bracket), calls in guard arms, effectful loops reading the clock between two helper chains (the read
    on the host spine: its checkpoint waits for every task written before it and none written after), clock reads in
    outer helpers, and a tile-site helper form (epilogue chains); a backend property test emits the same programs for
    the rtx-5080 (every capable site on the device, shipped and forced `horizontal` / `calls`) and checks every
    launch's kernel computes only tags its bracket holds.

- **Review round 2 (ordering): the parallel walk.** Two findings, both real; the first is fixed here, the second
  is handed to effectful-guard-arms step 1:
  - *Work after a loop that reads the clock, in the parallel walk.* `fence_trips` placed it after the loop only in
    `topo_order`; in `path_plan` it was a task dispatched at launch with no ordering after the loop's reads (the reads
    are on the host spine, not tasks), so it ran during the first trips, and — placed inside the loop's run, ahead of
    the trip's post-read work — a print checkpoint inside the loop (hoisted to the loop's entry) waited for it: timed in
    trip 1's bracket instead of its own. Now `fence_trips` puts it past every member of the loop, and `path_plan`
    gives a task whose first member is past such a loop's `LoopEnter`, and whose dependencies do not already pass it,
    a dependency on the host spine: `Task::release`, the loop's `LoopEnter`. The parallel driver registers it held and
    the host releases it right after the loop (runtime `mapal_par_hold` / `mapal_par_release`, declared only when
    emitted; `--gpu-off=clock-fence` emits none — the measurement arm). `path_dag` cuts a scalar component across such
    a loop as across a clock task (else the loop's entry waited for a component that waits for a held task: the host
    waiting for itself). A gated loop is no such fence (its release would come only when its arm is taken; no such
    loop lowers today). A task is held only to a fence before the host first waits for it or for a task waiting for
    it (`reach`: a checkpoint's wait — one in a loop at the loop's entry, a gated arm's host read at its `Phi` — or a
    pinned run, in the plan without holds); a hold to a later one would make the host wait for itself (the
    interrupted round-3 binary hung on such a program). Review round 6: a gated arm's work is keyed where every walk
    runs it, at the outermost gated `Phi` that fires it (`PathPlan::fired_at`) — its trap sites (no checkpoint before
    the `Phi` waits for it), the traps its task records and no watermark inside the arm, its clock edges and stage
    cuts in `path_dag` (a `Pair` writing a literal does no work: no clock orders it), a pinned arm's run
    (`PathPlan::run_at`) — so an arm holding work written before the loop and reading work written after it no
    longer keeps that work from being held (it ran during the loop or the call), and its trap comes after the
    loop's lines, as in the oracle's walk. The committed timed programs hold no task.
  - *A guard arm pulling earlier work into its bracket* (open). A value written before a clock read and read only by
    one gated arm after it is that arm's exclusive work, fired at the `Phi` after the read in every walk (and, in
    `path_plan`, in the arm's task, keyed at the `Phi`: after the read). Guard ownership is being rewritten by
    effectful-guard-arms step 1, which takes this over; the failing tests are `#[ignore]`d there
    (`work_written_before_a_read_runs_there_unless_it_can_trap`,
    `generated_pre_read_work_of_a_guard_arm_stays_before_the_read`; the generator draws the shape only through
    `clock_calls_strategy_with(true)`).
  - *Tests*: the generator adds pure loops after effectful ones (and, opt-in, the pre-read guard shape); the property
    test checks that a task after a host read cannot start before it (held, or behind a pinned run past it), that no
    checkpoint inside a loop waits for work written after the loop's first read, and that no checkpoint or pinned run
    waits for a task the host releases or runs later (no self-wait). Deterministic cases: the loop's post-loop call, a
    scalar across a clock loop, a hold that would make the host wait for itself. Runtime:
    `held_task_starts_only_once_released`. Backend:
    `work_after_a_clock_loop_is_released_after_it` (native host text: each held task registered held before the launch
    and released once, after the loop's clock read; the OFF arm holds none; and over 96 generated programs).

- **Review round 3: calls and packs.** Three findings, all fixed here:
  - *A helper that reads the clock, kept as a call.* A helper holding a loop is never inlined; when it reads the
    clock, the work written after its call ran during it in the parallel walk (the reads are inside the call, which
    is no `TimeMs` and no loop of the caller). A per-function fact, `CategoryIr::fn_reads_clock` (its own `TimeMs`
    or a call of a function that reads it), gives `CategoryIr::reads_clock(m)`: a `TimeMs` or such a call. Every
    walk reads it — `topo_order` cuts at the call, `clock_epoch` counts it (map fusion, CSE, the GPU launch groups),
    `path_plan` makes a host call that reads the clock a fence like a host loop that does (`Task::release` at the
    call, released right after it; its checkpoint waits for the tasks written before it, as a clock read's does), and
    the backend's step rule (`FnEmit::reads_clock`) stops a `horizontal` group, a `calls` chain and the zero hoist
    at it.
  - *A packed site's pack.* The backend's pack task registered on the writers of the bytes it reads only (cpu-track
    `pack-deps`), so the pack of a matrix product written after `t0` ran before `t0`, and the pack of one written
    after a clock loop ran during it (183 packs in 85 committed timed programs). The pack is its site's work: it now
    waits for the clock tasks its site waits for and is held to the site's `Task::fence` (the last host loop or call
    reading the clock that the site's work is written past, whether the site is held, pinned or behind a held task);
    a pinned site's run waits for its pack too (the runtime requires a pinned task's dependencies done; its wait list
    did not name the pack).
  - *The native check's draws* ignored `MAPAL_CLOCK_SEED`; it now draws like the GPU check.
  - *Tests*: the generator adds a helper holding a loop that reads the clock (kept as a call) and a matrix-product
    form (a packed site); the property test counts a clock-reading call as a read on every arm and checks that the
    work after it starts after the host ran it; the native check verifies each pack's clock dependencies and holds.

## Not changed

Kahn's tie-break keeps object source positions (untimed functions keep their order). Loop-invariant work written
inside a loop still runs once before it (it is not per-trip work). A clock read in a guard arm is not generated
(effectful arms are not in the language yet). Work written before a read that only a later gated arm reads stays
with its arm, timed in the arm's bracket (open, above). Two pre-existing issues the new tests met
are out of this change: a pure loop seeded from an effectful loop's exit does not lower (`L1901 TokenNotEscaping`), and
in the uninlined (raw) form a pinned call's task runs at its first member, before a pinned task it depends on.
