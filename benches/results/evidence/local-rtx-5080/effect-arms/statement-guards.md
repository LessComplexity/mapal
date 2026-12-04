# Evidence pass: statement guards (ADR-0053 step 3)

Local RTX 5080 (sm_120), 2026-12-04. Arms: `step3` = this tree (`target/release/examples/emit`, built after the
last source edit, copied to `.claude/sprints/open-work/effect-arms/step3/emit`); `r3` = the emitter of step 2b's
second review (`.claude/sprints/open-work/effect-arms/stamp-r3/emit`, the state this step started from). Raw output
stays under `.claude/raw-evidence/local-rtx-5080/effect-arms/step3/` (not archived: `archive_raw.sh` is the user's
call).

## 1. Intent (stated before measuring)

| change | fact | what the emitted code must show |
| --- | --- | --- |
| the lowering lowers each guard arm from the token before the guard and joins acting arms by a right-folded token `Phi`; a guard no arm of which acts lowers as before | lowered graph | nothing for any program that lowered before: none has an acting arm (they were L1404) |
| `ChainCtx::HeadlessStmt` (a statement guard's arm tail, a `seq`'s statements and unused tail); a headed loop-exit chain passes `HeadlessSeed` | lowered graph | nothing: a pure guard lowers to the same value `Phi` in either context, and a headed chain ignores its seed |
| L1404 narrowed, L1410, L1413, L1401 only where the value flows on, L1405 through loops | diagnostics | no text; a committed program that lowered keeps lowering (a `-> ret` in a loop in an arm was already refused, T0101) |
| `token_arms`: a loop the token walk's cone enters joins the arm whole | `token_arms` → `topo_order`, `guard_structure`, `loop_plan` | nothing where no function has a token `Phi` (every committed program) |
| LLVM: a gated `Phi` whose target lowers to no type stores nothing | emitter | nothing where no `Phi` carries the token |

Data movement: none for every committed program. A program with a statement guard: each arm's prints, clock reads
and reads in that arm's branch block of the host, none in a launch task; no new copy or allocation (no device site in
any probe).

## 2. What moved

| set | arms | result |
| --- | --- | --- |
| suite (35 programs) + 2 cells × 5 faces, rtx-5080 host and device text | `step3` vs `r3` (`gpu_changed.sh … --base-emit …/stamp-r3/emit`) | same=45: "no suite program or cell differs on the two arms: nothing to time" |
| 327 timed programs, x86-64-v3 and rtx-5080 | `step3` vs `r3` | 654/654 byte-identical |
| 154 other committed programs, both targets | `step3` vs `r3` | 308/308 byte-identical; `examples/vector.mapal` errors on both arms (as before) |

Nothing to time: every suite and committed program is null by construction.

Realized on the new programs (`ll/`, the 29 probes on x86-64-v3 and rtx-5080, 58 modules): 94 launch-task
functions, none holding a print or a `read`; snippet 1's `mapal_main` branches once (`br i1 %t0, label %bb1, label
%bb2`) with one `@mapal_print_i32` in each block; `clock_untaken`'s arm reads the clock inside its branch block
(`bb10`), the top-level `() -> time` stays the clock task it was.

## 3. Compile time

`emit --rewrite --target=x86-64-v3`, CPUs 8–15, interleaved `r3 step3 step3 r3`, 8 runs each
(`compile_time.txt`): `llama` 14.00 s (13.84–14.73) vs 13.79 s (13.60–14.12); the 400-guard probe 7.82 s
(7.51–8.07) vs 7.92 s (7.61–7.98). Ranges overlap; no function of either has a token `Phi`, so the new fact code does
not run.

## 4. Correctness evidence

- The ADR's test list as probes (`testgen::effect_probes`, 29): order (`a b c e` / `a d e`), an effectful call in the
  scrutinee, a callee and `seq` in an arm, three deep in every combination, a five-case value match, string matches,
  missing cases and a `-_->` standing for a pole, partiality both sides (an untaken division, `read`, divergence,
  effectful call and clock read do nothing; taken, the arm's earlier prints, then the trap / exit 103 / divergence),
  `bounds_proof` under the condition, guards before a routing guard, in a jump arm, in an exit arm, a printing loop in
  an arm, a statement guard ending a unit function, in a block run once, in labeled nested loops, in a `seq` stage, a
  discarded tail. In process on the raw, rewritten and statically folded graphs (the interpreter's end; its output
  where it ends normally); compiled at `-O0` / `-O2` on all three, output byte for byte including what is printed
  before a trap; and through the CLI (`--interp`, `run`, `--no-rewrite`, `--static=off`, `--target=rtx-5080`): 141
  runs, no mismatch (`cli_probes.log`).
- Generated statement guards (`testgen::effect_arms`): 10,000 programs (release) and 3,000 (debug, every
  postcondition on) against the model on the three graphs; 300 compiled at `-O0` / `-O2` on the three graphs. Of
  3,000: 710 trap, 857 spare an untaken arm that would trap, 2,707 write a missing case, 2,441 integer and 1,840
  string matches, 1,240 nest three deep, 2,370 hold loops in arms, 1,801 guards before a routing guard, 1,538 in
  jump arms, 2,233 effectful calls in arms, 1,083 a later loop reading a printing loop's result.
- The fact bug the generator found (ADR-0053 "Step 3 as landed"): before the `token_arms` loop rule, program 650 of
  3,000 exhausted memory in `guard_structure`, its reductions panicked the interpreter ("route object built before
  read") and the rewrite's replay ("feeder … is not mapped"). With the rule off, the probes `loop_cone` /
  `loop_cone_nested`, the fact test and the generated property at its default 192 programs fail
  (`switchoff-loopcone.log` in the scratch directory).
- Found, pre-existing, not changed: pure trap-capable work written after a printing loop runs before the loop
  (`topo_order`'s deferred `LoopEnter`), so the program traps before the loop prints — oracle order and compiled
  alike, base too (`tvo4`, no guard). The compiled check of a trapping generated program is a prefix of the model's
  output.
- Unchanged elsewhere: core release and debug (`mapal-ir`, `mapal-interp`, `mapal-lower`, `mapal-rewrite`,
  `mapal-check`) 970/970; backends and front end, quick profile, GPU visible, 1,329/1,329 (137 slow skipped); the
  earlier steps' generated properties at 3,000 (`token_phi`, `guard_own`: the same counts as before); the step-1 and
  step-2b reviewers' CLI generators, `gen2` 300/300 and `gen3` 400/400.
- Not run: the full GPU suite (no text moved, `mapal-rt` untouched), the 137 slow tests (end-of-sprint workspace run).

## 5. Review round (2026-12-04)

Arms: `step3r` = this tree after the review fixes (`.claude/sprints/open-work/effect-arms/step3r/emit`); `step3` =
the emitter above. Raw output: `.claude/raw-evidence/local-rtx-5080/effect-arms/step3r/`.

Intent (before measuring):

| change | fact | what the emitted code must show |
| --- | --- | --- |
| the Phi-arm scan reads a block run once in an arm as the arm's steps and knows the names the arm declares | diagnostics (L1408, L1405, L1404's span) | nothing: every committed program that lowered keeps lowering (one that assigned an enclosing `mut` in such a block would have leaked, and none does — they all lower the same) |
| each guard arm lowers from a snapshot of the scope before the guard, restored after; names a loop in some arm carried are poisoned after the guard | scope only | nothing: no committed program's arm rebinds an enclosing name (L1408) and a sibling arm reading a name another arm's loop carried was L1107 |
| `defer_exit_arm` defers a bare-value exit terminal ending in a headed guard, lowered as a statement guard after the loop | lowered graph | nothing where no loop's exit arm ends in a guard (every committed program); in such a program, the guard's arms after the loop, each in its own branch block |
| a bare-value exit's chain lowers as a statement (`HeadlessStmt`: nothing reads it) | lowered graph | nothing: a pure guard ending it lowers to the same value `Phi`; one that acts was refused before and is refused now (with the exit-arm text) |
| L1413 and L1408 messages | diagnostics | no text |

What moved: nothing. Suite (35 programs + 2 cells × 5 faces): same=45, "nothing to time" (`changed.log`); 327 timed
programs 654/654 and 154 other programs 308/308 byte-identical on x86-64-v3 and rtx-5080 (`emit-moves.*.tsv`;
`examples/vector.mapal` errors on both arms). Null by construction; nothing timed.

Realized on the new probes (`ll/`, 7 probes × 2 targets): 8 launch-task functions, none holding a print, read or
clock read. `exit_arm_statement_guard_partial`'s `fn0`: the loop (`bb4`–`bb6`), then one branch after it (`bb7`):
`"zero"`'s print in one block; the division's zero check, `@mapal_trap`, the `sdiv` and its print only in the other.

Compile time (`compile_time.txt`, final emitter, interleaved `step3 step3r step3r step3`, 8 runs each): `llama`
14.19 s (13.55–14.38) vs 14.01 s (13.65–15.15); the 400-guard probe 7.96 s (7.72–8.17) vs 7.83 s (7.61–8.01).
Ranges overlap (an earlier run on the emitter before the last edit: 13.89 vs 13.92 s, 7.74 vs 7.81 s); a scope
snapshot per guard arm is the only new per-guard work.

Correctness:

- The reviewer's probes (`review_probes.log`, 77 programs × 5 CLI modes): the blocker's b11, b12, b14, b16, b21, b22,
  b23, b25 are L1408; b15, b17 print `3 0`; c05 prints `3 2 1 zero`. 10 still differ from the reviewer's header,
  each explained: b05, b06, b19, c03 read after the guard a name a loop in an arm carried (L1107, as with no guard);
  b13 assigns in a run-once block of the taken arm (L1408 until slice 2); d08 is L1504 (a nested loop in a token
  loop, pre-existing); f02's header omits the `.` prints (the output is right); g01, g02 are the open
  trap-vs-effect order; h03 the open typing of discarded tails.
- Probes in process and compiled: the 29 + 7 (`effect_probes::scopes`) on the raw, rewritten and statically folded
  graphs; through the CLI 176 runs, no mismatch (`cli_probes.log`).
- Generated: 3,000 statement-guard programs (release and debug) against the model, of which 574 refused with L1408
  as the model says, 1,679 with blocks run once in arms, 542 reading `m` in an arm while a sibling arm's loop carries
  it, 1,234 carrying `m` in an arm's loop, 841 rebinding a block's own `m` in an arm, 888 with a loop exit arm
  ending in a statement guard; 300 compiled at `-O0` / `-O2`. A first version drew the exit arm's guard at its
  loop's depth (one nesting level more than any earlier shape), and the debug build's test thread overflowed its
  stack; the guard now nests one level down, as the loop's body does, and 3,000 programs pass in debug.
- Switch-offs (each rule off, then restored; `mut/` in the scratch directory): the run-once scan (rejection test and
  generated property fail), own names (rejection test, probes, property), the per-arm restore (rejection test,
  probes, property), the poison after the guard (rejection test), the exit-arm deferral (rejection test, probes,
  property).
- Final tree: core release and debug (`mapal-ir`, `mapal-interp`, `mapal-lower`, `mapal-rewrite`, `mapal-check`)
  976/976 each; backends and front end, quick profile (a debug build), GPU visible, 1,336/1,336 (137 slow skipped);
  the earlier steps' generated properties at 3,000 (`token_phi`, `guard_own`: the same counts as before); the
  step-1 and step-2b reviewers' CLI generators, `gen2` 300/300 and `gen3` 400/400.
