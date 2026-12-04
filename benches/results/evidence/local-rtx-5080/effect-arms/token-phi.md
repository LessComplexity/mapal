# Evidence pass: the IR admits a token `Phi` (ADR-0053 step 2)

Local RTX 5080 (sm_120), 2026-12-04. Arms: `on` = this tree (`target/release/examples/emit` 05:36:49, built after
the last source edit of the emitter's crates); `step1` = the step-1 final emitter (`target/release/examples/emit`
04:53:19, copied unchanged to `target/base-emit/step1-final/emit` before any step-2 edit; no source was newer than
it). Raw output stays under `.claude/raw-evidence/local-rtx-5080/effect-arms/step2/` (not archived: `archive_raw.sh`
is the user's call).

## 1. Intent (stated before measuring)

| change | fact | what the emitted code must show |
| --- | --- | --- |
| I1: `FnBuilder::phi` and `edge_type_ok` admit a token-bearing `T` | builder, `validate` | nothing: no lowering builds a token `Phi` before step 3 |
| I4′ replaces I4's loop-fork exception (seal `builder/token_forks.rs`, validate `validate/token_forks.rs`); I3 `EffectEscapesArm`; I1 `TokenPhiNotJoin` | seal, `validate` | nothing: every graph sealed before seals now (the widened rule accepts only graphs refused before) |
| G2: a token `Phi`'s arms seeded with their token walks | `guard_structure` | nothing: the seeding runs only for a token-bearing `Phi` |
| `GuardArm::effects`, `gated()` reads it | `guard_plan` | nothing: no arm of a value `Phi` threads the token |
| P1: an acting site's work on the host spine; the host-spine half of `path_plan` moved to `algo/path_spine.rs` | `path_plan` | nothing: no acting site exists; the move is code motion (same fixpoint, same order) |
| P2: a gated checkpoint's trap wait at its `run_pos` | `path_plan` checkpoints | nothing: no gated checkpoint exists (no arm prints, reads the clock or a file, or calls an effectful function) |
| interpreter: an acting site is never speculated | oracle | nothing (no acting site) |

Data movement: none. No host↔device copy, allocation or launch changes for any program: none builds a token `Phi`.

## 2. What moved

| set | arms | result |
| --- | --- | --- |
| suite (`benches/local/suite.txt`, 35 programs) + 2 cells × 5 faces, rtx-5080 host and device text | `on` vs `step1` (`gpu_changed.sh … --base-emit target/base-emit/step1-final/emit`) | same=45, differs=0: "no suite program or cell differs on the two arms: nothing to time" |
| 327 timed programs, x86-64-v3 and rtx-5080 | `on` vs `step1` | 654/654 byte-identical |
| 155 other committed programs, both targets | `on` vs `step1` | 308/308 byte-identical; `examples/vector.mapal` errors on both arms (as at step 1) |

Every program's text is equal on both arms: the same host object and PTX, null by construction; nothing is timed.
The full suite was not re-run (the step's GPU budget: timing only where text moves; `mapal-rt` is untouched).

## 3. Compile time (`emit --rewrite --target=x86-64-v3`, CPUs 8–15, interleaved `step1 on on step1`)

| program | step1 (s, median of n) | on (s, median of n) |
| --- | --- | --- |
| `examples/llama.mapal` | 14.49 (6: 14.07–14.87) | 14.11 (6: 13.93–14.60) |
| `many_400.mapal` (400 chained guards, review probe) | 7.68 (4: 7.50–7.83) | 7.62 (4: 7.52–7.73) |

The seal-time I4′ pass (a Kahn order over token objects; forks resolved once each) and the moved `path_plan`
code do not show above the run-to-run spread.

## 4. Tests (correctness)

| run | result |
| --- | --- |
| core crates, release (`mapal-ir`, `mapal-interp`, `mapal-lower`, `mapal-rewrite`), final tree | 880/880 (3 skipped) |
| core crates, debug — every debug postcondition on, the step-2 token check included (`mapal-ir`, `mapal-interp`, `mapal-rewrite`) | 587/587 |
| `mapal-rewrite/tests/token_phi.rs`, 3000 generated programs, release | pass: 32161 token sites; 5055 runs `Done` with the model's exact text, 948 trapped, 1459 failed reads (model and oracle agree on the run stopping); 3083 runs skip an arm that would have trapped or failed its read; programs with nested acting guards 2502, guards in loop bodies 1784, loops in arms 1985, missing cases 2350, value matches 2071, calls in arms 2068, clocks in arms 2476, reads in arms 1716. Raw, each rewrite pass alone, the full rewrite |
| `mapal-ir/tests/token_phi.rs` (FnBuilder shapes), `builder/tests/token_phis.rs` (corrupted-graph twins) | pass |

Switch-off checks (each rule disabled in turn; `token_phi` tests of `mapal-ir` and `mapal-rewrite`, 128 generated
programs, debug):

| switched off | failing tests |
| --- | --- |
| G2 seeding | 6 (dead clock yield, nested seeds, G5 seed, P1 ×2, generated) |
| P1 `host_site` | 3 (P1 ×2, generated) |
| P2 (`checkpoint_wait` at the topo position) | 1 (`a_gated_print_waits_for_traps_before_its_phi`) |
| `effects` in `gated()` | 13 |
| re-close's seed pin | 2 (nested seeds, generated) |
| G5's seed keep | 5 |

Two pins first written twice (a hoist check behind re-close's, a G5 leave filter behind its keep) passed every test
when switched off alone: they were redundant and are gone.

Found by the generator, pre-existing (no guard involved), open: which of a pure trap and an effect comes first follows
`topo_order`'s placement, not the source order — `Inline` keeps the callee's source positions on copied work (pinned:
`inline_moves_a_trap_before_an_inlined_read`, raw `ReadFailed`, inlined `Trapped`), and a `LoopEnter` is deferred
until nothing else is ready. The property compares stopped runs as one class (140 run–arm pairs over the 3000
programs swap a trap and a failed read); `Done` runs compare exactly.

## 5. Final tree

| check | result |
| --- | --- |
| backends and front end, profile `quick`, GPU visible (`mapal-backend-llvm`, `-cuda`, `-verilog`, `mapal-cli`, `mapal-lower`, `mapal-place`, `mapal-lsp`, `mapal-check`, `mapal-syntax`) | 1309/1309 (137 slow tests left to the profile `full`) |
| `mapal-ir` in debug after the last edit (a type alias in the test DSL) | 308/308 |
| `rustfmt --check` on every touched Rust file; `clippy` on `mapal-ir`, `mapal-interp`, `mapal-rewrite` (tests) | no finding in a touched file (the `math/tests.rs` `FRAC_PI_4` error and the other warnings predate the step) |
| `scripts/slow_tests.py --check` | ok (131); the generated property runs 160 programs by default (11 s at 256 in debug; `MAPAL_EFFECT_CASES` for more) |

## 6. Review round (2026-12-04)

Arms: `on` = this tree (`target/release/examples/emit` 06:55, built after the last edit of every non-test source);
`step1` = `target/base-emit/step1-final/emit`, as above. Raw output: `.claude/raw-evidence/local-rtx-5080/effect-arms/step2r/`.

### Intent (stated before measuring)

| change | fact | what the emitted code must show |
| --- | --- | --- |
| `token_arms` (stored, graph-local: each token `Phi`'s arm seeds and their outside inputs); `guard_structure` reads it | `token_arms`, `guard_structure` | nothing: no program has a token `Phi` |
| a token `Phi`'s triple waits for its arms' inputs in `topo_order` (Kahn and the clock fences) | `topo_order` | nothing: the gate exists only for a token `Phi` |
| I3: a cone reading a value after the meet is `EffectEscapesArm` (seal and `validate` twins) | seal, `validate` | nothing: lowering builds no token `Phi` |
| a pure guard among an arm's seeds is `enclosed` | `guard_plan` | nothing: no seeds exist without a token `Phi` |
| P2: `fired_at` / `run_pos` cover owned loops' members | `path_plan` | nothing for the suite: a gated pure arm's owned loop is the only existing shape it touches, and its trap positions move only where a member precedes its `Phi` |
| a deferred `LoopEnter` is released once its loop's inputs are complete (the queue's head wherever that holds) | `topo_order` | nothing for a program whose order already met it — every program that runs correctly today, except a gated loop entered before an input |

### What moved

| set | arms | result |
| --- | --- | --- |
| suite + 2 cells × 5 faces, rtx-5080 | `on` vs `step1` (`gpu_changed.sh … --base-emit target/base-emit/step1-final/emit`) | same=45, differs=0: nothing to time |
| 327 timed programs, x86-64-v3 and rtx-5080 | `on` vs `step1` | 654/654 byte-identical |
| 155 other committed programs, both targets | `on` vs `step1` | 308/308 byte-identical; `examples/vector.mapal` errors on both arms |

Null by construction; nothing timed. Data movement: none changes.

### Tests

| run | result |
| --- | --- |
| core crates, release (`mapal-ir`, `mapal-interp`, `mapal-lower`, `mapal-rewrite`) | 895/895 (3 skipped) |
| backends and front end, profile `quick`, GPU visible (as in §5) | 1309/1309 (137 slow left to `full`) |
| `token_phi` property, 3000 programs, release (with `guard_own`, 192) | pass: 31795 token sites; 528011 gated-checkpoint P2 checks; 5145 runs `Done` with the model's text, 1067 trapped, 1274 failed reads; 2730 sparing a failing untaken arm; sums in 2380 programs, trapping sums in 260, dead lines mixing an arm's clock with a sum in 1534; 214 stopped runs swap a trap and a failed read (the pre-existing order, §4) |

The property now also checks P2 (every token-operation checkpoint in a gated site's work waits for every task with a
trap site before the outermost gated `Phi`) and that gated work reads from outside only what `topo_order` places
before that `Phi`. Its generator draws pure counted sums chained from the previous one (a `LoopEnter` waiting for
another loop), trapping ones outside arms (printed where written: work only one arm reads is that arm's), guards and
values reading the sum, and a clock's milliseconds feeding a dead guard over the sum. It found two defects the review
did not: a dead guard on an arm's clock in a loop body (now `enclosed`) and a loop entered before a loop whose result
it reads (no guard needed; now ordered after its inputs).

Switch-off checks on the final tree (each rule disabled in turn; the `token_phi` tests of `mapal-ir` and
`mapal-rewrite`, 160 generated programs, debug):

| switched off | failing tests |
| --- | --- |
| a token `Phi` follows its arms' inputs | 3 (`a_token_phi_follows_its_arms_inputs`, probes p3 and p4b) |
| a deferred loop enters after its inputs | 2 (`a_loop_is_entered_after_the_loops_it_reads`, the guard-free probe) |
| `enclosed` for a guard among an arm's seeds | 3 (the IR test, the loop-body probe, the generated property) |
| seal's I3 after-meet half | 2 (the builder shapes, the corrupted-graph twin) |
| `validate`'s I3 after-meet half | 1 (the corrupted-graph twin) |
| P2 over owned loops (`fired_at` from own lists only) | 3 (the IR test, probe p5, the generated property's P2 check) |

`guard_plan`'s new debug check (gated work reads from outside only what is placed before its outermost `Phi`) is a
check: off, nothing fails; with the input gate off it fails the IR test above. The reviewer's probe crate on the
final tree (`step2r/probes-after.log`): p1, p1b, p2 refused at seal; p2c, p3, p4a, p4b run raw and rewritten with no
late read; p5's print waits for the trapping loop's task (threshold 46).

Compile time (`emit <file> - --rewrite --target=x86-64-v3`, CPUs 8–15, interleaved `step1 on on step1`, 6 runs each):
`llama` 14.45 s (14.06–15.06) vs step 1's 14.34 s (14.25–14.68); the 400-guard probe 7.66 s (7.26–7.86) vs 7.70 s
(7.41–7.91). The rebuilt release emitter is byte-identical to the measured one.

Debug core (`mapal-ir`, `mapal-interp`, `mapal-rewrite`, every debug postcondition on): 602/602. `rustfmt --check` on
every touched Rust file; `clippy -p mapal-ir -p mapal-rewrite --tests`: no finding in a touched file;
`scripts/slow_tests.py --check`: ok (131). Largest touched file: `algo/loops.rs`, 892 lines (`algo/topo_gates.rs`
holds the two ordering gates, 82).

## 7. Review round 2 (2026-12-04)

Arms: `on` = this tree (`.claude/sprints/open-work/effect-arms/round2r/emit`, built after the last edit of every
non-test source); `step1` = `target/base-emit/step1-final/emit`; `step2r` = §6's emitter. Raw output:
`.claude/raw-evidence/local-rtx-5080/effect-arms/step2r2/`.

### Intent (stated before measuring)

| change | fact | what the emitted code must show |
| --- | --- | --- |
| `loop_plan`'s decide fixpoint reads a token `Phi`'s triple as reading its arms' inputs (`topo_waits`) | `loop_plan` | nothing: the waits are empty without a token `Phi` |
| I3: a loop around the meet writes its exits after the meet (seal `exits_around`, `validate` `loop_outs`) | seal, `validate` | nothing: lowering builds no token `Phi` |
| the clock fences cap a morphism's segment one below every cut it must precede (`fence_caps`, function and trip) | `topo_order` | nothing: without a gate no cap is below a morphism's own segment — exactly the orders the old debug assertion accepted, which every test build runs |
| `guard_plan_check` (debug) also checks the trip's phase | — | nothing (a check) |

### What moved

| set | arms | result |
| --- | --- | --- |
| suite + 2 cells × 5 faces, rtx-5080 | `on` vs `step1` (`EMIT=… gpu_changed.sh … --base-emit target/base-emit/step1-final/emit`) | same=45, differs=0: nothing to time |
| 327 timed programs, x86-64-v3 and rtx-5080 | `on` vs `step1` | 654/654 byte-identical |
| 155 other committed programs, both targets | `on` vs `step1` | 308/308 byte-identical; `examples/vector.mapal` errors on both arms |

Null by construction; nothing timed. Data movement: none changes. Compile time (`emit <file> - --rewrite
--target=x86-64-v3`, CPUs 8–15, interleaved `step1 step2r on on step2r step1`, 6 runs each): `llama` 14.24 s
(13.84–14.36) vs `step1` 14.28 s (13.86–14.67) and `step2r` 14.27 s; the 400-guard probe 7.80 s (7.59–7.87) vs
7.53 s (7.31–7.90) and 7.79 s — ranges overlap.

### Tests

| run | result |
| --- | --- |
| debug core (`mapal-ir`, `mapal-interp`, `mapal-rewrite`, every debug postcondition on) | 612/612 (3 skipped) |
| release core (`mapal-ir`, `mapal-interp`, `mapal-lower`, `mapal-rewrite`) | 905/905 (3 skipped) |
| backends and front end, profile `quick`, GPU visible | 1309/1309 (137 slow left to `full`) |
| `token_phi` property, 3000 programs, release (with `guard_own`) | 30/30: 31693 token sites, 438254 gated-checkpoint checks; 5416 runs `Done` with the model's text, 897 trapped, 1202 failed reads, 2648 sparing a failing untaken arm; body values in 2674 programs, carried loops in 1951, arms' dead lines in loop bodies reading a body value in 962, guards in loop bodies both of whose arms' dead lines read it in 17, dividing dead lines in 705; 52 stopped runs swap a trap and a failed read (the pre-existing order, §4) |

The reviewer's probe crate (`step2r2/verify-before.log` → `verify-final.log`): q2-loop (read before write) runs
`0 1 2 9`; q2f and q2g (`Done`, a trap missed) trap as their flat twins do; q1b is refused at seal
(`EffectEscapesArm`; its diagnose test now fails on the refused build, as expected); q4 (the fence assertion in every
fact) runs `7`; the first round's probes are unchanged (p1, p1b, p2 refused; p5 waits for task 1, threshold 46).

Switch-off checks (each rule disabled in turn, restored after; `mut/*.log`):

| switched off | failing |
| --- | --- |
| the decide cone follows the gate | 3 IR tests (q2, q2f/q2g, q4-loop's phase); the q2 / q2f / q2g probes and, of 1500 generated programs, prog4 and prog15 on the property's phase check; with that check also off, prog4 and prog15 on the interpreter (read before write); in debug, `guard_plan`'s phase postcondition fires on the three probes |
| seal's loop-exit half of I3 | 2 (the twin test, `an_arm_reading_its_own_loops_exit_is_refused`) |
| `validate`'s loop-exit half of I3 | 1 (the twin test) |
| the function's fence caps | 1 (q4: "a clock read was pushed past its own segment") |
| the trip's fence caps | 1 (q4 in a loop: "a clock read of a trip was pushed past its own place") |

`rustfmt --check` on every touched Rust file; `clippy -p mapal-ir -p mapal-rewrite --tests`: no finding in a touched
file; `scripts/slow_tests.py --check`: ok (131; no new test over 5 s in debug). Largest touched file:
`algo/loops.rs`, 924 lines; `testgen/effect_graphs.rs` 845.
