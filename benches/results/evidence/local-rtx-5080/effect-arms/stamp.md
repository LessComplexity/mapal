# Evidence pass: the arm stamp (ADR-0053 step 2b)

Local RTX 5080 (sm_120), 2026-12-04. Arms: `stamp` = this tree (`target/release/examples/emit`, built after the last
source edit of the emitter's crates, copied to `.claude/sprints/open-work/effect-arms/stamp/emit-final`); `step2` =
the step-2 emitter (`.claude/sprints/open-work/effect-arms/round2r/emit`, the one step 2's evidence measured). Raw
output stays under `.claude/raw-evidence/local-rtx-5080/effect-arms/stamp/` (not archived: `archive_raw.sh` is the
user's call).

## 1. Intent (stated before measuring)

| change | fact | what the emitted code must show |
| --- | --- | --- |
| the lowering stamps each morphism with its arms (`arm_at`) and each guard's `Phi` with its site (`guard_site`); the replay carries both, renaming each copy's sites | side table | nothing by itself (metadata) |
| `arm_lines`: an arm's unused lines seed and pin its ownership; a dead guard in an arm is `enclosed` | `guard_structure`, `guard_plan` | where an arm holds an unused line: the line and the arm work it reads in the arm's branch block, no longer at the top level or in a task; nowhere else |
| `topo_waits` / `loop_plan`'s decide cone follow what unused lines read | `topo_order`, `loop_plan` | nothing where no arm holds an unused line (no gate) |
| CSE keys an unused line by its stamp | CSE | nothing where no arm holds an unused line |
| static fold: a `Phi`'s unused lines in its evaluation cone and dropped with it; LiftLoops copies a body site's lines into the body; unroll copies each trip's | rewrites | nothing where no arm holds an unused line |
| L1414 warning (`mapal-check`) | diagnostics | no emitted text (stderr only) |

Data movement: none for any program without an unused line in an arm. A program with one: the line's work runs only
in its arm's branch (no task, no device cell for it when the arm is not taken).

## 2. What moved

| set | arms | result |
| --- | --- | --- |
| suite (35 programs) + 2 cells × 5 faces, rtx-5080 host and device text | `stamp` vs `step2` (`gpu_changed.sh … --base-emit …/round2r/emit`) | same=45: "no suite program or cell differs on the two arms: nothing to time" |
| 327 timed programs, x86-64-v3 and rtx-5080 | `stamp` vs `step2` | 654/654 byte-identical |
| 155 other committed programs, both targets | `stamp` vs `step2` | 308/308 byte-identical; `examples/vector.mapal` errors on both arms (as before) |
| L1414 over the 482 committed programs | `mapal dump-ir` | no warning: no committed program has an unused named value in an arm — consistent with no text moving |

Nothing to time: every suite and committed program is null by construction.

Realized on the probe (not a suite program), `deadtotal1` (`100 / d -> q; q + 1 -> x;` in the true arm, `x`
unused), x86-64-v3, rewritten (`deadtotal1.{base,new}.ll`): on `step2` the `sdiv` and its divisor checks sit at the
top level of `mapal_main` with seven launch tasks; on `stamp` they sit inside the arm's branch block (`br i1 %t11,
label %bb12, …`) with three tasks — the intent's only predicted move.

## 3. Compile time

`emit --rewrite --target=x86-64-v3`, CPUs 8–15, interleaved `step2 stamp stamp step2`, 8 runs each
(`compile_time.txt`): `llama` 14.03 s (13.87–14.19) vs 14.13 s (13.94–14.41); the 400-guard probe 7.59 s (7.38–7.90)
vs 7.71 s (7.44–7.80). Ranges overlap. A first version keyed CSE by the stamp for all work that may trap, which needed
`bounds_alone` per function per round: `llama` 14.86 s vs 14.23 s; with that key removed (the guard scope already
keeps such work in its arm, the stamp postcondition checks it) it is back at 14.17 s, and the final tree measures as
above.

## 4. Correctness evidence

- Probes from the step-1 review (`deadtotal1`, `g3_gap`, `deadtrap`, `deadtrap_sem`) give the untaken-arm answer in
  `run --interp`, `run`, `--static=off`, `--no-rewrite`, `--target=rtx-5080`; the reviewer's matrix (`r2/run.sh`,
  32 probes) and generator (`gen2`, 300 programs, 4 modes) agree as before (`deadtrap_snip` now prints 6 everywhere;
  its harness reads the file name in the new warning as a trap — stdout is 6).
- Tests: `guard_own` (the two step-1 pins flipped; `stamp` submodule: 7 probes untaken and taken across raw,
  rewritten, static; the lowering's stamps; the stamp through every rewrite; an unrolled trip; the static fold of a
  decided guard; CSE twins), `mapal-ir` `algos::arm_stamp` (builder, `arm_lines`, ownership, copy renaming),
  `mapal-check` `unused_arm` (L1414), `mapal-cli` `unused_arm`, LLVM `differential_unused_arm_lines_run_only_with_their_arm`
  (`-O0`/`-O2`, raw and rewritten).
- Generated programs (`testgen::guard_nest`, now with unused lines in arms at every depth: divisions, total lines
  reading the binding, a helper call ignoring its first argument, dead nested guards): 3000 programs in a debug build
  (every postcondition on): 2699 with unused lines, 206 trapping in an unused line of the taken path, 527 sparing a
  trapping untaken arm; 96 compiled (`MAPAL_GUARD_NATIVE=96`, raw and rewritten, `-O0`/`-O2`).
- Switch-offs (`.claude/sprints/open-work/effect-arms/stamp/switch.py`, each rule off then restored): `arm_lines`
  empty — 7 `guard_own` tests and 2 compiled tests fail; static drop — 1 + 1; static cone — 1; LiftLoops lines — 3 +
  1; unroll held work — 1; pinning lines — the generated property (the read-before-write postcondition); enclosing
  dead guards — the generated property; CSE line key — the CSE twin test; trip renaming — the unroll test; the topo
  gate — the generated property and the unroll test.

## 5. Review of step 2b (2026-12-04)

Arms: `review` = this tree (`.claude/sprints/open-work/effect-arms/stamp-r2/emit`), `stamp` = the emitter of
sections 1–4 (`stamp/emit-final`). Raw output: `.claude/raw-evidence/local-rtx-5080/effect-arms/stamp-r2/`.

Intent (stated before measuring):

| change | fact | what the emitted code must show |
| --- | --- | --- |
| a triple waiting on a loop's variant object is variant (the `Phi` runs each trip) | `loop_plan` | where a guard the loop does not move holds an unused line reading the trip: the `Phi`, its triple and the line in the loop body; nowhere else (no wait, no change) |
| `arm_lines` inputs: what the arm reads from outside, by the stamp | `arm_lines`, `topo_waits` | nothing where no arm holds an unused line |
| `TokenArms::inputs` leave out the body of a loop the arm holds | `token_arms`, `topo_waits` | nothing: no lowered program has a token `Phi` yet (builder graphs only) |
| `loop_inputs` regions and `fence_trips`' trip body follow the waits | `topo_order` | nothing where no `Phi` waits |

Data movement: none for any program without an unused arm line or a token `Phi`.

| set | arms | result |
| --- | --- | --- |
| suite (35 programs) + 2 cells × 5 faces, rtx-5080 | `review` vs `stamp` (`gpu_changed.sh … --base-emit stamp/emit-final`) | same=45: nothing to time |
| 327 timed programs, x86-64-v3 and rtx-5080 | `review` vs `stamp` | 654/654 byte-identical |
| other committed programs, both targets | `review` vs `stamp` | 308/308 byte-identical; `examples/vector.mapal` errors on both arms (as before) |

Every suite and committed program is null by construction; nothing was timed.

Correctness: the reviewer's `oom/` probes (`o1`–`o11`, `zz3`: before, interpreter and replay panics, the raw build
printing 0, `o3`/`o4` killed above 3 GB in every mode) agree in every CLI mode (`--interp`, which runs the front end's raw IR — `--interp --no-rewrite` and `--interp
--static=off` are the same run, section 6 —, default, `--no-rewrite`, `--static=off`, `--target=rtx-5080`); the
reviewer's `gen3` generator (400 programs × 6 modes; 57 failed before) passes 400/400; `gen2` 300/300; the `p/`
probes all agree; the step-1 matrix (`r2`) shows only the long-standing rows (a4 / a12 interpreter CLI quirk, a5 /
a5b / a5c labeled inner loops, `deadtrap_snip`'s file name read as a trap). New probes `m2` (three loops) and `c1a`
(a clock in the trip) agree in every mode. Tests: `guard_own::trip_lines` (7 probes on every walk, untaken and taken;
the facts), LLVM `differential_trip_lines_run_each_trip_their_arm_is_taken` (`-O0`/`-O2`, raw and rewritten), and
`testgen::guard_nest` now drawing in-body guards the loop does not move, arms reading the trip's counter and sum,
and labeled loops (3000 programs: 343 with an unused line reading the trip under such a guard, 768 with labeled
loops). Switch-offs: the variant rule — the probes, the facts test and the generated property fail (replay panic);
the outside-inputs rule — the same; `loop_inputs` and `fence_trips` — the probes (`three_loops`, `clock_in_trip`);
the token-input rule — the generated token-guard property (debug: "re-close would drop G2 seed").

Compile time (`emit --rewrite --target=x86-64-v3`, CPUs 8–15, interleaved `stamp review review stamp`, 8 runs each,
`stamp-r2/compile_time.txt`): `llama` 14.24 s (13.70–14.56) vs 14.31 s (13.99–14.54); the 400-guard probe 7.81 s
(7.70–8.14) vs 7.71 s (7.61–7.85). Ranges overlap; the new rules walk the waits, empty for both.

Pre-existing, found while checking this review (not the stamp's): loop-invariant work in a loop body runs once ahead
of the loop, so a trap-capable invariant (`s + 10 / e -> s;` in the body, or an in-body guard all of whose inputs are
invariant) traps on a loop of zero trips, on base as now (`stamp-r2/probes/z0.mapal`, `z2.mapal`).

## 6. Second review of step 2b (2026-12-04)

Intent (stated before measuring): CSE now keys an object by the stamps of every writer that is an arm's unused line
(`arm_lines`), a pack's `Pair`s included — before, only an object with one op writer; and two objects meeting in
`guard_scope`'s shared key (the two arms of a site outside a loop) key apart when their trap stamps differ (writers in
the new stored fact `arm_traps`, an arm's work that may trap wherever it runs, which `guard_plan`'s debug postcondition
reads too). The first acts only where a lowered guard has an unused line in an arm; no committed program has one
(none draws L1414).
The second acts only where the two arms of one site outside a loop hold the same trap-capable work on the same
objects (a division by a parameter, an unproven index); if a committed program had that, its text would move (the
merged value no longer runs before the `Phi`) and need timing. None moved.

| set | arms | result |
| --- | --- | --- |
| suite (35 programs) + 2 cells × 5 faces, rtx-5080 | `stamp-r3` vs `stamp-r2` (`gpu_changed.sh … --base-emit stamp-r2/emit`) | same=45: nothing to time |
| 327 timed programs, x86-64-v3 and rtx-5080 | `stamp-r3` vs `stamp-r2` | 654/654 byte-identical |
| other committed programs, both targets | `stamp-r3` vs `stamp-r2` | 308/308 byte-identical; `examples/vector.mapal` errors on both arms (as before) |

Every suite and committed program is null by construction; nothing was timed.

Correctness:

- **The blocker reproduced first**: the new probe test (`testgen::twin_probes` on every walk) failed on `twin_packs`
  (the reviewer's `s3`) with "read before write of object" on the rewritten graph. With the fix, all five probes pass
  untaken and taken on every walk and compiled (`-O0` / `-O2`, raw and rewritten). With the rule reduced to the op
  writer (switch-off), the probe test and the generated property fail at the default 192 programs.
- **Repetitions** (the reviewer's `rep.sh`, 12 runs per mode; before: `s3` wrong or trapping in 3/12 default, 6/12
  `--static=off`, 2/12 rtx-5080): `s3`, `s2b`, `t1` 12/12 correct in default, `--static=off`, `--no-rewrite` and
  `--target=rtx-5080`.
- **Live twins that may trap** (found while fixing the blocker): `d / e -> a` and `d / e -> b` in the two arms merged
  under `guard_scope`'s shared key and ran before the `Phi`; values agree, but `guard_plan`'s debug postcondition fired
  ("`Div` writing `a`, written in arm 0 …, may trap and runs outside it"). With `arm_traps` keyed in CSE it passes;
  with the key off, the probe (`twin_live_divisions`) and the generated property fail in debug, and pass in release
  (the merge is value-equivalent: exactly one arm runs it).
- **Generated programs** (`guard_own`, release; the generator now draws twins in a guard's two arms — the same unused
  lines and the same binding `d / p` — and pack lines): 192 programs, 68 with twin unused lines and 89 with twin
  bindings; 3000, 1285 and 1612; 30,000 (the reviewer's count), 12,828 and 16,084 — all pass, and the debug core run
  (every postcondition on) passes the default count. The reviewer's two failing programs (old generator: 11663,
  14160) are fixed probes in the in-process walks below.
- **CLI sweeps**: `mapal run --interp` interprets the front end's raw IR (no rewrite, no static fold), so its rows
  are "raw IR"; the compiled modes are default, `--no-rewrite`, `--static=off`, `--target=rtx-5080`. `gen3` 400/400
  and `gen2` 300/300; the reviewer's `p/` probes 45/45; the `oom/`, step-2b and new probes: the only rows that differ
  are the CLI interpreter printing nothing before a trap (`c1`, `m1`: compiled rows agree) and `z0`–`z2` (the
  zero-trip invariant hoist, pre-existing, section 5); the reviewer's `r2/p` (81): the CLI interpreter's quirk, `q5t`
  / `q5L` / `q9t` (a later call's trap before an earlier call's print: the pre-existing trap-vs-effect order, as in
  the reviewer's runs on the step-2b binary), `q12` (L1408, an arm assigning an enclosing `mut`: slice 2) and `zc3`
  (zero-trip); the step-1 matrix shows only its long-standing rows (a4 / a12, a5 / a5b / a5c, `deadtrap_snip`).
- **In-process walks** (raw, rewritten, statically folded then rewritten; `stamp-r3/harness`): 174 probes with an
  answer; 165 agree, the other 9 are the rows above (`q12` does not lower, `zc3`, `z0`–`z2`, `a5` / `a5b` / `a5c`, `a12`
  exceeding the step budget).
- **Routing arms** (the review's second finding): `guard_own::stamp::routing_arm_lines_run_on_their_arm_s_trips`
  pins that a jump arm's unused line runs on the trips that continue only and an exit arm's on the exit trip only;
  the step-2b bullet saying otherwise is corrected in ADR-0053.

Compile time (`emit --rewrite --target=x86-64-v3`, CPUs 8–15, interleaved `r2 r3 r3 r2`, 8 runs each,
`stamp-r3/compile_time.txt`): keyed eagerly (`arm_traps` asked of every function each CSE round), the trap key cost
`llama` +4.2% — 14.58 s (14.28–15.54) vs 13.99 s (13.60–14.15), ranges disjoint (the fact, and with it the alone proof
of each function holding a stamped `Div` / `Mod` / `Index`, computed every round; the same size of cost removed step
2b's first `traps_alone` key; not profiled further, since asking lazily removes it). Asked only where
two objects meet in `guard_scope`'s shared key: `llama` 13.73 s (13.49–14.28) vs 14.03 s (13.63–14.21), the 400-guard
probe 7.83 s (7.60–7.95) vs 7.84 s (7.68–8.15) — ranges overlap.
