# Evidence pass: the guide's forms (ADR-0053 "The guide's forms", drift-map D8.2 / D8.4 / D8.5)

Local RTX 5080 (sm_120), 2026-12-05. Arms: `new` = this tree (`target/release/examples/emit`, built after the last
source edit, copied to `.claude/sprints/open-work/guide-forms/emit-new`); `base` = the emitter of the tree this work
started from (`target/release/examples/emit` of 2026-12-04 22:30, no source newer than it, copied to
`.claude/sprints/open-work/guide-forms/emit-base` before the first edit). Raw output stays under
`.claude/sprints/open-work/guide-forms/` (`changed/`, `moves/`, `ll/`, `final*.log`; not archived: `archive_raw.sh`
is the user's call).

## 1. Intent (stated before measuring)

The change is in the lowering (`mapal-lower`) only: no IR fact, no rewrite and no backend line changed.

| change | fact | what the emitted code must show |
| --- | --- | --- |
| a guard's join carries the `mut`s its arms wrote, beside its value and its token (one component: the `Phi` itself; several: a pack an arm, one `Phi`) | lowered graph | nothing for any program that lowered before: an arm writing an enclosing `mut` was refused (L1408), so no committed guard has a written name, and its join is the `Phi` it was |
| the arrow back is a statement; a block whose arrows the last guard accounts for is the routing-guard loop (`labels::routing`), any other placement the flag form | lowered graph | nothing for any program that lowered before: every committed loop routes through its last guard, the arrow ending its arm — the same `LoopEnter` / `LoopBack` / `LoopExit`, the same carried set |
| a loop's exit carries the assigned names the code after it reads (`live::live_after`, a scoped second run of the liveness equations) | lowered graph | nothing for any program that lowered before: reading a loop-assigned `mut` after its loop was refused (L1107), so no committed loop's exit grows |
| a loop nested in another stands as its own function (ADR-0012's outlining, for every nested loop) | lowered graph | nothing for any program that lowered before: the nested shapes of before are the loop whose leaving arm returns (kept in place) and the loop leaving with `-> :outer` (outlined as before) |
| the token after a `print` / clock read / `read` in a loop is marked as varying with the loop | which values a deferred leaving arm takes through the loop's exit | nothing where no leaving arm run after its loop reads the result of an effect of the loop's body that follows another (such a program read an object of the loop's body from outside it: none ran) |

Data movement: none for every committed program (no host↔device copy, allocation or residency decision reads any of
the above). A new-form program: a nested loop is one `Call` a trip of its outer loop, passing the `mut`s it reads
and returning the ones read after it — what a helper function written by hand would take and return (ADR-0012's
outlining). What the call costs for an array-valued `mut` was not measured here.

## 2. What moved

| set | arms | result |
| --- | --- | --- |
| suite (35 programs) + 2 cells × 5 faces, rtx-5080 host and device text | `new` vs `base` (`benches/local/gpu_changed.sh … --base-emit …/emit-base`) | same=45: "no suite program or cell differs on the two arms: nothing to time" |
| 327 timed programs, x86-64-v3 and rtx-5080 | `new` vs `base` | 652/654 byte-identical; the other two are `editors/test/fixture.mapal` on both targets, whose **source** this work extends with the new forms (the base emitter refuses it, L1409) |
| 155 other committed programs, both targets | `new` vs `base` | 308/308 of the 154 that emit are byte-identical; `examples/vector.mapal` errors on both arms (as before) |

Nothing to time: every suite and committed program is null by construction.

A first run of this comparison did move four suite programs (`pt_decode_1024_256`, `pt_causal_1024_256`,
`pt_prefill_1024_512_256`, `pt_gen_1024_512_256`): the first `live_after` answered "live" for a name declared more
than once in a function (a `map` parameter `t` beside the loop counter `t`), so their loops' exits carried `o` and
`t`. The scoped run (a declaration shadows inside its block; the name around it keeps its liveness across the
block) is exact for those names, and the four are byte-identical again. Recorded because the suite comparison is
what found it.

Realized on the new programs (`ll/`, x86-64-v3, rewritten): `countdown.mapal` is one loop in `mapal_main` with one
conditional branch and one `@mapal_print_i32` in the loop body, before the branch (the print runs on every trip, the
last one included); `carry-out.mapal`'s guard is decided at compile time (`30 > 25`) and its host text has no
branch; `labels.mapal`'s inner loop is a function `{ i32, i32 } → i32` — `pairs` and `row` in, `pairs` out: the
counter `column`, reset before every call, is the callee's own constant and is not handed back — called once a trip
of the outer loop.

## 3. Compile time

`emit --rewrite --target=x86-64-v3`, CPUs 8–15, interleaved `base new new base`, 8 runs each
(`.claude/sprints/open-work/guide-forms/ctime.py`):

| program | `base` | `new` | ratio of medians |
| --- | --- | --- | --- |
| `examples/llama.mapal` | 13.99 s (13.81–14.30) | 13.98 s (13.75–14.97) | 0.999 |

The second liveness run is linear in the function's tree a pass; it does not show. (Timed on the emitter built
before the last cleanup — the arm scan's dead fields removed; the emitter after it gives byte-identical text on the
327 timed programs on both targets, 654/654, `moves/cleanup-timed.tsv`, and sections 2 and 4 were run again on it.)

## 4. Values (the gate before any timing)

- The guide's programs print their recorded outputs: `--interp`, compiled (default, `--no-rewrite`, `--static=off`,
  both), and `--target=rtx-5080` — 3 programs × 6 faces; `-O0` / `-O2` × raw / rewritten / statically folded in
  `mapal-backend-llvm` `differential::guide_forms`.
- 4,000 generated programs (`MAPAL_GUIDE_FORMS_CASES=4000`, `mapal-rewrite` `testgen_guide_forms`) print their
  model's output on the interpreter — raw, rewritten, statically folded — with every loop canonical; 60 of another
  draw compiled at `-O0` / `-O2` (`MAPAL_GUIDE_FORMS_NATIVE=60`); 400 through the CLI (lowering, the checker,
  LLVM, the linked executable) on x86-64-v3, `--no-rewrite` and `--target=rtx-5080`.
- The one-arm counted loop: the IR of its two-arm twin, spans aside; `trip_split` counts `[0, bound)` and
  `bounds_proof` proves its read, as for the leaving-arm twin (48 drawn bounds and steps).

## 4b. After the review (2026-12-05): a nested loop shares its array

Found in review: a nested loop that writes a `mut` array shared with its outer loop copied the whole array into
and out of its function on every outer trip — and, with a second value returned, on every inner trip. Host code
only (x86-64, the Threadripper 9970X of this box); no device kernel is involved, so there is no PTX or SASS.
Raw files: `.claude/sprints/open-work/guide-forms/fix/ev/` (sources, both arms' `.ll` and `-O2` assembly,
`abba.py`); not archived.

**Intent** (declared in `mapal-backend-llvm` `tests/differential/nest_arrays.rs`, checked on generated programs):

- data movement per trip: none. A loop's function carries the array from an argument to its output
  (`CategoryIr::carry_through`), the argument is dead after the call (`LastUsePlan`, the rule an in-place `Update`
  follows), so the result stands in the argument's buffer — the call line reads `carry=…:inplace`, and no
  `llvm.memcpy` and no whole-array load or store stands between any loop's header and its latch (`trip_copies`);
- where the argument is read again after the call (a snapshot kept across the inner loop) or two versions merge
  under a guard: the one copy the facts require (`carry=…:copy`, counted in the loop's `host_copy=`);
- what LLVM must derive: nothing new — with the buffers equal the callee's exit copy has length 0.

**Realized** (`--static=off`, x86-64-v3; `old` = the emitter before this change, linked against the same runtime):

| program | arm | `llvm.memcpy` in the emitted text | `memcpy` calls in the `-O2` assembly | loop `; mapal.move` |
| --- | --- | --- | --- | --- |
| `s2x` (200,000 outer trips, inner loop of 2 writing `big[c]`, `[i32; 100000]`) | old | 2 a call (callee entry, callee exit) | 2 | outer `carried=0:400000:two` |
| | new | 1, of length 0 when the buffers are one (the callee's exit) | 0 | outer `carried=0:400000:inplace`, `carry=-:inplace` |
| `s4x` (the same, the inner loop also returning a sum) | old | 2 an inner trip (the exit payload packed by value every trip) + 3 a call | 8 | outer `carried=0:400000:one` |
| | new | 1, of length 0 | 0 | outer `carried=0:400000:inplace`, `carry=0:inplace` |

**Explain, then time** (same box, ABBA, wall seconds of the whole process, every run; values equal on both arms):

| program | old | new |
| --- | --- | --- |
| `s2x` | 2.0209 1.9676 1.7855 1.9798 1.9745 1.6701 | 0.0068 0.0062 0.0067 0.0065 0.0069 0.0066 |
| `s4x` | 30.7526 31.2419 | 0.0068 0.0064 |
| `s3x` (the same updates in one loop: text equal on both arms) | 0.0093 0.0077 0.0073 0.0066 0.0073 0.0067 | 0.0072 0.0080 0.0073 0.0072 0.0076 0.0073 |
| `s5x` (one loop, array and sum: text equal) | 0.0084 0.0086 0.0081 0.0075 0.0077 0.0084 | 0.0086 0.0080 0.0082 0.0080 0.0077 0.0075 |

The difference is the copies: `s2x` old moves 2 × 400 kB × 200,000 calls = 160 GB, `s4x` old 2 × 400 kB × 400,000
inner trips + 3 × 400 kB × 200,000 calls = 560 GB; new moves none, and the nest then runs in the time of the
single loop (`s2x` new against `s3x` new, ABBA × 5: 0.0051–0.0066 against 0.0059–0.0073 s — the process's start
dominates both). Null on unchanged text: `s3x`, `s5x` within their own spread.

**Breadth.** No committed program moves: `gpu_changed.sh --base-emit` — `same=45`, nothing to time; the 327 timed
and 155 other committed programs emit byte-identical text on x86-64-v3 and rtx-5080 (the two exceptions as in
section 2). So the rule is judged on programs it was not designed on: `testgen::nest_arrays_strategy` — nests two
and three deep sharing one or two arrays, writes under guards, leaving arms, snapshots. 3,000 on the interpreter
(raw = rewritten = statically folded; every array a loop's function returns is carried through: 12,516 pairs);
400 compiled at `-O0` and `-O2`, raw / rewritten / static, with the `by-ref` rung on and off, against the
interpreter: 3,465 calls in place, 408 with the required copy; the 37 plain ones (every read is of the version the
trip's writes before it made: no guard, no snapshot, no sum of a cell before a later write) with no copy in any
trip and every call in place.
The fact's boundaries by hand (`testgen_nest_arrays.rs` `carry_through_boundaries`): the state leaving as the
result; a version written under a guard; a trip that makes the state anew with a map (no pair: `backend-llvm`'s
`read` test `a_print_after_a_read_waits_after_the_pinned_call` runs that loop on the device, where the host holds
no bytes to leave anywhere — the first form of the fact took it and the emulated-device run failed); the argument
read beside the state (no pair); a result that is not the state (no pair).

**Not done.** A read of the array that is independent of a later write of the same trip (`s + a[j] -> s;` then a
nested loop writing `a`) may be placed after the write; it then keeps the old version alive and the write — an
`Update` or a call alike — takes another buffer (`carry=…:copy`, the loop's `carried=…:two`). That is the rule of
before for `Update`, found here on calls by the generated programs (the first `plain` predicate was too wide);
placing such reads first needs the trip's read / write order as a fact (`access_plan`'s RAW edges), not tried.
A call in a guard arm of a flag-form outer loop is not in place (the versions merge: the same rule
that keeps an `Update` there from writing in place), so that shape still copies once a call. Carried positions more
than one field deep are not carried through (a struct of arrays inside a tuple). The CUDA C and Verilog backends
were not changed.

**The flag form's bounds proof** (same review). `review/facts/`, `dump-ir --stage=llvm --static=off`: the counted
loop reading `xs[i]` under `(i < 4096) -true->`:

| spelling | lines | index trap (`mapal_par_trap`) before | after |
| --- | --- | --- | --- |
| one-arm routing guard | 267 | none | none |
| one step after the guard (`s + 0 -> s;`) | 354 → 282 | kept | none (the routing-guard loop: `normal.rs`) |
| arrow in a nested guard | 374 → 369 | kept | none (`bounds_proof` through the guard merge) |

No time was measured for these two (the reviewer's nested counted loop was null on it: 1.18 s both).

## 5. Open

- (After the review: steps after the deciding guard are the routing form, and the flag form keeps its bounds
  proof — section 4b. `trip_split` on the flag form stays open.)
  The flag form's continue condition is a `Phi`: `trip_split` / `bounds_proof` are not shown to count or range such
  a loop. No committed program is written in it; a program that is pays the uncounted loop (no unroll or
  vectorization evidence was collected for it). The generic direction is the rewrite named in the ADR section.
- No device kernel was inspected: no new-form program of this pass places work on the GPU (the probe with a `map`
  and a `fold` in a one-arm-guard loop, 65,536 elements, stays on the host by the placement rule), so there is no
  PTX / SASS to check an intent against. The first new-form program that does needs its own pass.
