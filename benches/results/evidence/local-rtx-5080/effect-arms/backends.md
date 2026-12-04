# Effectful guard arms, slice 1 steps 4–6: backends, the one-line guard, tests (local RTX 5080)

ADR-0053 steps 4–6, landed together on 2026-12-04. Raw output:
`.claude/raw-evidence/local-rtx-5080/effect-arms/s456/` (not archived with `archive_raw.sh`).

## 1. Intent, before measuring

| change | what must hold in the emitted text | data movement |
| --- | --- | --- |
| CUDA C refusal, erased `Phi` | an acting site is `EmitError::Unsupported`; no CUDA text for any other program changes | none |
| GPU: acting arm with a device site | the condition's read-back (`mapal_gpu_d2h`) precedes the `br i1`; the arm's launch (`mapal_gpu_site`) and the upload of a host array only it reads (`mapal_gpu_pin`, `mapal_gpu_h2d`) lie between the `br` and the false arm's label; the false arm launches and uploads nothing | untaken: one launch fewer, no upload; taken: the arm's launch and upload |
| lexer second gate, parser stage, formatter | every source without a guard arrow after an operand lexes, parses and formats as before | none |
| one-line guard lowering | `s -3-> { … }` lowers to the block form's operations | none |
| exit arm ending in a print (deferred) | programs that lowered before are unchanged (they could not have one: L1404) | none |

No suite or committed program builds a one-line guard or a token `Phi` in a CUDA C build, so every suite and
committed emission must be byte-identical: null by construction, nothing to time.

## 2. Realized

- Suite (`gpu_changed.sh s456/changed --base-emit <step-3 emitter>`): `same=45 -> time 0 programs, 0 cells`.
- Committed programs against the step-3 emitter, x86-64-v3 and rtx-5080: 652/654 timed-program emits and 308/308
  other emits byte-identical. The two that differ are `editors/test/fixture.mapal` (both targets), which now writes the
  one-line forms the old emitter cannot read; `examples/vector.mapal` errors on both arms, as before.
- GPU host text (`mm_arm.ll`, `mm_read_arm.ll`): in `@mapal_main`, `mapal_gpu_d2h` of `c[5]`, then
  `br i1 %t40, label %bb41, label %bb42`; `bb41` holds `mapal_gpu_alloc(%d50)`, `mapal_gpu_pin(%o7)` +
  `mapal_gpu_h2d` (the read array, `mm_read_arm`), `mapal_gpu_site(…)` and the read-back of `d[3]`, then the print;
  `bb42` holds only the `"neg"` print. Placement reads no new fact: the walk emits the gated arm's own list in its branch.
- Finding: the arm's buffers (`%d50`, and `%d43` for the uploaded copy) are entry-arena members — their offsets are
  stored at entry, sized into the one `mapal_gpu_arena` allocation (16 MiB in `mm_arm`, 4 MiB of it the arm's). The
  `mapal_gpu_alloc` in the branch finds the slot filled. No launch, copy or allocation call happens for an untaken
  arm; its bytes are reserved. This is `entry-arena`'s rule for every gated device buffer (open: user decision).

## 3. Runs on the RTX 5080 (values; no timing)

| program | condition | GPU build prints | CPU build prints | runtime trace (GPU) |
| --- | --- | --- | --- | --- |
| `mm_arm` (two 1024² matmuls, the second in the arm) | taken | `-70361 29917` | same | 2 launches, 3 read-backs, 0 uploads |
| `mm_arm_untaken` | not taken | `neg 29917` | same | 1 launch, 2 read-backs |
| `mm_read_arm_flip` (the arm's matmul reads a file read before the guard) | taken | `-70361 -17335` | same | 2 launches, 1 pin, 1 upload |
| `mm_read_arm` | not taken | `neg -17335` | same | 1 launch, 0 uploads |
| `arm_site` / `arm_site_untaken` (1M-cell integer map and fold) | both | `2096742 -136` / `neg -136` | same | host build (the cost model keeps them on the CPU) |

Emulated in the test suite (`differential_acting_arm_device_site_moves_only_in_its_branch`, a 128³ product, two
emulator modes, raw and rewritten): the host-text positions above, and the emulator's totals — no upload when the
arm is not taken, more launches when it is.

## 4. The one-line guard

- Corpus pin: 593 committed sources and 2,269 program strings of the Rust tests, 3,640 guard arrows, none after an
  operand (`lex-corpus.txt`).
- Snippet 2 prints `7` (`s = 4`: nothing) under `--interp`, compiled, `--no-rewrite`, rtx-5080.
- Boundary codes as said: L1409, L1411, L1412, L1405, L1408, L1413, P0004's three hints, P0016
  (`one-line-probes/`).

## 5. Tests (whole-slice check, final tree)

- `cargo nextest run --release` over `mapal-syntax`, `mapal-lower`, `mapal-ir`, `mapal-rewrite`, `mapal-interp`,
  `mapal-check`, `mapal-lsp`, `mapal-backend-cuda` (the CUDA differential on the 5080 included): 1436 passed,
  3 skipped.
- LLVM differential, guard / loop / effect / trap tests: 34 passed (release); the effect-arm tests in debug: 8 passed.
  `clock_order`, `labels_strings`, `recurrence`, `gpu_host`: 21 passed.
- Generated, release: 3,000 statement-guard programs per law (one-line, value-print, constant: 2,418 with one-line
  guards, 2,304 chained, 1,209 with a guard of prints, 2,425 constant scrutinees), `guard_own` and `token_phi` at
  3,000; the effect-guard DAG property at 48 cases (corrected in the slice review: `ProptestConfig::with_cases(48)`
  ignored `PROPTEST_CASES`; the block now reads `MAPAL_PROPERTY_CASES` / `PROPTEST_CASES`, see §7); 60 generated
  programs compiled per form, 12 per GPU sample.
- Debug (every postcondition on): `mapal-rewrite` effect_arms / property / token_phi / guard_own, `mapal-lower`
  rejection, `mapal-syntax`: 236 passed.
- Found by the effect-guard DAG property and pinned (`pre_guard_work_a_dead_line_reads_is_g5s_open_case`): in an
  unstamped builder graph a dead reader keeps trap-capable pre-guard work out of an arm, and DCE, removing it, moves
  the work into the arm (raw traps, rewritten ends). Part of the open G5 decision; lowered programs stamp their lines.

## 6. Not done

- No timing (nothing moved). The full GPU suite was not re-run (no text moved; `mapal-rt` untouched).
- The workspace's slow tests outside the crates of the slice check.

## 7. Slice review (2026-12-04)

- Intent: the generator and test-config changes emit nothing. `body_records_trap` / `div_zero_live` restate, as one
  predicate, the same booleans `records_trap` and `ops.rs` computed, and the new `debug_assert` is absent from release
  builds; P0115's suppression acts only on sources that already fail to parse. So no suite or committed program's
  emitted text may move.
- `closed_effect_guards` and its `trap_free` twin at 4,000 cases each (`MAPAL_PROPERTY_CASES`, now honoured): before
  the fix, 3 of 6 runs failed (the reviewer's harness: 1 of 6 on the non-`trap_free` test; this round's first run found
  the `trap_free` twin's helper case); after it, 8 of 8 runs pass (64,000 programs). With the operand filter switched
  off, `an_arms_division_reads_only_printed_values` fails exactly as the reviewer's draw did (raw `Trapped(IndexOob)`,
  rewritten `Done("2\n")`).
- The emitter's `record_trap` assertion held in every debug test of `mapal-backend-llvm` and `mapal-backend-cuda`
  (652 run, quick profile).
- Raw: `.claude/raw-evidence/local-rtx-5080/effect-arms/slice-review/`.

