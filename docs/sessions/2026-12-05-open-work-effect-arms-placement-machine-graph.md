# 2026-12-02 → 12-05 — the open work gone through: language forms, effects in guard arms, per-task placement, the machine-graph decision

Previous log: `2026-11-30-mojo-gap-fixes.md`. This log is the handoff: read it first.

## 0. Continuation brief

**Current state.** Everything from 2026-11-29 to 2026-12-05 (the Mojo comparison and gap fixes of the previous log,
and all of this session) is in **one commit on `main`, the first after `d671a479`**, authored Sapir Shemer, pushed to
`origin/main` on 2026-12-05 at the user's request ("commit yourself", "ensure the github site is also deployed",
"Push everything"). The site (GitHub Pages, built from `main` `/docs`) rebuilds from that push. This log is part of
that commit, so the commit's hash and the Pages / CI results of the push are recorded in the handoff memory
(`session-handoff`), not here: `git log -1`, `gh run list --repo LessComplexity/mapal --limit 3`,
`gh api repos/LessComplexity/mapal/pages/builds/latest`.
The tree builds; the CI suite (nextest `quick`, GPU visible) passed **2,069 / 2,069** on the final tree. Nothing is
running. No rentals. Left untracked on purpose: `.claude/` (raw evidence, working notes, a Goose clone) and three
root files of the user's (`dense.mapal`, `oainotes.md`, `test.csv`).

**Next step.** Start on [`docs/drift-map.md`](../drift-map.md), beginning with
[ADR-0055](../decisions/ADR-0055-compilation-is-the-map-onto-the-machine-graph.md): the CPU written as a machine
graph (drift map D1.6), then the map's five laws as property tests.

**Resume check.** `git status --short | wc -l` (4 expected: `.claude/` and the three root files), then
`gh run list --repo LessComplexity/mapal --limit 3` (the nightly was red on macOS before this commit; its fix is in
it), then read `docs/drift-map.md` "Suggested order".

## 1. What happened, in order (times +08)

1. **12-02, start.** `/supercharge`: read the 11-30 handoff; found the nightly red two nights running (macOS shard
   2, `narrow` generated program #61), and the four queued language snippets still failing. Went through the open
   work with the user in two rounds of questions (decisions in §3).
2. **12-02, parallel tracks.** Snapshot of the uncommitted tree (`af7fba52`), three forked worktrees + the main
   tree, four tracks at once — language (string guard arms, labels), CI narrow, end-check regressions (GPU), clock
   order + harness tests — each implement → two reviewers → fix; and a read-only design panel for effects in guard
   arms (three designs, a critic each, a judge → ADR draft). The panel's critics found a bug in today's compiler:
   work in an untaken nested arm runs (`pick(false, 0)` trapped on `10 / z`). The user approved slice 1 with four
   answers. A fifth fork started the first two steps of slice 1.
3. **12-03 ~00:20, hard reset.** Five trees building and testing at once froze the desktop; the user restarted.
   No file lost in any tree; the tmpfs scratchpad was wiped and the design files (ADR draft, three designs, 39
   probes) were rebuilt from agent transcripts into `.claude/sprints/effectful-guard-arms/`. From here on: one heavy
   agent at a time, capped.
4. **12-03, finish and merge.** The interrupted tracks finished sequentially (clock-order fix + review; final
   reviews and fixes of language and CI narrow). Three-way merge of the three forks into `main` against the snapshot
   (one conflict, `emit.rs`, both sides kept; one cross-track break, a new test using an API another track
   changed). Quick suite on the merged tree: 1,880 / 1,880. Forks removed. The user's second round of answers
   (ADR-0052 accepted, ADR-0040 amendment, fused CI leg, raw archive). Raw evidence of the Mojo round uploaded
   (`evidence-raw-2026-11-30`).
5. **12-03 23:20 → 12-04 ~17:00, effects slice 1** in the main tree, one agent at a time: ownership, the token
   `Phi`, the arm stamp (added mid-run after the user's rule on guard arms), lowering, then backends + one-line
   guards + tests as one agent, one slice review, one fix. The first three steps each ran two review-and-fix rounds
   (~16 h in all; the user: "works for 7 hours wtf") — cut to one review per batch for the rest.
6. **12-04 ~03:30–05:15, alongside:** the Goose comparison (four readers, one synthesis, one review). The user
   corrected the framing: Mapal is a general-purpose language.
7. **12-04 ~17:10 → 23:30, G5 and per-task placement** (the user chose placement over flipping the pinning
   default): G5 lexical, then the placement fact-finding, ADR-0054, implementation, the CPU protocol, one review,
   one fix.
8. **12-04 23:40 → 12-05 ~03:15, the guide's forms**: the user's nvim showed errors on three guide programs; the
   installed `mapal` was from 11-27 and the forms were not built. One implementer, one review, one fix; reinstall.
9. **12-05, machine graph.** The user stated the machine-graph idea; ADR-0055 written and accepted.
10. **12-05, close.** A full slow-test run heated the CPU to 95 °C (capped, then stopped at the user's request);
    the CI suite on the final tree instead; the stale installed runtime library replaced; docs reconciled; this
    log; commit and push.

## 2. Work completed

**Language** (ADR-0052 accepted; ADR-0053 slice 1 accepted and landed)
- String-literal guard arms (`-"a"->`, string equality in the IR), labeled blocks and jumps (`:outer { … -> :outer; }`,
  nested, lowered to the canonical loops `loop` gives). With them: an exit arm that ends in a loop or a run-once
  block lowers as loops in sequence; IR exit attribution stops at a `LoopExit`; a pure loop may `-> ret` from an
  effectful function.
- Effects in guard arms; statement guards whose arms may be missing; the one-line guard `s -3-> { … }`; chained
  one-line arrows on one scrutinee (`c -true-> { … } -false-> { … }`).
- **Arm membership is lexical**: lowering records each operation's arm (the arm stamp, `arm_at`), every rewrite
  keeps it, guard ownership reads it. An unused value in an arm is the **warning** L1414 and runs only with its arm.
  Work written before a guard or a clock read **runs where written** (G5); the compiler moves only work that cannot
  trap, not end, or act.
- The guide's forms (drift map D8.1, D8.2, D8.4, D8.5): an arm writes a `mut` of an enclosing scope (the value after
  the guard is the merge of written and kept); the arrow back (`-> loop`, `-> :label`) is a statement, legal inside
  a one-arm guard, steps after it allowed; a `mut` read after its loop holds its final value; the leaving-arm form
  stays legal. New error L1505 (`-> loop` with no enclosing `loop { }`).
- Formatter, language server, nvim and VS Code grammars, the site highlighter follow all of the above.
- Bugs fixed on the way: work in an untaken nested arm ran; wrong trap order where inlining shares a loop body
  between call sites (`@mapal_site`); a replay panic on a lifted loop whose trip overwrites its accumulator; CSE
  merging in an order replay cannot follow; `LiftLoops` leaving a dead copy that pulled arm work out; map fusion
  across arms of a producer that may trap; a nested loop copying its shared array every outer trip (new fact
  `carry_through`: 1.97 s → 0.007 s on the reviewer's case); `bounds_proof` over a counter stepped under a guard.

**Compiler, runtime, harness**
- The value gate past the format's range (the nightly macOS failure: a fused multiply-add legally skips an overflow
  the exact face takes): `Bound::past`, `FaceValues`, `face_admits`; ADR-0040 amended; `MAPAL_EMU_FUSED=1` builds the
  emulator as an FMA target does; a fused-emulator leg added to the nightly (`.github/workflows/full-tests.yml`, its
  filter lists 91 tests).
- Clock-bracket order: inlined work stays in its bracket in every walk (`PathPlan::fired_at`, `run_at`,
  `Task::fence`, `mapal_par_hold` / `release`).
- End-check regressions: all eight rows diagnosed; fixes `sm-share` (a stream grid priced to its busiest SMs' tail)
  and the site-pick confirmation protocol (an interval rule over 8–24 pairs).
- Per-task CPU placement (ADR-0054, proposed, implemented as the default): `mapal_par_place` carries each task's
  serial time, distinct bytes (`Edge::distinct`) and a compute-bound bit; the runtime reads the topology (cores,
  L3 domains, ranks, memory nodes), gives each lane a home, spreads a bandwidth-bound task larger than one L3 over
  the domains, measures its own migration cost. `MAPAL_PIN` modes are A/B arms only.
- 6 stale `benches/gpu/test_harness.py` tests fixed; two dead doc rows fixed.

**Decisions and documents**
- ADR-0052 (accepted), ADR-0053 (slice 1 accepted and landed; cut to 671 lines, history in `ADR-0053-history.md`),
  ADR-0054 (proposed), **ADR-0055 (accepted; amends ADR-0050)**, the ADR-0040 amendment.
- `docs/notes/goose-comparison/` — Mapal against the Goose language (`README.md` is the readable version;
  `report.md` has a source for every claim).
- `docs/drift-map.md` and `docs/guide/` came from a parallel session of the user's; this session updated the drift
  map's D8 rows and its "Suggested order", and made the guide's three pending programs run.
- OpenSpec: `mojo-gap-backlog` (queued performance work); three stale changes archived as superseded (12-02);
  `endcheck-regressions` and `harness-tests` archived (12-05); `skip_specs: true` on changes with no spec deltas.
- CLAUDE.md facts catalog: the 15 rows proposed last session plus this session's facts (16 rows added, 11 folded
  or rewritten; only the table changed).
- From the previous log, in the same commit: the Mojo / MAX competitor legs, gap fixes 1–5, per-task pinning, the
  end check and their evidence.

## 3. Decisions

| Decision | Verdict | Why |
| --- | --- | --- |
| Who commits | the user (12-02) → **the assistant, one commit on `main`, pushed** (12-05) | the user's instruction at close; identity `Sapir Shemer <lesscomplexity@gmail.com>` |
| Push / deploy the site | **push everything** (12-05), the Goose comparison and the drift map included | the user, asked explicitly because CLAUDE.md says "Never push" |
| CPU pinning default | flip to `MAPAL_PIN=claim` after a parallel test run (12-02) → **discarded**; **per-task placement built instead** (12-04) | pinning was a mixed result (faster FIR / transpose / conv2d, slower saxpy): a missing fact. The fact: where a task's data lives relative to its lanes |
| Raw evidence of the Mojo round | **logs only, redacted, uploaded**; "every file" (14 GB) discarded | size; four folders over GitHub's 2 GiB asset limit |
| Three OpenSpec changes from 11-15 | **archived as superseded** | later rounds covered them; undone tasks recorded in each `tasks.md` |
| CLAUDE.md rows | **all 15 at the end**, rows 3 / 6 / 15 rewritten from the final code | they described what this session changed |
| Effects in arms, slice 1 | **go** | the forms are the language's syntax |
| Missing cases in a statement guard | **allowed** | the one-line guard is the block's one-arm case |
| Chained one-line arrows | **in slice 1** (the recommendation "not now" discarded) | the user's choice |
| An unused line in an arm | error L1414 when it can trap (12-02) → **superseded: a warning; the line runs on match** (12-04) | the user's rule: arm membership is lexical |
| G3 (an unused line pulls arm work out) | **the arm stamp now**; the small patch (error + drop) discarded; stamp with L1414 kept an error discarded | "everything after guard is a flow to be executed on match … any value created inside a guarded scope can be used ONLY within it" |
| G5 (work written before a guard, read only by an arm) | **runs where written**; "lazy: fire at its own position under the arm's condition" discarded | the lexical reading; the same rule as the clock fence |
| A loop's leaving arm | **kept**: its last binding names the loop's result and is seen after the loop; reading a `mut` after the loop is the second way | no existing program changes |
| ADR-0052's three extra behaviours | **all kept** | — |
| Value gate follow-ups | ADR-0040 amended; fused CI leg added; composed bound on the GPU boxes **approved, not done** | the last needs a GPU validation run |
| Goose comparison framing | Mapal is a **general-purpose language**; design and implementation status kept apart | the user's correction ("different niche" discarded) |
| ADR-0055 | **accepted** as written | the user's statement of 12-05 |
| A full local slow-test run before closing | **stopped** | the user: "too much time"; the nightly runs those tests |
| Review depth | **one review per batch**, small sequential steps merged; two rounds per step discarded | slice 1 ran ~16 h |
| Parallel heavy agents | **one at a time**, hard CPU cap | the hard reset (12-03) and 95 °C (12-05) |
| Worktrees | four forks from a snapshot for the first parallel round, merged three-way and removed; none after the reset | the single-tree rule; the freeze |

## 4. Tests, checks, measurements

| Check | Result | What it showed |
| --- | --- | --- |
| `cargo nextest run --workspace --release --profile quick` on the final tree (12-05, GPU visible, 14 threads) | **2,069 passed**, 143 skipped (slow), 319 s | the CI suite passes on what was committed |
| `cargo fmt --all --check`; `scripts/check_file_size.sh` (+ untracked files by hand); `scripts/slow_tests.py --check`; `docs/tools/archmap.py --check`; `docs/tools/guide.py --check` | clean; ≤ 1,000 lines; 132 slow tests; 910 references resolve; 16 pages, 57 regions | CI's checks |
| the three guide programs, installed `mapal`, interpreter and compiled | `1`; `3 2 1`; `10` = `*.expected.txt` | the guide's forms |
| headless nvim on the three programs | `mapal lsp` attached, 0 diagnostics each | the editor follows the compiler |
| a parallel program compiled outside the repo with the installed CLI | links and runs (after `libmapal_rt.a` was replaced; before: `undefined reference to mapal_par_place`) | compiler and runtime must be installed together |
| quick suite on the merged tree (12-03) | 1,880 / 1,880 (two CUDA differential tests need the GPU visible) | the merge of the four tracks |
| effects slice 1, whole-slice check (12-04) | passed: syntax, lower, ir, rewrite, interp, check suites; LLVM + CUDA backends quick, 652 passed | the slice |
| G5 (12-04) | core crates 1,252 passed; LLVM + CUDA backends 778 / 778; six rewrite properties at 4,000 cases each; 654 / 654 timed + 308 / 308 other committed emissions identical | no committed program's emitted text moved |
| placement: `benches/local/test_par.py` over `mapal-rt` + `mapal-backend-llvm` (12-04) | 76 binaries, 654 tests, no timeout (the test static pins pushed past 600 s ran 430 s) | concurrent processes share the machine |
| guide forms (12-05) | core crates 1,351 passed; listed LLVM binaries 136; 4,000 generated guide-form programs and 3,000 generated nests match the interpreter; 400 nests compiled at `-O0` / `-O2` match | the new forms on unseen programs |
| full workspace incl. slow tests (12-05, stopped) | 20 binaries passed; **1 failed: `half_tile` `post::round_post_under_the_walk`, "emulated run timed out after 600 s"**, while the machine was overloaded | **unconfirmed**: not re-run alone |
| nightly CI at `d671a479` | red 11-28 and 12-01: macOS shard 2, `narrow` program #61, `-inf` vs `NaN` | the value-gate fix in this commit targets it; the first nightly after the push is the check |

**Per-task placement** (`benches/results/evidence/local-rtx-5080/per-task-placement.md`; reported by the implementing
agent, checked by one reviewer from the raw output; **not re-run by the main session**). Arm ÷ the new default,
whole machine, ABBA, 95 % interval, > 1 = the new default faster:

| row | old default (`task`) | `claim` | unpinned (`0`) |
| --- | --- | --- | --- |
| saxpy | 2.80 [2.56, 3.11] | 4.36 [3.26, 4.90] | 2.77 [2.52, 3.09] |
| FIR | 1.36 [1.19, 1.73] | 1.11 [0.96, 1.24] null | 1.45 [1.28, 1.84] |
| transpose | 2.01 [1.85, 2.21] | 1.49 [1.24, 1.61] | 1.87 [1.77, 1.99] |
| conv2d | 2.11 [1.84, 2.46] | 2.67 [2.38, 3.02] | 1.99 [1.72, 2.47] |
| sum | 1.99 [1.71, 2.50] | 1.72 [1.42, 1.81] | 1.89 [1.65, 2.06] |
| gather | 1.04 null | 1.00 null | 1.02 null |

Protocol of record (`cpu_shapes.sh`, 31 cycles; `cpu_numpy_mt.sh`, 21): Mojo ÷ Mapal whole machine now (before, from
the 11-30 log): FIR 3.07 (1.63), transpose 3.38 (1.57), conv2d 2.60 (1.07), saxpy 2.54 (0.96), sum 0.80 (0.38).
Matmul and networks are unchanged by placement and still behind Mojo (1024² 0.51, 2048² 0.70, 4096² 0.83): the
register tile and `panel-kc` (backlog d2, d8). The findings behind the rule: one L3 domain is 2.0–4.4× faster than
the whole-machine default for a narrow bandwidth-bound task and pinning inside it adds nothing; a bandwidth-bound
task past one L3 wants every domain (spread ÷ confined 0.90 at 48 MB, 2.92 at 12 MB).

**End-check regressions** (`…/endcheck-regressions.md`): of the eight slower rows, three were the site-pick
confirmation's noise, three session drift (null in one session), one a code regression (`distinct-price` at
`llm_dec_b32_l2048_f8w`), one a 0.2 % residual. After `sm-share`: the before code ÷ now 1.014 [1.014, 1.014] (f8w)
and 1.029 [1.029, 1.030] (bf16w). The confirmation rule (99 % a look, 8–24 pairs) kept `pj_m16_n4096_k4096`'s pick
10 of 10.

**Goose comparison** (`docs/notes/goose-comparison/`): Goose runs its home workloads (strings, records, trees,
interpreters) and Mapal none of them today; by design Mapal is ahead on data-parallel CPU work, GPUs and other
hardware, Goose on allocation-heavy work against Mapal's designs as written. No timing was taken (busy machine).

## 5. Live handoff state

| Type | Handle / location | State | Inspect / resume | Stop / cleanup |
| --- | --- | --- | --- | --- |
| branch | `main` | one commit ahead of `d671a479`, pushed | `git status -sb`, `git log -1` | — |
| site | https://lesscomplexity.github.io/mapal/ (Pages, `main` `/docs`) | rebuilds on the push | `gh api repos/LessComplexity/mapal/pages/builds/latest` | — |
| CI | `ci.yml` on push; `full-tests.yml` nightly 18:00 UTC (now with the `fused` leg) | to be checked after the push | `gh run list --repo LessComplexity/mapal --limit 5` | — |
| worktrees | none | — | `git worktree list` | — |
| refs | `refs/claude/premerge-2026-12-03` (`a31cf97b`), `refs/claude/postmerge-2026-12-03` (`615b06ee`); local only | snapshots of the tree before / after the fork merge | `git for-each-ref refs/claude` | `git update-ref -d <ref>` |
| process | none (no build, test, workflow or rental) | — | `pgrep -af 'cargo\|nextest'` | — |
| installed CLI | `~/.local/bin/mapal`, `~/.local/bin/libmapal_rt.a` | this tree's release build; backups `*.2026-11-27.bak` beside them | `mapal --version` | delete the `.bak` files when satisfied |
| editors | nvim: current. VS Code extension: **not repackaged** | — | `python3 editors/vscode/package-vsix.py --target linux-x64 --binary target/release/mapal` | — |
| artifact | release `evidence-raw-2026-11-30` (12 assets, 795 redacted log files; `RAW-manifest.tsv`) | uploaded 12-03 | `gh release view evidence-raw-2026-11-30 --repo LessComplexity/mapal` | — |
| data | `.claude/raw-evidence/local-rtx-5080/{ci-narrow, clock-order, endcheck-regressions, effect-arms, g5-lexical, per-task-placement, guide-forms…}` | this session's raw output, local, **not archived** | `ls .claude/raw-evidence/local-rtx-5080/` | `benches/gpu/archive_raw.sh` (a public upload: the user's call) |
| data | `.claude/sprints/{effectful-guard-arms, open-work, goose-compare}` | working notes; `goose-compare` holds a Goose clone and release (224 MB) | — | delete when not needed |
| untracked | `.claude/`, `dense.mapal`, `oainotes.md`, `test.csv` | left out of the commit on purpose (`.claude/` is not in `.gitignore`: `git add -A` would pull in gigabytes) | `git status --short` | — |
| machine | Threadripper 9970X, clocks capped at 4.5 GHz by the user | idle, ~39 °C at close | `sensors \| grep Tctl` | — |

## 6. In-flight changes (OpenSpec)

| Change | Tasks | Status | Next |
| --- | --- | --- | --- |
| `mojo-gap-backlog` | 2 / 22 | queued performance work (4 groups) | pick a group after the drift-map work |
| `value-gate-past-the-range` | 26 / 28 | open: the integer / bool false reject; the composed bound on GPU boxes | the GPU validation run |
| `language-guards-labels` | 25 / 26 | open: the user's call on its open decisions | archive after it |
| `clock-order` | 20 / 21 | finding 2 closed by G5 | archive |
| `mojo-gap-fixes` | 7 / 9 | from the previous session | archive |
| `mojo-competitor-legs` | 16 / 17 | open: archive after the commit | archive |
| archived 12-05 | — | `endcheck-regressions`, `harness-tests` | — |
| archived 12-02 (superseded) | — | `optimize-ordered-smallm-gpu`, `benchmark-large-composed-gpu-workloads`, `eliminate-unmaterialized-gpu-allocations` | — |

No OpenSpec change was opened for effects slice 1, G5, placement or the guide's forms: ADR-0053, ADR-0054 and
their evidence documents are the record.

## 7. Open items

| Priority | Item | Reference | Next action | Done when |
| --- | --- | --- | --- | --- |
| P0 | The drift map | `docs/drift-map.md`; ADR-0055 D5 | the CPU as a machine graph (D1.6), from the topology ADR-0054 reads; then the five laws as property tests | `Machine::of` returns a graph for CPU profiles; the laws run over generated programs × generated graphs |
| P0 | The push's results | — | check the Pages build and the CI run of the commit; watch the next nightly (macOS shard 2, the `fused` leg) | Pages `built` at the new commit; nightly green, or its failures triaged |
| P1 | ADR-0054 is *proposed* | `docs/decisions/ADR-0054-per-task-cpu-placement.md` | the user accepts or amends: the compute-bound test on distinct bytes, the measured migration cost, first touch anchored only on one memory node | status line says accepted |
| P1 | ADR-0055's formal statement | `docs/spec/category-ir.md` | state the map as a functor and its naturality in the IR's terms | the spec section exists and the laws cite it |
| P1 | Slow tests on the final tree; the `half_tile` timeout | `crates/backends/llvm/tests/half_tile` | `cargo nextest run --release -p mapal-backend-llvm --test half_tile -E 'test(round_post_under_the_walk)'` alone, capped | it passes alone (load), or is a real failure with a cause |
| P1 | Composed bound on the GPU boxes (approved) | `benches/gpu/integrated_bundle.sh`, `box_run.sh`; `value-gate-past-the-range` task | make `_xbound.expect` for every PX program; one GPU validation run | the `_d` gate uses the composed bound on every program with a twin oracle |
| P1 | Re-time the 85 committed CPU programs with packed sites | `clock-order` open item | clock fencing now times the pack inside the bracket: re-run their CPU timings with the protocol of record | the published CPU tables match the current emission |
| P2 | Guide forms: a labeled block no trip can change is an error (L1502 / L1503) | ADR-0053 "What is open" | the user: keep the error, or run it once as D8.4 literally reads | decided and recorded |
| P2 | `-> loop` outside a `loop { }` reports L1505 (the label code) | same | the user: keep, or its own code | decided |
| P2 | D8.5 and the leaving arm | drift map D8.5 | both forms are legal; the user says whether the guide / spec retire the leaving arm | decided |
| P2 | `trip_split` does not count a loop written with steps after its deciding guard | `crates/mapal-ir/src/algo` (`trip_split`) | count the flag form (it lowers to the routing-guard loop already) | the fact equals the two-arm twin's on generated programs |
| P2 | From slice 1: trap-versus-effect order; traps of loop-invariant work in a zero-trip loop; a labeled inner loop lowered as a call computes an arm-only value at the call (a5c); an untaken arm's device buffers reserved in the entry arena; `-> ret` from an arm that is not the leaving arm (L1405); a nested loop's leaving-arm binding not visible after it (L1101); read-before-write ordering so an independent read never forces a copy | ADR-0053 "What is open"; `.claude/sprints/open-work/reconcile/collected.json` | the user decides each; none blocks | each decided or scheduled |
| P2 | Placement limits | ADR-0054 "open" | hand-chosen numbers (the "two migrations" factor, 1 MiB, 20 ms); multi-node parts unmeasured; a narrow task reading bytes a wide task spread; slicing by cell count (a row fold over ≤ 4,096 rows is one slice) | each becomes a measured fact or a term of the map (ADR-0055) |
| P2 | Regressions track | `endcheck-regressions.md` | the user: keep the confirmation at 99 % over 8–24 pairs; an in-process confirmation; `split_ns` double counting (needs a suite A/B) | decided |
| P2 | ADR-0053 slices 2 and 3 | ADR-0053 | slice 2: an arm that acts and gives the guard's value, dispatch of gated bulk work, folding a decided token `Phi`; slice 3: `-> ret` from an arm | landed |
| P2 | Performance backlog | `openspec/changes/mojo-gap-backlog` | four groups: GPU stencils, attention / decode facts, tensor tiles, CPU | per task |
| P3 | Goose comparison follow-ups | `docs/notes/goose-comparison/README.md` | amend ADR-0023 D6 (bump stacks from death points); the measured head-to-head once run-time sizes exist | — |
| P3 | Archive this session's raw output | `benches/gpu/archive_raw.sh` | the user's call (a public upload; redact as on 12-03) | manifest rows added |
| P3 | VS Code extension repackage; `graphify` update (the graph is from 2026-10-22; an update from the repo root would also index `.claude/`); gbrain capture (no brain configured) | — | run when wanted | — |
| P3 | `.claude/` is not ignored | `.gitignore` | the user decides whether to ignore it | — |

## 8. Architecture and model changes

- **ADR-0055** changes the model's statement: a machine is one graph (executors, places, reach edges, move edges),
  compilation is the map of the category IR onto it with five laws, the backend only translates, and the map is
  bound in stages (compile / load / dispatch). **Known divergence, recorded in `docs/drift-map.md`:** the shipped
  compiler still decides by the `Cpu` / `Gpu` profile and the rule table; `mapal-place` covers matrix products only
  and ships off; the CPU has no machine description; ADR-0054's runtime topology is a second description of the
  machine outside the model.
- **Guard arms**: arm membership moved from a derived fact (who reads a value) to a recorded one (the arm stamp,
  carried by rewrites). `guard_plan`'s ownership now reads it; `gated()` includes effects; tokens pass a gated
  `Phi` (the ADR-0013 clause "tokens may not pass through `Phi`" is superseded).
- **Runtime**: placement is per task from a descriptor the compiler emits and the machine the runtime reads; the
  host is never pinned outside a task.
- **New stored facts** (CLAUDE.md catalog): `arm_at` / `guard_site` / `arm_lines` / `arm_traps` / `token_arms`,
  `traps_where_written`, `BoundsProof::divisor_total`, `Edge::distinct`, `carry_through`, `Bound::past` /
  `FaceValues`, `PathPlan::fired_at` / `run_at`, and last session's `TileSite::distinct`, `row_reuse`,
  `clock_epoch`, `slot_byte_sources`, `dividend_range`.

## 9. Docs reconciled

| Doc | Change |
| --- | --- |
| `docs/components/{ir,interp,rewrite,lower,syntax,runtime,backend-llvm}/IMPLEMENTATION.md` | an "Added 2026-12-05" section each; four dead rows in `ir` repointed |
| `docs/components/*/STATUS.md`, `docs/STATUS.md` | what landed and what is open; "GPU backend (NVPTX)"; the past-the-range gate |
| `docs/components/runtime/ARCHITECTURE.md` | ADR-0054 note |
| `docs/decisions/README.md` | rows for ADR-0052 … 0055 |
| `docs/decisions/ADR-0050…` | status: amended by ADR-0055 |
| `docs/decisions/ADR-0040…` | the amendment "values past the range" |
| `docs/decisions/ADR-0053…`, `ADR-0053-history.md` | decisions only (671 lines); the step history moved complete (1,031 lines); the loop-exit sentence corrected |
| `CLAUDE.md` | the facts catalog table only |
| `docs/architecture/map.json`, `docs/architecture-map.{md,html}` | new files and objects; regenerated; `--check` passes |
| `docs/drift-map.md` | D8 rows, D5.8, D8.7 updated to what runs; "Suggested order" opens with ADR-0055 |
| `docs/syntax.md`, `docs/spec/mapal-as-implemented.md`, `docs/components/lower/DESIGN.md`, `docs/components/ir/DESIGN.md` | the new forms and rules |
| `benches/results/evidence/RAW.md`, `RAW-manifest.tsv` | the 2026-11-30 release and its 795 rows |

Not reconciled: there are no component docs for the language server (`docs/components/lsp` does not exist); the
top-level `docs/IMPLEMENTATION.md` row the CI-narrow track asked for was not written.

## 10. Drift check

Before the commit: `drift-check.sh` → 62 dead / 836 refs, every one a path to a new source file not yet tracked
(the script lists files with `git ls-files`); with untracked files counted, 0 dead / 836. The commit tracks those
files; the check after it is recorded in the handoff memory.

## 11. Files changed

748 files in the commit: 410 added, 324 modified, 13 renamed, 1 deleted (+127,981 / −4,859 lines; most added lines
are evidence tables and JSON under `benches/results`). By area:
`crates/backends/llvm` 150, `benches/results` 113, `crates/mapal-rewrite` 65, `crates/mapal-ir` 58,
`docs/notes` 53, `docs/guide` 52, `openspec` 40, `crates/mapal-lower` 38, `benches/gpu` 30, `docs/components` 24,
`crates/mapal-syntax` 19, `crates/mapal-interp` 14, `crates/mapal-rt` 14, `benches/local` 9, `docs` 9,
`docs/decisions` 9, `crates/mapal-cli` 8, `crates/mapal-lsp` 8, `crates/mapal-check` 5, `docs/tools` 5,
the rest 25.

## 12. Incidents and lessons

- **Hard reset, 12-03.** Five build / test tracks in parallel (four trees and the GPU) froze the desktop.
  `taskset` and `nice` cap neither memory nor I/O nor the display's GPU. One heavy agent at a time.
- **95 °C, 12-05.** A test run limited by priority and a CPU set only. A hard quota
  (`CPUQuota=800% AllowedCPUs=8-15,40-47`) held ~53 °C; 14 threads ended at 68 °C. Every long run gets a hard quota
  and a temperature check a minute in.
- **Review loops.** Two review-and-fix rounds per step, each fix rebuilding and re-testing: a step took 2.5–5.5 h.
  One review per batch; merge small sequential steps; state a time estimate before launching.
- **The scratchpad is tmpfs** and does not survive a reboot. Notes that matter go under `.claude/sprints/`. What
  was lost was rebuilt from the agents' transcripts (their `Write` / `Edit` calls and heredocs).
- **`git diff <commit>` lists untracked files as deleted**; it cost a false "173 files missing" alarm.
- **`git add -A` in this tree pulls in `.claude/`** (not ignored): a snapshot attempt wrote 5.8 GB of loose
  objects; only the unreachable objects of that window were deleted, `git fsck` clean.
- **Install the compiler and `libmapal_rt.a` together.** A new compiler with the old runtime fails to link any
  parallel program outside the repo.
- **Agent briefs** say "if the user asks for status, answer briefly, then continue"; a brief that told agents to
  ignore the user was refused by the permission classifier.
- **A subagent's report file may not reach disk** (the harness refused a synthesis agent's write); its text is in
  the workflow journal.
- **Framing.** Mapal is a general-purpose language; a comparison keeps design and implementation status apart.
- The assistant's own errors, corrected in the session: recommending option (a) for G3 before reading the ADR (it
  did not fix the example); recording the loop-exit decision as "bindings stay inside" (the kept rule is that the
  leaving arm's last binding leaves it); a diff base in an agent brief that predated the merge.

## 13. How to resume

```bash
cd /mnt/data/Personal/mapal
git status -sb && git log -1 --format='%h %s'
gh run list --repo LessComplexity/mapal --limit 5                      # the push's CI run; the next nightly
gh api repos/LessComplexity/mapal/pages/builds/latest | head -c 300    # the site build
# every build / test: a hard cap (heat) and one at a time
W="systemd-run --user --scope -q -p MemoryMax=48G -p CPUQuota=1400% -p AllowedCPUs=8-15,40-47 -- nice -n 19 env CARGO_BUILD_JOBS=14 RUST_TEST_THREADS=14"
$W cargo build --release -p mapal-cli -p mapal-rt
$W cargo nextest run --workspace --release --profile quick --no-fail-fast      # the CI suite: 2,069 passed 2026-12-05
$W cargo nextest run --release -p mapal-backend-llvm --test half_tile -E 'test(round_post_under_the_walk)'   # the unconfirmed timeout
python3 docs/tools/guide.py --check && python3 docs/tools/archmap.py --check && scripts/check_file_size.sh
bash ~/.claude/skills/supercharge/scripts/drift-check.sh | tail -1
# install the CLI and its runtime together
cp --remove-destination target/release/mapal target/release/libmapal_rt.a ~/.local/bin/
# CPU placement A/B on a quiet machine: the protocol of record, arms by MAPAL_PIN (task | claim | 0; unset = the new default)
PYTHON=~/.cache/mapal/venv-mojo/bin/python CYCLES=31 bash benches/local/cpu_shapes.sh <dir>
PYTHON=~/.cache/mapal/venv-mojo/bin/python CYCLES=21 bash benches/local/cpu_numpy_mt.sh <dir>
# GPU A/B of one rung: only the programs whose text moves, then ABBA
benches/local/gpu_changed.sh <out> --off <rung>
# merging a fork made from a snapshot, three-way per file
python3 .claude/sprints/open-work/merge_wt.py <snapshot dir> <worktree> <main tree> [--apply]
```

Next `start`: read this log, run the first three commands above, open `docs/drift-map.md` at "Suggested order" and
ADR-0055 D5.
