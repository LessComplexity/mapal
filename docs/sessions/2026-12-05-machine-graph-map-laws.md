# 2026-12-05 / 06 — the machine graph, the map's laws, the bridge from a program's IR to a map, a paper, and a base-against-now measurement

Previous log: `2026-12-05-open-work-effect-arms-placement-machine-graph.md`. This log is the handoff: read it first.

## 0. Continuation brief

**Current state.** ADR-0055's first two steps and the first step of its third are built and tested, and — at the
user's word on 12-06 ("ok good commit, push & pr into main") — **committed as one commit on the branch
`machine-graph-map-bridge`, pushed, with a pull request into `main`**. The branch starts at `a7400eaf` (local `main`,
one commit ahead of `origin/main` = `26b6387f`), so the pull request carries that commit too. This log is part of the
commit, so its hash, the pull request's number and CI's result are in the handoff memory (`session-handoff`), not
here: `git log -1`, `gh pr list --repo LessComplexity/mapal`. 42 tracked files changed and 53 new files. The CI suite passes on this tree with the GPU visible (**2,215 / 2,215**). No
emitted program changed (541 programs × 3 targets identical to the base). A base-against-now measurement was run
(§4): nothing moved except by code alignment, which is explained. Nothing is running. No rentals.

**Next step.** (1) The pull request: CI, then the user merges it. (2) The rest of ADR-0055 D5.3: a
placer that chooses — candidates and the one evaluator over a `Map` — and `Schedule` → `Map`, so a shipped decision
can read a map. (3) The loop-alignment candidate (§7 P1) through the evidence pass.

**Resume check.** `git status --short | wc -l`, then
`bash -c '… cargo test -p mapal-place --test graph --test graph_props --test laws'` inside the cap (§13), then
`docs/components/place/ARCHITECTURE.md` §5 and §6.

## 1. What happened, in order (times +08)

1. **12-05 ~07:20 – 07:59, start and plan.** `/supercharge`: the handoff, the drift map, ADR-0055 (the amendment of
   ADR-0050 the user meant). The model first (`docs/components/place/ARCHITECTURE.md`), then the OpenSpec change
   `machine-graph-map-laws`.
2. **07:59 – 10:10, the machine graph and the laws.** Three Sonnet coders (graph; map and laws beside the CPU's
   translation and the residence fact); mid-run the user asked for review and fix by **one** agent — the run was
   stopped at the stage boundary and resumed with one Opus review-and-fix agent (12 defects fixed, each with a
   failing test first); one Sonnet agent for four leftovers; reconcile; the suite: 2,160 / 2,160.
3. **~20:00, the user:** before commit and push — was the math formalized before coding, was performance tested, how
   did it change across compute-bound and memory-bound tasks and across every language and solution. Honest
   answers: the model preceded the code but four law wordings were wrong and fixed by tests; no timing had been
   taken; "no emitted text changed" had been checked on the GPU suite's 35 programs only, and the runtime archive
   *had* changed, which by the protocol's own rule moves every program.
4. **20:14 – 20:50, base against now, CPU.** Both arms built (`target/base-tree` = `a7400eaf` as files); emitted
   text for all 562 committed programs on three targets; the CPU protocols of record on each arm; the arms
   interleaved in one session.
5. **20:57 – 02:36, GPU.** Bundles per arm, Mapal's legs base / now / now / base over the small bundle and the
   model-scale bundle.
6. **~21:35, the user:** build the IR → map bridge at the same time ("they shouldn't interfere"). Model §5, OpenSpec
   `ir-map-bridge`, three Sonnet coders and one Opus review-and-fix agent (21:50 – 23:10), then one Sonnet agent for
   three gaps the reviewer left (tokens, clock fences, the GPU's way home), then one fix by the main session (the
   constructor stacked every operation on one core).
7. **~21:45 – 22:35, the paper.** The user asked for a LaTeX paper, then a PDF (no TeX engine on the machine;
   running a downloaded one was refused by the permission classifier — rendered through the browser), then regular
   weight math, then no ADR, code or test mentions.
8. **12-06 00:50 – 04:10, the measurement's ending.** The builds *had* disturbed the GPU passes; the single-thread
   gather difference was diagnosed (code alignment, shown by padding); final gates; a quiet re-run of the small
   bundle; the evidence document; this log.

## 2. Work completed

**The machine graph and the map's laws** (`openspec/changes/archive/2026-12-06-machine-graph-map-laws`, 14 / 14)
- `mapal-place` `graph.rs`, `graph/check.rs`: executor and place instances, the reach rule per instance, move edges
  deduced from `backing` and movers, paths, `Machine::check`. One stored fact, `Place::direct`. No kind, name or
  label is read (a property test scrambles them).
- `mapal-place` `map.rs`, `map/`: `map::Flow`, `Map`, `map::check` (laws 1, 4, 5), `Map::then` / `restrict` (law 2),
  naturality (law 3) through literal execution.
- The CPU as a machine graph (`backends/llvm` `place/machine_cpu.rs`, `mapal_rt::host_topology`,
  `TargetProfile::host`); `Machine::check` passes for every registry profile; in the GPU translation the `tmem`
  place only where the part has tensor memory, two interval facts fixed, the move edge device → host added.
- `residence_plan` names no hardware level (drift map D2.4).

**The bridge from a program** (`openspec/changes/archive/2026-12-06-ir-map-bridge`, 10 / 10)
- IR fact `flow_plan` (`crates/mapal-ir/src/flow_plan.rs`): values with bytes, steps with reads and writes through
  views, each loop one step with its one-trip body and `carried`; a gated arm's work reads its guard's condition;
  `epoch` and `clocks`. Tested on 62 generator families (8,970 functions) and 324 committed programs: invariants,
  and every IR dependence found by an independent graph walk (about 93,000) is a dependence of the plan.
- `mapal-place` `map/{ends,clock,place}.rs`: where a program's data begins and must end, durations off the
  machine's facts, a map constructor in the crate. A value of zero bytes only orders.
- `backends/llvm` `place/flow.rs`: `flow_of` (clock fences as zero-byte dependences), `home_of`, `map_of`. Every
  function of every generator family and of `examples/` has a map with its data at home on every registry machine
  (17: CPU and GPU), each passing `map::check` and `check_ends`; loop bodies compose for two trips; in the
  clock-reading family 5,406 maps keep every step on its side of every clock read (2,016 broke it before the
  fences).
- **It builds a valid map, not the best one, and no emission reads a map.**

**The paper** — `docs/papers/map-onto-the-machine-graph/{paper.tex, paper.pdf, README.md}`: flows, machine graphs,
maps and laws, and four results with proofs (faithfulness, composition, naturality, tightening). No mention of
ADRs, code or tests, at the user's request. The PDF is a browser-rendered reading copy; **`paper.tex` has never
been compiled** (structure checked mechanically).

**The measurement** — `benches/results/evidence/local-rtx-5080/machine-graph-ab.md` (§4 below).

**Documents** — `docs/components/place/*` (new component folder: model, code map, status, review); component rows
and status notes in `ir`, `runtime`, `backend-llvm`; `docs/spec/category-ir.md` §8.6 (the map stated formally);
`docs/drift-map.md` rows; the stale lines of `docs/spec/mapal-as-implemented.md`; `docs/target-specific.md`;
`docs/architecture/map.json` and its outputs; ADR-0055 "Open"; `CLAUDE.md` (the catalog in two tables, rows for
`flow_plan`, `residence_plan` and the machine graph; two reworded rule lines — **the user should read
`git diff CLAUDE.md`**).

## 3. Decisions

| Decision | Verdict | Why |
| --- | --- | --- |
| Workflow shape | coders (Sonnet), then **one agent that reviews and fixes** (Opus); a separate fix agent discarded | the user, mid-run |
| `mapal-place` stays free of `mapal-ir` | kept: it reads a neutral `Flow`; the IR side is the fact `flow_plan` | the runtime must be able to use the crate (ADR-0055 D4) |
| Laws on instances, not levels | kept | at level granularity a lane "reaches" another unit's scratchpad |
| The ends of a map | first the map's own; then, with the bridge, conditions the caller gives (`Ends`, `check_ends`) | a program's arguments are in host memory and its results return there |
| A value of zero bytes | only orders: no stay, no move | a token travelled like data (a print waited 1.6 ms on the GPU machine) |
| Clock fences | zero-byte dependences drawn by `flow_of` from `FlowStep::epoch` / `clocks` | a map placed work across a clock read |
| The GPU machine's way home | the reverse link mover with the same (nominal) facts | results do return to the host; the reviewer had left it for lack of a measured rate |
| The map constructor | in the crate, a constructor of a valid map; not a cost model | a shipped decision would need candidates and the one evaluator (ADR-0050 D4): not built |
| D2.4 | each reader keeps its capacity (two the measured keep, three the nominal L2 size) | unifying changes decisions: needs an A/B |
| Measurement beside builds | done at the user's request; **it interfered** | see §12 |
| Competitor legs on the GPU | not re-timed (2 h 15 min) | `matrix.py`: a leg does not depend on Mapal's commit; Mapal's legs did not move. Offered twice; the user did not ask for it |
| The model-scale GPU bundle | not re-run quietly (3 h); reported as not-evidence | same text on both arms; the quiet small bundle shows nothing above 1.1 % at 0.1 ms and more |
| Loop alignment (`-falign-loops=64`) | **not adopted**; recorded as a candidate with evidence | a codegen change needs the evidence pass |
| The paper | concept, definitions, proofs only | the user: no ADRs |
| Commit | first "before commit and push" (12-05 20:00: measure first); then **one commit on a branch, pushed, a pull request into `main`** (12-06) | the user's instructions; CLAUDE.md's "never push" was lifted by the explicit request, as on 12-05 |

## 4. Tests, checks, measurements

| Check | Result | What it showed |
| --- | --- | --- |
| `cargo nextest run --workspace --release --profile quick --no-fail-fast`, final tree, GPU visible, capped | **2,215 passed**, 143 skipped (slow), 341 s | the CI suite on what is in the tree |
| `cargo fmt --all --check`; `scripts/check_file_size.sh`; `scripts/slow_tests.py --check`; `docs/tools/archmap.py --check`; `docs/tools/guide.py --check` | clean; ≤ 1,000 lines; 132; 927 references; 16 pages | CI's checks |
| `mapal-place`: lib 4, graph 24, graph_props 7, laws 70 | pass | the model |
| emitted text, base against the final tree (`identity.py`: 562 programs × `x86-64-v3`, `native`, `rtx-5080`) | 541 same on each target; 21 fail on both sides | nothing in an emission path changed |
| the reviewers' counterexamples (17 across the two reviews and follow-ups) | each failed before its fix, passes after | the fixes are real |

**Base against now** (`benches/results/evidence/local-rtx-5080/machine-graph-ab.md`). Ratio = base ÷ now, > 1 = now
faster; a verdict only when the 95 % bootstrap interval excludes 1 and Mann–Whitney p < 0.05.

| what | result |
| --- | --- |
| CPU, matmul 1024 – 4096 and six networks (compute-bound), 32 and 64 threads, 101 interleaved cycles | no difference, 18 of 18 |
| CPU, six shapes × two float faces at 64 threads, 201 cycles | no difference, 12 of 12 |
| CPU, the same at 1 thread | no difference, 8 of 12; gather 1.19× and 1.20× faster; sum (fma) 0.98×; FIR (conf) 1.002× |
| CPU, competitors' unchanged legs across the two protocol runs (the null) | 82 of 87 no difference |
| CPU, process start | 0.995× [0.988, 1.005] |
| **gather at 1 thread, by padding** | base 0.622 ms, base + 32 bytes 0.519; now 0.525, now + 32 bytes 0.621: the time follows where the code lands (mod 64: 16 fast, 48 slow), not the runtime. With `-falign-loops=64`: 0.521 in all four |
| GPU small bundle, quiet (43 programs) | same-arm controls 86 of 86 null; between arms 37 null, median 1.000; four verdicts within 2 %; `pt_attn_2048_64` 1.116×, `pt_pj_m16_n2048_k7168` 1.130× (both under 0.1 ms) |
| GPU small bundle, first run; model-scale bundle (96 programs) | **not evidence**: builds ran beside them; 43 of 86 and 144 of 192 same-arm comparisons "differ". Medians 1.011 and 1.001 |

Against the other languages (CPU, now, the protocols' own tables): unchanged from 12-04 in kind — ahead of C++, NumPy
and Mojo on FIR, conv2d, saxpy, transpose at the whole machine; behind Mojo's pinned matmul (0.49× – 0.92×) except
the 4-layer width-2048 network (1.04×); sum behind Mojo (0.81×).

## 5. Live handoff state

| Type | Handle / location | State | Inspect / resume | Stop / cleanup |
| --- | --- | --- | --- | --- |
| branch | `machine-graph-map-bridge` (from `a7400eaf`) | one commit, pushed; a pull request into `main` open | `git status -sb`, `gh pr view --repo LessComplexity/mapal` | merge is the user's |
| branch | `main` (local) | `a7400eaf`, one commit ahead of `origin/main`; that commit is in the pull request | `git log --oneline origin/main..main` | fast-forward after the merge |
| process | none | — | `pgrep -af 'cargo\|nextest\|box_run'` | — |
| build dirs | `target/base-tree` (the base as files; its `target` → `target/base-emit/target`), `target/place-laws`, `target/machine-graph-ab/{now,base}/{bS,bM}` (bundles) | on disk, several GB | `du -sh target/base-tree target/base-emit target/machine-graph-ab target/place-laws` | `rm -rf` each when not needed |
| raw output | `.claude/raw-evidence/local-rtx-5080/machine-graph-ab/` | local, **not archived** | `ls` | `benches/gpu/archive_raw.sh` (a public upload: the user's call) |
| scripts | `.claude/sprints/machine-graph-ab/` (`stage1.sh`, `cpu_ab_more.sh`, `gpu_quiet.sh`, `stage2.sh` — written, **never run** —, `identity.py`, `compare_gpu.py`, `compare_pair.py`, `evidence_doc.py`, `paper-html/to_html.py`) | untracked working files | — | — |
| OpenSpec | `machine-graph-map-laws` 14 / 14, `ir-map-bridge` 10 / 10 | complete, archived with the commit (`openspec/changes/archive/2026-12-06-*`) | `openspec list --json` | — |
| TeX engine | `/tmp/claude-1000/s/979931303280/scratchpad/tectonic-dl/tectonic` (downloaded, never run) | tmpfs: gone on reboot | — | — |
| installed CLI | `~/.local/bin/mapal` + `libmapal_rt.a` | the build of the earlier 12-05 session | `mapal --version` | reinstall both together after the commit |
| machine | Threadripper 9970X + RTX 5080 | idle | `sensors \| grep Tctl` | — |

## 6. In-flight changes (OpenSpec)

| Change | Tasks | Status | Next |
| --- | --- | --- | --- |
| `machine-graph-map-laws` | 14 / 14 | complete | archived 12-06 |
| `ir-map-bridge` | 10 / 10 | complete | archived 12-06 |
| `mojo-gap-backlog` | 2 / 22 | queued performance work | — |
| `value-gate-past-the-range` | 26 / 28 | open: the GPU validation run | — |
| `language-guards-labels` | 25 / 26 | open: the user's decisions | — |
| `clock-order`, `mojo-gap-fixes`, `mojo-competitor-legs` | 20 / 21, 7 / 9, 16 / 17 | — | archive |

## 7. Open items

| Priority | Item | Reference | Next action | Done when |
| --- | --- | --- | --- | --- |
| P0 | The pull request | `gh pr view --repo LessComplexity/mapal` | watch CI (macOS has an open intermittent test: `mapal-cli` `examples` `test_judges_the_replayable_faces`); the user merges | merged; local `main` fast-forwarded |
| P0 | The user reads the `CLAUDE.md` edits | `git diff CLAUDE.md` | accept or revert | decided |
| P0 | Build `paper.tex` with a real TeX engine | `docs/papers/map-onto-the-machine-graph/README.md` | `tectonic paper.tex` or `pdflatex` twice; fix what it reports | a typeset PDF replaces the reading copy |
| P0 | Five decisions the drift map asks for | `docs/drift-map.md` "Suggested order" 1 | the backend contract (D1.1), general-purpose features off M5 (D5.13 / D5.14), the bound's accumulator term (D2.1), hints (D4.1), the CUDA C++ crate and WASM (D6.3 / D6.5) | an ADR or a line each |
| P1 | **Loop alignment** | `machine-graph-ab.md` §4; `backend-llvm/STATUS.md` | the evidence pass for aligning hot loops to the cache line: intent, realized (addresses), breadth (code size, every shape, the device programs' host loops), then decide | adopted or rejected with evidence |
| P1 | A map a decision can read | `docs/components/place/ARCHITECTURE.md` §6; ADR-0055 D5.3 | candidates and the one evaluator over a `Map`; `Schedule` → `Map`; then one site class decided by the map | a rule flag retired |
| P1 | The constructor's limits | `ARCHITECTURE.md` §6 | free a stay when its last reader ends (time-aware room); stop a value at the hop its reader takes it; a host executor on a GPU machine (the host and the device as one graph) | each tested |
| P1 | CPU calibration | `Machine::rows` of the detected host (the marked rows) | measure RAM size and bandwidth, cache keeps and latencies, FMA latency; the host link both ways on a GPU | the machine's facts are measured |
| P1 | Residence against two cache sizes | drift map D2.4 | an A/B of the nominal-L2 readers on the measured keep | one capacity, with evidence |
| P1 | IR facts found short by `flow_plan` | `docs/components/ir/STATUS.md` | `access_plan` does not give every read through views; `residence_plan.bytes` is 0 for arrays of tuples and of arrays; `guard_plan` gives an arm in a loop body work written outside the loop (169 cases the plan keeps where written) | each fixed in its fact |
| P2 | The model-scale GPU bundle on a quiet machine | `machine-graph-ab.md` §5.3 | `gpu_quiet.sh` with `bM` (3 h) if a number is wanted | same-arm controls null |
| P2 | Every competitor leg re-timed on the GPU | `.claude/sprints/machine-graph-ab/stage2.sh` | run it alone (2 h 15 min) if the published matrix is to be refreshed | — |
| P2 | Tiny host-bound GPU programs are bimodal run to run | `machine-graph-ab.md` §5.4 | nine programs under 0.1 ms move 5 – 28 % between passes of one binary on a quiet machine | explained or dropped from verdicts |
| P2 | Everything open in the previous log's §7 | the previous log | — | — |
| P3 | `tests/search.rs` of `mapal-place` takes 12 – 26 minutes in a debug build; `graphify` update; gbrain capture (no brain) | — | — | — |

## 8. Architecture and model changes

- **New component in the docs: `place`** — the machine graph, the map, its five laws, and the bridge (§5 of its
  model). The ADR-0050 evaluator and search are unchanged and not yet connected to maps.
- **`machine_of` is total**; a GPU machine graph has both directions of the host link.
- **New IR fact `flow_plan`**; `residence_plan` names no level.
- **New port** `mapal_rt::host_topology` → `TargetProfile::host`.
- **The IR spec** §8.6 states the map as a functor and naturality over rewrites; the paper has the proofs. Two
  sentences of ADR-0055 are too strong as written, and the paper says so: cost is subadditive under composition,
  not additive; naturality holds for what is computed, not for maps or cost.

## 9. Docs reconciled

`docs/components/place/{ARCHITECTURE,IMPLEMENTATION,STATUS}.md`, `reviews/review-machine-graph-map-laws.md`;
`docs/components/{ir,runtime,backend-llvm}/{IMPLEMENTATION,STATUS}.md`; `docs/STATUS.md`, `docs/IMPLEMENTATION.md`;
`docs/architecture/map.json`, `docs/architecture-map.{md,html}`; `docs/drift-map.md`; `docs/spec/category-ir.md`;
`docs/spec/mapal-as-implemented.md`; `docs/target-specific.md`; `docs/decisions/ADR-0055-…`; `CLAUDE.md`;
`benches/results/evidence/local-rtx-5080/machine-graph-ab.md`; `docs/papers/map-onto-the-machine-graph/`.
Not written: a §4.5 review file for the bridge (the Opus agent's findings are in `place/STATUS.md` and
`IMPLEMENTATION.md`).

## 10. Drift check

`drift-check.sh` before staging: 55 dead / 914 refs, every dead row a path to a new file that exists and was not
yet tracked (checked one by one). With the files staged for the commit: 0 dead.

## 11. Files changed

42 tracked files modified (+692 / −226). New: `crates/mapal-place/src/{graph.rs, graph/, map.rs, map/}`,
`crates/mapal-place/tests/{graph.rs, graph_props.rs, gen/, laws.rs, laws/}`, `crates/mapal-ir/src/flow_plan.rs`,
`crates/mapal-rewrite/tests/{flow_plan.rs, flow_plan/}`,
`crates/backends/llvm/src/place/{machine_cpu.rs, residence.rs, flow.rs, tests_cpu.rs}`,
`crates/backends/llvm/tests/map_bridge.rs`, `crates/mapal-rt/src/{host.rs, host_tests.rs}`,
`docs/components/place/`, `docs/papers/`, `openspec/changes/{machine-graph-map-laws, ir-map-bridge}/`,
`benches/results/evidence/local-rtx-5080/machine-graph-ab.md`, this log.

## 12. Incidents and lessons

- **"No emitted text changed" was claimed on too little.** The first identity check covered the GPU suite's 35
  programs, and `suite_diff.py --base HEAD` cannot see an uncommitted runtime change (both sides take the working
  tree's runtime stamp). The runtime archive had changed; the rule says time both arms. Check every committed
  program on every target, and diff the runtime by hand.
- **Builds beside a timed run interfere, even on other cores with the GPU hidden.** Load 48, 77 °C, 70-minute passes
  against 47; half the same-arm comparisons "differed". The base / now / now / base order is what showed it. The
  small bundle was re-run alone (86 of 86 controls null); the model-scale bundle stays not-evidence.
- **A repeatable difference with identical code is layout until shown otherwise.** Gather at one thread was 17 –
  20 % faster in the new binary in every run. Padding the program's code by 32 bytes swaps which arm is fast. It
  would have been reported as an improvement.
- **A model written before the code is a hypothesis**: the laws' first wording was wrong in four places, the
  bridge's in five; coders told to "show the smallest example and not bend the test" found most.
- **The reference placer hid a bug from its own tests**: at the default seed it put everything on one core, so the
  missing clock fences only showed at other seeds.
- **Swapping a workflow's tail mid-run**: wait for the stage boundary in the journal, stop, resume with the edited
  script; finished agents return from cache.
- `$W` does not word-split in zsh (nor does a `CF="-O3 …"`): capped and multi-flag commands go through `bash -c`.
- Running a freshly downloaded executable (a TeX engine) was refused by the permission classifier; the PDF was
  rendered through the installed browser instead, and said to be a reading copy.

## 13. How to resume

```bash
cd /mnt/data/Personal/mapal
git status -sb && git log -1 --format='%h %s'
# every build / test: a hard cap, one heavy command at a time, through bash
bash -c 'L="systemd-run --user --scope -q -p MemoryMax=16G -p CPUQuota=600% -- nice -n 19 env CARGO_TARGET_DIR=target/place-laws CARGO_BUILD_JOBS=6 RUST_TEST_THREADS=6"; $L cargo test -p mapal-place --lib --test graph --test graph_props --test laws'
bash -c 'W="systemd-run --user --scope -q -p MemoryMax=48G -p CPUQuota=1400% -p AllowedCPUs=8-15,40-47 -- nice -n 19 env CARGO_BUILD_JOBS=14 RUST_TEST_THREADS=14"; $W cargo nextest run --workspace --release --profile quick --no-fail-fast'   # 2,215 passed 2026-12-06
python3 docs/tools/archmap.py --check && python3 docs/tools/guide.py --check && bash scripts/check_file_size.sh && python3 scripts/slow_tests.py --check
# the map of a program, printed (host and rtx-5080)
bash -c 'W="systemd-run --user --scope -q -p CPUQuota=800% -- nice -n 19"; $W cargo nextest run --release --profile quick -p mapal-backend-llvm --test map_bridge the_map_of_fir --no-capture'
# emitted text against a base (every committed program, three targets); the base tree is target/base-tree
python3 .claude/sprints/machine-graph-ab/identity.py target/base-tree/target/release/examples/emit target/release/examples/emit /tmp/identity.tsv
# timing: NOTHING else running. CPU arms interleaved; GPU small bundle base/now/now/base; then the document
bash .claude/sprints/machine-graph-ab/cpu_ab_more.sh
bash .claude/sprints/machine-graph-ab/gpu_quiet.sh
python3 .claude/sprints/machine-graph-ab/evidence_doc.py
# the paper
cd docs/papers/map-onto-the-machine-graph && tectonic paper.tex        # or pdflatex twice; never compiled yet
# the pull request and its CI
gh pr view --repo LessComplexity/mapal && gh pr checks --repo LessComplexity/mapal
# committing here: identity Sapir Shemer <lesscomplexity@gmail.com>; never `git add -A` (.claude/ is not ignored)
```

Next `start`: read this log, run the first three commands, open `docs/components/place/ARCHITECTURE.md` §5 – §6 and
`benches/results/evidence/local-rtx-5080/machine-graph-ab.md`.
