# 2026-12-06 — the merge of the machine-graph work, and why macOS CI loses the runtime archive

Previous log: `2026-12-05-machine-graph-map-laws.md` (written before its own commit, so it does not hold what
follows). This log is short; read the previous one for the work itself.

## 0. Continuation brief

**Current state.** The machine graph, the map's laws and the IR → map bridge are on `main`: commit `e0894df3`, pull
request #2, merged as `fbd14f4a` on 2026-12-06 at the user's word ("ok good commit, push & pr into main", then "merge
it when ci is green"). The pull request's CI was green on all four checks. The topic branch
`machine-graph-map-bridge` is deleted (remote and local, at the user's word). Local `main` = `origin/main`.

**The CI run on `main` after the merge is red on macOS** (run 47607534073): 2 of 2,209 tests failed, both with
`ld: library '…/target/debug/libmapal_rt.a' not found`. The same tree passed macOS 20 minutes earlier on the pull
request. Cause and fix: §2. The fix is in this log's commit.

**Next step.** As in the previous log: a placer that chooses (ADR-0055 D5.3), the loop-alignment evidence pass.

## 1. What happened

1. Commit `e0894df3` on branch `machine-graph-map-bridge` (from `a7400eaf`), pushed; pull request #2 into `main`.
   CI: checks, the CUDA build, Ubuntu tests (21 min 47 s) and macOS tests (23 min 21 s) all passed.
2. Merged with a merge commit, pinned to the head CI had checked: `fbd14f4a`. Local `main` fast-forwarded.
3. The merge started CI on `main` and a Pages build. Pages: success. CI: macOS failed, the other three passed.
4. The branch was deleted on the remote and locally.

## 2. The macOS failure: a test's linker finds the runtime archive gone

`mapal-backend-llvm` `differential` `effect_arms::differential_statement_guard_probes` (generated program 25 of 36)
and `top_level` `generated_top_level_programs_on_native_and_emulated_device` (24 of 48) failed with

```
ld: library '/Users/runner/work/mapal/mapal/crates/backends/llvm/../../../target/debug/libmapal_rt.a' not found
```

Every harness that links a program first runs `cargo build -p mapal-rt` and then links against the uplifted
`target/debug/libmapal_rt.a`. Under nextest each test is a process, so that build runs once per test; each run puts
the uplifted name in place again, and on the macOS runner another test's linker can look while the name is absent.
The comment in the harness ("serialize … so parallel test binaries don't race") was true only inside one process.
This is very likely also the earlier intermittent macOS failure (`mapal test examples/fir.mapal` exiting 1 with an
empty stdout on 2026-12-05), whose cause was not in that log.

**Not reproduced on Linux**: 9.2 million looks at the name beside 40 builds, 0 misses. The macOS log is the evidence.

**Fix** (`crates/mapal-rt/tests/common/rt_archive.rs`, included by path from the eight harnesses that link:
`mapal-backend-llvm` `differential/harness.rs`, `emu/mod.rs`, `perf_baseline.rs`; `mapal-backend-cuda`
`differential/harness.rs`; `mapal-cli` `examples.rs`, `read.rs`, `hoisted_zero.rs`, `size_generics.rs`): link against a
second name of the same file under `target/debug/mapal-rt-stable/`, keyed by the archive's length and build time,
made once per build with a rename (so it appears whole), after two looks a moment apart agree, waiting while the
uplifted name is absent. No build removes that name. Test code only; nothing a program runs changes.

Whether it cures macOS shows only on CI: the first runs on `main` after this commit are the check.

## 3. Tests

| Check | Result |
| --- | --- |
| `cargo nextest run --release --profile quick -p mapal-cli -p mapal-backend-cuda -p mapal-backend-llvm -p mapal-rt` (capped) | 780 passed, 1 failed: `mapal-rt` `pin_task` `default_homes_partition_cores_across_programs` |
| that test alone, three times; the whole `mapal-rt` crate six times | passes every time |
| `cargo fmt --all --check`; `scripts/check_file_size.sh` | clean |

## 4. Open

| Priority | Item | Next action |
| --- | --- | --- |
| P0 | macOS CI on `main` | watch the first runs after this commit; if the archive still goes missing, the name being removed is not the whole cause |
| P1 | `mapal-rt` `pin_task` `default_homes_partition_cores_across_programs` is still intermittent under a loaded machine | the change of 2026-12-05 (poll to a deadline instead of a fixed sleep) did not cure it: it failed once in a four-crate parallel run and passes alone. Its message was not captured; capture it (`--no-capture` under load) before changing it again |
| — | everything in the previous log's §7 | unchanged |

## 5. Lessons

- A check that passed on a pull request can fail on the merge of the same tree: an intermittent failure needs its
  cause found, not a re-run. The failing tests here had nothing to do with the change they followed.
- The earlier log said the runtime test's flake was fixed by polling. It was reduced, not shown fixed.
