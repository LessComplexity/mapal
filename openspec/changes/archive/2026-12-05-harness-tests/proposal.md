# Harness tests: six stale failures in benches/gpu/test_harness.py

## Why

`python3 benches/gpu/test_harness.py` fails six checks, the same way with HEAD's harness files. Each was checked
against the rule it encodes before any change. All six are stale tests: the harness and the compiler are right.

| test | cause (commit) | evidence |
| --- | --- | --- |
| `DefaultFaceBoundTests.test_every_timed_program_has_k_over_its_longest_fold` | `b23add65` added the projections' `_xabs` magnitude oracles. The test globbed every `pt_*.mapal`, oracles included | an `_xabs` program runs on the exact face only, to make `<stem>_xabs.expect` (bundle.sh, integrated_bundle.sh, box_run.sh `xabsref`). box_run.sh and value_gate.py read only `tiles/<stem>.kmax` of the timed stem. changed.py's program set already leaves out `_xabs` / `_tfsrc` |
| `HarnessTests.test_wrapper_retrieves_then_cleans_up_on_success_and_failure` (3 subtests) | `1c893609`: `--profile itur` is passed only where `vastai --help` lists `--profile` (vastai 1.11 has none) | the stub answered `--help` with exit 99 and no `--profile`, so no call carried the profile (0 vs 7). Its `--help` probe was also logged as a rental call |
| `RuntimeProgramTests.test_request_clock_and_retention_placement` | `f8fd9e66`: the generator formats what it writes (`mapal fmt`, CLAUDE.md "format generated source too") | a map body now spans several lines, so the one-line regexes found no immutable input (`[] is not true : pt_rt_indep_1024`) |
| `MeasureTests.test_search_plan_and_pick_on_a_stub_table` | the fixture hard-coded two outputs of the geometry rules | (a) `pt_rowsum_2048`'s 2048³ tile is now one wave at `raster=1` on rtx-4090, so the measurement override `--splitk=2` reaches it (combine_plan.rs: a forced count applies where it divides the panels). (b) fill-wave now ships S=64 on `mm_16x2048x7168` (was S=4), so `splitk=4` is a build arm the stub run never timed |

## What changes

- `changed.py programs(out)`: the single definition of the bench programs in a gen_tiles.py output directory,
  without the oracle sources. `tiles()` uses it, and so does the K test, which checks every timed program
  (211 `pt_` programs).
- The rental-wrapper test models both CLIs. With profiles, every call carries `itur`. Without profiles (1.11),
  no call is handed `--profile`, and the stub refuses one if it is. The `--help` probe is not counted as a call,
  and `sleep` is stubbed.
- The retention test matches statements on single-spaced text. The assertions are unchanged.
- The search test reads the cell's shipped split from the emitter's own `; mapal.plan … S=` record, and the
  shipped-equal value is in the knob table. `pt_ew_2048` stands in as the program no knob reaches: it has no
  fold, and every row it has drops. The stub box run times every arm the plan builds, so "the same plan builds
  nothing again" still holds.

- Review finding (pre-existing, the same selection in the bundle path): the legacy `bundle.sh` (changed_bundle.sh's
  differential) built every `tiles/*.mapal`, so with no `ONLY` it built and oracled `pt_*_xabs` as programs, and on
  a rebuild into the same directory also its own `<stem>_tfsrc` TF32 twins (`px_*_tfsrc_tfsrc`, …). box_run.sh's
  probe loop (`*.*|*_c|*_x` only) then gated and timed those oracles, and preflight.py, which mirrors it, flagged
  them `no library leg`. Now `bundle.sh keep` drops `_xabs` / `_tfsrc` sources (changed.py `programs`), and
  box_run.sh / preflight.py skip an `_xabs` object an older bundle holds. Tests: `test_bundle.py` (bundle.sh on
  stub tools, first bundle and rebuild), `test_probes_skip_a_magnitude_oracle_built_as_a_program`, and the
  preflight bundle fixture with a `pt_epi_64_xabs` object.

## Not changed

No compiler code. Harness behaviour changes only for the companion sources above. The rules the tests encode are unchanged: K over the longest fold for
every timed program (ADR-0040 D2 / ADR-0049), every rental through the itur account, retained vs regenerated
inputs, and the search driver's drop / alias / build / cached.
