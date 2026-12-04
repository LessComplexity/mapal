# Tasks

- [x] 1 Reproduce the six failures (`python3 benches/gpu/test_harness.py`; the search test needs the release emitter)
- [x] 2 K test: check every timed program (`changed.programs`), leaving out the `_xabs` / `_tfsrc` sources
- [x] 3 Rental-wrapper test: a stub CLI with and without `--profile`; the `--help` probe is not a call; mutation-checked both ways
- [x] 4 Retention test: match on single-spaced (formatted) text; mutation-checked (immutable inputs moved into the loop fail it)
- [x] 5 Search test: the shipped split read from the emitter's plan record; `pt_ew_2048` as the program no knob reaches; every built arm timed by the stub run
- [x] 6 `python3 benches/gpu/test_harness.py`: 34 tests OK, none skipped
- [x] 7 Review: bundle.sh builds no `_xabs` / `_tfsrc` source; box_run.sh and preflight.py skip an `_xabs` object; tests for each, mutation-checked
- [x] 8 `python3 benches/gpu/test_harness.py`: 36 tests OK, none skipped
