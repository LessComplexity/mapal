# Tasks

- [x] 1 Phase 1 — diagnose every end-check regression row (`benches/results/evidence/local-rtx-5080/endcheck-regressions.md`)
  - [x] 1.1 attribute each row's text change to a rung (emission with each of the 18 new rungs OFF vs the before
        bundle; all OFF equals the before kernels): `distinct-price`, `stream-regs`, `unsigned-div` (generators only)
  - [x] 1.2 same-session ABBA re-time of the before and after bundles (value gates first): pj_m128_tf32, pj_m1, b8 null
  - [x] 1.3 tuned-pick rows: re-time with the picks swapped (pj_m16, b1 bf16 / bf16kv: equal to before with before's
        picks); the shipped confirmation repeated 30× (2 false reverts on a 7–9 % pick)
  - [x] 1.4 rung rows: ON / OFF A/B through `suite_diff.py`'s arms (`model_scale_run.sh`, PROBE_REPS 30): only
        b32_l2048_f8w loses (`distinct-price` 0.975); L8192 control 1.028
  - [x] 1.5 PTX / SASS / `ptxas -v` of both arms; CUPTI per-kernel for the stream vs split at L2048 / L8192 and the
        bf16w residual
  - [x] 1.6 report with table + citations; raw under `.claude/raw-evidence/local-rtx-5080/endcheck-regressions/`
- [x] 2 Phase 2 — fixes per class
  - [x] 2.1 confirmation step: a paired interval rule instead of 3 pairs + median (`confirm_pick.py` + `paired.py`:
        pairs from 6 to 21 until the exact signed-rank interval of the log ratios lies below 1 (keep), above it or
        inside 1 ± 0.5 % (revert)); replayed on the 150 measured pj_m16 pairs (a null pick kept 39 % → 6 %, a 3 %
        loss 15 % → 0.1 %, a 0.5 % win 3 % → 84 %); test_harness tests
  - [x] 2.1b the trial's 3 % margin: a trial that kept candidate 0 is challenged in its program by the candidate it
        timed ≥ 1 % faster (`CONFIRM_SCREEN`), decided by the same interval; test_harness test
  - [x] 2.2a the stream's L2048 loss measured: three lengths (L1024–L8192) + `%globaltimer` phase timing per block —
        no L-independent term: a per-SM share of the saturated DRAM, the 4 SMs carrying 4 of 256 blocks ending 46 µs
        after the 80 carrying 3, their last quarter alone at the compute pace
  - [x] 2.2b `sm-share` rung (`rules::sm_share_ns`, `stream_ns`): the busiest SMs' tail priced; OFF arm; replay unit
        test; property test over drawn decode attention (`flash_attention/sm_share.rs`)
  - [x] 2.2c found on the way: `unit_plan`'s panel batch ignored a plain column operand moving with the row (one query
        a KV head: `b = 2` stream blocks printed the last heads wrong) — fixed in `mapal-ir`, tested on drawn decode
  - [x] 2.2d A/B of `sm-share` (suite_diff: 8 programs move) ABBA with the split arms (b32 rows 1.014–1.038 at
        candidate 0, kvn null; f8w L2048 now 1.014 faster than the split); replay lines; `distinct-price` `mixed` → `on`
  - [x] 2.3 end-check protocol: rules arms beside tuned arms (`mojo_delta.py`: before ÷ after at `rules`); a slower
        row's bundles re-timed in one session (its docstring); the paired ABBA ratio beside `stats.py`'s (`stats.py
        --arms A B`); live repeats of the new confirmation (pj_m16 10 / 10, b1 bf16 6 / 6 kept)
  - [x] 2.4 full suite once (safety net: 35 / 35 gates pass, the challenge line fixed for evidence.py); workspace tests
        (187 binaries, 1899 tests pass); report before / after per row
- [x] 3 Review findings (verified one by one; the report's phase 2 sections updated)
  - [x] 3.1 the L sweep re-run in one session with every file kept (`phase2/lsweep2/s1`: CUPTI per launch with its
        spread and modes, untraced wall times); the old directory's overwritten `on` traces recorded
        (`lsweep/PROVENANCE.txt`); the L8192 open item restated per session
  - [x] 3.2 the confirmation simulation re-run at the shipped parameters and saved (`sim.py` takes them as arguments,
        `sim-8-24-0.99.txt`); the table filled from that one run
  - [x] 3.3 the margin's revert before the keep (a gain under 0.5 % reverts); test_harness case
  - [x] 3.4 the b1 rows' second sites run live (d2afb's challenger, bf16kv's 9f66 / 16a5); a per-process GPU state
        found (one kernel 15.6 % slower in about half the processes) and recorded open with its evidence
  - [x] 3.5 the property test over the generator's attention forms too, every moved geometry's values checked at
        interpreter size (7 of 7), prices without clang (`MAPAL_REQUIRE_CLANG` fails a missing one)
  - [x] 3.6 `intent.py` `sm-share` (a priced tail is the launched grid's; `smtail=` on the flow line, `evidence.py`)
  - [x] 3.7 the harness-only tuning labelled (`matrix.py`, `mojo_delta.py`, `confirm_pick.py`)
  - [x] 3.8 each look at 99 % over 8–24 pairs (a null kept ≤ 2.2 %)
  - [x] 3.9 `sm-share` only where the DRAM-resident bytes bind (137 stems: same text)
  - [x] 3.10 the split's tile kernels' tail tried in two forms, not landed (48 tables move; the P·V member priced at a
        grid the realization does not launch); recorded open
  - [x] 3.11 the panel fix tested as a query of the fact (`mapal-rewrite/tests/stream_plan.rs`; fails on the
        snapshot's `unit.rs`)
