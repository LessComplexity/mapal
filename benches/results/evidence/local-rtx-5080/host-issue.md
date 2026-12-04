# Host issue as a priced resource — gap-fix step 3 (2026-11-29)

Step 3 of the Mojo gap fixes ([`mojo-gaps.md`](mojo-gaps.md), root cause 3: a launch's host issue is not a priced
resource). Raw output: `.claude/raw-evidence/local-rtx-5080/host-issue/` (not in git). Tables:
[`host-issue/`](host-issue/).

The step loops (causal, prefill, gen) were host-bound after step 2: 7 launches a trip at the calibrated 1.69 µs of
host issue each (`issue_ns`) is 11.8 µs a trip, about the trip's whole time. A device fix alone stopped there. The fix
that moves them is to issue fewer launches. The trip's softmax `max → exp → Σ` ran as three launches (two one-block
whole-fold units and a 4-block cell) because a flow unit took no cell that reads a number: the cell `p` reads the
loop counter `t` and the device-made `mx`. The step lets such a cell join a unit and lets a whole fold reading a
member grow the unit, so the three become one block. The trip is 5 launches, and the time saved is the two launches'
host issue, as the price predicts (below).

## What changed

- **Rung `unit-numbers`** (default on; OFF `--gpu-off=unit-numbers`). `flow_units` admits a cell map that reads
  numbers (`Cell::uniform`), except a range cell and a trap-checking one (`func/flow/units.rs`). In `unit_of`, each
  number capture of a member cell comes from one of three places (`unit_number`):
  - a member's per-row value: a whole fold of the same one-row unit (`mx` for `p`, `den` for a consumer);
  - the one-element buffer of a device whole fold made before the launch (`Cell::dev`, a `Gmem` operand loaded at
    element 0);
  - a host number made before the launch (in the region, the loop's decide part, or straight-line; or a constant).
    This one becomes a by-value launch argument: `Unit::args`, `USrc::Arg`, `i64 %a<j>` after the operands,
    converted with `uniform_to_i64` / `uniform_from_i64` as the cell kernels already do.
  A unit grows through whole-fold readers too (`fold_readers`: a `Fold` reading a member through its capture
  product). A whole fold's member is one value a row of a one-row unit (`w = 1`). Row-block and stream groups refuse
  number-reading cells (`numbers`): their kernels take none yet. The member body takes each number by value. Only the
  array captures read from members become one-cell buffers. The unit line carries `args=`, and its plan line carries
  `rungs_on=…,unit-numbers`.
- **Fact (mapal-ir): a whole fold's footprint.** `footprint_plan` read every capture of a `Fold` as `Whole`. A
  whole-fold site (`whole_fold`) now reads its captured array at the site's affine cells: `Affine { w: 1, base, cq: 0,
  cr: 0, taps: [ck × k] }`. Its other captures stay `Whole`. This is the edge `unit_of` checks before a whole fold
  joins its producer cell's unit. The query is stored on the graph as before, and no backend re-derives it. It is
  tested by `mapal-rewrite/tests/whole_fold_footprint.rs`: a strided fold, a product fold that is no site, and the
  folds of 32 generated step loops, each checked against its site and its rectangle.
- **Rung `host-issue`** (default on: a price; OFF `--gpu-off=host-issue`). Two launch decisions priced only a
  launch's device boundary. They now price it with `DeviceCost::host_launch_ns(boundary, prev)`, the longer of the
  boundary and the host's issue that the op before it leaves uncovered: `max(boundary, issue_ns − prev)`, the same
  model as `op_ns` (D2), which `site_ns`, the unit cost and the stream choice already read.
  - **Sliced unit's phases as launches** (`row_slices`): each later phase's launch is priced behind a phase's share
    of the work, not at `launch_at` alone. This is set against one cooperative launch and against one block a row.
  - **Retained row's split** (`rules::row_split_pays`, now with `issue`): the zero pass is priced behind an op that
    hides none of its issue, and the split's own launch behind the zero pass's `zero_ns`. Before, both were `2 ×
    dep_launch_ns`.
  The persistent chain (`calls`) and the cost check of flow / row-block units already priced issue, so they are
  unchanged (the refuted mojo-gaps claim).

The `DRAM_PER_SM` gate on `row-split` stays, AND'ed before the price. Removing it would leave the RTX 3090, which has
no measured `issue_ns`, priced at its device boundaries alone. That price takes the split, which lost there (replay
line 129). Converting the gate is open until that part's host issue is measured.

## Intent, before measuring (`benches/gpu/intent.py`)

| rung | applies on | ON intent | OFF intent |
| --- | --- | --- | --- |
| `unit-numbers` | `plan.kind == 'flow' and flow.n_args > 0` | each host number a by-value parameter (`flow.ll_args == flow.n_args`); the unit holds a cell beside its folds; bodies inlined (`ptx.call == 0`); no spill | `flow.n_args == 0` |
| `flow` (amended) | every unit | `ptx.params == n_store + n_gmem + zero_params + launches + n_args`, `ll_args == n_args` | — |
| `host-issue` | — | a price, no kernel of its own: the arm diff is the decision | — |

Data movement: the step loops move nothing between host and device a trip, before or after (`mapal.move ... h2d=0
d2h=0`). `p` is stored because `o` reads it outside the unit, and `den` because the nest cell `o` reads its buffer.
`mx` is kept in a register and never stored. Before, it was a 4-byte store and reload.

## Realized (`host-issue/evidence-ab-unit-numbers.tsv`, PTX / SASS / ptxas of the bundle)

The causal / gen / prefill unit is `mapal_tile_5c893a9861fd36cc` (prefill's is `0d508dec`):

| | realized | status |
| --- | --- | --- |
| members | `mx:rowfold:1x1; p:cell:1x1024; den:rowfold:1x1`, keep `mx:reg`, store `p; den`, gmem `s`, args `t` | ok |
| parameters | PTX 4 (`p`, `den`, `s`, `t`): 3 pointers + 1 `i64 %a0` (`flow.ll_args = n_args = 1`) | ok |
| body | 2 `ld.global` (`s` for the max and in `p`), 2 `st.global` (`p`, `den`), 3 `bar.sync` (two trees + the on-chip row), 1 `ex2`, `ptx.call = 0` | ok |
| ptxas | 23 registers, 6144 B dynamic shared memory, no spill, one 256-thread block | ok |
| OFF arm | `mx` / `den` 1-member units (`fb1a0c72`, `66b8207e`, 16 registers, 1024 B), `p` its own 4-block cell (`93195375`); `flow.n_args = 0` | ok |

Every other MISMATCH in the table (`kmajor-a`, `full-tile`, `grid-share`, `nest-cell`, `flow-host:off`) predates this
step. Each is in step 2's evidence on the same kernels and is equal on both arms.

## A/B (round 3: the bench lock held, CPUs 0-7 idle; PROBE_REPS 30, ABBA, value gates pass)

| row | launches a run ON / OFF | OFF/ON [95 %] | p | null/ON [95 %] |
| --- | --- | --- | ---: | --- |
| pt_causal_1024_256 | 5122 / 7170 | 1.394 [1.370, 1.417] | 2.9e-11 | 1.001 [0.982, 1.024] |
| pt_gen_1024_512_256 | 2568 / 3594 | 1.403 [1.378, 1.429] | 2.9e-11 | 1.004 [0.985, 1.031] |
| pt_prefill_1024_512_256 | 2569 / 3593 | 1.381 [1.358, 1.396] | 2.9e-11 | 1.006 [0.985, 1.019] |

The c1 (no tables) and rules arms are null against ON on all three rows (0.995–1.009, every interval spans 1). Two
earlier rounds ran without the bench lock (`gpu_run.sh` does not take it). In round 1, from rep 18 on, every arm ran
2× slow while another agent's timed processes held CPUs 0-7, so it is discarded. Round 2 was noisy but had the same
sign: OFF/ON 1.39 / 1.40 / 1.47. All three are in `host-issue/ab.md`. Round 3 ran from a script that holds the lock
and waits for idle CPUs (`timed.sh` in the raw dir).

**The explanation.** The win is the two launches' host issue. Predicted: 2 × 1.69 µs × the trips, which is
3.46 ms (causal, 1024 trips) and 1.73 ms (gen and prefill, 512 trips). Measured: 3.42, 1.77 and 1.70 ms. ON's causal
trip is 8.47 µs, against the host floor of 5 × 1.69 = 8.45 µs. CUPTI (`host-issue/ktrace-causal-*.sum`): the unit runs
1.69 µs against 1.25 + 0.84 + 1.21 µs for `mx`, `p` and `den`, so the device saves 1.61 µs a trip as well. Device
busy is 8.90 against 10.52 µs a trip traced, and the device-idle total is 1.80 against 4.74 ms. The trip is
host-issue-bound on both arms. The device saving shows only where the host is not the floor.

## Against hand Mojo (same session; `comp_run.sh`, MOJO_LEGS=all, 30 reps)

| row | Mojo ms | Mapal ON ms | ON ÷ Mojo [95 %] | p | OFF ÷ Mojo [95 %] | step 2 (before) |
| --- | ---: | ---: | --- | ---: | --- | --- |
| causal_1024_256 | 8.047 | 8.675 | 1.078 [1.065, 1.091] | 2.9e-11 | 1.503 [1.488, 1.522] | 1.467 |
| gen_1024_512_256 | 4.396 | 4.392 | 0.999 [0.987, 1.014] | 0.74 (no clear difference) | 1.402 [1.386, 1.421] | 1.365 |
| prefill_1024_512_256 | 4.393 | 4.462 | 1.016 [1.008, 1.032] | 7.5e-06 | 1.403 [1.395, 1.414] | 1.381 |
| decode_1024_256 | 6.175 | 6.824 | 1.105 [1.096, 1.112] (the safety-net session; its text is identical on both arms) | 2.9e-11 | — | 1.114 |

A second same-session measurement, the full suite's ON followed by the four Mojo legs (`host-issue/mojo.md`): causal
1.057 [1.048, 1.063], gen 1.020 [1.004, 1.036], prefill 1.060 [1.028, 1.139] (that session's prefill null arm spread
0.93–1.13), decode 1.105 [1.096, 1.112].

## Safety net (the full suite, `gpu_bundle.sh` + `gpu_run.sh` under the bench lock, `host-issue/suite-vs-fill-along-k.txt`)

All 35 value gates pass. Against step 2's suite run, causal, gen and prefill are faster (1.43 / 1.35 / 1.35), and so
is decode (1.024: identical text, a session shift). Seven rows are slower: fir 0.875, conv 0.898, pj_m16_n2048 0.909,
mlp_512 0.946, ewconvew 0.951, smlp 0.976, and the tf32 mlp rows 0.997. Their text is the step-2 text apart from the
kernel ids, which hash the arms (the review strips the two new rungs from the kernel-id key, `site_table.rs
launch_key`: the ids are step 2's again). Their null arms, the same PTX as ON, moved by the same amount across the two sessions
(fir 0.904, conv 0.901, pj 0.939, mlp_512 0.935, ewconvew 0.948, smlp 0.983, mlp tf32 0.996). That is the session's
state on 20–40 µs host-bound programs, not this step. The evidence check shows 200 MISMATCH rows against step 2's 199,
with no new class (`host-issue/evidence-suite.tsv`).

## Breadth: what else moves

- Text identity: `gpu_changed.sh` over the timed suite (35 programs and 2 cells × 5 faces). `unit-numbers` moves 3
  programs: causal, prefill and gen. `host-issue` moves none. Over all 137 model-scale stems (the bS / bM bundles: the
  LLM decode and prefill rows, attention, lsm), `unit-numbers` moves the same 3 and `host-issue` none
  (`host-issue/text-identity-*.tsv`, `text-identity-model-scale.txt`). Decode, the lsm rows and the attention rows do
  not move. Decode's only number-reading cell is the x-row range cell, and its reader is a device site, not a unit
  member. lsm's sliced softmax keeps its two phase launches. Priced with the issue, the second phase's launch hides
  most of its issue behind the first phase's work, and sliced is still 3271 against 6054 ns for one block a row.
- `host-issue` on the rented parts (replay, no new run): the RTX 4090's retained 256 × 256 row saves 3.14 µs split.
  The device-only price took the split (2 × 1.44 µs of boundaries). Priced with the issue (2.85 + 1.83 µs), it
  declines. The split lost there by about 2.9 µs a site a step (site-geometry sweep, decode 36.08 against 30.65 ms).
  New replay line `host-issue rtx-4090 A EC on row_bytes=262144`. The 5080's same row: 2.52 µs saved against
  2.59 µs. It was moot already (the `DRAM_PER_SM` gate).
- A decision the step moved on a part not measured here: the A100's persistent chain for causal no longer forms. The
  trip's 7 launches are 5 and the chain no longer pays (with `--gpu-off=unit-numbers`, 6 units at 10.6 against
  12.3 µs). `tests/calls.rs every_part_prices_chains` records it. Unmeasured.

## Proven on unseen programs

- `tests/unit_numbers.rs` covers 48 generated step loops (`testgen::TripUnitProg`, `testgen/trip_units.rs`): rows
  of 32–1024 cells over 2–9 trips; a `max`, `min` or `Σ` reduction; a cell over it reading the counter, guarded `r <=
  t`, by a residue of `r + t`, or plainly; a device number made earlier in the trip, outside the unit; a consumer cell
  or a nested fold; `f32` or `f64`. Values are integers, so every order is exact. Each program checks the interpreter's
  bytes on the exact face, on ON in three emulator modes and on OFF. ON intents: the unit holds `p` with the counter
  as its argument, and it launches fewer than OFF. OFF intent: no unit takes a number. Coverage on the default set:
  programs 48, joined 48, arg 48, device number 20, `den` in the unit 48, consumer in the unit 37, fewer launches 48,
  guarded 36, `f64` 11. A second seed (`MAPAL_TRIPUNIT_SEED=7`) passes too.
- `tests/recurrence.rs`: its `scalar-fold` counter now also counts a device fold's number read inside a unit
  (`units_reading_folds`). Its OFF arm turns `unit-numbers` off too: [55, 13, 11] fired (range, dev fold, batch).
- `rules/tests.rs row_split_prices_host_issue`: for the 4090 and the 5080, the device price takes the split and the
  issue price declines it. For the 3090 (no `issue_ns`), both prices agree.
- `rung_rules_replay`: 186 picked, 84 null, 19 mixed, 22 open (+`host-issue rtx-4090`, +`unit-numbers rtx-5080`).
- `cargo nextest run --profile quick --workspace`: 1741 run, all pass. The slow flow binaries (`generic_fusion`,
  `long_rows`, `row_block`, `rowfold`, `recurrence`, `caching_memory`, `retain_delta`, `flash_attention`, `devmap`,
  `horizontal`, `calls`, `zero_fold`, `k_groups`, `window_tile`, `structure`, `resident`, `epilogue`) all pass, 137
  tests.

## Open

- **Fewer than 5 launches a trip.** The causal / gen / prefill trip is now at its host floor (8.47 against 8.45 µs).
  Further gains need fewer launches. A device fix will not help.
  - The x-row range cell: 0.84 µs on the device plus a launch. Its reader, the retained K / V row pass, could compute
    row t's cells from `o` and `t` at the read, which is what Mojo does. That needs a tile-operand prologue
    (`TileRead`, the open item from step 1) and a fact that the carry's other rows are never read again after the
    first trip.
  - s → unit → o: split-KV attention for one query row, step 2's open item.
  Decode stays at 4 launches for the same reasons.
- `row-split`'s `DRAM_PER_SM` gate can become the price alone once the RTX 3090's `issue_ns` is measured (rental).
- lsm's three launches: the score tile cannot join the row slices (step 2's open item, `row_slices` with a Tile
  member). With the issue priced, the slice rule keeps its two phase launches.
- `gpu_run.sh` does not take the bench lock (only `model_scale_run.sh` and `comp_run.sh` do). Two of this step's
  three rounds overlapped another agent's timed runs. Round 3 was wrapped by hand.
- `archive_raw.sh` uploads to GitHub (no pushes allowed), so the RAW manifest is not appended. Raw output is under
  `.claude/raw-evidence/local-rtx-5080/host-issue/`.

## Adversarial review

Tables: [`host-issue/review-ab.md`](host-issue/review-ab.md), `host-issue/evidence-review-ab-unit-numbers.tsv`. Raw:
`.claude/raw-evidence/local-rtx-5080/host-issue/review-ab-unit-numbers/`, `review-mojo.txt`.

- **Values, other draws.** `unit_numbers_on_generated_programs` passes on seeds 3, 11, 200 (64 programs each) and 9
  besides the step's default and 7. The generator drew one shape only — one row of 32-1024 cells, the counter as the
  only host number, widened inside the cell. A second set, `unit_numbers_on_wider_programs`
  (`testgen::trip_unit_wide_strategy`), draws what the rung admits and the first set never reached: one long row of
  2048-8192 cells (row slices' range: sliced units with a by-value argument drawn on 1-2 of 48), a float the trip
  makes from the counter before the maps (a second argument, `float` / `double`, checked read as one), an element of
  the carried device row read as a number (`o[3]`: a host argument copied back each trip), and multi-row trip states
  (2-8 rows). Values equal the interpreter on both arms, in every emulator mode and on the exact face, on the default
  draw and seed 9. Both unit-numbers tests are listed slow (`.config/slow-tests.txt`; the wider set takes 2-8 min
  under the box's 8 build cores), so `--profile quick` no longer runs them.
- **Reach of the rung (open, not a regression).** A multi-row trip state forms no unit on either arm: its row folds
  `m` / `den` run on the host, `s` and `p` copied back each trip (`d2h=131072` a trip at 64 x 256, `refused=s->p:phase`)
  — on the main tree's emitter too. That is a placement gap (a row fold over a device-made array inside a loop is no
  device candidate), worth more than this step's two launches where it occurs; it needs its own fact.
- **Kernel ids.** The step added two `GpuRungs` fields without stripping them from `launch_key`, so every kernel id
  of every program changed (a bundle-cache miss everywhere and noisy cross-step text comparisons). Fixed: both are
  host-side (no kernel rung) and always `false` in the key; the ids now equal the main tree's (step 2's) on
  unchanged programs (`pt_mlp_512` 14 / 14, `pt_fir` 1 / 1, `pt_causal` 15 / 16 — the new unit is the 16th).
- **A/B re-run** (rebuilt, bench lock, ABBA, 30 reps; value gates pass; the same 84 MISMATCH rows, equal on every
  arm): OFF/ON causal 1.402 [1.382, 1.415], gen 1.375 [1.338, 1.431], prefill 1.396 [1.373, 1.440], p 2.9e-11; null,
  c1 and rules within 1.0 ± 2.6 % (prefill's rules 1.025 [0.998, 1.044]: the interval holds 1); launches 5122 / 7170.
  The realized intents (`unit-numbers:on`, `flow:on`) are all ok. The win stands.
- **Against Mojo, same session:** causal 1.061 [1.055, 1.074], gen 1.044 [1.004, 1.070] (p 0.012), prefill 1.025
  [1.013, 1.040]. "gen 0.999, no clear difference" is one session's: over three same-session measurements gen is
  0.999 / 1.020 / 1.044 — still behind at its host floor.
- **Genericity.** Nothing is keyed to a row, a part or a version. `unit_number`'s sources come from the plan
  (`Cell::uniform`, `Cell::dev`), the regions from `loop_plan`, the positions from `last_use_plan`; the whole-fold edge
  is `footprint_plan` in mapal-ir (read by `unit_plan` / `stream_plan` too, but their candidates hold no whole fold,
  so the narrower edge moves nothing there). `host_launch_ns` reads `issue_ns` / boundaries only. Two modelling
  choices stay judgement, not facts: `row_split_pays` prices the zero pass behind an op hiding none of its issue
  (`prev = 0`), and the 4090's predicted loss (4.68 − 3.14 = 1.5 µs a site) is half the measured 2.9 µs — the decision
  is right, the magnitude is not yet explained.
- **Not fixed:** `gpu_run.sh` still takes no bench lock. Taking it inside would deadlock every caller that wraps it in
  `flock` on the same file, as this protocol tells agents to; it needs one convention (the script locks, callers stop
  wrapping) agreed across the parallel agents.
- Checks: `cargo nextest run --profile quick --workspace` 1740 / 1740 pass; the slow unit / flow binaries
  (`unit_numbers`, `recurrence`, `long_rows`, `generic_fusion`, `row_block`, `calls`, `horizontal`,
  `flash_attention`, `zero_fold`, `rowfold`, `k_groups`, `retain_delta`) pass; rustfmt, `check_file_size.sh`,
  `archmap.py --check`, `slow_tests.py --check` clean.

