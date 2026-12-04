# Fill along k — gap-fix step 2 (2026-11-29)

Step 2 of the Mojo gap fixes ([`mojo-gaps.md`](mojo-gaps.md), root cause 1: under-filled sites never split along
their fold axis). Raw output: `.claude/raw-evidence/local-rtx-5080/fill-along-k/` (not in git). Tables:
[`fill-along-k/`](fill-along-k/).

## What changed

- **Rung `k-groups`** (default on; the rule is a price, `func/gpu/kgroup_plan.rs:kgroup_fit`). An under-filled
  one-cell kernel (its grid below the part's `fill_warps`) on the free face cuts each cell's fold inside the block:
  `kg` groups of `256 / kg` cells; group `q` folds the `q`-th `k / kg` run in order (the split kernel's partition,
  taken from the thread); the partials meet in shared memory and a tree of `log₂ kg` barriers combines them before
  one plain store. There is no zero pass, no atomic and no second launch, and the kernel is still the site's unsplit
  candidate, so it merges with its neighbours (`horizontal`). Each `kg` (a power of two up to 32 that divides `k`
  and the cells) is priced by `TargetProfile::site_ns`; the rule takes the cheapest one that beats one chain a
  cell. Measurement knob: `--geom=kg=`. OFF: `--gpu-off=k-groups`.
- **The one-cell kernel's price** (`PlanShape.{sm, kg}`, `site_ns`): a block's latency chain is the loaded latency
  plus its busiest SM's blocks' distinct bytes (`TileSite::distinct` over the block) at the rate one SM streams
  alone (`DeviceCost::sm_bytes_per_ns`), plus `log₂ kg · bar_ns` for the tree. Before, the model assumed one 8-step
  trip in flight a warp: the decode K / V row's one-block pass was priced at 18.6 µs against 4.29 µs measured; now it
  is 3.4 µs. This applies only where both operands live in the L2 between their reads: `residence_plan` at the part's
  `l2_keep_bytes` (`func/gpu/cand_plan.rs:l2_resident`, read through `place::warm_known`). In that case the site's
  bytes floor is the L2's rate, not the DRAM's: otherwise every candidate of a warm one-row site ties at the DRAM
  floor, and the 16-block unsplit pass ranks with the split (`gemv_stream.rs` guards against that pass, measured at
  235 against 29 µs on the H100). A DRAM-resident stream keeps the in-flight chain and the DRAM floor. The first version priced every operand at the L2 rate. It ranked a decode layer's one-row
  projections (re-read every step, past the L2's keep) as unsplit, and the tables' trials then moved the b = 1 LLM
  rows 0.995–1.026 (below). Under the rung's OFF arm the model prices as before. Review (below): residence is read,
  never re-derived — an epilogue site (`tile_plan_post`) and a retained row's pass are looked up in the emission's
  residence map; a site the emission does not know is DRAM-resident.
- `combine` weighs a split against the one-cell grid (the k-groups kernel is the ordered realization's own fill);
  `resized` re-derives a split's grid without groups (as for the window tile).
- Evidence: plan line `kg=`; intent `k-groups` (`benches/gpu/intent.py`): `log₂ kg` BAR.SYNC, STS + LDS, no RED /
  ATOM, every cell once, `k / kg` FFMA a thread, no spill; OFF: no barrier.
- Replay: `k-groups rtx-5080 A C on kg=gemv:1:256:256` (the replay test re-prices the rule at the site:
  `rules/tests.rs` cond `kg=`).
- Tests: `kgroup_plan::tests` (3 unit tests). The property test `tests/k_groups.rs` runs 64 generated programs by
  default (a seeded 300 were also run: all pass). The programs are whole GEMV-shaped sites of 1–4 rows × 8–256 lanes
  folding 2–512 steps (weights down or across their rows, an epilogue in the body or as its own map, f32 / f64) and
  the retained row of decode-shaped loops. Values match the interpreter on the exact face and on every default-face
  arm in three emulator modes; the kernel intents are read off the device text. Generator:
  `crates/mapal-rewrite/tests/testgen/kgroups.rs`.

## Intended vs realized (rtx-5080, sm_120)

| site | intended | realized (ptxas / SASS, `evidence-rtx-5080.tsv`) |
| --- | --- | --- |
| decode / causal / prefill / gen retained K / V row, 1 × 256 × 256 | `kg` groups, a shared-memory tree, no atomic, one plain store, merged with the other K/V matrix and the zero cell (`mapal.hz … members=…:32x1x256,…:32x1x256,…:1x1x256`) | `kg=32`, 32 blocks a matrix: 8 FFMA, 5 BAR, 5 STS, 5 LDS, 0 RED / ATOM, no spill (OFF: one 256-thread block a matrix, 256-step FFMA chains, 0 BAR); every `k-groups` check ok (56 / 56), the mismatch count of every program equal on both arms |

## A/B — ON against OFF, the programs whose text differs (PROBE_REPS 30, ABBA, value gates first)

First rule (L2-rate price everywhere), 26 programs (`ab-kgroups`): the step loops win, and the b = 1 LLM rows move
by the table trials alone (each row's `rules` arm, PICK=rules, is level with OFF; ON's table offered the unsplit
candidate):

| program | OFF / ON [95 %] | p | null / ON | ON / OFF ms |
| --- | --- | ---: | --- | --- |
| decode_1024_256 | 1.271 [1.258, 1.280] | 2.9e-11 | 0.997 [0.986, 1.003] | 6.788 / 8.630 |
| causal_1024_256 | 1.064 [1.061, 1.071] | 2.9e-11 | 0.995 [0.990, 1.002] | 11.825 / 12.585 |
| gen_1024_512_256 | 1.069 [1.064, 1.076] | 2.9e-11 | 0.998 [0.991, 1.006] | 6.009 / 6.421 |
| prefill_1024_512_256 | 1.071 [1.067, 1.080] | 2.9e-11 | 0.998 [0.993, 1.007] | 6.054 / 6.485 |
| llm_dec_b1_l8192 (f32, bf16, bf16kv, bf16w, pv) | 1.005–1.026 | ≤ 6e-10 | 1.000–1.001 | |
| llm_dec_b1_l2048 (f32, bf16, bf16w, f8w, pv), l8192_f8w | 0.995–0.998 | ≤ 5e-4 | 0.999–1.001 | |
| llm_blkdec_b1_l4096 (bf16, bf16kv, bf16w) / (f32, f8w, pv) | 1.003–1.004 / 0.998–0.999 | ≤ 3e-6 | 1.000 | |
| pj_m1 (4 rows) | null | | | |

Final rule (the L2 rate and the L2 floor only where `residence_plan` keeps both operands warm), the 12 programs whose
text still differs (`ab-kgroups-final2`). The b = 1 bf16-class rows and two one-row projections are now
byte-identical on both arms:

| program | OFF / ON [95 %] | p | null / ON [95 %] | ON / OFF ms |
| --- | --- | ---: | --- | --- |
| decode_1024_256 | 1.270 [1.260, 1.276] | 2.9e-11 | 1.004 [0.995, 1.011] | 6.774 / 8.601 |
| causal_1024_256 | 1.069 [1.062, 1.072] | 2.9e-11 | 1.001 [0.994, 1.004] | 11.766 / 12.578 |
| gen_1024_512_256 | 1.075 [1.068, 1.079] | 2.9e-11 | 1.000 [0.994, 1.012] | 5.976 / 6.423 |
| prefill_1024_512_256 | 1.072 [1.067, 1.075] | 2.9e-11 | 1.000 [0.994, 1.005] | 6.043 / 6.480 |
| llm_dec_b1_l8192 (f32), _pv | 1.012 [1.012, 1.013], 1.009 [1.009, 1.010] | 2.9e-11 | 1.000 | 4.506 / 4.562 (review: OFF's text) |
| llm_dec_b1_l2048 (f32), _pv | 1.000 [0.999, 1.000], 1.001 [1.000, 1.001] | 0.31, 0.12 | 0.999–1.000 | null |
| llm_blkdec_b1_l4096 (f32), _pv | 0.9997 [0.999, 1.000], 1.000 [1.000, 1.000] | 3e-4, 0.11 | 1.000 | 16.434 / 16.429 (5 µs; review: OFF's text) |
| pj_m1_n2048_k7168, pj_m1_n4096_k4096 | 1.113 [0.975, 1.135], 0.970 [0.945, 1.066] | | 1.056, 0.994 | null (intervals hold 1) |

The f32 LLM rows move only through their site tables. Each row's `rules` arm (PICK=rules) is level with OFF, and
`l8192`'s is 1.012 of ON: the table's other candidate, picked by the trial, gains 1 %. On blkdec the trial keeps the
rules' candidate and the row is 5 µs slower in 16.4 ms. ON's own `choice` check (`AUTO <= RULES × (1 + null)`) misses
on one step-loop row a run: decode 6.825 against 6.789 ms in `ab-kgroups-final`, causal 11.77 against 11.75 ms in
`ab-kgroups-final2`. That is the tuned table's dispatch on a loop bound by host issue (below). Evidence: every
`k-groups` check ok (54 / 54); each program's MISMATCH count is the same on both arms except that `choice` line.

Geometry (`ab-geom`, decode): forced `kg` 4 / 8 / 16 against the rule's 32: 0.990 [0.977, 1.004], 0.992 [0.979,
1.010], 0.990 [0.978, 1.001], all inside the null band (0.994 [0.982, 1.006]). At 4 launches a step decode is bound
by host issue (4 × 1.69 µs ≈ 6.8 µs a step, against 6.79 ms / 1024 measured), so how the K/V bytes are spread over
the SMs no longer shows up in the time.

Explanation (SASS / usage): OFF, the merged K/V launch runs one 256-thread block a matrix, and each thread runs a
256-step FFMA chain over 2 loads a step: 256 KiB streamed by one SM (4.29 µs a step traced, mojo-gaps). ON, each
matrix runs as 32 blocks of 8 cells × 32 groups: 8 FFMA and 16 loads a thread, then 5 barrier levels. The same bytes
go over 32 SMs, and the launch count stays at 4 a step on decode and 7 on causal-class rows. The decode step falls
from 8.40 to 6.62 µs (final rule), about the 4-launch host floor. Causal, prefill and generate save 0.4–0.75 µs a step. They are
bound by host issue at 7 launches (11.8 µs), so the K/V saving shows only where the device chain was longer than the
host's.

## Against Mojo (re-timed in this session; Mapal ÷ Mojo, ratio of medians [95 %], Mann–Whitney p 2.9e-11 on every row; Mapal from `ab-kgroups-final2`)

| row | Mojo ms | Mapal before (OFF) | Mapal after (ON) |
| --- | ---: | --- | --- |
| decode_1024_256 | 6.082 | 1.414 [1.414, 1.419] | **1.114 [1.109, 1.122]** |
| causal_1024_256 | 8.019 | 1.568 [1.568, 1.572] | 1.467 [1.464, 1.476] |
| prefill_1024_512_256 | 4.378 | 1.480 [1.479, 1.481] | 1.381 [1.376, 1.388] |
| gen_1024_512_256 | 4.378 | 1.467 [1.466, 1.469] | 1.365 [1.360, 1.375] |
| lsm_32_8192 | — | unchanged (no text difference: row slices with a tile member not built) | |

Against MAX (f32, like for like: the fastest value-gated f32 leg of `max`, `max-cg`, `max-x3`, `max-x3-cg` and their
single-partition arms, re-timed this session; Mapal from `ab-kgroups-final2`):

| row | MAX ms (leg) | before (OFF) | after (ON) |
| --- | ---: | --- | --- |
| llm_dec_b1_l8192 | 4.377 (max) | 1.042 [1.040, 1.046] | 1.030 [1.027, 1.034]; after review 1.042 (OFF's text) |
| llm_dec_b1_l2048 | 3.570 (max-cg) | 0.967 [0.966, 0.968] | 0.967 [0.967, 0.968] |
| llm_blkdec_b1_l4096 | 17.653 (max-np1) | 0.931 [0.930, 0.932] | 0.931 [0.930, 0.932] |

The b = 1 bf16-class rows (`_bf16`, `_bf16kv`, `_bf16w`, `_f8w`) emit the same text on both arms under the final rule:
their ratios to MAX are unchanged (the `ab-kgroups` table above shows how the first rule moved them through table
trials alone).

## Safety net (the full suite, 35 programs, PROBE_REPS 30)

All value gates pass (`probe value gate: 0 program(s) failed`). Evidence: 13 074 checks, 199 MISMATCH. Step 1's
suite had 198; the one new MISMATCH is decode's `choice` (a tuned table at 6.825 against its rules pick at 6.789 ms,
just outside the 0.25 % null: table dispatch on a host-bound loop, below). Against step 1's suite run
(`suite-vs-window-tiles.txt`, cross-session): decode 1.232 [1.209, 1.250], gen 1.070, prefill 1.042, causal 1.028
faster. The text of every other suite program is unchanged by this step, and they moved 0.995–1.019: session drift,
since their objects and PTX are the same on both sides. The suite ran on the rule before its L2 floor. That floor changes
table candidates only, and only in the 12 programs above (each suite program outside them is byte-identical to OFF
under both rules), so the suite programs it moves were value-gated and timed again in `ab-kgroups-final2`.

## Not closed in this step (diagnosed)

- **Decode attention (s → o) as one split-KV kernel.** `stream_plan` refuses the group with `read`. The one-row
  site records row stride 0, and the producer-to-consumer check wants the axis stride. Admitting a one-row group's
  stride was tried (`stream_group`'s `along`). It moves the refusal to the stream choice, `unpriced`: the stream
  kernel ties a block's threads to its rows (`g ≤ warp` a row group), so one row gets one-warp blocks, below the
  latency floor of 2 warps a scheduler. Mojo's form puts the threads along the head dimension (a warp a key row for
  the scores, threads along `d` for P·V) and hands its partials to the next consumer. Reverted (no realized change).
  A one-row realization needs a block whose threads run along the tile's own `k` and `c`. That is the same mechanism
  as row slices with a tile member (next item).
- **Row slices with a tile member** (`lsm_32_8192`; decode's b = 1 unit, `row_block=s:cost:b1`):
  `flow/slices.rs:row_slices` returns `None` for any Tile member. Closing it means slicing the tile's lanes in the
  unit's tile phase (`gen_slices.rs:tile_phase`: its columns offset by the slice) and running a consumer tile's fold
  over the sliced axis as `slice_fold` does, with partials combined by `fold_combine`'s law. Not built in this step.
- **Causal / prefill / gen attention** form no unit or stream group (`groups=2 units=2`; `stream_plan` refuses
  nothing because `unit_plan` has no group). The guarded score map `r <= t → fold | −1e9` is not a tile site, so
  `tile_plan_post` has no guard arm on a captured counter, and `mx` / `den` are whole folds (numbers) that no unit
  group holds. The IR facts this needs (a guard-armed post, one-row groups whose row folds are whole folds) were not
  added.
- **The row-split gate as a price.** It was not converted. `row_split_pays` at the replayed sites says the atomic split
  pays on the RTX 3090 (4.23 against 0.29 µs + 2 × 1.47 µs) and the RTX 4090 (3.40 against 0.27 + 2 × 1.44 µs), yet
  both lost (decode 38.74 / 32.85 and 36.08 / 30.65 ms, `rung_replay.tsv`). The device-only price does not separate
  those parts; the losses are about 2.9 µs a site a step beyond it, which points to host issue (the 3090 has no
  measured `issue_ns`). That is step 3's subject, so `DRAM_PER_SM` stays. On the 5080 the question is moot: the
  k-groups pass spreads the row over 32 SMs with no added operation, so a split saves nothing there.
- **Site-table dispatch on a host-bound loop.** Decode's `c1` arm (no tables) is 0.977 [0.965, 0.989] of ON in
  `ab-geom` and 0.987 [0.977, 0.997] in `ab-kgroups`: `mapal_gpu_site` dispatch costs more host time than a direct
  launch in a loop bound by host issue. That is step 3's subject.
- The machine model's search space (`place/launch.rs`) has no k-groups schedule: `kg` is 1 there (ADR-0050 C4 off).

## Adversarial review

- **Residence was re-derived for the LLM rows' sites.** `place::warm_sites` walked `tile_plan`, `tile_plan_strided`
  and `tile_plan_narrow` but not `tile_plan_post`, so a decode layer's epilogue projections (`1 × 4096 × 4096`, a
  residual past the fold) were never in the emission's warm map, and `l2_resident` fell back to the site's own
  64 MiB against the 68.8 MB keep: L2-resident. `residence_plan` says DRAM (the layer's other weights pass between
  two reads). That misprice alone moved `llm_dec_b1_l2048 / l8192` and `llm_blkdec_b1_l4096` (and `_pv`): it was
  both the l8192 "gain" (1.012) and the blkdec loss (0.9997). Fix: `warm_sites` also walks `tile_plan_post`; a
  retained row's pass is keyed by the reads it shares with its IR site (`place::site.rs:row_key`: the same operand
  values, so the same residence; decode's row finds its site's `[true, true]`); a site an emission does not know
  is DRAM-resident (`place::warm_scoped`); only a site priced outside any emission (a unit test, a replay line) is
  its own program. Also: the one-cell stream price (`PlanShape.sm`) no longer applies to a matrix-instruction
  launch (`mma` / `wgmma`), which the unit and stream choices price through `plan_shape` too.
- Text identity after the fix (`review-text-identity.tsv`, the 86 stems of `ab-kgroups-final2`): decode, causal,
  gen, prefill and the two `pj_m1` rows emit the step's ON text byte for byte; the six b = 1 LLM rows above emit
  their OFF text (null by construction: the regression and the l8192 gain are both gone); the other 74 are
  unchanged. Against MAX, l8192 is back to 1.042.
- Re-measured (`review-ab-stats.txt`, `evidence-review-ab.tsv`; PROBE_REPS 30, ABBA, under the bench lock, CPUs
  0-7 pinned, value gates pass, 26 / 26 k-groups checks ok): decode OFF / ON 1.244 [1.199, 1.279] p 6.4e-11 (null
  1.010 [0.964, 1.035]); causal 1.045 [1.036, 1.057] p 2.7e-10 (null 0.999 [0.989, 1.011]). The win stands; this
  session ran about 5 % slower in absolute terms on both arms (decode ON 7.16 against 6.77 ms), and causal's gain is
  smaller than the step's 1.069.
- Values: `tests/k_groups.rs` now draws a seeded fold (`(s, kr) -> fold`, `s` in 0–2: only the first group takes the
  seed) and a forced 2- or 4-group arm (`--geom=kg=`; the price takes 8–32 on nearly every draw, so the one- and
  two-level trees were checked on 2 of 256 programs). 64 default + 300 at `MAPAL_KGROUP_SEED=91` + 300 at
  `MAPAL_KGROUP_SEED=203`: every value equal to the interpreter, every intent holds (short trees on 27 / 91 / 110
  programs, seeded folds on 21 / 95 / 120).
- Pre-existing, outside this step: `structure_programs_native_equal_oracle` fails in a debug build
  (`llama_tiny_readable` rewritten: `path_plan`'s task order holds 145 of 152 tasks, the `debug_assert` at
  `mapal-ir/src/algo/paths.rs:539`). It fails with the clock fence on and off, and neither step touched lowering or
  `path_plan`; `test_par` runs release, where the assertion is compiled out.

