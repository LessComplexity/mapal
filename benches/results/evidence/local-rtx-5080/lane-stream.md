# Split-KV for one query row — gap-fix step 2's remainder (2026-11-29)

Step 2's unbuilt part of the Mojo gap fixes ([`mojo-gaps.md`](mojo-gaps.md), root cause 1, "under-filled sites never
split along their fold axis": decode attention). Raw output: `.claude/raw-evidence/local-rtx-5080/lane-stream/`
(not in git). Tables: [`lane-stream/`](lane-stream/). Nothing committed or pushed.

## What changed

- **mapal-ir `stream_plan`: one-row groups** (`algo/stream.rs:stream_group`, `along`). A group of one row reads its
  row at `i = 0`, so the row operand's row stride is no part of any address; a decode step's `P·V` reads `s[r]` at
  stride 0 and was refused `read`. Now `pt_decode_1024_256`'s `s → o` is a stream group (Produce, Consume), and so is
  every generated one-query attention whose many-row form is one (test `stream_plan::one_row_groups_stream`: 82 of
  82 generated programs; the decode step's group checked by roles).
- **Rung `lane-stream`** (backend `func/stream/lanes.rs`, `choice.rs:lane_form`; default on, the stream rule's price
  decides). A stream block of few rows whose threads outnumber its row groups: the producer's products run
  `lanes` threads a key along the tile's own `k` (16-byte steps of the shared panel and window, a butterfly of the
  `lanes` partials, the seed once after it, the scores through shared memory); the cells and folds run in the
  row-group layout at a lane a key (`rt = 1`, `g = kb`) in `rep = threads ÷ (b·kb)` copies, each copy computing the
  same values; each copy's consumer folds its own `kb ÷ rep` keys of the window; after the last window the copies'
  accumulators are summed in copy order through shared memory (every copy holds the total), so the split combine,
  finals and stores are the row-group code unchanged. Admitted (`lane_form`): `rt = 1`, `kb` 16–32 (a row's keys
  in one warp), `lanes` 8 to the warp (a quarter-warp's 16-byte loads one window row), dividing every producer's `k`
  steps, each copy at least one 4-key step; FFMA only (no matrix product, no narrow window); **`b` = the group's
  panel batch**, and **its row groups at most a warp** (`b · kb ≤ warp`: a block whose row groups already fill more
  threads keeps them) — both from the measurements below. Label `:ln<lanes>`, e.g. `b1xkb32:rt1g32t256:ln8:cp:s16`. The rung also lets a stream split
  its windows 32 or 64 ways. OFF: `--gpu-off=lane-stream`.
- **The stream price reads each SM's own stream** (`stream_ns`, under the rung): a block's window bytes go through
  its SM's path at `min(sm_bytes_per_ns, resident blocks × a window ÷ (lat_ns + a window ÷ sm_bytes_per_ns))` —
  one window in flight a resident block (Little's law over the existing `DeviceCost` properties). Before, only the
  aggregate L2 rate bounded the window traffic, so a grid of few blocks was priced as if every SM streamed.
- **Rung `split-skip`** (`body.rs`, `guard.rs:visible_band`, `flow/unit_kernel.rs`; default on, priced). R3's split
  of the windows where a mask skips windows (before: a masked stream was one block a row block): the rotated windows
  from the row block's band in `s` slices of `nb ÷ s`; slice `z` walks the first `clamp(band − z·nb/s, 0, nb/s)`
  of its slice and votes on the rest by its own states (F6); the slices' partials meet in the existing ticketed
  combine. Admitted only where a cell reads a fold only as a rescale's shift and every fold / consumer law is a
  rescale or a factor applied after the combine: a masked term absorbed at a slice's running extreme is absorbed at
  the row's, which only moves past it. The price counts a slice past the band as walking all its windows
  (`Stream::visited`): its own states absorb none of them. OFF: `--gpu-off=split-skip`.
- **`stream-regs` counts the split combine** (`Stream::regs`): the last block reads every slice's states back, `s`
  of each in flight (realized: 254 registers at `s = 32`); a split that would not fit its residency is not admitted.
- Evidence: `evidence.py` field `flow.stream_lanes`; intents `lane-stream` (SHFL, LDGSTS, BAR, the planned count
  bounds the registers, no spill; OFF: no lane geometry) and `split-skip` (the ticket `atom.acq_rel add` in PTX,
  BAR, no spill; OFF: no ticket). The plan line's `rungs_on` now names `lane-stream` / `split-skip` (bundles ab–ab4
  were built before that label: their lane kernels ran the OFF checks; see Evidence).
- Measurement arm kind: `integrated_bundle.sh` ARMS `<stem>:<face>:<flag>=<value>:flag` builds `--<flag>=<value>`
  (a forced stream geometry `--stream=1x32x1x16x256`, tag `on-f-stream-…`).
- Tests: `tests/flash_attention/lanes.rs` (`lane_streams_on_generated_attention`): 52 generated programs the layout
  was not written on — one- to four-row `FlashProg` attention at head widths 32–128 (tails, seeds, rescale up and
  down), its model-scale forms (GQA panels, causal masks), a decode step's bare `s = q·Kᵀ`, `o = sᵀ·V`, and a model's
  masked decode attention (`r ≤ p`, the LLM rows' form) — each at forced lane geometries (1–8 copies, splits of
  2–8) and the rule's: on the shipped admission (`b` = the panel, `b · kb ≤ warp`) 48 lane streams, 1 masked lane
  split, 204 emulator runs (4 modes) within the bound of the interpreter, the rule's pick none of them (the 147 /
  16 / 625 first reported here were counted before the admission narrowed; review); the OFF arm declares no lane
  geometry. `generated::stream_on_generated_attention` now also covers masked splits (`split-skip streamed`: 20;
  `MAPAL_FLASH_SEED` draws another set). `split_skip::split_skip_on_drawn_masks` (review) draws masked decode
  attentions for `split-skip` itself (below). `MAPAL_LANES_SEED` draws another set. All 9 `flash_attention` tests
  pass.

## Intent (declared before measuring) and realized

| | intent | realized (sm_120, ptxas 13.5) |
| --- | --- | --- |
| decode `pt_decode_1024_256` forced `b1xkb32:rt1g32t256:ln8:cp:s16` | 16 blocks of 256 threads, the key's 8 lanes a SHFL butterfly, LDGSTS windows, no spill | 138 registers (planned 210 with the combine), no spill, 75.6 KB smem (1 block an SM); CUPTI 5.47 µs a step against the split's 2.29 + 1.71 µs |
| b1 decode, first price, `b1xkb32:…:ln8:cp` (s 1) | 32 blocks, SHFL 13, FFMA 78, LDGSTS 33, BAR 8 (static) | as intended; 80 registers, no spill; CUPTI 51.5 µs a step against the split's 10.2 + 10.0 + 2.1 µs |
| b1 decode, refined price, `b1xkb32:…:ln8:cp:s4` | 128 blocks, the slices' ticket | 86 registers, no spill; CUPTI 30.5 µs (l2048) / 118.6 µs (l8192) against the row groups' masked split `b4xkb32:rt1g32t128:cp:s8` 20.7 / 75.0 |

The data movement is what the facts require: each window (`kb` keys of K and V) is read once a block by
`cp.async`; nothing axis-wide is stored; no host copy a step (`mapal.move … h2d=0 d2h=0`).

## Measurements (RTX 5080, PROBE_REPS 30, ABBA, value gates pass in every bundle)

**First price (bundle ab, [`lane-stream/ab.md`](lane-stream/ab.md)).** The rule took the lane layout on the 12
b1 rows at `s = 1` (a masked stream did not split): OFF / ON 0.574–0.956 (the lanes slower), e.g.
`dec_b1_l8192_f8w` 4.215 against 2.418 ms. CUPTI: the lane kernel 51.5 µs a step, priced 19.7 µs at the L2 rate:
32 blocks each walking its head's 2 MB at about 40 B/ns an SM. `decode_1024_256` (rule: split, the lane stream
priced above it): forced lanes `s16` 1.008 [0.994, 1.015] of the split, `s8` 1.352, `s4` 2.085 — the window chain
on one SM, about 1.3 µs a 64 KB window.

**The per-SM price.** With each SM's stream priced (Little's law over `lat_ns` and `sm_bytes_per_ns`), the decode
row's forced `s16` is priced 5.42 µs against 5.47 measured, and the rule keeps decode's split (5418 against 3543
ns). The b1 rows then took `b1 … s2` (bundle ab3) and `b1 … s4` (bundle ab4): still 0.78–0.98 of OFF
([`lane-stream/ab3.md`](lane-stream/ab3.md), [`lane-stream/ab4.md`](lane-stream/ab4.md)).

**What separates the b1 losers (the missing fact).** In bundle ab4 the OFF arm was not the old split realization:
with `lane-stream` off and `split-skip` on, the rule takes the row groups' masked split `b4xkb32:rt1g32t128:cp:s8`
— a block one KV head's four query heads (the group's panel batch), 64 blocks. CUPTI: 20.7 µs a step (l2048)
against the lane layout's 30.5 at `b = 1`, and against the split realization's 22.3 (bundle ab). Both are priced
about 21.6 µs (the DRAM floor of the 16.8 MB cache binds both). The lane copies at `b = 1` read each window once a
query head — four times a KV head — where `b = 4` reads it once; and the forced lane layout at `b = 4`
(`b4xkb16:rt1g16t128:ln8:cp:s16`) ran 1.003 of the row groups (bundle ab4). So the lane layout is admitted only at
`b` = the panel batch (each window once a block of the panel), which is the one-row group's (`panel = 1`, the decode
row) and the GQA rows' `b = 4`.

**The row groups at `b = 4` (bundle ab5, [`lane-stream/ab5.md`](lane-stream/ab5.md)).** With the panel admission
the b1 rows took the lanes at `b = 4` (`b4xkb32:rt1g32t256:ln8:cp:s4`, 0.7 % below the row groups in the price):
0.980–0.995 of the row groups' `b4xkb32:rt1g32t128:cp:s8` on every b1 row (dec_b1_l8192 0.987 [0.986, 0.987],
_f8w 0.982 [0.979, 0.988]). The copies repeat the cells' work (8 `exp` a key at `rep` 2) for threads a 4-warp
row-group block already has; so the lane layout is admitted only where the row groups are at most a warp
(`b · kb ≤ warp`: the one-row groups). With that, `lane-stream` changes no program's text but a refusal comment
(`suite_diff`, 108 programs: only decode's `stream=s:cost:` line), and the shipped b1 emission is text-equal to
bundle ab5's `off-lane-stream` arm (checked on three rows), so ab5 measured it.

**The shipped change is `split-skip` (ab5: the state before this step / shipped, > 1: faster now):** dec_b1_l8192
1.058 [1.057, 1.058], _f8w 1.143 [1.084, 1.258], _bf16w 1.079 [1.014, 1.191], dec_b1_l2048_bf16w 1.040 [1.037,
1.043], _f8w 1.046 [1.044, 1.049], blkdec_b1_l4096_bf16w 1.029 [1.028, 1.029], _f8w 1.108 [1.017, 1.161], the
`_pv` twins 1.032 / 1.056 / 1.151; dec_b1_l2048 1.034 [0.954, 1.133] and blkdec_b1_l4096 1.042 [0.898, 1.154]
inside their (wide) null bands. CUPTI (bundle ab4's OFF arm, the same emission): the attention kernel 20.7 µs a step
at l2048 (64 blocks) against the split realization's 10.2 + 10.0 + 2.1 = 22.3 µs (bundle ab), 75.0 µs at l8192.
Prefill (causal, closed mask): with the slices' walked windows counted the rule keeps `s = 1` (text-equal to the
OFF arm); before that count it took `s2` and lost 0.83–0.96 (bundle ab3): a slice past a causal row block's band
walks all its windows, its own states absorbing none.

**Against the competitors (same sessions).** `decode_1024_256` against hand Mojo (`steps.mojo`, bundle ab):
Mapal 6.908 ms (the split; lane-stream changes nothing here) against Mojo 6.097: Mojo / Mapal 0.883 [0.871,
0.887] (Mapal 1.13× slower; step 2 measured 1.11×). The b1 rows against MAX (bundle ab5, `comp_run` 21:00, MAX / Mapal, > 1: Mapal
faster; like-for-like f32 against MAX's f32 graph): dec_b1_l8192 before 0.971 [0.968, 0.973] → shipped 1.027
[1.024, 1.029] (`max-cg` 0.987 → 1.044); dec_b1_l2048 1.029 → 1.064 [0.982, 1.069]; blkdec_b1_l4096 0.956 →
0.997 [0.869, 0.997] (MAX outside its gate there: `within=no`). The bf16w rows against MAX bf16 (weights bf16 on
both): dec_b1_l2048_bf16w 0.945 → 0.982 [0.976, 0.990], dec_b1_l8192_bf16w 0.736 → 0.794, blkdec_b1_l4096_bf16w
0.872 → 0.897. The step's launches: the split realization's 14 kernels a step (`s`, `mx`, `pe`, `den`, `att` each
its own) against 9 with the masked stream — part of the wall gain is host issue (CUPTI: the attention kernels
20.8 against 22.2 µs at l2048 (10.1 + 10.0 + the softmax flow's 2.1), 75.2 against about 81 at l8192 (38.2 +
37.8 + 2 × 2.5); the wall 16 steps: 7.2 / 15.6 µs a step).

## Evidence pass

Bundle ab5 ([`lane-stream/evidence-ab5.tsv`](lane-stream/evidence-ab5.tsv), the stream intents' rows): `lane-stream:on`
24 kernels ok on all five checks (SHFL, LDGSTS, BAR, the planned count bounds the registers, no spill),
`lane-stream:off` 12 ok; `split-skip:on` 36 ok on all three (the ticket `atom.acq_rel add` in PTX, BAR, no spill);
`stream:on` 36 ok on all eight; `stream-regs:on` 36 ok. The `lane-stream` intent was declared before the lane
layout was first measured (bundle ab), the `split-skip` intent after bundles ab3 / ab4 and before ab5. Bundles ab–ab4
predate the plan line's `rungs_on` label, so their lane kernels ran the `lane-stream:off` checks (MISMATCH: a lane
geometry where the label said none) — a labelling gap, fixed, not a realization one. Pre-existing on both arms of
every bundle: `flow:on` "kept members are not kernel parameters" MISMATCH on the b8 / b32 decode streams (it predates
this step: the window-tiles bundles show it too).

## Why decode's split stays (and what would close it)

Measured lane kernel at `s16`: 5.47 µs = launch + a 128 KB slice at about 51 B/ns (one block an SM, one window
in flight) + the ticketed combine (fence, atomic, 16 slices × 256 columns read back by the last block's 256
threads in 8 copies). Mojo's `steps_attend` (2.4 µs) runs 64 blocks of 16 keys and leaves the combine to the next
step's `steps_kv` prologue. Closing it needs (open, not built): the combine handed to the consumer's next kernel
(a cross-launch partial, as Mojo does) or a looped combine (all slices' states are in flight at once today:
`s = 32` is refused by its registers), and a second window in flight a block (the copy of window `t + 2` while `t`
computes) — each a change of the stream kernel shared with the many-row streams, so its own A/B.

## Recorded, not built

- **Row slices with a tile member** (`pt_lsm_32_8192`): the scores tile `s` (32 × 8192, k 16) runs alone (the
  row-block unit `row_block=s:cost:b1:9394/2756`), its rows a sliced flow (`slices=8 phases=2`). `y = ex ÷ den` is
  axis-wide and stored, so it is no stream group (`escape`). `flow/slices.rs:row_slices` returns `None` for a Tile
  member; the generic form slices the tile's lanes in `gen_slices.rs:tile_phase` and lets the rows' folds combine
  over the slices by `fold_combine`'s law, as `slice_fold` does for folds.
- **Causal guard facts** (causal, prefill, gen step loops): the guarded scores `r ≤ t → fold | −1e9` are not a tile
  site — `tile_plan_post` admits no guard arm on a captured counter (the constant arm the masked value), and `mx` /
  `den` are whole folds no unit group holds (a device-made divisor of the `a ÷ den` epilogue). The facts to add in
  mapal-ir: a post site whose fold sits in a guard arm comparing the lane with a captured number (the stream guard's
  open side, a launch argument), and a one-row group whose row folds are whole folds; then these loops are stream
  groups, and `split-skip` applies to their masked windows.

## Open

- The lane layout's price still ties the row groups on the GQA rows (both DRAM-floored, 21.6 µs); the measured
  difference at `b = 4` is 0.3 %. A real separation needs the window chain's latency in the price where the DRAM
  floor does not bind.
- Bundles ab and ab2-era timings: another track's unlocked `gpu_run.sh` overlapped this step's first item-1 timing
  (18:10–18:15, 18:25–18:30); the lane-stream bundles ran clean (gpu-clocks windows compared).
- RAW-manifest not appended (`archive_raw.sh` pushes; no pushes).

## Adversarial review (2026-11-29)

**Values.** The step's own masked-split value checks were six fixed decode programs (`lanes.rs` `masked_src`, every
band a prefix from window 0) and the generated causal forms (`split-skip streamed`: 20) — no band off window 0, no
position a loop counter at a forced split. New property test `tests/flash_attention/split_skip.rs`
(`split_skip_on_drawn_masks`): drawn masked decode attentions — `h` query heads in groups of 1, 2 or 4 sharing a KV
head, 128–1024 keys, `d` 32 or 64, the band a prefix (`r ≤ p`) or a suffix (`r ≥ p`: the band rotated off window 0),
the masked value `−1e9` or `−8` (near: the vote may fail and the slice walk), positions on and off window edges, the
position a literal or a three-step decode loop's `p + t` (the band decided in the kernel, the LLM rows' form) — at
forced row-group splits of 2–16 (a block the panel or one head, windows of 16 or 32) and the rule's pick, every
emulator mode against the interpreter; the OFF arm never splits a masked stream. Default draw (24 programs): 103
masked splits (31 suffix bands, 55 stepped, 26 near masks, 78 with a slice wholly past the band, 63 with the band
ending inside a slice, 15 of 16 slices), 412 runs, all within the bound; `MAPAL_SPLIT_SKIP_SEED` 11 / 222 at 64 programs:
272 / 251 masked splits (113 / 124 stepped, 59 / 111 suffix bands), all within the bound;
`generated::stream_on_generated_attention` at `MAPAL_FLASH_SEED` 7 / 150: 12 / 16 masked splits, all within it. The rule picks no masked split on these
small programs (the LLM rows are where its price takes one). `lanes` / `regs` on unseen seeds 5, 37 and 99 pass
(42–50 lane streams; 68–80 planned streams, realized ≤ planned, no spill). The lanes test's counts reported above
were stale (counted before the admission narrowed to `b` = the panel and `b · kb ≤ warp`): corrected to 48 / 1 / 204.

**Re-run of the claimed wins** ([`lane-stream/review-ab.md`](lane-stream/review-ab.md), PROBE_REPS 30, ABBA, the
shipped code, value gates pass; [`lane-stream/evidence-review-ab.tsv`](lane-stream/evidence-review-ab.tsv)):
`split-skip` OFF / ON dec_b1_l8192 1.058 [1.058, 1.058] (claimed 1.058), dec_b1_l2048_bf16w 1.042 [1.041, 1.043]
(1.040), blkdec_b1_l4096_bf16w 1.028 [1.028, 1.029] (1.029) — the OFF arm the split realization (`stream:off`), the
ON arm the masked split with the ticket (`split-skip:on` ok). `stream-regs` OFF / ON dec_b32_l2048 1.028 [1.027,
1.029] (claimed 1.017), dec_b32_l2048_f8w 1.014 [1.014, 1.015] (1.010): the OFF arm's stream spills 108 / 120 B
(`stream:on` "no spill" MISMATCH, as reported), ON 115 registers against 157 planned, none spilled, 5 declared and 8
resident. Every claimed win stands. **MAX, re-timed right after** (MAX / Mapal ON, > 1: Mapal faster): dec_b1_l8192
against MAX's f32 graph 1.013 [1.009, 1.016] (claimed 1.027 [1.024, 1.029]: MAX ran 1.4 % faster this session),
`max-cg` 1.027 (claimed 1.044); the OFF arm 0.957. dec_b1_l2048_bf16w against MAX bf16 0.964 [0.961, 0.972]
(claimed 0.982; OFF 0.925). The direction of each comparison holds; the margins are session-dependent by about
1.5 %.

**Genericity.** The admissions read facts and properties (`b` = `unit_plan`'s panel, `b · kb ≤ Gpu::warp`, the mask
laws from `fold_combine`); no stem, part or version. The `lane-stream` OFF arm removes three things at once — the
lane layouts, the 32- and 64-way splits, and the per-SM window price (`stream_ns`'s `sm_ns`, which prices every
stream, row groups too); its `null` replay holds for all three (the final suite diff: only decode's refusal
comment), but the per-SM price has no arm of its own (the same pattern as `k-groups`' one-cell price). Literals
left: `STREAM_REG_SLACK` 40 (an estimate margin; 42 over the realized count at the b32 stream), `STREAM_P_UNROLL` 4
(LLVM's own partial unroll), `lane_form`'s 8 lanes (a 128-byte bank row over 16-byte loads; no bank property in
`TargetProfile`).

**Fixed in review.** The lib build warned `unused import: choice::lane_form` (the re-export only the replay test
reads): now `#[cfg(test)]`. `lanes.rs` `produce_lanes` computed and discarded `steps`: removed. The generated
attention test gained `MAPAL_FLASH_SEED`. `placement::placement_on_generated_programs`, which the step did not re-run,
failed on the planned stream unroll counts (see [`stream-regs.md`](stream-regs.md), review): its check now excludes
the streamed units. Architecture Map regenerated (line numbers only).
