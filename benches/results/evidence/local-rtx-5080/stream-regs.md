# Stream registers — closing step 1's mixed `distinct-price` (2026-11-29)

Step 1 of the Mojo gap fixes ([`window-tiles.md`](window-tiles.md)) left `distinct-price` mixed: 13 decode rows won
(b8, up to 5.7 %), 7 lost (b32, down to −3.7 %). The traced cause: the b32 rows' stream geometry
`b4xkb16:rt1g16t64` needs 212 registers, its declared residency (`.minnctapersm 5`) left 168, ptxas spilled
108 / 120 B, and `stream_ns` priced it unspilled (605 µs priced, 656 measured). Raw output:
`.claude/raw-evidence/local-rtx-5080/stream-regs/` (not in git). Tables: [`stream-regs/`](stream-regs/).

## The missing fact and the rule

- **`Gpu::reg_cap(threads, blocks)`** (`profile/plan.rs`, a property derivation): the registers `ptxas` leaves a
  thread at `.maxntid threads .minnctapersm blocks` — each scheduler's partition of the register file
  (`regs_per_sm ÷ schedulers`) over the busiest partition's warps (`⌈blocks · warps ÷ schedulers⌉`), at whole
  allocation units (`Gpu::reg_alloc_unit`, a new property: 256 a warp on every NVIDIA SM since Kepler), at most
  `regs_per_thread`. 64 threads at 5 blocks: 168, where the old count (the whole file over the block's threads) gave
  204. `blocks_for_regs(threads, regs)`: the residency a need leaves. Probed: `benches/gpu/regcap.py` (61 `.maxntid`
  × `.minnctapersm` points on sm_120, every point equal: [`stream-regs/regcap-sm120.txt`](stream-regs/regcap-sm120.txt),
  unit test `profile::tests::gpu_costs::reg_cap_is_ptxas_cap`).
- **Rung `stream-regs`** (`func/stream.rs:Stream::plan_regs`, `regs`, `per_sm`; default on, OFF
  `--gpu-off=stream-regs`). The FFMA stream's loops get a planned unroll (`llvm.loop.unroll.count`, flow-line
  `unroll=<producer>x<consumer>`): the residency the block's threads and shared memory allow first, then each loop's
  steps a trip — the most (a power of two dividing its trips; the producer's at most 4) whose operands in flight fit
  the cap that residency leaves (`reg_cap`); where one step each does not fit, the residency is lowered to the one
  the count fits (`blocks_for_regs`), and a geometry no residency holds is not admitted. The count (`sregs`) adds
  the operands the loops keep in flight and, split, the slices' states the combine reads back, plus
  `STREAM_REG_SLACK` 40 (the most `ptxas` used above the count: 25 over the 144-geometry sweep
  [`stream-regs/sweep.tsv`](stream-regs/sweep.tsv), 33 over the generated streams). `stream_ns` prices the residency
  `per_sm` derives from the cap.
- Evidence: intent `stream-regs` (`benches/gpu/intent.py`): the planned count bounds the realized registers, no
  spill at the declared residency, the declared blocks an SM resident; OFF: no planned unroll. Flow line `sregs=`,
  `unroll=`.
- Tests: `profile::tests::gpu_costs::reg_cap_is_ptxas_cap` (the probe table); `tests/flash_attention/regs.rs`
  (`stream_regs_fit_their_residency`): generated attention at model-scale widths (`d`, `c` ∈ {16, 64, 128}) at
  forced geometries and the rule's, assembled by `opt` / `llc` / `ptxas`: no spill and realized ≤ planned on every
  streamed kernel (61 streams; three unseen draws `MAPAL_STREAM_REGS_SEED` 7 / 91 / 200: 80 / 75 / 72 streams, all
  hold).

## Intent and realized (the b32 decode stream)

| arm | geometry | declared | registers (ptxas) | spill |
| --- | --- | --- | ---: | ---: |
| OFF (`.off-stream-regs`) | `b4xkb16:rt1g16t64:cp`, LLVM's unroll | 5 blocks (168 left) | 168 (212 free) | 108 / 120 B |
| ON | the same, `unroll=4x2`, `sregs=157` | 5 blocks (168 left) | 115 | 0 |

The b8 rows' `b4xkb32:rt1g32t128:cp` declares 2 blocks either way (its shared memory binds); ON plans `4x8`
(the whole consumer window) at 226 registers. Evidence pass (bundle ab, every arm): `stream-regs:on` 30 kernels ok
on all three checks, `stream-regs:off` 17 ok; `stream:on` / `flow:on` "no spill" MISMATCH only on the OFF arms'
six b32 kernels (the spill this closes).

## A/B (RTX 5080, PROBE_REPS 30, ABBA, value gates pass)

Full tables: [`stream-regs/ab.md`](stream-regs/ab.md). The first run (18:10–18:44) overlapped another track's
unlocked `gpu_run.sh` (18:10–18:15, 18:25–18:30: its own first run is filed `results-run1-noisy`): the rows timed
then (fir through the b32 rows) were re-timed alone (19:57–20:38, `res2`); the b8 and prefill rows ran after 18:30
in the first run, where their null bands are 0.998–1.001 (the re-time's b8 null bands are ±10 %: inconclusive
there). Each row below is from the run whose null band is tight.

**`stream-regs` OFF / ON** (> 1: ON faster) — never a loss:

| rows | OFF / ON [95 %] |
| --- | --- |
| b32 L 2048 (f32, bf16w, f8w) | 1.017 [1.017, 1.019], 1.020 [1.020, 1.022], 1.010 [1.010, 1.011] |
| b32 L 8192 (f32, bf16w, f8w) | 1.041 [1.039, 1.042], 1.036 [1.035, 1.038], 1.030 [1.028, 1.032] |
| prefill t2048 f32 / tf32 | 1.035 [1.033, 1.036], 1.012 [1.011, 1.076] |
| blkpre t2048 f32 / tf32 | 1.003 [1.002, 1.003], 1.003 [1.003, 1.003] |
| b8 (L 2048, 8192; f32, bf16w, f8w) | 0.999–1.001 (null: the same geometry, its shared memory binds) |

SASS: the b32 kernel's 108 / 120 B of spill (local-memory LDL / STL in the window loop) is gone at the same
residency; the prefill stream `b64xkb32:rt4g16t256:cp` holds 168 registers at its planned `4x2` against LLVM's
unroll.

**`distinct-price` OFF / ON with `stream-regs` on** — the b32 rows that lost now win or are null:

| rows | before (step 1) | now |
| --- | --- | --- |
| b32 L 8192 (f32, bf16w, f8w) | 0.998, 0.997, 0.992 | 1.042 [1.040, 1.043], 1.037 [1.036, 1.039], 1.025 [1.023, 1.027] |
| b32 L 8192 bf16 / bf16kv | 0.999 / 1.000 | 1.002, 1.001 |
| b32 L 2048 f32 / bf16w | 0.993 / 1.005 | 0.999 [0.998, 1.000] (null), 1.003 [1.002, 1.004] |
| b32 L 2048 f8w | 0.963 [0.963, 0.964] | 0.975 [0.974, 0.975] |
| b8 (f32, bf16w, f8w) | 1.029–1.057 | 1.028–1.076 |
| b8 L 2048 bf16 | 0.996 | 0.997 [0.996, 0.998] |
| b1 L 8192 | 1.003–1.021 | 1.004–1.026 |
| b1 L 2048, blkdec b1 | 0.999–1.002 | 0.999–1.004 |
| fir 4194304 × 16 | — | 1.390 [1.255, 1.428] |

So the spill was most of the b32 loss (L 8192: from −0.2…−0.8 % to +2.5…+4.2 %); two rows still lose: b32 L 2048
f8w (−2.5 %) and b8 L 2048 bf16 (−0.3 %). CUPTI (bundle ab, one process an arm,
`.claude/raw-evidence/local-rtx-5080/stream-regs/trace/`): at b32 L 2048 the unspilled stream kernel takes 646 µs a
step (f8w; 639 f32) against the split's 311 + 307 = 618 — the spill was worth only 10 µs of step 1's 656, and the
stream stays slower than the split at L 2048 on both rows (f32 nets out null through its other kernels; f8w loses
0.3 ms). The price is off on both sides there: the stream 605 priced against 646, the split 664 against 618. At
L 8192 the same geometry wins 2.5–4.2 %. What separates L 2048 from L 8192 in the stream's own cost (128 against
512 windows a row block, 256 row blocks in two waves at 5 an SM) is open. `distinct-price` stays on (its byte count
is the fact) and its replay line stays `mixed`, the losers narrowed from seven (down to −3.7 %) to these two.

Against MAX (comp_run, [`stream-regs/ab.md`](stream-regs/ab.md); MAX / Mapal, > 1: Mapal faster): b32 L 8192 f32
against MAX TF32 0.988 [0.987, 0.989] (OFF arm 0.948), b32 L 2048 f32 1.014 [1.012, 1.015] (Mapal faster than MAX
TF32), against MAX's x3 (f32-exact) 1.080 / 1.295; the bf16 rows
(0.48–0.79 against MAX bf16) are not moved by this step: their attention is the matrix-product stream, whose
unroll `stream-regs` leaves to LLVM.

## Replay

`rung_replay.tsv`: `stream-regs rtx-5080 A C on spill=64:5:212` (the cap the part's register file leaves 64
threads at 5 blocks holds none of the OFF arm's 212 registers, and the residency the rule derives is below 5:
`rules/tests.rs` cond `spill=`); the `distinct-price` line rewritten with this session's numbers, still `mixed`
(two losers). `rung_rules_replay`: 186 picked / 85 null / 19 mixed / 22 open.

## Adversarial review (2026-11-29)

Re-run of the smallest and a mid claimed win ([`lane-stream/review-ab.md`](lane-stream/review-ab.md), PROBE_REPS
30, ABBA, shipped code, value gates pass): `stream-regs` OFF / ON dec_b32_l2048_f8w 1.014 [1.014, 1.015] (claimed
1.010), dec_b32_l2048 1.028 [1.027, 1.029] (claimed 1.017) — explained by the same SASS: the OFF arm's
`b4xkb16:rt1g16t64` spills 108 / 120 B, the ON arm uses 115 registers (planned 157), no spill, 5 blocks declared
and 8 resident. `reg_cap` re-derived by hand at the probe's points (64 threads × 5 blocks: the busiest scheduler 3
warps, 16384 / 96 = 170, 168 at whole units) and the unit test passes. Unseen draws of
`stream_regs_fit_their_residency` (`MAPAL_STREAM_REGS_SEED` 5, 37, 99: 71, 68, 80 planned streams) hold realized ≤
planned with no spill. The slack (`STREAM_REG_SLACK` 40) is an estimate margin, 42 over the realized count at the
b32 stream; the declared residency there is set by shared memory, so the slack does not move it. Still open, as
reported: what separates `distinct-price`'s two losers (b32_l2048_f8w, b8_l2048_bf16).

**A test the step broke (fixed).** The full backend suite was not re-run on the final code; in review
`placement::placement_on_generated_programs` failed (generated program #9 of 24, `lanes-unroll off`): its OFF-arm check
asserted no `llvm.loop.unroll.count` anywhere in the device text, and the planned stream loops now carry one (a
generated decode loop's one-row attention streams as `b1xkb32:rt1g32t32` since the one-row fact, its unroll planned
`1x1`; with `stream-regs` off too the count is gone). The check now counts the unrolled loops of the kernels other
than the streamed units (`placement.rs` `lane_unrolls`, also the `unrolled-lane-loops` counter, which the stream
loops had inflated); the test passes. **Open:** at a one-warp block and full residency the cap is 80 registers
(`reg_cap(32, 24)`), so the planned count with its slack halves both loops to 1 — `llvm.loop.unroll.count 1`, LLVM's
own unroll disabled — on small streams no timed program has (the suite's FFMA streams are the LLM rows'); untimed.
