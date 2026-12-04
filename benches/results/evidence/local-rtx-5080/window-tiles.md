# window-tiles — the distinct-footprint fact and a register-blocked GPU window kernel (2026-11-29)

Step 1 of the Mojo gap fixes (`openspec/changes/mojo-gap-fixes/`), from [`mojo-gaps.md`](mojo-gaps.md) root cause 2
("GPU stencils"). RTX 5080 (sm_120), Mapal at `PROBE_REPS=30`, ABBA, value gates first, bench lock held, CPUs 0-7
pinned and idle; Mojo legs re-timed in the same session (`comp_run.sh`, `MOJO_LEGS=all`). Ratios are medians with the
95 % bootstrap interval and the Mann-Whitney p (`benches/local/stats.py`); a side wins only when the interval excludes 1
and p < 0.05. Raw output: `.claude/raw-evidence/local-rtx-5080/window-tiles/` (not in git).

## What changed

| piece | where | what |
| --- | --- | --- |
| fact | `mapal-ir` `algo/distinct.rs`: `TileSite::coords`, `distinct`, `distinct_whole`, `overlaps`, `row_reuse`, `sliding_runs`; `distinct_of` | an operand's address as independent coordinates over a block of `(I, Lane, K)` — plain affine terms, a window's `k÷div` / `k%div` taps, a mixed-radix site's digits (batch digits included); coordinates that overlap merge into runs (`(c, a) + (c·m, b) = (c, a + m·(b − 1))`, `m ≤ a`); exact where the rest are a mixed radix, else a bound. The backend's `reuse::i_reuse` moved here (`row_reuse`). A pure function of the `TileSite` the tile plans store on the graph |
| fact | `mapal-ir` `CategoryIr::clock_epoch` (stored, `FuncFacts.clock_epoch`) | per morphism, the clock reads before it in the walk order (`topo_order`) |
| pricing | `profile/target.rs:site_ns_at`, `profile/tiles.rs:site_bytes`, `func/gpu/cand_plan.rs:plan_shape` (`PlanShape.{da, db, l2}`) | the DRAM floor's operand bytes are each operand's distinct elements (fir: 16.8 MB, not 268 MB; the decode scores' K: every head panel, not one). Rung `distinct-price` (OFF: the dense view) |
| rule | `func/gpu/window_plan.rs:window_fit` (rung `window-tile`) | a site the FFMA tile does not take whose operand's axes overlap: `R × V` cells a thread, candidates `R ∈ {1,2,4,8} \| rows`, `V ∈ {1,…,16} \| c`, at most 32 accumulators and 2048 unrolled steps; registers = accumulators + the schedule's peak live operands + addressing, blocks an SM from `regs_per_sm`; each priced by `site_ns` with its loads and stores counted as the 128-byte wavefronts a warp touches, against the one-cell kernel's two loads a step. Forced geometry: `--geom=win_r=` / `win_v=` |
| lowering | `func/gpu/k_window.rs:Kernel::window_cells`, `window_plan.rs:win_sched` | straight-line: the block's base `ci·i0 + clane·l0`, every tap a constant offset; each distinct element loaded once in the schedule's order (16-byte vectors where the layout proves them and the vector stays inside the operand for every thread), each cell's `k` in order (the one-cell kernel's chain: bit-identical on every face); `.minnctapersm` holds ptxas to the sized residency |
| fence | `mapal-rewrite` `functor_laws::analyze_map_fusion_fenced`, `func/resident/cell_of.rs` (rung `clock-fence`, `RewriteOpts`) | no map fusion and no closed form evaluated in a cell across a clock read: work the program places before `time` stays before it |
| intents | `benches/gpu/intent.py` `window-tile`; `window` | FFMA per load ≥ 85 % of the schedule's, loads ≤ planned, LDG.128, `R·V·K` FFMA, no div/rem, the sized residency, no spill; OFF: ≤ 1 FFMA per load. `window` now checks FFMA per load ≥ 2 (the one-cell kernel's 0.5 is its MISMATCH) |

## Intent against realized (evidence.tsv of the timed run, `ab-window-tile2`)

| kernel | geometry | regs (planned / ptxas) | blocks/SM | SASS a thread | FFMA / LDG | intents |
| --- | --- | ---: | ---: | --- | ---: | --- |
| conv_2048_5 (ON) | 8 × 4 | 80 / 80 | 3 | 800 FFMA, 30 LDG.128 + 1 LDG, 8 STG.128, no div/rem, no loop | 25.8 | all ok |
| conv_2048_5 (OFF) | one cell | 40 | 6 | 25 FFMA, 50 LDG | 0.5 | `window` FFMA/LDG ≥ 2: MISMATCH (the gap) |
| fir_4194304_16 (ON) | 1 × 4 | 32 / 40 | 6 | 64 FFMA, 9 LDG.128 (LLVM merged the 3 tail scalars) | 7.1 | all ok |
| fir_4194304_16 (OFF) | one cell | 40 | 6 | 16 FFMA, 32 LDG | 0.5 | OFF check ok |
| ewconvew, firew (ON) | 8 × 4, 1 × 4 | as conv, fir | | + the epilogue (FMNMX / FMUL) | | all ok |

## A/B: `window-tile` ON against OFF (`gpu_changed.sh --off window-tile`: the 4 stencil programs differ)

| program | OFF ms | ON ms | OFF / ON [95 %] | p | null / ON |
| --- | ---: | ---: | --- | ---: | --- |
| conv_2048_5 | 0.0668 | 0.0188 | 3.545 [3.253, 3.602] | 2.9e-11 | 0.996 [0.907, 1.069] |
| ewconvew_2048_5 | 0.0804 | 0.0305 | 2.638 [2.490, 2.659] | 2.9e-11 | 1.032 [0.965, 1.051] |
| fir_4194304_16 | 0.0477 | 0.0181 | 2.630 [2.424, 2.786] | 2.9e-11 | 0.952 [0.907, 1.006] |
| firew_rowsum_2048x2048_16 | 0.0519 | 0.0236 | 2.200 [2.064, 2.276] | 2.9e-11 | 0.998 [0.936, 1.041] |

Explained by the SASS: the one-cell kernel is load-issue bound (50 / 32 LDG a cell at 0.5 warp-loads a clock: 57–64 /
37–41 µs predicted, 64–67 / 44–50 µs traced); the window kernel issues 31 / 9 loads for 32 / 4 cells (traced kernels
17–23 / 16–17 µs), at the L2 rate the operands' distinct bytes (33.6 MB) move.

**The geometry and the mixed first pick.** The first rule (loads counted as instructions) took 1 × 16 for the FIR
(14 loads for 16 cells): 1.857 [1.733, 1.938] over OFF, but forced geometries of the same build showed it the slowest
— 1 × 4 0.711 [0.657, 0.773] and 1 × 8 0.771 [0.727, 0.811] of 1 × 16 — and conv's 4 × 8 1.385 [1.366, 1.405] of its
8 × 4. What separates them: adjacent threads are `clane · V` elements apart, so a warp's 16-byte loads cover
`32 · V · e` bytes — 4 lines at `V = 4` (f32), 8 at 8, 16 at 16 — and the L1 serves a warp load a line at a time. The
rule now prices each load and store as the 128-byte wavefronts its warp touches (`win_wavefronts`, the calibrated
`lsu_ipc_pm` being one line a warp load) and takes 1 × 4 (fir, firew) and keeps 8 × 4 (conv): the table above.

## The step rows against Mojo (re-timed in the same session)

| row | Mojo ms | Mapal before | Mojo / before [95 %] | Mapal after | Mojo / after [95 %] | p |
| --- | ---: | ---: | --- | ---: | --- | ---: |
| conv_2048_5 | 0.0460 | 0.0668 | 0.688 [0.678, 0.693] | 0.0188 | 2.439 [2.237, 2.469] | 2.9e-11 |
| ewconvew_2048_5 | 0.0460 | 0.0804 | 0.573 [0.571, 0.582] | 0.0305 | 1.511 [1.428, 1.523] | 2.9e-11 |
| fir_4194304_16 | 0.0421 | 0.0477 | 0.884 [0.876, 0.921] | 0.0181 | 2.325 [2.213, 2.462] | 2.9e-11 |
| firew_rowsum_2048x2048_16 | 0.0280 | 0.0519 | 0.540 [0.522, 0.542] | 0.0236 | 1.188 [1.113, 1.195] | 2.9e-11 |

(> 1: Mapal faster.) The L2 states still differ (mojo-gaps "Measurement corrections"): Mapal's inputs are written by
its generators just before its clock (L2-warm), the Mojo legs flush 256 MB first. At equal L2 state the kernels are
conv 17–23 µs (Mapal, traced) against Mojo's 13.3–13.8 warm, fir 16–17 against 10.75–11.0: Mapal's kernel is within
1.3–1.6× of Mojo's (it was 3.5–4.4×). Mojo stages the window in shared memory with coalesced loads; Mapal's threads
load their own windows from L1. firew still runs two kernels: the row-block unit refuses the FIR tile for its epilogue
group (`flow/units.rs` `placed`, `row_block=y:placed`: unchanged by this step), so `h` (16.8 MB) is stored and re-read
by the row sum (12 µs traced).

## `clock-fence` (the ewconvew finding)

`ewconvew` timed its image's generator: map fusion merged `img` (a law placed before `time`) into `im` (a map after
it), and the fused generator ran inside the clock. Fixed generically by the clock epoch: no map fusion and no
closed-form evaluation in a cell across a clock read (`gpu_changed.sh --off clock-fence`: 2 suite programs differ).

| program | OFF ms | ON ms | OFF / ON [95 %] | p | null / ON |
| --- | ---: | ---: | --- | ---: | --- |
| ew_4096 | 0.0823 | 0.4141 | 0.199 [0.198, 0.200] | 2.9e-11 | 1.002 [0.999, 1.005] |
| ewconvew_2048_5 | 0.0301 | 0.0302 | 0.995 [0.981, 1.059] | 0.27 | 1.001 [0.990, 1.014] |

Not a speed rung: what the timed region holds. `ew_4096`'s OFF arm never read its inputs — `a` and `b` (made before
`time`) were recomputed from their laws inside the timed kernel, which wrote 64 MB; ON reads them (a cell `y = 3a + 2`,
a cell `z = y · b`: 320 MB). `ewconvew`: `img` generated before the clock, `im = 0.5·img + 0.25` a cell after it (the
cell costs what the fused generator did). Open: the post-clock chain `y → z` is two cells (a cell's captured
same-index producer is not evaluated in its reader: ADR-0027's headroom); one cell would move 192 MB.

## `distinct-price` (the decode scores' batch digits)

The pricing change moves no suite program (`suite_diff.py --base HEAD`: only the 4 stencils and the 2 fenced programs
differ) but 47 model-scale decode programs: with each operand's distinct elements, the decode scores' K is priced once
per head panel (256 panels, 134 MB at B32 L2048) instead of once, the split is no longer the cheaper plan, and the
decode attention takes the stream (`stream=s:cost:604353/167693` refused before; `ns_stream=605237 ns_split=664049`
now; 16 launches a program against 18). Timed: the 35 `dec` / `blkdec` programs (`_kvn` / `_kvx` not: their exact
CPU oracles alone ran past 40 minutes; same attention decision), 33 with a differing OFF arm:

| class | OFF / ON [95 %] (> 1: ON faster) |
| --- | --- |
| b8 (L 2048, 8192; f32, bf16w, f8w) | 1.029–1.057 (dec_b8_l8192_bf16w 1.057 [1.057, 1.058], dec_b8_l8192 1.047 [1.046, 1.047]) |
| b1 L 8192 (bf16, bf16kv, bf16w, f8w) | 1.003–1.021 |
| b1 L 2048, blkdec b1 | 0.999–1.002 (null) |
| b8 bf16 / bf16kv | 0.996–1.000 |
| b32 (L 2048, 8192) | 0.963–1.005 (dec_b32_l2048_f8w 0.963 [0.963, 0.964], dec_b32_l2048 0.993; b32_l2048_bf16w 1.005) |

Null bands 0.998–1.001, every value gate passes. **Mixed, so open:** the b32 rows lose with the same priced stream
(605 µs against a 664 µs split, the same bytes as b8 L 8192) because their stream geometry is `b4xkb16:rt1g16t64`
(16-key windows, 64-thread blocks) where b8's is `kb32:rt1g32t128`. The device time separates them (review CUPTI
traces, `window-tiles-review/dp-trace`, one decode step = one launch each): `dec_b32_l2048_f8w`'s stream kernel takes
656 µs against the split's 310 + 307 µs (the loss, 16 steps ≈ the 0.45 ms wall difference), `dec_b8_l8192_bf16w`'s
602 µs against 312 + 308 (the win). What separates them, in the SASS: the b32 stream kernel spills (ptxas 108 B
stored / 120 B loaded at `b4xkb16:rt1g16t64`, `.minnctapersm 5`, 168 registers; the evidence pass's `stream:on` and
`flow:on` "no spill" MISMATCH on all six b32 programs), the b8 one does not — the stream is priced at 605 µs and
runs at 656. The missing fact is the stream geometry's register budget (`stream/choice.rs`
admits a geometry ptxas cannot hold without spilling; `stream_ns` prices it unspilled) — the next step's
decode-attention work. The fact itself is the byte count; the rung stays on (13 rows win up to 5.7 %, 7 lose up to 3.7 %), replay
line `distinct-price … mixed`.

## Replay, tests

`rung_replay.tsv`: `window-tile rtx-5080 … on win=conv:2048:5`, `… win=fir:4194304:16` (the rule re-priced at the
measured sites, `rung_rules_replay` 183 picked / 84 null / 19 mixed / 22 open), `clock-fence … null` (not a speed
rung). Tests: `mapal-ir` `distinct_tests` (the stencils, a radix batch, the moved `i_reuse` oracles, 4000 generated
reads against enumeration); `mapal-backend-llvm --test window_tile`: 96 generated window programs (2-D taps up to 4 × 6,
FIRs with strided signals and dilated taps, epilogues in the body and as their own map) — the interpreter's bytes on
both arms in every emulator mode, the default face equal to the interpreter on both arms, forced `win_r=2` blocks, the
kernel intents (loads as planned, below two a step, `R·V·K` products, no loop); `mapal-rewrite --test clock_fence`
(the epochs, fusion fenced and across, the interpreter's output on both). Whole workspace (`benches/local/test_par.py`):
180 binaries, 1861 tests passed, 1 failed — `generic_fusion::window_conv_runs_on_the_device` asserted the one-cell
kernel; it now asserts the window kernel and its `window-tile` OFF arm's one-cell kernel, both the interpreter's
bytes (12 / 12 pass).

## Safety net (the whole suite, once, this step's build)

`gpu_bundle.sh` + `model_scale_run.sh` over the 35 suite programs (`PROBE_REPS=30`, Mapal legs only): every value gate
passes, no new intent MISMATCH against the round's bundle (`target/mojo-round/bS`: 156 before, 124 now; the window
OFF-arm mismatches live in the A/B bundle). Against the round's Mapal medians (another session): the changed
programs move as above (conv 3.60×, ewconvew 2.51×, fir 2.66×, firew 2.13× faster; ew_4096 0.197×, the fence); the
unchanged ones (equal text: the same objects) sit at 0.94–1.056 — the cross-session clock drift `mojo-gaps.md`
recorded (rowsum_4096 3.92 → 3.73 ms on the same binary there too). Tables: `window-tiles/`.

## Adversarial review (same day, after the step)

**Values.** The window generator (`testgen/window.rs`) now also draws a non-zero element offset of the window read
and of the taps (`x[… + off]`, `w[k + woff]`: the thread bases' residue modulo a vector, which the step's programs
never had — every base was 0), `f64`, a residual epilogue reading memory at the cell (`u + x[t]`), a second window
added in the body (a nested cell) and as its own map summed by a third (a linear site; checked again with the
`linear` rung on: a site table's kernel never carries a window launch), and a weighted checksum of every output
cell (`Σ out[t]·(t % 3 − 1)`, exact) beside the five printed cells. `MAPAL_WINDOW_SEED` / `MAPAL_WINDOW_CASES`
draw other sets: the default 96 plus seeds 1, 7, 42, 99, 200 (400 each) and 3, 11 (600 each) — 3296 programs, every
arm and emulator mode the interpreter's bytes; 1570 window kernels emitted (programs taking one at an offset 1066,
in `f64` 317; 26 site tables, the last 12 under the no-window-launch assertion). A mutation check (the kernel's base without the residue) fails the test at once; the step's generator would
have passed it.

**Genericity.** The fact is `mapal-ir`'s (`TileSite::distinct` / `overlaps` / `row_reuse`, pure functions of the
stored site; `clock_epoch` stored). Fixed: `win_wavefronts` read a literal 32-thread warp — now `Gpu::warp`; the
`WIN_ACC` comment's arithmetic (32 is an eighth of 255, not a quarter; it bounds the search, the property-derived
register budget admits). The CLI's `mapal build|run|dump-ir --gpu-off=clock-fence` did not reach the rewrite (only
the bench emitter honoured it); it does now (`dump-ir --static=off` on a two-map program: 2 maps fenced, 1 across).
Still literals: `WIN_ACC` 32, `WIN_STEPS` 2048, `WIN_ADDR_REGS` 12 (the last undercounts at conv 4 × 8: 4 B spilled).

**Measurements, re-run** (`window-tiles-review/ab-window-tile`, `gpu_changed.sh --off window-tile`: the same 4
programs differ, every object from the bundle cache — the tree emits the step's text; ABBA, `PROBE_REPS=30`, value
gates pass, intents ok on every ON kernel — `window-tiles/evidence-review-ab-window-tile.tsv`):

| program | OFF ms | ON ms | OFF / ON [95 %] | p | null / ON |
| --- | ---: | ---: | --- | ---: | --- |
| conv_2048_5 | 0.0679 | 0.0187 | 3.627 [3.310, 3.704] | 2.9e-11 | 0.987 [0.906, 1.089] |
| ewconvew_2048_5 | 0.0790 | 0.0322 | 2.456 [2.428, 2.626] | 2.9e-11 | 0.994 [0.970, 1.052] |
| fir_4194304_16 | 0.0475 | 0.0188 | 2.522 [2.420, 2.764] | 2.9e-11 | 0.964 [0.912, 1.101] |
| firew_rowsum_2048x2048_16 | 0.0531 | 0.0237 | 2.241 [2.047, 2.284] | 2.9e-11 | 1.000 [0.924, 1.064] |

Hand Mojo legs re-timed in the same session (Mojo / Mapal ON, > 1: Mapal faster): conv 2.458 [2.261, 2.491], ewconvew
1.436 [1.418, 1.514], firew 1.182 [1.098, 1.213], fir 2.228 [2.198, 2.448] (p ≤ 2.3e-9); against OFF 0.678, 0.584,
0.527, 0.883. The L2-state caveat above stands.

**Moved elsewhere.** The fence changes the rewrite of `pt_ew_2048`, `pt_pro_2048` and `pt_pro_4096` too (the same
map-before-`time` form); none is in the local timed suite. No CPU harness program moves.
