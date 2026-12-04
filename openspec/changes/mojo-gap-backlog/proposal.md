# Mojo gap backlog

## Why

`mojo-gap-fixes` (steps 1-5, end check 2026-11-30) closed most of the losses `benches/results/evidence/local-rtx-5080/mojo-gaps.md`
traced, and recorded what it did not build (`docs/sessions/2026-11-30-mojo-gap-fixes.md`, "Not built / partial" and
"Regressions"; `mojo-gap-fixes.md`, "Open"). The user queued all four groups on 2026-12-02. This change holds them as one
backlog, each item with the evidence that shows the gap, the missing fact or property, the rung and its OFF arm, and the
A/B protocol. Nothing here is built yet.

Where the gaps stand after the fixes (end check, `mojo-gap-fixes.md`): GPU rows against the fastest Mojo / MAX leg 61 faster
/ 4 no clear difference / 43 slower (before 58 / 5 / 45); step loops 1.01-1.12 of Mojo's time; stencil kernels still
1.3-1.6x slower than Mojo's at equal L2 state (`window-tiles.md`); CPU matmul 0.44-0.82 Mojo / Mapal; whole-machine sum
0.41 (`mojo-gap-fixes.md`).

## What changes (four groups, each item its own measured step)

**(a) GPU stencils.** The shared-memory staged window kernel: Mojo stages the window in shared memory with coalesced
loads, Mapal's threads load their own windows from L1 (`window-tiles.md`). Fact: a window's distinct footprint per block
(`TileSite::distinct` exists) read as a block tile with halo, against `Gpu` smem and L1 properties. Also `firew`'s two
kernels (the row-block unit refuses the FIR tile for its epilogue group, `row_block=y:placed`).

**(b) GPU attention / decode facts.**
- Causal guard facts: `tile_plan_post` on a guard arm comparing a lane index with a captured counter (the score map
  `r <= t -> fold | -1e9` is not a tile site; `mx` / `den` are whole folds no unit group holds) so causal / prefill / gen
  form a unit or stream group (`fill-along-k.md`).
- Row slices with a tile member (`lsm_32_8192`: `row_slices` returns `None` for any Tile member; Mapal 0.01633 ms against
  hand Mojo 0.0132 ms, `mojo-gaps.md`), which also gives decode's b = 1 unit (`row_block=s:cost:b1`) its split-KV form.
- A multi-row trip state's row folds on the device (`m` / `den` run on the host, `s` / `p` copied back each trip,
  `d2h=131072` a trip at 64 x 256, `refused=s->p:phase`: `host-issue.md`).
- From `endcheck-regressions.md` "What stays open": the split's price (double counts, no busiest-SM tail, P.V member priced
  at 256 blocks where 4096 launch), `sm-share` at long L (4.0 % high at L8192), a block alone on an SM (303 against
  315.8 measured), the `distinct-price` mixed rows.

**(c) GPU tensor tiles.**
- TF32 piece walk (`mma_walk` refuses `MmaFmt::Tf32`; the walk is `Kernel::segment`, `k_streamk.rs`).
- Realized-rate properties: rules price the matrix pipe at peak (`Gpu::clock_khz` 2.45 GHz against the 2.79 GHz the TF32
  pipe realizes; a warp tile's realized fraction 66-70 % small / 80-95 % large against cutlass 82-88 % / 96-103 %;
  `mojo-gaps.md` root cause 6).
- Ticketed fixup instead of atomic split + zero pass (root cause 5: 4096^3 f32 stream-K 64 MiB zero, TF32 S = 4 33.5 M RED
  + 13 us memset); the linear epilogue through a cut (root cause 4's `mlp_2048_tf32`); the `cvt.rn.tf32` operand
  rounding from `Caps` (root cause 7).
- From `endcheck-regressions.md`: confirm a 1 % site-table pick inside one process (about half the b1 processes run one
  96-block projection 15.6 % slower: a per-process GPU state, no pair rule over whole processes resolves a 1 % pick).

**(d) CPU.**
- Lane-split order-free whole folds (the CPU split path does not read `whole_fold`, `fold_combine`, `fold_tree_step`) and the
  ~1.6 us DAG hops around a host-only fold: the whole-machine sum (0.042 ms against Mojo's one-thread 0.030).
- The 6x4 register tile (`tile_i` 4 -> 6), `llvm.assume` on slice bounds, huge-page alignment of frame arrays
  (Mojo's allocator returns 2 MiB-aligned blocks), first-call cold placement (producer -> consumer placement is not a
  fact), a "free CPUs" property for pinning (saxpy whole machine), the `MAPAL_PIN=claim` default (the user's call).

## Rules every item follows (CLAUDE.md)

Intent before measuring (LLVM / PTX / SASS features, data movement); realized evidence (remarks, PTX, SASS, `ptxas -v`);
every timing difference cites the SASS / usage difference; breadth over the suite; a mixed result is a missing fact;
hardware as `TargetProfile` / `Gpu` properties, never a name or version; every rule has an OFF arm and a `rung_replay.tsv`
line; a property test over generated programs the change was not designed on; benchmarks are acceptance only.

## Evidence per item (the A/B protocol)

`benches/local/gpu_changed.sh <out> --off <rung>` times only the suite programs whose host or device text differs between
arms (equal text is null by construction), ABBA, Mapal at 30 runs, value gates first, 95 % interval + Mann-Whitney,
paired ratio beside the unpaired (`stats.py --arms`); one same-session re-time before a row is called slower
(`endcheck-regressions.md`); the full suite once per step as the safety net; the Mojo / MAX legs re-timed in the same
session (`comp_run.sh`); CPU rows through `cpu_numpy_mt.sh` / `cpu_shapes.sh` with the Mojo legs in the session. Raw
output goes to a release through `benches/gpu/archive_raw.sh`, never git.

## Not in this change

No spec deltas (`openspec validate` reports this: the backlog changes no capability requirement). `mojo-gap-fixes` and
`endcheck-regressions` stay as they are; items they marked open are carried here, not re-opened there.
