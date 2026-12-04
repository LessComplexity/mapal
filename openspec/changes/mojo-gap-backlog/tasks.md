# Tasks

Every task: intent first (machine-checkable, `benches/gpu/intent.py`), realized evidence (`evidence.py`), the explaining SASS
/ usage difference, the OFF arm, and an ABBA A/B on the changed programs only (`benches/local/gpu_changed.sh <out> --off
<rung>`), value gates first. Figures cite their document; documents are under `benches/results/evidence/local-rtx-5080/`
(`mojo-gaps.md` = G, `mojo-gap-fixes.md` = F, `endcheck-regressions.md` = E, `window-tiles.md` = W, `fill-along-k.md` = K,
`host-issue.md` = H, `lane-stream.md` = L, `stream-regs.md` = S, `cpu-tiled-matmul.md` = M, `cpu-index-layout.md` = I).
Rung names below are proposed; none exists yet unless marked (exists).

## (a) GPU stencils

- [ ] a1 Shared-memory staged window kernel.
  - Gap: conv_2048_5 / fir_4194304_16 kernels 1.3-1.6x slower than Mojo's at equal L2 state (conv 17-23 us traced vs 13.3-13.8;
    fir 16-17 vs 10.75-11.0) (W). Wall rows now beat Mojo (conv 0.40, fir 0.39, ewconvew 0.65, firew 0.83, F) only with
    Mapal's inputs L2-warm and Mojo's flushed (G "Measurement corrections"; W).
  - Missing fact: a block's distinct window footprint with halo (`TileSite::distinct`, `distinct_of` exist; the block-level
    query does not) against smem bytes per SM and the L1 hit rate a thread-private window gets (properties: smem, L1,
    `regs_per_resident_thread`). A mixed result between rows with and without reuse across the block's threads is a missing
    fact, not a threshold.
  - Rung: `window-smem`, OFF `--gpu-off=window-smem`; replay line in `rung_replay.tsv`.
  - Intent: coalesced global loads (vector width), LDS per FFMA down, no L1 window loads in the loop, smem and occupancy per
    the property; data movement: each distinct element read from global once per block.
  - A/B: conv, fir, ewconvew, firew (the changed programs), ABBA; judged at matched L2 state (a Mapal flush run matching
    Mojo's 256 MB, not yet built: G lists "stencils were not timed cold on the Mapal side") against the Mojo legs in one session.
- [ ] a2 Time the stencils cold on the Mapal side (a harness arm) so the equal-L2-state ratios (G: 4.4x, 3.5x, 4.4x before
  step 1; W: 1.3-1.6x after) rest on a matched flush, not on Mojo's warm-up reps.
- [ ] a3 `firew` second kernel: the row-block unit refuses the FIR tile for its epilogue group (`row_block=y:placed`,
  `flow/units.rs` `placed`); `h` (16.8 MB) is stored and re-read by the row sum, 12 us traced (W). Fact: admit an epilogue
  member in a placed unit (G root cause 4). A/B: firew (0.83 of Mojo's wall, F).

## (b) GPU attention / decode facts

- [ ] b1 Causal guard facts.
  - Gap: causal_1024_256 1.05, prefill_1024_512_256 1.02, gen_1024_512_256 1.01 of the fastest Mojo leg; decode 1.12 (F);
    causal / gen / prefill at their 5-launch host floor (8.47 against 8.45 us a trip, H "Open").
  - Missing fact: a guard-armed post (`tile_plan_post` on a guard arm comparing a lane index with a captured counter; every
    read in bounds over the whole iteration space, `bounds_proof` gating the arm) and one-row groups whose row folds are
    whole folds (`mx`, `den`) in `unit_plan` / `stream_plan` (K "Causal / prefill / gen attention"). mapal-ir query + test.
  - Rung: `guard-post`, OFF arm; also the x-row range cell the retained K / V row pass could compute at the read (H: 0.84 us
    on the device plus a launch; needs a tile-operand prologue and a fact that the carry's other rows are never read again).
  - Intent: launches a trip below 5 (H), no stored score matrix. A/B: causal, gen, prefill, decode; intent vs realized PTX.
- [ ] b2 Row slices with a tile member.
  - Gap: lsm_32_8192 Mapal 0.01633 ms against hand Mojo 0.0132 ms (G; ratio 1.24 in `mojo.md`), three launches, gaps of
    3.33 + 0.51 us after dependent launches (G); decode's b = 1 unit refused (`row_block=s:cost:b1`) (K).
  - Missing fact: slicing a tile's lanes in the unit's tile phase (`gen_slices.rs:tile_phase` columns offset by the slice)
    and a consumer tile's fold over the sliced axis combined by `fold_combine`'s law; one-row realization with threads along
    the tile's own `k` and `c` (K: a one-warp block is below the 2-warps-a-scheduler latency floor). `row_slices` returns
    `None` for a Tile member today.
  - Rung: `slice-tile`, OFF arm. Also unblocks split-KV for one query row (lane-stream's admitted layout was never cheaper
    on the 5080, L).
  - A/B: lsm_32_8192, lsm_4_32768 (its refusal is `row_block=s:budget`, unexplained, G "Not covered"), decode, b1 LLM rows.
- [ ] b3 A multi-row trip state's row folds on the device.
  - Gap: `m` / `den` run on the host, `s` / `p` copied back each trip (`d2h=131072` a trip at 64 x 256), no unit on either
    arm, "worth more than this step's two launches where it occurs" (H "Adversarial review").
  - Missing fact: a row fold over a device-made array inside a loop is a device candidate (`cell_plan` / placement `bytes-place`
    reading `access_plan` bytes). Data-movement intent: no host-device copy the dataflow does not require. The generator
    `trip_unit_wide_strategy` (multi-row trip states 2-8 rows) is the property-test base.
  - Rung: `trip-rowfold`, OFF arm. A/B: programs whose text moves (none of the timed suite is known to hit it: find them with
    `gpu_changed.sh` first).
- [ ] b4 Carried from E "What stays open":
  - Split price: remove the double counts (tile member's stored rows added to its site price, a crossing value read once per
    reading member: 664 -> 645 against 627 measured at L2048) and price the geometry the realization launches (the P.V member
    launches 4096 blocks, priced at 256); every stream decision moves, so its own suite-wide A/B.
  - `sm-share` at long L: a per-SM DRAM share that drifts as the run goes on (L4096: 6.04 us a window first half, 5.63 third
    quarter) has no property; price 2573 us at L8192 against 2473.4 [2396.6, 2525.7] measured (4.0 % high), bimodal session
    2.5 % low. Needs a calibrated property (`calib.cu`) before any rule reads it.
  - A block alone on an SM (b16: 1-2 blocks an SM): no property for the loaded latency (303 against 315.8 measured).
  - `distinct-price` mixed rows: llm_dec_b8_l2048_bf16 0.997 (null, E), the f8w row now 1.4 % faster after `sm-share` (E).
  - Value gate first on each; mixed rows are missing facts: record what separates L2048 from L8192 (E: the stream grows
    sub-linearly, no L-independent term).

## (c) GPU tensor tiles

- [ ] c1 TF32 piece walk.
  - Gap: TF32 GEMM rows 1.01-1.25x by row, up to 1.47x by kernel against cuBLAS from Mojo (G); tile rounds quantized: m2048
    n6144 10 vs 9.14 rounds (x1.08), m128 n28672 3 vs 2.67 (x1.09), the `mlp` epilogue GEMM 4 vs 3.05 (G).
  - Missing fact/property: none new in mapal-ir (`mma_walk` / `MmaWalk` exist for 16-bit); the walk's realization
    (`Kernel::segment`, `k_streamk.rs`) lacks the `Tf32` kernel and `mma_walk` refuses `m.fmt == MmaFmt::Tf32`
    (`mma_plan.rs`). Priced by `atomic_ops_per_ns` and `fill_bytes_per_ns`.
  - Rung: `tf32-walk`, OFF arm; replay `mma_walk_replay` extended with the TF32 lines.
  - Intent: HMMA TF32 count per CTA, tiles on the busiest SM = `ceil(tiles / sms)`. A/B: the TF32 `pj_m128_*`, `pj_m2048_*`,
    `mlp_2048_tf32`, `mlp2_2048_tf32` rows. Not measured: `mlp` gain from carrying the 0.5 epilogue through the cut (estimated
    0.74 ms, G "Open").
- [ ] c2 Realized-rate properties.
  - Gap: small TF32 tile realizes 66-70 % of the pipe against cutlass 64x64_16x6's 82-88 %, large 89-95 % against 96-103 %
    (G); `Gpu::clock_khz` 2.45 GHz applied to a pipe that realizes 2.79 GHz (60.1 Tflop/s), so `matrix_flops_per_ns` is about
    12 % low (G root cause 6).
  - Missing property: the matrix pipe's measured flops per ns (not FFMA clock x flops per clock) and a warp tile's realized
    fraction by geometry x warps x stages (`calib.cu` / `mma_calib.cu`, like `place.eff`), read by warp-fill
    (`tp_mma.rs`), `mma_pieces` / `MmaCut::ns` and `split_rate_pays`. Every cited rung line replayed (`rung_rules_replay`).
  - Open in G: the per-SM efficiency residual is unexplained (ruled out: DRAM residency, cp.async depth, panel / barrier
    count, conversions 1.4 %, L2 prefetch hint); separating it needs stall counters (ncu is not available here) or an emitter
    arm with software-pipelined fragments. Do the arm first, then the property.
  - Rung arms to measure: software-pipelined fragments, XOR-swizzled unpadded panels (6 x 8 KB at 2 CTAs/SM), TF32 residency
    below the register maximum (G generic direction). Mixed rows (cuts that lost: m128 n28672 0.744-0.764 vs 0.696) feed the
    property, not a threshold.
  - Also the `cvt.rn.tf32.f32` choice from `Caps` (one F2FP against `cvt.rna`'s two instructions: -1 %, 0.400 -> 0.395, G).
- [ ] c3 Ticketed fixup instead of atomic split + zero pass.
  - Gap: 4096^3 f32 stream-K 64 MiB zero pass (70-74 us inside the clock); TF32 S = 4 33.5 M RED + 13 us memset; m128 k4096 S = 8
    7 us in the iter; mm_4096 1.10, rowsum_4096 1.12, softmax_rows_4096 1.11 of Mojo (G; about 4-5 points are cross-session
    clock drift, so the row ratio is judged same-session only).
  - Missing fact: tiles a CTA owns whole stored plainly, only remainder pieces fix up through a workspace + ticket (the
    `k_streamk.rs` Ticket generalised, `Combine::Atomic` in `mma_combine`); priced by `DeviceCost` rates (`split_cell_ps`).
  - Rung: `ticket-fixup`, OFF arm. Intent: no output zero pass, REDG per thread down. A/B: the f32 4096^3 rows, TF32 S >= 2 rows.
- [ ] c4 Linear epilogue through a cut: `epi_order` turns the atomic and workspace splits off for a non-post epilogue group
  (mlp_2048_tf32 416 vs 369 us for its cut twin, G); fact: the member distributes over the fold's `+` (`fold_combine`
  `DepLaw::Factor`, extended to post-fold members in mapal-ir if it does not cover them). Rung `epi-linear`, OFF arm.
- [ ] c5 Confirm a 1 % site-table pick inside one process.
  - Gap: b1 rows `llm_dec_b1_l8192_bf16` / `_bf16kv` 0.982 / 0.986 (F), two sites' picks (E): pairs of whole processes cannot
    confirm through the per-process GPU state (device step 156.9 or 166.3 us; one 96-block projection 59.9 against 69.3 us,
    +15.6 %, any CPU, same SM clock) (E).
  - Missing fact: what the state is (operands' physical placement is the lead, not shown) as a property; or a runtime hook
    alternating the pick each step. Protocol: `confirm_pick.py` / `paired.py` as shipped (99 % interval, 8-24 pairs).
  - A/B: the b1 rows in a quiet session under the shipped rule (E: not verified).
- [ ] c6 Harness items from E: `gpu_run.sh` takes the bench lock (H: two of three rounds overlapped); the evidence checks that
  pass what they should catch (`prefetch` passes any positive cover, `window` intents never check FFMA per load, nothing
  compares `plan.ns` with the CUPTI kernel time: G "Measurement corrections").

## (d) CPU

- [ ] d1 Lane-split order-free whole folds and the DAG hops.
  - Gap: whole-machine sum 0.41 Mojo / Mapal (Mapal 64 threads 0.042 ms against Mojo's one thread 0.030); one-thread sum
    0.91 [0.90, 0.92] (0.0326 vs 0.0298) (F, I). ~1.6 us of DAG hops around a host-only fold.
  - Missing fact: none new (`whole_fold`, `fold_combine`, `fold_tree_step` exist); the CPU split path does not read them.
    Lane partials + tree, order free by the default face (ADR-0049). Rung `lane-fold`, OFF arm. Intent: asm vector width,
    lanes used, no host fold of the whole array.
  - A/B: `cpu_shapes.sh` sum / saxpy / FIR (31 cycles) and `cpu_numpy_mt.sh`, Mojo legs in the session; judged beside the
    `MAPAL_PIN` default.
- [ ] d2 The 6x4 register tile: `tile_i` 4 -> 6 (24 accumulators where 16 are used: 2-3 % on one core; M) — `tile_i` is shared
  with the conv and FIR rungs and the slice quantum, so derive it from the register file (a property), per rung. Matmul
  1024 / 2048 / 4096 at 0.44 / 0.68 / 0.82 of Mojo (F). Rung `reg-tile`, OFF arm; asm: accumulators, spills.
- [ ] d3 `llvm.assume` on slice bounds (I "Not built"): expose `bounds_proof` ranges to LLVM; asm bounds checks gone.
- [ ] d4 Huge-page alignment: Mojo's allocator returns 2 MiB-aligned blocks, every array THP-backed (G); Mapal's frames are
  now line-aligned (`line-align`, I). Property: huge-page size and THP availability from sysfs next to `TargetProfile::smt`;
  rung `huge-align`, OFF arm. The one-thread sum's remaining 9 % (I) is its test.
- [ ] d5 First-call cold placement: generators write `a` / `b` row ranges on every CCD and each panel slice reads across the
  fabric (M "Open"); producer -> consumer placement is not a fact yet. Mapal times its first call, Mojo its fourth (G).
  Fact in the placement plan (`path_plan` + `access_plan` writers), not a flag. A/B: first-call vs steady matmul and
  nn 512 rows (the sub-millisecond ones, 0.53-0.56 of Mojo, M).
- [x] d6 A "free CPUs" property for pinning: saxpy whole machine regressed under pinning (`MAPAL_PIN=0` / ON 0.63 [0.45, 0.76]);
  on CPUs 8-31,40-63 the pinned binary is 0.048 ms against 0.161 on the default order (I): the cost is CPUs other work
  occupies. Property: a per-CPU busy share at pool start or the kernel's housekeeping / IRQ masks (candidates, I).
  - Done (per-task-placement, 2026-12-04; ADR-0054): the separating fact was not free CPUs but where a task's bytes
    live — saxpy's lanes, producers and frame in one L3 domain run 2.0–4.4× faster than spread, pinning inside it adds
    nothing; `static` / `claim` put the lanes in domain 0 and the frame where `exec` started (bimodal saxpy, cross-CCX
    fills 5–80 k vs 159–173 k). The busy-CPU property is built as the load view (`mapal-rt` `load.rs`: `/proc/stat`
    window, own lanes subtracted, ≥ 50 % other work not a home); homes are core masks (a lane escapes to its sibling).
    Same-session ABBA, old default ÷ new: saxpy 2.80 [2.56, 3.11]
    (`benches/results/evidence/local-rtx-5080/per-task-placement.md`).
- [x] d7 Decide with the user, then measure: `MAPAL_PIN=claim` as the default (claim / default 0.58-0.71 on the memory-bound
  whole-machine rows alone on the machine; M, F) and the claim's remaining gap to static (FIR, sum, 2-layer 512). Not a
  compiler decision until the user says; a machine without SMT is unmeasured (M).
  - Decided (the brief, 2026-12-04): not `claim` — per-task placement from a compiler descriptor
    (`mapal_par_place`) and per-worker homes on the ranked order (ADR-0054). claim ÷ new default: saxpy 4.36, conv2d
    2.67, transpose 1.49, sum 1.72, FIR 1.11 [0.96, 1.24] (null), mm / nn 1.00–1.29; the old default ÷ new: shapes
    1.36–2.80 (gather null), mm / nn 1.03–2.66 (mm4096 null). A machine without SMT stays unmeasured.
- [ ] d8 `panel-kc` (off, loses where it fires: 4096^2 26.8 vs 20.8 ms, M) and the missing loaded-core L3 bandwidth property:
  explain the loss by asm before the rule is revisited; 4096^2 stays at 0.84 Mojo / Mapal until then.

## End check

- [ ] z1 One table per optimization per arch: intended vs realized (LLVM remarks, PTX / SASS / asm, `ptxas -v`), how it turned
  out in time; the Mojo / MAX legs and the CPU harnesses re-run in one session; GPU suite counts against 61 / 4 / 43 and
  32 / 43 / 45 (F); the full workspace tests (bounded: `CARGO_BUILD_JOBS=12 RUST_TEST_THREADS=12`).
