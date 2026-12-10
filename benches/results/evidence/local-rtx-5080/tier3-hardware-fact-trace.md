# Tier 3 Cross-Hardware Fact-Trace Optimizations — Evidence Pass

Date: 2026-12-10
Hardware measured live: RTX 5080 (`sm_120`, CUDA 13.5) + Threadripper 9970X (`Zen 5`, 32C/64T AVX-512)
Cross-arch SASS verified (`ptxas -v` + `cuobjdump -sass`): RTX 5080 (`sm_120`), H100 SXM (`sm_90a`), A100 SXM4 (`sm_80`), RTX 4090 (`sm_89`), RTX 3090 (`sm_86`)
Baseline: Post-Tier-2 `main` (`5a702adf`)

## Scope (Tier 3 Items 11–13)

1. **Item 11 — Hopper `sm_90a` `2×1` CTA Cluster TMA Multicast + 1-Consumer `ws_persist` + TF32 `mma_walk` Stream-K** (`crates/backends/llvm/src/profile/{tiles.rs, tp_wgmma.rs}`, `crates/backends/llvm/src/func/gpu/{k_mma.rs, mma_plan.rs, k_wgmma_ws.rs, k_naive.rs, kernel_geom.rs, device_text.rs, launch_rules.rs, launch_lines.rs, tests/{t_arith.rs, t_plans.rs}}`, `crates/mapal-rt/gpu/{mapal_gpu_modscan.inc, mapal_gpu_launch.inc}`):
   - **Item 11A (TF32 `mma_walk` stream-K + `Kernel::ticket` epilogue):** Added full `streamk` (`self.segment`, predicated prologue, `mma_walk_store` + `Kernel::ticket`) and non-power-of-two ring-counter PHIs (`use_ring = !g.stages.is_power_of_two()`) to `k_mma.rs`, admitting `MmaFmt::Tf32` in `mma_plan.rs::mma_walk` with the machine-fact L2 gate `!(site.rows > bm && distinct_operands > gpu.l2_keep_bytes()) && mma_pieces == 1`. Eliminates wave quantization on wide skinny TF32 projections (`m128_n28672_k4096_tf32`) without destroying cross-row `B` L2 reuse on multi-row DRAM-bound GEMMs.
   - **Item 11B (Hopper `sm_90a` `2×1` CTA Cluster TMA Multicast + 1-consumer `ws_persist`):** Wired `GpuWgmmaTile::cluster_x` (`"nvvm.cluster_dim"="2,1,1"`, `.reqnctapercluster 2, 1, 1`, `CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION` in `cuLaunchKernelEx`) gated on `gpu.caps.bulk.multicast && w.ws && w.direct && w.ctas == 0 && w.a_home == Home::Smem && raster == 1 && gx >= 2 && gx % 2 == 0 && op_bytes > gpu.l2_keep_bytes()`. CTA 0 multicasts operand `A` via `cp.async.bulk.tensor.{2d,3d}...multicast::cluster` (`UTMALDG.2D.MULTICAST` in `sm_90a` SASS) with `mapa.shared::cluster.u32` + `mbarrier.arrive.shared::cluster.b64` (`SYNCS.ARRIVE.TRANS64.RED`) and symmetric entry/exit cluster barriers (`UCGABAR_ARV` / `UCGABAR_WAIT`). Enabled `ws_persist` on 1-consumer (`w.groups == 1`) warpgroup tiles when `ws_persist_pays`.
   - **Note on `sm_120` `bulk_stage`:** Evaluated `--gpu-on=bulk-stage` on RTX 5080 and confirmed a 6× regression (`1.33 → 8.80 ms`) because `k_mma.rs`'s `bulk_stage` issues 144 tiny 1D row-by-row `cp.async.bulk` copies/stage (~197 ns/copy) rather than 2D tensor maps; kept `bulk_stage: false`.

2. **Item 12 — Tensor-Core Implicit-GEMM (`convmc`) + Cooperative SMEM-Halo `k_window`** (`crates/backends/llvm/src/rules.rs`, `crates/backends/llvm/src/profile/{geom.rs, tp_mma.rs}`, `crates/backends/llvm/src/func/gpu/{k_core.rs, k_mma.rs, k_mma16.rs, combine_plan.rs, mma_plan.rs, launch_rules.rs, launch_lines.rs, window_plan.rs, k_window.rs, gpu.rs}`, `crates/backends/llvm/tests/window_tile.rs`, `benches/gpu/knobs.json`):
   - **Item 12A (`convmc` TF32 Tensor-Core Implicit-GEMM + Stream-K):** Enabled `tf32_radix: true`; filtered `(warps_y, warps_x)` factor pairs in `tp_mma.rs` by exact divisibility of `(rows, c)` first (`warps_y=1, warps_x=4` for `rows=64`); passed `rungs.fill || rx.is_some()` in `launch_rules.rs` so `convmc` shrinks `nt: 8→4` to saturate SMs (`gx=196, block=128, stages=3`); added 32-bit `digits_bounded` in `k_core.rs` to eliminate 64-bit `IMAD.HI` divisions on `/ 9`, `% 3`; cached `radix_at` per column slot and `k` digit decomposition per row in `k_mma.rs` (16× fewer digit decompositions); enabled `mma_walk` stream-K on `radix_tf32` (`ro` support in `mma_walk_store`, `TileSite::distinct_whole` operand traffic `6.89 MB` vs `57.8 MB`, and `0.65×` `cp.async.4` panel rate pricing).
   - **Item 12B (Cooperative SMEM-Halo `k_window`):** Added `WinHalo` (`win_halo=1d` and `win_halo=2d`, both unrolled and looped for arbitrary tap counts past `WIN_STEPS`) to `window_plan.rs` and `k_window.rs`, with divide-free 2D CTA grid coordinates, aligned bulk `LDG.128`/`LDG.64`/`LDG.32` -> `STS`, divide-free right-halo load, single `barrier0()`, bank-conflict-free 128-bit `LDS.128` sliding/rotating register windows, and bit-exact ascending `k = 0..site.k` accumulation. Gated strictly by physical facts where CTA staging pays for `BAR.SYNC` + `STS`: (a) register-only refused (`k` past `WIN_STEPS`), (b) 1D high halo load amplification (`k >= 32 && rw.loads >= 16`), (c) 2D stencils where register-only collapsed (`k >= 64 && (rw.r < 2 || rw.v < v_w)`), or (d) DRAM-cold windows (`distinct_bytes > l2_keep_bytes()`). Verified bit-exact across 96 generated programs + 6 dedicated 1D/2D SMEM-halo oracle cases in `window_tile.rs`.

3. **Item 13 — Unified `mapal-place` Unification, CPU `Lowering`, Hopper Multicast Eval, & Soundness Fix** (`crates/mapal-place/src/eval.rs`, `crates/backends/llvm/src/place.rs`, `crates/backends/llvm/src/place/{emitter.rs, flow.rs, launch.rs, lowering.rs, lowering_cpu.rs, machine_cpu.rs, search.rs, site.rs, tests_cpu.rs}`, `crates/backends/llvm/src/func/gpu/k_mma16.rs`, `crates/backends/llvm/src/rules/tests.rs`):
   - **Hopper Cluster Multicast & TF32 Walk / Radix Space Coverage:** Modeled `Schedule.cluster` / `Schedule.multicast` in `mapal-place/src/eval.rs` (dividing operand re-reads beyond cold-miss floor `once_a`/`once_b` and per-panel L2 feed by cluster factor while preserving `evaluate_floor <= evaluate`), wired `"cluster_x"` into `WGMMA_WS` in `place/emitter.rs` and `place/launch.rs`, and unblocked TF32 `Walk` + `tf32_radix` MMA + `WinHalo` round-tripping in `place/{lowering.rs, site.rs, launch.rs}`. Result: **172,449 / 172,449** distinct rules' launches across all 8 GPU profiles × 4,272 emissions pass `rules_launches_are_points_of_the_space` (`0` outside), and `place_replay` `dram` residual tightened from **`217‰` down to `192‰`**!
   - **Cost-Guided Stay-Freeing Flow Maps (`place/flow.rs`):** Upgraded `map_on` from greedy seed-0 `place` to cost-guided multi-seed `place_best` (with `Map::tighten` + time-aware stay freeing `keep_stays: false`).
   - **CPU `Lowering` (`place/lowering_cpu.rs` + `machine_cpu.rs`):** Added honest `Res::Slots` (`smt`) and `Res::Regs` (`vec_regs`) resources to `cpu_machine(p)` and implemented `CpuEmitter` (`cpu-tile` micro-kernel `mr × nr × kc`, `mc × nc` over `cpu_machine`) + `search::search_cpu` (verified across `generic`, `native`, and `raptorlake-inline` in `place::tests_cpu`).
   - **Live RTX 5080 Evidence Pass on Experimental Placement Rungs (HONEST GATING):**
     - `--gpu-on=machine-place`: won `+4.7%` on `pt_pj_m1_n4096_k14336_bf16` (`0.0816 → 0.0780 ms`) and tied on all dense GEMMs/prefills (`pt_mlp_2048`, `pt_twin_2048`, `pt_llm_pre_t2048_bf16`, `pt_llm_blkpre_t2048_bf16`), **but regressed `-7.6%` (`9.05 → 9.80 ms`) on `pt_llm_blkdec_b1_l4096_bf16`** because `site_of` models `radix=b group=4` GQA decode attention (`32×128×4096`) as `batch=1, kcut=false`, suppressing `SplitWorkspace` (`S=128`, 1024 CTAs) and dropping `P·V` to `64 CTAs` (`2 blocks/SM`). Kept opt-in (`machine_place: false`) until `batch`/`group` GQA modeling lands in `site_of`.
     - `--gpu-on=plan-cost`: regressed `-19.5%` on `pt_pj_m1_n4096_k14336_bf16` (`0.0799 → 0.0992 ms`) and `-2.7%` on `pt_mlp_2048`; kept `false`.
     - `--gpu-on=retain-delta` and `--gpu-on=streams`: 0 changed emissions across all 12 core suite benchmarks and `examples/llama.mapal`; kept `false`.
   - **Bonus Soundness Catch (`k_mma16.rs` XOR Swizzle Guard):** Caught by `wgmma16::deep_stages_equal_the_warp_tile` (`bn = 8` narrow `bf16` tile where `ldmatrix_pad(8) == 0`): `swz_a`/`swz_b` enabled `c ^ (r & 7)` swizzling whenever `pad == 0` without checking `row_elems >= 32 && row_elems.is_power_of_two()`, causing adjacent rows to alias in SMEM. Fixed to require `row_elems >= 32 && row_elems.is_power_of_two()`.

## Live Evidence Summary

### RTX 5080 (`sm_120`, Interleaved ABBA `n=10+10`, Post-Tier-2 vs Final Tier 3, Value-Gated)

| Category | Benchmark | Post-Tier 2 (ms) | Post-Tier 3 (ms) | Speedup | 95% Bootstrap CI | MW `p` | Value Gate & Realized SASS / `ptxas -v` |
|---|---|---:|---:|---:|---:|---:|---|
| Item 11A | `pt_pj_m128_n28672_k4096_tf32` | `0.7032` | **`0.6400`** | **1.099×** | `[1.026, 1.169]` | `0.0140` | bit-exact (`rel=0.0`), `218` regs, `0` spills; TF32 `mma_walk` stream-K removes wave tail |
| Item 11A | `pt_pj_m2048_n4096_k14336_tf32` | `4.7211` | **`4.3587`** | **1.083×** | `[1.025, 1.144]` | `0.0036` | bit-exact (`rel=0.0`), `192` regs, `0` spills; L2-gated multi-row TF32 GEMM |
| Item 11A | `pt_pj_m2048_n4096_k4096_tf32` | `1.3304` | `1.3322` | `0.999×` | `[0.997, 1.001]` | `0.0640` | bit-exact (null; L2 gate preserves ordered `B` reuse) |
| Item 11A | `pt_llm_blkpre_t2048_tf32` | `19.5785` | `20.0550` | `0.976×` | `[0.943, 1.043]` | `0.8501` | bit-exact (statistically null, `p=0.85`), `228` regs, `0` spills |
| Item 12A | `pt_convmc_8_64_56_3_tf32` | `0.0843` | **`0.0607`** | **1.389×** | `[1.347, 1.411]` | `0.0002` | `rel=7.4e-4`, `150` regs, `0` spills; `HMMA.1688.F32.TF32` + stream-K `168×42` (`stages=3`, 32-bit radix digits) |
| Item 12A | `pt_convmc_8_128_56_3_tf32` | `0.3267` | **`0.1757`** | **1.859×** | `[1.706, 1.921]` | `0.0002` | `rel=3.0e-3`, `204` regs, `0` spills; `HMMA.1688.F32.TF32` implicit GEMM |
| Item 12A | `pt_convmc_8_256_56_3_tf32` | `0.8931` | **`0.6290`** | **1.420×** | `[1.416, 1.424]` | `0.0002` | `rel=1.7e-3`, `204` regs, `0` spills; `HMMA.1688.F32.TF32` implicit GEMM |
| Item 12A | `pt_convmc_8_64_112_3_tf32` | `0.2560` | **`0.1937`** | **1.321×** | `[1.304, 1.325]` | `0.0002` | `rel=1.7e-3`, `230` regs, `0` spills; `HMMA.1688.F32.TF32` implicit GEMM |
| Item 12A | `pt_convmc_8_64_56_3` (exact f32) | `0.0840` | `0.0818` | `1.027×` | `[0.964, 1.046]` | `0.9097` | bit-exact (null; exact f32 stays on FFMA tile) |
| Item 12B | `synth_fir_4m_k64` | `0.0317` | **`0.0265`** | **1.198×** | `[1.173, 1.229]` | `0.0002` | bit-exact (`rel=0.0`), `40` regs, `0` spills; `win_halo=1d` cuts `LDG 33 → 4` + bank-free `LDS.128` |
| Item 12B | `synth_fir_4m_k1024` | `0.8756` | **`0.2291`** | **3.822×** | `[3.787, 3.832]` | `0.0002` | bit-exact (`rel=0.0`), `40` regs, `0` spills; looped `win_halo=1d` cuts `LDG 1281 → 10` (`128×` fewer global loads) |
| Item 12B | `synth_conv_2048_17` (`17×17`) | `0.1222` | **`0.0942`** | **1.297×** | `[1.270, 1.308]` | `0.0002` | bit-exact (`rel=0.0`), `122` regs, `0` spills; looped `win_halo=2d` restores `4×4` tile (`LDG 158 → 11`) |
| Item 12B | `synth_conv_2048_21` (`21×21`) | `0.1820` | **`0.1396`** | **1.303×** | `[1.295, 1.318]` | `0.0002` | bit-exact (`rel=0.0`), `128` regs, `0` spills; looped `win_halo=2d` restores `4×4` tile (`LDG 237 → 16`) |
| Item 12B | `pt_fir_4194304_16` | `0.0175` | `0.0178` | `0.984×` | `[0.876, 1.014]` | `0.1041` | bit-exact (null; L2-hot `k=16` stays register-only, `40` regs) |
| Item 12B | `pt_fir_16777216_16` | `0.1703` | `0.1715` | `0.993×` | `[0.955, 1.012]` | `0.3075` | bit-exact (null; DRAM-saturated `win_halo=1d`, `38` regs, `0` spills) |
| Item 12B | `pt_firew_rowsum_2048x2048_16` | `0.0249` | `0.0255` | `0.978×` | `[0.927, 1.002]` | `0.0539` | bit-exact (null; stays register-only) |
| Item 12B | `pt_conv_2048_5` | `0.0187` | `0.0188` | `0.992×` | `[0.966, 1.018]` | `0.3847` | bit-exact (null; L2-hot `5×5` stays `win=8x4` register-only) |
| Item 12B | `pt_ewconvew_2048_5` | `0.0297` | `0.0326` | `0.911×` | `[0.814, 1.026]` | `0.0640` | bit-exact (null; `p=0.064`, identical `win=8x4` register-only kernel) |
| Item 12B | `synth_conv_4096_5` (`4096²`) | `0.1730` | `0.1735` | `0.997×` | `[0.981, 1.015]` | `0.9698` | bit-exact (null; DRAM-saturated) |
| Breadth | `pt_pj_m2048_n4096_k14336_bf16` | `2.1205` | `2.1196` | `1.000×` | `[0.935, 1.072]` | `0.4727` | bit-exact (`230` regs, `0` spills) |
| Breadth | `pt_llm_pre_t2048_bf16` | `2.3769` | `2.3785` | `0.999×` | `[0.929, 1.075]` | `0.5205` | bit-exact (`253` regs, `0` spills) |
| Breadth | `pt_llm_blkpre_t2048_bf16` | `8.9068` | `9.1024` | `0.979×` | `[0.938, 1.095]` | `0.3847` | bit-exact (null, `p=0.38`, `253` regs, `0` spills) |
| Breadth | `pt_llm_blkdec_b1_l4096_bf16` | `9.0571` | `9.0543` | `1.000×` | `[0.969, 1.038]` | `0.7337` | `rel=3.1e-3`, `207` regs, `0` spills |
| Breadth | `pt_mlp_2048` | `0.8882` | `0.8852` | `1.003×` | `[0.997, 1.007]` | `0.4727` | bit-exact (`255` regs, `0` spills) |
| Full LLM | `llama-3.2-1b` (`f32kv`, 128 tok) | `3.4071` | **`3.3592`** | **1.014×** | — | — | **128/128 bit-exact** (`297.7 tok/s`, TTFT `224.1 ms`) |
| Full LLM | `llama-3.2-1b` (`bf16kv`, 128 tok) | `3.0399` | **`3.0361`** | **1.001×** | — | — | **`329.4 tok/s`** (TTFT `222.9 ms`; 72/128 exact greedy prefix before `RED.E.ADD.F32` tie-break) |

### Threadripper 9970X CPU Sanity ABBA (`par=32`, `n=8+8`, Post-Tier-2 vs Final Tier 3)

| Benchmark | Post-Tier 2 (ms) | Post-Tier 3 (ms) | Speedup | Value Gate |
|---|---:|---:|---:|---|
| `matmul1024_cap_f32` (`par=32`) | `0.566` | `0.570` | `0.993×` | bit-exact (identical host codegen; null) |
| `matmul4096_cap_f32` (`par=32`) | `17.716` | `18.067` | `0.981×` | bit-exact (identical host codegen; thermal jitter) |

### Cross-Arch 5-GPU `ptxas -v` & Hopper `sm_90a` `cuobjdump -sass` Audit (25/25 Clean, `0` Spills)

| Benchmark | RTX 5080 (`sm_120`) | H100 SXM (`sm_90a`) | A100 SXM4 (`sm_80`) | RTX 4090 (`sm_89`) | RTX 3090 (`sm_86`) |
|---|---|---|---|---|---|
| `pt_convmc_8_64_56_3_tf32` | `150` regs, **`0` sp** (`streamk 168×42`) | `80` regs, **`0` sp** (`bk=64`) | `72` regs, **`0` sp** (`bk=32 s=3`) | `64` regs, **`0` sp** | `155` regs, **`0` sp** |
| `pt_pj_m128_n28672_k4096_tf32` | `218` regs, **`0` sp** (`streamk`) | `168` regs, **`0` sp** | `230` regs, **`0` sp** | `200` regs, **`0` sp** | `224` regs, **`0` sp** |
| `pt_pj_m2048_n4096_k14336_bf16` | `230` regs, **`0` sp** | `168` regs, **`0` sp**, **`cluster=2x1`**, **`2 UTMALDG.2D.MULTICAST`**, `4 HGMMA`, `6 UCGABAR` | `242` regs, **`0` sp** | `220` regs, **`0` sp** | `219` regs, **`0` sp** |
| `pt_llm_blkpre_t2048_bf16` | `253` regs, **`0` sp** | `252` regs, **`0` sp**, **`cluster=2x1`**, **`6 UTMALDG.2D.MULTICAST`**, `20 HGMMA`, `18 UCGABAR` | `251` regs, **`0` sp** | `251` regs, **`0` sp** | `251` regs, **`0` sp** |
| `synth_fir_4m_k1024` | `40` regs, **`0` sp** (`win_halo=1d`) | `40` regs, **`0` sp** | `40` regs, **`0` sp** | `44` regs, **`0` sp** | `44` regs, **`0` sp** |

## Verification Suite Status

- `rustfmt --edition 2024 --check`: all modified and newly created Rust files clean.
- `cargo test --release -p mapal-ir --lib`: 136 passed, 0 failed.
- `cargo test --release -p mapal-place --lib --test borrow --test graph --test graph_props --test laws --test props --test search`: 137 passed, 0 failed.
- `cargo test --release -p mapal-backend-llvm --lib`: 167 passed, 0 failed (including `rules_launches_are_points_of_the_space`: **172,449 / 172,449** launches across 4,272 emissions × 8 GPU profiles with `0` outside; `place_band_is_the_replays_residuals`: `dram` band tightened **`217 → 192‰`**; `place::tests_cpu`: 11/11 including `cpu_lowering_searches_tile_sites_on_host_profiles` and `hopper_cluster_multicast_reduces_eval_reads`).
- `cargo test --release -p mapal-backend-llvm --test golden_ll --test row_block --test narrow --test f8 --test device_geometry --test window_tile --test radix --test site_geometry --test wgmma16`: all passed (`window_tile`: 96 generated + 6 1D/2D SMEM-halo oracle cases; `wgmma16`: 5/5 after `k_mma16.rs` XOR-swizzle guard fix).
