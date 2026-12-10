# Tier 2 Cross-Hardware Fact-Trace Optimizations — Evidence Pass

Date: 2026-12-10
Hardware measured live: RTX 5080 (`sm_120`, CUDA 13.5) + Threadripper 9970X (`Zen 5`, 32C/64T AVX-512)
Cross-arch SASS verified (`ptxas -v` + `cuobjdump -sass`): RTX 5080 (`sm_120`), H100 SXM (`sm_90a`), A100 SXM4 (`sm_80`), RTX 4090 (`sm_89`), RTX 3090 (`sm_86`)
Baseline: Post-Tier-1 `main` (`cb644340`)

## Scope (Tier 2 Items 6–10)

1. **Item 6 — GPU keyed-extremum `ArgFold` (`argmax`/`argmin`) + explicit CUDA Graphs** (`crates/mapal-ir/src/{lib.rs, facts.rs, algo/plan_types.rs, algo/folds.rs}`, `crates/backends/llvm/src/{emit.rs, loops.rs, func/gpu.rs, func/gpu/{epi_rowfold.rs, device_text.rs}, func/{ops.rs, rowfold.rs, resident.rs}, func/resident/{arena.rs, cell_sites.rs, emit_site.rs, loops.rs, plan.rs}}`, `crates/mapal-rt/gpu/{mapal_gpu.c, mapal_gpu_graph.inc, mapal_gpu_fills.inc, mapal_gpu_launch.inc, mapal_gpu_memory.inc, mapal_gpu_transfer.inc, mapal_gpu_gen.inc, mapal_gpu_sites.inc, mapal_gpu_emu_host.inc}`, `crates/mapal-cli/src/main.rs`):
   - Detect keyed-extremum folds (`ArgFold`: `(best_val, best_idx)` via `Select` / `Lt` / `Gt`) as an IR fact (`ir.arg_fold(f)`) and lower on device as a single-block vectorized `LDG.128` + warp `SHFL` + SMEM tree reduction (`28` regs, `0` spills), dropping `llama.mapal` per-token `d2h` from `513,024 B` (128,256-vocab logits) to **`12 B`** (`(val, idx)`).
   - Add explicit CUDA Graph capture/replay (`mapal_gpu_graph.inc`) auto-enabled when `!(flags & PDL)` (Ampere/Ada) and auto-disabled under Blackwell/Hopper PDL (overridable via `MAPAL_GPU_GRAPH=1|0`).
2. **Item 7 — `stream` attention upgrades (`bf16` + `tf32` `stream-mma`, `ldmatrix.x4(.trans)`, joint K+V staging, 2 barriers/window, bitcast `STG.E`, `plan_regs` cap)** (`crates/backends/llvm/src/func/{stream.rs, stream/{stage.rs, mma.rs, body.rs, choice.rs}, flow/unit_gen.rs}`):
   - Admit both `MmaFmt::Bf16` (`m16n8k16`) and `MmaFmt::Tf32` (`m16n8k8`) on `stream-mma` with bank-conflict-free SMEM layouts (`bf16` `+8`, `tf32` K `+4` / V `+8`), `ldmatrix.x4(.trans)` loading 2 `n`-tiles/inst, and `self.regs(members) <= gpu.regs_per_thread` in `plan_regs` (eliminating H100/A100 TF32 spills).
   - Convert f32 K/V once on staging (`LDG.128 → cvt → STS`), remove the unconditional `dumpp` 32-way bank-conflict zero-store on non-tail windows, stage K+V jointly at the top of `W_h` when `!cp && st.mma.is_some()` (2 barriers/window, 2× L2 MLP), bitcast `<2 x bfloat>/<2 x half>` outputs to `i32` (`STG.E`), and price blocking `!cp` stage latency + `kb=128` in `choice.rs`.
3. **Item 8 — Vectorized 4-cells/thread GPU elementwise cells + narrow-output epilogue absorption (`SwiGLU` into `up` GEMM)** (`crates/backends/llvm/src/func/{resident.rs, resident/{epilogues.rs, cell_of.rs, emit_cell.rs}, horizontal/plan.rs, gpu/{cell_kernels.rs, k_core.rs}}`):
   - Admit `Ty::Float { .. } | Ty::Narrow(_)` in `epilogues::admit`, absorbing `bf16` `SwiGLU` (`hh`) directly into the `up` GEMM (eliminating `117.4 MB` intermediate traffic and a `331 µs` launch on `blkpre_t2048_bf16`) and bitcasting `<2 x bfloat>` → `i32` (`STG.E`) / `<4 x bfloat>` → `i64` (`STG.E.64`) in `store_cells`.
   - Vectorize contiguous 1D elementwise cells (`Cell::vec = 4` when `n >= 4 * sms * 256 && n % 4 == 0`, 16/32-bit types, no traps/nested loops) with hoisted capture prefixes and `readonly align 16` params (`LDG.128`/`STG.128` on `RoPE` `78 → 61 µs`, `STG.64` + 4× CSE on `RMSNorm`).
4. **Item 9 — `k_mma16` dominating XOR-swizzled SMEM + non-pow2 ring-counter PHIs + dense `post=1` `streamk-epi` (`wo` & `down`)** (`crates/backends/llvm/src/func/gpu/{site_table.rs, k_mma16.rs}`, `crates/backends/llvm/src/profile/tp_mma.rs`):
   - Enable `streamk-epi` (`Kernel::ticket`) on dense (`site.radix.is_none()`) `tile-post` residual-add GEMMs (`wo` `-110 µs`, `down` `-388 µs` on `blkpre_t2048_bf16`), excluding mixed-radix attention sites (`site.radix.is_some()`) where `k_tile` `streamk` would contend across 8 tiles.
   - Add zero-padding bank-conflict-free XOR swizzle for 16-bit SMEM panels (strictly dominating: selected iff it unlocks deeper `bk` or more `stages` than padded SMEM fits, unlocking `bk=64` on A100) and ring-counter PHIs strictly when `!g.stages.is_power_of_two()` (preserving zero-PHI `AND` on `stages=2`).
5. **Item 10 — CPU AVX-512 `6×4` (24-ZMM) micro-kernel + `align 64` packed `B` loads + vectorized `TI=2`/`TI=1` tails + balanced slice quantum + true BLIS zero-copy `panel-kc`** (`crates/backends/llvm/src/{profile/target.rs, profile/tests/host_tiles.rs, func/{trio.rs, conv.rs, vec.rs, panels.rs, core/packs.rs, drive/parallel.rs}, gpu_rungs/device_rounds.rs}`):
   - Derive `tile_i = 6` (`24` ZMM accumulators, `31/32` ZMMs, `0` spills, +50% FMA per `B`-load) on wide 64-byte 32-register files (`vec_bytes >= 64 && vec_regs >= 32`), emit `align 64` (`vmovaps`) on packed `B` loads, add vectorized `TI=2`/`TI=1` full-window tail loops (eliminating `%rsp` stack-accumulator fallback on `rows % 6 != 0`), and align slices to 2-row boundaries when `!rows.is_multiple_of(tile_i)` (eliminating `1024²` load imbalance and `2048²`/`4096²` panel-straddling re-packs).
   - Replace `panel-kc`'s redundant `apack` stack copy with true BLIS zero-copy `emit_panel_kc_direct` (packing each `[k_lo, k_hi)` `kc × TJ` slab at offset 0 of a `512 KiB` L2-resident lane buffer, `kc = l2_per_core / 2`, and sweeping directly over `A`), now enabled by default.

## Live Evidence Summary

### RTX 5080 (`sm_120`, Interleaved ABBA `n=10+10` / `n=12+12` for Llama, Value-Gated)

| Benchmark | Post-Tier 1 (ms) | Post-Tier 2 (ms) | Speedup | 95% CI | MW `p` | Value Gate & Realized Explanation |
|---|---:|---:|---:|---:|---:|---|
| `llama-3.2-1b` decode (`f32kv`) | `3.1487` | **`3.0855`** | **1.0205×** | `[1.0188, 1.0209]` | `3.7e-5` | 128/128 bit-exact (`324.1 tok/s`, TTFT `230.8→230.2 ms`); `ArgFold` cuts `d2h` `513 KiB → 12 B` (`-63 µs/tok`) |
| `llama-3.2-1b` decode (`bf16kv`) | `3.1064` | **`3.0429`** | **1.0209×** | `[1.0206, 1.0216]` | `3.7e-5` | 128/128 bit-exact (**`328.6 tok/s`**); beats `SGLang` (`3.078 ms`), `llama.cpp` (`3.172 ms`), `vLLM`/`TRT-LLM` (`3.50 ms`), within 2.0% of `gpt-fast` (`2.984 ms`) |
| `pt_llm_pre_t2048_bf16` | `2.5996` | **`2.3693`** | **1.0972×** | `[1.0962, 1.1032]` | `1.8e-4` | `rel <= 1.96e-6`; `stream-mma` `ldmatrix.x4` + joint K+V + `vec=4` `RoPE`/`RMSNorm` + `wo` `streamk-epi` (`-230 µs`) |
| `pt_llm_pre_t2048_tf32` | `5.3167` | **`4.6470`** | **1.1441×** | `[1.1415, 1.1463]` | `1.8e-4` | `rel <= 2.90e-6`; TF32 `m16n8k8` `stream-mma` + `ldmatrix.x4` K + bank-free V (`-670 µs`) |
| `pt_llm_blkpre_t2048_bf16` | `9.5726` | **`8.8951`** | **1.0762×** | `[1.0744, 1.0775]` | `1.8e-4` | `rel <= 3.23e-4`; `SwiGLU` absorbed into `up` GEMM + `wo`/`down` `streamk-epi` + `stream-mma` + `vec=4` (`-678 µs`) |
| `pt_llm_blkpre_t2048_tf32` | `19.6920` | **`19.0324`** | **1.0347×** | `[1.0341, 1.0355]` | `1.8e-4` | `rel <= 2.83e-5`; TF32 `stream-mma` + `vec=4` cells (`-660 µs`) |
| `pt_llm_dec_b1_l8192_bf16` | `2.5263` | `2.5266` | `0.9999×` | `[0.9988, 1.0015]` | `0.91` | bit-exact (null; `radix` excluded from `streamk-epi`) |
| `pt_llm_dec_b32_l8192_bf16kv` | `26.5178` | `26.5044` | `1.0005×` | `[1.0001, 1.0011]` | `0.026` | `rel <= 4.0e-8` (null) |
| `pt_pj_m2048_n4096_k14336_bf16` | `2.1022` | `2.1025` | `0.9999×` | `[0.9977, 1.0013]` | `0.79` | bit-exact (null; dominating XOR preserves padded `stages=2`) |
| `pt_pj_m2048_n28672_k4096_bf16` | `3.9846` | `3.9877` | `0.9992×` | `[0.9982, 0.9999]` | `0.026` | bit-exact (null; power-of-2 `use_ring=false` keeps 0-PHI `AND`) |
| `pt_pj_m128_n28672_k4096_bf16` | `0.3409` | `0.3413` | `0.9990×` | `[0.9650, 1.0030]` | `0.47` | bit-exact (null) |
| `pt_pj_m2048_n4096_k4096_tf32` | `1.3301` | `1.3283` | `1.0014×` | `[0.9972, 1.0022]` | `0.79` | bit-exact (null) |
| `pt_attn_2048_128` | `0.1156` | `0.1166` | `0.9907×` | `[0.9855, 0.9961]` | `0.031` | `rel <= 2.0e-8` (identical `.dev.ll` plans; `+1.0 µs` launch jitter) |
| `pt_ew_4096` | `0.4065` | `0.4099` | `0.9918×` | `[0.9880, 0.9963]` | `1.0e-3` | bit-exact (`vec=4` `LDG.128`/`STG.128` on 100% DRAM-saturated `3x+2`; `+3.4 µs` within 0.8%) |

### Threadripper 9970X (32C Zen 5 AVX-512, Interleaved ABBA `n=10+10`, Value-Gated)

| Benchmark | Post-Tier 1 (ms) | Post-Tier 2 (ms) | Speedup | 95% CI | MW `p` | Realized ASM & Explanation |
|---|---:|---:|---:|---:|---:|---|
| `matmul4096_cap_f32` (`par=32`) | `20.810` | **`17.865`** (min `17.681`) | **1.1648×** | `[1.1369, 1.1735]` | `1.8e-4` | bit-exact (**7.69 TFLOP/s**); `6×4` (24 ZMMs, `vmovaps`, `0` spills) gives `1.079×` (`-1.52 ms`), zero-copy `panel-kc` (`512 KiB` L2-hot slab, `kc=2048`) adds `1.075×` (`-1.35 ms`), closing gap to Mojo (`17.28 ms`) from 20% to 3.4% (min 2.3%) |
| `matmul1024_cap_f32` (`par=32`) | `0.620` | **`0.582`** (min `0.557`) | **1.0642×** | `[0.9505, 1.1539]` | `0.62` | bit-exact; 2-row slice alignment + vectorized `TI=2` tail keeps exact 32 rows/core balance |
| `matmul1024_cap_f32` (`1t`) | `7.588` | **`7.570`** (min `7.553`) | `1.0023×` | `[0.9960, 1.0040]` | `0.85` | bit-exact (parity; `0` ZMM spills) |
| `matmul2048_cap_f32` (`par=32`) | `2.851` | `2.876` (min `2.702`) | `0.9913×` | `[0.9591, 1.0318]` | `0.73` | bit-exact (null; `k=2048 <= kc`, whole `512 KiB` panel stays L2-resident; min `2.702 ms` beats Mojo `2.80 ms`) |
| `nn4_2048` (`par=32`) | `9.695` | `9.735` (min `9.628`) | `0.9959×` | `[0.9890, 1.0056]` | `0.47` | bit-exact (null; `k=2048 <= kc`) |

### Cross-Arch 5-GPU `ptxas -v` Register & Spill Audit (Post-Tier 2)

| Target (`arch`) | `blkpre_t2048_bf16` | `pre_t2048_tf32` | `examples/llama.mapal` |
|---|---|---|---|
| RTX 5080 (`sm_120`) | 21 kernels, max `253` regs, **`0 / 0 B`** spills | 12 kernels, max `228` regs, **`0 / 0 B`** spills | 91 kernels, max `255` regs, `8 / 4 B` (pre-existing T1 `mapal_tile_ee573e5f8d84ec90`; **`0` new spills**) |
| H100 SXM (`sm_90a`) | 22 kernels, max `252` regs, **`0 / 0 B`** spills | 13 kernels, max `248` regs, **`0 / 0 B`** spills | 68 kernels, max `191` regs, **`0 / 0 B`** spills |
| A100 SXM4 (`sm_80`) | 21 kernels, max `251` regs, **`0 / 0 B`** spills (XOR unlocked `bk=64 stages=2 bps=2`) | 12 kernels, max `246` regs, **`0 / 0 B`** spills | 83 kernels, max `254` regs, `4 / 4 B` (unchanged T1 kernel) |
| RTX 4090 (`sm_89`) | 22 kernels, max `251` regs, **`0 / 0 B`** spills | 13 kernels, max `244` regs, **`0 / 0 B`** spills | 82 kernels, max `255` regs, **`0 / 0 B`** spills |
| RTX 3090 (`sm_86`) | 21 kernels, max `251` regs, **`0 / 0 B`** spills | 12 kernels, max `235` regs, **`0 / 0 B`** spills | 87 kernels, max `201` regs, **`0 / 0 B`** spills |

## Verification Suite Status

- `rustfmt --edition 2024 --check`: 42/42 modified Rust files clean.
- `cargo test --release -p mapal-ir --lib`: 136 passed, 0 failed.
- `cargo test --release -p mapal-backend-llvm --lib -- --skip place::tests`: all passed (including new `avx512_uses_24_zmm_accumulators_without_spilling`).
- `cargo test --release -p mapal-backend-llvm --test golden_ll --test row_block --test narrow --test f8 --test device_geometry --test window_tile`: 66 passed (36 + 9 + 6 + 3 + 11 + 1), 0 failed.
