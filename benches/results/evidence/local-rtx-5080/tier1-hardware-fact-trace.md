# Tier 1 Cross-Hardware Fact-Trace Optimizations — Evidence Pass

Date: 2026-12-10
Hardware measured live: RTX 5080 (`sm_120`, CUDA 13.5) + Threadripper 9970X (`Zen 5`, 32C/64T AVX-512)
Cross-arch SASS verified (`ptxas -v` + `cuobjdump -sass`): RTX 5080 (`sm_120`), H100 SXM (`sm_90a`), A100 SXM4 (`sm_80`), RTX 4090 (`sm_89`), RTX 3090 (`sm_86`)

## Scope (Tier 1 Items 1–5)

1. **Item 1 — `mapal-cli` native ISA + cache-line loop alignment** (`crates/mapal-cli/src/main.rs`): pass `-march=native` (under `--target=native`) and `-falign-loops=<l1d.line_bytes>` (`64` on Zen 5).
2. **Item 2 — CPU `row_fold` slicing + parallel regroupable whole `Fold`** (`crates/backends/llvm/src/{emit.rs, func/mod.rs, func/frame.rs, func/drive.rs, func/drive/parallel.rs, func/drive/task.rs, func/bulk.rs}`): wire `ir.row_fold(f)` (`min_slice=1`) and split regroupable whole `Fold`s (`step_algebra.regroup`) across worker lanes with SIMD reduction + tree combine.
3. **Item 3 — GPU narrow decode GEMV vectorization + `residence_plan` input-struct tracking** (`crates/mapal-ir/src/residence.rs`, `crates/backends/llvm/src/place/{site.rs, launch.rs}`, `place_replay.rs`, `func/gpu.rs`, `func/gpu/{placement.rs, launch_rules.rs, launch_lines.rs, combine_plan.rs, cand_plan.rs, k_core.rs, k_naive.rs, kgroup_plan.rs, device_text.rs, site_table.rs}`): track array fields projected/indexed from `Read`/input structs in `residence_plan`; add `WarpGemv` (`naive_warp`, 16-byte `LDG.E.EF.128` + `evict=b` for `ck==1` narrow GEMVs); add 8-byte `LDG.E.EF.64` fallback in `vec_pick` and 2-byte `ld.global.cs.nc.u16` in `gload`.
4. **Item 4 — `narrow_streams` narrow-`a` `cp.async` + `bf16x2n` pipe margin + `slices <= gpu.sms`** (`crates/backends/llvm/src/func/gpu/{split_plan.rs, kernel_geom.rs, launch_rules.rs, k_tiled.rs}`, `rules.rs`, `func/flow/slices.rs`): admit k-major narrow-`a` `cp.async` (and imply `kmajor` when `cp_async` is enabled on narrow `a`, exposing `+async` on `CHOICE_AXES[0]`); add `SPLIT_RATE_PIPE_PM = 1400` for matrix-pipe-bound splits (`issue_pm <= 1000`); scale `slices` cap to `gpu.sms` (`128` on 5080/4090/A100/3090, `256` on H100).
5. **Item 5 — Local `priced()` / `plan_cost()` / `l2_keep_bytes()` routing** (`crates/backends/llvm/src/func/gpu/window_plan.rs`, `func/calls/walk.rs`, `func/stream/choice.rs`, `func/flow/emit_unit.rs`): route `window_fit` through `profile.priced()`, `calls/walk` through `gpu.plan_cost().issue_ns`, and `stream/choice` + `emit_unit` through `gpu.l2_keep_bytes()`.

## Live Evidence Summary

### Threadripper 9970X (64T Zen 5, Interleaved ABBA)

| Workload | Baseline | Post-Tier 1 | Speedup (95% CI) | `p` | Competitor Standing |
|---|---:|---:|---:|---:|---|
| CLI native builds (`mapal build`) | SSE2 (`xmm`) | AVX-512 + `-falign-loops=64` | **1.29–7.98×** | `<1e-4` | Matches hand-flagged `clang -O3 -march=native` |
| `reduce1m` (4 MiB f32, 64T) | `0.0370 ms` | **`0.0250 ms`** | **1.48×** `[1.29, 1.55]` | `<1e-4` | **Beats Mojo (`0.0295 ms`, 1.18×) & C++ (`0.0334 ms`, 1.34×)**; sweeps **6/6** whole-machine shapes |
| `reduce16m` (64 MiB f32, 64T) | `2.1300 ms` | **`0.4766 ms`** | **4.47×** `[4.26, 4.66]` | `<1e-4` | Multi-core SIMD tree reduction |
| `rowsum4096` (4096×4096, 64T) | `1.9564 ms` | **`0.4784 ms`** | **4.09×** `[3.89, 4.34]` | `<1e-4` | Closed `GRAIN=4096` 1-slice serial cliff |
| `pt_softmax_rows_4096` | — | — | **1.31×** | `<1e-4` | `row_fold` parallel slicing |
| `pt_lsm_32_8192` | — | — | **1.14×** | `<1e-4` | `row_fold` parallel slicing |

### RTX 5080 (`sm_120`, Interleaved ABBA, Value-Gated)

| Workload | Baseline | Post-Tier 1 | Speedup (95% CI) | `p` | Realized SASS / Notes |
|---|---:|---:|---:|---:|---|
| `llama-3.2-1b` decode (`f32kv`, 512 ctx) | `3.2823 ms/tok` | **`3.1340 ms/tok`** | **1.0473×** `[1.0465, 1.0482]` | `6.7e-6` | `319.1 tok/s`; `evict=b`, `LDG.E.EF.128`, 0 `LDG.U16`, 0 spills, 128/128 tokens (`max Δ = 1.3e-5`) |
| `llama-3.2-1b` decode (`bf16kv`, 512 ctx) | `3.2651 ms/tok` | **`3.0938 ms/tok`** | **1.0553×** | `<1e-5` | **`323.2 tok/s`** — passes `llama.cpp bf16` (`3.172`), ties `SGLang` (`3.078`), 1.13× faster than `vLLM`/`TRT-LLM`, 3.7% behind `gpt-fast` (`2.984`) |
| Standalone k-major `bf16` GEMVs | — | — | **1.906–2.545×** | `<1e-5` | `2048×8192` 2.545×, `4096×14336` 1.906× (`LDG.E.EF.128`) |
| `pt_pj_m16_n6144_k4096_bf16` | `0.0561 ms` | **`0.0491 ms`** | **1.1412×** `[1.1088, 1.1946]` | `5.0e-9` | `LDGSTS 0→72`, `178→168` regs, 0 spills (**1.29×** faster than `torch.compile`) |
| `pt_pj_m16_n4096_k4096_bf16` | `0.0406 ms` | **`0.0362 ms`** | **1.1220×** `[1.0659, 1.1631]` | `1.8e-4` | `LDGSTS 0→36`, 0 spills (**1.19×** faster than `torch.compile`) |
| `pt_lsm_1_131072` (`n=30+30`) | `0.0177 ms` | **`0.0156 ms`** | **1.1338×** `[1.0531, 1.2138]` | `1.7e-4` | `slices 64→128` (**1.44×** faster than CUDA-graphed `torch.compile`) |
| `pt_llm_dec_b32_l2048_bf16` (16 steps) | `8.1420 ms` | **`7.7786 ms`** | **1.0467×** `[1.0461, 1.0474]` | `3.1e-9` | `LDGSTS 0→84`, `223→207` regs (`-363 µs`) |
| `pt_llm_dec_b8_l2048_bf16` (16 steps) | `3.2462 ms` | **`3.1556 ms`** | **1.0287×** `[1.0278, 1.0294]` | `3.1e-9` | `LDGSTS 0→462`, 0 spills (**1.13–1.16×** faster than `torch.compile`) |
| `pt_llm_dec_b32_l8192_bf16` (16 steps) | `26.6765 ms` | **`26.3786 ms`** | **1.0113×** `[1.0109, 1.0116]` | `3.1e-9` | `LDGSTS 0→84`, `223→207` regs (`-298 µs`) |
| `pt_llm_dec_b8_l8192_bf16` (16 steps) | `7.8806 ms` | **`7.8383 ms`** | **1.0054×** `[1.0047, 1.0061]` | `3.1e-9` | `LDGSTS 0→462`, 0 spills (ties `torch-bf16` within 0.3%) |
| `pt_llm_dec_b1_l2048_bf16w` (16 steps) | `2.0062 ms` | `2.0109 ms` | `0.9977×` `[0.9970, 0.9989]` | `6.6e-5` | `l2_keep_bytes()` (`64.6 MiB`) vs `l2_bytes` (`64 MiB`) flipped `in_dram` false → `s8→s16` (`gx=64→128`, `+4.7 µs`) |
| Remaining 192 / 202 `pt_*` + `llama` | identical | identical | `1.000×` (null) | — | Byte-identical host + device IR in Items 4+5 breadth scan |

### Cross-Arch 5-GPU SASS Verification (`ptxas -v` + `cuobjdump -sass`)

- **All 5 GPUs (`sm_80`, `sm_86`, `sm_89`, `sm_90a`, `sm_120`):** 100% of `examples/llama.mapal` warp decode GEMVs emit `evict=b` (`LDG.E.EF.128.CONSTANT` on `W`, `LDG.E.128.CONSTANT` on `x`), `0` `LDG.U16`, `0` spills, `32–44` regs.
- **RTX 3090 (`sm_86`):** `examples/llama.mapal` unlocked **`HMMA=176`** (was `0`), cut `FFMA` `35430 → 17298`, peak regs `255 → 201`, and eliminated **`152 → 0 B`** spills; `pt_llm_pre_t2048_bf16w` unlocked **`HMMA=64`**, `FFMA 21346 → 1122`, regs `255 → 167`, `0` spills.
- **H100 (`sm_90a`):** `pt_lsm_1_131072` `slices 64 → 256` (`ns 5534 → 3428`); `pt_lsm_4_32768` `slices 64 → 128` (`32 → 25` regs); `pt_conv_2048_5` `win=4x8 → 8x4` eliminating **`8 → 0 B`** spills.
- **A100 (`sm_80`) & RTX 3090 (`sm_86`):** `pt_conv_2048_5` upgraded `win=4x8 → 8x4` (`0` spills) via `profile.priced()`.
