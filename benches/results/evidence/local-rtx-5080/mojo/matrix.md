# Mapal vs the fastest competitor at the same precision

Built 2026-11-29 by `benches/local/matrix.py` from existing results files (command at the end). Cell: ratio Mapal ms / best ms (best leg); **ratio < 1 = Mapal faster**. Bold = win, `≈` = even (|ratio − 1| ≤ max(null, 5 %)), plain = loss; `±n%` = a null above 5 %; `-` = not timed on that part. Decode rows of the LLM family are ms per step (16 steps / 16), every other row ms per program run.

**Fairness:** f32 rows vs f32 legs, `_tf32` rows vs TF32 legs, `_bf16w` rows (bf16 weights, f32 activations), `_bf16kv` rows (weights and KV cache bf16, f32 compute) and `_bf16` rows (bf16 storage, `: bf16 | f32` products) vs the bf16 legs (bf16 throughout); a bf16-storage row without bf16 legs of its own takes its twin's (`_bf16w`, else the f32 program: the same bf16 computation); `_f8w` rows (fp8 weights, f32 compute) vs fp8 legs, of which none is installed: `(no leg)`, their `_bf16w` twin's bf16 leg is a reference only. The torch bf16 reference of an f32 / tf32 row is never its best; it is listed apart ([bf16 reference](#bf16-real-world-reference)). Torch / gemm_lib legs count only with `within=yes`.

**Competitors:** cuBLAS, cuBLASLt (gemm_lib, flushed and `-fresh`; chain_bench), CUTLASS `b2f249a` (stock SIMT + tuned; chain_bench epilogues), hand CUDA (chain_bench `fused` / `streams` / `cache` / `gemv`), PyTorch 2.11 (cu130) eager, `torch.compile` mode max-autotune-no-cudagraphs (Inductor / Triton kernels), with CUDA graphs (`-cg`: mode max-autotune; `-ro`: mode reduce-overhead), SDPA (torch's pick, `-efficient`, `-cudnn`: cuDNN attention; eager and compiled), TF32 twins of each, torch bf16 / bf16-compile (SDPA flash); comp_bench.py: hand-written Triton (the v3.6.0 tutorials' matmul / softmax / fused attention, autotuned), Liger 0.8.5 (RMSNorm, RoPE, SwiGLU), FlashAttention-2 2.8.3.post2 (flash-attn; built from source), FlashAttention-3 (its hopper/ build: sm_90a boxes), FlashInfer 0.7.5.post1. **Not included:** TensorRT-LLM (1.3.0 pins torch 2.14; see local-rtx-5080/competitors.md), vLLM / SGLang as servers. Every part ran the competitor legs (FlashAttention-3 on sm_90a only; `unavailable` = the part's run reported the package missing or its build capped).

**Legs:** `torch-*` the PyTorch modes; `cublas` / `lt` (+ `-tf32`, `-fresh`: operands regenerated each repetition) gemm_lib cuBLAS / cuBLASLt; `chain-eager` cuBLAS sgemm + one CUDA kernel per step, `chain-streams` the same with independent parts on two streams, `chain-lt` / `chain-lt2` cuBLASLt with the fused epilogue (lt2: two streams), `chain-cutlass` CUTLASS SIMT with a fused epilogue, `chain-fused` a hand-fused CUDA kernel, `chain-cache` the hand-written KV-cache decode, `chain-gemv` sgemm + cublasSgemv; `cutlass` / `cutlass-tuned` the cells' CUTLASS stock / tuned.

| part | commit(s) | Mapal rows from (step@commit: rows) |
|---|---|---|
| rtx-5080 | d671a479 | mojo-competitor-legs/resM@d671a479: 84; mojo-competitor-legs/resS@d671a479: 43 |

## Overall

| faster / level / slower | rtx-5080 |
|---|---:|
| GEMM cells & projections | 14 / 18 / 15 of 47 |
| MLP chains | 1 / 3 / 2 of 6 |
| Attention / softmax / long rows | 1 / 3 / 10 of 14 |
| LLM decode / prefill / block (f32, tf32, bf16 storage) | 8 / 9 / 20 of 37 |
| Conv / FIR / elementwise | 2 / 0 / 5 of 7 |
| Fan-in/out, loops, CPU+GPU | 1 / 8 / 0 of 9 |
| all f32 rows | 19 / 27 / 20 of 66 |
| all tf32 rows | 0 / 1 / 12 of 13 |
| all bf16w rows | 0 / 0 / 9 of 9 |
| all bf16kv rows | 0 / 3 / 4 of 7 |
| all bf16 rows | 8 / 10 / 7 of 25 |
| all f8w rows | - |
| **all rows** | 27 / 41 / 52 of 120 |
| rows timed on every part (120) | 27 / 41 / 52 of 120 |

Cells: programs faster / level / slower than the best, of the rows timed. Parts time different row sets; compare columns on the "every part" row.

## GEMM cells & projections

| workload | prec | rtx-5080 |
|---|---|---|
| epi_4096 | f32 | 0.99≈ 3.541/3.592 (chain-lt) |
| mm_16x2048x7168 | f32 | 0.99≈ 0.08135/0.0823 (mojo) |
| mm_4096x4096x4096 | f32 | 1.10 3.847/3.492 (mojo) |
| pj_m128_n28672_k4096 | f32 | 1.06 0.8014/0.7573 (lt) |
| pj_m128_n4096_k14336 | f32 | 1.10 0.4445/0.4054 (lt-fresh) |
| pj_m128_n4096_k4096 | f32 | 1.00≈ 0.1393/0.1388 (lt-fresh) |
| pj_m128_n6144_k4096 | f32 | 1.07 0.1962/0.1838 (lt-fresh) |
| pj_m16_n18432_k7168 | f32 | 1.00≈ 0.5997/0.5989 (lt-fresh) |
| pj_m16_n2048_k7168 | f32 | **0.65** 0.03394/0.0526 (lt-fresh) |
| pj_m16_n28672_k4096 | f32 | 0.97≈ 0.5449/0.5614 (torch-compile) |
| pj_m16_n4096_k14336 | f32 | **0.80** 0.2335/0.293 (torch-compile) |
| pj_m16_n4096_k4096 | f32 | **0.60** 0.03569/0.0593 (lt-fresh) |
| pj_m16_n6144_k4096 | f32 | **0.95** 0.08572/0.0905 (lt-fresh) |
| pj_m1_n18432_k7168 | f32 | **0.94** 0.5887/0.6254 (torch-eager) |
| pj_m1_n2048_k7168 | f32 | **0.80** 0.025/0.0312 (lt-fresh) |
| pj_m1_n28672_k4096 | f32 | 1.02≈ 0.5198/0.5075 (lt-fresh) |
| pj_m1_n4096_k14336 | f32 | 0.95≈ 0.2239/0.2349 (lt-fresh) |
| pj_m1_n4096_k4096 | f32 | 1.25 0.03009/0.024 (lt-fresh) ±9% |
| pj_m1_n6144_k4096 | f32 | 1.26 0.06786/0.0538 (lt-fresh) |
| pj_m2048_n28672_k4096 | f32 | 0.96≈ 11.84/12.31 (cublas-fresh) |
| pj_m2048_n4096_k14336 | f32 | 0.99≈ 6.415/6.457 (lt-fresh) |
| pj_m2048_n4096_k4096 | f32 | 1.02≈ 1.832/1.797 (lt-fresh) |
| pj_m2048_n6144_k4096 | f32 | 1.00≈ 2.645/2.653 (lt-fresh) |
| pj_m128_n28672_k4096_tf32 | tf32 | 1.16 0.6987/0.6022 (cublas-tf32-fresh) |
| pj_m128_n4096_k14336_tf32 | tf32 | 1.28 0.4057/0.3163 (torch-eager-tf32) |
| pj_m128_n4096_k4096_tf32 | tf32 | 1.60 0.1371/0.0855 (lt-tf32-fresh) |
| pj_m128_n6144_k4096_tf32 | tf32 | 1.34 0.1765/0.1312 (lt-tf32-fresh) |
| pj_m2048_n28672_k4096_tf32 | tf32 | 1.06 8.531/8.064 (cublas-tf32-fresh) |
| pj_m2048_n4096_k14336_tf32 | tf32 | 1.02≈ 4.356/4.273 (lt-tf32-fresh) |
| pj_m2048_n4096_k4096_tf32 | tf32 | 1.13 1.329/1.175 (lt-tf32-fresh) |
| pj_m2048_n6144_k4096_tf32 | tf32 | 1.16 2.016/1.741 (mojo-cublas) |
| pj_m128_n28672_k4096_bf16 | bf16 | 1.02≈ 0.3443/0.336 (torch-bf16) |
| pj_m128_n4096_k14336_bf16 | bf16 | 0.99≈ 0.1759/0.1782 (torch-bf16) |
| pj_m128_n4096_k4096_bf16 | bf16 | 1.04≈ 0.06295/0.0607 (torch-bf16) |
| pj_m128_n6144_k4096_bf16 | bf16 | 0.98≈ 0.07387/0.0756 (lt-bf16) |
| pj_m16_n28672_k4096_bf16 | bf16 | **0.79** 0.2252/0.285 (lt-bf16) |
| pj_m16_n4096_k14336_bf16 | bf16 | **0.54** 0.08497/0.1581 (torch-bf16-compile) |
| pj_m16_n4096_k4096_bf16 | bf16 | **0.73** 0.03689/0.0502 (mojo) ±6% |
| pj_m16_n6144_k4096_bf16 | bf16 | **0.81** 0.055/0.068 (lt-bf16) |
| pj_m1_n28672_k4096_bf16 | bf16 | **0.74** 0.2098/0.2822 (mojo) |
| pj_m1_n4096_k14336_bf16 | bf16 | **0.55** 0.07923/0.1428 (lt-bf16) |
| pj_m1_n4096_k4096_bf16 | bf16 | **0.51** 0.02459/0.0486 (mojo) ±8% |
| pj_m1_n6144_k4096_bf16 | bf16 | **0.42** 0.02857/0.0683 (lt-bf16) |
| pj_m2048_n28672_k4096_bf16 | bf16 | 0.98≈ 3.987/4.066 (lt-bf16) |
| pj_m2048_n4096_k14336_bf16 | bf16 | 1.03≈ 2.116/2.045 (lt-bf16) |
| pj_m2048_n4096_k4096_bf16 | bf16 | 1.08 0.6466/0.5994 (lt-bf16) |
| pj_m2048_n6144_k4096_bf16 | bf16 | 1.06 0.9383/0.8831 (lt-bf16) |
| f32 | | 6 / 11 / 6 of 23 |
| tf32 | | 0 / 1 / 7 of 8 |
| bf16 | | 8 / 6 / 2 of 16 |
| **all** | | 14 / 18 / 15 of 47 |

## MLP chains

| workload | prec | rtx-5080 |
|---|---|---|
| mlp2_2048 | f32 | 1.03≈ 1.823/1.767 (chain-lt2) |
| mlp_2048 | f32 | 0.95≈ 0.8817/0.9252 (chain-lt) |
| mlp_512 | f32 | **0.89** 0.04053/0.0457 (chain-lt) |
| smlp_4096_256_1024 | f32 | 0.99≈ 0.1575/0.1584 (chain-lt) |
| mlp2_2048_tf32 | tf32 | 1.15 1.572/1.37 (mojo-cublas) |
| mlp_2048_tf32 | tf32 | 1.15 0.7859/0.6821 (mojo-cublas) |
| f32 | | 1 / 3 / 0 of 4 |
| tf32 | | 0 / 0 / 2 of 2 |
| **all** | | 1 / 3 / 2 of 6 |

## Attention / softmax / long rows

| workload | prec | rtx-5080 |
|---|---|---|
| attn_1024_64 | f32 | 1.05 0.0339/0.0322 (mojo) |
| attn_2048_128 | f32 | 1.10 0.1138/0.1032 (mojo) |
| attn_2048_64 | f32 | 1.00≈ 0.07309/0.0731 (mojo) |
| causal_1024_256 | f32 | 1.57 12.54/7.975 (mojo) |
| decode_1024_256 | f32 | 1.42 8.625/6.064 (mojo) |
| gen_1024_512_256 | f32 | 1.56 6.715/4.313 (mojo) |
| lsm_1_131072 | f32 | **0.87** 0.01705/0.0196 (mojo) |
| lsm_32_8192 | f32 | 1.24 0.01633/0.0132 (mojo) |
| lsm_4_32768 | f32 | 1.17 0.01517/0.013 (mojo) |
| prefill_1024_512_256 | f32 | 1.56 6.73/4.322 (mojo) |
| rowsum_2048 | f32 | 0.97≈ 0.4541/0.4671 (chain-eager) |
| rowsum_4096 | f32 | 1.12 3.921/3.508 (mojo) |
| softmax_rows_2048 | f32 | 0.99≈ 0.465/0.471 (mojo) |
| softmax_rows_4096 | f32 | 1.11 3.986/3.579 (mojo) |
| **all** | | 1 / 3 / 10 of 14 |

## LLM decode / prefill / block (f32, tf32, bf16 storage)

| workload | prec | rtx-5080 |
|---|---|---|
| llm_blkdec_b1_l4096 | f32 | 0.99≈ 1.074/1.084 (torch-compile) |
| llm_blkpre_t2048 | f32 | 0.97≈ 26.39/27.2 (torch-sdpa-efficient) |
| llm_dec_b1_l2048 | f32 | **0.83** 0.2149/0.2592 (torch-compile-ro) |
| llm_dec_b1_l8192 | f32 | **0.82** 0.2854/0.3471 (torch-compile) |
| llm_dec_b32_l2048 | f32 | **0.37** 0.8497/2.283 (torch-compile) |
| llm_dec_b32_l8192 | f32 | **0.29** 2.758/9.502 (torch-compile) |
| llm_dec_b8_l2048 | f32 | **0.57** 0.391/0.6856 (torch-compile) |
| llm_dec_b8_l8192 | f32 | **0.37** 0.9046/2.454 (torch-compile-cg) |
| llm_pre_t2048 | f32 | **0.89** 6.862/7.709 (torch-sdpa-efficient) |
| llm_pre_t8192 | f32 | **0.85** 47.55/55.7 (liger) |
| llm_blkpre_t2048_tf32 | tf32 | 1.20 22.37/18.68 (torch-compile-cg-tf32) |
| llm_pre_t2048_tf32 | tf32 | 1.17 5.554/4.748 (max-cg-tf32) |
| llm_blkdec_b1_l4096_bf16w | bf16w | 1.11 0.6229/0.5633 (torch-bf16-compile) |
| llm_blkpre_t2048_bf16w | bf16w | 2.44 19.96/8.172 (torch-bf16-compile) |
| llm_dec_b1_l2048_bf16w | bf16w | 1.07 0.1305/0.1224 (max-cg-bf16) |
| llm_dec_b1_l8192_bf16w | bf16w | 1.24 0.1925/0.1551 (max-bf16) |
| llm_dec_b32_l2048_bf16w | bf16w | 1.73 0.7771/0.4498 (max-bf16) |
| llm_dec_b32_l8192_bf16w | bf16w | 2.05 2.844/1.387 (max-cg-bf16) |
| llm_dec_b8_l2048_bf16w | bf16w | 1.38 0.2959/0.215 (max-bf16) |
| llm_dec_b8_l8192_bf16w | bf16w | 1.79 0.8103/0.4528 (max-cg-bf16) |
| llm_pre_t2048_bf16w | bf16w | 2.65 5.224/1.975 (torch-bf16-compile-cg) |
| llm_blkdec_b1_l4096_bf16kv | bf16kv | 1.07 0.6051/0.5633 (torch-bf16-compile) |
| llm_dec_b1_l2048_bf16kv | bf16kv | 1.01≈ 0.1225/0.1216 (max-bf16) |
| llm_dec_b1_l8192_bf16kv | bf16kv | 1.02≈ 0.1584/0.1545 (max-bf16) |
| llm_dec_b32_l2048_bf16kv | bf16kv | 1.09 0.4939/0.452 (max-bf16) |
| llm_dec_b32_l8192_bf16kv | bf16kv | 1.23 1.697/1.379 (max-cg-bf16) |
| llm_dec_b8_l2048_bf16kv | bf16kv | 1.03≈ 0.2226/0.2156 (max-bf16) |
| llm_dec_b8_l8192_bf16kv | bf16kv | 1.18 0.5305/0.45 (max-bf16) |
| llm_blkdec_b1_l4096_bf16 | bf16 | 1.00≈ 0.5618/0.5633 (torch-bf16-compile) |
| llm_blkpre_t2048_bf16 | bf16 | 1.12 10/8.933 (max-cg-bf16) |
| llm_dec_b1_l2048_bf16 | bf16 | 0.99≈ 0.1216/0.1232 (max-bf16) |
| llm_dec_b1_l8192_bf16 | bf16 | 1.00≈ 0.157/0.1577 (max-cg-bf16) |
| llm_dec_b32_l2048_bf16 | bf16 | 1.14 0.5128/0.4509 (max-bf16) |
| llm_dec_b32_l8192_bf16 | bf16 | 1.24 1.708/1.378 (max-cg-bf16) ±6% |
| llm_dec_b8_l2048_bf16 | bf16 | 1.00≈ 0.2148/0.2149 (max-bf16) |
| llm_dec_b8_l8192_bf16 | bf16 | 1.15 0.5178/0.4517 (max-cg-bf16) |
| llm_pre_t2048_bf16 | bf16 | 1.34 2.811/2.094 (max-cg-bf16) |
| llm_blkdec_b1_l4096_f8w | f8w | 0.3409 (no leg) |
| llm_dec_b1_l2048_f8w | f8w | 0.04332 (no leg) |
| llm_dec_b1_l8192_f8w | f8w | 0.1495 (no leg) |
| llm_dec_b32_l2048_f8w | f8w | 0.7502 (no leg) |
| llm_dec_b32_l8192_f8w | f8w | 2.663 (no leg) |
| llm_dec_b8_l2048_f8w | f8w | 0.2341 (no leg) |
| llm_dec_b8_l8192_f8w | f8w | 0.7641 (no leg) |
| f32 | | 8 / 2 / 0 of 10 |
| tf32 | | 0 / 0 / 2 of 2 |
| bf16w | | 0 / 0 / 9 of 9 |
| bf16kv | | 0 / 3 / 4 of 7 |
| bf16 | | 0 / 4 / 5 of 9 |
| **all** | | 8 / 9 / 20 of 37 |

## Conv / FIR / elementwise

| workload | prec | rtx-5080 |
|---|---|---|
| conv_2048_5 | f32 | 1.48 0.06763/0.0456 (mojo) |
| convmc_8_64_56_3 | f32 | **0.71** 0.0822/0.1154 (torch-eager) |
| ew_4096 | f32 | **0.33** 0.08156/0.2455 (mojo) |
| ewconvew_2048_5 | f32 | 1.73 0.07822/0.0451 (mojo) |
| fir_4194304_16 | f32 | 1.06 0.046/0.0432 (mojo) |
| firew_rowsum_2048x2048_16 | f32 | 1.77 0.05229/0.0296 (mojo) |
| convmc_8_64_56_3_tf32 | tf32 | 1.06 0.08036/0.076 (torch-eager-tf32) |
| f32 | | 2 / 0 / 4 of 6 |
| tf32 | | 0 / 0 / 1 of 1 |
| **all** | | 2 / 0 / 5 of 7 |

## Fan-in/out, loops, CPU+GPU

| workload | prec | rtx-5080 |
|---|---|---|
| diamond_2048 | f32 | 0.99≈ 1.378/1.388 (chain-lt) |
| fanout_2048 | f32 | 0.99≈ 0.9159/0.9247 (chain-streams) |
| indep_2048 | f32 | 1.02≈ 0.9486/0.9298 (chain-lt) |
| indep_512 | f32 | **0.94** 0.03938/0.0417 (chain-streams) |
| loop_4096 | f32 | 0.96≈ 28.29/29.33 (torch-compile-cg) |
| loopmm_1024_8 | f32 | 1.00≈ 0.6105/0.6123 (torch-compile) |
| rt_mlp2_1024 | f32 | 1.01≈ 2.591/2.564 (torch-compile-cg) |
| rt_mlp2_2048 | f32 | 0.98≈ 15.48/15.75 (torch-compile-cg) |
| twin_2048 | f32 | 0.98≈ 0.9307/0.9509 (torch-compile-cg) |
| **all** | | 1 / 8 / 0 of 9 |

## bf16 real-world reference

The fastest bf16 leg (torch bf16 / bf16-compile(-cg / -ro) / bf16-cudnn / bf16-efficient, Liger, FlashAttention-2/3, FlashInfer, Triton — the layer in bfloat16; gated loosely against Mapal's f32 values) next to Mapal's own rows: cell = best bf16 leg ms (leg) · Mapal f32 / ref · Mapal `_bf16w` / ref (when the `_bf16w` twin exists). Not a like-for-like comparison: the reference rounds activations and the KV cache to bf16 too.

| workload | rtx-5080 |
|---|---|
| pj_m128_n28672_k4096 | 0.336 (bf16) · f32 2.39 |
| pj_m128_n4096_k14336 | 0.1782 (bf16) · f32 2.49 |
| pj_m128_n4096_k4096 | 0.0607 (bf16) · f32 2.30 |
| pj_m128_n6144_k4096 | 0.0921 (bf16) · f32 2.13 |
| pj_m16_n18432_k7168 | 0.3173 (bf16) · f32 1.89 |
| pj_m16_n2048_k7168 | 0.0538 (max-cg-bf16) · f32 0.63 |
| pj_m16_n28672_k4096 | 0.2866 (bf16) · f32 1.90 |
| pj_m16_n4096_k14336 | 0.1581 (bf16-compile) · f32 1.48 |
| pj_m16_n4096_k4096 | 0.0546 (max-cg-bf16) · f32 0.65 |
| pj_m16_n6144_k4096 | 0.0711 (bf16) · f32 1.21 |
| pj_m1_n18432_k7168 | 0.318 (bf16) · f32 1.85 |
| pj_m1_n2048_k7168 | 0.0522 (bf16) · f32 0.48 |
| pj_m1_n28672_k4096 | 0.2895 (bf16) · f32 1.80 |
| pj_m1_n4096_k14336 | 0.1469 (bf16) · f32 1.52 |
| pj_m1_n4096_k4096 | 0.0683 (bf16-compile) · f32 0.44 |
| pj_m1_n6144_k4096 | 0.0821 (bf16-compile) · f32 0.83 |
| pj_m2048_n28672_k4096 | 4.218 (bf16-compile) · f32 2.81 |
| pj_m2048_n4096_k14336 | 2.109 (bf16) · f32 3.04 |
| pj_m2048_n4096_k4096 | 0.6133 (bf16) · f32 2.99 |
| pj_m2048_n6144_k4096 | 0.9028 (bf16) · f32 2.93 |
| llm_blkdec_b1_l4096 | 0.5572 (bf16-compile) · f32 1.93 · bf16w 1.12 |
| llm_blkpre_t2048 | 8.172 (bf16-compile) · f32 3.23 · bf16w 2.44 |
| llm_dec_b1_l2048 | 0.123 (max-bf16) · f32 1.75 · bf16w 1.06 |
| llm_dec_b1_l8192 | 0.1542 (max-bf16) · f32 1.85 · bf16w 1.25 |
| llm_dec_b32_l2048 | 0.4516 (max-bf16) · f32 1.88 · bf16w 1.72 |
| llm_dec_b32_l8192 | 1.378 (max-bf16) · f32 2.00 · bf16w 2.06 |
| llm_dec_b8_l2048 | 0.216 (max-bf16) · f32 1.81 · bf16w 1.37 |
| llm_dec_b8_l8192 | 0.4516 (max-bf16) · f32 2.00 · bf16w 1.79 |
| llm_pre_t2048 | 1.975 (bf16-compile-cg) · f32 3.47 · bf16w 2.65 |
| llm_pre_t8192 | 11.98 (max-cg-bf16) · f32 3.97 |

## Verdict flips vs the mixed-precision gap tables

gap.py's rule on the same data (torch legs of any precision but TF32 on non-tf32 rows — so torch bf16 for f32 llm_ / pj_ rows —, chain legs, no gemm_lib legs) against the fair rule; it reproduces the gap tables (gap-<part>.md, gap.md) row for row. Rows a part's gap table did not cover (the RTX 5080's model-scale rows, reported in model-scale.md) are judged against that rule applied to the same data.

| part | workload | old: best (leg) ratio | fair: best (leg) ratio | cause |
|---|---|---|---|---|
| rtx-5080 | attn_1024_64 | 0.0374 (chain-fused) 0.91 win | 0.0322 (mojo) 1.05 loss | best now a gemm_lib leg |
| rtx-5080 | attn_2048_128 | 0.1146 (torch-sdpa-compile) 0.99 even | 0.1032 (mojo) 1.10 loss | best now a gemm_lib leg |
| rtx-5080 | attn_2048_64 | 0.0943 (torch-sdpa-compile) 0.78 win | 0.0731 (mojo) 1.00 even | best now a gemm_lib leg |
| rtx-5080 | causal_1024_256 | 57.08 (torch-compile) 0.22 win | 7.975 (mojo) 1.57 loss | best now a gemm_lib leg |
| rtx-5080 | conv_2048_5 | 0.1583 (torch-eager) 0.43 win | 0.0456 (mojo) 1.48 loss | best now a gemm_lib leg |
| rtx-5080 | decode_1024_256 | 16.4 (chain-cache) 0.53 win | 6.064 (mojo) 1.42 loss | best now a gemm_lib leg |
| rtx-5080 | ewconvew_2048_5 | 0.2055 (torch-compile) 0.38 win | 0.0451 (mojo) 1.73 loss | best now a gemm_lib leg |
| rtx-5080 | fir_4194304_16 | 0.1105 (torch-eager) 0.42 win | 0.0432 (mojo) 1.06 loss | best now a gemm_lib leg |
| rtx-5080 | firew_rowsum_2048x2048_16 | 0.1281 (torch-compile) 0.41 win | 0.0296 (mojo) 1.77 loss | best now a gemm_lib leg |
| rtx-5080 | gen_1024_512_256 | 28.98 (torch-compile) 0.23 win | 4.313 (mojo) 1.56 loss | best now a gemm_lib leg |
| rtx-5080 | llm_blkdec_b1_l4096 | 0.5572 (torch-bf16-compile) 1.93 loss | 1.084 (torch-compile) 0.99 even | old best a bf16 leg |
| rtx-5080 | llm_blkpre_t2048 | 8.172 (torch-bf16-compile) 3.23 loss | 27.2 (torch-sdpa-efficient) 0.97 even | old best a bf16 leg |
| rtx-5080 | llm_dec_b1_l2048 | 0.1465 (torch-bf16-compile) 1.47 loss | 0.2592 (torch-compile-ro) 0.83 win | old best a bf16 leg |
| rtx-5080 | llm_dec_b1_l2048_bf16w | 0.1451 (torch-bf16-compile) 0.90 win | 0.1224 (max-cg-bf16) 1.07 loss | best now a gemm_lib leg |
| rtx-5080 | llm_dec_b1_l8192 | 0.1859 (torch-bf16-compile) 1.54 loss | 0.3471 (torch-compile) 0.82 win | old best a bf16 leg |
| rtx-5080 | llm_dec_b1_l8192_bf16w | 0.1847 (torch-bf16-compile) 1.04 even | 0.1551 (max-bf16) 1.24 loss | best now a gemm_lib leg |
| rtx-5080 | llm_dec_b32_l2048 | 0.4655 (torch-bf16-compile) 1.83 loss | 2.283 (torch-compile) 0.37 win | old best a bf16 leg |
| rtx-5080 | llm_dec_b32_l8192 | 1.515 (torch-bf16-compile) 1.82 loss | 9.502 (torch-compile) 0.29 win | old best a bf16 leg |
| rtx-5080 | llm_dec_b8_l2048 | 0.2233 (torch-bf16-compile) 1.75 loss | 0.6856 (torch-compile) 0.57 win | old best a bf16 leg |
| rtx-5080 | llm_dec_b8_l8192 | 0.4929 (torch-bf16-compile) 1.84 loss | 2.454 (torch-compile-cg) 0.37 win | old best a bf16 leg |
| rtx-5080 | llm_pre_t2048 | 1.978 (torch-bf16-compile) 3.47 loss | 7.709 (torch-sdpa-efficient) 0.89 win | old best a bf16 leg |
| rtx-5080 | llm_pre_t2048_tf32 | 6.839 (torch-compile-tf32) 0.81 win | 4.748 (max-cg-tf32) 1.17 loss | best now a gemm_lib leg |
| rtx-5080 | llm_pre_t8192 | 12.66 (torch-bf16-compile) 3.76 loss | 55.7 (liger) 0.85 win | old best a bf16 leg + best now a gemm_lib leg |
| rtx-5080 | lsm_32_8192 | 0.0204 (torch-sdpa) 0.80 win | 0.0132 (mojo) 1.24 loss | best now a gemm_lib leg |
| rtx-5080 | lsm_4_32768 | 0.0249 (torch-sdpa) 0.61 win | 0.013 (mojo) 1.17 loss | best now a gemm_lib leg |
| rtx-5080 | mlp2_2048_tf32 | 1.553 (torch-eager-tf32) 1.01 even | 1.37 (mojo-cublas) 1.15 loss | best now a gemm_lib leg |
| rtx-5080 | mlp_2048_tf32 | 0.7701 (torch-eager-tf32) 1.02 even | 0.6821 (mojo-cublas) 1.15 loss | best now a gemm_lib leg |
| rtx-5080 | pj_m128_n4096_k4096 | 0.0607 (torch-bf16) 2.30 loss | 0.1388 (lt-fresh) 1.00 even | old best a bf16 leg + best now a gemm_lib leg |
| rtx-5080 | pj_m128_n6144_k4096_tf32 | 0.1911 (torch-compile-tf32) 0.92 win | 0.1312 (lt-tf32-fresh) 1.34 loss | best now a gemm_lib leg |
| rtx-5080 | pj_m16_n18432_k7168 | 0.3173 (torch-bf16) 1.89 loss | 0.5989 (lt-fresh) 1.00 even | old best a bf16 leg + best now a gemm_lib leg |
| rtx-5080 | pj_m16_n28672_k4096 | 0.2866 (torch-bf16) 1.90 loss | 0.5614 (torch-compile) 0.97 even | old best a bf16 leg |
| rtx-5080 | pj_m16_n4096_k14336 | 0.1581 (torch-bf16-compile) 1.48 loss | 0.293 (torch-compile) 0.80 win | old best a bf16 leg |
| rtx-5080 | pj_m16_n6144_k4096 | 0.0711 (torch-bf16) 1.21 loss | 0.0905 (lt-fresh) 0.95 win | old best a bf16 leg + best now a gemm_lib leg |
| rtx-5080 | pj_m1_n18432_k7168 | 0.318 (torch-bf16) 1.85 loss | 0.6254 (torch-eager) 0.94 win | old best a bf16 leg |
| rtx-5080 | pj_m1_n28672_k4096 | 0.2895 (torch-bf16) 1.80 loss | 0.5075 (lt-fresh) 1.02 even | old best a bf16 leg + best now a gemm_lib leg |
| rtx-5080 | pj_m1_n4096_k14336 | 0.1469 (torch-bf16) 1.52 loss | 0.2349 (lt-fresh) 0.95 even | old best a bf16 leg + best now a gemm_lib leg |
| rtx-5080 | pj_m1_n4096_k4096 | 0.0683 (torch-bf16-compile) 0.44 win | 0.024 (lt-fresh) 1.25 loss | old best a bf16 leg + best now a gemm_lib leg |
| rtx-5080 | pj_m1_n6144_k4096 | 0.0821 (torch-bf16-compile) 0.83 win | 0.0538 (lt-fresh) 1.26 loss | old best a bf16 leg + best now a gemm_lib leg |
| rtx-5080 | pj_m2048_n28672_k4096 | 4.218 (torch-bf16-compile) 2.81 loss | 12.31 (cublas-fresh) 0.96 even | old best a bf16 leg + best now a gemm_lib leg |
| rtx-5080 | pj_m2048_n28672_k4096_tf32 | 8.557 (torch-eager-tf32) 1.00 even | 8.064 (cublas-tf32-fresh) 1.06 loss | best now a gemm_lib leg |
| rtx-5080 | pj_m2048_n4096_k14336 | 2.109 (torch-bf16) 3.04 loss | 6.457 (lt-fresh) 0.99 even | old best a bf16 leg + best now a gemm_lib leg |
| rtx-5080 | pj_m2048_n4096_k4096 | 0.6133 (torch-bf16) 2.99 loss | 1.797 (lt-fresh) 1.02 even | old best a bf16 leg + best now a gemm_lib leg |
| rtx-5080 | pj_m2048_n6144_k4096 | 0.9028 (torch-bf16) 2.93 loss | 2.653 (lt-fresh) 1.00 even | old best a bf16 leg + best now a gemm_lib leg |
| rtx-5080 | prefill_1024_512_256 | 28.99 (torch-compile) 0.23 win | 4.322 (mojo) 1.56 loss | best now a gemm_lib leg |
| rtx-5080 | softmax_rows_2048 | 0.4935 (torch-compile) 0.94 win | 0.471 (mojo) 0.99 even | best now a gemm_lib leg |

## What the new legs change

Rows whose best leg is one the competitors step added (CUDA-graph torch.compile, SDPA backends, hand Triton, Liger, FlashAttention-2/3, FlashInfer), against the best over the legs before it (`base`).

| part | workload | prec | base: best (leg) ratio | now: best (leg) ratio | verdict |
|---|---|---|---|---|---|
| rtx-5080 | mm_16x2048x7168 | f32 | 0.08465 (cublas) 0.96 | 0.0823 (mojo) 0.99 | even → even |
| rtx-5080 | mm_4096x4096x4096 | f32 | 3.701 (cublas) 1.04 | 3.492 (mojo) 1.10 | even → loss |
| rtx-5080 | pj_m16_n4096_k4096_bf16 | bf16 | 0.0595 (cublas-bf16) 0.62 | 0.0502 (mojo) 0.73 | win → win |
| rtx-5080 | pj_m1_n28672_k4096_bf16 | bf16 | 0.2834 (lt-bf16) 0.74 | 0.2822 (mojo) 0.74 | win → win |
| rtx-5080 | pj_m1_n4096_k4096_bf16 | bf16 | 0.0506 (lt-bf16) 0.49 | 0.0486 (mojo) 0.51 | win → win |
| rtx-5080 | pj_m2048_n6144_k4096_tf32 | tf32 | 1.768 (cublas-tf32-fresh) 1.14 | 1.741 (mojo-cublas) 1.16 | loss → loss |
| rtx-5080 | mlp2_2048_tf32 | tf32 | 1.553 (torch-eager-tf32) 1.01 | 1.37 (mojo-cublas) 1.15 | even → loss |
| rtx-5080 | mlp_2048_tf32 | tf32 | 0.7701 (torch-eager-tf32) 1.02 | 0.6821 (mojo-cublas) 1.15 | even → loss |
| rtx-5080 | attn_1024_64 | f32 | 0.0374 (chain-fused) 0.91 | 0.0322 (mojo) 1.05 | win → loss |
| rtx-5080 | attn_2048_128 | f32 | 0.1146 (torch-sdpa-compile) 0.99 | 0.1032 (mojo) 1.10 | even → loss |
| rtx-5080 | attn_2048_64 | f32 | 0.0943 (torch-sdpa-compile) 0.78 | 0.0731 (mojo) 1.00 | win → even |
| rtx-5080 | causal_1024_256 | f32 | 57.08 (torch-compile) 0.22 | 7.975 (mojo) 1.57 | win → loss |
| rtx-5080 | decode_1024_256 | f32 | 16.4 (chain-cache) 0.53 | 6.064 (mojo) 1.42 | win → loss |
| rtx-5080 | gen_1024_512_256 | f32 | 28.98 (torch-compile) 0.23 | 4.313 (mojo) 1.56 | win → loss |
| rtx-5080 | lsm_1_131072 | f32 | 0.0433 (torch-eager) 0.39 | 0.0196 (mojo) 0.87 | win → win |
| rtx-5080 | lsm_32_8192 | f32 | 0.0204 (torch-sdpa) 0.80 | 0.0132 (mojo) 1.24 | win → loss |
| rtx-5080 | lsm_4_32768 | f32 | 0.0249 (torch-sdpa) 0.61 | 0.013 (mojo) 1.17 | win → loss |
| rtx-5080 | prefill_1024_512_256 | f32 | 28.99 (torch-compile) 0.23 | 4.322 (mojo) 1.56 | win → loss |
| rtx-5080 | rowsum_4096 | f32 | 3.64 (torch-compile) 1.08 | 3.508 (mojo) 1.12 | loss → loss |
| rtx-5080 | softmax_rows_2048 | f32 | 0.4935 (torch-compile) 0.94 | 0.471 (mojo) 0.99 | win → even |
| rtx-5080 | softmax_rows_4096 | f32 | 3.733 (torch-compile) 1.07 | 3.579 (mojo) 1.11 | loss → loss |
| rtx-5080 | llm_blkpre_t2048 | f32 | 28.17 (torch-compile) 0.94 | 27.2 (torch-sdpa-efficient) 0.97 | win → even |
| rtx-5080 | llm_blkpre_t2048_tf32 | tf32 | 18.7 (torch-compile-tf32) 1.20 | 18.68 (torch-compile-cg-tf32) 1.20 | loss → loss |
| rtx-5080 | llm_dec_b1_l2048 | f32 | 0.2602 (torch-compile) 0.83 | 0.2592 (torch-compile-ro) 0.83 | win → win |
| rtx-5080 | llm_dec_b1_l2048_bf16 | bf16 | 0.1451 (torch-bf16-compile) 0.84 | 0.1232 (max-bf16) 0.99 | win → even |
| rtx-5080 | llm_dec_b1_l2048_bf16kv | bf16kv | 0.1451 (torch-bf16-compile) 0.84 | 0.1216 (max-bf16) 1.01 | win → even |
| rtx-5080 | llm_dec_b1_l2048_bf16w | bf16w | 0.1451 (torch-bf16-compile) 0.90 | 0.1224 (max-cg-bf16) 1.07 | win → loss |
| rtx-5080 | llm_dec_b1_l8192_bf16 | bf16 | 0.1847 (torch-bf16-compile) 0.85 | 0.1577 (max-cg-bf16) 1.00 | win → even |
| rtx-5080 | llm_dec_b1_l8192_bf16kv | bf16kv | 0.1847 (torch-bf16-compile) 0.86 | 0.1545 (max-bf16) 1.02 | win → even |
| rtx-5080 | llm_dec_b1_l8192_bf16w | bf16w | 0.1847 (torch-bf16-compile) 1.04 | 0.1551 (max-bf16) 1.24 | even → loss |
| rtx-5080 | llm_dec_b32_l2048_bf16 | bf16 | 0.4634 (torch-bf16-compile) 1.11 | 0.4509 (max-bf16) 1.14 | loss → loss |
| rtx-5080 | llm_dec_b32_l2048_bf16kv | bf16kv | 0.4634 (torch-bf16-compile) 1.07 | 0.452 (max-bf16) 1.09 | loss → loss |
| rtx-5080 | llm_dec_b32_l2048_bf16w | bf16w | 0.4634 (torch-bf16-compile) 1.68 | 0.4498 (max-bf16) 1.73 | loss → loss |
| rtx-5080 | llm_dec_b32_l8192_bf16 | bf16 | 1.491 (torch-bf16-compile) 1.15 | 1.378 (max-cg-bf16) 1.24 | loss → loss |
| rtx-5080 | llm_dec_b32_l8192_bf16kv | bf16kv | 1.491 (torch-bf16-compile) 1.14 | 1.379 (max-cg-bf16) 1.23 | loss → loss |
| rtx-5080 | llm_dec_b32_l8192_bf16w | bf16w | 1.491 (torch-bf16-compile) 1.91 | 1.387 (max-cg-bf16) 2.05 | loss → loss |
| rtx-5080 | llm_dec_b8_l2048_bf16 | bf16 | 0.2221 (torch-bf16-compile) 0.97 | 0.2149 (max-bf16) 1.00 | even → even |
| rtx-5080 | llm_dec_b8_l2048_bf16kv | bf16kv | 0.2221 (torch-bf16-compile) 1.00 | 0.2156 (max-bf16) 1.03 | even → even |
| rtx-5080 | llm_dec_b8_l2048_bf16w | bf16w | 0.2221 (torch-bf16-compile) 1.33 | 0.215 (max-bf16) 1.38 | loss → loss |
| rtx-5080 | llm_dec_b8_l8192 | f32 | 2.472 (torch-compile) 0.37 | 2.454 (torch-compile-cg) 0.37 | win → win |
| rtx-5080 | llm_dec_b8_l8192_bf16 | bf16 | 0.4916 (torch-bf16-compile) 1.05 | 0.4517 (max-cg-bf16) 1.15 | loss → loss |
| rtx-5080 | llm_dec_b8_l8192_bf16kv | bf16kv | 0.4916 (torch-bf16-compile) 1.08 | 0.45 (max-bf16) 1.18 | loss → loss |
| rtx-5080 | llm_dec_b8_l8192_bf16w | bf16w | 0.4916 (torch-bf16-compile) 1.65 | 0.4528 (max-cg-bf16) 1.79 | loss → loss |
| rtx-5080 | llm_pre_t2048 | f32 | 8.79 (torch-compile) 0.78 | 7.709 (torch-sdpa-efficient) 0.89 | win → win |
| rtx-5080 | llm_pre_t2048_bf16w | bf16w | 1.978 (torch-bf16-compile) 2.64 | 1.975 (torch-bf16-compile-cg) 2.65 | loss → loss |
| rtx-5080 | llm_pre_t2048_tf32 | tf32 | 6.839 (torch-compile-tf32) 0.81 | 4.748 (max-cg-tf32) 1.17 | win → loss |
| rtx-5080 | llm_pre_t8192 | f32 | 88.43 (torch-compile) 0.54 | 55.7 (liger) 0.85 | win → win |
| rtx-5080 | conv_2048_5 | f32 | 0.1583 (torch-eager) 0.43 | 0.0456 (mojo) 1.48 | win → loss |
| rtx-5080 | ew_4096 | f32 | 0.2471 (chain-fused) 0.33 | 0.2455 (mojo) 0.33 | win → win |
| rtx-5080 | ewconvew_2048_5 | f32 | 0.2055 (torch-compile) 0.38 | 0.0451 (mojo) 1.73 | win → loss |
| rtx-5080 | fir_4194304_16 | f32 | 0.1105 (torch-eager) 0.42 | 0.0432 (mojo) 1.06 | win → loss |
| rtx-5080 | firew_rowsum_2048x2048_16 | f32 | 0.1281 (torch-compile) 0.41 | 0.0296 (mojo) 1.77 | win → loss |
| rtx-5080 | loop_4096 | f32 | 29.35 (chain-lt) 0.96 | 29.33 (torch-compile-cg) 0.96 | even → even |
| rtx-5080 | rt_mlp2_1024 | f32 | 2.591 (torch-compile) 1.00 | 2.564 (torch-compile-cg) 1.01 | even → even |
| rtx-5080 | rt_mlp2_2048 | f32 | 15.76 (torch-compile) 0.98 | 15.75 (torch-compile-cg) 0.98 | even → even |
| rtx-5080 | twin_2048 | f32 | 0.9521 (torch-compile) 0.98 | 0.9509 (torch-compile-cg) 0.98 | even → even |

Mapal wins that disappear: 20 — rtx-5080 attn_1024_64 (mojo), rtx-5080 attn_2048_64 (mojo), rtx-5080 causal_1024_256 (mojo), rtx-5080 conv_2048_5 (mojo), rtx-5080 decode_1024_256 (mojo), rtx-5080 ewconvew_2048_5 (mojo), rtx-5080 fir_4194304_16 (mojo), rtx-5080 firew_rowsum_2048x2048_16 (mojo), rtx-5080 gen_1024_512_256 (mojo), rtx-5080 llm_blkpre_t2048 (torch-sdpa-efficient), rtx-5080 llm_dec_b1_l2048_bf16 (max-bf16), rtx-5080 llm_dec_b1_l2048_bf16kv (max-bf16), rtx-5080 llm_dec_b1_l2048_bf16w (max-cg-bf16), rtx-5080 llm_dec_b1_l8192_bf16 (max-cg-bf16), rtx-5080 llm_dec_b1_l8192_bf16kv (max-bf16), rtx-5080 llm_pre_t2048_tf32 (max-cg-tf32), rtx-5080 lsm_32_8192 (mojo), rtx-5080 lsm_4_32768 (mojo), rtx-5080 prefill_1024_512_256 (mojo), rtx-5080 softmax_rows_2048 (mojo).

## Every competitor leg

Per row and part, every leg at the row's precision, grouped by competitor family: `leg ms (Mapal/leg)`; **bold** = the row's fastest leg; `✗gate` = timed but outside the value gate (not counted); `cg-skipped` = Inductor ran the leg without its CUDA graph (not counted); `not run` = the family has a leg for this row on another part; `unavailable` = the part's run reported the package missing. Families: vendor libs; torch eager; torch.compile; compile + CUDA graphs; reduce-overhead; SDPA; FlashAttention-2/3; FlashInfer; hand Triton; Liger; TensorRT-LLM; hand CUDA; MAX graph (Mojo kernels); hand Mojo. Columns with no leg on any row of a table are left out.

### GEMM cells & projections

| workload | part | Mapal ms | vendor libs | torch eager | torch.compile | compile + CUDA graphs | reduce-overhead | hand Triton | MAX graph (Mojo kernels) | hand Mojo |
|---|---|---:|---|---|---|---|---|---|---|---|
| epi_4096 | rtx-5080 | 3.541 | **chain-lt 3.592 (0.99)**<br>chain-eager 3.728 (0.95)<br>chain-cutlass 3.791 (0.93) | torch-eager 3.829 (0.92) | torch-compile 3.673 (0.96) | torch-compile-cg 3.675 (0.96) | torch-compile-ro 3.682 (0.96) | triton 4.512 (0.78) | max-x3-cg 8.041 (0.44)<br>max-x3 8.083 (0.44) |  |
| mm_16x2048x7168 | rtx-5080 | 0.08135 | cublas 0.08465 (0.96)<br>cutlass-tuned 0.3871 (0.21)<br>cutlass 0.529 (0.15) |  |  |  |  | triton 0.1737 (0.47) | max-x3-cg 0.4101 (0.20)<br>max-x3 0.4144 (0.20) | **mojo 0.0823 (0.99)** |
| mm_4096x4096x4096 | rtx-5080 | 3.847 | cublas 3.701 (1.04)<br>cutlass 3.755 (1.02)<br>cutlass-tuned 9.127 (0.42) |  |  |  |  | triton 4.483 (0.86) | max-x3-cg 7.891 (0.49)<br>max-x3 7.936 (0.48) | **mojo 3.492 (1.10)** |
| pj_m128_n28672_k4096 | rtx-5080 | 0.8014 | **lt 0.7573 (1.06)**<br>lt-fresh 0.7611 (1.05)<br>cublas 0.8033 (1.00)<br>cublas-fresh 0.8119 (0.99) | torch-eager 0.8133 (0.99) | torch-compile 0.8249 (0.97) | torch-compile-cg 0.8351 (0.96) | torch-compile-ro 0.8315 (0.96) | triton 1.088 (0.74) | max-x3-cg 1.905 (0.42)<br>max-x3 1.938 (0.41) |  |
| pj_m128_n4096_k14336 | rtx-5080 | 0.4445 | **lt-fresh 0.4054 (1.10)**<br>cublas-fresh 0.4065 (1.09)<br>lt 0.4086 (1.09)<br>cublas 0.4097 (1.08) | torch-eager 0.419 (1.06) | torch-compile 0.4318 (1.03) | torch-compile-cg 0.4386 (1.01) | torch-compile-ro 0.4398 (1.01) | triton 0.6091 (0.73) | max-x3-cg 1.161 (0.38)<br>max-x3 1.196 (0.37) |  |
| pj_m128_n4096_k4096 | rtx-5080 | 0.1393 | **lt-fresh 0.1388 (1.00)**<br>cublas-fresh 0.1399 (1.00)<br>lt 0.1469 (0.95)<br>cublas 0.1476 (0.94) | torch-eager 0.1506 (0.93) | torch-compile 0.162 (0.86) | torch-compile-cg 0.1701 (0.82) | torch-compile-ro 0.1687 (0.83) | triton 0.1951 (0.71) | max-x3-cg 0.3457 (0.40)<br>max-x3 0.355 (0.39) |  |
| pj_m128_n6144_k4096 | rtx-5080 | 0.1962 | **lt-fresh 0.1838 (1.07)**<br>cublas-fresh 0.1852 (1.06)<br>lt 0.1888 (1.04)<br>cublas 0.1894 (1.04) | torch-eager 0.1934 (1.01) | torch-compile 0.2105 (0.93) | torch-compile-cg 0.2151 (0.91) | torch-compile-ro 0.2117 (0.93) | triton 0.3154 (0.62) | max-x3-cg 0.5939 (0.33)<br>max-x3 0.6077 (0.32) |  |
| pj_m16_n18432_k7168 | rtx-5080 | 0.5997 | **lt-fresh 0.5989 (1.00)**<br>cublas-fresh 0.6021 (1.00)<br>lt 0.6224 (0.96)<br>cublas 0.624 (0.96) | torch-eager 0.626 (0.96) | torch-compile 0.631 (0.95) | torch-compile-cg 0.6343 (0.95) | torch-compile-ro 0.6457 (0.93) | triton 0.6433 (0.93) | max-x3-cg 1.25 (0.48)<br>max-x3 1.282 (0.47) |  |
| pj_m16_n2048_k7168 | rtx-5080 | 0.03394 | **lt-fresh 0.0526 (0.65)**<br>cublas-fresh 0.0535 (0.63)<br>lt 0.0821 (0.41)<br>cublas 0.0825 (0.41) | torch-eager 0.0851 (0.40) | torch-compile 0.0973 (0.35) | torch-compile-cg 0.1024 (0.33) | torch-compile-ro 0.1021 (0.33) | triton 0.1764 (0.19) | max-x3-cg 0.1612 (0.21)<br>max-x3 0.1739 (0.20) |  |
| pj_m16_n28672_k4096 | rtx-5080 | 0.5449 | lt-fresh 0.7588 (0.72)<br>lt 0.7612 (0.72)<br>cublas 1.946 (0.28)<br>cublas-fresh 2.003 (0.27) | torch-eager 1.952 (0.28) | **torch-compile 0.5614 (0.97)** | torch-compile-cg 0.5694 (0.96) | torch-compile-ro 1.97 (0.28) | triton 0.579 (0.94) | max-x3-cg 1.136 (0.48)<br>max-x3 1.143 (0.48) |  |
| pj_m16_n4096_k14336 | rtx-5080 | 0.2335 | lt-fresh 0.3246 (0.72)<br>lt 0.3348 (0.70)<br>cublas 0.3383 (0.69)<br>cublas-fresh 0.5273 (0.44) | torch-eager 0.3392 (0.69) | **torch-compile 0.293 (0.80)** | torch-compile-cg 0.3006 (0.78) | torch-compile-ro 0.356 (0.66) | triton 0.3284 (0.71) | max-x3-cg 0.707 (0.33)<br>max-x3 0.7155 (0.33) |  |
| pj_m16_n4096_k4096 | rtx-5080 | 0.03569 | **lt-fresh 0.0593 (0.60)**<br>cublas-fresh 0.0601 (0.59)<br>lt 0.0989 (0.36)<br>cublas 0.1 (0.36) | torch-eager 0.102 (0.35) | torch-compile 0.1004 (0.36) | torch-compile-cg 0.1072 (0.33) | torch-compile-ro 0.1198 (0.30) | triton 0.1137 (0.31) | max-x3-cg 0.1757 (0.20)<br>max-x3 0.1834 (0.19) |  |
| pj_m16_n6144_k4096 | rtx-5080 | 0.08572 | **lt-fresh 0.0905 (0.95)**<br>cublas-fresh 0.1 (0.86)<br>lt 0.1308 (0.66)<br>cublas 0.1439 (0.60) | torch-eager 0.1438 (0.60) | torch-compile 0.1398 (0.61) | torch-compile-cg 0.1457 (0.59) | torch-compile-ro 0.1629 (0.53) | triton 0.1528 (0.56) | max-x3-cg 0.323 (0.27)<br>max-x3 0.3282 (0.26) |  |
| pj_m1_n18432_k7168 | rtx-5080 | 0.5887 | cublas 0.6264 (0.94)<br>lt 0.6277 (0.94)<br>lt-fresh 0.7478 (0.79)<br>cublas-fresh 0.7546 (0.78) | **torch-eager 0.6254 (0.94)** | torch-compile 0.6265 (0.94) | torch-compile-cg 0.6311 (0.93) | torch-compile-ro 0.6419 (0.92) | triton 0.6783 (0.87) | max-cg 0.6328 (0.93)<br>max 0.6446 (0.91) |  |
| pj_m1_n2048_k7168 | rtx-5080 | 0.025 | **lt-fresh 0.0312 (0.80)**<br>cublas-fresh 0.0323 (0.77)<br>lt 0.0793 (0.32)<br>cublas 0.0808 (0.31) | torch-eager 0.0811 (0.31) | torch-compile 0.0926 (0.27) | torch-compile-cg 0.0983 (0.25) | torch-compile-ro 0.0973 (0.26) | triton 0.2224 (0.11) | max-cg 0.0876 (0.29)<br>max 0.1034 (0.24) |  |
| pj_m1_n28672_k4096 | rtx-5080 | 0.5198 | **lt-fresh 0.5075 (1.02)**<br>cublas-fresh 0.5267 (0.99)<br>lt 0.5432 (0.96)<br>cublas 0.5629 (0.92) | torch-eager 0.5662 (0.92) | torch-compile 0.5579 (0.93) | torch-compile-cg 0.5708 (0.91) | torch-compile-ro 0.5858 (0.89) | triton 0.5916 (0.88) | max-cg 0.5605 (0.93)<br>max 0.5816 (0.89) |  |
| pj_m1_n4096_k14336 | rtx-5080 | 0.2239 | **lt-fresh 0.2349 (0.95)**<br>cublas-fresh 0.2364 (0.95)<br>lt 0.2758 (0.81)<br>cublas 0.277 (0.81) | torch-eager 0.2811 (0.80) | torch-compile 0.2933 (0.76) | torch-compile-cg 0.2988 (0.75) | torch-compile-ro 0.3007 (0.74) | triton 0.4278 (0.52) | max-cg 0.2985 (0.75)<br>max 0.3058 (0.73) |  |
| pj_m1_n4096_k4096 | rtx-5080 | 0.03009 | **lt-fresh 0.024 (1.25)**<br>cublas-fresh 0.0287 (1.05)<br>lt 0.0859 (0.35)<br>cublas 0.091 (0.33) | torch-eager 0.0931 (0.32) | torch-compile 0.1013 (0.30) | torch-compile-cg 0.1121 (0.27) | torch-compile-ro 0.1145 (0.26) | triton 0.1447 (0.21) | max-cg 0.1003 (0.30)<br>max 0.1031 (0.29) |  |
| pj_m1_n6144_k4096 | rtx-5080 | 0.06786 | **lt-fresh 0.0538 (1.26)**<br>cublas-fresh 0.0549 (1.24)<br>lt 0.1266 (0.54)<br>cublas 0.127 (0.53) | torch-eager 0.129 (0.53) | torch-compile 0.1396 (0.49) | torch-compile-cg 0.1443 (0.47) | torch-compile-ro 0.152 (0.45) | triton 0.1674 (0.41) | max-cg 0.145 (0.47)<br>max 0.1533 (0.44) |  |
| pj_m2048_n28672_k4096 | rtx-5080 | 11.84 | **cublas-fresh 12.31 (0.96)**<br>lt-fresh 12.32 (0.96)<br>lt 12.32 (0.96)<br>cublas 12.33 (0.96) | torch-eager 12.98 (0.91) | torch-compile 13.03 (0.91) | torch-compile-cg 13.01 (0.91) | torch-compile-ro 13.02 (0.91) | triton 16.31 (0.73) | max-x3 29.17 (0.41)<br>max-x3-cg 31.17 (0.38) |  |
| pj_m2048_n4096_k14336 | rtx-5080 | 6.415 | **lt-fresh 6.457 (0.99)**<br>cublas 6.463 (0.99)<br>cublas-fresh 6.464 (0.99)<br>lt 6.465 (0.99) | torch-eager 6.851 (0.94) | torch-compile 6.868 (0.93) | torch-compile-cg 6.875 (0.93) | torch-compile-ro 6.842 (0.94) | triton 8.553 (0.75) | max-x3-cg 13.91 (0.46)<br>max-x3 14.51 (0.44) |  |
| pj_m2048_n4096_k4096 | rtx-5080 | 1.832 | **lt-fresh 1.797 (1.02)**<br>cublas-fresh 1.799 (1.02)<br>cublas 1.803 (1.02)<br>lt 1.804 (1.02) | torch-eager 1.806 (1.01) | torch-compile 1.814 (1.01) | torch-compile-cg 1.832 (1.00) | torch-compile-ro 1.841 (0.99) | triton 2.605 (0.70) | max-x3-cg 4.131 (0.44)<br>max-x3 4.151 (0.44) |  |
| pj_m2048_n6144_k4096 | rtx-5080 | 2.645 | **lt-fresh 2.653 (1.00)**<br>cublas-fresh 2.654 (1.00)<br>lt 2.659 (0.99)<br>cublas 2.662 (0.99) | torch-eager 2.93 (0.90) | torch-compile 2.834 (0.93) | torch-compile-cg 2.856 (0.93) | torch-compile-ro 2.935 (0.90) | triton 3.604 (0.73) | max-x3-cg 5.855 (0.45)<br>max-x3 6.069 (0.44) |  |
| pj_m128_n28672_k4096_tf32 | rtx-5080 | 0.6987 | **cublas-tf32-fresh 0.6022 (1.16)**<br>lt-tf32-fresh 0.6076 (1.15)<br>lt-tf32 0.6251 (1.12)<br>cublas-tf32 0.6266 (1.12) | torch-eager-tf32 0.6531 (1.07) | torch-compile-tf32 0.6581 (1.06) | torch-compile-cg-tf32 0.6654 (1.05) | torch-compile-ro-tf32 0.6766 (1.03) | triton-tf32 0.6462 (1.08) | max-cg-tf32 0.6759 (1.03)<br>max-tf32 0.6924 (1.01) | mojo-cublas 0.6357 (1.10)<br>mojo 0.6656 (1.05) |
| pj_m128_n4096_k14336_tf32 | rtx-5080 | 0.4057 | lt-tf32-fresh 0.3206 (1.27)<br>cublas-tf32-fresh 0.3211 (1.26)<br>lt-tf32 0.3259 (1.24)<br>cublas-tf32 0.3266 (1.24) | **torch-eager-tf32 0.3163 (1.28)** | torch-compile-tf32 0.3317 (1.22) | torch-compile-cg-tf32 0.3359 (1.21) | torch-compile-ro-tf32 0.3336 (1.22) | triton-tf32 0.3849 (1.05) | max-cg-tf32 0.4764 (0.85)<br>max-tf32 0.4818 (0.84) | mojo-cublas 0.3248 (1.25)<br>mojo 0.4716 (0.86) |
| pj_m128_n4096_k4096_tf32 | rtx-5080 | 0.1371 | **lt-tf32-fresh 0.0855 (1.60)**<br>cublas-tf32-fresh 0.089 (1.54)<br>lt-tf32 0.1118 (1.23)<br>cublas-tf32 0.1155 (1.19) | torch-eager-tf32 0.1134 (1.21) | torch-compile-tf32 0.1246 (1.10) | torch-compile-cg-tf32 0.1303 (1.05) | torch-compile-ro-tf32 0.1319 (1.04) | triton-tf32 0.1289 (1.06) | max-cg-tf32 0.1507 (0.91)<br>max-tf32 0.1579 (0.87) | mojo-cublas 0.115 (1.19)<br>mojo 0.1461 (0.94) |
| pj_m128_n6144_k4096_tf32 | rtx-5080 | 0.1765 | **lt-tf32-fresh 0.1312 (1.34)**<br>lt-tf32 0.1551 (1.14)<br>cublas-tf32 0.2098 (0.84)<br>cublas-tf32-fresh 0.3181 (0.55) | torch-eager-tf32 0.1957 (0.90) | torch-compile-tf32 0.1911 (0.92) | torch-compile-cg-tf32 0.1974 (0.89) | torch-compile-ro-tf32 0.2139 (0.82) | triton-tf32 0.2257 (0.78) | max-cg-tf32 0.2182 (0.81)<br>max-tf32 0.2345 (0.75) | mojo-cublas 0.2001 (0.88)<br>mojo 0.2108 (0.84) |
| pj_m2048_n28672_k4096_tf32 | rtx-5080 | 8.531 | **cublas-tf32-fresh 8.064 (1.06)**<br>lt-tf32-fresh 8.066 (1.06)<br>lt-tf32 8.068 (1.06)<br>cublas-tf32 8.069 (1.06) | torch-eager-tf32 8.557 (1.00) | torch-compile-tf32 8.689 (0.98) | torch-compile-cg-tf32 8.61 (0.99) | torch-compile-ro-tf32 8.604 (0.99) | triton-tf32 9.441 (0.90) | max-tf32 9.658 (0.88)<br>max-cg-tf32 9.691 (0.88) | mojo-cublas 8.441 (1.01)<br>mojo 9.241 (0.92) |
| pj_m2048_n4096_k14336_tf32 | rtx-5080 | 4.356 | **lt-tf32-fresh 4.273 (1.02)**<br>cublas-tf32-fresh 4.274 (1.02)<br>lt-tf32 4.277 (1.02)<br>cublas-tf32 4.28 (1.02) | torch-eager-tf32 4.76 (0.92) | torch-compile-tf32 4.538 (0.96) | torch-compile-cg-tf32 4.525 (0.96) | torch-compile-ro-tf32 4.781 (0.91) | triton-tf32 5.022 (0.87) | max-tf32 4.719 (0.92)<br>max-cg-tf32 4.788 (0.91) | mojo-cublas 4.273 (1.02)<br>mojo 4.653 (0.94) |
| pj_m2048_n4096_k4096_tf32 | rtx-5080 | 1.329 | **lt-tf32-fresh 1.175 (1.13)**<br>cublas-tf32-fresh 1.176 (1.13)<br>lt-tf32 1.186 (1.12)<br>cublas-tf32 1.187 (1.12) | torch-eager-tf32 1.319 (1.01) | torch-compile-tf32 1.261 (1.05) | torch-compile-cg-tf32 1.27 (1.05) | torch-compile-ro-tf32 1.338 (0.99) | triton-tf32 1.37 (0.97) | max-cg-tf32 1.307 (1.02)<br>max-tf32 1.334 (1.00) | mojo-cublas 1.176 (1.13)<br>mojo 1.291 (1.03) |
| pj_m2048_n6144_k4096_tf32 | rtx-5080 | 2.016 | cublas-tf32-fresh 1.768 (1.14)<br>lt-tf32-fresh 1.77 (1.14)<br>lt-tf32 1.778 (1.13)<br>cublas-tf32 1.78 (1.13) | torch-eager-tf32 1.869 (1.08) | torch-compile-tf32 1.839 (1.10) | torch-compile-cg-tf32 1.849 (1.09) | torch-compile-ro-tf32 1.897 (1.06) | triton-tf32 2.002 (1.01) | max-cg-tf32 1.857 (1.09)<br>max-tf32 1.877 (1.07) | **mojo-cublas 1.741 (1.16)**<br>mojo 1.845 (1.09) |
| pj_m128_n28672_k4096_bf16 | rtx-5080 | 0.3443 | lt-bf16 0.3409 (1.01)<br>cublas-bf16 0.3429 (1.00) | **torch-bf16 0.336 (1.02)** | torch-bf16-compile 0.3401 (1.01) | torch-bf16-compile-cg 0.3481 (0.99) | torch-bf16-compile-ro 0.3538 (0.97) | triton-bf16 0.3415 (1.01) | max-cg-bf16 0.3389 (1.02)<br>max-bf16 0.3515 (0.98) | mojo 0.3606 (0.95) |
| pj_m128_n4096_k14336_bf16 | rtx-5080 | 0.1759 | lt-bf16 0.1789 (0.98)<br>cublas-bf16 0.1797 (0.98) | **torch-bf16 0.1782 (0.99)** | torch-bf16-compile 0.1905 (0.92) | torch-bf16-compile-cg 0.1939 (0.91) | torch-bf16-compile-ro 0.1961 (0.90) | triton-bf16 0.2043 (0.86) | max-cg-bf16 0.2432 (0.72)<br>max-bf16 0.254 (0.69) | mojo 0.2421 (0.73) |
| pj_m128_n4096_k4096_bf16 | rtx-5080 | 0.06295 | lt-bf16 0.0632 (1.00)<br>cublas-bf16 0.0639 (0.99) | **torch-bf16 0.0607 (1.04)** | torch-bf16-compile 0.072 (0.87) | torch-bf16-compile-cg 0.0786 (0.80) | torch-bf16-compile-ro 0.0774 (0.81) | triton-bf16 0.0784 (0.80) | max-cg-bf16 0.083 (0.76)<br>max-bf16 0.0918 (0.69) | mojo 0.0821 (0.77) |
| pj_m128_n6144_k4096_bf16 | rtx-5080 | 0.07387 | **lt-bf16 0.0756 (0.98)**<br>cublas-bf16 0.1651 (0.45) | torch-bf16 0.0921 (0.80) | torch-bf16-compile 0.1028 (0.72) | torch-bf16-compile-cg 0.1099 (0.67) | torch-bf16-compile-ro 0.1092 (0.68) | triton-bf16 0.1233 (0.60) | max-cg-bf16 0.1148 (0.64)<br>max-bf16 0.1218 (0.61) | mojo 0.115 (0.64) |
| pj_m16_n28672_k4096_bf16 | rtx-5080 | 0.2252 | **lt-bf16 0.285 (0.79)**<br>cublas-bf16 0.2876 (0.78) | torch-bf16 0.2866 (0.79) | torch-bf16-compile 0.2917 (0.77) | torch-bf16-compile-cg 0.3035 (0.74) | torch-bf16-compile-ro 0.3103 (0.73) | triton-bf16 0.3039 (0.74) | max-cg-bf16 0.2916 (0.77)<br>max-bf16 0.3003 (0.75) | mojo 0.2915 (0.77) |
| pj_m16_n4096_k14336_bf16 | rtx-5080 | 0.08497 | cublas-bf16 0.1801 (0.47)<br>lt-bf16 0.1823 (0.47) | torch-bf16 0.187 (0.45) | **torch-bf16-compile 0.1581 (0.54)** | torch-bf16-compile-cg 0.1653 (0.51) | torch-bf16-compile-ro 0.2046 (0.42) | triton-bf16 0.207 (0.41) | max-cg-bf16 0.1839 (0.46)<br>max-bf16 0.2067 (0.41) | mojo 0.1805 (0.47) |
| pj_m16_n4096_k4096_bf16 | rtx-5080 | 0.03689 | cublas-bf16 0.0595 (0.62)<br>lt-bf16 0.17 (0.22) | torch-bf16 0.0609 (0.61) | torch-bf16-compile 0.0609 (0.61) | torch-bf16-compile-cg 0.0675 (0.55) | torch-bf16-compile-ro 0.0782 (0.47) | triton-bf16 0.0794 (0.46) | max-cg-bf16 0.0535 (0.69)<br>max-bf16 0.0602 (0.61) | **mojo 0.0502 (0.73)** |
| pj_m16_n6144_k4096_bf16 | rtx-5080 | 0.055 | **lt-bf16 0.068 (0.81)**<br>cublas-bf16 0.0689 (0.80) | torch-bf16 0.0711 (0.77) | torch-bf16-compile 0.0821 (0.67) | torch-bf16-compile-cg 0.0865 (0.64) | torch-bf16-compile-ro 0.0882 (0.62) | triton-bf16 0.0888 (0.62) | max-cg-bf16 0.0909 (0.61)<br>max-bf16 0.0981 (0.56) | mojo 0.0871 (0.63) |
| pj_m1_n28672_k4096_bf16 | rtx-5080 | 0.2098 | lt-bf16 0.2834 (0.74)<br>cublas-bf16 0.2879 (0.73) | torch-bf16 0.2895 (0.72) | torch-bf16-compile 0.2923 (0.72) | torch-bf16-compile-cg 0.3072 (0.68) | torch-bf16-compile-ro 0.3106 (0.68) | triton-bf16 0.3282 (0.64) | max-cg-bf16 0.3286 (0.64)<br>max-bf16 0.3361 (0.62) | **mojo 0.2822 (0.74)** |
| pj_m1_n4096_k14336_bf16 | rtx-5080 | 0.07923 | **lt-bf16 0.1428 (0.55)**<br>cublas-bf16 0.1438 (0.55) | torch-bf16 0.1469 (0.54) | torch-bf16-compile 0.1624 (0.49) | torch-bf16-compile-cg 0.169 (0.47) | torch-bf16-compile-ro 0.1658 (0.48) | triton-bf16 0.2213 (0.36) | max-cg-bf16 0.198 (0.40)<br>max-bf16 0.2126 (0.37) | mojo 0.1468 (0.54) |
| pj_m1_n4096_k4096_bf16 | rtx-5080 | 0.02459 | lt-bf16 0.0506 (0.49)<br>cublas-bf16 0.0708 (0.35) | torch-bf16 0.0728 (0.34) | torch-bf16-compile 0.0683 (0.36) | torch-bf16-compile-cg 0.0746 (0.33) | torch-bf16-compile-ro 0.091 (0.27) | triton-bf16 0.0899 (0.27) | max-cg-bf16 0.0711 (0.35)<br>max-bf16 0.0778 (0.32) | **mojo 0.0486 (0.51)** |
| pj_m1_n6144_k4096_bf16 | rtx-5080 | 0.02857 | **lt-bf16 0.0683 (0.42)**<br>cublas-bf16 0.0836 (0.34) | torch-bf16 0.0859 (0.33) | torch-bf16-compile 0.0821 (0.35) | torch-bf16-compile-cg 0.0878 (0.33) | torch-bf16-compile-ro 0.1054 (0.27) | triton-bf16 0.1031 (0.28) | max-cg-bf16 0.0946 (0.30)<br>max-bf16 0.1021 (0.28) | mojo 0.0685 (0.42) |
| pj_m2048_n28672_k4096_bf16 | rtx-5080 | 3.987 | **lt-bf16 4.066 (0.98)**<br>cublas-bf16 4.069 (0.98) | torch-bf16 4.312 (0.92) | torch-bf16-compile 4.218 (0.95) | torch-bf16-compile-cg 4.255 (0.94) | torch-bf16-compile-ro 4.329 (0.92) | triton-bf16 4.289 (0.93) | max-cg-bf16 4.205 (0.95)<br>max-bf16 4.239 (0.94) | mojo 4.185 (0.95) |
| pj_m2048_n4096_k14336_bf16 | rtx-5080 | 2.116 | **lt-bf16 2.045 (1.03)**<br>cublas-bf16 2.045 (1.03) | torch-bf16 2.109 (1.00) | torch-bf16-compile 2.14 (0.99) | torch-bf16-compile-cg 2.134 (0.99) | torch-bf16-compile-ro 2.129 (0.99) | triton-bf16 2.315 (0.91) | max-bf16 2.425 (0.87)<br>max-cg-bf16 2.454 (0.86) | mojo 2.406 (0.88) |
| pj_m2048_n4096_k4096_bf16 | rtx-5080 | 0.6466 | **lt-bf16 0.5994 (1.08)**<br>cublas-bf16 0.6019 (1.07) | torch-bf16 0.6133 (1.05) | torch-bf16-compile 0.6233 (1.04) | torch-bf16-compile-cg 0.6254 (1.03) | torch-bf16-compile-ro 0.6276 (1.03) | triton-bf16 0.6417 (1.01) | max-cg-bf16 0.662 (0.98)<br>max-bf16 0.6694 (0.97) | mojo 0.6554 (0.99) |
| pj_m2048_n6144_k4096_bf16 | rtx-5080 | 0.9383 | **lt-bf16 0.8831 (1.06)**<br>cublas-bf16 0.8951 (1.05) | torch-bf16 0.9028 (1.04) | torch-bf16-compile 0.926 (1.01) | torch-bf16-compile-cg 0.921 (1.02) | torch-bf16-compile-ro 0.9158 (1.02) | triton-bf16 0.9259 (1.01) | max-cg-bf16 0.9364 (1.00)<br>max-bf16 0.9665 (0.97) | mojo 0.9364 (1.00) |

### MLP chains

| workload | part | Mapal ms | vendor libs | torch eager | torch.compile | compile + CUDA graphs | reduce-overhead | hand Triton | MAX graph (Mojo kernels) | hand Mojo |
|---|---|---:|---|---|---|---|---|---|---|---|
| mlp2_2048 | rtx-5080 | 1.823 | **chain-lt2 1.767 (1.03)**<br>chain-streams 1.796 (1.02)<br>chain-lt 1.85 (0.99)<br>chain-eager 1.876 (0.97)<br>chain-cutlass 2.367 (0.77) | torch-eager 1.898 (0.96) | torch-compile 1.897 (0.96) | torch-compile-cg 1.892 (0.96) | torch-compile-ro 1.901 (0.96) | triton 2.46 (0.74) | max-x3-cg 4.763 (0.38)<br>max-x3 4.783 (0.38) |  |
| mlp_2048 | rtx-5080 | 0.8817 | **chain-lt 0.9252 (0.95)**<br>chain-eager 0.9377 (0.94)<br>chain-cutlass 1.103 (0.80) | torch-eager 0.9406 (0.94) | torch-compile 0.9509 (0.93) | torch-compile-cg 0.9563 (0.92) | torch-compile-ro 0.9572 (0.92) | triton 1.242 (0.71) | max-x3-cg 2.367 (0.37)<br>max-x3 2.399 (0.37) |  |
| mlp_512 | rtx-5080 | 0.04053 | **chain-lt 0.0457 (0.89)**<br>chain-eager 0.0479 (0.85)<br>chain-cutlass 0.111 (0.37) | torch-eager 0.0496 (0.82) | torch-compile 0.0501 (0.81) | torch-compile-cg 0.0546 (0.74) | torch-compile-ro 0.0664 (0.61) | triton 0.0559 (0.73) | max-x3-cg 0.1848 (0.22)<br>max-x3 0.2025 (0.20) |  |
| smlp_4096_256_1024 | rtx-5080 | 0.1575 | **chain-lt 0.1584 (0.99)**<br>chain-cutlass 0.1603 (0.98)<br>chain-eager 0.1714 (0.92) | torch-eager 0.1821 (0.86) | torch-compile 0.1693 (0.93) | torch-compile-cg 0.174 (0.90) | torch-compile-ro 0.188 (0.84) | triton 0.2029 (0.78) | max-x3-cg 0.4068 (0.39)<br>max-x3 0.4215 (0.37) |  |
| mlp2_2048_tf32 | rtx-5080 | 1.572 |  | torch-eager-tf32 1.553 (1.01) | torch-compile-tf32 1.307 ✗gate | torch-compile-cg-tf32 1.311 ✗gate | torch-compile-ro-tf32 1.549 (1.01) | triton-tf32 1.462 ✗gate | max-cg-tf32 1.389 ✗gate<br>max-tf32 1.426 ✗gate | **mojo-cublas 1.37 (1.15)**<br>mojo 1.381 ✗gate |
| mlp_2048_tf32 | rtx-5080 | 0.7859 |  | torch-eager-tf32 0.7701 (1.02) | torch-compile-tf32 0.6607 ✗gate | torch-compile-cg-tf32 0.6646 ✗gate | torch-compile-ro-tf32 0.7861 (1.00) | triton-tf32 0.7545 ✗gate | max-cg-tf32 0.6978 ✗gate<br>max-tf32 0.7251 ✗gate | **mojo-cublas 0.6821 (1.15)**<br>mojo 0.6898 ✗gate |

### Attention / softmax / long rows

| workload | part | Mapal ms | vendor libs | torch eager | torch.compile | compile + CUDA graphs | reduce-overhead | SDPA | hand Triton | hand CUDA | MAX graph (Mojo kernels) | hand Mojo |
|---|---|---:|---|---|---|---|---|---|---|---|---|---|
| attn_1024_64 | rtx-5080 | 0.0339 | chain-eager 0.0443 (0.77) | torch-eager 0.0559 (0.61) | torch-compile 0.047 (0.72) | torch-compile-cg 0.0544 (0.62)<br>torch-sdpa-compile-cg 0.0547 (0.62) | torch-compile-ro 0.0523 (0.65) | torch-sdpa-compile 0.057 (0.59)<br>torch-sdpa 0.058 (0.58) | triton 0.2064 (0.16) | chain-fused 0.0374 (0.91) | max-x3-cg 0.1982 (0.17)<br>max-x3 0.2037 (0.17) | **mojo 0.0322 (1.05)** |
| attn_2048_128 | rtx-5080 | 0.1138 | chain-eager 0.1426 (0.80) | torch-eager 0.1592 (0.71) | torch-compile 0.1282 (0.89) | torch-sdpa-compile-cg 0.1191 (0.96)<br>torch-compile-cg 0.1237 (0.92) | torch-compile-ro 0.1279 (0.89) | torch-sdpa-compile 0.1146 (0.99)<br>torch-sdpa 0.1567 (0.73) | triton 0.8321 (0.14) | chain-fused 0.1312 (0.87) | max-x3-cg 0.3157 (0.36)<br>max-x3 0.3307 (0.34) | **mojo 0.1032 (1.10)** |
| attn_2048_64 | rtx-5080 | 0.07309 | chain-eager 0.1113 (0.66) | torch-eager 0.1306 (0.56) | torch-compile 0.0979 (0.75) | torch-sdpa-compile-cg 0.1009 (0.72)<br>torch-compile-cg 0.1112 (0.66) | torch-compile-ro 0.0956 (0.76) | torch-sdpa-compile 0.0943 (0.78)<br>torch-sdpa 0.1272 (0.57) | triton 0.3516 (0.21) | chain-fused 0.0972 (0.75) | max-x3-cg 0.3832 (0.19)<br>max-x3 0.3891 (0.19) | **mojo 0.0731 (1.00)** |
| causal_1024_256 | rtx-5080 | 12.54 |  | torch-eager 98.24 (0.13) | torch-compile 57.08 (0.22) | torch-compile-cg 45.9 (0.27) | torch-compile-ro 47.59 (0.26) |  |  |  | max-cg 15.21 (0.82)<br>max 54.95 (0.23) | **mojo 7.975 (1.57)** |
| decode_1024_256 | rtx-5080 | 8.625 | chain-nocache 23.76 (0.36) | torch-eager 52.23 (0.17) | torch-compile 49.45 (0.17) | torch-compile-cg 46.52 (0.19) | torch-compile-ro 46.24 (0.19) |  |  | chain-cache 16.4 (0.53) | max-cg 14.74 (0.58)<br>max 50.76 (0.17) | **mojo 6.064 (1.42)** |
| gen_1024_512_256 | rtx-5080 | 6.715 |  | torch-eager 50.5 (0.13) | torch-compile 28.98 (0.23) | torch-compile-cg 25.2 (0.27) | torch-compile-ro 24.15 (0.28) |  |  |  | max-x3-cg 7.896 (0.85)<br>max-x3 27.51 (0.24) | **mojo 4.313 (1.56)** |
| lsm_1_131072 | rtx-5080 | 0.01705 |  | torch-eager 0.0433 (0.39) | torch-compile 0.0463 (0.37) | torch-sdpa-compile-cg 0.0446 (0.38)<br>torch-compile-cg 0.0464 (0.37) | torch-compile-ro 0.046 (0.37) | torch-sdpa-compile 0.0488 (0.35)<br>torch-sdpa 0.0574 (0.30) |  |  | max-cg 0.0594 (0.29)<br>max 0.0673 (0.25) | **mojo 0.0196 (0.87)** |
| lsm_32_8192 | rtx-5080 | 0.01633 |  | torch-eager 0.0357 (0.46) | torch-compile 0.026 (0.63) | torch-sdpa-compile-cg 0.0337 (0.48)<br>torch-compile-cg 0.0342 (0.48) | torch-compile-ro 0.033 (0.49) | torch-sdpa 0.0204 (0.80)<br>torch-sdpa-compile 0.031 (0.53) | triton 0.038 (0.43) |  | max-x3-cg 0.0904 (0.18)<br>max-x3 0.0997 (0.16) | **mojo 0.0132 (1.24)** |
| lsm_4_32768 | rtx-5080 | 0.01517 |  | torch-eager 0.035 (0.43) | torch-compile 0.0475 (0.32) | torch-sdpa-compile-cg 0.0357 (0.42)<br>torch-compile-cg 0.0361 (0.42) | torch-compile-ro 0.037 (0.41) | torch-sdpa 0.0249 (0.61)<br>torch-sdpa-compile 0.0469 (0.32) |  |  | max-x3-cg 0.1098 (0.14)<br>max-x3 0.1174 (0.13) | **mojo 0.013 (1.17)** |
| prefill_1024_512_256 | rtx-5080 | 6.73 |  | torch-eager 50.16 (0.13) | torch-compile 28.99 (0.23) | torch-compile-cg 24.5 (0.27) | torch-compile-ro 23.95 (0.28) |  |  |  | max-x3-cg 7.888 (0.85)<br>max-x3 27.88 (0.24) | **mojo 4.322 (1.56)** |
| rowsum_2048 | rtx-5080 | 0.4541 | **chain-eager 0.4671 (0.97)**<br>chain-gemv 0.4702 (0.97) | torch-eager 0.4726 (0.96) | torch-compile 0.4845 (0.94) | torch-compile-cg 0.4887 (0.93) | torch-compile-ro 0.4903 (0.93) |  |  |  | max-x3-cg 1.21 (0.38)<br>max-x3 1.231 (0.37) | mojo 0.4708 (0.96) |
| rowsum_4096 | rtx-5080 | 3.921 | chain-gemv 3.775 (1.04)<br>chain-eager 3.789 (1.04) | torch-eager 3.642 (1.08) | torch-compile 3.64 (1.08) | torch-compile-cg 3.647 (1.08) | torch-compile-ro 3.647 (1.08) |  |  |  | max-x3-cg 7.941 (0.49)<br>max-x3 7.984 (0.49) | **mojo 3.508 (1.12)** |
| softmax_rows_2048 | rtx-5080 | 0.465 | chain-eager 0.507 (0.92) | torch-eager 0.5299 (0.88) | torch-compile 0.4935 (0.94) | torch-compile-cg 0.4965 (0.94) | torch-compile-ro 0.5014 (0.93) |  | triton 0.6549 (0.71) | chain-fused 0.4946 (0.94) | max-x3-cg 1.22 (0.38)<br>max-x3 1.239 (0.38) | **mojo 0.471 (0.99)** |
| softmax_rows_4096 | rtx-5080 | 3.986 | chain-eager 4.107 (0.97) | torch-eager 4.218 (0.95) | torch-compile 3.733 (1.07) | torch-compile-cg 3.701 (1.08) | torch-compile-ro 3.7 (1.08) |  | triton 4.671 (0.85) | chain-fused 3.949 (1.01) | max-x3-cg 7.98 (0.50)<br>max-x3 8.011 (0.50) | **mojo 3.579 (1.11)** |

### LLM decode / prefill / block (f32, tf32, bf16 storage)

| workload | part | Mapal ms | torch eager | torch.compile | compile + CUDA graphs | reduce-overhead | SDPA | FlashAttention-2/3 | FlashInfer | hand Triton | Liger | MAX graph (Mojo kernels) |
|---|---|---:|---|---|---|---|---|---|---|---|---|---|
| llm_blkdec_b1_l4096 | rtx-5080 | 1.074 | torch-eager 1.17 (0.92) | **torch-compile 1.084 (0.99)** | torch-compile-cg 1.093 (0.98) | torch-compile-ro 1.123 (0.96) | torch-sdpa 1.573 (0.68)<br>torch-sdpa-efficient 1.893 (0.57) |  |  |  | liger 1.967 (0.55) |  |
| llm_blkpre_t2048 | rtx-5080 | 26.39 | torch-eager 33.17 (0.80) | torch-compile 28.17 (0.94) | torch-compile-cg 28.2 (0.94) | torch-compile-ro 29.22 (0.90) | **torch-sdpa-efficient 27.2 (0.97)**<br>torch-sdpa 33.65 (0.78) |  |  | triton 30.76 (0.86) | liger 28.44 (0.93) |  |
| llm_dec_b1_l2048 | rtx-5080 | 0.2149 | torch-eager 0.2989 (0.72) | torch-compile 0.2602 (0.83) | torch-compile-cg 0.2698 (0.80) | **torch-compile-ro 0.2592 (0.83)** | torch-sdpa 0.4885 (0.44)<br>torch-sdpa-efficient 0.6726 (0.32) |  |  |  | liger 0.7498 (0.29) |  |
| llm_dec_b1_l8192 | rtx-5080 | 0.2854 | torch-eager 0.4024 (0.71) | **torch-compile 0.3471 (0.82)** | torch-compile-cg 0.3584 (0.80) | torch-compile-ro 0.3539 (0.81) | torch-sdpa 1.291 (0.22)<br>torch-sdpa-efficient 1.947 (0.15) |  |  |  | liger 2.029 (0.14) |  |
| llm_dec_b32_l2048 | rtx-5080 | 0.8497 | torch-eager 2.629 (0.32) | **torch-compile 2.283 (0.37)** | torch-compile-cg 2.308 (0.37) | torch-compile-ro 2.407 (0.35) | torch-sdpa-efficient 8.027 (0.11)<br>torch-sdpa 8.865 (0.10) |  |  |  | liger 8.419 (0.10) |  |
| llm_dec_b32_l8192 | rtx-5080 | 2.758 | torch-eager 10.7 (0.26) | **torch-compile 9.502 (0.29)** | torch-compile-cg 9.809 (0.28) | torch-compile-ro 10 (0.28) | torch-sdpa-efficient 30.12 (0.09) |  |  |  |  |  |
| llm_dec_b8_l2048 | rtx-5080 | 0.391 | torch-eager 0.8409 (0.46) | **torch-compile 0.6856 (0.57)** | torch-compile-cg 0.7075 (0.55) | torch-compile-ro 0.7524 (0.52) | torch-sdpa 2.41 (0.16)<br>torch-sdpa-efficient 2.44 (0.16) |  |  |  | liger 2.622 (0.15) |  |
| llm_dec_b8_l8192 | rtx-5080 | 0.9046 | torch-eager 2.798 (0.32) | torch-compile 2.472 (0.37) | **torch-compile-cg 2.454 (0.37)** | torch-compile-ro 2.59 (0.35) | torch-sdpa-efficient 8.698 (0.10)<br>torch-sdpa 8.733 (0.10) |  |  |  | liger 9.217 (0.10) |  |
| llm_pre_t2048 | rtx-5080 | 6.862 | torch-eager 14.31 (0.48) | torch-compile 8.79 (0.78) | torch-compile-cg 8.778 (0.78) | torch-compile-ro 9.819 (0.70) | **torch-sdpa-efficient 7.709 (0.89)**<br>torch-sdpa 14.4 (0.48) |  |  | triton 10.02 (0.68) | liger 8.067 (0.85) |  |
| llm_pre_t8192 | rtx-5080 | 47.55 | torch-eager 174.7 (0.27) | torch-compile 88.43 (0.54) | torch-compile-cg 89.66 (0.53) | torch-compile-ro 105.3 (0.45) | torch-sdpa-efficient 56.38 (0.84) |  |  | triton 88.69 (0.54) | **liger 55.7 (0.85)** |  |
| llm_blkpre_t2048_tf32 | rtx-5080 | 22.37 | torch-eager-tf32 24.26 (0.92) | torch-compile-tf32 18.7 (1.20) | **torch-compile-cg-tf32 18.68 (1.20)** | torch-compile-ro-tf32 19.62 (1.14) | torch-sdpa-tf32 24.07 (0.93) |  |  | triton-tf32 19.03 (1.18) | liger-tf32 20.15 (1.11) | max-cg-tf32 19.53 (1.15)<br>max-tf32 19.58 (1.14) |
| llm_pre_t2048_tf32 | rtx-5080 | 5.554 | torch-eager-tf32 12.27 (0.45) | torch-compile-tf32 6.839 (0.81) | torch-compile-cg-tf32 6.693 (0.83) | torch-compile-ro-tf32 6.843 (0.81) | torch-sdpa-tf32 11.07 (0.50) |  |  | triton-tf32 4.775 (1.16) | liger-tf32 6.282 (0.88) | **max-cg-tf32 4.748 (1.17)**<br>max-tf32 4.767 (1.17) |
| llm_blkdec_b1_l4096_bf16w | rtx-5080 | 0.6229 | torch-bf16 0.6459 (0.96) | **torch-bf16-compile 0.5633 (1.11)** | torch-bf16-compile-cg 0.5673 (1.10) | torch-bf16-compile-ro 0.9866 (0.63) | torch-bf16-cudnn 0.6975 (0.89)<br>torch-bf16-efficient 1.023 (0.61) | fa2-bf16 0.6669 (0.93) | flashinfer-bf16 0.8256 (0.75) |  | liger-bf16 0.7142 (0.87) | max-cg-bf16 0.5463 ✗gate<br>max-bf16 0.5866 ✗gate<br>max-bf16-np1 0.6097 (1.02)<br>max-cg-bf16-np1 0.6118 (1.02) |
| llm_blkpre_t2048_bf16w | rtx-5080 | 19.96 | torch-bf16 8.888 (2.25) | **torch-bf16-compile 8.172 (2.44)** | torch-bf16-compile-cg 8.198 (2.43) | torch-bf16-compile-ro 8.454 (2.36) | torch-bf16-cudnn 8.852 (2.25)<br>torch-bf16-efficient 9.402 (2.12) | fa2-bf16 9.325 (2.14) | flashinfer-bf16 9.278 (2.15) | triton-bf16 9.331 (2.14) | liger-bf16 8.935 (2.23) | max-cg-bf16 8.885 (2.25)<br>max-bf16 9.276 (2.15) |
| llm_dec_b1_l2048_bf16w | rtx-5080 | 0.1305 | torch-bf16 0.2047 (0.64) | torch-bf16-compile 0.1451 (0.90) | torch-bf16-compile-cg 0.1568 (0.83) | torch-bf16-compile-ro 0.2963 (0.44) | torch-bf16-cudnn 0.2511 (0.52)<br>torch-bf16-efficient 0.3915 (0.33) | fa2-bf16 0.2393 (0.55) | flashinfer-bf16 0.3656 (0.36) |  | liger-bf16 0.3043 (0.43) | **max-cg-bf16 0.1224 (1.07)**<br>max-bf16 0.1225 (1.07)<br>max-bf16-np1 0.1536 (0.85)<br>max-cg-bf16-np1 0.1608 (0.81) |
| llm_dec_b1_l8192_bf16w | rtx-5080 | 0.1925 | torch-bf16 0.2267 (0.85) | torch-bf16-compile 0.1847 (1.04) | torch-bf16-compile-cg 0.1949 (0.99) | torch-bf16-compile-ro 1.022 (0.19) | torch-bf16-cudnn 0.2519 (0.76)<br>torch-bf16-efficient 0.9598 (0.20) | fa2-bf16 0.2291 (0.84) | flashinfer-bf16 0.4078 (0.47) |  | liger-bf16 0.2817 (0.68) | **max-bf16 0.1551 (1.24)**<br>max-cg-bf16 0.1631 (1.18)<br>max-bf16-np1 0.2765 (0.70)<br>max-cg-bf16-np1 0.2816 (0.68) |
| llm_dec_b32_l2048_bf16w | rtx-5080 | 0.7771 | torch-bf16 0.6123 (1.27) | torch-bf16-compile 0.4634 (1.68) | torch-bf16-compile-cg 0.4747 (1.64) | torch-bf16-compile-ro 7.659 (0.10) | torch-bf16-cudnn 0.5512 (1.41)<br>torch-bf16-efficient 3.819 (0.20) | fa2-bf16 0.5777 (1.35) | flashinfer-bf16 0.648 (1.20) |  | liger-bf16 0.6959 (1.12) | **max-bf16 0.4498 (1.73)**<br>max-cg-bf16 0.4531 (1.71) |
| llm_dec_b32_l8192_bf16w | rtx-5080 | 2.844 | torch-bf16 1.852 (1.54) | torch-bf16-compile 1.491 (1.91) | torch-bf16-compile-cg 1.525 (1.86) | torch-bf16-compile-ro 29.9 (0.10) | torch-bf16-cudnn 1.497 (1.90)<br>torch-bf16-efficient 14.48 (0.20) | fa2-bf16 1.645 (1.73) | flashinfer-bf16 1.566 (1.82) |  | liger-bf16 1.948 (1.46) | **max-cg-bf16 1.387 (2.05)**<br>max-bf16 1.388 (2.05) |
| llm_dec_b8_l2048_bf16w | rtx-5080 | 0.2959 | torch-bf16 0.2786 (1.06) | torch-bf16-compile 0.2221 (1.33) | torch-bf16-compile-cg 0.2351 (1.26) | torch-bf16-compile-ro 1.942 (0.15) | torch-bf16-cudnn 0.3132 (0.94)<br>torch-bf16-efficient 1.241 (0.24) | fa2-bf16 0.2929 (1.01) | flashinfer-bf16 0.4202 (0.70) |  | liger-bf16 0.354 (0.84) | **max-bf16 0.215 (1.38)**<br>max-cg-bf16 0.2195 (1.35) |
| llm_dec_b8_l8192_bf16w | rtx-5080 | 0.8103 | torch-bf16 0.5107 (1.59) | torch-bf16-compile 0.4916 (1.65) | torch-bf16-compile-cg 0.5063 (1.60) | torch-bf16-compile-ro 7.707 (0.11) | torch-bf16-cudnn 0.5548 (1.46)<br>torch-bf16-efficient 4.172 (0.19) | fa2-bf16 0.5381 (1.51) | flashinfer-bf16 0.6406 (1.26) |  | liger-bf16 0.6083 (1.33) | **max-cg-bf16 0.4528 (1.79)**<br>max-bf16 0.453 (1.79) |
| llm_pre_t2048_bf16w | rtx-5080 | 5.224 | torch-bf16 2.322 (2.25) | torch-bf16-compile 1.978 (2.64) | **torch-bf16-compile-cg 1.975 (2.65)** | torch-bf16-compile-ro 2.003 (2.61) | torch-bf16-cudnn 2.185 (2.39)<br>torch-bf16-efficient 2.901 (1.80) | fa2-bf16 2.383 (2.19) | flashinfer-bf16 2.399 (2.18) | triton-bf16 2.427 (2.15) | liger-bf16 2.133 (2.45) | max-cg-bf16 2.083 (2.51)<br>max-bf16 2.141 (2.44) |
| llm_blkdec_b1_l4096_bf16kv | rtx-5080 | 0.6051 | torch-bf16 0.6459 (0.94) | **torch-bf16-compile 0.5633 (1.07)** | torch-bf16-compile-cg 0.5673 (1.07) | torch-bf16-compile-ro 0.9866 (0.61) | torch-bf16-cudnn 0.6975 (0.87)<br>torch-bf16-efficient 1.023 (0.59) | fa2-bf16 0.6669 (0.91) | flashinfer-bf16 0.8256 (0.73) |  | liger-bf16 0.7142 (0.85) | max-cg-bf16 0.5442 ✗gate<br>max-bf16 0.5464 ✗gate<br>max-bf16-np1 0.6093 (0.99)<br>max-cg-bf16-np1 0.6124 (0.99) |
| llm_dec_b1_l2048_bf16kv | rtx-5080 | 0.1225 | torch-bf16 0.2047 (0.60) | torch-bf16-compile 0.1451 (0.84) | torch-bf16-compile-cg 0.1568 (0.78) | torch-bf16-compile-ro 0.2963 (0.41) | torch-bf16-cudnn 0.2511 (0.49)<br>torch-bf16-efficient 0.3915 (0.31) | fa2-bf16 0.2393 (0.51) | flashinfer-bf16 0.3656 (0.34) |  | liger-bf16 0.3043 (0.40) | **max-bf16 0.1216 (1.01)**<br>max-cg-bf16 0.1228 (1.00)<br>max-bf16-np1 0.1539 (0.80)<br>max-cg-bf16-np1 0.1573 (0.78) |
| llm_dec_b1_l8192_bf16kv | rtx-5080 | 0.1584 | torch-bf16 0.2267 (0.70) | torch-bf16-compile 0.1847 (0.86) | torch-bf16-compile-cg 0.1949 (0.81) | torch-bf16-compile-ro 1.022 (0.15) | torch-bf16-cudnn 0.2519 (0.63)<br>torch-bf16-efficient 0.9598 (0.16) | fa2-bf16 0.2291 (0.69) | flashinfer-bf16 0.4078 (0.39) |  | liger-bf16 0.2817 (0.56) | **max-bf16 0.1545 (1.02)**<br>max-cg-bf16 0.1676 (0.95)<br>max-bf16-np1 0.2788 (0.57)<br>max-cg-bf16-np1 0.2823 (0.56) |
| llm_dec_b32_l2048_bf16kv | rtx-5080 | 0.4939 | torch-bf16 0.6123 (0.81) | torch-bf16-compile 0.4634 (1.07) | torch-bf16-compile-cg 0.4747 (1.04) | torch-bf16-compile-ro 7.659 (0.06) | torch-bf16-cudnn 0.5512 (0.90)<br>torch-bf16-efficient 3.819 (0.13) | fa2-bf16 0.5777 (0.85) | flashinfer-bf16 0.648 (0.76) |  | liger-bf16 0.6959 (0.71) | **max-bf16 0.452 (1.09)**<br>max-cg-bf16 0.4544 (1.09) |
| llm_dec_b32_l8192_bf16kv | rtx-5080 | 1.697 | torch-bf16 1.852 (0.92) | torch-bf16-compile 1.491 (1.14) | torch-bf16-compile-cg 1.525 (1.11) | torch-bf16-compile-ro 29.9 (0.06) | torch-bf16-cudnn 1.497 (1.13)<br>torch-bf16-efficient 14.48 (0.12) | fa2-bf16 1.645 (1.03) | flashinfer-bf16 1.566 (1.08) |  | liger-bf16 1.948 (0.87) | **max-cg-bf16 1.379 (1.23)**<br>max-bf16 1.38 (1.23) |
| llm_dec_b8_l2048_bf16kv | rtx-5080 | 0.2226 | torch-bf16 0.2786 (0.80) | torch-bf16-compile 0.2221 (1.00) | torch-bf16-compile-cg 0.2351 (0.95) | torch-bf16-compile-ro 1.942 (0.11) | torch-bf16-cudnn 0.3132 (0.71)<br>torch-bf16-efficient 1.241 (0.18) | fa2-bf16 0.2929 (0.76) | flashinfer-bf16 0.4202 (0.53) |  | liger-bf16 0.354 (0.63) | **max-bf16 0.2156 (1.03)**<br>max-cg-bf16 0.2207 (1.01) |
| llm_dec_b8_l8192_bf16kv | rtx-5080 | 0.5305 | torch-bf16 0.5107 (1.04) | torch-bf16-compile 0.4916 (1.08) | torch-bf16-compile-cg 0.5063 (1.05) | torch-bf16-compile-ro 7.707 (0.07) | torch-bf16-cudnn 0.5548 (0.96)<br>torch-bf16-efficient 4.172 (0.13) | fa2-bf16 0.5381 (0.99) | flashinfer-bf16 0.6406 (0.83) |  | liger-bf16 0.6083 (0.87) | **max-bf16 0.45 (1.18)**<br>max-cg-bf16 0.4518 (1.17) |
| llm_blkdec_b1_l4096_bf16 | rtx-5080 | 0.5618 | torch-bf16 0.6459 (0.87) | **torch-bf16-compile 0.5633 (1.00)** | torch-bf16-compile-cg 0.5673 (0.99) | torch-bf16-compile-ro 0.9866 (0.57) | torch-bf16-cudnn 0.6975 (0.81)<br>torch-bf16-efficient 1.023 (0.55) | fa2-bf16 0.6669 (0.84) | flashinfer-bf16 0.8256 (0.68) |  | liger-bf16 0.7142 (0.79) | max-bf16 0.5456 ✗gate<br>max-cg-bf16 0.56 ✗gate<br>max-bf16-np1 0.6101 (0.92)<br>max-cg-bf16-np1 0.6127 (0.92) |
| llm_blkpre_t2048_bf16 | rtx-5080 | 10 |  |  |  |  |  |  |  |  |  | **max-cg-bf16 8.933 (1.12)**<br>max-bf16 8.993 (1.11) |
| llm_dec_b1_l2048_bf16 | rtx-5080 | 0.1216 | torch-bf16 0.2047 (0.59) | torch-bf16-compile 0.1451 (0.84) | torch-bf16-compile-cg 0.1568 (0.78) | torch-bf16-compile-ro 0.2963 (0.41) | torch-bf16-cudnn 0.2511 (0.48)<br>torch-bf16-efficient 0.3915 (0.31) | fa2-bf16 0.2393 (0.51) | flashinfer-bf16 0.3656 (0.33) |  | liger-bf16 0.3043 (0.40) | **max-bf16 0.1232 (0.99)**<br>max-cg-bf16 0.126 (0.97)<br>max-bf16-np1 0.1545 (0.79)<br>max-cg-bf16-np1 0.1564 (0.78) |
| llm_dec_b1_l8192_bf16 | rtx-5080 | 0.157 | torch-bf16 0.2267 (0.69) | torch-bf16-compile 0.1847 (0.85) | torch-bf16-compile-cg 0.1949 (0.81) | torch-bf16-compile-ro 1.022 (0.15) | torch-bf16-cudnn 0.2519 (0.62)<br>torch-bf16-efficient 0.9598 (0.16) | fa2-bf16 0.2291 (0.69) | flashinfer-bf16 0.4078 (0.39) |  | liger-bf16 0.2817 (0.56) | **max-cg-bf16 0.1577 (1.00)**<br>max-bf16 0.1683 (0.93)<br>max-bf16-np1 0.2775 (0.57)<br>max-cg-bf16-np1 0.2826 (0.56) |
| llm_dec_b32_l2048_bf16 | rtx-5080 | 0.5128 | torch-bf16 0.6123 (0.84) | torch-bf16-compile 0.4634 (1.11) | torch-bf16-compile-cg 0.4747 (1.08) | torch-bf16-compile-ro 7.659 (0.07) | torch-bf16-cudnn 0.5512 (0.93)<br>torch-bf16-efficient 3.819 (0.13) | fa2-bf16 0.5777 (0.89) | flashinfer-bf16 0.648 (0.79) |  | liger-bf16 0.6959 (0.74) | **max-bf16 0.4509 (1.14)**<br>max-cg-bf16 0.4597 (1.12) |
| llm_dec_b32_l8192_bf16 | rtx-5080 | 1.708 | torch-bf16 1.852 (0.92) | torch-bf16-compile 1.491 (1.15) | torch-bf16-compile-cg 1.525 (1.12) | torch-bf16-compile-ro 29.9 (0.06) | torch-bf16-cudnn 1.497 (1.14)<br>torch-bf16-efficient 14.48 (0.12) | fa2-bf16 1.645 (1.04) | flashinfer-bf16 1.566 (1.09) |  | liger-bf16 1.948 (0.88) | **max-cg-bf16 1.378 (1.24)**<br>max-bf16 1.379 (1.24) |
| llm_dec_b8_l2048_bf16 | rtx-5080 | 0.2148 | torch-bf16 0.2786 (0.77) | torch-bf16-compile 0.2221 (0.97) | torch-bf16-compile-cg 0.2351 (0.91) | torch-bf16-compile-ro 1.942 (0.11) | torch-bf16-cudnn 0.3132 (0.69)<br>torch-bf16-efficient 1.241 (0.17) | fa2-bf16 0.2929 (0.73) | flashinfer-bf16 0.4202 (0.51) |  | liger-bf16 0.354 (0.61) | **max-bf16 0.2149 (1.00)**<br>max-cg-bf16 0.2193 (0.98) |
| llm_dec_b8_l8192_bf16 | rtx-5080 | 0.5178 | torch-bf16 0.5107 (1.01) | torch-bf16-compile 0.4916 (1.05) | torch-bf16-compile-cg 0.5063 (1.02) | torch-bf16-compile-ro 7.707 (0.07) | torch-bf16-cudnn 0.5548 (0.93)<br>torch-bf16-efficient 4.172 (0.12) | fa2-bf16 0.5381 (0.96) | flashinfer-bf16 0.6406 (0.81) |  | liger-bf16 0.6083 (0.85) | **max-cg-bf16 0.4517 (1.15)**<br>max-bf16 0.4519 (1.15) |
| llm_pre_t2048_bf16 | rtx-5080 | 2.811 |  |  |  |  |  |  |  |  |  | **max-cg-bf16 2.094 (1.34)**<br>max-bf16 2.095 (1.34) |
| llm_blkdec_b1_l4096_f8w | rtx-5080 | 0.3409 |  |  |  |  |  |  |  |  |  |  |
| llm_dec_b1_l2048_f8w | rtx-5080 | 0.04332 |  |  |  |  |  |  |  |  |  |  |
| llm_dec_b1_l8192_f8w | rtx-5080 | 0.1495 |  |  |  |  |  |  |  |  |  |  |
| llm_dec_b32_l2048_f8w | rtx-5080 | 0.7502 |  |  |  |  |  |  |  |  |  |  |
| llm_dec_b32_l8192_f8w | rtx-5080 | 2.663 |  |  |  |  |  |  |  |  |  |  |
| llm_dec_b8_l2048_f8w | rtx-5080 | 0.2341 |  |  |  |  |  |  |  |  |  |  |
| llm_dec_b8_l8192_f8w | rtx-5080 | 0.7641 |  |  |  |  |  |  |  |  |  |  |

### Conv / FIR / elementwise

| workload | part | Mapal ms | vendor libs | torch eager | torch.compile | compile + CUDA graphs | reduce-overhead | hand CUDA | MAX graph (Mojo kernels) | hand Mojo |
|---|---|---:|---|---|---|---|---|---|---|---|
| conv_2048_5 | rtx-5080 | 0.06763 |  | torch-eager 0.1583 (0.43) | torch-compile 0.1699 (0.40) | torch-compile-cg 0.1749 (0.39) | torch-compile-ro 0.1754 (0.39) |  | max-cg 0.0588 (1.15)<br>max 0.0659 (1.03) | **mojo 0.0456 (1.48)** |
| convmc_8_64_56_3 | rtx-5080 | 0.0822 |  | **torch-eager 0.1154 (0.71)** | torch-compile 0.181 (0.45) | torch-compile-cg 0.18 (0.46) | torch-compile-ro 0.1837 (0.45) |  | max-x3-cg 0.3125 (0.26)<br>max-x3 0.3279 (0.25) |  |
| ew_4096 | rtx-5080 | 0.08156 | chain-eager 0.5717 (0.14) | torch-eager 0.5772 (0.14) | torch-compile 0.2594 (0.31) | torch-compile-cg 0.2674 (0.30) | torch-compile-ro 0.2672 (0.31) | chain-fused 0.2471 (0.33) | max-cg 0.2495 (0.33)<br>max 0.2578 (0.32) | **mojo 0.2455 (0.33)** |
| ewconvew_2048_5 | rtx-5080 | 0.07822 |  | torch-eager 0.2103 (0.37) | torch-compile 0.2055 (0.38) | torch-compile-cg 0.2148 (0.36) | torch-compile-ro 0.2119 (0.37) |  | max-cg 0.0589 (1.33)<br>max 0.067 (1.17) | **mojo 0.0451 (1.73)** |
| fir_4194304_16 | rtx-5080 | 0.046 |  | torch-eager 0.1105 (0.42) | torch-compile 0.1206 (0.38) | torch-compile-cg 0.1302 (0.35) | torch-compile-ro 0.1253 (0.37) |  | max-cg 0.0477 (0.96)<br>max 0.0546 (0.84) | **mojo 0.0432 (1.06)** |
| firew_rowsum_2048x2048_16 | rtx-5080 | 0.05229 |  | torch-eager 0.1348 (0.39) | torch-compile 0.1281 (0.41) | torch-compile-cg 0.1346 (0.39) | torch-compile-ro 0.1339 (0.39) |  | max-cg 0.0535 (0.98)<br>max 0.0617 (0.85) | **mojo 0.0296 (1.77)** |
| convmc_8_64_56_3_tf32 | rtx-5080 | 0.08036 |  | **torch-eager-tf32 0.076 (1.06)** | torch-compile-tf32 0.1103 (0.73) | torch-compile-cg-tf32 0.1153 (0.70) | torch-compile-ro-tf32 0.116 (0.69) |  | max-cg-tf32 0.1102 (0.73)<br>max-tf32 0.1367 (0.59) |  |

### Fan-in/out, loops, CPU+GPU

| workload | part | Mapal ms | vendor libs | torch eager | torch.compile | compile + CUDA graphs | reduce-overhead | MAX graph (Mojo kernels) |
|---|---|---:|---|---|---|---|---|---|
| diamond_2048 | rtx-5080 | 1.378 | **chain-lt 1.388 (0.99)**<br>chain-streams 1.408 (0.98)<br>chain-eager 1.413 (0.98)<br>chain-cutlass 1.657 (0.83) | torch-eager 1.405 (0.98) | torch-compile 1.408 (0.98) | torch-compile-cg 1.41 (0.98) | torch-compile-ro 1.427 (0.97) | max-x3-cg 3.529 (0.39)<br>max-x3 3.55 (0.39) |
| fanout_2048 | rtx-5080 | 0.9159 | **chain-streams 0.9247 (0.99)**<br>chain-eager 0.9324 (0.98) | torch-eager 0.9468 (0.97) | torch-compile 0.9529 (0.96) | torch-compile-cg 0.9558 (0.96) | torch-compile-ro 0.9631 (0.95) | max-x3-cg 2.43 (0.38)<br>max-x3 2.467 (0.37) |
| indep_2048 | rtx-5080 | 0.9486 | **chain-lt 0.9298 (1.02)**<br>chain-streams 0.9492 (1.00)<br>chain-eager 0.9539 (0.99)<br>chain-cutlass 1.107 (0.86) | torch-eager 0.9341 (1.02) | torch-compile 0.9509 (1.00) | torch-compile-cg 0.9628 (0.99) | torch-compile-ro 0.9632 (0.98) | max-x3-cg 2.427 (0.39)<br>max-x3 2.467 (0.38) |
| indep_512 | rtx-5080 | 0.03938 | **chain-streams 0.0417 (0.94)**<br>chain-lt 0.0464 (0.85)<br>chain-eager 0.0486 (0.81)<br>chain-cutlass 0.1081 (0.36) | torch-eager 0.0505 (0.78) | torch-compile 0.0539 (0.73) | torch-compile-cg 0.0616 (0.64) | torch-compile-ro 0.0675 (0.58) | max-x3-cg 0.1841 (0.21)<br>max-x3 0.1977 (0.20) |
| loop_4096 | rtx-5080 | 28.29 | chain-lt 29.35 (0.96)<br>chain-eager 30.58 (0.93)<br>chain-cutlass 31.28 (0.90) | torch-eager 29.39 (0.96) | torch-compile 29.4 (0.96) | **torch-compile-cg 29.33 (0.96)** | torch-compile-ro 29.37 (0.96) | max-x3-cg 61.15 (0.46)<br>max-x3 61.22 (0.46) |
| loopmm_1024_8 | rtx-5080 | 0.6105 |  | torch-eager 0.6436 (0.95) | **torch-compile 0.6123 (1.00)** | torch-compile-cg 0.6123 (1.00) | torch-compile-ro 0.6541 (0.93) | max-x3-cg 1.277 (0.48)<br>max-x3 1.294 (0.47) |
| rt_mlp2_1024 | rtx-5080 | 2.591 |  | torch-eager 3.389 (0.76) | torch-compile 2.591 (1.00) | **torch-compile-cg 2.564 (1.01)** | torch-compile-ro 2.666 (0.97) | max-x3-cg 5.457 (0.47)<br>max-x3 5.547 (0.47) |
| rt_mlp2_2048 | rtx-5080 | 15.48 |  | torch-eager 19.56 (0.79) | torch-compile 15.76 (0.98) | **torch-compile-cg 15.75 (0.98)** | torch-compile-ro 15.84 (0.98) | max-x3-cg 36.98 (0.42)<br>max-x3 37.17 (0.42) |
| twin_2048 | rtx-5080 | 0.9307 |  | torch-eager 0.9557 (0.97) | torch-compile 0.9521 (0.98) | **torch-compile-cg 0.9509 (0.98)** | torch-compile-ro 0.9518 (0.98) | max-x3-cg 2.421 (0.38)<br>max-x3 2.442 (0.38) |

## Command

```
python3 benches/local/matrix.py --skip 'llm_kv[xn]_' \
  rtx-5080=.claude/raw-evidence/local-rtx-5080/mojo-competitor-legs/resS/results-rtx-5080.txt@d671a479,.claude/raw-evidence/local-rtx-5080/mojo-competitor-legs/resM/results-rtx-5080.txt@d671a479,.claude/raw-evidence/local-rtx-5080/mojo-competitor-legs/maxS.txt@d671a479,.claude/raw-evidence/local-rtx-5080/mojo-competitor-legs/maxM.txt@d671a479,.claude/raw-evidence/local-rtx-5080/mojo-competitor-legs/maxM-np1.txt@d671a479,.claude/raw-evidence/local-rtx-5080/mojo-competitor-legs/mojoS.txt@d671a479,.claude/raw-evidence/local-rtx-5080/mojo-competitor-legs/mojoM.txt@d671a479
```

Raw results files are local (`.claude/raw-evidence/`, not in git); `matrix.json` holds every row (all fair legs, sources, the bf16 reference, the old rule's best).
