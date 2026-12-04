# Mapal vs the fastest competitor at the same precision

Built 2026-11-30 by `benches/local/matrix.py` from existing results files (command at the end). Cell: ratio Mapal ms / best ms (best leg); **ratio < 1 = Mapal faster**. Bold = win, `≈` = even (|ratio − 1| ≤ max(null, 5 %)), plain = loss; `±n%` = a null above 5 %; `-` = not timed on that part. Decode rows of the LLM family are ms per step (16 steps / 16), every other row ms per program run.

**Fairness:** f32 rows vs f32 legs, `_tf32` rows vs TF32 legs, `_bf16w` rows (bf16 weights, f32 activations), `_bf16kv` rows (weights and KV cache bf16, f32 compute) and `_bf16` rows (bf16 storage, `: bf16 | f32` products) vs the bf16 legs (bf16 throughout); a bf16-storage row without bf16 legs of its own takes its twin's (`_bf16w`, else the f32 program: the same bf16 computation); `_f8w` rows (fp8 weights, f32 compute) vs fp8 legs, of which none is installed: `(no leg)`, their `_bf16w` twin's bf16 leg is a reference only. The torch bf16 reference of an f32 / tf32 row is never its best; it is listed apart ([bf16 reference](#bf16-real-world-reference)). Torch / gemm_lib legs count only with `within=yes`.

**Competitors:** cuBLAS, cuBLASLt (gemm_lib, flushed and `-fresh`; chain_bench), CUTLASS `b2f249a` (stock SIMT + tuned; chain_bench epilogues), hand CUDA (chain_bench `fused` / `streams` / `cache` / `gemv`), PyTorch 2.11 (cu130) eager, `torch.compile` mode max-autotune-no-cudagraphs (Inductor / Triton kernels), with CUDA graphs (`-cg`: mode max-autotune; `-ro`: mode reduce-overhead), SDPA (torch's pick, `-efficient`, `-cudnn`: cuDNN attention; eager and compiled), TF32 twins of each, torch bf16 / bf16-compile (SDPA flash); comp_bench.py: hand-written Triton (the v3.6.0 tutorials' matmul / softmax / fused attention, autotuned), Liger 0.8.5 (RMSNorm, RoPE, SwiGLU), FlashAttention-2 2.8.3.post2 (flash-attn; built from source), FlashAttention-3 (its hopper/ build: sm_90a boxes), FlashInfer 0.7.5.post1. **Not included:** TensorRT-LLM (1.3.0 pins torch 2.14; see local-rtx-5080/competitors.md), vLLM / SGLang as servers. Every part ran the competitor legs (FlashAttention-3 on sm_90a only; `unavailable` = the part's run reported the package missing or its build capped).

**Legs:** `torch-*` the PyTorch modes; `cublas` / `lt` (+ `-tf32`, `-fresh`: operands regenerated each repetition) gemm_lib cuBLAS / cuBLASLt; `chain-eager` cuBLAS sgemm + one CUDA kernel per step, `chain-streams` the same with independent parts on two streams, `chain-lt` / `chain-lt2` cuBLASLt with the fused epilogue (lt2: two streams), `chain-cutlass` CUTLASS SIMT with a fused epilogue, `chain-fused` a hand-fused CUDA kernel, `chain-cache` the hand-written KV-cache decode, `chain-gemv` sgemm + cublasSgemv; `cutlass` / `cutlass-tuned` the cells' CUTLASS stock / tuned.

| part | commit(s) | Mapal rows from (step@commit: rows) |
|---|---|---|
| rtx-5080 | d671a479 | mojo-gap-fixes-endcheck/resM@d671a479: 84; mojo-gap-fixes-endcheck/resS@d671a479: 43 |

## Overall

| faster / level / slower | rtx-5080 |
|---|---:|
| GEMM cells & projections | 14 / 17 / 16 of 47 |
| MLP chains | 1 / 3 / 2 of 6 |
| Attention / softmax / long rows | 1 / 6 / 7 of 14 |
| LLM decode / prefill / block (f32, tf32, bf16 storage) | 10 / 8 / 19 of 37 |
| Conv / FIR / elementwise | 5 / 1 / 1 of 7 |
| Fan-in/out, loops, CPU+GPU | 1 / 8 / 0 of 9 |
| all f32 rows | 24 / 28 / 14 of 66 |
| all tf32 rows | 0 / 1 / 12 of 13 |
| all bf16w rows | 0 / 2 / 7 of 9 |
| all bf16kv rows | 0 / 3 / 4 of 7 |
| all bf16 rows | 8 / 9 / 8 of 25 |
| all f8w rows | - |
| **all rows** | 32 / 43 / 45 of 120 |
| rows timed on every part (120) | 32 / 43 / 45 of 120 |

Cells: programs faster / level / slower than the best, of the rows timed. Parts time different row sets; compare columns on the "every part" row.

## GEMM cells & projections

| workload | prec | rtx-5080 |
|---|---|---|
| epi_4096 | f32 | 0.98≈ 3.528/3.585 (chain-lt) |
| mm_16x2048x7168 | f32 | 0.97≈ 0.08075/0.0833 (cublas) |
| mm_4096x4096x4096 | f32 | 1.11 3.839/3.473 (mojo) |
| pj_m128_n28672_k4096 | f32 | 1.06 0.7998/0.7547 (lt) |
| pj_m128_n4096_k14336 | f32 | 1.10 0.4444/0.4044 (lt-fresh) |
| pj_m128_n4096_k4096 | f32 | 1.00≈ 0.139/0.1385 (lt-fresh) |
| pj_m128_n6144_k4096 | f32 | 1.06 0.1947/0.183 (lt-fresh) |
| pj_m16_n18432_k7168 | f32 | 1.01≈ 0.5973/0.5913 (lt-fresh) |
| pj_m16_n2048_k7168 | f32 | **0.66** 0.03449/0.0521 (lt-fresh) |
| pj_m16_n28672_k4096 | f32 | 1.01≈ 0.5371/0.5295 (lt-fresh) |
| pj_m16_n4096_k14336 | f32 | **0.81** 0.2352/0.2915 (torch-compile) |
| pj_m16_n4096_k4096 | f32 | **0.69** 0.04085/0.0594 (lt-fresh) |
| pj_m16_n6144_k4096 | f32 | **0.94** 0.08619/0.0916 (lt-fresh) |
| pj_m1_n18432_k7168 | f32 | **0.95** 0.5834/0.6152 (lt-fresh) |
| pj_m1_n2048_k7168 | f32 | **0.80** 0.02418/0.0302 (lt-fresh) |
| pj_m1_n28672_k4096 | f32 | 1.02≈ 0.5194/0.507 (lt-fresh) |
| pj_m1_n4096_k14336 | f32 | 0.96≈ 0.2261/0.2344 (lt-fresh) |
| pj_m1_n4096_k4096 | f32 | 1.16 0.02811/0.0242 (lt-fresh) |
| pj_m1_n6144_k4096 | f32 | 1.25 0.06745/0.0538 (lt-fresh) |
| pj_m2048_n28672_k4096 | f32 | 0.96≈ 11.81/12.29 (lt-fresh) |
| pj_m2048_n4096_k14336 | f32 | 1.00≈ 6.413/6.428 (lt-fresh) |
| pj_m2048_n4096_k4096 | f32 | 1.02≈ 1.825/1.793 (lt-fresh) |
| pj_m2048_n6144_k4096 | f32 | 1.00≈ 2.643/2.646 (lt-fresh) |
| pj_m128_n28672_k4096_tf32 | tf32 | 1.17 0.6969/0.5938 (lt-tf32-fresh) |
| pj_m128_n4096_k14336_tf32 | tf32 | 1.29 0.4054/0.3137 (lt-tf32-fresh) |
| pj_m128_n4096_k4096_tf32 | tf32 | 1.53 0.1359/0.089 (cublas-tf32-fresh) |
| pj_m128_n6144_k4096_tf32 | tf32 | 1.38 0.182/0.1315 (lt-tf32-fresh) |
| pj_m2048_n28672_k4096_tf32 | tf32 | 1.05 8.505/8.063 (lt-tf32-fresh) |
| pj_m2048_n4096_k14336_tf32 | tf32 | 1.07 4.357/4.088 (mojo-cublas) |
| pj_m2048_n4096_k4096_tf32 | tf32 | 1.14 1.329/1.164 (lt-tf32-fresh) |
| pj_m2048_n6144_k4096_tf32 | tf32 | 1.15 2.019/1.751 (mojo-cublas) |
| pj_m128_n28672_k4096_bf16 | bf16 | 1.02≈ 0.3423/0.3361 (torch-bf16) |
| pj_m128_n4096_k14336_bf16 | bf16 | 0.97≈ 0.171/0.1769 (lt-bf16) |
| pj_m128_n4096_k4096_bf16 | bf16 | 1.04≈ 0.06297/0.0607 (torch-bf16) |
| pj_m128_n6144_k4096_bf16 | bf16 | 0.99≈ 0.0741/0.0746 (lt-bf16) |
| pj_m16_n28672_k4096_bf16 | bf16 | **0.78** 0.2218/0.2832 (lt-bf16) |
| pj_m16_n4096_k14336_bf16 | bf16 | **0.56** 0.08763/0.1559 (torch-bf16-compile) |
| pj_m16_n4096_k4096_bf16 | bf16 | **0.73** 0.03658/0.0503 (mojo) |
| pj_m16_n6144_k4096_bf16 | bf16 | **0.80** 0.05423/0.0678 (lt-bf16) |
| pj_m1_n28672_k4096_bf16 | bf16 | **0.74** 0.2101/0.282 (lt-bf16) |
| pj_m1_n4096_k14336_bf16 | bf16 | **0.53** 0.07695/0.1441 (lt-bf16) |
| pj_m1_n4096_k4096_bf16 | bf16 | **0.47** 0.02334/0.0493 (mojo) |
| pj_m1_n6144_k4096_bf16 | bf16 | **0.36** 0.02429/0.0683 (lt-bf16) |
| pj_m2048_n28672_k4096_bf16 | bf16 | 1.00≈ 3.986/3.992 (max-cg-bf16) |
| pj_m2048_n4096_k14336_bf16 | bf16 | 1.04≈ 2.104/2.027 (lt-bf16) |
| pj_m2048_n4096_k4096_bf16 | bf16 | 1.08 0.6457/0.6 (lt-bf16) |
| pj_m2048_n6144_k4096_bf16 | bf16 | 1.06 0.9381/0.8845 (lt-bf16) |
| f32 | | 6 / 11 / 6 of 23 |
| tf32 | | 0 / 0 / 8 of 8 |
| bf16 | | 8 / 6 / 2 of 16 |
| **all** | | 14 / 17 / 16 of 47 |

## MLP chains

| workload | prec | rtx-5080 |
|---|---|---|
| mlp2_2048 | f32 | 1.02≈ 1.817/1.778 (chain-lt2) |
| mlp_2048 | f32 | 0.95≈ 0.8779/0.922 (chain-lt) |
| mlp_512 | f32 | **0.85** 0.03843/0.0453 (chain-lt) |
| smlp_4096_256_1024 | f32 | 1.00≈ 0.1584/0.1577 (chain-lt) |
| mlp2_2048_tf32 | tf32 | 1.15 1.569/1.369 (mojo-cublas) |
| mlp_2048_tf32 | tf32 | 1.15 0.7848/0.6838 (mojo-cublas) |
| f32 | | 1 / 3 / 0 of 4 |
| tf32 | | 0 / 0 / 2 of 2 |
| **all** | | 1 / 3 / 2 of 6 |

## Attention / softmax / long rows

| workload | prec | rtx-5080 |
|---|---|---|
| attn_1024_64 | f32 | 1.04≈ 0.03388/0.0325 (mojo) |
| attn_2048_128 | f32 | 1.11 0.115/0.1036 (mojo) |
| attn_2048_64 | f32 | 0.99≈ 0.0727/0.0735 (mojo) |
| causal_1024_256 | f32 | 1.05 8.506/8.079 (mojo) |
| decode_1024_256 | f32 | 1.12 6.882/6.157 (mojo) |
| gen_1024_512_256 | f32 | 1.01≈ 4.358/4.303 (mojo) |
| lsm_1_131072 | f32 | **0.87** 0.01671/0.0191 (mojo) |
| lsm_32_8192 | f32 | 1.26 0.01625/0.0129 (mojo) |
| lsm_4_32768 | f32 | 1.17 0.01465/0.0125 (mojo) |
| prefill_1024_512_256 | f32 | 1.02≈ 4.374/4.304 (mojo) |
| rowsum_2048 | f32 | 0.97≈ 0.4523/0.4661 (mojo) |
| rowsum_4096 | f32 | 1.07 3.722/3.49 (mojo) |
| softmax_rows_2048 | f32 | 0.98≈ 0.4642/0.4715 (mojo) |
| softmax_rows_4096 | f32 | 1.06 3.782/3.569 (mojo) |
| **all** | | 1 / 6 / 7 of 14 |

## LLM decode / prefill / block (f32, tf32, bf16 storage)

| workload | prec | rtx-5080 |
|---|---|---|
| llm_blkdec_b1_l4096 | f32 | **0.93** 1.015/1.092 (torch-compile) |
| llm_blkpre_t2048 | f32 | **0.94** 25.14/26.82 (liger) |
| llm_dec_b1_l2048 | f32 | **0.82** 0.2121/0.2582 (torch-compile-ro) |
| llm_dec_b1_l8192 | f32 | **0.78** 0.2702/0.3486 (torch-compile-ro) |
| llm_dec_b32_l2048 | f32 | **0.37** 0.8385/2.283 (torch-compile) |
| llm_dec_b32_l8192 | f32 | **0.27** 2.652/9.768 (torch-compile) |
| llm_dec_b8_l2048 | f32 | **0.53** 0.3589/0.6726 (torch-compile) |
| llm_dec_b8_l8192 | f32 | **0.32** 0.8061/2.488 (torch-compile-cg) |
| llm_pre_t2048 | f32 | **0.89** 6.446/7.269 (liger) |
| llm_pre_t8192 | f32 | **0.84** 44.26/52.94 (liger) |
| llm_blkpre_t2048_tf32 | tf32 | 1.09 19.68/18.12 (triton-tf32) |
| llm_pre_t2048_tf32 | tf32 | 1.18 5.315/4.501 (max-cg-tf32) |
| llm_blkdec_b1_l4096_bf16w | bf16w | 1.05≈ 0.584/0.5566 (torch-bf16-compile) |
| llm_blkpre_t2048_bf16w | bf16w | 2.30 18.86/8.192 (torch-bf16-compile-cg) |
| llm_dec_b1_l2048_bf16w | bf16w | 1.03≈ 0.1255/0.1221 (max-bf16) |
| llm_dec_b1_l8192_bf16w | bf16w | 1.26 0.1825/0.1444 (max-bf16) |
| llm_dec_b32_l2048_bf16w | bf16w | 1.81 0.7807/0.4321 (max-bf16) |
| llm_dec_b32_l8192_bf16w | bf16w | 1.98 2.602/1.313 (max-bf16) |
| llm_dec_b8_l2048_bf16w | bf16w | 1.29 0.2665/0.2063 (max-bf16) |
| llm_dec_b8_l8192_bf16w | bf16w | 1.66 0.7125/0.4286 (max-bf16) |
| llm_pre_t2048_bf16w | bf16w | 2.52 4.953/1.965 (torch-bf16-compile) |
| llm_blkdec_b1_l4096_bf16kv | bf16kv | 1.04≈ 0.5785/0.5566 (torch-bf16-compile) |
| llm_dec_b1_l2048_bf16kv | bf16kv | 1.00≈ 0.1222/0.122 (max-bf16) |
| llm_dec_b1_l8192_bf16kv | bf16kv | 1.13 0.1606/0.1427 (max-bf16) |
| llm_dec_b32_l2048_bf16kv | bf16kv | 1.15 0.4932/0.4305 (max-bf16) |
| llm_dec_b32_l8192_bf16kv | bf16kv | 1.27 1.67/1.312 (max-bf16) |
| llm_dec_b8_l2048_bf16kv | bf16kv | 0.98≈ 0.2038/0.2084 (max-bf16) |
| llm_dec_b8_l8192_bf16kv | bf16kv | 1.15 0.491/0.4287 (max-bf16) |
| llm_blkdec_b1_l4096_bf16 | bf16 | 0.96≈ 0.5356/0.5566 (torch-bf16-compile) |
| llm_blkpre_t2048_bf16 | bf16 | 1.12 9.575/8.553 (max-cg-bf16) |
| llm_dec_b1_l2048_bf16 | bf16 | 1.00≈ 0.1213/0.1209 (max-bf16) |
| llm_dec_b1_l8192_bf16 | bf16 | 1.11 0.16/0.1438 (max-bf16) |
| llm_dec_b32_l2048_bf16 | bf16 | 1.18 0.5116/0.432 (max-bf16) |
| llm_dec_b32_l8192_bf16 | bf16 | 1.27 1.668/1.313 (max-bf16) |
| llm_dec_b8_l2048_bf16 | bf16 | 0.99≈ 0.2027/0.2052 (max-bf16) |
| llm_dec_b8_l8192_bf16 | bf16 | 1.14 0.4903/0.4286 (max-bf16) |
| llm_pre_t2048_bf16 | bf16 | 1.26 2.603/2.07 (max-cg-bf16) |
| llm_blkdec_b1_l4096_f8w | f8w | 0.3188 (no leg) |
| llm_dec_b1_l2048_f8w | f8w | 0.04153 (no leg) |
| llm_dec_b1_l8192_f8w | f8w | 0.1384 (no leg) |
| llm_dec_b32_l2048_f8w | f8w | 0.7667 (no leg) |
| llm_dec_b32_l8192_f8w | f8w | 2.592 (no leg) |
| llm_dec_b8_l2048_f8w | f8w | 0.2247 (no leg) |
| llm_dec_b8_l8192_f8w | f8w | 0.6768 (no leg) |
| f32 | | 10 / 0 / 0 of 10 |
| tf32 | | 0 / 0 / 2 of 2 |
| bf16w | | 0 / 2 / 7 of 9 |
| bf16kv | | 0 / 3 / 4 of 7 |
| bf16 | | 0 / 3 / 6 of 9 |
| **all** | | 10 / 8 / 19 of 37 |

## Conv / FIR / elementwise

| workload | prec | rtx-5080 |
|---|---|---|
| conv_2048_5 | f32 | **0.40** 0.01845/0.0458 (mojo) |
| convmc_8_64_56_3 | f32 | **0.65** 0.08009/0.1238 (torch-eager) |
| ew_4096 | f32 | 1.69 0.4142/0.2456 (mojo) |
| ewconvew_2048_5 | f32 | **0.65** 0.03012/0.0465 (mojo) |
| fir_4194304_16 | f32 | **0.39** 0.01716/0.0442 (mojo) |
| firew_rowsum_2048x2048_16 | f32 | **0.83** 0.02378/0.0287 (mojo) |
| convmc_8_64_56_3_tf32 | tf32 | 0.98≈ 0.0806/0.0823 (torch-eager-tf32) |
| f32 | | 5 / 0 / 1 of 6 |
| tf32 | | 0 / 1 / 0 of 1 |
| **all** | | 5 / 1 / 1 of 7 |

## Fan-in/out, loops, CPU+GPU

| workload | prec | rtx-5080 |
|---|---|---|
| diamond_2048 | f32 | 0.99≈ 1.371/1.387 (chain-lt) |
| fanout_2048 | f32 | 0.99≈ 0.9152/0.9248 (chain-streams) |
| indep_2048 | f32 | 1.01≈ 0.9408/0.9293 (chain-lt) |
| indep_512 | f32 | 1.02≈ 0.04204/0.0411 (chain-streams) ±6% |
| loop_4096 | f32 | 0.95≈ 26.83/28.24 (chain-lt) |
| loopmm_1024_8 | f32 | 1.00≈ 0.6099/0.611 (torch-compile) |
| rt_mlp2_1024 | f32 | 0.99≈ 2.554/2.575 (torch-compile-cg) |
| rt_mlp2_2048 | f32 | **0.93** 14.66/15.74 (torch-compile-cg) |
| twin_2048 | f32 | 0.98≈ 0.9259/0.9475 (torch-compile-cg) |
| **all** | | 1 / 8 / 0 of 9 |

## bf16 real-world reference

The fastest bf16 leg (torch bf16 / bf16-compile(-cg / -ro) / bf16-cudnn / bf16-efficient, Liger, FlashAttention-2/3, FlashInfer, Triton — the layer in bfloat16; gated loosely against Mapal's f32 values) next to Mapal's own rows: cell = best bf16 leg ms (leg) · Mapal f32 / ref · Mapal `_bf16w` / ref (when the `_bf16w` twin exists). Not a like-for-like comparison: the reference rounds activations and the KV cache to bf16 too.

| workload | rtx-5080 |
|---|---|
| pj_m128_n28672_k4096 | 0.3361 (bf16) · f32 2.38 |
| pj_m128_n4096_k14336 | 0.1791 (bf16) · f32 2.48 |
| pj_m128_n4096_k4096 | 0.0607 (bf16) · f32 2.29 |
| pj_m128_n6144_k4096 | 0.093 (bf16) · f32 2.09 |
| pj_m16_n18432_k7168 | 0.3154 (bf16) · f32 1.89 |
| pj_m16_n2048_k7168 | 0.0497 (max-cg-bf16) · f32 0.69 |
| pj_m16_n28672_k4096 | 0.2855 (bf16) · f32 1.88 |
| pj_m16_n4096_k14336 | 0.1559 (bf16-compile) · f32 1.51 |
| pj_m16_n4096_k4096 | 0.0542 (max-cg-bf16) · f32 0.75 |
| pj_m16_n6144_k4096 | 0.0707 (bf16) · f32 1.22 |
| pj_m1_n18432_k7168 | 0.3221 (bf16) · f32 1.81 |
| pj_m1_n2048_k7168 | 0.0535 (bf16) · f32 0.45 |
| pj_m1_n28672_k4096 | 0.2893 (bf16) · f32 1.80 |
| pj_m1_n4096_k14336 | 0.1512 (bf16) · f32 1.50 |
| pj_m1_n4096_k4096 | 0.0696 (bf16-compile) · f32 0.40 |
| pj_m1_n6144_k4096 | 0.0792 (bf16-compile) · f32 0.85 |
| pj_m2048_n28672_k4096 | 4.036 (max-cg-bf16) · f32 2.93 |
| pj_m2048_n4096_k14336 | 2.126 (bf16) · f32 3.02 |
| pj_m2048_n4096_k4096 | 0.6168 (bf16) · f32 2.96 |
| pj_m2048_n6144_k4096 | 0.9073 (bf16-compile) · f32 2.91 |
| llm_blkdec_b1_l4096 | 0.5572 (bf16-compile) · f32 1.82 · bf16w 1.05 |
| llm_blkpre_t2048 | 8.192 (bf16-compile-cg) · f32 3.07 · bf16w 2.30 |
| llm_dec_b1_l2048 | 0.1209 (max-bf16) · f32 1.75 · bf16w 1.04 |
| llm_dec_b1_l8192 | 0.1429 (max-bf16) · f32 1.89 · bf16w 1.28 |
| llm_dec_b32_l2048 | 0.4308 (max-bf16) · f32 1.95 · bf16w 1.81 |
| llm_dec_b32_l8192 | 1.313 (max-bf16) · f32 2.02 · bf16w 1.98 |
| llm_dec_b8_l2048 | 0.2067 (max-bf16) · f32 1.74 · bf16w 1.29 |
| llm_dec_b8_l8192 | 0.4297 (max-bf16) · f32 1.88 · bf16w 1.66 |
| llm_pre_t2048 | 1.965 (bf16-compile) · f32 3.28 · bf16w 2.52 |
| llm_pre_t8192 | 11.52 (max-cg-bf16) · f32 3.84 |

## Verdict flips vs the mixed-precision gap tables

gap.py's rule on the same data (torch legs of any precision but TF32 on non-tf32 rows — so torch bf16 for f32 llm_ / pj_ rows —, chain legs, no gemm_lib legs) against the fair rule; it reproduces the gap tables (gap-<part>.md, gap.md) row for row. Rows a part's gap table did not cover (the RTX 5080's model-scale rows, reported in model-scale.md) are judged against that rule applied to the same data.

| part | workload | old: best (leg) ratio | fair: best (leg) ratio | cause |
|---|---|---|---|---|
| rtx-5080 | attn_1024_64 | 0.0368 (chain-fused) 0.92 win | 0.0325 (mojo) 1.04 even | best now a gemm_lib leg |
| rtx-5080 | attn_2048_128 | 0.1201 (torch-sdpa-compile) 0.96 even | 0.1036 (mojo) 1.11 loss | best now a gemm_lib leg |
| rtx-5080 | attn_2048_64 | 0.0953 (torch-sdpa-compile) 0.76 win | 0.0735 (mojo) 0.99 even | best now a gemm_lib leg |
| rtx-5080 | causal_1024_256 | 56.18 (torch-compile) 0.15 win | 8.079 (mojo) 1.05 loss | best now a gemm_lib leg |
| rtx-5080 | decode_1024_256 | 16.33 (chain-cache) 0.42 win | 6.157 (mojo) 1.12 loss | best now a gemm_lib leg |
| rtx-5080 | gen_1024_512_256 | 29.08 (torch-compile) 0.15 win | 4.303 (mojo) 1.01 even | best now a gemm_lib leg |
| rtx-5080 | llm_blkdec_b1_l4096 | 0.5572 (torch-bf16-compile) 1.82 loss | 1.092 (torch-compile) 0.93 win | old best a bf16 leg |
| rtx-5080 | llm_blkpre_t2048 | 8.202 (torch-bf16-compile) 3.07 loss | 26.82 (liger) 0.94 win | old best a bf16 leg + best now a gemm_lib leg |
| rtx-5080 | llm_dec_b1_l2048 | 0.1462 (torch-bf16-compile) 1.45 loss | 0.2582 (torch-compile-ro) 0.82 win | old best a bf16 leg |
| rtx-5080 | llm_dec_b1_l2048_bf16w | 0.1459 (torch-bf16-compile) 0.86 win | 0.1221 (max-bf16) 1.03 even | best now a gemm_lib leg |
| rtx-5080 | llm_dec_b1_l8192 | 0.1863 (torch-bf16-compile) 1.45 loss | 0.3486 (torch-compile-ro) 0.78 win | old best a bf16 leg |
| rtx-5080 | llm_dec_b1_l8192_bf16w | 0.1866 (torch-bf16-compile) 0.98 even | 0.1444 (max-bf16) 1.26 loss | best now a gemm_lib leg |
| rtx-5080 | llm_dec_b32_l2048 | 0.4658 (torch-bf16-compile) 1.80 loss | 2.283 (torch-compile) 0.37 win | old best a bf16 leg |
| rtx-5080 | llm_dec_b32_l8192 | 1.52 (torch-bf16-compile) 1.75 loss | 9.768 (torch-compile) 0.27 win | old best a bf16 leg |
| rtx-5080 | llm_dec_b8_l2048 | 0.2219 (torch-bf16-compile) 1.62 loss | 0.6726 (torch-compile) 0.53 win | old best a bf16 leg |
| rtx-5080 | llm_dec_b8_l8192 | 0.4911 (torch-bf16-compile) 1.64 loss | 2.488 (torch-compile-cg) 0.32 win | old best a bf16 leg |
| rtx-5080 | llm_pre_t2048 | 1.965 (torch-bf16-compile) 3.28 loss | 7.269 (liger) 0.89 win | old best a bf16 leg + best now a gemm_lib leg |
| rtx-5080 | llm_pre_t2048_tf32 | 6.158 (torch-compile-tf32) 0.86 win | 4.501 (max-cg-tf32) 1.18 loss | best now a gemm_lib leg |
| rtx-5080 | llm_pre_t8192 | 11.55 (torch-bf16-compile) 3.83 loss | 52.94 (liger) 0.84 win | old best a bf16 leg + best now a gemm_lib leg |
| rtx-5080 | lsm_32_8192 | 0.0197 (torch-sdpa) 0.82 win | 0.0129 (mojo) 1.26 loss | best now a gemm_lib leg |
| rtx-5080 | lsm_4_32768 | 0.0246 (torch-sdpa) 0.60 win | 0.0125 (mojo) 1.17 loss | best now a gemm_lib leg |
| rtx-5080 | mlp2_2048_tf32 | 1.555 (torch-eager-tf32) 1.01 even | 1.369 (mojo-cublas) 1.15 loss | best now a gemm_lib leg |
| rtx-5080 | mlp_2048_tf32 | 0.7729 (torch-eager-tf32) 1.02 even | 0.6838 (mojo-cublas) 1.15 loss | best now a gemm_lib leg |
| rtx-5080 | pj_m128_n4096_k4096 | 0.0607 (torch-bf16) 2.29 loss | 0.1385 (lt-fresh) 1.00 even | old best a bf16 leg + best now a gemm_lib leg |
| rtx-5080 | pj_m128_n6144_k4096_tf32 | 0.1888 (torch-compile-tf32) 0.96 even | 0.1315 (lt-tf32-fresh) 1.38 loss | best now a gemm_lib leg |
| rtx-5080 | pj_m16_n18432_k7168 | 0.3154 (torch-bf16) 1.89 loss | 0.5913 (lt-fresh) 1.01 even | old best a bf16 leg + best now a gemm_lib leg |
| rtx-5080 | pj_m16_n28672_k4096 | 0.2855 (torch-bf16) 1.88 loss | 0.5295 (lt-fresh) 1.01 even | old best a bf16 leg + best now a gemm_lib leg |
| rtx-5080 | pj_m16_n4096_k14336 | 0.1559 (torch-bf16-compile) 1.51 loss | 0.2915 (torch-compile) 0.81 win | old best a bf16 leg |
| rtx-5080 | pj_m16_n6144_k4096 | 0.0707 (torch-bf16) 1.22 loss | 0.0916 (lt-fresh) 0.94 win | old best a bf16 leg + best now a gemm_lib leg |
| rtx-5080 | pj_m1_n18432_k7168 | 0.3221 (torch-bf16) 1.81 loss | 0.6152 (lt-fresh) 0.95 win | old best a bf16 leg + best now a gemm_lib leg |
| rtx-5080 | pj_m1_n28672_k4096 | 0.2893 (torch-bf16) 1.80 loss | 0.507 (lt-fresh) 1.02 even | old best a bf16 leg + best now a gemm_lib leg |
| rtx-5080 | pj_m1_n4096_k14336 | 0.1512 (torch-bf16) 1.50 loss | 0.2344 (lt-fresh) 0.96 even | old best a bf16 leg + best now a gemm_lib leg |
| rtx-5080 | pj_m1_n4096_k4096 | 0.0696 (torch-bf16-compile) 0.40 win | 0.0242 (lt-fresh) 1.16 loss | old best a bf16 leg + best now a gemm_lib leg |
| rtx-5080 | pj_m1_n6144_k4096 | 0.0792 (torch-bf16-compile) 0.85 win | 0.0538 (lt-fresh) 1.25 loss | old best a bf16 leg + best now a gemm_lib leg |
| rtx-5080 | pj_m2048_n28672_k4096 | 4.042 (torch-bf16-compile) 2.92 loss | 12.29 (lt-fresh) 0.96 even | old best a bf16 leg + best now a gemm_lib leg |
| rtx-5080 | pj_m2048_n28672_k4096_tf32 | 8.239 (torch-eager-tf32) 1.03 even | 8.063 (lt-tf32-fresh) 1.05 loss | best now a gemm_lib leg |
| rtx-5080 | pj_m2048_n4096_k14336 | 2.126 (torch-bf16) 3.02 loss | 6.428 (lt-fresh) 1.00 even | old best a bf16 leg + best now a gemm_lib leg |
| rtx-5080 | pj_m2048_n4096_k14336_tf32 | 4.345 (torch-compile-tf32) 1.00 even | 4.088 (mojo-cublas) 1.07 loss | best now a gemm_lib leg |
| rtx-5080 | pj_m2048_n4096_k4096 | 0.6168 (torch-bf16) 2.96 loss | 1.793 (lt-fresh) 1.02 even | old best a bf16 leg + best now a gemm_lib leg |
| rtx-5080 | pj_m2048_n6144_k4096 | 0.9073 (torch-bf16-compile) 2.91 loss | 2.646 (lt-fresh) 1.00 even | old best a bf16 leg + best now a gemm_lib leg |
| rtx-5080 | prefill_1024_512_256 | 28.66 (torch-compile) 0.15 win | 4.304 (mojo) 1.02 even | best now a gemm_lib leg |
| rtx-5080 | rowsum_4096 | 3.623 (chain-gemv) 1.03 even | 3.49 (mojo) 1.07 loss | best now a gemm_lib leg |
| rtx-5080 | softmax_rows_2048 | 0.4939 (chain-fused) 0.94 win | 0.4715 (mojo) 0.98 even | best now a gemm_lib leg |
| rtx-5080 | softmax_rows_4096 | 3.706 (torch-compile) 1.02 even | 3.569 (mojo) 1.06 loss | best now a gemm_lib leg |

## What the new legs change

Rows whose best leg is one the competitors step added (CUDA-graph torch.compile, SDPA backends, hand Triton, Liger, FlashAttention-2/3, FlashInfer), against the best over the legs before it (`base`).

| part | workload | prec | base: best (leg) ratio | now: best (leg) ratio | verdict |
|---|---|---|---|---|---|
| rtx-5080 | mm_4096x4096x4096 | f32 | 3.701 (cublas) 1.04 | 3.473 (mojo) 1.11 | even → loss |
| rtx-5080 | pj_m16_n4096_k4096_bf16 | bf16 | 0.0582 (lt-bf16) 0.63 | 0.0503 (mojo) 0.73 | win → win |
| rtx-5080 | pj_m1_n4096_k4096_bf16 | bf16 | 0.0507 (lt-bf16) 0.46 | 0.0493 (mojo) 0.47 | win → win |
| rtx-5080 | pj_m2048_n28672_k4096_bf16 | bf16 | 4.042 (torch-bf16-compile) 0.99 | 3.992 (max-cg-bf16) 1.00 | even → even |
| rtx-5080 | pj_m2048_n4096_k14336_tf32 | tf32 | 4.26 (lt-tf32-fresh) 1.02 | 4.088 (mojo-cublas) 1.07 | even → loss |
| rtx-5080 | pj_m2048_n6144_k4096_tf32 | tf32 | 1.764 (lt-tf32-fresh) 1.14 | 1.751 (mojo-cublas) 1.15 | loss → loss |
| rtx-5080 | mlp2_2048_tf32 | tf32 | 1.555 (torch-eager-tf32) 1.01 | 1.369 (mojo-cublas) 1.15 | even → loss |
| rtx-5080 | mlp_2048_tf32 | tf32 | 0.7729 (torch-eager-tf32) 1.02 | 0.6838 (mojo-cublas) 1.15 | even → loss |
| rtx-5080 | attn_1024_64 | f32 | 0.0368 (chain-fused) 0.92 | 0.0325 (mojo) 1.04 | win → even |
| rtx-5080 | attn_2048_128 | f32 | 0.1201 (torch-sdpa-compile) 0.96 | 0.1036 (mojo) 1.11 | even → loss |
| rtx-5080 | attn_2048_64 | f32 | 0.0953 (torch-sdpa-compile) 0.76 | 0.0735 (mojo) 0.99 | win → even |
| rtx-5080 | causal_1024_256 | f32 | 56.18 (torch-compile) 0.15 | 8.079 (mojo) 1.05 | win → loss |
| rtx-5080 | decode_1024_256 | f32 | 16.33 (chain-cache) 0.42 | 6.157 (mojo) 1.12 | win → loss |
| rtx-5080 | gen_1024_512_256 | f32 | 29.08 (torch-compile) 0.15 | 4.303 (mojo) 1.01 | win → even |
| rtx-5080 | lsm_1_131072 | f32 | 0.0425 (torch-eager) 0.39 | 0.0191 (mojo) 0.87 | win → win |
| rtx-5080 | lsm_32_8192 | f32 | 0.0197 (torch-sdpa) 0.82 | 0.0129 (mojo) 1.26 | win → loss |
| rtx-5080 | lsm_4_32768 | f32 | 0.0246 (torch-sdpa) 0.60 | 0.0125 (mojo) 1.17 | win → loss |
| rtx-5080 | prefill_1024_512_256 | f32 | 28.66 (torch-compile) 0.15 | 4.304 (mojo) 1.02 | win → even |
| rtx-5080 | rowsum_2048 | f32 | 0.468 (chain-eager) 0.97 | 0.4661 (mojo) 0.97 | even → even |
| rtx-5080 | rowsum_4096 | f32 | 3.623 (chain-gemv) 1.03 | 3.49 (mojo) 1.07 | even → loss |
| rtx-5080 | softmax_rows_2048 | f32 | 0.4939 (chain-fused) 0.94 | 0.4715 (mojo) 0.98 | win → even |
| rtx-5080 | softmax_rows_4096 | f32 | 3.706 (torch-compile) 1.02 | 3.569 (mojo) 1.06 | even → loss |
| rtx-5080 | llm_blkpre_t2048 | f32 | 28.12 (torch-compile) 0.89 | 26.82 (liger) 0.94 | win → win |
| rtx-5080 | llm_blkpre_t2048_bf16w | bf16w | 8.202 (torch-bf16-compile) 2.30 | 8.192 (torch-bf16-compile-cg) 2.30 | loss → loss |
| rtx-5080 | llm_blkpre_t2048_tf32 | tf32 | 18.67 (torch-compile-tf32) 1.05 | 18.12 (triton-tf32) 1.09 | loss → loss |
| rtx-5080 | llm_dec_b1_l2048 | f32 | 0.2601 (torch-compile) 0.82 | 0.2582 (torch-compile-ro) 0.82 | win → win |
| rtx-5080 | llm_dec_b1_l2048_bf16 | bf16 | 0.1459 (torch-bf16-compile) 0.83 | 0.1209 (max-bf16) 1.00 | win → even |
| rtx-5080 | llm_dec_b1_l2048_bf16kv | bf16kv | 0.1459 (torch-bf16-compile) 0.84 | 0.122 (max-bf16) 1.00 | win → even |
| rtx-5080 | llm_dec_b1_l2048_bf16w | bf16w | 0.1459 (torch-bf16-compile) 0.86 | 0.1221 (max-bf16) 1.03 | win → even |
| rtx-5080 | llm_dec_b1_l8192 | f32 | 0.3498 (torch-compile) 0.77 | 0.3486 (torch-compile-ro) 0.78 | win → win |
| rtx-5080 | llm_dec_b1_l8192_bf16 | bf16 | 0.1866 (torch-bf16-compile) 0.86 | 0.1438 (max-bf16) 1.11 | win → loss |
| rtx-5080 | llm_dec_b1_l8192_bf16kv | bf16kv | 0.1866 (torch-bf16-compile) 0.86 | 0.1427 (max-bf16) 1.13 | win → loss |
| rtx-5080 | llm_dec_b1_l8192_bf16w | bf16w | 0.1866 (torch-bf16-compile) 0.98 | 0.1444 (max-bf16) 1.26 | even → loss |
| rtx-5080 | llm_dec_b32_l2048_bf16 | bf16 | 0.463 (torch-bf16-compile) 1.10 | 0.432 (max-bf16) 1.18 | loss → loss |
| rtx-5080 | llm_dec_b32_l2048_bf16kv | bf16kv | 0.463 (torch-bf16-compile) 1.07 | 0.4305 (max-bf16) 1.15 | loss → loss |
| rtx-5080 | llm_dec_b32_l2048_bf16w | bf16w | 0.463 (torch-bf16-compile) 1.69 | 0.4321 (max-bf16) 1.81 | loss → loss |
| rtx-5080 | llm_dec_b32_l8192_bf16 | bf16 | 1.492 (torch-bf16-compile) 1.12 | 1.313 (max-bf16) 1.27 | loss → loss |
| rtx-5080 | llm_dec_b32_l8192_bf16kv | bf16kv | 1.492 (torch-bf16-compile) 1.12 | 1.312 (max-bf16) 1.27 | loss → loss |
| rtx-5080 | llm_dec_b32_l8192_bf16w | bf16w | 1.492 (torch-bf16-compile) 1.74 | 1.313 (max-bf16) 1.98 | loss → loss |
| rtx-5080 | llm_dec_b8_l2048_bf16 | bf16 | 0.2219 (torch-bf16-compile) 0.91 | 0.2052 (max-bf16) 0.99 | win → even |
| rtx-5080 | llm_dec_b8_l2048_bf16kv | bf16kv | 0.2219 (torch-bf16-compile) 0.92 | 0.2084 (max-bf16) 0.98 | win → even |
| rtx-5080 | llm_dec_b8_l2048_bf16w | bf16w | 0.2219 (torch-bf16-compile) 1.20 | 0.2063 (max-bf16) 1.29 | loss → loss |
| rtx-5080 | llm_dec_b8_l8192 | f32 | 2.509 (torch-compile) 0.32 | 2.488 (torch-compile-cg) 0.32 | win → win |
| rtx-5080 | llm_dec_b8_l8192_bf16 | bf16 | 0.4944 (torch-bf16-compile) 0.99 | 0.4286 (max-bf16) 1.14 | even → loss |
| rtx-5080 | llm_dec_b8_l8192_bf16kv | bf16kv | 0.4944 (torch-bf16-compile) 0.99 | 0.4287 (max-bf16) 1.15 | even → loss |
| rtx-5080 | llm_dec_b8_l8192_bf16w | bf16w | 0.4944 (torch-bf16-compile) 1.44 | 0.4286 (max-bf16) 1.66 | loss → loss |
| rtx-5080 | llm_pre_t2048 | f32 | 8.47 (torch-compile) 0.76 | 7.269 (liger) 0.89 | win → win |
| rtx-5080 | llm_pre_t2048_tf32 | tf32 | 6.158 (torch-compile-tf32) 0.86 | 4.501 (max-cg-tf32) 1.18 | win → loss |
| rtx-5080 | llm_pre_t8192 | f32 | 84.85 (torch-compile) 0.52 | 52.94 (liger) 0.84 | win → win |
| rtx-5080 | conv_2048_5 | f32 | 0.1585 (torch-eager) 0.12 | 0.0458 (mojo) 0.40 | win → win |
| rtx-5080 | ew_4096 | f32 | 0.2479 (chain-fused) 1.67 | 0.2456 (mojo) 1.69 | loss → loss |
| rtx-5080 | ewconvew_2048_5 | f32 | 0.2047 (torch-compile) 0.15 | 0.0465 (mojo) 0.65 | win → win |
| rtx-5080 | fir_4194304_16 | f32 | 0.1108 (torch-eager) 0.15 | 0.0442 (mojo) 0.39 | win → win |
| rtx-5080 | firew_rowsum_2048x2048_16 | f32 | 0.1293 (torch-compile) 0.18 | 0.0287 (mojo) 0.83 | win → win |
| rtx-5080 | rt_mlp2_1024 | f32 | 2.579 (torch-compile) 0.99 | 2.575 (torch-compile-cg) 0.99 | even → even |
| rtx-5080 | rt_mlp2_2048 | f32 | 15.75 (torch-compile) 0.93 | 15.74 (torch-compile-cg) 0.93 | win → win |
| rtx-5080 | twin_2048 | f32 | 0.9513 (torch-eager) 0.97 | 0.9475 (torch-compile-cg) 0.98 | even → even |

Mapal wins that disappear: 17 — rtx-5080 attn_1024_64 (mojo), rtx-5080 attn_2048_64 (mojo), rtx-5080 causal_1024_256 (mojo), rtx-5080 decode_1024_256 (mojo), rtx-5080 gen_1024_512_256 (mojo), rtx-5080 llm_dec_b1_l2048_bf16 (max-bf16), rtx-5080 llm_dec_b1_l2048_bf16kv (max-bf16), rtx-5080 llm_dec_b1_l2048_bf16w (max-bf16), rtx-5080 llm_dec_b1_l8192_bf16 (max-bf16), rtx-5080 llm_dec_b1_l8192_bf16kv (max-bf16), rtx-5080 llm_dec_b8_l2048_bf16 (max-bf16), rtx-5080 llm_dec_b8_l2048_bf16kv (max-bf16), rtx-5080 llm_pre_t2048_tf32 (max-cg-tf32), rtx-5080 lsm_32_8192 (mojo), rtx-5080 lsm_4_32768 (mojo), rtx-5080 prefill_1024_512_256 (mojo), rtx-5080 softmax_rows_2048 (mojo).

## Every competitor leg

Per row and part, every leg at the row's precision, grouped by competitor family: `leg ms (Mapal/leg)`; **bold** = the row's fastest leg; `✗gate` = timed but outside the value gate (not counted); `cg-skipped` = Inductor ran the leg without its CUDA graph (not counted); `not run` = the family has a leg for this row on another part; `unavailable` = the part's run reported the package missing. Families: vendor libs; torch eager; torch.compile; compile + CUDA graphs; reduce-overhead; SDPA; FlashAttention-2/3; FlashInfer; hand Triton; Liger; TensorRT-LLM; hand CUDA; MAX graph (Mojo kernels); hand Mojo. Columns with no leg on any row of a table are left out.

### GEMM cells & projections

| workload | part | Mapal ms | vendor libs | torch eager | torch.compile | compile + CUDA graphs | reduce-overhead | hand Triton | MAX graph (Mojo kernels) | hand Mojo |
|---|---|---:|---|---|---|---|---|---|---|---|
| epi_4096 | rtx-5080 | 3.528 | **chain-lt 3.585 (0.98)**<br>chain-eager 3.719 (0.95)<br>chain-cutlass 3.774 (0.93) | torch-eager 3.833 (0.92) | torch-compile 3.674 (0.96) | torch-compile-cg 3.681 (0.96) | torch-compile-ro 3.681 (0.96) | triton 4.493 (0.79) | max-x3-cg 8.043 (0.44)<br>max-x3 8.063 (0.44) |  |
| mm_16x2048x7168 | rtx-5080 | 0.08075 | **cublas 0.0833 (0.97)**<br>cutlass-tuned 0.3851 (0.21)<br>cutlass 0.5242 (0.15) |  |  |  |  | triton 0.1727 (0.47) | max-x3-cg 0.4041 (0.20)<br>max-x3 0.4197 (0.19) | mojo 0.0852 (0.95) |
| mm_4096x4096x4096 | rtx-5080 | 3.839 | cublas 3.701 (1.04)<br>cutlass 3.737 (1.03)<br>cutlass-tuned 9.11 (0.42) |  |  |  |  | triton 4.477 (0.86) | max-x3-cg 7.893 (0.49)<br>max-x3 7.929 (0.48) | **mojo 3.473 (1.11)** |
| pj_m128_n28672_k4096 | rtx-5080 | 0.7998 | **lt 0.7547 (1.06)**<br>lt-fresh 0.7566 (1.06)<br>cublas 0.7994 (1.00)<br>cublas-fresh 0.8029 (1.00) | torch-eager 0.8104 (0.99) | torch-compile 0.8241 (0.97) | torch-compile-cg 0.8352 (0.96) | torch-compile-ro 0.8315 (0.96) | triton 1.107 (0.72) | max-x3-cg 1.898 (0.42)<br>max-x3 1.91 (0.42) |  |
| pj_m128_n4096_k14336 | rtx-5080 | 0.4444 | **lt-fresh 0.4044 (1.10)**<br>cublas-fresh 0.4057 (1.10)<br>lt 0.4084 (1.09)<br>cublas 0.4097 (1.08) | torch-eager 0.4182 (1.06) | torch-compile 0.4298 (1.03) | torch-compile-cg 0.4368 (1.02) | torch-compile-ro 0.4468 (0.99) | triton 0.6128 (0.73) | max-x3-cg 1.152 (0.39)<br>max-x3 1.164 (0.38) |  |
| pj_m128_n4096_k4096 | rtx-5080 | 0.139 | **lt-fresh 0.1385 (1.00)**<br>cublas-fresh 0.1394 (1.00)<br>lt 0.1461 (0.95)<br>cublas 0.1469 (0.95) | torch-eager 0.1506 (0.92) | torch-compile 0.1608 (0.86) | torch-compile-cg 0.1682 (0.83) | torch-compile-ro 0.1683 (0.83) | triton 0.1945 (0.71) | max-x3-cg 0.3465 (0.40)<br>max-x3 0.355 (0.39) |  |
| pj_m128_n6144_k4096 | rtx-5080 | 0.1947 | **lt-fresh 0.183 (1.06)**<br>cublas-fresh 0.1841 (1.06)<br>lt 0.1884 (1.03)<br>cublas 0.1889 (1.03) | torch-eager 0.2005 (0.97) | torch-compile 0.2051 (0.95) | torch-compile-cg 0.2134 (0.91) | torch-compile-ro 0.2137 (0.91) | triton 0.3196 (0.61) | max-x3-cg 0.5923 (0.33)<br>max-x3 0.602 (0.32) |  |
| pj_m16_n18432_k7168 | rtx-5080 | 0.5973 | **lt-fresh 0.5913 (1.01)**<br>cublas-fresh 0.5921 (1.01)<br>lt 0.6159 (0.97)<br>cublas 0.6172 (0.97) | torch-eager 0.6246 (0.96) | torch-compile 0.6277 (0.95) | torch-compile-cg 0.6382 (0.94) | torch-compile-ro 0.6643 (0.90) | triton 0.6389 (0.93) | max-x3-cg 1.24 (0.48)<br>max-x3 1.255 (0.48) |  |
| pj_m16_n2048_k7168 | rtx-5080 | 0.03449 | **lt-fresh 0.0521 (0.66)**<br>cublas-fresh 0.0531 (0.65)<br>lt 0.0807 (0.43)<br>cublas 0.0823 (0.42) | torch-eager 0.086 (0.40) | torch-compile 0.0962 (0.36) | torch-compile-cg 0.1044 (0.33) | torch-compile-ro 0.1035 (0.33) | triton 0.1753 (0.20) | max-x3-cg 0.1578 (0.22)<br>max-x3 0.1694 (0.20) |  |
| pj_m16_n28672_k4096 | rtx-5080 | 0.5371 | **lt-fresh 0.5295 (1.01)**<br>lt 0.5521 (0.97)<br>cublas-fresh 1.865 (0.29)<br>cublas 1.93 (0.28) | torch-eager 1.934 (0.28) | torch-compile 0.5596 (0.96) | torch-compile-cg 0.5639 (0.95) | torch-compile-ro 1.957 (0.27) | triton 0.5709 (0.94) | max-x3-cg 1.112 (0.48)<br>max-x3 1.139 (0.47) |  |
| pj_m16_n4096_k14336 | rtx-5080 | 0.2352 | lt-fresh 0.3205 (0.73)<br>cublas-fresh 0.3218 (0.73)<br>lt 0.335 (0.70)<br>cublas 0.3357 (0.70) | torch-eager 0.3371 (0.70) | **torch-compile 0.2915 (0.81)** | torch-compile-cg 0.2972 (0.79) | torch-compile-ro 0.3547 (0.66) | triton 0.327 (0.72) | max-x3-cg 0.696 (0.34)<br>max-x3 0.7062 (0.33) |  |
| pj_m16_n4096_k4096 | rtx-5080 | 0.04085 | **lt-fresh 0.0594 (0.69)**<br>cublas-fresh 0.0603 (0.68)<br>lt 0.0981 (0.42)<br>cublas 0.0985 (0.41) | torch-eager 0.1003 (0.41) | torch-compile 0.1006 (0.41) | torch-compile-cg 0.1071 (0.38) | torch-compile-ro 0.1179 (0.35) | triton 0.1117 (0.37) | max-x3-cg 0.1749 (0.23)<br>max-x3 0.1834 (0.22) |  |
| pj_m16_n6144_k4096 | rtx-5080 | 0.08619 | **lt-fresh 0.0916 (0.94)**<br>cublas-fresh 0.1009 (0.85)<br>lt 0.1311 (0.66)<br>cublas 0.1431 (0.60) | torch-eager 0.1441 (0.60) | torch-compile 0.1412 (0.61) | torch-compile-cg 0.1438 (0.60) | torch-compile-ro 0.1667 (0.52) | triton 0.1471 (0.59) | max-x3-cg 0.3169 (0.27)<br>max-x3 0.3239 (0.27) |  |
| pj_m1_n18432_k7168 | rtx-5080 | 0.5834 | **lt-fresh 0.6152 (0.95)**<br>cublas-fresh 0.6181 (0.94)<br>lt 0.6196 (0.94)<br>cublas 0.6227 (0.94) | torch-eager 0.6259 (0.93) | torch-compile 0.6243 (0.93) | torch-compile-cg 0.6314 (0.92) | torch-compile-ro 0.6578 (0.89) | triton 0.657 (0.89) | max-cg 0.6278 (0.93)<br>max 0.6428 (0.91) |  |
| pj_m1_n2048_k7168 | rtx-5080 | 0.02418 | **lt-fresh 0.0302 (0.80)**<br>cublas-fresh 0.0312 (0.78)<br>lt 0.0775 (0.31)<br>cublas 0.0783 (0.31) | torch-eager 0.0811 (0.30) | torch-compile 0.0908 (0.27) | torch-compile-cg 0.0978 (0.25) | torch-compile-ro 0.0988 (0.24) | triton 0.2214 (0.11) | max-cg 0.089 (0.27)<br>max 0.1008 (0.24) |  |
| pj_m1_n28672_k4096 | rtx-5080 | 0.5194 | **lt-fresh 0.507 (1.02)**<br>cublas-fresh 0.5268 (0.99)<br>lt 0.5426 (0.96)<br>cublas 0.5576 (0.93) | torch-eager 0.5631 (0.92) | torch-compile 0.5587 (0.93) | torch-compile-cg 0.5612 (0.93) | torch-compile-ro 0.5842 (0.89) | triton 0.592 (0.88) | max-cg 0.5587 (0.93)<br>max 0.5686 (0.91) |  |
| pj_m1_n4096_k14336 | rtx-5080 | 0.2261 | **lt-fresh 0.2344 (0.96)**<br>cublas-fresh 0.2352 (0.96)<br>lt 0.2767 (0.82)<br>cublas 0.2777 (0.81) | torch-eager 0.2803 (0.81) | torch-compile 0.2946 (0.77) | torch-compile-cg 0.3002 (0.75) | torch-compile-ro 0.304 (0.74) | triton 0.429 (0.53) | max-cg 0.3012 (0.75)<br>max 0.3062 (0.74) |  |
| pj_m1_n4096_k4096 | rtx-5080 | 0.02811 | **lt-fresh 0.0242 (1.16)**<br>cublas-fresh 0.0288 (0.98)<br>lt 0.0869 (0.32)<br>cublas 0.0905 (0.31) | torch-eager 0.0922 (0.30) | torch-compile 0.1014 (0.28) | torch-compile-cg 0.1068 (0.26) | torch-compile-ro 0.1097 (0.26) | triton 0.1455 (0.19) | max-cg 0.0968 (0.29)<br>max 0.1037 (0.27) |  |
| pj_m1_n6144_k4096 | rtx-5080 | 0.06745 | **lt-fresh 0.0538 (1.25)**<br>cublas-fresh 0.0548 (1.23)<br>lt 0.1264 (0.53)<br>cublas 0.1273 (0.53) | torch-eager 0.1283 (0.53) | torch-compile 0.1368 (0.49) | torch-compile-cg 0.1532 (0.44) | torch-compile-ro 0.1481 (0.46) | triton 0.1642 (0.41) | max-cg 0.144 (0.47)<br>max 0.1589 (0.42) |  |
| pj_m2048_n28672_k4096 | rtx-5080 | 11.81 | **lt-fresh 12.29 (0.96)**<br>cublas-fresh 12.29 (0.96)<br>cublas 12.29 (0.96)<br>lt 12.3 (0.96) | torch-eager 12.53 (0.94) | torch-compile 12.55 (0.94) | torch-compile-cg 12.56 (0.94) | torch-compile-ro 12.57 (0.94) | triton 15.8 (0.75) | max-x3-cg 27.69 (0.43)<br>max-x3 27.73 (0.43) |  |
| pj_m2048_n4096_k14336 | rtx-5080 | 6.413 | **lt-fresh 6.428 (1.00)**<br>cublas 6.428 (1.00)<br>lt 6.43 (1.00)<br>cublas-fresh 6.434 (1.00) | torch-eager 6.551 (0.98) | torch-compile 6.564 (0.98) | torch-compile-cg 6.58 (0.97) | torch-compile-ro 6.564 (0.98) | triton 8.254 (0.78) | max-x3-cg 13.36 (0.48)<br>max-x3 13.4 (0.48) |  |
| pj_m2048_n4096_k4096 | rtx-5080 | 1.825 | **lt-fresh 1.793 (1.02)**<br>cublas-fresh 1.795 (1.02)<br>lt 1.798 (1.01)<br>cublas 1.802 (1.01) | torch-eager 1.805 (1.01) | torch-compile 1.817 (1.00) | torch-compile-cg 1.823 (1.00) | torch-compile-ro 1.82 (1.00) | triton 2.342 (0.78) | max-x3-cg 3.944 (0.46)<br>max-x3 3.963 (0.46) |  |
| pj_m2048_n6144_k4096 | rtx-5080 | 2.643 | **lt-fresh 2.646 (1.00)**<br>cublas-fresh 2.647 (1.00)<br>cublas 2.654 (1.00)<br>lt 2.655 (1.00) | torch-eager 2.695 (0.98) | torch-compile 2.675 (0.99) | torch-compile-cg 2.664 (0.99) | torch-compile-ro 2.687 (0.98) | triton 3.446 (0.77) | max-x3-cg 5.66 (0.47)<br>max-x3 5.704 (0.46) |  |
| pj_m128_n28672_k4096_tf32 | rtx-5080 | 0.6969 | **lt-tf32-fresh 0.5938 (1.17)**<br>cublas-tf32-fresh 0.5949 (1.17)<br>lt-tf32 0.6248 (1.12)<br>cublas-tf32 0.626 (1.11) | torch-eager-tf32 0.6509 (1.07) | torch-compile-tf32 0.654 (1.07) | torch-compile-cg-tf32 0.6602 (1.06) | torch-compile-ro-tf32 0.6704 (1.04) | triton-tf32 0.6453 (1.08) | max-cg-tf32 0.6674 (1.04)<br>max-tf32 0.6795 (1.03) | mojo-cublas 0.6237 (1.12)<br>mojo 0.6639 (1.05) |
| pj_m128_n4096_k14336_tf32 | rtx-5080 | 0.4054 | **lt-tf32-fresh 0.3137 (1.29)**<br>cublas-tf32-fresh 0.3145 (1.29)<br>lt-tf32 0.3206 (1.26)<br>cublas-tf32 0.3216 (1.26) | torch-eager-tf32 0.3155 (1.28) | torch-compile-tf32 0.3273 (1.24) | torch-compile-cg-tf32 0.3337 (1.21) | torch-compile-ro-tf32 0.333 (1.22) | triton-tf32 0.3923 (1.03) | max-cg-tf32 0.4701 (0.86)<br>max-tf32 0.5076 (0.80) | mojo-cublas 0.3216 (1.26)<br>mojo 0.4667 (0.87) |
| pj_m128_n4096_k4096_tf32 | rtx-5080 | 0.1359 | **cublas-tf32-fresh 0.089 (1.53)**<br>lt-tf32-fresh 0.1022 (1.33)<br>lt-tf32 0.1118 (1.22)<br>cublas-tf32 0.115 (1.18) | torch-eager-tf32 0.1155 (1.18) | torch-compile-tf32 0.1288 (1.06) | torch-compile-cg-tf32 0.1352 (1.01) | torch-compile-ro-tf32 0.1352 (1.01) | triton-tf32 0.1383 (0.98) | max-cg-tf32 0.1502 (0.90)<br>max-tf32 0.157 (0.87) | mojo-cublas 0.1148 (1.18)<br>mojo 0.1462 (0.93) |
| pj_m128_n6144_k4096_tf32 | rtx-5080 | 0.182 | **lt-tf32-fresh 0.1315 (1.38)**<br>lt-tf32 0.1553 (1.17)<br>cublas-tf32-fresh 0.1827 (1.00)<br>cublas-tf32 0.2042 (0.89) | torch-eager-tf32 0.1964 (0.93) | torch-compile-tf32 0.1888 (0.96) | torch-compile-cg-tf32 0.1956 (0.93) | torch-compile-ro-tf32 0.2148 (0.85) | triton-tf32 0.222 (0.82) | max-cg-tf32 0.2166 (0.84)<br>max-tf32 0.2257 (0.81) | mojo-cublas 0.2036 (0.89)<br>mojo 0.2133 (0.85) |
| pj_m2048_n28672_k4096_tf32 | rtx-5080 | 8.505 | **lt-tf32-fresh 8.063 (1.05)**<br>cublas-tf32-fresh 8.069 (1.05)<br>lt-tf32 8.069 (1.05)<br>cublas-tf32 8.071 (1.05) | torch-eager-tf32 8.239 (1.03) | torch-compile-tf32 8.286 (1.03) | torch-compile-cg-tf32 8.303 (1.02) | torch-compile-ro-tf32 8.224 (1.03) | triton-tf32 8.543 (1.00) | max-cg-tf32 8.867 (0.96)<br>max-tf32 8.893 (0.96) | mojo-cublas 8.066 (1.05)<br>mojo 8.835 (0.96) |
| pj_m2048_n4096_k14336_tf32 | rtx-5080 | 4.357 | lt-tf32-fresh 4.26 (1.02)<br>cublas-tf32-fresh 4.262 (1.02)<br>lt-tf32 4.266 (1.02)<br>cublas-tf32 4.266 (1.02) | torch-eager-tf32 4.568 (0.95) | torch-compile-tf32 4.345 (1.00) | torch-compile-cg-tf32 4.357 (1.00) | torch-compile-ro-tf32 4.593 (0.95) | triton-tf32 4.716 (0.92) | max-cg-tf32 4.498 (0.97)<br>max-tf32 4.542 (0.96) | **mojo-cublas 4.088 (1.07)**<br>mojo 4.481 (0.97) |
| pj_m2048_n4096_k4096_tf32 | rtx-5080 | 1.329 | **lt-tf32-fresh 1.164 (1.14)**<br>lt-tf32 1.166 (1.14)<br>cublas-tf32-fresh 1.168 (1.14)<br>cublas-tf32 1.178 (1.13) | torch-eager-tf32 1.321 (1.01) | torch-compile-tf32 1.25 (1.06) | torch-compile-cg-tf32 1.256 (1.06) | torch-compile-ro-tf32 1.329 (1.00) | triton-tf32 1.366 (0.97) | max-cg-tf32 1.298 (1.02)<br>max-tf32 1.321 (1.01) | mojo-cublas 1.177 (1.13)<br>mojo 1.292 (1.03) |
| pj_m2048_n6144_k4096_tf32 | rtx-5080 | 2.019 | lt-tf32-fresh 1.764 (1.14)<br>cublas-tf32-fresh 1.766 (1.14)<br>lt-tf32 1.774 (1.14)<br>cublas-tf32 1.775 (1.14) | torch-eager-tf32 1.871 (1.08) | torch-compile-tf32 1.881 (1.07) | torch-compile-cg-tf32 1.858 (1.09) | torch-compile-ro-tf32 1.89 (1.07) | triton-tf32 1.994 (1.01) | max-cg-tf32 1.861 (1.08)<br>max-tf32 1.873 (1.08) | **mojo-cublas 1.751 (1.15)**<br>mojo 1.844 (1.09) |
| pj_m128_n28672_k4096_bf16 | rtx-5080 | 0.3423 | lt-bf16 0.3381 (1.01)<br>cublas-bf16 0.3399 (1.01) | **torch-bf16 0.3361 (1.02)** | torch-bf16-compile 0.3365 (1.02) | torch-bf16-compile-cg 0.3431 (1.00) | torch-bf16-compile-ro 0.3526 (0.97) | triton-bf16 0.3402 (1.01) | max-cg-bf16 0.3361 (1.02)<br>max-bf16 0.3451 (0.99) | mojo 0.3584 (0.96) |
| pj_m128_n4096_k14336_bf16 | rtx-5080 | 0.171 | **lt-bf16 0.1769 (0.97)**<br>cublas-bf16 0.1773 (0.96) | torch-bf16 0.1791 (0.95) | torch-bf16-compile 0.186 (0.92) | torch-bf16-compile-cg 0.193 (0.89) | torch-bf16-compile-ro 0.1922 (0.89) | triton-bf16 0.2087 (0.82) | max-cg-bf16 0.2474 (0.69)<br>max-bf16 0.2508 (0.68) | mojo 0.2414 (0.71) |
| pj_m128_n4096_k4096_bf16 | rtx-5080 | 0.06297 | lt-bf16 0.0629 (1.00)<br>cublas-bf16 0.064 (0.98) | **torch-bf16 0.0607 (1.04)** | torch-bf16-compile 0.0712 (0.88) | torch-bf16-compile-cg 0.0773 (0.81) | torch-bf16-compile-ro 0.0763 (0.83) | triton-bf16 0.0765 (0.82) | max-cg-bf16 0.0806 (0.78)<br>max-bf16 0.0881 (0.71) | mojo 0.082 (0.77) |
| pj_m128_n6144_k4096_bf16 | rtx-5080 | 0.0741 | **lt-bf16 0.0746 (0.99)**<br>cublas-bf16 0.1648 (0.45) | torch-bf16 0.093 (0.80) | torch-bf16-compile 0.1047 (0.71) | torch-bf16-compile-cg 0.112 (0.66) | torch-bf16-compile-ro 0.1106 (0.67) | triton-bf16 0.1221 (0.61) | max-cg-bf16 0.1138 (0.65)<br>max-bf16 0.1207 (0.61) | mojo 0.1161 (0.64) |
| pj_m16_n28672_k4096_bf16 | rtx-5080 | 0.2218 | **lt-bf16 0.2832 (0.78)**<br>cublas-bf16 0.2837 (0.78) | torch-bf16 0.2855 (0.78) | torch-bf16-compile 0.2893 (0.77) | torch-bf16-compile-cg 0.2965 (0.75) | torch-bf16-compile-ro 0.3024 (0.73) | triton-bf16 0.3005 (0.74) | max-cg-bf16 0.2897 (0.77)<br>max-bf16 0.2973 (0.75) | mojo 0.2904 (0.76) |
| pj_m16_n4096_k14336_bf16 | rtx-5080 | 0.08763 | lt-bf16 0.1658 (0.53)<br>cublas-bf16 0.1841 (0.48) | torch-bf16 0.1868 (0.47) | **torch-bf16-compile 0.1559 (0.56)** | torch-bf16-compile-cg 0.1628 (0.54) | torch-bf16-compile-ro 0.2031 (0.43) | triton-bf16 0.205 (0.43) | max-cg-bf16 0.1829 (0.48)<br>max-bf16 0.1898 (0.46) | mojo 0.1798 (0.49) |
| pj_m16_n4096_k4096_bf16 | rtx-5080 | 0.03658 | lt-bf16 0.0582 (0.63)<br>cublas-bf16 0.0589 (0.62) | torch-bf16 0.0615 (0.59) | torch-bf16-compile 0.0624 (0.59) | torch-bf16-compile-cg 0.0657 (0.56) | torch-bf16-compile-ro 0.0811 (0.45) | triton-bf16 0.0786 (0.47) | max-cg-bf16 0.0541 (0.68)<br>max-bf16 0.0628 (0.58) | **mojo 0.0503 (0.73)** |
| pj_m16_n6144_k4096_bf16 | rtx-5080 | 0.05423 | **lt-bf16 0.0678 (0.80)**<br>cublas-bf16 0.0686 (0.79) | torch-bf16 0.0707 (0.77) | torch-bf16-compile 0.0791 (0.69) | torch-bf16-compile-cg 0.0845 (0.64) | torch-bf16-compile-ro 0.0879 (0.62) | triton-bf16 0.0863 (0.63) | max-cg-bf16 0.0873 (0.62)<br>max-bf16 0.0946 (0.57) | mojo 0.0869 (0.62) |
| pj_m1_n28672_k4096_bf16 | rtx-5080 | 0.2101 | **lt-bf16 0.282 (0.74)**<br>cublas-bf16 0.2859 (0.73) | torch-bf16 0.2893 (0.73) | torch-bf16-compile 0.293 (0.72) | torch-bf16-compile-cg 0.2979 (0.71) | torch-bf16-compile-ro 0.3075 (0.68) | triton-bf16 0.3275 (0.64) | max-cg-bf16 0.3322 (0.63)<br>max-bf16 0.3548 (0.59) | mojo 0.2828 (0.74) |
| pj_m1_n4096_k14336_bf16 | rtx-5080 | 0.07695 | **lt-bf16 0.1441 (0.53)**<br>cublas-bf16 0.1448 (0.53) | torch-bf16 0.1512 (0.51) | torch-bf16-compile 0.1711 (0.45) | torch-bf16-compile-cg 0.1834 (0.42) | torch-bf16-compile-ro 0.1756 (0.44) | triton-bf16 0.22 (0.35) | max-cg-bf16 0.197 (0.39)<br>max-bf16 0.2049 (0.38) | mojo 0.1467 (0.52) |
| pj_m1_n4096_k4096_bf16 | rtx-5080 | 0.02334 | lt-bf16 0.0507 (0.46)<br>cublas-bf16 0.0707 (0.33) | torch-bf16 0.0719 (0.32) | torch-bf16-compile 0.0696 (0.34) | torch-bf16-compile-cg 0.0744 (0.31) | torch-bf16-compile-ro 0.0891 (0.26) | triton-bf16 0.0887 (0.26) | max-cg-bf16 0.0699 (0.33)<br>max-bf16 0.0769 (0.30) | **mojo 0.0493 (0.47)** |
| pj_m1_n6144_k4096_bf16 | rtx-5080 | 0.02429 | **lt-bf16 0.0683 (0.36)**<br>cublas-bf16 0.0834 (0.29) | torch-bf16 0.0844 (0.29) | torch-bf16-compile 0.0792 (0.31) | torch-bf16-compile-cg 0.0894 (0.27) | torch-bf16-compile-ro 0.1025 (0.24) | triton-bf16 0.104 (0.23) | max-cg-bf16 0.0944 (0.26)<br>max-bf16 0.1009 (0.24) | mojo 0.0698 (0.35) |
| pj_m2048_n28672_k4096_bf16 | rtx-5080 | 3.986 | lt-bf16 4.053 (0.98)<br>cublas-bf16 4.083 (0.98) | torch-bf16 4.125 (0.97) | torch-bf16-compile 4.042 (0.99) | torch-bf16-compile-cg 4.071 (0.98) | torch-bf16-compile-ro 4.101 (0.97) | triton-bf16 4.136 (0.96) | **max-cg-bf16 3.992 (1.00)**<br>max-bf16 4.048 (0.98) | mojo 4.009 (0.99) |
| pj_m2048_n4096_k14336_bf16 | rtx-5080 | 2.104 | **lt-bf16 2.027 (1.04)**<br>cublas-bf16 2.027 (1.04) | torch-bf16 2.126 (0.99) | torch-bf16-compile 2.133 (0.99) | torch-bf16-compile-cg 2.135 (0.99) | torch-bf16-compile-ro 2.133 (0.99) | triton-bf16 2.171 (0.97) | max-cg-bf16 2.274 (0.93)<br>max-bf16 2.289 (0.92) | mojo 2.245 (0.94) |
| pj_m2048_n4096_k4096_bf16 | rtx-5080 | 0.6457 | **lt-bf16 0.6 (1.08)**<br>cublas-bf16 0.6006 (1.08) | torch-bf16 0.6168 (1.05) | torch-bf16-compile 0.6192 (1.04) | torch-bf16-compile-cg 0.6258 (1.03) | torch-bf16-compile-ro 0.6272 (1.03) | triton-bf16 0.6446 (1.00) | max-cg-bf16 0.661 (0.98)<br>max-bf16 0.6637 (0.97) | mojo 0.6543 (0.99) |
| pj_m2048_n6144_k4096_bf16 | rtx-5080 | 0.9381 | **lt-bf16 0.8845 (1.06)**<br>cublas-bf16 0.895 (1.05) | torch-bf16 0.9108 (1.03) | torch-bf16-compile 0.9073 (1.03) | torch-bf16-compile-cg 0.9131 (1.03) | torch-bf16-compile-ro 0.9184 (1.02) | triton-bf16 0.9234 (1.02) | max-cg-bf16 0.9336 (1.00)<br>max-bf16 0.9461 (0.99) | mojo 0.9337 (1.00) |

### MLP chains

| workload | part | Mapal ms | vendor libs | torch eager | torch.compile | compile + CUDA graphs | reduce-overhead | hand Triton | MAX graph (Mojo kernels) | hand Mojo |
|---|---|---:|---|---|---|---|---|---|---|---|
| mlp2_2048 | rtx-5080 | 1.817 | **chain-lt2 1.778 (1.02)**<br>chain-streams 1.805 (1.01)<br>chain-lt 1.855 (0.98)<br>chain-eager 1.884 (0.96)<br>chain-cutlass 2.218 (0.82) | torch-eager 1.894 (0.96) | torch-compile 1.897 (0.96) | torch-compile-cg 1.909 (0.95) | torch-compile-ro 1.902 (0.96) | triton 2.459 (0.74) | max-x3-cg 4.723 (0.38)<br>max-x3 4.777 (0.38) |  |
| mlp_2048 | rtx-5080 | 0.8779 | **chain-lt 0.922 (0.95)**<br>chain-eager 0.9353 (0.94)<br>chain-cutlass 1.099 (0.80) | torch-eager 0.9347 (0.94) | torch-compile 0.9569 (0.92) | torch-compile-cg 0.9609 (0.91) | torch-compile-ro 0.9564 (0.92) | triton 1.242 (0.71) | max-x3-cg 2.363 (0.37)<br>max-x3 2.391 (0.37) |  |
| mlp_512 | rtx-5080 | 0.03843 | **chain-lt 0.0453 (0.85)**<br>chain-eager 0.0477 (0.81)<br>chain-cutlass 0.1029 (0.37) | torch-eager 0.0477 (0.81) | torch-compile 0.0489 (0.79) | torch-compile-cg 0.0548 (0.70) | torch-compile-ro 0.0688 (0.56) | triton 0.0546 (0.70) | max-x3-cg 0.188 (0.20)<br>max-x3 0.197 (0.20) |  |
| smlp_4096_256_1024 | rtx-5080 | 0.1584 | **chain-lt 0.1577 (1.00)**<br>chain-cutlass 0.1597 (0.99)<br>chain-eager 0.1715 (0.92) | torch-eager 0.1815 (0.87) | torch-compile 0.1691 (0.94) | torch-compile-cg 0.1756 (0.90) | torch-compile-ro 0.1892 (0.84) | triton 0.1982 (0.80) | max-x3-cg 0.406 (0.39)<br>max-x3 0.4229 (0.37) |  |
| mlp2_2048_tf32 | rtx-5080 | 1.569 |  | torch-eager-tf32 1.555 (1.01) | torch-compile-tf32 1.311 ✗gate | torch-compile-cg-tf32 1.314 ✗gate | torch-compile-ro-tf32 1.546 (1.01) | triton-tf32 1.462 ✗gate | max-cg-tf32 1.404 ✗gate<br>max-tf32 1.418 ✗gate | **mojo-cublas 1.369 (1.15)**<br>mojo 1.383 ✗gate |
| mlp_2048_tf32 | rtx-5080 | 0.7848 |  | torch-eager-tf32 0.7729 (1.02) | torch-compile-tf32 0.6643 ✗gate | torch-compile-cg-tf32 0.6658 ✗gate | torch-compile-ro-tf32 0.7865 (1.00) | triton-tf32 0.7553 ✗gate | max-cg-tf32 0.6974 ✗gate<br>max-tf32 0.7157 ✗gate | **mojo-cublas 0.6838 (1.15)**<br>mojo 0.6914 ✗gate |

### Attention / softmax / long rows

| workload | part | Mapal ms | vendor libs | torch eager | torch.compile | compile + CUDA graphs | reduce-overhead | SDPA | hand Triton | hand CUDA | MAX graph (Mojo kernels) | hand Mojo |
|---|---|---:|---|---|---|---|---|---|---|---|---|---|
| attn_1024_64 | rtx-5080 | 0.03388 | chain-eager 0.044 (0.77) | torch-eager 0.0552 (0.61) | torch-compile 0.0517 (0.66) | torch-compile-cg 0.0539 (0.63)<br>torch-sdpa-compile-cg 0.0564 (0.60) | torch-compile-ro 0.0546 (0.62) | torch-sdpa 0.0642 (0.53)<br>torch-sdpa-compile 0.0646 (0.52) | triton 0.205 (0.17) | chain-fused 0.0368 (0.92) | max-x3-cg 0.2001 (0.17)<br>max-x3 0.2065 (0.16) | **mojo 0.0325 (1.04)** |
| attn_2048_128 | rtx-5080 | 0.115 | chain-eager 0.1419 (0.81) | torch-eager 0.1653 (0.70) | torch-compile 0.1208 (0.95) | torch-sdpa-compile-cg 0.1225 (0.94)<br>torch-compile-cg 0.1249 (0.92) | torch-compile-ro 0.1275 (0.90) | torch-sdpa-compile 0.1201 (0.96)<br>torch-sdpa 0.1532 (0.75) | triton 0.8301 (0.14) | chain-fused 0.131 (0.88) | max-x3-cg 0.312 (0.37)<br>max-x3 0.3455 (0.33) | **mojo 0.1036 (1.11)** |
| attn_2048_64 | rtx-5080 | 0.0727 | chain-eager 0.1106 (0.66) | torch-eager 0.1334 (0.54) | torch-compile 0.0977 (0.74) | torch-sdpa-compile-cg 0.0984 (0.74)<br>torch-compile-cg 0.1005 (0.72) | torch-compile-ro 0.0937 (0.78) | torch-sdpa-compile 0.0953 (0.76)<br>torch-sdpa 0.1249 (0.58) | triton 0.3433 (0.21) | chain-fused 0.0967 (0.75) | max-x3-cg 0.3773 (0.19)<br>max-x3 0.385 (0.19) | **mojo 0.0735 (0.99)** |
| causal_1024_256 | rtx-5080 | 8.506 |  | torch-eager 100.7 (0.08) | torch-compile 56.18 (0.15) | torch-compile-cg 47.4 (0.18) | torch-compile-ro 48.01 (0.18) |  |  |  | max-cg 15.28 (0.56)<br>max 53.78 (0.16) | **mojo 8.079 (1.05)** |
| decode_1024_256 | rtx-5080 | 6.882 | chain-nocache 23.75 (0.29) | torch-eager 54.4 (0.13) | torch-compile 48.51 (0.14) | torch-compile-cg 46.74 (0.15) | torch-compile-ro 47.25 (0.15) |  |  | chain-cache 16.33 (0.42) | max-cg 14.75 (0.47)<br>max 50.93 (0.14) | **mojo 6.157 (1.12)** |
| gen_1024_512_256 | rtx-5080 | 4.358 |  | torch-eager 50.99 (0.09) | torch-compile 29.08 (0.15) | torch-compile-cg 24.96 (0.17) | torch-compile-ro 24.29 (0.18) |  |  |  | max-x3-cg 7.904 (0.55)<br>max-x3 25.72 (0.17) | **mojo 4.303 (1.01)** |
| lsm_1_131072 | rtx-5080 | 0.01671 |  | torch-eager 0.0425 (0.39) | torch-compile 0.0461 (0.36) | torch-sdpa-compile-cg 0.0477 (0.35)<br>torch-compile-cg 0.0481 (0.35) | torch-compile-ro 0.0485 (0.34) | torch-sdpa-compile 0.0509 (0.33)<br>torch-sdpa 0.0562 (0.30) |  |  | max-cg 0.0582 (0.29)<br>max 0.0722 (0.23) | **mojo 0.0191 (0.87)** |
| lsm_32_8192 | rtx-5080 | 0.01625 |  | torch-eager 0.0354 (0.46) | torch-compile 0.0287 (0.57) | torch-compile-cg 0.0321 (0.51)<br>torch-sdpa-compile-cg 0.0342 (0.48) | torch-compile-ro 0.033 (0.49) | torch-sdpa 0.0197 (0.82)<br>torch-sdpa-compile 0.03 (0.54) | triton 0.0364 (0.45) |  | max-x3-cg 0.0816 (0.20)<br>max-x3 0.0991 (0.16) | **mojo 0.0129 (1.26)** |
| lsm_4_32768 | rtx-5080 | 0.01465 |  | torch-eager 0.0368 (0.40) | torch-compile 0.0485 (0.30) | torch-compile-cg 0.0372 (0.39)<br>torch-sdpa-compile-cg 0.0384 (0.38) | torch-compile-ro 0.0389 (0.38) | torch-sdpa 0.0246 (0.60)<br>torch-sdpa-compile 0.0494 (0.30) |  |  | max-x3-cg 0.1013 (0.14)<br>max-x3 0.1162 (0.13) | **mojo 0.0125 (1.17)** |
| prefill_1024_512_256 | rtx-5080 | 4.374 |  | torch-eager 50.86 (0.09) | torch-compile 28.66 (0.15) | torch-compile-cg 24.1 (0.18) | torch-compile-ro 23.77 (0.18) |  |  |  | max-x3-cg 7.888 (0.55)<br>max-x3 28.68 (0.15) | **mojo 4.304 (1.02)** |
| rowsum_2048 | rtx-5080 | 0.4523 | chain-eager 0.468 (0.97)<br>chain-gemv 0.4693 (0.96) | torch-eager 0.4717 (0.96) | torch-compile 0.4855 (0.93) | torch-compile-cg 0.4904 (0.92) | torch-compile-ro 0.4908 (0.92) |  |  |  | max-x3-cg 1.207 (0.37)<br>max-x3 1.23 (0.37) | **mojo 0.4661 (0.97)** |
| rowsum_4096 | rtx-5080 | 3.722 | chain-gemv 3.623 (1.03)<br>chain-eager 3.638 (1.02) | torch-eager 3.637 (1.02) | torch-compile 3.64 (1.02) | torch-compile-cg 3.638 (1.02) | torch-compile-ro 3.649 (1.02) |  |  |  | max-x3-cg 7.908 (0.47)<br>max-x3 7.948 (0.47) | **mojo 3.49 (1.07)** |
| softmax_rows_2048 | rtx-5080 | 0.4642 | chain-eager 0.5056 (0.92) | torch-eager 0.5293 (0.88) | torch-compile 0.4956 (0.94) | torch-compile-cg 0.4973 (0.93) | torch-compile-ro 0.5002 (0.93) |  | triton 0.6321 (0.73) | chain-fused 0.4939 (0.94) | max-x3-cg 1.217 (0.38)<br>max-x3 1.243 (0.37) | **mojo 0.4715 (0.98)** |
| softmax_rows_4096 | rtx-5080 | 3.782 | chain-eager 3.937 (0.96) | torch-eager 4.212 (0.90) | torch-compile 3.706 (1.02) | torch-compile-cg 3.742 (1.01) | torch-compile-ro 3.737 (1.01) |  | triton 4.626 (0.82) | chain-fused 3.789 (1.00) | max-x3-cg 7.983 (0.47)<br>max-x3 8.003 (0.47) | **mojo 3.569 (1.06)** |

### LLM decode / prefill / block (f32, tf32, bf16 storage)

| workload | part | Mapal ms | torch eager | torch.compile | compile + CUDA graphs | reduce-overhead | SDPA | FlashAttention-2/3 | FlashInfer | hand Triton | Liger | MAX graph (Mojo kernels) |
|---|---|---:|---|---|---|---|---|---|---|---|---|---|
| llm_blkdec_b1_l4096 | rtx-5080 | 1.015 | torch-eager 1.161 (0.87) | **torch-compile 1.092 (0.93)** | torch-compile-cg 1.094 (0.93) | torch-compile-ro 1.12 (0.91) | torch-sdpa 1.57 (0.65)<br>torch-sdpa-efficient 1.896 (0.54) |  |  |  | liger 1.933 (0.52) |  |
| llm_blkpre_t2048 | rtx-5080 | 25.14 | torch-eager 33.09 (0.76) | torch-compile 28.12 (0.89) | torch-compile-cg 28.14 (0.89) | torch-compile-ro 29.17 (0.86) | torch-sdpa-efficient 27.14 (0.93)<br>torch-sdpa 33.45 (0.75) |  |  | triton 29.46 (0.85) | **liger 26.82 (0.94)** |  |
| llm_dec_b1_l2048 | rtx-5080 | 0.2121 | torch-eager 0.3077 (0.69) | torch-compile 0.2601 (0.82) | torch-compile-cg 0.2689 (0.79) | **torch-compile-ro 0.2582 (0.82)** | torch-sdpa 0.488 (0.43)<br>torch-sdpa-efficient 0.6734 (0.31) |  |  |  | liger 0.7066 (0.30) |  |
| llm_dec_b1_l8192 | rtx-5080 | 0.2702 | torch-eager 0.4215 (0.64) | torch-compile 0.3498 (0.77) | torch-compile-cg 0.3597 (0.75) | **torch-compile-ro 0.3486 (0.78)** | torch-sdpa 1.288 (0.21)<br>torch-sdpa-efficient 1.937 (0.14) |  |  |  | liger 1.994 (0.14) |  |
| llm_dec_b32_l2048 | rtx-5080 | 0.8385 | torch-eager 2.614 (0.32) | **torch-compile 2.283 (0.37)** | torch-compile-cg 2.299 (0.36) | torch-compile-ro 2.382 (0.35) | torch-sdpa-efficient 8.022 (0.10)<br>torch-sdpa 8.826 (0.10) |  |  |  | liger 8.092 (0.10) |  |
| llm_dec_b32_l8192 | rtx-5080 | 2.652 | torch-eager 11.05 (0.24) | **torch-compile 9.768 (0.27)** | torch-compile-cg 9.792 (0.27) | torch-compile-ro 10.32 (0.26) | torch-sdpa-efficient 30.12 (0.09) |  |  |  |  |  |
| llm_dec_b8_l2048 | rtx-5080 | 0.3589 | torch-eager 0.8217 (0.44) | **torch-compile 0.6726 (0.53)** | torch-compile-cg 0.6941 (0.52) | torch-compile-ro 0.7335 (0.49) | torch-sdpa 2.391 (0.15)<br>torch-sdpa-efficient 2.423 (0.15) |  |  |  | liger 2.484 (0.14) |  |
| llm_dec_b8_l8192 | rtx-5080 | 0.8061 | torch-eager 2.81 (0.29) | torch-compile 2.509 (0.32) | **torch-compile-cg 2.488 (0.32)** | torch-compile-ro 2.604 (0.31) | torch-sdpa-efficient 8.689 (0.09)<br>torch-sdpa 8.708 (0.09) |  |  |  | liger 8.751 (0.09) |  |
| llm_pre_t2048 | rtx-5080 | 6.446 | torch-eager 13.52 (0.48) | torch-compile 8.47 (0.76) | torch-compile-cg 8.502 (0.76) | torch-compile-ro 9.488 (0.68) | torch-sdpa-efficient 7.322 (0.88)<br>torch-sdpa 13.79 (0.47) |  |  | triton 9.488 (0.68) | **liger 7.269 (0.89)** |  |
| llm_pre_t8192 | rtx-5080 | 44.26 | torch-eager 166.5 (0.27) | torch-compile 84.85 (0.52) | torch-compile-cg 84.76 (0.52) | torch-compile-ro 101.2 (0.44) | torch-sdpa-efficient 53.66 (0.82) |  |  | triton 83.81 (0.53) | **liger 52.94 (0.84)** |  |
| llm_blkpre_t2048_tf32 | rtx-5080 | 19.68 | torch-eager-tf32 24.25 (0.81) | torch-compile-tf32 18.67 (1.05) | torch-compile-cg-tf32 18.66 (1.05) | torch-compile-ro-tf32 19.62 (1.00) | torch-sdpa-tf32 23.91 (0.82) |  |  | **triton-tf32 18.12 (1.09)** | liger-tf32 19.21 (1.02) | max-cg-tf32 18.55 (1.06)<br>max-tf32 18.6 (1.06) |
| llm_pre_t2048_tf32 | rtx-5080 | 5.315 | torch-eager-tf32 10.74 (0.49) | torch-compile-tf32 6.158 (0.86) | torch-compile-cg-tf32 6.134 (0.87) | torch-compile-ro-tf32 6.431 (0.83) | torch-sdpa-tf32 10.42 (0.51) |  |  | triton-tf32 4.555 (1.17) | liger-tf32 5.992 (0.89) | **max-cg-tf32 4.501 (1.18)**<br>max-tf32 4.561 (1.17) |
| llm_blkdec_b1_l4096_bf16w | rtx-5080 | 0.584 | torch-bf16 0.655 (0.89) | **torch-bf16-compile 0.5566 (1.05)** | torch-bf16-compile-cg 0.5656 (1.03) | torch-bf16-compile-ro 0.9943 (0.59) | torch-bf16-cudnn 0.6962 (0.84)<br>torch-bf16-efficient 1.028 (0.57) | fa2-bf16 0.6434 (0.91) | flashinfer-bf16 0.7969 (0.73) |  | liger-bf16 0.6875 (0.85) | max-bf16 0.5217 ✗gate<br>max-cg-bf16 0.5235 ✗gate<br>max-bf16-np1 0.5788 (1.01)<br>max-cg-bf16-np1 0.5819 (1.00) |
| llm_blkpre_t2048_bf16w | rtx-5080 | 18.86 | torch-bf16 8.924 (2.11) | torch-bf16-compile 8.202 (2.30) | **torch-bf16-compile-cg 8.192 (2.30)** | torch-bf16-compile-ro 8.476 (2.23) | torch-bf16-cudnn 8.852 (2.13)<br>torch-bf16-efficient 9.395 (2.01) | fa2-bf16 8.89 (2.12) | flashinfer-bf16 8.897 (2.12) | triton-bf16 8.941 (2.11) | liger-bf16 8.651 (2.18) | max-cg-bf16 8.55 (2.21)<br>max-bf16 8.578 (2.20) |
| llm_dec_b1_l2048_bf16w | rtx-5080 | 0.1255 | torch-bf16 0.2113 (0.59) | torch-bf16-compile 0.1459 (0.86) | torch-bf16-compile-cg 0.1568 (0.80) | torch-bf16-compile-ro 0.2965 (0.42) | torch-bf16-cudnn 0.2791 (0.45)<br>torch-bf16-efficient 0.409 (0.31) | fa2-bf16 0.2005 (0.63) | flashinfer-bf16 0.3378 (0.37) |  | liger-bf16 0.2488 (0.50) | **max-bf16 0.1221 (1.03)**<br>max-cg-bf16 0.1222 (1.03)<br>max-bf16-np1 0.1438 (0.87)<br>max-cg-bf16-np1 0.1483 (0.85) |
| llm_dec_b1_l8192_bf16w | rtx-5080 | 0.1825 | torch-bf16 0.2321 (0.79) | torch-bf16-compile 0.1866 (0.98) | torch-bf16-compile-cg 0.1988 (0.92) | torch-bf16-compile-ro 1.026 (0.18) | torch-bf16-cudnn 0.2605 (0.70)<br>torch-bf16-efficient 0.9538 (0.19) | fa2-bf16 0.2204 (0.83) | flashinfer-bf16 0.4013 (0.45) |  | liger-bf16 0.2676 (0.68) | **max-bf16 0.1444 (1.26)**<br>max-cg-bf16 0.1465 (1.25)<br>max-bf16-np1 0.266 (0.69)<br>max-cg-bf16-np1 0.2697 (0.68) |
| llm_dec_b32_l2048_bf16w | rtx-5080 | 0.7807 | torch-bf16 0.6353 (1.23) | torch-bf16-compile 0.463 (1.69) | torch-bf16-compile-cg 0.4809 (1.62) | torch-bf16-compile-ro 7.681 (0.10) | torch-bf16-cudnn 0.5681 (1.37)<br>torch-bf16-efficient 3.848 (0.20) | fa2-bf16 0.5551 (1.41) | flashinfer-bf16 0.6406 (1.22) |  | liger-bf16 0.6893 (1.13) | **max-bf16 0.4321 (1.81)**<br>max-cg-bf16 0.4346 (1.80) |
| llm_dec_b32_l8192_bf16w | rtx-5080 | 2.602 | torch-bf16 1.87 (1.39) | torch-bf16-compile 1.492 (1.74) | torch-bf16-compile-cg 1.515 (1.72) | torch-bf16-compile-ro 29.85 (0.09) | torch-bf16-cudnn 1.519 (1.71)<br>torch-bf16-efficient 14.48 (0.18) | fa2-bf16 1.599 (1.63) | flashinfer-bf16 1.531 (1.70) |  | liger-bf16 1.921 (1.35) | **max-bf16 1.313 (1.98)**<br>max-cg-bf16 1.314 (1.98) |
| llm_dec_b8_l2048_bf16w | rtx-5080 | 0.2665 | torch-bf16 0.2844 (0.94) | torch-bf16-compile 0.2219 (1.20) | torch-bf16-compile-cg 0.2356 (1.13) | torch-bf16-compile-ro 1.93 (0.14) | torch-bf16-cudnn 0.3193 (0.83)<br>torch-bf16-efficient 1.241 (0.21) | fa2-bf16 0.2806 (0.95) | flashinfer-bf16 0.4102 (0.65) |  | liger-bf16 0.345 (0.77) | **max-bf16 0.2063 (1.29)**<br>max-cg-bf16 0.2114 (1.26) |
| llm_dec_b8_l8192_bf16w | rtx-5080 | 0.7125 | torch-bf16 0.5148 (1.38) | torch-bf16-compile 0.4944 (1.44) | torch-bf16-compile-cg 0.5063 (1.41) | torch-bf16-compile-ro 7.713 (0.09) | torch-bf16-cudnn 0.5403 (1.32)<br>torch-bf16-efficient 4.161 (0.17) | fa2-bf16 0.51 (1.40) | flashinfer-bf16 0.6324 (1.13) |  | liger-bf16 0.5755 (1.24) | **max-bf16 0.4286 (1.66)**<br>max-cg-bf16 0.4318 (1.65) |
| llm_pre_t2048_bf16w | rtx-5080 | 4.953 | torch-bf16 2.233 (2.22) | **torch-bf16-compile 1.965 (2.52)** | torch-bf16-compile-cg 1.97 (2.51) | torch-bf16-compile-ro 2.002 (2.47) | torch-bf16-cudnn 2.181 (2.27)<br>torch-bf16-efficient 2.737 (1.81) | fa2-bf16 2.221 (2.23) | flashinfer-bf16 2.236 (2.22) | triton-bf16 2.31 (2.14) | liger-bf16 2.133 (2.32) | max-cg-bf16 2.072 (2.39)<br>max-bf16 2.102 (2.36) |
| llm_blkdec_b1_l4096_bf16kv | rtx-5080 | 0.5785 | torch-bf16 0.655 (0.88) | **torch-bf16-compile 0.5566 (1.04)** | torch-bf16-compile-cg 0.5656 (1.02) | torch-bf16-compile-ro 0.9943 (0.58) | torch-bf16-cudnn 0.6962 (0.83)<br>torch-bf16-efficient 1.028 (0.56) | fa2-bf16 0.6434 (0.90) | flashinfer-bf16 0.7969 (0.73) |  | liger-bf16 0.6875 (0.84) | max-bf16 0.5213 ✗gate<br>max-cg-bf16 0.5237 ✗gate<br>max-bf16-np1 0.5813 (1.00)<br>max-cg-bf16-np1 0.5836 (0.99) |
| llm_dec_b1_l2048_bf16kv | rtx-5080 | 0.1222 | torch-bf16 0.2113 (0.58) | torch-bf16-compile 0.1459 (0.84) | torch-bf16-compile-cg 0.1568 (0.78) | torch-bf16-compile-ro 0.2965 (0.41) | torch-bf16-cudnn 0.2791 (0.44)<br>torch-bf16-efficient 0.409 (0.30) | fa2-bf16 0.2005 (0.61) | flashinfer-bf16 0.3378 (0.36) |  | liger-bf16 0.2488 (0.49) | **max-bf16 0.122 (1.00)**<br>max-cg-bf16 0.1223 (1.00)<br>max-bf16-np1 0.1442 (0.85)<br>max-cg-bf16-np1 0.1484 (0.82) |
| llm_dec_b1_l8192_bf16kv | rtx-5080 | 0.1606 | torch-bf16 0.2321 (0.69) | torch-bf16-compile 0.1866 (0.86) | torch-bf16-compile-cg 0.1988 (0.81) | torch-bf16-compile-ro 1.026 (0.16) | torch-bf16-cudnn 0.2605 (0.62)<br>torch-bf16-efficient 0.9538 (0.17) | fa2-bf16 0.2204 (0.73) | flashinfer-bf16 0.4013 (0.40) |  | liger-bf16 0.2676 (0.60) | **max-bf16 0.1427 (1.13)**<br>max-cg-bf16 0.1473 (1.09)<br>max-bf16-np1 0.2659 (0.60)<br>max-cg-bf16-np1 0.2713 (0.59) |
| llm_dec_b32_l2048_bf16kv | rtx-5080 | 0.4932 | torch-bf16 0.6353 (0.78) | torch-bf16-compile 0.463 (1.07) | torch-bf16-compile-cg 0.4809 (1.03) | torch-bf16-compile-ro 7.681 (0.06) | torch-bf16-cudnn 0.5681 (0.87)<br>torch-bf16-efficient 3.848 (0.13) | fa2-bf16 0.5551 (0.89) | flashinfer-bf16 0.6406 (0.77) |  | liger-bf16 0.6893 (0.72) | **max-bf16 0.4305 (1.15)**<br>max-cg-bf16 0.4329 (1.14) |
| llm_dec_b32_l8192_bf16kv | rtx-5080 | 1.67 | torch-bf16 1.87 (0.89) | torch-bf16-compile 1.492 (1.12) | torch-bf16-compile-cg 1.515 (1.10) | torch-bf16-compile-ro 29.85 (0.06) | torch-bf16-cudnn 1.519 (1.10)<br>torch-bf16-efficient 14.48 (0.12) | fa2-bf16 1.599 (1.04) | flashinfer-bf16 1.531 (1.09) |  | liger-bf16 1.921 (0.87) | **max-bf16 1.312 (1.27)**<br>max-cg-bf16 1.315 (1.27) |
| llm_dec_b8_l2048_bf16kv | rtx-5080 | 0.2038 | torch-bf16 0.2844 (0.72) | torch-bf16-compile 0.2219 (0.92) | torch-bf16-compile-cg 0.2356 (0.87) | torch-bf16-compile-ro 1.93 (0.11) | torch-bf16-cudnn 0.3193 (0.64)<br>torch-bf16-efficient 1.241 (0.16) | fa2-bf16 0.2806 (0.73) | flashinfer-bf16 0.4102 (0.50) |  | liger-bf16 0.345 (0.59) | **max-bf16 0.2084 (0.98)**<br>max-cg-bf16 0.2084 (0.98) |
| llm_dec_b8_l8192_bf16kv | rtx-5080 | 0.491 | torch-bf16 0.5148 (0.95) | torch-bf16-compile 0.4944 (0.99) | torch-bf16-compile-cg 0.5063 (0.97) | torch-bf16-compile-ro 7.713 (0.06) | torch-bf16-cudnn 0.5403 (0.91)<br>torch-bf16-efficient 4.161 (0.12) | fa2-bf16 0.51 (0.96) | flashinfer-bf16 0.6324 (0.78) |  | liger-bf16 0.5755 (0.85) | **max-bf16 0.4287 (1.15)**<br>max-cg-bf16 0.4316 (1.14) |
| llm_blkdec_b1_l4096_bf16 | rtx-5080 | 0.5356 | torch-bf16 0.655 (0.82) | **torch-bf16-compile 0.5566 (0.96)** | torch-bf16-compile-cg 0.5656 (0.95) | torch-bf16-compile-ro 0.9943 (0.54) | torch-bf16-cudnn 0.6962 (0.77)<br>torch-bf16-efficient 1.028 (0.52) | fa2-bf16 0.6434 (0.83) | flashinfer-bf16 0.7969 (0.67) |  | liger-bf16 0.6875 (0.78) | max-bf16 0.5212 ✗gate<br>max-cg-bf16 0.524 ✗gate<br>max-bf16-np1 0.5807 (0.92)<br>max-cg-bf16-np1 0.5854 (0.91) |
| llm_blkpre_t2048_bf16 | rtx-5080 | 9.575 |  |  |  |  |  |  |  |  |  | **max-cg-bf16 8.553 (1.12)**<br>max-bf16 8.601 (1.11) |
| llm_dec_b1_l2048_bf16 | rtx-5080 | 0.1213 | torch-bf16 0.2113 (0.57) | torch-bf16-compile 0.1459 (0.83) | torch-bf16-compile-cg 0.1568 (0.77) | torch-bf16-compile-ro 0.2965 (0.41) | torch-bf16-cudnn 0.2791 (0.43)<br>torch-bf16-efficient 0.409 (0.30) | fa2-bf16 0.2005 (0.60) | flashinfer-bf16 0.3378 (0.36) |  | liger-bf16 0.2488 (0.49) | **max-bf16 0.1209 (1.00)**<br>max-cg-bf16 0.1221 (0.99)<br>max-bf16-np1 0.1444 (0.84)<br>max-cg-bf16-np1 0.148 (0.82) |
| llm_dec_b1_l8192_bf16 | rtx-5080 | 0.16 | torch-bf16 0.2321 (0.69) | torch-bf16-compile 0.1866 (0.86) | torch-bf16-compile-cg 0.1988 (0.80) | torch-bf16-compile-ro 1.026 (0.16) | torch-bf16-cudnn 0.2605 (0.61)<br>torch-bf16-efficient 0.9538 (0.17) | fa2-bf16 0.2204 (0.73) | flashinfer-bf16 0.4013 (0.40) |  | liger-bf16 0.2676 (0.60) | **max-bf16 0.1438 (1.11)**<br>max-cg-bf16 0.1496 (1.07)<br>max-bf16-np1 0.2665 (0.60)<br>max-cg-bf16-np1 0.269 (0.59) |
| llm_dec_b32_l2048_bf16 | rtx-5080 | 0.5116 | torch-bf16 0.6353 (0.81) | torch-bf16-compile 0.463 (1.10) | torch-bf16-compile-cg 0.4809 (1.06) | torch-bf16-compile-ro 7.681 (0.07) | torch-bf16-cudnn 0.5681 (0.90)<br>torch-bf16-efficient 3.848 (0.13) | fa2-bf16 0.5551 (0.92) | flashinfer-bf16 0.6406 (0.80) |  | liger-bf16 0.6893 (0.74) | **max-bf16 0.432 (1.18)**<br>max-cg-bf16 0.4346 (1.18) |
| llm_dec_b32_l8192_bf16 | rtx-5080 | 1.668 | torch-bf16 1.87 (0.89) | torch-bf16-compile 1.492 (1.12) | torch-bf16-compile-cg 1.515 (1.10) | torch-bf16-compile-ro 29.85 (0.06) | torch-bf16-cudnn 1.519 (1.10)<br>torch-bf16-efficient 14.48 (0.12) | fa2-bf16 1.599 (1.04) | flashinfer-bf16 1.531 (1.09) |  | liger-bf16 1.921 (0.87) | **max-bf16 1.313 (1.27)**<br>max-cg-bf16 1.316 (1.27) |
| llm_dec_b8_l2048_bf16 | rtx-5080 | 0.2027 | torch-bf16 0.2844 (0.71) | torch-bf16-compile 0.2219 (0.91) | torch-bf16-compile-cg 0.2356 (0.86) | torch-bf16-compile-ro 1.93 (0.11) | torch-bf16-cudnn 0.3193 (0.63)<br>torch-bf16-efficient 1.241 (0.16) | fa2-bf16 0.2806 (0.72) | flashinfer-bf16 0.4102 (0.49) |  | liger-bf16 0.345 (0.59) | **max-bf16 0.2052 (0.99)**<br>max-cg-bf16 0.2078 (0.98) |
| llm_dec_b8_l8192_bf16 | rtx-5080 | 0.4903 | torch-bf16 0.5148 (0.95) | torch-bf16-compile 0.4944 (0.99) | torch-bf16-compile-cg 0.5063 (0.97) | torch-bf16-compile-ro 7.713 (0.06) | torch-bf16-cudnn 0.5403 (0.91)<br>torch-bf16-efficient 4.161 (0.12) | fa2-bf16 0.51 (0.96) | flashinfer-bf16 0.6324 (0.78) |  | liger-bf16 0.5755 (0.85) | **max-bf16 0.4286 (1.14)**<br>max-cg-bf16 0.4303 (1.14) |
| llm_pre_t2048_bf16 | rtx-5080 | 2.603 |  |  |  |  |  |  |  |  |  | **max-cg-bf16 2.07 (1.26)**<br>max-bf16 2.102 (1.24) |
| llm_blkdec_b1_l4096_f8w | rtx-5080 | 0.3188 |  |  |  |  |  |  |  |  |  |  |
| llm_dec_b1_l2048_f8w | rtx-5080 | 0.04153 |  |  |  |  |  |  |  |  |  |  |
| llm_dec_b1_l8192_f8w | rtx-5080 | 0.1384 |  |  |  |  |  |  |  |  |  |  |
| llm_dec_b32_l2048_f8w | rtx-5080 | 0.7667 |  |  |  |  |  |  |  |  |  |  |
| llm_dec_b32_l8192_f8w | rtx-5080 | 2.592 |  |  |  |  |  |  |  |  |  |  |
| llm_dec_b8_l2048_f8w | rtx-5080 | 0.2247 |  |  |  |  |  |  |  |  |  |  |
| llm_dec_b8_l8192_f8w | rtx-5080 | 0.6768 |  |  |  |  |  |  |  |  |  |  |

### Conv / FIR / elementwise

| workload | part | Mapal ms | vendor libs | torch eager | torch.compile | compile + CUDA graphs | reduce-overhead | hand CUDA | MAX graph (Mojo kernels) | hand Mojo |
|---|---|---:|---|---|---|---|---|---|---|---|
| conv_2048_5 | rtx-5080 | 0.01845 |  | torch-eager 0.1585 (0.12) | torch-compile 0.1706 (0.11) | torch-compile-cg 0.1783 (0.10) | torch-compile-ro 0.179 (0.10) |  | max-cg 0.0592 (0.31)<br>max 0.0844 (0.22) | **mojo 0.0458 (0.40)** |
| convmc_8_64_56_3 | rtx-5080 | 0.08009 |  | **torch-eager 0.1238 (0.65)** | torch-compile 0.1767 (0.45) | torch-compile-cg 0.1837 (0.44) | torch-compile-ro 0.1822 (0.44) |  | max-x3-cg 0.3128 (0.26)<br>max-x3 0.3272 (0.24) |  |
| ew_4096 | rtx-5080 | 0.4142 | chain-eager 0.5707 (0.73) | torch-eager 0.5732 (0.72) | torch-compile 0.2582 (1.60) | torch-compile-cg 0.2657 (1.56) | torch-compile-ro 0.2653 (1.56) | chain-fused 0.2479 (1.67) | max-cg 0.2521 (1.64)<br>max 0.2575 (1.61) | **mojo 0.2456 (1.69)** |
| ewconvew_2048_5 | rtx-5080 | 0.03012 |  | torch-eager 0.2111 (0.14) | torch-compile 0.2047 (0.15) | torch-compile-cg 0.2118 (0.14) | torch-compile-ro 0.2127 (0.14) |  | max-cg 0.0592 (0.51)<br>max 0.0665 (0.45) | **mojo 0.0465 (0.65)** |
| fir_4194304_16 | rtx-5080 | 0.01716 |  | torch-eager 0.1108 (0.15) | torch-compile 0.1232 (0.14) | torch-compile-cg 0.127 (0.14) | torch-compile-ro 0.127 (0.14) |  | max-cg 0.0488 (0.35)<br>max 0.0565 (0.30) | **mojo 0.0442 (0.39)** |
| firew_rowsum_2048x2048_16 | rtx-5080 | 0.02378 |  | torch-eager 0.1371 (0.17) | torch-compile 0.1293 (0.18) | torch-compile-cg 0.1345 (0.18) | torch-compile-ro 0.1325 (0.18) |  | max-cg 0.0542 (0.44)<br>max 0.0626 (0.38) | **mojo 0.0287 (0.83)** |
| convmc_8_64_56_3_tf32 | rtx-5080 | 0.0806 |  | **torch-eager-tf32 0.0823 (0.98)** | torch-compile-tf32 0.1131 (0.71) | torch-compile-cg-tf32 0.1161 (0.69) | torch-compile-ro-tf32 0.1142 (0.71) |  | max-cg-tf32 0.1098 (0.73)<br>max-tf32 0.153 (0.53) |  |

### Fan-in/out, loops, CPU+GPU

| workload | part | Mapal ms | vendor libs | torch eager | torch.compile | compile + CUDA graphs | reduce-overhead | MAX graph (Mojo kernels) |
|---|---|---:|---|---|---|---|---|---|
| diamond_2048 | rtx-5080 | 1.371 | **chain-lt 1.387 (0.99)**<br>chain-streams 1.403 (0.98)<br>chain-eager 1.411 (0.97)<br>chain-cutlass 1.655 (0.83) | torch-eager 1.404 (0.98) | torch-compile 1.403 (0.98) | torch-compile-cg 1.412 (0.97) | torch-compile-ro 1.425 (0.96) | max-x3-cg 3.516 (0.39)<br>max-x3 3.565 (0.38) |
| fanout_2048 | rtx-5080 | 0.9152 | **chain-streams 0.9248 (0.99)**<br>chain-eager 0.9356 (0.98) | torch-eager 0.9494 (0.96) | torch-compile 0.9574 (0.96) | torch-compile-cg 0.9583 (0.95) | torch-compile-ro 0.9614 (0.95) | max-x3-cg 2.441 (0.37)<br>max-x3 2.45 (0.37) |
| indep_2048 | rtx-5080 | 0.9408 | **chain-lt 0.9293 (1.01)**<br>chain-streams 0.9454 (1.00)<br>chain-eager 0.9504 (0.99)<br>chain-cutlass 1.107 (0.85) | torch-eager 0.9428 (1.00) | torch-compile 0.9479 (0.99) | torch-compile-cg 0.9542 (0.99) | torch-compile-ro 0.9642 (0.98) | max-x3-cg 2.419 (0.39)<br>max-x3 2.46 (0.38) |
| indep_512 | rtx-5080 | 0.04204 | **chain-streams 0.0411 (1.02)**<br>chain-lt 0.046 (0.91)<br>chain-eager 0.048 (0.88)<br>chain-cutlass 0.1026 (0.41) | torch-eager 0.0496 (0.85) | torch-compile 0.0503 (0.84) | torch-compile-cg 0.0552 (0.76) | torch-compile-ro 0.071 (0.59) | max-x3-cg 0.184 (0.23)<br>max-x3 0.1979 (0.21) |
| loop_4096 | rtx-5080 | 26.83 | **chain-lt 28.24 (0.95)**<br>chain-eager 29.83 (0.90)<br>chain-cutlass 29.98 (0.90) | torch-eager 29.45 (0.91) | torch-compile 29.42 (0.91) | torch-compile-cg 29.36 (0.91) | torch-compile-ro 29.4 (0.91) | max-x3-cg 60.66 (0.44)<br>max-x3 60.73 (0.44) |
| loopmm_1024_8 | rtx-5080 | 0.6099 |  | torch-eager 0.6348 (0.96) | **torch-compile 0.611 (1.00)** | torch-compile-cg 0.6153 (0.99) | torch-compile-ro 0.6503 (0.94) | max-x3-cg 1.278 (0.48)<br>max-x3 1.323 (0.46) |
| rt_mlp2_1024 | rtx-5080 | 2.554 |  | torch-eager 3.363 (0.76) | torch-compile 2.579 (0.99) | **torch-compile-cg 2.575 (0.99)** | torch-compile-ro 2.675 (0.95) | max-x3-cg 5.442 (0.47)<br>max-x3 5.532 (0.46) |
| rt_mlp2_2048 | rtx-5080 | 14.66 |  | torch-eager 19.41 (0.76) | torch-compile 15.75 (0.93) | **torch-compile-cg 15.74 (0.93)** | torch-compile-ro 15.81 (0.93) | max-x3-cg 36.94 (0.40)<br>max-x3 37.14 (0.39) |
| twin_2048 | rtx-5080 | 0.9259 |  | torch-eager 0.9513 (0.97) | torch-compile 0.9522 (0.97) | **torch-compile-cg 0.9475 (0.98)** | torch-compile-ro 0.9601 (0.96) | max-x3-cg 2.404 (0.39)<br>max-x3 2.442 (0.38) |

## Command

```
python3 benches/local/matrix.py --skip 'llm_kv[xn]_' \
  rtx-5080=.claude/raw-evidence/local-rtx-5080/mojo-gap-fixes-endcheck/resS/results-rtx-5080.txt@d671a479,.claude/raw-evidence/local-rtx-5080/mojo-gap-fixes-endcheck/resM/results-rtx-5080.txt@d671a479,.claude/raw-evidence/local-rtx-5080/mojo-gap-fixes-endcheck/maxS.txt@d671a479,.claude/raw-evidence/local-rtx-5080/mojo-gap-fixes-endcheck/maxM.txt@d671a479,.claude/raw-evidence/local-rtx-5080/mojo-gap-fixes-endcheck/maxM-np1.txt@d671a479,.claude/raw-evidence/local-rtx-5080/mojo-gap-fixes-endcheck/mojoS.txt@d671a479,.claude/raw-evidence/local-rtx-5080/mojo-gap-fixes-endcheck/mojoM.txt@d671a479
```

Raw results files are local (`.claude/raw-evidence/`, not in git); `matrix.json` holds every row (all fair legs, sources, the bf16 reference, the old rule's best).
