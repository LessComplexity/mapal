# Current results

Every number behind the README's charts: how the round was run, how correctness was checked, the generated headline
tables, the full model and the kernel suite. Back to the [README](../../README.md#results); the performance index:
[`docs/performance/`](README.md).

Five GPUs, all measured live post-Gap 1–3 (Hopper `stream` WGMMA, multi-stage `bf16` GEMM rings + SMEM carveout,
H100 `half-fill` split-K; 2026-12-11): an RTX 5080 at home and four rented full-power Vast.ai GPUs (350 W RTX 3090,
400 W A100 SXM4, 420–450 W RTX 4090 and 700 W H100 SXM), each timed against same-box competitors. Type against type:
the bf16 program against bf16 engines, the f32 program against engines computing in f32 (noted as not like for like),
each suite row against competitors at its own precision. No gain is claimed across precisions.

**Correctness.** Every timed program passes its value gate on every GPU before it is timed: within the stated error
bound on the default face, in any order of operations, and bit for bit with the interpreter in the development modes
([ADR-0049](../decisions/ADR-0049-correctness-is-the-flow-and-the-bound.md)). One bf16 program
(`px_llm_blkdec_b2_l16_bf16`) first read as outside its bound on the rented GPUs: the compiled result was right — bit
for bit the program with the bf16 stores its `: bf16 | f32` permits — and the gate's bound was the unsound part, so
the gate now checks a bound composed through every operation of the program
([ADR-0041](../decisions/ADR-0041-compute-precision-permission-candidate.md)). The model's generated tokens are
checked against the Hugging Face reference of the same class, run on the same box.

<!-- results-headline:start -->

**Kernel and layer suite**: programs where Mapal is faster, level or slower than the fastest competitor at the program's own precision, of the 119 timed on every GPU, both sides timed at the program boundary. Level: within the row's measured run-to-run variation or 5%, whichever is larger. No averages.

| GPU | faster | level | slower |
| --- | ---: | ---: | ---: |
| RTX 5080 | 46 | 48 | 25 |
| RTX 3090 | 34 | 34 | 51 |
| A100 | 57 | 9 | 53 |
| RTX 4090 | 50 | 29 | 40 |
| H100 | 34 | 15 | 70 |


**Llama-3.2-1B, the full model**: Mapal ÷ the fastest engine of the same class, prompts 128 / 512 / 2048 (batch 1, 128 generated tokens, medians of 5).

| GPU | class | time to first token | decode per token | at 512: Mapal vs the fastest engine |
| --- | --- | ---: | ---: | --- |
| RTX 5080 | f32 | **0.62** / **0.61** / **0.52** | **0.52** / **0.54** / **0.56** | 25.0 vs 41.0 ms (vLLM f32); 3.08 vs 5.72 ms / token (gpt-fast f32) |
| RTX 5080 | bf16 | **0.92** / 1.01 / 1.07 | 1.02 / 1.02 / 1.01 | 13.6 vs 13.5 ms (llama.cpp bf16); 3.04 vs 2.98 ms / token (gpt-fast) |
| RTX 3090 | f32 | **0.70** / **0.68** / **0.57** | **0.56** / **0.56** / **0.58** | 44.1 vs 65.2 ms (llama.cpp f32); 3.48 vs 6.23 ms / token (gpt-fast f32) |
| RTX 3090 | bf16 | 0.97 / 0.95 / 1.12 | 0.99 / 1.03 / 1.04 | 22.1 vs 23.3 ms (SGLang); 3.45 vs 3.36 ms / token (gpt-fast) |
| A100 | f32 | **0.74** / **0.53** / **0.43** | **0.74** / **0.76** / **0.75** | 37.3 vs 70.9 ms (llama.cpp f32); 3.19 vs 4.20 ms / token (gpt-fast f32) |
| A100 | bf16 | 1.49 / 2.10 / 1.91 | 1.25 / 1.28 / 1.23 | 19.3 vs 9.20 ms (gpt-fast); 3.19 vs 2.49 ms / token (gpt-fast) |
| RTX 4090 | f32 | **0.69** / **0.52** / **0.49** | **0.58** / **0.58** / **0.61** | 18.9 vs 36.4 ms (HF eager f32); 3.20 vs 5.50 ms / token (gpt-fast f32) |
| RTX 4090 | bf16 | 1.06 / 1.11 / 1.09 | 1.10 / 1.11 / 1.14 | 10.0 vs 9.04 ms (gpt-fast); 3.19 vs 2.89 ms / token (gpt-fast) |
| H100 | f32 | 0.98 / **0.73** / **0.49** | **0.72** / **0.72** / **0.85** | 21.3 vs 29.0 ms (llama.cpp f32); 1.57 vs 2.18 ms / token (gpt-fast f32) |
| H100 | bf16 | **0.88** / 1.29 / 1.49 | 1.02 / 1.09 / 1.06 | 5.23 vs 4.06 ms (gpt-fast); 1.45 vs 1.33 ms / token (gpt-fast) |

Below 1: Mapal faster; bold: faster by more than 5%. The **bf16** rows are like for like. The **f32 math** rows are not: Mapal computes in f32 on the model's bf16 weights (half the bytes per token), gpt-fast, vLLM, llama.cpp and Hugging Face in f32 on f32 weights with TF32 off (SGLang has no f32 path and TensorRT-LLM's f32 output is wrong: neither is compared); **bf16** (`fold: bf16 | f32`, bf16 KV cache) against gpt-fast, vLLM, SGLang, TensorRT-LLM, llama.cpp and Hugging Face in bf16. llama.cpp in f16 is another 16-bit format and is not compared.

<!-- results-headline:end -->

## The full model

The readable [`examples/llama.mapal`](../../examples/llama.mapal) on all five GPUs against gpt-fast, vLLM, SGLang,
TensorRT-LLM, llama.cpp and Hugging Face (eager, and static cache + `torch.compile`), in each precision class. Each
bar is Mapal's time over the fastest engine of its class on that GPU; the leader is named on the right.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../benches/results/charts/llm-bf16-dark.svg">
  <img alt="Llama-3.2-1B, bf16 class, five GPUs: Mapal's time over the fastest bf16 engine's, time to first token and decode at a 512-token prompt" src="../../benches/results/charts/llm-bf16-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../benches/results/charts/llm-f32-dark.svg">
  <img alt="Llama-3.2-1B, f32 class, five GPUs: Mapal's time over the fastest f32 engine's, time to first token and decode at a 512-token prompt" src="../../benches/results/charts/llm-f32-light.svg">
</picture>

- **bf16, like for like** (`fold: bf16 | f32`, bf16 KV cache): Mapal leads time to first token at 128 tokens on
  **H100** (**0.88×**, 2.64 vs 3.00 ms for gpt-fast), **RTX 5080** (**0.92×**, 4.55 vs 4.94 ms, and level at 512:
  1.01×, 13.6 vs 13.5 ms) and **RTX 3090** (0.97× at 128, 0.95× at 512), and is level with or within 9 % of the fastest
  engine on decode on **RTX 3090** (0.99–1.04×, #1 of 8 at 128), **RTX 5080** (1.01–1.02×, #2 of 6 at 3.02–3.23 ms/token)
  and **H100** (1.02–1.09×, 1.38–1.51 ms/token / 661–723 tok/s, beating TensorRT-LLM, vLLM and llama.cpp on 512-prompt
  E2E). Gap 1–3 (`stream` attention K/V overlap + Hopper `sm_90a` WGMMA, multi-stage `bf16` GEMM rings + SMEM carveout,
  H100 `m = 16` `HalfMma` split-K) cut `n = 2048` TTFT by 10.1 % on H100 (1.66× → 1.49×, 128/128 token agreement),
  6.3 % on A100 (2.04× → 1.91×), 4.4 % on RTX 5080 (1.12× → 1.07×) and 3.9 % on RTX 3090 (1.16× → 1.12×), and cut H100
  `m = 16` projections by 28–70 % (`pj_m16_n4096_k4096_bf16` 1.65× → 0.97×, matching cuBLASLt). Remaining gaps:
  **RTX 4090** (1.06–1.11× TTFT, 1.10–1.14× decode), **A100** (1.23–1.28× decode, 1.49–2.10× TTFT), and Hopper TMA
  pipelining for long-prompt prefill (`n = 2048`, 1.49×). Its tokens leave the bf16 reference after a near tie, as the
  bf16 engines' do among themselves; on the RTX 5080 and A100 they can vary from run to run because the tensor tile adds
  partial sums in arrival order. Peak memory 2.8–3.4 GB, level with or below llama.cpp and HF eager, against 8.8–47 GB
  for the pooled servers (vLLM, SGLang, TensorRT-LLM).
- **f32 math, not like for like** (the program as written: f32 activations on the bf16 weights, while the f32
  engines read f32 weights, twice the bytes per token): recorded for completeness, not a same-precision claim. Ahead of
  every f32 engine on all five GPUs (0.52–0.85× decode, 0.43–0.98× TTFT); generated tokens equal the Hugging Face f32
  reference's, 128 of 128, at every prompt length on every GPU. Peak GPU memory 2.8–3.5 GB, against 5.1 GB and more for
  every f32 engine.
- llama.cpp in f16 is another 16-bit format: recorded, compared with neither class. SGLang has no f32 path, and
  TensorRT-LLM's f32 build gives wrong tokens: neither is in the f32 class.

Every engine at every prompt length, the tokens and the peaks:
[`full-model.json`](../../benches/results/evidence/full-model.json); the RTX 5080 with where each side's time goes and
what is next: [`full-model.md`](../../benches/results/evidence/local-rtx-5080/full-model.md); the rented GPUs:
[`cross-arch`](../../benches/results/evidence/cross-arch/README.md#post-tier3-five-gpu-live-round-2026-12-11).

## The kernel and layer suite

GEMMs and projections, MLP chains, attention and softmax, LLM layers, convolution and FIR, fan-in / fan-out and
loops, on every GPU of the round, each program against the fastest of cuBLAS, cuBLASLt, CUTLASS, PyTorch eager and
`torch.compile` (with and without CUDA graphs), SDPA, FlashAttention-2/3, FlashInfer, hand-written Triton, Liger
and hand-written CUDA.

Both sides are timed at the program boundary: the device idle, then the host clock around the call, its dispatch
and launches inside. Each program is classed per GPU as faster, level (within its measured run-to-run variation or
5 %, whichever is larger) or slower than the fastest same-precision competitor; no average is taken. Mapal is faster
on 34 to 58 of the 119 programs per GPU, level on 10 to 46, slower on 27 to 71 (RTX 5080: 46 faster, 46 level, 27
slower; RTX 4090: 50 / 29 / 40; A100: 58 / 10 / 51; RTX 3090: 34 / 34 / 51; H100: 34 / 14 / 71). Attention and softmax
are faster on 9 / 8 / 13 / 12 / 8 of 14 programs and convolution, FIR and elementwise chains on 6 / 4 / 4 / 4 / 4 of 7
(RTX 5080 / RTX 3090 / A100 / RTX 4090 / H100). GEMM cells and projections are the main remaining gap: slower on
14 / 26 / 27 / 24 / 33 of 46 (RTX 5080 / RTX 3090 / A100 / RTX 4090 / H100). On the 25 pure bf16 rows (projections
and LLM layers), Mapal is faster / level / slower on 12/8/5 (RTX 5080), 4/8/13 (RTX 3090), 8/1/16 (A100), 11/6/8
(RTX 4090) and 7/2/16 (H100). The TF32 rows (mostly GEMMs, against cuBLAS) are slower on 8 of 13 on RTX 5080 and 11–13
of 13 on the four rented GPUs, and the bf16-weight rows on 4 to 7 of 9.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../benches/results/charts/suite-gpus-dark.svg">
  <img alt="Every program's Mapal time over the fastest same-precision competitor's, per GPU, wins and losses apart" src="../../benches/results/charts/suite-gpus-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../benches/results/charts/suite-groups-dark.svg">
  <img alt="Programs faster, level and slower by workload family and by precision class, per GPU" src="../../benches/results/charts/suite-groups-light.svg">
</picture>

<!-- results-programs:start -->

**By family and precision class**: programs faster / level / slower, per GPU.

| group | programs | RTX 5080 | RTX 3090 | A100 | RTX 4090 | H100 |
|---|---:|---:|---:|---:|---:|---:|
| GEMM cells and projections | 46 | 13 / 21 / 12 | 2 / 18 / 26 | 11 / 6 / 29 | 11 / 11 / 24 | 5 / 9 / 32 |
| MLP chains | 6 | 1 / 5 / 0 | 0 / 1 / 5 | 3 / 0 / 3 | 2 / 2 / 2 | 0 / 0 / 6 |
| Attention, softmax, long rows | 14 | 9 / 5 / 0 | 8 / 4 / 2 | 13 / 0 / 1 | 12 / 2 / 0 | 8 / 2 / 4 |
| LLM layers: decode, prefill, block | 37 | 16 / 9 / 12 | 20 / 4 / 13 | 20 / 3 / 14 | 17 / 8 / 12 | 17 / 3 / 17 |
| Conv, FIR, elementwise | 7 | 6 / 0 / 1 | 4 / 0 / 3 | 4 / 0 / 3 | 4 / 1 / 2 | 4 / 0 / 3 |
| Fan-in / fan-out, loops, CPU+GPU | 9 | 1 / 8 / 0 | 0 / 7 / 2 | 6 / 0 / 3 | 4 / 5 / 0 | 0 / 1 / 8 |
| f32 | 65 | 29 / 30 / 6 | 23 / 23 / 19 | 42 / 7 / 16 | 34 / 16 / 15 | 21 / 10 / 34 |
| TF32 | 13 | 1 / 4 / 8 | 0 / 2 / 11 | 0 / 0 / 13 | 0 / 2 / 11 | 0 / 0 / 13 |
| bf16 weights, f32 activations | 9 | 1 / 1 / 7 | 3 / 0 / 6 | 3 / 2 / 4 | 2 / 2 / 5 | 3 / 0 / 6 |
| bf16 weights and KV cache | 7 | 3 / 3 / 1 | 4 / 1 / 2 | 5 / 0 / 2 | 3 / 3 / 1 | 3 / 2 / 2 |
| bf16 storage, bf16 | f32 products | 25 | 12 / 10 / 3 | 4 / 8 / 13 | 7 / 0 / 18 | 11 / 6 / 8 | 7 / 3 / 15 |

**Every program**: Mapal's time ÷ the fastest same-precision competitor's, per GPU. Bold: faster; `≈`: level (within the row's measured variation or 5%); plain: slower. Leaders and times per row: [`matrix.md`](../../benches/results/evidence/matrix.md).

| program | family | precision | RTX 5080 | RTX 3090 | A100 | RTX 4090 | H100 |
|---|---|---|---:|---:|---:|---:|---:|
| `attn_1024_64` | attn | f32 | 0.97≈ | 0.97≈ | **0.85** | **0.80** | 0.99≈ |
| `attn_2048_128` | attn | f32 | 1.02≈ | 1.00≈ | 1.12 | **0.69** | **0.92** |
| `attn_2048_64` | attn | f32 | **0.78** | **0.66** | **0.83** | **0.58** | 0.96≈ |
| `causal_1024_256` | attn | f32 | **0.19** | **0.10** | **0.12** | **0.07** | **0.11** |
| `decode_1024_256` | attn | f32 | **0.42** | **0.38** | **0.31** | **0.34** | **0.80** |
| `gen_1024_512_256` | attn | f32 | **0.19** | **0.10** | **0.13** | **0.07** | **0.11** |
| `lsm_1_131072` | attn | f32 | **0.37** | **0.25** | **0.28** | **0.28** | **0.32** |
| `lsm_32_8192` | attn | f32 | **0.84** | **0.38** | **0.53** | **0.34** | **0.58** |
| `lsm_4_32768` | attn | f32 | **0.57** | **0.42** | **0.43** | **0.23** | **0.55** |
| `prefill_1024_512_256` | attn | f32 | **0.19** | **0.13** | **0.13** | **0.07** | **0.11** |
| `rowsum_2048` | attn | f32 | 0.97≈ | 1.04≈ | **0.73** | **0.93** | 1.11 |
| `rowsum_4096` | attn | f32 | 1.03≈ | 1.07 | **0.90** | 0.98≈ | 1.08 |
| `softmax_rows_2048` | attn | f32 | **0.95** | 0.97≈ | **0.88** | **0.88** | 1.09 |
| `softmax_rows_4096` | attn | f32 | 1.03≈ | 1.07 | **0.89** | 0.97≈ | 1.06 |
| `conv_2048_5` | conv | f32 | **0.12** | **0.26** | **0.18** | **0.18** | **0.17** |
| `convmc_8_64_56_3` | conv | f32 | **0.67** | 1.41 | 1.18 | 1.19 | 1.31 |
| `convmc_8_64_56_3_tf32` | conv | tf32 | **0.84** | 1.13 | 1.27 | 0.96≈ | 1.10 |
| `ew_4096` | conv | f32 | 1.65 | 1.67 | 1.59 | 1.66 | 1.48 |
| `ewconvew_2048_5` | conv | f32 | **0.16** | **0.31** | **0.23** | **0.19** | **0.21** |
| `fir_4194304_16` | conv | f32 | **0.16** | **0.41** | **0.28** | **0.22** | **0.24** |
| `firew_rowsum_2048x2048_16` | conv | f32 | **0.20** | **0.36** | **0.27** | **0.21** | **0.23** |
| `diamond_2048` | fan | f32 | 0.99≈ | 1.02≈ | **0.92** | 0.97≈ | 1.12 |
| `fanout_2048` | fan | f32 | 0.99≈ | 1.03≈ | **0.90** | 0.97≈ | 1.12 |
| `indep_2048` | fan | f32 | 1.01≈ | 1.03≈ | **0.92** | 0.97≈ | 1.12 |
| `indep_512` | fan | f32 | 0.97≈ | 1.17 | 1.16 | **0.84** | 1.19 |
| `loop_4096` | fan | f32 | 0.96≈ | 0.96≈ | **0.89** | **0.90** | 1.08 |
| `loopmm_1024_8` | fan | f32 | 1.00≈ | 1.08 | 1.17 | 1.03≈ | 1.08 |
| `rt_mlp2_1024` | fan | f32 | 0.99≈ | 1.01≈ | 1.22 | 1.01≈ | 1.03≈ |
| `rt_mlp2_2048` | fan | f32 | **0.93** | 0.96≈ | **0.89** | **0.89** | 1.08 |
| `twin_2048` | fan | f32 | 0.97≈ | 1.01≈ | **0.87** | **0.93** | 1.10 |
| `epi_4096` | gemm | f32 | 0.99≈ | **0.91** | **0.89** | 0.96≈ | 1.07 |
| `mm_16x2048x7168` | gemm | f32 | 0.96≈ | 0.98≈ | **0.90** | 1.09 | 1.72 |
| `pj_m128_n28672_k4096` | gemm | f32 | 1.07 | **0.87** | **0.88** | 0.99≈ | 1.01≈ |
| `pj_m128_n28672_k4096_bf16` | gemm | bf16 | 1.01≈ | 1.06 | 1.57 | 1.01≈ | 1.22 |
| `pj_m128_n28672_k4096_tf32` | gemm | tf32 | 1.08 | 1.11 | 1.40 | 1.01≈ | 1.07 |
| `pj_m128_n4096_k14336` | gemm | f32 | 1.09 | 1.05 | 1.26 | 0.96≈ | 1.13 |
| `pj_m128_n4096_k14336_bf16` | gemm | bf16 | 0.98≈ | 0.97≈ | 2.03 | 1.08 | 1.37 |
| `pj_m128_n4096_k14336_tf32` | gemm | tf32 | 1.30 | 0.99≈ | 1.63 | 1.10 | 1.76 |
| `pj_m128_n4096_k4096` | gemm | f32 | 0.99≈ | 1.15 | 1.22 | 1.17 | 1.27 |
| `pj_m128_n4096_k4096_bf16` | gemm | bf16 | 1.05≈ | 1.35 | 1.75 | 1.02≈ | 1.46 |
| `pj_m128_n4096_k4096_tf32` | gemm | tf32 | 1.48 | 1.17 | 2.01 | 1.41 | 1.58 |
| `pj_m128_n6144_k4096` | gemm | f32 | 1.07 | 1.10 | 1.45 | 1.12 | 1.16 |
| `pj_m128_n6144_k4096_bf16` | gemm | bf16 | **0.80** | 1.02≈ | 1.87 | 1.08 | 1.60 |
| `pj_m128_n6144_k4096_tf32` | gemm | tf32 | 1.38 | 1.25 | 1.84 | 1.62 | 1.69 |
| `pj_m16_n18432_k7168` | gemm | f32 | 1.01≈ | 1.01≈ | 0.96≈ | 1.03≈ | **0.83** |
| `pj_m16_n2048_k7168` | gemm | f32 | **0.67** | 1.18 | 1.02≈ | 1.44 | 1.01≈ |
| `pj_m16_n28672_k4096` | gemm | f32 | 1.02≈ | 1.01≈ | 0.99≈ | 1.02≈ | **0.89** |
| `pj_m16_n28672_k4096_bf16` | gemm | bf16 | **0.78** | 1.01≈ | 1.07 | **0.71** | 1.16 |
| `pj_m16_n4096_k14336` | gemm | f32 | **0.80** | 1.01≈ | **0.94** | **0.77** | 0.98≈ |
| `pj_m16_n4096_k14336_bf16` | gemm | bf16 | **0.56** | 1.11 | 1.07 | **0.46** | 1.07 |
| `pj_m16_n4096_k4096` | gemm | f32 | **0.66** | 1.14 | 0.96≈ | 1.33 | 1.00≈ |
| `pj_m16_n4096_k4096_bf16` | gemm | bf16 | **0.60** | 1.45 | 1.10 | **0.75** | 0.97≈ |
| `pj_m16_n6144_k4096` | gemm | f32 | 0.96≈ | 1.12 | **0.93** | **0.83** | **0.82** |
| `pj_m16_n6144_k4096_bf16` | gemm | bf16 | **0.69** | 1.13 | 1.06 | **0.69** | 1.07 |
| `pj_m1_n18432_k7168` | gemm | f32 | 0.95≈ | 1.00≈ | 1.06 | 1.15 | 1.01≈ |
| `pj_m1_n2048_k7168` | gemm | f32 | **0.80** | 1.10 | 1.11 | 1.29 | 1.07 |
| `pj_m1_n28672_k4096` | gemm | f32 | 1.03≈ | 1.01≈ | 1.05≈ | 1.16 | 1.04≈ |
| `pj_m1_n28672_k4096_bf16` | gemm | bf16 | **0.73** | 0.98≈ | 1.24 | **0.82** | 1.15 |
| `pj_m1_n4096_k14336` | gemm | f32 | 0.96≈ | 1.01≈ | 1.08 | 1.17 | 1.14 |
| `pj_m1_n4096_k14336_bf16` | gemm | bf16 | **0.53** | 1.05≈ | 1.16 | **0.53** | 1.03≈ |
| `pj_m1_n4096_k4096` | gemm | f32 | 1.26 | 1.09 | 0.97≈ | 1.30 | 1.21 |
| `pj_m1_n4096_k4096_bf16` | gemm | bf16 | **0.31** | 1.14 | **0.78** | **0.41** | **0.82** |
| `pj_m1_n6144_k4096` | gemm | f32 | 1.28 | 1.05≈ | 1.18 | 1.06 | 1.04≈ |
| `pj_m1_n6144_k4096_bf16` | gemm | bf16 | **0.35** | 0.97≈ | **0.87** | **0.34** | **0.75** |
| `pj_m2048_n28672_k4096` | gemm | f32 | 0.97≈ | 1.05≈ | **0.88** | 1.07 | 1.08 |
| `pj_m2048_n28672_k4096_bf16` | gemm | bf16 | 1.00≈ | 1.09 | 1.49 | 1.09 | 1.09 |
| `pj_m2048_n28672_k4096_tf32` | gemm | tf32 | 1.06 | 1.15 | 1.57 | 1.16 | 1.48 |
| `pj_m2048_n4096_k14336` | gemm | f32 | 1.00≈ | 1.09 | **0.90** | **0.95** | 1.13 |
| `pj_m2048_n4096_k14336_bf16` | gemm | bf16 | 0.99≈ | 1.05 | 1.72 | 1.04≈ | 1.10 |
| `pj_m2048_n4096_k14336_tf32` | gemm | tf32 | 1.02≈ | 1.19 | 1.65 | 1.16 | 1.58 |
| `pj_m2048_n4096_k4096` | gemm | f32 | 1.02≈ | 1.02≈ | **0.90** | 1.01≈ | 1.12 |
| `pj_m2048_n4096_k4096_bf16` | gemm | bf16 | 1.04≈ | 1.05≈ | 1.60 | 1.06 | 1.22 |
| `pj_m2048_n4096_k4096_tf32` | gemm | tf32 | 1.14 | 1.09 | 1.66 | 1.20 | 1.63 |
| `pj_m2048_n6144_k4096` | gemm | f32 | 1.00≈ | 1.09 | **0.85** | 0.99≈ | 1.10 |
| `pj_m2048_n6144_k4096_bf16` | gemm | bf16 | 1.03≈ | 1.07 | 1.69 | 1.12 | 1.21 |
| `pj_m2048_n6144_k4096_tf32` | gemm | tf32 | 1.14 | 1.17 | 1.75 | 1.18 | 1.62 |
| `llm_blkdec_b1_l4096` | llm | f32 | 0.95≈ | **0.87** | 1.03≈ | **0.90** | 1.10 |
| `llm_blkdec_b1_l4096_bf16` | llm | bf16 | 1.01≈ | **0.89** | 1.29 | 0.97≈ | **0.79** |
| `llm_blkdec_b1_l4096_bf16kv` | llm | bf16kv | 1.05≈ | **0.93** | 1.44 | 0.96≈ | 1.57 |
| `llm_blkdec_b1_l4096_bf16w` | llm | bf16w | 1.08 | **0.94** | 1.43 | 0.98≈ | 1.56 |
| `llm_blkpre_t2048` | llm | f32 | **0.94** | 1.02≈ | **0.73** | **0.95** | 1.09 |
| `llm_blkpre_t2048_bf16` | llm | bf16 | 1.06 | 1.11 | 1.70 | 1.26 | 1.43 |
| `llm_blkpre_t2048_bf16w` | llm | bf16w | 3.06 | 2.26 | 5.11 | 2.61 | 6.96 |
| `llm_blkpre_t2048_tf32` | llm | tf32 | 1.05 | 1.11 | 1.43 | 1.19 | 1.38 |
| `llm_dec_b1_l2048` | llm | f32 | **0.84** | **0.67** | **0.59** | **0.65** | **0.46** |
| `llm_dec_b1_l2048_bf16` | llm | bf16 | **0.82** | **0.66** | **0.52** | **0.61** | **0.42** |
| `llm_dec_b1_l2048_bf16kv` | llm | bf16kv | **0.82** | **0.65** | **0.52** | **0.61** | **0.42** |
| `llm_dec_b1_l2048_bf16w` | llm | bf16w | **0.82** | **0.64** | **0.53** | **0.62** | **0.42** |
| `llm_dec_b1_l8192` | llm | f32 | **0.81** | **0.64** | **0.48** | **0.71** | **0.36** |
| `llm_dec_b1_l8192_bf16` | llm | bf16 | **0.84** | **0.69** | **0.64** | **0.70** | **0.54** |
| `llm_dec_b1_l8192_bf16kv` | llm | bf16kv | **0.88** | **0.68** | **0.65** | **0.70** | **0.55** |
| `llm_dec_b1_l8192_bf16w` | llm | bf16w | 1.03≈ | **0.75** | **0.67** | **0.81** | **0.54** |
| `llm_dec_b32_l2048` | llm | f32 | **0.37** | **0.32** | **0.32** | **0.34** | **0.24** |
| `llm_dec_b32_l2048_bf16` | llm | bf16 | 1.03≈ | **0.80** | **0.80** | 0.98≈ | **0.92** |
| `llm_dec_b32_l2048_bf16kv` | llm | bf16kv | 1.05≈ | **0.81** | **0.88** | 0.98≈ | 0.95≈ |
| `llm_dec_b32_l2048_bf16w` | llm | bf16w | 1.64 | 1.11 | 0.99≈ | 1.40 | 1.11 |
| `llm_dec_b32_l8192` | llm | f32 | **0.29** | **0.25** | **0.26** | **0.26** | **0.21** |
| `llm_dec_b32_l8192_bf16` | llm | bf16 | 1.10 | 1.07 | 1.09 | 1.20 | 1.27 |
| `llm_dec_b32_l8192_bf16kv` | llm | bf16kv | 1.10 | 1.08 | 1.10 | 1.21 | 1.29 |
| `llm_dec_b32_l8192_bf16w` | llm | bf16w | 1.80 | 1.49 | 1.29 | 1.71 | 1.60 |
| `llm_dec_b8_l2048` | llm | f32 | **0.54** | **0.86** | **0.46** | **0.45** | **0.36** |
| `llm_dec_b8_l2048_bf16` | llm | bf16 | **0.88** | 1.21 | **0.72** | **0.75** | **0.77** |
| `llm_dec_b8_l2048_bf16kv` | llm | bf16kv | **0.93** | 1.21 | **0.73** | **0.78** | **0.71** |
| `llm_dec_b8_l2048_bf16w` | llm | bf16w | 1.25 | 1.43 | **0.76** | 0.98≈ | **0.77** |
| `llm_dec_b8_l8192` | llm | f32 | **0.34** | **0.42** | **0.33** | **0.30** | **0.26** |
| `llm_dec_b8_l8192_bf16` | llm | bf16 | 0.99≈ | 0.99≈ | **0.83** | 1.00≈ | 1.04≈ |
| `llm_dec_b8_l8192_bf16kv` | llm | bf16kv | 1.00≈ | 0.99≈ | **0.83** | 1.02≈ | 0.99≈ |
| `llm_dec_b8_l8192_bf16w` | llm | bf16w | 1.53 | 1.23 | 0.95≈ | 1.38 | 1.12 |
| `llm_pre_t2048` | llm | f32 | **0.89** | **0.92** | 1.07 | **0.91** | 1.11 |
| `llm_pre_t2048_bf16` | llm | bf16 | 1.14 | 1.17 | 1.97 | 1.27 | 1.76 |
| `llm_pre_t2048_bf16w` | llm | bf16w | 3.23 | 2.57 | 6.98 | 2.94 | 7.48 |
| `llm_pre_t2048_tf32` | llm | tf32 | 1.02≈ | 0.99≈ | 1.42 | 1.05 | 1.13 |
| `llm_pre_t8192` | llm | f32 | **0.84** | **0.89** | 1.52 | 1.10 | 1.28 |
| `mlp2_2048` | mlp | f32 | 1.02≈ | 1.07 | **0.94** | 0.98≈ | 1.11 |
| `mlp2_2048_tf32` | mlp | tf32 | 1.01≈ | 1.15 | 1.50 | 1.10 | 1.42 |
| `mlp_2048` | mlp | f32 | 0.96≈ | 1.03≈ | **0.89** | 0.96≈ | 1.10 |
| `mlp_2048_tf32` | mlp | tf32 | 1.02≈ | 1.08 | 1.68 | 1.06 | 1.47 |
| `mlp_512` | mlp | f32 | **0.85** | 1.15 | 1.08 | **0.84** | 1.13 |
| `smlp_4096_256_1024` | mlp | f32 | 1.00≈ | 1.12 | **0.79** | **0.82** | 1.09 |

<!-- results-programs:end -->

Every row, its legs and its leader: [`matrix.md`](../../benches/results/evidence/matrix.md). The rented GPUs, their
boxes and rounds: [`cross-arch`](../../benches/results/evidence/cross-arch/README.md). Earlier results (CPU against
NumPy and OpenBLAS, the October four-GPU table, plan-cost, tile efficiency):
[`docs/performance/earlier-readme-results.md`](earlier-readme-results.md). Method and history:
[`docs/performance/`](README.md).

The charts and the table above are generated. To refresh them after a run, update
[`matrix.json`](../../benches/results/evidence/matrix.json) (`benches/local/matrix.py`) and
[`full-model.json`](../../benches/results/evidence/full-model.json), then run
`python3 benches/results/charts/make_charts.py`: it redraws the charts and rewrites the tables between the
`results-headline` markers in this file.

## CPU against careful C++ and NumPy

AMD Threadripper 9970X (32 cores / 64 threads, 4.5 GHz cap), clang 23.1.5, 2026-11-28. Medians of 31 interleaved runs
(21 for the multi-threaded NumPy table), one process per run. Each cell is competitor time ÷ Mapal time (above 1: Mapal
faster) with its 95 % bootstrap interval; a side wins only when the interval excludes 1 and Mann-Whitney p < 0.05. The
C++ is written carefully (register-blocked tiles, blocked transpose, a thread pool started before the timer) and built
strict and with -ffast-math; the faster build is used. NumPy is the official wheel with OpenBLAS 0.3.34.

| workload | one thread vs C++ | one thread vs NumPy | whole machine vs C++ |
| --- | --- | --- | --- |
| FIR filter, 1M | 0.95× [0.94, 0.95] C++ faster | 6.23× [6.16, 6.24] Mapal faster | 0.94× [0.84, 1.07] no clear difference |
| conv2d 3x3, 1024² | 1.52× [1.50, 1.54] Mapal faster | 23.76× [23.53, 24.06] Mapal faster | 0.94× [0.88, 1.07] no clear difference |
| saxpy, 1M | 0.96× [0.93, 0.99] C++ faster | 2.09× [2.02, 2.14] Mapal faster | 0.95× [0.93, 0.99] C++ faster |
| sum reduction, 1M | 1.01× [0.99, 1.01] no clear difference | 4.31× [4.29, 4.35] Mapal faster | 0.44× [0.40, 0.46] C++ faster |
| transpose, 1024² | 0.80× [0.79, 0.81] C++ faster | 5.21× [4.69, 5.37] Mapal faster | 0.92× [0.82, 0.98] C++ faster |
| gather x[idx[i]], 1M | 0.81× [0.81, 0.82] C++ faster | 1.42× [1.38, 1.44] Mapal faster | 1.26× [1.17, 1.35] Mapal faster |

Whole machine against multi-threaded NumPy, each side at its better of 32 / 64 threads:

| workload | NumPy ÷ Mapal |
| --- | --- |
| matrix multiply 1024² | 1.09× [1.04, 1.16] Mapal faster |
| matrix multiply 2048² | 1.57× [1.48, 1.61] Mapal faster |
| matrix multiply 4096² | 0.62× [0.60, 0.64] NumPy faster |
| 2-layer network, width 512 | 1.25× [1.13, 1.37] Mapal faster |
| 4-layer network, width 512 | 1.33× [1.24, 1.46] Mapal faster |
| 2-layer network, width 1024 | 1.01× [0.98, 1.04] no clear difference |
| 4-layer network, width 1024 | 1.02× [0.99, 1.10] no clear difference |
| 2-layer network, width 2048 | 1.09× [1.04, 1.46] Mapal faster |
| 4-layer network, width 2048 | 1.27× [1.18, 1.33] Mapal faster |

Mapal's 64-thread sum at 1M elements is slower than its own one-thread run: an open problem. Tables, samples and
commands: [`shapes-fair.md`](../../benches/results/evidence/local-rtx-5080/cpu/shapes-fair.md),
[`numpy-mt.md`](../../benches/results/evidence/local-rtx-5080/cpu/numpy-mt.md) (data in the `.json` files beside them).
