# Mojo — Mapal against Mojo 1.2 and MAX 26.7 on the RTX 5080 and the Threadripper (2026-11-29)

Mapal at `d671a479` (compiler unchanged; this step adds competitor legs). RTX 5080 (sm_120, 84 SMs, 64 MiB L2, 16 GB),
driver 620.73.04, CUDA 13.5; Threadripper 9970X (32 cores / 64 threads, clocks capped at 4.5 GHz). Mojo 1.2.0 and MAX
26.7.0 (`modular` from PyPI) in `~/.cache/mapal/venv-mojo` beside torch 2.11.0+cu130 (the competitor venv is untouched).
One timed session per machine side, the protocols of record (`docs/sessions/2026-11-28-honest-results-split-archmap-ci.md`):

| side | command | what is timed |
| --- | --- | --- |
| GPU, Mapal + every existing leg | `PROBE_REPS=30 model_scale_run.sh` over the suite bundle then the model-scale bundle (built at HEAD), 30 reps, bench lock, CPUs 0-7 idle and pinned, Tctl < 85 C | Mapal: 30 processes a program (raised from 5 so intervals are tight); every torch / Triton / Liger / FA2 / FlashInfer / cuBLAS / CUTLASS / hand-CUDA leg re-timed |
| GPU, Mojo legs | `comp_run.sh` (same lock and machine protocol, `TORCH_PY` = the Mojo venv): `COMP_LEGS=max,max-cg,max-x3,max-x3-cg,max-bf16,max-cg-bf16`, then `MAX_LLM_NPART=1` on the b1 decode rows, then `MOJO_LEGS=all` | 30 reps a leg, each after the 256 MB L2 flush, host clock at the program boundary (`torch_bench.timed`; hand Mojo: the same in its own process) |
| CPU | `CYCLES=31 cpu_shapes.sh`, `CYCLES=21 cpu_numpy_mt.sh` (PYTHON: NumPy 2.5.5, OpenBLAS 0.3.34, as published) | one process per sample, legs interleaved |

Statistics: per row the ratio of medians, its 95 % bootstrap interval and the Mann–Whitney p (`stats.py`); a side is
faster only when the interval excludes 1 and p < 0.05. No averages. Tables: [`mojo/mojo-gpu.md`](mojo/mojo-gpu.md)
(every GPU row), [`mojo/matrix.md`](mojo/matrix.md) (this session's matrix with every leg, Mojo included),
[`mojo/cpu-shapes.md`](mojo/cpu-shapes.md), [`mojo/cpu-numpy-mt.md`](mojo/cpu-numpy-mt.md). Raw output:
`.claude/raw-evidence/local-rtx-5080/mojo-competitor-legs/` (not in git, not yet archived to a release).

## Legs added

| leg | where | what it is |
| --- | --- | --- |
| `max`, `max-cg` | `benches/gpu/max_legs.py`, `max_llm.py` via `comp_bench.py` | the workload as a MAX graph (`max.graph.ops`, MAX's own fusion and kernel dispatch), compiled once; `-cg`: captured once and replayed as a device graph (MAX's low-overhead form, as torch's compile-cg). Routes MAX offers are autotuned at setup: conv as MAX's naive kernel, cuDNN or a shifted-slice sum MAX fuses into one kernel; attention unfused or `flash_attention_gpu` |
| `max-x3`, `max-x3-cg` | same | f32 rows: every matmul as Modular's own f32-accuracy pattern (`hi = bf16(x)`, three TF32 products — their `minimax_music3/layers/conv.py`) |
| `max-bf16`, `max-cg-bf16` | same | the rows' bf16 form (bf16 throughout, as torch_bench's bf16 mode) |
| `max-*-np1` | `MAX_LLM_NPART=1` | the b1 decode rows with MAX's split-K decode attention forced to one partition (as shipped, its combine is wrong on `blkdec_b1_l4096`, below) |
| `mojo` | `benches/gpu/mojo/*.mojo`, `mojo_bench.py` | hand-written Mojo GPU programs: elementwise, FIR / conv / stencil, long-row softmax, the step loops as a Mojo host loop (no Python), and Modular's `linalg.matmul` where a Mojo programmer calls it (bf16 projections, TF32); IEEE-f32 products (attention, rowsum, softmax rows, the cells) through cuBLAS from Mojo (`linalg`'s vendor route; Mojo has no IEEE-f32 tensor GEMM on sm_120) |
| `mojo-cublas`, `mojo-tf32` | same | the `_tf32` rows' products on cuBLAS TF32 from Mojo; the cells on Modular's own TF32 kernels |
| `mojo-1t`, `mojo-mt` | `benches/shapes/shapes_mojo.mojo`, `cpu_shapes.sh` | the CPU shapes in Mojo: `vectorize` at the native width, register-blocked FIR / conv2d, blocked transpose, `parallelize` over a pool started before the timer |
| `mojo-32`, `mojo-32p`, `mojo-64` | `benches/matmul/mojo_matmul.mojo`, `benches/nn/nn_mojo.mojo`, `cpu_numpy_mt.sh` | Modular's CPU `matmul` (`linalg`) at 32 / 64 tasks; `32p`: the Mojo runtime's one-worker-per-physical-core mode (`MODULAR_ENABLE_AFFINITY=1`); the networks' elementwise steps fused |

Tooling: `matrix.py` takes a comp leg's precision from its printed `prec=` (the realized one) and knows the families
`max` / `mojo`; a bf16-storage row with bf16 legs of its own also keeps its twins' (the published matrix rebuilds
byte-identical, 634 / 634 rows). `mojo_report.py` is a view over matrix.py's rows that adds the interval and the test.

## Precision: what MAX and Mojo actually compute here

Decided per row from the CUPTI-captured kernels, their PTX, Modular's dispatch source and a numeric check, printed as
`prec=`:

- **MAX and `linalg.matmul` run f32 matmuls (M > 1) and f32 attention on TF32 tensor cores, with no opt-out on this
  GPU** (`multistage_gemm*_float32`, `mha_depth128_float32`: `mma.sync … tf32`; `use_tf32=False` exists for the SM100
  dispatch only). Their plain f32 legs are TF32 legs: like for like with Mapal's `_tf32` rows, never with its f32 rows.
  M = 1 products run f32 GEMV / GEVM kernels (`fma.rn.f32`).
- The f32 rows' like-for-like MAX leg is `max-x3`. The LLM layer has no f32-accurate MAX form: its attention is TF32
  in every MAX route, so the f32 layer rows (`f32-proj+tf32-attn`) have **no like-for-like MAX leg**; the `_f8w` rows
  have none either (MAX's fp8 matmuls are W8A8, no f8-weight / f32-activation path).
- TF32 legs on the `_tf32` MLP rows miss the suite's 1e-3 gate (4.1e-3 / 4.5e-3), as Triton and `torch.compile` TF32 did;
  `mojo-cublas` passes. Why is not established: cuBLAS's nvjet kernels on these rows truncate operands too
  ([`mojo-gaps.md`](mojo-gaps.md), measurement corrections).

## Value gates (against Mapal's printed values, torch_bench's tolerances; every Mapal program passed its own gate)

| file | timed lines | within | outside | failed |
| --- | ---: | ---: | ---: | ---: |
| MAX, suite bundle | 154 | 122 | 32: 28 TF32 legs on f32 rows (expected, not like for like), 4 on the `_tf32` MLP rows | 0 |
| MAX, model-scale bundle | 276 | 266 | 10: every MAX leg of `llm_blkdec_b1_l4096` and its bf16 twins as shipped (maxdev 0.11–0.13) | 0 |
| MAX, one decode partition (`-np1`) | 30 | 30 | 0 | 0 |
| hand Mojo, both bundles | 59 | 57 | 2: `mojo` (linalg TF32) on the `_tf32` MLP rows | 0 |
| CPU shapes, Mojo legs | 6 shapes × 2 | all | 0 (byte-equal) | 0 |
| CPU matmul / networks, Mojo legs | 9 × 3 | all | 0 (matmul exact, networks ≤ 8.6e-6) | 0 |

**A MAX correctness finding:** MAX 26.7's split-K decode attention gives wrong values on the batch-1 4096-row block
decode (`blkdec_b1_l4096`, its `_bf16`, `_bf16kv`, `_bf16w`: 0.11–0.13 relative to the output's rms, in eager and graph
form). Forcing one partition (`-np1`) is within the gate on every row; those rows' MAX times are the `-np1` legs.

## GPU results — Mapal against the fastest Mojo leg of each row

127 rows; 110 have a like-for-like Mojo leg (17 have none: the 10 f32 LLM-layer rows and the 7 `_f8w` rows).
Mapal ÷ Mojo, below 1 = Mapal faster. Counts by the interval + Mann–Whitney rule; Mapal 30 runs, each leg 30 reps.

| family | rows with a leg | Mapal faster | no clear difference | Mapal slower |
| --- | ---: | ---: | ---: | ---: |
| GEMM cells and projections | 45 + 2 cells | 36 | 1 | 8 (+ `mm_4096x4096x4096` 1.10, no interval) |
| MLP chains | 6 | 4 | 0 | 2 |
| Attention, softmax, long rows | 14 | 3 | 1 | 10 |
| LLM layers (bf16 / bf16kv / bf16w / tf32) | 27 | 3 | 3 | 21 |
| Conv, FIR, elementwise | 7 | 3 | 0 | 4 |
| Fan-in / fan-out, loops | 9 | 9 | 0 | 0 |

The two GEMM cells are timed by `tile_bench` (the same boundary, no per-run samples): `mm_16x2048x7168` 0.081 vs 0.082
ms, `mm_4096x4096x4096` 3.85 vs 3.49 ms (cuBLAS called from Mojo, faster than the suite's own cuBLAS leg's 3.70: a
different cuBLASLt configuration with a 32 MiB workspace).

### Where Mojo is faster, and why

| rows | Mapal ÷ Mojo [95 %] | the Mojo leg | what the evidence shows |
| --- | --- | --- | --- |
| step loops: `decode_1024_256`, `causal_1024_256`, `prefill_1024_512_256`, `gen_1024_512_256` | 1.42 [1.42, 1.42], 1.57 [1.57, 1.58], 1.56 [1.55, 1.57], 1.56 [1.54, 1.60] | hand Mojo: the host loop in Mojo, 2 kernels a step (`steps_kv`, `steps_attend`; `steps_combine` runs once, after the loop) | Mapal launches 4 kernels a step on decode and 7 on causal / prefill / generate (`launches=4098` / `7170`); 8.4 vs 5.9 µs a decode step. Causes: [`mojo-gaps.md`](mojo-gaps.md) (K/V on one SM, attention as 2–5 dependent kernels, host issue at 7 launches). These rows' published wins (0.30×) were against a PyTorch Python loop; against a loop with no Python, Mapal is slower |
| 1-channel stencils: `conv_2048_5`, `ewconvew_2048_5`, `firew_rowsum_2048x2048_16`, `fir_4194304_16` | 1.48, 1.73, 1.77, 1.06 | hand Mojo: register-blocked stencil kernels | Mapal's conv kernel (`mapal_tile_*`) folds the 25 taps in a rolled loop, one output a thread, the weight re-loaded each tap: 2 FMA in its PTX, 2 global loads per FMA (0.5 FMA / load); Mojo's kernel: 403 FMA against 27 global + 16 shared loads (~9 FMA / load). On the CPU Mapal unrolls the taps with the weights in registers (1.5× careful C++ and Mojo); on the GPU it does not. At equal L2 state (Mapal's inputs were L2-warm, Mojo's flushed) the kernel gaps are 3.5–4.4× ([`mojo-gaps.md`](mojo-gaps.md)) |
| long-row softmax `lsm_32_8192`, `lsm_4_32768` | 1.24, 1.17 | hand Mojo: two kernels (scores, normalize) | not traced on the Mapal side this round (Mapal: 3 launches) |
| attention `attn_1024_64`, `attn_2048_128`; `rowsum_4096`, `softmax_rows_4096` | 1.05, 1.10; 1.12, 1.11 | cuBLAS IEEE f32 (SIMT sgemm) from Mojo + a Mojo row kernel | Mapal's own f32 product against cuBLAS's SIMT tile; the Mojo side is mostly cuBLAS time |
| TF32 projections and MLPs (9 rows) | 1.01–1.25 | `mojo-cublas`: cuBLAS TF32 from Mojo | the known TF32 gap (the published matrix: TF32 rows slower on 10 of 13); by kernel up to 1.47× (the Mojo leg's timing adds 12–30 µs over its kernel); Modular's own TF32 kernels are not the faster form here; on the tenth TF32 projection (`m128_n6144_k4096_tf32`) Mapal is faster (0.88) |
| LLM bf16-class rows (19 of 25 slower) | 1.01–1.34 on `_bf16` / `_bf16kv`; 1.02–2.51 on `_bf16w` | MAX graph bf16 (`-cg` mostly): `gemv_split_k_bfloat16`, `multistage_gemm_*_bfloat16`, `mha_decoding_depth128_bfloat16` | `_bf16w` is Mapal's f32 math on bf16 weights against bf16 throughout (the matrix's fairness rule pairs them); like for like (`_bf16`, `_bf16kv`) MAX leads most at batch 32 (1.09–1.24) and on prefill (1.12–1.34) |
| `llm_pre_t2048_tf32`, `llm_blkpre_t2048_tf32` | 1.17, 1.15 | MAX TF32 (`-cg`) | |

### Where Mapal is faster

| rows | Mapal ÷ Mojo | the Mojo leg | note |
| --- | --- | --- | --- |
| f32 GEMMs, MLPs, fan / loops, `convmc_8_64_56_3` (29 rows) | 0.20–0.48 | `max-x3(-cg)`: MAX's f32-accurate 3 × TF32 | **a win against MAX's f32 path, not against Mojo calling cuBLAS**: a Mojo programmer can call cuBLAS f32 (as the hand leg does for attention), which is the suite's cuBLAS / cuBLASLt legs — against the fastest non-Mojo leg of these rows Mapal is within 5 % on 19, faster on 7 and slower on 3 (0.60–1.10, this session's matrix) |
| f32 projections at M = 1 (6 rows) | 0.29–0.93 | MAX f32 GEMV (`max-cg`) | real f32 on both sides |
| bf16 projections (16 rows) | 0.42–1.02 | Modular's `linalg.matmul` bf16 (`gevm_kernel`, `multistage_gemm_split_k`) or MAX bf16 | Mapal faster on 14: most at M ≤ 16 (0.42–0.77), 0.88–0.99 at M = 2048; level on `m2048_n6144_k4096_bf16`; MAX 1.02× faster on `m128_n28672_k4096_bf16` |
| `ew_4096` | 0.33 | hand Mojo elementwise | **not a kernel comparison**: the program's operands are closed functions of the index and Mapal folds them into the kernel (0 global loads in its PTX); every competitor reads 2 stored operands |
| `lsm_1_131072`, `rowsum_2048`, `softmax_rows_2048`, `convmc_8_64_56_3_tf32`, 3 LLM b1 bf16 decode rows | 0.73–0.99 | hand Mojo / MAX (cuDNN TF32 for convmc) | |

### What the Mojo legs change in this session's suite table

The matrix's own rule (level = within the row's null or 5 %), the 127 rows, every leg of the same session:

| competitors | Mapal faster | level | slower | no leg |
| --- | ---: | ---: | ---: | ---: |
| every existing leg (torch, Triton, Liger, FA2, FlashInfer, cuBLAS, CUTLASS, hand CUDA) | 45 | 40 | 35 | 7 |
| + the Mojo / MAX legs | 27 | 41 | 52 | 7 |

A Mojo leg is the fastest competitor on 47 rows. 23 rows change verdict: to slower — `attn_1024_64`, `attn_2048_128`,
the four step loops, `conv_2048_5`, `ewconvew_2048_5`, `fir_4194304_16`, `firew_rowsum_2048x2048_16`, `lsm_32_8192`,
`lsm_4_32768`, `mlp_2048_tf32`, `mlp2_2048_tf32`, `mm_4096x4096x4096`, `llm_dec_b1_l2048_bf16w`,
`llm_dec_b1_l8192_bf16w`; to level — `attn_2048_64`, `softmax_rows_2048`, `llm_dec_b1_l2048_bf16`, `_bf16kv`,
`llm_dec_b1_l8192_bf16`, `_bf16kv`. (Built as matrix.py over this session's files with and without the Mojo results;
the with-Mojo matrix is [`mojo/matrix.md`](mojo/matrix.md).) The published matrix is not changed by this step.

## CPU results

### Shapes (31 interleaved runs; Mojo ÷ Mapal, above 1 = Mapal faster)

| workload | 1 thread: Mojo ÷ Mapal | whole machine: Mojo ÷ Mapal | note |
| --- | --- | --- | --- |
| FIR filter, 1M | 0.96× [0.95, 0.96] Mojo faster | 1.35× [1.22, 1.56] Mapal faster | |
| conv2d 3×3, 1024² | 1.49× [1.45, 1.52] Mapal faster | 1.07× [1.00, 1.11] no clear difference | Mojo ≈ careful C++ (0.163 vs 0.165 ms); Mapal's 1.5× lead is unexplained (no perf counters here) |
| saxpy, 1M | 0.96× [0.93, 1.00] Mojo faster | 0.99× [0.90, 1.05] no clear difference | |
| sum, 1M | 0.89× [0.89, 0.89] Mojo faster | 0.38× [0.35, 0.43] Mojo faster | whole machine: Mojo's one-thread sum (0.030 ms) against Mapal's 64-thread build (0.078 ms) — the open problem that Mapal's threaded sum is slower than its one-thread sum |
| transpose, 1024² | 0.68× [0.66, 0.72] Mojo faster | 1.46× [1.25, 1.61] Mapal faster | |
| gather, 1M | 1.03× [0.96, 1.11] no clear difference | 1.72× [1.61, 1.82] Mapal faster | |

Whole machine = each side's faster of its one-thread and threaded builds (C++'s rule).

### Matrix multiply and networks, whole machine (21 runs; each side at its better thread setting)

| workload | Mapal | Mojo (setting) | NumPy | Mojo ÷ Mapal | NumPy ÷ Mapal |
| --- | ---: | ---: | ---: | --- | --- |
| matmul 1024² | 0.829 | 0.293 (32 pinned) | 0.861 | 0.35× [0.33, 0.37] Mojo faster | 1.04× no clear difference |
| matmul 2048² | 3.688 | 2.031 (32 pinned) | 4.589 | 0.55× [0.54, 0.58] Mojo faster | 1.24× Mapal faster |
| matmul 4096² | 35.547 | 17.370 (32 pinned) | 22.773 | 0.49× [0.48, 0.50] Mojo faster | 0.64× NumPy faster |
| 2-layer network, 512 | 0.394 | 0.141 | 0.453 | 0.36× Mojo faster | 1.15× Mapal faster |
| 4-layer network, 512 | 0.741 | 0.265 | 0.924 | 0.36× Mojo faster | 1.25× Mapal faster |
| 2-layer network, 1024 | 1.547 | 0.581 | 1.576 | 0.38× Mojo faster | 1.02× no clear difference |
| 4-layer network, 1024 | 3.171 | 1.317 | 3.115 | 0.42× Mojo faster | 0.98× no clear difference |
| 2-layer network, 2048 | 7.379 | 4.763 | 8.823 | 0.65× Mojo faster | 1.20× Mapal faster |
| 4-layer network, 2048 | 14.845 | 10.111 | 15.638 | 0.68× Mojo faster | 1.05× Mapal faster |

ms, medians. Modular's CPU matmul reaches ~8.5 TFLOP/s at 2048² (Mapal 4.7, OpenBLAS 3.7), close to the cores' FMA
peak (~9.2 TFLOP/s: 32 cores × 64 f32 FLOP a cycle at 4.5 GHz). Its best setting is the Mojo runtime's
one-worker-per-core mode; at its plain 32 / 64-task settings its median is still below Mapal's on every workload, by
1.09× (2048²) to 1.92× (2-layer network, 512). Boundary: Mojo and NumPy time a call after
3 warm-up calls in their process; Mapal times its first call after its pool starts (favours the competitors).

## Open (each a Mapal compiler item, not done here)

Diagnosed in [`mojo-gaps.md`](mojo-gaps.md): twelve root causes across the classes, each with where in the pipeline it
was lost and the generic direction. The first list, kept as written before the diagnosis:

1. **GPU stencils:** register-block the GPU fold over a small constant window (the CPU path already does) —
   `conv`, `ewconvew`, `firew`, `fir` (Mojo 1.06–1.77× faster).
2. **Step loops:** 4 launches a step against Mojo's 3, and the per-step launch cost (8.4 vs 5.9 µs a decode step);
   trace both sides' kernels per step before deciding what to merge.
3. **CPU matmul:** Modular's kernel at ~90 % of the FMA peak against Mapal's ~50 % at 2048² — the packing / micro-kernel
   and the 4096² k-blocking already open in `cpu-analysis.md` §4.
4. **CPU sum on the whole machine** (already open): the 64-thread build slower than one thread.
5. Not run: a Mojo leg calling cuBLAS f32 on the f32 GEMM / MLP / fan rows (it would time cuBLAS, which the matrix
   already has); kernel traces of the Mapal side of the long-row softmax rows.
