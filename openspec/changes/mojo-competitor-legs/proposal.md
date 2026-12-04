# Mojo competitor legs (GPU + CPU)

## Why

The user asked how Mapal fares against Mojo on the existing performance suites, GPU and CPU. Mojo (1.2.0) and
MAX (26.7.0, Modular's graph compiler whose kernels are written in Mojo) are a competitor family the matrix does not
have yet.

## What changes

New competitor legs, each value-gated against Mapal's printed values and timed under the existing protocols:

| leg | where | what it is |
| --- | --- | --- |
| `max` | `benches/gpu/max_legs.py` (+ `max_llm.py`), wired into `comp_bench.py` | the workload as a MAX graph (`max.graph.ops`), compiled once by `InferenceSession`, operands shared with torch through DLPack, timed by `torch_bench.timed` (host clock at the program boundary; MAX's own synchronize inside the call) |
| `max-x3` | same | f32 rows only: every f32 matmul / conv as the 3-term TF32 split Modular's own pipelines use when they need f32 accuracy (`x_hi·w_hi + x_hi·w_lo + x_lo·w_hi`) |
| `max-bf16` | same | the rows' bf16 twins (MAX in bfloat16) |
| `mojo` | `benches/gpu/mojo/` | hand-written Mojo GPU kernels (Modular's kernel library where a Mojo programmer would call it: `linalg.matmul`) for the suite rows a Mojo programmer writes by hand |
| `mojo-1t` / `mojo-mt` | `benches/shapes/shapes_mojo.mojo`, `benches/matmul/mojo_matmul.mojo`, wired into `cpu_shapes.sh` / `cpu_matmul.sh` | the CPU suite (saxpy, sum, gather, FIR, conv2d, transpose; matmul 1024 / 2048 / 4096) written as careful Mojo (`vectorize`, `parallelize`, Modular's CPU `matmul`) |

Precision is stated per leg, never assumed: MAX runs f32 matmuls and convolutions on TF32 tensor cores with no
opt-out on sm_120 (Modular's own source: `linalg/matmul` `use_tf32=False` is SM100-only;
`pipelines/.../minimax_music3/layers/conv.py`). So the plain `max` leg on a matmul row is a TF32 leg: it is compared
with Mapal's `_tf32` rows like for like, and on f32 rows it is shown as "not like for like"; `max-x3` is the f32 leg.

## Evidence

- Kernels captured from the actual launch (CUPTI `ktrace.so` / nsys), not assumed.
- One timed session: fresh Mapal bundles at HEAD and every Mojo leg, same box, same protocol (bench lock, CPUs 0-7,
  Tctl < 85 C, 256 MB L2 flush, 5 warm-ups, 30 reps); each comparison a median ratio with a 95 % bootstrap interval and
  Mann–Whitney (`benches/local/stats.py`); no averages; winners and losers apart.
- Report: `benches/results/evidence/local-rtx-5080/mojo.md`; raw output archived, never in git.

## Not in scope

No compiler change. No README change unless the user asks.
