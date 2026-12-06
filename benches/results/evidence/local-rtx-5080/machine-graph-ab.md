# Base against now: the machine graph, the map's laws and the IR bridge change nothing a program runs

**Date:** 2026-12-05 / 06 · **Machine:** Threadripper 9970X + RTX 5080 (local) · **Arms:** *base* = `a7400eaf` built in
its own tree (`target/base-tree`); *now* = the working tree with the machine graph, the map and its laws, the CPU's
machine graph, `residence_plan` without level names and the IR → map bridge.

**Question.** Did any of it change how fast a program runs?

**Answer.** No program's emitted text changed, and no timing difference that survives a control is caused by the
change. One real effect was found on the way and explained: a program's hot loop lands 32 bytes earlier in the new
executables, and for some single-thread loops that alone is worth ±17–20 % (§4). It is an accident of layout, not
an improvement, and aligning loops to 64 bytes makes it go away in the fast direction (a candidate change, not made).

Raw output: `.claude/raw-evidence/local-rtx-5080/machine-graph-ab/` (not in git). Scripts:
`.claude/sprints/machine-graph-ab/{stage1.sh, cpu_ab_more.sh, gpu_quiet.sh, identity.py, compare_gpu.py, compare_pair.py}`.

## 1. Emitted text

`identity.py`: every committed `.mapal` file (562), both emitters, three targets — `x86-64-v3`, `native`, `rtx-5080`
(host half `x86-64-v3`): host IR + device IR less the `; mapal.` comments.

| target | same | fail to emit on both sides |
| --- | ---: | ---: |
| x86-64-v3 | 541 | 21 |
| native | 541 | 21 |
| rtx-5080 | 541 | 21 |

The 21 are syntax-test fixtures, the guide's "not there yet" programs and notes; they fail identically. Run twice:
after the first change and on the final tree. (One `native` emission differed on the first, cold run: both emitters
measured the host's dispatch cost live before a cache entry existed. It does not reproduce: 60 of 60 equal.)

## 2. What does differ: the runtime archive

`crates/mapal-rt/src` changed by two lines (`pub mod host;` and its re-export) plus the new `host.rs`, which no
compiled program calls. The archive is still not the same code: adding a module moved the compiler's inlining of a
few existing start-up functions (`Pool::new` 1,893 → 1,818 bytes, a thread-spawn closure 97 → 1,510, 10 functions
resized in all, 24 new), and the linker puts the runtime's cold code ahead of the program's, so **the program's own
functions sit 32 bytes earlier** in every new executable. By the rule of `benches/local/README.md` a runtime that
differs moves every program, so both arms were timed.

## 3. CPU

The protocol of record on each arm (`cpu_shapes.sh` 31 cycles, `cpu_numpy_mt.sh` 21 cycles), a value gate of the two arms' binaries (42 of 42 outputs equal), then the two arms' Mapal binaries interleaved in one session (ABBA; `per-task-placement`'s `ab.sh`; 201 cycles for the shapes, 101 for matmul and the networks). Ratio = base ÷ now, > 1 = now faster; a verdict only when the 95 % bootstrap interval excludes 1 and Mann–Whitney p < 0.05 (`stats.py`).

### 3.1 Which rows are compute-bound and which memory-bound

The compiler's own descriptor (`mapal_par_place`'s compute-bound flag per task, read off the emitted program):

| program | compute-bound tasks | bandwidth-bound tasks | one-lane-a-core tasks | kind |
| --- | ---: | ---: | ---: | --- |
| saxpy | 0 | 3 | 0 | memory-bound |
| reduce | 0 | 1 | 0 | memory-bound |
| transpose | 0 | 2 | 0 | memory-bound |
| gather | 0 | 2 | 0 | memory-bound |
| conv2d | 0 | 2 | 0 | memory-bound |
| fir | 1 | 1 | 0 | compute-bound |
| mm1024 | 1 | 2 | 1 | compute-bound |
| mm2048 | 1 | 2 | 1 | compute-bound |
| mm4096 | 1 | 2 | 1 | compute-bound |
| nn2512 | 2 | 3 | 2 | compute-bound |
| nn4512 | 4 | 5 | 4 | compute-bound |
| nn21024 | 2 | 3 | 2 | compute-bound |
| nn41024 | 4 | 5 | 4 | compute-bound |
| nn22048 | 2 | 3 | 2 | compute-bound |
| nn42048 | 4 | 5 | 4 | compute-bound |

### 3.2 The shapes, 1 and 64 threads

| row | kind | now 1 | base 1 | base ÷ now at 1 | now 64 | base 64 | base ÷ now at 64 |
| --- | --- | ---: | ---: | --- | ---: | ---: | --- |
| saxpy_fma | memory | 0.1099 | 0.1081 | 0.984× [0.931, 1.036] p=0.821 no clear difference (n=201) | 0.0784 | 0.0765 | 0.975× [0.891, 1.101] p=0.568 no clear difference (n=201) |
| reduce_fma | memory | 0.0335 | 0.0328 | 0.981× [0.976, 0.986] p<0.001 slower (n=201) | 0.0377 | 0.0375 | 0.994× [0.973, 1.022] p=0.966 no clear difference (n=201) |
| transpose_fma | memory | 0.6396 | 0.6240 | 0.976× [0.924, 1.065] p=0.880 no clear difference (n=201) | 0.1569 | 0.1573 | 1.002× [0.963, 1.040] p=0.865 no clear difference (n=201) |
| gather_fma | memory | 0.5746 | 0.6828 | 1.188× [1.139, 1.218] p<0.001 faster (n=201) | 0.2977 | 0.2959 | 0.994× [0.977, 1.014] p=0.789 no clear difference (n=201) |
| conv2d_fma | memory | 0.1093 | 0.1087 | 0.994× [0.945, 1.056] p=0.917 no clear difference (n=201) | 0.0724 | 0.0725 | 1.001× [0.939, 1.081] p=0.798 no clear difference (n=201) |
| fir_fma | compute | 0.9551 | 0.9565 | 1.001× [0.999, 1.003] p=0.247 no clear difference (n=201) | 0.1582 | 0.1399 | 0.884× [0.835, 1.016] p=0.075 no clear difference (n=201) |
| saxpy_conf | memory | 0.1093 | 0.1076 | 0.985× [0.938, 1.024] p=0.797 no clear difference (n=201) | 0.0797 | 0.0787 | 0.987× [0.879, 1.123] p=0.795 no clear difference (n=201) |
| reduce_conf | memory | 0.0336 | 0.0334 | 0.995× [0.984, 1.004] p=0.033 no clear difference (n=201) | 0.0378 | 0.0375 | 0.993× [0.971, 1.017] p=0.656 no clear difference (n=201) |
| transpose_conf | memory | 0.6276 | 0.6329 | 1.008× [0.931, 1.080] p=0.559 no clear difference (n=201) | 0.1546 | 0.1549 | 1.002× [0.970, 1.039] p=0.837 no clear difference (n=201) |
| gather_conf | memory | 0.5700 | 0.6831 | 1.198× [1.161, 1.234] p<0.001 faster (n=201) | 0.2938 | 0.2967 | 1.010× [0.995, 1.023] p=0.214 no clear difference (n=201) |
| conv2d_conf | memory | 0.1226 | 0.1232 | 1.005× [0.984, 1.030] p=0.463 no clear difference (n=201) | 0.0738 | 0.0747 | 1.013× [0.951, 1.083] p=0.302 no clear difference (n=201) |
| fir_conf | compute | 0.9593 | 0.9611 | 1.002× [1.000, 1.003] p=0.007 faster (n=201) | 0.1503 | 0.1518 | 1.010× [0.921, 1.120] p=0.352 no clear difference (n=201) |

verdicts: compute-bound faster: 1; compute-bound no clear difference: 3; memory-bound faster: 2; memory-bound no clear difference: 17; memory-bound slower: 1

### 3.3 Matrix multiply and networks, 32 and 64 threads

| row | kind | now 32 | base 32 | base ÷ now at 32 | now 64 | base 64 | base ÷ now at 64 |
| --- | --- | ---: | ---: | --- | ---: | ---: | --- |
| mm1024 | compute | 0.6010 | 0.5916 | 0.984× [0.954, 1.036] p=0.873 no clear difference (n=101) | 0.5857 | 0.5787 | 0.988× [0.963, 1.019] p=0.699 no clear difference (n=101) |
| mm2048 | compute | 2.9462 | 2.9324 | 0.995× [0.985, 1.007] p=0.911 no clear difference (n=101) | 2.8882 | 2.8828 | 0.998× [0.992, 1.006] p=0.967 no clear difference (n=101) |
| mm4096 | compute | 21.5749 | 21.5252 | 0.998× [0.992, 1.004] p=0.462 no clear difference (n=101) | 21.4163 | 21.5299 | 1.005× [0.999, 1.010] p=0.052 no clear difference (n=101) |
| nn2512 | compute | 0.2936 | 0.2892 | 0.985× [0.958, 1.014] p=0.304 no clear difference (n=101) | 0.2850 | 0.2881 | 1.011× [0.990, 1.033] p=0.384 no clear difference (n=101) |
| nn4512 | compute | 0.5053 | 0.4957 | 0.981× [0.962, 1.015] p=0.518 no clear difference (n=101) | 0.5084 | 0.5098 | 1.003× [0.985, 1.017] p=0.810 no clear difference (n=101) |
| nn21024 | compute | 1.1528 | 1.1538 | 1.001× [0.974, 1.018] p=0.405 no clear difference (n=101) | 1.1320 | 1.1348 | 1.002× [0.985, 1.019] p=0.659 no clear difference (n=101) |
| nn41024 | compute | 2.3945 | 2.3749 | 0.992× [0.983, 1.008] p=0.510 no clear difference (n=101) | 2.4176 | 2.4119 | 0.998× [0.983, 1.010] p=0.715 no clear difference (n=101) |
| nn22048 | compute | 5.2421 | 5.2289 | 0.997× [0.991, 1.003] p=0.320 no clear difference (n=101) | 5.2360 | 5.2144 | 0.996× [0.989, 1.005] p=0.327 no clear difference (n=101) |
| nn42048 | compute | 9.7726 | 9.7729 | 1.000× [0.996, 1.004] p=0.871 no clear difference (n=101) | 9.7907 | 9.7748 | 0.998× [0.994, 1.004] p=0.746 no clear difference (n=101) |

verdicts: compute-bound no clear difference: 18

### 3.4 Process start

Whole-process time of the smallest program (`reduce_fma`, 64 lanes), 300 interleaved runs an arm: now 6908 µs, base 6876 µs, base ÷ now 0.995× [0.988, 1.005] p=0.937 no clear difference.

### 3.5 Against the other languages, now

ms, median of n interleaved runs (one process per run). Ratio = competitor ÷ Mapal (> 1 = Mapal faster),
[95 % bootstrap interval], Mann–Whitney p; a verdict only when the interval excludes 1 and p < 0.05.

| workload | mapal-conf-1t | mapal-fma-1t | mapal-conf-par | mapal-fma-par | cpp-1t | cpp-fast-1t | cpp-mt | cpp-fast-mt | numpy-1t | mojo-1t | mojo-mt | 1 thread vs C++ | 1 thread vs NumPy | 1 thread vs Mojo | whole machine vs C++ | whole machine vs Mojo |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FIR filter, 1M | 0.9603 | 0.9542 | 0.1351 | 0.1671 | 0.9360 | 0.9362 | 0.2610 | 0.2745 | 6.0143 | 0.9439 | 0.4496 | 0.98× [0.98, 0.98] p<0.001 slower | 6.30× [6.28, 6.32] p<0.001 faster | 0.99× [0.99, 0.99] p<0.001 slower | 1.93× [1.50, 2.10] p<0.001 faster | 3.33× [2.53, 4.21] p<0.001 faster |
| conv2d 3x3, 1024² | 0.1209 | 0.1004 | 0.0675 | 0.0713 | 0.1637 | 0.1632 | 0.2258 | 0.2425 | 2.5880 | 0.1566 | 0.3971 | 1.62× [1.57, 1.72] p<0.001 faster | 25.78× [24.98, 27.24] p<0.001 faster | 1.56× [1.51, 1.65] p<0.001 faster | 2.42× [2.12, 2.61] p<0.001 faster | 2.32× [2.03, 2.51] p<0.001 faster |
| saxpy, 1M | 0.1180 | 0.1110 | 0.0747 | 0.0438 | 0.1238 | 0.1108 | 0.2632 | 0.2673 | 0.2451 | 0.1124 | 0.4230 | 1.00× [0.97, 1.03] p=0.647 no clear difference | 2.21× [2.14, 2.33] p<0.001 faster | 1.01× [0.99, 1.06] p=0.082 no clear difference | 2.53× [2.03, 2.75] p<0.001 faster | 2.57× [2.07, 2.80] p<0.001 faster |
| sum reduction, 1M | 0.0327 | 0.0323 | 0.0369 | 0.0363 | 0.4624 | 0.0334 | 0.1827 | 0.1655 | 0.1479 | 0.0295 | 0.3552 | 1.03× [1.02, 1.05] p<0.001 faster | 4.57× [4.52, 4.63] p<0.001 faster | 0.91× [0.91, 0.93] p<0.001 slower | 0.92× [0.90, 0.94] p<0.001 slower | 0.81× [0.80, 0.83] p<0.001 slower |
| transpose, 1024² | 0.7352 | 0.7297 | 0.1443 | 0.1366 | 0.9308 | 0.9338 | 0.2702 | 0.2805 | 5.2705 | 0.7571 | 0.5072 | 1.28× [1.26, 1.30] p<0.001 faster | 7.22× [6.97, 8.22] p<0.001 faster | 1.04× [1.03, 1.06] p<0.001 faster | 1.98× [1.87, 2.18] p<0.001 faster | 3.71× [3.12, 4.07] p<0.001 faster |
| gather x[idx[i]], 1M | 0.5293 | 0.5190 | 0.2922 | 0.2748 | 0.5196 | 0.5089 | 0.3706 | 0.3494 | 0.9546 | 0.4224 | 0.5872 | 0.98× [0.97, 1.01] p=0.013 no clear difference | 1.84× [1.69, 1.94] p<0.001 faster | 0.81× [0.81, 0.82] p<0.001 slower | 1.27× [1.19, 1.41] p<0.001 faster | 1.54× [1.51, 1.61] p<0.001 faster |

| workload | Mapal 32 | Mapal 64 | NumPy 32 | NumPy 64 | Mojo 32 | Mojo 32 pinned | Mojo 64 | NumPy ÷ Mapal | Mojo ÷ Mapal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| matrix multiply 1024² | 0.637 | 0.590 | 0.874 | 2.429 | 0.829 | 0.290 | 1.008 | 1.48× [1.34, 1.53] p<0.001 faster (Mapal 64, NumPy 32 threads) | 0.49× [0.45, 0.51] p<0.001 slower (Mojo 32 threads, pinned) |
| matrix multiply 2048² | 3.013 | 2.838 | 5.779 | 6.915 | 4.370 | 2.012 | 4.824 | 2.04× [1.94, 2.16] p<0.001 faster (Mapal 64, NumPy 32 threads) | 0.71× [0.70, 0.73] p<0.001 slower (Mojo 32 threads, pinned) |
| matrix multiply 4096² | 21.282 | 21.323 | 34.770 | 31.761 | 30.139 | 17.283 | 25.988 | 1.49× [1.31, 1.74] p<0.001 faster (Mapal 32, NumPy 64 threads) | 0.81× [0.80, 0.82] p<0.001 slower (Mojo 32 threads, pinned) |
| 2-layer network, width 512 | 0.279 | 0.303 | 0.489 | 0.458 | 0.676 | 0.142 | 1.102 | 1.64× [1.57, 1.74] p<0.001 faster (Mapal 32, NumPy 64 threads) | 0.51× [0.47, 0.60] p<0.001 slower (Mojo 32 threads, pinned) |
| 4-layer network, width 512 | 0.546 | 0.532 | 1.011 | 0.988 | 1.446 | 0.265 | 2.253 | 1.86× [1.67, 2.05] p<0.001 faster (Mapal 64, NumPy 64 threads) | 0.50× [0.48, 0.52] p<0.001 slower (Mojo 32 threads, pinned) |
| 2-layer network, width 1024 | 1.336 | 1.245 | 1.594 | 5.001 | 1.763 | 0.575 | 2.011 | 1.28× [1.19, 1.45] p<0.001 faster (Mapal 64, NumPy 32 threads) | 0.46× [0.44, 0.51] p<0.001 slower (Mojo 32 threads, pinned) |
| 4-layer network, width 1024 | 2.448 | 2.482 | 3.551 | 11.270 | 2.864 | 1.313 | 4.175 | 1.45× [1.22, 1.51] p<0.001 faster (Mapal 32, NumPy 32 threads) | 0.54× [0.51, 0.55] p<0.001 slower (Mojo 32 threads, pinned) |
| 2-layer network, width 2048 | 5.359 | 5.144 | 10.462 | 10.607 | 9.902 | 4.756 | 10.196 | 2.03× [1.47, 2.09] p<0.001 faster (Mapal 64, NumPy 32 threads) | 0.92× [0.91, 0.94] p<0.001 slower (Mojo 32 threads, pinned) |
| 4-layer network, width 2048 | 9.808 | 9.663 | 21.341 | 22.369 | 20.953 | 10.055 | 21.277 | 2.21× [2.16, 2.24] p<0.001 faster (Mapal 64, NumPy 32 threads) | 1.04× [1.03, 1.05] p<0.001 faster (Mojo 32 threads, pinned) |

The competitors' code did not change between the two protocol runs; comparing their legs across the runs gives the run-to-run null of this protocol: faster: 3; no clear difference: 82; slower: 2 (of 87 legs) — about the 5 % the test's level allows.

## 4. The single-thread gather row: 17–20 % from where the code lands

In §3.2 gather at one thread is 1.19× / 1.20× faster in the new binary on both float faces, in every run, minimum included — with identical program code. Cause, shown by moving the code: each arm's program relinked against its own runtime with and without 32 bytes of padding ahead of the program's code (`.text.unlikely`), the four variants interleaved on one pinned core, 101 cycles.

| variant | runtime | program code at (mod 64) | gather fma ms | gather conf ms | sum fma ms |
| --- | --- | ---: | ---: | ---: | ---: |
| base | base | 48 | 0.6217 | 0.6214 | 0.0329 |
| base-pad | base | 16 | 0.5192 | 0.5190 | 0.0328 |
| now | now | 16 | 0.5252 | 0.5209 | 0.0329 |
| now-pad | now | 48 | 0.6213 | 0.6222 | 0.0329 |

The time follows the address, not the runtime: the padded base equals now, the padded now equals base. (The sum row's 2 % of §3.2 does not reproduce here: all four equal.)

With the compiler asked to align loops (`-falign-loops=64`) all four variants are fast; aligning functions alone (`-falign-functions=64`) changes nothing:

| variant | plain ms | `-falign-loops=64` ms | `-falign-functions=64` ms |
| --- | ---: | ---: | ---: |
| base | 0.6217 | 0.5212 | 0.6233 |
| base-pad | 0.5192 | 0.5206 | 0.5231 |
| now | 0.5252 | 0.5207 | 0.5214 |
| now-pad | 0.6213 | 0.5225 | 0.6228 |

**What this is and is not.** It is evidence that this row's published single-thread number depends on link layout by a fifth, and that loop alignment is a property the emission does not control. It is not a change made here: aligning loops is a codegen change and needs its own evidence pass (intent, realized, breadth: code size, the other shapes, the device's host code).

## 5. GPU (RTX 5080)

Bundles bS (the 41-stem suite bundle with two GEMM cells: 43 timed programs) and bM (model scale: 96), built per arm from one shared bundle cache — the same host objects and PTX on both arms, each linked with its arm's runtime. Mapal's legs only (`TORCH=0`), `PROBE_REPS=30`, `model_scale_run.sh`, passes in the order base, now, now, base.

### 5.1 bS, quiet machine (the passes of record)

```
## bundle bS: 43 programs timed on all four runs

verdicts, base ÷ now (faster = now faster):
  compute  faster               4
  compute  no clear difference  25
  compute  slower               1
  memory   faster               1
  memory   no clear difference  9
  other    no clear difference  3
the same statistic between two runs of ONE arm (2 per program: base2 ÷ base1, now2 ÷ now1):
  no clear difference  86
ratio base ÷ now over the programs: min 0.850  median 1.000  max 1.130
|ratio − 1| between runs of one arm: median 0.001  90th 0.046  max 0.277
```

### 5.2 bS, first run — disturbed (builds ran beside it: load 48, Tctl 77 °C before the fourth pass)

```
## bundle bS: 43 programs timed on all four runs

verdicts, base ÷ now (faster = now faster):
  compute  faster               8
  compute  no clear difference  20
  compute  slower               2
  memory   faster               6
  memory   no clear difference  3
  memory   slower               1
  other    faster               3
the same statistic between two runs of ONE arm (2 per program: base2 ÷ base1, now2 ÷ now1):
  faster               17
  no clear difference  43
  slower               26
ratio base ÷ now over the programs: min 0.749  median 1.011  max 1.330
|ratio − 1| between runs of one arm: median 0.018  90th 0.157  max 0.749
```

### 5.3 bM — its first two passes ran beside builds (70 min each against 47 for the last two)

```
## bundle bM: 96 programs timed on all four runs

verdicts, base ÷ now (faster = now faster):
  compute  faster               17
  compute  no clear difference  73
  compute  slower               6
the same statistic between two runs of ONE arm (2 per program: base2 ÷ base1, now2 ÷ now1):
  faster               10
  no clear difference  48
  slower               134
ratio base ÷ now over the programs: min 0.773  median 1.001  max 1.200
|ratio − 1| between runs of one arm: median 0.016  90th 0.219  max 0.318
```

### 5.4 Reading

- **Quiet machine, bS (§5.1).** Two passes of one arm never differ (86 of 86 comparisons null, median 0.1 %), so the
  comparison between the arms can be trusted: 37 of 43 programs show no difference, and the median ratio is 1.000.
  Of the six with a verdict, four are within 2 % (`pt_loop_4096` 1.001, `pt_rt_mlp2_1024` 0.997, `pt_loopmm_1024_8`
  1.011, `pt_mlp_512` 1.018). Two programs under 0.1 ms are faster in the new binary: `pt_attn_2048_64` 81.2 → 72.8 µs
  (1.116 [1.095, 1.123], repeats within 0.4 %) and `pt_pj_m16_n2048_k7168` 39.6 → 35.1 µs (1.130 [1.070, 1.180]).
  Both are host-bound at that size, the device code is the same PTX, and the host code is the same object placed
  32 bytes earlier: the effect of §4 is the likely cause. That was not tested on these two by padding, so it stays a
  likely cause, not a shown one.
- **Nine programs under 0.1 ms are not steady even on a quiet machine**: one arm's two passes differ by 5–28 %
  (`pt_lsm_*`, `pt_fir_4194304_16`, `pt_conv_2048_5`, `pt_pj_m16_n2048_k7168`, …). In the first, disturbed run two of
  them looked like steady 23–33 % gains; the quiet run shows the same binary moving that much by itself.
- **The first run (§5.2) and the model-scale bundle (§5.3) are not evidence for or against the change.** Builds ran
  beside them (the IR bridge was being built: load average up to 48, 77 °C before one pass; the first two model-scale
  passes took 70 minutes each against 47 for the last two). Their same-arm controls fail: 43 of 86 and 144 of 192
  comparisons of one binary with itself "differ". Their medians (1.011 and 1.001) agree with the quiet run; their
  per-program verdicts mean nothing. The model-scale bundle was not re-run quietly (three hours): its programs have
  the same emitted text on both arms (§1) and run 1 ms and more, where the quiet bS run shows no difference above
  1.1 %.
- **Competitor legs were not re-timed.** `matrix.py` takes each competitor leg from the newest results file that
  timed it, and a leg does not depend on Mapal's commit; Mapal's legs did not move, so the published GPU matrix
  stands. The CPU protocols re-time every competitor leg in the same session (§3.5).
