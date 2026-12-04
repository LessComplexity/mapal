# Mapal vs Mojo / MAX — RTX 5080 (one session)

Ratio = Mapal ÷ the fastest Mojo leg at the row's precision (below 1: Mapal faster), ratio of medians, [95 % bootstrap interval], Mann–Whitney p (Mapal: 30 probe runs; a leg: 30 reps). A side is faster only when the interval excludes 1 and p < 0.05. "suite rule" = the published suite's verdict on the same ratio (level: within the row's measured null or 5 %). "best other" = the fastest non-Mojo leg of the same session at the row's precision. No averages.

## Mapal faster: 61 rows

| row | prec | Mapal | fastest Mojo leg | leg | Mapal ÷ Mojo [95 %] | p | suite rule | best other (leg) | Mapal ÷ other |
| --- | --- | ---: | --- | ---: | --- | ---: | --- | --- | ---: |
| rowsum_2048 | f32 | 0.4523 | mojo | 0.4661 | 0.97 [0.97, 0.97] | p<0.001 | even | 0.468 (chain-eager) | 0.97 |
| softmax_rows_2048 | f32 | 0.4642 | mojo | 0.4715 | 0.98 [0.98, 0.99] | p<0.001 | even | 0.4939 (chain-fused) | 0.94 |
| conv_2048_5 | f32 | 0.01845 | mojo | 0.0458 | 0.40 [0.40, 0.41] | p<0.001 | win | 0.1585 (torch-eager) | 0.12 |
| convmc_8_64_56_3 | f32 | 0.08009 | max-x3-cg | 0.3128 | 0.26 [0.25, 0.26] | p<0.001 | win | 0.1238 (torch-eager) | 0.65 |
| convmc_8_64_56_3_tf32 | tf32 | 0.0806 | max-cg-tf32 | 0.1098 | 0.73 [0.73, 0.75] | p<0.001 | win | 0.0823 (torch-eager-tf32) | 0.98 |
| ewconvew_2048_5 | f32 | 0.03012 | mojo | 0.0465 | 0.65 [0.64, 0.68] | p<0.001 | win | 0.2047 (torch-compile) | 0.15 |
| fir_4194304_16 | f32 | 0.01716 | mojo | 0.0442 | 0.39 [0.38, 0.41] | p<0.001 | win | 0.1108 (torch-eager) | 0.15 |
| firew_rowsum_2048x2048_16 | f32 | 0.02378 | mojo | 0.0287 | 0.83 [0.82, 0.88] | p<0.001 | win | 0.1293 (torch-compile) | 0.18 |
| diamond_2048 | f32 | 1.371 | max-x3-cg | 3.516 | 0.39 [0.39, 0.39] | p<0.001 | win | 1.387 (chain-lt) | 0.99 |
| fanout_2048 | f32 | 0.9152 | max-x3-cg | 2.441 | 0.37 [0.37, 0.38] | p<0.001 | win | 0.9248 (chain-streams) | 0.99 |
| indep_2048 | f32 | 0.9408 | max-x3-cg | 2.419 | 0.39 [0.39, 0.39] | p<0.001 | win | 0.9293 (chain-lt) | 1.01 |
| indep_512 | f32 | 0.04204 | max-x3-cg | 0.184 | 0.23 [0.21, 0.23] | p<0.001 | win | 0.0411 (chain-streams) | 1.02 |
| loop_4096 | f32 | 26.83 | max-x3-cg | 60.66 | 0.44 [0.44, 0.44] | p<0.001 | win | 28.24 (chain-lt) | 0.95 |
| loopmm_1024_8 | f32 | 0.6099 | max-x3-cg | 1.278 | 0.48 [0.47, 0.48] | p<0.001 | win | 0.611 (torch-compile) | 1.00 |
| rt_mlp2_1024 | f32 | 2.554 | max-x3-cg | 5.442 | 0.47 [0.47, 0.47] | p<0.001 | win | 2.575 (torch-compile-cg) | 0.99 |
| rt_mlp2_2048 | f32 | 14.66 | max-x3-cg | 36.94 | 0.40 [0.40, 0.40] | p<0.001 | win | 15.74 (torch-compile-cg) | 0.93 |
| twin_2048 | f32 | 0.9259 | max-x3-cg | 2.404 | 0.39 [0.38, 0.39] | p<0.001 | win | 0.9475 (torch-compile-cg) | 0.98 |
| epi_4096 | f32 | 3.528 | max-x3-cg | 8.043 | 0.44 [0.44, 0.44] | p<0.001 | win | 3.585 (chain-lt) | 0.98 |
| pj_m128_n28672_k4096 | f32 | 0.7998 | max-x3-cg | 1.898 | 0.42 [0.42, 0.42] | p<0.001 | win | 0.7547 (lt) | 1.06 |
| pj_m128_n4096_k14336 | f32 | 0.4444 | max-x3-cg | 1.152 | 0.39 [0.38, 0.39] | p<0.001 | win | 0.4044 (lt-fresh) | 1.10 |
| pj_m128_n4096_k14336_bf16 | bf16 | 0.171 | mojo | 0.2414 | 0.71 [0.70, 0.71] | p<0.001 | win | 0.1769 (lt-bf16) | 0.97 |
| pj_m128_n4096_k4096 | f32 | 0.139 | max-x3-cg | 0.3465 | 0.40 [0.40, 0.41] | p<0.001 | win | 0.1385 (lt-fresh) | 1.00 |
| pj_m128_n4096_k4096_bf16 | bf16 | 0.06297 | max-cg-bf16 | 0.0806 | 0.78 [0.78, 0.80] | p<0.001 | win | 0.0607 (torch-bf16) | 1.04 |
| pj_m128_n6144_k4096 | f32 | 0.1947 | max-x3-cg | 0.5923 | 0.33 [0.33, 0.33] | p<0.001 | win | 0.183 (lt-fresh) | 1.06 |
| pj_m128_n6144_k4096_bf16 | bf16 | 0.0741 | max-cg-bf16 | 0.1138 | 0.65 [0.64, 0.67] | p<0.001 | win | 0.0746 (lt-bf16) | 0.99 |
| pj_m128_n6144_k4096_tf32 | tf32 | 0.182 | mojo-cublas | 0.2036 | 0.89 [0.89, 0.90] | p<0.001 | win | 0.1315 (lt-tf32-fresh) | 1.38 |
| pj_m16_n18432_k7168 | f32 | 0.5973 | max-x3-cg | 1.24 | 0.48 [0.48, 0.48] | p<0.001 | win | 0.5913 (lt-fresh) | 1.01 |
| pj_m16_n2048_k7168 | f32 | 0.03449 | max-x3-cg | 0.1578 | 0.22 [0.22, 0.22] | p<0.001 | win | 0.0521 (lt-fresh) | 0.66 |
| pj_m16_n28672_k4096 | f32 | 0.5371 | max-x3-cg | 1.112 | 0.48 [0.48, 0.48] | p<0.001 | win | 0.5295 (lt-fresh) | 1.01 |
| pj_m16_n28672_k4096_bf16 | bf16 | 0.2218 | max-cg-bf16 | 0.2897 | 0.77 [0.76, 0.77] | p<0.001 | win | 0.2832 (lt-bf16) | 0.78 |
| pj_m16_n4096_k14336 | f32 | 0.2352 | max-x3-cg | 0.696 | 0.34 [0.34, 0.34] | p<0.001 | win | 0.2915 (torch-compile) | 0.81 |
| pj_m16_n4096_k14336_bf16 | bf16 | 0.08763 | mojo | 0.1798 | 0.49 [0.48, 0.49] | p<0.001 | win | 0.1559 (torch-bf16-compile) | 0.56 |
| pj_m16_n4096_k4096 | f32 | 0.04085 | max-x3-cg | 0.1749 | 0.23 [0.22, 0.24] | p<0.001 | win | 0.0594 (lt-fresh) | 0.69 |
| pj_m16_n4096_k4096_bf16 | bf16 | 0.03658 | mojo | 0.0503 | 0.73 [0.72, 0.75] | p<0.001 | win | 0.0582 (lt-bf16) | 0.63 |
| pj_m16_n6144_k4096 | f32 | 0.08619 | max-x3-cg | 0.3169 | 0.27 [0.27, 0.28] | p<0.001 | win | 0.0916 (lt-fresh) | 0.94 |
| pj_m16_n6144_k4096_bf16 | bf16 | 0.05423 | mojo | 0.0869 | 0.62 [0.61, 0.64] | p<0.001 | win | 0.0678 (lt-bf16) | 0.80 |
| pj_m1_n18432_k7168 | f32 | 0.5834 | max-cg | 0.6278 | 0.93 [0.93, 0.93] | p<0.001 | win | 0.6152 (lt-fresh) | 0.95 |
| pj_m1_n2048_k7168 | f32 | 0.02418 | max-cg | 0.089 | 0.27 [0.26, 0.28] | p<0.001 | win | 0.0302 (lt-fresh) | 0.80 |
| pj_m1_n28672_k4096 | f32 | 0.5194 | max-cg | 0.5587 | 0.93 [0.93, 0.93] | p<0.001 | win | 0.507 (lt-fresh) | 1.02 |
| pj_m1_n28672_k4096_bf16 | bf16 | 0.2101 | mojo | 0.2828 | 0.74 [0.74, 0.75] | p<0.001 | win | 0.282 (lt-bf16) | 0.74 |
| pj_m1_n4096_k14336 | f32 | 0.2261 | max-cg | 0.3012 | 0.75 [0.73, 0.76] | p<0.001 | win | 0.2344 (lt-fresh) | 0.96 |
| pj_m1_n4096_k14336_bf16 | bf16 | 0.07695 | mojo | 0.1467 | 0.52 [0.52, 0.54] | p<0.001 | win | 0.1441 (lt-bf16) | 0.53 |
| pj_m1_n4096_k4096 | f32 | 0.02811 | max-cg | 0.0968 | 0.29 [0.28, 0.31] | p<0.001 | win | 0.0242 (lt-fresh) | 1.16 |
| pj_m1_n4096_k4096_bf16 | bf16 | 0.02334 | mojo | 0.0493 | 0.47 [0.44, 0.50] | p<0.001 | win | 0.0507 (lt-bf16) | 0.46 |
| pj_m1_n6144_k4096 | f32 | 0.06745 | max-cg | 0.144 | 0.47 [0.46, 0.48] | p<0.001 | win | 0.0538 (lt-fresh) | 1.25 |
| pj_m1_n6144_k4096_bf16 | bf16 | 0.02429 | mojo | 0.0698 | 0.35 [0.33, 0.36] | p<0.001 | win | 0.0683 (lt-bf16) | 0.36 |
| pj_m2048_n28672_k4096 | f32 | 11.81 | max-x3-cg | 27.69 | 0.43 [0.43, 0.43] | p<0.001 | win | 12.29 (lt-fresh) | 0.96 |
| pj_m2048_n28672_k4096_bf16 | bf16 | 3.986 | max-cg-bf16 | 3.992 | 1.00 [1.00, 1.00] | p<0.001 | even | 4.042 (torch-bf16-compile) | 0.99 |
| pj_m2048_n4096_k14336 | f32 | 6.413 | max-x3-cg | 13.36 | 0.48 [0.48, 0.48] | p<0.001 | win | 6.428 (lt-fresh) | 1.00 |
| pj_m2048_n4096_k14336_bf16 | bf16 | 2.104 | mojo | 2.245 | 0.94 [0.94, 0.94] | p<0.001 | win | 2.027 (lt-bf16) | 1.04 |
| pj_m2048_n4096_k4096 | f32 | 1.825 | max-x3-cg | 3.944 | 0.46 [0.46, 0.46] | p<0.001 | win | 1.793 (lt-fresh) | 1.02 |
| pj_m2048_n4096_k4096_bf16 | bf16 | 0.6457 | mojo | 0.6543 | 0.99 [0.99, 0.99] | p<0.001 | even | 0.6 (lt-bf16) | 1.08 |
| pj_m2048_n6144_k4096 | f32 | 2.643 | max-x3-cg | 5.66 | 0.47 [0.47, 0.47] | p<0.001 | win | 2.646 (lt-fresh) | 1.00 |
| llm_blkdec_b1_l4096_bf16 | bf16 | 0.5356 | max-bf16-np1 | 0.5807 | 0.92 [0.92, 0.92] | p<0.001 | win | 0.5566 (torch-bf16-compile) | 0.96 |
| llm_blkdec_b1_l4096_bf16kv | bf16kv | 0.5785 | max-bf16-np1 | 0.5813 | 1.00 [0.99, 1.00] | p<0.001 | even | 0.5566 (torch-bf16-compile) | 1.04 |
| llm_dec_b8_l2048_bf16 | bf16 | 0.2027 | max-bf16 | 0.2052 | 0.99 [0.98, 0.99] | p<0.001 | even | 0.2219 (torch-bf16-compile) | 0.91 |
| llm_dec_b8_l2048_bf16kv | bf16kv | 0.2038 | max-bf16 | 0.2084 | 0.98 [0.97, 0.99] | p<0.001 | even | 0.2219 (torch-bf16-compile) | 0.92 |
| mlp2_2048 | f32 | 1.817 | max-x3-cg | 4.723 | 0.38 [0.38, 0.39] | p<0.001 | win | 1.778 (chain-lt2) | 1.02 |
| mlp_2048 | f32 | 0.8779 | max-x3-cg | 2.363 | 0.37 [0.37, 0.37] | p<0.001 | win | 0.922 (chain-lt) | 0.95 |
| mlp_512 | f32 | 0.03843 | max-x3-cg | 0.188 | 0.20 [0.20, 0.21] | p<0.001 | win | 0.0453 (chain-lt) | 0.85 |
| smlp_4096_256_1024 | f32 | 0.1584 | max-x3-cg | 0.406 | 0.39 [0.39, 0.39] | p<0.001 | win | 0.1577 (chain-lt) | 1.00 |

## No clear difference: 4 rows

| row | prec | Mapal | fastest Mojo leg | leg | Mapal ÷ Mojo [95 %] | p | suite rule | best other (leg) | Mapal ÷ other |
| --- | --- | ---: | --- | ---: | --- | ---: | --- | --- | ---: |
| attn_2048_64 | f32 | 0.0727 | mojo | 0.0735 | 0.99 [0.98, 1.01] | 0.003 | even | 0.0937 (torch-compile-ro) | 0.78 |
| lsm_1_131072 | f32 | 0.01671 | mojo | 0.0191 | 0.87 [0.86, 1.10] | 0.657 | win | 0.0425 (torch-eager) | 0.39 |
| llm_dec_b1_l2048_bf16 | bf16 | 0.1213 | max-bf16 | 0.1209 | 1.00 [1.00, 1.00] | 0.034 | even | 0.1459 (torch-bf16-compile) | 0.83 |
| llm_dec_b1_l2048_bf16kv | bf16kv | 0.1222 | max-bf16 | 0.122 | 1.00 [0.99, 1.01] | 0.391 | even | 0.1459 (torch-bf16-compile) | 0.84 |

## Mapal slower: 43 rows

| row | prec | Mapal | fastest Mojo leg | leg | Mapal ÷ Mojo [95 %] | p | suite rule | best other (leg) | Mapal ÷ other |
| --- | --- | ---: | --- | ---: | --- | ---: | --- | --- | ---: |
| attn_1024_64 | f32 | 0.03388 | mojo | 0.0325 | 1.04 [1.03, 1.09] | p<0.001 | even | 0.0368 (chain-fused) | 0.92 |
| attn_2048_128 | f32 | 0.115 | mojo | 0.1036 | 1.11 [1.10, 1.12] | p<0.001 | loss | 0.1201 (torch-sdpa-compile) | 0.96 |
| causal_1024_256 | f32 | 8.506 | mojo | 8.079 | 1.05 [1.05, 1.06] | p<0.001 | loss | 47.4 (torch-compile-cg) | 0.18 |
| decode_1024_256 | f32 | 6.882 | mojo | 6.157 | 1.12 [1.11, 1.12] | p<0.001 | loss | 16.33 (chain-cache) | 0.42 |
| gen_1024_512_256 | f32 | 4.358 | mojo | 4.303 | 1.01 [1.00, 1.03] | 0.004 | even | 24.29 (torch-compile-ro) | 0.18 |
| lsm_32_8192 | f32 | 0.01625 | mojo | 0.0129 | 1.26 [1.23, 1.65] | p<0.001 | loss | 0.0197 (torch-sdpa) | 0.82 |
| lsm_4_32768 | f32 | 0.01465 | mojo | 0.0125 | 1.17 [1.13, 1.59] | p<0.001 | loss | 0.0246 (torch-sdpa) | 0.60 |
| prefill_1024_512_256 | f32 | 4.374 | mojo | 4.304 | 1.02 [1.01, 1.02] | p<0.001 | even | 23.77 (torch-compile-ro) | 0.18 |
| rowsum_4096 | f32 | 3.722 | mojo | 3.49 | 1.07 [1.06, 1.07] | p<0.001 | loss | 3.623 (chain-gemv) | 1.03 |
| softmax_rows_4096 | f32 | 3.782 | mojo | 3.569 | 1.06 [1.05, 1.06] | p<0.001 | loss | 3.706 (torch-compile) | 1.02 |
| ew_4096 | f32 | 0.4142 | mojo | 0.2456 | 1.69 [1.68, 1.69] | p<0.001 | loss | 0.2479 (chain-fused) | 1.67 |
| pj_m128_n28672_k4096_bf16 | bf16 | 0.3423 | max-cg-bf16 | 0.3361 | 1.02 [1.01, 1.03] | p<0.001 | even | 0.3361 (torch-bf16) | 1.02 |
| pj_m128_n28672_k4096_tf32 | tf32 | 0.6969 | mojo-cublas | 0.6237 | 1.12 [1.12, 1.12] | p<0.001 | loss | 0.5938 (lt-tf32-fresh) | 1.17 |
| pj_m128_n4096_k14336_tf32 | tf32 | 0.4054 | mojo-cublas | 0.3216 | 1.26 [1.26, 1.26] | p<0.001 | loss | 0.3137 (lt-tf32-fresh) | 1.29 |
| pj_m128_n4096_k4096_tf32 | tf32 | 0.1359 | mojo-cublas | 0.1148 | 1.18 [1.18, 1.19] | p<0.001 | loss | 0.089 (cublas-tf32-fresh) | 1.53 |
| pj_m2048_n28672_k4096_tf32 | tf32 | 8.505 | mojo-cublas | 8.066 | 1.05 [1.05, 1.06] | p<0.001 | loss | 8.063 (lt-tf32-fresh) | 1.05 |
| pj_m2048_n4096_k14336_tf32 | tf32 | 4.357 | mojo-cublas | 4.088 | 1.07 [1.05, 1.07] | p<0.001 | loss | 4.26 (lt-tf32-fresh) | 1.02 |
| pj_m2048_n4096_k4096_tf32 | tf32 | 1.329 | mojo-cublas | 1.177 | 1.13 [1.13, 1.13] | p<0.001 | loss | 1.164 (lt-tf32-fresh) | 1.14 |
| pj_m2048_n6144_k4096_bf16 | bf16 | 0.9381 | max-cg-bf16 | 0.9336 | 1.00 [1.00, 1.01] | p<0.001 | even | 0.8845 (lt-bf16) | 1.06 |
| pj_m2048_n6144_k4096_tf32 | tf32 | 2.019 | mojo-cublas | 1.751 | 1.15 [1.15, 1.16] | p<0.001 | loss | 1.764 (lt-tf32-fresh) | 1.14 |
| llm_blkdec_b1_l4096_bf16w | bf16w | 0.584 | max-bf16-np1 | 0.5788 | 1.01 [1.01, 1.01] | p<0.001 | even | 0.5566 (torch-bf16-compile) | 1.05 |
| llm_blkpre_t2048_bf16 | bf16 | 9.575 | max-cg-bf16 | 8.553 | 1.12 [1.12, 1.12] | p<0.001 | loss | — (—) |  |
| llm_blkpre_t2048_bf16w | bf16w | 18.86 | max-cg-bf16 | 8.55 | 2.21 [2.20, 2.21] | p<0.001 | loss | 8.192 (torch-bf16-compile-cg) | 2.30 |
| llm_blkpre_t2048_tf32 | tf32 | 19.68 | max-cg-tf32 | 18.55 | 1.06 [1.06, 1.06] | p<0.001 | loss | 18.12 (triton-tf32) | 1.09 |
| llm_dec_b1_l2048_bf16w | bf16w | 0.1255 | max-bf16 | 0.1221 | 1.03 [1.01, 1.04] | p<0.001 | even | 0.1459 (torch-bf16-compile) | 0.86 |
| llm_dec_b1_l8192_bf16 | bf16 | 0.16 | max-bf16 | 0.1438 | 1.11 [1.11, 1.12] | p<0.001 | loss | 0.1866 (torch-bf16-compile) | 0.86 |
| llm_dec_b1_l8192_bf16kv | bf16kv | 0.1606 | max-bf16 | 0.1427 | 1.13 [1.12, 1.13] | p<0.001 | loss | 0.1866 (torch-bf16-compile) | 0.86 |
| llm_dec_b1_l8192_bf16w | bf16w | 0.1825 | max-bf16 | 0.1444 | 1.26 [1.25, 1.27] | p<0.001 | loss | 0.1866 (torch-bf16-compile) | 0.98 |
| llm_dec_b32_l2048_bf16 | bf16 | 0.5116 | max-bf16 | 0.432 | 1.18 [1.18, 1.19] | p<0.001 | loss | 0.463 (torch-bf16-compile) | 1.10 |
| llm_dec_b32_l2048_bf16kv | bf16kv | 0.4932 | max-bf16 | 0.4305 | 1.15 [1.14, 1.15] | p<0.001 | loss | 0.463 (torch-bf16-compile) | 1.07 |
| llm_dec_b32_l2048_bf16w | bf16w | 0.7807 | max-bf16 | 0.4321 | 1.81 [1.80, 1.81] | p<0.001 | loss | 0.463 (torch-bf16-compile) | 1.69 |
| llm_dec_b32_l8192_bf16 | bf16 | 1.668 | max-bf16 | 1.313 | 1.27 [1.27, 1.27] | p<0.001 | loss | 1.492 (torch-bf16-compile) | 1.12 |
| llm_dec_b32_l8192_bf16kv | bf16kv | 1.67 | max-bf16 | 1.312 | 1.27 [1.27, 1.27] | p<0.001 | loss | 1.492 (torch-bf16-compile) | 1.12 |
| llm_dec_b32_l8192_bf16w | bf16w | 2.602 | max-bf16 | 1.313 | 1.98 [1.98, 1.98] | p<0.001 | loss | 1.492 (torch-bf16-compile) | 1.74 |
| llm_dec_b8_l2048_bf16w | bf16w | 0.2665 | max-bf16 | 0.2063 | 1.29 [1.29, 1.30] | p<0.001 | loss | 0.2219 (torch-bf16-compile) | 1.20 |
| llm_dec_b8_l8192_bf16 | bf16 | 0.4903 | max-bf16 | 0.4286 | 1.14 [1.14, 1.15] | p<0.001 | loss | 0.4944 (torch-bf16-compile) | 0.99 |
| llm_dec_b8_l8192_bf16kv | bf16kv | 0.491 | max-bf16 | 0.4287 | 1.15 [1.14, 1.15] | p<0.001 | loss | 0.4944 (torch-bf16-compile) | 0.99 |
| llm_dec_b8_l8192_bf16w | bf16w | 0.7125 | max-bf16 | 0.4286 | 1.66 [1.66, 1.66] | p<0.001 | loss | 0.4944 (torch-bf16-compile) | 1.44 |
| llm_pre_t2048_bf16 | bf16 | 2.603 | max-cg-bf16 | 2.07 | 1.26 [1.25, 1.26] | p<0.001 | loss | — (—) |  |
| llm_pre_t2048_bf16w | bf16w | 4.953 | max-cg-bf16 | 2.072 | 2.39 [2.39, 2.39] | p<0.001 | loss | 1.965 (torch-bf16-compile) | 2.52 |
| llm_pre_t2048_tf32 | tf32 | 5.315 | max-cg-tf32 | 4.501 | 1.18 [1.18, 1.18] | p<0.001 | loss | 4.555 (triton-tf32) | 1.17 |
| mlp2_2048_tf32 | tf32 | 1.569 | mojo-cublas | 1.369 | 1.15 [1.14, 1.15] | p<0.001 | loss | 1.546 (torch-compile-ro-tf32) | 1.01 |
| mlp_2048_tf32 | tf32 | 0.7848 | mojo-cublas | 0.6838 | 1.15 [1.15, 1.15] | p<0.001 | loss | 0.7729 (torch-eager-tf32) | 1.02 |

## No samples (no interval): 2 rows

| row | prec | Mapal | fastest Mojo leg | leg | Mapal ÷ Mojo [95 %] | p | suite rule | best other (leg) | Mapal ÷ other |
| --- | --- | ---: | --- | ---: | --- | ---: | --- | --- | ---: |
| mm_16x2048x7168 | f32 | 0.08075 | mojo | 0.0852 | 0.95 |  | win | 0.0833 (cublas) | 0.97 |
| mm_4096x4096x4096 | f32 | 3.839 | mojo | 3.473 | 1.11 |  | loss | 3.701 (cublas) | 1.04 |

## Not like for like (reference only, never a verdict)

Mojo legs whose realized precision (`prec=`, from the launched kernels) is not the row's: e.g. MAX's f32 matmuls run on TF32 tensor cores on this GPU with no opt-out, so its plain leg on an f32 GEMM row is a TF32 time.

| row | prec | Mapal | leg | leg prec | gate | leg ms | Mapal ÷ leg |
| --- | --- | ---: | --- | --- | --- | ---: | ---: |
| attn_1024_64 | f32 | 0.03388 | max-cg-tf32 | tf32 | outside | 0.078 | 0.43 |
| attn_1024_64 | f32 | 0.03388 | max-tf32 | tf32 | outside | 0.0875 | 0.39 |
| attn_2048_128 | f32 | 0.115 | max-cg-tf32 | tf32 | yes | 0.0942 | 1.22 |
| attn_2048_128 | f32 | 0.115 | max-tf32 | tf32 | yes | 0.1056 | 1.09 |
| attn_2048_64 | f32 | 0.0727 | max-cg-tf32 | tf32 | yes | 0.1484 | 0.49 |
| attn_2048_64 | f32 | 0.0727 | max-tf32 | tf32 | yes | 0.1552 | 0.47 |
| gen_1024_512_256 | f32 | 4.358 | max-cg-tf32 | tf32 | yes | 7.694 | 0.57 |
| gen_1024_512_256 | f32 | 4.358 | max-tf32 | tf32 | yes | 25.77 | 0.17 |
| lsm_32_8192 | f32 | 0.01625 | max-cg-tf32 | tf32 | yes | 0.0467 | 0.35 |
| lsm_32_8192 | f32 | 0.01625 | max-tf32 | tf32 | yes | 0.0581 | 0.28 |
| lsm_4_32768 | f32 | 0.01465 | max-cg-tf32 | tf32 | yes | 0.0573 | 0.26 |
| lsm_4_32768 | f32 | 0.01465 | max-tf32 | tf32 | yes | 0.0678 | 0.22 |
| prefill_1024_512_256 | f32 | 4.374 | max-cg-tf32 | tf32 | outside | 7.69 | 0.57 |
| prefill_1024_512_256 | f32 | 4.374 | max-tf32 | tf32 | outside | 27.15 | 0.16 |
| rowsum_2048 | f32 | 0.4523 | max-cg-tf32 | tf32 | outside | 0.3585 | 1.26 |
| rowsum_2048 | f32 | 0.4523 | max-tf32 | tf32 | outside | 0.3737 | 1.21 |
| rowsum_4096 | f32 | 3.722 | max-cg-tf32 | tf32 | yes | 2.473 | 1.51 |
| rowsum_4096 | f32 | 3.722 | max-tf32 | tf32 | yes | 2.486 | 1.50 |
| softmax_rows_2048 | f32 | 0.4642 | max-cg-tf32 | tf32 | yes | 0.3641 | 1.27 |
| softmax_rows_2048 | f32 | 0.4642 | max-tf32 | tf32 | yes | 0.3737 | 1.24 |
| softmax_rows_4096 | f32 | 3.782 | max-cg-tf32 | tf32 | yes | 2.509 | 1.51 |
| softmax_rows_4096 | f32 | 3.782 | max-tf32 | tf32 | yes | 2.54 | 1.49 |
| convmc_8_64_56_3 | f32 | 0.08009 | max-cg-tf32 | tf32 | yes | 0.11 | 0.73 |
| convmc_8_64_56_3 | f32 | 0.08009 | max-tf32 | tf32 | yes | 0.1326 | 0.60 |
| diamond_2048 | f32 | 1.371 | max-cg-tf32 | tf32 | outside | 1.06 | 1.29 |
| diamond_2048 | f32 | 1.371 | max-tf32 | tf32 | outside | 1.088 | 1.26 |
| fanout_2048 | f32 | 0.9152 | max-cg-tf32 | tf32 | outside | 0.7178 | 1.27 |
| fanout_2048 | f32 | 0.9152 | max-tf32 | tf32 | outside | 0.7285 | 1.26 |
| indep_2048 | f32 | 0.9408 | max-cg-tf32 | tf32 | outside | 0.723 | 1.30 |
| indep_2048 | f32 | 0.9408 | max-tf32 | tf32 | outside | 0.7295 | 1.29 |
| indep_512 | f32 | 0.04204 | max-cg-tf32 | tf32 | outside | 0.0637 | 0.66 |
| indep_512 | f32 | 0.04204 | max-tf32 | tf32 | outside | 0.0725 | 0.58 |
| loop_4096 | f32 | 26.83 | max-cg-tf32 | tf32 | outside | 19.25 | 1.39 |
| loop_4096 | f32 | 26.83 | max-tf32 | tf32 | outside | 19.26 | 1.39 |
| loopmm_1024_8 | f32 | 0.6099 | max-cg-tf32 | tf32 | outside | 0.4052 | 1.51 |
| loopmm_1024_8 | f32 | 0.6099 | max-tf32 | tf32 | outside | 0.4176 | 1.46 |
| rt_mlp2_1024 | f32 | 2.554 | max-cg-tf32 | tf32 | yes | 1.835 | 1.39 |
| rt_mlp2_1024 | f32 | 2.554 | max-tf32 | tf32 | yes | 1.886 | 1.35 |
| rt_mlp2_2048 | f32 | 14.66 | max-cg-tf32 | tf32 | outside | 12.41 | 1.18 |
| rt_mlp2_2048 | f32 | 14.66 | max-tf32 | tf32 | outside | 12.53 | 1.17 |
| twin_2048 | f32 | 0.9259 | max-cg-tf32 | tf32 | outside | 0.702 | 1.32 |
| twin_2048 | f32 | 0.9259 | max-tf32 | tf32 | outside | 0.7084 | 1.31 |
| epi_4096 | f32 | 3.528 | max-cg-tf32 | tf32 | yes | 2.416 | 1.46 |
| epi_4096 | f32 | 3.528 | max-tf32 | tf32 | yes | 2.436 | 1.45 |
| mm_16x2048x7168 | f32 | 0.08075 | max-cg-tf32 | tf32 | yes | 0.0828 | 0.98 |
| mm_16x2048x7168 | f32 | 0.08075 | max-tf32 | tf32 | yes | 0.0929 | 0.87 |
| mm_16x2048x7168 | f32 | 0.08075 | mojo-tf32 | tf32 | yes | 0.0789 | 1.02 |
| mm_4096x4096x4096 | f32 | 3.839 | max-cg-tf32 | tf32 | yes | 2.407 | 1.59 |
| mm_4096x4096x4096 | f32 | 3.839 | max-tf32 | tf32 | yes | 2.421 | 1.59 |
| mm_4096x4096x4096 | f32 | 3.839 | mojo-tf32 | tf32 | yes | 2.391 | 1.61 |
| pj_m128_n28672_k4096 | f32 | 0.7998 | max-bf16 | bf16 | yes | 0.3428 | 2.33 |
| pj_m128_n28672_k4096 | f32 | 0.7998 | max-cg-bf16 | bf16 | yes | 0.3361 | 2.38 |
| pj_m128_n28672_k4096 | f32 | 0.7998 | max-cg-tf32 | tf32 | yes | 0.6654 | 1.20 |
| pj_m128_n28672_k4096 | f32 | 0.7998 | max-tf32 | tf32 | yes | 0.6768 | 1.18 |
| pj_m128_n28672_k4096_bf16 | bf16 | 0.3423 | max-cg-tf32 | tf32 | yes | 0.6683 | 0.51 |
| pj_m128_n28672_k4096_bf16 | bf16 | 0.3423 | max-tf32 | tf32 | yes | 0.6804 | 0.50 |
| pj_m128_n4096_k14336 | f32 | 0.4444 | max-bf16 | bf16 | yes | 0.2497 | 1.78 |
| pj_m128_n4096_k14336 | f32 | 0.4444 | max-cg-bf16 | bf16 | yes | 0.2433 | 1.83 |
| pj_m128_n4096_k14336 | f32 | 0.4444 | max-cg-tf32 | tf32 | yes | 0.4716 | 0.94 |
| pj_m128_n4096_k14336 | f32 | 0.4444 | max-tf32 | tf32 | yes | 0.4791 | 0.93 |
| pj_m128_n4096_k14336_bf16 | bf16 | 0.171 | max-cg-tf32 | tf32 | yes | 0.4872 | 0.35 |
| pj_m128_n4096_k14336_bf16 | bf16 | 0.171 | max-tf32 | tf32 | yes | 0.4807 | 0.36 |
| pj_m128_n4096_k4096 | f32 | 0.139 | max-bf16 | bf16 | yes | 0.0872 | 1.59 |
| pj_m128_n4096_k4096 | f32 | 0.139 | max-cg-bf16 | bf16 | yes | 0.082 | 1.69 |
| pj_m128_n4096_k4096 | f32 | 0.139 | max-cg-tf32 | tf32 | yes | 0.1502 | 0.93 |
| pj_m128_n4096_k4096 | f32 | 0.139 | max-tf32 | tf32 | yes | 0.1586 | 0.88 |
| pj_m128_n4096_k4096_bf16 | bf16 | 0.06297 | max-cg-tf32 | tf32 | yes | 0.1497 | 0.42 |
| pj_m128_n4096_k4096_bf16 | bf16 | 0.06297 | max-tf32 | tf32 | yes | 0.1571 | 0.40 |
| pj_m128_n6144_k4096 | f32 | 0.1947 | max-bf16 | bf16 | yes | 0.1201 | 1.62 |
| pj_m128_n6144_k4096 | f32 | 0.1947 | max-cg-bf16 | bf16 | yes | 0.1137 | 1.71 |
| pj_m128_n6144_k4096 | f32 | 0.1947 | max-cg-tf32 | tf32 | yes | 0.217 | 0.90 |
| pj_m128_n6144_k4096 | f32 | 0.1947 | max-tf32 | tf32 | yes | 0.2258 | 0.86 |
| pj_m128_n6144_k4096_bf16 | bf16 | 0.0741 | max-cg-tf32 | tf32 | yes | 0.2155 | 0.34 |
| pj_m128_n6144_k4096_bf16 | bf16 | 0.0741 | max-tf32 | tf32 | yes | 0.2232 | 0.33 |
| pj_m16_n18432_k7168 | f32 | 0.5973 | max-bf16 | bf16 | yes | 0.3389 | 1.76 |
| pj_m16_n18432_k7168 | f32 | 0.5973 | max-cg-bf16 | bf16 | yes | 0.3226 | 1.85 |
| pj_m16_n18432_k7168 | f32 | 0.5973 | max-cg-tf32 | tf32 | yes | 0.6221 | 0.96 |
| pj_m16_n18432_k7168 | f32 | 0.5973 | max-tf32 | tf32 | yes | 0.6329 | 0.94 |
| pj_m16_n2048_k7168 | f32 | 0.03449 | max-bf16 | bf16 | yes | 0.0562 | 0.61 |
| pj_m16_n2048_k7168 | f32 | 0.03449 | max-cg-bf16 | bf16 | yes | 0.0497 | 0.69 |
| pj_m16_n2048_k7168 | f32 | 0.03449 | max-cg-tf32 | tf32 | yes | 0.0831 | 0.41 |
| pj_m16_n2048_k7168 | f32 | 0.03449 | max-tf32 | tf32 | yes | 0.096 | 0.36 |
| pj_m16_n28672_k4096 | f32 | 0.5371 | max-bf16 | bf16 | yes | 0.3051 | 1.76 |
| pj_m16_n28672_k4096 | f32 | 0.5371 | max-cg-bf16 | bf16 | yes | 0.2899 | 1.85 |
| pj_m16_n28672_k4096 | f32 | 0.5371 | max-cg-tf32 | tf32 | yes | 0.5622 | 0.96 |
| pj_m16_n28672_k4096 | f32 | 0.5371 | max-tf32 | tf32 | yes | 0.5705 | 0.94 |
| pj_m16_n28672_k4096_bf16 | bf16 | 0.2218 | max-cg-tf32 | tf32 | yes | 0.557 | 0.40 |
| pj_m16_n28672_k4096_bf16 | bf16 | 0.2218 | max-tf32 | tf32 | yes | 0.5664 | 0.39 |
| pj_m16_n4096_k14336 | f32 | 0.2352 | max-bf16 | bf16 | yes | 0.191 | 1.23 |
| pj_m16_n4096_k14336 | f32 | 0.2352 | max-cg-bf16 | bf16 | yes | 0.1826 | 1.29 |
| pj_m16_n4096_k14336 | f32 | 0.2352 | max-cg-tf32 | tf32 | yes | 0.3517 | 0.67 |
| pj_m16_n4096_k14336 | f32 | 0.2352 | max-tf32 | tf32 | yes | 0.3694 | 0.64 |
| pj_m16_n4096_k14336_bf16 | bf16 | 0.08763 | max-cg-tf32 | tf32 | yes | 0.351 | 0.25 |
| pj_m16_n4096_k14336_bf16 | bf16 | 0.08763 | max-tf32 | tf32 | yes | 0.3689 | 0.24 |
| pj_m16_n4096_k4096 | f32 | 0.04085 | max-bf16 | bf16 | yes | 0.0634 | 0.64 |
| pj_m16_n4096_k4096 | f32 | 0.04085 | max-cg-bf16 | bf16 | yes | 0.0542 | 0.75 |
| pj_m16_n4096_k4096 | f32 | 0.04085 | max-cg-tf32 | tf32 | yes | 0.0928 | 0.44 |
| pj_m16_n4096_k4096 | f32 | 0.04085 | max-tf32 | tf32 | yes | 0.0989 | 0.41 |
| pj_m16_n4096_k4096_bf16 | bf16 | 0.03658 | max-cg-tf32 | tf32 | yes | 0.0914 | 0.40 |
| pj_m16_n4096_k4096_bf16 | bf16 | 0.03658 | max-tf32 | tf32 | yes | 0.1003 | 0.36 |
| pj_m16_n6144_k4096 | f32 | 0.08619 | max-bf16 | bf16 | yes | 0.0948 | 0.91 |
| pj_m16_n6144_k4096 | f32 | 0.08619 | max-cg-bf16 | bf16 | yes | 0.0876 | 0.98 |
| pj_m16_n6144_k4096 | f32 | 0.08619 | max-cg-tf32 | tf32 | yes | 0.1614 | 0.53 |
| pj_m16_n6144_k4096 | f32 | 0.08619 | max-tf32 | tf32 | yes | 0.1686 | 0.51 |
| pj_m16_n6144_k4096_bf16 | bf16 | 0.05423 | max-cg-tf32 | tf32 | yes | 0.1604 | 0.34 |
| pj_m16_n6144_k4096_bf16 | bf16 | 0.05423 | max-tf32 | tf32 | yes | 0.1693 | 0.32 |
| pj_m1_n18432_k7168 | f32 | 0.5834 | max-bf16 | bf16 | yes | 0.3637 | 1.60 |
| pj_m1_n18432_k7168 | f32 | 0.5834 | max-cg-bf16 | bf16 | yes | 0.3566 | 1.64 |
| pj_m1_n2048_k7168 | f32 | 0.02418 | max-bf16 | bf16 | yes | 0.0781 | 0.31 |
| pj_m1_n2048_k7168 | f32 | 0.02418 | max-cg-bf16 | bf16 | yes | 0.0694 | 0.35 |
| pj_m1_n28672_k4096 | f32 | 0.5194 | max-bf16 | bf16 | yes | 0.3371 | 1.54 |
| pj_m1_n28672_k4096 | f32 | 0.5194 | max-cg-bf16 | bf16 | yes | 0.3268 | 1.59 |
| pj_m1_n28672_k4096_bf16 | bf16 | 0.2101 | max | f32 | yes | 0.5833 | 0.36 |
| pj_m1_n28672_k4096_bf16 | bf16 | 0.2101 | max-cg | f32 | yes | 0.5566 | 0.38 |
| pj_m1_n4096_k14336 | f32 | 0.2261 | max-bf16 | bf16 | yes | 0.2099 | 1.08 |
| pj_m1_n4096_k14336 | f32 | 0.2261 | max-cg-bf16 | bf16 | yes | 0.197 | 1.15 |
| pj_m1_n4096_k14336_bf16 | bf16 | 0.07695 | max | f32 | yes | 0.303 | 0.25 |
| pj_m1_n4096_k14336_bf16 | bf16 | 0.07695 | max-cg | f32 | yes | 0.2953 | 0.26 |
| pj_m1_n4096_k4096 | f32 | 0.02811 | max-bf16 | bf16 | yes | 0.078 | 0.36 |
| pj_m1_n4096_k4096 | f32 | 0.02811 | max-cg-bf16 | bf16 | yes | 0.0699 | 0.40 |
| pj_m1_n4096_k4096_bf16 | bf16 | 0.02334 | max | f32 | yes | 0.1039 | 0.22 |
| pj_m1_n4096_k4096_bf16 | bf16 | 0.02334 | max-cg | f32 | yes | 0.0967 | 0.24 |
| pj_m1_n6144_k4096 | f32 | 0.06745 | max-bf16 | bf16 | yes | 0.1034 | 0.65 |
| pj_m1_n6144_k4096 | f32 | 0.06745 | max-cg-bf16 | bf16 | yes | 0.094 | 0.72 |
| pj_m1_n6144_k4096_bf16 | bf16 | 0.02429 | max | f32 | yes | 0.1554 | 0.16 |
| pj_m1_n6144_k4096_bf16 | bf16 | 0.02429 | max-cg | f32 | yes | 0.1462 | 0.17 |
| pj_m2048_n28672_k4096 | f32 | 11.81 | max-bf16 | bf16 | yes | 4.044 | 2.92 |
| pj_m2048_n28672_k4096 | f32 | 11.81 | max-cg-bf16 | bf16 | yes | 4.036 | 2.93 |
| pj_m2048_n28672_k4096 | f32 | 11.81 | max-cg-tf32 | tf32 | yes | 8.853 | 1.33 |
| pj_m2048_n28672_k4096 | f32 | 11.81 | max-tf32 | tf32 | yes | 8.881 | 1.33 |
| pj_m2048_n28672_k4096_bf16 | bf16 | 3.986 | max-cg-tf32 | tf32 | yes | 8.844 | 0.45 |
| pj_m2048_n28672_k4096_bf16 | bf16 | 3.986 | max-tf32 | tf32 | yes | 8.884 | 0.45 |
| pj_m2048_n4096_k14336 | f32 | 6.413 | max-bf16 | bf16 | yes | 2.281 | 2.81 |
| pj_m2048_n4096_k14336 | f32 | 6.413 | max-cg-bf16 | bf16 | yes | 2.257 | 2.84 |
| pj_m2048_n4096_k14336 | f32 | 6.413 | max-cg-tf32 | tf32 | yes | 4.498 | 1.43 |
| pj_m2048_n4096_k14336 | f32 | 6.413 | max-tf32 | tf32 | yes | 4.517 | 1.42 |
| pj_m2048_n4096_k14336_bf16 | bf16 | 2.104 | max-cg-tf32 | tf32 | yes | 4.508 | 0.47 |
| pj_m2048_n4096_k14336_bf16 | bf16 | 2.104 | max-tf32 | tf32 | yes | 4.52 | 0.47 |
| pj_m2048_n4096_k4096 | f32 | 1.825 | max-bf16 | bf16 | yes | 0.6677 | 2.73 |
| pj_m2048_n4096_k4096 | f32 | 1.825 | max-cg-bf16 | bf16 | yes | 0.6566 | 2.78 |
| pj_m2048_n4096_k4096 | f32 | 1.825 | max-cg-tf32 | tf32 | yes | 1.301 | 1.40 |
| pj_m2048_n4096_k4096 | f32 | 1.825 | max-tf32 | tf32 | yes | 1.334 | 1.37 |
| pj_m2048_n4096_k4096_bf16 | bf16 | 0.6457 | max-cg-tf32 | tf32 | yes | 1.295 | 0.50 |
| pj_m2048_n4096_k4096_bf16 | bf16 | 0.6457 | max-tf32 | tf32 | yes | 1.315 | 0.49 |
| pj_m2048_n6144_k4096 | f32 | 2.643 | max-bf16 | bf16 | yes | 0.9443 | 2.80 |
| pj_m2048_n6144_k4096 | f32 | 2.643 | max-cg-bf16 | bf16 | yes | 0.9334 | 2.83 |
| pj_m2048_n6144_k4096 | f32 | 2.643 | max-cg-tf32 | tf32 | yes | 1.858 | 1.42 |
| pj_m2048_n6144_k4096 | f32 | 2.643 | max-tf32 | tf32 | yes | 1.88 | 1.41 |
| pj_m2048_n6144_k4096_bf16 | bf16 | 0.9381 | max-cg-tf32 | tf32 | yes | 1.855 | 0.51 |
| pj_m2048_n6144_k4096_bf16 | bf16 | 0.9381 | max-tf32 | tf32 | yes | 1.87 | 0.50 |
| llm_blkdec_b1_l4096 | f32 | 1.015 | max | f32-proj+tf32-attn | outside | 1.016 | 1.00 |
| llm_blkdec_b1_l4096 | f32 | 1.015 | max-bf16 | bf16 | outside | 0.5216 | 1.95 |
| llm_blkdec_b1_l4096 | f32 | 1.015 | max-bf16-np1 | bf16 | yes | 0.5794 | 1.75 |
| llm_blkdec_b1_l4096 | f32 | 1.015 | max-cg | f32-proj+tf32-attn | outside | 1.019 | 1.00 |
| llm_blkdec_b1_l4096 | f32 | 1.015 | max-cg-bf16 | bf16 | outside | 0.5239 | 1.94 |
| llm_blkdec_b1_l4096 | f32 | 1.015 | max-cg-bf16-np1 | bf16 | yes | 0.5834 | 1.74 |
| llm_blkdec_b1_l4096 | f32 | 1.015 | max-cg-np1 | f32-proj+tf32-attn | yes | 1.106 | 0.92 |
| llm_blkdec_b1_l4096 | f32 | 1.015 | max-np1 | f32-proj+tf32-attn | yes | 1.104 | 0.92 |
| llm_blkpre_t2048 | f32 | 25.14 | max-bf16 | bf16 | yes | 8.613 | 2.92 |
| llm_blkpre_t2048 | f32 | 25.14 | max-cg-bf16 | bf16 | yes | 8.585 | 2.93 |
| llm_blkpre_t2048 | f32 | 25.14 | max-cg-tf32 | tf32 | yes | 18.57 | 1.35 |
| llm_blkpre_t2048 | f32 | 25.14 | max-tf32 | tf32 | yes | 18.59 | 1.35 |
| llm_blkpre_t2048 | f32 | 25.14 | max-x3 | f32x3-proj+tf32-attn | yes | 52.92 | 0.48 |
| llm_blkpre_t2048 | f32 | 25.14 | max-x3-cg | f32x3-proj+tf32-attn | yes | 53.03 | 0.47 |
| llm_dec_b1_l2048 | f32 | 0.2121 | max | f32-proj+tf32-attn | yes | 0.224 | 0.95 |
| llm_dec_b1_l2048 | f32 | 0.2121 | max-bf16 | bf16 | yes | 0.1209 | 1.75 |
| llm_dec_b1_l2048 | f32 | 0.2121 | max-bf16-np1 | bf16 | yes | 0.1449 | 1.46 |
| llm_dec_b1_l2048 | f32 | 0.2121 | max-cg | f32-proj+tf32-attn | yes | 0.2258 | 0.94 |
| llm_dec_b1_l2048 | f32 | 0.2121 | max-cg-bf16 | bf16 | yes | 0.122 | 1.74 |
| llm_dec_b1_l2048 | f32 | 0.2121 | max-cg-bf16-np1 | bf16 | yes | 0.1511 | 1.40 |
| llm_dec_b1_l2048 | f32 | 0.2121 | max-cg-np1 | f32-proj+tf32-attn | yes | 0.2655 | 0.80 |
| llm_dec_b1_l2048 | f32 | 0.2121 | max-np1 | f32-proj+tf32-attn | yes | 0.2609 | 0.81 |
| llm_dec_b1_l8192 | f32 | 0.2702 | max | f32-proj+tf32-attn | yes | 0.2743 | 0.98 |
| llm_dec_b1_l8192 | f32 | 0.2702 | max-bf16 | bf16 | yes | 0.1429 | 1.89 |
| llm_dec_b1_l8192 | f32 | 0.2702 | max-bf16-np1 | bf16 | yes | 0.2658 | 1.02 |
| llm_dec_b1_l8192 | f32 | 0.2702 | max-cg | f32-proj+tf32-attn | yes | 0.2781 | 0.97 |
| llm_dec_b1_l8192 | f32 | 0.2702 | max-cg-bf16 | bf16 | yes | 0.1493 | 1.81 |
| llm_dec_b1_l8192 | f32 | 0.2702 | max-cg-bf16-np1 | bf16 | yes | 0.2716 | 0.99 |
| llm_dec_b1_l8192 | f32 | 0.2702 | max-cg-np1 | f32-proj+tf32-attn | yes | 0.4574 | 0.59 |
| llm_dec_b1_l8192 | f32 | 0.2702 | max-np1 | f32-proj+tf32-attn | yes | 0.4524 | 0.60 |
| llm_dec_b32_l2048 | f32 | 0.8385 | max-bf16 | bf16 | yes | 0.4308 | 1.95 |
| llm_dec_b32_l2048 | f32 | 0.8385 | max-cg-bf16 | bf16 | yes | 0.435 | 1.93 |
| llm_dec_b32_l2048 | f32 | 0.8385 | max-cg-tf32 | tf32 | yes | 0.8554 | 0.98 |
| llm_dec_b32_l2048 | f32 | 0.8385 | max-tf32 | tf32 | yes | 0.8518 | 0.98 |
| llm_dec_b32_l2048 | f32 | 0.8385 | max-x3 | f32x3-proj+tf32-attn | yes | 1.094 | 0.77 |
| llm_dec_b32_l2048 | f32 | 0.8385 | max-x3-cg | f32x3-proj+tf32-attn | yes | 1.097 | 0.76 |
| llm_dec_b32_l8192 | f32 | 2.652 | max-bf16 | bf16 | yes | 1.313 | 2.02 |
| llm_dec_b32_l8192 | f32 | 2.652 | max-cg-bf16 | bf16 | yes | 1.315 | 2.02 |
| llm_dec_b32_l8192 | f32 | 2.652 | max-cg-tf32 | tf32 | yes | 2.612 | 1.02 |
| llm_dec_b32_l8192 | f32 | 2.652 | max-tf32 | tf32 | yes | 2.611 | 1.02 |
| llm_dec_b32_l8192 | f32 | 2.652 | max-x3 | f32x3-proj+tf32-attn | yes | 2.849 | 0.93 |
| llm_dec_b32_l8192 | f32 | 2.652 | max-x3-cg | f32x3-proj+tf32-attn | yes | 2.85 | 0.93 |
| llm_dec_b8_l2048 | f32 | 0.3589 | max-bf16 | bf16 | yes | 0.2067 | 1.74 |
| llm_dec_b8_l2048 | f32 | 0.3589 | max-cg-bf16 | bf16 | yes | 0.2087 | 1.72 |
| llm_dec_b8_l2048 | f32 | 0.3589 | max-cg-tf32 | tf32 | yes | 0.3922 | 0.92 |
| llm_dec_b8_l2048 | f32 | 0.3589 | max-tf32 | tf32 | yes | 0.3888 | 0.92 |
| llm_dec_b8_l2048 | f32 | 0.3589 | max-x3 | f32x3-proj+tf32-attn | yes | 0.6275 | 0.57 |
| llm_dec_b8_l2048 | f32 | 0.3589 | max-x3-cg | f32x3-proj+tf32-attn | yes | 0.6295 | 0.57 |
| llm_dec_b8_l8192 | f32 | 0.8061 | max-bf16 | bf16 | yes | 0.4297 | 1.88 |
| llm_dec_b8_l8192 | f32 | 0.8061 | max-cg-bf16 | bf16 | yes | 0.4313 | 1.87 |
| llm_dec_b8_l8192 | f32 | 0.8061 | max-cg-tf32 | tf32 | yes | 0.8374 | 0.96 |
| llm_dec_b8_l8192 | f32 | 0.8061 | max-tf32 | tf32 | yes | 0.8345 | 0.97 |
| llm_dec_b8_l8192 | f32 | 0.8061 | max-x3 | f32x3-proj+tf32-attn | yes | 1.069 | 0.75 |
| llm_dec_b8_l8192 | f32 | 0.8061 | max-x3-cg | f32x3-proj+tf32-attn | yes | 1.071 | 0.75 |
| llm_pre_t2048 | f32 | 6.446 | max-bf16 | bf16 | yes | 2.12 | 3.04 |
| llm_pre_t2048 | f32 | 6.446 | max-cg-bf16 | bf16 | yes | 2.081 | 3.10 |
| llm_pre_t2048 | f32 | 6.446 | max-cg-tf32 | tf32 | yes | 4.519 | 1.43 |
| llm_pre_t2048 | f32 | 6.446 | max-tf32 | tf32 | yes | 4.562 | 1.41 |
| llm_pre_t2048 | f32 | 6.446 | max-x3 | f32x3-proj+tf32-attn | yes | 11.18 | 0.58 |
| llm_pre_t2048 | f32 | 6.446 | max-x3-cg | f32x3-proj+tf32-attn | yes | 11.1 | 0.58 |
| llm_pre_t8192 | f32 | 44.26 | max-bf16 | bf16 | yes | 11.56 | 3.83 |
| llm_pre_t8192 | f32 | 44.26 | max-cg-bf16 | bf16 | yes | 11.52 | 3.84 |
| llm_pre_t8192 | f32 | 44.26 | max-cg-tf32 | tf32 | yes | 27.9 | 1.59 |
| llm_pre_t8192 | f32 | 44.26 | max-tf32 | tf32 | yes | 27.91 | 1.59 |
| llm_pre_t8192 | f32 | 44.26 | max-x3 | f32x3-proj+tf32-attn | yes | 54.16 | 0.82 |
| llm_pre_t8192 | f32 | 44.26 | max-x3-cg | f32x3-proj+tf32-attn | yes | 54.29 | 0.82 |
| mlp2_2048 | f32 | 1.817 | max-cg-tf32 | tf32 | outside | 1.388 | 1.31 |
| mlp2_2048 | f32 | 1.817 | max-tf32 | tf32 | outside | 1.419 | 1.28 |
| mlp_2048 | f32 | 0.8779 | max-cg-tf32 | tf32 | outside | 0.6961 | 1.26 |
| mlp_2048 | f32 | 0.8779 | max-tf32 | tf32 | outside | 0.7255 | 1.21 |
| mlp_512 | f32 | 0.03843 | max-cg-tf32 | tf32 | yes | 0.0615 | 0.62 |
| mlp_512 | f32 | 0.03843 | max-tf32 | tf32 | yes | 0.0702 | 0.55 |
| smlp_4096_256_1024 | f32 | 0.1584 | max-cg-tf32 | tf32 | outside | 0.1213 | 1.31 |
| smlp_4096_256_1024 | f32 | 0.1584 | max-tf32 | tf32 | outside | 0.1288 | 1.23 |

## No Mojo leg at the row's precision: 17 rows

`llm_blkdec_b1_l4096`, `llm_blkdec_b1_l4096_f8w`, `llm_blkpre_t2048`, `llm_dec_b1_l2048`, `llm_dec_b1_l2048_f8w`, `llm_dec_b1_l8192`, `llm_dec_b1_l8192_f8w`, `llm_dec_b32_l2048`, `llm_dec_b32_l2048_f8w`, `llm_dec_b32_l8192`, `llm_dec_b32_l8192_f8w`, `llm_dec_b8_l2048`, `llm_dec_b8_l2048_f8w`, `llm_dec_b8_l8192`, `llm_dec_b8_l8192_f8w`, `llm_pre_t2048`, `llm_pre_t8192`

