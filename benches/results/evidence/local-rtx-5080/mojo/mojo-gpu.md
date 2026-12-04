# Mapal vs Mojo / MAX — RTX 5080 (one session)

Ratio = Mapal ÷ the fastest Mojo leg at the row's precision (below 1: Mapal faster), ratio of medians, [95 % bootstrap interval], Mann–Whitney p (Mapal: 30 probe runs; a leg: 30 reps). A side is faster only when the interval excludes 1 and p < 0.05. "suite rule" = the published suite's verdict on the same ratio (level: within the row's measured null or 5 %). "best other" = the fastest non-Mojo leg of the same session at the row's precision. No averages.

## Mapal faster: 58 rows

| row | prec | Mapal | fastest Mojo leg | leg | Mapal ÷ Mojo [95 %] | p | suite rule | best other (leg) | Mapal ÷ other |
| --- | --- | ---: | --- | ---: | --- | ---: | --- | --- | ---: |
| lsm_1_131072 | f32 | 0.01705 | mojo | 0.0196 | 0.87 [0.86, 0.88] | 0.008 | win | 0.0433 (torch-eager) | 0.39 |
| rowsum_2048 | f32 | 0.4541 | mojo | 0.4708 | 0.96 [0.96, 0.97] | p<0.001 | even | 0.4671 (chain-eager) | 0.97 |
| softmax_rows_2048 | f32 | 0.465 | mojo | 0.471 | 0.99 [0.99, 0.99] | p<0.001 | even | 0.4935 (torch-compile) | 0.94 |
| convmc_8_64_56_3 | f32 | 0.0822 | max-x3-cg | 0.3125 | 0.26 [0.26, 0.26] | p<0.001 | win | 0.1154 (torch-eager) | 0.71 |
| convmc_8_64_56_3_tf32 | tf32 | 0.08036 | max-cg-tf32 | 0.1102 | 0.73 [0.73, 0.74] | p<0.001 | win | 0.076 (torch-eager-tf32) | 1.06 |
| ew_4096 | f32 | 0.08156 | mojo | 0.2455 | 0.33 [0.33, 0.35] | p<0.001 | win | 0.2471 (chain-fused) | 0.33 |
| diamond_2048 | f32 | 1.378 | max-x3-cg | 3.529 | 0.39 [0.39, 0.39] | p<0.001 | win | 1.388 (chain-lt) | 0.99 |
| fanout_2048 | f32 | 0.9159 | max-x3-cg | 2.43 | 0.38 [0.38, 0.38] | p<0.001 | win | 0.9247 (chain-streams) | 0.99 |
| indep_2048 | f32 | 0.9486 | max-x3-cg | 2.427 | 0.39 [0.39, 0.39] | p<0.001 | win | 0.9298 (chain-lt) | 1.02 |
| indep_512 | f32 | 0.03938 | max-x3-cg | 0.1841 | 0.21 [0.21, 0.22] | p<0.001 | win | 0.0417 (chain-streams) | 0.94 |
| loop_4096 | f32 | 28.29 | max-x3-cg | 61.15 | 0.46 [0.46, 0.47] | p<0.001 | win | 29.33 (torch-compile-cg) | 0.96 |
| loopmm_1024_8 | f32 | 0.6105 | max-x3-cg | 1.277 | 0.48 [0.48, 0.48] | p<0.001 | win | 0.6123 (torch-compile) | 1.00 |
| rt_mlp2_1024 | f32 | 2.591 | max-x3-cg | 5.457 | 0.47 [0.47, 0.51] | p<0.001 | win | 2.564 (torch-compile-cg) | 1.01 |
| rt_mlp2_2048 | f32 | 15.48 | max-x3-cg | 36.98 | 0.42 [0.42, 0.42] | p<0.001 | win | 15.75 (torch-compile-cg) | 0.98 |
| twin_2048 | f32 | 0.9307 | max-x3-cg | 2.421 | 0.38 [0.38, 0.39] | p<0.001 | win | 0.9509 (torch-compile-cg) | 0.98 |
| epi_4096 | f32 | 3.541 | max-x3-cg | 8.041 | 0.44 [0.44, 0.44] | p<0.001 | win | 3.592 (chain-lt) | 0.99 |
| pj_m128_n28672_k4096 | f32 | 0.8014 | max-x3-cg | 1.905 | 0.42 [0.42, 0.42] | p<0.001 | win | 0.7573 (lt) | 1.06 |
| pj_m128_n4096_k14336 | f32 | 0.4445 | max-x3-cg | 1.161 | 0.38 [0.38, 0.38] | p<0.001 | win | 0.4054 (lt-fresh) | 1.10 |
| pj_m128_n4096_k14336_bf16 | bf16 | 0.1759 | mojo | 0.2421 | 0.73 [0.72, 0.73] | p<0.001 | win | 0.1782 (torch-bf16) | 0.99 |
| pj_m128_n4096_k4096 | f32 | 0.1393 | max-x3-cg | 0.3457 | 0.40 [0.40, 0.41] | p<0.001 | win | 0.1388 (lt-fresh) | 1.00 |
| pj_m128_n4096_k4096_bf16 | bf16 | 0.06295 | mojo | 0.0821 | 0.77 [0.76, 0.78] | p<0.001 | win | 0.0607 (torch-bf16) | 1.04 |
| pj_m128_n6144_k4096 | f32 | 0.1962 | max-x3-cg | 0.5939 | 0.33 [0.33, 0.33] | p<0.001 | win | 0.1838 (lt-fresh) | 1.07 |
| pj_m128_n6144_k4096_bf16 | bf16 | 0.07387 | max-cg-bf16 | 0.1148 | 0.64 [0.64, 0.65] | p<0.001 | win | 0.0756 (lt-bf16) | 0.98 |
| pj_m128_n6144_k4096_tf32 | tf32 | 0.1765 | mojo-cublas | 0.2001 | 0.88 [0.86, 0.89] | p<0.001 | win | 0.1312 (lt-tf32-fresh) | 1.34 |
| pj_m16_n18432_k7168 | f32 | 0.5997 | max-x3-cg | 1.25 | 0.48 [0.48, 0.48] | p<0.001 | win | 0.5989 (lt-fresh) | 1.00 |
| pj_m16_n2048_k7168 | f32 | 0.03394 | max-x3-cg | 0.1612 | 0.21 [0.21, 0.23] | p<0.001 | win | 0.0526 (lt-fresh) | 0.65 |
| pj_m16_n28672_k4096 | f32 | 0.5449 | max-x3-cg | 1.136 | 0.48 [0.48, 0.48] | p<0.001 | win | 0.5614 (torch-compile) | 0.97 |
| pj_m16_n28672_k4096_bf16 | bf16 | 0.2252 | mojo | 0.2915 | 0.77 [0.77, 0.78] | p<0.001 | win | 0.285 (lt-bf16) | 0.79 |
| pj_m16_n4096_k14336 | f32 | 0.2335 | max-x3-cg | 0.707 | 0.33 [0.33, 0.34] | p<0.001 | win | 0.293 (torch-compile) | 0.80 |
| pj_m16_n4096_k14336_bf16 | bf16 | 0.08497 | mojo | 0.1805 | 0.47 [0.47, 0.49] | p<0.001 | win | 0.1581 (torch-bf16-compile) | 0.54 |
| pj_m16_n4096_k4096 | f32 | 0.03569 | max-x3-cg | 0.1757 | 0.20 [0.20, 0.22] | p<0.001 | win | 0.0593 (lt-fresh) | 0.60 |
| pj_m16_n4096_k4096_bf16 | bf16 | 0.03689 | mojo | 0.0502 | 0.73 [0.72, 0.78] | p<0.001 | win | 0.0595 (cublas-bf16) | 0.62 |
| pj_m16_n6144_k4096 | f32 | 0.08572 | max-x3-cg | 0.323 | 0.27 [0.26, 0.27] | p<0.001 | win | 0.0905 (lt-fresh) | 0.95 |
| pj_m16_n6144_k4096_bf16 | bf16 | 0.055 | mojo | 0.0871 | 0.63 [0.61, 0.64] | p<0.001 | win | 0.068 (lt-bf16) | 0.81 |
| pj_m1_n18432_k7168 | f32 | 0.5887 | max-cg | 0.6328 | 0.93 [0.92, 0.94] | p<0.001 | win | 0.6254 (torch-eager) | 0.94 |
| pj_m1_n2048_k7168 | f32 | 0.025 | max-cg | 0.0876 | 0.29 [0.28, 0.31] | p<0.001 | win | 0.0312 (lt-fresh) | 0.80 |
| pj_m1_n28672_k4096 | f32 | 0.5198 | max-cg | 0.5605 | 0.93 [0.92, 0.93] | p<0.001 | win | 0.5075 (lt-fresh) | 1.02 |
| pj_m1_n28672_k4096_bf16 | bf16 | 0.2098 | mojo | 0.2822 | 0.74 [0.74, 0.75] | p<0.001 | win | 0.2834 (lt-bf16) | 0.74 |
| pj_m1_n4096_k14336 | f32 | 0.2239 | max-cg | 0.2985 | 0.75 [0.74, 0.76] | p<0.001 | win | 0.2349 (lt-fresh) | 0.95 |
| pj_m1_n4096_k14336_bf16 | bf16 | 0.07923 | mojo | 0.1468 | 0.54 [0.54, 0.55] | p<0.001 | win | 0.1428 (lt-bf16) | 0.55 |
| pj_m1_n4096_k4096 | f32 | 0.03009 | max-cg | 0.1003 | 0.30 [0.26, 0.31] | p<0.001 | win | 0.024 (lt-fresh) | 1.25 |
| pj_m1_n4096_k4096_bf16 | bf16 | 0.02459 | mojo | 0.0486 | 0.51 [0.47, 0.51] | p<0.001 | win | 0.0506 (lt-bf16) | 0.49 |
| pj_m1_n6144_k4096 | f32 | 0.06786 | max-cg | 0.145 | 0.47 [0.46, 0.48] | p<0.001 | win | 0.0538 (lt-fresh) | 1.26 |
| pj_m1_n6144_k4096_bf16 | bf16 | 0.02857 | mojo | 0.0685 | 0.42 [0.39, 0.43] | p<0.001 | win | 0.0683 (lt-bf16) | 0.42 |
| pj_m2048_n28672_k4096 | f32 | 11.84 | max-x3 | 29.17 | 0.41 [0.40, 0.41] | p<0.001 | win | 12.31 (cublas-fresh) | 0.96 |
| pj_m2048_n28672_k4096_bf16 | bf16 | 3.987 | mojo | 4.185 | 0.95 [0.95, 0.95] | p<0.001 | even | 4.066 (lt-bf16) | 0.98 |
| pj_m2048_n4096_k14336 | f32 | 6.415 | max-x3-cg | 13.91 | 0.46 [0.46, 0.46] | p<0.001 | win | 6.457 (lt-fresh) | 0.99 |
| pj_m2048_n4096_k14336_bf16 | bf16 | 2.116 | mojo | 2.406 | 0.88 [0.88, 0.94] | p<0.001 | win | 2.045 (lt-bf16) | 1.03 |
| pj_m2048_n4096_k4096 | f32 | 1.832 | max-x3-cg | 4.131 | 0.44 [0.43, 0.45] | p<0.001 | win | 1.797 (lt-fresh) | 1.02 |
| pj_m2048_n4096_k4096_bf16 | bf16 | 0.6466 | mojo | 0.6554 | 0.99 [0.99, 0.99] | p<0.001 | even | 0.5994 (lt-bf16) | 1.08 |
| pj_m2048_n6144_k4096 | f32 | 2.645 | max-x3-cg | 5.855 | 0.45 [0.45, 0.45] | p<0.001 | win | 2.653 (lt-fresh) | 1.00 |
| llm_blkdec_b1_l4096_bf16 | bf16 | 0.5618 | max-bf16-np1 | 0.6101 | 0.92 [0.92, 0.93] | p<0.001 | win | 0.5633 (torch-bf16-compile) | 1.00 |
| llm_blkdec_b1_l4096_bf16kv | bf16kv | 0.6051 | max-bf16-np1 | 0.6093 | 0.99 [0.99, 0.99] | p<0.001 | even | 0.5633 (torch-bf16-compile) | 1.07 |
| llm_dec_b1_l2048_bf16 | bf16 | 0.1216 | max-bf16 | 0.1232 | 0.99 [0.98, 1.00] | p<0.001 | even | 0.1451 (torch-bf16-compile) | 0.84 |
| mlp2_2048 | f32 | 1.823 | max-x3-cg | 4.763 | 0.38 [0.38, 0.38] | p<0.001 | win | 1.767 (chain-lt2) | 1.03 |
| mlp_2048 | f32 | 0.8817 | max-x3-cg | 2.367 | 0.37 [0.37, 0.37] | p<0.001 | win | 0.9252 (chain-lt) | 0.95 |
| mlp_512 | f32 | 0.04053 | max-x3-cg | 0.1848 | 0.22 [0.22, 0.23] | p<0.001 | win | 0.0457 (chain-lt) | 0.89 |
| smlp_4096_256_1024 | f32 | 0.1575 | max-x3-cg | 0.4068 | 0.39 [0.38, 0.39] | p<0.001 | win | 0.1584 (chain-lt) | 0.99 |

## No clear difference: 5 rows

| row | prec | Mapal | fastest Mojo leg | leg | Mapal ÷ Mojo [95 %] | p | suite rule | best other (leg) | Mapal ÷ other |
| --- | --- | ---: | --- | ---: | --- | ---: | --- | --- | ---: |
| attn_2048_64 | f32 | 0.07309 | mojo | 0.0731 | 1.00 [0.99, 1.02] | 0.994 | even | 0.0943 (torch-sdpa-compile) | 0.78 |
| pj_m2048_n6144_k4096_bf16 | bf16 | 0.9383 | max-cg-bf16 | 0.9364 | 1.00 [1.00, 1.01] | 0.055 | even | 0.8831 (lt-bf16) | 1.06 |
| llm_dec_b1_l8192_bf16 | bf16 | 0.157 | max-cg-bf16 | 0.1577 | 1.00 [0.99, 1.03] | 0.322 | even | 0.1847 (torch-bf16-compile) | 0.85 |
| llm_dec_b8_l2048_bf16 | bf16 | 0.2148 | max-bf16 | 0.2149 | 1.00 [0.95, 1.03] | 0.723 | even | 0.2221 (torch-bf16-compile) | 0.97 |
| llm_dec_b8_l2048_bf16kv | bf16kv | 0.2226 | max-bf16 | 0.2156 | 1.03 [0.95, 1.06] | 0.416 | even | 0.2221 (torch-bf16-compile) | 1.00 |

## Mapal slower: 45 rows

| row | prec | Mapal | fastest Mojo leg | leg | Mapal ÷ Mojo [95 %] | p | suite rule | best other (leg) | Mapal ÷ other |
| --- | --- | ---: | --- | ---: | --- | ---: | --- | --- | ---: |
| attn_1024_64 | f32 | 0.0339 | mojo | 0.0322 | 1.05 [1.04, 1.10] | p<0.001 | loss | 0.0374 (chain-fused) | 0.91 |
| attn_2048_128 | f32 | 0.1138 | mojo | 0.1032 | 1.10 [1.10, 1.11] | p<0.001 | loss | 0.1146 (torch-sdpa-compile) | 0.99 |
| causal_1024_256 | f32 | 12.54 | mojo | 7.975 | 1.57 [1.57, 1.58] | p<0.001 | loss | 45.9 (torch-compile-cg) | 0.27 |
| decode_1024_256 | f32 | 8.625 | mojo | 6.064 | 1.42 [1.42, 1.42] | p<0.001 | loss | 16.4 (chain-cache) | 0.53 |
| gen_1024_512_256 | f32 | 6.715 | mojo | 4.313 | 1.56 [1.54, 1.60] | p<0.001 | loss | 24.15 (torch-compile-ro) | 0.28 |
| lsm_32_8192 | f32 | 0.01633 | mojo | 0.0132 | 1.24 [1.22, 1.27] | p<0.001 | loss | 0.0204 (torch-sdpa) | 0.80 |
| lsm_4_32768 | f32 | 0.01517 | mojo | 0.013 | 1.17 [1.14, 1.52] | p<0.001 | loss | 0.0249 (torch-sdpa) | 0.61 |
| prefill_1024_512_256 | f32 | 6.73 | mojo | 4.322 | 1.56 [1.55, 1.57] | p<0.001 | loss | 23.95 (torch-compile-ro) | 0.28 |
| rowsum_4096 | f32 | 3.921 | mojo | 3.508 | 1.12 [1.12, 1.12] | p<0.001 | loss | 3.64 (torch-compile) | 1.08 |
| softmax_rows_4096 | f32 | 3.986 | mojo | 3.579 | 1.11 [1.10, 1.12] | p<0.001 | loss | 3.7 (torch-compile-ro) | 1.08 |
| conv_2048_5 | f32 | 0.06763 | mojo | 0.0456 | 1.48 [1.46, 1.53] | p<0.001 | loss | 0.1583 (torch-eager) | 0.43 |
| ewconvew_2048_5 | f32 | 0.07822 | mojo | 0.0451 | 1.73 [1.72, 1.77] | p<0.001 | loss | 0.2055 (torch-compile) | 0.38 |
| fir_4194304_16 | f32 | 0.046 | mojo | 0.0432 | 1.06 [1.05, 1.10] | p<0.001 | loss | 0.1105 (torch-eager) | 0.42 |
| firew_rowsum_2048x2048_16 | f32 | 0.05229 | mojo | 0.0296 | 1.77 [1.75, 1.79] | p<0.001 | loss | 0.1281 (torch-compile) | 0.41 |
| pj_m128_n28672_k4096_bf16 | bf16 | 0.3443 | max-cg-bf16 | 0.3389 | 1.02 [1.01, 1.02] | p<0.001 | even | 0.336 (torch-bf16) | 1.02 |
| pj_m128_n28672_k4096_tf32 | tf32 | 0.6987 | mojo-cublas | 0.6357 | 1.10 [1.09, 1.11] | p<0.001 | loss | 0.6022 (cublas-tf32-fresh) | 1.16 |
| pj_m128_n4096_k14336_tf32 | tf32 | 0.4057 | mojo-cublas | 0.3248 | 1.25 [1.24, 1.26] | p<0.001 | loss | 0.3163 (torch-eager-tf32) | 1.28 |
| pj_m128_n4096_k4096_tf32 | tf32 | 0.1371 | mojo-cublas | 0.115 | 1.19 [1.18, 1.21] | p<0.001 | loss | 0.0855 (lt-tf32-fresh) | 1.60 |
| pj_m2048_n28672_k4096_tf32 | tf32 | 8.531 | mojo-cublas | 8.441 | 1.01 [1.01, 1.01] | p<0.001 | even | 8.064 (cublas-tf32-fresh) | 1.06 |
| pj_m2048_n4096_k14336_tf32 | tf32 | 4.356 | mojo-cublas | 4.273 | 1.02 [1.00, 1.02] | 0.017 | even | 4.273 (lt-tf32-fresh) | 1.02 |
| pj_m2048_n4096_k4096_tf32 | tf32 | 1.329 | mojo-cublas | 1.176 | 1.13 [1.13, 1.13] | p<0.001 | loss | 1.175 (lt-tf32-fresh) | 1.13 |
| pj_m2048_n6144_k4096_tf32 | tf32 | 2.016 | mojo-cublas | 1.741 | 1.16 [1.16, 1.16] | p<0.001 | loss | 1.768 (cublas-tf32-fresh) | 1.14 |
| llm_blkdec_b1_l4096_bf16w | bf16w | 0.6229 | max-bf16-np1 | 0.6097 | 1.02 [1.02, 1.02] | p<0.001 | even | 0.5633 (torch-bf16-compile) | 1.11 |
| llm_blkpre_t2048_bf16 | bf16 | 10 | max-cg-bf16 | 8.933 | 1.12 [1.11, 1.14] | p<0.001 | loss | — (—) |  |
| llm_blkpre_t2048_bf16w | bf16w | 19.96 | max-cg-bf16 | 8.885 | 2.25 [2.24, 2.25] | p<0.001 | loss | 8.172 (torch-bf16-compile) | 2.44 |
| llm_blkpre_t2048_tf32 | tf32 | 22.37 | max-cg-tf32 | 19.53 | 1.15 [1.13, 1.18] | p<0.001 | loss | 18.68 (torch-compile-cg-tf32) | 1.20 |
| llm_dec_b1_l2048_bf16kv | bf16kv | 0.1225 | max-bf16 | 0.1216 | 1.01 [1.01, 1.01] | p<0.001 | even | 0.1451 (torch-bf16-compile) | 0.84 |
| llm_dec_b1_l2048_bf16w | bf16w | 0.1305 | max-cg-bf16 | 0.1224 | 1.07 [1.06, 1.07] | p<0.001 | loss | 0.1451 (torch-bf16-compile) | 0.90 |
| llm_dec_b1_l8192_bf16kv | bf16kv | 0.1584 | max-bf16 | 0.1545 | 1.02 [1.02, 1.07] | p<0.001 | even | 0.1847 (torch-bf16-compile) | 0.86 |
| llm_dec_b1_l8192_bf16w | bf16w | 0.1925 | max-bf16 | 0.1551 | 1.24 [1.23, 1.31] | p<0.001 | loss | 0.1847 (torch-bf16-compile) | 1.04 |
| llm_dec_b32_l2048_bf16 | bf16 | 0.5128 | max-bf16 | 0.4509 | 1.14 [1.13, 1.15] | p<0.001 | loss | 0.4634 (torch-bf16-compile) | 1.11 |
| llm_dec_b32_l2048_bf16kv | bf16kv | 0.4939 | max-bf16 | 0.452 | 1.09 [1.09, 1.11] | p<0.001 | loss | 0.4634 (torch-bf16-compile) | 1.07 |
| llm_dec_b32_l2048_bf16w | bf16w | 0.7771 | max-bf16 | 0.4498 | 1.73 [1.72, 1.74] | p<0.001 | loss | 0.4634 (torch-bf16-compile) | 1.68 |
| llm_dec_b32_l8192_bf16 | bf16 | 1.708 | max-cg-bf16 | 1.378 | 1.24 [1.22, 1.42] | p<0.001 | loss | 1.491 (torch-bf16-compile) | 1.15 |
| llm_dec_b32_l8192_bf16kv | bf16kv | 1.697 | max-cg-bf16 | 1.379 | 1.23 [1.21, 1.42] | p<0.001 | loss | 1.491 (torch-bf16-compile) | 1.14 |
| llm_dec_b32_l8192_bf16w | bf16w | 2.844 | max-cg-bf16 | 1.387 | 2.05 [1.95, 2.29] | p<0.001 | loss | 1.491 (torch-bf16-compile) | 1.91 |
| llm_dec_b8_l2048_bf16w | bf16w | 0.2959 | max-bf16 | 0.215 | 1.38 [1.37, 1.41] | p<0.001 | loss | 0.2221 (torch-bf16-compile) | 1.33 |
| llm_dec_b8_l8192_bf16 | bf16 | 0.5178 | max-cg-bf16 | 0.4517 | 1.15 [1.13, 1.19] | p<0.001 | loss | 0.4916 (torch-bf16-compile) | 1.05 |
| llm_dec_b8_l8192_bf16kv | bf16kv | 0.5305 | max-bf16 | 0.45 | 1.18 [1.14, 1.19] | p<0.001 | loss | 0.4916 (torch-bf16-compile) | 1.08 |
| llm_dec_b8_l8192_bf16w | bf16w | 0.8103 | max-cg-bf16 | 0.4528 | 1.79 [1.77, 1.82] | p<0.001 | loss | 0.4916 (torch-bf16-compile) | 1.65 |
| llm_pre_t2048_bf16 | bf16 | 2.811 | max-cg-bf16 | 2.094 | 1.34 [1.33, 1.35] | p<0.001 | loss | — (—) |  |
| llm_pre_t2048_bf16w | bf16w | 5.224 | max-cg-bf16 | 2.083 | 2.51 [2.49, 2.52] | p<0.001 | loss | 1.975 (torch-bf16-compile-cg) | 2.65 |
| llm_pre_t2048_tf32 | tf32 | 5.554 | max-cg-tf32 | 4.748 | 1.17 [1.17, 1.17] | p<0.001 | loss | 4.775 (triton-tf32) | 1.16 |
| mlp2_2048_tf32 | tf32 | 1.572 | mojo-cublas | 1.37 | 1.15 [1.15, 1.15] | p<0.001 | loss | 1.549 (torch-compile-ro-tf32) | 1.01 |
| mlp_2048_tf32 | tf32 | 0.7859 | mojo-cublas | 0.6821 | 1.15 [1.15, 1.16] | p<0.001 | loss | 0.7701 (torch-eager-tf32) | 1.02 |

## No samples (no interval): 2 rows

| row | prec | Mapal | fastest Mojo leg | leg | Mapal ÷ Mojo [95 %] | p | suite rule | best other (leg) | Mapal ÷ other |
| --- | --- | ---: | --- | ---: | --- | ---: | --- | --- | ---: |
| mm_16x2048x7168 | f32 | 0.08135 | mojo | 0.0823 | 0.99 |  | even | 0.08465 (cublas) | 0.96 |
| mm_4096x4096x4096 | f32 | 3.847 | mojo | 3.492 | 1.10 |  | loss | 3.701 (cublas) | 1.04 |

## Not like for like (reference only, never a verdict)

Mojo legs whose realized precision (`prec=`, from the launched kernels) is not the row's: e.g. MAX's f32 matmuls run on TF32 tensor cores on this GPU with no opt-out, so its plain leg on an f32 GEMM row is a TF32 time.

| row | prec | Mapal | leg | leg prec | gate | leg ms | Mapal ÷ leg |
| --- | --- | ---: | --- | --- | --- | ---: | ---: |
| attn_1024_64 | f32 | 0.0339 | max-cg-tf32 | tf32 | outside | 0.0818 | 0.41 |
| attn_1024_64 | f32 | 0.0339 | max-tf32 | tf32 | outside | 0.0911 | 0.37 |
| attn_2048_128 | f32 | 0.1138 | max-cg-tf32 | tf32 | yes | 0.0926 | 1.23 |
| attn_2048_128 | f32 | 0.1138 | max-tf32 | tf32 | yes | 0.1023 | 1.11 |
| attn_2048_64 | f32 | 0.07309 | max-cg-tf32 | tf32 | yes | 0.1468 | 0.50 |
| attn_2048_64 | f32 | 0.07309 | max-tf32 | tf32 | yes | 0.1681 | 0.43 |
| gen_1024_512_256 | f32 | 6.715 | max-cg-tf32 | tf32 | yes | 7.687 | 0.87 |
| gen_1024_512_256 | f32 | 6.715 | max-tf32 | tf32 | yes | 27.06 | 0.25 |
| lsm_32_8192 | f32 | 0.01633 | max-cg-tf32 | tf32 | yes | 0.0584 | 0.28 |
| lsm_32_8192 | f32 | 0.01633 | max-tf32 | tf32 | yes | 0.0666 | 0.25 |
| lsm_4_32768 | f32 | 0.01517 | max-cg-tf32 | tf32 | yes | 0.0647 | 0.23 |
| lsm_4_32768 | f32 | 0.01517 | max-tf32 | tf32 | yes | 0.0674 | 0.23 |
| prefill_1024_512_256 | f32 | 6.73 | max-cg-tf32 | tf32 | outside | 7.705 | 0.87 |
| prefill_1024_512_256 | f32 | 6.73 | max-tf32 | tf32 | outside | 25.99 | 0.26 |
| rowsum_2048 | f32 | 0.4541 | max-cg-tf32 | tf32 | outside | 0.3587 | 1.27 |
| rowsum_2048 | f32 | 0.4541 | max-tf32 | tf32 | outside | 0.3686 | 1.23 |
| rowsum_4096 | f32 | 3.921 | max-cg-tf32 | tf32 | yes | 2.499 | 1.57 |
| rowsum_4096 | f32 | 3.921 | max-tf32 | tf32 | yes | 2.51 | 1.56 |
| softmax_rows_2048 | f32 | 0.465 | max-cg-tf32 | tf32 | yes | 0.3656 | 1.27 |
| softmax_rows_2048 | f32 | 0.465 | max-tf32 | tf32 | yes | 0.3749 | 1.24 |
| softmax_rows_4096 | f32 | 3.986 | max-cg-tf32 | tf32 | yes | 2.521 | 1.58 |
| softmax_rows_4096 | f32 | 3.986 | max-tf32 | tf32 | yes | 2.545 | 1.57 |
| convmc_8_64_56_3 | f32 | 0.0822 | max-cg-tf32 | tf32 | yes | 0.1101 | 0.75 |
| convmc_8_64_56_3 | f32 | 0.0822 | max-tf32 | tf32 | yes | 0.1352 | 0.61 |
| diamond_2048 | f32 | 1.378 | max-cg-tf32 | tf32 | outside | 1.06 | 1.30 |
| diamond_2048 | f32 | 1.378 | max-tf32 | tf32 | outside | 1.074 | 1.28 |
| fanout_2048 | f32 | 0.9159 | max-cg-tf32 | tf32 | outside | 0.7182 | 1.28 |
| fanout_2048 | f32 | 0.9159 | max-tf32 | tf32 | outside | 0.7294 | 1.26 |
| indep_2048 | f32 | 0.9486 | max-cg-tf32 | tf32 | outside | 0.7172 | 1.32 |
| indep_2048 | f32 | 0.9486 | max-tf32 | tf32 | outside | 0.7344 | 1.29 |
| indep_512 | f32 | 0.03938 | max-cg-tf32 | tf32 | outside | 0.0631 | 0.62 |
| indep_512 | f32 | 0.03938 | max-tf32 | tf32 | outside | 0.0713 | 0.55 |
| loop_4096 | f32 | 28.29 | max-cg-tf32 | tf32 | outside | 19.23 | 1.47 |
| loop_4096 | f32 | 28.29 | max-tf32 | tf32 | outside | 19.29 | 1.47 |
| loopmm_1024_8 | f32 | 0.6105 | max-cg-tf32 | tf32 | outside | 0.398 | 1.53 |
| loopmm_1024_8 | f32 | 0.6105 | max-tf32 | tf32 | outside | 0.4085 | 1.49 |
| rt_mlp2_1024 | f32 | 2.591 | max-cg-tf32 | tf32 | yes | 1.838 | 1.41 |
| rt_mlp2_1024 | f32 | 2.591 | max-tf32 | tf32 | yes | 1.895 | 1.37 |
| rt_mlp2_2048 | f32 | 15.48 | max-cg-tf32 | tf32 | outside | 12.4 | 1.25 |
| rt_mlp2_2048 | f32 | 15.48 | max-tf32 | tf32 | outside | 12.5 | 1.24 |
| twin_2048 | f32 | 0.9307 | max-cg-tf32 | tf32 | outside | 0.6981 | 1.33 |
| twin_2048 | f32 | 0.9307 | max-tf32 | tf32 | outside | 0.7279 | 1.28 |
| epi_4096 | f32 | 3.541 | max-cg-tf32 | tf32 | yes | 2.418 | 1.46 |
| epi_4096 | f32 | 3.541 | max-tf32 | tf32 | yes | 2.441 | 1.45 |
| mm_16x2048x7168 | f32 | 0.08135 | max-cg-tf32 | tf32 | yes | 0.0831 | 0.98 |
| mm_16x2048x7168 | f32 | 0.08135 | max-tf32 | tf32 | yes | 0.0907 | 0.90 |
| mm_16x2048x7168 | f32 | 0.08135 | mojo-tf32 | tf32 | yes | 0.079 | 1.03 |
| mm_4096x4096x4096 | f32 | 3.847 | max-cg-tf32 | tf32 | yes | 2.413 | 1.59 |
| mm_4096x4096x4096 | f32 | 3.847 | max-tf32 | tf32 | yes | 2.437 | 1.58 |
| mm_4096x4096x4096 | f32 | 3.847 | mojo-tf32 | tf32 | yes | 2.392 | 1.61 |
| pj_m128_n28672_k4096 | f32 | 0.8014 | max-bf16 | bf16 | yes | 0.3465 | 2.31 |
| pj_m128_n28672_k4096 | f32 | 0.8014 | max-cg-bf16 | bf16 | yes | 0.3374 | 2.38 |
| pj_m128_n28672_k4096 | f32 | 0.8014 | max-cg-tf32 | tf32 | yes | 0.6681 | 1.20 |
| pj_m128_n28672_k4096 | f32 | 0.8014 | max-tf32 | tf32 | yes | 0.6866 | 1.17 |
| pj_m128_n28672_k4096_bf16 | bf16 | 0.3443 | max-cg-tf32 | tf32 | yes | 0.6827 | 0.50 |
| pj_m128_n28672_k4096_bf16 | bf16 | 0.3443 | max-tf32 | tf32 | yes | 0.6856 | 0.50 |
| pj_m128_n4096_k14336 | f32 | 0.4445 | max-bf16 | bf16 | yes | 0.256 | 1.74 |
| pj_m128_n4096_k14336 | f32 | 0.4445 | max-cg-bf16 | bf16 | yes | 0.2513 | 1.77 |
| pj_m128_n4096_k14336 | f32 | 0.4445 | max-cg-tf32 | tf32 | yes | 0.4723 | 0.94 |
| pj_m128_n4096_k14336 | f32 | 0.4445 | max-tf32 | tf32 | yes | 0.4818 | 0.92 |
| pj_m128_n4096_k14336_bf16 | bf16 | 0.1759 | max-cg-tf32 | tf32 | yes | 0.4743 | 0.37 |
| pj_m128_n4096_k14336_bf16 | bf16 | 0.1759 | max-tf32 | tf32 | yes | 0.5007 | 0.35 |
| pj_m128_n4096_k4096 | f32 | 0.1393 | max-bf16 | bf16 | yes | 0.0944 | 1.48 |
| pj_m128_n4096_k4096 | f32 | 0.1393 | max-cg-bf16 | bf16 | yes | 0.0827 | 1.68 |
| pj_m128_n4096_k4096 | f32 | 0.1393 | max-cg-tf32 | tf32 | yes | 0.1519 | 0.92 |
| pj_m128_n4096_k4096 | f32 | 0.1393 | max-tf32 | tf32 | yes | 0.1697 | 0.82 |
| pj_m128_n4096_k4096_bf16 | bf16 | 0.06295 | max-cg-tf32 | tf32 | yes | 0.1508 | 0.42 |
| pj_m128_n4096_k4096_bf16 | bf16 | 0.06295 | max-tf32 | tf32 | yes | 0.158 | 0.40 |
| pj_m128_n6144_k4096 | f32 | 0.1962 | max-bf16 | bf16 | yes | 0.1217 | 1.61 |
| pj_m128_n6144_k4096 | f32 | 0.1962 | max-cg-bf16 | bf16 | yes | 0.1186 | 1.65 |
| pj_m128_n6144_k4096 | f32 | 0.1962 | max-cg-tf32 | tf32 | yes | 0.2172 | 0.90 |
| pj_m128_n6144_k4096 | f32 | 0.1962 | max-tf32 | tf32 | yes | 0.227 | 0.86 |
| pj_m128_n6144_k4096_bf16 | bf16 | 0.07387 | max-cg-tf32 | tf32 | yes | 0.2167 | 0.34 |
| pj_m128_n6144_k4096_bf16 | bf16 | 0.07387 | max-tf32 | tf32 | yes | 0.2239 | 0.33 |
| pj_m16_n18432_k7168 | f32 | 0.5997 | max-bf16 | bf16 | yes | 0.3383 | 1.77 |
| pj_m16_n18432_k7168 | f32 | 0.5997 | max-cg-bf16 | bf16 | yes | 0.3241 | 1.85 |
| pj_m16_n18432_k7168 | f32 | 0.5997 | max-cg-tf32 | tf32 | yes | 0.626 | 0.96 |
| pj_m16_n18432_k7168 | f32 | 0.5997 | max-tf32 | tf32 | yes | 0.6389 | 0.94 |
| pj_m16_n2048_k7168 | f32 | 0.03394 | max-bf16 | bf16 | yes | 0.058 | 0.59 |
| pj_m16_n2048_k7168 | f32 | 0.03394 | max-cg-bf16 | bf16 | yes | 0.0538 | 0.63 |
| pj_m16_n2048_k7168 | f32 | 0.03394 | max-cg-tf32 | tf32 | yes | 0.0835 | 0.41 |
| pj_m16_n2048_k7168 | f32 | 0.03394 | max-tf32 | tf32 | yes | 0.0971 | 0.35 |
| pj_m16_n28672_k4096 | f32 | 0.5449 | max-bf16 | bf16 | yes | 0.3026 | 1.80 |
| pj_m16_n28672_k4096 | f32 | 0.5449 | max-cg-bf16 | bf16 | yes | 0.2935 | 1.86 |
| pj_m16_n28672_k4096 | f32 | 0.5449 | max-cg-tf32 | tf32 | yes | 0.5787 | 0.94 |
| pj_m16_n28672_k4096 | f32 | 0.5449 | max-tf32 | tf32 | yes | 0.5717 | 0.95 |
| pj_m16_n28672_k4096_bf16 | bf16 | 0.2252 | max-cg-tf32 | tf32 | yes | 0.5621 | 0.40 |
| pj_m16_n28672_k4096_bf16 | bf16 | 0.2252 | max-tf32 | tf32 | yes | 0.582 | 0.39 |
| pj_m16_n4096_k14336 | f32 | 0.2335 | max-bf16 | bf16 | yes | 0.206 | 1.13 |
| pj_m16_n4096_k14336 | f32 | 0.2335 | max-cg-bf16 | bf16 | yes | 0.1835 | 1.27 |
| pj_m16_n4096_k14336 | f32 | 0.2335 | max-cg-tf32 | tf32 | yes | 0.3564 | 0.66 |
| pj_m16_n4096_k14336 | f32 | 0.2335 | max-tf32 | tf32 | yes | 0.3613 | 0.65 |
| pj_m16_n4096_k14336_bf16 | bf16 | 0.08497 | max-cg-tf32 | tf32 | yes | 0.3532 | 0.24 |
| pj_m16_n4096_k14336_bf16 | bf16 | 0.08497 | max-tf32 | tf32 | yes | 0.3635 | 0.23 |
| pj_m16_n4096_k4096 | f32 | 0.03569 | max-bf16 | bf16 | yes | 0.0612 | 0.58 |
| pj_m16_n4096_k4096 | f32 | 0.03569 | max-cg-bf16 | bf16 | yes | 0.0546 | 0.65 |
| pj_m16_n4096_k4096 | f32 | 0.03569 | max-cg-tf32 | tf32 | yes | 0.0935 | 0.38 |
| pj_m16_n4096_k4096 | f32 | 0.03569 | max-tf32 | tf32 | yes | 0.0988 | 0.36 |
| pj_m16_n4096_k4096_bf16 | bf16 | 0.03689 | max-cg-tf32 | tf32 | yes | 0.0924 | 0.40 |
| pj_m16_n4096_k4096_bf16 | bf16 | 0.03689 | max-tf32 | tf32 | yes | 0.0993 | 0.37 |
| pj_m16_n6144_k4096 | f32 | 0.08572 | max-bf16 | bf16 | yes | 0.1015 | 0.84 |
| pj_m16_n6144_k4096 | f32 | 0.08572 | max-cg-bf16 | bf16 | yes | 0.0888 | 0.97 |
| pj_m16_n6144_k4096 | f32 | 0.08572 | max-cg-tf32 | tf32 | yes | 0.1615 | 0.53 |
| pj_m16_n6144_k4096 | f32 | 0.08572 | max-tf32 | tf32 | yes | 0.175 | 0.49 |
| pj_m16_n6144_k4096_bf16 | bf16 | 0.055 | max-cg-tf32 | tf32 | yes | 0.1625 | 0.34 |
| pj_m16_n6144_k4096_bf16 | bf16 | 0.055 | max-tf32 | tf32 | yes | 0.1691 | 0.33 |
| pj_m1_n18432_k7168 | f32 | 0.5887 | max-bf16 | bf16 | yes | 0.3661 | 1.61 |
| pj_m1_n18432_k7168 | f32 | 0.5887 | max-cg-bf16 | bf16 | yes | 0.3579 | 1.64 |
| pj_m1_n2048_k7168 | f32 | 0.025 | max-bf16 | bf16 | yes | 0.0752 | 0.33 |
| pj_m1_n2048_k7168 | f32 | 0.025 | max-cg-bf16 | bf16 | yes | 0.0665 | 0.38 |
| pj_m1_n28672_k4096 | f32 | 0.5198 | max-bf16 | bf16 | yes | 0.3393 | 1.53 |
| pj_m1_n28672_k4096 | f32 | 0.5198 | max-cg-bf16 | bf16 | yes | 0.3299 | 1.58 |
| pj_m1_n28672_k4096_bf16 | bf16 | 0.2098 | max | f32 | yes | 0.5908 | 0.36 |
| pj_m1_n28672_k4096_bf16 | bf16 | 0.2098 | max-cg | f32 | yes | 0.5612 | 0.37 |
| pj_m1_n4096_k14336 | f32 | 0.2239 | max-bf16 | bf16 | yes | 0.205 | 1.09 |
| pj_m1_n4096_k14336 | f32 | 0.2239 | max-cg-bf16 | bf16 | yes | 0.1996 | 1.12 |
| pj_m1_n4096_k14336_bf16 | bf16 | 0.07923 | max | f32 | yes | 0.3092 | 0.26 |
| pj_m1_n4096_k14336_bf16 | bf16 | 0.07923 | max-cg | f32 | yes | 0.2983 | 0.27 |
| pj_m1_n4096_k4096 | f32 | 0.03009 | max-bf16 | bf16 | yes | 0.0803 | 0.37 |
| pj_m1_n4096_k4096 | f32 | 0.03009 | max-cg-bf16 | bf16 | yes | 0.0715 | 0.42 |
| pj_m1_n4096_k4096_bf16 | bf16 | 0.02459 | max | f32 | yes | 0.1064 | 0.23 |
| pj_m1_n4096_k4096_bf16 | bf16 | 0.02459 | max-cg | f32 | yes | 0.098 | 0.25 |
| pj_m1_n6144_k4096 | f32 | 0.06786 | max-bf16 | bf16 | yes | 0.1011 | 0.67 |
| pj_m1_n6144_k4096 | f32 | 0.06786 | max-cg-bf16 | bf16 | yes | 0.0943 | 0.72 |
| pj_m1_n6144_k4096_bf16 | bf16 | 0.02857 | max | f32 | yes | 0.1524 | 0.19 |
| pj_m1_n6144_k4096_bf16 | bf16 | 0.02857 | max-cg | f32 | yes | 0.1451 | 0.20 |
| pj_m2048_n28672_k4096 | f32 | 11.84 | max-bf16 | bf16 | yes | 4.352 | 2.72 |
| pj_m2048_n28672_k4096 | f32 | 11.84 | max-cg-bf16 | bf16 | yes | 4.387 | 2.70 |
| pj_m2048_n28672_k4096 | f32 | 11.84 | max-cg-tf32 | tf32 | yes | 9.45 | 1.25 |
| pj_m2048_n28672_k4096 | f32 | 11.84 | max-tf32 | tf32 | yes | 9.318 | 1.27 |
| pj_m2048_n28672_k4096_bf16 | bf16 | 3.987 | max-cg-tf32 | tf32 | yes | 9.324 | 0.43 |
| pj_m2048_n28672_k4096_bf16 | bf16 | 3.987 | max-tf32 | tf32 | yes | 10.14 | 0.39 |
| pj_m2048_n4096_k14336 | f32 | 6.415 | max-bf16 | bf16 | yes | 2.423 | 2.65 |
| pj_m2048_n4096_k14336 | f32 | 6.415 | max-cg-bf16 | bf16 | yes | 2.421 | 2.65 |
| pj_m2048_n4096_k14336 | f32 | 6.415 | max-cg-tf32 | tf32 | yes | 4.804 | 1.34 |
| pj_m2048_n4096_k14336 | f32 | 6.415 | max-tf32 | tf32 | yes | 4.708 | 1.36 |
| pj_m2048_n4096_k14336_bf16 | bf16 | 2.116 | max-cg-tf32 | tf32 | yes | 4.687 | 0.45 |
| pj_m2048_n4096_k14336_bf16 | bf16 | 2.116 | max-tf32 | tf32 | yes | 4.728 | 0.45 |
| pj_m2048_n4096_k4096 | f32 | 1.832 | max-bf16 | bf16 | yes | 0.6663 | 2.75 |
| pj_m2048_n4096_k4096 | f32 | 1.832 | max-cg-bf16 | bf16 | yes | 0.6586 | 2.78 |
| pj_m2048_n4096_k4096 | f32 | 1.832 | max-cg-tf32 | tf32 | yes | 1.302 | 1.41 |
| pj_m2048_n4096_k4096 | f32 | 1.832 | max-tf32 | tf32 | yes | 1.311 | 1.40 |
| pj_m2048_n4096_k4096_bf16 | bf16 | 0.6466 | max-cg-tf32 | tf32 | yes | 1.307 | 0.49 |
| pj_m2048_n4096_k4096_bf16 | bf16 | 0.6466 | max-tf32 | tf32 | yes | 1.31 | 0.49 |
| pj_m2048_n6144_k4096 | f32 | 2.645 | max-bf16 | bf16 | yes | 0.9508 | 2.78 |
| pj_m2048_n6144_k4096 | f32 | 2.645 | max-cg-bf16 | bf16 | yes | 0.9391 | 2.82 |
| pj_m2048_n6144_k4096 | f32 | 2.645 | max-cg-tf32 | tf32 | yes | 1.859 | 1.42 |
| pj_m2048_n6144_k4096 | f32 | 2.645 | max-tf32 | tf32 | yes | 1.885 | 1.40 |
| pj_m2048_n6144_k4096_bf16 | bf16 | 0.9383 | max-cg-tf32 | tf32 | yes | 1.857 | 0.51 |
| pj_m2048_n6144_k4096_bf16 | bf16 | 0.9383 | max-tf32 | tf32 | yes | 1.895 | 0.50 |
| llm_blkdec_b1_l4096 | f32 | 1.074 | max | f32-proj+tf32-attn | outside | 1.136 | 0.94 |
| llm_blkdec_b1_l4096 | f32 | 1.074 | max-bf16 | bf16 | outside | 0.5841 | 1.84 |
| llm_blkdec_b1_l4096 | f32 | 1.074 | max-bf16-np1 | bf16 | yes | 0.6085 | 1.76 |
| llm_blkdec_b1_l4096 | f32 | 1.074 | max-cg | f32-proj+tf32-attn | outside | 1.077 | 1.00 |
| llm_blkdec_b1_l4096 | f32 | 1.074 | max-cg-bf16 | bf16 | outside | 0.5453 | 1.97 |
| llm_blkdec_b1_l4096 | f32 | 1.074 | max-cg-bf16-np1 | bf16 | yes | 0.6108 | 1.76 |
| llm_blkdec_b1_l4096 | f32 | 1.074 | max-cg-np1 | f32-proj+tf32-attn | yes | 1.167 | 0.92 |
| llm_blkdec_b1_l4096 | f32 | 1.074 | max-np1 | f32-proj+tf32-attn | yes | 1.163 | 0.92 |
| llm_blkpre_t2048 | f32 | 26.39 | max-bf16 | bf16 | yes | 8.986 | 2.94 |
| llm_blkpre_t2048 | f32 | 26.39 | max-cg-bf16 | bf16 | yes | 9.091 | 2.90 |
| llm_blkpre_t2048 | f32 | 26.39 | max-cg-tf32 | tf32 | yes | 19.56 | 1.35 |
| llm_blkpre_t2048 | f32 | 26.39 | max-tf32 | tf32 | yes | 19.55 | 1.35 |
| llm_blkpre_t2048 | f32 | 26.39 | max-x3 | f32x3-proj+tf32-attn | yes | 55.9 | 0.47 |
| llm_blkpre_t2048 | f32 | 26.39 | max-x3-cg | f32x3-proj+tf32-attn | yes | 55.66 | 0.47 |
| llm_dec_b1_l2048 | f32 | 0.2149 | max | f32-proj+tf32-attn | yes | 0.2347 | 0.92 |
| llm_dec_b1_l2048 | f32 | 0.2149 | max-bf16 | bf16 | yes | 0.123 | 1.75 |
| llm_dec_b1_l2048 | f32 | 0.2149 | max-bf16-np1 | bf16 | yes | 0.1546 | 1.39 |
| llm_dec_b1_l2048 | f32 | 0.2149 | max-cg | f32-proj+tf32-attn | yes | 0.2389 | 0.90 |
| llm_dec_b1_l2048 | f32 | 0.2149 | max-cg-bf16 | bf16 | yes | 0.1271 | 1.69 |
| llm_dec_b1_l2048 | f32 | 0.2149 | max-cg-bf16-np1 | bf16 | yes | 0.159 | 1.35 |
| llm_dec_b1_l2048 | f32 | 0.2149 | max-cg-np1 | f32-proj+tf32-attn | yes | 0.2782 | 0.77 |
| llm_dec_b1_l2048 | f32 | 0.2149 | max-np1 | f32-proj+tf32-attn | yes | 0.274 | 0.78 |
| llm_dec_b1_l8192 | f32 | 0.2854 | max | f32-proj+tf32-attn | yes | 0.2978 | 0.96 |
| llm_dec_b1_l8192 | f32 | 0.2854 | max-bf16 | bf16 | yes | 0.1542 | 1.85 |
| llm_dec_b1_l8192 | f32 | 0.2854 | max-bf16-np1 | bf16 | yes | 0.2782 | 1.03 |
| llm_dec_b1_l8192 | f32 | 0.2854 | max-cg | f32-proj+tf32-attn | yes | 0.2909 | 0.98 |
| llm_dec_b1_l8192 | f32 | 0.2854 | max-cg-bf16 | bf16 | yes | 0.165 | 1.73 |
| llm_dec_b1_l8192 | f32 | 0.2854 | max-cg-bf16-np1 | bf16 | yes | 0.2822 | 1.01 |
| llm_dec_b1_l8192 | f32 | 0.2854 | max-cg-np1 | f32-proj+tf32-attn | yes | 0.478 | 0.60 |
| llm_dec_b1_l8192 | f32 | 0.2854 | max-np1 | f32-proj+tf32-attn | yes | 0.4775 | 0.60 |
| llm_dec_b32_l2048 | f32 | 0.8497 | max-bf16 | bf16 | yes | 0.4516 | 1.88 |
| llm_dec_b32_l2048 | f32 | 0.8497 | max-cg-bf16 | bf16 | yes | 0.4534 | 1.87 |
| llm_dec_b32_l2048 | f32 | 0.8497 | max-cg-tf32 | tf32 | yes | 0.8969 | 0.95 |
| llm_dec_b32_l2048 | f32 | 0.8497 | max-tf32 | tf32 | yes | 0.894 | 0.95 |
| llm_dec_b32_l2048 | f32 | 0.8497 | max-x3 | f32x3-proj+tf32-attn | yes | 1.148 | 0.74 |
| llm_dec_b32_l2048 | f32 | 0.8497 | max-x3-cg | f32x3-proj+tf32-attn | yes | 1.158 | 0.73 |
| llm_dec_b32_l8192 | f32 | 2.758 | max-bf16 | bf16 | yes | 1.378 | 2.00 |
| llm_dec_b32_l8192 | f32 | 2.758 | max-cg-bf16 | bf16 | yes | 1.378 | 2.00 |
| llm_dec_b32_l8192 | f32 | 2.758 | max-cg-tf32 | tf32 | yes | 2.754 | 1.00 |
| llm_dec_b32_l8192 | f32 | 2.758 | max-tf32 | tf32 | yes | 2.754 | 1.00 |
| llm_dec_b32_l8192 | f32 | 2.758 | max-x3 | f32x3-proj+tf32-attn | yes | 3.007 | 0.92 |
| llm_dec_b32_l8192 | f32 | 2.758 | max-x3-cg | f32x3-proj+tf32-attn | yes | 3.001 | 0.92 |
| llm_dec_b8_l2048 | f32 | 0.391 | max-bf16 | bf16 | yes | 0.216 | 1.81 |
| llm_dec_b8_l2048 | f32 | 0.391 | max-cg-bf16 | bf16 | yes | 0.2191 | 1.78 |
| llm_dec_b8_l2048 | f32 | 0.391 | max-cg-tf32 | tf32 | yes | 0.4185 | 0.93 |
| llm_dec_b8_l2048 | f32 | 0.391 | max-tf32 | tf32 | yes | 0.4089 | 0.96 |
| llm_dec_b8_l2048 | f32 | 0.391 | max-x3 | f32x3-proj+tf32-attn | yes | 0.6541 | 0.60 |
| llm_dec_b8_l2048 | f32 | 0.391 | max-x3-cg | f32x3-proj+tf32-attn | yes | 0.6554 | 0.60 |
| llm_dec_b8_l8192 | f32 | 0.9046 | max-bf16 | bf16 | yes | 0.4516 | 2.00 |
| llm_dec_b8_l8192 | f32 | 0.9046 | max-cg-bf16 | bf16 | yes | 0.4518 | 2.00 |
| llm_dec_b8_l8192 | f32 | 0.9046 | max-cg-tf32 | tf32 | yes | 0.8746 | 1.03 |
| llm_dec_b8_l8192 | f32 | 0.9046 | max-tf32 | tf32 | yes | 0.8778 | 1.03 |
| llm_dec_b8_l8192 | f32 | 0.9046 | max-x3 | f32x3-proj+tf32-attn | yes | 1.123 | 0.81 |
| llm_dec_b8_l8192 | f32 | 0.9046 | max-x3-cg | f32x3-proj+tf32-attn | yes | 1.124 | 0.80 |
| llm_pre_t2048 | f32 | 6.862 | max-bf16 | bf16 | yes | 2.136 | 3.21 |
| llm_pre_t2048 | f32 | 6.862 | max-cg-bf16 | bf16 | yes | 2.076 | 3.31 |
| llm_pre_t2048 | f32 | 6.862 | max-cg-tf32 | tf32 | yes | 4.735 | 1.45 |
| llm_pre_t2048 | f32 | 6.862 | max-tf32 | tf32 | yes | 4.787 | 1.43 |
| llm_pre_t2048 | f32 | 6.862 | max-x3 | f32x3-proj+tf32-attn | yes | 11.75 | 0.58 |
| llm_pre_t2048 | f32 | 6.862 | max-x3-cg | f32x3-proj+tf32-attn | yes | 11.69 | 0.59 |
| llm_pre_t8192 | f32 | 47.55 | max-bf16 | bf16 | yes | 11.99 | 3.96 |
| llm_pre_t8192 | f32 | 47.55 | max-cg-bf16 | bf16 | yes | 11.98 | 3.97 |
| llm_pre_t8192 | f32 | 47.55 | max-cg-tf32 | tf32 | yes | 29.04 | 1.64 |
| llm_pre_t8192 | f32 | 47.55 | max-tf32 | tf32 | yes | 29.26 | 1.63 |
| llm_pre_t8192 | f32 | 47.55 | max-x3 | f32x3-proj+tf32-attn | yes | 56.83 | 0.84 |
| llm_pre_t8192 | f32 | 47.55 | max-x3-cg | f32x3-proj+tf32-attn | yes | 56.4 | 0.84 |
| mlp2_2048 | f32 | 1.823 | max-cg-tf32 | tf32 | outside | 1.404 | 1.30 |
| mlp2_2048 | f32 | 1.823 | max-tf32 | tf32 | outside | 1.408 | 1.30 |
| mlp_2048 | f32 | 0.8817 | max-cg-tf32 | tf32 | outside | 0.6979 | 1.26 |
| mlp_2048 | f32 | 0.8817 | max-tf32 | tf32 | outside | 0.7264 | 1.21 |
| mlp_512 | f32 | 0.04053 | max-cg-tf32 | tf32 | yes | 0.0618 | 0.66 |
| mlp_512 | f32 | 0.04053 | max-tf32 | tf32 | yes | 0.0697 | 0.58 |
| smlp_4096_256_1024 | f32 | 0.1575 | max-cg-tf32 | tf32 | outside | 0.1213 | 1.30 |
| smlp_4096_256_1024 | f32 | 0.1575 | max-tf32 | tf32 | outside | 0.1312 | 1.20 |

## No Mojo leg at the row's precision: 17 rows

`llm_blkdec_b1_l4096`, `llm_blkdec_b1_l4096_f8w`, `llm_blkpre_t2048`, `llm_dec_b1_l2048`, `llm_dec_b1_l2048_f8w`, `llm_dec_b1_l8192`, `llm_dec_b1_l8192_f8w`, `llm_dec_b32_l2048`, `llm_dec_b32_l2048_f8w`, `llm_dec_b32_l8192`, `llm_dec_b32_l8192_f8w`, `llm_dec_b8_l2048`, `llm_dec_b8_l2048_f8w`, `llm_dec_b8_l8192`, `llm_dec_b8_l8192_f8w`, `llm_pre_t2048`, `llm_pre_t8192`

