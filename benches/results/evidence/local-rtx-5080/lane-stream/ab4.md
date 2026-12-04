# lane-stream + split-skip A/B, the refined per-SM rate (bundle ab4: lanes b1 s4; forced b4xkb16 s16; MAX legs in the session)

| stem | arm | ON ms | arm ms | arm/ON [95 %] | p | null/ON [95 %] | n |
| --- | --- | ---: | ---: | --- | ---: | --- | ---: |
| pt_llm_blkdec_b1_l4096 | off-lane-stream | 16.5499 | 16.2438 | 0.982 [0.981, 0.982] | 2.9e-11 | 1.000 [1.000, 1.000] | 30/30 |
| pt_llm_blkdec_b1_l4096 | off-split-skip | 16.5499 | 16.4333 | 0.993 [0.993, 0.993] | 2.9e-11 | 1.000 [1.000, 1.000] | 30/30 |
| pt_llm_blkdec_b1_l4096_bf16w | off-lane-stream | 9.6270 | 9.3373 | 0.970 [0.969, 0.970] | 2.9e-11 | 1.000 [1.000, 1.001] | 30/30 |
| pt_llm_blkdec_b1_l4096_bf16w | off-split-skip | 9.6270 | 9.5824 | 0.995 [0.995, 0.996] | 2.9e-11 | 1.000 [1.000, 1.001] | 30/30 |
| pt_llm_blkdec_b1_l4096_f8w | off-lane-stream | 5.3854 | 5.0901 | 0.945 [0.945, 0.946] | 2.9e-11 | 1.000 [0.999, 1.000] | 30/30 |
| pt_llm_blkdec_b1_l4096_f8w | off-split-skip | 5.3854 | 5.2725 | 0.979 [0.979, 0.980] | 2.9e-11 | 1.000 [0.999, 1.000] | 30/30 |
| pt_llm_blkdec_b1_l4096_pv | off-lane-stream | 16.5387 | 16.2394 | 0.982 [0.982, 0.982] | 2.9e-11 | 1.000 [1.000, 1.000] | 30/30 |
| pt_llm_blkdec_b1_l4096_pv | off-split-skip | 16.5387 | 16.4401 | 0.994 [0.994, 0.994] | 2.9e-11 | 1.000 [1.000, 1.000] | 30/30 |
| pt_llm_dec_b1_l2048 | off-lane-stream | 3.5426 | 3.3900 | 0.957 [0.956, 0.957] | 2.9e-11 | 1.000 [1.000, 1.000] | 30/30 |
| pt_llm_dec_b1_l2048 | off-split-skip | 3.5426 | 3.4845 | 0.984 [0.983, 0.984] | 2.9e-11 | 1.000 [1.000, 1.000] | 30/30 |
| pt_llm_dec_b1_l2048 | on-f-stream-4x16x1x16x128 | 3.5426 | 3.4011 | 0.960 [0.960, 0.961] | 2.9e-11 | 1.000 [1.000, 1.000] | 30/30 |
| pt_llm_dec_b1_l2048_bf16w | off-lane-stream | 2.1492 | 2.0069 | 0.934 [0.933, 0.935] | 2.9e-11 | 1.000 [0.999, 1.000] | 30/30 |
| pt_llm_dec_b1_l2048_bf16w | off-split-skip | 2.1492 | 2.0971 | 0.976 [0.975, 0.977] | 2.9e-11 | 1.000 [0.999, 1.000] | 30/30 |
| pt_llm_dec_b1_l2048_f8w | off-lane-stream | 0.6899 | 0.6777 | 0.982 [0.981, 0.984] | 2.9e-11 | 1.000 [0.998, 1.002] | 30/30 |
| pt_llm_dec_b1_l2048_f8w | off-split-skip | 0.6899 | 0.8181 | 1.186 [1.184, 1.188] | 2.9e-11 | 1.000 [0.998, 1.002] | 30/30 |
| pt_llm_dec_b1_l2048_pv | off-lane-stream | 3.5445 | 3.3921 | 0.957 [0.956, 0.958] | 2.9e-11 | 1.000 [0.999, 1.001] | 30/30 |
| pt_llm_dec_b1_l2048_pv | off-split-skip | 3.5445 | 3.4840 | 0.983 [0.982, 0.984] | 2.9e-11 | 1.000 [0.999, 1.001] | 30/30 |
| pt_llm_dec_b1_l8192 | off-lane-stream | 5.0158 | 4.3147 | 0.860 [0.860, 0.861] | 2.9e-11 | 1.000 [0.999, 1.001] | 30/30 |
| pt_llm_dec_b1_l8192 | off-split-skip | 5.0158 | 4.5482 | 0.907 [0.906, 0.907] | 2.9e-11 | 1.000 [0.999, 1.001] | 30/30 |
| pt_llm_dec_b1_l8192_bf16w | off-lane-stream | 3.5818 | 2.9223 | 0.816 [0.815, 0.817] | 2.9e-11 | 1.000 [0.998, 1.001] | 30/30 |
| pt_llm_dec_b1_l8192_bf16w | off-split-skip | 3.5818 | 3.1675 | 0.884 [0.884, 0.885] | 2.9e-11 | 1.000 [0.998, 1.001] | 30/30 |
| pt_llm_dec_b1_l8192_f8w | off-lane-stream | 2.8431 | 2.2220 | 0.782 [0.781, 0.782] | 2.9e-11 | 1.001 [0.999, 1.002] | 30/30 |
| pt_llm_dec_b1_l8192_f8w | off-split-skip | 2.8431 | 2.4104 | 0.848 [0.847, 0.849] | 2.9e-11 | 1.001 [0.999, 1.002] | 30/30 |
| pt_llm_dec_b1_l8192_pv | off-lane-stream | 5.0192 | 4.3123 | 0.859 [0.858, 0.861] | 2.9e-11 | 0.999 [0.998, 1.001] | 30/30 |
| pt_llm_dec_b1_l8192_pv | off-split-skip | 5.0192 | 4.5493 | 0.906 [0.906, 0.908] | 2.9e-11 | 0.999 [0.998, 1.001] | 30/30 |

| stem | leg | within | leg ms | Mapal arm | Mapal ms | leg/Mapal [95 %] | p |
| --- | --- | --- | ---: | --- | ---: | --- | ---: |
| pt_llm_blkdec_b1_l4096 | max | no | 16.2554 | off-lane-stream | 16.2438 | 1.001 [1.000, 1.002] | 0.013 |
| pt_llm_blkdec_b1_l4096 | max | no | 16.2554 | off-split-skip | 16.4333 | 0.989 [0.989, 0.990] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096 | max | no | 16.2554 | on | 16.5499 | 0.982 [0.982, 0.983] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096 | max-bf16 | no | 8.3624 | off-lane-stream | 16.2438 | 0.515 [0.514, 0.515] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096 | max-bf16 | no | 8.3624 | off-split-skip | 16.4333 | 0.509 [0.509, 0.509] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096 | max-bf16 | no | 8.3624 | on | 16.5499 | 0.505 [0.505, 0.506] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096 | max-cg | no | 16.3199 | off-lane-stream | 16.2438 | 1.005 [1.004, 1.005] | 5.3e-10 |
| pt_llm_blkdec_b1_l4096 | max-cg | no | 16.3199 | off-split-skip | 16.4333 | 0.993 [0.993, 0.993] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096 | max-cg | no | 16.3199 | on | 16.5499 | 0.986 [0.986, 0.986] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096 | max-cg-bf16 | no | 8.3604 | off-lane-stream | 16.2438 | 0.515 [0.514, 0.516] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096 | max-cg-bf16 | no | 8.3604 | off-split-skip | 16.4333 | 0.509 [0.508, 0.510] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096 | max-cg-bf16 | no | 8.3604 | on | 16.5499 | 0.505 [0.504, 0.506] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096_bf16w | max-bf16 | no | 8.3582 | off-lane-stream | 9.3373 | 0.895 [0.894, 0.896] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096_bf16w | max-bf16 | no | 8.3582 | off-split-skip | 9.5824 | 0.872 [0.871, 0.873] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096_bf16w | max-bf16 | no | 8.3582 | on | 9.6270 | 0.868 [0.867, 0.869] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096_bf16w | max-cg-bf16 | no | 8.3691 | off-lane-stream | 9.3373 | 0.896 [0.895, 0.898] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096_bf16w | max-cg-bf16 | no | 8.3691 | off-split-skip | 9.5824 | 0.873 [0.872, 0.875] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096_bf16w | max-cg-bf16 | no | 8.3691 | on | 9.6270 | 0.869 [0.868, 0.871] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max | yes | 3.6394 | off-lane-stream | 3.3900 | 1.074 [1.070, 1.077] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max | yes | 3.6394 | off-split-skip | 3.4845 | 1.044 [1.041, 1.047] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max | yes | 3.6394 | on | 3.5426 | 1.027 [1.024, 1.030] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max | yes | 3.6394 | on-f-stream-4x16x1x16x128 | 3.4011 | 1.070 [1.066, 1.073] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-bf16 | yes | 1.9778 | off-lane-stream | 3.3900 | 0.583 [0.579, 0.588] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-bf16 | yes | 1.9778 | off-split-skip | 3.4845 | 0.568 [0.564, 0.572] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-bf16 | yes | 1.9778 | on | 3.5426 | 0.558 [0.554, 0.562] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-bf16 | yes | 1.9778 | on-f-stream-4x16x1x16x128 | 3.4011 | 0.582 [0.577, 0.586] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-cg | yes | 3.5888 | off-lane-stream | 3.3900 | 1.059 [1.056, 1.068] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-cg | yes | 3.5888 | off-split-skip | 3.4845 | 1.030 [1.028, 1.039] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-cg | yes | 3.5888 | on | 3.5426 | 1.013 [1.011, 1.022] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-cg | yes | 3.5888 | on-f-stream-4x16x1x16x128 | 3.4011 | 1.055 [1.053, 1.064] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-cg-bf16 | yes | 1.9512 | off-lane-stream | 3.3900 | 0.576 [0.575, 0.577] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-cg-bf16 | yes | 1.9512 | off-split-skip | 3.4845 | 0.560 [0.559, 0.561] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-cg-bf16 | yes | 1.9512 | on | 3.5426 | 0.551 [0.550, 0.552] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-cg-bf16 | yes | 1.9512 | on-f-stream-4x16x1x16x128 | 3.4011 | 0.574 [0.573, 0.575] | 2.9e-11 |
| pt_llm_dec_b1_l2048_bf16w | max-bf16 | yes | 1.9738 | off-lane-stream | 2.0069 | 0.984 [0.973, 0.991] | 1.9e-10 |
| pt_llm_dec_b1_l2048_bf16w | max-bf16 | yes | 1.9738 | off-split-skip | 2.0971 | 0.941 [0.931, 0.948] | 2.9e-11 |
| pt_llm_dec_b1_l2048_bf16w | max-bf16 | yes | 1.9738 | on | 2.1492 | 0.918 [0.909, 0.925] | 2.9e-11 |
| pt_llm_dec_b1_l2048_bf16w | max-cg-bf16 | yes | 1.9469 | off-lane-stream | 2.0069 | 0.970 [0.969, 0.971] | 2.9e-11 |
| pt_llm_dec_b1_l2048_bf16w | max-cg-bf16 | yes | 1.9469 | off-split-skip | 2.0971 | 0.928 [0.927, 0.929] | 2.9e-11 |
| pt_llm_dec_b1_l2048_bf16w | max-cg-bf16 | yes | 1.9469 | on | 2.1492 | 0.906 [0.905, 0.907] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max | yes | 4.4027 | off-lane-stream | 4.3147 | 1.020 [1.015, 1.023] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max | yes | 4.4027 | off-split-skip | 4.5482 | 0.968 [0.963, 0.971] | 5.3e-10 |
| pt_llm_dec_b1_l8192 | max | yes | 4.4027 | on | 5.0158 | 0.878 [0.873, 0.880] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-bf16 | yes | 2.2973 | off-lane-stream | 4.3147 | 0.532 [0.531, 0.535] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-bf16 | yes | 2.2973 | off-split-skip | 4.5482 | 0.505 [0.504, 0.507] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-bf16 | yes | 2.2973 | on | 5.0158 | 0.458 [0.457, 0.460] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-cg | yes | 4.4618 | off-lane-stream | 4.3147 | 1.034 [1.030, 1.039] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-cg | yes | 4.4618 | off-split-skip | 4.5482 | 0.981 [0.977, 0.986] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-cg | yes | 4.4618 | on | 5.0158 | 0.890 [0.886, 0.894] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-cg-bf16 | yes | 2.3481 | off-lane-stream | 4.3147 | 0.544 [0.544, 0.547] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-cg-bf16 | yes | 2.3481 | off-split-skip | 4.5482 | 0.516 [0.516, 0.519] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-cg-bf16 | yes | 2.3481 | on | 5.0158 | 0.468 [0.468, 0.471] | 2.9e-11 |
| pt_llm_dec_b1_l8192_bf16w | max-bf16 | yes | 2.3185 | off-lane-stream | 2.9223 | 0.793 [0.787, 0.796] | 2.9e-11 |
| pt_llm_dec_b1_l8192_bf16w | max-bf16 | yes | 2.3185 | off-split-skip | 3.1675 | 0.732 [0.726, 0.734] | 2.9e-11 |
| pt_llm_dec_b1_l8192_bf16w | max-bf16 | yes | 2.3185 | on | 3.5818 | 0.647 [0.642, 0.649] | 2.9e-11 |
| pt_llm_dec_b1_l8192_bf16w | max-cg-bf16 | yes | 2.3689 | off-lane-stream | 2.9223 | 0.811 [0.807, 0.819] | 2.9e-11 |
| pt_llm_dec_b1_l8192_bf16w | max-cg-bf16 | yes | 2.3689 | off-split-skip | 3.1675 | 0.748 [0.744, 0.755] | 2.9e-11 |
| pt_llm_dec_b1_l8192_bf16w | max-cg-bf16 | yes | 2.3689 | on | 3.5818 | 0.661 [0.658, 0.668] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096 | max-np1 | yes | 17.6760 | off-lane-stream | 16.2438 | 1.088 [1.088, 1.089] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096 | max-np1 | yes | 17.6760 | off-split-skip | 16.4333 | 1.076 [1.075, 1.076] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096 | max-np1 | yes | 17.6760 | on | 16.5499 | 1.068 [1.068, 1.068] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096 | max-bf16-np1 | yes | 9.3027 | off-lane-stream | 16.2438 | 0.573 [0.572, 0.574] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096 | max-bf16-np1 | yes | 9.3027 | off-split-skip | 16.4333 | 0.566 [0.565, 0.567] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096 | max-bf16-np1 | yes | 9.3027 | on | 16.5499 | 0.562 [0.561, 0.563] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096 | max-cg-np1 | yes | 17.7157 | off-lane-stream | 16.2438 | 1.091 [1.090, 1.091] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096 | max-cg-np1 | yes | 17.7157 | off-split-skip | 16.4333 | 1.078 [1.077, 1.079] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096 | max-cg-np1 | yes | 17.7157 | on | 16.5499 | 1.070 [1.070, 1.071] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096 | max-cg-bf16-np1 | yes | 9.3404 | off-lane-stream | 16.2438 | 0.575 [0.575, 0.575] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096 | max-cg-bf16-np1 | yes | 9.3404 | off-split-skip | 16.4333 | 0.568 [0.568, 0.569] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096 | max-cg-bf16-np1 | yes | 9.3404 | on | 16.5499 | 0.564 [0.564, 0.565] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096_bf16w | max-bf16-np1 | yes | 9.2982 | off-lane-stream | 9.3373 | 0.996 [0.995, 0.998] | 2.3e-08 |
| pt_llm_blkdec_b1_l4096_bf16w | max-bf16-np1 | yes | 9.2982 | off-split-skip | 9.5824 | 0.970 [0.969, 0.972] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096_bf16w | max-bf16-np1 | yes | 9.2982 | on | 9.6270 | 0.966 [0.965, 0.968] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096_bf16w | max-cg-bf16-np1 | yes | 9.3681 | off-lane-stream | 9.3373 | 1.003 [1.002, 1.004] | 1.1e-06 |
| pt_llm_blkdec_b1_l4096_bf16w | max-cg-bf16-np1 | yes | 9.3681 | off-split-skip | 9.5824 | 0.978 [0.976, 0.978] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096_bf16w | max-cg-bf16-np1 | yes | 9.3681 | on | 9.6270 | 0.973 [0.972, 0.974] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-np1 | yes | 4.2154 | off-lane-stream | 3.3900 | 1.243 [1.241, 1.249] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-np1 | yes | 4.2154 | off-split-skip | 3.4845 | 1.210 [1.208, 1.215] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-np1 | yes | 4.2154 | on | 3.5426 | 1.190 [1.188, 1.195] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-np1 | yes | 4.2154 | on-f-stream-4x16x1x16x128 | 3.4011 | 1.239 [1.237, 1.245] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-bf16-np1 | yes | 2.3543 | off-lane-stream | 3.3900 | 0.694 [0.693, 0.697] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-bf16-np1 | yes | 2.3543 | off-split-skip | 3.4845 | 0.676 [0.674, 0.678] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-bf16-np1 | yes | 2.3543 | on | 3.5426 | 0.665 [0.663, 0.667] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-bf16-np1 | yes | 2.3543 | on-f-stream-4x16x1x16x128 | 3.4011 | 0.692 [0.691, 0.695] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-cg-np1 | yes | 4.2729 | off-lane-stream | 3.3900 | 1.260 [1.251, 1.263] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-cg-np1 | yes | 4.2729 | off-split-skip | 3.4845 | 1.226 [1.217, 1.228] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-cg-np1 | yes | 4.2729 | on | 3.5426 | 1.206 [1.197, 1.208] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-cg-np1 | yes | 4.2729 | on-f-stream-4x16x1x16x128 | 3.4011 | 1.256 [1.247, 1.258] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-cg-bf16-np1 | yes | 2.4027 | off-lane-stream | 3.3900 | 0.709 [0.704, 0.715] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-cg-bf16-np1 | yes | 2.4027 | off-split-skip | 3.4845 | 0.690 [0.684, 0.695] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-cg-bf16-np1 | yes | 2.4027 | on | 3.5426 | 0.678 [0.673, 0.684] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-cg-bf16-np1 | yes | 2.4027 | on-f-stream-4x16x1x16x128 | 3.4011 | 0.706 [0.701, 0.712] | 2.9e-11 |
| pt_llm_dec_b1_l2048_bf16w | max-bf16-np1 | yes | 2.3514 | off-lane-stream | 2.0069 | 1.172 [1.163, 1.176] | 2.9e-11 |
| pt_llm_dec_b1_l2048_bf16w | max-bf16-np1 | yes | 2.3514 | off-split-skip | 2.0971 | 1.121 [1.113, 1.126] | 2.9e-11 |
| pt_llm_dec_b1_l2048_bf16w | max-bf16-np1 | yes | 2.3514 | on | 2.1492 | 1.094 [1.086, 1.098] | 2.9e-11 |
| pt_llm_dec_b1_l2048_bf16w | max-cg-bf16-np1 | yes | 2.3840 | off-lane-stream | 2.0069 | 1.188 [1.185, 1.198] | 2.9e-11 |
| pt_llm_dec_b1_l2048_bf16w | max-cg-bf16-np1 | yes | 2.3840 | off-split-skip | 2.0971 | 1.137 [1.134, 1.146] | 2.9e-11 |
| pt_llm_dec_b1_l2048_bf16w | max-cg-bf16-np1 | yes | 2.3840 | on | 2.1492 | 1.109 [1.106, 1.118] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-np1 | yes | 7.2738 | off-lane-stream | 4.3147 | 1.686 [1.682, 1.690] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-np1 | yes | 7.2738 | off-split-skip | 4.5482 | 1.599 [1.596, 1.604] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-np1 | yes | 7.2738 | on | 5.0158 | 1.450 [1.447, 1.454] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-bf16-np1 | yes | 4.2908 | off-lane-stream | 4.3147 | 0.994 [0.990, 0.998] | 0.00088 |
| pt_llm_dec_b1_l8192 | max-bf16-np1 | yes | 4.2908 | off-split-skip | 4.5482 | 0.943 [0.939, 0.947] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-bf16-np1 | yes | 4.2908 | on | 5.0158 | 0.855 [0.852, 0.859] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-cg-np1 | yes | 7.3310 | off-lane-stream | 4.3147 | 1.699 [1.696, 1.701] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-cg-np1 | yes | 7.3310 | off-split-skip | 4.5482 | 1.612 [1.609, 1.613] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-cg-np1 | yes | 7.3310 | on | 5.0158 | 1.462 [1.459, 1.463] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-cg-bf16-np1 | yes | 4.3601 | off-lane-stream | 4.3147 | 1.011 [1.003, 1.015] | 1.7e-05 |
| pt_llm_dec_b1_l8192 | max-cg-bf16-np1 | yes | 4.3601 | off-split-skip | 4.5482 | 0.959 [0.951, 0.963] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-cg-bf16-np1 | yes | 4.3601 | on | 5.0158 | 0.869 [0.863, 0.873] | 2.9e-11 |
| pt_llm_dec_b1_l8192_bf16w | max-bf16-np1 | yes | 4.2629 | off-lane-stream | 2.9223 | 1.459 [1.457, 1.463] | 2.9e-11 |
| pt_llm_dec_b1_l8192_bf16w | max-bf16-np1 | yes | 4.2629 | off-split-skip | 3.1675 | 1.346 [1.344, 1.350] | 2.9e-11 |
| pt_llm_dec_b1_l8192_bf16w | max-bf16-np1 | yes | 4.2629 | on | 3.5818 | 1.190 [1.189, 1.194] | 2.9e-11 |
| pt_llm_dec_b1_l8192_bf16w | max-cg-bf16-np1 | yes | 4.3826 | off-lane-stream | 2.9223 | 1.500 [1.494, 1.501] | 2.9e-11 |
| pt_llm_dec_b1_l8192_bf16w | max-cg-bf16-np1 | yes | 4.3826 | off-split-skip | 3.1675 | 1.384 [1.378, 1.385] | 2.9e-11 |
| pt_llm_dec_b1_l8192_bf16w | max-cg-bf16-np1 | yes | 4.3826 | on | 3.5818 | 1.224 [1.219, 1.225] | 2.9e-11 |
