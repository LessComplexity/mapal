# Final item-2 A/B (bundle ab5, 20:38-20:56, alone on the GPU; MAX legs 21:00-21:02)

Arms: `on` = lanes at the panel batch (`b4xkb32:rt1g32t256:ln8:cp:s4`, before the final admission); `off-lane-stream` = the row groups' masked split `b4xkb32:rt1g32t128:cp:s8` — **the shipped emission** (text-equal, checked); `off-split-skip`; `off-lane-stream+split-skip` = the state before this step (the split realization).

## split-skip: before (off-lane-stream+split-skip) / shipped (off-lane-stream)

| stem | off-lane-stream ms | off-lane-stream+split-skip ms | off-lane-stream+split-skip / off-lane-stream [95 %] | p | null / on [95 %] |
| --- | ---: | ---: | --- | ---: | --- |
| pt_llm_blkdec_b1_l4096 | 16.3272 | 17.0201 | 1.042 [0.898, 1.154] | 0.0016 | 1.000 [0.871, 1.139] |
| pt_llm_blkdec_b1_l4096_bf16w | 9.3279 | 9.5967 | 1.029 [1.028, 1.029] | 2.6e-06 | 1.001 [1.000, 1.001] |
| pt_llm_blkdec_b1_l4096_f8w | 5.3225 | 5.8986 | 1.108 [1.017, 1.161] | 0.00014 | 0.999 [0.899, 1.053] |
| pt_llm_blkdec_b1_l4096_pv | 16.3215 | 18.7823 | 1.151 [1.096, 1.157] | 1.8e-05 | 1.067 [0.873, 1.150] |
| pt_llm_dec_b1_l2048 | 3.4091 | 3.5247 | 1.034 [0.954, 1.133] | 0.00037 | 1.000 [0.994, 1.002] |
| pt_llm_dec_b1_l2048_bf16w | 2.0201 | 2.1008 | 1.040 [1.037, 1.043] | 5.3e-10 | 0.997 [0.995, 1.000] |
| pt_llm_dec_b1_l2048_f8w | 0.6672 | 0.6980 | 1.046 [1.044, 1.049] | 3.8e-08 | 0.997 [0.989, 1.004] |
| pt_llm_dec_b1_l2048_pv | 3.4074 | 3.5159 | 1.032 [1.015, 1.072] | 5.1e-05 | 0.999 [0.934, 1.070] |
| pt_llm_dec_b1_l8192 | 4.3174 | 4.5667 | 1.058 [1.057, 1.058] | 2.9e-11 | 1.000 [1.000, 1.001] |
| pt_llm_dec_b1_l8192_bf16w | 2.9451 | 3.1764 | 1.079 [1.014, 1.191] | 0.00012 | 1.000 [0.886, 1.006] |
| pt_llm_dec_b1_l8192_f8w | 2.2268 | 2.5460 | 1.143 [1.084, 1.258] | 3.2e-06 | 0.999 [0.995, 1.004] |
| pt_llm_dec_b1_l8192_pv | 4.3215 | 4.5650 | 1.056 [1.056, 1.057] | 2.9e-11 | 1.000 [1.000, 1.000] |

## every arm against `on`

| stem | arm | ON ms | arm ms | arm/ON [95 %] | p | null/ON [95 %] | n |
| --- | --- | ---: | ---: | --- | ---: | --- | ---: |
| pt_llm_blkdec_b1_l4096 | off-lane-stream | 16.3375 | 16.3272 | 0.999 [0.870, 1.146] | 0.03 | 1.000 [0.871, 1.139] | 30/30 |
| pt_llm_blkdec_b1_l4096 | off-lane-stream+split-skip | 16.3375 | 17.0201 | 1.042 [0.880, 1.153] | 0.0039 | 1.000 [0.871, 1.139] | 30/30 |
| pt_llm_blkdec_b1_l4096 | off-split-skip | 16.3375 | 16.4936 | 1.010 [0.879, 1.145] | 0.0062 | 1.000 [0.871, 1.139] | 30/30 |
| pt_llm_blkdec_b1_l4096_bf16w | off-lane-stream | 9.3413 | 9.3279 | 0.999 [0.998, 0.999] | 0.00067 | 1.001 [1.000, 1.001] | 30/30 |
| pt_llm_blkdec_b1_l4096_bf16w | off-lane-stream+split-skip | 9.3413 | 9.5967 | 1.027 [1.027, 1.028] | 3.4e-07 | 1.001 [1.000, 1.001] | 30/30 |
| pt_llm_blkdec_b1_l4096_bf16w | off-split-skip | 9.3413 | 9.5974 | 1.027 [1.026, 1.028] | 2.7e-07 | 1.001 [1.000, 1.001] | 30/30 |
| pt_llm_blkdec_b1_l4096_f8w | off-lane-stream | 5.1431 | 5.3225 | 1.035 [0.898, 1.120] | 0.15 | 0.999 [0.899, 1.053] | 30/30 |
| pt_llm_blkdec_b1_l4096_f8w | off-lane-stream+split-skip | 5.1431 | 5.8986 | 1.147 [1.027, 1.156] | 4.2e-05 | 0.999 [0.899, 1.053] | 30/30 |
| pt_llm_blkdec_b1_l4096_f8w | off-split-skip | 5.1431 | 5.2976 | 1.030 [0.927, 1.032] | 0.019 | 0.999 [0.899, 1.053] | 30/30 |
| pt_llm_blkdec_b1_l4096_pv | off-lane-stream | 17.4760 | 16.3215 | 0.934 [0.869, 0.999] | 0.00075 | 1.067 [0.873, 1.150] | 30/30 |
| pt_llm_blkdec_b1_l4096_pv | off-lane-stream+split-skip | 17.4760 | 18.7823 | 1.075 [0.990, 1.155] | 0.0013 | 1.067 [0.873, 1.150] | 30/30 |
| pt_llm_blkdec_b1_l4096_pv | off-split-skip | 17.4760 | 16.5028 | 0.944 [0.879, 1.150] | 0.021 | 1.067 [0.873, 1.150] | 30/30 |
| pt_llm_dec_b1_l2048 | off-lane-stream | 3.4246 | 3.4091 | 0.995 [0.990, 1.079] | 0.044 | 1.000 [0.994, 1.002] | 30/30 |
| pt_llm_dec_b1_l2048 | off-lane-stream+split-skip | 3.4246 | 3.5247 | 1.029 [1.023, 1.128] | 2.8e-06 | 1.000 [0.994, 1.002] | 30/30 |
| pt_llm_dec_b1_l2048 | off-split-skip | 3.4246 | 3.5235 | 1.029 [1.023, 1.068] | 8e-06 | 1.000 [0.994, 1.002] | 30/30 |
| pt_llm_dec_b1_l2048_bf16w | off-lane-stream | 2.0464 | 2.0201 | 0.987 [0.985, 0.989] | 3.7e-09 | 0.997 [0.995, 1.000] | 30/30 |
| pt_llm_dec_b1_l2048_bf16w | off-lane-stream+split-skip | 2.0464 | 2.1008 | 1.027 [1.023, 1.029] | 2.9e-11 | 0.997 [0.995, 1.000] | 30/30 |
| pt_llm_dec_b1_l2048_bf16w | off-split-skip | 2.0464 | 2.1001 | 1.026 [1.023, 1.028] | 2.9e-11 | 0.997 [0.995, 1.000] | 30/30 |
| pt_llm_dec_b1_l2048_f8w | off-lane-stream | 0.6806 | 0.6672 | 0.980 [0.972, 0.984] | 5.8e-08 | 0.997 [0.989, 1.004] | 30/30 |
| pt_llm_dec_b1_l2048_f8w | off-lane-stream+split-skip | 0.6806 | 0.6980 | 1.026 [1.017, 1.030] | 0.00015 | 0.997 [0.989, 1.004] | 30/30 |
| pt_llm_dec_b1_l2048_f8w | off-split-skip | 0.6806 | 0.6983 | 1.026 [1.018, 1.030] | 0.00019 | 0.997 [0.989, 1.004] | 30/30 |
| pt_llm_dec_b1_l2048_pv | off-lane-stream | 3.4240 | 3.4074 | 0.995 [0.930, 1.011] | 0.0047 | 0.999 [0.934, 1.070] | 30/30 |
| pt_llm_dec_b1_l2048_pv | off-lane-stream+split-skip | 3.4240 | 3.5159 | 1.027 [0.960, 1.067] | 0.0021 | 0.999 [0.934, 1.070] | 30/30 |
| pt_llm_dec_b1_l2048_pv | off-split-skip | 3.4240 | 3.5129 | 1.026 [0.960, 1.044] | 0.0016 | 0.999 [0.934, 1.070] | 30/30 |
| pt_llm_dec_b1_l8192 | off-lane-stream | 4.3756 | 4.3174 | 0.987 [0.986, 0.987] | 2.9e-11 | 1.000 [1.000, 1.001] | 30/30 |
| pt_llm_dec_b1_l8192 | off-lane-stream+split-skip | 4.3756 | 4.5667 | 1.044 [1.043, 1.044] | 2.9e-11 | 1.000 [1.000, 1.001] | 30/30 |
| pt_llm_dec_b1_l8192 | off-split-skip | 4.3756 | 4.5665 | 1.044 [1.043, 1.044] | 2.9e-11 | 1.000 [1.000, 1.001] | 30/30 |
| pt_llm_dec_b1_l8192_bf16w | off-lane-stream | 2.9952 | 2.9451 | 0.983 [0.871, 1.045] | 6.6e-05 | 1.000 [0.886, 1.006] | 30/30 |
| pt_llm_dec_b1_l8192_bf16w | off-lane-stream+split-skip | 2.9952 | 3.1764 | 1.060 [0.939, 1.168] | 0.0011 | 1.000 [0.886, 1.006] | 30/30 |
| pt_llm_dec_b1_l8192_bf16w | off-split-skip | 2.9952 | 3.1752 | 1.060 [0.939, 1.173] | 0.0011 | 1.000 [0.886, 1.006] | 30/30 |
| pt_llm_dec_b1_l8192_f8w | off-lane-stream | 2.2666 | 2.2268 | 0.982 [0.979, 0.988] | 0.00048 | 0.999 [0.995, 1.004] | 30/30 |
| pt_llm_dec_b1_l8192_f8w | off-lane-stream+split-skip | 2.2666 | 2.5460 | 1.123 [1.067, 1.235] | 1.1e-06 | 0.999 [0.995, 1.004] | 30/30 |
| pt_llm_dec_b1_l8192_f8w | off-split-skip | 2.2666 | 2.4172 | 1.066 [1.064, 1.073] | 4.5e-05 | 0.999 [0.995, 1.004] | 30/30 |
| pt_llm_dec_b1_l8192_pv | off-lane-stream | 4.3777 | 4.3215 | 0.987 [0.987, 0.988] | 2.9e-11 | 1.000 [1.000, 1.000] | 30/30 |
| pt_llm_dec_b1_l8192_pv | off-lane-stream+split-skip | 4.3777 | 4.5650 | 1.043 [1.042, 1.043] | 2.9e-11 | 1.000 [1.000, 1.000] | 30/30 |
| pt_llm_dec_b1_l8192_pv | off-split-skip | 4.3777 | 4.5649 | 1.043 [1.042, 1.043] | 2.9e-11 | 1.000 [1.000, 1.000] | 30/30 |

## MAX legs (comp_run, same session), leg / arm (> 1: Mapal faster)

| stem | leg | within | leg ms | Mapal arm | Mapal ms | leg/Mapal [95 %] | p |
| --- | --- | --- | ---: | --- | ---: | --- | ---: |
| pt_llm_blkdec_b1_l4096 | max | no | 16.2754 | off-lane-stream | 16.3272 | 0.997 [0.869, 0.997] | 7e-10 |
| pt_llm_blkdec_b1_l4096 | max | no | 16.2754 | off-lane-stream+split-skip | 17.0201 | 0.956 [0.864, 0.987] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096 | max | no | 16.2754 | off-split-skip | 16.4936 | 0.987 [0.870, 0.987] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096 | max | no | 16.2754 | on | 16.3375 | 0.996 [0.868, 0.997] | 2.1e-10 |
| pt_llm_blkdec_b1_l4096 | max-bf16 | no | 8.3685 | off-lane-stream | 16.3272 | 0.513 [0.447, 0.513] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096 | max-bf16 | no | 8.3685 | off-lane-stream+split-skip | 17.0201 | 0.492 [0.444, 0.508] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096 | max-bf16 | no | 8.3685 | off-split-skip | 16.4936 | 0.507 [0.447, 0.508] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096 | max-bf16 | no | 8.3685 | on | 16.3375 | 0.512 [0.446, 0.513] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096 | max-cg | no | 16.3233 | off-lane-stream | 16.3272 | 1.000 [0.872, 1.000] | 0.0089 |
| pt_llm_blkdec_b1_l4096 | max-cg | no | 16.3233 | off-lane-stream+split-skip | 17.0201 | 0.959 [0.867, 0.990] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096 | max-cg | no | 16.3233 | off-split-skip | 16.4936 | 0.990 [0.872, 0.990] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096 | max-cg | no | 16.3233 | on | 16.3375 | 0.999 [0.870, 1.000] | 1.7e-06 |
| pt_llm_blkdec_b1_l4096 | max-cg-bf16 | no | 8.4150 | off-lane-stream | 16.3272 | 0.515 [0.449, 0.516] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096 | max-cg-bf16 | no | 8.4150 | off-lane-stream+split-skip | 17.0201 | 0.494 [0.446, 0.510] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096 | max-cg-bf16 | no | 8.4150 | off-split-skip | 16.4936 | 0.510 [0.450, 0.511] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096 | max-cg-bf16 | no | 8.4150 | on | 16.3375 | 0.515 [0.448, 0.515] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096_bf16w | max-bf16 | no | 8.3676 | off-lane-stream | 9.3279 | 0.897 [0.896, 0.899] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096_bf16w | max-bf16 | no | 8.3676 | off-lane-stream+split-skip | 9.5967 | 0.872 [0.871, 0.874] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096_bf16w | max-bf16 | no | 8.3676 | off-split-skip | 9.5974 | 0.872 [0.871, 0.874] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096_bf16w | max-bf16 | no | 8.3676 | on | 9.3413 | 0.896 [0.895, 0.897] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096_bf16w | max-cg-bf16 | no | 8.3961 | off-lane-stream | 9.3279 | 0.900 [0.899, 0.902] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096_bf16w | max-cg-bf16 | no | 8.3961 | off-lane-stream+split-skip | 9.5967 | 0.875 [0.874, 0.876] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096_bf16w | max-cg-bf16 | no | 8.3961 | off-split-skip | 9.5974 | 0.875 [0.874, 0.876] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096_bf16w | max-cg-bf16 | no | 8.3961 | on | 9.3413 | 0.899 [0.898, 0.900] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max | yes | 3.6284 | off-lane-stream | 3.4091 | 1.064 [0.982, 1.069] | 0.062 |
| pt_llm_dec_b1_l2048 | max | yes | 3.6284 | off-lane-stream+split-skip | 3.5247 | 1.029 [0.939, 1.034] | 0.076 |
| pt_llm_dec_b1_l2048 | max | yes | 3.6284 | off-split-skip | 3.5235 | 1.030 [0.991, 1.034] | 0.027 |
| pt_llm_dec_b1_l2048 | max | yes | 3.6284 | on | 3.4246 | 1.060 [1.053, 1.064] | 0.00039 |
| pt_llm_dec_b1_l2048 | max-bf16 | yes | 1.9755 | off-lane-stream | 3.4091 | 0.579 [0.534, 0.583] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-bf16 | yes | 1.9755 | off-lane-stream+split-skip | 3.5247 | 0.560 [0.511, 0.564] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-bf16 | yes | 1.9755 | off-split-skip | 3.5235 | 0.561 [0.539, 0.564] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-bf16 | yes | 1.9755 | on | 3.4246 | 0.577 [0.571, 0.580] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-cg | yes | 3.5919 | off-lane-stream | 3.4091 | 1.054 [0.972, 1.059] | 0.069 |
| pt_llm_dec_b1_l2048 | max-cg | yes | 3.5919 | off-lane-stream+split-skip | 3.5247 | 1.019 [0.929, 1.025] | 0.076 |
| pt_llm_dec_b1_l2048 | max-cg | yes | 3.5919 | off-split-skip | 3.5235 | 1.019 [0.980, 1.025] | 0.027 |
| pt_llm_dec_b1_l2048 | max-cg | yes | 3.5919 | on | 3.4246 | 1.049 [1.041, 1.055] | 0.00039 |
| pt_llm_dec_b1_l2048 | max-cg-bf16 | yes | 1.9535 | off-lane-stream | 3.4091 | 0.573 [0.529, 0.574] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-cg-bf16 | yes | 1.9535 | off-lane-stream+split-skip | 3.5247 | 0.554 [0.506, 0.555] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-cg-bf16 | yes | 1.9535 | off-split-skip | 3.5235 | 0.554 [0.534, 0.555] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-cg-bf16 | yes | 1.9535 | on | 3.4246 | 0.570 [0.567, 0.571] | 2.9e-11 |
| pt_llm_dec_b1_l2048_bf16w | max-bf16 | yes | 1.9842 | off-lane-stream | 2.0201 | 0.982 [0.976, 0.990] | 1.5e-08 |
| pt_llm_dec_b1_l2048_bf16w | max-bf16 | yes | 1.9842 | off-lane-stream+split-skip | 2.1008 | 0.945 [0.939, 0.952] | 2.9e-11 |
| pt_llm_dec_b1_l2048_bf16w | max-bf16 | yes | 1.9842 | off-split-skip | 2.1001 | 0.945 [0.939, 0.953] | 2.9e-11 |
| pt_llm_dec_b1_l2048_bf16w | max-bf16 | yes | 1.9842 | on | 2.0464 | 0.970 [0.964, 0.977] | 2.9e-11 |
| pt_llm_dec_b1_l2048_bf16w | max-cg-bf16 | yes | 1.9878 | off-lane-stream | 2.0201 | 0.984 [0.970, 1.004] | 0.1 |
| pt_llm_dec_b1_l2048_bf16w | max-cg-bf16 | yes | 1.9878 | off-lane-stream+split-skip | 2.1008 | 0.946 [0.932, 0.965] | 4.8e-10 |
| pt_llm_dec_b1_l2048_bf16w | max-cg-bf16 | yes | 1.9878 | off-split-skip | 2.1001 | 0.947 [0.933, 0.966] | 4.4e-10 |
| pt_llm_dec_b1_l2048_bf16w | max-cg-bf16 | yes | 1.9878 | on | 2.0464 | 0.971 [0.957, 0.991] | 2.7e-08 |
| pt_llm_dec_b1_l8192 | max | yes | 4.4328 | off-lane-stream | 4.3174 | 1.027 [1.024, 1.029] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max | yes | 4.4328 | off-lane-stream+split-skip | 4.5667 | 0.971 [0.968, 0.973] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max | yes | 4.4328 | off-split-skip | 4.5665 | 0.971 [0.968, 0.973] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max | yes | 4.4328 | on | 4.3756 | 1.013 [1.010, 1.015] | 7e-11 |
| pt_llm_dec_b1_l8192 | max-bf16 | yes | 2.3238 | off-lane-stream | 4.3174 | 0.538 [0.535, 0.542] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-bf16 | yes | 2.3238 | off-lane-stream+split-skip | 4.5667 | 0.509 [0.506, 0.512] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-bf16 | yes | 2.3238 | off-split-skip | 4.5665 | 0.509 [0.506, 0.512] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-bf16 | yes | 2.3238 | on | 4.3756 | 0.531 [0.528, 0.534] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-cg | yes | 4.5058 | off-lane-stream | 4.3174 | 1.044 [1.043, 1.044] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-cg | yes | 4.5058 | off-lane-stream+split-skip | 4.5667 | 0.987 [0.986, 0.987] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-cg | yes | 4.5058 | off-split-skip | 4.5665 | 0.987 [0.986, 0.987] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-cg | yes | 4.5058 | on | 4.3756 | 1.030 [1.029, 1.030] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-cg-bf16 | yes | 2.3584 | off-lane-stream | 4.3174 | 0.546 [0.544, 0.554] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-cg-bf16 | yes | 2.3584 | off-lane-stream+split-skip | 4.5667 | 0.516 [0.514, 0.524] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-cg-bf16 | yes | 2.3584 | off-split-skip | 4.5665 | 0.516 [0.514, 0.524] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-cg-bf16 | yes | 2.3584 | on | 4.3756 | 0.539 [0.537, 0.547] | 2.9e-11 |
| pt_llm_dec_b1_l8192_bf16w | max-bf16 | yes | 2.3385 | off-lane-stream | 2.9451 | 0.794 [0.746, 0.796] | 2.9e-11 |
| pt_llm_dec_b1_l8192_bf16w | max-bf16 | yes | 2.3385 | off-lane-stream+split-skip | 3.1764 | 0.736 [0.666, 0.739] | 2.9e-11 |
| pt_llm_dec_b1_l8192_bf16w | max-bf16 | yes | 2.3385 | off-split-skip | 3.1752 | 0.736 [0.664, 0.739] | 2.9e-11 |
| pt_llm_dec_b1_l8192_bf16w | max-bf16 | yes | 2.3385 | on | 2.9952 | 0.781 [0.691, 0.783] | 2.9e-11 |
| pt_llm_dec_b1_l8192_bf16w | max-cg-bf16 | yes | 2.3558 | off-lane-stream | 2.9451 | 0.800 [0.752, 0.807] | 2.9e-11 |
| pt_llm_dec_b1_l8192_bf16w | max-cg-bf16 | yes | 2.3558 | off-lane-stream+split-skip | 3.1764 | 0.742 [0.672, 0.748] | 2.9e-11 |
| pt_llm_dec_b1_l8192_bf16w | max-cg-bf16 | yes | 2.3558 | off-split-skip | 3.1752 | 0.742 [0.669, 0.749] | 2.9e-11 |
| pt_llm_dec_b1_l8192_bf16w | max-cg-bf16 | yes | 2.3558 | on | 2.9952 | 0.787 [0.697, 0.793] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096 | max-np1 | yes | 17.6775 | off-lane-stream | 16.3272 | 1.083 [0.944, 1.084] | 0.18 |
| pt_llm_blkdec_b1_l4096 | max-np1 | yes | 17.6775 | off-lane-stream+split-skip | 17.0201 | 1.039 [0.939, 1.073] | 0.66 |
| pt_llm_blkdec_b1_l4096 | max-np1 | yes | 17.6775 | off-split-skip | 16.4936 | 1.072 [0.945, 1.073] | 0.076 |
| pt_llm_blkdec_b1_l4096 | max-np1 | yes | 17.6775 | on | 16.3375 | 1.082 [0.942, 1.083] | 0.18 |
| pt_llm_blkdec_b1_l4096 | max-bf16-np1 | yes | 9.2949 | off-lane-stream | 16.3272 | 0.569 [0.496, 0.570] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096 | max-bf16-np1 | yes | 9.2949 | off-lane-stream+split-skip | 17.0201 | 0.546 [0.493, 0.564] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096 | max-bf16-np1 | yes | 9.2949 | off-split-skip | 16.4936 | 0.564 [0.497, 0.565] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096 | max-bf16-np1 | yes | 9.2949 | on | 16.3375 | 0.569 [0.495, 0.570] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096 | max-cg-np1 | yes | 17.6869 | off-lane-stream | 16.3272 | 1.083 [0.944, 1.085] | 0.18 |
| pt_llm_blkdec_b1_l4096 | max-cg-np1 | yes | 17.6869 | off-lane-stream+split-skip | 17.0201 | 1.039 [0.939, 1.074] | 0.66 |
| pt_llm_blkdec_b1_l4096 | max-cg-np1 | yes | 17.6869 | off-split-skip | 16.4936 | 1.072 [0.945, 1.074] | 0.076 |
| pt_llm_blkdec_b1_l4096 | max-cg-np1 | yes | 17.6869 | on | 16.3375 | 1.083 [0.943, 1.084] | 0.18 |
| pt_llm_blkdec_b1_l4096 | max-cg-bf16-np1 | yes | 9.3522 | off-lane-stream | 16.3272 | 0.573 [0.499, 0.574] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096 | max-cg-bf16-np1 | yes | 9.3522 | off-lane-stream+split-skip | 17.0201 | 0.549 [0.497, 0.569] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096 | max-cg-bf16-np1 | yes | 9.3522 | off-split-skip | 16.4936 | 0.567 [0.500, 0.569] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096 | max-cg-bf16-np1 | yes | 9.3522 | on | 16.3375 | 0.572 [0.499, 0.574] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096_bf16w | max-bf16-np1 | yes | 9.3137 | off-lane-stream | 9.3279 | 0.998 [0.997, 0.999] | 2.5e-07 |
| pt_llm_blkdec_b1_l4096_bf16w | max-bf16-np1 | yes | 9.3137 | off-lane-stream+split-skip | 9.5967 | 0.971 [0.969, 0.971] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096_bf16w | max-bf16-np1 | yes | 9.3137 | off-split-skip | 9.5974 | 0.970 [0.969, 0.971] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096_bf16w | max-bf16-np1 | yes | 9.3137 | on | 9.3413 | 0.997 [0.995, 0.998] | 4.4e-10 |
| pt_llm_blkdec_b1_l4096_bf16w | max-cg-bf16-np1 | yes | 9.3450 | off-lane-stream | 9.3279 | 1.002 [1.001, 1.003] | 0.31 |
| pt_llm_blkdec_b1_l4096_bf16w | max-cg-bf16-np1 | yes | 9.3450 | off-lane-stream+split-skip | 9.5967 | 0.974 [0.973, 0.975] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096_bf16w | max-cg-bf16-np1 | yes | 9.3450 | off-split-skip | 9.5974 | 0.974 [0.972, 0.975] | 2.9e-11 |
| pt_llm_blkdec_b1_l4096_bf16w | max-cg-bf16-np1 | yes | 9.3450 | on | 9.3413 | 1.000 [1.000, 1.001] | 0.84 |
| pt_llm_dec_b1_l2048 | max-np1 | yes | 4.2107 | off-lane-stream | 3.4091 | 1.235 [1.140, 1.239] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-np1 | yes | 4.2107 | off-lane-stream+split-skip | 3.5247 | 1.195 [1.090, 1.198] | 5.3e-10 |
| pt_llm_dec_b1_l2048 | max-np1 | yes | 4.2107 | off-split-skip | 3.5235 | 1.195 [1.151, 1.198] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-np1 | yes | 4.2107 | on | 3.4246 | 1.230 [1.221, 1.233] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-bf16-np1 | yes | 2.3393 | off-lane-stream | 3.4091 | 0.686 [0.633, 0.691] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-bf16-np1 | yes | 2.3393 | off-lane-stream+split-skip | 3.5247 | 0.664 [0.605, 0.669] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-bf16-np1 | yes | 2.3393 | off-split-skip | 3.5235 | 0.664 [0.638, 0.669] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-bf16-np1 | yes | 2.3393 | on | 3.4246 | 0.683 [0.678, 0.688] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-cg-np1 | yes | 4.2326 | off-lane-stream | 3.4091 | 1.242 [1.146, 1.247] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-cg-np1 | yes | 4.2326 | off-lane-stream+split-skip | 3.5247 | 1.201 [1.096, 1.207] | 5.3e-10 |
| pt_llm_dec_b1_l2048 | max-cg-np1 | yes | 4.2326 | off-split-skip | 3.5235 | 1.201 [1.157, 1.207] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-cg-np1 | yes | 4.2326 | on | 3.4246 | 1.236 [1.229, 1.242] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-cg-bf16-np1 | yes | 2.4089 | off-lane-stream | 3.4091 | 0.707 [0.652, 0.712] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-cg-bf16-np1 | yes | 2.4089 | off-lane-stream+split-skip | 3.5247 | 0.683 [0.623, 0.689] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-cg-bf16-np1 | yes | 2.4089 | off-split-skip | 3.5235 | 0.684 [0.656, 0.689] | 2.9e-11 |
| pt_llm_dec_b1_l2048 | max-cg-bf16-np1 | yes | 2.4089 | on | 3.4246 | 0.703 [0.697, 0.709] | 2.9e-11 |
| pt_llm_dec_b1_l2048_bf16w | max-bf16-np1 | yes | 2.3633 | off-lane-stream | 2.0201 | 1.170 [1.161, 1.174] | 2.9e-11 |
| pt_llm_dec_b1_l2048_bf16w | max-bf16-np1 | yes | 2.3633 | off-lane-stream+split-skip | 2.1008 | 1.125 [1.117, 1.130] | 2.9e-11 |
| pt_llm_dec_b1_l2048_bf16w | max-bf16-np1 | yes | 2.3633 | off-split-skip | 2.1001 | 1.125 [1.117, 1.130] | 2.9e-11 |
| pt_llm_dec_b1_l2048_bf16w | max-bf16-np1 | yes | 2.3633 | on | 2.0464 | 1.155 [1.146, 1.159] | 2.9e-11 |
| pt_llm_dec_b1_l2048_bf16w | max-cg-bf16-np1 | yes | 2.3881 | off-lane-stream | 2.0201 | 1.182 [1.178, 1.193] | 2.9e-11 |
| pt_llm_dec_b1_l2048_bf16w | max-cg-bf16-np1 | yes | 2.3881 | off-lane-stream+split-skip | 2.1008 | 1.137 [1.133, 1.147] | 2.9e-11 |
| pt_llm_dec_b1_l2048_bf16w | max-cg-bf16-np1 | yes | 2.3881 | off-split-skip | 2.1001 | 1.137 [1.134, 1.148] | 2.9e-11 |
| pt_llm_dec_b1_l2048_bf16w | max-cg-bf16-np1 | yes | 2.3881 | on | 2.0464 | 1.167 [1.163, 1.178] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-np1 | yes | 7.2888 | off-lane-stream | 4.3174 | 1.688 [1.685, 1.690] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-np1 | yes | 7.2888 | off-lane-stream+split-skip | 4.5667 | 1.596 [1.593, 1.598] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-np1 | yes | 7.2888 | off-split-skip | 4.5665 | 1.596 [1.593, 1.598] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-np1 | yes | 7.2888 | on | 4.3756 | 1.666 [1.663, 1.668] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-bf16-np1 | yes | 4.2982 | off-lane-stream | 4.3174 | 0.996 [0.993, 0.998] | 0.00021 |
| pt_llm_dec_b1_l8192 | max-bf16-np1 | yes | 4.2982 | off-lane-stream+split-skip | 4.5667 | 0.941 [0.939, 0.944] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-bf16-np1 | yes | 4.2982 | off-split-skip | 4.5665 | 0.941 [0.939, 0.944] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-bf16-np1 | yes | 4.2982 | on | 4.3756 | 0.982 [0.980, 0.985] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-cg-np1 | yes | 7.3248 | off-lane-stream | 4.3174 | 1.697 [1.693, 1.699] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-cg-np1 | yes | 7.3248 | off-lane-stream+split-skip | 4.5667 | 1.604 [1.601, 1.607] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-cg-np1 | yes | 7.3248 | off-split-skip | 4.5665 | 1.604 [1.600, 1.607] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-cg-np1 | yes | 7.3248 | on | 4.3756 | 1.674 [1.670, 1.677] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-cg-bf16-np1 | yes | 4.3426 | off-lane-stream | 4.3174 | 1.006 [1.003, 1.008] | 4.8e-09 |
| pt_llm_dec_b1_l8192 | max-cg-bf16-np1 | yes | 4.3426 | off-lane-stream+split-skip | 4.5667 | 0.951 [0.948, 0.953] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-cg-bf16-np1 | yes | 4.3426 | off-split-skip | 4.5665 | 0.951 [0.948, 0.953] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-cg-bf16-np1 | yes | 4.3426 | on | 4.3756 | 0.992 [0.990, 0.995] | 6.3e-07 |
| pt_llm_dec_b1_l8192_bf16w | max-bf16-np1 | yes | 4.2964 | off-lane-stream | 2.9451 | 1.459 [1.371, 1.461] | 2.9e-11 |
| pt_llm_dec_b1_l8192_bf16w | max-bf16-np1 | yes | 4.2964 | off-lane-stream+split-skip | 3.1764 | 1.353 [1.224, 1.355] | 2.9e-11 |
| pt_llm_dec_b1_l8192_bf16w | max-bf16-np1 | yes | 4.2964 | off-split-skip | 3.1752 | 1.353 [1.219, 1.356] | 2.9e-11 |
| pt_llm_dec_b1_l8192_bf16w | max-bf16-np1 | yes | 4.2964 | on | 2.9952 | 1.434 [1.270, 1.437] | 2.9e-11 |
| pt_llm_dec_b1_l8192_bf16w | max-cg-bf16-np1 | yes | 4.3338 | off-lane-stream | 2.9451 | 1.471 [1.382, 1.480] | 2.9e-11 |
| pt_llm_dec_b1_l8192_bf16w | max-cg-bf16-np1 | yes | 4.3338 | off-lane-stream+split-skip | 3.1764 | 1.364 [1.235, 1.373] | 2.9e-11 |
| pt_llm_dec_b1_l8192_bf16w | max-cg-bf16-np1 | yes | 4.3338 | off-split-skip | 3.1752 | 1.365 [1.231, 1.373] | 2.9e-11 |
| pt_llm_dec_b1_l8192_bf16w | max-cg-bf16-np1 | yes | 4.3338 | on | 2.9952 | 1.447 [1.281, 1.455] | 2.9e-11 |
