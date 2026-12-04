pin-task: the cpu_shapes.sh whole-machine binaries (64 lanes; no core-lanes task in any of them) under the default runtime, `MAPAL_PIN=static` and `MAPAL_PIN=0`; ABBA, 31 cycles (raw: `.claude/raw-evidence/local-rtx-5080/pin-task/ab-shapes/`). Ratio = arm ÷ on.


### static ÷ on

| row | on 64 | static 64 | static ÷ on at 64 | on best | static best | static ÷ on (best of each) |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| fir_fma | 0.2117 | 0.1298 | 0.61× [0.53, 0.70] p<0.001 slower | 0.2117 (64) | 0.1298 (64) | 0.61× [0.53, 0.70] p<0.001 slower |
| conv2d_fma | 0.1296 | 0.0820 | 0.63× [0.52, 1.08] p=0.017 no clear difference | 0.1296 (64) | 0.0820 (64) | 0.63× [0.52, 1.08] p=0.017 no clear difference |
| saxpy_fma | 0.1212 | 0.1481 | 1.22× [0.37, 1.47] p=0.321 no clear difference | 0.1212 (64) | 0.1481 (64) | 1.22× [0.37, 1.47] p=0.321 no clear difference |
| reduce_fma | 0.0655 | 0.0436 | 0.67× [0.60, 0.76] p<0.001 slower | 0.0655 (64) | 0.0436 (64) | 0.67× [0.60, 0.76] p<0.001 slower |
| transpose_fma | 0.2819 | 0.1873 | 0.66× [0.56, 0.72] p<0.001 slower | 0.2819 (64) | 0.1873 (64) | 0.66× [0.56, 0.72] p<0.001 slower |
| gather_fma | 0.2696 | 0.2600 | 0.96× [0.91, 1.02] p=0.095 no clear difference | 0.2696 (64) | 0.2600 (64) | 0.96× [0.91, 1.02] p=0.095 no clear difference |

### off ÷ on

| row | on 64 | off 64 | off ÷ on at 64 | on best | off best | off ÷ on (best of each) |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| fir_fma | 0.2117 | 0.2375 | 1.12× [0.81, 1.39] p=0.550 no clear difference | 0.2117 (64) | 0.2375 (64) | 1.12× [0.81, 1.39] p=0.550 no clear difference |
| conv2d_fma | 0.1296 | 0.1277 | 0.99× [0.75, 1.21] p=0.709 no clear difference | 0.1296 (64) | 0.1277 (64) | 0.99× [0.75, 1.21] p=0.709 no clear difference |
| saxpy_fma | 0.1212 | 0.1214 | 1.00× [0.95, 1.07] p=0.349 no clear difference | 0.1212 (64) | 0.1214 (64) | 1.00× [0.95, 1.07] p=0.349 no clear difference |
| reduce_fma | 0.0655 | 0.0714 | 1.09× [0.98, 1.52] p=0.026 no clear difference | 0.0655 (64) | 0.0714 (64) | 1.09× [0.98, 1.52] p=0.026 no clear difference |
| transpose_fma | 0.2819 | 0.2805 | 0.99× [0.82, 1.10] p=0.402 no clear difference | 0.2819 (64) | 0.2805 (64) | 0.99× [0.82, 1.10] p=0.402 no clear difference |
| gather_fma | 0.2696 | 0.2824 | 1.05× [0.96, 1.13] p=0.321 no clear difference | 0.2696 (64) | 0.2824 (64) | 1.05× [0.96, 1.13] p=0.321 no clear difference |
