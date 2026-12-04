pin-task: the candidate `MAPAL_PIN=claim` arm (the static pins, each on a CPU claimed across processes by a non-blocking flock; claims taken in the workers' own threads) against the default and static, alone on the machine; ABBA, 21 cycles, 64 lanes (raw: `.claude/raw-evidence/local-rtx-5080/pin-task/ab-claim2/`; the first version, claims taken one by one before each worker spawned: `ab-claim/`). Ratio = arm ÷ on.


### claim ÷ on

| row | on 64 | claim 64 | claim ÷ on at 64 | on best | claim best | claim ÷ on (best of each) |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| fir_fma | 0.2352 | 0.1367 | 0.58× [0.50, 0.68] p<0.001 slower | 0.2352 (64) | 0.1367 (64) | 0.58× [0.50, 0.68] p<0.001 slower |
| conv2d_fma | 0.1142 | 0.1287 | 1.13× [0.93, 1.40] p=0.399 no clear difference | 0.1142 (64) | 0.1287 (64) | 1.13× [0.93, 1.40] p=0.399 no clear difference |
| reduce_fma | 0.0716 | 0.0512 | 0.71× [0.59, 0.95] p<0.001 slower | 0.0716 (64) | 0.0512 (64) | 0.71× [0.59, 0.95] p<0.001 slower |
| transpose_fma | 0.2873 | 0.1887 | 0.66× [0.60, 0.74] p<0.001 slower | 0.2873 (64) | 0.1887 (64) | 0.66× [0.60, 0.74] p<0.001 slower |
| mm1024 | 0.6381 | 0.6811 | 1.07× [0.95, 1.13] p=0.346 no clear difference | 0.6381 (64) | 0.6811 (64) | 1.07× [0.95, 1.13] p=0.346 no clear difference |
| mm2048 | 2.9707 | 2.9144 | 0.98× [0.96, 1.01] p=0.051 no clear difference | 2.9707 (64) | 2.9144 (64) | 0.98× [0.96, 1.01] p=0.051 no clear difference |
| nn2512 | 0.3586 | 0.2946 | 0.82× [0.76, 0.92] p<0.001 slower | 0.3586 (64) | 0.2946 (64) | 0.82× [0.76, 0.92] p<0.001 slower |
| nn4512 | 0.5277 | 0.5146 | 0.98× [0.90, 1.02] p=0.068 no clear difference | 0.5277 (64) | 0.5146 (64) | 0.98× [0.90, 1.02] p=0.068 no clear difference |
| nn21024 | 1.2035 | 1.0984 | 0.91× [0.88, 0.99] p=0.003 slower | 1.2035 (64) | 1.0984 (64) | 0.91× [0.88, 0.99] p=0.003 slower |
| nn42048 | 9.8748 | 9.7496 | 0.99× [0.98, 1.00] p=0.028 no clear difference | 9.8748 (64) | 9.7496 (64) | 0.99× [0.98, 1.00] p=0.028 no clear difference |

### static ÷ on

| row | on 64 | static 64 | static ÷ on at 64 | on best | static best | static ÷ on (best of each) |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| fir_fma | 0.2352 | 0.1179 | 0.50× [0.46, 0.59] p<0.001 slower | 0.2352 (64) | 0.1179 (64) | 0.50× [0.46, 0.59] p<0.001 slower |
| conv2d_fma | 0.1142 | 0.1342 | 1.17× [0.86, 1.40] p=0.385 no clear difference | 0.1142 (64) | 0.1342 (64) | 1.17× [0.86, 1.40] p=0.385 no clear difference |
| reduce_fma | 0.0716 | 0.0450 | 0.63× [0.56, 0.73] p<0.001 slower | 0.0716 (64) | 0.0450 (64) | 0.63× [0.56, 0.73] p<0.001 slower |
| transpose_fma | 0.2873 | 0.1816 | 0.63× [0.53, 0.70] p<0.001 slower | 0.2873 (64) | 0.1816 (64) | 0.63× [0.53, 0.70] p<0.001 slower |
| mm1024 | 0.6381 | 0.5778 | 0.91× [0.82, 1.04] p=0.090 no clear difference | 0.6381 (64) | 0.5778 (64) | 0.91× [0.82, 1.04] p=0.090 no clear difference |
| mm2048 | 2.9707 | 2.8518 | 0.96× [0.94, 0.98] p<0.001 slower | 2.9707 (64) | 2.8518 (64) | 0.96× [0.94, 0.98] p<0.001 slower |
| nn2512 | 0.3586 | 0.2626 | 0.73× [0.69, 0.82] p<0.001 slower | 0.3586 (64) | 0.2626 (64) | 0.73× [0.69, 0.82] p<0.001 slower |
| nn4512 | 0.5277 | 0.4601 | 0.87× [0.83, 0.91] p<0.001 slower | 0.5277 (64) | 0.4601 (64) | 0.87× [0.83, 0.91] p<0.001 slower |
| nn21024 | 1.2035 | 1.0701 | 0.89× [0.86, 0.96] p<0.001 slower | 1.2035 (64) | 1.0701 (64) | 0.89× [0.86, 0.96] p<0.001 slower |
| nn42048 | 9.8748 | 9.8305 | 1.00× [0.98, 1.01] p=0.128 no clear difference | 9.8748 (64) | 9.8305 (64) | 1.00× [0.98, 1.01] p=0.128 no clear difference |
