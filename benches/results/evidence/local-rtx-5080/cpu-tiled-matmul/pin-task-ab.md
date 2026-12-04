pin-task (2026-11-30): the per-task pinning runtime (default: a lane pinned to its order slot only while it runs a core-lanes task) against `MAPAL_PIN=0` (off), `MAPAL_PIN=static` (the step-4 pins, every lane for life) and the same runtime on binaries emitted `--gpu-off=core-shared` (noshared). ABBA, 21 cycles, one process a sample, 32 / 64 lanes, bench + box locks (raw: `.claude/raw-evidence/local-rtx-5080/pin-task/ab/`). Ratio = arm ÷ on (> 1: on faster; the script's verdict word reads relative to on). Equal text (marks.txt): noshared differs from on only on mm1024, nn*_512, nn*_1024.


### off ÷ on

| row | on 32 | off 32 | off ÷ on at 32 | on 64 | off 64 | off ÷ on at 64 | on best | off best | off ÷ on (best of each) |
| --- | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | --- |
| mm1024 | 0.6937 | 0.7771 | 1.12× [1.06, 1.23] p=0.015 faster | 0.6180 | 0.7712 | 1.25× [1.17, 1.33] p<0.001 faster | 0.6180 (64) | 0.7712 (64) | 1.25× [1.17, 1.33] p<0.001 faster |
| mm2048 | 3.0333 | 4.0394 | 1.33× [1.30, 1.41] p<0.001 faster | 2.9407 | 4.1166 | 1.40× [1.33, 1.57] p<0.001 faster | 2.9407 (64) | 4.0394 (32) | 1.37× [1.34, 1.46] p<0.001 faster |
| mm4096 | 21.6199 | 30.0977 | 1.39× [1.34, 1.42] p<0.001 faster | 21.5041 | 29.5307 | 1.37× [1.36, 1.41] p<0.001 faster | 21.5041 (64) | 29.5307 (64) | 1.37× [1.36, 1.41] p<0.001 faster |
| nn2512 | 0.3469 | 0.3307 | 0.95× [0.90, 1.04] p=0.274 no clear difference | 0.3338 | 0.3198 | 0.96× [0.85, 1.02] p=0.064 no clear difference | 0.3338 (64) | 0.3198 (64) | 0.96× [0.85, 1.02] p=0.064 no clear difference |
| nn4512 | 0.5648 | 0.6033 | 1.07× [0.95, 1.20] p=0.372 no clear difference | 0.5247 | 0.5889 | 1.12× [1.01, 1.25] p=0.002 faster | 0.5247 (64) | 0.5889 (64) | 1.12× [1.01, 1.25] p=0.002 faster |
| nn21024 | 1.2264 | 1.3334 | 1.09× [1.05, 1.14] p<0.001 faster | 1.1551 | 1.4038 | 1.22× [1.13, 1.29] p<0.001 faster | 1.1551 (64) | 1.3334 (32) | 1.15× [1.11, 1.21] p<0.001 faster |
| nn41024 | 2.2165 | 2.5074 | 1.13× [1.10, 1.18] p<0.001 faster | 2.1530 | 2.6912 | 1.25× [1.17, 1.28] p<0.001 faster | 2.1530 (64) | 2.5074 (32) | 1.16× [1.12, 1.21] p<0.001 faster |
| nn22048 | 5.3003 | 7.5910 | 1.43× [1.40, 1.48] p<0.001 faster | 5.2484 | 7.5673 | 1.44× [1.40, 1.52] p<0.001 faster | 5.2484 (64) | 7.5673 (64) | 1.44× [1.40, 1.52] p<0.001 faster |
| nn42048 | 9.9148 | 15.1091 | 1.52× [1.48, 1.56] p<0.001 faster | 9.9020 | 15.6771 | 1.58× [1.54, 1.62] p<0.001 faster | 9.9020 (64) | 15.1091 (32) | 1.53× [1.49, 1.57] p<0.001 faster |

### static ÷ on

| row | on 32 | static 32 | static ÷ on at 32 | on 64 | static 64 | static ÷ on at 64 | on best | static best | static ÷ on (best of each) |
| --- | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | --- |
| mm1024 | 0.6937 | 0.6604 | 0.95× [0.90, 1.02] p=0.030 no clear difference | 0.6180 | 0.6397 | 1.04× [0.95, 1.07] p=0.606 no clear difference | 0.6180 (64) | 0.6397 (64) | 1.04× [0.95, 1.07] p=0.606 no clear difference |
| mm2048 | 3.0333 | 2.9442 | 0.97× [0.95, 0.99] p=0.002 slower | 2.9407 | 2.8656 | 0.97× [0.96, 1.00] p=0.008 slower | 2.9407 (64) | 2.8656 (64) | 0.97× [0.96, 1.00] p=0.008 slower |
| mm4096 | 21.6199 | 21.3348 | 0.99× [0.97, 1.00] p=0.148 no clear difference | 21.5041 | 21.3913 | 0.99× [0.99, 1.01] p=0.148 no clear difference | 21.5041 (64) | 21.3348 (32) | 0.99× [0.98, 1.00] p=0.064 no clear difference |
| nn2512 | 0.3469 | 0.2678 | 0.77× [0.72, 0.82] p<0.001 slower | 0.3338 | 0.2458 | 0.74× [0.67, 0.78] p<0.001 slower | 0.3338 (64) | 0.2458 (64) | 0.74× [0.67, 0.78] p<0.001 slower |
| nn4512 | 0.5648 | 0.4625 | 0.82× [0.75, 0.88] p<0.001 slower | 0.5247 | 0.4689 | 0.89× [0.82, 0.93] p<0.001 slower | 0.5247 (64) | 0.4625 (32) | 0.88× [0.79, 0.92] p<0.001 slower |
| nn21024 | 1.2264 | 1.0801 | 0.88× [0.84, 0.94] p<0.001 slower | 1.1551 | 1.0953 | 0.95× [0.92, 1.00] p=0.046 no clear difference | 1.1551 (64) | 1.0801 (32) | 0.94× [0.89, 1.00] p=0.005 no clear difference |
| nn41024 | 2.2165 | 2.2571 | 1.02× [0.97, 1.04] p=0.870 no clear difference | 2.1530 | 2.2461 | 1.04× [0.99, 1.06] p=0.061 no clear difference | 2.1530 (64) | 2.2461 (64) | 1.04× [0.99, 1.06] p=0.061 no clear difference |
| nn22048 | 5.3003 | 5.2140 | 0.98× [0.97, 1.00] p=0.014 no clear difference | 5.2484 | 5.1829 | 0.99× [0.98, 1.00] p=0.076 no clear difference | 5.2484 (64) | 5.1829 (64) | 0.99× [0.98, 1.00] p=0.076 no clear difference |
| nn42048 | 9.9148 | 9.7481 | 0.98× [0.98, 0.99] p<0.001 slower | 9.9020 | 9.8072 | 0.99× [0.98, 1.00] p=0.006 slower | 9.9020 (64) | 9.7481 (32) | 0.98× [0.98, 0.99] p<0.001 slower |

### noshared ÷ on

| row | on 32 | noshared 32 | noshared ÷ on at 32 | on 64 | noshared 64 | noshared ÷ on at 64 | on best | noshared best | noshared ÷ on (best of each) |
| --- | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | --- |
| mm1024 | 0.6937 | 0.7413 | 1.07× [1.00, 1.17] p=0.028 no clear difference | 0.6180 | 0.7005 | 1.13× [1.03, 1.19] p=0.002 faster | 0.6180 (64) | 0.7005 (64) | 1.13× [1.03, 1.19] p=0.002 faster |
| mm2048 | 3.0333 | 3.0069 | 0.99× [0.96, 1.01] p=0.178 no clear difference | 2.9407 | 2.9689 | 1.01× [0.99, 1.03] p=0.297 no clear difference | 2.9407 (64) | 2.9689 (64) | 1.01× [0.99, 1.03] p=0.297 no clear difference |
| mm4096 | 21.6199 | 21.4800 | 0.99× [0.98, 1.01] p=0.505 no clear difference | 21.5041 | 21.3866 | 0.99× [0.98, 1.00] p=0.068 no clear difference | 21.5041 (64) | 21.3866 (64) | 0.99× [0.98, 1.00] p=0.068 no clear difference |
| nn2512 | 0.3469 | 0.3145 | 0.91× [0.85, 1.01] p=0.030 no clear difference | 0.3338 | 0.3274 | 0.98× [0.88, 1.03] p=0.128 no clear difference | 0.3338 (64) | 0.3145 (32) | 0.94× [0.85, 1.03] p=0.064 no clear difference |
| nn4512 | 0.5648 | 0.5625 | 1.00× [0.90, 1.15] p=0.970 no clear difference | 0.5247 | 0.5870 | 1.12× [1.00, 1.25] p=0.012 no clear difference | 0.5247 (64) | 0.5625 (32) | 1.07× [0.97, 1.22] p=0.038 no clear difference |
| nn21024 | 1.2264 | 1.4150 | 1.15× [1.09, 1.21] p<0.001 faster | 1.1551 | 1.3804 | 1.20× [1.12, 1.25] p<0.001 faster | 1.1551 (64) | 1.3804 (64) | 1.20× [1.12, 1.25] p<0.001 faster |
| nn41024 | 2.2165 | 2.5763 | 1.16× [1.13, 1.21] p<0.001 faster | 2.1530 | 2.4725 | 1.15× [1.09, 1.22] p<0.001 faster | 2.1530 (64) | 2.4725 (64) | 1.15× [1.09, 1.22] p<0.001 faster |
| nn22048 | 5.3003 | 5.3495 | 1.01× [0.99, 1.02] p=0.333 no clear difference | 5.2484 | 5.2176 | 0.99× [0.99, 1.00] p=0.213 no clear difference | 5.2484 (64) | 5.2176 (64) | 0.99× [0.99, 1.00] p=0.213 no clear difference |
| nn42048 | 9.9148 | 9.9267 | 1.00× [0.99, 1.01] p=0.930 no clear difference | 9.9020 | 9.9079 | 1.00× [0.99, 1.01] p=0.660 no clear difference | 9.9020 (64) | 9.9079 (64) | 1.00× [0.99, 1.01] p=0.660 no clear difference |
