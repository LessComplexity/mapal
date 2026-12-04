pin-task review (2026-11-30): ABBA, bench + box locks, one process a sample (conc: two processes started at once, both samples). Ratio = arm ÷ default (> 1: default faster). Raw: `.claude/raw-evidence/local-rtx-5080/pin-task/review/`.

## Release fix: default vs static / off, 64 lanes, 15 cycles
### static ÷ on
| row | on 64 | static 64 | static ÷ on at 64 | on best | static best | static ÷ on (best of each) |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| mm2048 | 3.0163 | 2.8473 | 0.94× [0.91, 0.97] p<0.001 slower | 3.0163 (64) | 2.8473 (64) | 0.94× [0.91, 0.97] p<0.001 slower |
| mm4096 | 21.4678 | 21.2481 | 0.99× [0.97, 1.01] p=0.237 no clear difference | 21.4678 (64) | 21.2481 (64) | 0.99× [0.97, 1.01] p=0.237 no clear difference |
| nn42048 | 9.8299 | 9.7969 | 1.00× [0.98, 1.01] p=0.152 no clear difference | 9.8299 (64) | 9.7969 (64) | 1.00× [0.98, 1.01] p=0.152 no clear difference |
| nn2512 | 0.3496 | 0.2612 | 0.75× [0.69, 0.83] p<0.001 slower | 0.3496 (64) | 0.2612 (64) | 0.75× [0.69, 0.83] p<0.001 slower |
### off ÷ on
| row | on 64 | off 64 | off ÷ on at 64 | on best | off best | off ÷ on (best of each) |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| mm2048 | 3.0163 | 4.1278 | 1.37× [1.26, 1.55] p<0.001 faster | 3.0163 (64) | 4.1278 (64) | 1.37× [1.26, 1.55] p<0.001 faster |
| mm4096 | 21.4678 | 29.7991 | 1.39× [1.36, 1.42] p<0.001 faster | 21.4678 (64) | 29.7991 (64) | 1.39× [1.36, 1.42] p<0.001 faster |
| nn42048 | 9.8299 | 15.3811 | 1.56× [1.44, 1.72] p<0.001 faster | 9.8299 (64) | 15.3811 (64) | 1.56× [1.44, 1.72] p<0.001 faster |
| nn2512 | 0.3496 | 0.3374 | 0.97× [0.81, 1.07] p=0.206 no clear difference | 0.3496 (64) | 0.3374 (64) | 0.97× [0.81, 1.07] p=0.206 no clear difference |

## Cross-process core locks alone: local (no locks) vs default, 64 lanes, 15 cycles
### local ÷ x
| row | x 64 | local 64 | local ÷ x at 64 | x best | local best | local ÷ x (best of each) |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| mm2048 | 2.9875 | 2.9264 | 0.98× [0.95, 1.01] p=0.085 no clear difference | 2.9875 (64) | 2.9264 (64) | 0.98× [0.95, 1.01] p=0.085 no clear difference |
| nn42048 | 9.9919 | 9.8880 | 0.99× [0.95, 1.01] p=0.290 no clear difference | 9.9919 (64) | 9.8880 (64) | 0.99× [0.95, 1.01] p=0.290 no clear difference |
| nn2512 | 0.3418 | 0.3379 | 0.99× [0.89, 1.10] p=0.548 no clear difference | 0.3418 (64) | 0.3379 (64) | 0.99× [0.89, 1.10] p=0.548 no clear difference |

## Two programs at once, 16 lanes each, 11 cycles

| row | x ms | local ms | off ms | local ÷ x | off ÷ x |
| --- | ---: | ---: | ---: | --- | --- |
| mm2048 | 4.7740 | 10.1253 | 6.6738 | 2.12× [1.92, 2.24] p<0.001 faster | 1.40× [1.36, 1.45] p<0.001 faster |
| mm4096 | 40.1363 | 78.5841 | 56.7728 | 1.96× [1.92, 1.98] p<0.001 faster | 1.41× [1.39, 1.46] p<0.001 faster |
| nn42048 | 17.7739 | 34.4659 | 25.8181 | 1.94× [1.88, 1.99] p<0.001 faster | 1.45× [1.40, 1.59] p<0.001 faster |

## Two programs at once, 32 lanes each, 11 cycles

| row | x ms | local ms | off ms | local ÷ x | off ÷ x |
| --- | ---: | ---: | ---: | --- | --- |
| mm4096 | 51.7409 | 50.0248 | 51.7238 | 0.97× [0.92, 0.99] p=0.009 slower | 1.00× [0.96, 1.02] p=0.673 no clear difference |
| nn42048 | 20.9636 | 21.0046 | 21.6065 | 1.00× [0.96, 1.03] p=0.496 no clear difference | 1.03× [0.98, 1.06] p=0.313 no clear difference |
