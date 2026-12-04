Review re-run (cpu-track adversarial review, 2026-11-29): ABBA, 30 cycles, one process a sample, 64 threads, arms built from the final tree (`mk.sh`; raw: `.claude/raw-evidence/local-rtx-5080/cpu-tiled-matmul/review/`). Ratio = OFF ÷ ON (> 1: ON faster).

### nodeps ÷ on

| row | on 64 | nodeps 64 | nodeps ÷ on at 64 | on best | nodeps best | nodeps ÷ on (best of each) |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| mm1024 | 0.6239 | 0.6139 | 0.98× [0.89, 1.11] p=0.679 no clear difference | 0.6239 (64) | 0.6139 (64) | 0.98× [0.89, 1.11] p=0.679 no clear difference |
| mm2048 | 2.8686 | 2.8280 | 0.99× [0.97, 1.01] p=0.308 no clear difference | 2.8686 (64) | 2.8280 (64) | 0.99× [0.97, 1.01] p=0.308 no clear difference |
| nn2512 | 0.2540 | 0.3260 | 1.28× [1.21, 1.37] p<0.001 faster | 0.2540 (64) | 0.3260 (64) | 1.28× [1.21, 1.37] p<0.001 faster |
| nn4512 | 0.4500 | 0.6314 | 1.40× [1.34, 1.49] p<0.001 faster | 0.4500 (64) | 0.6314 (64) | 1.40× [1.34, 1.49] p<0.001 faster |

### nosplit ÷ on

| row | on 64 | nosplit 64 | nosplit ÷ on at 64 | on best | nosplit best | nosplit ÷ on (best of each) |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| mm1024 | 0.6239 | 0.6006 | 0.96× [0.89, 1.08] p=0.408 no clear difference | 0.6239 (64) | 0.6006 (64) | 0.96× [0.89, 1.08] p=0.408 no clear difference |
| mm2048 | 2.8686 | 3.5954 | 1.25× [1.24, 1.28] p<0.001 faster | 2.8686 (64) | 3.5954 (64) | 1.25× [1.24, 1.28] p<0.001 faster |
| nn2512 | 0.2540 | 0.2678 | 1.05× [1.00, 1.12] p=0.067 no clear difference | 0.2540 (64) | 0.2678 (64) | 1.05× [1.00, 1.12] p=0.067 no clear difference |
| nn4512 | 0.4500 | 0.4424 | 0.98× [0.95, 1.02] p=0.344 no clear difference | 0.4500 (64) | 0.4424 (64) | 0.98× [0.95, 1.02] p=0.344 no clear difference |
