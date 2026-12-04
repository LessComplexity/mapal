Review (cpu-track adversarial review, 2026-11-29): `core-lanes` width `cores − 1` (w31) against `cores` (on), the same final-tree binaries with only the registered width edited; ABBA, 30 cycles, 64 threads (raw: `.claude/raw-evidence/local-rtx-5080/cpu-tiled-matmul/review/`). Ratio = w31 ÷ on (< 1: w31 faster; the script's verdict word reads relative to on).

### w31 ÷ on

| row | on 64 | w31 64 | w31 ÷ on at 64 | on best | w31 best | w31 ÷ on (best of each) |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| mm2048 | 2.8805 | 2.8945 | 1.00× [0.98, 1.02] p=0.882 no clear difference | 2.8805 (64) | 2.8945 (64) | 1.00× [0.98, 1.02] p=0.882 no clear difference |
| mm4096 | 22.3400 | 21.5651 | 0.97× [0.95, 0.97] p<0.001 slower | 22.3400 (64) | 21.5651 (64) | 0.97× [0.95, 0.97] p<0.001 slower |
| nn22048 | 5.1715 | 5.1779 | 1.00× [0.99, 1.02] p=0.237 no clear difference | 5.1715 (64) | 5.1779 (64) | 1.00× [0.99, 1.02] p=0.237 no clear difference |
| nn42048 | 9.8116 | 9.8175 | 1.00× [0.98, 1.01] p=0.918 no clear difference | 9.8116 (64) | 9.8175 (64) | 1.00× [0.98, 1.01] p=0.918 no clear difference |
