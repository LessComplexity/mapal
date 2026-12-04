Review re-run (cpu-track adversarial review, 2026-11-29): ABBA, 30 cycles, one thread on CPU 4, arms built from the final tree (`mks.sh`; raw: `.claude/raw-evidence/local-rtx-5080/cpu-index-layout/review/`). Ratio = OFF ÷ ON (> 1: ON faster).

### nossa ÷ on

| row | on 1 | nossa 1 | nossa ÷ on at 1 | on best | nossa best | nossa ÷ on (best of each) |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| fir | 0.9613 | 0.9864 | 1.03× [1.02, 1.04] p<0.001 faster | 0.9613 (1) | 0.9864 (1) | 1.03× [1.02, 1.04] p<0.001 faster |
| reduce | 0.0327 | 0.0327 | 1.00× [0.99, 1.01] p=0.631 no clear difference | 0.0327 (1) | 0.0327 (1) | 1.00× [0.99, 1.01] p=0.631 no clear difference |
| transpose | 0.7333 | 0.7339 | 1.00× [1.00, 1.01] p=0.636 no clear difference | 0.7333 (1) | 0.7339 (1) | 1.00× [1.00, 1.01] p=0.636 no clear difference |

### noalign ÷ on

| row | on 1 | noalign 1 | noalign ÷ on at 1 | on best | noalign best | noalign ÷ on (best of each) |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| fir | 0.9613 | 0.9686 | 1.01× [1.00, 1.01] p<0.001 faster | 0.9613 (1) | 0.9686 (1) | 1.01× [1.00, 1.01] p<0.001 faster |
| reduce | 0.0327 | 0.0334 | 1.02× [1.02, 1.03] p<0.001 faster | 0.0327 (1) | 0.0334 (1) | 1.02× [1.02, 1.03] p<0.001 faster |
| transpose | 0.7333 | 0.7858 | 1.07× [1.06, 1.08] p<0.001 faster | 0.7333 (1) | 0.7858 (1) | 1.07× [1.06, 1.08] p<0.001 faster |
