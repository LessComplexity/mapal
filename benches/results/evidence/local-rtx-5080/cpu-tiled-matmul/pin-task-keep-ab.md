pin-task: keeping a core-lanes hold while the worker sleeps (keep, a temporary arm) against giving it back at the park (on, the default), and static; ABBA, 21 cycles, 32 / 64 lanes (raw: `.claude/raw-evidence/local-rtx-5080/pin-task/ab-keep/`). Ratio = arm ÷ on.


### keep ÷ on

| row | on 32 | keep 32 | keep ÷ on at 32 | on 64 | keep 64 | keep ÷ on at 64 | on best | keep best | keep ÷ on (best of each) |
| --- | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | --- |
| nn2512 | 0.3330 | 0.3366 | 1.01× [0.92, 1.07] p=0.521 no clear difference | 0.3049 | 0.3227 | 1.06× [0.99, 1.11] p=0.163 no clear difference | 0.3049 (64) | 0.3227 (64) | 1.06× [0.99, 1.11] p=0.163 no clear difference |
| nn4512 | 0.5391 | 0.5495 | 1.02× [0.93, 1.09] p=0.678 no clear difference | 0.5441 | 0.5588 | 1.03× [0.95, 1.11] p=0.399 no clear difference | 0.5391 (32) | 0.5495 (32) | 1.02× [0.93, 1.09] p=0.678 no clear difference |
| nn21024 | 1.2297 | 1.1661 | 0.95× [0.90, 1.00] p=0.038 no clear difference | 1.1563 | 1.1374 | 0.98× [0.95, 1.07] p=0.990 no clear difference | 1.1563 (64) | 1.1374 (64) | 0.98× [0.95, 1.07] p=0.990 no clear difference |
| mm2048 | 3.0085 | 2.9841 | 0.99× [0.97, 1.01] p=0.134 no clear difference | 2.9120 | 2.9531 | 1.01× [0.99, 1.04] p=0.085 no clear difference | 2.9120 (64) | 2.9531 (64) | 1.01× [0.99, 1.04] p=0.085 no clear difference |
| nn42048 | 9.9434 | 9.9385 | 1.00× [0.99, 1.01] p=0.359 no clear difference | 9.8638 | 9.8784 | 1.00× [0.99, 1.01] p=0.308 no clear difference | 9.8638 (64) | 9.8784 (64) | 1.00× [0.99, 1.01] p=0.308 no clear difference |

### static ÷ on

| row | on 32 | static 32 | static ÷ on at 32 | on 64 | static 64 | static ÷ on at 64 | on best | static best | static ÷ on (best of each) |
| --- | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | --- |
| nn2512 | 0.3330 | 0.2787 | 0.84× [0.76, 0.92] p<0.001 slower | 0.3049 | 0.2553 | 0.84× [0.75, 0.88] p<0.001 slower | 0.3049 (64) | 0.2553 (64) | 0.84× [0.75, 0.88] p<0.001 slower |
| nn4512 | 0.5391 | 0.4635 | 0.86× [0.79, 0.95] p<0.001 slower | 0.5441 | 0.4488 | 0.82× [0.76, 0.86] p<0.001 slower | 0.5391 (32) | 0.4488 (64) | 0.83× [0.76, 0.87] p<0.001 slower |
| nn21024 | 1.2297 | 1.0720 | 0.87× [0.85, 0.91] p<0.001 slower | 1.1563 | 1.0803 | 0.93× [0.90, 0.98] p=0.010 slower | 1.1563 (64) | 1.0720 (32) | 0.93× [0.90, 0.95] p=0.002 slower |
| mm2048 | 3.0085 | 2.9269 | 0.97× [0.95, 0.99] p=0.006 slower | 2.9120 | 2.8322 | 0.97× [0.96, 0.99] p<0.001 slower | 2.9120 (64) | 2.8322 (64) | 0.97× [0.96, 0.99] p<0.001 slower |
| nn42048 | 9.9434 | 9.8429 | 0.99× [0.98, 0.99] p=0.010 slower | 9.8638 | 9.7471 | 0.99× [0.98, 1.00] p=0.009 slower | 9.8638 (64) | 9.7471 (64) | 0.99× [0.98, 1.00] p=0.009 slower |
