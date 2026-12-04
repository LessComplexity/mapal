# Adversarial review re-run: split-skip and stream-regs OFF / ON, MAX re-time (2026-11-29, 21:33-21:50)

Bundle `.claude/raw-evidence/local-rtx-5080/review-stream-lanes/ab` (not in git): the shipped code (ON; the bundle cache reused 9
built stems and oracles: the step's emission), `split-skip` off on three b1 rows, `stream-regs` off on two b32 rows.
RTX 5080, PROBE_REPS 30, ABBA, alone on the GPU (the bench lock), value gates pass (`probe value gate: 0 program(s) failed`).
Ratio of medians, 95 % bootstrap interval, Mann-Whitney p (`benches/local/stats.py`); > 1: ON faster.

| stem | arm | ON ms | arm ms | arm/ON [95 %] | p | null/ON [95 %] | n |
| --- | --- | ---: | ---: | --- | ---: | --- | ---: |
| pt_llm_blkdec_b1_l4096_bf16w | c1 | 9.3231 | 9.2948 | 0.997 [0.997, 0.997] | 2.9e-11 | 1.000 [1.000, 1.001] | 30/30 |
| pt_llm_blkdec_b1_l4096_bf16w | off-split-skip | 9.3231 | 9.5876 | 1.028 [1.028, 1.029] | 2.9e-11 | 1.000 [1.000, 1.001] | 30/30 |
| pt_llm_blkdec_b1_l4096_bf16w | rules | 9.3231 | 9.3264 | 1.000 [1.000, 1.001] | 0.0065 | 1.000 [1.000, 1.001] | 30/30 |
| pt_llm_dec_b1_l2048_bf16w | c1 | 2.0074 | 2.0081 | 1.000 [0.999, 1.002] | 0.34 | 0.999 [0.998, 1.000] | 30/30 |
| pt_llm_dec_b1_l2048_bf16w | off-split-skip | 2.0074 | 2.0921 | 1.042 [1.041, 1.043] | 2.9e-11 | 0.999 [0.998, 1.000] | 30/30 |
| pt_llm_dec_b1_l2048_bf16w | rules | 2.0074 | 2.0056 | 0.999 [0.998, 1.000] | 0.1 | 0.999 [0.998, 1.000] | 30/30 |
| pt_llm_dec_b1_l8192 | c1 | 4.3157 | 4.3186 | 1.001 [1.000, 1.001] | 0.00035 | 1.000 [0.999, 1.000] | 30/30 |
| pt_llm_dec_b1_l8192 | off-split-skip | 4.3157 | 4.5665 | 1.058 [1.058, 1.058] | 2.9e-11 | 1.000 [0.999, 1.000] | 30/30 |
| pt_llm_dec_b1_l8192 | rules | 4.3157 | 4.3163 | 1.000 [1.000, 1.001] | 0.34 | 1.000 [0.999, 1.000] | 30/30 |
| pt_llm_dec_b32_l2048 | c1 | 13.4202 | 13.6140 | 1.014 [1.013, 1.015] | 2.9e-11 | 1.000 [0.999, 1.001] | 30/30 |
| pt_llm_dec_b32_l2048 | off-stream-regs | 13.4202 | 13.7916 | 1.028 [1.027, 1.029] | 2.9e-11 | 1.000 [0.999, 1.001] | 30/30 |
| pt_llm_dec_b32_l2048 | rules | 13.4202 | 13.6080 | 1.014 [1.013, 1.015] | 2.9e-11 | 1.000 [0.999, 1.001] | 30/30 |
| pt_llm_dec_b32_l2048_f8w | c1 | 12.2645 | 12.2720 | 1.001 [1.000, 1.001] | 0.089 | 1.001 [0.999, 1.001] | 30/30 |
| pt_llm_dec_b32_l2048_f8w | off-stream-regs | 12.2645 | 12.4422 | 1.014 [1.014, 1.015] | 2.9e-11 | 1.001 [0.999, 1.001] | 30/30 |
| pt_llm_dec_b32_l2048_f8w | rules | 12.2645 | 12.2609 | 1.000 [0.999, 1.001] | 0.62 | 1.001 [0.999, 1.001] | 30/30 |

## MAX (`comp_run.sh`, 30 reps, right after the Mapal timing; > 1: Mapal faster)

| stem | leg | within | leg ms | Mapal arm | Mapal ms | leg/Mapal [95 %] | p |
| --- | --- | --- | ---: | --- | ---: | --- | ---: |
| pt_llm_dec_b1_l8192 | max | yes | 4.3704 | c1 | 4.3186 | 1.012 [1.009, 1.015] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max | yes | 4.3704 | off-split-skip | 4.5665 | 0.957 [0.954, 0.960] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max | yes | 4.3704 | on | 4.3157 | 1.013 [1.009, 1.016] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max | yes | 4.3704 | rules | 4.3163 | 1.013 [1.009, 1.016] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-bf16 | yes | 2.2802 | c1 | 4.3186 | 0.528 [0.527, 0.532] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-bf16 | yes | 2.2802 | off-split-skip | 4.5665 | 0.499 [0.498, 0.503] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-bf16 | yes | 2.2802 | on | 4.3157 | 0.528 [0.527, 0.532] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-bf16 | yes | 2.2802 | rules | 4.3163 | 0.528 [0.527, 0.532] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-cg | yes | 4.4327 | c1 | 4.3186 | 1.026 [1.025, 1.028] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-cg | yes | 4.4327 | off-split-skip | 4.5665 | 0.971 [0.970, 0.972] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-cg | yes | 4.4327 | on | 4.3157 | 1.027 [1.026, 1.029] | 2.9e-11 |
| pt_llm_dec_b1_l8192 | max-cg | yes | 4.4327 | rules | 4.3163 | 1.027 [1.026, 1.029] | 2.9e-11 |
| pt_llm_dec_b1_l2048_bf16w | max-bf16 | yes | 1.9347 | c1 | 2.0081 | 0.963 [0.961, 0.972] | 1.1e-10 |
| pt_llm_dec_b1_l2048_bf16w | max-bf16 | yes | 1.9347 | off-split-skip | 2.0921 | 0.925 [0.922, 0.933] | 2.9e-11 |
| pt_llm_dec_b1_l2048_bf16w | max-bf16 | yes | 1.9347 | on | 2.0074 | 0.964 [0.961, 0.972] | 1.7e-10 |
| pt_llm_dec_b1_l2048_bf16w | max-bf16 | yes | 1.9347 | rules | 2.0056 | 0.965 [0.962, 0.973] | 3e-10 |
