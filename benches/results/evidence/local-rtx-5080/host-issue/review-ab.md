# Adversarial review: unit-numbers A/B re-run (review-ab-unit-numbers)

Raw: `.claude/raw-evidence/local-rtx-5080/host-issue/review-ab-unit-numbers/` (not in git). Rebuilt binaries (the
review's kernel-id fix in; the 3 stems' text otherwise the step's), `gpu_changed.sh --off unit-numbers` (35 programs +
2 cells x 5 faces: 3 differ), `gpu_run.sh` wrapped in the bench lock by hand, PROBE_REPS 30, ABBA. Value gates: 0
programs failed; evidence 3072 checks, 84 MISMATCH (the step's 84, same classes, equal on every arm). Ratios: medians,
95 % bootstrap, Mann-Whitney p (`benches/local/stats.py`).

| stem | arm | n | ON ms | arm ms | arm/ON [95 %] | p | launches ON / arm |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| pt_causal_1024_256 | off-unit-numbers | 30 | 8.5986 | 12.0527 | 1.402 [1.382, 1.415] | 2.9e-11 | 5122 / 7170 |
| pt_causal_1024_256 | c1 | 30 | 8.5986 | 8.6370 | 1.004 [0.990, 1.022] | 0.56 | |
| pt_causal_1024_256 | rules | 30 | 8.5986 | 8.7549 | 1.018 [0.992, 1.030] | 0.27 | |
| pt_causal_1024_256 | null | 30 | 8.5986 | 8.6566 | 1.007 [0.986, 1.027] | 0.66 | |
| pt_gen_1024_512_256 | off-unit-numbers | 30 | 4.4996 | 6.1874 | 1.375 [1.338, 1.431] | 2.9e-11 | |
| pt_gen_1024_512_256 | c1 | 30 | 4.4996 | 4.4022 | 0.978 [0.953, 1.018] | 0.54 | |
| pt_gen_1024_512_256 | rules | 30 | 4.4996 | 4.4311 | 0.985 [0.952, 1.043] | 0.59 | |
| pt_gen_1024_512_256 | null | 30 | 4.4996 | 4.3919 | 0.976 [0.950, 1.026] | 0.79 | |
| pt_prefill_1024_512_256 | off-unit-numbers | 30 | 4.4331 | 6.1898 | 1.396 [1.373, 1.440] | 2.9e-11 | |
| pt_prefill_1024_512_256 | c1 | 30 | 4.4331 | 4.5073 | 1.017 [0.997, 1.034] | 0.038 | |
| pt_prefill_1024_512_256 | rules | 30 | 4.4331 | 4.5459 | 1.025 [0.998, 1.044] | 0.012 | |
| pt_prefill_1024_512_256 | null | 30 | 4.4331 | 4.4706 | 1.008 [0.991, 1.036] | 0.076 | |

Hand Mojo, same session (`comp_run.sh` right after the A/B, MOJO_LEGS=all, TORCH_MODES=none, COMP_LEGS=none; raw
`review-mojo.txt`), Mapal / Mojo:

| stem | Mojo ms | Mapal ON ms | ON / Mojo [95 %] | p | OFF / Mojo [95 %] |
| --- | ---: | ---: | --- | ---: | --- |
| pt_causal_1024_256 | 8.1038 | 8.5986 | 1.061 [1.055, 1.074] | 2.9e-11 | 1.487 [1.479, 1.500] |
| pt_gen_1024_512_256 | 4.3099 | 4.4996 | 1.044 [1.004, 1.070] | 0.012 | 1.436 [1.423, 1.456] |
| pt_prefill_1024_512_256 | 4.3257 | 4.4331 | 1.025 [1.013, 1.040] | 4.9e-08 | 1.431 [1.421, 1.475] |

The OFF/ON wins reproduce (intervals overlap the step's round 3). Against Mojo the rows sit 2.5-6 % behind in this
session; the step's gen "0.999, no clear difference" does not hold here (1.044, the interval excludes 1, p 0.012):
across the three same-session measurements gen is 0.999 / 1.020 / 1.044 — a host-floor row whose ratio moves with
the session, not a tie.
