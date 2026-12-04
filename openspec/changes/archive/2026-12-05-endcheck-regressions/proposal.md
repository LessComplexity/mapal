# End-check regressions (Mojo gap fixes, 2026-11-30)

## Why

The end check of the Mojo gap fixes (`benches/results/evidence/local-rtx-5080/mojo-gap-fixes.md`) re-timed the GPU suite
a day after the first round (code at `d671a479`). Seven rows came out slower with the interval below 1 (plus
`llm_dec_b8_l2048_bf16` 0.997): `pj_m16_n4096_k4096` 0.874, `pj_m128_n6144_k4096_tf32` 0.970, `llm_dec_b1_l8192_bf16`
0.982, `llm_dec_b1_l8192_bf16kv` 0.986, `pj_m1_n4096_k14336` 0.990, `llm_dec_b32_l2048_bf16w` 0.995,
`llm_dec_b32_l2048_f8w` 0.979. Each was left open. A regression nobody explains is either noise the protocol should
reject or a missing fact.

## What changes

Phase 1 (diagnosis, no compiler change): for every row, which rung's text change moves it (emission with each new
rung OFF against the before text), PTX / SASS / `ptxas -v` of both arms, a same-session ABBA re-time of the before
and after bundles (and of the rung arms) with enough repetitions for a tight interval, and a classification —
noise, explained regression, explained trade-off, unexplained. Report:
`benches/results/evidence/local-rtx-5080/endcheck-regressions.md`.

Later phases (separate tasks, after the diagnosis): the generic fix each class needs — a protocol fix where the
cause is the tuned-pick protocol's noise, a fact / property where a rung mixes.

## Evidence

CLAUDE.md evidence pass: intent before measuring, realized PTX / SASS per kernel, every decision-driving timing
difference explained by a SASS / usage difference, same-box ABBA with value gates first, intervals + Mann–Whitney.
Raw output under `.claude/raw-evidence/local-rtx-5080/endcheck-regressions/` (not in git).
