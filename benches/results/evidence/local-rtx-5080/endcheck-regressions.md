# End-check regressions — diagnosis and fixes (RTX 5080, 2026-12-02)

The end check of the Mojo gap fixes ([`mojo-gap-fixes.md`](mojo-gap-fixes.md), [`mojo-endcheck/delta.md`](mojo-endcheck/delta.md))
compared two sessions a day apart (first round 2026-11-28, code `d671a479`; end check 2026-11-29, the merged tree) and left
seven rows slower with the interval below 1, plus `llm_dec_b8_l2048_bf16` 0.997. Phase 1 diagnosed every row (no
compiler change); phase 2 ([below](#phase-2--the-fixes)) fixed each class. Raw output (ABBA logs, CUPTI traces, phase
timing, `ptxas -v`, SASS, scripts): `.claude/raw-evidence/local-rtx-5080/endcheck-regressions/` (`phase2/` for phase 2;
not in git).

**Phase 1: one row is a code regression** (`llm_dec_b32_l2048_f8w`: `distinct-price` takes the attention stream where
it is 2.7 % slower than the split). **Three rows are the tuned-pick protocol** (equal code, different picks kept).
**Three are session drift** (equal SASS, null in one session). **One is a 0.2 % residual** (`b32_l2048_bf16w`): both
rungs it carries win at candidate 0.

**Phase 2: the regression is a measured mechanism, priced and turned into a win.** The stream's loss was not a cost
that does not grow with L: three lengths and `%globaltimer` around each block's window loop show the saturated DRAM
serving each SM one share, so the 4 SMs carrying 4 of the grid's 256 blocks end 46 µs after the 80 carrying 3. The new
rung `sm-share` prices that tail where the stream's DRAM-resident bytes bind; the stream rule then splits the windows
in 8 (2048 blocks the scheduler refills). Same session, every arm at candidate 0: `b32_l2048_f8w` is now **1.4 %
faster than the split** (it was 2.3 % slower) and 3.8 % faster than the end check's code; the six b32 decode rows gain
1.4–3.8 % over the end check, `kvx_b32_l2048` 0.7 %, `kvn_b32_l2048` null. The pick protocol's confirmation is now a
paired interval rule (99 % a look over 8–24 pairs; a gain under the 0.5 % margin reverts), a trial that kept candidate
0 is challenged in its program, and the end-check report shows the `rules` arm (the code) beside the tuned one. Found
on the way: a correctness bug in `unit_plan`'s panel batch (one query a KV head), fixed; and a per-process state of the
GPU that runs one unrelated kernel of the b1 rows 15.6 % slower in about half the processes, which no
process-pair rule can see through ([the pick protocol](#the-pick-protocol)).

## Verdicts

Ratios are Mapal before ÷ after, as in `delta.md`: above 1 means faster now. Intervals are 95 %. "Same session" is
the before and after bundles (`target/mojo-round/bM`, `target/mojo-endcheck/bM`) timed ABBA in one session, each with
its own wisdom. The paired column is the median of each repetition's back-to-back ratio, with a bootstrap interval and
a Wilcoxon p. The unpaired column is `stats.py` (ratio of medians, Mann–Whitney). Why both are shown:
[protocol findings](#protocol-findings-for-phase-2).

| row | end check | same session, paired [95 %] | same session, unpaired (`stats.py`) | what moves it | verdict |
| --- | --- | --- | --- | --- | --- |
| pj_m16_n4096_k4096 | 0.874 [0.859, 0.951] | 0.945 [0.933, 0.957] p<0.001 | 0.944 [0.932, 0.952] p<0.001 | the wisdom only: before kept pick 1, the end check's confirmation reverted it; every candidate's SASS identical | noise (pick protocol) |
| pj_m128_n6144_k4096_tf32 | 0.970 [0.958, 0.982] | 0.994 [0.987, 1.007] p=0.63 | 0.996 [0.987, 1.005] p=0.52 | nothing on the timed path: one kernel, PTX and SASS identical (64 regs) | noise (session) |
| llm_dec_b1_l8192_bf16 | 0.982 | 0.979 [0.975, 0.982] (re-run 0.974 [0.971, 0.977]) | 0.982 [0.920, 1.037] | picks: before kept 4 and 7 on two sites, the end check kept none; with the before picks the after bundle equals before (1.000 [0.999, 1.001]) | noise (pick protocol) |
| llm_dec_b1_l8192_bf16kv | 0.986 | 0.977 [0.976, 0.983] (re-run 0.975 [0.973, 0.977]) | 0.971 [0.921, 1.036] | same as above (0.999 [0.997, 1.001] with the before picks) | noise (pick protocol) |
| pj_m1_n4096_k14336 | 0.990 | 1.002 [0.992, 1.013] p=0.54 | 1.003 [0.994, 1.011] p=0.49 | nothing on the timed path: same kernel, same pick 0, SASS identical (40 regs) | noise (session) |
| llm_dec_b32_l2048_bf16w | 0.995 [0.99, 1.00] | 0.998 [0.996, 0.999] p<0.001; second run 0.998 [0.997, 1.001] p=0.44 | 0.998 [0.996, 0.998] | rungs at candidate 0: `distinct-price` 1.006, `stream-regs` 1.026, both wins. With the projection's tuned pick 7 (identical SASS) the gain is 2.7 % beside the stream against 3.9 % beside the split | unexplained (0.2 % residual) |
| llm_dec_b32_l2048_f8w | 0.979 | 0.977 [0.976, 0.977] p<0.001 | 0.976 [0.976, 0.977] p<0.001 | `distinct-price` (OFF / ON 0.975 [0.975, 0.976]); `stream-regs` softens it (1.010); picks reverted in both rounds | explained regression |
| llm_dec_b8_l2048_bf16 | 0.997 | 1.002 [1.001, 1.004] p=0.08 | 1.006 [0.949, 1.057] | `distinct-price` OFF / ON 1.001 [0.999, 1.003] (null); before kept pick 5 (confirmation pairs 1.002 / 0.935 / 0.838) | noise |

Sessions (all under the bench lock, timed processes pinned to CPUs 0-7, value gates passed on every arm, no game
process, Tctl 36–64 °C): 2026-12-02 11:35–11:57 UTC.

## How each row was attributed

- **Emission.** My tree (`af7fba52`) emits the same host and device text as the end-check bundle for all eight
  stems (normalized hashes equal). Emitting with each of the 18 rungs the fixes added turned OFF, and all of them OFF
  together, then comparing kernels as multisets of bodies (names and loop-metadata ids normalized,
  `scripts/normdev.py`): with all 18 OFF the kernels equal the before bundle's on every stem. The rungs that touch each
  stem (`suite_diff.py --off <rung> --stems …`, the first step of `gpu_changed.sh`; `emission/suite-off-*.tsv`):

  | stem | device kernels moved by | host / input generators moved by |
  | --- | --- | --- |
  | pj_m16_n4096_k4096, pj_m128_n6144_k4096_tf32, pj_m1_n4096_k14336 | none | `unsigned-div` (srem → urem in the input generators `fn1` / `fn2` and the printing `fn4`, outside the timed region) |
  | llm_dec_b1_l8192_bf16(kv) | `distinct-price`: candidates 3 and 6 of the 8-candidate site (`+plan-cost` axes), split-K S 64 → 8, and their combines | `unsigned-div` |
  | llm_dec_b32_l2048_bf16w / f8w | `distinct-price` (54 → 36 / 63 → 45 kernels: the split's tiles, softmax and combines → one stream kernel); `stream-regs` (that kernel's unroll) | `unsigned-div` |
  | llm_dec_b8_l2048_bf16 | `distinct-price` (2 kernels) | `unsigned-div` |

  Every new kernel name changes between the bundles, including those whose body is the same. The candidate hash
  covers the plan line's `rungs_on=` list, and that list grew. So every site key changes and every table is tuned
  again in a new round.
- **Re-time.** `scripts/abba.sh` runs `box_run.sh`'s probe protocol (`probe_out`: one process a run, the program's own
  `iter ms`, `MAPAL_GPU_TUNE=0`, the arm's wisdom / pick / PTX) over arms taken from different bundles. Arms are
  interleaved ABBA (reversed on even repetitions), value-gated first (`value_gate.py` against the exact face within the
  bound), hold the bench lock and run pinned to CPUs 0-7. The rung A/Bs use the shipped harness instead: a
  `gpu_bundle.sh` bundle with the arms `suite_diff.py` found (`off-distinct-price`, `off-stream-regs`,
  `off-unsigned-div`), timed by `model_scale_run.sh` (PROBE_REPS 30, LADDER 1). Each rung is compared with the `rules`
  arm (candidate 0 on every site), because the `on` arm carries this session's tuned picks. An OFF arm's site keys
  differ from ON's, so an OFF arm runs candidate 0 as well.

## The tuned-pick rows (pj_m16_n4096_k4096, llm_dec_b1_l8192_bf16 / _bf16kv)

**pj_m16_n4096_k4096.** Candidate 0 has 155 registers and candidate 1 has 125. Their SASS is identical in both
bundles (`sass/{before,after}`: 752 / 792 instructions, equal hashes). The PTX differs only in a comment and a label
number. The before round's trial picked 1 (30 047 against 32 127 ns) and its confirmation kept it (pairs 0.929 / 0.848 /
1.032). The end check's trial picked 1 again (29 759 against 31 904 ns). Its confirmation reverted it on pairs 1.003 /
0.793 / 1.358 (median 1.003 against the 0.99 margin). Same session, 40 repetitions, four arms (paired):

| arms | ratio [95 %] |
| --- | --- |
| before (pick 1) ÷ after (pick 0) | 0.919 [0.893, 0.932] |
| after with pick 1 forced ÷ after | 0.928 [0.901, 0.946] |
| before ÷ after with pick 1 forced | 0.992 [0.970, 1.012] p=0.32 (null) |
| before with pick 0 forced ÷ after | 1.000 [0.969, 1.019] (null) |

Repeating the shipped confirmation (`confirm_pick.py`, 3 pairs) 30 times on the after bundle with pick 1 in the
wisdom (`scripts/confirm_rep.sh`, `abba/confirm3.txt`) gave 28 keep and 2 revert. The reverts had pairs 1.049 / 1.481 /
0.910 and 1.028 / 0.942 / 1.026. 20 of the 90 pair ratios were at or above 0.99 (p10 0.875, median 0.942, p90 1.023):
a 40 µs program's single-process `iter ms` moves ±10 %. With 15 pairs, 4 of 4 kept (medians 0.914–0.968).
**Verified: the 0.874 is the confirmation step's noise on equal code.**

**llm_dec_b1_l8192_bf16 / _bf16kv.** The kernels that run at candidates 0, 4, 5 and 7 of the two tabled sites have
identical SASS in both bundles (`37efb…` candidates 4 and 5 are even the same SASS as each other). `distinct-price`
changed only candidates 3 and 6 of site `d2afbe0c…`, and the trial never picks those. The rule pick is untouched:
`distinct-price` OFF / ON at candidate 0 is 1.001 [1.000, 1.001] and 1.002 [1.000, 1.004]. The rows differ by picks:

| round | site `37efb…` (6 cands; trial ns cand 0 / best) | site `d2afb…` (8 cands) | confirmation |
| --- | --- | --- | --- |
| before | 4 (42 144 / 32 960) | 7 (40 160 / 39 007) | both kept, 0.986 / 0.985 |
| end check | 5 (42 399 / 33 312) | 0 (cand 7 39 935 against 40 320: inside the trial's 3 % margin) | pick 5 reverted: 0.994 / 0.997 / 0.995 against 0.99 |
| A/B session (this tree) | bf16: 0; bf16kv: 3 | bf16: 0; bf16kv: 7 | bf16kv kept both (0.985 / 0.984) |

The same code gives three different outcomes in three sessions. Same session, 30 repetitions (paired):

| arms | bf16 | bf16kv |
| --- | --- | --- |
| before ÷ after | 0.974 [0.971, 0.977] | 0.975 [0.973, 0.977] |
| after with before's picks ÷ after | 0.975 [0.973, 0.977] | 0.976 [0.974, 0.978] |
| before ÷ after with before's picks | **1.000 [0.999, 1.001]** | **0.999 [0.997, 1.001]** |
| after with pick 5 alone ÷ after (the end check's reverted pick) | 0.988 [0.986, 0.989] | 0.990 [0.987, 0.993] |
| both bundles at candidate 0 | 0.998 [0.997, 1.000] p=0.09 | 1.002 [1.000, 1.005] p=0.12 |

The reverted pick is worth 1.2 % in a paired ABBA, but the confirmation saw 0.5 % (0.994–0.997) and its margin is 1 %.
**Verified: equal code. The loss is the trial margin and the 3-pair confirmation landing on opposite sides of their
thresholds in different sessions.**

Found on the way (not on the shipped path): under `distinct-price` the `+plan-cost` candidates at b1 L8192 now plan
split-K S = 8 instead of 64. Their trial time went from 43.0 to 73.6 µs, against 40.3 µs for the rules' candidate. The
plan-cost price misjudges the split count at one query row.

## Session drift (pj_m128_n6144_k4096_tf32, pj_m1_n4096_k14336, llm_dec_b8_l2048_bf16)

The timed kernels of the two pj rows are the same objects in both bundles: PTX entries equal (405 / 128 lines), SASS
equal (344 / 240 instructions), `ptxas -v` 64 / 40 registers and no spill. Neither has a pick difference
(`pj_m1`: one site, pick 0 in both rounds). In one session both rows are null. The two rounds ran in different clock
states (`gpu-clocks.txt`). The first round's most common state was P1 at 2880 MHz SM (1209 samples), the end check's
was P0 at 2655 MHz (1171 samples). The TF32 tile is tensor-core-issue bound, so it scales with the SM clock. Its
kernel time moved 0.1755 → 0.178 ms under the trace on identical SASS. b8_l2048_bf16's `distinct-price` A/B is null
in this session, the same ratio stream-regs.md recorded as its loser (0.997). Before ÷ after is 1.002 (after slightly
faster).

## The code regression: `distinct-price` at b32 L2048 f8w

**Intent vs realized.** The stream kernel's intents all hold in the A/B bundle's evidence pass (26 checks ok). It
lands its windows by LDGSTS (33), dissolves the scores, does not spill, the planned registers bound the realized ones
(115 ≤ 157) and 5 blocks are declared resident (8 resident). Its one mismatch, the standing `flow` parameter count,
is present in the end check too. The OFF-`stream-regs` arm spills 108 / 120 B, as recorded in stream-regs.md.

**Time.** At candidate 0, same session: OFF / ON is 0.975 [0.975, 0.976] in the harness and 0.978 [0.976, 0.986] in
the ABBA. `stream-regs` OFF / ON is 1.010 [1.008, 1.011]. Before ÷ after at candidate 0 is 0.978 [0.976, 0.979]. The
runtime and host change is null (before ÷ this tree's `distinct-price`-OFF arm, both at candidate 0: 1.000
[0.999, 1.002]). The tuned picks are null on this row (reverted in every round). So the whole row is
`distinct-price`.

**Where (CUPTI, `trace/`, three processes an arm, attention µs a step):**

| L | stream: measured / priced (`ns_stream`) | split: measured / priced (`ns_split`) | stream ÷ split measured | program OFF / ON |
| --- | --- | --- | --- | --- |
| 2048 (128 windows) | 648 (645, 650, 648) / 605 | 631 (631, 631, 632) / 664 | 1.027 | 0.975–0.978 (ON slower) |
| 8192 (512 windows) | 2475 (2460, 2475, 2482) / 2415 | 2552 (2552, 2552, 2554) / 2643 | 0.970 | 1.028 [1.026, 1.029] (ON faster) |

**SASS and usage.** The stream kernel (`b33269141d1bcda7`; at L8192 `6e478095…`, the same IR except the length
constants) has grid 256 × 64 threads, 115 registers and 19 104 B shared memory, which is 3.05 blocks (6.1 warps) an SM
on 84 SMs. Its K / V windows land by LDGSTS.128. Its hot loop is 64 FFMA on 18 LDS.128 (3.56 FFMA per LDS). The split
has three kernels:

- scores `b71fd53a…`: 1 × 1024 blocks of 32 threads, 199 registers; its hot loop is 512 FFMA on 129 LDG and 64
  LDS.128 (8 FFMA per LDS).
- P·V `7001e386…`: 16 × 256 blocks (64 × 256 at L8192), 253 registers, 512 FFMA on 33 LDG.128.
- softmax `acd94fab…`: 1024 × 256 threads.

The scores and P·V scale linearly with L (311 → 1248 µs and 308 → 1223 µs). The softmax grows 9.6 → 78.4 µs (8.2× for
4× the keys; 34 816 B of shared memory at L8192): its 8.4 MB of scores stay in L2 at L2048 and its 33.5 MB do not at
L8192. `split_ns` already prices that intermediate through `residence_plan`.

**What separates L2048 from L8192 (the open question in stream-regs.md):** the stream grows sub-linearly. Measured it
goes 648 → 2475 µs (3.82× for 4× the windows); the price goes 605 → 2415 (3.99×). A two-point fit gives 39 µs + 4.76 µs
a window measured, against 1.8 µs + 4.71 µs a window priced. The price gets the per-window rate within 1 %. It leaves
out about 37 µs that does not grow with the windows, which is 6 % of the stream at L2048 and 1.5 % at L8192. The split
is linear (−9 µs + 5.00 µs a window measured) and priced about 3 % high on the rate at both L. At L2048 the missing
term plus the split's overprice flips the decision (priced 605 against 664, measured 648 against 631). At L8192 the
stream wins regardless. The same stream is null or a win on b32 L2048 f32 and bf16w. Those programs gain from the
same rung elsewhere (bf16w: 1.006 at candidate 0), and f8w has nothing to offset it.

Not yet determined: the physical source of the ~37 µs (a per-block prologue / epilogue, the first window's
pipeline fill, or a rate that is not constant in L). Two lengths cannot separate a fixed term from a rate change. The
next measurement is a third length plus in-kernel phase timing (clock64 around the prologue, the window loop and the
epilogue). The term then becomes a profile property that `stream_ns` reads, with a replay line.

## The residual: llm_dec_b32_l2048_bf16w

Decomposed in one session (paired, 30 repetitions; `abba/dec.txt`):

| comparison | ratio |
| --- | --- |
| runtime + host (before ÷ the tree's `distinct-price`-OFF arm, candidate 0) | 1.000 [0.999, 1.002] |
| the end-check bundle ÷ this tree's bundle (candidate 0) | 0.999 [0.997, 1.003] |
| code: before ÷ after at candidate 0 | 1.005 [1.004, 1.008] p=0.057 (after faster) |
| pick 7 on the projection site, before (beside the split) | 1.039 [1.026, 1.042] |
| pick 7 on the projection site, after (beside the stream) | 1.027 [1.020, 1.033] |
| before ÷ after, tuned | 0.998 [0.997, 1.001] p=0.44 (first run 0.998 [0.996, 0.999] p<0.001) |

The projection candidates (0 and 7) have identical SASS in both bundles. Under CUPTI the projection kernel is faster
beside the stream (candidate 7: 88.3 against 97.3 µs; candidate 0: 102.4 against 108.1 µs). Even so, the device-busy
gain from the pick shrinks: 2.4 % before against 1.0 % after (one process an arm). That mechanism is not explained at
the SASS level. Both rungs win on this row, so no keep / remove decision rests on the residual.

## Protocol findings (for phase 2)

1. **The confirmation step decides on noise.** Three single-process pairs, a median under 0.99 and a majority:
   2 of 30 repeats reverted a pick worth 7–9 % on a 40 µs program (plus the end check's own revert). A 1.2 % pick was
   read as 0.5 % and reverted. Direction: a paired interval rule (pairs until the interval of the pairs' ratio
   excludes 1 ± margin, or a cap), or interleaving inside one process.
2. **The trial's 3 % kernel margin flips between sessions** when a candidate sits at it (b1's `d2afb…` candidate 7:
   2.9 % one session, 1.0 % the next).
3. **Program times fall into two modes that persist across consecutive processes** (b1: 2.51 against 2.68 ms,
   runs of several repetitions in one mode for both arms). This is consistent with the sampled clock states: P0 / P1
   run at 2655–2730 MHz SM in some stretches and 2880–2910 MHz in others. A per-run clock log would confirm it; this
   run did not take one. The unpaired bootstrap of medians then widens ([0.92, 1.04]) where the paired ABBA ratio
   stays tight ([0.975, 0.982]). Between sessions the mix of states differs, which moves compute-bound rows 1–3 % with
   no code change. Direction: report the paired ABBA ratio beside `stats.py`'s, and re-time a slower row's two bundles
   in one session before calling it.
4. **An end check across sessions confounds code with picks.** Three of the eight rows are pick outcomes. The `rules`
   arm (candidate 0) is the code comparison and the tuned arm is the shipped one; report both.

## Not done in phase 1

No compiler or harness change. No CUPTI of the b1 / pj rows: equal SASS made it unnecessary. Phase 2 below measured
the L4096 point and the phase timing and made the fixes.


## Phase 2 — the fixes

### Per row, after phase 2

"Now" ratios are same-session ABBA (20 repetitions, every arm at candidate 0 unless said, value gates passed, paired
ratio with its exact signed-rank interval; `stats.py --arms`), > 1 = this tree faster.

| row | end check | class | phase-2 change | now |
| --- | --- | --- | --- | --- |
| llm_dec_b32_l2048_f8w | 0.979 | code (`distinct-price`) | `sm-share`: the stream's windows split in 8 | the split (the before code's attention) ÷ now **1.014 [1.014, 1.014]**; the end check's code ÷ now 1.038 [1.037, 1.039] |
| llm_dec_b32_l2048_bf16w | 0.995 | 0.2 % residual | `sm-share` (same move) | the split ÷ now 1.029 [1.029, 1.030]; end check ÷ now 1.033 [1.032, 1.034] |
| pj_m16_n4096_k4096 | 0.874 | pick protocol | confirmation by the pairs' interval | live, the end check's bundle and wisdom, the shipped rule (99 % a look, 8–24 pairs): pick 1 (7–9 %) kept 10 of 10 in 8–21 pairs (`phase2/confirm2/m16_pick1.txt`; the old rule 28 of 30, and it reverted in the end check) |
| llm_dec_b1_l8192_bf16 | 0.982 | pick protocol | interval rule; trial challenger | the gap is two sites' picks (phase 1): 37efb's pick 5 (1.2 %) and d2afb's pick 4 / 7 (the rest). Quiet sessions, the first interval rule (95 % a look, 6–21 pairs): pick 5 kept 6 of 6 (`phase2/confirm/`), d2afb's candidate 4 challenged and kept 4 of 4 (the review's run; the trial timed it 1.03 % faster, just past the 1 % screen). This session (`phase2/confirm2/`, the shipped rule): pick 5 kept 2 of 6, the challenge 1 of 6 — about half the processes ran an unrelated kernel 15.6 % slower ([below](#the-pick-protocol)); the 95 % rule keeps the same 2 / 1 on those pairs. Recovered where the session is quiet and the trial lands past the screen; else candidate 0 (the code), which the `rules` column shows equal (1.00) |
| llm_dec_b1_l8192_bf16kv | 0.986 | pick protocol | as above | this session: site 9f66's trial pick 4 (the end check reverted it) kept 2 of 4, site 16a5's candidate 7 challenged (1.3 % in the trial) kept 1 of 4 — the same noisy session |
| pj_m128_n6144_k4096_tf32 | 0.970 | session drift | report: `rules` arm beside `on`; re-time in one session | null in one session (phase 1) |
| pj_m1_n4096_k14336 | 0.990 | session drift | as above | null in one session (phase 1) |
| llm_dec_b8_l2048_bf16 | 0.997 | session drift | as above | null in one session (phase 1); `sm-share` does not move it |

### The stream's L2048 loss, measured (no L-independent term)

Phase 1's two-point fit read a 37 µs term that does not grow with L. A third and fourth length refute it. The f8w
decode program at four lengths and three batches (`gen_tiles.py`'s `llm_decode`, `mapal fmt`-ed), both arms at
candidate 0, one session with every file kept (`phase2/lsweep2/s1`: CUPTI `tr/`, untraced `wall/`, `summary.txt`;
6 processes an arm, 16 launches each). "Untraced" is the program's own `iter ms` a step less the traced step's other
kernels; the traced and untraced steps agree within 0.1–0.6 %:

| program | stream: CUPTI median [min, max] of 96 launches / untraced / priced (µs a launch) | split: measured (traced / untraced) / priced | stream ÷ split |
| --- | --- | --- | --- |
| b32 L1024 | 325.7 [319.3, 328.1] / 323.5 / 303.6 | 318.5 / 315.6 / 334.2 | 1.023 |
| b32 L2048 | 647.6 [624.6, 650.4] / 644.3 / 605.2 | 629.2 / 626.9 / 664.0 | 1.029 |
| b32 L4096 | 1270.2 [1227.5, 1279.2] / 1257.2 / 1208.5 | 1252.3 / 1248.9 / 1323.8 | 1.014 |
| b32 L8192 | 2473.4 [2396.6, 2525.7] / 2458.4 / 2414.9 | 2542.1 / 2538.8 / 2643.4 | 0.973 |
| b8 L2048 (64 blocks) | 155.6 [154.2, 157.3] / 154.9 / 151.9 | 163.7 / 163.2 / 172.2 | 0.951 |
| b16 L2048 (128 blocks) | 315.8 [314.9, 318.2] / 314.3 / 303.0 | 318.7 / 316.7 / 340.5 | 0.991 |
| b64 L2048 (512 blocks) | 1186.0 [1184.2, 1212.8] / 1186.4 / 1210.2 | 1263.1 / 1259.6 / 1325.6 | 0.939 |

Every arm is one mode in this session (no gap above 3 % of the median between launches). The first L-sweep's table
(325.6 / 647.7 / 1268.6 / 2473.8) agrees within 0.5 %, but its `on` files were overwritten by the later forced-split
session (`trace.sh` ran `rm -f` on each output: `phase2/lsweep/PROVENANCE.txt`). In that session the s1 stream was
bimodal a launch — at L8192 alternating about 2420–2510 and 2610–2714 µs (median 2638.4), at L2048 3 of 16 launches
about 165 µs long with no overlapping kernel — while the split's kernels stayed within 1 %. The mechanism of that mode
is not identified (no phase timing was taken in it); the untraced wall times of every session agree with the low mode.

The marginal cost a window falls with L (5.03, 4.86, 4.70 µs between successive lengths), so a fixed term plus a rate
does not fit. The stream is DRAM-bound (537 MB of K / V a launch at L2048: 829 GB/s achieved, 890 the profile's rate);
what varies is how evenly the SMs finish. Phase timing: the stream kernel's PTX patched (`phase2/phase/phase_ptx2.py`:
thread 0 of every block reads `%globaltimer` at entry, at the jump into the window loop, at windows nb/2, 3nb/4,
7nb/8, 15nb/16, at the loop's exit and before `ret`, printed through `vprintf`; 120 registers against 115, no spill,
the same 5 blocks an SM), run under the bench lock, launches 2–16 of two processes:

| L2048, 256 blocks of 64 threads | µs a window: windows 0–64 / –96 / –112 / –120 / –128 | loop ends at |
| --- | --- | --- |
| 240 blocks on the 80 SMs carrying 3 | 4.57 / 4.67 / 4.67 / 4.66 / 5.14 | 596 µs |
| 16 blocks on the 4 SMs carrying 4 | 6.11 / 6.17 / **1.83 / 1.57 / 1.54** | 643 µs |

A block on an SM of 4 runs 6.11 / 4.57 = 1.34 ≈ 4/3 slower than one on an SM of 3 while every SM streams: the
saturated DRAM serves each SM one share, whatever its blocks. When the 80 SMs finish (596 µs: 3 × 2.1 MB × 84 SMs at
890 B/ns is 595.7), the 4 busiest still hold a quarter of their windows and run them alone at 1.55 µs a window, their
own pace (the price's issue model for 4 blocks, `pipe_ns / 4`: 48.9 µs for that quarter; measured 47). L1024 and
L4096 show the same (`phase2/phase/v2`). The kernel ends on its busiest SMs; the price assumed every block finishing
together. At b16 (128 blocks of 128 threads, 1–2 an SM) a block alone on an SM is latency-bound (7.8 GB/s), so the SMs
of 2 take the rest of the DRAM (13.6 GB/s) and there is no per-SM tail: the share is per SM where the SMs can use it.

Forcing the windows' split (`--stream=4x16x1x<s>x64`, the same geometry; `lsweep2/s1`, CUPTI median / untraced):
L1024 s2 310.3 / 309.7, s4 310.7 / 310.6, s8 311.0 / 311.3 (s1 325.7); L2048 614.9 / 614.6, 616.0 / 615.0,
615.7 / 615.4 (s1 647.6); L8192 2387.1 / 2385.5, 2387.4 / 2386.1, 2386.5 / 2385.0 (s1 2473.4). A split grid (512–2048
blocks the scheduler refills) has no 4-of-3 tail.

### `sm-share`: the busiest SMs' tail in the price

`rules::sm_share_ns` (called by `stream_ns` where the stream's DRAM-resident bytes bind — at least its L2 window
traffic and its own pace — and `rules::sm_share_tail` holds: more blocks than SMs, not a multiple of them): the SMs
running `⌊blocks / sms⌋` blocks finish their bytes at one share each, then the busiest run their last block's worth at
the longer of their share among themselves and their own pace (the price's issue and own-path terms for its
`⌈blocks / sms⌉` blocks). Equal to the old price where the blocks divide over the SMs, fit one an SM, or leave the
busiest SMs still sharing the DRAM (b16). Priced against measured (`lsweep2/s1`, CUPTI / untraced): s1 (256 blocks)
L1024 323 / 325.7 / 323.5, L2048 644 / 647.6 / 644.3, L4096 1287 / 1270.2 / 1257.2, L8192 2573 / 2473.4 / 2458.4; the
picked splits L1024 s4 309.2 / 310.7 / 310.6, L2048 s8 611.9 / 615.7 / 615.4, L8192 s8 2421.5 / 2386.5 / 2385.0. OFF
(`--gpu-off=sm-share`): every block served alike. A host-side price: no kernel rung, no site key changes.

The review asked for the DRAM condition: the first version priced the tail where any shared level bound (the L2
term too), beyond the measurement, which is a DRAM-saturated stream. The gate now reads `residence_plan`'s DRAM-resident
bytes; an L2-bound uneven grid is unmeasured and keeps its old price. Over the 137 end-check stems the gated build
emits the same text as the ungated one (`suite_diff.py --base-emit`, 137 same), and `--off sm-share` still moves the
same 8.

**Tried, not landed: the split's tile kernels.** The review noted the asymmetry: the stream's price carries the
tail, the split realization's tile kernels it is weighed against do not. Two forms were built and emitted over the 137
stems. (1) The tail in every site's price (`site_ns`, where the DRAM floor binds and the grid is uneven): 48 of the 137
programs' site tables move (their GEMV / projection candidates re-rank), on tile kernels the per-SM share was never
measured on. (2) The tail only in `split_ns`'s copy of each tile member's price: no decision moves (the six programs
whose text changes differ only in the refusal comment's split price), but the b32 split's price rises 664.0 → 676.2 µs
at L2048 and 2643.4 → 2692.8 at L8192, against 626.9 / 2538.8 measured untraced. The 12.1 µs at L2048 is the P·V
member priced at 256 blocks in one wave — the grid of `plan_shape`'s candidate — while the split realization launches
that product as 16 × 256 = 4096 blocks (`mapal_tile_7001e386…`, 306.8 µs traced against the 311.6 priced DRAM floor):
the tail priced a grid that does not run. Neither form is supported by a measurement, so neither landed; the
asymmetry is open with these numbers, beside the split's double counts ([below](#what-stays-open-tried-not-closed)).

**Intent (before measuring).** LLVM / NVPTX derive nothing new; the rung changes which stream geometry is emitted. On
the b32 decode rows the stream must become a split of the windows (`:s8`, 2048 blocks), with the realized features
every split stream intends: the windows by LDGSTS, the slices combined through the ticket (`atom` in PTX), registers
within the planned count, no spill, the declared residency; data movement unchanged (K / V once a block from DRAM)
plus each slice's partials (4 rows × 130 floats a block) through L2.

**Realized** (the A/B bundle's evidence pass, `phase2/ab/evidence-rtx-5080.tsv`): `llm_dec_b32_l2048_f8w`'s stream
`mapal_tile_d8b7bd9e04084f6c` (`b4xkb16:rt1g16t64:cp:s8`): 116 registers (planned 165), no spill, 8 blocks an SM
resident (declared 5), LDGSTS 33, FFMA 171, BAR 9, the ticket in PTX; every `stream`, `split-skip`, `stream-regs` check
ok. Its one mismatch is the standing `flow` parameter count (the end check has it too). The intents' other
mismatches in the bundle (`narrow-tile`, `kmajor-a`, `full-tile`) are on both arms alike.

**Which programs move** (`suite_diff.py --off sm-share` over the end check's 137 stems): 8 — the six b32 decode rows,
`kvx_b32_l2048`, `kvn_b32_l2048`; the other 129 emit the same text (null by construction, not timed).

**A/B** (one session, the bench lock, CPUs 0-7, value gates first; `model_scale_run.sh` PROBE_REPS 30 with the tuned
arms, then `abba.sh` 20 repetitions with every arm at candidate 0 — the OFF arm keeps the ON keys, so its tuned arm
reads the same picks):

| program | OFF ÷ ON, tuned | OFF ÷ ON, candidate 0 | split (`distinct-price` OFF) ÷ ON, candidate 0 |
| --- | --- | --- | --- |
| llm_dec_b32_l2048 | 1.048 [1.047, 1.049] | 1.029 [1.029, 1.030] | 1.023 [1.023, 1.023] |
| llm_dec_b32_l2048_bf16w | 1.058 [1.057, 1.059] | 1.033 [1.032, 1.034] | 1.029 [1.029, 1.030] |
| llm_dec_b32_l2048_f8w | 1.042 [1.042, 1.043] | 1.038 [1.037, 1.039] | **1.014 [1.014, 1.014]** |
| llm_dec_b32_l8192 | 1.019 [1.018, 1.020] | 1.014 [1.012, 1.015] | 1.053 [1.053, 1.054] |
| llm_dec_b32_l8192_bf16w | 1.018 [1.017, 1.019] | 1.017 [1.016, 1.019] | 1.056 [1.056, 1.057] |
| llm_dec_b32_l8192_f8w | 1.035 [1.034, 1.037] | 1.034 [1.033, 1.035] | 1.062 [1.062, 1.062] |
| llm_kvx_b32_l2048 | (its OFF arm's keys differ) | 1.007 [1.004, 1.011] | — |
| llm_kvn_b32_l2048 | 1.002 [0.998, 1.006] (null) | 1.002 [0.995, 1.008] (null) | — |

Every ratio is a paired one; the unpaired `stats.py` ratio agrees within 0.002 on each. The time difference is the
one the phase timing explains: the busiest SMs' 47 µs tail at L2048 (7 % of the stream) against the split grid's
refills (`lsweep2/s1`, CUPTI 647.6 → 615.7 µs, untraced 644.3 → 615.4). Replay: `sm-share rtx-5080 on grid=256` (`rules::sm_share_tail` over the part's
SMs), and `distinct-price` moves from `mixed` to `on` (its last loser is now a win; `b8_l2048_bf16` was null in one
session). `rung_rules_replay`: 198 picked, 86 null, 18 mixed, 23 open.

**Intent, machine-checked** (`intent.py` `sm-share`, `evidence.py` flow field `smtail`): the flow line carries the
tail the pick's price added (`smtail=`, ns; `sm-share` in the kernel's `rungs_on` where it is not 0). ON: a priced tail
is the launched grid's — more blocks than SMs, not a multiple of them (the price modelled the grid that runs; the split
attempt above failed exactly this). OFF: no tail. In the suite no stream carries one (36 stream kernels, `smtail=0`):
where the rung acts (the b32 rows) it moves the pick to a grid without a tail, and the moved kernel's features are the
`stream` / `split-skip` / `stream-regs` intents' (realized, above).

**Property test** (`crates/backends/llvm/tests/flash_attention/sm_share.rs`, programs the rule was not written on —
64 drawn decode steps: KV heads 8–400, groups 1–8, 128–4096 keys, head widths 32–128, positions near the end; and 24
of the generator's attention forms, `testgen::flash_strategy`: single-head, model-scale head-major and token-major,
causal or not, the head-group loop, scaled to 8K–128K keys or 256–1024 tokens of 8–32 heads): the rung only raises the
stream's price and leaves the split's equal; an even grid keeps OFF's price and pick; a pick moves only off an uneven
grid; a carried tail is an uneven grid past the SMs; and every moved stream geometry is forced on the same template at
interpreter size (256 keys, a few KV heads) and its values match the interpreter through the emulator in every mode.
The prices need no clang; the values do (a missing clang prints why and skips them; `MAPAL_REQUIRE_CLANG` fails).
Counters: 88 programs, 80 priced (19 of the 24 generator forms), 66 streamed (7 generator forms), 61 uneven grids, 5 even, 7 moved
(5 of them at OFF's own price: OFF's tie between geometries broken toward one whose busiest SMs still share the DRAM),
7 moved geometries run against the interpreter; the generator's forms carry no tail (compute- or L2-bound at these
sizes). Unit test `sm_share_prices_the_busiest_tail` (the measured numbers, the equalities, never below the shared
level).

### Found on the way: the panel batch of one query a KV head (correctness)

The property test's first moved program (122 KV heads, one query each, 128 keys) printed its last heads wrong. The
stream rule had offered `b = 2` (two rows a block reading one K / V panel): `unit_plan`'s panel batch counted only a
radix site's row digits, and a decode with one query a KV head (`kc[(r·kv + h / 1)·d + i]`: `h / 1` folds away, no
radix digit) is a plain site whose column operand moves with its row coefficient. `UnitGroup::panel` was the whole
group (122) instead of 1. Fixed in `mapal-ir` (`unit.rs` `panel_rows`: a plain operand with a row coefficient moves
every row); the forced `b = 2` geometry is no longer offered and the program matches the interpreter. Test, a query of
the fact (`crates/mapal-rewrite/tests/stream_plan.rs` `panel_is_the_query_group_on_drawn_decode`, moved there from the
backend's tests): 32 drawn decodes, groups 1–8, KV heads not powers of two — the panel is the query group, and every
one-query-a-KV-head group has the plain site whose column operand moves with its row (9 of 32; 23 radix panels). It
fails on the snapshot's `unit.rs` (`kv=… g=1`: the whole group) and passes with the fix. No suite program has one
query a KV head (all the Llama shapes group 4), so no timed row moves.

### The pick protocol

**Confirmation by the pairs' interval** (`confirm_pick.py`, `paired.py`): alternating pairs of whole processes, the
exact signed-rank interval of their log ratios (Hodges–Lehmann, distribution-free) looked at after each pair from the
8th to the 24th: **revert** when its lower end lies above 1 − 0.5 % (the pick gains less than the margin — equal, or
slower), **keep** when it lies below 1, else another pair; at the cap, revert. Two review findings shaped it. The first
version tested "below 1" before the margin, so a gain wholly inside the margin (0.1–0.3 %: `est=0.997 ci=0.996,0.998`
in the A/B run) was kept — the next session's flip on equal code; the margin's revert now comes first. And it looked
at a 95 % interval after every pair from 6 to 21, which keeps a null pick 8 % of the time, not the 2.5 % one interval
implies; each look is now at 99 % (an exact interval from 8 pairs), and the cap is 24. Replayed on measured and drawn
pairs, one run of the shipped parameters (`phase2/confirm/sim.py`, saved as `sim-8-24-0.99.txt`; 4000 draws each; the
old rule is three pairs and their median under 0.99, `v1` the first interval rule at 95 %, 6–21):

| pairs drawn from | old | v1 | shipped (pairs, median) |
| --- | --- | --- | --- |
| pj_m16's 150 measured pairs (a 6.5 % pick, ±10 %, one 6× outlier) | 0.898 | 0.973 | 0.930 (11) |
| the same centred at 1 (a null pick) | 0.403 | 0.082 | 0.022 |
| the same at 1.03 (a 3 % loss) | 0.150 | 0.002 | 0.001 |
| a 1.2 % pick, sd 0.4 %, 5 % outliers ×1.3 | 0.729 | 0.968 | 0.940 (8) |
| a 0.8 % pick, same | 0.214 | 0.960 | 0.934 (8) |
| a 0.5 % pick, same | 0.027 | 0.902 | 0.863 (11) |
| a 0.3 % pick, sd 0.1 % (a gain under the margin) | 0.000 | 0.959 | 0.113 (8) |
| a null pick, log-normal sd 1 / 5 / 10 % | 0.064 / 0.403 / 0.450 | 0.086 / 0.081 / 0.085 | 0.022 / 0.021 / 0.021 |
| a 1 % loss, sd 5 % | 0.272 | 0.021 | 0.004 |

The first draft of this table mixed a cap-15 run with cap-21 numbers; that run is kept as `sim_cap15_v1.txt`, and
every number above comes from the one saved run.

**Live, the shipped rule** (`phase2/confirm2/`, the end check's bundle and wisdom, a fresh wisdom copy each repeat, the
bench lock, CPUs 0-7): pj_m16's pick 1 kept 10 of 10 (8–21 pairs). The b1 rows' picks were not: 37efb's pick 5 kept 2
of 6, d2afb's challenger (candidate 4) 1 of 6, bf16kv's 9f66 pick 4 2 of 4 and 16a5's challenger (candidate 7) 1 of 4
— most at the 24-pair cap with intervals like [0.959, 1.026]. Their pairs are trimodal: about half lie at the pick's
1–1.5 %, the rest at 0.92–0.93 or 1.05–1.07. The first interval rule on the same recorded pairs keeps exactly as
many (2 / 1 / 2 / 1). The previous session and the review's run had none of that (pairs 0.982–0.997: 6 of 6, 4 of 4).

**What makes those pairs** (`phase2/confirm2/modes_*`): the b1 program's `iter ms` is bimodal a process, 2.57 or 2.75
ms (24 processes: 11 slow; again 16 of 24), on any of CPUs 0-7 alike and at the same SM clock (2730 MHz after each).
CUPTI of 10 processes: the device step is 156.9 or 166.3 µs, and the whole difference is one kernel — the 96-block
projection `mapal_tile_2d0b3764…` (site 2d0b37, candidate 0 in both arms), 59.9 against 69.3 µs (+15.6 %); every
other kernel is within ±5 %. A process-level state of the GPU (where that kernel's operands land, by every sign, not
the code) shifts whole processes by 7 %, and a pair straddling two states moves its ratio by that much. In a drawn
model of it (`simmode.py`: 45–67 % of processes slow by 7 %) the shipped rule keeps a 1.2 % pick 31–37 % of the time
and a null 1.3–1.7 % — it reverts, never keeps falsely — and the fastest of three processes an arm brings the 45 % case
to 85 % at three times the processes, but not the 67 % case (41 %). No pair rule over whole processes resolves a 1 %
pick there: the direction is a confirmation inside one process (the pick alternated each step, a runtime hook), open.

**The trial's margin**: a trial that kept candidate 0 is challenged in its program by the candidate it timed at least
1 % faster (`CONFIRM_SCREEN`), decided by the same interval (the end check's wisdom: 33 of 173 such sites). Live in the
A/B run: 4 challenges, 3 kept (0.2–0.5 % — under the shipped rule those sub-margin gains revert), 1 reverted. The b1
row's second site (d2afb) needs it: its trial timed candidate 4 1.03 % faster, just past the screen, so a session whose
trial lands under 1 % does not challenge and the row keeps candidate 0 (about 0.9 % slower than with the pick).

**Harness tuning, labelled**: the confirmation and its challenger run in the harness (`box_run.sh`), not in the runtime
trial (`mapal_choice.h`, unchanged: candidates timed alone, a 3 % margin, three head-to-head pairs). A program tuned
alone by `MAPAL_GPU_TUNE=1` keeps the trial's picks; the confirmation's own reverts already made the two differ before
this round. The trial cannot run the program, so the in-program step cannot move into it as it is; the tuned tables say
which tuning they show (`matrix.py`'s legend and `mojo_delta.py`'s header: arm `on` is the harness's tuning, arm
`rules` candidate 0) and `confirm_pick.py`'s docstring says the same.

**The end-check report**: `mojo_delta.py` adds before ÷ after at arm `rules` (candidate 0: the code) beside the tuned
`on`. On the end check's own files it separates the classes without a re-time: pj_m16 0.87 tuned / 1.00 [0.93, 1.03]
rules, b1 bf16 0.98 / 1.00 [1.00, 1.01], b1 bf16kv 0.99 / 1.01, b32_l2048_bf16w 1.00 / 1.00, while b32_l2048_f8w is
0.98 / 0.98 (the code) — `phase2/delta_rules.md`. `stats.py --arms A B` reports the paired ratio beside the unpaired one
per program; a slower row is re-timed with both bundles in one session before it is called (the mojo_delta docstring).

### What stays open (tried, not closed)

- **The price at long L**: `sm-share` prices s1 at L8192 2573 µs. In `lsweep2/s1` the launches measured 2473.4
  [2396.6, 2525.7] (untraced 2458.4): 4.0 % high. In the forced-split session they were bimodal (about 2420–2510 and
  2610–2714, median 2638.4): 2.5 % low. The measured part: the busiest SMs' share grows as the run goes on (L4096: 6.04
  µs a window in the first half, 5.63 in the third quarter, 4.62 / 4.56 on the SMs of 3) — the lagging blocks fall out
  of step and get more of the DRAM; a per-SM share that drifts has no property yet, and the bimodal mode is not
  identified. No decision depends on it: s8 is picked at L2048–L8192 (s4 at L1024), priced within 1.5 % of its
  measured time.
- **The split's price**: (1) it double-counts — a tile member's stored rows are added to its site price, which already
  holds its `c` bytes (8.4 MB at L2048: 9.4 µs), and a segment reads a crossing value once per reading member (the
  scores twice: 9.4 µs); removing both moves it toward the measured one (664 → 645 against 627 at L2048) and leaves the
  b32 decisions as they are, but lowers every split price (every stream decision moves: its own suite-wide A/B). (2) It
  carries no busiest-SM tail where the stream's does — tried in two forms ([above](#sm-share-the-busiest-sms-tail-in-the-price)):
  on every site 48 programs' tables move on unmeasured tile kernels; in `split_ns` alone no decision moves but the P·V
  member is priced at a 256-block grid the realization does not launch (it launches 4096 blocks). The split's price
  should read the geometry its realization launches before either lands.
- **A block alone on an SM** (b16: 1–2 blocks an SM) is latency-bound below its share; the price keeps every block
  alike there (303 against 315.8 measured). No property for the loaded latency yet.
- **A per-process GPU state** (found this round): about half the b1 processes run one 96-block projection 15.6 %
  slower (the program 7 %), the same code, any CPU, the same SM clock. Pairs of whole processes cannot confirm a 1 %
  pick through it (the shipped rule reverts, never keeps falsely; the fastest of three processes an arm helps only
  when the slow state is the minority). Direction: confirm inside one process (the pick alternated each step through a
  runtime hook), or find what the state is (the operands' physical placement is the lead) and make it a property.
- **The trial screen**: the b1 row's second site is recovered only when its trial times the challenger at least 1 %
  faster (1.03 % in the end check's trial); the runtime trial itself keeps its 3 % margin (the harness's tuning is
  labelled as such).
- The bf16w pick / stream interplay (phase 1's residual) is moot: the row is 3.3 % faster than the end check.

### Safety net and tests

- **Full suite** (`benches/local/suite.txt`'s 35 programs + the 2 cells, `gpu_bundle.sh` then `model_scale_run.sh`
  with TORCH=0 COMP=0 LADDER=1, the bench lock, CPUs 0-7; `phase2/suite/`): box_run rc 0, 35 of 35 value gates pass,
  the probe value gate 0 failed. `sm-share` and the panel fix move none of the 35 (their host IR and PTX equal the
  end check's bundle, e.g. decode_1024_256, gen, causal, fir, pj_m16_n2048: same hashes), so their times are the
  runtime's and the machine's: against the end check a day earlier they read 0.90–1.06 (5 repetitions, other agents'
  load average 40–110 on CPUs 8-63) — session state on equal text, not a regression (the rule above: re-time in one
  session before calling one). The new confirmation decided 16 keys (5 challenges, all reverted; 6 kept picks of
  5–15 %). Intent checks against the end check over the 114 common stems: 4 new `choice` mismatches, all a
  challenged-then-reverted key whose challenge line copied the trial's minima; `confirm_pick.py` now writes a challenge
  as a decision line without minima (as a revert), which `evidence.py` reads as the trial's own pick (re-checked on
  this run's wisdom: 0 mismatches; test_harness asserts it).
- **Workspace tests** (`test_par.py --workspace`, CPUs 8-31,40-63): 187 binaries, 1899 tests passed, 0 failed;
  `rung_rules_replay` (198 / 86 / 18 / 23), `sm_share_prices_the_busiest_tail`, `sm_share_on_drawn_decode_attention`,
  `panel_is_the_query_group_on_drawn_decode` pass; `test_harness.py -k confirm` (4 tests) passes.
- `suite_diff.py --off sm-share` over the end check's 137 stems, before and after the panel fix: the same 8 move, the
  panel fix moves none.
- **After the review** (2026-12-03): the code is the same object as the A/B's on every timed program — the final
  emitter and the previous round's emit the same normalized text on all 137 end-check stems (`suite_diff.py
  --base-emit`, 137 same; the DRAM gate and the flow line's `smtail=` comment change no instruction), and `--off
  sm-share` still moves the same 8. So no program was re-timed for the compiler side; the A/B above stands. Workspace
  (`test_par.py --workspace`): 187 binaries, 1900 tests passed, 0 failed (wall 2115 s); `rung_rules_replay` and
  `sm_share_prices_the_busiest_tail` pass after the replay line's text update; `sm_share_on_drawn_attention` passes
  at the default seed and at `MAPAL_SM_SHARE_SEED` 3 and 7 (9 / 12 moved, every moved geometry run against the
  interpreter, 2 / 4 carried tails on uneven grids); `panel_is_the_query_group_on_drawn_decode` (mapal-rewrite)
  passes and fails on the snapshot's `unit.rs`. `test_harness.py -k confirm` (4 tests, the sub-margin case added)
  passes; the full `test_harness.py` has 6 failures that are not this change's: the remote wrapper's three cases fail
  the same on an isolated copy of the snapshot's `benches/`, the stub-table plan fails the same with the previous
  round's emitter, and the two `gen_tiles.py` checks read formatted-program shapes from `gen_tiles.py` and `mapal fmt`,
  neither in the diff. Full suite once more, the shipped confirmation in it (`gpu_bundle.sh`, then
  `model_scale_run.sh` TORCH=0 COMP=0 LADDER=1, the bench lock, CPUs 0-7, 2026-12-03 00:05–00:17 local;
  `phase2/suite-review/`): box_run rc 0, 35 of 35 value gates pass, the probe value gate 0 failed. The confirmation
  decided 15 keys: 7 picks kept (4–13 %, 8–15 pairs), 8 reverted, the 4 challenges among them reverted. The evidence
  pass: 198 mismatches against the previous suite run's 203 — the same standing rungs (`kmajor-a` 82, `full-tile` 32,
  …), its 5 `choice` mismatches gone (the challenge line written without minima); no stream kernel in the 35, so
  `sm-share`'s intent is not exercised there (the property test checks it on drawn programs).

### Verified / not verified

Verified (commands and raw files above): the L sweep in one session with every file kept (`lsweep2/s1`, per launch,
traced and untraced) and the phase timing; `sm-share`'s prices against measured; the DRAM gate's emission (137 same);
its A/B tuned and at candidate 0 (paired and unpaired; the code since unchanged); the split comparison at candidate
0; the moved kernel's ptxas / SASS intents; the property tests (decode and the generator's forms, every moved geometry
against the interpreter) and the unit tests; the panel bug and its fix as a query of the fact; the split-side tail's
two forms (emission over 137 stems, the P·V grid traced); the confirmation rule replayed on measured and drawn pairs
(one saved run) and live (pj_m16 10 / 10; the b1 rows in a noisy session) with the per-process state traced (CUPTI,
10 processes); the challenger live; `mojo_delta.py`'s `rules` column on the end check's own files; the full suite's
value gates.
Not verified: no rented part (the per-SM share is measured on the RTX 5080 only; `sm-share` reads only the part's SM
count and its existing rates, so other parts' stream prices move by the same model, unmeasured there); no L2-bound
uneven stream measured (gated off instead); no tile kernel's per-SM share measured (the split-side tail not landed);
no new before / after end check of the whole Mojo comparison; what the per-process GPU state is (the operands'
physical placement is a lead, not shown); the b1 rows' picks in a quiet session under the shipped rule (the quiet
sessions ran the first interval rule); the split's double counts and the L8192 share drift stay open (above).
