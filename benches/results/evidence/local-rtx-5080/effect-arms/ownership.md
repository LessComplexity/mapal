# Evidence pass: guard ownership (ADR-0053 step 1)

Local RTX 5080 (sm_120), 2026-12-04. Arms: `on` = this tree; `on-base` = the emitter built from the pre-step
snapshot `615b06ee` (`target/base-emit/615b06eef2a4/emit`, CLI `mapal-base`). Raw output (bundles, box logs, results
text, object files, emitted text) stays under `.claude/raw-evidence/local-rtx-5080/effect-arms/`. It is not archived to
a release yet (`archive_raw.sh` uploads it; that is the user's call).

This is the final tree, after the second review round. Every table in sections 2–6 comes from the binaries built
from the final sources (`target/release/examples/emit` 04:53:19 and `target/release/mapal` 04:52:41, after the
last source edit — `find crates/*/src -newer` lists nothing), in `round3/`; the CPU timings in section 3 come from
the 04:08 build, which differs from the final one by the CSE replay-order rule and the divisor set's container
(the three timed programs' text is byte-identical on the final build: `tm/fin/`). Earlier rounds' measurements are history
(sections 7–8).

## 1. Intent (stated before measuring)

| change | fact | what the emitted code must show |
| --- | --- | --- |
| G1: an arm keeps the work it shares with a site nested in it, when that work must be gated (it may trap or not end where it is written, or it reads such work) | `guard_structure` own lists | that work is emitted inside the arm's branch (host: inside the `br` of the gated `Phi`; device cell: inside the cell's branch), no longer before it |
| G1's limit: total shared work (no trap, reads nothing the arm keeps) runs where it is written | own lists | the same text as before step 1: a task, a split or a device cell. No gated bulk op becomes sequential host code |
| G1's limit, round 2: a nested site's `Phi` stays in the arm when its site's work reads work the arm keeps | own lists, `enclosed` | that site is a branch inside the arm's branch, never a `select` in the flat walk reading the arm's value before it is written |
| `BoundsProof::divisor_total`: a divisor the alone proof ranges outside {0, −1} is total (G1's limit, G5) | `bounds_proof`, `bounds_alone` | such a division runs where it is written; only ownership reads it (`can_trap` flags and the emitter's checks unchanged) |
| `GuardSite::enclosed`: a site in a gated arm that reads gated work, or sits under a narrowing condition, is gated | `guard_plan` | that nested `Phi` is a branch inside the enclosing branch; a total, light nested site that reads only flat work stays a `select` |
| G3 (dead work joins its arm): built, then withdrawn (ADR-0053 D7) | — | — |
| CSE merges a value only within its guard scope; inside a loop body, each arm of a site is its own scope; a pair only when the representative precedes every consumer of the value it replaces in `topo_order` | rewritten graph | no merge of a gated arm's work with work every walk runs, or of a loop body's two arms into a value hoisted out of the loop; no merge replay cannot order |
| `LiftLoops`: a gated body arm's loop-invariant work goes into the lifted body; a gated `Phi` outside the loop is captured as a value; cloned invariant work only the loop read is dropped outside | rewritten graph | the division of an untaken in-body arm is inside the body's branch, not in a task before the fold; no dead copy of the body's invariant work stays outside |
| Shared-body trap position: a trap-recording body sites at several positions run (after `Inline`) records the running site's position | emitter (`@mapal_site`) | a thread-local store before each such site; a load in the body's trap block only; a module without such a body byte-identical |
| G4: a loop with a dead `Temporary` sink joins its arm | own lists | the driver CFG inside the branch (none in the suite) |
| G5: work written before a clock read leaves an arm that comes after the read, unless it could trap | own lists, `path_plan` | the work runs (in its task) before the read (none in the suite) |
| P0: a gated host `Phi`'s arm work is host-spine work | `path_plan` | no task holds that work (the emitter already ran it on the host) |
| `bounds_proof` reads through an overlay in `Eval::under` (compile time only) | none (same ranges) | no text change; guard-dense compiles stop being quadratic |

Data movement: none of the changes adds or moves a host↔device copy or an allocation for any program measured
here. Work moves into a branch only where it may trap. Total work stays a task or a device cell.

## 2. What moved (final binaries)

- Suite: `benches/local/gpu_changed.sh round3/changed --base-emit target/base-emit/615b06eef2a4/emit` over
  `benches/local/suite.txt` (35 programs + 2 cells × 5 faces) gives **same = 45, differs = 0**: nothing to time
  (`round3/changed/suite.tsv`).
- Committed programs (`emit_moves2.py`, `--rewrite`, default face): all 327 timed programs (clock-order's
  `timed_programs.txt`) on `x86-64-v3` and `rtx-5080` are **byte-identical** to the base emitter
  (`round3/emit-moves.timed.tsv`). So are the other 154 committed `.mapal` programs under `benches/` and `examples/`
  (`round3/emit-moves.other.tsv`); `examples/vector.mapal` errors on both arms.
- One intermediate build moved `examples/llama.mapal` on `x86-64-v3`: 256 `store i64 N, ptr @mapal_site` and the
  global, with no body reading the register (its shared bodies divide only by literals, which the emitter does not
  check). The store is now gated on the emitter's own trap check (`frame.rs:records_trap`), and `llama` is
  byte-identical again (`round3/llama.{base,new}.ll`).

So every suite and committed program is null by construction. The second review's reviewer re-ran the same
comparisons on its own rebuild (481 same, 1 error, both targets: `review-ownership/ev/cli-{native,gpu}.tsv`); this
section replaces the first round's tables, which predated the last source edit.

## 3. Listed programs (the reviews' shapes; not in the suite)

These live in `.claude/sprints/open-work/effect-arms/review-ownership/{probes,ev/probes,r2}/`. Timing: ABBA on CPUs
8–31, 40–63 (`tm/abba2.sh`), the program's own clock (ms); counters with `tools/pcount.py` (user-space
`perf_event_open`, all threads). Raw: `round3/abba_*.txt`.

| program | `rtx-5080` host / device text vs base | CPU host text vs base | CPU timing, on vs on-base (median [q1, q3]) | Mann–Whitney p | explained by |
| --- | --- | --- | --- | --- | --- |
| `nest_par` (4M-cell map, total, read by a nested site's arms) | identical / identical | P0 only: three empty tasks removed | n = 16: 5.734 [5.370, 6.012] vs 5.401 [5.308, 5.589] (+6.2%) | 0.31 (null) | same work: 735.7 M instructions on both arms (±0.05 M); cycles 289–357 M within each arm — scheduling spread of a 48-thread run |
| `nest_idx_par` (the map reads `a[i + k]`, trap-capable, shared by a nested site's arms) | no device module on either | the map moves from a pinned task into `main`'s branch (G1: legality) | n = 12: 54.382 [54.167, 54.705] vs 52.798 [52.393, 53.197] (+3.0%); one core (CPU 8), n = 8: +3.1% | < 0.001 | same instructions (780.10 M vs 780.11 M), +3% cycles (IPC 3.22 → 3.13). The hot loop is the same 177 instructions and opcode mix (`pshufd` 49, `pmuludq` 32, …), but register-allocated inside `main` it uses `xmm8–15` / `r8–15` in 132 instructions against 50 in the task function: REX prefixes make it 888 bytes against 803, and it starts at a different 64-byte offset (0 vs 48). Not thread placement (the one-core run keeps the gap) |
| `nest_par2`, `nest_par3`, `flat_par` | identical / identical (`flat_par`: none on both) | identical | not timed (null by construction) | — | — |
| `g5_untaken` (pre-read work only an untaken arm after the read uses) | — | the 8192 × 8192 fold runs before `t0` (G5) instead of lazily in the arm | wall, n = 6: 17.6 ms [17.0, 18.1] vs 2.4 ms [2.1, 3.4]; same output (3) | — | the stated cost of G5 (ADR-0053 D7): the work is no arm's, so it runs whether or not the arm is taken |
| `a11` (fold `% (13 + z)`, `z ∈ {0, 5}`, written before `t1`, read by a nested site's arms after it) | — | as base: the fold before `t1` | `t1 − t0` / `t2 − t1`: 39.7 / 0.001 ms (rtx-5080 41.8 / 0.001); base 40.9 / 0.004 | — | `divisor_total` proves the `%` total, so G1's limit lets the fold run where written. Before it, the fold fired at the `Phi` (reviewer: 1.7 / 44.8 ms) |

The `nest_idx_par` cost is a correctness move (the trap-capable map may not run when its arm is not taken). Its
generic fix is slice 2's: a gated bulk op dispatched as its own task from the branch (then it is a small function
again, register-allocated as the base task was). `nest_par`'s two ABBA runs (the reviewer's: +4.9%, p = 0.50; this
one: +6.2%, p = 0.31) both lean one way but neither is significant, and the instruction counts are equal.

Correctness probes, where text moves by design: `nesttrap`, `nesttrap2`, `nestcascade`, `nested_reclose`,
`nestgated`, `lift2`, `cseloop2`, `p43a`, `r1`–`r8`, `a6`. The trap-capable shared division is inside its branch and
the sibling sites that read it are branches inside it. Every probe gives the untaken-arm value on every walk
(section 6).

## 4. Compile time

`mapal build --emit-only` wall time on CPUs 8–31, interleaved, the base binary `mapal-base` (snapshot `615b06ee`)
against the final binary:

| program | base | final | where |
| --- | ---: | ---: | --- |
| `many_400.mapal` (400 chained guards, 3 nested), rewrite | 7.26 / 7.32 / 7.32 / 7.37 / 7.61 s | 7.43 / 7.42 / 7.45 / 7.41 / 7.43 s | equal |
| `many_400.mapal`, `--no-rewrite` | 7.76 / 7.63 s | 7.52 / 7.95 s | equal |
| `many_100.mapal` | 0.53 / 0.54 / 0.49 s | 0.55 / 0.55 / 0.48 s | equal |
| `examples/llama.mapal` (rewrite) | 13.89 / 13.42 / 13.42 s | 14.31 / 14.01 / 13.95 s | +3–4%, all in the LLVM stage (`dump-ir --stage=rewritten`: 1.43–1.59 s on both) |

One cause was found and fixed: the first form of the divisor fact was a `SecondaryMap` in `BoundsProof`, and the
emitter's `classifiable_at` copies the whole proof per query (the base's hot spot, `gdb` samples), so every copy
grew by a slot per morphism id of the graph — `llama` took 16.2 s. It is a hash set of the total divisions now. The
remaining +3–4% is **open**: toggling each new rule separately (the alone proof for divisions, the nested-`Phi`
read rule, the `LiftLoops` drop, the CSE replay-order check and its topo maps, the emitter's shared-body set) moves
`llama` by less than the run-to-run spread (±0.2 s); the emitted text is identical. The first round's `many_400`
gain (5.2 s, from the `bounds_proof` overlay) is not reproduced on the final tree: it is at base level, not slower.

## 5. Value gates and timing

No suite or committed program moves (section 2), so there is no A/B to time and no value gate to rerun for them.
The listed programs' timings are in section 3. The safety net is in section 7.

## 6. Tests (correctness)

- `mapal-rewrite/tests/guard_own.rs` (+ `guard_own/siblings.rs`) runs on raw, rewritten, and static + rewritten IR:
  - the probes; the review's sibling probes `r2`, `r6`, `r8` (in a loop body), `a6` (three sibling sites, one call
    whose untaken arm divides by zero) on taken and untaken paths, and the fact: the site writing `x` keeps its `Phi`
    in the arm and is `enclosed` (`a_sibling_site_reading_kept_work_stays_enclosed`);
  - G1 with `enclosed`, G1's limit (`shared_total_work_runs_where_written`), `a_trapping_nested_site_stays_in_its_arm`;
  - G4, G5 and `bounds_alone`, the CSE guard scope; the clock epoch of shared pre-read work
    (`shared_pre_read_work_keeps_its_epoch_when_total`: `% (13 + z)` leaves the arm and its `divisor_total` holds;
    `% (i + 1 − z)` stays — the open deviation, pinned);
  - the rewrite holes of a loop body's arms and three generator draws that crashed replay (two `LiftLoops` fixtures,
    and `cse_merges_only_in_replay_order`: the second review's `p80`, where CSE picked a representative that replay's
    `topo_order` reaches after a consumer of the value it replaced);
  - pins: the G3 gap (a dead trap-capable line; a dead total line pulling its producer out) and the labeled inner
    loop's call argument (`a_labeled_inner_loop_reads_its_invariant_at_the_call`, `a5c`);
  - a property over 192 generated programs (`testgen::guard_nest`): guards three deep, counted loops guarding on the
    counter, and now sibling guards bound in a block (conditions on parameters, arms reading the block's division,
    values read by later guards and the block's value) and divisions total by range (`(v % 3 + 4)`); once at
    3,000 programs (2,639 with nested guards, 2,554 with sibling guards, 1,885 with loops, 450 sparing a trapping
    untaken arm), all agreeing with the model on every walk. With the
    round-2 rule off (`guard_site_must(.., |_| false)`), the debug build fails the property on the new postcondition
    (`… outside every gated arm reads …`) and the release build on values (interpreter: read before write).
- `mapal-ir` `guard_plan`'s debug postcondition is now general: gated work is read only by gated work (or its owning
  `Phi` through the triple). The guard tests above run in the debug build.
- `backends/llvm/tests/differential/guards.rs` compiles, at `-O0` and `-O2`, raw and rewritten: the probes, `r2`, `r6`,
  `r8`, 12 generated programs (48 once), and `p175` (`differential_a_shared_body_traps_at_its_site`): its output before the
  trap must equal the oracle's (empty) at the exact and the default face. With the old body position (last site
  wins) it fails: `-6\n-32\n` before the trap.
- The second review's generator (`review-ownership/gen2`, 300 programs, four modes each, `check1.sh`): **300 of 300
  agree** with the model (`gen2-r6.log`, final binary), including p133, p175 and p224, the shared-body trap-position programs.
- CLI matrix (`target/release/mapal`; `run --interp` never rewrites):

| probe | `run --interp` | `run` (rewritten) | `run --no-rewrite` | `--target=rtx-5080` |
| --- | --- | --- | --- | --- |
| `nesttrap`, `nesttrap2` | 6 | 6 | 6 | 6 |
| `nestcascade`, `nested_reclose` | 7 | 7 | 7 | 7 |
| `r1`, `r2`, `r2h`, `r2k`, `r3`–`r8`, `a6`, `a6b`, `a6c` | the oracle's value | same | same | same |
| `p175`, `p133`, `p224` | trap | trap, nothing printed | trap, nothing printed | trap, nothing printed |
| `deadtrap`, `g3_gap`, `deadtotal1`, `a5c` | trap | trap | trap | — (G3 gap; `a5c`: the labeled loop's call) |

`mapal test` is not evidence for trap order: it compares outcomes, and on a trap it compares no output (it passed
`p175` while `run` printed two values first). The differential harness does the same (`native_observable` gives no
stdout on a trap), so `differential_a_shared_body_traps_at_its_site` compares the output before the trap itself.

## 7. Full suite (safety net)

Run in the first review round on that tree (`full-review/`): `box_run rc=0`; probe value gate 0 programs failed, 300
of 300 value-bound checks within bound; evidence 12,734 checks, 198 mismatches, the mismatch set identical to the
round before (standing rung checks — `kmajor-a` 82, `full-tile` 32, `grid-share` 18, … — on unchanged programs).
That run had no `LADDER=1` (83 stems against 115). It was not repeated for the final tree: the final emitter's host
and device text equals the base emitter's for every suite program, cell face and committed program (section 2), the
runtime library is unchanged, so the bundle's objects are the same. Competitor legs were not run (`TORCH=0 COMP=0`).

## 8. History: the first round (G1 strict), superseded

The first round moved `pt_gen_1024_512_256` (a total integer chain moved into a branch; same host machine code,
byte-identical cubin) and 57 committed programs (realized as at most one reordered instruction pair, the same SASS
mix and `ptxas` usage). ABBA, n = 5 per arm, iteration ms; `null` is the `on` object timed again. There were two runs
of `pt_gen`, both listed:

| program | run | on (median [q1, q3]) | on-base | null | Δ on / on-base | Δ null / on | Mann–Whitney p |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pt_gen_1024_512_256` | `results-reps10` | 4.513 [4.471, 4.693] | 4.873 [4.671, 4.973] | 4.558 | −7.4% | +1.0% | 0.175 |
| `pt_gen_1024_512_256` | `results` | 4.817 [4.732, 4.881] | 4.799 [4.791, 5.277] | 4.935 | +0.4% | +2.5% | 0.465 |
| `pt_llm_dec_b1_l2048` | `changed-llm` | 3.412 [3.411, 3.415] | 3.415 [3.409, 3.416] | 3.416 | −0.1% | +0.1% | 0.754 |
| `pt_llm_blkdec_b1_l4096_bf16` | `changed-llm` | 8.676 [8.672, 8.931] | 8.979 [8.675, 9.487] | 8.971 | −3.4% | +3.4% | 0.465 |

The two `pt_gen` runs time identical machine code (`cmp` of the cubins, `objdump` of the host objects). Their −7.4%
and +0.4% are therefore the machine's spread, and neither is significant. The round's full suite: `box_run rc=0`,
value gates passed, evidence 13,042 checks with 198 mismatches (standing rung checks on unchanged programs).
