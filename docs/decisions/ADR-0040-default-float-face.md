# ADR-0040: The default float face — full precision, bounded, order-unspecified, fastest per environment

Date: 2026-10-23 (supersedes the 2026-10-22 text "the reassociation face — a deterministic split-K", kept below as
Context) · Status: **accepted (Sapir, 2026-10-23 — "the default should always be full precision, error bound and
the fastest possible per default chosen environment (e.g. machine with cpu/gpu)"; on determinism as a requirement:
"why SHOULD it be an exact requirement?")**
Amends: ADR-0032 D1 (the default class is `default`, below; `exact` is opt-in). ADR-0032 D5 stands: the face is a
language-level permission (interim form: emitter flags, the `--contract` precedent); only its *realization* is
backend config. Related: ADR-0028 D4 (float folds sequential-pinned — now the `exact`/`contract` faces' rule, not
the default's), ADR-0039 (reduced formats, untouched: the default never changes format).

## Context (history — the 2026-10-22 opt-in face)

At M16 × N2048 × K7168, the ordered kernels Mapal and tuned CUTLASS emit take 220.9 µs (tuned CUTLASS, the best
ordered kernel measured) against cuBLAS's 51.2 µs; at M16 × N1024 × K4096, Mapal 0.176 ms against cuBLAS 0.0266 ms
(`docs/performance/gpu/kernels/competitive-cutlass.md`, `small-m-geometry-comparison.md`). The captured cuBLAS
dispatch at the first cell is a GEMM plus a separately launched `splitKreduce_kernel`, and it reproduces 5 of 256
sampled ordered-FMA outputs (`docs/performance/gpu/disassembly/executed-library-images.md`).

The IR says why an ordered kernel cannot follow. The site is a `TileSite` (`mapal-ir/src/algo.rs`) whose output
domain `rows·c` is independent per cell (`TilePlan`), and whose body is one `k` fold with a recorded operand order
(`mul_a_first`, `add_acc_first`). At M16 × N2048 that domain is 32 768 cells — 128 blocks of the one-thread-per-cell
kernel — while the RTX 5090 holds 1020 such blocks at once (`Launch::wave`). Seven eighths of the part idles, and the
only other parallel axis is the fold, which the oracle pinned in order (ADR-0028 D4).

S62 shipped an opt-in face (`--precision=reassoc`): `S` contiguous partial folds into a workspace, one deterministic
reduce launch in partition order. 47 of 48 measured split cells beat their ordered arm beyond null
(`benches/results/gpu/s62/splitk-reassoc/`). Sapir then moved the line: the default is the fastest bounded
realization, and bit-exactness is a testing mode, not a semantic.

## Decision

**D1 — Faces.** Two axes: *steps* (`separate`: `fmul` + `fadd`, two roundings; `fma`: one) and *order* of a tile
site's `k` fold (`sequential`; `fixed`: D3's partition order, bit-replayable; `free`: unspecified, run-to-run bits
may differ).

| face | steps | order | flag | oracle / gate |
| --- | --- | --- | --- | --- |
| **default** | fma | free | none | D2's a-priori bound, never bits |
| exact | separate | sequential | `--exact` | interpreter, bit for bit |
| contract | fma | sequential | `--order=sequential` | the CPU contract build, bit for bit |
| fixed (test/debug) | separate | fixed | `--no-contract --order=fixed` | interpreter replays the compiled order (D3), bit for bit |
| fixed + fma | fma | fixed | `--order=fixed` | D3's order computed by the harness, bit for bit |

The default never changes format (FP32 stays FP32; TF32/BF16/FP8 only via `--precision=`). It permits one-rounding
`fma` steps and any evaluation order of a tile site's `k` fold whose combine is the fold's own `+`. `Reduced::Reassoc`
is gone; order is `EmitOpts.order`, steps `EmitOpts.contract` (default `true`).

**D2 — The a-priori bound, checked by every default-face value gate.** `u = 2⁻²⁴` (f32; `2⁻⁵³` f64),
`γ_n = n·u / (1 − n·u)` (Higham 2002, Lemma 3.1), `M = |seed| + Σ_k |a_k·b_k|`. For every realization the default
admits — sequential, fixed split into `S`, atomic split into `S` combined in any order, stream-K pieces:

`|out − exact| ≤ γ_{K+1} · M`

A term in piece `i` (length `kc_i`) meets at most one product rounding, `kc_i` fold additions and `pieces − 1` combine
additions; `kc_i + pieces − 1 ≤ K` because pieces are disjoint and non-empty, and Lemma 3.1 holds for any summation
order. The sharper realization bound `γ_{kc+S}·M` (the old D3) is reported, not gated. D2 assumes no overflow: past the format's range see the Amendment (2026-12-03) at the end.
**Gate:** `ref` and `M` in f64 over the same operands; accept iff `|got − ref| ≤ γ_{K+1}(2⁻²⁴)·M + γ_{K+1}(2⁻⁵³)·M`.
Whole-program probes: each printed value within relative `2·γ_{K+1}` of the exact-face `.expect`, `K` the program's
longest tile-site `k` (`benches/gpu/value_gate.py`; `ponytail:` read from the probe stem until `mapal dump-ir`
prints fold lengths).

**D3 — Fixed order (test/debug).** The 2026-10-22 order verbatim: for a site split into `S` (`kc = K/S`),

```
P_0 = fold(seed, k ∈ [0, kc))       P_z = fold(0.0, k ∈ [z·kc, (z+1)·kc))  z ≥ 1
out = ((P_0 + P_1) + P_2) + … + P_{S−1}
```

realized as partial folds into a workspace and one reduce launch; bits are a function of `(site, profile)`. The
emitter publishes the orders it compiled (`Emission.orders`: fold morphism, `S`), the interpreter replays them
(`mapal_interp::run_ordered`). `mapal test` runs this face: the oracle computes no `S`, it is handed the compiled one.

**D4 — Free-order realizations are rungs, each with an OFF arm:** `splitk` (D3's workspace + reduce, deterministic,
legal under `free`), `splitk-atomic` (partials `atomicrmw fadd` into a zeroed output: no workspace, no second
launch), `streamk` (a resident grid walks the `tiles × panels` iteration space in equal shares; a piece of a tile
ends in the same atomic add). Legality reads IR facts only: one writer per output cell (`TilePlan`), the step
`acc ⊕ a·b` with `⊕ = +` (`TileSite.{mul_a_first, add_acc_first}`), a constant seed carried by piece 0, `k` cut into
whole panels (`bounds_proof` covers every piece's reads), `f32`/`f64` (`red.global.add` exists on every profile's
`sm`), no epilogue group, row-major store, one stream. Forbidden on the device: fast-math flags on emitted
instructions (the text fixes the arithmetic; LLVM may not re-bracket). On the host: only `reassoc` and `contract`
flags, never `afn`, `arcp`, `ninf`, `nnan` or `nsz` — order may move, a step's rounding may not.

**D5 — Per-part default = measured.** *Superseded (hardware-properties, 2026-11-21): no rung is decided per part;
`rules.rs` reads physical properties and the former rows' measurements are replayed in `rung_replay.tsv`.* A rung
shipped OFF for `(part, fill, face)` only through a `GPU_RUNGS_OFF` row with a cite. The 3090 `splitk` rows (`Face::Exact`) govern only the fixed face on separate steps. Rows for
`splitk-atomic` and `streamk` come from `benches/results/gpu/s63/default-float/`.

## Alternatives rejected

| Alternative | Why not |
| --- | --- |
| Determinism as a requirement of the default | Sapir: "why SHOULD it be an exact requirement?" Bits stay checkable where needed (`exact`, `fixed`); the default is checked against a bound. |
| A reduced format by default (TF32) | Changes precision, not just order; the default stays full precision. |
| `atomicAdd` partials | Rejected for the *fixed* face only (order then depends on scheduling). On the default face order is unspecified by decision: it is `splitk-atomic`. |
| A tree inside one block (ADR-0028 D1 shape) | Parallelism the block already has; empty SMs need more blocks, not more threads per cell. |
| The interpreter derives `S` | `S` is a function of the part; the interpreter has no profile. It replays `Emission.orders`. |
| A tuned `S` table per shape (the library way) | A constant per (part, shape) that no fact explains; the derivation states why, measured OFF rows say where it does not pay. |
| Fast-math (`afn`, `nsz`, `ninf`, …) on the host | Changes a step's result or special values, not just order: outside D2. |

## What would falsify it

A default-face output outside D2's bound (a compiler bug); a `fixed` output differing from D3's order, or from itself
run to run; a rung whose ON arm loses beyond the box's null on a part without an OFF row.

## The interpreter

It stays the `exact` oracle and computes no `free` result. Given `Emission.orders` it computes the `fixed` face's
bits (`run_ordered`), which is what `mapal test` and `crates/backends/llvm/tests/splitk.rs` check.

## Amendment (2026-12-03): values past the range

Approved by Sapir, 2026-12-03. Change: `openspec/changes/value-gate-past-the-range/`. D1-D5 stand as written.

**Why.** D2 is the standard model's bound (Higham, Lemma 3.1): it assumes no overflow. Read literally past the format's
range (`ref` and `M` in f64) it admits, where every operand is finite, only a finite value near the f64 reference,
rejecting every non-finite value including the exact face's own `NaN`; over an infinite operand it is undefined. So it
does not decide which non-finite value an admitted realization (D1: `fma` steps, any order) prints. The nightly arm64
`narrow.rs` failure ("-inf vs NaN") was this: a fused step keeps a product the exact face rounds to `+inf`.

**A-1 — "Past the range" is a fact.** `mapal_interp::Bound::past` (`crates/mapal-interp/src/bound.rs`, `bound/past.rs`)
holds, per printed value, the values a realization may take beyond `total`, the composed D2 bound. A value is past the
range where a deviation reaching it may decide an overflow: an operation with a realization choice (an fma pair, a
regrouped fold, a member rounding, a builtin's contract) or a deviating operand whose D2 magnitudes `M` (the finite
terms; an overflowed product a fused step keeps counts its exact `|a·b|`) reach the format's overflow threshold within
their deviation; a narrow rounding whose operand may round to either side of its format's threshold; an infinity
meeting an operand a deviation may take to zero; and everything computed from such a value. A special value (`+inf`,
`-inf`, `NaN`) absorbs every finite deviation and has none of its own, so where every face computes the same special
value the bound stays finite and the value is not past. `M` through plain fold chains is `|seed| + Σ|terms|`.

**A-2 — What the gate admits there.** The values are `mapal_ir::FaceValues` (`crates/mapal-ir/src/algo/face.rs`):
a finite interval `[lo, hi]` and which of `+inf`, `-inf`, `NaN` (`pinf`, `ninf`, `nan`), an enclosure built by each
operation's transfer on its operands' values (`bound/values.rs`; a regrouped sum in any order: `FoldSum`; a regrouped
product: `FoldProd`). `mapal_ir::face_admits(got, exact, bound, past)`: not past, D2 as written (a non-finite exact
value admits only itself, `NaN` any `NaN`); past, any value `FaceValues::has` or a finite `got` within `bound` of a
finite exact value. So the CI case admits `{-inf, NaN}`, an overflow of one sign admits that infinity only, and a fused
step that keeps an overflowing product admits a finite value in the enclosure. `NaN` propagates in the total (never
dropped by the max), and a `NaN` bound admits nothing by itself. A comparison reading a past value yields a decided
bool (`bound::compared`, `DECIDED`) on the exact face only where its operands compare either way; a guard on it selects
the join of both arms' values, the other arm run aside (`eval::speculate`), `FaceValues::ANY` where that arm traps or
runs long. A printed value is read back within its own format's rounding (`FaceValues::printed`).

**A-3 — What it still rejects.** A non-finite value outside the enclosure (the other infinity, `NaN` where the
realizations cannot produce one), a finite value outside it and outside `bound`, any non-finite value where the value
is not past, and every value of a program whose past values leave `NaN` unreachable. D2 inside the range is untouched.

**A-4 — Known limits** (`tasks.md`, the module docs):
- The flip assumption: an integer or a bool a decided guard selects, and a loop's trip count a past comparison decides,
  stay the exact face's, so a realization taking the other arm prints the other arm's value: a false reject (`y > MAX
  -> 1 | 2`). Direction: the set of both arms' values carried through integer operations (open task).
- Cases follow one node's leaving the range; a node whose operands leave through two nodes starts its own cases
  (`bound/past.rs`), so correlation between two sources is not kept (a combination that cannot co-occur is admitted).
- `FaceValues::join` is the interval hull: a join of two finite parts admits the values between them.
- The aside run of a guard's other arm is capped at `SPECULATE = 2^24` steps (`eval.rs`); past it any value is admitted.
- Full-size GPU programs have no composed bound (the interpreter is too slow): a non-finite exact token there stays
  "unchecked, reported" (`benches/gpu/value_gate.py`).
