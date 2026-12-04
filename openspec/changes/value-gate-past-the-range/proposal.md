# Value gates past the format's range

## Why

The nightly "Full tests" workflow failed on 2026-11-28 and 2026-12-01 (runs 46201477869, 46606305984) on the
macos-latest arm64 shard only: `crates/backends/llvm/tests/narrow.rs` generated program #61 (0-based, `par_check`),
"default device narrow-tile OFF line 0: -inf vs NaN".

Mechanism (reproduced on x86-64): the program's `y[0]` folds `acc + a·b` over a bf16 weight column whose first element
is `−inf` and whose other products (`3.25 · 2.1e38`, …) overflow `f32` when rounded alone. The default face emits the
OFF arm's step as a `contract` pair (`fmul contract` + `fadd reassoc contract`, `step_algebra`); clang `-O1` fuses it
where the target has an FMA unit — AArch64 `fmadd`, x86-64 `-mfma` `vfmadd231ss`, NVPTX `fma.rn.f32` — so the product
is never rounded and `−inf` stays `−inf`. The exact face (and the base x86-64 build: `mulss` + `addss`) rounds the
product to `+inf` and prints `−inf + inf = NaN`. The fused value is the exact extended-real value (f64: `−inf`).

The contract pair is not the only source: the ON arm's tile kernels call `llvm.fma.f32` explicitly, which base x86-64
lowers to a correctly rounded `fmaf` call — so the base x86-64 build already prints fused values there — and a split
order (stream-K / split-K partials) changes which partial overflows. Fusion and order both decide which non-finite
value comes out; the CI failure showed only where the base build differed from the exact face on arm64.

The gate compared values with a relative tolerance, which no non-finite value meets against a different non-finite
one, and which admitted any value against an infinite exact one (`inf ≤ tol·inf`).

ADR-0040 D2 is the standard model's bound (Higham, Lemma 3.1): it assumes no overflow. Its gate read literally past the
range (`ref` and `M` in `f64`) admits, where every operand is finite, only a finite value near the `f64` reference —
rejecting every non-finite value, the exact face's own `NaN` included — and over an infinite operand it is undefined.
So D2 does not decide which non-finite value an admitted realization (D1: `fma` steps, any order) prints.

## What changes

- **A fact, not a reading of the bound** (`mapal_interp::Bound::past`, `crates/mapal-interp/src/bound.rs`): a printed
  value is past the range where a deviation reaching it may decide an overflow — an operation with a realization
  choice (fma pair, regrouped fold, member rounding, builtin contract) or a deviating operand whose D2 magnitudes `M`
  (finite terms; an overflowed product a fused step keeps counts its exact `|a·b|`) reach the format's overflow
  threshold within their deviation; a narrow rounding whose operand may land on either side of its format's threshold;
  an infinity meeting an operand a deviation may take to zero; and everything computed from such a value. A special
  value (infinity, `NaN`) absorbs finite deviations and has none of its own, so the composed total stays finite where
  every face computes the same special value; the total propagates `NaN` (never dropped by the max).
- **D2's `M` through plain fold chains**: a regrouped fold over plain (untracked) terms kept only `|total|` as `M`; it
  now keeps `|seed| + Σ|terms|` (one chain node per fold execution, grown in place — the step is the accumulator's only
  reader).
- **The values past the range** (`mapal_ir::FaceValues`, `crates/mapal-interp/src/bound/values.rs`): a past value
  carries the values its realizations may take — a finite interval and which of `+∞`, `−∞`, `NaN` — an enclosure built
  by each operation's transfer on its operands' values (a value not past: its exact value within its deviation margin;
  a special value itself), rounding the real results to the format (a magnitude at the threshold an infinity), a
  product a fused step may keep kept unrounded too, a regrouped fold's terms summed in any order (`FoldSum`: the
  positive and negative parts a partial reaches, a term that rules a sign out). So a fused step that keeps a product
  the exact face rounds to `+inf` prints a finite value inside the extended-range reference's enclosure (admitted), an
  overflow of one sign only admits that infinity (`−inf`, `NaN` rejected), the CI case admits `{−∞, NaN}`.
- **A guard over a past value** (`bound::compared` / `DECIDED`): a comparison reading a past value yields a decided
  bool; a guard on it selects any value (`FaceValues::ANY`: the oracle ran one arm). An integer a past comparison
  decides, a loop's trip count and an arm's own prints stay under the flip assumption (stated in the module doc).
- `mapal_ir::face_admits(got, exact, bound, past: Option<&FaceValues>)`: not past — D2 as written, a non-finite exact
  value admits only itself; past — one of its values, or a finite value within the bound of a finite exact value; a
  `NaN` bound admits nothing by itself.
- The gates read the fact: `narrow.rs`, `gemv_stream.rs`, `iota_law.rs`, `math.rs`, `exp.rs`, `composed_bound.rs`
  and the twelve relative-tolerance copies (`zero_fold`, `row_block`, `calls`, `long_rows`, `plan_cost`,
  `horizontal`, `fold_algebra`, `generic_fusion`, `flash_attention` `within` / `within_member` / `check_finite`;
  `hardware_properties` compares two realizations with no oracle run and `machine_place` its own GEMM reference: no
  value past the range, strict D2) — each print's `past` from `run_bound` (`emu::past_lines`, `emu::within_face_by`,
  `emu/face.rs`); `benches/gpu/value_gate.py` (twin `admits`; `mapal run --interp --bound` prints a past value as
  `past:<bound>:<lo>:<hi>:<specials>`, `FaceValues::token`; the M and relative forms have no such fact and report a
  token past the range as unchecked instead of deciding it).
- The emulator builds a program as an FMA target does (`emu::fused_flags`, `build_emulated_with`; `MAPAL_EMU_FUSED=1`);
  whether a fused rebuild differs from the base build is probed (`emu::fuses`: a `contract` pair compiled and run with
  the base build's flags — AArch64, `MAPAL_EMU_FUSED=1`, a `CC` that fuses by default need none); `narrow.rs` rebuilds
  both default-face arms fused there, reports (does not require) the fused-versus-base count over its 64 programs, and
  two generated tests force the shapes: `generated_overflow_under_contraction` (`scale` 2: infinite weights among
  finite products past the range) and `generated_fused_steps_avoid_the_overflow` (`scale` 4: every weight finite,
  products past the range of both signs — a finite fused value against a non-finite exact one).

## Not changed

`mapal-place::props p2_large_grids` (the 2026-11-28 ubuntu failure): a real closed-form error of the hybrid order near
the keep's working set, sampled with a fresh seed per nightly; left to the placement track (evidence in the report).
