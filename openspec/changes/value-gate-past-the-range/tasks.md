# Tasks

- [x] 1 Diagnose the nightly arm64 failure: same IR through clang `-O1` for arm64 (`fmadd`), x86-64 (`mulss`+`addss`),
  x86-64 `-mfma` (`vfmadd231ss`), NVPTX (`fma.rn.f32`); reproduce "-inf vs NaN" on x86-64 with `-mfma`
- [x] 2 `mapal_ir::face_admits` + unit test (`face_admits_inside_and_past_the_range`)
- [x] 3 Emulator fused builds: `emu::fused_flags`, `build_emulated_with`, `MAPAL_EMU_FUSED=1`
- [x] 4 `narrow.rs`: gates through `face_admits`, fused arm, `fused_overflow` coverage; the old gate under the fused
  build fails exactly as CI did (#61, line 0)
- [x] 5 `gemv_stream.rs`, `iota_law.rs`, `composed_bound.rs`, `benches/gpu/value_gate.py` through the same rule
- [x] 6 Run narrow + every test sharing the gate, base and `MAPAL_EMU_FUSED=1`
- [x] 7 `mapal-place::props p2_large_grids` (2026-11-28 ubuntu): real closed-form error of the hybrid order near the
  keep's working set, sampled at random (no fixed seed); evidence recorded, fix left to the placement track
- [x] 8 `generated_overflow_under_contraction`: 16 generated programs with bf16 weights past f32's range
- [x] 9 Review round: `Bound::past` as a fact of the composed bound (special values absorb deviations; range tests per
  operation; propagation), `total` propagates `NaN`, D2's `M` through plain fold chains (chain node); bound.rs split
  (`bound/grid.rs`, `bound/range.rs`, `bound/tests.rs`); interpreter tests (`special_values_pass_through_exactly`,
  `an_overflow_a_fused_step_keeps_is_past`, `a_sum_past_the_range_and_a_fixed_infinity`,
  `a_narrow_rounding_either_side_of_its_infinity_is_past`, `a_nan_part_leaves_the_total_nan`, D2 `M` in
  `f32_products_and_exact_roundings`)
- [x] 10 `face_admits(got, exact, bound, past)`; every gate passes the fact (`emu::past_lines`, `emu::within_face`);
  `math.rs` / `exp.rs` routed (builtin special values now exact in the composed bound); CLI `past:<bound>`, REPL
  "(past the range)", `value_gate.py` reads it
- [x] 11 `narrow.rs`: fused rebuild only where it differs from the base build; `fused_overflow` counts fused ≠ base in
  one fixed emulator order (`SERIAL`); coverage `special_fixed` / `special_past`; in-test check that NaN or the other
  infinity fails on every fixed special line
- [x] 12 A/B: mutants (∞→NaN, sign flip) on 209 default-face lines — 153 caught, all 56 admitted are past; a gate
  ignoring `past` fails the CI case (#61 fused OFF line 0 `-inf vs NaN`); reviewer's #28 line 4 classified fixed
- [x] 13 Route the remaining fixed-floor `within` gates (12 files) through `face_admits` + `past_lines`
  (`emu::within_face_by`; `hardware_properties` / `machine_place` strict D2: no oracle fact there)
- [x] 14 Review round 2: `FaceValues` (the values past the range) per node — transfers (`bound/values.rs`), regrouped
  folds in any order (`FoldSum`), the gate admits one of them (a finite fused value against a non-finite exact one; one
  sign of overflow only); `NaN` bound admits nothing by itself
- [x] 15 A guard over a past value selects any value (`bound::compared`, `DECIDED`, `selected_any`)
- [x] 16 `emu/face.rs`: per-print `past`, `fuses` probe, `fused_rebuild` / `base_fuses`; `MAPAL_EMU_FUSED=1` no
  longer rebuilds; the 64-program fused count reported, not required
- [x] 17 `value_gate.py`: `past:<bound>:<values>` tokens; M / relative forms report past-the-range tokens unchecked
- [x] 18 `generated_fused_steps_avoid_the_overflow` (`scale` 4) and interpreter tests for the reviewers' shapes
- [x] 19 Review round 3: an fma pair's add keeps its product's rounding where the exact sum overflows (`2u·|fl(a·b)|`,
  the values' margin: a fused step rounding to `±f32::MAX` where the exact face ties to an infinity); a guard over a
  past value selects the join of both arms' values where both ran (an ungated guard; a gated arm: any value); a
  regrouped product fold's values from its factors (`FoldProd`: overflow, vanishing, sign, the subnormals); a print
  read back within its own rounding (`FaceValues::has_printed`, `value_gate.py` `has_printed`); `mapal test
  --weakest` through `face_admits` (`mapal-cli` `gate.rs`); `hoisted_zero.rs` through `face_admits` (strict D2)
- [x] 20 `testgen::NearEndProg` (fma pairs at `f32`'s end, plain operands and fma pairs', a guard on the sum, product
  rows of `10³⁰` / `10⁻³⁰`); `composed_bound.rs` `realizations_at_the_range_end_within_the_composed_bound`: Rust's
  separate and fused `f32`, the guard's arms, product orders and the emulated device's base and fused builds admitted,
  wrong specials and far values not
- [x] 21 Review round 5: a comparison reading a past value decides its bool on the exact face only where its operands'
  values compare either way (`guard::compared`, `outcomes`: `y > 1` over `[3.4e38, MAX] ∪ {+inf}` is a plain bool);
  a decided guard's gated arm (heavy, trap-capable, a conditional read) runs aside for the bound (`eval::speculate`:
  arms are effect-free — no token crosses a `Phi`, I4 —, its own objects, the triple's slot put back, `2²⁴` steps
  off the run's budget; trapped or long: any value), so the value it selects is the join of both arms'
- [x] 22 Values never below zero (`NONNEG`: a square, a sum / product / quotient of such, `exp`, `sqrt`, a narrow
  rounding of such; `past::clamp`): `sqrt` of a sum of squares is never `NaN`; `sqrt`'s values never below zero
- [x] 23 Values beyond the bound (`bound/past.rs`, `Vals { all, out, whole, src, cases }`): a realization whose path
  — and the exact face's — stayed inside the range and off every singular step (a divisor, a `sqrt` operand or an
  infinity's multiplicand a deviation takes to zero; a product fold's subnormal partials) is within `total`;
  `Bound::past` holds the rest, case by case of the one node whose leaving the range it follows (two reads of one
  value stay one value: `q − 0.75·q` is `NaN` where `q` overflows, never `−∞`); where no realization is within a
  first-order bound (`whole`) the values alone, `total` 0
- [x] 24 A print read back: `Bound::past` widened at the source by the print's own format (`FaceValues::printed`:
  `f32` half a unit, `f64` exact) — `has_printed` (and `value_gate.py`'s twin) removed; `emu::past_lines` one entry a
  token (a text print's tokens none), `token_past` strict where prints run together
- [x] 25 The tolerance gates of `f8`, `wgmma16`, `split_tile`, `placement`, `site_choice`, `half_tile` (generated /
  post) through `face_admits` (no `past`: their generators stay inside the range — a value past it fails loudly);
  `model_scale_once.sh` passes the twin's `_xbound.expect` where the bundle made one
- [x] 26 `NearEndProg`: the guard with a gated arm (a fold; its other arm run aside: the join) and a gated guard whose
  comparison never flips (`y > 1`: its arm's value within its bound, not past); interpreter tests
  `a_square_root_of_a_sum_of_squares_is_never_nan`, `two_reads_of_a_past_value_stay_one_value`, the guard test's
  gated join and no-flip lines
- [ ] Known false reject (the flip assumption): an integer or a bool a decided guard selects is the exact face's —
  a realization taking the other arm prints the other arm's (`y > MAX -> 1 | 2`); a loop's trip count a past
  comparison decides. Direction: a selected integer as the set of both arms' values, carried through integer
  operations to its prints
- [ ] GPU acceptance (`box_run.sh` splitk programs, the suite's K / M forms): no composed bound for full-size
  programs (the interpreter is too slow there) — a non-finite exact token stays "unchecked, reported"
