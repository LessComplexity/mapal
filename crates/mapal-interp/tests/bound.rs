//! bound-blkdec: `run_bound`, the composed bound of the default face (ADR-0041
//! D5 `bound(o)`) — each operation's own deviation from the IR facts,
//! composed through the program's derivatives: a member's known roundings
//! per `(product, slot)`, a regrouped fold's order, a narrow rounding that
//! absorbs a deviation short of a tie, a Newton step's contraction.

use mapal_interp::{Bound, Outcome, run_bound, run_weakest};

fn ir(src: &str) -> mapal_ir::CategoryIr {
    let po = mapal_syntax::parse(src);
    assert!(po.diagnostics.is_empty(), "{src}");
    mapal_lower::lower(src, &po.program).expect("lowers")
}

fn bounded(src: &str) -> (Vec<f64>, Vec<Bound>) {
    let (r, b) = run_bound(&ir(src), 100_000_000);
    assert!(matches!(r.outcome, Outcome::Done(_)), "{src}");
    let v = r
        .output
        .split_whitespace()
        .map(|x| x.parse().unwrap())
        .collect();
    (v, b)
}

fn gamma(n: f64, u: f64) -> f64 {
    n * u / (1.0 - n * u)
}

fn bf16(x: f64) -> f64 {
    let n = mapal_ir::NarrowFloat::Bf16;
    f64::from(mapal_ir::narrow::widen(n, mapal_ir::narrow::round(n, x)))
}

const DOT: &str = "fn main() {
    16 -> iota -> map {
        t -> t -> widen<f32> -> v;
        v / 3.0 + 0.1
    } -> x;
    16 -> iota -> map {
        t -> t % 5 - 2 -> widen<f32> -> v;
        v / 8.0 -> to<bf16>
    } -> w;
    16 -> iota -> rk;
    (0.0, rk) -> fold: bf16 | f32 {
        acc, k -> w[k] -> widen<f32> -> wv;
        acc + x[k] * wv
    } -> y;
    y -> println;
}";

/// A dot product of f32 `x` (off the bf16 grid) and bf16 `w` under
/// `: bf16 | f32`: `x`'s known roundings as one `(product, slot)` — their
/// signed sum `|Σ δ_k·w_k|` — plus the free order on a tensor core's
/// accumulator, `2·γ_17(2⁻²³)·Σ|x_k·w_k|`. The weakest oracle is inside.
#[test]
fn member_roundings_and_order_on_a_dot() {
    let (v, b) = bounded(DOT);
    let (mut e, mut m) = (0.0, 0.0);
    for t in 0..16 {
        let x = f64::from(t as f32 / 3.0 + 0.1);
        let w = f64::from((t % 5 - 2) as f32 / 8.0);
        e += (bf16(x) - x) * w;
        m += (x * w).abs();
    }
    let order = 2.0 * gamma(17.0, 2f64.powi(-23)) * m;
    assert!((b[0].member - e.abs()).abs() <= 1e-12, "{:?} vs {e}", b[0]);
    assert!((b[0].order - order).abs() <= 1e-12, "{:?} vs {order}", b[0]);
    assert!(
        (b[0].total - (e.abs() + order)).abs() <= 1e-12,
        "{:?}",
        b[0]
    );
    assert_eq!(b[0].flip, 0.0);
    let weak: f64 = run_weakest(&ir(DOT), 100_000_000, &[])
        .output
        .trim()
        .parse()
        .unwrap();
    assert!((weak - v[0]).abs() <= b[0].total, "{weak} vs {}", v[0]);
}

/// The same dot without `: bf16 | f32`: no member rounds, the order is the
/// f32 accumulator's over D2's `M = Σ|x_k·w_k|` (the chain of plain terms,
/// not `|y|`); an exact value rounded to bf16 deviates nowhere.
#[test]
fn f32_products_and_exact_roundings() {
    let src = DOT.replace("fold: bf16 | f32", "fold");
    let (_, b) = bounded(&src);
    assert_eq!(b[0].member, 0.0);
    let m: f64 = (0..16)
        .map(|t| {
            let x = f64::from(t as f32 / 3.0 + 0.1);
            (x * f64::from((t % 5 - 2) as f32 / 8.0)).abs()
        })
        .sum();
    let order = 2.0 * gamma(17.0, 2f64.powi(-24)) * m;
    assert!(
        (b[0].order - order).abs() <= 1e-6 * order,
        "{:?} vs {order}",
        b[0]
    );
    let exact = "fn main() {
    2.5 -> x;
    x / 3.0 -> to<bf16> -> y;
    y -> widen<f32> -> println;
}";
    let (_, b) = bounded(exact);
    assert_eq!(b[0].total, 0.0, "{:?}", b[0]);
}

/// A narrow rounding of a value that carries a deviation: short of the near
/// tie it gives the exact face's bits (bound 0), else one grid step at most.
#[test]
fn narrow_rounding_absorbs_short_of_a_tie() {
    let src = DOT.replace(
        "    y -> println;",
        "    y -> println;\n    y -> to<bf16> -> z;\n    z -> widen<f32> -> println;",
    );
    let (v, b) = bounded(&src);
    let (y, e) = (v[0], b[0].total);
    let r = bf16(y);
    let ulp = 2f64.powi(y.abs().log2().floor() as i32 - 7);
    let near = (ulp / 2.0 - (r - y).abs()).max(0.0);
    if e < near {
        assert_eq!(b[1].total, 0.0, "{:?} (e {e}, near {near})", b[1]);
    } else {
        assert!(b[1].total <= ulp + e, "{:?} (e {e}, ulp {ulp})", b[1]);
    }
}

/// Newton's square root under `: bf16 | f32` (each step's `t` may round):
/// the steps contract, so the bound is the last rounding's — about
/// `u_t·|sd|` — not 16 of them, as a per-operation composition would count.
#[test]
fn a_newton_fold_contracts() {
    let src = "fn main() {
    2.7 -> ra;
    16 -> iota -> rn;
    (1.0, rn) -> fold: bf16 | f32 {
        acc, k -> 0.5 * (acc + ra / acc)
    } -> sd;
    sd -> println;
}";
    let (v, b) = bounded(src);
    let ut = 2f64.powi(-8);
    assert!((v[0] - 2.7f64.sqrt()).abs() < 1e-6, "{v:?}");
    assert!(
        b[0].total > 0.0 && b[0].total <= 2.0 * ut * v[0],
        "{:?}",
        b[0]
    );
}

/// `10^p` as a Mapal literal (the generators' digits).
fn pow10(p: usize) -> String {
    format!("1{}.0", "0".repeat(p))
}

/// A generated program in the formatter's layout (CLAUDE.md: generated
/// source is formatted too).
fn formatted(src: &str) -> String {
    mapal_syntax::format_source(src).expect("formats")
}

/// Past the range, not past it: special values the same on every face — an
/// f32 overflow no deviation reaches, an fma pair over it, a deviating value
/// (far from zero) times it, a deviating value far past `f16`'s range
/// rounded to `f16` — print with a zero bound and not `past` (a gate demands
/// the special value itself).
#[test]
fn special_values_pass_through_exactly() {
    let tail = format!(
        "    y -> println;
    {} * 10.0 -> huge;
    huge * 1.5 + 0.25 -> s;
    s -> println;
    y * huge -> t;
    t -> println;
    y + 100000.0 -> h;
    h -> to<f16> -> hf;
    hf -> widen<f32> -> println;",
        pow10(38)
    );
    let (v, b) = bounded(&formatted(&DOT.replace("    y -> println;", &tail)));
    assert!(v[0].is_finite() && b[0].past.is_none(), "{v:?} {:?}", b[0]);
    assert_eq!(v[1], f64::INFINITY);
    assert!(v[2].is_infinite());
    assert_eq!(v[3], f64::INFINITY);
    for x in &b[1..] {
        assert!(x.past.is_none() && x.total == 0.0, "{x:?}");
    }
}

/// The nightly arm64 case (narrow #61's shape): `Σ a·b` over a column whose
/// even weights are `−inf` and whose odd products overflow `f32` when
/// rounded alone (the exact face: `−inf + inf = NaN`) and stay exact in a
/// fused step (`−inf`): `past`, a finite total, its values `{−∞, NaN}` (no
/// `+∞`, no finite value: the `−inf` term is in every order). A finite
/// weight read as is is not past.
#[test]
fn an_overflow_a_fused_step_keeps_is_past() {
    let src = format!(
        "fn main() {{
    8 -> iota -> kk;
    8 -> iota -> map {{ e -> e -> widen<f32> -> v; v / 4.0 + 3.0 }} -> a;
    8 -> iota -> map {{ e -> e % 2 * 7 - 5 -> widen<f32> -> v; v * {} -> to<bf16> }} -> w;
    (0.0, kk) -> fold {{ acc, q -> w[q] -> widen<f32> -> b; acc + a[q] * b }} -> y;
    y -> println;
    w[1] -> widen<f32> -> println;
}}",
        pow10(38)
    );
    let src = formatted(&src);
    let (r, b) = run_bound(&ir(&src), 100_000_000);
    assert!(matches!(r.outcome, Outcome::Done(_)), "{src}");
    assert_eq!(r.output.lines().next(), Some("NaN"), "{}", r.output);
    let p = b[0].past.expect("past");
    assert!(b[0].total.is_finite(), "{:?}", b[0]);
    assert!(p.ninf && p.nan && !p.pinf && !p.finite(), "{p:?}");
    assert!(b[1].past.is_none() && b[1].total == 0.0, "{:?}", b[1]);
    // The fused realization in f32: `−inf` (the exact extended value).
    let fused = (0..8).fold(0f32, |acc, q| {
        let w = if q % 2 == 0 { f32::NEG_INFINITY } else { 2e38 };
        (q as f32 / 4.0 + 3.0).mul_add(w, acc)
    });
    assert_eq!(fused, f32::NEG_INFINITY);
    assert!(p.has(f64::from(fused)));
}

/// A sum whose terms' `M` passes the range while the exact face's value is
/// finite (alternating `±2·10³⁸`: sequentially 0, a regrouped order may
/// overflow): `past`, the order term finite — its values beyond the bound
/// the orders that overflow (either sign, both `NaN`), a finite total
/// within the bound. One infinite term among small finite ones: the same
/// infinity in any order — not `past`.
#[test]
fn a_sum_past_the_range_and_a_fixed_infinity() {
    let src = format!(
        "fn main() {{
    64 -> iota -> map {{ e -> e % 2 * 4 - 2 -> widen<f32> -> v; v * {e38} }} -> x;
    (0.0, x) -> fold {{ acc, v -> acc + v }} -> s;
    s -> println;
    4 -> iota -> map {{
        e -> e -> widen<f32> -> v;
        (e == 2) -> {{ -true-> v * {e38} * 10.0; -false-> v; }}
    }} -> x2;
    (0.0, x2) -> fold {{ acc, v -> acc + v }} -> s2;
    s2 -> println;
}}",
        e38 = pow10(38)
    );
    let (v, b) = bounded(&formatted(&src));
    assert_eq!(v[0], 0.0);
    let p = b[0].past.expect("past");
    assert!(b[0].total.is_finite() && b[0].order > 0.0, "{:?}", b[0]);
    // Either sign may overflow, both `NaN`; a finite total near 0 within
    // the bound, never far off.
    assert!(p.pinf && p.ninf && p.nan && !p.finite(), "{p:?}");
    let admits = |g: f64| mapal_ir::face_admits(g, v[0], b[0].total, Some(&p));
    assert!(
        admits(0.0) && admits(b[0].total) && !admits(1e37),
        "{:?}",
        b[0]
    );
    assert_eq!(v[1], f64::INFINITY);
    assert!(b[1].past.is_none() && b[1].total == 0.0, "{:?}", b[1]);
}

/// A narrow rounding whose deviating operand lies within its deviation of
/// `f16`'s overflow threshold (65520) rounds to the infinity in one
/// realization and to 65504 in another: `past`. Four times that value is the
/// same infinity on every face: not `past`, bound 0.
#[test]
fn a_narrow_rounding_either_side_of_its_infinity_is_past() {
    let (v, _) = bounded(DOT);
    let (y, c) = if v[0] < 0.0 {
        ("(0.0 - y)", -65520.0 / v[0])
    } else {
        ("y", 65520.0 / v[0])
    };
    let tail = format!(
        "    {y} * {c:.6} -> q;
    q -> to<f16> -> h;
    h -> widen<f32> -> println;
    q * 4.0 -> to<f16> -> g;
    g -> widen<f32> -> println;"
    );
    let (w, b) = bounded(&formatted(&DOT.replace("    y -> println;", &tail)));
    let p = b[0].past.expect("past");
    assert!(
        p.pinf != p.ninf && p.has(w[0]) && p.has(65504f64.copysign(w[0])),
        "{w:?} {p:?}"
    );
    assert_eq!(w[1], f64::INFINITY);
    assert!(b[1].past.is_none() && b[1].total == 0.0, "{:?}", b[1]);
}

/// `Σ a·b` whose one product past the range is kept by its fused step:
/// `−2·10³⁸ + 1.25·3·10³⁸` is `1.75·10³⁸` fused, `+inf` on the exact face
/// (the product rounded alone). Both are the realizations' values; the
/// other infinity and `NaN` are not (one product past the range, positive).
#[test]
fn a_fused_step_that_avoids_the_overflow() {
    let src = formatted(&format!(
        "fn main() {{
    64 -> iota -> kk;
    64 -> iota -> map {{ e -> e / 32 -> widen<f32> -> v; v * 0.25 + 1.0 }} -> a;
    64 -> iota -> map {{
        e -> 1 - (e % 32 + 31) / 32 -> z;
        (e / 32 * 5 - 2) * z -> widen<f32> -> s;
        s * {e38}
    }} -> b;
    (0.0, kk) -> fold {{ acc, q -> acc + a[q] * b[q] }} -> y;
    y -> println;
}}",
        e38 = pow10(38)
    ));
    let (v, b) = bounded(&src);
    assert_eq!(v[0], f64::INFINITY);
    let p = b[0].past.expect("past");
    let fused = 1.25f32.mul_add(3e38, -2e38);
    assert!(p.has(f64::from(fused)) && p.pinf, "{fused} {p:?}");
    assert!(!p.ninf && !p.nan && !p.has(0.0), "{p:?}");
    assert!(mapal_ir::face_admits(
        f64::from(fused),
        v[0],
        b[0].total,
        b[0].past.as_ref()
    ));
}

/// An fma pair outside a fold whose product rounds up to `f32::MAX` (the
/// review's `round_up`: `a·b = MAX − 3·2⁸¹`, `c = 2¹⁰³`): rounded alone the
/// sum ties to `+inf` (the exact face), fused it stays short of the
/// threshold and rounds to `MAX` (arm64's `fmadd`, the device's `fma.rn`,
/// ADR-0040 D1). Both are the line's values; the other infinity, `NaN` and a
/// far-off finite value are not. Plain operands: the product is no node of
/// its own, so the add carries its rounding (`2u·|fl(a·b)|`).
#[test]
fn a_fused_step_that_rounds_below_the_overflow() {
    let (a, b, c) = (
        1.000_000_1f32,
        f32::MAX - 2.0 * 2f32.powi(104),
        2f32.powi(103),
    );
    assert_eq!(a, 1.0 + f32::EPSILON);
    assert_eq!(a * b, f32::MAX);
    let (exact, fused) = (a * b + c, a.mul_add(b, c));
    assert_eq!((exact, fused), (f32::INFINITY, f32::MAX));
    let lit = |x: f32| format!("{}.0", f64::from(x));
    let src = formatted(&format!(
        "fn main() {{
    1024 -> iota -> t;
    t -> map {{ e -> e % 2 -> widen<f32> -> v; v + 1.00000012 }} -> a;
    t -> map {{ e -> e % 3 -> widen<f32> -> v; v + {b} }} -> b;
    t -> map {{ e -> e % 5 -> widen<f32> -> v; v + {c} }} -> c;
    t -> map {{ e -> a[e] * b[e] + c[e] }} -> y;
    y[0] -> println;
    y[30] -> println;
}}",
        b = lit(b),
        c = lit(c)
    ));
    let (v, bs) = bounded(&src);
    for (x, bd) in v.iter().zip(&bs) {
        assert_eq!(*x, f64::INFINITY);
        let p = bd.past.expect("past");
        assert!(p.has(f64::from(f32::MAX)) && p.pinf, "{p:?}");
        assert!(!p.ninf && !p.nan && !p.has(0.0), "{p:?}");
        for g in [f64::from(exact), f64::from(fused)] {
            assert!(
                mapal_ir::face_admits(g, *x, bd.total, bd.past.as_ref()),
                "{g}"
            );
        }
        for g in [f64::NEG_INFINITY, f64::NAN, 1e30, -f64::from(f32::MAX)] {
            assert!(
                !mapal_ir::face_admits(g, *x, bd.total, bd.past.as_ref()),
                "{g}"
            );
        }
    }
}

/// Every term non-negative, some past the range, some `+inf` read as is:
/// every order and every fused step gives `+inf` — the only value (`−inf`
/// or `NaN` there is a defect a gate catches). A finite weight read as is:
/// not past.
#[test]
fn a_positive_overflow_has_one_sign() {
    let src = formatted(&format!(
        "fn main() {{
    8 -> iota -> kk;
    8 -> iota -> map {{ e -> e -> widen<f32> -> v; v * 0.25 + 1.0 }} -> a;
    8 -> iota -> map {{ e -> e -> widen<f32> -> v; v + 2.0 -> s; s * {e38} }} -> b;
    (0.0, kk) -> fold {{ acc, q -> acc + a[q] * b[q] }} -> y;
    y -> println;
    b[1] -> println;
}}",
        e38 = pow10(38)
    ));
    let (v, b) = bounded(&src);
    assert_eq!(v[0], f64::INFINITY);
    if let Some(p) = b[0].past {
        assert!(p.pinf && !p.ninf && !p.nan && !p.finite(), "{p:?}");
    }
    for g in [f64::NEG_INFINITY, f64::NAN, 3e38] {
        assert!(
            !mapal_ir::face_admits(g, v[0], b[0].total, b[0].past.as_ref()),
            "{g}"
        );
    }
    assert!(b[1].past.is_none(), "{:?}", b[1]);
}

/// A guard whose condition reads a value past the range picks either arm
/// on the default face (the fused `1.75·10³⁸` is not `> 2·10³⁸`, the exact
/// face's `+inf` is): the value it selects may be either arm's — scalar
/// arms both run (an ungated guard), so their values' join, and every value
/// computed from it its transfer (`c·3 + 0.5`: `[3.5, 6.5]`, the review's
/// `guard_any`) — never `NaN`, an infinity or a far-off value. A gated arm
/// (a fold: heavy) runs the other arm aside: the join too (`72` or `2`).
/// A comparison every value of `y` decides one way (`y > 10³⁸`: the fused
/// `1.75·10³⁸` and `+inf` alike, the review's `gated_heavy`) is no flip:
/// the value it selects is the exact face's, within its bound, not past.
#[test]
fn a_guard_over_a_past_value_selects_either_arm() {
    let two38 = format!("2{}.0", "0".repeat(38));
    let src = formatted(&format!(
        "fn main() {{
    64 -> iota -> kk;
    64 -> iota -> map {{ e -> e / 32 -> widen<f32> -> v; v * 0.25 + 1.0 }} -> a;
    64 -> iota -> map {{
        e -> 1 - (e % 32 + 31) / 32 -> z;
        (e / 32 * 5 - 2) * z -> widen<f32> -> s;
        s * {e38}
    }} -> b;
    (0.0, kk) -> fold {{ acc, q -> acc + a[q] * b[q] }} -> y;
    (y > {two38}) -> {{ -true-> 1.0; -false-> 2.0; }} -> c;
    c -> println;
    c * 3.0 + 0.5 -> d;
    d -> println;
    (0.5 > 0.25) -> {{ -true-> 1.0; -false-> 2.0; }} -> f;
    f -> println;
    (y > {two38}) -> {{
        -true-> (0.0, a) -> fold {{ acc, v -> acc + v }};
        -false-> 2.0;
    }} -> g;
    g -> println;
    (y > {e38}) -> {{
        -true-> (0.0, a) -> fold {{ acc, v -> acc + v }};
        -false-> 2.0;
    }} -> h;
    h -> println;
    h * 0.5 + 3.0 -> k;
    k -> println;
}}",
        e38 = pow10(38),
        two38 = two38,
    ));
    let (v, b) = bounded(&src);
    assert_eq!(v, [1.0, 3.5, 1.0, 72.0, 72.0, 39.0]);
    let admits = |i: usize, g: f64| mapal_ir::face_admits(g, v[i], b[i].total, b[i].past.as_ref());
    for (i, other) in [(0, 2.0), (1, 6.5), (3, 2.0)] {
        let p = b[i].past.expect("past");
        assert!(!p.pinf && !p.ninf && !p.nan, "{p:?}");
        assert!(admits(i, v[i]) && admits(i, other), "{p:?}");
        for g in [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            1e30,
            -7.0,
            100.0,
        ] {
            assert!(!admits(i, g), "line {i}: {g} {p:?}");
        }
    }
    assert!(b[2].past.is_none() && b[2].total == 0.0, "{:?}", b[2]);
    // No flip: the exact face's arm within its bound (the fold's order).
    for i in [4, 5] {
        assert!(b[i].past.is_none() && b[i].total < 1e-2, "{:?}", b[i]);
        assert!(admits(i, v[i]), "{:?}", b[i]);
        for g in [f64::NAN, f64::INFINITY, 2.0, 4.0, 1e30] {
            assert!(!admits(i, g), "line {i}: {g} {:?}", b[i]);
        }
    }
}

/// A residual's norm (the review's `resid_norm`): `r = a·b − p + 10⁻⁸`
/// (an fma pair: fused, `a·b`'s rounding error, `p` the rounded product),
/// `Σ r²`, `sqrt`. The sum's margin reaches zero — a singular step (first
/// order says nothing there: past, no value within a bound) — but every
/// realization of a sum of squares is at least zero: `sqrt` is never `NaN`
/// nor below zero, and neither is anything computed from it.
#[test]
fn a_square_root_of_a_sum_of_squares_is_never_nan() {
    let src = formatted(
        "fn main() {
    64 -> iota -> t;
    t -> map { e -> e % 7 -> widen<f32> -> v; v * 0.1 + 1.0 } -> a;
    t -> map { e -> e % 5 -> widen<f32> -> v; v * 0.3 + 3.0 } -> b;
    t -> map { e -> a[e] * b[e] } -> p;
    t -> map { e -> a[e] * b[e] - p[e] + 0.00000001 } -> r;
    t -> map { e -> r[e] * r[e] } -> r2;
    (0.0, t) -> fold { acc, q -> acc + r2[q] } -> ss;
    ss -> println;
    ss -> sqrt -> nrm;
    nrm -> println;
    nrm * 1000.0 + 1.0 -> z;
    z -> println;
}",
    );
    let (v, b) = bounded(&src);
    let admits = |i: usize, g: f64| mapal_ir::face_admits(g, v[i], b[i].total, b[i].past.as_ref());
    for (i, low) in [(1, -1e-7), (2, 0.9999)] {
        let p = b[i].past.expect("past");
        assert!(!p.nan && !p.ninf && !p.pinf && b[i].total == 0.0, "{p:?}");
        assert!(admits(i, v[i]), "{:?}", b[i]);
        for g in [f64::NAN, f64::NEG_INFINITY, low] {
            assert!(!admits(i, g), "line {i}: {g} {p:?}");
        }
    }
    // Every square at least zero: `sqrt` of any of their sums.
    assert!(admits(1, 0.0) && p_lo(&b[1]) >= -1e-40, "{:?}", b[1]);
}

/// The least value a print past the range may take.
fn p_lo(b: &Bound) -> f64 {
    b.past.map_or(f64::NAN, |p| p.lo)
}

/// Two reads of one value past the range stay one value (the review's
/// `decor`): `q = a·b − c` may overflow to `+inf` (an fma pair at `f32`'s
/// end), `d = q − 0.75·q` and `z = 0.25·q − d` read it twice — `NaN` where
/// it overflows (`inf − inf`), never `−inf`; a finite `q` keeps them within
/// their composed bound (its derivatives: `0.25·δq`, `0`), never several
/// bounds off.
#[test]
fn two_reads_of_a_past_value_stay_one_value() {
    let src = formatted(&format!(
        "fn main() {{
    8 -> iota -> t;
    t -> map {{ e -> e % 2 -> widen<f32> -> v; v + 1.00000012 }} -> a;
    t -> map {{ e -> e % 3 -> widen<f32> -> v; v + {b} }} -> b;
    t -> map {{ e -> e % 5 -> widen<f32> -> v; v + {c} }} -> c;
    t -> map {{ e -> a[e] * b[e] - c[e] }} -> q;
    q[0] -> println;
    q[0] - q[0] * 0.75 -> d;
    d -> println;
    q[0] * 0.25 - d -> z;
    z -> println;
}}",
        b = "340282306073709652508363335590014353408.0",
        c = "10141204801825835211973625643008.0",
    ));
    let (v, b) = bounded(&src);
    let admits = |i: usize, g: f64| mapal_ir::face_admits(g, v[i], b[i].total, b[i].past.as_ref());
    let p = b[0].past.expect("past");
    assert!(p.pinf && !p.ninf && !p.nan && !p.finite(), "{p:?}");
    for i in [1, 2] {
        let p = b[i].past.expect("past");
        assert!(
            p.nan && !p.pinf && !p.ninf && !p.finite(),
            "line {i}: {p:?}"
        );
        assert!(admits(i, v[i]) && admits(i, f64::NAN), "{:?}", b[i]);
        let far = v[i] + 3.0 * b[i].total.max(1e31);
        for g in [f64::NEG_INFINITY, f64::INFINITY, far] {
            assert!(!admits(i, g), "line {i}: {g} {:?}", b[i]);
        }
    }
}

/// A regrouped product fold past the range (the review's `prod_fold`):
/// sixteen factors `10⁴ … 10⁴ + 15`, every one past 1 — every order
/// overflows to `+inf`, its only value (`NaN`, `−inf`, `0` or a finite
/// value is a defect). Factors `10³⁰, 10³⁰, 10⁻³⁰, 10⁻³⁰` (in that order:
/// the exact face's `+inf`): an order pairing them prints `1`, another's
/// partials overflow and vanish apart (`NaN`); all positive, so never
/// `−inf`.
#[test]
fn a_product_fold_past_the_range() {
    let src = formatted(&format!(
        "fn main() {{
    16 -> iota -> kk;
    16 -> iota -> map {{ e -> e -> widen<f32> -> v; v + 10000.0 }} -> b;
    (1.0, kk) -> fold {{ acc, q -> acc * b[q] }} -> y;
    y -> println;
    4 -> iota -> map {{
        e -> e / 2 -> widen<f32> -> v;
        (1.0 - v) * {e30} + v * 0.{tiny}1
    }} -> h;
    (1.0, h) -> fold {{ acc, x -> acc * x }} -> z;
    z -> println;
}}",
        e30 = pow10(30),
        tiny = "0".repeat(29)
    ));
    let (v, b) = bounded(&src);
    assert_eq!(v, [f64::INFINITY, f64::INFINITY]);
    let admits = |i: usize, g: f64| mapal_ir::face_admits(g, v[i], b[i].total, b[i].past.as_ref());
    let p = b[0].past.expect("past");
    assert!(p.pinf && !p.ninf && !p.nan && !p.finite(), "{p:?}");
    assert!(admits(0, f64::INFINITY));
    for g in [f64::NAN, f64::NEG_INFINITY, 0.0, 42.0] {
        assert!(!admits(0, g), "{g} {p:?}");
    }
    let p = b[1].past.expect("past");
    assert!(
        p.pinf && p.nan && !p.ninf && p.has(1.0) && p.has(0.0),
        "{p:?}"
    );
    for g in [f64::INFINITY, f64::NAN, 1.0] {
        assert!(admits(1, g), "{g} {p:?}");
    }
    for g in [f64::NEG_INFINITY, -1.0] {
        assert!(!admits(1, g), "{g} {p:?}");
    }
}
