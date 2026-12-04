// --- the end of f32's range (ADR-0040 D1 / D2, `mapal_interp::Bound::past`) -

use proptest::prelude::*;

/// Realizations a deviation decides the overflow of, every operand an exact
/// function of the index (run time: no literal tables): an fma pair outside
/// a fold whose product's rounding decides the side of `f32`'s overflow
/// threshold its sum lands on (`a·b` within an ulp of `f32::MAX`, `c` an odd
/// multiple of `2¹⁰³` and a few `2⁸¹` — rounded alone the sum may tie to
/// `±inf` where fused it rounds to `±f32::MAX`, or the other way); a guard
/// on that sum (either arm), the same guard with a gated arm (a fold: its
/// other arm runs aside), a gated guard whose comparison every value of the
/// sum decides one way (`y > 1`: no flip); a product fold over factors
/// `10³⁰` / `10⁻³⁰` whose order decides which partial overflows or
/// vanishes.
#[derive(Clone, Debug)]
pub struct NearEndProg {
    /// `a = 1 + ((e·mul + add) mod 2²³)·2⁻²³`.
    pub mul: u64,
    pub add: u64,
    /// `c − a·b` (the pair's sub, the product its second operand) rather
    /// than `a·b + c`; `c` negative then.
    pub sub: bool,
    /// `a` and `c` plain values (integers converted, a quotient by a power of
    /// two: no deviation reaches them, the product no node of its own)
    /// rather than fma pairs' (`m·2⁻²³ + 1`, `j·2¹⁰³ + k·2⁸¹`: exact, but an
    /// fma pair's add carries a deviation) — the same values.
    pub plain: bool,
    /// Product folds: `k` factors a row, a factor big where
    /// `(i·fmul + fadd) mod 2` is 1.
    pub k: u64,
    pub fmul: u64,
    pub fadd: u64,
}

/// Cells of the fma pair (and its guards) printed; product rows; the gated
/// arms' fold terms `0, 1, …` (exact sums in any order).
pub const NEAR_END_PRINTS: usize = 32;
pub const NEAR_END_ROWS: u64 = 8;
pub const NEAR_END_W: u64 = 16;

/// `2⁻²³`, `2⁸¹`, `2¹⁰³` and `f32::MAX` as Mapal literals (exact).
const EPS: &str = "0.00000011920928955078125";
const P81: &str = "2417851639229258349412352.0";
const P103: &str = "10141204801825835211973625643008.0";
const MAX: &str = "340282346638528859811704183484516925440.0";
const BIG: &str = "1000000000000000000000000000000.0";
const SMALL: &str = "0.000000000000000000000000000001";

pub fn near_end_strategy() -> impl Strategy<Value = NearEndProg> {
    (
        prop::sample::select(vec![3u64, 7, 11, 13, 7919, 104_729]),
        0u64..(1 << 23),
        any::<bool>(),
        any::<bool>(),
        prop::sample::select(vec![4u64, 8, 16]),
        prop::sample::select(vec![1u64, 3, 5]),
        0u64..4,
    )
        .prop_map(|(mul, add, sub, plain, k, fmul, fadd)| NearEndProg {
            mul,
            add,
            sub,
            plain,
            k,
            fmul,
            fadd,
        })
}

/// The program, in the formatter's layout. Prints, in order: `y[e]`, its
/// guard's `s[e]`, the gated guard's `g[e]` and the unflipped gated guard's
/// `h[e]` for each of the first [`NEAR_END_PRINTS`] cells, then each product
/// row's total.
pub fn near_end_src(p: &NearEndProg) -> String {
    let (pair, cond, neg, never) = if p.sub {
        (
            "c[e] - a[e] * b[e]",
            format!("(y[e] < 0.0 - {MAX})"),
            "0",
            "(y[e] < 0.0 - 1.0)",
        )
    } else {
        (
            "a[e] * b[e] + c[e]",
            format!("(y[e] > {MAX})"),
            "",
            "(y[e] > 1.0)",
        )
    };
    let (a, c) = if p.plain {
        (
            "(e * MUL + ADD) % 8388608 + 8388608 -> widen<f32> -> m; m / 8388608.0".to_string(),
            format!(
                "{neg}{op}((e % 3 * 2 + 1) * 4194304 + e % 9 - 4) -> to<f32> -> n; n * {P81}",
                op = if p.sub { " - " } else { "" }
            ),
        )
    } else {
        (
            format!("(e * MUL + ADD) % 8388608 -> widen<f32> -> m; m * {EPS} + 1.0"),
            format!(
                "e % 3 * 2 + 1 -> widen<f32> -> j; e % 9 - 4 -> widen<f32> -> k; \
                 {}(j * {P103} + k * {P81})",
                if p.sub { "0.0 - " } else { "" },
            ),
        )
    };
    let a = a
        .replace("MUL", &p.mul.to_string())
        .replace("ADD", &p.add.to_string());
    let n = NEAR_END_ROWS * p.k;
    let mut s = format!(
        "fn main() {{
    1024 -> iota -> t;
    t -> map {{ e -> {a} }} -> a;
    t -> map {{ e -> {MAX} / a[e] }} -> b;
    t -> map {{ e -> {c} }} -> c;
    t -> map {{ e -> {pair} }} -> y;
    t -> map {{ e -> {cond} -> {{ -true-> c[e] * 0.5; -false-> a[e] * 2.0; }} }} -> s;
    {NEAR_END_W} -> iota -> map {{ e -> e -> widen<f32> }} -> w;
    t -> map {{ e -> {cond} -> {{ -true-> (c[e] * 0.5, w) -> fold {{ acc, x -> acc + x }}; -false-> a[e] * 2.0; }} }} -> g;
    t -> map {{ e -> {never} -> {{ -true-> (a[e], w) -> fold {{ acc, x -> acc + x }}; -false-> 2.0; }} }} -> h;
"
    );
    for e in 0..NEAR_END_PRINTS {
        s += &format!(
            "    y[{e}] -> println;\n    s[{e}] -> println;\n    g[{e}] -> println;\n    h[{e}] -> println;\n"
        );
    }
    s += &format!(
        "    {n} -> iota -> map {{
        i -> (i * {fmul} + {fadd}) % 2 -> widen<f32> -> h;
        i % 5 -> widen<f32> -> v;
        (h * {BIG} + (1.0 - h) * {SMALL}) * (1.0 + v * 0.0625)
    }} -> f;
    {k} -> iota -> kk;
    {rows} -> iota -> map {{ r -> (1.0, kk) -> fold {{ acc, q -> acc * f[r * {k} + q] }} }} -> p;
",
        fmul = p.fmul,
        fadd = p.fadd,
        k = p.k,
        rows = NEAR_END_ROWS,
    );
    for r in 0..NEAR_END_ROWS {
        s += &format!("    p[{r}] -> println;\n");
    }
    s += "}\n";
    mapal_syntax::format_source(&s).unwrap_or_else(|d| panic!("formats: {d:?}\n{s}"))
}

/// The fma pair's operands `(a, b, c)` of each printed cell, as the program
/// computes them (each step one `f32` rounding, every one exact but `b`'s).
pub fn near_end_cells(p: &NearEndProg) -> Vec<(f32, f32, f32)> {
    (0..NEAR_END_PRINTS as u64)
        .map(|e| {
            let m = ((e * p.mul + p.add) % (1 << 23)) as f32;
            let a = m * f32::EPSILON + 1.0;
            let b = f32::MAX / a;
            let j = ((e % 3) * 2 + 1) as f32;
            let k = (e % 9) as f32 - 4.0;
            let c = j * 2f32.powi(103) + k * 2f32.powi(81);
            (a, b, if p.sub { -c } else { c })
        })
        .collect()
}

/// Each product row's factors, as the program computes them.
pub fn near_end_rows(p: &NearEndProg) -> Vec<Vec<f32>> {
    let (big, small) = (1e30f32, 1e-30f32);
    (0..NEAR_END_ROWS)
        .map(|r| {
            (0..p.k)
                .map(|q| {
                    let i = r * p.k + q;
                    let h = ((i * p.fmul + p.fadd) % 2) as f32;
                    let v = (i % 5) as f32;
                    (h * big + (1.0 - h) * small) * (1.0 + v * 0.0625)
                })
                .collect()
        })
        .collect()
}
