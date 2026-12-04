//! The range tests of the composed bound (`bound.rs`, "past the range"):
//! each format's overflow threshold and whether a value's realizations lie on
//! both sides of it, or of zero.

use mapal_ir::Value;

use super::Leaf;

/// `|∂|·e`, zero where no deviation is (an infinite `∂` too).
pub(super) fn scale(d: f64, e: f64) -> f64 {
    if e == 0.0 { 0.0 } else { d.abs() * e }
}

/// The least magnitude a float rounds to an infinity: `f32`'s largest
/// finite value plus half its ulp, `(2 − 2⁻²⁴)·2¹²⁷`; `f64`'s largest.
pub(super) fn top_of(v: &Value) -> f64 {
    match v {
        Value::F64(_) => f64::MAX,
        _ => (2.0 - 2f64.powi(-24)) * 2f64.powi(127),
    }
}

/// [`top_of`] a narrow format: its largest finite value plus half its ulp
/// there (`bf16` `(2 − 2⁻⁸)·2¹²⁷`, `f16` 65520); `None` where the rounding
/// saturates (fp8).
pub(super) fn narrow_top(f: &mapal_ir::narrow::NarrowForm) -> Option<f64> {
    (!f.saturates).then(|| f.max + 2f64.powi(f.emax - f.precision as i32))
}

/// A value of magnitude `v` whose realizations lie within `e` of it rounds
/// past `top` in one and inside it in another.
pub(super) fn straddles(v: f64, e: f64, top: f64) -> bool {
    e > 0.0 && v + e >= top && v - e < top
}

/// A deviation (`l`'s, and a member rounding `d`) may take operand `x` to
/// zero or across it: an infinity it meets changes sign or turns `NaN`.
pub(super) fn may_zero(x: f64, l: &Leaf, d: f64) -> bool {
    let e = l.e + d.abs();
    x.is_finite() && e > 0.0 && x.abs() <= e
}
