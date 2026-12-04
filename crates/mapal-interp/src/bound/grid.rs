//! The grids a rounding lands on (`bound.rs`): unit roundoffs, a member's
//! rounding of a multiplicand, and a value's distance to the ties of the grid
//! it rounds on.

use mapal_ir::Value;

/// The unit roundoff of a float width.
pub(super) fn unit_of(v: &Value) -> f64 {
    match v {
        Value::F64(_) => 2f64.powi(-53),
        _ => 2f64.powi(-24),
    }
}

/// `member(x) − x` for the member a product admits (0 on its grid: a
/// widened narrow value, an exact constant; or where it admits none).
pub(super) fn member_delta(p: mapal_ir::Precision, x: f64) -> f64 {
    if !x.is_finite() {
        return 0.0;
    }
    let r = match (p.half(), p.admits_tf32()) {
        (Some(n), _) => f64::from(mapal_ir::narrow::widen(n, mapal_ir::narrow::round(n, x))),
        (None, true) => f64::from(crate::eval::round_tf32(x as f32)),
        (None, false) => x,
    };
    r - x
}

/// `x`'s distance to the nearest tie of a grid of `p` significand bits
/// (least normal exponent `emin`) and the grid's step there.
/// `x` against the grid it rounds on (to `r`): the near tie's distance and
/// the rounded value's signed step across it, the far tie's distance, and
/// the larger step.
#[derive(Clone, Copy)]
pub(super) struct Tie {
    pub(super) near: f64,
    pub(super) step: f64,
    pub(super) far: f64,
    pub(super) ulp: f64,
}

/// [`Tie`] on a grid of `p` significand bits, least normal exponent `emin`.
pub(super) fn tie(x: f64, p: i32, emin: i32, r: f64) -> Tie {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let (x, r) = (x.abs(), r.abs());
    let e = if r > 0.0 {
        (r.log2().floor() as i32).max(emin)
    } else {
        emin
    };
    let up = 2f64.powi(e - p + 1);
    let down = if r == 2f64.powi(e) && e > emin {
        up / 2.0
    } else {
        up
    };
    let (hi, lo) = (
        ((r + up / 2.0) - x).max(0.0),
        (x - (r - down / 2.0)).max(0.0),
    );
    if hi <= lo {
        Tie {
            near: hi,
            step: sign * up,
            far: lo,
            ulp: up,
        }
    } else {
        Tie {
            near: lo,
            step: -sign * down,
            far: hi,
            ulp: up,
        }
    }
}

/// `x` on the member grid a product rounds to.
pub(super) fn member_tie(p: mapal_ir::Precision, x: f64) -> Option<Tie> {
    if !x.is_finite() {
        return None;
    }
    let r = x + member_delta(p, x);
    match (p.half(), p.admits_tf32()) {
        (Some(n), _) => {
            let f = mapal_ir::narrow::NarrowForm::of(n);
            Some(tie(x, f.precision as i32, f.emin, r))
        }
        (None, true) => Some(tie(x, 11, -126, r)),
        (None, false) => None,
    }
}
