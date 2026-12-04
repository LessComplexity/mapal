//! One-operand operations of the composed bound (`bound.rs`): a negation,
//! an exact widening, a narrow rounding, a math builtin, and a print.

use mapal_ir::math::MathFn;
use mapal_ir::{NarrowFloat, Value};

use super::grid::tie;
use super::range::{may_zero, narrow_top, scale, straddles, top_of};
use super::values::{self, Fmt};
use super::{EXACT, Own, Read, Src, TAPE, UNIT, leaf, num, push};
use crate::value::RValue;

/// `-x`.
pub(crate) fn neg(x: &RValue, y: Value) -> RValue {
    TAPE.with(|t| {
        let mut t = t.borrow_mut();
        let tape = t.as_mut().expect("recording");
        let m = num(&y).map_or(0.0, f64::abs);
        push(tape, y, [(x, -1.0), (&UNIT, 0.0)], EXACT, m, |va, _| {
            Some(values::neg(va))
        })
    })
}

/// An exact widening: the operand's node, the wider value.
pub(crate) fn widen(x: &RValue, y: Value) -> RValue {
    match x {
        RValue::Tracked(_, i) if num(&y).is_some() => RValue::Tracked(y, *i),
        _ => RValue::Scalar(y),
    }
}

/// `x -> to_<n>` (ADR-0043 D3): exact where `x` is; else the operand's
/// deviation passes, and a tie may flip — `2·(u·|x| + abs)`.
pub(crate) fn narrow(x: &RValue, n: NarrowFloat, y: Value) -> RValue {
    TAPE.with(|t| {
        let mut t = t.borrow_mut();
        let tape = t.as_mut().expect("recording");
        let lx = leaf(tape, x);
        let xs = num(crate::eval::scalar(x)).unwrap_or(0.0);
        let f = mapal_ir::narrow::NarrowForm::of(n);
        // A deviating operand's grid step (`resolve` decides it).
        let grid = num(&y)
            .filter(|yv| lx.noisy && xs.is_finite() && yv.is_finite())
            .map(|yv| tie(xs, f.precision as i32, f.emin, yv));
        // Past the range: the operand may round to the format's infinity in
        // one realization and to a finite value in another (a value far past
        // the threshold is the same infinity on every face). A rounding keeps
        // the sign: no value below zero where the operand has none.
        let own = Own {
            past: lx.noisy
                && xs.is_finite()
                && narrow_top(&f).is_some_and(|top| straddles(xs.abs(), lx.e, top)),
            extra: grid.map_or(0.0, |t| t.ulp),
            nonneg: lx.nonneg,
            ..EXACT
        };
        let m = if xs.is_finite() { xs.abs() } else { 0.0 };
        let nf = Fmt::narrow(&f);
        let r = push(
            tape,
            y.clone(),
            [(x, 1.0), (&UNIT, 0.0)],
            own,
            m,
            |va, _| Some(values::narrow(va, nf)),
        );
        if let (RValue::Tracked(_, at), Some(tie)) = (&r, grid) {
            tape.reads.push(Read {
                x: lx.i,
                at: *at,
                tie,
                other: None,
            });
        }
        r
    })
}

/// A math builtin `y = f(x)` at width `bits`: its contract on each face.
pub(crate) fn math(fun: MathFn, bits: u32, x: &RValue, y: Value) -> RValue {
    let (Some(xv), Some(yv)) = (num(crate::eval::scalar(x)), num(&y)) else {
        return RValue::Scalar(y);
    };
    let Some(c) = mapal_ir::math::contract(fun, bits) else {
        return RValue::Scalar(y);
    };
    let d = match fun {
        MathFn::Exp => yv,
        MathFn::Sqrt => 0.5 / yv,
        MathFn::Sin => xv.cos(),
        MathFn::Cos => -xv.sin(),
    };
    TAPE.with(|t| {
        let mut t = t.borrow_mut();
        let tape = t.as_mut().expect("recording");
        let lx = leaf(tape, x);
        // Past the range: `exp` within its contract and the operand's
        // deviation on both sides of the threshold; `sqrt` of an operand a
        // deviation may take to zero — a singular step (first order says
        // nothing there), and `NaN` in a realization only where the operand
        // may go below zero (not a square or a sum of squares: its values).
        let past = match fun {
            MathFn::Exp => {
                let v = xv.exp();
                xv.is_finite()
                    && straddles(v, scale(v, lx.e) + 2.0 * (c.rel * v + c.abs), top_of(&y))
            }
            MathFn::Sqrt => may_zero(xv, &lx, 0.0),
            MathFn::Sin | MathFn::Cos => false,
        };
        let own = Own {
            nu: 2.0 * (c.rel * yv.abs() + c.abs),
            src: Src::Math,
            past,
            singular: past && matches!(fun, MathFn::Sqrt),
            nonneg: matches!(fun, MathFn::Exp | MathFn::Sqrt),
            ..EXACT
        };
        let m = if yv.is_finite() { yv.abs() } else { 0.0 };
        let fmt = Fmt::of(&y);
        push(tape, y, [(x, d), (&UNIT, 0.0)], own, m, |va, _| {
            Some(values::math(fun, va, &c, fmt))
        })
    })
}

/// A print's own rounding read back, `(u, abs)` (a value within `u·|x| +
/// abs` of the digits): `f32`'s shortest round-trip digits within half its
/// unit (`f32::MAX` prints `3.4028235e38`, past it read as `f64`); `f64`'s
/// read back exactly.
fn print_unit(v: &Value) -> (f64, f64) {
    match v {
        Value::F64(_) => (0.0, 0.0),
        _ => (2f64.powi(-24), 2f64.powi(-150)),
    }
}

/// A printed scalar (`newline`: the print ends its line).
pub(crate) fn printed(x: &RValue, newline: bool) {
    TAPE.with(|t| {
        if let Some(tape) = t.borrow_mut().as_mut() {
            let v = crate::eval::scalar(x);
            let text = match v {
                Value::F32(_) | Value::F64(_) | Value::Narrow(..) => None,
                Value::Str(s) => Some(s.clone()),
                _ => Some("0e0".to_string()),
            };
            let node = match x {
                RValue::Tracked(_, i) if text.is_none() => Some(*i),
                _ => None,
            };
            tape.printed.push((node, text, newline, print_unit(v)));
        }
    });
}
