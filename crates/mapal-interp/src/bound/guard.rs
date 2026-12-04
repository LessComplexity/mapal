//! Guards over values past the range (`bound.rs`): a comparison reading a
//! value past the range whose operands' values compare either way decides
//! its bool on the exact face only ([`DECIDED`]); the value a guard on it
//! selects may be either arm's ([`selected`]).

use mapal_ir::{FaceValues, Operation, Value};

use super::past::Vals;
use super::{BLANK, Ext, NOISY, Node, PAST, TAPE, leaf, num, values_of};
use crate::value::RValue;

/// The node of a bool a comparison over a value past the range decided
/// (`RValue::Tracked`): the default face may decide it the other way.
pub(crate) const DECIDED: u32 = u32::MAX - 1;

/// `r`, the comparison `op` of `a` and `b`: [`DECIDED`] where either is
/// such a bool, or reads a value past the range and the operands' values
/// (every realization's) compare either way; else the bool itself.
pub(crate) fn compared(op: Operation, a: &RValue, b: &RValue, r: bool) -> RValue {
    let decided = |x: &RValue| matches!(x, RValue::Tracked(_, DECIDED));
    let flips = TAPE.with(|t| {
        let t = t.borrow();
        let Some(tape) = t.as_ref() else {
            return false;
        };
        let past = |x: &RValue| match x {
            RValue::Tracked(_, i) => tape.nodes.get(*i as usize).is_some_and(|n| n.is(PAST)),
            _ => false,
        };
        if !(past(a) || past(b)) {
            return false;
        }
        let (t, f) = outcomes(op, &values_of(tape, a), &values_of(tape, b));
        debug_assert!(if r { t } else { f }, "the exact face's {r} not an outcome");
        t && f
    });
    if decided(a) || decided(b) || flips {
        RValue::Tracked(Value::Bool(r), DECIDED)
    } else {
        RValue::Scalar(Value::Bool(r))
    }
}

/// Whether `x op y` may be true, and may be false, over `x` in `a` and `y`
/// in `b` (`NaN`: every ordered comparison and `==` false, `!=` true).
fn outcomes(op: Operation, a: &FaceValues, b: &FaceValues) -> (bool, bool) {
    // The least and greatest value other than `NaN`.
    let ends = |v: &FaceValues| -> Option<(f64, f64)> {
        let lo = if v.ninf {
            f64::NEG_INFINITY
        } else if v.finite() {
            v.lo
        } else if v.pinf {
            f64::INFINITY
        } else {
            return None;
        };
        let hi = if v.pinf {
            f64::INFINITY
        } else if v.finite() {
            v.hi
        } else {
            f64::NEG_INFINITY
        };
        Some((lo, hi))
    };
    let nan = a.nan || b.nan;
    let (t, f) = match (ends(a), ends(b)) {
        (Some((al, ah)), Some((bl, bh))) => {
            // Some value of each in common; a single value each, the same.
            let meet = (a.finite() && b.finite() && a.lo.max(b.lo) <= a.hi.min(b.hi))
                || (a.pinf && b.pinf)
                || (a.ninf && b.ninf);
            let one = al == ah && bl == bh && al == bl;
            match op {
                Operation::Lt => (al < bh, ah >= bl),
                Operation::Gt => (ah > bl, al <= bh),
                Operation::Le => (al <= bh, ah > bl),
                Operation::Ge => (ah >= bl, al < bh),
                Operation::Eq => (meet, !one),
                _ => (!one, meet),
            }
        }
        _ => (false, false),
    };
    if op == Operation::Neq {
        (t || nan, f)
    } else {
        (t, f || nan)
    }
}

/// A value a guard [`DECIDED`] selected, `other` the unchosen arm's value
/// (both arms run: an ungated guard computes both, a gated one runs the
/// other aside, `eval.rs`): the default face may take either arm, so each
/// float in it may be either arm's — the join of their [`FaceValues`], none
/// of them within the bound (a selection); where the other arm did not
/// finish (it trapped or ran long) any value ([`FaceValues::ANY`]). Each
/// bool decided; an integer stays (the flip assumption).
pub(crate) fn selected(x: &RValue, other: Option<&RValue>) -> RValue {
    // The other arm's element `k` (`None` where it ran no such element).
    let at = |k: usize| -> Option<&RValue> {
        match other? {
            RValue::Array(os) => os.get(k),
            RValue::Tuple(os) => os.get(k),
            RValue::Struct { fields, .. } => fields.get(k).map(|(_, v)| v),
            _ => None,
        }
    };
    match x {
        RValue::Array(es) => RValue::Array(std::rc::Rc::new(
            es.iter()
                .enumerate()
                .map(|(k, e)| selected(e, at(k)))
                .collect(),
        )),
        RValue::Tuple(es) => RValue::Tuple(
            es.iter()
                .enumerate()
                .map(|(k, e)| selected(e, at(k)))
                .collect(),
        ),
        RValue::Struct { name, fields } => RValue::Struct {
            name: name.clone(),
            fields: fields
                .iter()
                .enumerate()
                .map(|(k, (n, v))| (n.clone(), selected(v, at(k))))
                .collect(),
        },
        RValue::Scalar(Value::Bool(b)) | RValue::Tracked(Value::Bool(b), _) => {
            RValue::Tracked(Value::Bool(*b), DECIDED)
        }
        RValue::Scalar(v) | RValue::Tracked(v, _) if num(v).is_some() => TAPE.with(|t| {
            let mut t = t.borrow_mut();
            let tape = t.as_mut().expect("recording");
            let y = num(v).unwrap_or(f64::NAN);
            // Either arm's values; its `M` the larger arm's (the range
            // tests downstream).
            let arm = |x: &RValue| (values_of(tape, x), leaf(tape, x).m);
            let (mine, m) = arm(x);
            let theirs = other.and_then(|o| match o {
                RValue::Scalar(w) | RValue::Tracked(w, _) if num(w).is_some() => Some(arm(o)),
                _ => None,
            });
            let (vals, m) = match theirs {
                Some((t, mo)) => (mine.join(t), m.max(mo)),
                None => (FaceValues::ANY, m),
            };
            let i = tape.nodes.len() as u32;
            let vals = vals.join(FaceValues::point(y));
            tape.exts
                .push(Ext::Values(Vals::fresh(i, vals, vals, true)));
            tape.nodes.push(Node {
                m,
                flags: NOISY | PAST,
                ext: tape.exts.len() as u32 - 1,
                ..BLANK
            });
            RValue::Tracked(v.clone(), i)
        }),
        other => other.clone(),
    }
}
