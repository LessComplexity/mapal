//! A regrouped fold in the composed bound (`bound.rs`): its steps' chain
//! (D2's `M`; the terms' [`FoldSum`], a product's factors' [`FoldProd`])
//! and its end (any order: ADR-0040 D2's `γ_{K+1}(u_acc)·M`, its values
//! past the range).

use mapal_ir::{CategoryIr, FaceValues, FuncId, Operation, RowFoldOp, Value};

use super::past::{self, Vals};
use super::range::top_of;
use super::values::{self, Fmt, FoldProd, FoldSum};
use super::{
    BLANK, CHAIN, EXACT, Ext, Leaf, NONE, NONNEG, Node, Own, TAPE, Tape, UNIT, flag, info, leaf,
    num, push,
};
use crate::value::RValue;

/// A fold's term (or seed): its values, and whether some of them lie beyond
/// its bound (`past.rs`: the fold's finite totals then too).
fn term(tape: &Tape, x: &RValue) -> (FaceValues, bool) {
    let p = past::part(tape, x);
    (p.all, !past::empty(&p.out))
}

/// A regrouped fold's step `acc + e` (`op`: which operand is `acc`): its
/// roundings are the fold's (`fold_end`), its `M` the chain's — `|seed| +
/// Σ|e|` through every step —, its terms the fold's [`FoldSum`] (one per
/// fold, its steps sharing it). Over plain operands the accumulator is one
/// chain node per fold, grown in place (`fold_tree_step`: the step is the
/// accumulator's only reader), not a node per step.
pub(super) fn regroup_step(
    tape: &mut Tape,
    y: Value,
    ops: [(&RValue, Leaf); 2],
    s: f64,
    op: RowFoldOp,
) -> RValue {
    let acc_first = matches!(
        op,
        RowFoldOp::Arith {
            acc_first: true,
            ..
        }
    );
    let ((acc, accv), (term, termv)) = if acc_first {
        ((ops[0].1, ops[0].0), (ops[1].1, ops[1].0))
    } else {
        ((ops[1].1, ops[1].0), (ops[0].1, ops[0].0))
    };
    let m = acc.m + term.m;
    // The fold's terms: `acc − e` a negated term, `e − acc` the sum negated.
    let (tv, esc) = self::term(tape, termv);
    let tv = if s < 0.0 && acc_first {
        values::neg(tv)
    } else {
        tv
    };
    let flip = s < 0.0 && !acc_first;
    let shared = (acc.i != NONE)
        .then(|| tape.nodes[acc.i as usize].ext)
        .filter(|&x| matches!(tape.exts.get(x as usize), Some(Ext::Sum(_))));
    let ext = match shared {
        Some(x) => {
            if let Ext::Sum(sum) = &mut tape.exts[x as usize] {
                if flip {
                    sum.neg();
                }
                sum.push(tv);
                sum.esc |= esc;
            }
            x
        }
        None => {
            let (seed, out) = self::term(tape, accv);
            let mut sum = FoldSum::of(seed, Fmt::of(&y));
            if flip {
                sum.neg();
            }
            sum.push(tv);
            sum.esc = esc || out;
            tape.exts.push(Ext::Sum(sum));
            tape.exts.len() as u32 - 1
        }
    };
    // A sum of terms never below zero.
    let nonneg = s > 0.0 && acc.nonneg && term.nonneg;
    let ops = [(ops[0].0, 1.0), (ops[1].0, s)];
    chained(tape, y, ops, acc, term, m, ext, nonneg)
}

/// A regrouped step's node: over plain operands the accumulator's chain
/// node (one per fold, grown in place: `M` the step's `m`), else a node
/// with its operands' derivatives `ops`; its [`Ext`] the fold's `ext`;
/// `nonneg`: no partial below zero.
#[allow(clippy::too_many_arguments)]
fn chained(
    tape: &mut Tape,
    y: Value,
    ops: [(&RValue, f64); 2],
    acc: Leaf,
    term: Leaf,
    m: f64,
    ext: u32,
    nonneg: bool,
) -> RValue {
    if term.i == NONE {
        if acc.i == NONE {
            let i = tape.nodes.len() as u32;
            tape.nodes.push(Node {
                m,
                flags: CHAIN | flag(nonneg, NONNEG),
                ext,
                ..BLANK
            });
            return RValue::Tracked(y, i);
        }
        let n = &mut tape.nodes[acc.i as usize];
        if n.is(CHAIN) {
            n.m = m;
            n.flags = (n.flags & !NONNEG) | flag(nonneg, NONNEG);
            return RValue::Tracked(y, acc.i);
        }
    }
    let own = Own {
        keep: true,
        nonneg,
        ..EXACT
    };
    let r = push(tape, y, ops, own, m, |_, _| None);
    if let RValue::Tracked(_, i) = r {
        tape.nodes[i as usize].ext = ext;
    }
    r
}

/// A regrouped product fold's step `acc · e` (`op`: which operand is
/// `acc`; `ds`: each operand's derivative): its roundings are the fold's
/// (`fold_end`), its `M` the product's `m`, its factors the fold's
/// [`FoldProd`] (one per fold, its steps sharing it).
pub(super) fn regroup_prod(
    tape: &mut Tape,
    y: Value,
    ops: [(&RValue, Leaf); 2],
    ds: [f64; 2],
    m: f64,
    op: RowFoldOp,
) -> RValue {
    let acc_first = matches!(
        op,
        RowFoldOp::Arith {
            acc_first: true,
            ..
        }
    );
    let ((acc, accv), (term, termv)) = if acc_first {
        ((ops[0].1, ops[0].0), (ops[1].1, ops[1].0))
    } else {
        ((ops[1].1, ops[1].0), (ops[0].1, ops[0].0))
    };
    let (tv, esc) = self::term(tape, termv);
    let shared = (acc.i != NONE)
        .then(|| tape.nodes[acc.i as usize].ext)
        .filter(|&x| matches!(tape.exts.get(x as usize), Some(Ext::Prod(_))));
    let ext = match shared {
        Some(x) => {
            if let Ext::Prod(p) = &mut tape.exts[x as usize] {
                p.push(tv);
                p.esc |= esc;
            }
            x
        }
        None => {
            let (seed, out) = self::term(tape, accv);
            let mut p = FoldProd::of(seed, Fmt::of(&y));
            p.push(tv);
            p.esc = esc || out;
            tape.exts.push(Ext::Prod(p));
            tape.exts.len() as u32 - 1
        }
    };
    // A product of factors never below zero.
    let nonneg = acc.nonneg && term.nonneg;
    let ops = [(ops[0].0, ds[0]), (ops[1].0, ds[1])];
    chained(tape, y, ops, acc, term, m, ext, nonneg)
}

/// A fold of body `body` over `k` elements produced `total`: where its step
/// regroups, any order (ADR-0040 D2: `γ_{K+1}(u_acc)·M` per face, `M` the
/// chain's magnitudes — a product fold's `|total|`; a running max / min
/// regroups exactly); past the range its values, a sum's ([`FoldSum`]) or a
/// product's ([`FoldProd`]).
pub(crate) fn fold_end(ir: &CategoryIr, body: FuncId, k: usize, total: RValue) -> RValue {
    TAPE.with(|t| {
        let mut t = t.borrow_mut();
        let tape = t.as_mut().expect("recording");
        let fi = info(tape, ir, body);
        let (regroup, member) = (fi.regroup, fi.member);
        let Some((_, op)) = regroup else {
            return total;
        };
        let y = crate::eval::scalar(&total).clone();
        let Some(v) = num(&y).map(f64::abs) else {
            return total;
        };
        let u = match (&y, member) {
            (Value::F64(_), _) => 2f64.powi(-53),
            (_, true) => 2f64.powi(-23),
            _ => 2f64.powi(-24),
        };
        let lt = leaf(tape, &total);
        let mag = match op {
            RowFoldOp::Arith {
                op: Operation::Add | Operation::Sub,
                ..
            } => lt.m,
            RowFoldOp::Arith { .. } => v,
            RowFoldOp::Select { .. } => return total,
        };
        let nu = 2.0 * mapal_ir::gamma(k as u64 + 1, u) * mag;
        let shared = match &total {
            RValue::Tracked(_, i) => tape.exts.get(tape.nodes[*i as usize].ext as usize).copied(),
            _ => None,
        };
        // A product fold's factors (its steps' [`FoldProd`]; a step whose
        // products admit a member keeps none: any value past the range).
        let prod = match shared {
            Some(Ext::Prod(p)) => Some(p),
            _ => None,
        };
        // Past the range: any order is admitted and a partial sum reaches
        // `M`, so where `M` (the finite terms', an overflowed fused
        // product's exact magnitude among them) reaches the threshold which
        // partial overflows is the realization's. A product fold: its
        // magnitude, or a partial of its factors past 1 (`FoldProd::over`).
        let own = Own {
            nu: if nu.is_finite() { nu } else { 0.0 },
            src: super::Src::Order,
            past: mag + lt.e + nu >= top_of(&y) || prod.is_some_and(|p| p.over()),
            nonneg: lt.nonneg,
            ..EXACT
        };
        // Beyond the bound: the orders whose partials overflow (its special
        // values), and every value where a term's are beyond its own or a
        // product's partial may fall in the subnormals.
        let esc = match shared {
            Some(Ext::Sum(s)) => s.esc,
            Some(Ext::Prod(p)) => p.esc || p.under(),
            _ => true,
        };
        // Its values: a sum's in any order (its steps' [`FoldSum`]); a
        // product's (its [`FoldProd`]: which partial overflows or vanishes);
        // any other step's any value.
        let vals = match (op, shared, prod) {
            (_, _, Some(p)) => p.values(),
            (
                RowFoldOp::Arith {
                    op: Operation::Add | Operation::Sub,
                    ..
                },
                shared,
                _,
            ) => {
                let sum = match shared {
                    Some(Ext::Sum(s)) => s,
                    _ => FoldSum::of(past::part(tape, &total).all, Fmt::of(&y)),
                };
                sum.values(nu + lt.e)
            }
            _ => FaceValues::ANY,
        };
        let r = push(tape, y, [(&total, 1.0), (&UNIT, 0.0)], own, lt.m, |_, _| {
            Some(vals)
        });
        if let RValue::Tracked(v, i) = &r
            && let Some(Ext::Values(p)) = tape.exts.get_mut(tape.nodes[*i as usize].ext as usize)
        {
            let whole = esc || num(v).is_none_or(|x| !x.is_finite());
            let out = if whole { p.all } else { past::specials(p.all) };
            *p = Vals::fresh(*i, p.all, out, whole);
        }
        r
    })
}
