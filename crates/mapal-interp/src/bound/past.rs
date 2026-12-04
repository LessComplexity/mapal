//! The values past the range by where they come from (`bound.rs`, "past
//! the range"). A node's realizations may take `all` (the transfers' on its
//! operands', `values.rs`); of these, the realizations whose path — and the
//! exact face's — stayed inside the range and off every singular step are
//! within the composed bound of the exact value (first order, as everywhere
//! else), and `out` holds the rest: an overflow, a singular step (a
//! divisor or a `sqrt` operand a deviation takes to zero), a guard's
//! selection, at the node or before it. A gate admits `out` or a value
//! within the bound (`mapal_ir::face_admits`), so `Bound::past` is `out`.
//!
//! `out` follows one node's leaving the range (`src`) case by case — that
//! node's finite value out of the bound, `+∞`, `−∞` or `NaN` —: an operation
//! whose operands both read it takes them in the same case, so two reads
//! of one value stay one value (`q − 0.75·q` where `q` may overflow:
//! `NaN`, never `−∞`; its finite values within the bound). A node whose
//! operands leave through two nodes, or that overflows itself, starts its
//! own cases.

use mapal_ir::FaceValues as V;

use super::{Ext, NONE, NONNEG, Tape, num};
use crate::value::RValue;

/// A node's values past the range ([`Ext::Values`]).
#[derive(Clone, Copy)]
pub(super) struct Vals {
    /// Every value its realizations may take.
    pub(super) all: V,
    /// Those beyond the composed bound (the module's doc).
    pub(super) out: V,
    /// No realization is within the bound: the exact face left the range at
    /// or before it, a singular step, a guard's selection — at it, or at an
    /// operand every realization reads beyond its own bound (`out` is every
    /// value then; the printed bound 0, `bound.rs`).
    pub(super) whole: bool,
    /// The node whose leaving the range `out` follows (`NONE`: none) and
    /// `out` by that node's value: its finite part, `+∞`, `−∞`, `NaN`.
    pub(super) src: u32,
    pub(super) cases: [V; 4],
}

impl Vals {
    /// Node `i`'s values, its `out` its own cases.
    pub(super) fn fresh(i: u32, all: V, out: V, whole: bool) -> Vals {
        Vals {
            all,
            out,
            whole,
            src: if empty(&out) { NONE } else { i },
            cases: split(out),
        }
    }
}

/// No value.
pub(super) fn empty(v: &V) -> bool {
    !v.finite() && !v.pinf && !v.ninf && !v.nan
}

/// The special values of `v`.
pub(super) fn specials(v: V) -> V {
    V {
        lo: f64::INFINITY,
        hi: f64::NEG_INFINITY,
        ..v
    }
}

/// `v` by case: its finite part, `+∞`, `−∞`, `NaN`.
fn split(v: V) -> [V; 4] {
    let only = |on: bool, s: V| if on { s } else { V::NONE };
    [
        V {
            pinf: false,
            ninf: false,
            nan: false,
            ..v
        },
        only(v.pinf, V::point(f64::INFINITY)),
        only(v.ninf, V::point(f64::NEG_INFINITY)),
        only(v.nan, V::point(f64::NAN)),
    ]
}

/// `v` of a value no realization takes below zero (`NaN` aside).
pub(super) fn clamp(v: V, nonneg: bool) -> V {
    if nonneg {
        V {
            lo: v.lo.max(0.0),
            ninf: false,
            ..v
        }
    } else {
        v
    }
}

/// One operand's values: `all`; `inr` those within the bound (its exact
/// value within its margin; none where `whole`); `out`, `src`, `cases` as
/// [`Vals`].
pub(super) struct Part {
    pub(super) all: V,
    inr: V,
    pub(super) out: V,
    src: u32,
    cases: [V; 4],
}

impl Part {
    /// Its values where `src` is in case `k`: its own case where it follows
    /// `src`, else any of its values.
    fn at(&self, src: u32, k: usize) -> V {
        if self.src == src {
            self.cases[k]
        } else {
            self.all
        }
    }
}

/// An operand's [`Part`]: a node past the range its [`Vals`] (a regrouped
/// fold's terms: all of them beyond the bound), else its exact value within
/// its deviation margin `e` (a special value itself: it absorbs every
/// finite deviation) — every value within the bound.
pub(super) fn part(tape: &Tape, x: &RValue) -> Part {
    let inside = |v: V| Part {
        all: v,
        inr: v,
        out: V::NONE,
        src: NONE,
        cases: [V::NONE; 4],
    };
    match x {
        RValue::Tracked(v, i) => {
            // A decided bool (`guard::DECIDED`) is no node: no values.
            let Some(&n) = tape.nodes.get(*i as usize) else {
                return inside(V::ANY);
            };
            let c = |v: V| clamp(v, n.is(NONNEG));
            let mine = num(v).map_or(V::ANY, |y| V::around(y, n.e));
            match tape.exts.get(n.ext as usize) {
                Some(Ext::Values(p)) => Part {
                    all: c(p.all),
                    inr: if p.whole { V::NONE } else { c(mine) },
                    out: c(p.out),
                    src: p.src,
                    cases: p.cases.map(c),
                },
                Some(Ext::Sum(s)) => {
                    let all = c(s.values(n.e));
                    Part {
                        inr: V::NONE,
                        ..fresh_part(*i, all)
                    }
                }
                Some(Ext::Prod(p)) => {
                    let all = c(p.values());
                    Part {
                        inr: V::NONE,
                        ..fresh_part(*i, all)
                    }
                }
                None => inside(c(mine)),
            }
        }
        RValue::Scalar(v) => inside(num(v).map_or(V::ANY, V::point)),
        _ => inside(V::NONE),
    }
}

fn fresh_part(i: u32, all: V) -> Part {
    let v = Vals::fresh(i, all, all, true);
    Part {
        all,
        inr: V::NONE,
        out: all,
        src: v.src,
        cases: v.cases,
    }
}

/// Node `i`'s [`Vals`], its exact value `y`, from its operands' (`t`: the
/// operation's transfer; `None`: it keeps none): every value where its
/// exact value is special or its step singular (`whole`). Else `out`
/// follows its operands' one source case by case where it does not
/// overflow itself; otherwise (two sources, its own overflow) its own cases
/// — every value beyond the bound an operand's `out` reaches, and its own
/// specials; `whole` too where an operand has no value within its bound.
pub(super) fn derive(
    i: u32,
    y: f64,
    whole: bool,
    a: &Part,
    b: &Part,
    t: impl Fn(V, V) -> Option<V>,
) -> Option<Vals> {
    // The exact face is one realization: its value is one of them.
    let all = t(a.all, b.all)?;
    debug_assert!(all.has(y), "{y} outside {all:?}");
    let all = all.join(V::point(y));
    if whole {
        return Some(Vals::fresh(i, all, all, true));
    }
    // An operand every realization reads beyond its bound: so is this node.
    let whole = [a, b].iter().any(|p| empty(&p.inr) && !empty(&p.all));
    let own = specials(t(a.inr, b.inr).unwrap_or(V::NONE));
    let src = match (a.src, b.src) {
        (NONE, s) | (s, NONE) => Some(s),
        (s, r) if s == r => Some(s),
        _ => None,
    };
    if let (true, Some(s)) = (empty(&own), src) {
        if s == NONE {
            return Some(Vals {
                all,
                out: V::NONE,
                whole: false,
                src: NONE,
                cases: [V::NONE; 4],
            });
        }
        let mut cases = [V::NONE; 4];
        for (k, c) in cases.iter_mut().enumerate() {
            let (x, z) = (a.at(s, k), b.at(s, k));
            // The source never in case `k`: no value.
            let never = |p: &Part, v: &V| p.src == s && empty(v);
            if !never(a, &x) && !never(b, &z) {
                *c = t(x, z).unwrap_or(V::NONE);
            }
        }
        let out = cases.iter().fold(V::NONE, |o, c| o.join(*c));
        return Some(Vals {
            all,
            out,
            whole,
            src: s,
            cases,
        });
    }
    // A realization beyond the bound through either operand (a unary
    // transfer reads `a` alone).
    let reach = |from: &V, x: V, z: V| {
        if empty(from) {
            V::NONE
        } else {
            t(x, z).unwrap_or(V::NONE)
        }
    };
    let out = specials(all)
        .join(reach(&a.out, a.out, b.all))
        .join(reach(&b.out, a.all, b.out));
    Some(Vals::fresh(i, all, out, whole))
}
