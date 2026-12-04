//! The values a value past the range may take on the default face
//! (`bound.rs`, "past the range"): each operation's transfer on
//! [`FaceValues`] — a finite interval and the special values, an enclosure
//! of every admitted realization — and a regrouped fold's sum in any order
//! ([`FoldSum`]).
//!
//! Each transfer takes its operands' values (a value not past: its exact
//! value within its deviation margin `e`; a special value itself) and
//! rounds the real results to the format: a magnitude at the format's
//! overflow threshold an infinity, a finite one within a unit roundoff
//! (and the operation's own deviation `w`). A product a fused step may keep
//! is kept unrounded too (the step's term past the range).

use mapal_ir::FaceValues as V;
use mapal_ir::Value;
use mapal_ir::math::{Contract, MathFn};
use mapal_ir::narrow::NarrowForm;

/// A rounding to a float format: `top` the least magnitude that rounds to
/// an infinity, `max` its largest finite value, `u` its unit roundoff, `abs`
/// half its least subnormal (a rounded value is within `u·|x| + abs`), `sat`
/// a rounding that clamps to `±max` (fp8) instead.
#[derive(Clone, Copy)]
pub(super) struct Fmt {
    pub(super) top: f64,
    pub(super) max: f64,
    pub(super) u: f64,
    pub(super) abs: f64,
    pub(super) sat: bool,
}

impl Fmt {
    /// The format of a float value (a widened narrow value rounds as `f32`).
    pub(super) fn of(v: &Value) -> Fmt {
        match v {
            Value::F64(_) => Fmt {
                top: super::range::top_of(v),
                max: f64::MAX,
                u: 2f64.powi(-53),
                abs: 2f64.powi(-1075),
                sat: false,
            },
            _ => Fmt {
                top: super::range::top_of(v),
                max: f64::from(f32::MAX),
                u: 2f64.powi(-24),
                abs: 2f64.powi(-150),
                sat: false,
            },
        }
    }

    /// A narrow format's rounding (ADR-0043 D3; fp8 saturates).
    pub(super) fn narrow(f: &NarrowForm) -> Fmt {
        Fmt {
            top: super::range::narrow_top(f).unwrap_or(f64::INFINITY),
            max: f.max,
            u: f.u,
            abs: f.abs,
            sat: f.saturates,
        }
    }
}

/// Every real in `[l, h]`, widened by `w`, rounded to `f`.
pub(super) fn fit(l: f64, h: f64, w: f64, f: Fmt) -> V {
    let (l, h) = (l - w, h + w);
    // An empty interval, or a `NaN` end (an unbounded end met its opposite).
    if l.is_nan() || h.is_nan() || l > h {
        return V::NONE;
    }
    let lo = (l - f.u * l.abs() - f.abs).max(-f.max);
    let hi = (h + f.u * h.abs() + f.abs).min(f.max);
    if f.sat {
        return V {
            lo: lo.min(f.max),
            hi: hi.max(-f.max),
            ..V::NONE
        };
    }
    let fin = l < f.top && h > -f.top;
    V {
        lo: if fin { lo } else { f64::INFINITY },
        hi: if fin { hi } else { f64::NEG_INFINITY },
        pinf: h >= f.top,
        ninf: l <= -f.top,
        nan: false,
    }
}

fn zero(a: &V) -> bool {
    a.finite() && a.lo <= 0.0 && a.hi >= 0.0
}

fn inf(a: &V) -> bool {
    a.pinf || a.ninf
}

/// `a + b`, one rounding (or none: a fused step), own deviation `w`.
pub(super) fn add(a: V, b: V, w: f64, f: Fmt) -> V {
    let mut r = V {
        pinf: (a.pinf && (b.finite() || b.pinf)) || (b.pinf && a.finite()),
        ninf: (a.ninf && (b.finite() || b.ninf)) || (b.ninf && a.finite()),
        nan: a.nan || b.nan || (a.pinf && b.ninf) || (a.ninf && b.pinf),
        ..V::NONE
    };
    if a.finite() && b.finite() {
        r = r.join(fit(a.lo + b.lo, a.hi + b.hi, w, f));
    }
    r
}

/// `−a`.
pub(super) fn neg(a: V) -> V {
    V {
        lo: -a.hi,
        hi: -a.lo,
        pinf: a.ninf,
        ninf: a.pinf,
        nan: a.nan,
    }
}

/// The least and greatest of the corner products of two finite intervals
/// (`0·∞` of an unbounded end is no corner: the finite values' product is 0).
fn corners(a: &V, b: &V, f: impl Fn(f64, f64) -> f64) -> (f64, f64) {
    let c = [f(a.lo, b.lo), f(a.lo, b.hi), f(a.hi, b.lo), f(a.hi, b.hi)];
    c.iter()
        .filter(|x| !x.is_nan())
        .fold(None, |m: Option<(f64, f64)>, &x| {
            Some(m.map_or((x, x), |(l, h)| (l.min(x), h.max(x))))
        })
        .unwrap_or((0.0, 0.0))
}

/// An infinity of sign `s` (`true`: `+∞`) times finite `b`.
fn inf_times(s: bool, b: &V, r: &mut V) {
    if !b.finite() {
        return;
    }
    let (pos, neg) = (b.hi > 0.0, b.lo < 0.0);
    r.pinf |= if s { pos } else { neg };
    r.ninf |= if s { neg } else { pos };
}

/// `a · b`, one rounding, own deviation `w` (a member's roundings); `keep`:
/// a fused step may keep the product unrounded (its real value, past the
/// range too, is the step's term).
pub(super) fn mul(a: V, b: V, w: f64, keep: bool, f: Fmt) -> V {
    let mut r = V {
        nan: a.nan || b.nan || (zero(&a) && inf(&b)) || (zero(&b) && inf(&a)),
        pinf: (a.pinf && b.pinf) || (a.ninf && b.ninf),
        ninf: (a.pinf && b.ninf) || (a.ninf && b.pinf),
        ..V::NONE
    };
    for (x, y) in [(&a, &b), (&b, &a)] {
        if x.pinf {
            inf_times(true, y, &mut r);
        }
        if x.ninf {
            inf_times(false, y, &mut r);
        }
    }
    if a.finite() && b.finite() {
        let (l, h) = corners(&a, &b, |x, y| x * y);
        r = r.join(fit(l, h, w, f));
        if keep {
            r = r.join(V {
                lo: l - w - f.u * l.abs() - f.abs,
                hi: h + w + f.u * h.abs() + f.abs,
                ..V::NONE
            });
        }
    }
    r
}

/// `a / b`, one rounding.
pub(super) fn div(a: V, b: V, f: Fmt) -> V {
    let mut r = V {
        nan: a.nan || b.nan || (zero(&a) && zero(&b)) || (inf(&a) && inf(&b)),
        ..V::NONE
    };
    // An infinity over a finite value (a zero of either sign: both).
    for (s, on) in [(true, a.pinf), (false, a.ninf)] {
        if on && b.finite() {
            r.pinf |= if s { b.hi >= 0.0 } else { b.lo <= 0.0 };
            r.ninf |= if s { b.lo <= 0.0 } else { b.hi >= 0.0 };
        }
    }
    if a.finite() && inf(&b) {
        r = r.join(V::point(0.0));
    }
    if a.finite() && b.finite() {
        if zero(&b) {
            // A divisor at zero: any magnitude, either sign, `x/0 = ±∞`.
            if a.lo < 0.0 || a.hi > 0.0 {
                r = r.join(fit(f64::NEG_INFINITY, f64::INFINITY, 0.0, f));
            } else {
                r = r.join(V::point(0.0));
            }
        } else {
            let (l, h) = corners(&a, &b, |x, y| x / y);
            r = r.join(fit(l, h, 0.0, f));
        }
    }
    r
}

/// `a % b` (`fmod`: `|r| < |b|`, `|r| ≤ |a|`, `x % ±∞ = x`).
pub(super) fn rem(a: V, b: V) -> V {
    let mut r = V {
        nan: a.nan || b.nan || inf(&a) || zero(&b),
        ..V::NONE
    };
    let mag = |v: &V| v.lo.abs().max(v.hi.abs());
    if a.finite() && b.finite() {
        let k = mag(&a).min(mag(&b));
        r = r.join(V {
            lo: -k,
            hi: k,
            ..V::NONE
        });
    }
    if a.finite() && inf(&b) {
        r = r.join(V {
            pinf: false,
            ninf: false,
            nan: false,
            ..a
        });
    }
    r
}

/// `a -> to<n>` rounded to format `f` (an infinity stays one, or saturates).
pub(super) fn narrow(a: V, f: Fmt) -> V {
    let mut r = V {
        nan: a.nan,
        ..V::NONE
    };
    if f.sat {
        if a.pinf {
            r = r.join(V::point(f.max));
        }
        if a.ninf {
            r = r.join(V::point(-f.max));
        }
    } else {
        r.pinf = a.pinf;
        r.ninf = a.ninf;
    }
    if a.finite() {
        r = r.join(fit(a.lo, a.hi, 0.0, f));
    }
    r
}

/// A math builtin within its contract `c` (`2·(rel·|y| + abs)`, ADR-0042 /
/// ADR-0046) on each face.
pub(super) fn math(fun: MathFn, a: V, c: &Contract, f: Fmt) -> V {
    let mut r = V {
        nan: a.nan,
        ..V::NONE
    };
    // The contract at the finite ends' magnitude (an unbounded end is an
    // infinity of its own sign, never a deviation of the other).
    let within = |l: f64, h: f64| {
        let m = [l, h]
            .iter()
            .filter(|x| x.is_finite())
            .fold(0.0f64, |m, x| m.max(x.abs()));
        fit(l, h, 2.0 * (c.rel * m + c.abs), f)
    };
    match fun {
        MathFn::Exp => {
            r.pinf |= a.pinf;
            if a.ninf {
                r = r.join(within(0.0, 0.0));
            }
            if a.finite() {
                r = r.join(within(a.lo.exp(), a.hi.exp()));
            }
        }
        MathFn::Sqrt => {
            // `NaN` where the operand may be below zero; never a value below
            // zero (`sqrt(−0) = −0`).
            r.pinf |= a.pinf;
            r.nan |= a.ninf || (a.finite() && a.lo < 0.0);
            if a.finite() && a.hi >= 0.0 {
                let v = within(a.lo.max(0.0).sqrt(), a.hi.sqrt());
                r = r.join(V {
                    lo: v.lo.max(0.0),
                    ..v
                });
            }
        }
        MathFn::Sin | MathFn::Cos => {
            r.nan |= inf(&a);
            if a.finite() {
                r = r.join(within(-1.0, 1.0));
            }
        }
    }
    r
}

/// A regrouped fold's terms (ADR-0040 D1: any order): their finite parts'
/// real sum `[lo, hi]`, the most a partial reaches either way (`p`: the
/// positive parts, `n`: the negative parts' magnitudes), the special values
/// some term may take, and the terms that are never finite (`nofin`; never
/// finite nor `+∞` — `−∞` or `NaN` — `block_p`: no order's total is `+∞`;
/// `block_n` the same for `−∞`). A fold's steps share one, grown in place
/// (the step is the accumulator's only reader, `fold_tree_step`).
#[derive(Clone, Copy)]
pub(super) struct FoldSum {
    lo: f64,
    hi: f64,
    p: f64,
    n: f64,
    pinf: bool,
    ninf: bool,
    nan: bool,
    nofin: bool,
    block_p: bool,
    block_n: bool,
    fmt: Fmt,
    /// Some term's values lie beyond its bound (`past.rs`).
    pub(super) esc: bool,
}

impl FoldSum {
    /// The seed's.
    pub(super) fn of(seed: V, fmt: Fmt) -> FoldSum {
        let mut s = FoldSum {
            lo: 0.0,
            hi: 0.0,
            p: 0.0,
            n: 0.0,
            pinf: false,
            ninf: false,
            nan: false,
            nofin: false,
            block_p: false,
            block_n: false,
            fmt,
            esc: false,
        };
        s.push(seed);
        s
    }

    /// One more term.
    pub(super) fn push(&mut self, t: V) {
        self.pinf |= t.pinf;
        self.ninf |= t.ninf;
        self.nan |= t.nan;
        if t.finite() {
            self.lo += t.lo;
            self.hi += t.hi;
            self.p += t.hi.max(0.0);
            self.n += (-t.lo).max(0.0);
        } else {
            self.nofin = true;
            self.block_p |= !t.pinf;
            self.block_n |= !t.ninf;
        }
    }

    /// `−Σ` (a step `term − acc`).
    pub(super) fn neg(&mut self) {
        (self.lo, self.hi) = (-self.hi, -self.lo);
        std::mem::swap(&mut self.p, &mut self.n);
        std::mem::swap(&mut self.pinf, &mut self.ninf);
        std::mem::swap(&mut self.block_p, &mut self.block_n);
    }

    /// The totals of every order, each partial rounded, `w` the orders'
    /// rounding (D2's `2·γ_{K+1}·M`): an overflow where a partial may reach
    /// the threshold (the positive parts' sum `p`, an infinite term) and
    /// no term rules its sign out; `NaN` where both signs may overflow; a
    /// finite total within `w` of the terms' real sum, unless some term is
    /// never finite.
    pub(super) fn values(&self, w: f64) -> V {
        let f = self.fmt;
        let up = self.pinf || self.p + w >= f.top;
        let down = self.ninf || self.n + w >= f.top;
        let mut r = V {
            pinf: up && !self.block_p,
            ninf: down && !self.block_n,
            nan: self.nan || (up && down),
            ..V::NONE
        };
        if !self.nofin {
            let fin = fit(self.lo, self.hi, w, f);
            (r.lo, r.hi) = (fin.lo, fin.hi);
        }
        r
    }
}

/// A regrouped product fold's factors (ADR-0040 D1: any order): the real
/// product of their finite parts `[lo, hi]`; the largest and the least
/// magnitude a partial may reach (`big`: every factor past 1 in magnitude
/// first, `small`: every factor under it, 0 where one may be zero); the
/// product's possible signs (`pos`, `neg`: not zero); whether some factor
/// may be zero, an infinity or `NaN`, or is never finite (`nofin`); the
/// factor count `k` (each partial's rounding within `γ_k`). A fold's steps
/// share one, grown in place (the step is the accumulator's only reader).
#[derive(Clone, Copy)]
pub(super) struct FoldProd {
    lo: f64,
    hi: f64,
    big: f64,
    small: f64,
    pos: bool,
    neg: bool,
    zero: bool,
    inf: bool,
    nan: bool,
    nofin: bool,
    k: u64,
    fmt: Fmt,
    /// Some factor's values lie beyond its bound (`past.rs`).
    pub(super) esc: bool,
}

impl FoldProd {
    /// The seed's.
    pub(super) fn of(seed: V, fmt: Fmt) -> FoldProd {
        let mut p = FoldProd {
            lo: 1.0,
            hi: 1.0,
            big: 1.0,
            small: 1.0,
            pos: true,
            neg: false,
            zero: false,
            inf: false,
            nan: false,
            nofin: false,
            k: 0,
            fmt,
            esc: false,
        };
        p.push(seed);
        p
    }

    /// One more factor.
    pub(super) fn push(&mut self, t: V) {
        self.k += 1;
        self.nan |= t.nan;
        self.inf |= inf(&t);
        let tp = t.pinf || (t.finite() && t.hi > 0.0);
        let tn = t.ninf || (t.finite() && t.lo < 0.0);
        (self.pos, self.neg) = (
            (self.pos && tp) || (self.neg && tn),
            (self.pos && tn) || (self.neg && tp),
        );
        if t.finite() {
            let z = zero(&t);
            self.zero |= z;
            let acc = V {
                lo: self.lo,
                hi: self.hi,
                ..V::NONE
            };
            (self.lo, self.hi) = corners(&acc, &t, |x, y| x * y);
            self.big *= t.lo.abs().max(t.hi.abs()).max(1.0);
            self.small *= if z {
                0.0
            } else {
                t.lo.abs().min(t.hi.abs()).min(1.0)
            };
        } else {
            self.nofin = true;
        }
        if inf(&t) {
            self.big = f64::INFINITY;
        }
    }

    /// Each partial's rounding: `2·γ_{k+1}` relative (D2's order term).
    fn g(&self) -> f64 {
        2.0 * mapal_ir::gamma(self.k + 1, self.fmt.u)
    }

    /// Some order's partial may reach the format's overflow threshold.
    pub(super) fn over(&self) -> bool {
        self.inf || self.big * (1.0 + self.g()) >= self.fmt.top
    }

    /// Some order's partial may fall in the subnormals (or to zero): its
    /// rounding is no longer relative there — the finite totals of such an
    /// order are beyond the composed bound (`past.rs`).
    pub(super) fn under(&self) -> bool {
        self.zero || self.small * (1.0 - self.g()) < self.fmt.abs / self.fmt.u
    }

    /// The totals of every order, each partial rounded: an infinity of a
    /// sign the product may take where a partial may overflow; `NaN` where
    /// one may overflow and another vanish (`∞·0`); the finite product
    /// within `γ` of the factors' real product unless some factor is never
    /// finite; where a partial may fall in the subnormals, zero and any
    /// value up to it with the product's signs (each rounding there off by
    /// up to `abs`, scaled by the later factors: at most `big`).
    pub(super) fn values(&self) -> V {
        let (f, g) = (self.fmt, self.g());
        let over = self.over();
        let vanish = self.zero || self.small * (1.0 - g) <= f.abs;
        let mut r = V {
            pinf: over && self.pos,
            ninf: over && self.neg,
            nan: self.nan || (over && vanish),
            ..V::NONE
        };
        if self.nofin {
            return r;
        }
        let mag = self.lo.abs().max(self.hi.abs());
        let fin = fit(self.lo, self.hi, g * mag, f);
        (r.lo, r.hi) = (fin.lo, fin.hi);
        if self.under() {
            let x = (mag * (1.0 + g) + 2.0 * (self.k + 1) as f64 * f.abs * self.big).min(f.max);
            r = r.join(V {
                lo: if self.neg { -x } else { 0.0 },
                hi: if self.pos { x } else { 0.0 },
                ..V::NONE
            });
        }
        if vanish {
            r = r.join(V::point(0.0));
        }
        r
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32fmt() -> Fmt {
        Fmt::of(&Value::F32(0.0))
    }

    /// Each transfer encloses `f32`'s results, unfused and fused, over
    /// operands at the range's end, the specials and zero.
    #[test]
    fn transfers_enclose_f32_and_fused_results() {
        let f = f32fmt();
        let xs = [
            0.0f32,
            -0.0,
            1.5,
            -2.0,
            3.0e38,
            -3.3e38,
            2.0e38,
            f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ];
        let p = |x: f32| V::point(f64::from(x));
        for &a in &xs {
            for &b in &xs {
                let s = add(p(a), p(b), 0.0, f);
                assert!(s.has(f64::from(a + b)), "{a} + {b}: {s:?}");
                let m = mul(p(a), p(b), 0.0, false, f);
                assert!(m.has(f64::from(a * b)), "{a} * {b}: {m:?}");
                let d = div(p(a), p(b), f);
                assert!(d.has(f64::from(a / b)), "{a} / {b}: {d:?}");
                let r = rem(p(a), p(b));
                assert!(r.has(f64::from(a % b)), "{a} % {b}: {r:?}");
                for &c in &xs {
                    // A fused step: the kept product's values, one rounding.
                    let k = mul(p(a), p(b), 0.0, true, f);
                    let fused = add(k, p(c), 0.0, f);
                    assert!(
                        fused.has(f64::from(a.mul_add(b, c))),
                        "fma({a}, {b}, {c}): {fused:?}"
                    );
                    assert!(
                        fused.has(f64::from(a * b + c)),
                        "{a} * {b} + {c}: {fused:?}"
                    );
                }
            }
        }
    }

    /// The CI shape: `−∞ + a·b` with `a·b` past the range — `{−∞, NaN}`;
    /// a fused step avoiding the exact face's overflow (`−3.3e38 + 1.25 ·
    /// 3.2e38`): its finite value is one of the values.
    #[test]
    fn a_kept_product_past_the_range() {
        let f = f32fmt();
        let k = mul(V::point(3.25), V::point(2.1e38), 0.0, true, f);
        let s = add(V::point(f64::NEG_INFINITY), k, 0.0, f);
        assert!(s.ninf && s.nan && !s.pinf && !s.finite(), "{s:?}");
        let k = mul(V::point(1.25), V::point(3.2e38), 0.0, true, f);
        let s = add(V::point(-3.3e38), k, 0.0, f);
        let fused = 1.25f32.mul_add(3.2e38, -3.3e38);
        assert!(s.has(f64::from(fused)) && s.pinf, "{s:?}");
        assert!(!s.has(0.0) && !s.ninf && !s.nan, "{s:?}");
    }

    /// Any order: positive terms past the range give `+∞` only; terms of
    /// both signs past it both infinities, `NaN` and the finite sum; an
    /// infinite term rules the other sign out.
    #[test]
    fn fold_sums_in_any_order() {
        let f = f32fmt();
        let mut s = FoldSum::of(V::point(0.0), f);
        for t in [2e38, 3e38, 2e38] {
            s.push(V::point(t));
        }
        let v = s.values(0.0);
        assert!(v.pinf && !v.ninf && !v.nan && !v.finite(), "{v:?}");
        let mut s = FoldSum::of(V::point(0.0), f);
        for i in 0..8 {
            s.push(V::point(if i % 2 == 0 { 2e38 } else { -2e38 }));
        }
        let v = s.values(1e33);
        assert!(
            v.pinf && v.ninf && v.nan && v.has(0.0) && !v.has(1e35),
            "{v:?}"
        );
        s.push(V::point(f64::NEG_INFINITY));
        let v = s.values(1e33);
        assert!(!v.pinf && v.ninf && v.nan && !v.finite(), "{v:?}");
        s.neg();
        let v = s.values(1e33);
        assert!(v.pinf && !v.ninf && v.nan, "{v:?}");
    }
}
