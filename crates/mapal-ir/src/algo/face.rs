//! The default face's value gate (ADR-0040 D2, ADR-0049 D1): one printed
//! value of a realization against the exact face's, its a-priori bound and,
//! past the format's range, the values its realizations may take beyond
//! that bound ([`FaceValues`], `mapal_interp::Bound::past`).

/// The values the default face's realizations of one value may take where a
/// deviation reaching it may decide an overflow ("past the range",
/// `mapal_interp::Bound::past`): a finite value in `[lo, hi]` (none where
/// `lo > hi`), `+∞` where `pinf`, `−∞` where `ninf`, `NaN` where `nan`. An
/// enclosure of every admitted realization (ADR-0040 D1: fused steps, any
/// order, the members a product admits) — the exact face's value among
/// them: a fused step that keeps a product the exact face rounds past the
/// range prints a finite value near the extended-range reference, an order
/// whose partials overflow an infinity, two partials overflowing apart
/// `NaN`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FaceValues {
    pub lo: f64,
    pub hi: f64,
    pub pinf: bool,
    pub ninf: bool,
    pub nan: bool,
}

impl FaceValues {
    /// No value (the join's unit).
    pub const NONE: FaceValues = FaceValues {
        lo: f64::INFINITY,
        hi: f64::NEG_INFINITY,
        pinf: false,
        ninf: false,
        nan: false,
    };

    /// Every value: the oracle does not decide what a realization prints
    /// there (a value a guard over a past value selects).
    pub const ANY: FaceValues = FaceValues {
        lo: f64::NEG_INFINITY,
        hi: f64::INFINITY,
        pinf: true,
        ninf: true,
        nan: true,
    };

    /// One value: itself.
    pub fn point(x: f64) -> FaceValues {
        FaceValues::around(x, 0.0)
    }

    /// A finite `x` within `e`; a special value itself (it absorbs every
    /// finite deviation).
    pub fn around(x: f64, e: f64) -> FaceValues {
        if x.is_finite() {
            FaceValues {
                lo: x - e,
                hi: x + e,
                ..FaceValues::NONE
            }
        } else {
            FaceValues {
                pinf: x == f64::INFINITY,
                ninf: x == f64::NEG_INFINITY,
                nan: x.is_nan(),
                ..FaceValues::NONE
            }
        }
    }

    /// Some finite value.
    pub fn finite(&self) -> bool {
        self.lo <= self.hi
    }

    /// `x` is one of the values.
    pub fn has(&self, x: f64) -> bool {
        if x.is_nan() {
            self.nan
        } else if x == f64::INFINITY {
            self.pinf
        } else if x == f64::NEG_INFINITY {
            self.ninf
        } else {
            self.lo <= x && x <= self.hi
        }
    }

    /// The values as their prints read back: each finite end widened by the
    /// print's own rounding, `u·|x| + abs` (the shortest round-trip digits of
    /// the value's format lie within half its unit of the value they name:
    /// `f32`'s `2⁻²⁴`, `2⁻¹⁵⁰` in the subnormals — `f32::MAX` prints
    /// `3.4028235e38`, past it read as `f64`; `f64`'s read back exactly, 0).
    pub fn printed(self, u: f64, abs: f64) -> FaceValues {
        if !self.finite() {
            return self;
        }
        FaceValues {
            lo: self.lo - (u * self.lo.abs() + abs),
            hi: self.hi + (u * self.hi.abs() + abs),
            ..self
        }
    }

    /// The values of either.
    pub fn join(self, o: FaceValues) -> FaceValues {
        FaceValues {
            lo: self.lo.min(o.lo),
            hi: self.hi.max(o.hi),
            pinf: self.pinf || o.pinf,
            ninf: self.ninf || o.ninf,
            nan: self.nan || o.nan,
        }
    }

    /// The values as one whitespace-free token, `<lo>:<hi>:<specials>`
    /// (`+` `+∞`, `-` `−∞`, `n` `NaN`, `.` none; an empty finite part
    /// `inf:-inf`): `mapal run --interp --bound`'s `past:<bound>:<token>`,
    /// read back by [`FaceValues::parse`] and `benches/gpu/value_gate.py`.
    pub fn token(&self) -> String {
        let mut s: String = [(self.pinf, '+'), (self.ninf, '-'), (self.nan, 'n')]
            .iter()
            .filter(|(on, _)| *on)
            .map(|(_, c)| *c)
            .collect();
        if s.is_empty() {
            s.push('.');
        }
        let (lo, hi) = if self.finite() {
            (self.lo, self.hi)
        } else {
            (f64::INFINITY, f64::NEG_INFINITY)
        };
        format!("{lo:e}:{hi:e}:{s}")
    }

    /// [`FaceValues::token`] read back.
    pub fn parse(t: &str) -> Option<FaceValues> {
        let mut it = t.split(':');
        let (lo, hi, s) = (it.next()?, it.next()?, it.next()?);
        if it.next().is_some() {
            return None;
        }
        Some(FaceValues {
            lo: lo.parse().ok()?,
            hi: hi.parse().ok()?,
            pinf: s.contains('+'),
            ninf: s.contains('-'),
            nan: s.contains('n'),
        })
    }
}

/// ADR-0040 D2 / ADR-0049 D1 on one value, past the format's range too: the
/// default face's `got` against the exact face's `exact`, the value's
/// a-priori `bound` (absolute: `γ_{K+1}·M`, a composed bound, or a gate's
/// relative proxy of it) and `past` — where a deviation reaching it may
/// decide an overflow, the values its realizations may take beyond `bound`
/// (`mapal_interp::Bound::past`: those whose path left the range or met a
/// singular step, each end widened by the print's own rounding).
///
/// D2 is the standard model's bound (Higham, Lemma 3.1): it assumes no
/// overflow, comparing `got` with the extended-range reference within
/// `γ·M`. Past the range that reference is not the exact face's value: a
/// fused step keeps a product the exact face rounds to an infinity
/// (ADR-0040 D1), an order's partials overflow where another's do not.
///
/// - Not `past`: D2 as written. A finite `exact` admits a finite `got`
///   within `bound` (an infinite bound — an unbounded first-order
///   derivative, `sqrt` at 0 — any finite `got`; a `NaN` bound none: a
///   defect). A non-finite `exact` admits only itself (`NaN` any `NaN`, an
///   infinity its sign): an operand read as is, an overflow no deviation
///   reaches, an infinity through exact steps is the same on every face.
/// - `past`: one of the values beyond the bound ([`FaceValues`]: which
///   infinity, or `NaN`, or a finite value within the reference's enclosure
///   — as printed: [`FaceValues::printed`]), or a finite `got` against a
///   finite `exact` within `bound` (the composed bound of the realizations
///   that stay inside the range). A `NaN` bound admits nothing by itself.
pub fn face_admits(got: f64, exact: f64, bound: f64, past: Option<&FaceValues>) -> bool {
    match past {
        Some(v) => {
            v.has(got) || (exact.is_finite() && got.is_finite() && (got - exact).abs() <= bound)
        }
        None => match (exact.is_finite(), got.is_finite()) {
            (true, true) => (got - exact).abs() <= bound,
            (false, false) => got == exact || (got.is_nan() && exact.is_nan()),
            _ => false,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `face_admits`: D2 inside the range; past it the realizations'
    /// values — the CI case (`Σ a·b` over a `−inf` operand whose finite
    /// products overflow to `+inf` when rounded alone: the exact face's
    /// `NaN`, a fused step's `−inf`), a fused step that avoids the exact
    /// face's overflow (a finite value near the reference), an overflow of
    /// one sign only.
    #[test]
    fn face_admits_inside_and_past_the_range() {
        let (inf, nan) = (f64::INFINITY, f64::NAN);
        // Not past: D2 as written; a non-finite `got` never against a
        // finite exact value, whatever the bound.
        assert!(face_admits(1.0 + 1e-7, 1.0, 1e-6, None));
        assert!(!face_admits(1.0 + 1e-5, 1.0, 1e-6, None));
        for b in [1e-6, inf, nan] {
            assert!(!face_admits(inf, 1.0, b, None));
            assert!(!face_admits(nan, 1.0, b, None));
        }
        // An unbounded first-order bound admits any finite value; a `NaN`
        // bound (a defect) none.
        assert!(face_admits(7.0, 1.0, inf, None));
        assert!(!face_admits(1.0, 1.0 + 1e-9, nan, None));
        // A non-finite exact value no deviation decides: itself only, at
        // any bound (an infinite total is no permission).
        for b in [0.0, inf, nan] {
            assert!(face_admits(inf, inf, b, None));
            assert!(face_admits(nan, nan, b, None));
            assert!(!face_admits(-inf, inf, b, None));
            assert!(!face_admits(nan, -inf, b, None));
            assert!(!face_admits(inf, nan, b, None));
            assert!(!face_admits(3.0e38, inf, b, None));
        }
        // The CI program's first value in f32: the exact face rounds the
        // product alone (`+inf`, then `−inf + inf`), a fused step keeps it
        // exact (`−inf` stays): `{−∞, NaN}`, no `+∞`, no finite value.
        let (acc, a, b) = (f32::NEG_INFINITY, 3.25f32, 2.1e38f32);
        let (sep, fused) = (acc + a * b, a.mul_add(b, acc));
        assert!(sep.is_nan() && fused == f32::NEG_INFINITY);
        let ci = FaceValues {
            ninf: true,
            nan: true,
            ..FaceValues::NONE
        };
        for b in [0.0, 1e-6, inf, nan] {
            assert!(face_admits(f64::from(fused), f64::from(sep), b, Some(&ci)));
            assert!(face_admits(f64::from(sep), f64::from(fused), b, Some(&ci)));
            assert!(!face_admits(inf, f64::from(sep), b, Some(&ci)));
            assert!(!face_admits(2.0, f64::from(sep), b, Some(&ci)));
        }
        assert!(!face_admits(f64::from(fused), f64::from(sep), 0.0, None));
        // A fused step avoiding the exact face's overflow (`−2·3.3e38 +
        // 1.25·3.2e38`, the exact face `+inf`): a finite value inside the
        // reference's enclosure, not outside it.
        let keep = FaceValues {
            lo: -2.59e38,
            hi: -2.58e38,
            pinf: true,
            ninf: true,
            nan: true,
        };
        assert!(face_admits(-2.5887e38, inf, 0.0, Some(&keep)));
        assert!(!face_admits(1.0, inf, 0.0, Some(&keep)));
        assert!(!face_admits(-2.5887e38, inf, 0.0, None));
        // An overflow of one sign only (every term positive): `+∞` alone.
        let pos = FaceValues {
            pinf: true,
            ..FaceValues::NONE
        };
        assert!(face_admits(inf, inf, 0.0, Some(&pos)));
        assert!(!face_admits(-inf, inf, 0.0, Some(&pos)));
        assert!(!face_admits(nan, inf, 0.0, Some(&pos)));
        // Past with a finite exact value: within the bound, or one of the
        // values; a `NaN` bound admits nothing by itself.
        let near = FaceValues {
            lo: 1.0,
            hi: 3.0,
            pinf: true,
            ..FaceValues::NONE
        };
        assert!(face_admits(2.0 + 1e-7, 2.0, 1e-6, Some(&near)));
        assert!(face_admits(2.9, 2.0, 1e-6, Some(&near)));
        assert!(face_admits(inf, 2.0, 1e-6, Some(&near)));
        assert!(!face_admits(3.5, 2.0, 1e-6, Some(&near)));
        assert!(!face_admits(3.5, 2.0, nan, Some(&near)));
        assert!(!face_admits(nan, 2.0, 1e-6, Some(&near)));
        // A print read back: `f32::MAX` prints `3.4028235e38`, past it as
        // `f64` — inside `f32`'s own rounding of a values' end at `MAX`; a
        // value a unit beyond is not; `f64`'s prints read back exactly.
        let top = FaceValues {
            lo: 3.0e38,
            hi: f64::from(f32::MAX),
            pinf: true,
            ..FaceValues::NONE
        };
        let printed: f64 = format!("{}", f32::MAX).parse().unwrap();
        assert!(printed > f64::from(f32::MAX) && !top.has(printed));
        let f32p = top.printed(2f64.powi(-24), 2f64.powi(-150));
        assert!(face_admits(printed, inf, 0.0, Some(&f32p)));
        assert!(!face_admits(3.4028237e38, inf, 0.0, Some(&f32p)));
        assert!(!face_admits(2.9e38, inf, 0.0, Some(&f32p)));
        assert_eq!(top.printed(0.0, 0.0), top);
        assert_eq!(
            FaceValues::ANY.printed(2f64.powi(-24), 0.0),
            FaceValues::ANY
        );
        let none = FaceValues {
            pinf: true,
            ..FaceValues::NONE
        };
        assert_eq!(none.printed(2f64.powi(-24), 2f64.powi(-150)), none);
        // Every value: a guard over a past value decides the arm.
        for g in [inf, -inf, nan, 1e30, -7.0] {
            assert!(face_admits(g, 1.0, 0.0, Some(&FaceValues::ANY)));
        }
    }

    /// The token round-trips, an empty finite part included.
    #[test]
    fn face_values_token_round_trips() {
        for v in [
            FaceValues::ANY,
            FaceValues {
                ninf: true,
                nan: true,
                ..FaceValues::NONE
            },
            FaceValues {
                lo: -2.59e38,
                hi: 1.5,
                pinf: true,
                ..FaceValues::NONE
            },
            FaceValues::point(0.25),
            FaceValues::NONE,
        ] {
            let t = v.token();
            assert!(!t.contains(char::is_whitespace), "{t}");
            let back = FaceValues::parse(&t).expect(&t);
            assert_eq!(back.token(), t);
            assert_eq!((back.pinf, back.ninf, back.nan), (v.pinf, v.ninf, v.nan));
            assert_eq!(back.finite(), v.finite());
            if v.finite() {
                assert_eq!((back.lo, back.hi), (v.lo, v.hi));
            }
        }
        assert_eq!(
            FaceValues {
                ninf: true,
                nan: true,
                ..FaceValues::NONE
            }
            .token(),
            "inf:-inf:-n"
        );
        assert!(FaceValues::parse("1:2").is_none());
    }
}
