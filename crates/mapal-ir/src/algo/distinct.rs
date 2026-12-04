//! **The distinct elements an operand reads** (window-tiles; mojo-gaps root
//! cause 2): a [`TileSite`] operand's address as independent coordinates over
//! a block of the site's iteration space `(I, Lane, K)` — plain affine terms,
//! a window's `k÷div` / `k%div` taps ([`TileKSplit`]) and a mixed-radix
//! site's digits ([`RadixTile`], batch digits included) — and the number of
//! distinct elements those coordinates reach.
//!
//! [`TileRead::tensor_form`] refuses exactly the reads this answers: two
//! coordinates at strides that overlap (a FIR's `s[t + k]`: the lane and the
//! fold axis step the same element; a convolution's `img[(i + k÷5)·w + j +
//! k%5]`: rows with tap rows, lanes with tap columns). Their union is a run,
//! not a product, and pricing a window as `k·c` elements charges the FIR's
//! 16 MiB signal as 256 MiB (`site_ns` 320.7 µs priced, 38.4 measured) while a
//! convolution's 16.8 MB image prices as 205 KB. A mixed-radix site's batched
//! operand (a KV cache read per head group) is the opposite error: `k·c`
//! counts one panel of its 256.
//!
//! Geometry only (ADR-0032): no line size, no cache — a backend joins the
//! count with its machine facts. A pure function of the site the tile plans
//! store on the graph: no walk, nothing recomputed per caller beyond the
//! arithmetic of its own coordinates.

use super::*;

/// Which operand of a [`TileSite`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileOperand {
    A,
    B,
}

/// One coordinate of an address: `coef · n` for `n ∈ [0, count)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReadCoord {
    pub coef: u64,
    pub count: u64,
}

/// The distinct elements a set of [`ReadCoord`]s reaches ([`distinct_of`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DistinctElems {
    /// The distinct addresses: exact where `exact`, else an upper bound
    /// (the product of the counts, or the span's lattice points).
    pub elems: u64,
    /// `elems` is exact: after merging the coordinates that overlap into
    /// runs, no two points of the remaining ones address one element.
    pub exact: bool,
    /// The highest address less the lowest, plus one.
    pub span: u64,
}

/// How a read's addresses move when the output row index advances by one
/// (plan-s31-deduced-blocking item 3, moved here from the backend's
/// `reuse::i_reuse` so no backend re-derives it): `ci == 0` (matmul's `b`)
/// and `ci == cq` (a convolution's image) are one predicate at `q = 0` and
/// `q = 1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowReuse {
    /// `ci == 0`: the addresses do not move — one fetch serves every row.
    /// Vacuous on a one-row site (callers gate on `rows > 1`).
    Invariant,
    /// The read slides by `q` whole tap rows a row: row `i + 1`'s tap
    /// `(kq − q, kr)` addresses what row `i`'s tap `(kq, kr)` did.
    Sliding { q: u64 },
    /// Adjacent rows share nothing.
    None,
}

/// **The distinct values of `Σ coef·n_j`, `n_j ∈ [0, count_j)`.** Coordinates
/// at one stride, or at a stride a multiple of another's within its run, merge
/// into one run (`(c, a) + (c·m, b) = (c, a + m·(b − 1))` where `m ≤ a`: the
/// window's union); what is left is exact when each stride clears the reach of
/// the ones below it (a mixed radix), else bounded by the product and by the
/// span's lattice points at the strides' common divisor.
pub fn distinct_of(coords: &[ReadCoord]) -> DistinctElems {
    if coords.iter().any(|c| c.count == 0) {
        return DistinctElems {
            elems: 0,
            exact: true,
            span: 0,
        };
    }
    let mut cs: Vec<ReadCoord> = coords
        .iter()
        .copied()
        .filter(|c| c.coef > 0 && c.count > 1)
        .collect();
    let span = cs
        .iter()
        .map(|c| c.coef.saturating_mul(c.count - 1))
        .fold(0u64, u64::saturating_add)
        .saturating_add(1);
    'merge: loop {
        cs.sort_by_key(|c| (c.coef, c.count));
        for i in 0..cs.len() {
            for j in i + 1..cs.len() {
                let (a, b) = (cs[i], cs[j]);
                if b.coef.is_multiple_of(a.coef) && b.coef / a.coef <= a.count {
                    let m = b.coef / a.coef;
                    cs[i] = ReadCoord {
                        coef: a.coef,
                        count: a.count.saturating_add(m.saturating_mul(b.count - 1)),
                    };
                    cs.remove(j);
                    continue 'merge;
                }
            }
        }
        break;
    }
    let mut reach = 0u64;
    let mut exact = true;
    for c in &cs {
        exact &= c.coef > reach;
        reach = reach.saturating_add(c.coef.saturating_mul(c.count - 1));
    }
    let prod = cs.iter().map(|c| c.count).fold(1u64, u64::saturating_mul);
    let elems = match exact {
        true => prod,
        false => {
            let g = cs.iter().map(|c| c.coef).fold(0, gcd).max(1);
            prod.min((span - 1) / g + 1)
        }
    };
    DistinctElems { elems, exact, span }
}

impl Reach {
    /// **The distinct producer elements cells `t ∈ [0, n)` reach** through
    /// this read, of a producer of `len` elements: an affine reach's
    /// coordinates — `cq` over its `⌈n / w⌉` rows, `cr` over `min(w, n)`
    /// lanes, each tap's `coef` over its `ext` — through [`distinct_of`] (a
    /// window's run once, not its taps; a strided read its points, not its
    /// hull); a range its length; a law none; an unproven read the producer
    /// whole. At most `len`; exact where `distinct_of` is and `w` divides
    /// `n`, else an upper bound.
    pub fn distinct(&self, n: u64, len: u64) -> u64 {
        match self {
            Reach::Whole => len,
            Reach::Law => 0,
            Reach::Range { lo, hi } => hi.saturating_sub(*lo).min(len),
            Reach::Affine {
                w, cq, cr, taps, ..
            } => {
                if n == 0 {
                    return 0;
                }
                let w = (*w).clamp(1, n);
                let coords: Vec<ReadCoord> = [
                    ReadCoord {
                        coef: *cq,
                        count: n.div_ceil(w),
                    },
                    ReadCoord {
                        coef: *cr,
                        count: w,
                    },
                ]
                .into_iter()
                .chain(taps.iter().map(|t| ReadCoord {
                    coef: t.coef,
                    count: t.ext,
                }))
                .collect();
                distinct_of(&coords).elems.min(len)
            }
        }
    }
}

fn gcd(a: u64, b: u64) -> u64 {
    match b {
        0 => a,
        _ => gcd(b, a % b),
    }
}

/// The values of digit `(x ÷ stride) % radix` over an aligned block of `side`
/// consecutive `x` (its origin a multiple of `side`): a run `[0, count)` and
/// whether it is that run exactly (`false`: a bound — the block crosses a
/// digit boundary unaligned, or wraps a radix it does not divide).
fn digit_count(stride: u64, radix: u64, side: u64) -> (u64, bool) {
    let (stride, radix) = (stride.max(1), radix.max(1));
    if side <= stride {
        return match stride.is_multiple_of(side) {
            true => (1, true),
            false => (2.min(radix), false),
        };
    }
    let q = side.div_ceil(stride);
    let aligned = side.is_multiple_of(stride);
    match q >= radix {
        true => (radix, aligned),
        false => (q, aligned && radix.is_multiple_of(q)),
    }
}

impl TileRead {
    /// The element index the read addresses at `(i, lane, k)` of a plain
    /// affine (or `k`-split) read — the definition kernels and tests share.
    /// A mixed-radix read's address is its [`RadixAddr::at`].
    pub fn at(&self, i: u64, lane: u64, k: u64) -> u64 {
        let taps = match self.ksplit {
            Some(s) => s.cq * (k / s.div) + s.cr * (k % s.div),
            None => 0,
        };
        self.base + self.ci * i + self.clane * lane + self.ck * k + taps
    }
}

impl TileSite {
    /// The read of operand `op`.
    pub fn read(&self, op: TileOperand) -> &TileRead {
        match op {
            TileOperand::A => &self.a,
            TileOperand::B => &self.b,
        }
    }

    /// **TileOperand `op`'s address over a block** `block = [rows, lanes, k]`
    /// of the iteration space (each side at most its axis's extent, the
    /// block's origin a multiple of its sides) as independent coordinates,
    /// and whether each is its run exactly ([`digit_count`]). A mixed-radix
    /// operand ([`RadixTile`]) is its digits — the batch digits both
    /// operands read included; a captured number's terms (`ua` / `ub`) are
    /// one value a launch and no coordinate.
    pub fn coords(&self, op: TileOperand, block: [u64; 3]) -> (Vec<ReadCoord>, bool) {
        let [bi, bl, bk] = [
            block[0].min(self.rows),
            block[1].min(self.c),
            block[2].min(self.k),
        ];
        let rx = self.radix.as_deref().and_then(|r| match op {
            TileOperand::A => r.a.as_ref(),
            TileOperand::B => r.b.as_ref(),
        });
        let mut exact = true;
        let mut out = Vec::new();
        if let Some(r) = rx {
            for (ds, side) in [(&r.i, bi), (&r.lane, bl), (&r.k, bk)] {
                for d in ds {
                    let (count, ok) = digit_count(d.stride, d.radix, side);
                    exact &= ok;
                    out.push(ReadCoord {
                        coef: d.coef,
                        count,
                    });
                }
            }
            return (out, exact);
        }
        let r = self.read(op);
        out.push(ReadCoord {
            coef: r.ci,
            count: bi,
        });
        out.push(ReadCoord {
            coef: r.clane,
            count: bl,
        });
        match r.ksplit {
            Some(s) => {
                let (q, ok_q) = digit_count(s.div, self.k / s.div.max(1), bk);
                let (m, ok_m) = digit_count(1, s.div, bk);
                exact &= ok_q && ok_m;
                out.push(ReadCoord {
                    coef: s.cq + r.ck * s.div,
                    count: q,
                });
                out.push(ReadCoord {
                    coef: s.cr + r.ck,
                    count: m,
                });
            }
            None => out.push(ReadCoord {
                coef: r.ck,
                count: bk,
            }),
        }
        (out, exact)
    }

    /// **The distinct elements operand `op` reads over a block** of the
    /// iteration space ([`Self::coords`], [`distinct_of`]); exact only when
    /// every coordinate is its run and the runs are a mixed radix.
    pub fn distinct(&self, op: TileOperand, block: [u64; 3]) -> DistinctElems {
        let (cs, runs) = self.coords(op, block);
        let d = distinct_of(&cs);
        DistinctElems {
            exact: d.exact && runs,
            ..d
        }
    }

    /// [`Self::distinct`] over the whole iteration space: the operand's
    /// bytes a pass over the site reads at least once (`elems ×` its
    /// element bytes) — the cost model's DRAM floor.
    pub fn distinct_whole(&self, op: TileOperand) -> DistinctElems {
        self.distinct(op, [self.rows, self.c, self.k])
    }

    /// **The operand's axes overlap** (a window): over the whole space its
    /// distinct elements are fewer than its coordinates' product — two of
    /// them step the same elements (`s[t + k]`, a convolution's rows and tap
    /// rows). A broadcast axis (stride 0) or a dense tensor is no overlap.
    pub fn overlaps(&self, op: TileOperand) -> bool {
        let (cs, _) = self.coords(op, [self.rows, self.c, self.k]);
        let prod = cs
            .iter()
            .filter(|c| c.coef > 0)
            .map(|c| c.count)
            .fold(1u64, u64::saturating_mul);
        distinct_of(&cs).elems < prod
    }

    /// The extent of `op`'s `k÷div` (tap-row) axis, when it has one.
    fn tap_rows(&self, op: TileOperand) -> Option<u64> {
        let ks = self.read(op).ksplit.as_ref()?;
        (ks.div != 0).then(|| self.k / ks.div)
    }

    /// **[`RowReuse`]: how operand `op`'s addresses move a row** — total:
    /// a read that shares nothing between rows is [`RowReuse::None`].
    pub fn row_reuse(&self, op: TileOperand) -> RowReuse {
        let read = self.read(op);
        if read.ci == 0 {
            return RowReuse::Invariant;
        }
        let (Some(ks), Some(rows)) = (read.ksplit.as_ref(), self.tap_rows(op)) else {
            return RowReuse::None;
        };
        // The row step a whole number of tap rows, and shorter than the
        // window: otherwise consecutive rows address disjoint tap rows.
        if ks.cq == 0 || !read.ci.is_multiple_of(ks.cq) {
            return RowReuse::None;
        }
        let q = read.ci / ks.cq;
        match q == 0 || q >= rows {
            true => RowReuse::None,
            false => RowReuse::Sliding { q },
        }
    }

    /// The distinct tap rows a `ti`-row block fetches for operand `op` —
    /// the reuse factor's denominator: `Invariant → 1`, `Sliding{q} →
    /// (ti − 1)·q + tap_rows` (the row coordinates' run, [`distinct_of`]),
    /// `None → ti`.
    pub fn sliding_runs(&self, op: TileOperand, ti: u64) -> u64 {
        match self.row_reuse(op) {
            RowReuse::Invariant => 1,
            RowReuse::Sliding { q } => {
                let rows = self.tap_rows(op).expect("Sliding implies a tap axis");
                (ti - 1) * q + rows
            }
            RowReuse::None => ti,
        }
    }
}
