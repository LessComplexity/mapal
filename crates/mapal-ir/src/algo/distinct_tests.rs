//! Tests of the distinct-footprint fact (`TileSite::distinct`, `distinct_of`,
//! `TileSite::row_reuse` / `sliding_runs`, moved from the backend's
//! `reuse::i_reuse`), against brute-force enumeration of the addresses.

use std::collections::BTreeSet;

use super::{
    AxisDigit, RadixAddr, RadixTile, ReadCoord, RowReuse, TileKSplit, TileOperand, TileRead,
    TileSite, distinct_of,
};
use crate::ty::{Ty, Value};

fn read(base: u64, ci: u64, ck: u64, clane: u64, ksplit: Option<TileKSplit>) -> TileRead {
    TileRead {
        slot: 0,
        base,
        ci,
        ck,
        clane,
        ksplit,
        narrow: None,
    }
}

fn site(rows: u64, c: u64, k: u64, a: TileRead, b: TileRead) -> TileSite {
    TileSite {
        rows,
        c,
        k,
        a,
        b,
        seed: Value::F32(0.0),
        elem: Ty::f32(),
        mul_a_first: true,
        add_acc_first: true,
        radix: None,
        tf32: false,
        half: None,
        post: None,
    }
}

fn taps(div: u64, cq: u64) -> Option<TileKSplit> {
    Some(TileKSplit { div, cq, cr: 1 })
}

/// The addresses a block at origin `o` with sides `blk` reads, enumerated.
fn brute(s: &TileSite, op: TileOperand, o: [u64; 3], blk: [u64; 3]) -> BTreeSet<u64> {
    let mut seen = BTreeSet::new();
    let r = s.read(op);
    for i in o[0]..o[0] + blk[0] {
        for l in o[1]..o[1] + blk[1] {
            for k in o[2]..o[2] + blk[2] {
                let x = match s.radix.as_deref().and_then(|x| match op {
                    TileOperand::A => x.a.as_ref(),
                    TileOperand::B => x.b.as_ref(),
                }) {
                    Some(m) => m.at(i, l, k),
                    None => r.at(i, l, k),
                };
                seen.insert(x);
            }
        }
    }
    seen
}

/// The suite's stencils: conv_2048_5's image (`(i + k÷5)·2052 + j + k%5`),
/// fir_4194304_16's signal (`t + k`), the broadcast taps; whole space and a
/// thread's 4 × 4 block.
#[test]
fn stencils_count_their_windows() {
    let conv = site(
        2048,
        2048,
        25,
        read(0, 0, 1, 0, None),
        read(0, 2052, 0, 1, taps(5, 2052)),
    );
    let b = conv.distinct_whole(TileOperand::B);
    assert_eq!((b.elems, b.exact), (2052 * 2052, true));
    assert_eq!(conv.distinct_whole(TileOperand::A).elems, 25);
    let blk = conv.distinct(TileOperand::B, [4, 4, 25]);
    assert_eq!((blk.elems, blk.exact), (64, true));
    assert!(conv.overlaps(TileOperand::B) && !conv.overlaps(TileOperand::A));
    let fir = site(
        1,
        1 << 22,
        16,
        read(0, 0, 1, 0, None),
        read(0, 0, 1, 1, None),
    );
    assert_eq!(fir.distinct_whole(TileOperand::B).elems, (1 << 22) + 15);
    assert_eq!(fir.distinct(TileOperand::B, [1, 8, 16]).elems, 23);
    assert!(fir.overlaps(TileOperand::B));
    // A matmul's operands are dense tensors: no overlap, the product.
    let mm = site(64, 96, 32, read(0, 32, 1, 0, None), read(0, 0, 96, 1, None));
    assert_eq!(mm.distinct_whole(TileOperand::A).elems, 64 * 32);
    assert_eq!(mm.distinct_whole(TileOperand::B).elems, 32 * 96);
    assert_eq!(mm.distinct(TileOperand::B, [8, 16, 32]).elems, 16 * 32);
    assert!(!mm.overlaps(TileOperand::A) && !mm.overlaps(TileOperand::B));
}

/// A mixed-radix batch: scores `s[h][t] = Σ_d q[h·D + d] · K[t·H·D + (h÷G)·D
/// + d]` — `K`'s head digit is a batch digit `k·c` leaves out (one panel of
/// `H`). The fact counts every head's panel.
#[test]
fn radix_batch_digits_count_every_panel() {
    let (hq, g, t, d) = (32u64, 4u64, 1024u64, 64u64);
    let hkv = hq / g;
    let kd = |coef, radix| AxisDigit {
        stride: 1,
        radix,
        coef,
    };
    let b = RadixAddr {
        base: 0,
        i: vec![AxisDigit {
            stride: g,
            radix: hkv,
            coef: d,
        }],
        lane: vec![kd(hkv * d, t)],
        k: vec![kd(1, d)],
    };
    let mut s = site(
        hq,
        t,
        d,
        read(0, d, 1, 0, None),
        read(0, 0, 1, hkv * d, None),
    );
    s.radix = Some(Box::new(RadixTile {
        a: None,
        b: Some(b),
        out: None,
        ua: Vec::new(),
        ub: Vec::new(),
    }));
    let whole = s.distinct_whole(TileOperand::B);
    assert_eq!((whole.elems, whole.exact), (hkv * t * d, true));
    assert_eq!(
        brute(&s, TileOperand::B, [0, 0, 0], [hq, t, d]).len() as u64,
        whole.elems
    );
    // A block of one head group's rows reads one panel.
    assert_eq!(s.distinct(TileOperand::B, [g, t, d]).elems, t * d);
    assert!(t * d < whole.elems, "k·c alone undercounts the batch");
}

/// The moved `i_reuse` oracles: matmul's `b` row-invariant, `a` sharing
/// nothing; conv's image sliding one tap row; an unaligned or oversized
/// slide sharing nothing; a 1-D site vacuously invariant.
#[test]
fn row_reuse_is_the_moved_i_reuse() {
    let mm = site(
        512,
        512,
        512,
        read(0, 512, 1, 0, None),
        read(0, 0, 512, 1, None),
    );
    assert_eq!(mm.row_reuse(TileOperand::B), RowReuse::Invariant);
    assert_eq!(mm.row_reuse(TileOperand::A), RowReuse::None);
    assert_eq!(mm.sliding_runs(TileOperand::B, 4), 1);
    assert_eq!(mm.sliding_runs(TileOperand::A, 4), 4);
    let conv = site(
        16,
        16,
        9,
        read(0, 0, 1, 0, None),
        read(0, 18, 0, 1, taps(3, 18)),
    );
    assert_eq!(conv.row_reuse(TileOperand::B), RowReuse::Sliding { q: 1 });
    assert_eq!(conv.row_reuse(TileOperand::A), RowReuse::Invariant);
    assert_eq!(conv.sliding_runs(TileOperand::B, 1), 3);
    assert_eq!(conv.sliding_runs(TileOperand::B, 4), 6);
    assert_eq!(conv.sliding_runs(TileOperand::B, 12), 14);
    // The row coordinates' run is the same count (`distinct_of`).
    let rows = distinct_of(&[
        ReadCoord { coef: 18, count: 4 },
        ReadCoord { coef: 18, count: 3 },
    ]);
    assert_eq!(rows.elems, 6);
    let skew = site(
        16,
        16,
        9,
        read(0, 0, 1, 0, None),
        read(0, 19, 0, 1, taps(3, 18)),
    );
    assert_eq!(skew.row_reuse(TileOperand::B), RowReuse::None);
    let far = site(
        16,
        16,
        9,
        read(0, 0, 1, 0, None),
        read(0, 54, 0, 1, taps(3, 18)),
    );
    assert_eq!(far.row_reuse(TileOperand::B), RowReuse::None);
    assert_eq!(far.sliding_runs(TileOperand::B, 4), 4);
    let fir = site(1, 64, 4, read(0, 0, 0, 0, None), read(0, 0, 1, 1, None));
    assert_eq!(fir.row_reuse(TileOperand::B), RowReuse::Invariant);
}

/// A small deterministic generator (no draw outside the test).
struct Lcg(u64);
impl Lcg {
    fn next(&mut self, n: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) % n.max(1)
    }
}

/// **Property: over 4000 generated reads and blocks — plain affine and
/// `k`-split windows at strides that overlap, nest or skew — the count is
/// the enumeration's exactly where it says `exact`, never below it, and its
/// span is the addresses' hull.** Every class is reached.
#[test]
fn distinct_matches_enumeration_on_generated_reads() {
    let mut g = Lcg(0x5eed);
    let (mut exact, mut bound, mut windows) = (0, 0, 0);
    for _ in 0..4000 {
        let pick = |g: &mut Lcg, xs: &[u64]| xs[g.next(xs.len() as u64) as usize];
        let rows = pick(&mut g, &[1, 2, 3, 4, 6, 8]);
        let c = pick(&mut g, &[1, 2, 4, 5, 8, 12, 16]);
        let div = pick(&mut g, &[0, 2, 3, 4]);
        let k = match div {
            0 => pick(&mut g, &[1, 2, 3, 5, 8, 16]),
            d => d * pick(&mut g, &[1, 2, 3]),
        };
        let co = |g: &mut Lcg| pick(g, &[0, 0, 1, 1, 2, 3, 4, 5, 8, 16, 17, 32]);
        let ks = (div > 0).then(|| TileKSplit {
            div,
            cq: co(&mut g),
            cr: co(&mut g),
        });
        let ck = if ks.is_some() { 0 } else { co(&mut g) };
        let r = read(g.next(7), co(&mut g), ck, co(&mut g), ks);
        let s = site(rows, c, k, read(0, 0, 1, 0, None), r);
        // A block whose sides divide the extents, at an aligned origin.
        let side = |g: &mut Lcg, n: u64| {
            let ds: Vec<u64> = (1..=n).filter(|d| n.is_multiple_of(*d)).collect();
            ds[g.next(ds.len() as u64) as usize]
        };
        let blk = [side(&mut g, rows), side(&mut g, c), k];
        let o = [
            blk[0] * g.next(rows / blk[0]),
            blk[1] * g.next(c / blk[1]),
            0,
        ];
        let want = brute(&s, TileOperand::B, o, blk);
        let got = s.distinct(TileOperand::B, blk);
        let n = want.len() as u64;
        assert!(got.elems >= n, "{got:?} below {n}: {s:?} {blk:?} at {o:?}");
        let hull = want.last().unwrap() - want.first().unwrap() + 1;
        assert_eq!(got.span, hull, "{s:?} {blk:?}");
        match got.exact {
            true => {
                assert_eq!(got.elems, n, "{s:?} {blk:?} at {o:?}");
                exact += 1;
            }
            false => bound += 1,
        }
        windows += u64::from(s.overlaps(TileOperand::B));
    }
    assert!(
        exact > 1000 && bound > 50 && windows > 500,
        "{exact} {bound} {windows}"
    );
}
