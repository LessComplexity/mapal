//! `footprint_plan`'s `Edge::distinct` (`Reach::distinct`): the producer
//! elements a consumer's cells reach through one read edge — the working set
//! a backend sets against a cache (ADR-0054's placement descriptor) — on
//! generated programs: device chains (maps, cells, tile sites, moves, row
//! and whole folds), window programs (FIRs with strides and dilations, 2-D
//! convolutions, epilogues) and step loops. Each edge against its addresses
//! enumerated cell by cell and tap by tap:
//! - never under the elements those addresses name (an upper bound), never
//!   over the producer's length nor the addresses' hull (the bound the
//!   backend took before this query);
//! - equal to them where the coordinates are exact (`distinct_of`) and the
//!   rows are whole;
//! - a range its length, a law none, an unproven read the producer whole.

use std::collections::HashSet;

use mapal_ir::{CategoryIr, Operation, Reach, ReadCoord, Ty, distinct_of};
use proptest::strategy::{Strategy, ValueTree};
use proptest::test_runner::TestRunner;

#[path = "testgen/mod.rs"]
mod testgen;

fn lower(src: &str) -> CategoryIr {
    let po = mapal_syntax::parse(src);
    assert!(po.diagnostics.is_empty(), "{:?}\n{src}", po.diagnostics);
    let ir = mapal_lower::lower(src, &po.program).expect("lowers");
    mapal_rewrite::rewrite(ir).ir
}

/// The edges checked: affine ones enumerated, those equal to the
/// enumeration, those under the hull, those skipped as too large.
#[derive(Default, Debug)]
struct Census {
    affine: usize,
    exact: usize,
    under_hull: usize,
    skipped: usize,
    other: usize,
}

const MAX_POINTS: u64 = 1 << 21;

fn check(ir: &CategoryIr, src: &str, c: &mut Census) {
    let len = |o: mapal_ir::ObjectId| match ir.object(o).map(|x| &x.ty) {
        Some(Ty::Array { size, .. }) => *size,
        _ => 0,
    };
    for (f, _) in ir.funcs() {
        let fp = ir.footprint_plan(f);
        for (m, edges) in fp.edges.iter() {
            let morph = ir.morphism(m).expect("a consumer");
            let n = match morph.op {
                Operation::Map { .. } => len(morph.target),
                _ => 1,
            };
            for e in edges {
                let pl = len(e.producer);
                let d = e.distinct;
                assert_eq!(d, e.reach.distinct(n, pl), "stored = the query\n{src}");
                assert!(d <= pl, "{d} past the producer's {pl}: {e:?}\n{src}");
                let Reach::Affine {
                    w,
                    base,
                    cq,
                    cr,
                    taps,
                } = &e.reach
                else {
                    let want = match &e.reach {
                        Reach::Whole => pl,
                        Reach::Law => 0,
                        Reach::Range { lo, hi } => hi.saturating_sub(*lo).min(pl),
                        Reach::Affine { .. } => unreachable!(),
                    };
                    assert_eq!(d, want, "{e:?}\n{src}");
                    c.other += 1;
                    continue;
                };
                if n == 0 {
                    assert_eq!(d, 0);
                    continue;
                }
                let w = (*w).clamp(1, n);
                let rows = n.div_ceil(w);
                let hull = taps
                    .iter()
                    .fold(cq * (rows - 1) + cr * (w - 1) + 1, |h, t| {
                        h + t.coef * t.ext.saturating_sub(1)
                    });
                assert!(d <= hull.min(pl), "{d} over the hull {hull}: {e:?}\n{src}");
                c.under_hull += usize::from(d < hull.min(pl));
                let points = taps.iter().fold(n, |p, t| p.saturating_mul(t.ext));
                if points > MAX_POINTS {
                    c.skipped += 1;
                    continue;
                }
                // Every address, cell by cell and tap by tap.
                let mut seen: HashSet<u64> = HashSet::new();
                for t in 0..n {
                    let at = base + cq * (t / w) + cr * (t % w);
                    let mut addrs = vec![at];
                    for tap in taps {
                        addrs = addrs
                            .iter()
                            .flat_map(|&a| (0..tap.ext).map(move |k| a + tap.coef * k))
                            .collect();
                    }
                    seen.extend(addrs);
                }
                let brute = (seen.len() as u64).min(pl);
                assert!(brute <= d, "{brute} addresses, {d} counted: {e:?}\n{src}");
                let coords: Vec<ReadCoord> = [
                    ReadCoord {
                        coef: *cq,
                        count: rows,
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
                if distinct_of(&coords).exact && n.is_multiple_of(w) {
                    assert_eq!(d, brute, "exact coordinates: {e:?}\n{src}");
                }
                c.affine += 1;
                c.exact += usize::from(d == brute);
            }
        }
    }
}

#[test]
fn distinct_elements_of_generated_footprints() {
    let mut runner = TestRunner::deterministic();
    let mut c = Census::default();
    let chains = testgen::chain_strategy();
    for _ in 0..48 {
        let src = chains.new_tree(&mut runner).unwrap().current().source();
        check(&lower(&src), &src, &mut c);
    }
    let windows = testgen::window_prog_strategy();
    for _ in 0..64 {
        let src = windows.new_tree(&mut runner).unwrap().current().src();
        check(&lower(&src), &src, &mut c);
    }
    let trips = testgen::trip_unit_strategy();
    for _ in 0..16 {
        let src = trips.new_tree(&mut runner).unwrap().current().src();
        check(&lower(&src), &src, &mut c);
    }
    eprintln!("footprint_distinct: {c:?}");
    // Windows and strided reads under their hull; most edges counted exactly.
    assert!(
        c.affine >= 200 && c.exact * 10 >= c.affine * 9 && c.under_hull > 0 && c.other > 0,
        "{c:?}"
    );
}

/// A FIR's 64 taps over `x`: its run once (`n + 63`), not `64·n`; a stride-3
/// read of two taps: its points (`2n`), not its hull (`3n − 1`); a 3×3
/// convolution over a 1026-wide image: the image (1026²).
#[test]
fn windows_strides_and_convolutions() {
    let tap = |coef, ext| mapal_ir::Tap { coef, ext };
    let fir = Reach::Affine {
        w: 1,
        base: 0,
        cq: 1,
        cr: 0,
        taps: vec![tap(1, 64)],
    };
    assert_eq!(fir.distinct(1 << 20, (1 << 20) + 63), (1 << 20) + 63);
    let strided = Reach::Affine {
        w: 1,
        base: 0,
        cq: 3,
        cr: 0,
        taps: vec![tap(1, 2)],
    };
    assert_eq!(strided.distinct(1000, 4000), 2000);
    let conv = Reach::Affine {
        w: 1024,
        base: 0,
        cq: 1026,
        cr: 1,
        taps: vec![tap(1026, 3), tap(1, 3)],
    };
    assert_eq!(conv.distinct(1 << 20, 1026 * 1026), 1026 * 1026);
    assert_eq!(Reach::Law.distinct(64, 64), 0);
    assert_eq!(Reach::Whole.distinct(64, 100), 100);
    assert_eq!(Reach::Range { lo: 4, hi: 20 }.distinct(64, 100), 16);
}
