//! host-issue `unit-numbers`: `footprint_plan` reads a whole fold's captured
//! array at its site's affine address (`whole_fold`: `k` cells of its one
//! row, `base + ck·kk`) — the edge a flow unit grows through — and every
//! other capture of the fold whole. Checked on a fixed fold with a base and
//! a stride and on the generated step loops (`testgen::TripUnitProg`): for
//! every whole fold, its read edge is the site's, its rectangle the cells
//! the fold walks; a fold that is no whole-fold site keeps `Whole`.

use mapal_ir::{CategoryIr, Operation, Reach, Tap};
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

/// Every whole fold of the entry: its site's read slot, its edge on that
/// slot (no seen-through law) and the other capture slots' edges.
fn check(ir: &CategoryIr, src: &str) -> usize {
    let f = ir.entry();
    let fp = ir.footprint_plan(f);
    let wholes = ir.whole_fold(f);
    let mut n = 0;
    for m in ir.topo_order(f) {
        let Some(Operation::Fold { captures, .. }) = ir.morphism(m).map(|x| x.op.clone()) else {
            continue;
        };
        // (slot, reach, the producer's length)
        let len = |o: mapal_ir::ObjectId| match ir.object(o).map(|x| &x.ty) {
            Some(mapal_ir::Ty::Array { size, .. }) => *size,
            _ => 0,
        };
        let edges: Vec<(u32, Reach, u64)> = fp
            .of(m)
            .iter()
            .filter(|e| e.law.is_none() && e.slot < captures)
            .map(|e| (e.slot, e.reach.clone(), len(e.producer)))
            .collect();
        match wholes.get(m) {
            Some(w) => {
                n += 1;
                let want = Reach::Affine {
                    w: 1,
                    base: w.a.base,
                    cq: 0,
                    cr: 0,
                    taps: vec![Tap {
                        coef: w.a.ck,
                        ext: w.k,
                    }],
                };
                for (slot, reach, pw) in &edges {
                    match *slot == w.a.slot {
                        // A producer whose element is a closed form of its
                        // index is read as its law (no bytes).
                        true if *reach == Reach::Law => {}
                        true => {
                            assert_eq!(reach, &want, "{src}");
                            let hi = w.a.base + w.a.ck * (w.k - 1) + 1;
                            let rect = reach.rect(*pw, 0..1, 0..1).expect("a rectangle");
                            assert_eq!(rect, [0..1, w.a.base..hi], "{src}");
                        }
                        false => assert!(matches!(reach, Reach::Whole | Reach::Law), "{src}"),
                    }
                }
                assert!(edges.iter().any(|(s, _, _)| *s == w.a.slot), "{src}");
            }
            None => assert!(
                edges
                    .iter()
                    .all(|(_, r, _)| matches!(r, Reach::Whole | Reach::Law)),
                "{src}"
            ),
        }
    }
    n
}

#[test]
fn whole_fold_reads_its_affine_cells() {
    let src = "fn main() {
    64 -> iota -> i;
    (0.0, 64) -> fill -> a0;
    mut a: [f32; 64] <- a0;
    mut n: i32 <- 0;
    loop {
        (n < 3) -> {
            -true-> {
                i -> map {
                    t -> (t * 7 + n) % 11 -> widen<f32> -> v;
                    a[t] + v
                } -> a;
                n + 1 -> n;
                -> loop;
            }
            -false-> a -> b;
        }
    }
    10 -> iota -> k;
    (0.0, k) -> fold {
        acc, q -> acc + b[q * 3 + 5]
    } -> s;
    (0.0, k) -> fold {
        acc, q -> acc + b[q] * b[q + 1]
    } -> d;
    s -> println;
    d -> println;
}
";
    let ir = lower(src);
    assert_eq!(
        check(&ir, src),
        1,
        "the strided fold is a site, the product not"
    );
}

#[test]
fn whole_folds_of_generated_step_loops() {
    let mut runner = TestRunner::deterministic();
    let mut n = 0;
    for _ in 0..32 {
        let p = testgen::trip_unit_strategy()
            .new_tree(&mut runner)
            .unwrap()
            .current();
        let src = p.src();
        // The trip's folds live in the entry (`main`'s loop).
        n += check(&lower(&src), &src);
    }
    assert!(n >= 64, "two whole folds a program: {n}");
}
