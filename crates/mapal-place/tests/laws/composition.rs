//! Law 2, composition: the map of `g o f` from the maps of `f` and `g`.

use mapal_place::map::{Flow, check};
use mapal_place::*;
use proptest::prelude::*;

use crate::common::{Hits, law14, mixed, run};
use crate::common::{Opts, move_ticks, place, place_with};
use crate::exec::{Fun, Prog, eval, execute};
use crate::flows::{compose, link_of, pairs, progs};

const FLOOR: usize = 50;

fn opts(seed: u64, export: bool) -> Opts {
    Opts {
        seed,
        one_worker: false,
        export_outputs: export,
    }
}

static COMPOSED: Hits = Hits::new("a composition that exists");
static GLUED: Hits = Hits::new("a composition with glue moves");
static LINKED: Hits = Hits::new("a composition with a link");

#[test]
fn then_is_a_map_of_the_composition() {
    run(
        (mixed(), pairs(2), any::<u64>(), any::<bool>()),
        |(m, (f, g, link), seed, export)| {
            let mf = place_with(&f.flow, &m, opts(seed, export));
            let mg = place(&g.flow, &m, seed ^ 0xAB);
            let Some(h) = mf.then(&f.flow, &mg, &g.flow, &link, &m, &move_ticks) else {
                return Ok(());
            };
            COMPOSED.hit();
            if !link.is_empty() {
                LINKED.hit();
            }
            let fg = compose(&f, &g, &link);
            prop_assert_eq!(fg.flow.check(), Ok(()));
            let vs = check(&fg.flow, &m, &h);
            // No law-1 violation (laws 4 and 5 are not claimed).
            let paths: Vec<_> = vs
                .iter()
                .filter(|v| v.law() == Some(Law::Paths) || v.law().is_none())
                .collect();
            prop_assert!(paths.is_empty(), "{paths:?}");
            // The span.
            let glue_moves = &h.moves[mf.moves.len()..h.moves.len() - mg.moves.len()];
            let glue = glue_moves
                .iter()
                .map(|x| x.end)
                .max()
                .map_or(0, |e| e - mf.span());
            if !glue_moves.is_empty() {
                GLUED.hit();
            }
            prop_assert_eq!(h.span(), mf.span() + glue + mg.span());
            // The run computes the composition.
            prop_assert_eq!(execute(&fg, &m, &h), Ok(eval(&fg)));
            Ok(())
        },
    );
    COMPOSED.floor(FLOOR);
    LINKED.floor(FLOOR);
    GLUED.floor(10);
}

static CHAINS: Hits = Hits::new("a chain of three that composes");

#[test]
fn then_is_associative_and_the_empty_map_is_its_identity() {
    run(
        (
            mixed(),
            progs(),
            pairs(2),
            prop::collection::vec(any::<u32>(), 8),
            any::<u64>(),
            any::<bool>(),
        ),
        |(m, a, (b, c, l2), pick, seed, export)| {
            // a -> b over l1, b -> c over l2 (ids of b).
            let l1 = link_of(&a.flow, &b.flow, 2, &pick);
            // Links out of b must read b's own results, which l1 does not
            // have as inputs; keep only links whose source b produces.
            let l2: Vec<(usize, usize)> = l2
                .into_iter()
                .filter(|&(vb, _)| b.flow.producer(vb).is_some())
                .collect();
            let (ma, mb, mc) = (
                place_with(&a.flow, &m, opts(seed, export)),
                place_with(&b.flow, &m, opts(seed ^ 1, export)),
                place(&c.flow, &m, seed ^ 2),
            );
            let ab = a.flow.then(&b.flow, &l1);
            let at = a.flow.then_ids(&b.flow, &l1);
            let l2_in_ab: Vec<(usize, usize)> = l2.iter().map(|&(vb, vc)| (at[vb], vc)).collect();
            let left = ma
                .then(&a.flow, &mb, &b.flow, &l1, &m, &move_ticks)
                .and_then(|mab| mab.then(&ab, &mc, &c.flow, &l2_in_ab, &m, &move_ticks));
            let right = mb
                .then(&b.flow, &mc, &c.flow, &l2, &m, &move_ticks)
                .and_then(|mbc| {
                    ma.then(
                        &a.flow,
                        &mbc,
                        &b.flow.then(&c.flow, &l2),
                        &l1,
                        &m,
                        &move_ticks,
                    )
                });
            prop_assert_eq!(left.is_some(), right.is_some());
            if let (Some(left), Some(right)) = (left, right) {
                CHAINS.hit();
                prop_assert_eq!(left, right);
            }
            // The identity.
            let e = Map::empty();
            let none = Flow::default();
            prop_assert_eq!(
                e.then(&none, &ma, &a.flow, &[], &m, &move_ticks),
                Some(ma.clone())
            );
            prop_assert_eq!(
                ma.then(&a.flow, &e, &none, &[], &m, &move_ticks),
                Some(ma.clone())
            );
            Ok(())
        },
    );
    CHAINS.floor(FLOOR);
}

static PREFIXES: Hits = Hits::new("a proper prefix restricted");

#[test]
fn restrict_keeps_laws_1_and_4_and_the_values() {
    run(
        (mixed(), progs(), any::<u64>(), any::<u8>()),
        |(m, p, seed, cut)| {
            let map = place(&p.flow, &m, seed);
            let n = p.flow.ops.len();
            // Operations read only earlier results: every prefix is closed.
            let keep: Vec<usize> = (0..=(cut as usize % n)).collect();
            let (sub, sm) = map.restrict(&p.flow, &keep);
            prop_assert_eq!(sub.check(), Ok(()));
            if keep.len() < n {
                PREFIXES.hit();
            }
            let vs = check(&sub, &m, &sm);
            prop_assert_eq!(law14(&vs), Vec::<&Violation>::new());
            // The sub-program: the kept operations and the values they touch.
            let mut vals: Vec<usize> = keep
                .iter()
                .flat_map(|&o| {
                    p.flow.ops[o]
                        .reads
                        .iter()
                        .chain(&p.flow.ops[o].writes)
                        .copied()
                })
                .collect();
            vals.sort_unstable();
            vals.dedup();
            let sp = Prog {
                flow: sub,
                funs: keep
                    .iter()
                    .map(|&o| p.funs[o].clone())
                    .collect::<Vec<Fun>>(),
                names: vals.iter().map(|&v| p.names[v]).collect(),
            };
            prop_assert_eq!(execute(&sp, &m, &sm), Ok(eval(&sp)));
            Ok(())
        },
    );
    PREFIXES.floor(FLOOR);
}
