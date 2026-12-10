//! ADR-0055 D5.3 tests: `Renaming` / `Site::alias_ab` (D1), early-hop stop (D2),
//! constructive `Map::tighten` (D3), `eval_map` & `place_best` (D4),
//! `PeriodicMap` & `schedule_to_map` (D5).

use mapal_place::map::{Flow, check};
use mapal_place::*;
use proptest::prelude::*;

use crate::common::{law14, mixed, move_ticks, place, run};
use crate::flows::{pairs, progs};
use crate::r#gen::{ROOT, hand};
use crate::toy;

fn root() -> PlaceAt {
    PlaceAt {
        place: ROOT,
        index: 0,
    }
}

fn x(i: u64) -> ExecAt {
    ExecAt { level: 1, index: i }
}

// ---- D1: Renaming (`PMap.rename_valid`) & `Site::alias_ab` ------------------

#[test]
fn renaming_merges_inputs_keeping_validity_and_halving_room() {
    // Two 10-byte inputs merged into one 10-byte input (e.g. `A · Aᵀ`):
    // before merge, peak occupancy at `root` is 20 B; after merge, it is 10 B,
    // fitting a machine with room 15 B that rejected the unmerged flow!
    let m_big = hand(1, 30, 10);
    let m_tight = hand(1, 15, 10);
    let f = Flow {
        values: vec![
            FlowValue { bytes: 10 },
            FlowValue { bytes: 10 },
            FlowValue { bytes: 5 },
        ],
        ops: vec![FlowOp {
            reads: vec![0, 1],
            writes: vec![2],
            work: 4,
        }],
    };
    let ends = Ends::at(&f, root());
    let map = mapal_place::place(&f, &m_big, &ends, &UnitClock, 0).unwrap();
    // Unmerged fails `(C1)` on `m_tight` (20 > 15).
    assert!(check(&f, &m_tight, &map).iter().any(|v| matches!(
        v,
        Violation::Over {
            bytes: 20,
            room: 15,
            ..
        }
    )));
    // Merge inputs 0 and 1 -> id 0; output 2 -> id 1.
    let ren = Renaming { map: vec![0, 0, 1] };
    assert!(ren.is_merge(&f));
    let f_merged = f.rename(&ren).expect("valid merge");
    let m_merged = map.rename(&f, &ren).expect("valid map merge");
    assert_eq!(
        law14(&check(&f_merged, &m_tight, &m_merged)),
        Vec::<&Violation>::new()
    );

    // Merging a written value with an input must be rejected (breaks F1).
    let bad = Renaming { map: vec![0, 1, 0] };
    assert!(!bad.is_merge(&f));
    assert_eq!(f.rename(&bad), None);
}

#[test]
fn site_alias_ab_reduces_working_set_and_preserves_floor_admissibility() {
    let m = toy::machine(&[1.0; 9]);
    let s_sep = Site {
        m: 256,
        n: 256,
        k: 256,
        batch: 1,
        ea: 4,
        eb: 4,
        eo: 4,
        epi: 0,
        fold: Fold::Free,
        kcut: true,
        fmts: vec![Fmt::F32],
        warm: [false, false],
        alias_ab: false,
    };
    let s_alias = Site {
        alias_ab: true,
        ..s_sep.clone()
    };
    assert!(s_alias.bytes_once() < s_sep.bytes_once());
    let sched = toy::schedule(4, 4, 8, 8, 8, 2, Traversal::Ordered { h: 1 });
    let decl = toy::declared(&sched);
    let t_sep = evaluate(&m, &s_sep, &sched, &decl, Bound::Value);
    let t_alias = evaluate(&m, &s_alias, &sched, &decl, Bound::Value);
    let f_alias = evaluate_floor(&m, &s_alias, &sched, &decl, Bound::Value);
    assert!(t_alias.dram_bytes <= t_sep.dram_bytes);
    assert!(f_alias.ns <= t_alias.ns * (1.0 + 1e-9));
}

// ---- D2: Earliest-reached-hop stopping --------------------------------------

#[test]
fn place_stops_at_earliest_reached_hop_instead_of_pushing_deeper() {
    // 3-place chain: far (2, unreached) -> root (0, reached, 1 MiB) -> scr (1, reached, 1 KiB).
    // `far` is unreached by core 0; the earliest hop reached by core 0 is `root`.
    // `place` should stop at `root` (1 move) instead of pushing all the way to `scr` (2 moves).
    let mut m = hand(1, 1 << 20, 1 << 10);
    let mut far = m.places[0].clone();
    far.name = "far";
    far.reach.clear();
    far.capacity = Fact::declared(1 << 30, "hand");
    m.places.push(far);
    let a = m.movers[0].clone();
    let b = m.movers[1].clone();
    m.movers.push(Mover {
        name: "far-in",
        from: 2,
        to: ROOT,
        issuer: 0,
        ..a
    });
    m.movers.push(Mover {
        name: "far-out",
        from: ROOT,
        to: 2,
        issuer: 0,
        ..b
    });
    assert_eq!(m.check(), vec![]);
    let far_at = PlaceAt { place: 2, index: 0 };
    let f = Flow {
        values: vec![FlowValue { bytes: 64 }, FlowValue { bytes: 64 }],
        ops: vec![FlowOp {
            reads: vec![0],
            writes: vec![1],
            work: 8,
        }],
    };
    let ends = Ends {
        inputs: vec![far_at],
        results: vec![root()],
    };
    let legacy = place_with(
        &f,
        &m,
        &ends,
        &UnitClock,
        PlaceOpts {
            seed: 0,
            one_worker: false,
            keep_stays: true,
        },
    )
    .unwrap();
    let smart = mapal_place::place(&f, &m, &ends, &UnitClock, 0).unwrap();
    assert_eq!(check(&f, &m, &smart), vec![]);
    assert_eq!(check_ends(&f, &m, &smart, &ends), vec![]);
    // Input moves `far -> root` (1 hop), never needlessly pushing into `scr`!
    let in_moves_smart = smart.moves.iter().filter(|mv| mv.value == 0).count();
    let in_moves_legacy = legacy.moves.iter().filter(|mv| mv.value == 0).count();
    assert_eq!(in_moves_smart, 1, "smart moves: {:?}", smart.moves);
    assert!(in_moves_smart <= in_moves_legacy);
}

// ---- D3: Constructive `Map::tighten` (Lean Proposition 8.1) -----------------

#[test]
fn tighten_restores_law5_after_then_and_restrict_without_growing_dur() {
    run(
        (mixed(), pairs(2), any::<u64>()),
        |(m, (f, g, link), seed)| {
            let mf = place(&f.flow, &m, seed);
            let mg = place(&g.flow, &m, seed ^ 0x55);
            if let Some(h) = mf.then(&f.flow, &mg, &g.flow, &link, &m, &move_ticks) {
                let fg = f.flow.then(&g.flow, &link);
                let orig_vs = check(&fg, &m, &h);
                if law14(&orig_vs).is_empty() {
                    let tight = h.tighten(&fg, &m, CheckMode::Strict);
                    prop_assert_eq!(check(&fg, &m, &tight), vec![]);
                    prop_assert!(tight.dur() <= h.dur());
                    prop_assert_eq!(tight.moves, h.moves);
                }
            }
            // Also tighten a restricted sub-map (which may have `Needless`).
            let n = f.flow.ops.len();
            if n >= 2 {
                let keep: Vec<usize> = (0..n / 2).collect();
                let (sub, sm) = mf.restrict(&f.flow, &keep);
                let tight = sm.tighten(&sub, &m, CheckMode::Strict);
                prop_assert_eq!(check(&sub, &m, &tight), vec![]);
                prop_assert!(tight.dur() <= sm.dur());
            }
            Ok(())
        },
    );
}

// ---- D4: `eval_map` & `place_best` ------------------------------------------

#[test]
fn eval_map_prices_contention_and_soft_cache_misses() {
    // 2-core machine with L1 cache (10 B, backed by 1000 B root).
    let mut m = hand(2, 1000, 10);
    m.places[1].backing = Some(0);
    m.places[1].mgmt = Mgmt::Cache(Box::new(Cache {
        instances: Fact::queried(1),
        map: InstanceMap::One,
        replicate: false,
        line: 4,
        keep: Keep {
            cyclic: Fact::measured(10, "hand"),
            rotated: None,
            strided: None,
            curve: vec![],
        },
        policies: vec![],
    }));
    assert_eq!(m.check(), vec![]);
    let f_fit = Flow {
        values: vec![FlowValue { bytes: 8 }, FlowValue { bytes: 4 }],
        ops: vec![FlowOp {
            reads: vec![0],
            writes: vec![1],
            work: 4,
        }],
    };
    let f_over = Flow {
        values: vec![FlowValue { bytes: 24 }, FlowValue { bytes: 4 }],
        ops: vec![FlowOp {
            reads: vec![0],
            writes: vec![1],
            work: 4,
        }],
    };
    let mk_map = |p| Map {
        ops: vec![OpAt {
            exec: x(0),
            start: 0,
            end: 1000,
        }],
        stays: vec![
            vec![Stay {
                at: p,
                from: 0,
                to: 1000,
            }],
            vec![Stay {
                at: root(),
                from: 1000,
                to: 1000,
            }],
        ],
        moves: vec![],
    };
    let c_fit = eval_map(
        &f_fit,
        &m,
        &mk_map(PlaceAt { place: 1, index: 0 }),
        Bound::Value,
    );
    let c_over = eval_map(
        &f_over,
        &m,
        &mk_map(PlaceAt { place: 1, index: 0 }),
        Bound::Value,
    );
    assert_eq!(c_fit.cache_miss_bytes, 0);
    assert_eq!(c_over.cache_miss_bytes, 14, "24 B - 10 B room = 14 B miss");
    assert!(c_over.cache_miss_ns > 0.0);
    assert!(c_over.total_ns > c_fit.total_ns);
}

#[test]
fn place_best_is_valid_and_never_worse_than_greedy_seed_zero() {
    run((mixed(), progs()), |(m, p)| {
        let ends = Ends::at(&p.flow, root());
        let greedy = mapal_place::place(&p.flow, &m, &ends, &UnitClock, 0);
        let best = place_best_with(&p.flow, &m, &ends, &UnitClock, Bound::Value, 6);
        if let Some(g) = greedy {
            let (bm, bc) = best.expect("place_best must succeed whenever place succeeds");
            prop_assert_eq!(check(&p.flow, &m, &bm), vec![]);
            prop_assert_eq!(check_ends(&p.flow, &m, &bm, &ends), vec![]);
            let gc = eval_map(&p.flow, &m, &g, Bound::Value);
            prop_assert!(
                bc.total_ns <= gc.total_ns + 1e-9,
                "place_best ({}) worse than greedy ({})",
                bc.total_ns,
                gc.total_ns
            );
        }
        Ok(())
    });
}

// ---- D5: `PeriodicMap` & `schedule_to_map` ----------------------------------

#[test]
fn periodic_map_pipelines_trips_faster_than_sequential_then() {
    // 2-stage loop body on 2 cores:
    // stage 0 on core 0: [0, 5) produces carried `next` (v1, 8 B) and intermediate `t` (v2, 8 B);
    // stage 1 on core 1: [5, 10) reads `t` and produces output `y` (v3, 8 B).
    // Body span = 10, II = 5 (2x throughput!).
    let m = hand(2, 1 << 20, 1 << 10);
    let body = Flow {
        values: vec![
            FlowValue { bytes: 8 }, // 0: carried in
            FlowValue { bytes: 8 }, // 1: carried out (next)
            FlowValue { bytes: 8 }, // 2: stage 0 -> stage 1
            FlowValue { bytes: 8 }, // 3: stage 1 out
        ],
        ops: vec![
            FlowOp {
                reads: vec![0],
                writes: vec![1, 2],
                work: 4,
            },
            FlowOp {
                reads: vec![2],
                writes: vec![3],
                work: 4,
            },
        ],
    };
    let body_map = Map {
        ops: vec![
            OpAt {
                exec: x(0),
                start: 0,
                end: 5,
            },
            OpAt {
                exec: x(1),
                start: 5,
                end: 10,
            },
        ],
        stays: vec![
            vec![Stay {
                at: root(),
                from: 0,
                to: 5,
            }],
            vec![Stay {
                at: root(),
                from: 5,
                to: 5,
            }],
            vec![Stay {
                at: root(),
                from: 5,
                to: 10,
            }],
            vec![Stay {
                at: root(),
                from: 10,
                to: 10,
            }],
        ],
        moves: vec![],
    };
    let pm = PeriodicMap {
        body: body.clone(),
        body_map: body_map.clone(),
        carried: vec![(1, 0)],
        ii: 5,
        depth: 2,
    };
    assert_eq!(pm.check(&m, CheckMode::Strict), vec![]);

    // Unfold 8 trips: span = 7*5 + 10 = 45, strictly less than sequential 8*10 = 80!
    let (uf, um) = pm.unfold(8).expect("unfold 8");
    assert_eq!(law14(&check(&uf, &m, &um)), Vec::<&Violation>::new());
    assert_eq!(um.span(), 45);
    assert_eq!(pm.unfolded_span(8), 45);
    assert!(um.span() < 8 * body_map.span());

    // Compare against sequential `Map::then` 8-trip composition: span = 80.
    let mut seq_f = body.clone();
    let mut seq_m = body_map.clone();
    let mut last_out = 1usize;
    for _ in 1..8 {
        let link = [(last_out, 0)];
        let at = seq_f.then_ids(&body, &link);
        seq_m = seq_m
            .then(&seq_f, &body_map, &body, &link, &m, &move_ticks)
            .unwrap();
        seq_f = seq_f.then(&body, &link);
        last_out = at[1];
    }
    assert_eq!(seq_m.span(), 80);
    assert!(um.span() < seq_m.span());
}

#[test]
fn schedule_to_map_expands_toy_gpu_schedule_validly() {
    let mut m = toy::machine(&[1.0; 9]);
    // Give toy machine backing + mover so `MEM -> L2 -> SMEM` is navigable.
    m.places[toy::L2].backing = Some(toy::MEM);
    m.movers.push(Mover {
        name: "l2_to_smem",
        from: toy::L2,
        to: toy::SMEM,
        issuer: 1,
        kind: MoverKind::Lane {
            bytes: 16,
            asynchronous: true,
        },
        converts: false,
        policies: vec![],
    });
    assert_eq!(m.check(), vec![]);
    let site = Site {
        m: 512,
        n: 512,
        k: 256,
        batch: 1,
        ea: 4,
        eb: 4,
        eo: 4,
        epi: 0,
        fold: Fold::Free,
        kcut: true,
        fmts: vec![Fmt::F32],
        warm: [false, false],
        alias_ab: false,
    };
    let sched = toy::schedule(4, 4, 8, 8, 16, 3, Traversal::Ordered { h: 1 });
    let decl = toy::declared(&sched);
    let exp = schedule_to_map(&m, &site, &sched, &decl, Bound::Value).expect("expanded");
    assert_eq!(exp.flow.check(), Ok(()));
    let vs = check_with(&exp.flow, &m, &exp.map, CheckMode::CacheSoft);
    assert_eq!(law14(&vs), Vec::<&Violation>::new(), "violations: {vs:?}");
    assert_eq!(check_ends(&exp.flow, &m, &exp.map, &exp.ends), vec![]);
    assert!(exp.per_unit >= 1);
    let cost = eval_map(&exp.flow, &m, &exp.map, Bound::Value);
    assert!(cost.total_ns > 0.0 && cost.total_ns.is_finite());
    if let Some(k_loop) = &exp.k_loop {
        assert_eq!(k_loop.check(&m, CheckMode::CacheSoft), vec![]);
        let (_, um) = k_loop.unfold(6).unwrap();
        assert!(um.span() < 6 * k_loop.body_map.span());
    }
}

#[test]
fn place_best_keeping_preserves_carried_next_value_across_small_l1d_for_then() {
    // Regression for CI ubuntu-latest (32 KiB L1D) `map_bridge` failure:
    // value 1 (8 KiB) is a loop-carried `next` state that is also read by op 1,
    // which writes a 32 KiB output (value 2). Without `keep_live = &[1]`,
    // `place_best` frees value 1 from the 32 KiB scratchpad when op 1 runs,
    // letting value 2 occupy it and making `Map::then` reject composition
    // (`8 KiB + 32 KiB > 32 KiB`). Keeping value 1 live through the trip
    // keeps both values compatible at the loop boundary on every L1D size.
    let m = hand(1, 1 << 20, 32 * 1024);
    let body = Flow {
        values: vec![
            FlowValue { bytes: 8 * 1024 },
            FlowValue { bytes: 8 * 1024 },
            FlowValue { bytes: 32 * 1024 },
        ],
        ops: vec![
            FlowOp {
                reads: vec![0],
                writes: vec![1],
                work: 8,
            },
            FlowOp {
                reads: vec![1],
                writes: vec![2],
                work: 8,
            },
        ],
    };
    let ends = Ends::at(&body, root());
    let (map, _) =
        place_best_keeping(&body, &m, &ends, &[(1, root())], Bound::Value).expect("places");
    assert_eq!(law14(&check(&body, &m, &map)), Vec::<&Violation>::new());
    let link = [(1usize, 0usize)];
    let two = map
        .then(&body, &map, &body, &link, &m, &move_ticks)
        .expect("self-composition succeeds with carried value kept live");
    let ff = body.then(&body, &link);
    assert_eq!(law14(&check(&ff, &m, &two)), Vec::<&Violation>::new());
}
