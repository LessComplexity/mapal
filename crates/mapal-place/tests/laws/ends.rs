//! The ends (model section 5): `place` meets the ends it is given, `check_ends`
//! says where a map does not, and `FactClock` reads the machine's own facts.
//! `check_ends` is exercised on mutations of maps and on hand-written ones;
//! the placer is not its oracle.

use mapal_place::map::{Flow, FlowOp, Value, check, check_ends, instance_chain};
use mapal_place::*;
use proptest::prelude::*;

use crate::common::{Hits, mixed, place, root, run};
use crate::flows::progs;
use crate::r#gen::{ROOT, hand};
use crate::toy;

/// A place instance of the machine from a draw: one of the places joined to
/// the root memory both ways with room for every value of the flow (the root
/// memory itself where none is), instance 0; with `any`, any place at all.
fn home(m: &Machine, flow: &Flow, a: u8, any: bool) -> PlaceAt {
    let all: u64 = flow.values.iter().map(|v| v.bytes).sum();
    let joined: Vec<usize> = (0..m.places.len())
        .filter(|&p| {
            p == ROOT
                || (m.room(p) >= all && {
                    let q = PlaceAt { place: p, index: 0 };
                    instance_chain(m, root(), q).is_some() && instance_chain(m, q, root()).is_some()
                })
        })
        .collect();
    let place = if any {
        a as usize % m.places.len()
    } else {
        joined[a as usize % joined.len()]
    };
    PlaceAt { place, index: 0 }
}

static MET: Hits = Hits::new("a flow placed with its ends away from the root memory");
static STAYED: Hits = Hits::new("a flow with a result brought to an end by a move");
static NONE: Hits = Hits::new("a flow no map exists for (inputs or results cannot go there)");

#[test]
fn place_meets_the_ends_on_generated_flows_and_machines() {
    run(
        (
            mixed(),
            progs(),
            any::<u64>(),
            any::<u8>(),
            any::<u8>(),
            any::<bool>(),
        ),
        |(m, p, seed, a, b, any)| {
            // The root memory: always a map.
            let at_root = Ends::at(&p.flow, root());
            let map = place_with_ends(&p.flow, &m, &at_root, seed);
            prop_assert!(map.is_some(), "no map with every end at the root memory");
            let map = map.unwrap();
            prop_assert_eq!(check(&p.flow, &m, &map), vec![]);
            prop_assert_eq!(check_ends(&p.flow, &m, &map, &at_root), vec![]);
            // Elsewhere: a map or none, and a map is a map that meets them.
            let ends = Ends {
                inputs: vec![home(&m, &p.flow, a, any); p.flow.inputs().len()],
                results: vec![home(&m, &p.flow, b, any); p.flow.outputs().len()],
            };
            match place_with_ends(&p.flow, &m, &ends, seed) {
                None => NONE.hit(),
                Some(map) => {
                    prop_assert_eq!(check(&p.flow, &m, &map), vec![]);
                    prop_assert_eq!(check_ends(&p.flow, &m, &map, &ends), vec![]);
                    if home(&m, &p.flow, a, any).place != ROOT
                        || home(&m, &p.flow, b, any).place != ROOT
                    {
                        MET.hit();
                    }
                    if !map.moves.is_empty() {
                        STAYED.hit();
                    }
                }
            }
            Ok(())
        },
    );
    MET.floor(60);
    STAYED.floor(80);
    NONE.floor(1);
}

fn place_with_ends(flow: &Flow, m: &Machine, e: &Ends, seed: u64) -> Option<Map> {
    mapal_place::place(flow, m, e, &UnitClock, seed)
}

static LOST: Hits = Hits::new("a result moved off its end");
static MISPLACED: Hits = Hits::new("an input started elsewhere");
static UNSTAYED: Hits = Hits::new("a result whose stay stops before the map does");
static NOSTAY: Hits = Hits::new("an input with no stay");

/// Another place instance than `q` on `m`.
fn elsewhere(m: &Machine, q: PlaceAt) -> PlaceAt {
    if m.place_instances(q.place) > 1 {
        PlaceAt {
            place: q.place,
            index: (q.index + 1) % m.place_instances(q.place),
        }
    } else {
        PlaceAt {
            place: (q.place + 1) % m.places.len(),
            index: 0,
        }
    }
}

#[test]
fn a_map_off_its_ends_is_misplaced_or_lost() {
    run(
        (mixed(), progs(), any::<u64>(), any::<u8>()),
        |(m, p, seed, pick)| {
            let ends = Ends::at(&p.flow, root());
            let map = place(&p.flow, &m, seed);
            prop_assert_eq!(check_ends(&p.flow, &m, &map, &ends), vec![]);
            let (ins, outs) = (p.flow.inputs(), p.flow.outputs());
            // A result's last stay (the one at its end) moved off it.
            let produced: Vec<usize> = outs
                .iter()
                .copied()
                .filter(|&v| p.flow.producer(v).is_some() && p.flow.values[v].bytes > 0)
                .collect();
            if !produced.is_empty() {
                let v = produced[pick as usize % produced.len()];
                let mut bad = map.clone();
                let last = (0..bad.stays[v].len())
                    .rev()
                    .find(|&k| bad.stays[v][k].at == root())
                    .expect("a result of the root-ended placement stays at the root memory");
                bad.stays[v][last].at = elsewhere(&m, root());
                let vs = check_ends(&p.flow, &m, &bad, &ends);
                prop_assert_eq!(vs, vec![Violation::Lost { value: v }]);
                LOST.hit();
                // Its stay stops before the map ends.
                let mut short = map.clone();
                let span = short.span();
                let k = short.stays[v].iter().position(|s| s.at == root()).unwrap();
                if short.stays[v][k].from < span {
                    short.stays[v][k].to = span - 1;
                    prop_assert_eq!(
                        check_ends(&p.flow, &m, &short, &ends),
                        vec![Violation::Lost { value: v }]
                    );
                    UNSTAYED.hit();
                }
            }
            // An input starts elsewhere; or has no stay at all.
            // (A value of zero bytes has no end to be off.)
            let sized: Vec<usize> = ins
                .iter()
                .copied()
                .filter(|&v| p.flow.values[v].bytes > 0)
                .collect();
            if sized.is_empty() {
                return Ok(());
            }
            let v = sized[pick as usize % sized.len()];
            let mut bad = map.clone();
            let first = bad.stays[v].iter().position(|s| s.from == 0).unwrap();
            bad.stays[v][first].at = elsewhere(&m, root());
            let vs = check_ends(&p.flow, &m, &bad, &ends);
            prop_assert!(vs.contains(&Violation::Misplaced { value: v }), "{vs:?}");
            MISPLACED.hit();
            let mut gone = map.clone();
            gone.stays[v].clear();
            let vs = check_ends(&p.flow, &m, &gone, &ends);
            prop_assert!(vs.contains(&Violation::Misplaced { value: v }), "{vs:?}");
            NOSTAY.hit();
            Ok(())
        },
    );
    LOST.floor(200);
    // 250 before values of zero bytes: a flow whose inputs are all tokens
    // (about 1 in 30) has no input to move; seen 245-251 of 256.
    MISPLACED.floor(230);
    UNSTAYED.floor(80);
    NOSTAY.floor(230);
}

#[test]
fn the_ends_violations_are_law_one() {
    assert_eq!(Violation::Misplaced { value: 0 }.law(), Some(Law::Paths));
    assert_eq!(Violation::Lost { value: 0 }.law(), Some(Law::Paths));
}

fn chain_flow() -> Flow {
    // 0 -> op0 -> 1 -> op1 -> 2; value 3 is read by nobody and written by
    // nobody (both an input and a result).
    let v = |bytes| Value { bytes };
    Flow {
        values: vec![v(16), v(16), v(16), v(8)],
        ops: vec![
            FlowOp {
                reads: vec![0],
                writes: vec![1],
                work: 3,
            },
            FlowOp {
                reads: vec![1],
                writes: vec![2],
                work: 5,
            },
        ],
    }
}

#[test]
fn a_value_that_is_input_and_result_meets_the_input_rule_only() {
    let m = hand(2, 1 << 20, 1 << 10);
    let f = chain_flow();
    assert_eq!(f.inputs(), vec![0, 3]);
    assert_eq!(f.outputs(), vec![2, 3]);
    let ends = Ends::at(&f, root());
    let map = mapal_place::place(&f, &m, &ends, &UnitClock, 0).unwrap();
    assert_eq!(check(&f, &m, &map), vec![]);
    assert_eq!(check_ends(&f, &m, &map, &ends), vec![]);
    // Its result end is somewhere it never is: no violation.
    let mut other = ends.clone();
    other.results[1] = PlaceAt { place: 1, index: 0 };
    assert_eq!(check_ends(&f, &m, &map, &other), vec![]);
    // Its input end is another: misplaced.
    let mut other = ends.clone();
    other.inputs[1] = PlaceAt { place: 1, index: 0 };
    assert_eq!(
        check_ends(&f, &m, &map, &other),
        vec![Violation::Misplaced { value: 3 }]
    );
    // Ends of the wrong length are a shape violation, nothing else.
    let mut short = ends.clone();
    short.results.pop();
    assert!(matches!(
        check_ends(&f, &m, &map, &short).as_slice(),
        [Violation::Shape(_)]
    ));
}

/// The hand machine with a far memory nobody reaches (place 2), joined to the
/// root memory by a mover each way that the root level issues.
fn far_machine() -> (Machine, PlaceAt) {
    let mut m = hand(2, 1 << 20, 1 << 10);
    let mut far = m.places[0].clone();
    far.name = "far";
    far.reach.clear();
    far.capacity = Fact::declared(1 << 30, "hand");
    m.places.push(far);
    let (a, b) = (m.movers[0].clone(), m.movers[1].clone());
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
    (m, PlaceAt { place: 2, index: 0 })
}

#[test]
fn inputs_come_over_the_mover_and_results_go_back_to_a_far_home() {
    let (m, far) = far_machine();
    let f = chain_flow();
    let ends = Ends::at(&f, far);
    for seed in 0..16 {
        let map = mapal_place::place(&f, &m, &ends, &UnitClock, seed).expect("a map");
        assert_eq!(check(&f, &m, &map), vec![], "seed {seed}");
        assert_eq!(check_ends(&f, &m, &map, &ends), vec![], "seed {seed}");
        // The input began far away and was moved off it before the first op.
        assert_eq!(map.stays[0][0].at, far);
        assert_eq!(map.stays[0][0].from, 0);
        let first = map.ops.iter().map(|o| o.start).min().unwrap();
        let out = map
            .moves
            .iter()
            .find(|mv| mv.value == 0 && mv.from == far)
            .expect("the input is moved out of the far memory");
        assert!(out.end <= first);
        // The result went back, after the last operation.
        let last = map.ops.iter().map(|o| o.end).max().unwrap();
        let back = map
            .moves
            .iter()
            .filter(|mv| mv.value == 2 && mv.to == far)
            .collect::<Vec<_>>();
        assert_eq!(back.len(), 1, "one move into the far memory");
        assert!(back[0].start >= last);
        assert_eq!(map.span(), back[0].end);
        // The input nobody reads stays where it began.
        assert!(map.moves.iter().all(|mv| mv.value != 3));
    }
    // Dropping the mover back leaves no way home: no map.
    let mut one_way = m.clone();
    one_way.movers.pop();
    assert_eq!(mapal_place::place(&f, &one_way, &ends, &UnitClock, 0), None);
    // A far home that does not fit the input: no map.
    let mut tiny = m.clone();
    tiny.places[2].capacity = Fact::declared(8, "hand");
    assert_eq!(mapal_place::place(&f, &tiny, &ends, &UnitClock, 0), None);
}

/// Inputs far away behind a one-way mover (far to root), results at the root:
/// the intermediate value cannot go back to the inputs' home, and does not
/// need to. (The first pass of `place` wants that way back; the second does
/// not: a GPU machine's host-to-device link is this shape.)
#[test]
fn an_input_home_nothing_returns_to_is_still_a_map() {
    let (mut m, far) = far_machine();
    m.movers.pop();
    assert_eq!(m.check(), vec![]);
    let f = chain_flow();
    let mut ends = Ends::at(&f, far);
    ends.results = vec![root(); ends.results.len()];
    for seed in 0..16 {
        let map = mapal_place::place(&f, &m, &ends, &UnitClock, seed).expect("a map");
        assert_eq!(check(&f, &m, &map), vec![], "seed {seed}");
        assert_eq!(check_ends(&f, &m, &map, &ends), vec![], "seed {seed}");
    }
}

#[test]
fn an_end_outside_the_machine_is_no_map() {
    let m = hand(2, 1 << 20, 1 << 10);
    let f = chain_flow();
    let mut e = Ends::at(&f, root());
    e.results[0] = PlaceAt { place: 9, index: 0 };
    assert_eq!(mapal_place::place(&f, &m, &e, &UnitClock, 0), None);
    let mut e = Ends::at(&f, root());
    e.inputs[0] = PlaceAt { place: 0, index: 5 };
    assert_eq!(mapal_place::place(&f, &m, &e, &UnitClock, 0), None);
    e.inputs.pop();
    assert_eq!(mapal_place::place(&f, &m, &e, &UnitClock, 0), None);
}

// ---- FactClock on the toy machine ----

fn toy() -> Machine {
    toy::machine(&[1.0; 9])
}

/// The toy with its L2 backed by memory, and a mover of each kind from the
/// L2 to the scratchpad.
fn linked() -> Machine {
    let mut m = toy();
    m.places[toy::L2].backing = Some(toy::MEM);
    let lane = |name, asynchronous| Mover {
        name,
        from: toy::L2,
        to: toy::SMEM,
        issuer: 1,
        kind: MoverKind::Lane {
            bytes: 16,
            asynchronous,
        },
        converts: false,
        policies: vec![],
    };
    m.movers.push(lane("sync", false));
    m.movers.push(lane("async", true));
    m.movers.push(Mover {
        kind: MoverKind::Bulk {
            granule: 16,
            box_dims: 2,
            box_side: 64,
            swizzles: vec![128],
            tx_bytes: 4096,
            cluster: 1,
            multicast: false,
            copy_ns: Fact::measured(400.0, "toy"),
            in_flight: Fact::measured(4, "toy"),
        },
        ..lane("bulk", true)
    });
    m.movers.push(Mover {
        from: toy::MEM,
        to: toy::L2,
        issuer: 0,
        kind: MoverKind::Link {
            bytes_per_ns: Fact::measured(25.0, "toy"),
            pageable_pm: Fact::measured(500, "toy"),
            engines: 2,
        },
        ..lane("link", false)
    });
    m
}

fn edges(m: &Machine) -> Vec<MoveEdge> {
    m.moves()
}

#[test]
fn a_fact_clock_carry_grows_with_bytes_and_is_at_least_one() {
    let m = linked();
    let es = edges(&m);
    assert!(es.len() >= 6, "two hardware edges and four movers");
    for b in [Bound::Slow, Bound::Value, Bound::Fast] {
        let c = FactClock { bound: b };
        for &e in &es {
            let mut prev = 0;
            for bytes in [0u64, 1, 16, 4096, 1 << 20, 1 << 30] {
                let t = c
                    .carry(&m, e, bytes)
                    .unwrap_or_else(|| panic!("{e:?} {b:?}"));
                assert!(t >= 1, "{e:?} {bytes}");
                assert!(t >= prev, "{e:?} {bytes}: {t} < {prev}");
                prev = t;
            }
            assert!(
                c.carry(&m, e, 1 << 30) > c.carry(&m, e, 1 << 10),
                "{e:?} grows with bytes"
            );
        }
    }
}

#[test]
fn a_faster_bound_is_never_slower() {
    let m = linked();
    let (slow, val, fast) = (
        FactClock { bound: Bound::Slow },
        FactClock {
            bound: Bound::Value,
        },
        FactClock { bound: Bound::Fast },
    );
    let x = ExecAt { level: 1, index: 3 };
    for work in [0u64, 1, 1000, 1 << 24] {
        let (s, v, f) = (
            slow.run(&m, x, work),
            val.run(&m, x, work),
            fast.run(&m, x, work),
        );
        assert!(f <= v && v <= s, "{f} <= {v} <= {s} at {work}");
    }
    for e in edges(&m) {
        for bytes in [1u64, 4096, 1 << 24] {
            let (s, v, f) = (
                slow.carry(&m, e, bytes).unwrap(),
                val.carry(&m, e, bytes).unwrap(),
                fast.carry(&m, e, bytes).unwrap(),
            );
            assert!(f <= v && v <= s, "{e:?}: {f} <= {v} <= {s} at {bytes}");
        }
    }
}

#[test]
fn a_fact_clock_run_grows_with_work_and_with_the_instance() {
    let m = toy();
    let c = FactClock {
        bound: Bound::Value,
    };
    let unit = ExecAt { level: 1, index: 0 };
    let mut prev = 0;
    for work in [0u64, 1, 512, 5120, 1 << 20, 1 << 30] {
        let t = c.run(&m, unit, work);
        assert!(t >= 1 && t >= prev && t < CANNOT_RUN);
        prev = t;
    }
    assert!(c.run(&m, unit, 1 << 30) > c.run(&m, unit, 1 << 10));
    // The row is 256 flops a clock a unit at 2 GHz: 512 flops a ns.
    assert_eq!(c.run(&m, unit, 5120), 10_000);
    // The device holds 16 units: 16 times the rate; a lane a fraction of one.
    let dev = ExecAt { level: 0, index: 0 };
    assert_eq!(c.run(&m, dev, 5120 * 16), 10_000);
    let lane = ExecAt { level: 4, index: 0 };
    assert!(c.run(&m, lane, 5120) > c.run(&m, unit, 5120));
}

#[test]
fn an_instance_with_no_row_at_or_under_it_cannot_run() {
    let mut m = toy();
    let c = FactClock {
        bound: Bound::Value,
    };
    let unit = ExecAt { level: 1, index: 0 };
    m.ops.clear();
    assert_eq!(c.run(&m, unit, 10), CANNOT_RUN);
    let mut m = toy();
    m.ops[0].exec = 3;
    // A row at the group level: under the unit, not under the lane.
    assert!(c.run(&m, unit, 10) < CANNOT_RUN);
    assert_eq!(c.run(&m, ExecAt { level: 4, index: 0 }, 10), CANNOT_RUN);
}

#[test]
fn an_edge_with_no_rate_cannot_be_timed() {
    let mut m = linked();
    let c = FactClock {
        bound: Bound::Value,
    };
    // Nothing reaches or leaves the scratchpad with a rate: a mover into it
    // from a place with no reach has none either.
    m.places[toy::L2].reach.clear();
    m.places[toy::SMEM].reach.clear();
    let es = edges(&m);
    let lane = es
        .iter()
        .copied()
        .find(|e| matches!(e.by, Issuer::Mover(0)))
        .unwrap();
    assert_eq!(c.carry(&m, lane, 64), None);
    assert_eq!(UnitClock.carry(&m, lane, 64), Some(65));
}

#[test]
fn place_on_the_toy_machine_takes_its_durations_from_the_clock() {
    let m = toy();
    let c = FactClock {
        bound: Bound::Value,
    };
    let f = chain_flow();
    let mem = PlaceAt {
        place: toy::MEM,
        index: 0,
    };
    let ends = Ends::at(&f, mem);
    let map = mapal_place::place(&f, &m, &ends, &c, 0).expect("a map");
    assert_eq!(check(&f, &m, &map), vec![]);
    assert_eq!(check_ends(&f, &m, &map, &ends), vec![]);
    for (i, o) in map.ops.iter().enumerate() {
        assert_eq!(
            o.end - o.start,
            c.run(&m, o.exec, f.ops[i].work).max(1),
            "operation {i}"
        );
    }
}

// ---- review: an input's bytes begin at its end and nowhere else ----

/// An input that begins at its end *and* at another place at 0: the bytes at
/// the other place came from nowhere the ends allow. The map passes `check`
/// (law 1 lets an input begin anywhere), and `check_ends` must say
/// `Misplaced` whichever of the two stays is listed first.
#[test]
fn an_input_that_also_begins_elsewhere_is_misplaced() {
    let m = hand(2, 1 << 20, 1 << 10);
    let f = Flow {
        values: vec![Value { bytes: 16 }, Value { bytes: 16 }],
        ops: vec![FlowOp {
            reads: vec![0],
            writes: vec![1],
            work: 16,
        }],
    };
    let x = ExecAt { level: 1, index: 0 };
    let scr = PlaceAt { place: 1, index: 0 };
    let stay = |at, from, to| Stay { at, from, to };
    let ends = Ends::at(&f, root());
    let good = Map {
        ops: vec![OpAt {
            exec: x,
            start: 0,
            end: 17,
        }],
        stays: vec![vec![stay(root(), 0, 17)], vec![stay(root(), 17, 17)]],
        moves: vec![],
    };
    assert_eq!(check(&f, &m, &good), vec![]);
    assert_eq!(check_ends(&f, &m, &good, &ends), vec![]);
    for twice in [
        vec![stay(root(), 0, 17), stay(scr, 0, 17)],
        vec![stay(scr, 0, 17), stay(root(), 0, 17)],
    ] {
        let mut bad = good.clone();
        bad.stays[0] = twice;
        assert_eq!(check(&f, &m, &bad), vec![], "law 1 allows it");
        assert_eq!(
            check_ends(&f, &m, &bad, &ends),
            vec![Violation::Misplaced { value: 0 }],
            "{:?}",
            bad.stays[0]
        );
    }
}

/// A place reached two ways whose fastest-by-rate edge changes with the bound
/// (a near edge: 100 B/ns at 1 ns; a far one: 50 to 400 B/ns at 1000 ns): a
/// move over its hardware edge takes the edge that is quickest for its bytes,
/// so a faster bound is never slower, at any size. An edge whose time is not
/// finite cannot be timed.
#[test]
fn a_faster_bound_is_never_slower_where_a_place_is_reached_two_ways() {
    let mut m = linked();
    let r = |from, bw: Fact<f64>, lat: f64| Reach {
        from,
        bytes_per_ns: bw,
        total_bytes_per_ns: Fact::measured(0.0, "review"),
        latency_ns: Fact::measured(lat, "review"),
        granule: 32,
    };
    m.places[toy::L2].reach = vec![
        r(1, Fact::measured(100.0, "review"), 1.0),
        r(0, Fact::nominal(50.0, 50.0, 400.0, "review"), 1000.0),
    ];
    assert_eq!(m.check(), vec![]);
    let hw = edges(&m)
        .into_iter()
        .find(|e| e.by == Issuer::Hardware && e.to == toy::L2)
        .expect("the L2's fill edge");
    let c = |bound| FactClock { bound };
    for bytes in [1u64, 64, 4096, 1 << 20] {
        let (s, v, f) = (
            c(Bound::Slow).carry(&m, hw, bytes).unwrap(),
            c(Bound::Value).carry(&m, hw, bytes).unwrap(),
            c(Bound::Fast).carry(&m, hw, bytes).unwrap(),
        );
        assert!(
            f <= v && v <= s,
            "{bytes} B: fast {f} <= value {v} <= slow {s}"
        );
    }
    m.places[toy::L2].reach = vec![r(1, Fact::measured(100.0, "review"), f64::INFINITY)];
    m.places[toy::MEM].reach.clear();
    assert_eq!(c(Bound::Value).carry(&m, hw, 64), None);
}

/// **Time-aware stay freeing in `place`** (ADR-0055 D5.3, formerly pinned as
/// `None` when stays were never freed): a chain of three operations of 16-byte
/// values on one core whose memory holds 32 bytes (and 16 B scratchpad). With
/// stay freeing, `place` finds a valid map passing `check`, `check_ends`, and
/// `check_goes`, while legacy `keep_stays: true` still returns `None`.
#[test]
fn place_frees_stays_to_fit_tight_memory_where_legacy_mode_fails() {
    let m = hand(1, 32, 16);
    let op = |r: usize, w: usize| FlowOp {
        reads: vec![r],
        writes: vec![w],
        work: 16,
    };
    let f = Flow {
        values: vec![Value { bytes: 16 }; 4],
        ops: vec![op(0, 1), op(1, 2), op(2, 3)],
    };
    let ends = Ends::at(&f, root());
    assert_eq!(
        mapal_place::place_with(
            &f,
            &m,
            &ends,
            &UnitClock,
            PlaceOpts {
                seed: 0,
                one_worker: false,
                keep_stays: true,
            }
        ),
        None
    );
    let placed = mapal_place::place(&f, &m, &ends, &UnitClock, 0)
        .expect("time-aware stay freeing must find a valid map");
    assert_eq!(check(&f, &m, &placed), vec![]);
    assert_eq!(check_ends(&f, &m, &placed, &ends), vec![]);
    assert_eq!(check_goes(&f, &m, &placed, &ends), vec![]);
}

#[test]
fn check_ends_rejects_out_of_range_move_places_and_reversed_intervals() {
    let m = hand(1, 1 << 20, 1 << 10);
    let f = chain_flow();
    let ends = Ends::at(&f, root());
    let mut map = mapal_place::place(&f, &m, &ends, &UnitClock, 0).unwrap();
    // Out-of-range move place must yield Shape, not panic or pass silently.
    map.moves.push(MoveAt {
        value: 0,
        from: PlaceAt {
            place: 99,
            index: 0,
        },
        to: root(),
        start: 0,
        end: 1,
    });
    assert!(matches!(
        check_ends(&f, &m, &map, &ends).as_slice(),
        [Violation::Shape(_)]
    ));
    // Reversed stay interval must yield Shape.
    let mut bad_iv = mapal_place::place(&f, &m, &ends, &UnitClock, 0).unwrap();
    bad_iv.stays[0][0] = Stay {
        at: root(),
        from: 10,
        to: 5,
    };
    assert!(matches!(
        check_ends(&f, &m, &bad_iv, &ends).as_slice(),
        [Violation::Shape(_)]
    ));
}

#[test]
fn check_goes_enforces_b2_on_passthrough_values_too() {
    let m = hand(2, 1 << 20, 1 << 10);
    let f = chain_flow();
    let ends = Ends::at(&f, root());
    let map = mapal_place::place(&f, &m, &ends, &UnitClock, 0).unwrap();
    assert_eq!(check_goes(&f, &m, &map, &ends), vec![]);
    // Moving passthrough value 3's result end somewhere it never reaches fails
    // `check_goes` (Lean `PMap.Goes` (B2)), even though `check_ends` exempts it.
    let mut other = ends.clone();
    other.results[1] = PlaceAt { place: 1, index: 0 };
    assert_eq!(check_ends(&f, &m, &map, &other), vec![]);
    assert_eq!(
        check_goes(&f, &m, &map, &other),
        vec![Violation::Lost { value: 3 }]
    );
}
