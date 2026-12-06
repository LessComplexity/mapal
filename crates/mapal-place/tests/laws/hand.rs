//! Hand-written cases: the flow's morphisms, the map's shape, each law on a
//! machine small enough to see (`gen::hand`: [`ROOT`] reached by every core,
//! one scratchpad a core, a mover each way), the seams law 5 does not
//! preserve, and where the model's wording had to say more.

use mapal_place::map::{Flow, FlowError, FlowOp, Value, check};
use mapal_place::*;

use crate::common::move_ticks;
use crate::exec::{Fun, Prog, eval, execute};
use crate::r#gen::{ROOT, hand};

fn x(i: u64) -> ExecAt {
    ExecAt { level: 1, index: i }
}
fn root() -> PlaceAt {
    PlaceAt {
        place: ROOT,
        index: 0,
    }
}
fn scr(i: u64) -> PlaceAt {
    PlaceAt { place: 1, index: i }
}
fn op(reads: &[usize], writes: &[usize], work: u64) -> FlowOp {
    FlowOp {
        reads: reads.to_vec(),
        writes: writes.to_vec(),
        work,
    }
}
fn flow(bytes: &[u64], ops: Vec<FlowOp>) -> Flow {
    Flow {
        values: bytes.iter().map(|&bytes| Value { bytes }).collect(),
        ops,
    }
}
fn at(exec: ExecAt, start: Time, end: Time) -> OpAt {
    OpAt { exec, start, end }
}
fn stay(at: PlaceAt, from: Time, to: Time) -> Stay {
    Stay { at, from, to }
}
fn prog(f: Flow) -> Prog {
    let n = f.ops.len();
    let nv = f.values.len() as u64;
    Prog {
        funs: (0..n as u64).map(Fun::Atom).collect(),
        names: (0..nv).collect(),
        flow: f,
    }
}

// ---- the flow ----

/// `in0, in1 -> a`; `a -> b`; independent `in2 -> c`.
fn f1() -> Flow {
    flow(&[10, 20, 30], vec![op(&[0], &[1], 3), op(&[1], &[2], 3)])
}

#[test]
fn flow_errors_are_each_reported() {
    assert_eq!(f1().check(), Ok(()));
    assert_eq!(Flow::default().check(), Ok(()));
    let bad_id = flow(&[1], vec![op(&[0], &[5], 1)]);
    assert_eq!(bad_id.check(), Err(FlowError::Id { op: 0, value: 5 }));
    let two = flow(&[1, 1], vec![op(&[0], &[1], 1), op(&[0], &[1], 1)]);
    assert_eq!(two.check(), Err(FlowError::TwoWriters { value: 1 }));
    let own = flow(&[1, 1], vec![op(&[1], &[1], 1)]);
    assert_eq!(own.check(), Err(FlowError::SelfRead { op: 0, value: 1 }));
    let cyc = flow(&[1, 1], vec![op(&[1], &[0], 1), op(&[0], &[1], 1)]);
    assert_eq!(cyc.check(), Err(FlowError::Cycle));
}

#[test]
fn flow_queries() {
    let f = flow(
        &[1, 1, 1, 1, 1],
        vec![
            op(&[0], &[1], 1),
            op(&[1], &[2], 1),
            op(&[0], &[3], 1),
            op(&[2, 3], &[4], 1),
        ],
    );
    assert_eq!(f.producer(2), Some(1));
    assert_eq!(f.producer(0), None);
    assert_eq!(f.inputs(), vec![0]);
    assert_eq!(f.outputs(), vec![4]);
    assert!(f.depends(3, 0) && f.depends(3, 1) && f.depends(3, 2));
    assert!(!f.depends(0, 3) && !f.depends(2, 1) && !f.depends(1, 1));
    assert!(f.independent(1, 2) && f.independent(2, 1));
    assert!(!f.independent(0, 3) && !f.independent(1, 1));
}

#[test]
fn then_numbers_values_and_operations() {
    let f = flow(&[10, 20], vec![op(&[0], &[1], 1)]);
    let g = flow(&[5, 6, 7], vec![op(&[0, 1], &[2], 2)]);
    // g's value 0 is f's value 1; g's others follow f's.
    let h = f.then(&g, &[(1, 0)]);
    assert_eq!(h.check(), Ok(()));
    assert_eq!(
        h.values.iter().map(|v| v.bytes).collect::<Vec<_>>(),
        vec![10, 20, 6, 7]
    );
    assert_eq!(h.ops[1], op(&[1, 2], &[3], 2));
    assert_eq!(f.then_ids(&g, &[(1, 0)]), vec![1, 2, 3]);
    assert_eq!(h.inputs(), vec![0, 2]);
    // No link: the two side by side.
    let k = f.then(&g, &[]);
    assert_eq!(k.values.len(), 5);
    assert_eq!(k.ops[1].reads, vec![2, 3]);
}

// ---- the shape ----

/// `f1` placed by hand on `hand(2, ..)`: A on core 0, B on core 1.
fn m1() -> (Machine, Flow, Map) {
    let m = hand(2, 1 << 20, 1 << 10);
    let f = f1();
    let map = Map {
        ops: vec![at(x(0), 0, 4), at(x(1), 4, 8)],
        stays: vec![
            vec![stay(root(), 0, 8)],
            vec![stay(root(), 4, 8)],
            vec![stay(root(), 8, 8)],
        ],
        moves: vec![],
    };
    (m, f, map)
}

#[test]
fn the_hand_machine_is_a_graph_and_f1_is_mapped() {
    let (m, f, map) = m1();
    assert_eq!(m.check(), vec![]);
    assert_eq!(check(&f, &m, &map), vec![]);
    let p = prog(f);
    assert_eq!(execute(&p, &m, &map), Ok(eval(&p)));
    assert_eq!(map.span(), 8);
}

fn shapes(map: &Map) -> Vec<Violation> {
    let (m, f, _) = m1();
    check(&f, &m, map)
}

fn is_shape(v: &[Violation]) -> bool {
    !v.is_empty() && v.iter().all(|x| matches!(x, Violation::Shape(_)))
}

#[test]
fn a_map_of_the_wrong_shape_is_a_shape_violation_and_nothing_else() {
    let (_, _, ok) = m1();
    let mut a = ok.clone();
    a.ops.pop();
    assert!(is_shape(&shapes(&a)), "one operation too few");
    let mut b = ok.clone();
    b.stays.pop();
    assert!(is_shape(&shapes(&b)), "one stay list too few");
    let mut c = ok.clone();
    c.ops[0].exec = x(2);
    assert!(is_shape(&shapes(&c)), "an executor instance out of range");
    let mut d = ok.clone();
    d.ops[0].exec = ExecAt { level: 9, index: 0 };
    assert!(is_shape(&shapes(&d)), "a level out of range");
    let mut e = ok.clone();
    e.stays[0][0].at = scr(2);
    assert!(is_shape(&shapes(&e)), "a place instance out of range");
    let mut f = ok.clone();
    f.stays[0][0].at.place = 7;
    assert!(is_shape(&shapes(&f)), "a place out of range");
    let mut g = ok.clone();
    g.ops[0].end = 0;
    g.ops[0].start = 3;
    assert!(
        is_shape(&shapes(&g)),
        "an operation that ends before it starts"
    );
    let mut h = ok.clone();
    h.stays[1][0] = stay(root(), 6, 4);
    assert!(is_shape(&shapes(&h)), "a stay that ends before it starts");
    let mut i = ok.clone();
    i.moves.push(MoveAt {
        value: 9,
        from: root(),
        to: scr(0),
        start: 0,
        end: 1,
    });
    assert!(is_shape(&shapes(&i)), "a move of a value that is not there");
    let mut j = ok.clone();
    j.moves.push(MoveAt {
        value: 0,
        from: root(),
        to: scr(0),
        start: 3,
        end: 1,
    });
    assert!(is_shape(&shapes(&j)), "a move that ends before it starts");
    // A flow that is not a dataflow is a shape violation too.
    let (m, _, map) = m1();
    let bad = flow(&[1], vec![op(&[0], &[0], 1), op(&[0], &[0], 1)]);
    assert!(is_shape(&check(&bad, &m, &map)));
}

#[test]
fn violations_name_their_law() {
    use Violation::*;
    let q = root();
    let paths = [
        Unreached { op: 0, value: 0 },
        Unwritten { op: 0, value: 0 },
        Causality { op: 0, value: 0 },
        Unsourced { value: 0, stay: 0 },
        NoEdge { mv: 0 },
    ];
    assert!(paths.iter().all(|v| v.law() == Some(Law::Paths)));
    assert_eq!(
        Over {
            place: q,
            at: 0,
            bytes: 2,
            room: 1
        }
        .law(),
        Some(Law::Capacity)
    );
    assert_eq!(Busy { a: 0, b: 1 }.law(), Some(Law::Capacity));
    assert_eq!(Needless { op: 0 }.law(), Some(Law::Independence));
    assert_eq!(Shape(String::new()).law(), None);
}

// ---- law 1 ----

#[test]
fn a_dropped_write_stay_is_unwritten_and_starves_its_reader() {
    let (m, f, mut map) = m1();
    map.stays[1].clear();
    let v = check(&f, &m, &map);
    assert!(v.contains(&Violation::Unwritten { op: 0, value: 1 }));
    assert!(v.contains(&Violation::Unreached { op: 1, value: 1 }));
    assert!(execute(&prog(f), &m, &map).is_err());
}

#[test]
fn a_reader_before_its_producer_is_causal_and_unreached() {
    let (m, f, mut map) = m1();
    map.ops[1].start = 3;
    let v = check(&f, &m, &map);
    assert!(v.contains(&Violation::Causality { op: 1, value: 1 }));
    assert!(v.contains(&Violation::Unreached { op: 1, value: 1 }));
    assert!(execute(&prog(f), &m, &map).is_err());
}

#[test]
fn a_stay_at_a_place_the_reader_does_not_reach_is_unreached() {
    // B reads `a` where only core 0 reaches it.
    let (m, f, mut map) = m1();
    map.stays[1] = vec![stay(scr(0), 4, 8)];
    let v = check(&f, &m, &map);
    assert!(v.contains(&Violation::Unreached { op: 1, value: 1 }));
    assert!(v.contains(&Violation::Unwritten { op: 0, value: 1 }) == false);
    assert!(execute(&prog(f), &m, &map).is_err());
}

#[test]
fn a_move_over_a_non_edge_is_the_only_violation() {
    // The value reaches the second scratchpad core 0 -> core 1 by a move no
    // edge joins (no mover between scratchpads).
    let m = hand(2, 1 << 20, 1 << 10);
    let f = flow(&[10], vec![op(&[0], &[], 3)]);
    let map = Map {
        ops: vec![at(x(0), 0, 4)],
        stays: vec![vec![
            stay(root(), 0, 4),
            stay(scr(0), 1, 4),
            stay(scr(1), 2, 4),
        ]],
        moves: vec![
            MoveAt {
                value: 0,
                from: root(),
                to: scr(0),
                start: 0,
                end: 1,
            },
            MoveAt {
                value: 0,
                from: scr(0),
                to: scr(1),
                start: 1,
                end: 2,
            },
        ],
    };
    assert_eq!(check(&f, &m, &map), vec![Violation::NoEdge { mv: 1 }]);
}

#[test]
fn a_move_joins_only_instances_its_issuer_covers() {
    // The mover root -> scratchpad is issued by a core: it joins the root
    // memory to any core's scratchpad (the root level above covers both).
    let m = hand(2, 1 << 20, 1 << 10);
    let e = m
        .moves()
        .into_iter()
        .find(|e| e.from == ROOT && e.to == 1)
        .unwrap();
    assert!(m.joins(e, root(), scr(0)) && m.joins(e, root(), scr(1)));
    assert!(!m.joins(e, scr(0), root()));
}

#[test]
fn a_producers_stay_at_a_place_it_does_not_reach_has_no_source() {
    // The model sources a stay that begins at its producer's end; a copy at
    // core 1's scratchpad that core 0's operation cannot write is not one.
    let (m, f, mut map) = m1();
    map.stays[1].push(stay(scr(1), 4, 8));
    let v = check(&f, &m, &map);
    assert_eq!(v, vec![Violation::Unsourced { value: 1, stay: 1 }]);
}

#[test]
fn a_cycle_of_zero_length_moves_is_no_source() {
    // Two stays that "source" each other through moves of no length: the
    // model's local wording admits them; a source must itself be sourced.
    let m = hand(1, 1 << 20, 1 << 10);
    let f = flow(&[10], vec![op(&[0], &[], 2)]);
    // The reader runs over [6, 9), where only the cycle's stays hold the value.
    let map = Map {
        ops: vec![at(x(0), 6, 9)],
        stays: vec![vec![
            stay(root(), 0, 4),
            stay(root(), 6, 9),
            stay(scr(0), 6, 9),
        ]],
        moves: vec![
            MoveAt {
                value: 0,
                from: root(),
                to: scr(0),
                start: 6,
                end: 6,
            },
            MoveAt {
                value: 0,
                from: scr(0),
                to: root(),
                start: 6,
                end: 6,
            },
        ],
    };
    let v = check(&f, &m, &map);
    assert!(v.contains(&Violation::Unsourced { value: 0, stay: 1 }));
    assert!(v.contains(&Violation::Unsourced { value: 0, stay: 2 }));
    // The moves never find bytes, so the reader at 6 finds none.
    assert!(execute(&prog(f), &m, &map).is_err());
}

#[test]
fn a_move_with_nothing_at_its_source_copies_nothing() {
    // Law 1 asks nothing of a move whose source holds no bytes (no stay of
    // its value is there): it is no violation, it copies nothing, and the run
    // still computes the flow.
    let (m, f, mut map) = m1();
    map.moves.push(MoveAt {
        value: 0,
        from: scr(0),
        to: root(),
        start: 1,
        end: 2,
    });
    assert_eq!(check(&f, &m, &map), vec![]);
    let p = prog(f);
    assert_eq!(execute(&p, &m, &map), Ok(eval(&p)));
    // An input nobody reads and no stay holds is still the input.
    let f = flow(&[10, 5, 5], vec![op(&[0], &[2], 3)]);
    let map = Map {
        ops: vec![at(x(0), 0, 4)],
        stays: vec![vec![stay(root(), 0, 4)], vec![], vec![stay(root(), 4, 4)]],
        moves: vec![],
    };
    assert_eq!(check(&f, &m, &map), vec![]);
    let p = prog(f);
    assert_eq!(execute(&p, &m, &map), Ok(eval(&p)));
}

// ---- law 4 ----

/// Two independent writers on core 0, one after the other, each of 600
/// bytes into the 1000-byte scratchpad.
fn two_into_scratch(first_to: Time) -> (Machine, Flow, Map) {
    let m = hand(2, 1 << 20, 1000);
    let f = flow(
        &[10, 10, 600, 600],
        vec![op(&[0], &[2], 3), op(&[1], &[3], 3)],
    );
    let map = Map {
        ops: vec![at(x(0), 0, 4), at(x(0), 4, 8)],
        stays: vec![
            vec![stay(root(), 0, 20)],
            vec![stay(root(), 0, 20)],
            vec![stay(scr(0), 4, first_to)],
            vec![stay(scr(0), 8, 20)],
        ],
        moves: vec![],
    };
    (m, f, map)
}

#[test]
fn bytes_over_the_room_are_over_with_the_numbers() {
    let (m, f, map) = two_into_scratch(20);
    assert_eq!(
        check(&f, &m, &map),
        vec![Violation::Over {
            place: scr(0),
            at: 8,
            bytes: 1200,
            room: 1000
        }]
    );
    // The first leaves as the second arrives: no instant holds both.
    let (m, f, map) = two_into_scratch(8);
    assert_eq!(check(&f, &m, &map), vec![]);
}

#[test]
fn busy_is_covering_instances_overlapping_in_time() {
    let (m, f, _) = two_into_scratch(8);
    let at_once = |a: ExecAt, b: ExecAt| Map {
        ops: vec![at(a, 0, 4), at(b, 0, 4)],
        stays: vec![
            vec![stay(root(), 0, 20)],
            vec![stay(root(), 0, 20)],
            vec![stay(root(), 4, 20)],
            vec![stay(root(), 4, 20)],
        ],
        moves: vec![],
    };
    // Two cores: free to share a time.
    assert_eq!(check(&f, &m, &at_once(x(0), x(1))), vec![]);
    // One core: busy.
    let v = check(&f, &m, &at_once(x(0), x(0)));
    assert!(v.contains(&Violation::Busy { a: 0, b: 1 }));
    // A core and the machine above it: they cover one another.
    let top = ExecAt { level: 0, index: 0 };
    let v = check(&f, &m, &at_once(x(1), top));
    assert!(v.contains(&Violation::Busy { a: 0, b: 1 }));
}

// ---- law 5 ----

#[test]
fn independent_operations_share_a_time_on_two_workers_and_queue_on_one() {
    let m = hand(2, 1 << 20, 1 << 10);
    let f = flow(&[10, 10, 5, 5], vec![op(&[0], &[2], 3), op(&[1], &[3], 3)]);
    let stays = |a: Time, b: Time| {
        vec![
            vec![stay(root(), 0, 20)],
            vec![stay(root(), 0, 20)],
            vec![stay(root(), a, 20)],
            vec![stay(root(), b, 20)],
        ]
    };
    let two = Map {
        ops: vec![at(x(0), 0, 4), at(x(1), 0, 4)],
        stays: stays(4, 4),
        moves: vec![],
    };
    assert_eq!(check(&f, &m, &two), vec![]);
    assert!(f.independent(0, 1));
    let one = Map {
        ops: vec![at(x(0), 0, 4), at(x(0), 4, 8)],
        stays: stays(4, 8),
        moves: vec![],
    };
    assert_eq!(
        check(&f, &m, &one),
        vec![],
        "waiting for a busy executor is a reason"
    );
    let slack = Map {
        ops: vec![at(x(0), 0, 4), at(x(0), 5, 9)],
        stays: stays(4, 9),
        moves: vec![],
    };
    assert_eq!(check(&f, &m, &slack), vec![Violation::Needless { op: 1 }]);
}

/// Core 0 writes 900 bytes into a 1000-byte root memory from time 3 to 10;
/// core 1 writes 500: it can leave only when the first is gone.
fn room_case(b: (Time, Time)) -> (Machine, Flow, Map) {
    let m = hand(2, 1000, 1 << 10);
    let f = flow(
        &[10, 10, 900, 500],
        vec![op(&[0], &[2], 2), op(&[1], &[3], 2)],
    );
    let map = Map {
        ops: vec![at(x(0), 0, 3), at(x(1), b.0, b.1)],
        stays: vec![
            vec![stay(root(), 0, 30)],
            vec![stay(root(), 0, 30)],
            vec![stay(root(), 3, 10)],
            vec![stay(root(), b.1, 30)],
        ],
        moves: vec![],
    };
    (m, f, map)
}

#[test]
fn an_operation_may_wait_for_room_and_no_longer() {
    let (m, f, map) = room_case((7, 10));
    assert_eq!(
        check(&f, &m, &map),
        vec![],
        "the write's place is full until 10"
    );
    let (m, f, map) = room_case((8, 11));
    assert_eq!(check(&f, &m, &map), vec![Violation::Needless { op: 1 }]);
}

#[test]
fn room_that_a_later_arrival_takes_is_a_reason_too() {
    // The write at 20 could have been made at 8 (nothing is there at 8), but
    // then it would hold the place when `c` arrives at 12: over.
    let m = hand(2, 1000, 1 << 10);
    let f = flow(
        &[10, 10, 10, 600, 600],
        vec![op(&[0], &[2], 8), op(&[2], &[3], 2), op(&[1], &[4], 2)],
    );
    let map = Map {
        ops: vec![at(x(0), 0, 9), at(x(0), 9, 12), at(x(1), 15, 18)],
        stays: vec![
            vec![stay(root(), 0, 30)],
            vec![stay(root(), 0, 30)],
            vec![stay(root(), 9, 30)],
            vec![stay(root(), 12, 18)],
            vec![stay(root(), 18, 30)],
        ],
        moves: vec![],
    };
    assert_eq!(check(&f, &m, &map), vec![]);
}

#[test]
fn a_read_must_stay_through_the_whole_operation_to_start_earlier() {
    // The root copy of the input ends at 19; the operation (20 ticks) cannot
    // have used it from 0; the scratchpad copy arrives at 19.
    let m = hand(1, 1 << 20, 1 << 10);
    let f = flow(&[10, 5], vec![op(&[0], &[1], 19)]);
    let map = Map {
        ops: vec![at(x(0), 19, 39)],
        stays: vec![
            vec![stay(root(), 0, 19), stay(scr(0), 19, 60)],
            vec![stay(root(), 39, 60)],
        ],
        moves: vec![MoveAt {
            value: 0,
            from: root(),
            to: scr(0),
            start: 18,
            end: 19,
        }],
    };
    assert_eq!(check(&f, &m, &map), vec![]);
}

#[test]
fn every_place_a_write_first_stays_is_a_room_reason() {
    // `o` writes `w` (600 bytes) to the root memory and to core 0's
    // scratchpad (1000 bytes) at once; an input `z` (600) holds the scratchpad
    // until 15. Started at 0, `w` would be in the scratchpad with `z` at 5:
    // over. The wait for 15 is the scratchpad's room, whichever stay is first.
    let m = hand(1, 1 << 20, 1000);
    let f = flow(&[10, 600, 600], vec![op(&[0], &[2], 4)]);
    let map = Map {
        ops: vec![at(x(0), 10, 15)],
        stays: vec![
            vec![stay(root(), 0, 30)],
            vec![stay(scr(0), 0, 15)],
            vec![stay(root(), 15, 30), stay(scr(0), 15, 30)],
        ],
        moves: vec![],
    };
    assert_eq!(check(&f, &m, &map), vec![]);
}

#[test]
fn an_operations_writes_take_room_together() {
    // `o` writes `w1` and `w2` (600 each) to a 1500-byte root memory that an
    // input `z` (400) holds until 15. At 15 they fit (1210); started at 0
    // they would meet `z` at 5 (1610): the wait is the room's.
    let m = hand(1, 1500, 1 << 10);
    let f = flow(&[10, 400, 600, 600], vec![op(&[0], &[2, 3], 4)]);
    let map = Map {
        ops: vec![at(x(0), 10, 15)],
        stays: vec![
            vec![stay(root(), 0, 30)],
            vec![stay(root(), 0, 15)],
            vec![stay(root(), 15, 30)],
            vec![stay(root(), 15, 30)],
        ],
        moves: vec![],
    };
    assert_eq!(check(&f, &m, &map), vec![]);
}

#[test]
fn an_instant_operation_is_no_reason_to_wait() {
    // `p` takes no time at 0 on core 0; `o` (10 ticks), its read there from
    // 0, starts at 20 on the same core. Busy never counts an operation of no
    // length, so it is no reason either: `o` waited for nothing.
    let m = hand(1, 1 << 20, 1 << 10);
    let f = flow(&[10, 10, 5, 5], vec![op(&[1], &[3], 0), op(&[0], &[2], 9)]);
    let map = Map {
        ops: vec![at(x(0), 0, 0), at(x(0), 20, 30)],
        stays: vec![
            vec![stay(root(), 0, 40)],
            vec![stay(root(), 0, 40)],
            vec![stay(root(), 30, 40)],
            vec![stay(root(), 0, 40)],
        ],
        moves: vec![],
    };
    assert_eq!(check(&f, &m, &map), vec![Violation::Needless { op: 1 }]);
}

#[test]
fn then_keeps_a_value_left_where_the_next_map_reads_it() {
    // f leaves `a` in the root memory over [3, 4) only, then runs to 10; g
    // reads its input in the root memory. The same instance: no glue, and
    // the leaving stay is the one g reads — it must last into g.
    let m = hand(2, 1 << 20, 1 << 10);
    let f = flow(&[10, 5, 10, 5], vec![op(&[0], &[1], 2), op(&[2], &[3], 9)]);
    let g = flow(&[5, 5], vec![op(&[0], &[1], 1)]);
    let mf = Map {
        ops: vec![at(x(0), 0, 3), at(x(1), 0, 10)],
        stays: vec![
            vec![stay(root(), 0, 10)],
            vec![stay(root(), 3, 4)],
            vec![stay(root(), 0, 10)],
            vec![stay(root(), 10, 10)],
        ],
        moves: vec![],
    };
    let mg = Map {
        ops: vec![at(x(0), 0, 2)],
        stays: vec![vec![stay(root(), 0, 3)], vec![stay(root(), 2, 3)]],
        moves: vec![],
    };
    assert_eq!(check(&f, &m, &mf), vec![]);
    assert_eq!(check(&g, &m, &mg), vec![]);
    let link = [(1, 0)];
    let h = mf.then(&f, &mg, &g, &link, &m, &move_ticks).unwrap();
    let fg = f.then(&g, &link);
    assert_eq!(h.span(), mf.span() + mg.span());
    let paths: Vec<Violation> = check(&fg, &m, &h)
        .into_iter()
        .filter(|v| v.law() != Some(Law::Independence))
        .collect();
    assert_eq!(paths, vec![]);
    let p = prog(fg);
    assert_eq!(execute(&p, &m, &h), Ok(eval(&p)));
}

// ---- the seams: law 5 is not preserved by `then` or `restrict` ----

#[test]
fn then_creates_a_wait_no_resource_explains() {
    let m = hand(2, 1 << 20, 1 << 10);
    let f = flow(&[10, 5], vec![op(&[0], &[1], 2)]);
    let g = flow(&[10, 5], vec![op(&[0], &[1], 2)]);
    let mf = Map {
        ops: vec![at(x(0), 0, 3)],
        stays: vec![vec![stay(root(), 0, 3)], vec![stay(root(), 3, 3)]],
        moves: vec![],
    };
    let mg = Map {
        ops: vec![at(x(1), 0, 3)],
        stays: vec![vec![stay(root(), 0, 3)], vec![stay(root(), 3, 3)]],
        moves: vec![],
    };
    assert_eq!(check(&f, &m, &mf), vec![]);
    assert_eq!(check(&g, &m, &mg), vec![]);
    let h = mf.then(&f, &mg, &g, &[], &m, &move_ticks).unwrap();
    let hf = f.then(&g, &[]);
    assert_eq!(h.span(), 6);
    let v = check(&hf, &m, &h);
    assert_eq!(
        v,
        vec![Violation::Needless { op: 1 }],
        "g could have started at 0 on core 1"
    );
}

#[test]
fn restrict_removes_the_reason_an_operation_waited() {
    let m = hand(1, 1 << 20, 1 << 10);
    let f = flow(&[10, 10, 5, 5], vec![op(&[0], &[2], 3), op(&[1], &[3], 3)]);
    let map = Map {
        ops: vec![at(x(0), 0, 4), at(x(0), 4, 8)],
        stays: vec![
            vec![stay(root(), 0, 8)],
            vec![stay(root(), 0, 8)],
            vec![stay(root(), 4, 8)],
            vec![stay(root(), 8, 8)],
        ],
        moves: vec![],
    };
    assert_eq!(check(&f, &m, &map), vec![]);
    let (sub, sm) = map.restrict(&f, &[1]);
    assert_eq!(sub.ops.len(), 1);
    assert_eq!(sub.values.len(), 2);
    assert_eq!(check(&sub, &m, &sm), vec![Violation::Needless { op: 0 }]);
}

#[test]
fn then_glues_with_moves_and_adds_their_length() {
    // f leaves its result in core 0's scratchpad; g expects it in the root
    // memory: the mover scratchpad -> root runs between them.
    let m = hand(1, 1 << 20, 1 << 10);
    let f = flow(&[10, 7], vec![op(&[0], &[1], 2)]);
    let g = flow(&[7, 4], vec![op(&[0], &[1], 2)]);
    let mf = Map {
        ops: vec![at(x(0), 0, 3)],
        stays: vec![vec![stay(root(), 0, 3)], vec![stay(scr(0), 3, 3)]],
        moves: vec![],
    };
    let mg = Map {
        ops: vec![at(x(0), 0, 3)],
        stays: vec![vec![stay(root(), 0, 3)], vec![stay(root(), 3, 3)]],
        moves: vec![],
    };
    let link = [(1, 0)];
    let h = mf.then(&f, &mg, &g, &link, &m, &move_ticks).unwrap();
    let fg = f.then(&g, &link);
    assert_eq!(h.moves.len(), 1);
    assert_eq!(
        (h.moves[0].start, h.moves[0].end),
        (3, 3 + 8),
        "7 bytes + 1"
    );
    assert_eq!(h.ops[1], at(x(0), 11, 14));
    assert_eq!(h.span(), mf.span() + 8 + mg.span());
    // Laws 1 and 4 hold; law 5 does not: `g`'s executor reads the value in the
    // scratchpad from 3 on.
    assert_eq!(check(&fg, &m, &h), vec![Violation::Needless { op: 1 }]);
    let p = prog(fg);
    assert_eq!(execute(&p, &m, &h), Ok(eval(&p)));
    // No mover back: no map of the composition.
    let mut no_way = m.clone();
    no_way.movers.clear();
    assert_eq!(mf.then(&f, &mg, &g, &link, &no_way, &move_ticks), None);
}
