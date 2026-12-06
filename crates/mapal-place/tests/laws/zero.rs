//! Law 1's value of zero bytes (a token, an index domain, a clock fence): it
//! holds nothing, so it has no stay and no move; it only orders. Hand-written
//! cases on `gen::hand`: the causality a read of it asks, the shape a stay of
//! it breaks, a token between two workers that needs no move, law 5's reach,
//! the ends, and the morphisms that carry it.

use mapal_place::map::{Ends, Flow, FlowOp, Value, check, check_ends, place};
use mapal_place::*;

use crate::common::move_ticks;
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

/// `in -> A -> token`, `token, in2 -> B -> out`: values `in` 10, `token` 0,
/// `in2` 10, `out` 5. A on core 0 over [0, 4), B on core 1 from `b`.
fn token_flow() -> Flow {
    flow(
        &[10, 0, 10, 5],
        vec![op(&[0], &[1], 3), op(&[1, 2], &[3], 3)],
    )
}

fn token_map(b: Time) -> Map {
    Map {
        ops: vec![at(x(0), 0, 4), at(x(1), b, b + 4)],
        stays: vec![
            vec![stay(root(), 0, b + 4)],
            vec![],
            vec![stay(root(), 0, b + 4)],
            vec![stay(root(), b + 4, b + 4)],
        ],
        moves: vec![],
    }
}

#[test]
fn a_token_between_two_workers_needs_no_stay_and_no_move() {
    let m = hand(2, 1 << 20, 1 << 10);
    let f = token_flow();
    let map = token_map(4);
    assert_eq!(check(&f, &m, &map), vec![]);
    assert!(map.stays[1].is_empty() && map.moves.is_empty());
}

#[test]
fn a_zero_byte_value_read_before_its_producer_ends_is_causal_and_only_that() {
    let m = hand(2, 1 << 20, 1 << 10);
    let f = token_flow();
    let mut map = token_map(4);
    map.ops[1] = at(x(1), 3, 7);
    map.stays[3] = vec![stay(root(), 7, 7)];
    assert_eq!(
        check(&f, &m, &map)
            .into_iter()
            .filter(|v| v.law() != Some(Law::Independence))
            .collect::<Vec<_>>(),
        vec![Violation::Causality { op: 1, value: 1 }],
        "no Unreached for the token, no Unwritten for A's write of it"
    );
}

#[test]
fn a_map_that_gives_a_zero_byte_value_a_stay_or_a_move_is_a_shape_violation() {
    let m = hand(2, 1 << 20, 1 << 10);
    let f = token_flow();
    let mut s = token_map(4);
    s.stays[1].push(stay(root(), 4, 8));
    let v = check(&f, &m, &s);
    assert!(!v.is_empty() && v.iter().all(|x| matches!(x, Violation::Shape(_))));
    let mut mv = token_map(4);
    mv.moves.push(MoveAt {
        value: 1,
        from: root(),
        to: PlaceAt { place: 1, index: 0 },
        start: 4,
        end: 5,
    });
    let v = check(&f, &m, &mv);
    assert!(!v.is_empty() && v.iter().all(|x| matches!(x, Violation::Shape(_))));
}

#[test]
fn a_zero_byte_value_is_within_reach_from_its_producers_end() {
    // B starts at 6 though the token was there at 4 and core 1 was idle.
    let m = hand(2, 1 << 20, 1 << 10);
    let f = token_flow();
    assert_eq!(
        check(&f, &m, &token_map(6)),
        vec![Violation::Needless { op: 1 }]
    );
    // An input of zero bytes is within reach from 0.
    let f = flow(&[0, 5], vec![op(&[0], &[1], 3)]);
    let late = Map {
        ops: vec![at(x(0), 2, 6)],
        stays: vec![vec![], vec![stay(root(), 6, 6)]],
        moves: vec![],
    };
    assert_eq!(check(&f, &m, &late), vec![Violation::Needless { op: 0 }]);
    let on_time = Map {
        ops: vec![at(x(0), 0, 4)],
        stays: vec![vec![], vec![stay(root(), 4, 4)]],
        moves: vec![],
    };
    assert_eq!(check(&f, &m, &on_time), vec![]);
}

#[test]
fn the_ends_ask_nothing_of_a_zero_byte_input_or_result() {
    let m = hand(2, 1 << 20, 1 << 10);
    // `in0 (0 bytes) -> A -> r (0 bytes)`, and a data pair beside it.
    let f = flow(&[0, 0, 10, 5], vec![op(&[0], &[1], 3), op(&[2], &[3], 3)]);
    let map = Map {
        ops: vec![at(x(0), 0, 4), at(x(1), 0, 4)],
        stays: vec![
            vec![],
            vec![],
            vec![stay(root(), 0, 4)],
            vec![stay(root(), 4, 4)],
        ],
        moves: vec![],
    };
    assert_eq!(check(&f, &m, &map), vec![]);
    let ends = Ends::at(&f, root());
    assert_eq!(check_ends(&f, &m, &map, &ends), vec![]);
}

#[test]
fn then_and_restrict_carry_a_zero_byte_value_with_no_stay() {
    let m = hand(2, 1 << 20, 1 << 10);
    let f = flow(&[10, 0], vec![op(&[0], &[1], 3)]);
    let g = flow(&[0, 10, 5], vec![op(&[0, 1], &[2], 3)]);
    let mf = Map {
        ops: vec![at(x(0), 0, 4)],
        stays: vec![vec![stay(root(), 0, 4)], vec![]],
        moves: vec![],
    };
    let mg = Map {
        ops: vec![at(x(1), 0, 4)],
        stays: vec![vec![], vec![stay(root(), 0, 4)], vec![stay(root(), 4, 4)]],
        moves: vec![],
    };
    assert_eq!(check(&f, &m, &mf), vec![]);
    assert_eq!(check(&g, &m, &mg), vec![]);
    let link = [(1, 0)];
    let h = mf.then(&f, &mg, &g, &link, &m, &move_ticks).expect("a map");
    let fg = f.then(&g, &link);
    assert!(h.stays[1].is_empty() && h.moves.is_empty());
    assert_eq!(h.ops[1].start, 4);
    assert_eq!(
        check(&fg, &m, &h)
            .into_iter()
            .filter(|v| v.law() != Some(Law::Independence))
            .collect::<Vec<_>>(),
        vec![]
    );
    let (sub, sm) = h.restrict(&fg, &[0]);
    assert!(sm.stays[1].is_empty());
    assert_eq!(check(&sub, &m, &sm), vec![]);
}

#[test]
fn place_gives_a_zero_byte_value_no_stay_and_no_move() {
    let m = hand(2, 1 << 20, 1 << 10);
    let f = token_flow();
    let ends = Ends::at(&f, root());
    let map = place(&f, &m, &ends, &UnitClock, 0).expect("a map");
    assert!(map.stays[1].is_empty());
    assert!(map.moves.iter().all(|mv| mv.value != 1));
    assert_eq!(check(&f, &m, &map), vec![]);
    assert!(map.ops[1].start >= map.ops[0].end);
    assert_eq!(check_ends(&f, &m, &map, &ends), vec![]);
}
