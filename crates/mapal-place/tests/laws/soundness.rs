//! Soundness regression tests surfaced by the Lean 4 formalization:
//! Law 5 (`d == 0` ops, sourced read stays), `CheckMode::CacheSoft`,
//! `Map::then` (multi-stay merge, aliased-link dedup, non-input guard,
//! dead-stay `(C1)` guard, stay reuse, zero-tick glue moves).

use mapal_place::map::{Flow, check};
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

fn scr(i: u64) -> PlaceAt {
    PlaceAt { place: 1, index: i }
}

fn flow(bytes: &[u64], ops: Vec<FlowOp>) -> Flow {
    Flow {
        values: bytes.iter().map(|&b| FlowValue { bytes: b }).collect(),
        ops,
    }
}

fn op(reads: &[usize], writes: &[usize], work: u64) -> FlowOp {
    FlowOp {
        reads: reads.to_vec(),
        writes: writes.to_vec(),
        work,
    }
}

fn at(exec: ExecAt, start: Time, end: Time) -> OpAt {
    OpAt { exec, start, end }
}

fn stay(at: PlaceAt, from: Time, to: Time) -> Stay {
    Stay { at, from, to }
}

#[test]
fn law5_instant_op_is_not_blocked_by_a_running_op() {
    // `p` runs over [0, 10) on core 0; `o` has length 0 (`[10, 10)`) on the
    // same core with its read ready at 0. Because Law 4 `Busy` never forbids a
    // zero-length op from running at 0 during [0, 10), `o` waited for nothing.
    let m = hand(1, 1 << 20, 1 << 10);
    let f = flow(&[10, 10, 5, 5], vec![op(&[0], &[2], 9), op(&[1], &[3], 0)]);
    let map = Map {
        ops: vec![at(x(0), 0, 10), at(x(0), 10, 10)],
        stays: vec![
            vec![stay(root(), 0, 20)],
            vec![stay(root(), 0, 20)],
            vec![stay(root(), 10, 20)],
            vec![stay(root(), 10, 20)],
        ],
        moves: vec![],
    };
    assert_eq!(check(&f, &m, &map), vec![Violation::Needless { op: 1 }]);
}

#[test]
fn law5_could_start_ignores_unsourced_stays() {
    // `o` reads `v` (produced by `p` at 5 on core 0 into scr(0)), and starts
    // at 10 on core 1 (which does NOT reach scr(0)). Value `v` has a spurious
    // unsourced stay in scr(1) over [5, 15) plus a sourced stay in root() over
    // [10, 15) (moved scr(0) -> root over [5, 10)). `could_start` must NOT
    // treat the unsourced stay as a witness for `Needless { op: 1 }`.
    let m = hand(2, 1 << 20, 1 << 10);
    let f = flow(&[4, 4, 4], vec![op(&[0], &[1], 4), op(&[1], &[2], 4)]);
    let map = Map {
        ops: vec![at(x(0), 0, 5), at(x(1), 10, 15)],
        stays: vec![
            vec![stay(root(), 0, 15)],
            vec![
                stay(scr(0), 5, 10),  // sourced by op 0; core 1 cannot reach it
                stay(scr(1), 5, 15),  // unsourced stay at scr(1)!
                stay(root(), 10, 15), // sourced by move scr(0) -> root over [5, 10)
            ],
            vec![stay(root(), 15, 15)],
        ],
        moves: vec![MoveAt {
            value: 1,
            from: scr(0),
            to: root(),
            start: 5,
            end: 10,
        }],
    };
    let vs = check(&f, &m, &map);
    assert!(
        vs.contains(&Violation::Unsourced { value: 1, stay: 1 }),
        "{vs:?}"
    );
    assert!(
        !vs.contains(&Violation::Needless { op: 1 }),
        "an unsourced stay must not trigger Needless: {vs:?}"
    );
}

#[test]
fn then_merges_multiple_boundary_stays_at_same_place() {
    // `mf` writes v1 at t=3 (`root()`) while another op finishes at t=10
    // (`span = 10`). `mg` has two `from == 0` stays of input 0 at `root()`
    // (`[0, 2)` and `[0, 4)`). Both must merge with `mf`'s stay at `root()` —
    // skipping the second shifts it to `[10, 14)`, which is `Unsourced` (op 0
    // ended at 3, not 10).
    let m = hand(2, 1 << 20, 1 << 10);
    let f = flow(&[8, 8, 8, 8], vec![op(&[0], &[1], 2), op(&[2], &[3], 9)]);
    let g = flow(&[8, 8], vec![op(&[0], &[1], 2)]);
    let mf = Map {
        ops: vec![at(x(0), 0, 3), at(x(1), 0, 10)],
        stays: vec![
            vec![stay(root(), 0, 10)],
            vec![stay(root(), 3, 10)],
            vec![stay(root(), 0, 10)],
            vec![stay(root(), 10, 10)],
        ],
        moves: vec![],
    };
    let mg = Map {
        ops: vec![at(x(0), 0, 4)],
        stays: vec![
            vec![stay(root(), 0, 2), stay(root(), 0, 4)],
            vec![stay(root(), 4, 4)],
        ],
        moves: vec![],
    };
    assert_eq!(check(&f, &m, &mf), vec![]);
    assert_eq!(check(&g, &m, &mg), vec![]);
    let link = [(1, 0)];
    let h = mf.then(&f, &mg, &g, &link, &m, &move_ticks).unwrap();
    let fg = f.then(&g, &link);
    let law1: Vec<_> = check(&fg, &m, &h)
        .into_iter()
        .filter(|v| v.law() != Some(Law::Independence))
        .collect();
    assert_eq!(law1, vec![]);
}

#[test]
fn then_deduplicates_glues_for_aliased_links_and_rejects_non_input_target() {
    // One value of `f` linked to two inputs of `g`: glue must emit one move,
    // not two identical moves.
    let m = hand(1, 1 << 20, 1 << 10);
    let f = flow(&[8, 8], vec![op(&[0], &[1], 2)]);
    let g = flow(&[8, 8, 8], vec![op(&[0, 1], &[2], 2)]);
    let mf = Map {
        ops: vec![at(x(0), 0, 3)],
        stays: vec![vec![stay(root(), 0, 3)], vec![stay(scr(0), 3, 3)]],
        moves: vec![],
    };
    let mg = Map {
        ops: vec![at(x(0), 0, 3)],
        stays: vec![
            vec![stay(root(), 0, 3)],
            vec![stay(root(), 0, 3)],
            vec![stay(root(), 3, 3)],
        ],
        moves: vec![],
    };
    let link = [(1, 0), (1, 1)];
    let h = mf.then(&f, &mg, &g, &link, &m, &move_ticks).unwrap();
    assert_eq!(
        h.moves.len(),
        1,
        "aliased links must not duplicate glue moves: {:?}",
        h.moves
    );
    let fg = f.then(&g, &link);
    let law14: Vec<_> = check(&fg, &m, &h)
        .into_iter()
        .filter(|v| v.law() != Some(Law::Independence))
        .collect();
    assert_eq!(law14, vec![]);

    // Linking into a value written by `g` violates Theorem 6.3 and must fail.
    assert_eq!(mf.then(&f, &mg, &g, &[(1, 2)], &m, &move_ticks), None);
}

#[test]
fn then_does_not_overflow_room_when_extending_dead_stay() {
    // `mf` writes v1 (10 bytes) in scr(0) over [3, 4), then writes v2 (10 bytes)
    // in scr(0) over [4, 10) where scr(0) has room 10. Extending v1's dead stay
    // [3, 4) across [4, 10) to meet `mg` would put 20 bytes in scr(0) (room 10),
    // breaking Law 4 (C1). `then` must not emit a (C1)-violating map!
    let m = hand(1, 100, 10);
    let f = flow(
        &[10, 10, 10, 10],
        vec![op(&[0], &[1], 2), op(&[0], &[2], 3), op(&[2], &[3], 5)],
    );
    let g = flow(&[10, 10], vec![op(&[0], &[1], 2)]);
    let mf = Map {
        ops: vec![at(x(0), 0, 3), at(x(0), 3, 4), at(x(0), 4, 10)],
        stays: vec![
            vec![stay(root(), 0, 10)],
            vec![stay(scr(0), 3, 4)],
            vec![stay(scr(0), 4, 10)],
            vec![stay(root(), 10, 10)],
        ],
        moves: vec![],
    };
    let mg = Map {
        ops: vec![at(x(0), 0, 3)],
        stays: vec![vec![stay(scr(0), 0, 3)], vec![stay(root(), 3, 3)]],
        moves: vec![],
    };
    assert_eq!(check(&f, &m, &mf), vec![]);
    assert_eq!(check(&g, &m, &mg), vec![]);
    if let Some(h) = mf.then(&f, &mg, &g, &[(1, 0)], &m, &move_ticks) {
        let fg = f.then(&g, &[(1, 0)]);
        let cap: Vec<_> = check(&fg, &m, &h)
            .into_iter()
            .filter(|v| v.law() == Some(Law::Capacity))
            .collect();
        assert_eq!(cap, vec![], "then produced a (C1)-violating map: {cap:?}");
    }
}

#[test]
fn check_with_cache_soft_allows_backed_cache_overflow_only() {
    // Make a 2-place machine: root (explicit, room 100) backing a cache L1
    // (Mgmt::Cache with backing = Some(0), room 10).
    let mut m = hand(1, 100, 10);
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
    // Put 16 bytes in the backed cache (room 10): Strict reports Over,
    // CacheSoft allows it.
    let f = flow(&[16, 4], vec![op(&[0], &[1], 2)]);
    let map = Map {
        ops: vec![at(x(0), 0, 3)],
        stays: vec![vec![stay(scr(0), 0, 3)], vec![stay(root(), 3, 3)]],
        moves: vec![],
    };
    let strict = check(&f, &m, &map);
    assert!(
        strict
            .iter()
            .any(|v| matches!(v, Violation::Over { place, .. } if *place == scr(0))),
        "{strict:?}"
    );
    assert_eq!(check_with(&f, &m, &map, CheckMode::CacheSoft), vec![]);

    // Overflowing the explicit place (root, room 100) STILL fails under CacheSoft.
    let big = flow(&[120, 4], vec![op(&[0], &[1], 2)]);
    let big_map = Map {
        ops: vec![at(x(0), 0, 3)],
        stays: vec![vec![stay(root(), 0, 3)], vec![stay(root(), 3, 3)]],
        moves: vec![],
    };
    let soft_big = check_with(&big, &m, &big_map, CheckMode::CacheSoft);
    assert!(
        soft_big
            .iter()
            .any(|v| matches!(v, Violation::Over { place, .. } if *place == root())),
        "{soft_big:?}"
    );
}

#[test]
fn then_reuses_existing_stay_at_target_and_handles_zero_tick_glue() {
    let m = hand(1, 1 << 20, 1 << 10);
    let f = flow(&[8, 8], vec![op(&[0], &[1], 2)]);
    let g = flow(&[8, 8], vec![op(&[0], &[1], 2)]);
    // `mf` writes v1 into root() at 3 and also copies it to scr(0) over [3, 5)
    // so both stays end at 5, with scr(0) listed last. `mg` reads v1 at root().
    let mf = Map {
        ops: vec![at(x(0), 0, 3)],
        stays: vec![
            vec![stay(root(), 0, 5)],
            vec![stay(root(), 3, 5), stay(scr(0), 5, 5)],
        ],
        moves: vec![MoveAt {
            value: 1,
            from: root(),
            to: scr(0),
            start: 3,
            end: 5,
        }],
    };
    let mg = Map {
        ops: vec![at(x(0), 0, 3)],
        stays: vec![vec![stay(root(), 0, 3)], vec![stay(root(), 3, 3)]],
        moves: vec![],
    };
    let h = mf.then(&f, &mg, &g, &[(1, 0)], &m, &move_ticks).unwrap();
    // Should reuse the existing root() stay — no extra glue move!
    assert_eq!(h.moves.len(), 1);
    let fg = f.then(&g, &[(1, 0)]);
    let law14: Vec<_> = check(&fg, &m, &h)
        .into_iter()
        .filter(|v| v.law() != Some(Law::Independence))
        .collect();
    assert_eq!(law14, vec![]);

    // Zero-tick glue move from scr(0) to root(): source stay must hold the instant.
    let mf_scr = Map {
        ops: vec![at(x(0), 0, 3)],
        stays: vec![vec![stay(root(), 0, 3)], vec![stay(scr(0), 3, 3)]],
        moves: vec![],
    };
    let hz = mf_scr.then(&f, &mg, &g, &[(1, 0)], &m, &|_, _| 0).unwrap();
    let law1: Vec<_> = check(&fg, &m, &hz)
        .into_iter()
        .filter(|v| v.law() == Some(Law::Paths) || v.law().is_none())
        .collect();
    assert_eq!(law1, vec![]);
}
