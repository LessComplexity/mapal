//! Law 5, independence is kept: the placer never makes an operation wait for
//! nothing; delaying one operation (and what depends on it) by a tick with no
//! new reason is `Needless`.

use mapal_place::map::check;
use mapal_place::*;
use proptest::prelude::*;

use crate::common::{Hits, mixed, run};
use crate::common::{Opts, place_with};
use crate::exec::{Prog, eval, execute};
use crate::flows::progs;

fn opts(seed: u64, one: bool, export: bool) -> Opts {
    Opts {
        seed,
        one_worker: one,
        export_outputs: export,
    }
}

static MANY: Hits = Hits::new("a flow with two independent operations");
static WAITED: Hits = Hits::new("an operation that waited on a busy executor");

#[test]
fn the_placer_waits_only_for_reasons() {
    run(
        (mixed(), progs(), any::<u64>(), any::<bool>(), any::<bool>()),
        |(m, p, seed, one, export)| {
            let map = place_with(&p.flow, &m, opts(seed, one, export));
            let vs = check(&p.flow, &m, &map);
            prop_assert!(
                !vs.iter().any(|v| matches!(v, Violation::Needless { .. })),
                "{vs:?}"
            );
            let n = p.flow.ops.len();
            if (0..n).any(|a| (a + 1..n).any(|b| p.flow.independent(a, b))) {
                MANY.hit();
            }
            // Someone started later than its inputs were ready, only because
            // an executor covering it was busy.
            let late = (0..n).any(|i| {
                let o = map.ops[i];
                let ready = p.flow.ops[i]
                    .reads
                    .iter()
                    .map(|&v| {
                        if p.flow.values[v].bytes == 0 {
                            // Zero bytes: there from its producer's end.
                            return p.flow.producer(v).map_or(0, |q| map.ops[q].end);
                        }
                        map.stays[v]
                            .iter()
                            .filter(|s| m.reaches(o.exec, s.at))
                            .map(|s| s.from)
                            .min()
                            .unwrap()
                    })
                    .max()
                    .unwrap_or(0);
                o.start > ready
            });
            if late {
                WAITED.hit();
            }
            Ok(())
        },
    );
    MANY.floor(80);
    WAITED.floor(30);
}

static DELAYED: Hits = Hits::new("an operation delayed with no collision");
static COLLIDED: Hits = Hits::new("a delay that collided and was skipped");

/// `map` with operation `o` and every operation that depends on it one tick
/// later, with the stays and moves of what they write; stays that must cover
/// `late` or reach the map's span end one tick later too.
fn delayed(p: &Prog, map: &Map, o: usize) -> Map {
    let old_span = map.span();
    let late: Vec<usize> = (0..p.flow.ops.len())
        .filter(|&i| i == o || p.flow.depends(i, o))
        .collect();
    let written: Vec<usize> = late
        .iter()
        .flat_map(|&i| p.flow.ops[i].writes.clone())
        .collect();
    let read_by_late: Vec<usize> = late
        .iter()
        .flat_map(|&i| p.flow.ops[i].reads.clone())
        .collect();
    let mut out = map.clone();
    for &i in &late {
        out.ops[i].start += 1;
        out.ops[i].end += 1;
    }
    for (v, ss) in out.stays.iter_mut().enumerate() {
        let stretch_all = written.contains(&v) || read_by_late.contains(&v);
        for s in ss.iter_mut() {
            if stretch_all || s.to >= old_span {
                s.to += 1;
            }
        }
    }
    for &v in &written {
        for s in &mut out.stays[v] {
            s.from += 1;
        }
    }
    for mv in &mut out.moves {
        if written.contains(&mv.value) {
            mv.start += 1;
            mv.end += 1;
        }
    }
    out
}

#[test]
fn a_one_tick_delay_is_needless() {
    run(
        (mixed(), progs(), any::<u64>(), any::<bool>()),
        |(m, p, seed, one)| {
            let map = place_with(&p.flow, &m, opts(seed, one, true));
            let o = (seed as usize) % p.flow.ops.len();
            let d = delayed(&p, &map, o);
            let vs = check(&p.flow, &m, &d);
            if vs
                .iter()
                .any(|v| matches!(v, Violation::Busy { .. } | Violation::Over { .. }))
            {
                // The delay ran into something: a new reason.
                COLLIDED.hit();
                return Ok(());
            }
            // With stay freeing, `o` may reuse the exact place of a dying read
            // freed at `o.end`; stretching that read's stay to `o.end + 1` in
            // `delayed` makes `o`'s write room-blocked at `o.end` — another
            // genuine collision rather than a missed `Needless`.
            let o_end = map.ops[o].end;
            let reused_dying_slot = p.flow.ops[o].reads.iter().any(|&r| {
                map.stays[r].iter().any(|rs| {
                    rs.to == o_end
                        && p.flow.ops[o].writes.iter().any(|&w| {
                            map.stays[w]
                                .iter()
                                .any(|ws| ws.at == rs.at && ws.from == o_end)
                        })
                })
            });
            if !vs.contains(&Violation::Needless { op: o }) && reused_dying_slot {
                COLLIDED.hit();
                return Ok(());
            }
            DELAYED.hit();
            prop_assert!(vs.contains(&Violation::Needless { op: o }), "{vs:?}");
            // The delayed map is still a map of the same flow.
            prop_assert_eq!(execute(&p, &m, &d), Ok(eval(&p)));
            Ok(())
        },
    );
    // About two thirds of the cases delay with no collision (165 to 185 of
    // 256 seen); the floor sits five deviations below, so it never flakes.
    DELAYED.floor(130);
}

/// At seed 0 the constructor takes, for each operation, the worker on which it would finish first — counting the
/// operations already given to a worker and not yet started. Two independent operations on a machine of two free
/// workers therefore go to two workers and share their time (law 5 at work on the choice, not only on the wait).
#[test]
fn two_independent_operations_share_their_time_on_two_workers() {
    use mapal_place::map::{Ends, Flow, FlowOp, Value};
    let m = crate::r#gen::hand(2, 1 << 20, 1 << 10);
    let flow = Flow {
        values: vec![Value { bytes: 8 }; 4],
        ops: vec![
            FlowOp {
                reads: vec![0],
                writes: vec![2],
                work: 10,
            },
            FlowOp {
                reads: vec![1],
                writes: vec![3],
                work: 10,
            },
        ],
    };
    let ends = Ends::at(&flow, crate::common::root());
    let map = mapal_place::map::place(&flow, &m, &ends, &UnitClock, 0).expect("a map");
    assert_eq!(check(&flow, &m, &map), vec![]);
    assert_ne!(
        map.ops[0].exec, map.ops[1].exec,
        "two free workers: one each"
    );
    assert_eq!(
        (map.ops[0].start, map.ops[1].start),
        (0, 0),
        "they share their time"
    );
}
