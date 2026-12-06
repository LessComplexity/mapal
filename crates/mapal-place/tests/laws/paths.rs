//! Law 1, edges go to paths: the placer's maps are maps and execute to the
//! flow's meaning; each mutation of a valid map gives the violation it should,
//! and the literal run fails (or still computes the flow) where the bytes
//! are missing.

use mapal_place::map::check;
use mapal_place::*;
use proptest::prelude::*;

use crate::common::place;
use crate::common::{Hits, mixed, run};
use crate::exec::{Prog, eval, execute};
use crate::flows::progs;

fn cases() -> impl Strategy<Value = (Machine, Prog, u64)> {
    (mixed(), progs(), any::<u64>())
}

/// Every executor instance of a sample of each level.
fn sample(m: &Machine) -> Vec<ExecAt> {
    let mut out = Vec::new();
    for level in 0..m.exec.len() {
        for index in 0..m.instances(level).min(24) {
            out.push(ExecAt { level, index });
        }
    }
    out
}

fn stay_at(map: &Map, v: usize, at: PlaceAt, from: Time) -> Option<usize> {
    map.stays[v]
        .iter()
        .position(|s| s.at == at && s.from == from)
}

static MOVED: Hits = Hits::new("a placed map with a move");
static SPREAD: Hits = Hits::new("a placed map on two or more executor instances");
static ISOLATED: Hits =
    Hits::new("an operation on an executor that does not reach the root memory");
static DELIVERED: Hits = Hits::new("a read served only by a stay a move delivered");
static EXPORTED: Hits = Hits::new("a value held in a place other than the root memory");

#[test]
fn isolated_machines_are_graphs_with_a_worker_that_cannot_reach_the_root() {
    run(
        crate::r#gen::machines_with(crate::r#gen::Knobs {
            levels: 3..=5,
            isolated: true,
            ..crate::r#gen::Knobs::default()
        }),
        |m| {
            prop_assert_eq!(m.check(), vec![]);
            let root = PlaceAt {
                place: crate::r#gen::ROOT,
                index: 0,
            };
            let ws = crate::r#gen::workers(&m);
            let at = |w| ExecAt { level: w, index: 0 };
            prop_assert!(
                ws.iter().any(|&w| m.reaches(at(w), root)),
                "no worker reaches the root"
            );
            prop_assert!(
                ws.iter().any(|&w| !m.reaches(at(w), root)),
                "every worker reaches the root"
            );
            Ok(())
        },
    );
}

#[test]
fn placed_maps_are_maps_and_compute_the_flow() {
    run(cases(), |(m, p, seed)| {
        prop_assert_eq!(m.check(), vec![]);
        let map = place(&p.flow, &m, seed);
        prop_assert_eq!(check(&p.flow, &m, &map), vec![]);
        prop_assert_eq!(execute(&p, &m, &map), Ok(eval(&p)));
        if !map.moves.is_empty() {
            MOVED.hit();
        }
        let mut xs: Vec<ExecAt> = map.ops.iter().map(|o| o.exec).collect();
        xs.sort();
        xs.dedup();
        if xs.len() > 1 {
            SPREAD.hit();
        }
        if map
            .stays
            .iter()
            .flatten()
            .any(|s| s.at.place != crate::r#gen::ROOT)
        {
            EXPORTED.hit();
        }
        let root = PlaceAt {
            place: crate::r#gen::ROOT,
            index: 0,
        };
        if map.ops.iter().any(|o| !m.reaches(o.exec, root)) {
            ISOLATED.hit();
        }
        let delivered = p.flow.ops.iter().enumerate().any(|(i, o)| {
            o.reads.iter().any(|&v| {
                let at = map.ops[i];
                let mine: Vec<&Stay> = map.stays[v]
                    .iter()
                    .filter(|s| s.from <= at.start && at.end <= s.to && m.reaches(at.exec, s.at))
                    .collect();
                !mine.is_empty()
                    && mine.iter().all(|s| {
                        map.moves
                            .iter()
                            .any(|mv| mv.value == v && mv.to == s.at && mv.end == s.from)
                    })
            })
        });
        if delivered {
            DELIVERED.hit();
        }
        Ok(())
    });
    MOVED.floor(CASES_FLOOR);
    SPREAD.floor(CASES_FLOOR);
    EXPORTED.floor(CASES_FLOOR);
    ISOLATED.floor(20);
    DELIVERED.floor(20);
}

const CASES_FLOOR: usize = 60;

static DROPPED: Hits = Hits::new("a map with a move to drop");

#[test]
fn a_dropped_move_leaves_a_stay_unsourced() {
    run(cases(), |(m, p, seed)| {
        let mut map = place(&p.flow, &m, seed);
        if map.moves.is_empty() {
            return Ok(());
        }
        let k = (seed as usize) % map.moves.len();
        let mv = map.moves.remove(k);
        let Some(idx) = stay_at(&map, mv.value, mv.to, mv.end) else {
            return Ok(());
        };
        // Skip when another move still delivers the same stay.
        if map
            .moves
            .iter()
            .any(|o| o.value == mv.value && o.to == mv.to && o.end == mv.end)
        {
            return Ok(());
        }
        DROPPED.hit();
        let v = check(&p.flow, &m, &map);
        prop_assert!(
            v.contains(&Violation::Unsourced {
                value: mv.value,
                stay: idx
            }),
            "{v:?}"
        );
        let r = execute(&p, &m, &map);
        // Bytes that came from nowhere are never read: the run fails or
        // still computes the flow.
        prop_assert!(r.is_err() || r == Ok(eval(&p)));
        // Where the value has no other stay, the run must fail.
        let uns: Vec<usize> = v
            .iter()
            .filter_map(|x| match x {
                Violation::Unsourced { value, stay } if *value == mv.value => Some(*stay),
                _ => None,
            })
            .collect();
        let all_bad = (0..map.stays[mv.value].len()).all(|k| uns.contains(&k));
        let reader_stuck = p.flow.ops.iter().enumerate().any(|(i, o)| {
            o.reads.contains(&mv.value) && {
                let at = map.ops[i];
                let cover: Vec<usize> = (0..map.stays[mv.value].len())
                    .filter(|&k| {
                        let s = map.stays[mv.value][k];
                        s.from <= at.start && at.start < s.to && m.reaches(at.exec, s.at)
                    })
                    .collect();
                !cover.is_empty() && cover.iter().all(|k| uns.contains(k))
            }
        });
        if all_bad || reader_stuck {
            prop_assert!(r.is_err(), "bytes with no source were read");
        }
        Ok(())
    });
    DROPPED.floor(CASES_FLOOR);
}

static UNREACH: Hits = Hits::new("an operation with an executor that reaches none of its reads");

#[test]
fn a_reader_that_does_not_reach_its_reads_is_unreached() {
    run(cases(), |(m, p, seed)| {
        let mut map = place(&p.flow, &m, seed);
        let i = (seed as usize) % p.flow.ops.len();
        let at = map.ops[i];
        let reads = &p.flow.ops[i].reads;
        // (A read of a value of zero bytes has no stay to be unreached by.)
        let blind = sample(&m).into_iter().find(|&x| {
            x != at.exec
                && reads.iter().any(|&v| p.flow.values[v].bytes > 0)
                && reads.iter().all(|&v| {
                    !map.stays[v]
                        .iter()
                        .any(|s| s.from <= at.start && at.end <= s.to && m.reaches(x, s.at))
                })
        });
        let Some(x) = blind else { return Ok(()) };
        UNREACH.hit();
        map.ops[i].exec = x;
        let v = check(&p.flow, &m, &map);
        for &r in reads.iter().filter(|&&r| p.flow.values[r].bytes > 0) {
            prop_assert!(
                v.contains(&Violation::Unreached { op: i, value: r }),
                "{v:?}"
            );
        }
        prop_assert!(execute(&p, &m, &map).is_err());
        Ok(())
    });
    UNREACH.floor(20);
}

static UNWRIT: Hits = Hits::new("a write whose stay was dropped");

#[test]
fn a_dropped_write_is_unwritten() {
    run(cases(), |(m, p, seed)| {
        let mut map = place(&p.flow, &m, seed);
        let i = (seed as usize) % p.flow.ops.len();
        // (A write of a value of zero bytes asks no stay.)
        let ws: Vec<usize> = p.flow.ops[i]
            .writes
            .iter()
            .copied()
            .filter(|&w| p.flow.values[w].bytes > 0)
            .collect();
        if ws.is_empty() {
            return Ok(());
        }
        let w = ws[(seed as usize / 7) % ws.len()];
        let at = map.ops[i];
        map.stays[w].retain(|s| !(s.from == at.end && m.reaches(at.exec, s.at)));
        UNWRIT.hit();
        let v = check(&p.flow, &m, &map);
        prop_assert!(
            v.contains(&Violation::Unwritten { op: i, value: w }),
            "{v:?}"
        );
        prop_assert!(execute(&p, &m, &map).is_err());
        Ok(())
    });
    UNWRIT.floor(CASES_FLOOR);
}

static EARLY: Hits = Hits::new("a reader started before its producer ended");

#[test]
fn a_reader_before_its_producer_breaks_causality() {
    run(cases(), |(m, p, seed)| {
        let mut map = place(&p.flow, &m, seed);
        let readers: Vec<(usize, usize, usize)> = p
            .flow
            .ops
            .iter()
            .enumerate()
            .flat_map(|(i, o)| {
                o.reads
                    .iter()
                    .filter_map(|&v| p.flow.producer(v).map(|q| (i, v, q)))
                    .collect::<Vec<_>>()
            })
            .collect();
        if readers.is_empty() {
            return Ok(());
        }
        let (i, v, q) = readers[(seed as usize) % readers.len()];
        let before = seed % map.ops[q].end;
        EARLY.hit();
        map.ops[i].start = before;
        let vs = check(&p.flow, &m, &map);
        prop_assert!(
            vs.contains(&Violation::Causality { op: i, value: v }),
            "{vs:?}"
        );
        prop_assert!(execute(&p, &m, &map).is_err());
        // The model's rule is implied by the others: where a read is
        // started before its producer ended, the read has no stay (or its
        // stay has no source).
        for x in &vs {
            if let Violation::Causality { op, value } = x {
                let unreached = vs.contains(&Violation::Unreached {
                    op: *op,
                    value: *value,
                });
                let unsourced = vs
                    .iter()
                    .any(|y| matches!(y, Violation::Unsourced { value: w, .. } if w == value));
                // A value of zero bytes has no stay to be unreached by: its
                // Causality stands alone.
                prop_assert!(
                    p.flow.values[*value].bytes == 0 || unreached || unsourced,
                    "Causality alone: {x:?}"
                );
            }
        }
        Ok(())
    });
    EARLY.floor(CASES_FLOOR);
}

static BOGUS: Hits = Hits::new("a move over a non-edge");

#[test]
fn a_move_over_a_non_edge_is_no_edge() {
    run(cases(), |(m, p, seed)| {
        let mut map = place(&p.flow, &m, seed);
        let edges = m.moves();
        let all: Vec<PlaceAt> = (0..m.places.len())
            .flat_map(|place| {
                (0..m.place_instances(place).min(12)).map(move |index| PlaceAt { place, index })
            })
            .collect();
        // A stay to move out of and an instance no edge joins it to.
        let sources: Vec<(usize, Stay)> = map
            .stays
            .iter()
            .enumerate()
            .flat_map(|(v, ss)| ss.iter().filter(|s| s.to > s.from).map(move |s| (v, *s)))
            .collect();
        if sources.is_empty() {
            return Ok(());
        }
        let (v, s) = sources[(seed as usize) % sources.len()];
        let ends: Vec<PlaceAt> = all
            .iter()
            .copied()
            .filter(|&b| b != s.at && !edges.iter().any(|&e| m.joins(e, s.at, b)))
            .collect();
        if ends.is_empty() {
            return Ok(());
        }
        let b = ends[(seed as usize / 5) % ends.len()];
        BOGUS.hit();
        map.moves.push(MoveAt {
            value: v,
            from: s.at,
            to: b,
            start: s.from,
            end: s.from + 1,
        });
        let vs = check(&p.flow, &m, &map);
        prop_assert_eq!(
            vs,
            vec![Violation::NoEdge {
                mv: map.moves.len() - 1
            }]
        );
        Ok(())
    });
    BOGUS.floor(CASES_FLOOR);
}
