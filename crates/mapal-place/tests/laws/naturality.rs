//! Law 3, naturality: a meaning-keeping rewrite of the flow has an action on
//! maps, and the two ways round give maps of the rewritten flow that compute
//! the same outputs. The witness is the literal run: every map with no
//! violation executes to the flow's meaning.

use mapal_place::map::check;
use mapal_place::*;
use proptest::prelude::*;

use crate::common::{Hits, law14, mixed, run};
use crate::common::{Opts, place, place_with};
use crate::exec::{Prog, eval, execute};
use crate::flows::{FlowKnobs, progs, progs_with};
use crate::rewrite::{Rw, fuse, merge, rename};

const FLOOR: usize = 40;

/// The outputs of `old` agree with the rewritten program's through `rw`.
fn same_outputs(old: &Prog, rw: &Rw, new_vals: &[u64]) -> Result<(), TestCaseError> {
    let before = eval(old);
    for v in old.flow.outputs() {
        let w = rw.val[v].expect("an output stands for itself or its twin");
        prop_assert_eq!(new_vals[w], before[v], "output {} / {}", v, w);
    }
    Ok(())
}

/// A valid map of the rewritten program computes its meaning.
fn faithful(p: &Prog, m: &Machine, map: &Map) -> Result<(), TestCaseError> {
    prop_assert_eq!(check(&p.flow, m, map), vec![]);
    prop_assert_eq!(execute(p, m, map), Ok(eval(p)));
    Ok(())
}

static FAITHFUL: Hits = Hits::new("a valid map executed");

#[test]
fn every_map_without_a_violation_executes_to_the_flow() {
    run(
        (mixed(), progs(), any::<u64>(), any::<bool>()),
        |(m, p, seed, one)| {
            let o = Opts {
                seed,
                one_worker: one,
                export_outputs: seed % 2 == 0,
            };
            let map = place_with(&p.flow, &m, o);
            faithful(&p, &m, &map)?;
            FAITHFUL.hit();
            Ok(())
        },
    );
    FAITHFUL.floor(250);
}

/// One edit of `map` by the draw `d` (three numbers): an operation moved in
/// time or to another executor instance; a stay moved to another place
/// instance, shifted, stretched, dropped or copied elsewhere; a move dropped,
/// retimed or retargeted. Written here, not taken from the placer or the
/// checker; the result may or may not be a map.
fn edit(m: &Machine, map: &mut Map, d: &[u64]) {
    let pick = |n: usize, x: u64| (x % n.max(1) as u64) as usize;
    let delta = 1 + d[2] % 4;
    let shift = |t: Time| match d[2] % 2 {
        0 => t + delta,
        _ => t.saturating_sub(delta),
    };
    let any_exec = |x: u64| {
        let level = pick(m.exec.len(), x);
        ExecAt {
            level,
            index: x % m.instances(level),
        }
    };
    let any_place = |x: u64| {
        let place = pick(m.places.len(), x);
        PlaceAt {
            place,
            index: (x / 7) % m.place_instances(place),
        }
    };
    let stays: Vec<(usize, usize)> = (0..map.stays.len())
        .flat_map(|v| (0..map.stays[v].len()).map(move |k| (v, k)))
        .collect();
    let op = pick(map.ops.len(), d[1]);
    match d[0] % 10 {
        0 => {
            let o = &mut map.ops[op];
            (o.start, o.end) = (shift(o.start), shift(o.end).max(shift(o.start)));
        }
        1 => map.ops[op].exec = any_exec(d[2]),
        2..=6 if !stays.is_empty() => {
            let (v, k) = stays[pick(stays.len(), d[1])];
            let s = map.stays[v][k];
            match d[0] % 10 {
                2 => map.stays[v][k].at = any_place(d[2]),
                3 => map.stays[v][k].from = shift(s.from).min(s.to),
                4 => map.stays[v][k].to = shift(s.to).max(s.from),
                5 => {
                    map.stays[v].remove(k);
                }
                _ => map.stays[v].push(Stay {
                    at: any_place(d[2]),
                    ..s
                }),
            }
        }
        7..=9 if !map.moves.is_empty() => {
            let i = pick(map.moves.len(), d[1]);
            match d[0] % 10 {
                7 => {
                    map.moves.remove(i);
                }
                8 => {
                    let mv = &mut map.moves[i];
                    (mv.start, mv.end) = (shift(mv.start), shift(mv.end).max(shift(mv.start)));
                }
                _ => map.moves[i].to = any_place(d[2]),
            }
        }
        _ => {}
    }
}

static ACCEPTED: Hits = Hits::new("an edited map with no law-1 violation");
static REJECTED: Hits = Hits::new("an edited map the checker rejects");

/// Faithfulness beyond the placer: any map the checker finds no law-1 (or
/// shape) violation in — here, placed maps edited one to three times —
/// executes literally to the flow's meaning. Laws 4 and 5 do not bear on
/// the values, so their violations are allowed.
#[test]
fn every_map_the_checker_accepts_executes_to_the_flow() {
    run(
        (
            mixed(),
            progs(),
            any::<u64>(),
            prop::collection::vec(any::<u64>(), 10),
        ),
        |(m, p, seed, d)| {
            let mut map = place(&p.flow, &m, seed);
            for i in 0..1 + (d[0] % 3) as usize {
                edit(&m, &mut map, &d[1 + 3 * i..4 + 3 * i]);
            }
            let vs = check(&p.flow, &m, &map);
            if vs
                .iter()
                .any(|v| v.law().is_none() || v.law() == Some(Law::Paths))
            {
                REJECTED.hit();
                return Ok(());
            }
            ACCEPTED.hit();
            prop_assert_eq!(execute(&p, &m, &map), Ok(eval(&p)), "{:?}", vs);
            Ok(())
        },
    );
    // About a quarter of the edited maps keep law 1 (51 to 68 of 256 seen).
    ACCEPTED.floor(30);
    REJECTED.floor(FLOOR);
}

static RENAMED: Hits = Hits::new("a rename");

#[test]
fn renaming_commutes_with_the_map() {
    run((mixed(), progs(), any::<u64>()), |(m, p, seed)| {
        let rw = rename(&p, seed);
        prop_assert_eq!(rw.prog.flow.check(), Ok(()));
        let map = place(&p.flow, &m, seed);
        let acted = rw.act(&m, &p, &map).expect("a rename acts on every map");
        // Mapping then renaming: valid in every law, same meaning.
        prop_assert_eq!(check(&rw.prog.flow, &m, &acted), vec![]);
        let vals = execute(&rw.prog, &m, &acted).map_err(TestCaseError::fail)?;
        same_outputs(&p, &rw, &vals)?;
        // Renaming then mapping.
        let again = place(&rw.prog.flow, &m, seed);
        faithful(&rw.prog, &m, &again)?;
        let vals2 = execute(&rw.prog, &m, &again).map_err(TestCaseError::fail)?;
        same_outputs(&p, &rw, &vals2)?;
        RENAMED.hit();
        Ok(())
    });
    RENAMED.floor(250);
}

static FUSIBLE: Hits = Hits::new("a flow with a fusible operation");
static FUSED_ACT: Hits = Hits::new("a fuse whose action on the map is defined");

#[test]
fn fusing_commutes_with_the_map() {
    run(
        (mixed(), progs(), any::<u64>(), any::<bool>()),
        |(m, p, seed, one)| {
            let o = Opts {
                seed,
                one_worker: one,
                export_outputs: true,
            };
            let map = place_with(&p.flow, &m, o);
            let mut any_fusible = false;
            for op in 0..p.flow.ops.len() {
                let Some(rw) = fuse(&p, op) else { continue };
                any_fusible = true;
                prop_assert_eq!(rw.prog.flow.check(), Ok(()));
                // Rewriting then mapping.
                let again = place(&rw.prog.flow, &m, seed);
                faithful(&rw.prog, &m, &again)?;
                let vals = execute(&rw.prog, &m, &again).map_err(TestCaseError::fail)?;
                same_outputs(&p, &rw, &vals)?;
                // Mapping then rewriting, where the map allows it.
                if let Some(acted) = rw.act(&m, &p, &map) {
                    FUSED_ACT.hit();
                    let vs = check(&rw.prog.flow, &m, &acted);
                    prop_assert_eq!(law14(&vs), Vec::<&Violation>::new());
                    let vals = execute(&rw.prog, &m, &acted).map_err(TestCaseError::fail)?;
                    same_outputs(&p, &rw, &vals)?;
                }
            }
            if any_fusible {
                FUSIBLE.hit();
            }
            Ok(())
        },
    );
    FUSIBLE.floor(FLOOR);
    FUSED_ACT.floor(FLOOR);
}

static TWINS: Hits = Hits::new("a flow with two equal operations");
static MERGED_ACT: Hits = Hits::new("a merge whose action on the map is defined");

#[test]
fn merging_commutes_with_the_map() {
    let knobs = FlowKnobs {
        twin_pm: 500,
        ..FlowKnobs::default()
    };
    run(
        (mixed(), progs_with(knobs), any::<u64>()),
        |(m, p, seed)| {
            let map = place(&p.flow, &m, seed);
            let n = p.flow.ops.len();
            let mut any_twin = false;
            for a in 0..n {
                for b in a + 1..n {
                    let Some(rw) = merge(&p, a, b) else { continue };
                    any_twin = true;
                    prop_assert_eq!(rw.prog.flow.check(), Ok(()));
                    let again = place(&rw.prog.flow, &m, seed);
                    faithful(&rw.prog, &m, &again)?;
                    let vals = execute(&rw.prog, &m, &again).map_err(TestCaseError::fail)?;
                    same_outputs(&p, &rw, &vals)?;
                    if let Some(acted) = rw.act(&m, &p, &map) {
                        MERGED_ACT.hit();
                        let vs = check(&rw.prog.flow, &m, &acted);
                        prop_assert_eq!(law14(&vs), Vec::<&Violation>::new());
                        let vals = execute(&rw.prog, &m, &acted).map_err(TestCaseError::fail)?;
                        same_outputs(&p, &rw, &vals)?;
                    }
                }
            }
            if any_twin {
                TWINS.hit();
            }
            Ok(())
        },
    );
    TWINS.floor(FLOOR);
    MERGED_ACT.floor(FLOOR);
}

#[test]
fn fuse_and_merge_handle_zero_byte_tokens() {
    use crate::exec::Fun;
    use mapal_place::map::Flow;
    // Producer writes v2 (8 B) reading token v0 (0 B) and data v1 (8 B);
    // consumer reads v0 (0 B), v1 (8 B), and v2 (8 B), writes v3 (8 B).
    // (Both ops read v1 so v1 stays alive across the fused interval [s_0, e_1).)
    let m = crate::r#gen::hand(1, 1 << 20, 1 << 10);
    let flow = Flow {
        values: vec![
            FlowValue { bytes: 0 },
            FlowValue { bytes: 8 },
            FlowValue { bytes: 8 },
            FlowValue { bytes: 8 },
        ],
        ops: vec![
            FlowOp {
                reads: vec![0, 1],
                writes: vec![2],
                work: 2,
            },
            FlowOp {
                reads: vec![0, 1, 2],
                writes: vec![3],
                work: 2,
            },
        ],
    };
    let p = Prog {
        flow: flow.clone(),
        funs: vec![Fun::Atom(1), Fun::Atom(2)],
        names: vec![0, 1, 2, 3],
    };
    let ends = Ends::at(&flow, PlaceAt { place: 0, index: 0 });
    let map = mapal_place::place(&flow, &m, &ends, &UnitClock, 0).unwrap();
    let rw = fuse(&p, 0).expect("fusible");
    let acted = rw
        .act(&m, &p, &map)
        .expect("fuse action must succeed when the shared read is a 0-byte token");
    let vs = check(&rw.prog.flow, &m, &acted);
    assert_eq!(law14(&vs), Vec::<&Violation>::new());
    assert_eq!(execute(&rw.prog, &m, &acted), Ok(eval(&rw.prog)));
}
