//! Where a flow's bytes are before it runs and where its results must be
//! after (`docs/components/place/ARCHITECTURE.md` section 5), and the check
//! that a map meets them.
//!
//! Law 1 leaves the ends to the map: an input may begin at 0 at any place
//! instance and a result may be dropped the moment it is written. A caller
//! that knows better says so with [`Ends`]; [`check_ends`] adds that as a
//! condition on the first and the last configuration.

use super::{CheckMode, Flow, Law, Map, Violation, check_with};
use crate::graph::PlaceAt;
use crate::machine::Machine;

/// A place instance per input and per result of a [`Flow`], in the order of
/// [`Flow::inputs`] and [`Flow::outputs`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Ends {
    pub inputs: Vec<PlaceAt>,
    pub results: Vec<PlaceAt>,
}

impl Ends {
    /// Every input and every result at one instance.
    pub fn at(flow: &Flow, home: PlaceAt) -> Ends {
        Ends {
            inputs: vec![home; flow.inputs().len()],
            results: vec![home; flow.outputs().len()],
        }
    }
}

/// **The ends.** An input's bytes begin at its `ends.inputs` instance at 0
/// and nowhere else: it has a stay there from 0, and every stay it has is
/// sourced from that one (`Misplaced` otherwise — no stay at its end from 0,
/// or bytes that began at another place); a result has a stay at its
/// `ends.results` instance, sourced, that holds at the map's span
/// (`from <= span <= to`: `Lost` otherwise). A value that is both an input
/// and a result (nobody reads it, nobody writes it) need only meet the input
/// rule.
///
/// "Sourced" is law 1's least fixed point with the input rule narrowed to
/// the ends ([`from_ends`]): law 1 lets an input begin at any place
/// instance, the ends say which one. It is this module's own, so a defect
/// of the law's checker does not hide here too.
///
/// A value of zero bytes has no end to meet. A map or `ends` of the wrong
/// length is one [`Violation::Shape`].
pub fn check_ends(flow: &Flow, m: &Machine, map: &Map, ends: &Ends) -> Vec<Violation> {
    let (ins, outs) = (flow.inputs(), flow.outputs());
    if ends.inputs.len() != ins.len()
        || ends.results.len() != outs.len()
        || map.stays.len() != flow.values.len()
        || map.ops.len() != flow.ops.len()
        || map.moves.iter().any(|mv| mv.value >= flow.values.len())
    {
        return vec![Violation::Shape(format!(
            "ends of {} inputs and {} results for a flow of {} and {}; map of {} stay lists, {} operations",
            ends.inputs.len(),
            ends.results.len(),
            ins.len(),
            outs.len(),
            map.stays.len(),
            map.ops.len(),
        ))];
    }
    let place_ok = |q: PlaceAt| q.place < m.places.len() && q.index < m.place_instances(q.place);
    if map
        .ops
        .iter()
        .any(|o| o.exec.level >= m.exec.len() || o.exec.index >= m.instances(o.exec.level))
        || !map.stays.iter().flatten().all(|s| place_ok(s.at))
        || !map
            .moves
            .iter()
            .all(|mv| place_ok(mv.from) && place_ok(mv.to))
        || !ends.inputs.iter().all(|&q| place_ok(q))
        || !ends.results.iter().all(|&q| place_ok(q))
    {
        return vec![Violation::Shape(
            "an executor or a place instance out of range".into(),
        )];
    }
    if map.ops.iter().any(|o| o.end < o.start)
        || map.stays.iter().flatten().any(|s| s.to < s.from)
        || map.moves.iter().any(|mv| mv.end < mv.start)
    {
        return vec![Violation::Shape(
            "an operation, stay, or move ends before it starts".into(),
        )];
    }
    let mut end: Vec<Option<PlaceAt>> = vec![None; flow.values.len()];
    for (&v, &home) in ins.iter().zip(&ends.inputs) {
        end[v] = Some(home);
    }
    let ok = from_ends(flow, m, map, &end);
    let mut bad = Vec::new();
    for (&v, &home) in ins.iter().zip(&ends.inputs) {
        // A value of zero bytes is nowhere: nothing to place.
        if flow.values[v].bytes == 0 {
            continue;
        }
        let there = map.stays[v].iter().any(|s| s.at == home && s.from == 0);
        if !there || ok[v].iter().any(|&k| !k) {
            bad.push(Violation::Misplaced { value: v });
        }
    }
    let span = map.span();
    for (&v, &home) in outs.iter().zip(&ends.results) {
        if ins.contains(&v) || flow.values[v].bytes == 0 {
            continue;
        }
        let there = map.stays[v]
            .iter()
            .enumerate()
            .any(|(k, s)| ok[v][k] && s.at == home && s.from <= span && span <= s.to);
        if !there {
            bad.push(Violation::Lost { value: v });
        }
    }
    bad
}

/// **Lean `PMap.Goes`:** full well-formedness (`WF`, Law 1, Law 4), `(B1)` on
/// inputs, and `(B2)` at `map.dur()` on **every** result (including passthrough
/// values that are both input and result). Law 5 is not required (it is a
/// separate normal-form property, `Map::tighten`).
pub fn check_goes(flow: &Flow, m: &Machine, map: &Map, ends: &Ends) -> Vec<Violation> {
    let mut bad: Vec<Violation> = check_with(flow, m, map, CheckMode::Strict)
        .into_iter()
        .filter(|v| v.law() != Some(Law::Independence))
        .collect();
    if bad.iter().any(|v| v.law().is_none()) {
        return bad;
    }
    let (ins, outs) = (flow.inputs(), flow.outputs());
    let place_ok = |q: PlaceAt| q.place < m.places.len() && q.index < m.place_instances(q.place);
    if ends.inputs.len() != ins.len()
        || ends.results.len() != outs.len()
        || !ends.inputs.iter().all(|&q| place_ok(q))
        || !ends.results.iter().all(|&q| place_ok(q))
    {
        bad.push(Violation::Shape(format!(
            "ends of {} inputs and {} results do not match flow ({} and {}) or machine",
            ends.inputs.len(),
            ends.results.len(),
            ins.len(),
            outs.len(),
        )));
        return bad;
    }
    let mut end: Vec<Option<PlaceAt>> = vec![None; flow.values.len()];
    for (&v, &home) in ins.iter().zip(&ends.inputs) {
        end[v] = Some(home);
    }
    let ok = from_ends(flow, m, map, &end);
    for (&v, &home) in ins.iter().zip(&ends.inputs) {
        if flow.values[v].bytes == 0 {
            continue;
        }
        let there = map.stays[v].iter().any(|s| s.at == home && s.from == 0);
        if !there || ok[v].iter().any(|&k| !k) {
            bad.push(Violation::Misplaced { value: v });
        }
    }
    let dur = map.dur();
    for (&v, &home) in outs.iter().zip(&ends.results) {
        if flow.values[v].bytes == 0 {
            continue;
        }
        let there = map.stays[v]
            .iter()
            .enumerate()
            .any(|(k, s)| ok[v][k] && s.at == home && s.from <= dur && dur <= s.to);
        if !there {
            bad.push(Violation::Lost { value: v });
        }
    }
    bad
}

/// Which stays have a source when each input's bytes begin only at `end[v]`
/// at 0: the producer's write at its end at a place instance its executor
/// reaches, the input's own stay at its end from 0, or a move into the
/// stay's instance ending when it begins out of a stay with a source that
/// holds over the move — the least such property (a cycle of moves is no
/// source).
fn from_ends(flow: &Flow, m: &Machine, map: &Map, end: &[Option<PlaceAt>]) -> Vec<Vec<bool>> {
    let producer: Vec<Option<usize>> = (0..flow.values.len()).map(|v| flow.producer(v)).collect();
    let mut ok: Vec<Vec<bool>> = map
        .stays
        .iter()
        .enumerate()
        .map(|(v, ss)| {
            ss.iter()
                .map(|s| match producer[v] {
                    Some(p) => s.from == map.ops[p].end && m.reaches(map.ops[p].exec, s.at),
                    None => s.from == 0 && end[v] == Some(s.at),
                })
                .collect()
        })
        .collect();
    // A move carries what holds at its `from` over its whole interval (an
    // instant needs the instant).
    let holds =
        |s: &super::Stay, a: u64, b: u64| s.from <= a && if a == b { a < s.to } else { b <= s.to };
    loop {
        let mut grew = false;
        for mv in &map.moves {
            let v = mv.value;
            let carried = map.stays[v]
                .iter()
                .zip(&ok[v])
                .any(|(s, &k)| k && s.at == mv.from && holds(s, mv.start, mv.end));
            if !carried {
                continue;
            }
            for (k, s) in map.stays[v].iter().enumerate() {
                if !ok[v][k] && s.at == mv.to && s.from == mv.end {
                    ok[v][k] = true;
                    grew = true;
                }
            }
        }
        if !grew {
            return ok;
        }
    }
}
