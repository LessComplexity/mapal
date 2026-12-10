//! `check`: where a map breaks the laws of the model's section 4 (1, 4 and 5
//! and the map's shape). Written from that section alone: it reads the graph's
//! morphisms (`reaches`, `joins`, `moves`, `room`) and the map, never a placer.
//!
//! Where the model's wording could not be followed literally the check says
//! more, and each is a recorded deviation (see the component's
//! `IMPLEMENTATION.md`): a stay's source must itself be sourced (a least
//! fixed point: a zero-length cycle of moves is no source); a producer's
//! stay is sourced only at a place the producer's executor reaches; law 5's
//! "could have started at `t`" asks that every read's bytes stay through
//! `[t, t + d)` and that every place instance where a write first stays has
//! room, from `t + d` to the end of the stay, for all the operation's writes
//! that land there; an operation of no length, which `Busy` never counts, is
//! no reason to wait either; a value of zero bytes has no stay and no move
//! (`Shape`), a read of it asks only that the reader start at or after its
//! producer's end, a write of it nothing, and law 5 counts it within reach
//! from its producer's end (from 0 for an input).

use std::collections::HashMap;

use super::{Flow, FlowOpId, Map, Stay, Time, ValueId, Violation};
use crate::graph::{ExecAt, PlaceAt};
use crate::machine::{Machine, Mgmt};

/// How [`check_with`] treats `(C1)` room capacity on [`Mgmt::Cache`] places.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CheckMode {
    /// Strict `(C1)` on every place (the default used by [`check`]).
    #[default]
    Strict,
    /// Hard `(C1)` on [`Mgmt::Explicit`] places and caches without a `backing`;
    /// a [`Mgmt::Cache`] with a `backing` may overflow its `room` (the excess
    /// becomes miss traffic priced by the evaluator).
    CacheSoft,
}

fn is_soft_cache(m: &Machine, place: usize, mode: CheckMode) -> bool {
    mode == CheckMode::CacheSoft
        && matches!(m.places[place].mgmt, Mgmt::Cache(_))
        && m.places[place].backing.is_some()
}

/// The stay holds `[a, b)`: from `a` on and, for a nonempty interval, through
/// `b`; an instant `a == b` needs the stay to hold `a`.
fn holds(s: &Stay, a: Time, b: Time) -> bool {
    s.from <= a && if a == b { a < s.to } else { b <= s.to }
}

/// Positive-length intervals that intersect; an instant is inside an interval
/// that holds it.
fn overlaps(a: (Time, Time), b: (Time, Time)) -> bool {
    if a.0 == a.1 {
        return b.0 <= a.0 && a.0 < b.1;
    }
    if b.0 == b.1 {
        return a.0 <= b.0 && b.0 < a.1;
    }
    a.0 < b.1 && b.0 < a.1
}

fn shape(flow: &Flow, m: &Machine, map: &Map) -> Vec<Violation> {
    let mut bad = Vec::new();
    let mut say = |s: String| bad.push(Violation::Shape(s));
    if let Err(e) = flow.check() {
        say(format!("the flow is not a dataflow: {e:?}"));
        return bad;
    }
    if map.ops.len() != flow.ops.len() {
        say(format!(
            "{} operations, {} placed",
            flow.ops.len(),
            map.ops.len()
        ));
    }
    if map.stays.len() != flow.values.len() {
        say(format!(
            "{} values, {} stay lists",
            flow.values.len(),
            map.stays.len()
        ));
    }
    let exec_ok = |x: ExecAt| x.level < m.exec.len() && x.index < m.instances(x.level);
    let place_ok = |q: PlaceAt| q.place < m.places.len() && q.index < m.place_instances(q.place);
    for (i, o) in map.ops.iter().enumerate() {
        if !exec_ok(o.exec) {
            say(format!("operation {i}: executor {:?} out of range", o.exec));
        }
        if o.end < o.start {
            say(format!("operation {i} ends before it starts"));
        }
    }
    for (v, ss) in map.stays.iter().enumerate() {
        if !ss.is_empty() && flow.values.get(v).is_some_and(|x| x.bytes == 0) {
            say(format!("value {v} has no bytes and so no stay"));
        }
        for (k, s) in ss.iter().enumerate() {
            if !place_ok(s.at) {
                say(format!("value {v} stay {k}: place {:?} out of range", s.at));
            }
            if s.to < s.from {
                say(format!("value {v} stay {k} ends before it starts"));
            }
        }
    }
    for (k, mv) in map.moves.iter().enumerate() {
        if mv.value >= flow.values.len() {
            say(format!("move {k}: value {} out of range", mv.value));
        }
        if flow.values.get(mv.value).is_some_and(|x| x.bytes == 0) {
            say(format!("move {k}: value {} has no bytes to move", mv.value));
        }
        if !place_ok(mv.from) || !place_ok(mv.to) {
            say(format!("move {k}: place instance out of range"));
        }
        if mv.end < mv.start {
            say(format!("move {k} ends before it starts"));
        }
    }
    bad
}

/// Where every stay of every value has a source: the least fixed point of
/// the producer's write, an input at 0, and a move out of a sourced stay.
pub(crate) fn sourced(flow: &Flow, m: &Machine, map: &Map) -> Vec<Vec<bool>> {
    let mut ok: Vec<Vec<bool>> = map.stays.iter().map(|s| vec![false; s.len()]).collect();
    for (v, ss) in map.stays.iter().enumerate() {
        for (k, s) in ss.iter().enumerate() {
            ok[v][k] = match flow.producer(v) {
                Some(p) => s.from == map.ops[p].end && m.reaches(map.ops[p].exec, s.at),
                None => s.from == 0,
            };
        }
    }
    loop {
        let mut grew = false;
        for mv in &map.moves {
            let v = mv.value;
            let from_ok = map.stays[v]
                .iter()
                .enumerate()
                .any(|(j, s)| ok[v][j] && s.at == mv.from && holds(s, mv.start, mv.end));
            if !from_ok {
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

/// Bytes of the values other than `skip` that hold `t` at `q`.
fn held(flow: &Flow, map: &Map, q: PlaceAt, t: Time, skip: &[ValueId]) -> u64 {
    (0..flow.values.len())
        .filter(|v| !skip.contains(v))
        .filter(|&v| {
            map.stays[v]
                .iter()
                .any(|s| s.at == q && s.from <= t && t < s.to)
        })
        .map(|v| flow.values[v].bytes)
        .sum()
}

/// **The check.** Empty means the map is a map: the right shape and laws 1, 4
/// and 5 (strict `(C1)` on every place).
pub fn check(flow: &Flow, m: &Machine, map: &Map) -> Vec<Violation> {
    check_with(flow, m, map, CheckMode::Strict)
}

/// [`check`] with an explicit [`CheckMode`].
pub fn check_with(flow: &Flow, m: &Machine, map: &Map, mode: CheckMode) -> Vec<Violation> {
    let bad = shape(flow, m, map);
    if !bad.is_empty() {
        return bad;
    }
    let ok = sourced(flow, m, map);
    let mut out = Vec::new();
    paths(flow, m, map, &ok, &mut out);
    capacity(flow, m, map, mode, &mut out);
    independence(flow, m, map, &ok, mode, &mut out);
    out
}

/// Law 1.
fn paths(flow: &Flow, m: &Machine, map: &Map, ok: &[Vec<bool>], out: &mut Vec<Violation>) {
    for (i, fo) in flow.ops.iter().enumerate() {
        let o = map.ops[i];
        let mut reads = fo.reads.clone();
        reads.sort_unstable();
        reads.dedup();
        for &v in &reads {
            // A value of zero bytes only orders: no stay to reach.
            let covered = flow.values[v].bytes == 0
                || map.stays[v]
                    .iter()
                    .any(|s| holds(s, o.start, o.end) && m.reaches(o.exec, s.at));
            if !covered {
                out.push(Violation::Unreached { op: i, value: v });
            }
            if let Some(p) = flow.producer(v) {
                if o.start < map.ops[p].end {
                    out.push(Violation::Causality { op: i, value: v });
                }
            }
        }
        for &w in &fo.writes {
            if flow.values[w].bytes > 0
                && !map.stays[w]
                    .iter()
                    .any(|s| s.from == o.end && m.reaches(o.exec, s.at))
            {
                out.push(Violation::Unwritten { op: i, value: w });
            }
        }
    }
    for (v, ss) in ok.iter().enumerate() {
        for (k, &good) in ss.iter().enumerate() {
            if !good {
                out.push(Violation::Unsourced { value: v, stay: k });
            }
        }
    }
    let edges = m.moves();
    for (k, mv) in map.moves.iter().enumerate() {
        if !edges.iter().any(|&e| m.joins(e, mv.from, mv.to)) {
            out.push(Violation::NoEdge { mv: k });
        }
    }
}

/// Law 4.
fn capacity(flow: &Flow, m: &Machine, map: &Map, mode: CheckMode, out: &mut Vec<Violation>) {
    for a in 0..map.ops.len() {
        for b in a + 1..map.ops.len() {
            let (x, y) = (map.ops[a], map.ops[b]);
            if x.start < x.end
                && y.start < y.end
                && overlaps((x.start, x.end), (y.start, y.end))
                && m.covers(x.exec, y.exec)
            {
                out.push(Violation::Busy { a, b });
            }
        }
    }
    let mut times: HashMap<PlaceAt, Vec<Time>> = HashMap::new();
    for ss in &map.stays {
        for s in ss {
            times.entry(s.at).or_default().push(s.from);
        }
    }
    let mut places: Vec<PlaceAt> = times.keys().copied().collect();
    places.sort();
    for q in places {
        if is_soft_cache(m, q.place, mode) {
            continue;
        }
        let mut ts = times[&q].clone();
        ts.sort_unstable();
        ts.dedup();
        let room = m.room(q.place);
        if let Some((t, bytes)) = ts
            .into_iter()
            .map(|t| (t, held(flow, map, q, t, &[])))
            .find(|&(_, b)| b > room)
        {
            out.push(Violation::Over {
                place: q,
                at: t,
                bytes,
                room,
            });
        }
    }
}

/// Law 5: could `o` have started at `t`?
fn could_start(
    flow: &Flow,
    m: &Machine,
    map: &Map,
    ok: &[Vec<bool>],
    mode: CheckMode,
    o: FlowOpId,
    t: Time,
) -> bool {
    let (fo, at) = (&flow.ops[o], map.ops[o]);
    let d = at.end - at.start;
    for &v in &fo.reads {
        if let Some(p) = flow.producer(v) {
            if t < map.ops[p].end {
                return false;
            }
        }
        if flow.values[v].bytes > 0
            && !map.stays[v]
                .iter()
                .enumerate()
                .any(|(k, s)| ok[v][k] && holds(s, t, t + d) && m.reaches(at.exec, s.at))
        {
            return false;
        }
    }
    // An operation of no length runs during no interval (as `Busy` reads it):
    // neither `o` nor `p` of zero length overlaps another operation.
    let busy = d > 0
        && map.ops.iter().enumerate().any(|(j, p)| {
            j != o
                && p.start < p.end
                && m.covers(p.exec, at.exec)
                && overlaps((t, t + d), (p.start, p.end))
        });
    if busy {
        return false;
    }
    // Every place instance where one of `o`'s writes first stays, with the
    // writes that land there (each once, its first stay's end): started at
    // `t`, they all land at `t + d` together.
    let mut firsts: Vec<(PlaceAt, Vec<(ValueId, Time)>)> = Vec::new();
    for &w in &fo.writes {
        for s in map.stays[w]
            .iter()
            .filter(|s| s.from == at.end && m.reaches(at.exec, s.at))
        {
            let at_q = match firsts.iter().position(|(q, _)| *q == s.at) {
                Some(i) => &mut firsts[i].1,
                None => {
                    firsts.push((s.at, Vec::new()));
                    &mut firsts.last_mut().expect("pushed").1
                }
            };
            match at_q.iter_mut().find(|(v, _)| *v == w) {
                Some(e) => e.1 = e.1.max(s.to),
                None => at_q.push((w, s.to)),
            }
        }
    }
    for (q, ws) in &firsts {
        if is_soft_cache(m, q.place, mode) {
            continue;
        }
        let room = m.room(q.place);
        let mine: Vec<ValueId> = ws.iter().map(|&(w, _)| w).collect();
        // The writes would stay from `t + d` to where they stayed until:
        // others arriving in between count.
        let until = ws.iter().map(|&(_, to)| to).max().unwrap_or(0);
        let mut instants = vec![t + d];
        for ss in &map.stays {
            instants.extend(ss.iter().filter(|x| x.at == *q).map(|x| x.from));
        }
        let landed = |u: Time| -> u64 {
            ws.iter()
                .filter(|&&(w, to)| {
                    u < to
                        || map.stays[w]
                            .iter()
                            .any(|x| x.at == *q && x.from <= u && u < x.to)
                })
                .map(|&(w, _)| flow.values[w].bytes)
                .sum()
        };
        let over = instants
            .into_iter()
            .filter(|&u| t + d <= u && u < until.max(t + d + 1))
            .any(|u| held(flow, map, *q, u, &mine) + landed(u) > room);
        if over {
            return false;
        }
    }
    true
}

/// Earliest `t < map.ops[o].start` at which `o` could have started under `mode`,
/// if any (`None` when `o` satisfies Law 5).
pub(crate) fn earliest_earlier_start(
    flow: &Flow,
    m: &Machine,
    map: &Map,
    ok: &[Vec<bool>],
    mode: CheckMode,
    o: FlowOpId,
) -> Option<Time> {
    let fo = &flow.ops[o];
    let at = map.ops[o];
    if at.start == 0 {
        return None;
    }
    // Lower bound on any valid start of `o`: every read's producer end and
    // earliest sourced stay reached by `at.exec`.
    let mut lb: Time = 0;
    for &v in &fo.reads {
        if let Some(p) = flow.producer(v) {
            lb = lb.max(map.ops[p].end);
        }
        if flow.values[v].bytes > 0 {
            let earliest_stay = map.stays[v]
                .iter()
                .enumerate()
                .filter(|&(k, s)| ok[v][k] && m.reaches(at.exec, s.at))
                .map(|(_, s)| s.from)
                .min()?;
            lb = lb.max(earliest_stay);
        }
    }
    if at.start <= lb {
        return None;
    }
    let d = at.end - at.start;
    let mut cand: Vec<Time> = vec![lb];
    for &v in &fo.reads {
        cand.extend(
            map.stays[v]
                .iter()
                .enumerate()
                .filter(|&(k, s)| {
                    ok[v][k] && m.reaches(at.exec, s.at) && lb <= s.from && s.from < at.start
                })
                .map(|(_, s)| s.from),
        );
    }
    for (j, p) in map.ops.iter().enumerate() {
        if j != o && m.covers(p.exec, at.exec) && lb <= p.end && p.end < at.start {
            cand.push(p.end);
        }
    }
    // Only stays at places where `o`'s writes first land can free write room.
    let mut write_places: Vec<PlaceAt> = Vec::new();
    for &w in &fo.writes {
        for s in map.stays[w]
            .iter()
            .filter(|s| s.from == at.end && m.reaches(at.exec, s.at))
        {
            if !write_places.contains(&s.at) {
                write_places.push(s.at);
            }
        }
    }
    if !write_places.is_empty() {
        for ss in &map.stays {
            for s in ss {
                if s.to >= d && write_places.contains(&s.at) {
                    let t = s.to - d;
                    if lb <= t && t < at.start {
                        cand.push(t);
                    }
                }
            }
        }
    }
    cand.sort_unstable();
    cand.dedup();
    cand.into_iter()
        .find(|&t| could_start(flow, m, map, ok, mode, o, t))
}

fn independence(
    flow: &Flow,
    m: &Machine,
    map: &Map,
    ok: &[Vec<bool>],
    mode: CheckMode,
    out: &mut Vec<Violation>,
) {
    for o in 0..flow.ops.len() {
        if earliest_earlier_start(flow, m, map, ok, mode, o).is_some() {
            out.push(Violation::Needless { op: o });
        }
    }
}
