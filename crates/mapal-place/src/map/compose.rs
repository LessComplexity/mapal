//! Law 2's morphisms: `Map::then` and `Map::restrict`, and the instance chain
//! the glue of `then` runs along.

use super::{Flow, FlowOpId, Map, MoveAt, OpAt, Stay, Time, ValueId};
use crate::graph::{MoveEdge, PlaceAt};
use crate::machine::Machine;

/// A chain of move edges and the instances between, from `from` to `to`: the
/// places are those of [`Machine::path`], each edge joins its two instances
/// (the first joined instance of each intermediate place that lets the rest
/// follow). `Some(vec![])` for the same instance; none when no chain exists.
pub fn instance_chain(m: &Machine, from: PlaceAt, to: PlaceAt) -> Option<Vec<(MoveEdge, PlaceAt)>> {
    if from == to {
        return Some(Vec::new());
    }
    let path = m.path(from.place, to.place)?;
    if path.is_empty() {
        // Two instances of one place: no edge joins them.
        return None;
    }
    // `dead[i]` holds the instances after which edge `i` cannot be completed.
    let mut dead: Vec<Vec<u64>> = vec![Vec::new(); path.len()];
    fn go(
        m: &Machine,
        path: &[MoveEdge],
        i: usize,
        cur: PlaceAt,
        to: PlaceAt,
        dead: &mut Vec<Vec<u64>>,
    ) -> Option<Vec<(MoveEdge, PlaceAt)>> {
        let e = path[i];
        if i + 1 == path.len() {
            return m.joins(e, cur, to).then(|| vec![(e, to)]);
        }
        for index in 0..m.place_instances(e.to) {
            if dead[i].contains(&index) {
                continue;
            }
            let next = PlaceAt { place: e.to, index };
            if m.joins(e, cur, next) {
                if let Some(mut rest) = go(m, path, i + 1, next, to, dead) {
                    rest.insert(0, (e, next));
                    return Some(rest);
                }
                dead[i].push(index);
            }
        }
        None
    }
    go(m, &path, 0, from, to, &mut dead)
}

impl Map {
    /// The identity of `then`: no operation, no value.
    pub fn empty() -> Map {
        Map::default()
    }

    /// The last end of an operation or a move.
    pub fn span(&self) -> Time {
        let o = self.ops.iter().map(|o| o.end);
        let v = self.moves.iter().map(|v| v.end);
        o.chain(v).max().unwrap_or(0)
    }

    /// The map of `g ∘ f` (law 2) from `self`, a map of `f`, and `next`, a map
    /// of `g`: `next` shifted to start when `self` ends plus the glue, and the
    /// glue — for each link, moves along [`Machine::path`] from where `self`
    /// leaves the value (its stay with the latest end) to where `next`
    /// expects it (each stay beginning at 0), one after another from
    /// `self.span()`. The same instance: the two stays become one. A true
    /// input of `g` has its initial stay extended back to 0. The span is
    /// `self.span()` plus the longest link's glue plus `next.span()`. None
    /// when a linked value has no stay in `self`, or no chain of joined
    /// instances.
    pub fn then(
        &self,
        f: &Flow,
        next: &Map,
        g: &Flow,
        link: &[(ValueId, ValueId)],
        m: &Machine,
        move_ticks: &dyn Fn(MoveEdge, u64) -> Time,
    ) -> Option<Map> {
        let at = f.then_ids(g, link);
        let nf = f.values.len();
        let nv = at.iter().copied().max().map_or(nf, |x| (x + 1).max(nf));
        let s0 = self.span();
        let linked = |vg: ValueId| at[vg] < nf;
        // Plan every link's glue first: its chains and its length.
        struct Glue {
            vf: ValueId,
            leave: usize,
            target: PlaceAt,
            chain: Vec<(MoveEdge, PlaceAt)>,
        }
        let mut glues: Vec<Glue> = Vec::new();
        let mut seen: Vec<ValueId> = Vec::new();
        for &(vf, vg) in link {
            if at[vg] != vf || seen.contains(&vg) {
                continue;
            }
            seen.push(vg);
            if f.values[vf].bytes == 0 {
                // A value of zero bytes has no stay to carry: it only orders,
                // and `next` is already shifted past `self`.
                continue;
            }
            let mut targets: Vec<PlaceAt> = Vec::new();
            for s in next.stays[vg].iter().filter(|s| s.from == 0) {
                if !targets.contains(&s.at) {
                    targets.push(s.at);
                }
            }
            if targets.is_empty() {
                continue;
            }
            let ss = &self.stays[vf];
            let last = ss.iter().map(|s| s.to).max()?;
            let leave = ss.iter().rposition(|s| s.to == last)?;
            for target in targets {
                let chain = instance_chain(m, ss[leave].at, target)?;
                glues.push(Glue {
                    vf,
                    leave,
                    target,
                    chain,
                });
            }
        }
        let ticks = |gl: &Glue| -> Time {
            gl.chain
                .iter()
                .map(|&(e, _)| move_ticks(e, f.values[gl.vf].bytes))
                .sum()
        };
        let shift = s0 + glues.iter().map(ticks).max().unwrap_or(0);

        let mut out = Map {
            ops: self.ops.clone(),
            stays: self.stays.clone(),
            moves: self.moves.clone(),
        };
        out.stays.resize(nv, Vec::new());
        // The glue: moves, the leaving stay's extension, the intermediate
        // stays; the destination stay is `arrive` for each (value, place).
        let mut arrive: Vec<(ValueId, PlaceAt, Time)> = Vec::new();
        // The same instance: the leaving stay (its index) becomes `next`'s.
        let mut merged: Vec<(ValueId, PlaceAt, usize)> = Vec::new();
        for gl in &glues {
            let mut now = s0;
            let mut cur = out.stays[gl.vf][gl.leave].at;
            let bytes = f.values[gl.vf].bytes;
            let mut prev_end = None;
            for (k, &(e, to)) in gl.chain.iter().enumerate() {
                let end = now + move_ticks(e, bytes);
                out.moves.push(MoveAt {
                    value: gl.vf,
                    from: cur,
                    to,
                    start: now,
                    end,
                });
                if k == 0 {
                    let s = &mut out.stays[gl.vf][gl.leave];
                    s.to = s.to.max(end);
                } else {
                    out.stays[gl.vf].push(Stay {
                        at: cur,
                        from: prev_end.unwrap_or(now),
                        to: end,
                    });
                }
                prev_end = Some(end);
                now = end;
                cur = to;
            }
            match prev_end {
                Some(e) => arrive.push((gl.vf, gl.target, e)),
                None => merged.push((gl.vf, gl.target, gl.leave)),
            }
        }
        out.ops.extend(next.ops.iter().map(|o| OpAt {
            exec: o.exec,
            start: o.start + shift,
            end: o.end + shift,
        }));
        for (vg, ss) in next.stays.iter().enumerate() {
            let v = at[vg];
            let input = g.producer(vg).is_none();
            let mut done: Vec<PlaceAt> = Vec::new();
            for s in ss {
                let (from, to) = (s.from + shift, s.to + shift);
                if linked(vg) && s.from == 0 && !done.contains(&s.at) {
                    done.push(s.at);
                    if let Some(&(_, _, leave)) =
                        merged.iter().find(|&&(w, q, _)| w == v && q == s.at)
                    {
                        // The leaving stay becomes this one: it lasts
                        // through `next`'s, wherever it ended in `self`.
                        let l = &mut out.stays[v][leave];
                        l.to = l.to.max(to);
                        continue;
                    }
                    let from = arrive
                        .iter()
                        .find(|a| a.0 == v && a.1 == s.at)
                        .map_or(from, |a| a.2);
                    out.stays[v].push(Stay { at: s.at, from, to });
                    continue;
                }
                let from = if input && !linked(vg) && s.from == 0 {
                    0
                } else {
                    from
                };
                out.stays[v].push(Stay { at: s.at, from, to });
            }
        }
        out.moves.extend(next.moves.iter().map(|mv| MoveAt {
            value: at[mv.value],
            from: mv.from,
            to: mv.to,
            start: mv.start + shift,
            end: mv.end + shift,
        }));
        Some(out)
    }

    /// The part of the map on a dependence-closed set of operations: the
    /// sub-flow of `keep` (operations and the values they read or write,
    /// renumbered in order) and the map's stays, moves and operations on it.
    pub fn restrict(&self, flow: &Flow, keep: &[FlowOpId]) -> (Flow, Map) {
        let mut ops: Vec<FlowOpId> = keep.to_vec();
        ops.sort_unstable();
        ops.dedup();
        let mut vals: Vec<ValueId> = ops
            .iter()
            .flat_map(|&o| flow.ops[o].reads.iter().chain(&flow.ops[o].writes).copied())
            .collect();
        vals.sort_unstable();
        vals.dedup();
        let to_new = |v: ValueId| vals.iter().position(|&x| x == v);
        let sub = Flow {
            values: vals.iter().map(|&v| flow.values[v]).collect(),
            ops: ops
                .iter()
                .map(|&o| {
                    let fo = &flow.ops[o];
                    super::FlowOp {
                        reads: fo.reads.iter().filter_map(|&v| to_new(v)).collect(),
                        writes: fo.writes.iter().filter_map(|&v| to_new(v)).collect(),
                        work: fo.work,
                    }
                })
                .collect(),
        };
        let map = Map {
            ops: ops.iter().map(|&o| self.ops[o]).collect(),
            stays: vals.iter().map(|&v| self.stays[v].clone()).collect(),
            moves: self
                .moves
                .iter()
                .filter_map(|mv| to_new(mv.value).map(|value| MoveAt { value, ..*mv }))
                .collect(),
        };
        (sub, map)
    }
}
