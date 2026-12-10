//! **Constructive Law 5 tightening** (Lean `Tight.lean`, Proposition 8.1).
//!
//! Any valid map (Laws 1 and 4) of a finite flow can be tightened into a map
//! that also satisfies Law 5 (`Needless`-free) without changing executors,
//! moves, operation durations, or increasing `dur()`. Each step advances one
//! operation `o` to an earlier `t < o.start` where it `could_start`, shifting
//! the stays that follow `o` to begin at `t + d`. Because `sum(o.start)`
//! strictly decreases each step, the loop always terminates.

use super::check::{earliest_earlier_start, sourced};
use super::{CheckMode, Flow, FlowOpId, Map, Time};
use crate::machine::Machine;

/// Advance operation `o` to start at `t < map.ops[o].start`, moving the stays
/// that follow `o` (values written by `o`, beginning at `o`'s old end at a
/// place `o`'s executor reaches) to begin at `t + (o.end - o.start)`.
fn advance(flow: &Flow, m: &Machine, map: &mut Map, o: FlowOpId, t: Time) {
    let old = map.ops[o];
    let d = old.end - old.start;
    let new_end = t + d;
    map.ops[o].start = t;
    map.ops[o].end = new_end;
    for &w in &flow.ops[o].writes {
        for s in &mut map.stays[w] {
            if s.from == old.end && m.reaches(old.exec, s.at) {
                s.from = new_end;
            }
        }
    }
}

impl Map {
    /// Tighten `self` into a Law-5-valid active schedule under `mode`
    /// (Lean Proposition 8.1). Preserves Laws 1 and 4 (for any map that starts
    /// with them), executors, moves, operation durations, and `dur() <= orig.dur()`.
    pub fn tighten(&self, flow: &Flow, m: &Machine, mode: CheckMode) -> Map {
        let mut cur = self.clone();
        if flow.check().is_err()
            || cur.ops.len() != flow.ops.len()
            || cur.stays.len() != flow.values.len()
        {
            return cur;
        }
        // Each iteration strictly decreases `sum(op.start)`, so termination is
        // guaranteed. Bound explicitly against malformed inputs with non-finite ops.
        loop {
            let ok = sourced(flow, m, &cur);
            let mut best: Option<(Time, FlowOpId)> = None;
            for o in 0..flow.ops.len() {
                if let Some(t) = earliest_earlier_start(flow, m, &cur, &ok, mode, o) {
                    if best.is_none_or(|(bt, _)| t < bt) {
                        best = Some((t, o));
                    }
                }
            }
            match best {
                Some((t, o)) => advance(flow, m, &mut cur, o, t),
                None => return cur,
            }
        }
    }
}
