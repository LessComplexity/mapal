//! **Modulo-scheduled (pipelined) loops** (`PeriodicMap`, ADR-0055 D5.3).
//!
//! Sequential iteration `β^n` via [`Map::then`] barriers between every trip
//! (`dur(β^n) = n · dur(β)`, Proposition 6.6). A [`PeriodicMap`] pipelines
//! trips at initiation interval `ii < body_map.span()` with up to `depth`
//! overlapping trips in flight, giving `span(unfold(n)) = (n - 1) · ii + body_span`
//! while preserving Laws 1 and 4 across every finite unfolding `unfold(n)`.

use super::{
    CheckMode, Flow, FlowOp, Law, Map, MoveAt, OpAt, Stay, Time, ValueId, Violation, check_with,
};
use crate::machine::Machine;

/// A periodic (modulo-scheduled) map of a loop body.
///
/// Trip `k` (`0 <= k < n`) starts at tick `k * ii`. Loop-carried pairs
/// `(prev_out, next_in)` connect trip `k - 1`'s produced value `prev_out`
/// directly to trip `k`'s input `next_in` without an inter-trip barrier,
/// provided `prev_out` is ready by tick `ii` of its trip and stays live into
/// trip `k` at the same place instance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PeriodicMap {
    pub body: Flow,
    pub body_map: Map,
    /// `(prev_trip_output, next_trip_input)` value ids inside `body`.
    pub carried: Vec<(ValueId, ValueId)>,
    /// Initiation interval between consecutive trips (ticks, `>= 1`).
    pub ii: Time,
    /// Pipeline depth (ring stages simultaneously in flight, `>= 1`).
    pub depth: usize,
}

impl PeriodicMap {
    /// Expected span of an `n`-trip unfolding (`0` when `n == 0`).
    pub fn unfolded_span(&self, trips: usize) -> Time {
        if trips == 0 {
            return 0;
        }
        ((trips - 1) as Time)
            .saturating_mul(self.ii)
            .saturating_add(self.body_map.span())
    }

    /// Unfold `self` for `trips` iterations into a concrete `(Flow, Map)`.
    /// Returns `None` if `ii == 0`, `depth == 0`, any carried link is invalid
    /// (out of range, non-input target, mismatched bytes), or a carried value's
    /// stays cannot meet the next trip's boundary stay at the same place.
    pub fn unfold(&self, trips: usize) -> Option<(Flow, Map)> {
        if self.ii == 0 || self.depth == 0 || self.body.check().is_err() {
            return None;
        }
        if self.body_map.ops.len() != self.body.ops.len()
            || self.body_map.stays.len() != self.body.values.len()
        {
            return None;
        }
        for &(vp, vn) in &self.carried {
            if vp >= self.body.values.len()
                || vn >= self.body.values.len()
                || self.body.producer(vn).is_some()
                || self.body.values[vp].bytes != self.body.values[vn].bytes
            {
                return None;
            }
        }
        if trips == 0 {
            return Some((Flow::default(), Map::empty()));
        }
        if trips == 1 {
            return Some((self.body.clone(), self.body_map.clone()));
        }
        let mut flow = self.body.clone();
        let mut map = self.body_map.clone();
        // Global value ids of the most recent trip (`k - 1`).
        let mut prev_ids: Vec<ValueId> = (0..self.body.values.len()).collect();

        for k in 1..trips {
            let shift = (k as Time).checked_mul(self.ii)?;
            let link: Vec<(ValueId, ValueId)> = self
                .carried
                .iter()
                .map(|&(vp, vn)| (prev_ids[vp], vn))
                .collect();
            let at = flow.then_ids(&self.body, &link);
            let nf = flow.values.len();
            // Extend `flow`.
            for (vg, v) in self.body.values.iter().enumerate() {
                let is_linked = link.iter().any(|&(_, target)| target == vg);
                if !is_linked {
                    flow.values.push(*v);
                }
            }
            for o in &self.body.ops {
                flow.ops.push(FlowOp {
                    reads: o.reads.iter().map(|&v| at[v]).collect(),
                    writes: o.writes.iter().map(|&v| at[v]).collect(),
                    work: o.work,
                });
            }
            // Extend `map`.
            map.stays.resize(flow.values.len(), Vec::new());
            map.ops.extend(self.body_map.ops.iter().map(|o| OpAt {
                exec: o.exec,
                start: o.start + shift,
                end: o.end + shift,
            }));
            for (vg, ss) in self.body_map.stays.iter().enumerate() {
                let v = at[vg];
                let is_linked = at[vg] < nf && link.iter().any(|&(_, target)| target == vg);
                let is_input = self.body.producer(vg).is_none();
                for s in ss {
                    let (from, to) = (s.from + shift, s.to + shift);
                    if is_linked && s.from == 0 {
                        // Merge into a stay of `v` at `s.at` from trip `k - 1`
                        // that began no later than `shift`.
                        let prev_stay = map.stays[v]
                            .iter_mut()
                            .rev()
                            .find(|ps| ps.at == s.at && ps.from <= shift)?;
                        prev_stay.to = prev_stay.to.max(to);
                        continue;
                    }
                    let from = if is_input && !is_linked && s.from == 0 {
                        0
                    } else {
                        from
                    };
                    map.stays[v].push(Stay { at: s.at, from, to });
                }
            }
            map.moves
                .extend(self.body_map.moves.iter().map(|mv| MoveAt {
                    value: at[mv.value],
                    from: mv.from,
                    to: mv.to,
                    start: mv.start + shift,
                    end: mv.end + shift,
                }));
            prev_ids = at;
        }
        Some((flow, map))
    }

    /// Check steady-state validity (Laws 1 and 4) of `self` on `m` under `mode`
    /// by verifying the `depth.max(2) + 1` trip unfolding (where `depth` trips
    /// overlap simultaneously, exercising all cross-trip causality, `(C1)` ring
    /// occupancy, and `(C2)` modulo executor conflicts).
    pub fn check(&self, m: &Machine, mode: CheckMode) -> Vec<Violation> {
        if self.ii == 0 || self.depth == 0 {
            return vec![Violation::Shape(format!(
                "periodic map needs ii > 0 and depth > 0 (got ii={}, depth={})",
                self.ii, self.depth
            ))];
        }
        // Check cross-trip causality on carried values directly.
        for &(vp, vn) in &self.carried {
            if let Some(p) = self.body.producer(vp) {
                if self.body_map.ops.get(p).is_some_and(|o| o.end > self.ii) {
                    return vec![Violation::Causality { op: p, value: vn }];
                }
            }
        }
        let window = self.depth.max(2) + 1;
        let Some((flow, map)) = self.unfold(window) else {
            return vec![Violation::Shape(
                "periodic map failed to unfold (invalid carried links or mismatched boundary stays)"
                    .into(),
            )];
        };
        check_with(&flow, m, &map, mode)
            .into_iter()
            .filter(|v| v.law() != Some(Law::Independence))
            .collect()
    }
}
