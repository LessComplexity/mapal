//! Value renaming and input-aliasing morphisms (Lean `PMap.rename_valid`).
//!
//! A [`Renaming`] maps each value id of a [`Flow`] to a target value id.
//! Renaming is valid whenever merged values are inputs of the same byte size
//! (merging written values would violate single-writer `(F1)`). Merging inputs
//! preserves Laws 1 and 4 — `(C1)` counts bytes once per distinct value id, so
//! aliasing inputs can only reduce or keep peak room; splitting an input can
//! double room and is therefore not a general morphism of maps.

use super::{Flow, FlowOp, Map, MoveAt, Stay, Value, ValueId};

/// A mapping `old_id -> new_id` on a flow's values (`0..new_len`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Renaming {
    pub map: Vec<ValueId>,
}

impl Renaming {
    /// Number of target value ids (`max(map) + 1`, or `0` if empty).
    pub fn target_len(&self) -> usize {
        self.map.iter().copied().max().map_or(0, |m| m + 1)
    }

    /// Whether `self` is a valid renaming/input-aliasing morphism for `flow`:
    /// - length matches `flow.values.len()`;
    /// - every target id `0..target_len()` is hit (surjective onto dense ids);
    /// - any two distinct values mapped to the same target id are both inputs
    ///   (`flow.producer(v).is_none()`) and have equal byte size.
    pub fn is_merge(&self, flow: &Flow) -> bool {
        if self.map.len() != flow.values.len() {
            return false;
        }
        let n = self.target_len();
        let mut seen: Vec<Option<ValueId>> = vec![None; n];
        for (v, &t) in self.map.iter().enumerate() {
            if t >= n {
                return false;
            }
            if let Some(prev) = seen[t] {
                if flow.values[prev].bytes != flow.values[v].bytes
                    || flow.producer(prev).is_some()
                    || flow.producer(v).is_some()
                {
                    return false;
                }
            } else {
                seen[t] = Some(v);
            }
        }
        seen.iter().all(Option::is_some)
    }
}

impl Flow {
    /// Apply a valid [`Renaming`] (bijection or input-aliasing merge) to `self`.
    /// Returns `None` if `!r.is_merge(self)` or the resulting flow fails
    /// [`Flow::check`].
    pub fn rename(&self, r: &Renaming) -> Option<Flow> {
        if !r.is_merge(self) {
            return None;
        }
        let n = r.target_len();
        let mut values = vec![Value { bytes: 0 }; n];
        for (v, &t) in r.map.iter().enumerate() {
            values[t] = self.values[v];
        }
        let ops = self
            .ops
            .iter()
            .map(|o| FlowOp {
                reads: o.reads.iter().map(|&v| r.map[v]).collect(),
                writes: o.writes.iter().map(|&v| r.map[v]).collect(),
                work: o.work,
            })
            .collect();
        let out = Flow { values, ops };
        out.check().ok()?;
        Some(out)
    }
}

impl Map {
    /// Lift a valid [`Renaming`] on `flow` to `self` (Lean `PMap.rename_valid`):
    /// preserves Laws 1 and 4 and never increases `(C1)` occupancy.
    pub fn rename(&self, flow: &Flow, r: &Renaming) -> Option<Map> {
        if !r.is_merge(flow) || self.stays.len() != flow.values.len() {
            return None;
        }
        let n = r.target_len();
        let mut stays: Vec<Vec<Stay>> = vec![Vec::new(); n];
        for (v, ss) in self.stays.iter().enumerate() {
            let dst = &mut stays[r.map[v]];
            for &s in ss {
                if !dst.contains(&s) {
                    dst.push(s);
                }
            }
        }
        let mut moves: Vec<MoveAt> = Vec::with_capacity(self.moves.len());
        for &mv in &self.moves {
            if mv.value >= flow.values.len() {
                return None;
            }
            let mapped = MoveAt {
                value: r.map[mv.value],
                ..mv
            };
            if !moves.contains(&mapped) {
                moves.push(mapped);
            }
        }
        Some(Map {
            ops: self.ops.clone(),
            stays,
            moves,
        })
    }
}
