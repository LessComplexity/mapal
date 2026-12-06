//! The dataflow as the map reads it.

use super::{FlowOpId, ValueId};

/// A value: bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Value {
    pub bytes: u64,
}

/// An operation: the values it reads and writes, and its work.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlowOp {
    pub reads: Vec<ValueId>,
    pub writes: Vec<ValueId>,
    pub work: u64,
}

/// A DAG of operations over values; a value is written by at most one
/// operation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Flow {
    pub values: Vec<Value>,
    pub ops: Vec<FlowOp>,
}

/// One way a [`Flow`] is not a dataflow.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FlowError {
    /// An operation names a value that does not exist.
    Id { op: FlowOpId, value: ValueId },
    /// Two operations write one value.
    TwoWriters { value: ValueId },
    /// An operation reads a value it writes.
    SelfRead { op: FlowOpId, value: ValueId },
    /// The reads-what-is-written relation has a cycle.
    Cycle,
}

impl Flow {
    /// Ids in range; a value written at most once; no operation reads what it
    /// writes; acyclic.
    pub fn check(&self) -> Result<(), FlowError> {
        let n = self.values.len();
        let mut writer: Vec<Option<FlowOpId>> = vec![None; n];
        for (i, o) in self.ops.iter().enumerate() {
            for &v in o.reads.iter().chain(&o.writes) {
                if v >= n {
                    return Err(FlowError::Id { op: i, value: v });
                }
            }
            for &v in &o.writes {
                if writer[v].is_some() {
                    return Err(FlowError::TwoWriters { value: v });
                }
                writer[v] = Some(i);
            }
        }
        for (i, o) in self.ops.iter().enumerate() {
            if let Some(&v) = o.reads.iter().find(|v| writer[**v] == Some(i)) {
                return Err(FlowError::SelfRead { op: i, value: v });
            }
        }
        // Kahn: every operation leaves once its producers have.
        let mut waiting: Vec<usize> = self
            .ops
            .iter()
            .map(|o| {
                let mut ps: Vec<usize> = o.reads.iter().filter_map(|&v| writer[v]).collect();
                ps.sort_unstable();
                ps.dedup();
                ps.len()
            })
            .collect();
        let mut ready: Vec<usize> = (0..self.ops.len()).filter(|&i| waiting[i] == 0).collect();
        let mut left = 0;
        while let Some(p) = ready.pop() {
            left += 1;
            let mut seen = Vec::new();
            for (i, o) in self.ops.iter().enumerate() {
                let reads_p = o.reads.iter().any(|&v| writer[v] == Some(p));
                if reads_p && !seen.contains(&i) {
                    seen.push(i);
                    waiting[i] -= 1;
                    if waiting[i] == 0 {
                        ready.push(i);
                    }
                }
            }
        }
        if left == self.ops.len() {
            Ok(())
        } else {
            Err(FlowError::Cycle)
        }
    }

    /// The operation that writes `v`.
    pub fn producer(&self, v: ValueId) -> Option<FlowOpId> {
        self.ops.iter().position(|o| o.writes.contains(&v))
    }

    /// Values no operation writes.
    pub fn inputs(&self) -> Vec<ValueId> {
        (0..self.values.len())
            .filter(|&v| self.producer(v).is_none())
            .collect()
    }

    /// Values no operation reads.
    pub fn outputs(&self) -> Vec<ValueId> {
        (0..self.values.len())
            .filter(|&v| !self.ops.iter().any(|o| o.reads.contains(&v)))
            .collect()
    }

    /// `a` transitively reads what `b` writes.
    pub fn depends(&self, a: FlowOpId, b: FlowOpId) -> bool {
        let mut seen = vec![false; self.ops.len()];
        let mut stack = vec![a];
        while let Some(o) = stack.pop() {
            for &v in &self.ops[o].reads {
                if let Some(p) = self.producer(v) {
                    if p == b {
                        return true;
                    }
                    if !seen[p] {
                        seen[p] = true;
                        stack.push(p);
                    }
                }
            }
        }
        false
    }

    /// Neither depends on the other.
    pub fn independent(&self, a: FlowOpId, b: FlowOpId) -> bool {
        a != b && !self.depends(a, b) && !self.depends(b, a)
    }

    /// Where each of `g`'s values is in `g ∘ f`: a linked value is `f`'s (the
    /// first link of it wins), the others follow `f`'s values in `g`'s order.
    pub fn then_ids(&self, g: &Flow, link: &[(ValueId, ValueId)]) -> Vec<ValueId> {
        let mut at: Vec<Option<ValueId>> = vec![None; g.values.len()];
        for &(vf, vg) in link {
            if at[vg].is_none() {
                at[vg] = Some(vf);
            }
        }
        let mut next = self.values.len();
        at.into_iter()
            .map(|a| {
                a.unwrap_or_else(|| {
                    next += 1;
                    next - 1
                })
            })
            .collect()
    }

    /// `g ∘ f`: for each `(vf, vg)` in `link`, `f`'s value `vf` is `g`'s input
    /// `vg` and keeps `f`'s id; `g`'s other values follow `f`'s in `g`'s
    /// order; `g`'s operations follow `f`'s.
    pub fn then(&self, g: &Flow, link: &[(ValueId, ValueId)]) -> Flow {
        let at = self.then_ids(g, link);
        let mut out = self.clone();
        let linked = |vg: ValueId| at[vg] < self.values.len() && link.iter().any(|l| l.1 == vg);
        for (vg, v) in g.values.iter().enumerate() {
            if !linked(vg) {
                out.values.push(*v);
            }
        }
        for o in &g.ops {
            out.ops.push(FlowOp {
                reads: o.reads.iter().map(|&v| at[v]).collect(),
                writes: o.writes.iter().map(|&v| at[v]).collect(),
                work: o.work,
            });
        }
        out
    }
}
