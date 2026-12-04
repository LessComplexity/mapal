//! clock-order: which morphisms and functions read the clock.
//!
//! A helper kept as a call (one with a loop is never inlined) may read the
//! clock — a bracket of its own, a loop timing each trip. Its caller's walks
//! treat the call as a read: the work written before it runs before it, the
//! work written after it after (`topo_order`'s cuts, `clock_epoch`,
//! `path_plan`'s fences), as for a `TimeMs` of the caller's own.

use super::*;

impl CategoryIr {
    /// Whether morphism `m` reads the clock: a `TimeMs`, or a `Call` of a
    /// function that reads it ([`Self::fn_reads_clock`]).
    pub fn reads_clock(&self, m: MorphismId) -> bool {
        match self.morphisms[m].op {
            Operation::TimeMs => true,
            Operation::Call(g) => self.fn_reads_clock(g),
            _ => false,
        }
    }

    /// Whether `task` is a clock task of a [`PathPlan`]: one `TimeMs` alone
    /// (`path_plan`: a clock read off every loop is a task, its fence its
    /// dependency edges — every task entirely after it depends on it).
    pub fn clock_task(&self, task: &Task) -> bool {
        matches!(&task.kind, TaskKind::Seq { morphisms }
            if matches!(morphisms[..], [m] if self.morphisms[m].op == Operation::TimeMs))
    }

    /// Whether running `f` reads the clock: a `TimeMs` of its own, or a call
    /// of a function that reads it, through any chain of calls. A map or fold
    /// body cannot (it takes no token). Stored on the graph once, for every
    /// function.
    pub fn fn_reads_clock(&self, f: FuncId) -> bool {
        self.facts
            .clock_reads
            .get_or_init(|| self.fn_clock_reads_compute())
            .get(f)
            .copied()
            .unwrap_or(false)
    }

    fn fn_clock_reads_compute(&self) -> SecondaryMap<FuncId, bool> {
        let mut reads: SecondaryMap<FuncId, bool> = SecondaryMap::new();
        let mut callers: SecondaryMap<FuncId, Vec<FuncId>> = SecondaryMap::new();
        for (f, _) in self.funcs() {
            reads.insert(f, false);
            callers.insert(f, Vec::new());
        }
        let mut work: Vec<FuncId> = Vec::new();
        for (f, def) in self.funcs() {
            for &m in &def.morphisms {
                match self.morphisms[m].op {
                    Operation::TimeMs if !reads[f] => {
                        reads[f] = true;
                        work.push(f);
                    }
                    Operation::Call(g) => {
                        if let Some(list) = callers.get_mut(g) {
                            list.push(f);
                        }
                    }
                    _ => {}
                }
            }
        }
        while let Some(g) = work.pop() {
            for &f in &callers[g] {
                if !reads[f] {
                    reads[f] = true;
                    work.push(f);
                }
            }
        }
        reads
    }
}
