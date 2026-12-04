//! `topo_order`'s two gates beyond dataflow, each a rule over the graph alone
//! (`loop_plan` reads `topo_order`): a deferred loop is entered once the
//! objects its loop reads from outside are complete, and a token-bearing
//! `Phi` follows what its arms read from outside (ADR-0053 G2, the arms fire
//! at the `Phi`; `loop_plan`'s decide cone follows the same edges), as does
//! a lowered guard's `Phi` for its arms' unused lines (step 2b). Both
//! only constrain the order: a function whose order already met them keeps
//! it byte for byte. Where a gate input is written after a clock read the
//! `Phi` precedes, the clock fences yield to the gate ([`Self::fence_caps`]).

use super::*;

impl CategoryIr {
    /// Each `LoopEnter` of `f` (`nodes`: its objects) with what its loop reads
    /// from outside: the objects outside its region — those reached from its
    /// merge without leaving by a `LoopExit`, and a `Phi`'s triple that waits
    /// on one (`waits`: its arms read the trip's state, so the `Phi` runs each
    /// trip, as `loop_plan`'s variant set has it) — that an edge into the
    /// region reads or such a triple waits on, its entry state aside.
    /// Graph-local (`loop_plan` reads `topo_order`). Empty for a function
    /// with fewer than two loops: an input is late only behind another loop.
    pub(super) fn loop_inputs(
        &self,
        f: FuncId,
        nodes: &[ObjectId],
        waits: &SecondaryMap<ObjectId, Vec<ObjectId>>,
    ) -> SecondaryMap<MorphismId, Vec<ObjectId>> {
        let mut out = SecondaryMap::new();
        let enters: Vec<MorphismId> = nodes
            .iter()
            .flat_map(|&o| self.in_edges(o).iter().copied())
            .filter(|&m| self.morphisms[m].op == Operation::LoopEnter)
            .collect();
        if enters.len() < 2 {
            return out;
        }
        let mut waiters: SecondaryMap<ObjectId, Vec<ObjectId>> = SecondaryMap::new();
        for (t, ds) in waits.iter() {
            for &d in ds {
                waiters
                    .entry(d)
                    .expect("a live object")
                    .or_default()
                    .push(t);
            }
        }
        for m in enters {
            let merge = self.morphisms[m].target;
            if self.owner.get(merge) != Some(&f) {
                continue;
            }
            let mut region: SecondaryMap<ObjectId, ()> = SecondaryMap::new();
            region.insert(merge, ());
            let mut stack = vec![merge];
            while let Some(o) = stack.pop() {
                for &e in self.out_edges(o) {
                    let x = &self.morphisms[e];
                    if x.op != Operation::LoopExit && region.insert(x.target, ()).is_none() {
                        stack.push(x.target);
                    }
                }
                for &t in waiters.get(o).into_iter().flatten() {
                    if region.insert(t, ()).is_none() {
                        stack.push(t);
                    }
                }
            }
            let mut inputs: Vec<ObjectId> = Vec::new();
            for o in region.keys() {
                for &e in self.in_edges(o) {
                    let x = &self.morphisms[e];
                    if e != m && !region.contains_key(x.source) {
                        inputs.push(x.source);
                    }
                }
                for &d in waits.get(o).into_iter().flatten() {
                    if !region.contains_key(d) {
                        inputs.push(d);
                    }
                }
            }
            inputs.sort_unstable();
            inputs.dedup();
            out.insert(m, inputs);
        }
        out
    }

    /// `topo_order`'s extra gates: each token-bearing `Phi`'s triple and the
    /// objects its arms read from outside ([`Self::token_arms`]), and each
    /// lowered guard's triple and what its arms' unused lines read
    /// ([`Self::arm_lines`], ADR-0053 step 2b) — work that fires at the `Phi`
    /// without being upstream of it.
    pub(super) fn topo_waits(&self, f: FuncId) -> SecondaryMap<ObjectId, Vec<ObjectId>> {
        let mut out: SecondaryMap<ObjectId, Vec<ObjectId>> = self
            .token_arms(f)
            .iter()
            .filter(|(_, a)| !a.inputs.is_empty())
            .map(|(phi, a)| (self.morphisms[phi].source, a.inputs.clone()))
            .collect();
        for (phi, l) in self.arm_lines(f).iter() {
            if l.inputs.is_empty() {
                continue;
            }
            let w = out
                .entry(self.morphisms[phi].source)
                .expect("a live triple")
                .or_default();
            w.extend_from_slice(&l.inputs);
            w.sort_unstable();
            w.dedup();
        }
        out
    }

    /// The clock fences' upper bound from the order (step-2 review, round 2):
    /// per morphism of `order` — a topological order of `order_preds`,
    /// `LoopBack` edges aside — the latest segment it may take, one before the
    /// `own` segment of every cut (`is_cut`) it must precede, through any
    /// chain of `order_preds`; members of one loop (`incident`, `None`
    /// outside every loop) share their least. Without a gate, work upstream
    /// of a cut is written before it, so no cap is below its own segment
    /// and the fence is unchanged; a token `Phi`'s arm input written after a
    /// clock the `Phi` precedes (its arms fire there and read it) runs before
    /// that clock — dataflow first, the written place next.
    pub(super) fn fence_caps(
        &self,
        order: &[MorphismId],
        own: &SecondaryMap<MorphismId, u32>,
        is_cut: impl Fn(MorphismId) -> bool,
        incident: impl Fn(MorphismId) -> Option<usize>,
        waits: &SecondaryMap<ObjectId, Vec<ObjectId>>,
    ) -> SecondaryMap<MorphismId, u32> {
        let mut cap: SecondaryMap<MorphismId, u32> = order.iter().map(|&m| (m, u32::MAX)).collect();
        loop {
            let mut changed = false;
            for &m in order.iter().rev() {
                let mut bound = cap[m];
                if is_cut(m) {
                    bound = bound.min(own[m].saturating_sub(1));
                }
                for p in self.order_preds(self.morphisms[m].source, waits) {
                    if self.morphisms[p].op == Operation::LoopBack {
                        continue;
                    }
                    if let Some(c) = cap.get_mut(p)
                        && *c > bound
                    {
                        *c = bound;
                        changed = true;
                    }
                }
            }
            let mut least: Vec<u32> = Vec::new();
            for &m in order {
                if let Some(i) = incident(m) {
                    if least.len() <= i {
                        least.resize(i + 1, u32::MAX);
                    }
                    least[i] = least[i].min(cap[m]);
                }
            }
            for &m in order {
                if let Some(i) = incident(m)
                    && cap[m] > least[i]
                {
                    cap[m] = least[i];
                    changed = true;
                }
            }
            if !changed {
                return cap;
            }
        }
    }

    /// The morphisms that must run before one reading `o`: its writers, and
    /// for a token `Phi`'s triple the writers of its arms' inputs (`waits`).
    pub(super) fn order_preds<'a>(
        &'a self,
        o: ObjectId,
        waits: &'a SecondaryMap<ObjectId, Vec<ObjectId>>,
    ) -> impl Iterator<Item = MorphismId> + 'a {
        let extra = waits.get(o).into_iter().flatten();
        self.in_edges(o)
            .iter()
            .copied()
            .chain(extra.flat_map(move |&d| self.in_edges(d).iter().copied()))
    }
}
