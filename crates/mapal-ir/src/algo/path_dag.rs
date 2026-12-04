//! `path_plan`'s task graph is a DAG (structure: a cycle is impossible, and
//! where the first grouping closes one, the plan says how it was removed —
//! never a silently dropped task).
//!
//! The dependency relation of a plan's tasks is dataflow (the task producing
//! each member's source) plus the clock fences (a clock read after every task
//! entirely before it in `topo_order`, before every task entirely after it).
//! The first grouping cuts scalar work into undirected components of its
//! dataflow; a component that reaches both a bulk task's input and, through
//! another of its members, the bulk task's output is before and after that
//! task — a cycle. The shape: a value one scalar morphism makes (an input
//! field's `Proj`, an element view) read by the `Pair` that builds a fold's
//! captures and by the `Pair` that builds a later map's captures, whose other
//! slot is computed from the fold's result (RMSNorm: `sum(x²)`, then
//! `x[i] · g[i] · scale`). Unbroken, a cyclic plan reached the backend's
//! sequential fallback: the whole program emitted single-threaded (CPU) and
//! without the plan's stream chains (GPU), the cycle's tasks unranked.
//!
//! A scalar component can also sit across a clock read without a cycle: a
//! value made before `t0` (an element view, a literal) read by the capture
//! glue of a map after it. Such a task is in neither half of the fence — its
//! earlier work runs inside the bracket, and a host read of that work before
//! the read (a print, a loop's entry state) waits for the clock task the host
//! runs only later: the host waits for itself. The same holds across a host
//! loop that reads the clock (clock-order: a `fence`, the loop's `LoopEnter`
//! position) and a host call of a helper that reads it (a `fence` at the
//! call): the work written after it is held until the host has run it
//! (`Task::release`), so a component across it would hold its earlier half
//! too.
//!
//! The repair, only on the tasks of a cycle and on scalar components across
//! a clock read (any other first grouping is the plan unchanged):
//! - **stage split**: each morphism's stage is the number of task boundaries
//!   on its longest path from the function's input — a bulk task, a loop, a
//!   file read, a clock read (and, for a clock, everything before it in topo
//!   order). Such a scalar component is cut into its connected pieces of one
//!   stage; what must run together stays together (a product's slot writers,
//!   a gated guard's arm work and its `Phi`, a gated loop's region). Along
//!   every dependency the stage never decreases and strictly increases across
//!   a boundary, so the pieces and the bulk tasks are acyclic, and a piece's
//!   work is on one side of each clock read (a product completed after the
//!   read may still take a constant slot the walk writes before it).
//! - **merge** (the backstop): a cycle the split does not remove — none is
//!   known — has its tasks merged into one sequential task in topo order,
//!   recorded in [`PathRepair::merged`]. The condensation of a graph is a DAG.

use super::*;

/// A task before its dependencies: its kind, its rank weight, and whether it
/// is a scalar component (the only kind the stage split cuts).
pub(super) struct Draft {
    pub(super) kind: TaskKind,
    pub(super) weight: u32,
    pub(super) scalar: bool,
}

pub(super) fn members(kind: &TaskKind) -> &[MorphismId] {
    match kind {
        TaskKind::Split { site, .. } => std::slice::from_ref(site),
        TaskKind::Seq { morphisms } => morphisms,
    }
}

impl CategoryIr {
    /// The plan's tasks, their dependencies (sorted) and how a cycle was
    /// removed (module docs). `together`: morphism sets a scalar component
    /// keeps in one piece; `fences`: the topo positions of the host loops
    /// that read the clock (their `LoopEnter`) and of the host calls that
    /// read it, cut like a clock task. Clock order is by `run_pos` (a gated
    /// arm's work at the `Phi` that fires it: clock-order); task ids by
    /// `topo_pos`.
    pub(super) fn path_dag(
        &self,
        topo: &[MorphismId],
        topo_pos: &SecondaryMap<MorphismId, u32>,
        run_pos: &SecondaryMap<MorphismId, u32>,
        drafts: Vec<Draft>,
        together: &[Vec<MorphismId>],
        fences: &[u32],
    ) -> (Vec<Draft>, Vec<Vec<TaskId>>, PathRepair) {
        let deps = self.path_deps(&drafts, run_pos);
        let cyclic = cycles(&deps);
        // A scalar component with members on both sides of a clock read is
        // in neither half of its fence: its earlier members may run inside
        // the bracket, and a host read of them before the read waits for
        // work that follows it — the host waits for itself (the clock task
        // is pinned: the host runs it at its place).
        let clocks: Vec<u32> = drafts
            .iter()
            .filter_map(|d| self.clock_at(d, run_pos))
            .chain(fences.iter().copied())
            .collect();
        let mut to_cut: Vec<bool> = drafts
            .iter()
            .map(|d| {
                let pos = members(&d.kind).iter().map(|&m| run_pos[m]);
                let (lo, hi) = (pos.clone().min().unwrap_or(0), pos.max().unwrap_or(0));
                d.scalar && clocks.iter().any(|&at| lo < at && at < hi)
            })
            .collect();
        if cyclic.is_empty() && !to_cut.contains(&true) {
            return (drafts, deps, PathRepair::default());
        }
        for &t in cyclic.iter().flatten() {
            to_cut[t] = true;
        }
        let mut repair = PathRepair::default();
        let mut cut = Vec::with_capacity(drafts.len());
        let stages = self.path_stages(topo, run_pos, &drafts, together, fences);
        #[cfg(test)]
        let stages = stages.filter(|_| !tests::NO_SPLIT.with(std::cell::Cell::get));
        match stages {
            Some(stage) => {
                for (t, draft) in drafts.into_iter().enumerate() {
                    if !(to_cut[t] && draft.scalar) {
                        cut.push(draft);
                        continue;
                    }
                    let pieces = self.stage_pieces(members(&draft.kind), &stage, together);
                    repair.split += u32::from(pieces.len() > 1);
                    cut.extend(pieces.into_iter().map(|morphisms| Draft {
                        kind: TaskKind::Seq { morphisms },
                        weight: 1,
                        scalar: true,
                    }));
                }
            }
            None => cut = drafts,
        }
        renumber(&mut cut, topo_pos);
        let deps = self.path_deps(&cut, run_pos);
        let cyclic = cycles(&deps);
        if cyclic.is_empty() {
            return (cut, deps, repair);
        }
        // The backstop: each remaining cycle is one sequential task.
        let mut merged_into: Vec<Option<usize>> = vec![None; cut.len()];
        for (i, cycle) in cyclic.iter().enumerate() {
            for &t in cycle {
                merged_into[t] = Some(i);
            }
        }
        let mut merged: Vec<Draft> = cyclic
            .iter()
            .map(|_| Draft {
                kind: TaskKind::Seq {
                    morphisms: Vec::new(),
                },
                weight: 0,
                scalar: false,
            })
            .collect();
        let mut out = Vec::with_capacity(cut.len());
        for (t, draft) in cut.into_iter().enumerate() {
            let Some(i) = merged_into[t] else {
                out.push(draft);
                continue;
            };
            let TaskKind::Seq { morphisms } = &mut merged[i].kind else {
                unreachable!("a merged task is a Seq");
            };
            morphisms.extend_from_slice(members(&draft.kind));
            merged[i].weight = merged[i].weight.saturating_add(draft.weight);
        }
        // Each merged task is known by its first member (tasks are disjoint).
        let mut firsts: Vec<MorphismId> = Vec::with_capacity(merged.len());
        for mut draft in merged {
            if let TaskKind::Seq { morphisms } = &mut draft.kind {
                morphisms.sort_by_key(|&m| topo_pos[m]);
                firsts.push(morphisms[0]);
            }
            out.push(draft);
        }
        renumber(&mut out, topo_pos);
        let deps = self.path_deps(&out, run_pos);
        repair.merged = out
            .iter()
            .enumerate()
            .filter(|(_, d)| firsts.contains(&members(&d.kind)[0]))
            .map(|(t, _)| t)
            .collect();
        (out, deps, repair)
    }

    /// Dependencies of `drafts`: the task producing each member's source, and
    /// the clock fences by run position (`pos`: the topo position, a gated
    /// arm's work at the `Phi` that fires it) — a clock task (one `TimeMs`)
    /// after every task entirely before it, before every task entirely after
    /// it. Topo position, not source position: `topo_order` already fences clocks
    /// by source position made consistent with dataflow (`fence_clocks`), and
    /// an inlined callee's morphisms keep the callee's source positions — a
    /// callee written above `main` but called after `t0` reads data made after
    /// `t0`, so a source-position fence put it both before and after the read.
    pub(super) fn path_deps(
        &self,
        drafts: &[Draft],
        pos: &SecondaryMap<MorphismId, u32>,
    ) -> Vec<Vec<TaskId>> {
        let mut producer: SecondaryMap<ObjectId, TaskId> = SecondaryMap::new();
        for (t, draft) in drafts.iter().enumerate() {
            for &m in members(&draft.kind) {
                producer.insert(self.morphisms[m].target, t);
            }
        }
        let mut deps = vec![Vec::new(); drafts.len()];
        for (t, draft) in drafts.iter().enumerate() {
            for &m in members(&draft.kind) {
                if let Some(&p) = producer.get(self.morphisms[m].source)
                    && p != t
                    && !deps[t].contains(&p)
                {
                    deps[t].push(p);
                }
            }
        }
        // A `Pair` writing a literal (a constant slot of a product) does no
        // work: no clock orders it, unless it is all the task does
        // (clock-order: the constant arms of a guard a gated arm owns stay
        // at their place while the rest runs at the arm's `Phi` — the task
        // is after the read the `Phi` is after).
        let span: Vec<(u32, u32)> = drafts
            .iter()
            .map(|d| self.working_span(members(&d.kind), pos))
            .collect();
        for (clock, at) in drafts
            .iter()
            .enumerate()
            .filter_map(|(t, d)| Some((t, self.clock_at(d, pos)?)))
        {
            for (t, span) in span.iter().enumerate() {
                if t == clock {
                    continue;
                }
                if span.1 < at {
                    if !deps[clock].contains(&t) {
                        deps[clock].push(t);
                    }
                } else if span.0 > at && !deps[t].contains(&clock) {
                    deps[t].push(clock);
                }
            }
        }
        for d in &mut deps {
            d.sort_unstable();
        }
        deps
    }

    /// A `Pair` writing a literal (a constant slot of a product): it does no
    /// work, so no clock orders it and a task does not start with it.
    fn literal_write(&self, m: MorphismId) -> bool {
        let morph = &self.morphisms[m];
        matches!(morph.op, Operation::Pair { .. })
            && self.objects[morph.source].kind == ObjectKind::Constant
    }

    /// The first and last run positions (`pos`) of a task's work: its
    /// members but the literal writes — all of them when it does nothing
    /// else.
    pub(super) fn working_span(
        &self,
        ms: &[MorphismId],
        pos: &SecondaryMap<MorphismId, u32>,
    ) -> (u32, u32) {
        let at = |all: bool| {
            let at = ms
                .iter()
                .filter(|&&m| all || !self.literal_write(m))
                .map(|&m| pos[m]);
            Some((at.clone().min()?, at.max()?))
        };
        at(false).or_else(|| at(true)).unwrap_or((0, 0))
    }

    /// A clock task's topo position: a task of one `TimeMs`.
    fn clock_at(&self, draft: &Draft, topo_pos: &SecondaryMap<MorphismId, u32>) -> Option<u32> {
        match &draft.kind {
            TaskKind::Seq { morphisms } if morphisms.len() == 1 => {
                let m = morphisms[0];
                (self.morphisms[m].op == Operation::TimeMs).then(|| topo_pos[m])
            }
            _ => None,
        }
    }

    /// Each scalar member's stage key (module docs), to a fixpoint. A scalar
    /// member's own stage is its source's, raised past every clock before it
    /// and to its `together` set's maximum; its key is its target's stage (the
    /// maximum over the target's writers: a product's slot writers share one).
    /// A non-scalar task enters at what it reads from outside itself and past
    /// every clock entirely before it, and writes its entry + 1. A clock
    /// enters past every scalar member (own stage) and every task entirely
    /// before it; a `fence` (a host loop or call reading the clock) the same, with
    /// no task of its own. `None` when it does not settle — a cycle among the
    /// boundaries themselves, or a `together` set across a clock: the
    /// backstop merges then.
    fn path_stages(
        &self,
        topo: &[MorphismId],
        topo_pos: &SecondaryMap<MorphismId, u32>,
        drafts: &[Draft],
        together: &[Vec<MorphismId>],
        fences: &[u32],
    ) -> Option<SecondaryMap<MorphismId, u32>> {
        let mut task_of: SecondaryMap<MorphismId, TaskId> = SecondaryMap::new();
        for (t, draft) in drafts.iter().enumerate() {
            for &m in members(&draft.kind) {
                task_of.insert(m, t);
            }
        }
        let mut class_of: SecondaryMap<MorphismId, usize> = SecondaryMap::new();
        for (i, set) in together.iter().enumerate() {
            for &m in set {
                class_of.entry(m).expect("live key").or_insert(i);
            }
        }
        let clocks: Vec<(TaskId, u32)> = drafts
            .iter()
            .enumerate()
            .filter_map(|(t, d)| Some((t, self.clock_at(d, topo_pos)?)))
            .collect();
        let span: Vec<(u32, u32)> = drafts
            .iter()
            .map(|d| {
                let pos = members(&d.kind).iter().map(|&m| topo_pos[m]);
                (pos.clone().min().unwrap_or(0), pos.max().unwrap_or(0))
            })
            .collect();
        // A source the task itself writes is its own state (a loop's).
        let external = |t: TaskId, o: ObjectId| {
            let writers = self.in_edges(o);
            writers.is_empty() || writers.iter().any(|&p| task_of.get(p) != Some(&t))
        };

        let mut obj: SecondaryMap<ObjectId, u32> = SecondaryMap::new();
        let mut own: SecondaryMap<MorphismId, u32> = SecondaryMap::new();
        let mut entry = vec![0u32; drafts.len()];
        let mut fence_entry = vec![0u32; fences.len()];
        let mut class = vec![0u32; together.len()];
        fn raise(v: &mut u32, to: u32) -> bool {
            let grew = to > *v;
            *v = (*v).max(to);
            grew
        }
        // A round walks topo order once and settles at least one more
        // boundary of the longest path; a DAG of `n` boundaries settles in
        // `n + 1` rounds (the margin covers a loop's late members).
        let boundaries = drafts.iter().filter(|d| !d.scalar).count() + fences.len();
        for _ in 0..2 * boundaries + 8 {
            let mut changed = false;
            for &m in topo {
                let Some(&t) = task_of.get(m) else {
                    continue;
                };
                let morph = &self.morphisms[m];
                let src = obj.get(morph.source).copied().unwrap_or(0);
                let scalar = drafts[t].scalar;
                // The clocks this member is after: a scalar member is on one
                // side of each; a task only when entirely after.
                let first = if scalar { topo_pos[m] } else { span[t].0 };
                let past = clocks
                    .iter()
                    .filter(|&&(c, at)| c != t && first > at)
                    .map(|&(c, _)| entry[c] + 1)
                    .chain(
                        fences
                            .iter()
                            .zip(&fence_entry)
                            .filter(|&(&at, _)| first > at)
                            .map(|(_, &e)| e + 1),
                    )
                    .max()
                    .unwrap_or(0);
                let out = if scalar {
                    let mut s = src.max(past);
                    if let Some(&i) = class_of.get(m) {
                        changed |= raise(&mut class[i], s);
                        s = s.max(class[i]);
                    }
                    let cur = own.entry(m).expect("live key").or_insert(0);
                    changed |= raise(cur, s);
                    *cur
                } else {
                    if external(t, morph.source) {
                        changed |= raise(&mut entry[t], src);
                    }
                    changed |= raise(&mut entry[t], past);
                    entry[t] + 1
                };
                let cur = obj.entry(morph.target).expect("live key").or_insert(0);
                changed |= raise(cur, out);
            }
            // A clock (a task) and a fence (none) enter past what is before them.
            let walls = clocks
                .iter()
                .map(|&(c, at)| (Some(c), at))
                .chain(fences.iter().map(|&at| (None, at)));
            for (i, (c, at)) in walls.enumerate() {
                let mut before = 0;
                for (t, d) in drafts.iter().enumerate().filter(|&(t, _)| Some(t) != c) {
                    if d.scalar {
                        for &m in members(&d.kind).iter().filter(|&&m| topo_pos[m] < at) {
                            before = before.max(own.get(m).copied().unwrap_or(0));
                        }
                    } else if span[t].1 < at {
                        before = before.max(entry[t] + 1);
                    }
                }
                match c {
                    Some(c) => changed |= raise(&mut entry[c], before),
                    None => changed |= raise(&mut fence_entry[i - clocks.len()], before),
                }
            }
            if !changed {
                let mut key = SecondaryMap::new();
                for (m, _) in own.iter() {
                    key.insert(m, obj[self.morphisms[m].target]);
                }
                return Some(key);
            }
        }
        None
    }

    /// A scalar component's pieces: its connected parts (the first grouping's
    /// adjacency) of one stage, each `together` set whole, in topo order.
    fn stage_pieces(
        &self,
        members: &[MorphismId],
        stage: &SecondaryMap<MorphismId, u32>,
        together: &[Vec<MorphismId>],
    ) -> Vec<Vec<MorphismId>> {
        let mut index: SecondaryMap<MorphismId, usize> = SecondaryMap::new();
        for (i, &m) in members.iter().enumerate() {
            index.insert(m, i);
        }
        let mut parent: Vec<usize> = (0..members.len()).collect();
        fn root(parent: &mut [usize], mut i: usize) -> usize {
            while parent[i] != i {
                parent[i] = parent[parent[i]];
                i = parent[i];
            }
            i
        }
        let mut union = |a: usize, b: usize| {
            let (ra, rb) = (root(&mut parent, a), root(&mut parent, b));
            if ra != rb {
                parent[ra.max(rb)] = ra.min(rb);
            }
        };
        let key = |m: MorphismId| stage.get(m).copied().unwrap_or(0);
        for (i, &m) in members.iter().enumerate() {
            let morph = &self.morphisms[m];
            for &n in self
                .in_edges(morph.source)
                .iter()
                .chain(self.in_edges(morph.target))
                .chain(self.out_edges(morph.target))
            {
                if let Some(&j) = index.get(n)
                    && key(n) == key(m)
                {
                    union(i, j);
                }
            }
        }
        for set in together {
            let mut first = None;
            for &m in set {
                if let Some(&j) = index.get(m) {
                    match first {
                        None => first = Some(j),
                        Some(i) => union(i, j),
                    }
                }
            }
        }
        let mut pieces: Vec<Vec<MorphismId>> = Vec::new();
        let mut piece_of: Vec<Option<usize>> = vec![None; members.len()];
        for (i, &m) in members.iter().enumerate() {
            let r = root(&mut parent, i);
            let p = *piece_of[r].get_or_insert_with(|| {
                pieces.push(Vec::new());
                pieces.len() - 1
            });
            pieces[p].push(m);
        }
        pieces
    }
}

/// Task ids are first-topo-occurrence order (`path_plan`'s contract): sort by
/// each task's first member.
fn renumber(drafts: &mut [Draft], topo_pos: &SecondaryMap<MorphismId, u32>) {
    drafts.sort_by_key(|d| {
        members(&d.kind)
            .iter()
            .map(|&m| topo_pos[m])
            .min()
            .unwrap_or(u32::MAX)
    });
}

/// The non-trivial strongly connected components of a dependency graph
/// (`deps[t]`: the tasks `t` waits for), each sorted — iterative Tarjan.
pub(super) fn cycles(deps: &[Vec<TaskId>]) -> Vec<Vec<TaskId>> {
    let n = deps.len();
    let mut index = vec![usize::MAX; n];
    let mut low = vec![0; n];
    let mut on_stack = vec![false; n];
    let mut stack = Vec::new();
    let mut next = 0;
    let mut out = Vec::new();
    for start in 0..n {
        if index[start] != usize::MAX {
            continue;
        }
        // (node, next edge to visit)
        let mut work = vec![(start, 0usize)];
        index[start] = next;
        low[start] = next;
        next += 1;
        stack.push(start);
        on_stack[start] = true;
        while let Some(&mut (v, ref mut e)) = work.last_mut() {
            if let Some(&w) = deps[v].get(*e) {
                *e += 1;
                if index[w] == usize::MAX {
                    index[w] = next;
                    low[w] = next;
                    next += 1;
                    stack.push(w);
                    on_stack[w] = true;
                    work.push((w, 0));
                } else if on_stack[w] {
                    low[v] = low[v].min(index[w]);
                }
                continue;
            }
            work.pop();
            if let Some(&(u, _)) = work.last() {
                low[u] = low[u].min(low[v]);
            }
            if low[v] == index[v] {
                let mut scc = Vec::new();
                loop {
                    let w = stack.pop().expect("Tarjan stack");
                    on_stack[w] = false;
                    scc.push(w);
                    if w == v {
                        break;
                    }
                }
                if scc.len() > 1 {
                    scc.sort_unstable();
                    out.push(scc);
                }
            }
        }
    }
    out.sort();
    out
}

#[cfg(test)]
mod tests {
    use super::cycles;
    use crate::builder::{Dest, IrBuilder};
    use crate::graph::{FuncKind, Operation};
    use crate::loc::SourceLoc;
    use crate::ty::Ty;
    use crate::{TaskKind, validate};

    thread_local! {
        /// Skip the stage split, so the backstop merges (this thread only).
        pub(super) static NO_SPLIT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    /// The backstop: with the stage split off, the RMSNorm cycle (a fold's
    /// input glue and a later map's capture glue in one component, before and
    /// after the fold) is merged with the fold into one sequential task —
    /// reported, acyclic, every member kept.
    #[test]
    fn backstop_merges_a_cycle_and_reports_it() {
        const L: SourceLoc = SourceLoc { start: 0, end: 0 };
        let arr = Ty::Array {
            elem: Box::new(Ty::i32()),
            size: 8,
        };
        let pair = Ty::Tuple(vec![Ty::i32(), Ty::i32()]);
        let mut b = IrBuilder::new();
        let sum = b
            .declare(FuncKind::FoldBody, "sum", pair.clone(), Ty::i32(), L)
            .unwrap();
        let add_k = b
            .declare(FuncKind::MapBody, "add_k", pair, Ty::i32(), L)
            .unwrap();
        for body in [sum, add_k] {
            let mut fb = b.build_fn(body).unwrap();
            let input = fb.input();
            let x = fb.proj(input, 0, Dest::Fresh(None), L).unwrap();
            let y = fb.proj(input, 1, Dest::Fresh(None), L).unwrap();
            fb.binop(Operation::Add, x, y, Dest::Ret { slot: None }, L)
                .unwrap();
            fb.finish().unwrap();
        }
        let f = b
            .declare(
                FuncKind::Named,
                "norm",
                Ty::Tuple(vec![arr.clone(), Ty::i32()]),
                arr,
                L,
            )
            .unwrap();
        {
            let mut fb = b.build_fn(f).unwrap();
            let input = fb.input();
            let x = fb.proj(input, 0, Dest::Fresh(None), L).unwrap();
            let bias = fb.proj(input, 1, Dest::Fresh(None), L).unwrap();
            let fold_in = fb.pack(&[bias, x], Dest::Fresh(None), L).unwrap();
            let total = fb.fold(sum, fold_in, Dest::Fresh(None), L).unwrap();
            let k = fb
                .binop(Operation::Add, total, bias, Dest::Fresh(None), L)
                .unwrap();
            fb.map_captured(add_k, &[k], x, Dest::Ret { slot: None }, L)
                .unwrap();
            fb.finish().unwrap();
        }
        let ir = b.seal(f).unwrap();
        assert!(validate(&ir).is_empty(), "{:?}", validate(&ir));
        let split = ir.path_plan_compute(f);
        NO_SPLIT.with(|c| c.set(true));
        let merged = ir.path_plan_compute(f);
        NO_SPLIT.with(|c| c.set(false));
        assert_eq!((split.repair.split, split.repair.merged.len()), (1, 0));
        assert_eq!(merged.repair.split, 0);
        let [t] = merged.repair.merged[..] else {
            panic!("one merged task: {:?}", merged.repair);
        };
        let deps: Vec<Vec<usize>> = merged.tasks.iter().map(|t| t.deps.clone()).collect();
        assert!(cycles(&deps).is_empty(), "{deps:?}");
        let TaskKind::Seq { morphisms } = &merged.tasks[t].kind else {
            panic!("a merged task is sequential");
        };
        let ops: Vec<Operation> = morphisms.iter().map(|&m| ir.morphisms[m].op).collect();
        // The cycle is the glue and the fold; the map reads the glue after it.
        assert!(ops.iter().any(|op| matches!(op, Operation::Fold { .. })));
        assert!(
            merged.tasks.iter().any(|task| {
                matches!(task.kind, TaskKind::Split { .. }) && task.deps.contains(&t)
            })
        );
        let all = |p: &crate::PathPlan| -> usize {
            p.tasks.iter().map(|t| super::members(&t.kind).len()).sum()
        };
        assert_eq!(all(&merged), all(&split), "every member kept");
    }

    #[test]
    fn cycles_finds_each_nontrivial_component() {
        // 0 ← 1 ← 2 ← 0 is a cycle; 3 waits for 2; 4 ↔ 5; 6 alone.
        let deps = vec![vec![2], vec![0], vec![1], vec![2], vec![5], vec![4], vec![]];
        assert_eq!(cycles(&deps), vec![vec![0, 1, 2], vec![4, 5]]);
        assert!(cycles(&[vec![], vec![0], vec![0, 1]]).is_empty());
    }
}
