//! A function's `path_plan` as the parallel walk runs it: where the host runs
//! each pinned task and releases each held one, which tasks wait for which,
//! and the host loops (their checkpoints wait at the loop's entry).

use mapal_ir::{CategoryIr, FuncId, GuardSite, MorphismId, Operation, PathPlan, TaskKind};
use slotmap::SecondaryMap;

pub struct PlanView {
    pub plan: PathPlan,
    pub topo: Vec<MorphismId>,
    pub pos: SecondaryMap<MorphismId, u32>,
    pub task_of: SecondaryMap<MorphismId, usize>,
    /// Each loop's `LoopEnter` position and its members (SCC incidence and
    /// its plan's cones — the backend hoists a checkpoint among them to the
    /// loop's entry).
    pub loops: Vec<(u32, SecondaryMap<MorphismId, ()>)>,
}

impl PlanView {
    pub fn new(ir: &CategoryIr, f: FuncId) -> Self {
        let plan = ir.path_plan(f);
        let topo = ir.topo_order(f);
        let mut pos: SecondaryMap<MorphismId, u32> = SecondaryMap::new();
        for (i, &m) in topo.iter().enumerate() {
            pos.insert(m, i as u32);
        }
        let mut task_of: SecondaryMap<MorphismId, usize> = SecondaryMap::new();
        for (t, task) in plan.tasks.iter().enumerate() {
            let ms = match &task.kind {
                TaskKind::Split { site, .. } => vec![*site],
                TaskKind::Seq { morphisms } => morphisms.clone(),
            };
            for m in ms {
                task_of.insert(m, t);
            }
        }
        let mut loops = Vec::new();
        for scc in ir.loop_structure(f) {
            let objects: std::collections::HashSet<_> = scc.objects.iter().copied().collect();
            let mut members: SecondaryMap<MorphismId, ()> = SecondaryMap::new();
            for &m in &topo {
                let mm = ir.morphism(m).unwrap();
                if objects.contains(&mm.source) || objects.contains(&mm.target) {
                    members.insert(m, ());
                }
            }
            for &merge in &scc.merges {
                if let Some(lp) = ir.loop_plan(f, merge) {
                    for &m in lp
                        .decide_order
                        .iter()
                        .chain(&lp.advance_order)
                        .chain(&lp.exits)
                    {
                        members.insert(m, ());
                    }
                }
            }
            let enter = topo
                .iter()
                .position(|&m| {
                    members.contains_key(m) && ir.morphism(m).unwrap().op == Operation::LoopEnter
                })
                .unwrap() as u32;
            loops.push((enter, members));
        }
        PlanView {
            plan,
            topo,
            pos,
            task_of,
            loops,
        }
    }

    /// Task `t`'s first member's position in the walk.
    pub fn first(&self, t: usize) -> u32 {
        match &self.plan.tasks[t].kind {
            TaskKind::Split { site, .. } => self.pos[*site],
            TaskKind::Seq { morphisms } => morphisms.iter().map(|&m| self.pos[m]).min().unwrap(),
        }
    }

    /// Where task `t`'s first member runs (a gated arm's work at its `Phi`):
    /// where the host runs it if pinned.
    pub fn run_at(&self, t: usize) -> u32 {
        self.plan.run_at[t]
    }

    /// Task `from` waits, through its dependencies, for `to`.
    pub fn waits(&self, from: usize, to: usize) -> bool {
        self.reaches(from, |u| u == to)
    }

    /// A task `from` waits for (itself included) satisfies `hit`.
    pub fn reaches(&self, from: usize, hit: impl Fn(usize) -> bool) -> bool {
        let mut stack = vec![from];
        let mut seen = vec![false; self.plan.tasks.len()];
        while let Some(u) = stack.pop() {
            if hit(u) {
                return true;
            }
            if !std::mem::replace(&mut seen[u], true) {
                stack.extend(self.plan.tasks[u].deps.iter().copied());
            }
        }
        false
    }

    /// `t`, or a task it waits for, starts only once the host has passed
    /// position `q` of the loop entered at `enter`: held to the loop's end
    /// or pinned past `q`.
    pub fn starts_after(&self, t: usize, enter: u32, q: u32) -> bool {
        self.reaches(t, |u| {
            let task = &self.plan.tasks[u];
            task.release.is_some_and(|r| r >= enter) || (task.pinned && self.run_at(u) > q)
        })
    }

    /// The loop `m` is a member of: its `LoopEnter` position and members.
    pub fn loop_of(&self, m: MorphismId) -> Option<&(u32, SecondaryMap<MorphismId, ()>)> {
        self.loops.iter().find(|(_, ms)| ms.contains_key(m))
    }

    /// The host waits for itself nowhere: a checkpoint (inside a loop, at
    /// the loop's entry) needs no task the host releases at or after it or
    /// runs (pinned) after it, and a pinned run none it releases or runs at
    /// or after its own place. Returns the held tasks' count.
    pub fn check_host_waits(&self, arm: &str) -> usize {
        let ready_by = |w: usize, at: u32, strict: bool, what: &str| {
            self.reaches(w, |u| {
                let task = &self.plan.tasks[u];
                if let Some(r) = task.release {
                    assert!(
                        r < at,
                        "{arm}: {what} at {at} waits for task {u} released at {r}"
                    );
                }
                if task.pinned {
                    let p = self.run_at(u);
                    assert!(
                        p < at || (!strict && p == at),
                        "{arm}: {what} at {at} waits for task {u} pinned at {p}"
                    );
                }
                false
            });
        };
        // A checkpoint waits where its morphism runs: a gated arm's host
        // read at the `Phi` that fires it.
        let run = |p: u32| {
            self.plan
                .fired_at
                .get(self.topo[p as usize])
                .copied()
                .unwrap_or(p)
        };
        for cp in self
            .plan
            .checkpoints
            .iter()
            .filter(|cp| cp.topo != u32::MAX)
        {
            let at = self
                .loop_of(self.topo[run(cp.topo) as usize])
                .map_or(run(cp.at), |(enter, _)| *enter);
            for w in &cp.wait {
                ready_by(w.task, at, false, "a checkpoint");
            }
        }
        let mut held = 0;
        for (t, task) in self.plan.tasks.iter().enumerate() {
            held += usize::from(task.release.is_some());
            if task.pinned {
                for &d in &task.deps {
                    ready_by(d, self.run_at(t), true, "a pinned run");
                }
            }
        }
        held
    }

    /// `path_plan`'s P0 (ADR-0053): a gated site the host runs (its `Phi` in
    /// no task) has its arms' work — nested sites' and owned loops' whole —
    /// (gated ones; an ungated nested site's arms are total, eager work)
    /// on the host too, never in a task the emitter would leave empty, and a
    /// read of a task's object there waits for that task first. Returns the
    /// arm morphisms checked and their reads of task objects.
    pub fn check_host_arms(&self, ir: &CategoryIr, f: FuncId, arm: &str) -> (usize, usize) {
        let sites = ir.guard_plan(f);
        let phi_site: SecondaryMap<MorphismId, usize> =
            sites.iter().enumerate().map(|(i, s)| (s.phi, i)).collect();
        let fired = |m: MorphismId| self.plan.fired_at.get(m).copied().unwrap_or(self.pos[m]);
        let run = |p: u32| fired(self.topo[p as usize]);
        let (mut checked, mut reads) = (0, 0);
        for s in sites.iter().filter(|s| s.gated()) {
            if self.task_of.contains_key(s.phi) {
                continue;
            }
            let mut work: Vec<MorphismId> = Vec::new();
            let mut stack: Vec<&GuardSite> = vec![s];
            while let Some(site) = stack.pop() {
                for &m in site.on_true.own.iter().chain(&site.on_false.own) {
                    work.push(m);
                    // A gated nested site fires from its `Phi` here; an
                    // ungated one's arms are total, eager work anywhere.
                    if let Some(&j) = phi_site.get(m)
                        && sites[j].gated()
                    {
                        stack.push(&sites[j]);
                    }
                    if ir.morphism(m).unwrap().op == Operation::LoopEnter
                        && let Some((_, ms)) = self.loop_of(m)
                    {
                        work.extend(ms.keys());
                    }
                }
            }
            for m in work {
                assert!(
                    !self.task_of.contains_key(m),
                    "{arm}: {m:?} ({:?}), gated work of the host Phi {:?}, is in task {} ({:?})",
                    ir.morphism(m).unwrap().op,
                    s.phi,
                    self.task_of[m],
                    self.plan.tasks[self.task_of[m]].kind
                );
                let at = self.loop_of(m).map_or(fired(m), |(enter, _)| *enter);
                for &p in ir.in_edges(ir.morphism(m).unwrap().source) {
                    let Some(&t) = self.task_of.get(p) else {
                        continue;
                    };
                    assert!(
                        self.plan.checkpoints.iter().any(|cp| cp.topo != u32::MAX
                            && run(cp.at) <= at
                            && cp.wait.iter().any(|w| self.waits(w.task, t))),
                        "{arm}: {m:?} of the host Phi {:?} reads task {t}'s object with no wait",
                        s.phi
                    );
                    reads += 1;
                }
                checked += 1;
            }
        }
        (checked, reads)
    }
}
