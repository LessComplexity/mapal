//! Guard ownership (`guard_structure`): each guard site's arms' exclusive work
//! (plan-s39 / plan-s40, ADR-0053 D7 G1, G3, G4, G5).
//!
//! Five steps over one function:
//!
//! 1. **Closure** per arm ([`CategoryIr::guard_arm_raw`]): consumer closure
//!    from the arm's boundary `Pair` edge and, for a token-bearing `Phi`, its
//!    token walk (G2, `guard_walk.rs`: the token operations, their threading
//!    and the cones of their results — the arm's *seeds*, which no later
//!    step removes); a loop joins whole (G4: a member writing a dead
//!    `Temporary` nothing reads does not refuse the join).
//! 2. **Nesting**: the sites whose `Phi` an arm's work holds (directly or in a
//!    loop it owns), transitively — a DAG, since closures follow the dataflow.
//! 3. **Hierarchy (G1)**: sites are finalized inner-first; an arm subtracts
//!    the *final* own lists of the sites nested in it, so work a nested
//!    site's re-close drops stays with the enclosing arm. Then **work
//!    written before the guard (G5, lexical)**: a lowered guard's arm holds
//!    no work its stamp places outside it that may trap or not end
//!    ([`CategoryIr::guard_fence`]) — it runs where written. Then **clock
//!    epochs (G5)**: work written before a clock read the `Phi` is after
//!    leaves the arm unless it could trap where written
//!    ([`CategoryIr::guard_epoch`]).
//! 4. **Re-close**: an own morphism stays while every consumer of its target
//!    is covered — owned by the arm, by a nested site whose `Phi` the arm
//!    still owns (transitively), or by a loop unit whose handle it owns.
//!    Anything dropped runs where its enclosing arm (or the straight line)
//!    runs it, which is always safe.
//! 5. **Gate only what must be gated** (`guard_hoist_pure`):
//!    of the work an arm keeps only because nested sites read it, what is
//!    total and reads nothing the arm keeps runs where it is written, as
//!    before G1 (a task, a split, a device cell); what may trap, or reads
//!    such work, stays — a nested site's `Phi` too when its site's work
//!    may trap or reads work the arm keeps.
//!
//! Dead work (G3) is attributed by the arm stamp (ADR-0053 step 2b): an
//! unused line written in an arm ([`CategoryIr::arm_lines`]) starts the arm's
//! closure beside its boundary edge, so it — and the arm's work it reads —
//! runs only when the arm is taken. Attribution by the dataflow alone changed
//! under rewrites that keep meaning (an inlined callee ignoring its argument,
//! `x * 0`, a lifted loop, a static fold, CSE merging two readers — "Step 1 as
//! landed"); the stamp is written by the lowering and carried by every
//! rewrite. Dead work no stamp places (written outside every arm) keeps the
//! arm's work it reads out of the arm, as before.

use super::*;

/// The function-wide context of one ownership computation.
struct OwnCx {
    units: Vec<LoopUnit>,
    unit_of_machinery: SecondaryMap<MorphismId, usize>,
    unit_of_member: SecondaryMap<MorphismId, usize>,
    /// Objects backward-reachable from a root (the function's output, a
    /// token-bearing object): what a run observes (G4's sink test).
    live: SecondaryMap<ObjectId, ()>,
    /// Topo position of every morphism of the function.
    pos: SecondaryMap<MorphismId, usize>,
    /// G5: each morphism's clock epoch, where the function reads the clock.
    epoch: Option<SecondaryMap<MorphismId, u32>>,
    f: FuncId,
    /// The trap facts that hold wherever work runs, each computed only when
    /// a morphism asks it: `bounds_alone` (an `Index`, a `Div` / `Mod`),
    /// `fn_trap_alone` (a map or fold's body).
    alone_bounds: std::cell::OnceCell<BoundsProof>,
    alone_bodies: std::cell::OnceCell<SecondaryMap<FuncId, bool>>,
}

impl OwnCx {
    /// Whether `m` may trap or not end wherever it runs: a loop's member, a
    /// morphism [`CategoryIr::alone_local_trap`] marks, a map or fold whose
    /// body [`CategoryIr::fn_trap_alone`] marks.
    fn traps(&self, ir: &CategoryIr, m: MorphismId) -> bool {
        self.unit_of_member.contains_key(m) || self.traps_here(ir, m)
    }

    /// [`Self::traps`] by the morphism alone, whatever loop holds it
    /// ([`CategoryIr::traps_where_written`], its facts asked once): a loop's
    /// handle marks the whole loop (machinery may not end), a member of the
    /// loop enclosing a site is judged by its own operation.
    fn traps_here(&self, ir: &CategoryIr, m: MorphismId) -> bool {
        match ir.morphisms[m].op {
            // An index or a divisor the alone proof ranges (asked only when
            // the morphism is not total by itself: a constant divisor).
            Operation::Index | Operation::Div | Operation::Mod => {
                ir.alone_local_trap(m, &BoundsProof::default())
                    && ir.alone_local_trap(
                        m,
                        self.alone_bounds.get_or_init(|| ir.bounds_alone(self.f)),
                    )
            }
            Operation::Map { body, .. } | Operation::Fold { body, .. } => self
                .alone_bodies
                .get_or_init(|| ir.fn_trap_alone())
                .get(body)
                .copied()
                .unwrap_or(true),
            // No other morphism's answer reads a proof.
            _ => ir.alone_local_trap(m, &BoundsProof::default()),
        }
    }
}

/// The finalized sites a re-close covers through: each site's index by its
/// `Phi`, and the sites' final work (`None` while not finalized).
type NestedFinals<'a> = (
    &'a SecondaryMap<MorphismId, usize>,
    &'a [Option<[ArmWork; 2]>],
);

/// One arm's work during the computation.
#[derive(Clone, Default)]
struct ArmWork {
    /// Own-level morphisms: those owned one by one, and the `LoopEnter`
    /// handle(s) of every unit owned whole.
    own: SecondaryMap<MorphismId, ()>,
    /// Members of the units owned whole (handles included): fired by the
    /// driver, never listed.
    via_unit: SecondaryMap<MorphismId, ()>,
    /// G2: the arm's token walk (own-level: per-morphism seeds and the
    /// handles of the loops in it) — pinned: no clock epoch, re-close or
    /// hoist removes one (a nested site's subtraction moves it to that site).
    seeds: SecondaryMap<MorphismId, ()>,
    /// Step 2b: the arm's unused lines (`arm_lines`) — pinned like the
    /// seeds: no clock epoch or hoist moves one out. Nothing upstream of a
    /// live value runs them, so out of the arm a line would run at its own
    /// place in the order, which may follow the `Phi` that fires its
    /// readers (a dead guard's total binding read by a trapping line).
    lines: SecondaryMap<MorphismId, ()>,
}

impl ArmWork {
    fn has(&self, m: MorphismId) -> bool {
        self.own.contains_key(m) || self.via_unit.contains_key(m)
    }
}

impl CategoryIr {
    /// The structural half of [`Self::guard_plan`]: each Phi-position guard
    /// site with its arms' exclusive work (own-lists after hierarchy
    /// subtraction and re-close), every flag `false`. A stored fact of its
    /// own because [`Self::bounds_proof`] reads it (a guard's condition holds
    /// on its arm's own work) while `guard_plan`'s flags read the proof.
    ///
    /// Sites come nested-first: every site after each site nested in its
    /// arms (the topo order of their `Phi`).
    pub(crate) fn guard_structure(&self, f: FuncId) -> Vec<GuardSite> {
        self.fact(
            f,
            |s| &s.guard_structure,
            || self.guard_structure_compute(f),
        )
    }

    pub(super) fn guard_structure_compute(&self, f: FuncId) -> Vec<GuardSite> {
        let topo = self.topo_order(f);
        if !topo.iter().any(|&m| self.morphisms[m].op == Operation::Phi) {
            return Vec::new();
        }
        let (units, unit_of_machinery, unit_of_member) = self.guard_units(f, &topo);
        let mut pos = SecondaryMap::new();
        for (i, &m) in topo.iter().enumerate() {
            pos.insert(m, i);
        }
        // 1. Builder triples, then their arms' closures.
        let mut triples: Vec<(MorphismId, [MorphismId; 3])> = Vec::new();
        for &m in &topo {
            if self.morphisms[m].op != Operation::Phi {
                continue;
            }
            // The builder's phi() mints a fresh triple with exactly three Pair
            // edges, slots 0/1/2 (builder.rs). Anything else is hand-built —
            // skip, keeping strict semantics there.
            let edges = self.in_edges(self.morphisms[m].source);
            if edges.len() != 3 {
                continue;
            }
            let mut feeder: [Option<MorphismId>; 3] = [None; 3];
            for &e in edges {
                if let Operation::Pair { slot, arity: 3 } = self.morphisms[e].op
                    && slot < 3
                {
                    feeder[slot as usize] = Some(e);
                }
            }
            if let [Some(te), Some(fe), Some(ce)] = feeder {
                triples.push((m, [te, fe, ce]));
            }
        }
        let cx = OwnCx {
            units,
            unit_of_machinery,
            unit_of_member,
            live: self.guard_live(f),
            pos,
            epoch: topo
                .iter()
                .any(|&m| self.reads_clock(m))
                .then(|| self.clock_epoch(f)),
            f,
            alone_bounds: std::cell::OnceCell::new(),
            alone_bodies: std::cell::OnceCell::new(),
        };
        let mut sites: Vec<GuardSite> = Vec::new();
        let mut work: Vec<[ArmWork; 2]> = Vec::new();
        let token_arms = self.token_arms(f);
        let lines = self.arm_lines(f);
        for &(m, [te, fe, ce]) in &triples {
            let arm = |e: MorphismId| GuardArm {
                value: self.morphisms[e].source,
                edge: e,
                own: Vec::new(),
                can_trap: false,
                heavy: false,
                cond_reads: false,
                effects: false,
            };
            sites.push(GuardSite {
                phi: m,
                cond: self.morphisms[ce].source,
                on_true: arm(te),
                on_false: arm(fe),
                enclosed: false,
            });
            // G2: a token-bearing Phi's arms are seeded with their walks.
            let walk = |k: usize| token_arms.get(m).map_or(&[][..], |a| &a.work[k][..]);
            // Step 2b: an arm's unused lines are its work (the stamp).
            let dead = |k: usize| lines.get(m).map_or(&[][..], |a| &a.dead[k][..]);
            work.push([
                self.guard_arm_raw(&cx, te, walk(0), dead(0)),
                self.guard_arm_raw(&cx, fe, walk(1), dead(1)),
            ]);
        }
        if sites.is_empty() {
            return sites;
        }

        let phis: Vec<MorphismId> = sites.iter().map(|s| s.phi).collect();

        // 2. Nesting: the sites whose Phi an arm's work holds (directly or as
        // a member of a unit it owns), transitively. Closures follow the
        // dataflow, so a site never nests in itself.
        let phi_site: SecondaryMap<MorphismId, usize> =
            phis.iter().enumerate().map(|(i, &p)| (p, i)).collect();
        let mut nested: Vec<[Vec<usize>; 2]> = vec![[Vec::new(), Vec::new()]; sites.len()];
        for (i, arms) in work.iter().enumerate() {
            for (k, a) in arms.iter().enumerate() {
                let mut seen: Vec<usize> = Vec::new();
                let mut stack: Vec<usize> = a
                    .own
                    .keys()
                    .chain(a.via_unit.keys())
                    .filter_map(|m| phi_site.get(m).copied())
                    .filter(|&j| j != i)
                    .collect();
                while let Some(j) = stack.pop() {
                    if seen.contains(&j) {
                        continue;
                    }
                    seen.push(j);
                    for w in &work[j] {
                        stack.extend(
                            w.own
                                .keys()
                                .chain(w.via_unit.keys())
                                .filter_map(|m| phi_site.get(m).copied())
                                .filter(|&l| l != i && !seen.contains(&l)),
                        );
                    }
                }
                nested[i][k] = seen;
            }
        }
        // Inner-first, preferring topo order: each site after every site it
        // nests (a post-order over the topo-ordered sites — the topo order
        // itself wherever nesting follows it, as live nesting always does).
        let mut order: Vec<usize> = Vec::with_capacity(sites.len());
        let mut placed = vec![false; sites.len()];
        for i in 0..sites.len() {
            let mut stack: Vec<(usize, bool)> = vec![(i, false)];
            while let Some((s, expanded)) = stack.pop() {
                if placed[s] {
                    continue;
                }
                if expanded {
                    placed[s] = true;
                    order.push(s);
                    continue;
                }
                stack.push((s, true));
                let mut inner: Vec<usize> = nested[s]
                    .iter()
                    .flatten()
                    .copied()
                    .filter(|&j| !placed[j])
                    .collect();
                inner.sort_unstable_by_key(|&j| std::cmp::Reverse(cx.pos[phis[j]]));
                stack.extend(inner.into_iter().map(|j| (j, false)));
            }
        }

        // 3. Finalize inner-first: subtract nested sites' final work, let
        // pre-read work leave (G5), re-close.
        let mut finals: Vec<Option<[ArmWork; 2]>> = vec![None; sites.len()];
        for &i in &order {
            let mut done: [ArmWork; 2] = Default::default();
            for k in 0..2 {
                let mut a = work[i][k].clone();
                for &j in &nested[i][k] {
                    let fj = finals[j]
                        .as_ref()
                        .expect("a nested site is finalized before its encloser");
                    for w in fj {
                        for (m, ()) in w.own.iter().chain(w.via_unit.iter()) {
                            a.own.remove(m);
                            a.via_unit.remove(m);
                        }
                    }
                }
                let edge = [sites[i].on_true.edge, sites[i].on_false.edge][k];
                if let Some(site) = self.guard_site(phis[i]) {
                    self.guard_fence(&cx, &mut a, (site, k), edge, &phi_site, &finals);
                }
                self.guard_epoch(&cx, &mut a, phis[i], edge, &nested[i][k], &finals);
                self.guard_reclose(&cx, &mut a, edge, Some((&phi_site, &finals)));
                if !nested[i][k].is_empty() {
                    self.guard_hoist_pure(&cx, &mut a, edge, &phi_site, &finals);
                }
                done[k] = a;
            }
            finals[i] = Some(done);
        }

        for (i, site) in sites.iter_mut().enumerate() {
            let fi = finals[i].as_ref().expect("every site finalized");
            for (k, arm) in [&mut site.on_true, &mut site.on_false]
                .into_iter()
                .enumerate()
            {
                let mut own: Vec<MorphismId> = fi[k].own.keys().collect();
                own.sort_unstable_by_key(|&m| cx.pos[m]);
                arm.own = own;
            }
        }
        order.into_iter().map(|i| sites[i].clone()).collect()
    }

    /// One arm's closure from its boundary `edge` and its token walk `walk`
    /// (ADR-0053 G2; empty for a token-free `Phi`): the walk's morphisms are
    /// owned outright — a member of a loop in the arm as its whole unit,
    /// a member of a loop enclosing the site one by one — and pinned.
    ///
    /// **Consumer closure, not liveness.** A morphism is arm-owned iff EVERY
    /// consumer of its target is arm-owned; the seeds start the set. Liveness
    /// is the wrong test here and was a real defect: nothing in this pipeline
    /// deletes dead code before execution — the interpreter walks every
    /// morphism in topo order — so a *dead* consumer still reads its operand.
    /// Under the liveness rule a `Proj` feeding both the arm and a dead `Neg`
    /// looked exclusive, got gated, and the dead `Neg` then read an object the
    /// unchosen arm never wrote. An object with no consumer is a sink, never
    /// owned one by one (a Return/Output is observable; a dead `Temporary`
    /// may read both arms' values).
    ///
    /// **Loops join as units (plan-s40).** Machinery is never a per-morphism
    /// candidate; reaching a `LoopEnter`/`LoopBack`/`LoopExit` offers its whole
    /// [`LoopUnit`], which joins iff every consumer outside the unit of every
    /// member's target is already owned and no member writes an observable
    /// sink ([`Self::unit_joins`], G4). In the own-list the unit is its
    /// `LoopEnter` handle(s) alone — internals are the driver's, exactly the
    /// set the flat walk skips.
    fn guard_arm_raw(
        &self,
        cx: &OwnCx,
        edge: MorphismId,
        walk: &[MorphismId],
        dead: &[MorphismId],
    ) -> ArmWork {
        let mut w = ArmWork::default();
        let mut joined = vec![false; cx.units.len()];
        let mut queue: Vec<MorphismId> = Vec::new();
        w.own.insert(edge, ());
        queue.extend_from_slice(self.in_edges(self.morphisms[edge].source));
        let encloses = |u: usize| cx.units[u].members.contains_key(edge);
        // G2's walk is pinned (`seeds`); step 2b's unused lines are the
        // arm's by its stamp and pinned too (`lines`).
        let starts = walk.iter().map(|&m| (m, true));
        for (m, pinned) in starts.chain(dead.iter().map(|&m| (m, false))) {
            match cx.unit_of_member.get(m).copied() {
                Some(u) if !encloses(u) => {
                    if !joined[u] && cx.units[u].canonical {
                        joined[u] = true;
                        self.guard_join_unit(cx, &mut w, u, &mut queue);
                        for &h in &cx.units[u].enters {
                            match pinned {
                                true => w.seeds.insert(h, ()),
                                false => w.lines.insert(h, ()),
                            };
                        }
                    }
                }
                // The enclosing loop's machinery is never an arm's.
                Some(u) if cx.unit_of_machinery.get(m) == Some(&u) => {}
                _ => {
                    w.own.insert(m, ());
                    match pinned {
                        true => w.seeds.insert(m, ()),
                        false => w.lines.insert(m, ()),
                    };
                    queue.extend_from_slice(self.in_edges(self.morphisms[m].source));
                }
            }
        }
        while let Some(cand) = queue.pop() {
            if w.has(cand) {
                continue;
            }
            if let Some(&u) = cx.unit_of_machinery.get(cand) {
                if joined[u] || !cx.units[u].canonical {
                    continue;
                }
                // A site INSIDE the loop (its edge is a unit member) can
                // never own its own enclosing unit — from inside, every
                // "external" consumer is vacuously satisfied. The driver
                // already runs that site; the arm gates only body work.
                if encloses(u) {
                    continue;
                }
                if !self.unit_joins(cx, u, |c| w.has(c)) {
                    continue;
                }
                joined[u] = true;
                self.guard_join_unit(cx, &mut w, u, &mut queue);
                continue;
            }
            let t = self.morphisms[cand].target;
            let outs = self.out_edges(t);
            if outs.is_empty() || !outs.iter().all(|&o| w.has(o)) {
                continue;
            }
            w.own.insert(cand, ());
            queue.extend_from_slice(self.in_edges(self.morphisms[cand].source));
            // Owning `cand` can complete another candidate's consumer set, so
            // re-offer this object's other producers too.
            queue.extend_from_slice(self.in_edges(t));
        }
        w
    }

    /// Unit `u` joins arm work `w` whole: its members fired by the driver,
    /// its handles listed; its external inputs join the walk (re-offering
    /// producers of member targets can complete other candidates' consumer
    /// sets).
    fn guard_join_unit(&self, cx: &OwnCx, w: &mut ArmWork, u: usize, queue: &mut Vec<MorphismId>) {
        let unit = &cx.units[u];
        for (m, ()) in unit.members.iter() {
            w.via_unit.insert(m, ());
        }
        for &h in &unit.enters {
            w.own.insert(h, ());
        }
        for (m, ()) in unit.members.iter() {
            queue.extend_from_slice(self.in_edges(self.morphisms[m].source));
            queue.extend_from_slice(self.in_edges(self.morphisms[m].target));
        }
    }

    /// G4: unit `u` may join an arm whose coverage is `covered` — every
    /// member's consumers outside the unit covered, and no member writing an
    /// observable sink (a live object nothing reads: the function's output).
    /// A dead `Temporary` a member writes (an unused value in the body) is
    /// the unit's own business: the driver runs it with the loop.
    fn unit_joins(&self, cx: &OwnCx, u: usize, covered: impl Fn(MorphismId) -> bool) -> bool {
        let unit = &cx.units[u];
        unit.members.iter().all(|(m, ())| {
            let t = self.morphisms[m].target;
            let outs = self.out_edges(t);
            if outs.is_empty() {
                return !cx.live.contains_key(t);
            }
            outs.iter()
                .all(|&c| unit.members.contains_key(c) || covered(c))
        })
    }

    /// G5, the user's decision (2026-12-04): **work written before a guard
    /// runs where written.** A lowered guard's arm `key` (its site, the arm)
    /// holds no work written outside it ([`Self::arm_at`]: the stamp) that
    /// may trap or not end wherever it runs — [`OwnCx::traps_here`], a loop
    /// by its handle, a nested site's `Phi` whose work holds such a morphism
    /// ([`Self::guard_site_traps_outside`]: firing it with the arm would run
    /// that work only when the arm is taken). Such work leaves the arm and
    /// runs at its own place, trapping there if it traps — before a later
    /// clock read too (the clock fence). The consumer closure's laziness
    /// stays for the rest: total work written before the guard that only
    /// the arm reads may still run with it (unobservable). Seeds (G2) and
    /// unused lines (step 2b) are the arm's by construction. A `Phi` no
    /// lowered guard closes (a builder's) carries no stamp: its arms keep
    /// the closure's laziness.
    fn guard_fence(
        &self,
        cx: &OwnCx,
        a: &mut ArmWork,
        key: (u32, usize),
        edge: MorphismId,
        phi_site: &SecondaryMap<MorphismId, usize>,
        finals: &[Option<[ArmWork; 2]>],
    ) {
        let ours = |m: MorphismId| {
            self.arm_at(m)
                .iter()
                .any(|x| x.site == key.0 && usize::from(x.arm.min(1)) == key.1)
        };
        let out: Vec<MorphismId> = a
            .own
            .keys()
            .filter(|&m| {
                m != edge
                    && !ours(m)
                    && !a.seeds.contains_key(m)
                    && !a.lines.contains_key(m)
                    && match phi_site.get(m) {
                        Some(&j) => self.guard_site_traps_outside(cx, j, phi_site, finals, ours),
                        None => cx.traps_here(self, m),
                    }
            })
            .collect();
        for m in out {
            match cx.unit_of_machinery.get(m) {
                Some(&u) if a.via_unit.contains_key(m) => {
                    for mm in cx.units[u].members.keys() {
                        a.via_unit.remove(mm);
                    }
                    for &h in &cx.units[u].enters {
                        a.own.remove(h);
                    }
                }
                _ => {
                    a.own.remove(m);
                }
            }
        }
    }

    /// Whether finalized site `j`'s work — its arms' final lists, the loops
    /// they own (by their handles), the sites nested in them — holds a
    /// morphism `ours` does not mark that may trap or not end wherever it
    /// runs ([`OwnCx::traps_here`]); `true` for a site not yet finalized.
    fn guard_site_traps_outside(
        &self,
        cx: &OwnCx,
        j: usize,
        phi_site: &SecondaryMap<MorphismId, usize>,
        finals: &[Option<[ArmWork; 2]>],
        ours: impl Fn(MorphismId) -> bool,
    ) -> bool {
        let mut stack = vec![j];
        let mut seen: Vec<usize> = Vec::new();
        while let Some(k) = stack.pop() {
            if seen.contains(&k) {
                continue;
            }
            seen.push(k);
            let Some(fk) = finals[k].as_ref() else {
                return true;
            };
            for w in fk {
                for m in w.own.keys() {
                    if !ours(m) && cx.traps_here(self, m) {
                        return true;
                    }
                    stack.extend(phi_site.get(m).copied());
                }
            }
        }
        false
    }

    /// G5 — clock epochs (clock-order review round 2, finding 2): work an arm
    /// holds that is written before a clock read its `Phi` is after (a lower
    /// [`Self::clock_epoch`]) leaves the arm and runs where it is written —
    /// firing it at the `Phi` would time it in the later bracket — unless it
    /// could then trap or not end: a morphism in its cone of that epoch within
    /// the arm's work (`a` and the final work of the sites nested in it) that
    /// [`Self::alone_local_trap`] or [`Self::fn_trap_alone`] marks, or a loop.
    /// Legality first: such work stays with its arm and is timed there.
    #[allow(clippy::too_many_arguments)]
    fn guard_epoch(
        &self,
        cx: &OwnCx,
        a: &mut ArmWork,
        phi: MorphismId,
        edge: MorphismId,
        nested: &[usize],
        finals: &[Option<[ArmWork; 2]>],
    ) {
        let Some(ep) = &cx.epoch else {
            return;
        };
        let at = ep[phi];
        let early = |m: MorphismId| ep.get(m).is_some_and(|&e| e < at);
        if !a.own.keys().any(|m| m != edge && early(m)) {
            return;
        }
        let mut work: SecondaryMap<MorphismId, ()> = SecondaryMap::new();
        let mut looped: SecondaryMap<MorphismId, ()> = SecondaryMap::new();
        let nested_work = nested
            .iter()
            .filter_map(|&j| finals[j].as_ref())
            .flat_map(|w| w.iter());
        for w in std::iter::once(&*a).chain(nested_work) {
            for m in w.own.keys() {
                work.insert(m, ());
            }
            for m in w.via_unit.keys() {
                work.insert(m, ());
                looped.insert(m, ());
            }
        }
        let mut keep: SecondaryMap<MorphismId, ()> = SecondaryMap::new();
        let mut pre: Vec<MorphismId> = work.keys().filter(|&m| early(m)).collect();
        pre.sort_unstable_by_key(|&m| cx.pos[m]);
        for m in pre {
            // A seed (G2) is the arm's whatever its epoch: an effect.
            let traps = looped.contains_key(m)
                || a.seeds.contains_key(m)
                || a.lines.contains_key(m)
                || cx.traps(self, m);
            if traps
                || self
                    .in_edges(self.morphisms[m].source)
                    .iter()
                    .any(|&p| keep.contains_key(p))
            {
                keep.insert(m, ());
            }
        }
        let leave: Vec<MorphismId> = a
            .own
            .keys()
            .filter(|&m| m != edge && early(m) && !keep.contains_key(m))
            .collect();
        for m in leave {
            a.own.remove(m);
        }
    }

    /// RE-CLOSE (G1) to a fixpoint. Subtraction can break consumer closure:
    /// a morphism may have joined this arm only because a nested site's work
    /// was also owned at walk time. A consumer is covered when the arm owns
    /// it, when a nested site whose `Phi` the arm still owns (at any depth,
    /// through owned units too) owns it in its final work, or when it is a
    /// member of a unit the arm owns. Anything dropped runs where the
    /// enclosing arm or the straight line runs it — always safe.
    ///
    /// `nested`: the sites' index and final work, for the transitive cover;
    /// `None` counts the arm's own work alone (the nested-blind re-close
    /// `guard_hoist_pure` compares against).
    fn guard_reclose(
        &self,
        cx: &OwnCx,
        w: &mut ArmWork,
        edge: MorphismId,
        nested: Option<NestedFinals<'_>>,
    ) {
        loop {
            // The transitive cover: this arm, then every finalized site whose
            // Phi the cover holds.
            let mut cover: SecondaryMap<MorphismId, ()> = SecondaryMap::new();
            let mut stack: Vec<MorphismId> = w.own.keys().chain(w.via_unit.keys()).collect();
            while let Some(m) = stack.pop() {
                if cover.insert(m, ()).is_some() {
                    continue;
                }
                if let Some((phi_site, finals)) = nested
                    && let Some(&j) = phi_site.get(m)
                    && let Some(fj) = finals[j].as_ref()
                {
                    for a in fj {
                        stack.extend(a.own.keys().chain(a.via_unit.keys()));
                    }
                }
            }
            let covered = |c: MorphismId| cover.contains_key(c);
            let mut drop: Vec<MorphismId> = Vec::new();
            for m in w.own.keys() {
                if m == edge {
                    continue;
                }
                let keep = if let Some(&u) = cx.unit_of_machinery.get(m) {
                    // Review find [0]: the handle stands for the whole unit,
                    // so it is re-tested with the JOIN predicate — the unit's
                    // outputs must still be consumed inside the arm.
                    self.unit_joins(cx, u, covered)
                } else {
                    self.out_edges(self.morphisms[m].target)
                        .iter()
                        .all(|&c| covered(c))
                };
                if !keep {
                    // G2: a seed's consumers are the walk's next step and its
                    // results' cones, all the arm's or its nested sites'.
                    if w.seeds.contains_key(m) {
                        debug_assert!(nested.is_none(), "re-close would drop G2 seed {m:?}");
                        continue;
                    }
                    // Step 2b: an unused line's readers are unused lines of
                    // the arm or of its nested sites — covered.
                    if w.lines.contains_key(m) {
                        continue;
                    }
                    drop.push(m);
                }
            }
            if drop.is_empty() {
                return;
            }
            for m in drop {
                if let Some(&u) = cx.unit_of_machinery.get(m)
                    && w.via_unit.contains_key(m)
                {
                    for mm in cx.units[u].members.keys() {
                        w.via_unit.remove(mm);
                    }
                    for &h in &cx.units[u].enters {
                        w.own.remove(h);
                    }
                } else {
                    w.own.remove(m);
                }
            }
        }
    }

    /// G1's limit — gate only what must be gated (review of step 1: a 4M-cell
    /// map both arms of a nested site read stopped being a device kernel).
    /// The work an arm keeps only because sites nested in it read it (what
    /// the nested-blind re-close drops) stays in the arm when it must: it may
    /// trap or not end wherever it runs ([`OwnCx::traps`]: the alone proof,
    /// loops), or it reads such work, or a loop the arm keeps, or it is a
    /// nested site's `Phi` whose site must fire with the arm
    /// ([`Self::guard_site_must`]). The rest is
    /// total and reads only work available outside the arm, so it runs where
    /// it is written — as before G1: a task, a split or a device cell, whether
    /// or not the arm is taken (running it is unobservable).
    fn guard_hoist_pure(
        &self,
        cx: &OwnCx,
        a: &mut ArmWork,
        edge: MorphismId,
        phi_site: &SecondaryMap<MorphismId, usize>,
        finals: &[Option<[ArmWork; 2]>],
    ) {
        let mut blind = a.clone();
        self.guard_reclose(cx, &mut blind, edge, None);
        if blind.own.len() == a.own.len() {
            return;
        }
        let mut drop: Vec<MorphismId> = a
            .own
            .keys()
            .filter(|&m| !blind.own.contains_key(m))
            .collect();
        drop.sort_unstable_by_key(|&m| cx.pos[m]);
        let mut gone: SecondaryMap<MorphismId, ()> = SecondaryMap::new();
        for m in drop {
            let kept = |p: MorphismId| a.has(p) && !gone.contains_key(p);
            // (A G2 seed never gets here: re-close keeps it, blind or not.)
            let must = cx.unit_of_machinery.contains_key(m)
                || cx.traps(self, m)
                // A nested site's `Phi` fires its arms' work: it stays when
                // that work may trap wherever it runs (review: `h1` inlined,
                // its `Phi` hoisted out of an untaken arm, fired its
                // `100 / y`), or reads work this arm keeps — hoisted, the
                // site loses its encloser, runs in the flat walk and reads
                // that work before the arm writes it (review of G1's limit:
                // `b -> { -true-> q; … }` beside a kept `10 / z -> q`).
                // Topo order decides every producer first.
                || phi_site
                    .get(m)
                    .is_some_and(|&j| self.guard_site_must(cx, j, phi_site, finals, kept))
                || self
                    .in_edges(self.morphisms[m].source)
                    .iter()
                    .any(|&p| kept(p));
            if !must {
                gone.insert(m, ());
            }
        }
        for m in gone.keys() {
            a.own.remove(m);
        }
    }

    /// Whether finalized site `j`'s work — its arms' final lists, the loops
    /// they own, the sites nested in them — must fire with an enclosing arm:
    /// it holds a morphism that may trap or not end wherever it runs
    /// ([`OwnCx::traps`], a loop), or one that reads a morphism `kept` marks
    /// (work the enclosing arm keeps).
    fn guard_site_must(
        &self,
        cx: &OwnCx,
        j: usize,
        phi_site: &SecondaryMap<MorphismId, usize>,
        finals: &[Option<[ArmWork; 2]>],
        kept: impl Fn(MorphismId) -> bool,
    ) -> bool {
        let reads_kept = |m: MorphismId| {
            self.in_edges(self.morphisms[m].source)
                .iter()
                .any(|&p| kept(p))
        };
        let mut stack = vec![j];
        let mut seen: Vec<usize> = Vec::new();
        while let Some(k) = stack.pop() {
            if seen.contains(&k) {
                continue;
            }
            seen.push(k);
            let Some(fk) = finals[k].as_ref() else {
                return true;
            };
            for w in fk {
                if !w.via_unit.is_empty() {
                    return true;
                }
                for m in w.own.keys() {
                    if cx.traps(self, m) || reads_kept(m) {
                        return true;
                    }
                    stack.extend(phi_site.get(m).copied());
                }
            }
        }
        false
    }
}
