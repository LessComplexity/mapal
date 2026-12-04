//! Guard facts (`guard_plan`'s flags; the loop units and live set ownership
//! reads) and the trap capability of paths and functions; the ownership half
//! (`guard_structure`) is `guard_own.rs`.

use super::*;

impl CategoryIr {
    /// Static element count for a Map/Zip/Enumerate/Iota/Fill/Fold site.
    pub(super) fn bulk_element_count(&self, m: MorphismId) -> u64 {
        let morph = &self.morphisms[m];
        let array = match morph.op {
            Operation::Fold { captures, .. } => self.pair_slot_source(morph.source, captures + 1),
            _ => Some(morph.target),
        }
        .expect("sealed bulk operation has its array operand");
        match self.objects[array].ty {
            Ty::Array { size, .. } => size,
            _ => unreachable!("sealed bulk operation has an array extent"),
        }
    }

    /// Direct trap capability within one function. Bounds proofs exempt Index
    /// only; Update remains trap-capable, as do integer Div/Mod.
    pub(super) fn path_local_trap_capable(&self, m: MorphismId, bounds: &BoundsProof) -> bool {
        let morph = &self.morphisms[m];
        match morph.op {
            Operation::Div | Operation::Mod => {
                matches!(self.objects[morph.target].ty, Ty::Int { .. })
            }
            Operation::Index => !bounds.proven(m),
            Operation::Update => true,
            _ => false,
        }
    }

    /// Per-function trap-capability fixpoint. Trap-free leaves flow backward
    /// through Call/Map/Fold references; unresolved cycles remain capable.
    pub(super) fn fn_trap_capabilities(&self) -> SecondaryMap<FuncId, bool> {
        self.facts
            .trap_capabilities
            .get_or_init(|| self.fn_trap_capabilities_compute())
            .clone()
    }

    pub(super) fn fn_trap_capabilities_compute(&self) -> SecondaryMap<FuncId, bool> {
        self.trap_fixpoint(|f, def| {
            let bounds = self.bounds_proof(f);
            def.morphisms
                .iter()
                .any(|&m| self.path_local_trap_capable(m, &bounds))
        })
    }

    /// ADR-0053 G5: whether each function may trap wherever it runs — its
    /// own morphisms judged by [`Self::alone_local_trap`] (no guard arm's
    /// condition, no captured range, an integer division by a constant other
    /// than 0 and −1 total), its bodies and callees likewise. Stored on the
    /// graph once, for every function.
    pub(super) fn fn_trap_alone(&self) -> SecondaryMap<FuncId, bool> {
        self.fn_trap_alone_ref().clone()
    }

    /// [`Self::fn_trap_alone`], by reference.
    pub(super) fn fn_trap_alone_ref(&self) -> &SecondaryMap<FuncId, bool> {
        self.facts.trap_alone.get_or_init(|| {
            self.trap_fixpoint(|f, def| {
                let bounds = self.bounds_alone(f);
                def.morphisms
                    .iter()
                    .any(|&m| self.alone_local_trap(m, &bounds))
            })
        })
    }

    /// Whether `m` alone (bodies and callees aside) may trap or diverge
    /// wherever it runs: an integer `Div` / `Mod` by anything but a constant
    /// other than 0 and −1 or a divisor `bounds` (the alone proof) ranges
    /// outside both, an `Index` `bounds` does not hold, an `Update`, a file
    /// read, a call (conservative), loop machinery (a loop may not end).
    pub(super) fn alone_local_trap(&self, m: MorphismId, bounds: &BoundsProof) -> bool {
        let morph = &self.morphisms[m];
        match morph.op {
            Operation::Div | Operation::Mod => {
                matches!(self.objects[morph.target].ty, Ty::Int { .. })
                    && self
                        .pair_slot_source(morph.source, 1)
                        .is_none_or(|d| !safe_integer_divisor(&self.objects[d]))
                    && !bounds.divisor_total(m)
            }
            Operation::Index => !bounds.proven(m),
            Operation::Update
            | Operation::Read
            | Operation::Call(_)
            | Operation::LoopEnter
            | Operation::LoopBack
            | Operation::LoopExit => true,
            _ => false,
        }
    }

    /// The trap-capability fixpoint over the call and body graph: `local`
    /// marks a function's own capability; trap-free leaves flow backward
    /// through Call/Map/Fold references; unresolved cycles remain capable.
    fn trap_fixpoint(
        &self,
        local: impl Fn(FuncId, &crate::graph::FuncDef) -> bool,
    ) -> SecondaryMap<FuncId, bool> {
        let mut capable = SecondaryMap::new();
        let mut remaining = SecondaryMap::new();
        let mut dependents: SecondaryMap<FuncId, Vec<FuncId>> = SecondaryMap::new();
        for (f, _) in self.funcs() {
            capable.insert(f, true);
            dependents.insert(f, Vec::new());
        }

        for (f, def) in self.funcs() {
            let local = local(f, def);
            let mut refs = Vec::new();
            for &m in &def.morphisms {
                match self.morphisms[m].op {
                    Operation::Call(g)
                    | Operation::Map { body: g, .. }
                    | Operation::Fold { body: g, .. } => refs.push(g),
                    _ => {}
                }
            }
            for &g in &refs {
                if let Some(callers) = dependents.get_mut(g) {
                    callers.push(f);
                }
            }
            if !local {
                remaining.insert(f, refs.len());
            }
        }

        let mut worklist = Vec::new();
        for (f, _) in self.funcs() {
            if remaining.get(f) == Some(&0) {
                capable.insert(f, false);
                worklist.push(f);
            }
        }
        let mut cursor = 0;
        while cursor < worklist.len() {
            let trap_free = worklist[cursor];
            cursor += 1;
            for &caller in dependents
                .get(trap_free)
                .map(Vec::as_slice)
                .unwrap_or_default()
            {
                let ready = if let Some(left) = remaining.get_mut(caller) {
                    *left -= 1;
                    *left == 0
                } else {
                    false
                };
                if ready {
                    capable.insert(caller, false);
                    worklist.push(caller);
                }
            }
        }
        capable
    }

    /// Trap capability at a path-plan site, including referenced closures.
    pub(super) fn path_trap_capable(
        &self,
        m: MorphismId,
        bounds: &BoundsProof,
        capable: &SecondaryMap<FuncId, bool>,
    ) -> bool {
        if self.path_local_trap_capable(m, bounds) {
            return true;
        }
        match self.morphisms[m].op {
            Operation::Call(g)
            | Operation::Map { body: g, .. }
            | Operation::Fold { body: g, .. } => capable.get(g).copied().unwrap_or(true),
            // ADR-0045 D4: a read fails where its file is missing or of
            // another length.
            Operation::Read => true,
            _ => false,
        }
    }

    /// Per-Phi guard sites (plan-s39): the condition object, each arm's
    /// exclusive work ([`Self::guard_structure`]: consumer closure from the
    /// arm's edge, nested sites' final work subtracted so own-lists
    /// partition, total work shared with nested sites left where it is
    /// written — doc on [`GuardArm`]) and the flags
    /// [`GuardSite::gated`] reads. Sites come nested-first (each after every
    /// site nested in its arms; the topo order of their `Phi` wherever that
    /// holds). A Phi whose triple is not the builder's three-`Pair` shape is
    /// skipped — consumers keep strict semantics for it.
    pub fn guard_plan(&self, f: FuncId) -> Vec<GuardSite> {
        self.fact(f, |s| &s.guard_plan, || self.guard_plan_compute(f))
    }

    pub(super) fn guard_plan_compute(&self, f: FuncId) -> Vec<GuardSite> {
        let topo = self.topo_order(f);

        // No Phi ⇒ no sites. Skip the unit construction, bounds proof and
        // trap-capability fixpoint entirely — most functions are Phi-free,
        // and this query runs per pass per fixpoint round (S40 compile-time
        // A/B: the sweep regressed +16% before this gate).
        if !topo.iter().any(|&m| self.morphisms[m].op == Operation::Phi) {
            return Vec::new();
        }

        let mut sites = self.guard_structure(f);
        if sites.is_empty() {
            return sites;
        }
        let (mut units, unit_of_machinery, _) = self.guard_units(f, &topo);
        let bounds = self.bounds_proof(f);
        let trap_capable = self.fn_trap_capabilities();

        // Unit trap flags: any member trap-capable (transitively, via bodies
        // and calls). Needed because unit internals never enter an own-list —
        // the LoopEnter handle must carry the whole unit's flag.
        for unit in &mut units {
            unit.can_trap = unit
                .members
                .iter()
                .any(|(m, ())| self.path_trap_capable(m, &bounds, &trap_capable));
        }
        for site in &mut sites {
            for arm in [&mut site.on_true, &mut site.on_false] {
                // Flags describe the FINAL list, not the raw walk. A LoopEnter
                // handle carries its whole unit's trap flag, and a loop is
                // heavy by definition (unbounded trip count).
                arm.can_trap = arm.own.iter().any(|&m| {
                    self.path_trap_capable(m, &bounds, &trap_capable)
                        || unit_of_machinery.get(m).is_some_and(|&u| units[u].can_trap)
                });
                arm.heavy = arm.own.iter().any(|&m| {
                    matches!(
                        self.morphisms[m].op,
                        Operation::Map { .. }
                            | Operation::Fold { .. }
                            | Operation::Zip
                            | Operation::Enumerate
                            | Operation::Iota
                            | Operation::Fill
                            | Operation::Call(_)
                            | Operation::LoopEnter
                    )
                });
                // An `Index` the proof holds in bounds only under this arm's
                // condition is safe only while the arm runs alone: gate it.
                arm.cond_reads = bounds.arm_used(arm.edge);
                // ADR-0053 D7: the arm threads the world token (a token
                // operation, its packing, a token loop's handle, the boundary
                // edge of a token slot).
                arm.effects = arm.own.iter().any(|&m| {
                    let morph = &self.morphisms[m];
                    ty_contains_token(&self.objects[morph.source].ty)
                        && ty_contains_token(&self.objects[morph.target].ty)
                });
            }
        }

        // TRANSITIVE flags. Subtraction moved each nested site's work out of
        // the enclosing arm's list, so direct flags under-report: `calc`'s
        // 5-arm match right-folds to nested Phis with `a % b` innermost, and
        // the outer arms looked trap-free because the `Div`/`Mod` had been
        // attributed to the innermost site. Ungated, the outer arms then ran
        // the whole nested chain and `calc(0, 20, 0)` still trapped. An arm
        // that gates a nested site (its `Phi` in the arm's list, or in a loop
        // unit whose handle is) inherits that site's flags. Sites come
        // nested-first (`guard_structure`), so one forward pass suffices.
        let phi_site: SecondaryMap<MorphismId, usize> =
            sites.iter().enumerate().map(|(i, s)| (s.phi, i)).collect();
        let nests = |own: &[MorphismId]| -> Vec<usize> {
            let mut out: Vec<usize> = Vec::new();
            for &m in own {
                out.extend(phi_site.get(m).copied());
                if let Some(&u) = unit_of_machinery.get(m)
                    && self.morphisms[m].op == Operation::LoopEnter
                {
                    out.extend(
                        units[u]
                            .members
                            .keys()
                            .filter_map(|mm| phi_site.get(mm).copied()),
                    );
                }
            }
            out
        };
        let direct: Vec<[Vec<usize>; 2]> = sites
            .iter()
            .map(|s| [nests(&s.on_true.own), nests(&s.on_false.own)])
            .collect();
        for (i, arms) in direct.iter().enumerate() {
            for (k, nested) in arms.iter().enumerate() {
                let (mut trap, mut heavy, mut acts) = (false, false, false);
                for &j in nested {
                    debug_assert!(j < i, "guard_structure lists nested sites first");
                    let s = &sites[j];
                    trap |= s.on_true.can_trap || s.on_false.can_trap;
                    heavy |= s.on_true.heavy || s.on_false.heavy;
                    acts |= s.on_true.effects || s.on_false.effects;
                }
                let arm = if k == 0 {
                    &mut sites[i].on_true
                } else {
                    &mut sites[i].on_false
                };
                arm.can_trap |= trap;
                arm.heavy |= heavy;
                arm.effects |= acts;
            }
        }

        // ENCLOSED (ADR-0053 D7): a site whose `Phi` lies in the work of a
        // gated arm and whose work must fire with that arm — it is gated by
        // its own flags, its work (nested sites' and owned loops' included)
        // reads work only a gated site fires, or an enclosing arm's condition
        // narrows it (`cond_reads` up the chain: its proof may hold only
        // there), or its `Phi` is a G2 seed — a guard on the arm's effect
        // results (the clock's milliseconds, a read's array), whose `Phi`
        // only the arm runs: when it dies in the arm its eager arms would run
        // in the flat walk alone, which a loop body's driver never takes (it
        // runs the body's cones, which a dead value is in none of) — or an
        // unused line of the arm (step 2b, a dead guard in it). Ungated,
        // its arms run in the flat walk. A total, light site
        // that reads only work every walk runs stays ungated (G1's limit:
        // ownership hoists total shared work out of the enclosing arm).
        // Downward, outer sites first: a site's reads are judged against the
        // work of the gated sites enclosing it, decided before it.
        let mut parents: Vec<Vec<(usize, usize)>> = vec![Vec::new(); sites.len()];
        for (j, arms) in direct.iter().enumerate() {
            for (k, nested) in arms.iter().enumerate() {
                for &i in nested {
                    parents[i].push((j, k));
                }
            }
        }
        let arm_of = |s: &GuardSite, k: usize| {
            if k == 0 {
                s.on_true.cond_reads
            } else {
                s.on_false.cond_reads
            }
        };
        let mut narrowed = vec![false; sites.len()];
        let mut fired: SecondaryMap<MorphismId, ()> = SecondaryMap::new();
        // Step 2b: an unused line of an arm (`arm_lines`) is likewise only
        // the arm's — a dead guard written in an arm fires at its `Phi`
        // only, so its eager arms would run in the flat walk alone.
        let lines = self.arm_lines(f);
        let seeds: SecondaryMap<MorphismId, ()> = self
            .token_arms(f)
            .values()
            .flat_map(|a| a.work.iter().flatten().map(|&m| (m, ())))
            .chain(
                lines
                    .values()
                    .flat_map(|l| l.dead.iter().flatten().map(|&m| (m, ()))),
            )
            .collect();
        for i in (0..sites.len()).rev() {
            narrowed[i] = parents[i]
                .iter()
                .any(|&(j, k)| arm_of(&sites[j], k) || narrowed[j]);
            if parents[i].iter().any(|&(j, _)| sites[j].gated()) {
                sites[i].enclosed = sites[i].gated()
                    || narrowed[i]
                    || seeds.contains_key(sites[i].phi)
                    || self.guard_reads_fired(
                        i,
                        &sites,
                        &direct,
                        &units,
                        &unit_of_machinery,
                        &fired,
                    );
            }
            if sites[i].gated() {
                for &m in sites[i].on_true.own.iter().chain(&sites[i].on_false.own) {
                    fired.insert(m, ());
                    if let Some(&u) = unit_of_machinery.get(m) {
                        for mm in units[u].members.keys() {
                            fired.insert(mm, ());
                        }
                    }
                }
            }
        }
        if cfg!(debug_assertions) {
            self.guard_plan_check(f, &sites, &units, &unit_of_machinery, &topo);
        }
        sites
    }

    /// `guard_plan`'s postcondition (debug builds): own lists partition the
    /// owned work (one owning arm each), and gated work is read only by gated
    /// work — no morphism outside every gated site's work (own lists, the
    /// members of the loops they own) reads what a gated site fires, except
    /// the owning `Phi` through its triple. A violation is a read before the
    /// write wherever the arm fires later than its reader runs (an ungated
    /// site whose encloser lost its `Phi`, a hoisted reader). And gated work
    /// reads from outside only what is written before the outermost gated
    /// `Phi` that fires it, in `topo` — where every walk runs it (ADR-0053
    /// G2, step-2 review: a dead line of an acting arm read a loop's result
    /// `topo_order` placed after the `Phi`). In a loop body that means the
    /// trip's phase too: the driver runs the decide cone before the advance
    /// cone (ADR-0016), so work a decide-cone `Phi` fires reads nothing of the
    /// same loop's advance cone (step-2 review, round 2: an arm's dead line
    /// read a body value `loop_plan` had put in the advance cone).
    fn guard_plan_check(
        &self,
        f: FuncId,
        sites: &[GuardSite],
        units: &[LoopUnit],
        unit_of_machinery: &SecondaryMap<MorphismId, usize>,
        topo: &[MorphismId],
    ) {
        let mut owner: SecondaryMap<MorphismId, MorphismId> = SecondaryMap::new();
        for s in sites {
            for &m in s.on_true.own.iter().chain(&s.on_false.own) {
                let prev = owner.insert(m, s.phi);
                debug_assert!(prev.is_none(), "guard_plan: {m:?} has two owning arms");
            }
        }
        let mut fired: SecondaryMap<MorphismId, MorphismId> = SecondaryMap::new();
        for s in sites.iter().filter(|s| s.gated()) {
            for &m in s.on_true.own.iter().chain(&s.on_false.own) {
                fired.insert(m, s.phi);
                if let Some(&u) = unit_of_machinery.get(m) {
                    for mm in units[u].members.keys() {
                        fired.insert(mm, s.phi);
                    }
                }
            }
        }
        for (m, &phi) in fired.iter() {
            for &c in self.out_edges(self.morphisms[m].target) {
                debug_assert!(
                    c == phi || fired.contains_key(c),
                    "guard_plan: {c:?} outside every gated arm reads {m:?}, which the gated \
                     site of {phi:?} fires"
                );
            }
        }
        let pos: SecondaryMap<MorphismId, usize> =
            topo.iter().enumerate().map(|(i, &m)| (m, i)).collect();
        // Each loop body morphism's loop and phase (`true`: advance).
        let mut phase: SecondaryMap<MorphismId, (ObjectId, bool)> = SecondaryMap::new();
        for scc in self.loop_structure(f) {
            for plan in scc.merges.iter().filter_map(|&mg| self.loop_plan(f, mg)) {
                for &m in &plan.decide_order {
                    phase.insert(m, (plan.merge, false));
                }
                for &m in &plan.advance_order {
                    phase.insert(m, (plan.merge, true));
                }
            }
        }
        let top = |m: MorphismId| {
            let mut phi = fired[m];
            while let Some(&up) = fired.get(phi) {
                phi = up;
            }
            phi
        };
        for m in fired.keys() {
            let at = top(m);
            for &p in self.in_edges(self.morphisms[m].source) {
                // A merge's `LoopBack` wrote it on the trip before.
                if self.morphisms[p].op == Operation::LoopBack {
                    continue;
                }
                let runs = match fired.contains_key(p) {
                    true if top(p) == at => continue,
                    true => top(p),
                    false => p,
                };
                let later = match (phase.get(at), phase.get(runs)) {
                    (Some(&(l, false)), Some(&(k, true))) => l == k,
                    _ => false,
                };
                debug_assert!(
                    pos[runs] < pos[at] && !later,
                    "guard_plan: {m:?} ({:?} {:?}), which the gated site of {at:?} ({:?}) \
                     fires, reads {p:?} ({:?} {:?}), which runs after that Phi (at {} vs {}, \
                     phase {:?} vs {:?})",
                    self.morphisms[m].op,
                    self.arm_at(m),
                    self.arm_at(at),
                    self.morphisms[p].op,
                    self.arm_at(p),
                    pos[runs],
                    pos[at],
                    phase.get(at),
                    phase.get(runs)
                );
            }
        }
        // ADR-0053 D7: every token Phi gated, its arms' token operations
        // in their arm's transitive work (own lists, nested sites', the
        // loops they own).
        let phi_site: SecondaryMap<MorphismId, usize> =
            sites.iter().enumerate().map(|(i, s)| (s.phi, i)).collect();
        let transitive = |i: usize, k: usize| {
            let mut work: SecondaryMap<MorphismId, ()> = SecondaryMap::new();
            let arm = |s: &GuardSite, k: usize| match k {
                0 => s.on_true.own.clone(),
                _ => s.on_false.own.clone(),
            };
            let mut stack = arm(&sites[i], k);
            while let Some(m) = stack.pop() {
                if work.insert(m, ()).is_some() {
                    continue;
                }
                if let Some(&j) = phi_site.get(m) {
                    stack.extend(arm(&sites[j], 0));
                    stack.extend(arm(&sites[j], 1));
                }
                if let Some(&u) = unit_of_machinery.get(m)
                    && self.morphisms[m].op == Operation::LoopEnter
                {
                    stack.extend(units[u].members.keys());
                }
            }
            work
        };
        self.guard_token_check(sites, transitive);
        // ADR-0053 step 2b: and every trap-capable line written in an arm
        // in that arm's transitive work.
        self.guard_stamp_check(f, sites, units, transitive);
    }

    /// Whether site `i`'s work — its arms' own lists, the members of the
    /// loops they own and, transitively, the work of the sites nested in
    /// them — reads a morphism of `fired` (the work gated sites fire).
    fn guard_reads_fired(
        &self,
        i: usize,
        sites: &[GuardSite],
        direct: &[[Vec<usize>; 2]],
        units: &[LoopUnit],
        unit_of_machinery: &SecondaryMap<MorphismId, usize>,
        fired: &SecondaryMap<MorphismId, ()>,
    ) -> bool {
        if fired.is_empty() {
            return false;
        }
        let reads = |m: MorphismId| {
            self.in_edges(self.morphisms[m].source)
                .iter()
                .any(|&p| fired.contains_key(p))
        };
        let mut stack = vec![i];
        let mut seen = vec![false; sites.len()];
        while let Some(s) = stack.pop() {
            if std::mem::replace(&mut seen[s], true) {
                continue;
            }
            for &m in sites[s].on_true.own.iter().chain(&sites[s].on_false.own) {
                if reads(m) {
                    return true;
                }
                if let Some(&u) = unit_of_machinery.get(m)
                    && units[u].members.keys().any(reads)
                {
                    return true;
                }
            }
            stack.extend(direct[s].iter().flatten().copied());
        }
        false
    }

    /// The live objects of `f` (ownership's `OwnCx::live`): backward-reachable from
    /// the output and from every token-bearing object.
    pub(super) fn guard_live(&self, f: FuncId) -> SecondaryMap<ObjectId, ()> {
        let mut live: SecondaryMap<ObjectId, ()> = SecondaryMap::new();
        let mut stack: Vec<ObjectId> = Vec::new();
        if let Some(fd) = self.func(f) {
            live.insert(fd.output, ());
            stack.push(fd.output);
        }
        for o in self.func_objects(f) {
            if ty_contains_token(&self.objects[o].ty) && live.insert(o, ()).is_none() {
                stack.push(o);
            }
        }
        while let Some(o) = stack.pop() {
            for &m in self.in_edges(o) {
                let s = self.morphisms[m].source;
                if live.insert(s, ()).is_none() {
                    stack.push(s);
                }
            }
        }
        live
    }

    /// Loop UNITS (plan-s40) of `f` for guard ownership: per SCC, the whole
    /// sequential region the flat walk hands the driver, by member and by
    /// machinery morphism. `can_trap` is left `false` (flags are
    /// [`Self::guard_plan`]'s).
    #[allow(clippy::type_complexity)]
    pub(super) fn guard_units(
        &self,
        f: FuncId,
        topo: &[MorphismId],
    ) -> (
        Vec<LoopUnit>,
        SecondaryMap<MorphismId, usize>,
        SecondaryMap<MorphismId, usize>,
    ) {
        // plan-s40: loop UNITS — per SCC, the whole sequential region the flat
        // walk hands the driver (SCC-incident morphisms, machinery, and the
        // loop_plan cones; the same construction as path_plan's loop_members).
        // An arm owns a loop as a unit or not at all: per-morphism consumer
        // closure provably cannot complete a cycle, so the only machinery it
        // can reach alone is the exit boundary, and gating that fragment
        // starves the driver ("route object built before read", S39 §4a).
        let mut units: Vec<LoopUnit> = Vec::new();
        let mut unit_of_machinery: SecondaryMap<MorphismId, usize> = SecondaryMap::new();
        let mut unit_of_member: SecondaryMap<MorphismId, usize> = SecondaryMap::new();
        for scc in self.loop_structure(f) {
            let mut objects: SecondaryMap<ObjectId, ()> = SecondaryMap::new();
            for &o in &scc.objects {
                objects.insert(o, ());
            }
            let mut members: SecondaryMap<MorphismId, ()> = SecondaryMap::new();
            for &m in topo {
                let morph = &self.morphisms[m];
                if objects.contains_key(morph.source) || objects.contains_key(morph.target) {
                    members.insert(m, ());
                }
            }
            let mut canonical = scc.merges.len() == 1 && self.loop_plan(f, scc.merges[0]).is_some();
            for &merge in &scc.merges {
                if let Some(plan) = self.loop_plan(f, merge) {
                    for &m in plan
                        .decide_order
                        .iter()
                        .chain(&plan.advance_order)
                        .chain(&plan.exits)
                    {
                        members.insert(m, ());
                    }
                }
            }
            let idx = units.len();
            let mut enters = Vec::new();
            for (m, ()) in members.iter() {
                if matches!(
                    self.morphisms[m].op,
                    Operation::LoopEnter | Operation::LoopBack | Operation::LoopExit
                ) {
                    if let Some(&prev) = unit_of_machinery.get(m) {
                        // Machinery shared between two SCC regions: neither
                        // unit is independently drivable — never join either.
                        units[prev].canonical = false;
                        canonical = false;
                    }
                    unit_of_machinery.insert(m, idx);
                    if matches!(self.morphisms[m].op, Operation::LoopEnter) {
                        enters.push(m);
                    }
                }
                unit_of_member.insert(m, idx);
            }
            units.push(LoopUnit {
                members,
                enters,
                canonical,
                can_trap: false,
            });
        }

        (units, unit_of_machinery, unit_of_member)
    }
}
