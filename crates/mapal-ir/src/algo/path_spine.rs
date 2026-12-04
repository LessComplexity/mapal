//! `path_plan`'s host spine: each loop's region, the loops and guard arms the
//! host runs, and the host-value cone — what never becomes a task dispatched
//! at launch (plan-time-builtin, plan-s39/s40, ADR-0045 D8, ADR-0053 P0/P1).

use super::*;

/// What `path_plan` keeps on the host spine, and the loop regions.
pub(super) struct Spine {
    /// Each loop's complete sequential region, in topo order.
    pub loop_members: Vec<Vec<MorphismId>>,
    /// Members of loops the host runs (a token-bearing member, or a loop
    /// reading a host value).
    pub host_loop_member: SecondaryMap<MorphismId, ()>,
    /// A pure loop's id, for a member that is not the host's.
    pub loop_of: SecondaryMap<MorphismId, usize>,
    /// Every gated arm's own work.
    pub gated: SecondaryMap<MorphismId, ()>,
    /// Scalar work reading a host value, and gated host `Phi`s' arm work (P0).
    pub host_cone: SecondaryMap<MorphismId, ()>,
    /// Ungated bulk ops reading a host value: tasks pinned to the spine.
    pub host_read_bulk: SecondaryMap<MorphismId, ()>,
    /// ADR-0053 P1: acting sites' `Phi`s and transitive arm work.
    pub host_site: SecondaryMap<MorphismId, ()>,
    /// Each gated site's transitive arm work, by `Phi`: its arms' own lists,
    /// the work of the gated sites nested in them and the members of the
    /// loops they own — everything that site's `Phi` fires.
    pub site_work: SecondaryMap<MorphismId, Vec<MorphismId>>,
}

impl CategoryIr {
    /// Whether `m` reads or writes a token-bearing object.
    pub(super) fn path_is_token(&self, m: MorphismId) -> bool {
        let morph = &self.morphisms[m];
        ty_contains_token(&self.objects[morph.source].ty)
            || ty_contains_token(&self.objects[morph.target].ty)
    }

    /// The host spine of `f` over its topo order `topo` ([`Spine`]).
    pub(super) fn path_spine(&self, f: FuncId, topo: &[MorphismId]) -> Spine {
        let is_token = |m: MorphismId| self.path_is_token(m);

        // Recover each loop's complete sequential region. SCC incidence covers
        // the cycle and loop control; loop_plan adds computed route cones that
        // execute inside a canonical loop despite sitting outside the SCC.
        let loops = self.loop_structure(f);
        let mut loop_members = Vec::with_capacity(loops.len());
        for scc in &loops {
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
            loop_members.push(
                topo.iter()
                    .copied()
                    .filter(|m| members.contains_key(*m))
                    .collect::<Vec<_>>(),
            );
        }

        let mut host_loop_member: SecondaryMap<MorphismId, ()> = SecondaryMap::new();
        for members in &loop_members {
            if members.iter().copied().any(&is_token) {
                for &m in members {
                    host_loop_member.insert(m, ());
                }
            }
        }
        // plan-s39: guard-arm-owned morphisms fold into their Phi's Seq task —
        // a Split site cannot be gated (it is dispatched at launch, before the
        // condition's value exists), so a gated bulk op runs sequentially
        // inside its arm's branch instead.
        // ponytail: sequential guarded maps; per-task enable predicates in
        // mapal-rt if a real program ever guards a big map.
        let gated: SecondaryMap<MorphismId, ()> = {
            let mut g = SecondaryMap::new();
            for site in self.guard_plan(f).into_iter().filter(GuardSite::gated) {
                for &m in site.on_true.own.iter().chain(site.on_false.own.iter()) {
                    g.insert(m, ());
                }
            }
            g
        };
        let is_bulk = |m: MorphismId| {
            matches!(
                self.morphisms[m].op,
                Operation::Map { .. }
                    | Operation::Fold { .. }
                    | Operation::Zip
                    | Operation::Enumerate
                    | Operation::Iota
                    | Operation::Fill
            )
        };

        // The function's input and what a `Proj` takes out of it exist at entry
        // (a token product's array field included): not host values.
        let mut at_entry: SecondaryMap<ObjectId, ()> = SecondaryMap::new();
        if let Some(fd) = self.func(f) {
            at_entry.insert(fd.input, ());
        }
        for &m in topo {
            let morph = &self.morphisms[m];
            if matches!(morph.op, Operation::Proj { .. }) && at_entry.contains_key(morph.source) {
                at_entry.insert(morph.target, ());
            }
        }
        // ADR-0053 (hand-off from clock-order): a gated `Phi` the host runs
        // (its condition a host value) fires its arms there — the emitter
        // emits their work inside its branch on the host — so that work, a
        // nested site's and an owned loop's whole, is host-spine work here
        // too: never a launch-dispatched task that runs it before (or beside)
        // the condition, and its reads of task objects wait like any host
        // read.
        let mut site_work: SecondaryMap<MorphismId, Vec<MorphismId>> = SecondaryMap::new();
        for site in self.guard_plan(f).into_iter().filter(GuardSite::gated) {
            let mut work = Vec::new();
            for &m in site.on_true.own.iter().chain(&site.on_false.own) {
                work.push(m);
                work.extend(site_work.get(m).into_iter().flatten().copied());
                if self.morphisms[m].op == Operation::LoopEnter
                    && let Some(ms) = loop_members.iter().find(|ms| ms.contains(&m))
                {
                    work.extend(ms.iter().copied());
                }
            }
            site_work.insert(site.phi, work);
        }
        // ADR-0053 P1: an acting site (a gated site whose arms act) runs on
        // the host spine — its `Phi`, its arms' work, the sites gated in them
        // and the loops they own, all inside the `Phi`'s branch: an untaken
        // arm opens no file and reads no clock, and none of it is a task
        // dispatched at launch, before its condition exists. Its clock and
        // read are no tasks (`is_clock`, `is_read`), its loops no `Seq` task
        // of their own (`loop_of`).
        let mut host_site: SecondaryMap<MorphismId, ()> = SecondaryMap::new();
        for site in self.guard_plan(f) {
            if !site.gated() || !(site.on_true.effects || site.on_false.effects) {
                continue;
            }
            host_site.insert(site.phi, ());
            for &m in site_work.get(site.phi).into_iter().flatten() {
                host_site.insert(m, ());
            }
        }
        let mut loop_of: SecondaryMap<MorphismId, usize> = SecondaryMap::new();
        for (loop_id, members) in loop_members.iter().enumerate() {
            if !members.iter().copied().any(&is_token) {
                for &m in members {
                    if !host_loop_member.contains_key(m)
                        && !host_site.contains_key(m)
                        && !loop_of.contains_key(m)
                    {
                        loop_of.insert(m, loop_id);
                    }
                }
            }
        }

        // plan-time-builtin, generalized (structure: host-value cone): a
        // value the host spine writes — a clock read, a token operation's
        // product (an effectful call's result, the payload a printing loop
        // exits with), a host loop's state — exists only once the host
        // reaches its producer, while tasks are dispatched at launch. A task
        // reading one races the write (§4.5 Law 1: no transformation reads
        // data not present at its location; the symptoms: a NEGATIVE elapsed,
        // a stale index trapping out of bounds, a null view). So the consumer
        // cone follows the host: a scalar consumer joins the spine (scalar
        // arithmetic in practice, so this costs nothing), a loop reading one
        // runs as a host loop, and an ungated bulk op reading one stays a task
        // pinned to the spine at its own topo position, after the producer —
        // sequential, which is correct before it is fast.
        // ADR-0045 D8: a file read is a DAG node too, for the opposite reason
        // to the clock: its value is an array the program's bulk work reads,
        // and a task reading a spine-written value races the write (the
        // clock's cone could stay on the spine; a model's weights cannot).
        // As a task — the read and the `Proj` of its array out of the
        // `(token, array)` pair — its readers depend on it by ordinary
        // dataflow edges, and it starts as soon as the run launches (a file
        // loads beside the work that does not read it). A failed read is a
        // trap site: it records its failure at its topo position, like a
        // task's trap, and the first checkpoint past it delivers it — after
        // every output and trap the oracle gives before it.
        let is_clock = |m: MorphismId| {
            matches!(self.morphisms[m].op, Operation::TimeMs) && !host_site.contains_key(m)
        };
        let is_read = |m: MorphismId| {
            (matches!(self.morphisms[m].op, Operation::Read)
                || self.read_of(self.morphisms[m].target).is_some())
                && !host_site.contains_key(m)
        };
        let mut host_value: SecondaryMap<ObjectId, ()> = SecondaryMap::new();
        let mut host_cone: SecondaryMap<MorphismId, ()> = SecondaryMap::new();
        let mut host_read_bulk: SecondaryMap<MorphismId, ()> = SecondaryMap::new();
        loop {
            let mut grew = false;
            for (phi, work) in site_work.iter() {
                if host_cone.contains_key(phi) || host_loop_member.contains_key(phi) {
                    for &m in work {
                        grew |= host_cone.insert(m, ()).is_none();
                    }
                }
            }
            for &m in topo {
                let morph = &self.morphisms[m];
                // A file read (and the `Proj` of its array) is a task its
                // readers depend on by dataflow edges (ADR-0045 D8): the token
                // it takes orders nothing it computes, and its array is no
                // host value.
                if is_read(m) {
                    continue;
                }
                let on_host = (is_token(m) && !is_clock(m) && !is_read(m))
                    || is_clock(m)
                    || host_loop_member.contains_key(m)
                    || host_cone.contains_key(m)
                    || host_site.contains_key(m);
                if on_host {
                    if !at_entry.contains_key(morph.target) {
                        grew |= host_value.insert(morph.target, ()).is_none();
                    }
                    continue;
                }
                if !host_value.contains_key(morph.source) || host_read_bulk.contains_key(m) {
                    continue;
                }
                grew = true;
                if let Some(&id) = loop_of.get(m) {
                    for &x in &loop_members[id] {
                        host_loop_member.insert(x, ());
                    }
                } else if is_bulk(m) && !gated.contains_key(m) {
                    host_read_bulk.insert(m, ());
                } else {
                    host_cone.insert(m, ());
                }
            }
            if !grew {
                break;
            }
        }

        Spine {
            loop_members,
            host_loop_member,
            loop_of,
            gated,
            host_cone,
            host_read_bulk,
            host_site,
            site_work,
        }
    }
}
