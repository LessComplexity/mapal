//! ADR-0053 G2 — the token walk of a token-bearing `Phi`'s arm, the work
//! that seeds the arm before consumer closure (`guard_own.rs`), and the D7
//! postcondition that checks it ended up gated.
//!
//! An arm's walk objects are the token-bearing objects upstream of its slot's
//! token (through token-carrying edges, back edges aside) that are not
//! upstream of the other slot's: after the fork, before the meet (I4′ makes
//! them the arm's alone). The arm's walk work is what writes them — the token
//! operations, the `Pair` / `Proj` edges threading the token with their
//! co-writers, nested meets, the machinery of loops in the arm — and the cone
//! of every non-token result they have (a clock's milliseconds, a read's
//! array, a loop's payload; by I3 it dies in the arm or reaches its slot),
//! with the co-writers of the products in it. None of it may run unless the
//! arm is taken: it reads what only the arm writes. Where the cone enters
//! the body of a loop the walk does not step over (an unused line in a later
//! loop of the arm reading a printing loop's result — ADR-0053 step 3), that
//! loop is computed from the arm's effect results (I3): its `LoopEnter`
//! handle joins the work, so the arm holds the loop whole and its body is no
//! input.

use super::*;

impl CategoryIr {
    /// The token-bearing objects upstream of `x` (itself included), through
    /// in-edges whose source carries the token, `LoopBack` edges aside.
    fn token_upstream(&self, x: ObjectId) -> SecondaryMap<ObjectId, ()> {
        let mut seen: SecondaryMap<ObjectId, ()> = SecondaryMap::new();
        if !ty_contains_token(&self.objects[x].ty) {
            return seen;
        }
        seen.insert(x, ());
        let mut stack = vec![x];
        while let Some(o) = stack.pop() {
            for &m in self.in_edges(o) {
                let morph = &self.morphisms[m];
                if morph.op == Operation::LoopBack
                    || !ty_contains_token(&self.objects[morph.source].ty)
                {
                    continue;
                }
                if seen.insert(morph.source, ()).is_none() {
                    stack.push(morph.source);
                }
            }
        }
        seen
    }

    /// The walk objects of the arm whose boundary edge is `edge`, the other
    /// arm's being `other` (empty when the slot carries no token).
    pub(super) fn guard_walk_objects(&self, edge: MorphismId, other: MorphismId) -> Vec<ObjectId> {
        let mine = self.token_upstream(self.morphisms[edge].source);
        if mine.is_empty() {
            return Vec::new();
        }
        let theirs = self.token_upstream(self.morphisms[other].source);
        mine.keys().filter(|&o| !theirs.contains_key(o)).collect()
    }

    /// **The arms of every token-bearing `Phi` of `f`** ([`TokenArms`]), by
    /// `Phi`: each arm's walk work and what the two read from outside. A
    /// `Phi` whose source is not the builder's triple has none (seal refuses
    /// it). Stored: `topo_order` and `guard_structure` read it.
    pub fn token_arms(&self, f: FuncId) -> SecondaryMap<MorphismId, TokenArms> {
        self.fact(f, |s| &s.token_arms, || self.token_arms_compute(f))
    }

    pub(super) fn token_arms_compute(&self, f: FuncId) -> SecondaryMap<MorphismId, TokenArms> {
        let mut out = SecondaryMap::new();
        for o in self.func_objects(f) {
            if !ty_contains_token(&self.objects[o].ty) {
                continue;
            }
            for &m in self.in_edges(o) {
                if self.morphisms[m].op != Operation::Phi {
                    continue;
                }
                let mut slot: [Option<MorphismId>; 2] = [None; 2];
                for &e in self.in_edges(self.morphisms[m].source) {
                    if let Operation::Pair { slot: k, arity: 3 } = self.morphisms[e].op
                        && k < 2
                    {
                        slot[k as usize] = Some(e);
                    }
                }
                let [Some(te), Some(fe)] = slot else {
                    continue;
                };
                let loops = self.func_loop_regions(f);
                let work = [
                    self.guard_token_work(te, fe, &loops),
                    self.guard_token_work(fe, te, &loops),
                ];
                let mut written: SecondaryMap<ObjectId, ()> = SecondaryMap::new();
                for &w in work.iter().flatten() {
                    written.insert(self.morphisms[w].target, ());
                    // A loop an arm holds (its `LoopEnter` is the arm's
                    // work) is the arm's own: what its body writes — the
                    // advance cone the walk does not reach included — is no
                    // input (review of step 2b: waiting on it made the `Phi`
                    // that loop's, `loop_plan`'s variant set following the
                    // waits).
                    if self.morphisms[w].op == Operation::LoopEnter {
                        self.loop_region(self.morphisms[w].target, &mut written);
                    }
                }
                let mut inputs: Vec<ObjectId> = work
                    .iter()
                    .flatten()
                    .map(|&w| self.morphisms[w].source)
                    .filter(|&s| !written.contains_key(s))
                    .collect();
                inputs.sort_unstable();
                inputs.dedup();
                out.insert(m, TokenArms { work, inputs });
            }
        }
        out
    }

    /// Marks the body of the loop headed by `merge` in `out`: the objects
    /// reached from it without leaving by a `LoopExit`.
    fn loop_region(&self, merge: ObjectId, out: &mut SecondaryMap<ObjectId, ()>) {
        let mut seen: SecondaryMap<ObjectId, ()> = SecondaryMap::new();
        let mut stack = vec![merge];
        while let Some(o) = stack.pop() {
            if seen.insert(o, ()).is_some() {
                continue;
            }
            out.insert(o, ());
            for &e in self.out_edges(o) {
                if self.morphisms[e].op != Operation::LoopExit {
                    stack.push(self.morphisms[e].target);
                }
            }
        }
    }

    /// Each loop of `f`: its `LoopEnter` and its body ([`Self::loop_region`]).
    fn func_loop_regions(&self, f: FuncId) -> Vec<(MorphismId, SecondaryMap<ObjectId, ()>)> {
        let mut out = Vec::new();
        for o in self.func_objects(f) {
            for &m in self.in_edges(o) {
                if self.morphisms[m].op == Operation::LoopEnter {
                    let mut region = SecondaryMap::new();
                    self.loop_region(o, &mut region);
                    out.push((m, region));
                }
            }
        }
        out
    }

    /// G2: the walk work of the arm whose boundary edge is `edge` (module
    /// docs), `edge` excluded; empty for a token-free `Phi`. `loops`: the
    /// function's loops ([`Self::func_loop_regions`]).
    fn guard_token_work(
        &self,
        edge: MorphismId,
        other: MorphismId,
        loops: &[(MorphismId, SecondaryMap<ObjectId, ()>)],
    ) -> Vec<MorphismId> {
        let walk = self.guard_walk_objects(edge, other);
        let mut work: SecondaryMap<MorphismId, ()> = SecondaryMap::new();
        let mut cone: SecondaryMap<ObjectId, ()> = SecondaryMap::new();
        let mut stack: Vec<MorphismId> = Vec::new();
        for &o in &walk {
            for &m in self.in_edges(o) {
                work.insert(m, ());
            }
            for &m in self.out_edges(o) {
                if !ty_contains_token(&self.objects[self.morphisms[m].target].ty) {
                    stack.push(m);
                }
            }
        }
        while let Some(m) = stack.pop() {
            work.insert(m, ());
            let x = self.morphisms[m].target;
            // By I3 a token-bearing object the cone reaches is the arm's walk.
            if ty_contains_token(&self.objects[x].ty) || cone.insert(x, ()).is_some() {
                continue;
            }
            for &w in self.in_edges(x) {
                work.insert(w, ());
            }
            stack.extend_from_slice(self.out_edges(x));
        }
        // A loop whose body the cone enters, and which holds neither the
        // guard (a loop around it: the whole arm is its body) nor is held by
        // a loop already in the work or by another such loop, is the arm's
        // whole: its handle joins the work.
        let triple = self.morphisms[edge].target;
        let held = |i: usize| {
            let merge = self.morphisms[loops[i].0].target;
            loops
                .iter()
                .any(|(e, r)| *e != loops[i].0 && work.contains_key(*e) && r.contains_key(merge))
        };
        let entered: Vec<usize> = (0..loops.len())
            .filter(|&i| {
                let (enter, region) = &loops[i];
                !work.contains_key(*enter)
                    && !region.contains_key(triple)
                    && !held(i)
                    && cone.keys().any(|x| region.contains_key(x))
            })
            .collect();
        for &i in &entered {
            let merge = self.morphisms[loops[i].0].target;
            if !entered
                .iter()
                .any(|&j| j != i && loops[j].1.contains_key(merge))
            {
                work.insert(loops[i].0, ());
            }
        }
        work.remove(edge);
        let mut out: Vec<MorphismId> = work.keys().collect();
        out.sort_unstable();
        out
    }

    /// The D7 postcondition (debug builds): every token-bearing `Phi` is a
    /// gated site, and each token operation on one of its arms' walks lies
    /// in that arm's transitive work (its own list, the sites gated through
    /// it, the loops it owns) and not in the other arm's. `work_of(i, k)`:
    /// site `i`'s arm `k`'s transitive work.
    pub(super) fn guard_token_check(
        &self,
        sites: &[GuardSite],
        work_of: impl Fn(usize, usize) -> SecondaryMap<MorphismId, ()>,
    ) {
        for (i, s) in sites.iter().enumerate() {
            if !ty_contains_token(&self.objects[self.morphisms[s.phi].target].ty) {
                continue;
            }
            debug_assert!(s.gated(), "guard_plan: token Phi {:?} is not gated", s.phi);
            let edges = [s.on_true.edge, s.on_false.edge];
            for k in 0..2 {
                let walk = self.guard_walk_objects(edges[k], edges[1 - k]);
                let (mine, theirs) = (work_of(i, k), work_of(i, 1 - k));
                for o in walk {
                    for &m in self.in_edges(o) {
                        if !self.is_token_op(m) {
                            continue;
                        }
                        debug_assert!(
                            mine.contains_key(m) && !theirs.contains_key(m),
                            "guard_plan: token operation {m:?} on arm {k} of {:?} is not that \
                             arm's gated work",
                            s.phi
                        );
                    }
                }
            }
        }
    }

    /// A token operation: a print, a clock or file read, a token-threading
    /// call, a token-carrying loop's entry.
    pub(super) fn is_token_op(&self, m: MorphismId) -> bool {
        let morph = &self.morphisms[m];
        match morph.op {
            Operation::Print { .. } | Operation::TimeMs | Operation::Read => true,
            Operation::Call(_) | Operation::LoopEnter => {
                ty_contains_token(&self.objects[morph.source].ty)
            }
            _ => false,
        }
    }
}
