//! ADR-0053 step 2b — `arm_lines`: the unused lines of each lowered guard's
//! arms, read from the arm stamp ([`CategoryIr::arm_at`]). A line written in
//! an arm whose result reaches no root runs only when its arm is taken (the
//! user's rule: arm membership is lexical), so guard ownership seeds the arm
//! with it beside its value's consumer closure, and `topo_order` places the
//! `Phi` after what those lines read from outside — they fire at the `Phi`
//! without being upstream of it, the place step 2's token walks hold for an
//! acting arm (`topo_waits`, which `loop_plan`'s decide cone follows too).
//! Graph-local: it reads the stamps and the graph, no other fact, so
//! `topo_order` and `guard_structure` both read it.

use super::*;
use crate::stamp::ArmKey;

/// One lowered guard's unused arm lines ([`CategoryIr::arm_lines`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ArmLines {
    /// Each arm's lines (the true arm first): the morphisms stamped with the
    /// arm — directly or in an arm nested in it — none of whose results
    /// reaches a root of the function (its output, a token-bearing object),
    /// sorted.
    pub dead: [Vec<MorphismId>; 2],
    /// The objects those lines read from outside their arm — written by no
    /// morphism stamped with it — sorted: the arms fire at the `Phi`, so
    /// `topo_order` places it after each, and where one is a loop's
    /// variant the `Phi` runs each trip (`loop_plan`). A dataflow ancestor
    /// of the `Phi` already is before it; an unused line may read one that
    /// is not (a loop's result the program prints later, a trip's state
    /// read under a guard the loop does not move).
    pub inputs: Vec<ObjectId>,
}

impl CategoryIr {
    /// ADR-0053 step 2b: per `Phi` of `f` a lowered guard closes
    /// ([`Self::guard_site`]), its arms' unused lines ([`ArmLines`]). Empty
    /// for a function whose guards have none. Stored on the graph.
    pub fn arm_lines(&self, f: FuncId) -> SecondaryMap<MorphismId, ArmLines> {
        self.fact(f, |s| &s.arm_lines, || self.arm_lines_compute(f))
    }

    fn arm_lines_compute(&self, f: FuncId) -> SecondaryMap<MorphismId, ArmLines> {
        let mut out: SecondaryMap<MorphismId, ArmLines> = SecondaryMap::new();
        let Some(def) = self.func(f) else {
            return out;
        };
        // The sites a `Phi` of `f` still closes (a decided guard's are inert).
        let mut phi_of: Vec<(u32, MorphismId)> = def
            .morphisms
            .iter()
            .filter(|&&m| self.morphisms[m].op == Operation::Phi)
            .filter_map(|&m| self.guard_site(m).map(|s| (s, m)))
            .collect();
        if phi_of.is_empty() || !def.morphisms.iter().any(|&m| !self.arm_at(m).is_empty()) {
            return out;
        }
        phi_of.sort_unstable();
        debug_assert!(
            phi_of.windows(2).all(|w| w[0].0 != w[1].0),
            "arm_lines: two `Phi`s of one function close one site"
        );
        let live = self.guard_live(f);
        for &m in &def.morphisms {
            if live.contains_key(self.morphisms[m].target) {
                continue;
            }
            for k in self.arm_at(m) {
                if let Ok(i) = phi_of.binary_search_by_key(&k.site, |&(s, _)| s) {
                    let lines = out.entry(phi_of[i].1).expect("a live key").or_default();
                    lines.dead[usize::from(k.arm.min(1))].push(m);
                }
            }
        }
        for (phi, lines) in out.iter_mut() {
            for d in &mut lines.dead {
                d.sort_unstable();
                d.dedup();
            }
            // What an arm reads from outside: an object a morphism written
            // in that arm writes is the arm's own (its unused lines', or its
            // live work's — upstream of the `Phi`, a loop the arm holds
            // included), never a wait of the `Phi`. The review of step 2b:
            // a line inside a loop the arm holds reads the loop's state, and
            // waiting on it made the `Phi` that loop's (`loop_plan`'s
            // variant set follows the waits).
            let site = self.guard_site(phi).expect("a lowered guard's Phi");
            let mut inputs: Vec<ObjectId> = Vec::new();
            for (a, dead) in lines.dead.iter().enumerate() {
                let ours = |k: &ArmKey| k.site == site && usize::from(k.arm.min(1)) == a;
                let inside = |o: ObjectId| {
                    self.in_edges(o)
                        .iter()
                        .any(|&w| self.arm_at(w).iter().any(ours))
                };
                inputs.extend(
                    dead.iter()
                        .map(|&m| self.morphisms[m].source)
                        .filter(|&o| !inside(o)),
                );
            }
            inputs.sort_unstable();
            inputs.dedup();
            if !inputs.is_empty() {
                // An arm reads only what its enclosing scopes wrote; one
                // downstream of its own `Phi` (back edges aside) would be a
                // cycle of the gate — a rewrite that broke the stamp.
                let after = self.downstream_of(self.morphisms[phi].target);
                debug_assert!(
                    inputs.iter().all(|&o| !after.contains_key(o)),
                    "arm_lines: an unused line of {phi:?} reads what its `Phi` precedes"
                );
                inputs.retain(|&o| !after.contains_key(o));
            }
            lines.inputs = inputs;
        }
        out
    }

    /// ADR-0053 step 2b: whether `m` may trap or not end wherever it runs —
    /// what an arm must keep and a rewrite must never move out of it (the
    /// stamp's postcondition): G5's alone judgment
    /// ([`Self::alone_local_trap`] under `bounds`, the function's
    /// [`Self::bounds_alone`]), a map or fold by its body
    /// ([`Self::fn_trap_alone`]).
    pub(super) fn traps_alone(&self, m: MorphismId, bounds: &BoundsProof) -> bool {
        match self.morphisms[m].op {
            Operation::Map { body, .. } | Operation::Fold { body, .. } => {
                self.fn_trap_alone_ref().get(body).copied().unwrap_or(true)
            }
            _ => self.alone_local_trap(m, bounds),
        }
    }

    /// ADR-0053 G5 (the user's decision, 2026-12-04: work written before a
    /// guard runs where written): whether `m` may trap or not end wherever
    /// it runs — [`Self::traps_alone`], under its function's stored
    /// [`Self::bounds_alone`] for a `Div` / `Mod` / `Index` not total by
    /// itself, a map or fold by its body's stored [`Self::fn_trap_alone`].
    /// Such work stays where it is written: guard ownership never gives it
    /// to an arm its stamp places it outside (`guard_fence`), and no rewrite
    /// moves it into one (map fusion into a later arm's map).
    pub fn traps_where_written(&self, m: MorphismId) -> bool {
        self.traps_alone(m, &BoundsProof::default())
            && match self.morphisms[m].op {
                Operation::Div | Operation::Mod | Operation::Index => self
                    .try_owner(self.morphisms[m].target)
                    .is_none_or(|f| self.traps_alone(m, &self.bounds_alone(f))),
                _ => true,
            }
    }

    /// ADR-0053 step 2b: the morphisms of `f` written in an arm of a site
    /// `f` still closes ([`Self::arm_at`], [`Self::guard_site`]) that may trap
    /// wherever they run ([`Self::traps_alone`] under the function's
    /// [`Self::bounds_alone`]) — what the stamp keeps in its arm: guard
    /// ownership's postcondition checks each lies in its arm's work, and a
    /// rewrite never moves one out (CSE keys a pair apart when their trap
    /// stamps differ: merged with its twin in the site's other arm, it
    /// would run before the `Phi`). Stored on the graph; the alone proof is
    /// asked only when a stamped `Div` / `Mod` / `Index` needs it.
    pub fn arm_traps(&self, f: FuncId) -> SecondaryMap<MorphismId, ()> {
        self.fact(f, |s| &s.arm_traps, || self.arm_traps_compute(f))
    }

    fn arm_traps_compute(&self, f: FuncId) -> SecondaryMap<MorphismId, ()> {
        let mut out: SecondaryMap<MorphismId, ()> = SecondaryMap::new();
        let Some(def) = self.func(f) else {
            return out;
        };
        if !def.morphisms.iter().any(|&m| !self.arm_at(m).is_empty()) {
            return out;
        }
        let closed: Vec<u32> = def
            .morphisms
            .iter()
            .filter(|&&m| self.morphisms[m].op == Operation::Phi)
            .filter_map(|&m| self.guard_site(m))
            .collect();
        let bounds = std::cell::OnceCell::new();
        for &m in &def.morphisms {
            if !self.arm_at(m).iter().any(|k| closed.contains(&k.site)) {
                continue;
            }
            let needs_bounds = matches!(
                self.morphisms[m].op,
                Operation::Div | Operation::Mod | Operation::Index
            );
            let traps = match needs_bounds {
                true => self.traps_alone(m, bounds.get_or_init(|| self.bounds_alone(f))),
                false => self.traps_alone(m, &BoundsProof::default()),
            };
            if traps {
                out.insert(m, ());
            }
        }
        out
    }

    /// `guard_plan`'s step-2b postcondition (debug builds): the stamp holds —
    /// every morphism written in an arm of a site `f` still closes that may
    /// trap or not end wherever it runs ([`Self::arm_traps`], a loop's
    /// member) lies in that arm's transitive work (`work`), so an untaken arm
    /// runs none of it.
    pub(super) fn guard_stamp_check(
        &self,
        f: FuncId,
        sites: &[GuardSite],
        units: &[super::LoopUnit],
        work: impl Fn(usize, usize) -> SecondaryMap<MorphismId, ()>,
    ) {
        let Some(def) = self.func(f) else {
            return;
        };
        let mut by_site: Vec<(u32, usize)> = sites
            .iter()
            .enumerate()
            .filter_map(|(i, s)| self.guard_site(s.phi).map(|g| (g, i)))
            .collect();
        if by_site.is_empty() {
            return;
        }
        by_site.sort_unstable();
        let looped: SecondaryMap<MorphismId, ()> = units
            .iter()
            .flat_map(|u| u.members.keys())
            .map(|m| (m, ()))
            .collect();
        let traps = self.arm_traps(f);
        let mut arms: Vec<Option<SecondaryMap<MorphismId, ()>>> = vec![None; 2 * sites.len()];
        for &m in &def.morphisms {
            let stamp = self.arm_at(m);
            if stamp.is_empty() {
                continue;
            }
            if !looped.contains_key(m) && !traps.contains_key(m) {
                continue;
            }
            for k in stamp {
                let Ok(j) = by_site.binary_search_by_key(&k.site, |&(s, _)| s) else {
                    continue;
                };
                let (i, a) = (by_site[j].1, usize::from(k.arm.min(1)));
                let w = arms[2 * i + a].get_or_insert_with(|| work(i, a));
                debug_assert!(
                    w.contains_key(m),
                    "guard_plan: {m:?} ({:?} writing {:?}), written in arm {a} of the site of \
                     {:?}, may trap and runs outside it",
                    self.morphisms[m].op,
                    self.objects[self.morphisms[m].target].name,
                    sites[i].phi
                );
            }
        }
    }

    /// The objects reachable from `o` forward, `LoopBack` edges aside.
    fn downstream_of(&self, o: ObjectId) -> SecondaryMap<ObjectId, ()> {
        let mut seen: SecondaryMap<ObjectId, ()> = SecondaryMap::new();
        let mut stack = vec![o];
        while let Some(x) = stack.pop() {
            if seen.insert(x, ()).is_some() {
                continue;
            }
            for &e in self.out_edges(x) {
                if self.morphisms[e].op != Operation::LoopBack {
                    stack.push(self.morphisms[e].target);
                }
            }
        }
        seen
    }
}
