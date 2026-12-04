//! ADR-0053 step 2b — the **arm stamp**: the guard arm each morphism is
//! written in, recorded by the lowering from its scope stack and carried by
//! every rewrite (the replay renames a copied body's sites, an inlining
//! prefixes the call's arm). Arm membership is lexical (the user's rule,
//! 2026-12-04): everything written after a guard arrow is that arm's flow and
//! runs only when the arm is taken, so an unused line in an arm — and what it
//! reads — runs only with its arm. Guard ownership reads the stamp
//! ([`CategoryIr::arm_lines`]): dataflow alone cannot tell an unused line in
//! an arm from the same line written before the guard, and every attribution
//! by dataflow changed under a rewrite that keeps meaning (ADR-0053 D7, G3).

use std::sync::Arc;

use slotmap::SecondaryMap;

use crate::graph::{CategoryIr, MorphismId};

/// One guard arm: the site (a lowered guard's id, unique in its function —
/// [`CategoryIr::guard_site`] names the `Phi` that closes it) and the arm
/// (0: the `Phi`'s slot 0, the true arm; 1: slot 1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ArmKey {
    pub site: u32,
    pub arm: u8,
}

/// The stamp side tables, stored on the graph beside
/// [`CategoryIr::inlined_at`] and carried by the same replay.
#[derive(Clone, Debug, Default)]
pub(crate) struct ArmStamps {
    /// Each morphism written in a guard arm: its arms, outermost first.
    /// Absent where it is written outside every arm.
    pub(crate) arm_at: SecondaryMap<MorphismId, Arc<[ArmKey]>>,
    /// Each lowered guard's `Phi`: the site its arms are stamped with.
    pub(crate) site: SecondaryMap<MorphismId, u32>,
}

/// What a copied morphism carries over ([`CategoryIr::stamp`],
/// `FnBuilder::copying`): its call sites, its arms and, for a `Phi`, its site.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stamp<'a> {
    pub at: &'a [u32],
    pub arms: &'a [ArmKey],
    pub site: Option<u32>,
}

impl CategoryIr {
    /// ADR-0053 step 2b: the guard arms `m` is written in, outermost first —
    /// a nested arm's work carries the enclosing arms too, a value match's
    /// later arm the earlier sites' false arms. Empty where `m` is written
    /// outside every arm (and in every graph a builder made without the
    /// lowering's arm scopes). An entry whose site no `Phi` of the function
    /// closes any more (a decided guard) is inert.
    pub fn arm_at(&self, m: MorphismId) -> &[ArmKey] {
        self.stamps.arm_at.get(m).map_or(&[], |s| s)
    }

    /// ADR-0053 step 2b: the site `phi` closes — the id its arms' work is
    /// stamped with ([`Self::arm_at`]); `None` for a `Phi` no lowered guard
    /// made.
    pub fn guard_site(&self, phi: MorphismId) -> Option<u32> {
        self.stamps.site.get(phi).copied()
    }

    /// What a rewrite copying `m` carries over: its call sites
    /// ([`Self::inlined_at`]), its arms ([`Self::arm_at`]) and its site
    /// ([`Self::guard_site`]).
    pub fn stamp(&self, m: MorphismId) -> Stamp<'_> {
        Stamp {
            at: self.inlined_at(m),
            arms: self.arm_at(m),
            site: self.guard_site(m),
        }
    }

    /// Copy `from`'s arms (and site) onto `to`, a morphism a graph-level
    /// rewrite minted in its place.
    pub(crate) fn copy_stamp(&mut self, from: MorphismId, to: MorphismId) {
        if let Some(a) = self.stamps.arm_at.get(from).cloned() {
            self.stamps.arm_at.insert(to, a);
        }
        if let Some(&s) = self.stamps.site.get(from) {
            self.stamps.site.insert(to, s);
        }
    }
}
