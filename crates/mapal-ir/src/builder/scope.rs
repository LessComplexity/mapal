//! clock-order: the call sites the builder stamps on each morphism it mints
//! ([`CategoryIr::inlined_at`]) — a rewrite's replay keeps each copied
//! morphism's, an inlining adds its call's. ADR-0053 step 2b: and the guard
//! arms it is written in ([`CategoryIr::arm_at`]) — the lowering enters and
//! leaves arms, a replay renames each copied body's sites afresh, an inlining
//! puts the callee's body in the call's arm.

use std::sync::Arc;

use super::*;
use crate::stamp::{ArmKey, Stamp};

/// clock-order: where the morphisms a [`FnBuilder`] mints next run in the
/// text of the function being built ([`CategoryIr::inlined_at`]). A rewrite
/// copying a graph keeps each morphism's call sites ([`FnBuilder::copying`])
/// and an inlining adds its call's ([`FnBuilder::enter_call`]); a snapshot
/// ([`FnBuilder::inline_scope`]) restores the enclosing scope — the arms
/// ([`ArmScope`]) with it.
#[derive(Clone, Debug, Default)]
pub struct InlineScope {
    /// The call sites of the body being copied, outermost first (empty: the
    /// function's own body).
    pub(super) base: Vec<u32>,
    /// `base` followed by the sites the copied morphism already had; `None`
    /// when both are empty.
    pub(super) cur: Option<Arc<[u32]>>,
    /// ADR-0053 step 2b: the arms the next morphisms are stamped with.
    pub(super) arms: ArmScope,
}

/// ADR-0053 step 2b: the guard arms stamped on the morphisms minted next
/// ([`CategoryIr::arm_at`]), and how a copied body's stamps are renamed.
/// A copy (a function's replayed body, an inlined callee, an unrolled trip,
/// a synthesized body) names its sites afresh, so two copies of one body
/// never share a site; a copied stamp's prefix `old` — what the copy is
/// written in — becomes `new`, where the copy is placed.
#[derive(Clone, Debug, Default)]
pub(super) struct ArmScope {
    /// The copy whose renamed sites a copied stamp takes.
    pub(super) copy: u32,
    /// The arms a copied stamp starts with, dropped …
    pub(super) old: Arc<[ArmKey]>,
    /// … for these: the call's arms (an inlining, `old` empty), the loop's
    /// arms renamed one by one (an unrolled trip), none (a synthesized body).
    pub(super) new: Arc<[ArmKey]>,
    /// The stamp on the morphisms minted next (`None`: no arm).
    pub(super) cur: Option<Arc<[ArmKey]>>,
    /// The site the next minted `Phi` closes ([`CategoryIr::guard_site`]).
    pub(super) site: Option<u32>,
}

impl IrBuilder {
    pub(super) fn fresh_copy(&mut self) -> u32 {
        self.next_copy += 1;
        self.next_copy
    }

    /// The new name of site `old` in the current copy.
    fn renamed_site(&mut self, old: u32) -> u32 {
        let key = (self.scope.arms.copy, old);
        if let Some(&s) = self.renamed.get(&key) {
            return s;
        }
        let s = self.next_site;
        self.next_site += 1;
        self.renamed.insert(key, s);
        s
    }

    /// A copied stamp `arms`, placed in the current copy: its `old` prefix
    /// becomes `new`, the rest renamed. A stamp leaving `old` early (work the
    /// copy holds that is written outside its arms: a lifted loop's moved
    /// invariant) keeps what corresponds of `new` — `new` entry for entry
    /// (an unrolled trip), nothing (a synthesized body).
    fn renamed_arms(&mut self, arms: &[ArmKey]) -> Option<Arc<[ArmKey]>> {
        let a = &self.scope.arms;
        let c = arms
            .iter()
            .zip(a.old.iter())
            .take_while(|(x, y)| x == y)
            .count();
        let mut out: Vec<ArmKey> = if c == a.old.len() {
            a.new.to_vec()
        } else if a.new.len() == a.old.len() {
            a.new[..c].to_vec()
        } else {
            Vec::new()
        };
        if c == self.scope.arms.old.len() {
            for k in &arms[c..] {
                out.push(ArmKey {
                    site: self.renamed_site(k.site),
                    arm: k.arm,
                });
            }
        }
        (!out.is_empty()).then(|| out.into())
    }
}

impl FnBuilder<'_> {
    /// clock-order: the scope the next morphisms are minted in, to restore
    /// with [`Self::set_inline_scope`].
    pub fn inline_scope(&self) -> InlineScope {
        self.b.scope.clone()
    }

    /// clock-order: restore a scope [`Self::inline_scope`] took.
    pub fn set_inline_scope(&mut self, scope: InlineScope) {
        self.b.scope = scope;
    }

    /// clock-order: the next morphisms copy one whose stamp is `s`
    /// ([`CategoryIr::stamp`]): each carries the enclosing call sites
    /// followed by `s.at`, and `s.arms` placed in the current copy
    /// (ADR-0053 step 2b); a `Phi` closes `s.site`, renamed alike.
    pub fn copying(&mut self, s: Stamp<'_>) {
        let sc = &mut self.b.scope;
        sc.cur = (!sc.base.is_empty() || !s.at.is_empty())
            .then(|| sc.base.iter().chain(s.at).copied().collect());
        self.b.scope.arms.cur = self.b.renamed_arms(s.arms);
        self.b.scope.arms.site = s.site.map(|x| self.b.renamed_site(x));
    }

    /// clock-order: the next morphisms copy a callee's body inlined at the
    /// call whose `loc.start` is `at`, the call itself in the current scope
    /// (a nested call: inside an enclosing inlined body). ADR-0053 step 2b:
    /// the body is a copy of its own, in the call's arms.
    pub fn enter_call(&mut self, at: u32) {
        let s = &mut self.b.scope;
        let mut base = s.cur.as_deref().unwrap_or(&[]).to_vec();
        base.push(at);
        s.cur = Some(base.as_slice().into());
        s.base = base;
        let new = s.arms.cur.clone().unwrap_or_default();
        self.b.scope.arms = ArmScope {
            copy: self.b.fresh_copy(),
            old: Arc::default(),
            new: new.clone(),
            cur: (!new.is_empty()).then_some(new),
            site: None,
        };
    }

    /// ADR-0053 step 2b: the next morphisms copy one trip of a loop written
    /// in `arms` (an unrolled trip): a copy of its own, its sites renamed
    /// afresh, the loop's arms as the current copy names them.
    pub fn enter_trip(&mut self, arms: &[ArmKey]) {
        let new = self.b.renamed_arms(arms).unwrap_or_default();
        self.b.scope.arms = ArmScope {
            copy: self.b.fresh_copy(),
            old: arms.into(),
            new,
            cur: None,
            site: None,
        };
    }

    /// ADR-0053 step 2b: the next morphisms copy the body of a construct
    /// written in `arms` into a function of its own (a lifted loop's body, a
    /// fused map's): a copy of its own whose stamps drop `arms`.
    pub fn enter_body(&mut self, arms: &[ArmKey]) {
        self.b.scope.arms = ArmScope {
            copy: self.b.fresh_copy(),
            old: arms.into(),
            new: Arc::default(),
            cur: None,
            site: None,
        };
    }

    /// ADR-0053 step 2b (lowering): a fresh site for a guard about to be
    /// lowered — its arms are entered with it ([`Self::enter_arm`]) and its
    /// `Phi` closes it ([`Self::closing_site`]).
    pub fn new_guard_site(&mut self) -> u32 {
        let s = self.b.next_site;
        self.b.next_site += 1;
        s
    }

    /// ADR-0053 step 2b (lowering): the next morphisms are written in arm
    /// `arm` (0: true, the `Phi`'s slot 0) of `site`, inside the current
    /// arms; [`Self::leave_arm`] steps out.
    pub fn enter_arm(&mut self, site: u32, arm: u8) {
        let a = &mut self.b.scope.arms;
        let mut cur = a.cur.as_deref().unwrap_or(&[]).to_vec();
        cur.push(ArmKey { site, arm });
        a.cur = Some(cur.into());
    }

    /// ADR-0053 step 2b (lowering): leave the innermost arm.
    pub fn leave_arm(&mut self) {
        let a = &mut self.b.scope.arms;
        let mut cur = a.cur.as_deref().unwrap_or(&[]).to_vec();
        cur.pop();
        a.cur = (!cur.is_empty()).then(|| cur.into());
    }

    /// ADR-0053 step 2b (lowering): the next `Phi` minted closes `site`.
    pub fn closing_site(&mut self, site: u32) {
        self.b.scope.arms.site = Some(site);
    }
}
