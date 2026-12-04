//! A carried counter whose step stands under guards. A trip that writes its
//! counter inside a guard arm (`(i < n) -true-> { …; i + 1 -> i; (ok) -true->
//! { -> loop; } }`) hands the next trip a merge: the stepped value where the
//! arm ran, the trip's own where it did not. Each leaf of that merge is still
//! affine in the trip's view `t`, and the conditions on the way to a leaf hold
//! where the leaf is the value — so the slot's range over every trip is the
//! init's, grown by each stepping leaf's `bound + step` under its own
//! conditions (and the continue condition, which holds whenever a next trip
//! reads the value). A leaf that is the view itself adds nothing.

use super::*;

/// One leaf of a next-state merge: `a·t + b`, and the conditions holding
/// where it is the value.
type Leaf = ((i128, i128), Vec<Cond>);

impl Eval<'_> {
    /// The leaves of `o` through `Phi`s (and a `Proj` of a `Phi` of packed
    /// arms), each affine in the slot's views; `None` when one is not.
    fn merge_leaves(
        &self,
        o: ObjectId,
        merge: ObjectId,
        views: &[ObjectId],
        conds: &mut Vec<Cond>,
        out: &mut Vec<Leaf>,
        depth: u32,
    ) -> Option<()> {
        if depth > 16 || out.len() > 64 {
            return None;
        }
        if let Some(form) = self.affine(o, merge, views, 0) {
            out.push((form, conds.clone()));
            return Some(());
        }
        let morph = &self.ir.morphisms[self.def(o)?];
        // The merge `o` reads, and the component of each arm it is.
        let (phi, comp) = match morph.op {
            Operation::Phi => (morph.source, None),
            Operation::Proj { index } => {
                let inner = &self.ir.morphisms[self.def(morph.source)?];
                if inner.op != Operation::Phi {
                    return None;
                }
                (inner.source, Some(index))
            }
            _ => return None,
        };
        let c = self.slot(phi, 2)?;
        for (k, pole) in [(0, true), (1, false)] {
            let arm = self.slot(phi, k)?;
            let leaf = match comp {
                Some(index) => self.slot(arm, index)?,
                None => arm,
            };
            conds.push((c, pole));
            let r = self.merge_leaves(leaf, merge, views, conds, out, depth + 1);
            conds.pop();
            r?;
        }
        Some(())
    }

    /// The slot's range over every trip when its next value is a merge of
    /// affine leaves (module doc); `i` the init's range, `ty` the type's.
    pub(super) fn merged_slot_range(
        &self,
        rng: &RngMap,
        merge: ObjectId,
        next: ObjectId,
        views: &[ObjectId],
        cond: ObjectId,
        i: (i128, i128),
        ty: (i128, i128),
    ) -> Option<(i128, i128)> {
        let mut leaves = Vec::new();
        self.merge_leaves(next, merge, views, &mut Vec::new(), &mut leaves, 0)?;
        if leaves.len() < 2 {
            return None;
        }
        let mut open = rng.clone();
        for &v in views {
            open.insert(v, Rng::Int(ty.0, ty.1));
        }
        let mut out = i;
        for ((a, c), mut conds) in leaves {
            match (a, c) {
                (0, b) if b >= ty.0 && b <= ty.1 => out = hull(out, (b, b)),
                (1, 0) => {}
                (1, c) => {
                    conds.push((cond, true));
                    let pins = self.constrain(&open, &conds);
                    let mut b = ty;
                    for &v in views {
                        if let Some(p) = pins.get(&v) {
                            b = meet(b, *p)?;
                        }
                    }
                    if c > 0 {
                        let top = b.1.checked_add(c)?;
                        if b.1 >= ty.1 || top > ty.1 {
                            return None;
                        }
                        out.1 = out.1.max(top);
                    } else {
                        let bot = b.0.checked_add(c)?;
                        if b.0 <= ty.0 || bot < ty.0 {
                            return None;
                        }
                        out.0 = out.0.min(bot);
                    }
                }
                _ => return None,
            }
        }
        Some(out)
    }
}
