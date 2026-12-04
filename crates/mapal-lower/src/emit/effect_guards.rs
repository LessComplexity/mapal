//! Emitter methods: a guard's arms and their join (ADR-0053 D2, D10 step 3).
//!
//! Each arm is lowered from the token the guard starts with (`t0`) and the
//! scope before it (restored after the arm: nothing an arm binds, rebinds or
//! poisons reaches a sibling arm), in its own arm stamp; what it leaves
//! behind — its value, if it gives one, and its last token — decides the
//! guard. **By the token, not by a scan**: an arm acts when its token moved
//! (a print, the clock, a `read`, an effectful call, a printing loop, a
//! nested guard that acts). No arm acts: today's value `Phi` (the same graph
//! as before for every program that lowered). One acts: the guard is a
//! statement — the right-folded `Phi` over the arms' tokens joins them and
//! becomes the token after the guard (a case no arm names passes `t0`:
//! nothing happens), and only the picked arm's work runs (`guard_plan`: the
//! site is gated by its `effects`).
//!
//! **Writes** (drift-map D8.2): an arm may write a `mut` declared in a scope
//! around the guard. What an arm wrote is read off the scope it leaves (the
//! bindings of the frames around it that changed), so a write in a nested
//! guard, in a block run once, by a loop's exit or by the arrow back's flag
//! is one case. After the guard the name holds the merge of "written" and
//! "kept": one more component of the guard's join, with its value and its
//! token — a single component is the `Phi` itself, several are packed in
//! each arm (a case that does not write a name passes its value before the
//! guard) and one `Phi` joins the packs, so a site is closed by one `Phi`.

use super::*;

/// One arm of a guard as lowered: its value (a statement guard's arm may give
/// none) and the token after it (`t0` when it does not act). `payload` is
/// `None` for a case no arm names (a statement guard's missing case).
pub(super) struct ArmOut<'a> {
    value: Option<ObjectId>,
    token: Option<ObjectId>,
    payload: Option<&'a ArmPayload>,
    /// The enclosing names the arm poisoned (a loop in it carrying one,
    /// LD9): unreadable after the guard, never in a sibling arm.
    poisoned: Vec<(usize, String)>,
    /// The enclosing names the arm wrote (frame, name, binding).
    writes: Vec<(usize, String, Binding)>,
    /// The arm's stamp inside the current arms (its join's pack is its work).
    path: Vec<(u32, u8)>,
}

fn payload_span(p: &ArmPayload) -> syn::SourceLoc {
    match p {
        ArmPayload::Chain(c) => c.span,
        ArmPayload::Block(b) => b.span,
    }
}

impl Emitter<'_> {
    /// Lower `arm` (stamped with `path` inside the current arms) from the
    /// token `t0` and the scope before the guard: nothing it binds or rebinds
    /// is visible after it or in a sibling arm (the user's rule: arm
    /// membership is lexical); what it wrote to a `mut` around it is kept
    /// for the join (drift-map D8.2). `needs`: the guard's value flows on, so
    /// the arm's tail is a value position.
    pub(super) fn emit_guard_arm<'a>(
        &mut self,
        fb: &mut FnBuilder,
        path: &[(u32, u8)],
        arm: Option<&'a GuardArm>,
        scrutinee: ObjectId,
        needs: bool,
        t0: Option<ObjectId>,
    ) -> ER<ArmOut<'a>> {
        self.token = t0;
        let Some(a) = arm else {
            return Ok(ArmOut {
                value: None,
                token: t0,
                payload: None,
                poisoned: Vec::new(),
                writes: Vec::new(),
                path: path.to_vec(),
            });
        };
        let before = self.scope.snapshot();
        let value = self.in_arms(fb, path, |em, fb| {
            em.emit_arm_value(fb, &a.payload, scrutinee, needs)
        });
        let poisoned = self.scope.poisoned_since(&before);
        let writes = self.scope.written_since(&before, |a, b| a.write == b.write);
        self.scope = before;
        Ok(ArmOut {
            value: value?,
            token: self.token,
            payload: Some(&a.payload),
            poisoned,
            writes,
            path: path.to_vec(),
        })
    }

    /// Emit an arm payload in a child scope; its value, if it gives one.
    pub(super) fn emit_arm_value(
        &mut self,
        fb: &mut FnBuilder,
        payload: &ArmPayload,
        scrutinee: ObjectId,
        needs: bool,
    ) -> ER<Option<ObjectId>> {
        self.scope.push();
        let r = self.emit_arm_value_inner(fb, payload, scrutinee, needs);
        self.scope.pop();
        r
    }

    fn emit_arm_value_inner(
        &mut self,
        fb: &mut FnBuilder,
        payload: &ArmPayload,
        scrutinee: ObjectId,
        needs: bool,
    ) -> ER<Option<ObjectId>> {
        // ADR-0053 D2: in a statement guard the arm's tail is a statement
        // position (a guard ending it may act; its value is discarded).
        let ctx = || {
            if needs {
                ChainCtx::HeadlessSeed(scrutinee)
            } else {
                ChainCtx::HeadlessStmt(scrutinee)
            }
        };
        match payload {
            // The arrow back alone (`-true-> -> loop;` is not a value).
            ArmPayload::Chain(c) if crate::labels::bare_arrow(self.source, c).is_some() => {
                self.emit_chain(fb, c, ChainCtx::Statement)
            }
            ArmPayload::Chain(c) => self.emit_chain(fb, c, ctx()),
            ArmPayload::Block(b) => {
                for item in &b.items {
                    if let BlockItem::Stmt(s) = item {
                        self.emit_stmt(fb, s)?;
                    }
                }
                match &b.tail {
                    Some(t) => self.emit_chain(fb, t, ctx()),
                    None => Ok(None),
                }
            }
        }
    }

    /// Join a guard's lowered arms: the cases in order (case `i` picked when
    /// `conds[i]` holds and no earlier case did; its `Phi` closes `sites[i]`
    /// at `spans[i]`), then the default (`outs[n]`). Every arm was lowered
    /// from `t0`. Returns the guard's value (`None`: a statement guard that
    /// acts — its join is the token after it).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn join_arms(
        &mut self,
        fb: &mut FnBuilder,
        sites: &[u32],
        conds: &[ObjectId],
        spans: &[syn::SourceLoc],
        outs: Vec<ArmOut<'_>>,
        t0: Option<ObjectId>,
        needs: bool,
        dest: Dest,
        sp: syn::SourceLoc,
    ) -> ER<Option<ObjectId>> {
        // A name a loop in some arm carried is unreadable after the guard
        // (LD9), as after the loop itself; each arm saw the scope before.
        for o in &outs {
            for (frame, name) in &o.poisoned {
                self.scope.poison_at(*frame, name);
            }
        }
        // The names some arm wrote (drift-map D8.2), in frame then name
        // order. A name unreadable before the guard (a loop carried it and
        // its exit did not keep it) has a value after only where every case
        // writes it; a name an arm left unreadable stays so.
        let mut names: Vec<(usize, String)> = outs
            .iter()
            .flat_map(|o| o.writes.iter().map(|(f, n, _)| (*f, n.clone())))
            .collect();
        names.sort();
        names.dedup();
        names.retain(|(f, n)| {
            let all = outs
                .iter()
                .all(|o| o.writes.iter().any(|(wf, wn, _)| wf == f && wn == n));
            let lost = outs
                .iter()
                .any(|o| o.poisoned.iter().any(|(pf, pn)| pf == f && pn == n));
            !lost && (all || matches!(self.scope.at(*f, n), Some((_, false))))
        });
        let acts = outs.iter().any(|o| o.token != t0);
        if acts && needs {
            // L1404, narrowed (D5): until slice 2 an arm that acts cannot
            // also give the guard's value.
            let acting = outs.iter().find(|o| o.token != t0).expect("an acting arm");
            let at = acting
                .payload
                .map(|p| {
                    scan_phi_arm(self.source, self.fn_sigs, p)
                        .effect_span
                        .unwrap_or_else(|| payload_span(p))
                })
                .unwrap_or(sp);
            return Err(diag(
                LCode::GuardArmEffectful,
                at,
                "an arm that acts cannot give the guard's value yet: act inside the arm, \
                 use the value after the guard",
            ));
        }
        let gives = outs.iter().all(|o| o.value.is_some());
        if !acts && !gives {
            if let (true, Some(o)) = (needs, outs.iter().find(|o| o.value.is_none())) {
                let at = o.payload.map(payload_span).unwrap_or(sp);
                return Err(diag(
                    LCode::GuardArmNoValue,
                    at,
                    "this arm gives no value, but the guard's value is used: end the arm with \
                     a value (or use the guard as a statement and act in its arms)",
                ));
            }
            // D2's definition is the token's, and a write's: a line an arm
            // computes and nothing reads (L1414) does not make the guard act,
            // even one that may trap.
            if names.is_empty() {
                return Err(diag(
                    LCode::GuardDoesNothing,
                    sp,
                    "this guard neither acts nor gives a value: no arm prints, reads, times, \
                     calls an effectful function or writes a `mut` declared before the guard, \
                     and not every arm ends in a value — act in an arm, or give every arm a \
                     value and use it",
                ));
            }
        }
        // The join's components, per case: its value (where every case gives
        // one and no arm acts — the value `Phi` of before), each written
        // name, the token (where an arm acts).
        let with_value = gives && !acts;
        let mut comps: Vec<Vec<ObjectId>> = Vec::with_capacity(outs.len());
        for o in &outs {
            let mut c: Vec<ObjectId> = Vec::new();
            if with_value {
                c.extend(o.value);
            }
            for (f, n) in &names {
                let written = o
                    .writes
                    .iter()
                    .find(|(wf, wn, _)| wf == f && wn == n)
                    .map(|(_, _, b)| b.obj);
                let kept = || self.scope.at(*f, n).map(|(b, _)| b.obj);
                c.push(
                    written
                        .or_else(kept)
                        .ok_or_else(|| internal(sp, "a written name vanished"))?,
                );
            }
            if acts {
                c.push(
                    o.token
                        .ok_or_else(|| internal(sp, "a guard arm lost the token"))?,
                );
            }
            comps.push(c);
        }
        let width = comps[0].len();
        let single = width == 1;
        // One component: the `Phi` itself (it takes `dest` when it is the
        // guard's value). Several: each case packs its own, in its arm.
        let elems: Vec<ObjectId> = if single {
            comps.iter().map(|c| c[0]).collect()
        } else {
            let mut packs = Vec::with_capacity(comps.len());
            for (o, c) in outs.iter().zip(&comps) {
                let p = self.in_arms(fb, &o.path, |em, fb| {
                    em.pack(fb, c, Dest::Fresh(None), sp)
                        .map_err(|e| ir_err(e, sp))
                })?;
                packs.push(p);
            }
            packs
        };
        // The guard's value takes `dest`: the `Phi` itself, or its
        // projection out of the packed join.
        let mut dest = with_value.then_some(dest);
        let d = match single {
            true => dest.take().unwrap_or(Dest::Fresh(None)),
            false => Dest::Fresh(None),
        };
        let join = self.fold_phis(fb, sites, conds, spans, &elems, d)?;
        let mut parts: Vec<ObjectId> = Vec::with_capacity(width);
        for k in 0..width {
            parts.push(if single {
                join
            } else {
                let d = dest.take().unwrap_or(Dest::Fresh(None));
                self.proj(fb, join, k as u32, d, sp)?
            });
        }
        let mut parts = parts.into_iter();
        let value = if with_value { parts.next() } else { None };
        for (f, n) in &names {
            let obj = parts
                .next()
                .ok_or_else(|| internal(sp, "a join lost a written name"))?;
            // The declared binding (type, declaration order) with the merge.
            let was = outs
                .iter()
                .find_map(|o| {
                    o.writes
                        .iter()
                        .find(|(wf, wn, _)| wf == f && wn == n)
                        .map(|(_, _, b)| b.clone())
                })
                .ok_or_else(|| internal(sp, "a written name vanished"))?;
            let write = self.next_write();
            self.scope.rebind_at(*f, n, Binding { obj, write, ..was });
        }
        self.token = if acts { parts.next() } else { t0 };
        Ok(value)
    }

    /// The right fold `Phi(e_0, Phi(e_1, … Phi(e_{n-1}, e_n, c_{n-1}) …, c_1),
    /// c_0)`, innermost first, each `Phi` in the earlier sites' false arms;
    /// the outermost takes `dest`.
    fn fold_phis(
        &mut self,
        fb: &mut FnBuilder,
        sites: &[u32],
        conds: &[ObjectId],
        spans: &[syn::SourceLoc],
        elems: &[ObjectId],
        dest: Dest,
    ) -> ER<ObjectId> {
        let n = sites.len();
        let mut acc = elems[n];
        for i in (0..n).rev() {
            let d = if i == 0 {
                dest.clone()
            } else {
                Dest::Fresh(None)
            };
            let path: Vec<(u32, u8)> = sites[..i].iter().map(|&s| (s, 1)).collect();
            let (site, e, c, at) = (sites[i], elems[i], conds[i], spans[i]);
            acc = self.in_arms(fb, &path, |em, fb| {
                fb.closing_site(site);
                em.phi(fb, e, acc, c, d, at)
            })?;
        }
        Ok(acc)
    }
}
