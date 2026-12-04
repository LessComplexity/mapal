//! Emitter methods: guards (Phi) — their cases and checks; the arms and
//! their join are `effect_guards.rs` (ADR-0053 step 3).

use super::*;

impl Emitter<'_> {
    // --- guards (Phi) -------------------------------------------------------

    /// A guard's value (`None`: a statement guard whose arms act). `needs`:
    /// the value flows on (ADR-0053 D2), so every case needs an arm (L1401)
    /// giving a value (L1410), and no arm may act yet (L1404, until slice
    /// 2); otherwise a case no arm names does nothing (Q1 (a)). Either way
    /// the names its arms wrote hold their merge after it (drift-map D8.2).
    pub(super) fn emit_phi_guard(
        &mut self,
        fb: &mut FnBuilder,
        arms: &[GuardArm],
        scrutinee: ObjectId,
        dest: Dest,
        needs: bool,
        sp: syn::SourceLoc,
    ) -> ER<Option<ObjectId>> {
        // Classify: bool guard vs value-match (integer or string literals).
        let scrut_ty = self.ty_of(fb, scrutinee);
        let has_int = arms.iter().any(|a| matches!(a.discr, GuardDiscr::Int(_)));
        let has_str = arms.iter().any(|a| matches!(a.discr, GuardDiscr::Str(_)));
        let has_bool = arms
            .iter()
            .any(|a| matches!(a.discr, GuardDiscr::True | GuardDiscr::False));
        if has_int && has_bool {
            return Err(diag(
                LCode::GuardArmMixed,
                sp,
                "bool and integer discriminants in one guard",
            ));
        }
        if has_str && (has_int || has_bool) {
            return Err(diag(
                LCode::GuardArmMixed,
                sp,
                "string discriminants mixed with bool or integer ones in one guard",
            ));
        }
        if has_int || has_str {
            self.emit_value_match(fb, arms, scrutinee, &scrut_ty, dest, needs, sp)
        } else {
            self.emit_bool_guard(fb, arms, scrutinee, &scrut_ty, dest, needs, sp)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_bool_guard(
        &mut self,
        fb: &mut FnBuilder,
        arms: &[GuardArm],
        scrutinee: ObjectId,
        scrut_ty: &Ty,
        dest: Dest,
        needs: bool,
        sp: syn::SourceLoc,
    ) -> ER<Option<ObjectId>> {
        if *scrut_ty != Ty::Bool {
            return Err(diag(
                LCode::GuardScrutineeType,
                sp,
                "bool guard on non-bool scrutinee",
            ));
        }
        // Find true / false arms (a Default may stand for a missing pole).
        let mut t_arm: Option<&GuardArm> = None;
        let mut f_arm: Option<&GuardArm> = None;
        let mut default: Option<&GuardArm> = None;
        for a in arms {
            match a.discr {
                GuardDiscr::True => {
                    if t_arm.is_some() {
                        return Err(diag(
                            LCode::GuardArmDuplicate,
                            a.discr_span,
                            "duplicate `-true->`",
                        ));
                    }
                    t_arm = Some(a);
                }
                GuardDiscr::False => {
                    if f_arm.is_some() {
                        return Err(diag(
                            LCode::GuardArmDuplicate,
                            a.discr_span,
                            "duplicate `-false->`",
                        ));
                    }
                    f_arm = Some(a);
                }
                GuardDiscr::Default => {
                    // A duplicate `-_->` is a duplicate discriminant (L1402; ATK-15b).
                    if default.is_some() {
                        return Err(diag(
                            LCode::GuardArmDuplicate,
                            a.discr_span,
                            "duplicate `-_->` default arm",
                        ));
                    }
                    default = Some(a);
                }
                GuardDiscr::Int(_) => {
                    return Err(diag(
                        LCode::GuardArmMixed,
                        a.discr_span,
                        "integer arm in bool guard",
                    ));
                }
                GuardDiscr::Str(_) => {
                    return Err(diag(
                        LCode::GuardArmMixed,
                        a.discr_span,
                        "string arm in bool guard",
                    ));
                }
                GuardDiscr::OutOfCore => {
                    return Err(diag(LCode::UncleanTree, a.discr_span, "out-of-core arm"));
                }
            }
        }
        // A `-_->` may stand for THE single missing pole (§8.4, singular). With
        // both concrete poles present, the default is an unreachable arm (L1402;
        // ATK-15c). With BOTH poles missing (default-only), it cannot stand for
        // two poles → L1401 (ATK-15a).
        if let Some(d) = default
            && t_arm.is_some()
            && f_arm.is_some()
        {
            return Err(diag(
                LCode::GuardArmDuplicate,
                d.discr_span,
                "unreachable `-_->` default arm: both `-true->` and `-false->` are present",
            ));
        }
        let t = t_arm.or(default);
        let f = f_arm.or(default);
        // Default-only (both concrete poles missing): the default cannot
        // stand for both poles → L1401 (ATK-15a). A missing pole is L1401
        // only where the value flows on (ADR-0053 D2, Q1 (a)): in a statement
        // guard it does nothing.
        if t_arm.is_none() && f_arm.is_none() {
            return Err(diag(
                LCode::GuardArmMissing,
                sp,
                "bool guard without both poles",
            ));
        }
        if needs && (t.is_none() || f.is_none()) {
            return Err(diag(
                LCode::GuardArmMissing,
                sp,
                "the guard's value flows on, so every case needs an arm: add `-false->` \
                 (or `-_->`)",
            ));
        }
        for a in [t, f].into_iter().flatten() {
            self.check_phi_arm(&a.payload)?;
        }
        // ADR-0053 step 2b: each arm's lines are stamped with it; step 3:
        // each is lowered from the token before the guard.
        let site = fb.new_guard_site();
        let t0 = self.token;
        let t_out = self.emit_guard_arm(fb, &[(site, 0)], t, scrutinee, needs, t0)?;
        let f_out = self.emit_guard_arm(fb, &[(site, 1)], f, scrutinee, needs, t0)?;
        // The join uses the `self.phi` wrapper (NOT a bare `fb.phi`) so the
        // result ty is recorded and the derives-from-merge tag propagates —
        // otherwise the result defaults to Ty::Unit and is absent from
        // `self.derived`, falsely rejecting downstream print/route/loop uses
        // (ATK-04).
        self.join_arms(
            fb,
            &[site],
            &[scrutinee],
            &[sp],
            vec![t_out, f_out],
            t0,
            needs,
            dest,
            sp,
        )
    }

    /// ADR-0053 step 2b: run `body` with the morphisms it mints stamped with
    /// `arms` inside the current ones (each `(site, arm)`, outermost first;
    /// [`mapal_ir::CategoryIr::arm_at`]), the scope restored after.
    pub(super) fn in_arms<'b, T>(
        &mut self,
        fb: &mut FnBuilder<'b>,
        arms: &[(u32, u8)],
        body: impl FnOnce(&mut Self, &mut FnBuilder<'b>) -> ER<T>,
    ) -> ER<T> {
        let saved = fb.inline_scope();
        for &(s, k) in arms {
            fb.enter_arm(s, k);
        }
        let r = body(self, fb);
        fb.set_inline_scope(saved);
        r
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_value_match(
        &mut self,
        fb: &mut FnBuilder,
        arms: &[GuardArm],
        scrutinee: ObjectId,
        scrut_ty: &Ty,
        dest: Dest,
        needs: bool,
        sp: syn::SourceLoc,
    ) -> ER<Option<ObjectId>> {
        // Integer literals match an integer scrutinee; string literals a
        // string one (compared by `Eq`, the IR's equality on both).
        let strings = arms.iter().any(|a| matches!(a.discr, GuardDiscr::Str(_)));
        if strings && *scrut_ty != Ty::Str {
            return Err(diag(
                LCode::GuardScrutineeType,
                sp,
                format!(
                    "string discriminants on a scrutinee of type `{}` (they match a string)",
                    ty_name(scrut_ty)
                ),
            ));
        }
        if !strings && !scrut_ty.is_integer() {
            return Err(diag(
                LCode::GuardScrutineeType,
                sp,
                "integer discriminants on non-integer scrutinee",
            ));
        }
        // Collect ordered literal arms + the default (innermost). Two arms
        // with one value are duplicates (a string compares unescaped).
        let mut int_arms: Vec<(&GuardArm, Value)> = Vec::new();
        let mut default: Option<&GuardArm> = None;
        let mut seen: Vec<Value> = Vec::new();
        for a in arms {
            let key = match a.discr {
                GuardDiscr::Int(k) => Some(self.int_value(k, scrut_ty, a.discr_span, false)?),
                GuardDiscr::Str(lit) => Some(Value::Str(mapal_syntax::unescape_string(
                    &self.source[lit.start as usize..lit.end as usize],
                ))),
                _ => None,
            };
            match a.discr {
                GuardDiscr::Int(_) | GuardDiscr::Str(_) => {
                    let key = key.expect("a literal arm's value");
                    if seen.contains(&key) {
                        return Err(diag(
                            LCode::GuardArmDuplicate,
                            a.discr_span,
                            "duplicate discriminant",
                        ));
                    }
                    seen.push(key.clone());
                    int_arms.push((a, key));
                }
                GuardDiscr::Default => {
                    if default.is_some() {
                        return Err(diag(
                            LCode::GuardArmDuplicate,
                            a.discr_span,
                            "duplicate `-_->` default arm",
                        ));
                    }
                    default = Some(a)
                }
                GuardDiscr::True | GuardDiscr::False => {
                    return Err(diag(
                        LCode::GuardArmMixed,
                        a.discr_span,
                        "bool arm in value match",
                    ));
                }
                GuardDiscr::OutOfCore => {
                    return Err(diag(LCode::UncleanTree, a.discr_span, "out-of-core arm"));
                }
            }
        }
        // A missing `-_->` is L1401 only where the value flows on (ADR-0053
        // D2, Q1 (a)); in a statement guard the cases no arm names do nothing.
        if needs && default.is_none() {
            return Err(diag(
                LCode::GuardArmMissing,
                sp,
                "value match without `-_->`: the guard's value flows on, so every case \
                 needs an arm",
            ));
        }
        let n = int_arms.len();
        if n == 0 {
            return Err(diag(LCode::GuardArmMissing, sp, "value match with no arms"));
        }
        // Check arms, compute conds in arm order, then right-fold phi.
        for (a, _) in &int_arms {
            self.check_phi_arm(&a.payload)?;
        }
        if let Some(d) = default {
            self.check_phi_arm(&d.payload)?;
        }
        // cond_i = Eq(scrutinee, const k_i).
        let mut conds: Vec<ObjectId> = Vec::new();
        for (a, k) in &int_arms {
            let kc = self.constant(fb, k.clone(), a.discr_span)?;
            let c = self.binop(
                fb,
                Operation::Eq,
                scrutinee,
                kc,
                Dest::Fresh(None),
                a.discr_span,
            )?;
            conds.push(c);
        }
        // arm values. ADR-0053 step 2b: the right fold's sites — arm `i` runs
        // when every earlier case fails and its own holds, so its lines are
        // stamped with the earlier sites' false arms and its own true arm;
        // the default's with every site's false arm. Step 3: each arm is
        // lowered from the token before the guard.
        let sites: Vec<u32> = int_arms.iter().map(|_| fb.new_guard_site()).collect();
        let path = |i: usize, last: Option<u8>| -> Vec<(u32, u8)> {
            let mut p: Vec<(u32, u8)> = sites[..i].iter().map(|&s| (s, 1)).collect();
            p.extend(last.map(|k| (sites[i], k)));
            p
        };
        let t0 = self.token;
        let mut outs = Vec::with_capacity(n + 1);
        for (i, (a, _)) in int_arms.iter().enumerate() {
            outs.push(self.emit_guard_arm(fb, &path(i, Some(0)), Some(a), scrutinee, needs, t0)?);
        }
        outs.push(self.emit_guard_arm(fb, &path(n, None), default, scrutinee, needs, t0)?);
        let spans: Vec<syn::SourceLoc> = int_arms.iter().map(|(a, _)| a.discr_span).collect();
        self.join_arms(fb, &sites, &conds, &spans, outs, t0, needs, dest, sp)
    }

    /// Phi-arm restrictions: no ret (L1405, loops in the arm included), no
    /// effect in a fanout branch (L1404). An arm may write a `mut` declared
    /// before the guard (drift-map D8.2: `join_arms` merges it) and hold the
    /// arrow back (D8.4: a statement).
    pub(super) fn check_phi_arm(&self, payload: &ArmPayload) -> ER<()> {
        let block_or_chain: PhiArmScan = scan_phi_arm(self.source, self.fn_sigs, payload);
        if let Some(sp) = block_or_chain.ret_span {
            return Err(diag(
                LCode::GuardRetInPhiArm,
                sp,
                "an arm cannot return yet (`-> ret` in a guard arm, a loop in it included): \
                 give the guard a value and return it after",
            ));
        }
        // ADR-0053 step 3: whether an arm acts is its token's (`join_arms`);
        // an effect in a parallel fanout branch never runs in order (ADR-0003).
        if let Some(sp) = block_or_chain.fanout_effect_span {
            return Err(diag(
                LCode::GuardArmEffectful,
                sp,
                "an effect in a parallel fanout branch of a guard arm: effects run in order \
                 — wrap the statements in a `seq` block",
            ));
        }
        Ok(())
    }
}
