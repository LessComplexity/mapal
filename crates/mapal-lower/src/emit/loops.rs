//! Emitter methods: loop emission, loop bodies and routing guards.

use super::*;

impl Emitter<'_> {
    // --- loops --------------------------------------------------------------

    pub(super) fn emit_loop(&mut self, fb: &mut FnBuilder, l: &syn::LoopStmt) -> ER<()> {
        let sp = l.span;
        // 1. Discover the carried set: enclosing-scope `mut` names assigned in
        //    the body (params-then-bindings declaration order), token last iff
        //    the body has effects (§8.5/LD4).
        let mut assigned: Vec<String> = Vec::new();
        loop_assigns(self.source, l, &mut assigned);
        // Keep only names that resolve to an enclosing-scope mut binding, in
        // declaration order (= the order they were bound; we approximate with
        // resolution order, deduplicated).
        let mut carried: Vec<(String, Ty, ObjectId, u32)> = Vec::new();
        let mut seen: BTreeMap<String, ()> = BTreeMap::new();
        // A name unreadable here (an earlier loop assigned it and its exit
        // kept no value of it: nothing read it before this write) is not
        // state — the trip writes it before any read; one a trip may read
        // first has no value to start from (L1107).
        let mut unreadable: Vec<String> = Vec::new();
        for name in &assigned {
            if seen.contains_key(name) {
                continue;
            }
            if let Some((b, poisoned)) = self.scope.resolve(name)
                && b.mutable
            {
                seen.insert(name.clone(), ());
                if poisoned {
                    if self.live.head_reads(l, name) {
                        return Err(diag(
                            LCode::ReadAfterLoop,
                            sp,
                            format!("`{name}` read after its loop; bind the exit value instead"),
                        ));
                    }
                    unreadable.push(name.clone());
                    continue;
                }
                carried.push((name.clone(), b.ty.clone(), b.obj, b.decl_seq));
            }
        }
        // Carried order = declaration order (LD4): params first, then bindings in
        // source order — exactly the `decl_seq` ordering.
        carried.sort_by_key(|(_, _, _, seq)| *seq);
        let mut assigned: Vec<String> = carried.iter().map(|(n, _, _, _)| n.clone()).collect();
        assigned.extend(unreadable);
        // A mut no path from the head reads before writing (a counter reset
        // before every use, a value made anew each trip) is not state: its
        // head value is never read. Every assigned mut is enclosing-carried
        // for nested loops, as before; after the loop it holds its final
        // value where the code after reads it (drift-map D8.5: the exit
        // carries those, `keep`), and is unreadable until written otherwise.
        let live: Vec<(String, Ty, ObjectId)> = carried
            .iter()
            .filter(|(n, _, _, _)| !self.live.dead_at_head(l, n))
            .map(|(n, t, o, _)| (n.clone(), t.clone(), *o))
            .collect();
        let carried: Vec<(String, Ty, ObjectId)> = if live.is_empty() {
            carried.into_iter().map(|(n, t, o, _)| (n, t, o)).collect()
        } else {
            live
        };
        let body_effectful = loop_body_has_effect(self.source, &l.body, self.fn_sigs);
        if carried.is_empty() {
            return Err(diag(
                LCode::LoopNoState,
                sp,
                "loop assigns no enclosing `mut` variable: every trip would be the same, so the \
                 block would run once or never end",
            ));
        }
        // L1504 (nested loops): a nested loop inside a token-carrying loop gives
        // the token a third route consumer; an inner loop assigning an
        // outer-carried `mut` closes a cross-merge cycle. Both are out of Core.
        if self.loop_depth > 0 {
            if self.enclosing_token_loop {
                return Err(diag(
                    LCode::NestedLoopShape,
                    sp,
                    "a nested loop inside a token-carrying loop is out of Core",
                ));
            }
            for (name, _, _) in &carried {
                if self.outer_carried.contains(name) {
                    // `outer_carried` is every `mut` an enclosing loop assigns
                    // (carried there or not, ADR-0052 D5): say so.
                    return Err(diag(
                        LCode::NestedLoopShape,
                        sp,
                        format!(
                            "inner loop assigns `{name}`, which its enclosing loop also assigns: \
                             loops nested in one function share no `mut` (write the nest with \
                             labels, the inner exit jumping to the outer one: `-> :outer`)"
                        ),
                    ));
                }
            }
        }

        // 2. init: the carried values (+ token), packed in carried order when
        //    |U| >= 2; the single object otherwise.
        let token_carried = body_effectful;
        let mut init_objs: Vec<ObjectId> = carried.iter().map(|(_, _, o)| *o).collect();
        let mut u_tys: Vec<Ty> = carried.iter().map(|(_, t, _)| t.clone()).collect();
        if token_carried {
            let tok = self
                .token
                .ok_or_else(|| internal(sp, "effectful loop without token"))?;
            init_objs.push(tok);
            u_tys.push(Ty::IoToken);
        }
        let u_single = init_objs.len() == 1;
        let init = if u_single {
            init_objs[0]
        } else {
            self.pack(fb, &init_objs, Dest::Fresh(None), sp)
                .map_err(|e| ir_err(e, sp))?
        };

        // 3. begin_loop + merge; rebind carried names to projs of the merge.
        let lh = fb.begin_loop(init, ir_loc(sp)).map_err(|e| ir_err(e, sp))?;
        let merge = fb.merge_of(&lh);
        let u_ty = if u_single {
            u_tys[0].clone()
        } else {
            Ty::Tuple(u_tys.clone())
        };
        self.record(merge, u_ty.clone());
        self.loop_depth += 1;
        // Seed the derives-from-merge set with the merge view (§7.3).
        let saved_derived = std::mem::take(&mut self.derived);
        self.derived.insert(merge);
        // Nesting state for L1504 (restored after the loop).
        let saved_token_loop = self.enclosing_token_loop;
        let saved_outer = std::mem::take(&mut self.outer_carried);
        self.enclosing_token_loop = saved_token_loop || token_carried;
        self.outer_carried = saved_outer.clone();
        for name in &assigned {
            self.outer_carried.insert(name.clone());
        }

        self.scope.push();
        let n_state = carried.len();
        for (k, (name, ty, _)) in carried.iter().enumerate() {
            let obj = if u_single {
                merge
            } else {
                self.proj(fb, merge, k as u32, Dest::Fresh(Some(name.clone())), sp)?
            };
            self.derived.insert(obj);
            self.record(obj, ty.clone());
            self.rebind(name, obj, ty.clone(), true);
        }
        if token_carried {
            let tok = if u_single {
                merge
            } else {
                self.proj(fb, merge, n_state as u32, Dest::Fresh(None), sp)?
            };
            self.derived.insert(tok);
            self.record(tok, Ty::IoToken);
            self.token = Some(tok);
        }

        // 4. Lower the body. The exit carries the assigned names the code
        //    after the loop reads (drift-map D8.5); a loop that is its own
        //    function returns its outputs instead (`labeled.rs`).
        let keep: Vec<String> = if self.at_outlined_exit() {
            Vec::new()
        } else {
            assigned
                .iter()
                .filter(|n| crate::labels::is_flag(n) || self.live.live_after(l, n))
                .cloned()
                .collect()
        };
        let saved_keep = std::mem::replace(&mut self.keep, keep);
        let saved_kept = std::mem::take(&mut self.kept);
        let saved_assigned = std::mem::replace(&mut self.assigned, assigned.clone());
        let saved_marks = std::mem::take(&mut self.exit_writes);
        let me = crate::labels::label_text(self.source, l);
        let lowered = self.lower_loop_body(fb, l, &lh, &carried, token_carried, me);
        self.keep = saved_keep;
        self.assigned = saved_assigned;
        let marks = std::mem::replace(&mut self.exit_writes, saved_marks);
        let kept = std::mem::replace(&mut self.kept, saved_kept);
        let ended = lowered.and_then(|()| fb.end_loop(lh).map_err(|e| ir_err(e, sp)));
        self.scope.pop();
        self.loop_depth -= 1;
        self.derived = saved_derived;
        self.enclosing_token_loop = saved_token_loop;
        self.outer_carried = saved_outer;
        ended?;

        // An assigned name the exit did not keep is unreadable until it is
        // written again (LD9/L1107).
        for name in &assigned {
            let written = marks.get(name).is_some_and(
                |w| matches!(self.scope.resolve(name), Some((b, false)) if b.write != *w),
            );
            if !kept.contains(name) && !written {
                self.scope.poison(name);
            }
        }
        Ok(())
    }

    /// The arrow back to the block labeled `label` (drift-map D8.4): a
    /// statement saying the block has another trip. Where the block is
    /// lowered through its flag, the flag is set; where the block's routing
    /// guard accounts for the arrow, the guard's own condition says it.
    pub(super) fn note_arrow(
        &mut self,
        fb: &mut FnBuilder,
        label: &str,
        sp: syn::SourceLoc,
    ) -> ER<()> {
        let flag = crate::labels::flag_name(label);
        if let Some((b, _)) = self.scope.resolve(&flag)
            && b.mutable
        {
            let t = self.constant(fb, Value::Bool(true), sp)?;
            self.rebind(&flag, t, Ty::Bool, true);
        }
        Ok(())
    }

    /// Lower a loop body. Where the block has a routing guard
    /// ([`crate::labels::routing`]) its steps come first and the guard routes
    /// the loop: the canonical loop. Otherwise the arrows back to it stand
    /// elsewhere (nested guards, a guard that is not the last step, an inner
    /// block): the trip runs whole and goes round iff one was reached.
    pub(super) fn lower_loop_body(
        &mut self,
        fb: &mut FnBuilder,
        l: &syn::LoopStmt,
        lh: &mapal_ir::LoopHandle,
        carried: &[(String, Ty, ObjectId)],
        token_carried: bool,
        me: &str,
    ) -> ER<()> {
        let body = &l.body;
        let flag = crate::labels::flag_name(me);
        let Some(route) = crate::labels::routing(self.source, l) else {
            return self.lower_flag_body(fb, l, lh, carried, token_carried, &flag);
        };
        // A block around this one lowered through its flag, of this label
        // (`loop` in `loop`): this block's arrows are its own.
        if let Some((b, _)) = self.scope.resolve(&flag) {
            let obj = b.obj;
            self.bind_new(&flag, obj, Ty::Bool, false);
        }
        let arms = crate::labels::routing_arms(body)
            .ok_or_else(|| internal(l.span, "a routing guard with no arms"))?;
        let stmts: Vec<&Stmt> = body
            .items
            .iter()
            .filter_map(|it| match it {
                BlockItem::Stmt(s) => Some(s),
                _ => None,
            })
            .collect();
        let (before, chain): (&[&Stmt], &Chain) = match (&body.tail, stmts.split_last()) {
            (Some(t), _) => (&stmts[..], t),
            (None, Some((last, before))) => match &last.kind {
                StmtKind::Chain(c) => (before, c),
                _ => return Err(internal(l.span, "a routing guard that is no chain")),
            },
            (None, None) => return Err(internal(l.span, "a routing guard in an empty body")),
        };
        for s in before {
            self.emit_stmt(fb, s)?;
        }
        self.emit_routing_guard(fb, chain, arms, route, lh, carried, token_carried)
    }

    /// The flag form (drift-map D8.4): the trip's steps run whole — nothing
    /// is skipped — with the block's "another trip" flag false at its start
    /// and set by each arrow back to it; the names an arm writes and the flag
    /// merge at each guard (`join_arms`). The loop goes round with the trip's
    /// last values iff the flag is set, and leaves with them otherwise.
    fn lower_flag_body(
        &mut self,
        fb: &mut FnBuilder,
        l: &syn::LoopStmt,
        lh: &mapal_ir::LoopHandle,
        carried: &[(String, Ty, ObjectId)],
        token_carried: bool,
        flag: &str,
    ) -> ER<()> {
        let sp = l.span;
        let unset = self.constant(fb, Value::Bool(false), sp)?;
        self.bind_new(flag, unset, Ty::Bool, true);
        for item in &l.body.items {
            if let BlockItem::Stmt(s) = item {
                self.emit_stmt(fb, s)?;
            }
        }
        if let Some(t) = &l.body.tail {
            self.emit_chain(fb, t, ChainCtx::Statement)?;
        }
        let cond = self
            .scope
            .resolve(flag)
            .map(|(b, _)| b.obj)
            .ok_or_else(|| internal(sp, "a block's flag vanished"))?;
        if cond == unset {
            return Err(diag(
                LCode::LoopNoExit,
                sp,
                "no arrow back to this block is reached: it has no routing guard / exit",
            ));
        }
        if !self.derived.contains(&cond) {
            return Err(diag(
                LCode::LoopGuardShape,
                sp,
                "loop guard condition does not derive from the loop state: no trip changes \
                 it, so the block would run once or never end",
            ));
        }
        let next = self.next_state(fb, carried, token_carried, sp)?;
        fb.loop_back(lh, next, cond, ir_loc(sp))
            .map_err(|e| ir_err(e, sp))?;
        self.emit_exit_arm(fb, None, cond, cond, lh, token_carried, sp)
    }

    /// The state a trip hands to the next: the carried names as the trip
    /// leaves them (and the token), one object or their tuple.
    fn next_state(
        &mut self,
        fb: &mut FnBuilder,
        carried: &[(String, Ty, ObjectId)],
        token_carried: bool,
        sp: syn::SourceLoc,
    ) -> ER<ObjectId> {
        let mut next_objs: Vec<ObjectId> = Vec::new();
        for (name, _, _) in carried {
            let (b, _) = self
                .scope
                .resolve(name)
                .ok_or_else(|| internal(sp, "carried name vanished"))?;
            next_objs.push(b.obj);
        }
        if token_carried {
            next_objs.push(
                self.token
                    .ok_or_else(|| internal(sp, "token vanished in jump arm"))?,
            );
        }
        // L1503: ≥1 component of the next state must derive from the merge
        // (a fully non-derived next-state is seal `LoopBackOutsideScc`).
        if !next_objs.iter().any(|o| self.derived.contains(o)) {
            return Err(diag(
                LCode::LoopGuardShape,
                sp,
                "loop back-edge state does not derive from the loop state",
            ));
        }
        if next_objs.len() == 1 {
            Ok(next_objs[0])
        } else {
            self.pack(fb, &next_objs, Dest::Fresh(None), sp)
                .map_err(|e| ir_err(e, sp))
        }
    }

    /// Emit a routing guard: the loop's route point (§8.5 step 4).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_routing_guard(
        &mut self,
        fb: &mut FnBuilder,
        chain: &Chain,
        arms: &[GuardArm],
        route: crate::labels::Routing,
        lh: &mapal_ir::LoopHandle,
        carried: &[(String, Ty, ObjectId)],
        token_carried: bool,
    ) -> ER<()> {
        let guard_sp = chain.stages.last().map(|s| s.span).unwrap_or(chain.span);
        // The arm that continues (and its pole) and the arm that leaves —
        // none in the one-arm form (drift-map D8.4).
        let (jump_arm, jump_pole, exit_arm) = classify_routing(arms, route, guard_sp)?;

        // The chain up to the guard computes the scrutinee (= cond).
        let cond = self.lower_scrutinee(fb, chain)?;
        let cty = self.ty_of(fb, cond);
        if cty != Ty::Bool {
            return Err(diag(
                LCode::GuardScrutineeType,
                guard_sp,
                "routing guard scrutinee is not bool",
            ));
        }
        // L1503: the cond's value must derive from the merge view (§7.3) — a
        // non-derived cond is a vacuous or unconditionally-divergent loop.
        if !self.derived.contains(&cond) {
            return Err(diag(
                LCode::LoopGuardShape,
                guard_sp,
                "loop guard condition does not derive from the loop state: no trip changes \
                 it, so the block would run once or never end",
            ));
        }

        // Snapshot bindings + token register (§3 / SF-2c).
        let snap_scope = self.scope.snapshot();
        let snap_token = self.token;

        // --- jump arm: arm-local rebinds, then recomputed next-state -----------
        self.scope = snap_scope.clone();
        self.token = snap_token;
        self.scope.push();
        self.emit_jump_arm_updates(fb, &jump_arm.payload)?;
        // next-state = arm-local carried values (+ arm-local token), in order.
        let next = self.next_state(fb, carried, token_carried, guard_sp);
        self.scope.pop();
        let next = next?;
        // Polarity: LoopBack fires on true. A `-false->` jump wraps cond in Not.
        let cond_back = if jump_pole {
            cond
        } else {
            self.unop(fb, Operation::Not, cond, Dest::Fresh(None), guard_sp)?
        };
        fb.loop_back(lh, next, cond_back, ir_loc(guard_sp))
            .map_err(|e| ir_err(e, guard_sp))?;

        // --- exit arm: against the snapshot ------------------------------------
        self.scope = snap_scope;
        self.token = snap_token;
        // LoopExit fires on false: the back edge's own condition, whichever
        // pole jumps. One object for both routes keeps the exit's route fed by
        // the SCC (`loop_plan` attributes a `LoopExit` by that feeder): a
        // second `Not(cond)` would feed the exit alone, and with a payload
        // packed outside the SCC the loop would not be canonical.
        let cond_exit = cond_back;
        self.emit_exit_arm(
            fb,
            exit_arm.map(|a| &a.payload),
            cond_exit,
            cond,
            lh,
            token_carried,
            guard_sp,
        )?;
        Ok(())
    }
}
