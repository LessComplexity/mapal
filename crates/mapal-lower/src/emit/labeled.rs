//! Emitter methods: labeled blocks (ADR-0012) — a block run once, the steps of
//! an arm that ends in a jump, and the loop outlined into its own function
//! because its exit arm jumps to an enclosing label.
//!
//! Outlining keeps every loop canonical — one `LoopMerge` per SCC, as
//! `loop_plan`, `loop_structure`, `trip_split`, `bounds_proof` and
//! `last_use_plan` read them — and needs no loop machinery past the call: the
//! inner loop is the same loop `loop { … }` lowers to, in a function of its
//! own (the per-function loop rule a nested `loop` written as a helper function
//! already follows), and the outer loop calls it where the inner block stands.
//! The function holds the loop and nothing else: a value the call site knows
//! as a constant (the counter's reset `0 -> j`) is the function's own constant
//! (its loop's init, as in the one-level loop), and the exit arm's steps (the
//! outer counter's advance) run after the call, in the outer loop's function,
//! where they stay affine in its state.

use super::*;
use crate::labels;

/// The outlined loop being emitted: what its function returns and how.
#[derive(Clone)]
pub(super) struct Outlined {
    /// The enclosing muts the loop carries, in order (returned first).
    pub(super) outputs: Vec<String>,
    /// The names the exit arm's steps read: the ones the body makes leave the
    /// function with the muts.
    pub(super) exit_reads: Vec<String>,
    /// Each name's binding as the function begins (a parameter or a call-site
    /// constant): a name the exit reads still bound so is the caller's own.
    pub(super) entry: BTreeMap<String, ObjectId>,
    /// Whether the function threads the token (its loop has effects; the
    /// exit arm's steps run in the caller).
    pub(super) effectful: bool,
    /// The exit, once emitted.
    pub(super) exit: Option<ExitLayout>,
}

/// What an outlined loop's function returns: each value (name, ty, mutable,
/// an enclosing mut or a value the body made) — one, or their tuple `b`, and
/// `(token, b)` when it threads the token; a string the exit arm reads goes
/// back as its literal (I9s: no string crosses a call).
#[derive(Clone)]
pub(super) struct ExitLayout {
    returned: Vec<(String, Ty, bool, bool)>,
    strings: Vec<(String, Value, bool)>,
    out_ty: Ty,
}

impl Emitter<'_> {
    /// A labeled block no jump targets: its steps, once, in a child scope
    /// (a mut it assigns keeps the new value after it; a name it binds does
    /// not leak), its products admitting its `: compute` (ADR-0041 D2).
    /// A Phi-arm error in its last-step guard says the block runs once.
    pub(super) fn emit_once(&mut self, fb: &mut FnBuilder, l: &syn::LoopStmt) -> ER<()> {
        self.in_block(l, |e| e.emit_block_steps(fb, &l.body))
            .map_err(|d| labels::once_hint(self.source, l, d))
    }

    /// `f` in a child scope at block `l`'s compute type.
    fn in_block(&mut self, l: &syn::LoopStmt, f: impl FnOnce(&mut Self) -> ER<()>) -> ER<()> {
        let outer = self.prec;
        self.prec = ir_prec(l.body.compute, outer);
        self.scope.push();
        let r = f(self);
        self.scope.pop();
        self.prec = outer;
        r
    }

    fn emit_block_steps(&mut self, fb: &mut FnBuilder, b: &Block) -> ER<()> {
        for item in &b.items {
            if let BlockItem::Stmt(s) = item {
                self.emit_stmt(fb, s)?;
            }
        }
        if let Some(t) = &b.tail {
            self.emit_chain(fb, t, ChainCtx::Statement)?;
        }
        Ok(())
    }

    /// The steps of the arm that continues a loop: ordinary statements —
    /// the arrow back among them is one (drift-map D8.4: steps after it still
    /// run; the routing recipe wires the back edge) — a labeled block run
    /// once is entered, a nested loop is called (`emit_stmt`).
    pub(super) fn emit_jump_steps(&mut self, fb: &mut FnBuilder, payload: &ArmPayload) -> ER<()> {
        match payload {
            ArmPayload::Chain(c) => self.emit_jump_chain(fb, c),
            ArmPayload::Block(b) => self.emit_block_steps(fb, b),
        }
    }

    /// A loop whose exit arm jumps to an enclosing label: its own function,
    /// called here. The function takes the values the loop reads and the
    /// enclosing muts it assigns (with the token, when the loop has effects)
    /// — a value constant at this call, its only one, is the function's own
    /// constant — and returns the muts read after the call ([`crate::live`])
    /// as the exit leaves them, with the values the body made that the exit
    /// arm reads. The call rebinds the
    /// muts; the exit arm's steps follow here, and the arm this block ends
    /// goes on to its jump.
    pub(super) fn emit_outlined_loop(&mut self, fb: &mut FnBuilder, l: &syn::LoopStmt) -> ER<()> {
        let sp = l.span;
        let label = labels::label_text(self.source, l);
        // The loop with its leaving arm's steps taken out (they run after
        // the call); a loop with no leaving arm (the one-arm and the flag
        // forms, drift-map D8.4) leaves with its state.
        let (inner, steps) = labels::split_leave(self.source, l);
        if let Some(r) = ret_in(&inner.body) {
            return Err(diag(
                LCode::NestedLoopShape,
                r,
                format!(
                    "`-> ret` inside `{label}`, which exits by jumping to an enclosing label: \
                     return from the outer loop instead"
                ),
            ));
        }
        // The enclosing muts the loop assigns: what the call returns.
        let mut assigned: Vec<String> = Vec::new();
        loop_assigns(self.source, &inner, &mut assigned);
        let mut outputs: Vec<(String, Ty, u32)> = Vec::new();
        for name in assigned {
            if outputs.iter().any(|(n, _, _)| *n == name) {
                continue;
            }
            if let Some((b, _)) = self.scope.resolve(&name)
                && b.mutable
            {
                outputs.push((name, b.ty.clone(), b.decl_seq));
            }
        }
        if outputs.is_empty() {
            return Err(diag(
                LCode::LoopNoState,
                sp,
                "loop assigns no enclosing `mut` variable: every trip would be the same, so the \
                 block would run once or never end",
            ));
        }
        outputs.sort_by_key(|(_, _, seq)| *seq);
        let assigns: Vec<String> = outputs.iter().map(|(n, _, _)| n.clone()).collect();
        // The values it reads (and the muts it assigns: their values enter the
        // loop), in declaration order; the constants among them stay here.
        let mut wanted: Vec<String> = outputs.iter().map(|(n, _, _)| n.clone()).collect();
        // It returns the muts read after the call before they are written:
        // by the exit arm's steps, or by the loop they jump back to (a counter
        // reset before every call is not returned — the one-level loop's exit
        // carries its accumulator alone, as a helper function's would).
        // Without a leaving arm: the ones the code after the loop reads
        // (drift-map D8.5).
        let live: Vec<(String, Ty, u32)> = outputs
            .iter()
            .filter(|(n, _, _)| match &steps {
                Some(steps) => !self.live.dead_in_arm(steps, n),
                None => labels::is_flag(n) || self.live.live_after(l, n),
            })
            .cloned()
            .collect();
        if !live.is_empty() {
            outputs = live;
        }
        for name in crate::typing::block_reads(self.source, &inner.body, self.fn_sigs) {
            if !wanted.contains(&name) {
                wanted.push(name);
            }
        }
        let mut inputs: Vec<(String, Binding)> = Vec::new();
        let mut constants: Vec<(String, Binding, Value)> = Vec::new();
        // A `mut` the loop assigns that is unreadable here (an earlier loop
        // assigned it and kept no value of it) and that no trip reads before
        // writing: the function binds it with no value to start from.
        let mut unreadable: Vec<(String, Binding)> = Vec::new();
        for name in wanted {
            match self.scope.resolve(&name) {
                Some((b, true)) if assigns.contains(&name) && !self.live.head_reads(l, &name) => {
                    unreadable.push((name, b.clone()));
                }
                Some((_, true)) => {
                    return Err(diag(
                        LCode::ReadAfterLoop,
                        sp,
                        format!("`{name}` read after its loop; bind the exit value instead"),
                    ));
                }
                Some((b, false)) => match fb.constant_value(b.obj) {
                    Some(v) => constants.push((name, b.clone(), v.clone())),
                    None if b.ty == Ty::Str => {
                        return Err(internal(sp, "a string that is no literal"));
                    }
                    None => inputs.push((name, b.clone())),
                },
                None => {}
            }
        }
        inputs.sort_by_key(|(_, b)| b.decl_seq);
        let effectful = loop_body_has_effect(self.source, &inner.body, self.fn_sigs);
        let exit_block = match &steps {
            Some(ArmPayload::Block(b)) => b.clone(),
            Some(ArmPayload::Chain(c)) => Block {
                items: Vec::new(),
                tail: Some(c.clone()),
                span: c.span,
                compute: None,
            },
            None => Block {
                items: Vec::new(),
                tail: None,
                span: sp,
                compute: None,
            },
        };
        let exit_reads = crate::typing::block_reads(self.source, &exit_block, self.fn_sigs);

        // The call's argument, built before the callee (the token it takes is
        // consumed here): the inputs `a` (one, or their tuple), `(token, a)`
        // when the loop has effects — an effectful function's `(IoToken × A)`
        // (IR DESIGN §8), the token alone when it reads nothing.
        let objs: Vec<ObjectId> = inputs.iter().map(|(_, b)| b.obj).collect();
        let a = match objs.len() {
            0 => None,
            1 => Some(objs[0]),
            _ => Some(
                self.pack(fb, &objs, Dest::Fresh(None), sp)
                    .map_err(|e| ir_err(e, sp))?,
            ),
        };
        let arg = match (effectful, a) {
            (true, Some(a)) => {
                let tok = self.consume_token(sp)?;
                self.pack(fb, &[tok, a], Dest::Fresh(None), sp)
                    .map_err(|e| ir_err(e, sp))?
            }
            (true, None) => self.consume_token(sp)?,
            (false, Some(a)) => a,
            (false, None) => self.constant(fb, Value::Unit, sp)?,
        };
        let in_ty = self.tyq(arg);

        // The function: declared and built while this one stays open; its
        // output settles at the loop's exit. Named `owner:label`
        // (`owner:label@offset` beside a sibling block of the same label).
        let loc = ir_loc(sp);
        // ADR-0053 step 2b: building the outlined function resets the
        // builder's scope; this function's arms resume after it.
        let arms = fb.inline_scope();
        let (callee, layout) = {
            let module = fb.module();
            let base = format!("{}:{label}", self.owner_name);
            let id = match module.declare(FuncKind::Named, &base, in_ty.clone(), Ty::Unit, loc) {
                Err(IrError::DuplicateName) => module.declare(
                    FuncKind::Named,
                    &format!("{base}@{}", sp.start),
                    in_ty.clone(),
                    Ty::Unit,
                    loc,
                ),
                r => r,
            }
            .map_err(|e| ir_err(e, sp))?;
            let mut ifb = module.build_fn(id).map_err(|e| ir_err(e, sp))?;
            let saved = self.enter_outlined(Outlined {
                outputs: outputs.iter().map(|(n, _, _)| n.clone()).collect(),
                exit_reads,
                entry: BTreeMap::new(),
                effectful,
                exit: None,
            });
            let built = self.build_outlined(
                &mut ifb,
                &inner,
                &inputs,
                &constants,
                &unreadable,
                effectful,
            );
            let layout = self.outlined.as_ref().and_then(|o| o.exit.clone());
            self.leave_outlined(saved);
            built?;
            let layout = layout.ok_or_else(|| internal(sp, "an outlined loop with no exit"))?;
            ifb.finish().map_err(|e| ir_err(e, sp))?;
            (id, layout)
        };
        fb.set_inline_scope(arms);

        // The call, the muts it returns and the body's values the steps read.
        let r = fb
            .call(callee, arg, Dest::Fresh(None), loc)
            .map_err(|e| ir_err(e, sp))?;
        self.prop(r, &[arg]);
        self.record(r, layout.out_ty.clone());
        // `(token, b)` when effectful; `b` the values (one, or their tuple).
        let view = if effectful {
            let tok = self.proj(fb, r, 0, Dest::Fresh(None), sp)?;
            self.record(tok, Ty::IoToken);
            self.token = Some(tok);
            let b = self.proj(fb, r, 1, Dest::Fresh(None), sp)?;
            let bty = layout.out_ty.component_ty(1).cloned().unwrap_or(Ty::Unit);
            self.record(b, bty);
            b
        } else {
            r
        };
        let n = layout.returned.len();
        for (k, (name, ty, _, output)) in layout.returned.iter().enumerate() {
            if *output {
                let obj = self.call_part(fb, view, n, k, Some(name), sp)?;
                self.record(obj, ty.clone());
                self.rebind(name, obj, ty.clone(), true);
            }
        }
        // The exit arm's steps, in a child scope: the body's values they read
        // do not outlive them; a mut they assign keeps its new value.
        self.scope.push();
        let steps = self
            .bind_exit_values(fb, view, &layout, sp)
            .and_then(|()| match &steps {
                Some(steps) => self.emit_jump_steps(fb, steps),
                None => Ok(()),
            });
        self.scope.pop();
        steps
    }

    /// Value `k` of an outlined loop's `n` returned values `b`.
    fn call_part(
        &mut self,
        fb: &mut FnBuilder,
        b: ObjectId,
        n: usize,
        k: usize,
        name: Option<&String>,
        sp: syn::SourceLoc,
    ) -> ER<ObjectId> {
        if n == 1 {
            Ok(b)
        } else {
            self.proj(fb, b, k as u32, Dest::Fresh(name.cloned()), sp)
        }
    }

    /// Bind the values an outlined loop's body made that its exit arm's
    /// steps read, from the returned values `b` (strings as their literals).
    fn bind_exit_values(
        &mut self,
        fb: &mut FnBuilder,
        b: ObjectId,
        layout: &ExitLayout,
        sp: syn::SourceLoc,
    ) -> ER<()> {
        let n = layout.returned.len();
        for (k, (name, ty, mutable, output)) in layout.returned.iter().enumerate() {
            if !output {
                let obj = self.call_part(fb, b, n, k, Some(name), sp)?;
                self.record(obj, ty.clone());
                self.bind_new(name, obj, ty.clone(), *mutable);
            }
        }
        for (name, v, mutable) in &layout.strings {
            let obj = self.constant(fb, v.clone(), sp)?;
            self.bind_new(name, obj, Ty::Str, *mutable);
        }
        Ok(())
    }

    /// The outlined function's body: its parameters (and the call site's
    /// constants) bound under the names the loop reads — a mut stays a mut —
    /// then the loop.
    fn build_outlined(
        &mut self,
        fb: &mut FnBuilder,
        l: &syn::LoopStmt,
        inputs: &[(String, Binding)],
        constants: &[(String, Binding, Value)],
        unreadable: &[(String, Binding)],
        effectful: bool,
    ) -> ER<()> {
        let sp = l.span;
        let input = fb.input();
        let in_ty = fb.ty_of(input);
        self.record(input, in_ty.clone());
        let n = inputs.len();
        let mut entry: BTreeMap<String, ObjectId> = BTreeMap::new();
        // `(token, a)` when effectful (the token alone when it reads nothing).
        let view = if effectful && n == 0 {
            self.token = Some(input);
            input
        } else if effectful {
            let tok = self.proj(fb, input, 0, Dest::Fresh(None), sp)?;
            self.record(tok, Ty::IoToken);
            self.token = Some(tok);
            let a = self.proj(fb, input, 1, Dest::Fresh(None), sp)?;
            self.record(a, in_ty.component_ty(1).cloned().unwrap_or(Ty::Unit));
            a
        } else {
            input
        };
        for (k, (name, b)) in inputs.iter().enumerate() {
            let obj = if n == 1 {
                view
            } else {
                self.proj(fb, view, k as u32, Dest::Fresh(Some(name.clone())), sp)?
            };
            self.record(obj, b.ty.clone());
            self.bind_new(name, obj, b.ty.clone(), b.mutable);
            entry.insert(name.clone(), obj);
        }
        for (name, b, v) in constants {
            let obj = self.constant(fb, v.clone(), sp)?;
            self.bind_new(name, obj, b.ty.clone(), b.mutable);
            entry.insert(name.clone(), obj);
        }
        // Bound for the loop's writes, with no value: unreadable until
        // one (the object is never read).
        for (name, b) in unreadable {
            self.bind_new(name, input, b.ty.clone(), b.mutable);
            self.scope.poison(name);
        }
        if let Some(o) = self.outlined.as_mut() {
            o.entry = entry;
        }
        // ADR-0041 D2: `:l: c { … }` — the body's products admit `c`.
        let outer = self.prec;
        self.prec = ir_prec(l.body.compute, outer);
        let r = self.emit_loop(fb, l);
        self.prec = outer;
        r
    }

    /// A fresh per-function emission state for an outlined loop; the saved
    /// one comes back with [`Self::leave_outlined`].
    fn enter_outlined(&mut self, o: Outlined) -> Saved {
        Saved {
            scope: std::mem::take(&mut self.scope),
            token: self.token.take(),
            loop_depth: std::mem::replace(&mut self.loop_depth, 0),
            derived: std::mem::take(&mut self.derived),
            enclosing_token_loop: std::mem::replace(&mut self.enclosing_token_loop, false),
            outer_carried: std::mem::take(&mut self.outer_carried),
            captures: std::mem::take(&mut self.captures),
            outlined: self.outlined.replace(o),
        }
    }

    fn leave_outlined(&mut self, s: Saved) {
        self.scope = s.scope;
        self.token = s.token;
        self.loop_depth = s.loop_depth;
        self.derived = s.derived;
        self.enclosing_token_loop = s.enclosing_token_loop;
        self.outer_carried = s.outer_carried;
        self.captures = s.captures;
        self.outlined = s.outlined;
    }

    /// Whether the routing guard being emitted is the outlined loop's own
    /// (the function's loop, whose exit arm was taken out to run after the
    /// call).
    pub(super) fn at_outlined_exit(&self) -> bool {
        self.loop_depth == 1 && self.outlined.as_ref().is_some_and(|o| o.exit.is_none())
    }

    /// The outlined loop's exit: the function returns the token (when the
    /// loop threads it), the enclosing muts and the values the body made that
    /// the exit arm's steps read — straight from the loop (`LoopExit` to the
    /// return, as `-> ret` exits). The layout is left for the call.
    pub(super) fn emit_outlined_exit(
        &mut self,
        fb: &mut FnBuilder,
        cond_exit: ObjectId,
        lh: &mapal_ir::LoopHandle,
        token_carried: bool,
        guard_sp: syn::SourceLoc,
    ) -> ER<()> {
        let Some(o) = self.outlined.clone() else {
            return Err(internal(
                guard_sp,
                "an exit to an enclosing label, not outlined",
            ));
        };
        let mut returned: Vec<(String, ObjectId, Ty, bool, bool)> = Vec::new();
        for name in &o.outputs {
            let (b, unreadable) = self
                .scope
                .resolve(name)
                .ok_or_else(|| internal(guard_sp, "an outlined loop's mut vanished"))?;
            // A name with no value at the exit (it came in unreadable and
            // not every path wrote it) stays unreadable after the call.
            if !unreadable {
                returned.push((name.clone(), b.obj, b.ty.clone(), true, true));
            }
        }
        let mut strings: Vec<(String, Value, bool)> = Vec::new();
        for name in &o.exit_reads {
            if o.outputs.contains(name) {
                continue;
            }
            let Some((b, false)) = self.scope.resolve(name) else {
                continue;
            };
            if o.entry.get(name) == Some(&b.obj) {
                continue;
            }
            if b.ty == Ty::Str {
                let v = fb
                    .constant_value(b.obj)
                    .ok_or_else(|| internal(guard_sp, "a string that is no literal"))?;
                strings.push((name.clone(), v.clone(), b.mutable));
                continue;
            }
            returned.push((name.clone(), b.obj, b.ty.clone(), b.mutable, false));
        }
        // `b`: the values (one, or their tuple); `(token, b)` when the loop
        // threads the token — the `(IoToken × B)` of an effectful function.
        let objs: Vec<ObjectId> = returned.iter().map(|r| r.1).collect();
        let b = match objs.len() {
            // Nothing to hand back: the loop's state, which the call drops.
            0 => fb.merge_of(lh),
            1 => objs[0],
            _ => self
                .pack(fb, &objs, Dest::Fresh(None), guard_sp)
                .map_err(|e| ir_err(e, guard_sp))?,
        };
        let payload = match (token_carried, self.token) {
            (true, Some(t)) => self
                .pack(fb, &[t, b], Dest::Fresh(None), guard_sp)
                .map_err(|e| ir_err(e, guard_sp))?,
            (true, None) => return Err(internal(guard_sp, "an outlined loop's token vanished")),
            (false, _) => b,
        };
        let out_ty = self.tyq(payload);
        fb.settle_output_ty(out_ty.clone())
            .map_err(|e| ir_err(e, guard_sp))?;
        fb.loop_exit(
            lh,
            payload,
            cond_exit,
            Dest::Ret { slot: None },
            ir_loc(guard_sp),
        )
        .map_err(|e| ir_err(e, guard_sp))?;
        if token_carried {
            self.token = None;
        }
        if let Some(o) = self.outlined.as_mut() {
            o.exit = Some(ExitLayout {
                returned: returned
                    .into_iter()
                    .map(|(n, _, t, m, out)| (n, t, m, out))
                    .collect(),
                strings,
                out_ty,
            });
        }
        Ok(())
    }
}

/// The emission state an outlined loop's function replaces.
pub(super) struct Saved {
    scope: ScopeStack<Binding>,
    token: Option<ObjectId>,
    loop_depth: u32,
    derived: BTreeSet<ObjectId>,
    enclosing_token_loop: bool,
    outer_carried: BTreeSet<String>,
    captures: BTreeSet<String>,
    outlined: Option<Outlined>,
}

/// The span of a `-> ret` in `b` (map / fold bodies are their own functions).
fn ret_in(b: &Block) -> Option<syn::SourceLoc> {
    fn chain(c: &Chain) -> Option<syn::SourceLoc> {
        c.stages.iter().find_map(|s| match &s.kind {
            StageKind::Ret { .. } => Some(s.span),
            StageKind::Guard(arms) => arms.iter().find_map(|a| match &a.payload {
                ArmPayload::Chain(c) => chain(c),
                ArmPayload::Block(b) => ret_in(b),
            }),
            StageKind::Fanout { branches, .. } => branches.iter().find_map(chain),
            StageKind::SeqBlock(b) => ret_in(b),
            _ => None,
        })
    }
    b.items
        .iter()
        .find_map(|it| match it {
            BlockItem::Stmt(s) => match &s.kind {
                StmtKind::Chain(c) => chain(c),
                StmtKind::Loop(l) => ret_in(&l.body),
                _ => None,
            },
            BlockItem::Arm(a) => match &a.payload {
                ArmPayload::Chain(c) => chain(c),
                ArmPayload::Block(b) => ret_in(b),
            },
        })
        .or_else(|| b.tail.as_ref().and_then(chain))
}
