//! The seal-time global checks `IrBuilder::seal` runs: token sinks and linearity, SCC placement, struct names, acyclic references, returns and loops.

use super::*;

// --- the seal-time global checks ------------------------------------------

/// Run the global graph-shape checks `seal` owns (DESIGN §9 ledger): I4b token
/// sinks, I5 per-edge SCC placement, I6 acyclicity + StructNameConflict, I-RET
/// completeness, and loop completeness.
pub(super) fn check_sealed(ir: &CategoryIr) -> Result<(), IrError> {
    check_struct_name_conflict(ir)?;
    check_str(ir)?;
    check_reference_acyclic(ir)?;
    check_i_ret(ir)?;
    check_token_linearity(ir)?;
    check_token_sinks(ir)?;
    check_loops(ir)?;
    Ok(())
}

/// I9s graph-shape clause (DESIGN §9): `Str` appears only as a `Constant`
/// object's ty, the second component of the `(IoToken, Str)` pair that
/// `print()` builds internally, or the `(Str, Str)` pair string equality reads.
/// The per-call packers already reject other `Str` components, but a
/// `Str`-bearing *declared* input/output ty (a bare `Str` param/return, or `Str`
/// inside a tuple/struct/array) reaches the graph without going through a
/// packer — so `seal` re-derives the clause with `validate`'s own predicate
/// ([`crate::validate::str_admitted`]): the builder's rejection set stays
/// identical to `validate`'s (the headline "seal Ok ⇒ validate empty" property;
/// DESIGN §16 item 3).
pub(super) fn check_str(ir: &CategoryIr) -> Result<(), IrError> {
    for (id, _) in ir.objects() {
        if !crate::validate::str_admitted(ir, id) {
            return Err(IrError::StrOutsidePrint);
        }
    }
    Ok(())
}

/// I4′ token exclusivity, I3 containment and I1's `Phi` shape (ADR-0053 D6):
/// a token-bearing object's token consumers are one, or their token walks
/// combine into one — at `Phi` triples, or as the loop fork's back and exit
/// routes (`token_forks.rs`). SCC-derived, no `LoopHandle` knowledge.
pub(super) fn check_token_linearity(ir: &CategoryIr) -> Result<(), IrError> {
    super::token_forks::check_token_forks(ir)
}

/// I6 / StructNameConflict: all `Struct` tys sharing a name must have identical
/// fields across the whole graph.
pub(super) fn check_struct_name_conflict(ir: &CategoryIr) -> Result<(), IrError> {
    // Insertion-ordered (name → first fields) registry; no HashMap (I12).
    let mut seen: Vec<(String, Vec<(String, Ty)>)> = Vec::new();
    for (_, obj) in ir.objects() {
        collect_struct_defs(&obj.ty, &mut seen)?;
    }
    Ok(())
}

/// Walk a ty (iterative; J1), recording each `Struct`'s fields and flagging a
/// name reused with different fields.
pub(super) fn collect_struct_defs(
    ty: &Ty,
    seen: &mut Vec<(String, Vec<(String, Ty)>)>,
) -> Result<(), IrError> {
    let mut stack: Vec<&Ty> = vec![ty];
    while let Some(t) = stack.pop() {
        match t {
            Ty::Struct { name, fields } => {
                if let Some((_, prev)) = seen.iter().find(|(n, _)| n == name) {
                    if prev != fields {
                        return Err(IrError::StructNameConflict);
                    }
                } else {
                    seen.push((name.clone(), fields.clone()));
                }
                for (_, inner) in fields {
                    stack.push(inner);
                }
            }
            Ty::Tuple(ts) => {
                for inner in ts {
                    stack.push(inner);
                }
            }
            Ty::Array { elem, .. } => stack.push(elem),
            _ => {}
        }
    }
    Ok(())
}

/// I6: the reference graph (Call edges + Map/Fold body refs) is acyclic.
/// Iterative DFS with an explicit stack (J1); reports the cycle on detection.
pub(super) fn check_reference_acyclic(ir: &CategoryIr) -> Result<(), IrError> {
    // Build a reference adjacency: f → [referenced funcs], in deterministic
    // order (over the function's morphisms).
    let func_ids: Vec<FuncId> = ir.funcs().map(|(id, _)| id).collect();

    // 0 = unvisited, 1 = on stack (gray), 2 = done (black).
    let mut color: SecondaryMap<FuncId, u8> = SecondaryMap::new();
    for &f in &func_ids {
        color.insert(f, 0);
    }

    fn refs_of(ir: &CategoryIr, f: FuncId) -> Vec<FuncId> {
        let mut out = Vec::new();
        if let Some(def) = ir.func(f) {
            for &m in &def.morphisms {
                if let Some(morph) = ir.morphism(m) {
                    match morph.op {
                        Operation::Call(g)
                        | Operation::Map { body: g, .. }
                        | Operation::Fold { body: g, .. } => out.push(g),
                        _ => {}
                    }
                }
            }
        }
        out
    }

    for &root in &func_ids {
        if color[root] != 0 {
            continue;
        }
        // path holds the gray stack for cycle reconstruction.
        let mut path: Vec<FuncId> = Vec::new();
        struct Frame {
            node: FuncId,
            refs: Vec<FuncId>,
            cursor: usize,
        }
        let mut stack: Vec<Frame> = vec![Frame {
            node: root,
            refs: refs_of(ir, root),
            cursor: 0,
        }];
        color.insert(root, 1);
        path.push(root);

        while let Some(frame) = stack.last_mut() {
            if frame.cursor < frame.refs.len() {
                let w = frame.refs[frame.cursor];
                frame.cursor += 1;
                match color.get(w).copied().unwrap_or(2) {
                    0 => {
                        color.insert(w, 1);
                        path.push(w);
                        let refs = refs_of(ir, w);
                        stack.push(Frame {
                            node: w,
                            refs,
                            cursor: 0,
                        });
                    }
                    1 => {
                        // Back edge → cycle. Slice path from w to the end.
                        let start = path.iter().position(|&x| x == w).unwrap_or(0);
                        let cycle = path[start..].to_vec();
                        return Err(IrError::RecursiveCall { cycle });
                    }
                    _ => {}
                }
            } else {
                color.insert(frame.node, 2);
                path.pop();
                stack.pop();
            }
        }
    }
    Ok(())
}

/// I-RET completeness (DESIGN §9): every function's Return object has a complete
/// writer set — either ≥1 full-value writer, or all `arity` distinct slots, and
/// never mixed. Unit returns may have zero writers.
pub(super) fn check_i_ret(ir: &CategoryIr) -> Result<(), IrError> {
    for (_, def) in ir.funcs() {
        let ret = def.output;
        let out_ty = ir.object(ret).map(|o| &o.ty).cloned().unwrap_or(Ty::Unit);
        let mut full = 0usize;
        let mut slots: Vec<u32> = Vec::new();
        for &m in ir.in_edges(ret) {
            let morph = ir.morphism(m).expect("ret in-edge");
            match morph.op {
                Operation::Pair { slot, .. } => slots.push(slot),
                _ => full += 1,
            }
        }
        if full > 0 && !slots.is_empty() {
            return Err(IrError::RetMixedWriters);
        }
        if !slots.is_empty() {
            let arity = match out_ty.product_arity() {
                Some(a) => a,
                None => return Err(IrError::RetNotProduct),
            };
            slots.sort_unstable();
            for w in slots.windows(2) {
                if w[0] == w[1] {
                    return Err(IrError::RetSlotConflict);
                }
            }
            // Completeness against the true `u64` arity without truncation: the
            // deduplicated `u32` slots must be exactly `0..arity` (F4/SND-3).
            if (slots.len() as u64) != arity {
                return Err(IrError::RetSlotMissing);
            }
            for (k, &slot) in slots.iter().enumerate() {
                if slot as u64 != k as u64 {
                    return Err(IrError::RetSlotMissing);
                }
            }
        } else if full == 0 && out_ty != Ty::Unit {
            // No writers and a non-Unit output: a missing return.
            return Err(IrError::RetSlotMissing);
        }
    }
    Ok(())
}

/// I4b (token sink): every token-bearing object with zero token-bearing
/// out-edges must be its function's Return object.
pub(super) fn check_token_sinks(ir: &CategoryIr) -> Result<(), IrError> {
    for (id, obj) in ir.objects() {
        if !ty::ty_contains_token(&obj.ty) {
            continue;
        }
        let has_token_consumer = ir.out_edges(id).iter().any(|&m| {
            let tgt = ir.morphism(m).unwrap().target;
            ir.object(tgt)
                .map(|o| ty::ty_contains_token(&o.ty))
                .unwrap_or(false)
        });
        if has_token_consumer {
            continue;
        }
        // No token-bearing out-edge: must be the owning function's Return.
        let owner = ir.owner(id);
        let is_return = ir.func(owner).map(|d| d.output) == Some(id);
        if !is_return {
            return Err(IrError::TokenDropped);
        }
    }
    Ok(())
}

/// I5 (per-edge SCC placement) + loop completeness + the loop-carried-token
/// escape rule (DESIGN §7/§8). Runs per LoopMerge using the function's SCCs.
pub(super) fn check_loops(ir: &CategoryIr) -> Result<(), IrError> {
    for (f, _) in ir.funcs() {
        // Membership lookup: object → its SCC index (for this function).
        let comps = ir.sccs(f);
        let mut scc_of: SecondaryMap<ObjectId, usize> = SecondaryMap::new();
        for (i, comp) in comps.iter().enumerate() {
            for &o in comp {
                scc_of.insert(o, i);
            }
        }
        let nontrivial = |i: usize| -> bool {
            comps[i].len() > 1
                || comps[i]
                    .first()
                    .map(|&o| {
                        ir.out_edges(o)
                            .iter()
                            .any(|&m| ir.morphism(m).unwrap().target == o)
                    })
                    .unwrap_or(false)
        };

        for (id, obj) in ir.objects() {
            if ir.owner(id) != f || obj.kind != ObjectKind::LoopMerge {
                continue;
            }
            let merge_scc = scc_of[id];
            if !nontrivial(merge_scc) {
                // A LoopMerge whose SCC is trivial means no back edge closes the
                // cycle: treat as a missing back edge.
                return Err(IrError::LoopWithoutBack);
            }

            let mut backs = 0usize;
            let mut exits = 0usize;
            // Token-escape bookkeeping: does U carry a token?
            let u_has_token = ty::ty_contains_token(&obj.ty);

            // LoopEnter source must be OUTSIDE the SCC; LoopBack sources INSIDE.
            for &m in ir.in_edges(id) {
                let morph = ir.morphism(m).unwrap();
                match morph.op {
                    // Enter from inside the cycle — malformed.
                    Operation::LoopEnter if scc_of.get(morph.source) == Some(&merge_scc) => {
                        return Err(IrError::LoopBackOutsideScc);
                    }
                    Operation::LoopBack => {
                        backs += 1;
                        // I5 is a per-edge check on the carried STATE, not on the
                        // route object. The route `(next_state, cond)` is always
                        // pulled into the SCC by its `cond` slot edge (the guard
                        // is genuinely in the cycle), so testing the route's own
                        // SCC membership would pass even when `next_state` came
                        // from outside the loop (e.g. a constant). Test the
                        // route's slot-0 `Pair` source — the next_state object —
                        // instead (DESIGN §5.1 LoopBack row; §9 I5).
                        let state = loopback_state_source(ir, morph.source);
                        match state {
                            Some(s) if scc_of.get(s) == Some(&merge_scc) => {}
                            _ => return Err(IrError::LoopBackOutsideScc),
                        }
                    }
                    _ => {}
                }
            }
            if backs == 0 {
                return Err(IrError::LoopWithoutBack);
            }

            // LoopExit edges belonging to this merge: the exit's source is a
            // route object `(B, Bool)` packed from a value derived *inside* the
            // SCC (the route itself is a downward leaf, not in the cycle). A
            // LoopExit belongs to this loop iff its route has a `Pair` in-edge
            // whose source is in this SCC, and the exit target is outside.
            for (_, morph) in ir.morphisms() {
                if morph.op != Operation::LoopExit {
                    continue;
                }
                if !exit_reachable_from_merge(ir, id, morph.source) {
                    continue;
                }
                if scc_of.get(morph.target) == Some(&merge_scc) {
                    // Exit target inside the cycle — not a real exit.
                    continue;
                }
                exits += 1;
                if u_has_token {
                    // token-in ⇒ token-out: the exit payload B must carry it.
                    let b_ty = &ir.object(morph.target).unwrap().ty;
                    if !ty::ty_contains_token(b_ty) {
                        return Err(IrError::TokenNotEscaping);
                    }
                }
            }
            if exits == 0 {
                return Err(IrError::LoopWithoutExit);
            }
        }
    }
    Ok(())
}
