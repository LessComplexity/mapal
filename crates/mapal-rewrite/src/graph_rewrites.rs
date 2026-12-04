//! Layer 4 (DESIGN §3) — dead-code elimination + common-subexpression
//! elimination. Pure analyses: `&CategoryIr → RewritePlan`.
//!
//! Both are **conservative**: DCE removes only dead cones of provably
//! non-trapping, non-diverging *pure* ops (a superset of §3.1's non-removable set
//! is pinned live — sound because keeping is always R1-safe, and trap-conservative
//! per R4); CSE merges duplicate pure `Temporary` computations (constant dedup is
//! **not** done — P1 forbids keying a `Constant`; see the crate report).
//!
//! Justifying law: graph liveness (DCE, trap-conservative R4) and "same op + same
//! source ⇒ same morphism" (CSE, category-ir §9.4). Every key is a non-SCC
//! `Temporary` (§1.2 P1/P2).

use std::collections::{BTreeMap, BTreeSet};

use slotmap::SecondaryMap;

use mapal_ir::{
    ArmKey, CategoryIr, FuncId, GuardSite, MorphismId, ObjectId, ObjectKind, Operation, Ty,
    ty_contains_token, ty_label,
};

use crate::plan::RewritePlan;

// --- DCE (DESIGN §3.1) ----------------------------------------------------

/// Analyze `ir` for dead pure cones (DESIGN §3.1). `drop`s every non-SCC
/// `Temporary` unreachable (backward, over `in_edges`) from a **keep root**:
/// each function's Return, every loop-SCC object (RW11 — a pure dead loop is
/// kept), every non-pure op result (Div/Mod/Index/Call/Map/Fold/Print — possibly
/// trapping/diverging, R4), and every `LoopExit` target (the quartet rebuilds it
/// unconditionally). Everything dropped is therefore a dead **pure** op whose
/// removal cannot change the run's class.
pub fn analyze_dce(ir: &CategoryIr) -> RewritePlan {
    let mut plan = RewritePlan::new();
    let scc = scc_membership(ir);

    let mut roots: Vec<ObjectId> = Vec::new();
    for (_, def) in ir.funcs() {
        roots.push(def.output);
    }

    // plan-s39: a gated `Phi` whose arm can trap is NOT droppable, even when
    // its result is dead. `Phi` is in `is_pure`, so DCE would delete it — but
    // R4 keeps the arm's `Div`, and with the guard gone that `Div` runs
    // unconditionally: `Done(1)` became `Trapped(DivZero)` (property
    // `closed_default`). The guard is what decides whether the trap fires, so
    // it inherits the trap-capability of the arms it gates and is pinned with
    // them. Dual to the other direction: exempting the ARM from R4 let DCE
    // delete a trap that must fire (`open_default`), which is why the arm
    // stays pinned too.
    // plan-s40 review find [3]/[6]: the pin keys on gated(), not can_trap
    // alone. An arm owning a trap-free loop is heavy-but-not-trap-capable;
    // dropping its dead Phi un-gates the loop (the SCC itself is pinned by
    // RW11 below), and the flat walk then drives it unconditionally — a
    // non-terminating untaken loop went Done raw, Diverged rewritten.
    for (f, _) in ir.funcs() {
        for site in ir.guard_plan(f) {
            if site.gated() {
                roots.push(ir.morphism(site.phi).expect("phi").target);
            }
        }
    }
    for (o, obj) in ir.objects() {
        if scc.contains_key(o) {
            roots.push(o); // loop machinery pinned live (RW11 / P2).
            continue;
        }
        if obj.kind != ObjectKind::Temporary {
            continue;
        }
        // A LoopExit target is materialized by the quartet regardless of `drop`;
        // pin it so its cone survives and the fixpoint never re-drops it.
        if ir
            .in_edges(o)
            .iter()
            .any(|&m| ir.morphism(m).expect("in").op == Operation::LoopExit)
        {
            roots.push(o);
            continue;
        }
        // A non-pure op may trap or diverge; keeping it (and its cone) preserves
        // the run's class even when its result is dead (R4).
        //
        // plan-s39: guard-arm work is NOT exempt from this, even though it only
        // fires when the condition picks its arm. A dead `Phi` is still walked
        // by the interpreter, so it still fires its chosen arm and can still
        // trap — exempting gated results let DCE turn `Trapped(DivZero)` into
        // `Done(0)` (property `open_default`). The orphan case that motivated
        // the exemption is handled where it belongs: ConstFold drops the losing
        // arm and the triple in the same plan when it resolves a condition.
        if let Some(m) = op_edge(ir, o)
            && !is_pure(ir.morphism(m).expect("op").op)
        {
            roots.push(o);
        }
    }

    // plan-s40 review find [5]: guard verdicts are a function of CONSUMER
    // SETS, and the interpreter executes dead code — so removing a dead
    // reader of an arm value changes what the raw program means: a value
    // with a dead second reader is strict, and with the reader dropped the
    // site gates, suppressing a trap the raw run fires (`Trapped(DivZero)`
    // raw, `Done` rewritten — the 1024-case hammer's DCE seed). DCE
    // therefore preserves every dead cone that can touch a verdict: pin each
    // dead `Temporary` SINK forward-reachable from the verdict cone (the
    // backward cone of every Phi triple, widened by the member targets of
    // any loop unit that cone touches, since unit joinability inspects all
    // of them — including the sink refusal). Pinning the SINK is what makes
    // the whole cone survive: replay materializes only read objects, so
    // pinning an interior product alone does not outlive the rebuild.
    // Phi-free functions pin nothing and keep byte-identical DCE.
    'verdict: {
        let mut cone: SecondaryMap<ObjectId, ()> = SecondaryMap::new();
        let mut stack: Vec<ObjectId> = Vec::new();
        for (_, morph) in ir.morphisms() {
            if morph.op == Operation::Phi {
                stack.push(morph.source);
            }
        }
        if stack.is_empty() {
            // Phi-free graph: no verdicts to preserve — skip the halo,
            // forward and taint walks (compile-time A/B gate, S40).
            break 'verdict;
        }
        while let Some(o) = stack.pop() {
            if cone.insert(o, ()).is_some() {
                continue;
            }
            for &m in ir.in_edges(o) {
                stack.push(ir.morphism(m).expect("in").source);
            }
        }
        for (f, _) in ir.funcs() {
            for lscc in ir.loop_structure(f) {
                if !lscc.objects.iter().any(|o| cone.contains_key(*o)) {
                    continue;
                }
                let objs: SecondaryMap<ObjectId, ()> = {
                    let mut s = SecondaryMap::new();
                    for &o in &lscc.objects {
                        s.insert(o, ());
                    }
                    s
                };
                for (_, morph) in ir.morphisms() {
                    if objs.contains_key(morph.source) || objs.contains_key(morph.target) {
                        stack.push(morph.target);
                    }
                }
                while let Some(o) = stack.pop() {
                    if cone.insert(o, ()).is_some() {
                        continue;
                    }
                    for &m in ir.in_edges(o) {
                        stack.push(ir.morphism(m).expect("in").source);
                    }
                }
            }
        }
        // Forward closure of the cone, then pin its dead Temporary sinks —
        // but only TAINTED ones (a sink whose backward cone contains an
        // impure morphism: a trap, a call, loop machinery). A flip on a
        // pure-total value's ownership is unobservable — computed or skipped,
        // nobody can tell — so preserving a pure dead cone would change
        // surface emissions (sepia kept a dead float pack) for nothing.
        let mut fwd = cone;
        let mut stack: Vec<ObjectId> = fwd.iter().map(|(o, ())| o).collect();
        while let Some(o) = stack.pop() {
            for &m in ir.out_edges(o) {
                let t = ir.morphism(m).expect("out").target;
                if fwd.insert(t, ()).is_none() {
                    stack.push(t);
                }
            }
        }
        let tainted: SecondaryMap<ObjectId, ()> = {
            let mut t: SecondaryMap<ObjectId, ()> = SecondaryMap::new();
            let mut stack: Vec<ObjectId> = Vec::new();
            for (_, morph) in ir.morphisms() {
                // Observable-when-executed: partial ops, bodies/calls that may
                // hide them, effects, and loop machinery (divergence). NOT
                // `!is_pure` — that list omits `Pair`, and a staging edge is
                // not an observation.
                if matches!(
                    morph.op,
                    Operation::Div
                        | Operation::Mod
                        | Operation::Index
                        | Operation::Update
                        | Operation::Call(_)
                        | Operation::Map { .. }
                        | Operation::Fold { .. }
                        | Operation::Print { .. }
                        | Operation::TimeMs
                        | Operation::Read
                        | Operation::Output
                        | Operation::LoopEnter
                        | Operation::LoopBack
                        | Operation::LoopExit
                ) {
                    stack.push(morph.target);
                }
            }
            while let Some(o) = stack.pop() {
                if t.insert(o, ()).is_some() {
                    continue;
                }
                for &m in ir.out_edges(o) {
                    stack.push(ir.morphism(m).expect("out").target);
                }
            }
            t
        };
        for (o, obj) in ir.objects() {
            if obj.kind == ObjectKind::Temporary
                && ir.out_edges(o).is_empty()
                && fwd.contains_key(o)
                && tainted.contains_key(o)
            {
                // A dead token-free tuple / struct pack observes nothing
                // itself when each feeder is read elsewhere too (so it is
                // materialized for that reader, its cone surviving) or is
                // such a pack read by this one alone: the feeders are the
                // sinks and the packs go — a scalar-replaced loop state, an
                // inlined call's result tuple, a rebuilt struct no field
                // read reaches any more.
                match dead_pack_feeders(ir, o) {
                    Some(feeders) => roots.extend(feeders),
                    None => roots.push(o),
                }
            }
        }
    }

    let keep = backward_reachable(ir, &roots);

    for (o, obj) in ir.objects() {
        if obj.kind == ObjectKind::Temporary && !scc.contains_key(o) && !keep.contains_key(o) {
            plan.drop.insert(o, ());
        }
    }
    plan
}

/// The feeders a dead pack `o` stands for ([`analyze_dce`]'s verdict sinks):
/// through every token-free tuple / struct pack read by its consumer pack
/// alone, the objects other morphisms read too. `None` when a feeder is read
/// by its pack alone and is no such pack (the pack keeps its cone alive).
fn dead_pack_feeders(ir: &CategoryIr, o: ObjectId) -> Option<Vec<ObjectId>> {
    let pack = |x: ObjectId| {
        let ins = ir.in_edges(x);
        !ins.is_empty()
            && ins
                .iter()
                .all(|&m| matches!(ir.morphism(m).expect("in").op, Operation::Pair { .. }))
            && ir.object(x).is_some_and(|ob| {
                matches!(ob.ty, Ty::Tuple(_) | Ty::Struct { .. }) && !ty_contains_token(&ob.ty)
            })
    };
    if !pack(o) {
        return None;
    }
    let (mut out, mut stack) = (Vec::new(), vec![o]);
    while let Some(x) = stack.pop() {
        for &m in ir.in_edges(x) {
            let f = ir.morphism(m).expect("in").source;
            if ir.out_edges(f).len() > 1 {
                out.push(f);
            } else if pack(f) {
                stack.push(f);
            } else {
                return None;
            }
        }
    }
    Some(out)
}

/// Whether `op` is a pure, total value op: its only effect is its result, it
/// never traps and never diverges (DESIGN §3.1 "always removable" row). `Div`,
/// `Mod`, `Index`, `Call`, `Map`, `Fold`, `Print` are conservatively impure.
///
/// The crate's single "pure and total" predicate: DCE uses it to decide what a
/// dead cone may drop, and [`crate::functor_laws`] uses it to decide whether a
/// map body denotes the *identity morphism* — the same question, so the same
/// list. Two lists would drift, and a drift here deletes observable behaviour.
pub(crate) fn is_pure(op: Operation) -> bool {
    use Operation::*;
    matches!(
        op,
        Add | Sub
            | Mul
            | Neg
            | Eq
            | Neq
            | Lt
            | Gt
            | Le
            | Ge
            | And
            | Or
            | Not
            | Phi
            | Proj { .. }
            | Zip
            | Enumerate
    )
}

/// Objects backward-reachable from any root over `in_edges` (multi-source BFS;
/// J1). Backward-closed: a kept object's every feeder is kept, so no kept object
/// ever references a dropped one.
fn backward_reachable(ir: &CategoryIr, roots: &[ObjectId]) -> SecondaryMap<ObjectId, ()> {
    let mut keep: SecondaryMap<ObjectId, ()> = SecondaryMap::new();
    let mut stack: Vec<ObjectId> = Vec::new();
    for &r in roots {
        if keep.insert(r, ()).is_none() {
            stack.push(r);
        }
    }
    while let Some(o) = stack.pop() {
        for &m in ir.in_edges(o) {
            let s = ir.morphism(m).expect("in").source;
            if keep.insert(s, ()).is_none() {
                stack.push(s);
            }
        }
    }
    keep
}

// --- CSE (DESIGN §3.2) ----------------------------------------------------

/// Analyze `ir` for common subexpressions (DESIGN §3.2). One insertion-order walk
/// (a valid value-topo for non-SCC objects — feeders are built before consumers);
/// first occurrence wins, later duplicates get `alias[target] = first`. Excludes
/// non-`Temporary` targets, token-bearing tys, loop-SCC objects (cross-SCC merges
/// break R6), and internal packs (never materialized). Constant dedup is omitted
/// (P1 forbids keying a `Constant`).
pub fn analyze_cse(ir: &CategoryIr) -> RewritePlan {
    analyze_cse_fenced(ir, true)
}

/// [`analyze_cse`] with the clock fence `fence` (window-tiles `clock-fence`,
/// clock-order): a value merges only with one of its own clock epoch
/// ([`CategoryIr::clock_epoch`]) — merged, the later bracket would time
/// nothing for its work (a warm-up call then the timed call of one helper on
/// the same arguments: two inlined copies of one body, one map). A pack
/// too: kept from an earlier bracket, it would be the only earlier member
/// of a later guard arm's own work (the call's arguments), and the arm's
/// task would straddle the read. Views (an element view, a field) name
/// bytes, no work: they merge across (one view, one device copy). `false`:
/// the OFF arm, one value for every bracket.
pub fn analyze_cse_fenced(ir: &CategoryIr, fence: bool) -> RewritePlan {
    let mut plan = RewritePlan::new();
    let scc = scc_membership(ir);
    let fseq = func_seq(ir);
    let seq = obj_seq(ir);
    let mut epochs: SecondaryMap<FuncId, SecondaryMap<MorphismId, u32>> = SecondaryMap::new();
    let mut epoch = |o: ObjectId| -> Option<u32> {
        let ms: Vec<MorphismId> = match op_edge(ir, o) {
            Some(m) if is_view(ir, o) || matches!(ir.morphism(m)?.op, Operation::Proj { .. }) => {
                return None;
            }
            Some(m) => vec![m],
            None if is_pack(ir, o) => ir.in_edges(o).to_vec(),
            None => return None,
        };
        let f = ir.try_owner(o)?;
        if !epochs.contains_key(f) {
            epochs.insert(f, ir.clock_epoch(f));
        }
        ms.iter().filter_map(|&m| epochs[f].get(m).copied()).max()
    };

    // Pass-local value numbering: `merged[o]` = the surviving representative of
    // `o`; feeders are keyed through it (one hop — the representative is never
    // itself merged, first-wins).
    let mut merged: SecondaryMap<ObjectId, ObjectId> = SecondaryMap::new();
    let mut seen: BTreeMap<String, ObjectId> = BTreeMap::new();
    let (crep, arm) = value_scope(ir, &seq);
    let guard = guard_scope(ir, &seq, &scc);
    // An arm's unused lines (step 2b) stay its own: merged with a twin
    // elsewhere, the line would gain readers outside its arm.
    let lines: SecondaryMap<MorphismId, ()> = ir
        .funcs()
        .flat_map(|(f, _)| ir.arm_lines(f).into_iter().map(|(_, l)| l))
        .flat_map(|l| l.dead.into_iter().flatten())
        .map(|m| (m, ()))
        .collect();
    // So does an arm's work that may trap wherever it runs (`arm_traps`, the
    // stamp's postcondition): merged with its twin in the site's other arm
    // (the guard scope's shared key), it would run before the `Phi`. Asked
    // only where such a merge would happen — it needs the alone proof of
    // the function, and asking it of every function each round cost `llama`
    // 4% of its compile time.
    let mut traps: SecondaryMap<FuncId, SecondaryMap<MorphismId, ()>> = SecondaryMap::new();
    let mut trap_stamps = |x: ObjectId| -> BTreeSet<&[ArmKey]> {
        let ins = ir.in_edges(x);
        let Some(f) = ir
            .try_owner(x)
            .filter(|_| ins.iter().any(|&m| !ir.arm_at(m).is_empty()))
        else {
            return BTreeSet::new();
        };
        let kept = traps
            .entry(f)
            .expect("a live function")
            .or_insert_with(|| ir.arm_traps(f));
        ins.iter()
            .filter(|&&m| kept.contains_key(m))
            .map(|&m| ir.arm_at(m))
            .collect()
    };
    // Replay walks each function's `topo_order` (source position first), not
    // insertion order: a representative must be complete before every
    // consumer of the object it replaces. After `Inline` the two can
    // disagree (two identical callees inlined in the other order than their
    // source), so such a pair is not merged (a generated program: `h0`'s and
    // `h1`'s `x + y` in two ungated arms panicked replay).
    let mut tpos: SecondaryMap<MorphismId, u32> = SecondaryMap::new();
    let mut done: SecondaryMap<ObjectId, u32> = SecondaryMap::new();
    for (f, _) in ir.funcs() {
        for (i, m) in ir.topo_order(f).into_iter().enumerate() {
            tpos.insert(m, i as u32);
            let t = ir.morphism(m).expect("topo morphism").target;
            let d = done.get(t).copied().unwrap_or(0).max(i as u32);
            done.insert(t, d);
        }
    }
    let before_consumers = |rep: ObjectId, o: ObjectId| {
        let at = done.get(rep).copied().unwrap_or(0);
        ir.out_edges(o)
            .iter()
            .all(|&c| tpos.get(c).is_some_and(|&p| p > at))
    };

    for (o, obj) in ir.objects() {
        if obj.kind != ObjectKind::Temporary || scc.contains_key(o) {
            continue;
        }
        if ty_contains_token(&obj.ty) {
            continue; // I4: merging token producers could widen token out-degree.
        }
        if is_internal_pack(ir, o) {
            continue; // rebuilt by its consuming primitive; keying it is inert.
        }
        let consts = (!arm.contains_key(o) && is_view(ir, o)).then_some(&crep);
        let key = match cse_key(ir, &merged, &seq, &fseq, consts, o) {
            Some(k) => k,
            None => continue,
        };
        let key = match epoch(o).filter(|&e| fence && e > 0) {
            Some(e) => format!("{key}|clock{e}"),
            None => key,
        };
        let key = match guard.get(o) {
            Some(&(g, arm)) => format!("{key}|arm{g}.{arm}"),
            None => key,
        };
        // ADR-0053 step 2b: an arm's unused line merges only within the arm
        // it is written in (its stamp). Merged with a twin in the other arm,
        // one arm's line would read a value only the other fires. Every
        // writer counts, a pack's `Pair`s included: the guard scope gives
        // both arms of a site outside a loop one key, and two arms' `(e, e)`
        // packs (a helper call's arguments after `Inline`) merged there (the
        // second review of step 2b, `s3` / `s2b`).
        let stamps: BTreeSet<&[ArmKey]> = ir
            .in_edges(o)
            .iter()
            .filter(|&&m| lines.contains_key(m))
            .map(|&m| ir.arm_at(m))
            .collect();
        let key = match stamps.is_empty() {
            true => key,
            false => format!("{key}|in{stamps:?}"),
        };
        // Work that may trap merges with a twin only within its arm too: in
        // the shared guard scope, a pair whose trap stamps differ (one arm's
        // and the other's) keys apart; equal work in one arm still merges.
        let key = match seen.get(&key) {
            Some(&first) if matches!(guard.get(o), Some(&(_, 2))) => {
                let (mine, theirs) = (trap_stamps(o), trap_stamps(first));
                match mine == theirs {
                    true => key,
                    false => format!("{key}|trap{mine:?}"),
                }
            }
            _ => key,
        };
        match seen.get(&key) {
            Some(&first) if before_consumers(first, o) => {
                plan.alias.insert(o, first);
                merged.insert(o, first);
            }
            Some(_) => {}
            None => {
                seen.insert(key, o);
            }
        }
    }
    plan
}

/// ADR-0053 step 1 — each object's **guard scope**: the gated site whose
/// arm's own work writes it (`guard_plan`: the innermost owner, by its `Phi`'s
/// target), none for work every walk runs. A value merges only within its
/// scope: merged across, work every walk runs becomes an arm's (a dead
/// division the raw walk fires, merged with the same division a gated arm
/// computes, then fires only with the arm), or an arm's runs where its site's
/// condition picks another — the rewrite would change whether a trap fires.
/// Equal work in the two arms of one site merges where the site runs once
/// per walk of its scope (exactly one arm runs it either way); a site in a
/// loop body keys each arm apart (the scope is `(site, arm)`): merged, the
/// two arms' value is the body's no longer and runs once before the loop —
/// on a loop of no trips too (review of step 1, `cseloop2`). Equal work
/// outside every gated arm merges as before.
fn guard_scope(
    ir: &CategoryIr,
    seq: &SecondaryMap<ObjectId, u32>,
    scc: &SecondaryMap<ObjectId, ()>,
) -> SecondaryMap<ObjectId, (u32, u8)> {
    let mut out: SecondaryMap<ObjectId, (u32, u8)> = SecondaryMap::new();
    for (f, _) in ir.funcs() {
        for site in ir.guard_plan(f).into_iter().filter(GuardSite::gated) {
            let target = ir.morphism(site.phi).expect("phi").target;
            let phi = seq[target];
            let looped = scc.contains_key(target);
            for (k, arm) in [&site.on_true, &site.on_false].into_iter().enumerate() {
                let arm_key = if looped { k as u8 } else { 2 };
                for &m in &arm.own {
                    out.insert(ir.morphism(m).expect("own").target, (phi, arm_key));
                }
            }
        }
    }
    out
}

/// prefill-residency **value scope**: each `Constant` object's value class —
/// the first constant of its function with the same type and value (by
/// `objects()` order) — and the objects a guard arm computes alone (its own
/// work, `guard_plan`). An element view (`Index` of an array: its parent's
/// bytes, §sub-buffer alias) outside every arm keys a constant index by its
/// value: two views of one array at equal constant indices (an unrolled
/// layer's `model.layers[l]` in a prompt pass and in a decode step) are the
/// same bytes — one object, so one host view and one device copy, and every
/// projection of it merges by object after. Inside an arm it stays keyed by
/// object: merging there would make one arm's work another arm's (or the
/// straight line's) operand. (Every other op keeps P1's object keys: keying
/// all constants by value merges equal `iota`s and fills across the suite —
/// a broader rewrite with its own A/B.)
fn value_scope(
    ir: &CategoryIr,
    seq: &SecondaryMap<ObjectId, u32>,
) -> (SecondaryMap<ObjectId, u32>, SecondaryMap<ObjectId, ()>) {
    let mut first: BTreeMap<String, u32> = BTreeMap::new();
    let mut crep: SecondaryMap<ObjectId, u32> = SecondaryMap::new();
    for (o, obj) in ir.objects() {
        let (ObjectKind::Constant, Some(v)) = (obj.kind, &obj.value) else {
            continue;
        };
        let owner = ir.try_owner(o).map(|f| format!("{f:?}"));
        let key = format!("{owner:?}|{}|{v:?}", ty_label(&obj.ty));
        let rep = *first.entry(key).or_insert(seq[o]);
        crep.insert(o, rep);
    }
    let mut arm: SecondaryMap<ObjectId, ()> = SecondaryMap::new();
    for (f, _) in ir.funcs() {
        for site in ir.guard_plan(f) {
            for m in site.on_true.own.iter().chain(&site.on_false.own) {
                if let Some(x) = ir.morphism(*m) {
                    arm.insert(x.target, ());
                }
            }
        }
    }
    (crep, arm)
}

/// A deterministic value-number key for `o`: its op (functions by `funcs()`
/// order, not a `FuncId` bit pattern), its value feeders resolved through the
/// pass-local merge map (by `objects()` order) — a constant by its value
/// class where `consts` is given ([`value_scope`]) — and its result ty.
/// `None` for an object with no keyable recipe.
fn cse_key(
    ir: &CategoryIr,
    merged: &SecondaryMap<ObjectId, ObjectId>,
    seq: &SecondaryMap<ObjectId, u32>,
    fseq: &SecondaryMap<FuncId, u32>,
    consts: Option<&SecondaryMap<ObjectId, u32>>,
    o: ObjectId,
) -> Option<String> {
    let ty = ty_label(&ir.object(o)?.ty);
    let resolve = |f: ObjectId| -> String {
        let r = merged.get(f).copied().unwrap_or(f);
        match consts.and_then(|c| c.get(r)) {
            Some(k) => format!("k{k}"),
            None => format!("o{}", seq[r]),
        }
    };

    // A materialized product (pack): key by kind-ty + slot feeders.
    if is_pack(ir, o) {
        let feeders: Vec<String> = slot_feeders(ir, o).into_iter().map(resolve).collect();
        return Some(format!("pack|{ty}|{feeders:?}"));
    }
    // An op-defined temporary.
    let m = op_edge(ir, o)?;
    let morph = ir.morphism(m).expect("op");
    let feeders: Vec<String> = value_feeders(ir, morph.op, morph.source)
        .into_iter()
        .map(resolve)
        .collect();
    // ADR-0041 D1: a product's admitted set is part of its identity — a `tf32`
    // product and an f32 one over the same operands never merge.
    let p = ir.precision(m);
    let p = if p == mapal_ir::Precision::F32 {
        String::new()
    } else {
        format!("|{p:?}")
    };
    Some(format!("{}|{ty}|{feeders:?}{p}", op_tag(morph.op, fseq)))
}

/// A stable op tag: `Call`/`Map`/`Fold` encode the callee/body by `funcs()`
/// position; every other op by its `Debug` (payloads are plain scalars).
/// ADR-0027: the capture count is part of a Map/Fold's identity (`^k`); the
/// capture *objects* are keyed via `value_feeders` (the source product's slot
/// feeders), so maps differing only in their captures never share a key.
fn op_tag(op: Operation, fseq: &SecondaryMap<FuncId, u32>) -> String {
    match op {
        Operation::Call(g) => format!("Call{}", fseq[g]),
        Operation::Map { body, captures } => format!("Map{}^{}", fseq[body], captures),
        Operation::Fold { body, captures } => format!("Fold{}^{}", fseq[body], captures),
        other => format!("{other:?}"),
    }
}

/// The value operands of `op` whose source is `src`: the internal pack's slot
/// feeders for a packed-source op, else the single direct source.
fn value_feeders(ir: &CategoryIr, op: Operation, src: ObjectId) -> Vec<ObjectId> {
    if reads_packed_source(op) {
        slot_feeders(ir, src)
    } else {
        vec![src]
    }
}

// --- shared graph readers -------------------------------------------------

/// Per-object membership in any loop SCC (each function's SCCs disjoint by
/// ownership). Present ⇒ loop-carried.
fn scc_membership(ir: &CategoryIr) -> SecondaryMap<ObjectId, ()> {
    let mut set: SecondaryMap<ObjectId, ()> = SecondaryMap::new();
    for (f, _) in ir.funcs() {
        for lscc in ir.loop_structure(f) {
            for &o in &lscc.objects {
                set.insert(o, ());
            }
        }
    }
    set
}

/// Object → its `objects()` position (a stable id-independent sequence number).
fn obj_seq(ir: &CategoryIr) -> SecondaryMap<ObjectId, u32> {
    let mut m: SecondaryMap<ObjectId, u32> = SecondaryMap::new();
    for (i, (o, _)) in ir.objects().enumerate() {
        m.insert(o, i as u32);
    }
    m
}

/// Function → its `funcs()` position.
fn func_seq(ir: &CategoryIr) -> SecondaryMap<FuncId, u32> {
    let mut m: SecondaryMap<FuncId, u32> = SecondaryMap::new();
    for (i, (f, _)) in ir.funcs().enumerate() {
        m.insert(f, i as u32);
    }
    m
}

/// The single op-defining in-edge of `o` (its one non-`Pair`/`Output`/loop
/// in-edge), or `None`.
fn op_edge(ir: &CategoryIr, o: ObjectId) -> Option<MorphismId> {
    let ins = ir.in_edges(o);
    if ins.len() != 1 {
        return None;
    }
    let m = ins[0];
    match ir.morphism(m).expect("in").op {
        Operation::Pair { .. }
        | Operation::LoopEnter
        | Operation::LoopBack
        | Operation::LoopExit
        | Operation::Output => None,
        _ => Some(m),
    }
}

/// Whether `o` is an element view: made by an `Index` whose result is an
/// array or a record (a sub-buffer of its parent; a scalar element is a
/// load, keyed by object as before).
fn is_view(ir: &CategoryIr, o: ObjectId) -> bool {
    let Some(m) = op_edge(ir, o) else {
        return false;
    };
    ir.morphism(m).is_some_and(|x| x.op == Operation::Index)
        && ir
            .object(o)
            .is_some_and(|x| matches!(x.ty, Ty::Array { .. } | Ty::Struct { .. } | Ty::Tuple(_)))
}

/// Whether `o` is a pack-built product (≥1 in-edge, all `Pair`).
fn is_pack(ir: &CategoryIr, o: ObjectId) -> bool {
    let ins = ir.in_edges(o);
    !ins.is_empty()
        && ins
            .iter()
            .all(|&m| matches!(ir.morphism(m).expect("in").op, Operation::Pair { .. }))
}

/// Whether `o` is an internal pack (a product consumed only as one
/// packed-source primitive's source) — never materialized.
fn is_internal_pack(ir: &CategoryIr, o: ObjectId) -> bool {
    let outs = ir.out_edges(o);
    if outs.len() != 1 {
        return false;
    }
    let m = ir.morphism(outs[0]).expect("out");
    m.source == o && reads_packed_source(m.op)
}

/// Whether `op` reads its source as an internally-packed product (the builder
/// mints it atomically).
///
/// ADR-0027: a `Map`/`Fold` with `captures > 0` qualifies (the `(c₁…cₖ, …)`
/// source is minted by `map_captured`/`fold_captured`); k=0 keeps the
/// historical shapes. Keep in sync with `replay`'s copy — a pack replay treats
/// as internal must never become a CSE representative.
fn reads_packed_source(op: Operation) -> bool {
    use Operation::*;
    match op {
        Add
        | Sub
        | Mul
        | Div
        | Mod
        | Eq
        | Neq
        | Lt
        | Gt
        | Le
        | Ge
        | And
        | Or
        | Phi
        | Index
        | Zip
        | Update
        | Print { .. }
        | Read
        | LoopBack
        | LoopExit => true,
        Map { captures, .. } | Fold { captures, .. } => captures > 0,
        _ => false,
    }
}

/// Slot feeders of a product, in slot order.
fn slot_feeders(ir: &CategoryIr, product: ObjectId) -> Vec<ObjectId> {
    let mut v: Vec<(u32, ObjectId)> = ir
        .in_edges(product)
        .iter()
        .filter_map(|&m| {
            let mo = ir.morphism(m).expect("in");
            if let Operation::Pair { slot, .. } = mo.op {
                Some((slot, mo.source))
            } else {
                None
            }
        })
        .collect();
    v.sort_by_key(|(s, _)| *s);
    v.into_iter().map(|(_, s)| s).collect()
}
