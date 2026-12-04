//! ADR-0053 step 2: the IR admits a token `Phi` (I1) — a guard whose arms act.
//! Built with `FnBuilder`: prints, the clock and a file read in arms, nested
//! guards, a value match, guards in a loop body and its jump arm, a loop in
//! an arm, an effectful call (an outlined labeled loop's shape) in an arm.
//! Seal and validate agree (I4′, I3); `guard_plan` seeds each arm with its
//! token walk (G2), sets `effects` and gates the site; `path_plan` keeps an
//! acting site on the host spine (P1) and waits a gated checkpoint at its
//! `Phi` (P2); `fence_clocks` places a `Phi` after its arm's clock. In a loop
//! body an arm's inputs are computed in its `Phi`'s phase of the trip, and an
//! arm's input written after a clock its `Phi` precedes runs before it
//! (`phases.rs`, the step-2 review's second round).

use mapal_ir::{
    CategoryIr, FuncId, GuardSite, MorphismId, ObjectId, Operation, TaskKind, ty_contains_token,
    validate,
};

#[path = "token_phi/facts.rs"]
mod facts;
#[path = "token_phi/forks.rs"]
mod forks;
#[path = "token_phi/paths.rs"]
mod paths;
#[path = "token_phi/phase_shapes.rs"]
mod phase_shapes;
#[path = "token_phi/phases.rs"]
mod phases;
#[path = "token_phi/shapes.rs"]
mod shapes;

use shapes::*;

/// The morphisms of `f` with `op` matching, in topo order.
fn ops(ir: &CategoryIr, f: FuncId, pick: impl Fn(&Operation) -> bool) -> Vec<MorphismId> {
    ir.topo_order(f)
        .into_iter()
        .filter(|&m| pick(&ir.morphism(m).unwrap().op))
        .collect()
}

fn prints(ir: &CategoryIr, f: FuncId) -> Vec<MorphismId> {
    ops(ir, f, |op| matches!(op, Operation::Print { .. }))
}

/// The site of each token-bearing `Phi`.
fn token_sites(ir: &CategoryIr, f: FuncId) -> Vec<GuardSite> {
    ir.guard_plan(f)
        .into_iter()
        .filter(|s| {
            let t = ir.morphism(s.phi).unwrap().target;
            ty_contains_token(&ir.object(t).unwrap().ty)
        })
        .collect()
}

/// An arm's transitive work: its own list, the nested gated sites' (through
/// their `Phi`; an ungated one's arms are eager work), and the members of
/// the loops it owns (by SCC).
fn transitive(ir: &CategoryIr, f: FuncId, own: &[MorphismId]) -> Vec<MorphismId> {
    let sites: Vec<GuardSite> = ir.guard_plan(f).into_iter().filter(|s| s.gated()).collect();
    let loops = ir.loop_structure(f);
    let mut out: Vec<MorphismId> = Vec::new();
    let mut stack: Vec<MorphismId> = own.to_vec();
    while let Some(m) = stack.pop() {
        if out.contains(&m) {
            continue;
        }
        out.push(m);
        if let Some(s) = sites.iter().find(|s| s.phi == m) {
            stack.extend(s.on_true.own.iter().chain(&s.on_false.own));
        }
        let morph = ir.morphism(m).unwrap();
        if morph.op == Operation::LoopEnter
            && let Some(scc) = loops.iter().find(|l| l.merges.contains(&morph.target))
        {
            for (mm, x) in ir.morphisms() {
                if ir.owner(x.source) == f
                    && (scc.objects.contains(&x.source) || scc.objects.contains(&x.target))
                {
                    stack.push(mm);
                }
            }
        }
    }
    out
}

/// Seal (done by the shape) and validate agree: no violation.
fn clean(ir: &CategoryIr) {
    let v = validate(ir);
    assert!(v.is_empty(), "validate: {v:?}");
}

/// The object a morphism writes.
fn target(ir: &CategoryIr, m: MorphismId) -> ObjectId {
    ir.morphism(m).unwrap().target
}

/// Every task's members.
fn task_members(ir: &CategoryIr, f: FuncId) -> Vec<MorphismId> {
    let mut out = Vec::new();
    for t in ir.path_plan(f).tasks {
        match t.kind {
            TaskKind::Seq { morphisms } => out.extend(morphisms),
            TaskKind::Split { site, .. } => out.push(site),
        }
    }
    out
}
