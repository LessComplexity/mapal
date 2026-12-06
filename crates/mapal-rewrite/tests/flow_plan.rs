//! `flow_plan` — the dataflow of a function as a placement reads it
//! (`docs/components/place/ARCHITECTURE.md` §5; `openspec/changes/ir-map-bridge`
//! part I): the invariants on every program of every generator family, raw and
//! rewritten; that every dependence the IR has is a dependence of the plan
//! (checked against a graph walk that shares no code with the fact); and
//! hand-written programs with their expected plans.

#[path = "flow_plan/families.rs"]
mod families;
#[path = "flow_plan/hand.rs"]
mod hand;
mod testgen;

use families::{Item, families};

use std::collections::BTreeMap;

use mapal_ir::{
    CategoryIr, FlowKind, FlowPlan, FuncId, MorphismId, ObjectId, Operation, ty_contains_token,
};

fn lower(src: &str) -> CategoryIr {
    let po = mapal_syntax::parse(src);
    assert!(po.diagnostics.is_empty(), "{:?}\n{src}", po.diagnostics);
    mapal_lower::lower(src, &po.program).unwrap_or_else(|d| panic!("{d:?}\n{src}"))
}

fn rewritten(src: &str) -> CategoryIr {
    mapal_rewrite::rewrite(lower(src)).ir
}

// ---------------------------------------------------------------------------
// The independent oracle: what the IR orders after what, by a graph walk.
// ---------------------------------------------------------------------------

fn is_view(op: Operation) -> bool {
    matches!(op, Operation::Pair { .. } | Operation::Proj { .. })
}

/// A scalar literal, or a product of literals.
fn literal(ir: &CategoryIr, o: ObjectId) -> bool {
    let ob = ir.object(o).unwrap();
    if matches!(ob.ty, mapal_ir::Ty::Array { .. }) {
        return false;
    }
    ob.kind == mapal_ir::ObjectKind::Constant
        || (pair_assembled(ir, o)
            && ir
                .in_edges(o)
                .iter()
                .all(|&e| literal(ir, ir.morphism(e).unwrap().source)))
}

/// A `Pair` that packs an element of an array (not of a product), and whether
/// it is the step that makes the array: the first, with a non-literal element.
fn pack_step(ir: &CategoryIr, m: MorphismId) -> Option<bool> {
    let mo = ir.morphism(m).unwrap();
    if !matches!(mo.op, Operation::Pair { .. }) {
        return None;
    }
    if !matches!(ir.object(mo.target).unwrap().ty, mapal_ir::Ty::Array { .. }) {
        return None;
    }
    let ins = ir.in_edges(mo.target);
    let runtime = ins
        .iter()
        .any(|&e| !literal(ir, ir.morphism(e).unwrap().source));
    Some(ins[0] == m && runtime)
}

fn is_routing(op: Operation) -> bool {
    matches!(
        op,
        Operation::LoopEnter | Operation::LoopBack | Operation::LoopExit
    )
}

fn pair_assembled(ir: &CategoryIr, o: ObjectId) -> bool {
    let ins = ir.in_edges(o);
    !matches!(ir.object(o).unwrap().ty, mapal_ir::Ty::Array { .. })
        && !ins.is_empty()
        && ins
            .iter()
            .all(|&m| matches!(ir.morphism(m).unwrap().op, Operation::Pair { .. }))
}

/// The morphisms that make the bytes `o` stands for: through `Pair`, the
/// slot a `Proj` takes (the whole object when it was not assembled by `Pair`s),
/// a loop's `LoopEnter` and `LoopExit` (a loop's reader follows its members,
/// a member's read of the state follows the init); never a `LoopBack`.
fn makers(ir: &CategoryIr, o: ObjectId, out: &mut Vec<MorphismId>, seen: &mut Vec<ObjectId>) {
    if seen.contains(&o) {
        return;
    }
    seen.push(o);
    for &m in ir.in_edges(o) {
        let mo = ir.morphism(m).unwrap();
        if let Some(is_step) = pack_step(ir, m) {
            // An array packed from its elements is one step (the first edge),
            // or an input.
            if is_step && !out.contains(&m) {
                out.push(m);
            }
            continue;
        }
        match mo.op {
            Operation::Pair { .. } | Operation::LoopEnter | Operation::LoopExit => {
                makers(ir, mo.source, out, seen)
            }
            Operation::LoopBack => {}
            Operation::Proj { index } => {
                let slot = ir.in_edges(mo.source).iter().find_map(|&p| {
                    let po = ir.morphism(p).unwrap();
                    matches!(po.op, Operation::Pair { slot, .. } if slot == index)
                        .then_some(po.source)
                });
                match slot {
                    Some(s) if pair_assembled(ir, mo.source) => makers(ir, s, out, seen),
                    _ => makers(ir, mo.source, out, seen),
                }
            }
            _ => out.push(m),
        }
    }
}

/// The conditions each morphism waits for (`guard_plan`): a gated site's
/// condition for every morphism of its arms, and for the work of every site
/// whose `Phi` one of its arms fires, transitively.
fn gate_conds(ir: &CategoryIr, f: FuncId) -> BTreeMap<MorphismId, Vec<ObjectId>> {
    let sites = ir.guard_plan(f);
    let arms = |s: &mapal_ir::GuardSite| -> Vec<MorphismId> {
        s.on_true
            .own
            .iter()
            .chain(&s.on_false.own)
            .copied()
            .collect()
    };
    let mut out: BTreeMap<MorphismId, Vec<ObjectId>> = BTreeMap::new();
    for s in sites.iter().filter(|s| s.gated()) {
        let mut fired = arms(s);
        let mut i = 0;
        while i < fired.len() {
            let m = fired[i];
            i += 1;
            for t in &sites {
                if t.phi == m {
                    fired.extend(arms(t));
                }
            }
        }
        for m in fired {
            // A packed array's step is its first `Pair`.
            let mo = ir.morphism(m).unwrap();
            let m = match pack_step(ir, m) {
                Some(_) => ir.in_edges(mo.target)[0],
                None => m,
            };
            out.entry(m).or_default().push(s.cond);
        }
    }
    out
}

/// The step path of every located morphism: the step index in the plan, then,
/// inside a loop step, the step index in its body, and so on.
fn locate(plan: &FlowPlan, prefix: &mut Vec<usize>, out: &mut BTreeMap<MorphismId, Vec<usize>>) {
    for (i, s) in plan.steps.iter().enumerate() {
        prefix.push(i);
        match s.kind {
            FlowKind::Morphism(m) => {
                let was = out.insert(m, prefix.clone());
                assert!(was.is_none(), "{m:?} is two steps");
            }
            FlowKind::Loop(l) => locate(&plan.loops[l].body, prefix, out),
        }
        prefix.pop();
    }
}

fn plan_at<'a>(plan: &'a FlowPlan, path: &[usize]) -> &'a FlowPlan {
    let mut p = plan;
    for &i in path {
        match p.steps[i].kind {
            FlowKind::Loop(l) => p = &p.loops[l].body,
            FlowKind::Morphism(_) => panic!("a path through a morphism step"),
        }
    }
    p
}

/// Whether step `b` is ordered after step `a` of `plan`: it reads, through
/// any chain of steps, what `a` writes.
fn ordered_after(plan: &FlowPlan, a: usize, b: usize) -> bool {
    let mut seen = vec![false; plan.steps.len()];
    let mut stack = vec![b];
    while let Some(x) = stack.pop() {
        for &v in &plan.steps[x].reads {
            for (w, s) in plan.steps.iter().enumerate() {
                if s.writes.contains(&v) {
                    if w == a {
                        return true;
                    }
                    if !seen[w] {
                        seen[w] = true;
                        stack.push(w);
                    }
                }
            }
        }
    }
    false
}

fn vname(ir: &CategoryIr, o: ObjectId) -> String {
    let ob = ir.object(o).unwrap();
    let n = ob.name.clone().unwrap_or_default();
    format!("{n}{}", &format!("{o:?}")[9..])
}

/// The function's morphisms as text (a debugging aid for a failing program).
fn dump_ir(ir: &CategoryIr, f: FuncId) -> String {
    let mut out = String::new();
    for (id, m) in ir
        .morphisms()
        .filter(|(_, m)| ir.try_owner(m.target) == Some(f))
    {
        out.push_str(&format!(
            "{id:?} {:?}: {} -> {}\n",
            m.op,
            vname(ir, m.source),
            vname(ir, m.target)
        ));
    }
    out
}

/// The plan as text: one line a step, loops indented.
fn describe(ir: &CategoryIr, p: &FlowPlan, ind: usize, out: &mut String) {
    let pad = " ".repeat(ind);
    let names = |v: &[usize]| {
        v.iter()
            .map(|&i| format!("{}[{}]", vname(ir, p.values[i].object), p.values[i].bytes))
            .collect::<Vec<_>>()
            .join(", ")
    };
    for (i, s) in p.steps.iter().enumerate() {
        let what = match s.kind {
            FlowKind::Morphism(m) => format!("{:?} {m:?}", ir.morphism(m).unwrap().op),
            FlowKind::Loop(l) => format!("loop {l}"),
        };
        out.push_str(&format!(
            "{pad}{i}: {what} reads ({}) writes ({}) work {}\n",
            names(&s.reads),
            names(&s.writes),
            s.work
        ));
        if let FlowKind::Loop(l) = s.kind {
            let lf = &p.loops[l];
            let c: Vec<String> = lf
                .carried
                .iter()
                .map(|&(b, n)| {
                    format!(
                        "{} -> {}",
                        vname(ir, lf.body.values[b].object),
                        vname(ir, lf.body.values[n].object)
                    )
                })
                .collect();
            out.push_str(&format!(
                "{pad}  trips {:?} carried [{}]\n",
                lf.trips,
                c.join("; ")
            ));
            describe(ir, &lf.body, ind + 4, out);
        }
    }
}

/// What one function's plan showed.
#[derive(Default, Clone, Copy)]
struct Seen {
    funcs: usize,
    steps: usize,
    loops: usize,
    nested: usize,
    carried: usize,
    counted: usize,
    token_steps: usize,
    calls: usize,
    deps: usize,
    flattened: usize,
    nested_calls: usize,
    /// Gates not drawn: a condition made in a loop the step is not in.
    ungated: usize,
    /// Dependences on a gated arm's condition checked.
    gate_deps: usize,
}

impl std::ops::AddAssign for Seen {
    fn add_assign(&mut self, o: Seen) {
        self.funcs += o.funcs;
        self.steps += o.steps;
        self.loops += o.loops;
        self.nested += o.nested;
        self.carried += o.carried;
        self.counted += o.counted;
        self.token_steps += o.token_steps;
        self.calls += o.calls;
        self.deps += o.deps;
        self.flattened += o.flattened;
        self.nested_calls += o.nested_calls;
        self.ungated += o.ungated;
        self.gate_deps += o.gate_deps;
    }
}

/// Every claim of the fact about `f`.
fn check_function(ir: &CategoryIr, f: FuncId, what: &str) -> Seen {
    let plan = ir.flow_plan(f);
    assert_eq!(plan, ir.flow_plan(f), "{what}: stored once");
    check_plan(ir, f, &plan, what)
}

/// [`check_function`] on a given plan (the mutation tests hand it a broken one).
fn check_plan(ir: &CategoryIr, f: FuncId, plan: &FlowPlan, what: &str) -> Seen {
    let name = &ir.func(f).unwrap().name;
    let ctx = format!("{what}: function {name}");
    plan.check().unwrap_or_else(|e| panic!("{ctx}: {e}"));
    let mut seen = Seen {
        funcs: 1,
        ..Seen::default()
    };

    // Values: not views, of this function, once each.
    let mut objs: Vec<ObjectId> = Vec::new();
    let mut values: Vec<&FlowPlan> = vec![plan];
    let mut i = 0;
    while i < values.len() {
        let p = values[i];
        i += 1;
        for v in &p.values {
            assert_eq!(ir.try_owner(v.object), Some(f), "{ctx}: foreign value");
            assert!(
                !pair_assembled(ir, v.object),
                "{ctx}: a product is a value ({:?})",
                v.object
            );
            objs.push(v.object);
        }
        let mut seen_here: Vec<ObjectId> = p.values.iter().map(|v| v.object).collect();
        seen_here.sort();
        let n = seen_here.len();
        seen_here.dedup();
        assert_eq!(n, seen_here.len(), "{ctx}: a value listed twice");
        values.extend(p.loops.iter().map(|l| &l.body));
    }

    // Steps: every morphism that makes bytes is exactly one step; no view is.
    let mut at = BTreeMap::new();
    locate(plan, &mut Vec::new(), &mut at);
    let ours: Vec<MorphismId> = ir
        .morphisms()
        .filter(|(_, m)| ir.try_owner(m.target) == Some(f))
        .map(|(id, _)| id)
        .collect();
    let canonical: Vec<ObjectId> = plan
        .all_loops()
        .iter()
        .filter(|(_, l)| ir.loop_plan(f, l.merge).is_some())
        .map(|(_, l)| l.merge)
        .collect();
    let mut routing_steps = 0;
    for &m in &ours {
        let op = ir.morphism(m).unwrap().op;
        let located = at.contains_key(&m);
        if let Some(is_step) = pack_step(ir, m) {
            assert_eq!(located, is_step, "{ctx}: {m:?} packs an array element");
        } else if is_view(op) {
            assert!(!located, "{ctx}: a view is a step ({op:?})");
        } else if is_routing(op) {
            routing_steps += usize::from(located);
        } else {
            assert!(located, "{ctx}: {m:?} ({op:?}) is no step");
        }
    }
    for &m in at.keys() {
        assert_eq!(ir.try_owner(ir.morphism(m).unwrap().target), Some(f));
    }
    seen.steps = at.len();
    let flat = plan.all_loops().len() - canonical.len();
    if routing_steps > 0 {
        assert!(
            flat > 0,
            "{ctx}: a loop's routing is a step of a canonical loop"
        );
    }
    seen.flattened = flat;

    // Loops: one step each outside, the SCCs of the function.
    let sccs = ir.loop_structure(f).len();
    assert_eq!(plan.loops.len(), sccs, "{ctx}: one loop step per loop SCC");
    for (depth, l) in plan.all_loops() {
        seen.loops += 1;
        seen.nested += usize::from(depth > 0);
        seen.carried += usize::from(!l.carried.is_empty());
        seen.counted += usize::from(l.trips.is_some());
    }
    // A nested loop that stands as a function: a call in a body, its callee's
    // plan a loop.
    for (_, l) in plan.all_loops() {
        for s in &l.body.steps {
            if let FlowKind::Morphism(m) = s.kind
                && let Operation::Call(g) = ir.morphism(m).unwrap().op
                && !ir.flow_plan(g).loops.is_empty()
            {
                seen.nested_calls += 1;
            }
        }
    }
    for &m in at.keys() {
        if let Operation::Call(_) = ir.morphism(m).unwrap().op {
            seen.calls += 1;
        }
        if ty_contains_token(&ir.object(ir.morphism(m).unwrap().target).unwrap().ty) {
            seen.token_steps += 1;
        }
    }

    // Every dependence of the IR is a dependence of the plan: what a step's
    // source is made of, and the condition of every gated arm it fires in —
    // except a condition made in a loop the step is not in (an arm in a loop
    // body owning total work written outside the loop: that work stays where
    // it is written).
    let gates = gate_conds(ir, f);
    for (&m2, p2) in &at {
        let mut ms = Vec::new();
        makers(
            ir,
            ir.morphism(m2).unwrap().source,
            &mut ms,
            &mut Vec::new(),
        );
        let data = ms.len();
        for &cond in gates.get(&m2).into_iter().flatten() {
            makers(ir, cond, &mut ms, &mut Vec::new());
        }
        for (i, m1) in ms.into_iter().enumerate() {
            if m1 == m2 {
                continue;
            }
            let Some(p1) = at.get(&m1) else {
                panic!("{ctx}: a maker {m1:?} is no step");
            };
            let c = p1.iter().zip(p2).take_while(|(a, b)| a == b).count();
            assert!(c < p1.len().min(p2.len()), "{ctx}: nested paths");
            if i >= data && p1.len() > c + 1 {
                seen.ungated += 1;
                continue;
            }
            let sub = plan_at(plan, &p1[..c]);
            let (a, b) = (p1[c], p2[c]);
            let mut d = String::new();
            describe(ir, plan, 0, &mut d);
            if std::env::var("FLOW_DUMP_IR").is_ok() {
                d.push_str(&dump_ir(ir, f));
            }
            assert!(
                a < b && ordered_after(sub, a, b),
                "{d}\n{ctx}: {m2:?} ({:?}) reads what {m1:?} ({:?}) makes, and the plan does not order it after (steps {a} and {b} at depth {c})",
                ir.morphism(m2).unwrap().op,
                ir.morphism(m1).unwrap().op,
            );
            seen.deps += 1;
            seen.gate_deps += usize::from(i >= data);
        }
    }

    // The clock epoch of a step is its morphism's, a reader's is not before its
    // writer's, and the steps are in `topo_order` wherever the plan is not forced
    // to leave it: a gated arm's work waits for its condition, which
    // `topo_order` may list after it (the arm's work runs in the branch).
    check_epochs(ir, f, plan, &ctx);
    let order = ir.topo_order(f);
    let top_pos: Vec<usize> = plan
        .steps
        .iter()
        .filter_map(|s| match s.kind {
            FlowKind::Morphism(m) if gates.contains_key(&m) => None,
            FlowKind::Morphism(m) => {
                // A packed array is in the order at its last `Pair`.
                let mo = ir.morphism(m).unwrap();
                let at = |x: MorphismId| order.iter().position(|&y| y == x);
                match mo.op {
                    Operation::Pair { .. } => {
                        ir.in_edges(mo.target).iter().filter_map(|&e| at(e)).max()
                    }
                    _ => at(m),
                }
            }
            FlowKind::Loop(_) => None,
        })
        .collect();
    if !top_pos.windows(2).all(|w| w[0] < w[1]) {
        let mut d = String::new();
        describe(ir, plan, 0, &mut d);
        panic!("{d}\n{ctx}: the steps are not in topo_order: {top_pos:?}");
    }

    // access_plan: the objects it reads and writes that are values here.
    let ap = ir.access_plan(f);
    let rp = ir.residence_plan(f);
    check_against_access(ir, plan, &ap, &rp, &ctx);
    seen
}

/// `access_plan` sees through a packed array (`byte_sources` follows its
/// `Pair`s: a reader reads the elements); the plan has the array a value made
/// by one step. A value `i` the access fact names is covered when a packed
/// array the step reads is made from it.
fn through_packs(ir: &CategoryIr, plan: &FlowPlan, got: &[usize], i: usize) -> bool {
    got.iter().any(|&v| {
        plan.steps.iter().any(|s| {
            matches!(s.kind, FlowKind::Morphism(m) if pack_step(ir, m) == Some(true))
                && s.writes.contains(&v)
                && (s.reads.contains(&i) || through_packs(ir, plan, &s.reads, i))
        })
    })
}

fn check_against_access(
    ir: &CategoryIr,
    plan: &FlowPlan,
    ap: &mapal_ir::AccessPlan,
    rp: &mapal_ir::ResidencePlan,
    ctx: &str,
) {
    for v in &plan.values {
        let b = rp.bytes(v.object);
        if b > 0 {
            assert_eq!(
                v.bytes, b,
                "{ctx}: bytes of {:?} (residence_plan)",
                v.object
            );
        }
    }
    for s in &plan.steps {
        match s.kind {
            FlowKind::Morphism(m) => {
                for (objs, got) in [(ap.reads(m), &s.reads), (ap.writes(m), &s.writes)] {
                    for &o in objs {
                        if let Some(i) = plan.values.iter().position(|v| v.object == o) {
                            assert!(
                                got.contains(&i) || through_packs(ir, plan, got, i),
                                "{ctx}: access_plan has {o:?} for {m:?}, the step does not"
                            );
                        }
                    }
                }
            }
            FlowKind::Loop(l) => check_against_access(ir, &plan.loops[l].body, ap, rp, ctx),
        }
    }
}

fn check_epochs(ir: &CategoryIr, f: FuncId, plan: &FlowPlan, ctx: &str) {
    let ep = ir.clock_epoch(f);
    for (i, s) in plan.steps.iter().enumerate() {
        if let FlowKind::Morphism(m) = s.kind {
            // An array packed from its elements is complete at its last `Pair`.
            let last = match ir.morphism(m).unwrap().op {
                Operation::Pair { .. } => ir
                    .in_edges(ir.morphism(m).unwrap().target)
                    .iter()
                    .map(|&e| ep[e])
                    .max()
                    .unwrap(),
                _ => ep[m],
            };
            assert_eq!(s.epoch, last, "{ctx}: epoch of {m:?}");
        }
        for &v in &s.reads {
            if let Some(w) = writer_of(plan, v) {
                assert!(
                    plan.steps[w].epoch <= s.epoch,
                    "{ctx}: step {i} (epoch {}) reads what step {w} (epoch {}) writes",
                    s.epoch,
                    plan.steps[w].epoch
                );
            }
        }
        if let FlowKind::Loop(l) = s.kind {
            check_epochs_body(&plan.loops[l].body, ctx);
        }
    }
}

fn check_epochs_body(body: &FlowPlan, ctx: &str) {
    for s in &body.steps {
        for &v in &s.reads {
            if let Some(w) = writer_of(body, v) {
                assert!(
                    body.steps[w].epoch <= s.epoch,
                    "{ctx}: epochs in a loop body"
                );
            }
        }
    }
}

fn writer_of(plan: &FlowPlan, v: usize) -> Option<usize> {
    plan.steps.iter().position(|s| s.writes.contains(&v))
}

fn check_ir(ir: &CategoryIr, what: &str) -> Seen {
    let mut s = Seen::default();
    for (f, _) in ir.funcs() {
        s += check_function(ir, f, what);
    }
    s
}

// ---------------------------------------------------------------------------
// Every generator family.
// ---------------------------------------------------------------------------

#[test]
fn every_family_raw_and_rewritten() {
    let fams = families();
    let mut total = Seen::default();
    let mut lines = Vec::new();
    for (name, items) in &fams {
        assert!(!items.is_empty(), "{name}: no programs");
        let per: Vec<Seen> = testgen::par_check(items, |i, item| {
            let run = || {
                let (raw, rew) = match item {
                    Item::Src(s) => (lower(s), rewritten(s)),
                    Item::Built(b) => (b(), mapal_rewrite::rewrite(b()).ir),
                };
                let mut s = check_ir(&raw, &format!("{name} #{i} raw"));
                s += check_ir(&rew, &format!("{name} #{i} rewritten"));
                s
            };
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)).unwrap_or_else(|e| {
                eprintln!("family {name}, program #{i}");
                std::panic::resume_unwind(e)
            })
        });
        let mut fam = Seen::default();
        for s in per {
            fam += s;
        }
        lines.push(format!(
            "{name:18} programs {:3} funcs {:4} steps {:5} loops {:3} nested {:2}+{:2} flat {:2} carried {:3} counted {:3} calls {:4} tokens {:4} deps {:6}",
            items.len(),
            fam.funcs,
            fam.steps,
            fam.loops,
            fam.nested,
            fam.nested_calls,
            fam.flattened,
            fam.carried,
            fam.counted,
            fam.calls,
            fam.token_steps,
            fam.deps
        ));
        total += fam;
    }
    eprintln!("{}", lines.join("\n"));
    eprintln!(
        "total: {} families, {} functions, {} steps, {} loops ({} nested, {} calls of a looping function in a body, {} flattened, {} carrying, {} counted), {} calls, {} token steps, {} dependences checked ({} on a gated arm's condition, {} gates across a loop not drawn)",
        fams.len(),
        total.funcs,
        total.steps,
        total.loops,
        total.nested,
        total.nested_calls,
        total.flattened,
        total.carried,
        total.counted,
        total.calls,
        total.token_steps,
        total.deps,
        total.gate_deps,
        total.ungated
    );
    assert!(total.steps > 0 && total.deps > 0);
    assert!(total.gate_deps > 0, "no gated arm seen");
    assert!(total.loops > 0, "no loop seen");
    assert!(total.carried > 0, "no loop carries state");
    assert!(total.counted > 0, "no counted loop");
    assert!(total.calls > 0, "no call");
    assert!(total.token_steps > 0, "no effect");
    assert!(
        total.nested_calls > 0,
        "no nested loop (a looping callee in a body) seen"
    );
}

/// Every program of `examples/` and of the committed algorithm snapshot
/// (`benches/algorithms/`, read only), raw and rewritten. A file the front end
/// refuses (the generics sketch `examples/vector.mapal` says so itself) is
/// counted, not hidden.
#[test]
fn examples_and_committed_algorithms() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
    let mut files: Vec<std::path::PathBuf> = Vec::new();
    for dir in ["examples", "benches/algorithms"] {
        for e in std::fs::read_dir(format!("{root}/{dir}")).unwrap() {
            let p = e.unwrap().path();
            if p.extension().is_some_and(|x| x == "mapal") {
                files.push(p);
            }
        }
    }
    files.sort();
    let results = testgen::par_check(&files, |_, path| {
        let src = std::fs::read_to_string(path).unwrap();
        let po = mapal_syntax::parse(&src);
        if !po.diagnostics.is_empty() {
            return None;
        }
        let Ok(raw) = mapal_lower::lower(&src, &po.program) else {
            return None;
        };
        let t = std::time::Instant::now();
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let mut s = check_ir(&raw, &format!("{name} raw"));
        let rew = mapal_rewrite::rewrite(lower(&src)).ir;
        s += check_ir(&rew, &format!("{name} rewritten"));
        Some((name, s, t.elapsed()))
    });
    let (mut ok, mut refused) = (0, Vec::new());
    let mut total = Seen::default();
    let mut slowest = (String::new(), std::time::Duration::ZERO);
    for (path, r) in files.iter().zip(results) {
        match r {
            Some((name, s, t)) => {
                ok += 1;
                total += s;
                if t > slowest.1 {
                    slowest = (name, t);
                }
            }
            None => refused.push(path.file_name().unwrap().to_string_lossy().into_owned()),
        }
    }
    eprintln!(
        "{ok} programs of examples/ and benches/algorithms (raw and rewritten): {} functions, {} steps, {} loops, {} calls, {} dependences; front end refused {} ({refused:?}); slowest {} {:?}",
        total.funcs,
        total.steps,
        total.loops,
        total.calls,
        total.deps,
        refused.len(),
        slowest.0,
        slowest.1
    );
    assert!(ok > 100 && total.loops > 10 && total.deps > 1000);
    assert!(refused.len() < 5, "{refused:?}");
}
