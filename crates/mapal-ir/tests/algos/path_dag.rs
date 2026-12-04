//! `path_plan`'s task graph is a DAG (`algo/path_dag.rs`): the two shapes
//! that closed a dependency cycle (llama_tiny_readable's RMSNorm, a clock
//! bracket around an inlined callee), each stated with an acyclicity check of
//! its own — not the fact's assertion, so it holds the same on every build.

use super::*;

/// A map body `(k, e) → e + k`.
fn add_capture_body(b: &mut IrBuilder) -> mapal_ir::FuncId {
    let body = b
        .declare(
            FuncKind::MapBody,
            "add_k",
            Ty::Tuple(vec![Ty::i32(), Ty::i32()]),
            Ty::i32(),
            L,
        )
        .unwrap();
    {
        let mut fb = b.build_fn(body).unwrap();
        let input = fb.input();
        let k = fb.proj(input, 0, Dest::Fresh(None), L).unwrap();
        let e = fb.proj(input, 1, Dest::Fresh(None), L).unwrap();
        fb.binop(Operation::Add, e, k, Dest::Ret { slot: None }, L)
            .unwrap();
        fb.finish().unwrap();
    }
    body
}

/// RMSNorm's shape, the llama_tiny_readable cycle: `x` is made by one scalar
/// morphism (the `Proj` of an input field) and read by the `Pair` building a
/// fold's input and by the `Pair` building a later map's captures, whose
/// other slot is computed from the fold's result. One undirected component
/// held all of it — before the fold (its input) and after it (the map's
/// captures): the plan was cyclic and the backend ran the program
/// sequentially.
fn fanout_glue_fixture() -> (mapal_ir::CategoryIr, mapal_ir::FuncId) {
    let mut b = IrBuilder::new();
    let sum = add_fold_body(&mut b);
    let add_k = add_capture_body(&mut b);
    let f = b
        .declare(
            FuncKind::Named,
            "norm",
            Ty::Tuple(vec![i32_arr(8), Ty::i32()]),
            i32_arr(8),
            L,
        )
        .unwrap();
    {
        let mut fb = b.build_fn(f).unwrap();
        let input = fb.input();
        let x = fb.proj(input, 0, Dest::Fresh(None), L).unwrap();
        let bias = fb.proj(input, 1, Dest::Fresh(None), L).unwrap();
        let fold_in = fb.pack(&[bias, x], Dest::Fresh(None), L).unwrap();
        let total = fb.fold(sum, fold_in, Dest::Fresh(None), L).unwrap();
        let k = fb
            .binop(Operation::Add, total, bias, Dest::Fresh(None), L)
            .unwrap();
        fb.map_captured(add_k, &[k], x, Dest::Ret { slot: None }, L)
            .unwrap();
        fb.finish().unwrap();
    }
    let ir = b.seal(f).unwrap();
    assert!(validate(&ir).is_empty(), "{:?}", validate(&ir));
    (ir, f)
}

#[test]
fn path_fanout_glue_is_cut_by_stage() {
    let (ir, f) = fanout_glue_fixture();
    let plan = ir.path_plan(f);
    assert_acyclic(&plan);
    assert_eq!(plan.repair.split, 1, "one component cut: {:?}", plan.repair);
    assert!(plan.repair.merged.is_empty(), "{:?}", plan.repair);
    let fold = task_for(
        &plan,
        func_ops(&ir, f, |op| matches!(op, Operation::Fold { .. }))[0],
    );
    let map = task_for(
        &plan,
        func_ops(&ir, f, |op| matches!(op, Operation::Map { .. }))[0],
    );
    // The map keeps its element-range split (the cut, not a merge, removed
    // the cycle) and runs after the fold, through the glue that reads it.
    assert!(matches!(plan.tasks[map].kind, TaskKind::Split { .. }));
    let after = |t: usize, before: usize| {
        let mut stack = plan.tasks[t].deps.clone();
        let mut seen = vec![false; plan.tasks.len()];
        while let Some(d) = stack.pop() {
            if d == before {
                return true;
            }
            if !std::mem::replace(&mut seen[d], true) {
                stack.extend(plan.tasks[d].deps.iter().copied());
            }
        }
        false
    };
    assert!(after(map, fold), "{:?}", plan.tasks);
    // The fold's input glue and the map's capture glue are two tasks: the
    // first before the fold, the second after it.
    let pairs = func_ops(&ir, f, |op| matches!(op, Operation::Pair { .. }));
    let glue: Vec<usize> = pairs.iter().map(|&m| task_for(&plan, m)).collect();
    assert!(glue.iter().any(|&t| after(fold, t)), "{glue:?}");
    assert!(glue.iter().any(|&t| after(t, fold)), "{glue:?}");
    // Every rank is set (a task off the task order kept rank 0 before).
    assert!(plan.tasks.iter().all(|t| t.rank > 0), "{:?}", plan.tasks);
}

/// A clock bracket around work whose source position is above the bracket —
/// an inlined callee keeps the callee's positions: `z` is written at line 0
/// but reads `y`, written after `t0`. Fenced by source position, `t0` waited
/// for `z`, `z` for `y` and `y` for `t0`: a cycle. `topo_order` puts `z`
/// after `t0` (`fence_clocks`: dataflow before position), and the fence
/// follows it.
fn inlined_bracket_fixture() -> (mapal_ir::CategoryIr, mapal_ir::FuncId) {
    let at = |line: u32| SourceLoc {
        start: line * 10,
        end: line * 10 + 9,
    };
    let mut b = IrBuilder::new();
    let body = identity_map_body(&mut b);
    let f = b
        .declare(FuncKind::Named, "bracket", Ty::IoToken, Ty::IoToken, at(1))
        .unwrap();
    {
        let mut fb = b.build_fn(f).unwrap();
        let token = fb.input();
        let eight = fb.constant(Value::I32(8), at(2)).unwrap();
        let data = fb.iota(eight, Dest::Fresh(None), at(2)).unwrap();
        let start = fb.time_ms(token, at(3)).unwrap();
        let token = fb.proj(start, 0, Dest::Fresh(None), at(3)).unwrap();
        let t0 = fb.proj(start, 1, Dest::Fresh(None), at(3)).unwrap();
        let y = fb.map(body, data, Dest::Fresh(None), at(4)).unwrap();
        // The callee's line: above `main`.
        let z = fb.map(body, y, Dest::Fresh(None), at(0)).unwrap();
        let stop = fb.time_ms(token, at(5)).unwrap();
        let token = fb.proj(stop, 0, Dest::Fresh(None), at(5)).unwrap();
        let t1 = fb.proj(stop, 1, Dest::Fresh(None), at(5)).unwrap();
        let elapsed = fb
            .binop(Operation::Sub, t1, t0, Dest::Fresh(None), at(6))
            .unwrap();
        let token = fb.print(token, elapsed, at(6)).unwrap();
        let zero = fb.constant(Value::I32(0), at(7)).unwrap();
        let head = fb.index(z, zero, Dest::Fresh(None), at(7)).unwrap();
        let token = fb.print(token, head, at(7)).unwrap();
        fb.output(token, None, at(8)).unwrap();
        fb.finish().unwrap();
    }
    let ir = b.seal(f).unwrap();
    assert!(validate(&ir).is_empty(), "{:?}", validate(&ir));
    (ir, f)
}

#[test]
fn path_clock_fence_follows_topo_order() {
    let (ir, f) = inlined_bracket_fixture();
    let plan = ir.path_plan(f);
    assert_acyclic(&plan);
    assert_eq!(plan.repair, mapal_ir::PathRepair::default());
    let reads = func_ops(&ir, f, |op| op == Operation::TimeMs);
    let maps = func_ops(&ir, f, |op| matches!(op, Operation::Map { .. }));
    let (t0, t1) = (task_for(&plan, reads[0]), task_for(&plan, reads[1]));
    let (y, z) = (task_for(&plan, maps[0]), task_for(&plan, maps[1]));
    // `z` is inside the bracket, as the sequential walk runs it.
    assert!(topo_pos(&ir, f, maps[1]) > topo_pos(&ir, f, reads[0]));
    for t in [y, z] {
        assert!(plan.tasks[t].deps.contains(&t0), "{:?}", plan.tasks[t]);
        assert!(plan.tasks[t1].deps.contains(&t), "{:?}", plan.tasks[t1]);
        assert!(!plan.tasks[t0].deps.contains(&t), "{:?}", plan.tasks[t0]);
    }
}

/// A scalar component across a clock read: `k = data[0]` (an element view,
/// written and printed before `t0`) read by the capture glue of a map whose
/// domain is made after `t0`. One component held both sides: in neither half
/// of the fence, it ran after `t0` — `k`'s view inside the bracket — and the
/// print of `k` waited for it, so for the domain, so for `t0`, a pinned task
/// the host runs only after the print: the host waited for itself.
fn across_clock_fixture() -> (mapal_ir::CategoryIr, mapal_ir::FuncId) {
    let at = |line: u32| SourceLoc {
        start: line * 10,
        end: line * 10 + 9,
    };
    let mut b = IrBuilder::new();
    let add_k = add_capture_body(&mut b);
    let f = b
        .declare(FuncKind::Named, "across", Ty::IoToken, Ty::IoToken, at(1))
        .unwrap();
    {
        let mut fb = b.build_fn(f).unwrap();
        let token = fb.input();
        let eight = fb.constant(Value::I32(8), at(2)).unwrap();
        let data = fb.iota(eight, Dest::Fresh(None), at(2)).unwrap();
        let zero = fb.constant(Value::I32(0), at(2)).unwrap();
        let k = fb.index(data, zero, Dest::Fresh(None), at(2)).unwrap();
        let token = fb.print(token, k, at(2)).unwrap();
        let start = fb.time_ms(token, at(3)).unwrap();
        let token = fb.proj(start, 0, Dest::Fresh(None), at(3)).unwrap();
        let t0 = fb.proj(start, 1, Dest::Fresh(None), at(3)).unwrap();
        let four = fb.constant(Value::I32(4), at(4)).unwrap();
        let later = fb.iota(four, Dest::Fresh(None), at(4)).unwrap();
        let y = fb
            .map_captured(add_k, &[k], later, Dest::Fresh(None), at(4))
            .unwrap();
        let stop = fb.time_ms(token, at(5)).unwrap();
        let token = fb.proj(stop, 0, Dest::Fresh(None), at(5)).unwrap();
        let t1 = fb.proj(stop, 1, Dest::Fresh(None), at(5)).unwrap();
        let elapsed = fb
            .binop(Operation::Sub, t1, t0, Dest::Fresh(None), at(6))
            .unwrap();
        let token = fb.print(token, elapsed, at(6)).unwrap();
        let first = fb.constant(Value::I32(0), at(7)).unwrap();
        let head = fb.index(y, first, Dest::Fresh(None), at(7)).unwrap();
        let token = fb.print(token, head, at(7)).unwrap();
        fb.output(token, None, at(8)).unwrap();
        fb.finish().unwrap();
    }
    let ir = b.seal(f).unwrap();
    assert!(validate(&ir).is_empty(), "{:?}", validate(&ir));
    (ir, f)
}

#[test]
fn path_component_across_a_clock_is_cut() {
    let (ir, f) = across_clock_fixture();
    let plan = ir.path_plan(f);
    assert_acyclic(&plan);
    assert_eq!(plan.repair.split, 1, "one component cut: {:?}", plan.repair);
    assert!(plan.repair.merged.is_empty(), "{:?}", plan.repair);
    let t0 = task_for(&plan, func_ops(&ir, f, |op| op == Operation::TimeMs)[0]);
    let view = task_for(&plan, func_ops(&ir, f, |op| op == Operation::Index)[0]);
    // `k`'s view before the read, the map after it.
    assert!(plan.tasks[t0].deps.contains(&view), "{:?}", plan.tasks);
    let map = task_for(
        &plan,
        func_ops(&ir, f, |op| matches!(op, Operation::Map { .. }))[0],
    );
    assert!(plan.tasks[map].deps.contains(&t0), "{:?}", plan.tasks);
    // No host wait needs a pinned task the host runs after it.
    let first = |t: usize| match &plan.tasks[t].kind {
        TaskKind::Split { site, .. } => *site,
        TaskKind::Seq { morphisms } => morphisms[0],
    };
    for c in plan.checkpoints.iter().filter(|c| c.topo != u32::MAX) {
        let mut stack: Vec<usize> = c.wait.iter().map(|e| e.task).collect();
        let mut seen = vec![false; plan.tasks.len()];
        while let Some(t) = stack.pop() {
            if std::mem::replace(&mut seen[t], true) {
                continue;
            }
            assert!(
                !plan.tasks[t].pinned || topo_pos(&ir, f, first(t)) <= c.at,
                "the wait at {} needs pinned task {t}: {:?}",
                c.at,
                plan.tasks
            );
            stack.extend(plan.tasks[t].deps.iter().copied());
        }
    }
}
