//! `path_plan` over acting sites: P1 (the host spine) and P2 (the wait).

use super::*;
use mapal_ir::Operation as Op;

/// The shapes `facts.rs` checks, rebuilt here: every acting site's `Phi`
/// and transitive arm work is no task's (P1), and the plan is acyclic
/// (`path_plan` asserts it on every build).
fn shapes() -> Vec<CategoryIr> {
    let clock_arm = program(None, |fx, t, x, _| {
        let c = fx.cmp(Op::Gt, x, 0);
        let p = fx.clock(t);
        let a = fx.proj(p, 0);
        let ms = fx.proj(p, 1);
        let a = fx.print(a, ms);
        let j = fx.phi(a, t, c);
        fx.print_lit(j, 9)
    })
    .unwrap();
    let read_arm = program(None, |fx, t, x, _| {
        let c = fx.cmp(Op::Gt, x, 0);
        let p = fx.read(t, "/nonexistent/effect-arms.bin");
        let a = fx.proj(p, 0);
        let _arr = fx.proj(p, 1);
        let j = fx.phi(a, t, c);
        fx.print_lit(j, 9)
    })
    .unwrap();
    let loop_arm = program(None, |fx, t, x, _| {
        let c = fx.cmp(Op::Gt, x, 0);
        let body = |fx: &mut Fx<'_>, t, i| fx.print(t, i);
        let a = fx.counted(t, 2, &body, None);
        let j = fx.phi(a, t, c);
        fx.print_lit(j, 9)
    })
    .unwrap();
    let pure_loop_arm = program(None, |fx, t, x, _| {
        // A pure counted sum in an acting arm: no `Seq` task of its own.
        let c = fx.cmp(Op::Gt, x, 0);
        let zero = fx.lit(0);
        let l = fx.loc();
        let init = fx
            .fb
            .pack(&[zero, x], mapal_ir::Dest::Fresh(None), l)
            .unwrap();
        let lh = fx.fb.begin_loop(init, l).unwrap();
        let m = fx.fb.merge_of(&lh);
        let i = fx.proj(m, 0);
        let s = fx.proj(m, 1);
        let s2 = fx.bin(Op::Add, s, i);
        let one = fx.lit(1);
        let i2 = fx.bin(Op::Add, i, one);
        let go = fx.cmp(Op::Lt, i2, 4);
        let l = fx.loc();
        let next = fx
            .fb
            .pack(&[i2, s2], mapal_ir::Dest::Fresh(None), l)
            .unwrap();
        fx.fb.loop_back(&lh, next, go, l).unwrap();
        let sum = fx
            .fb
            .loop_exit(&lh, s2, go, mapal_ir::Dest::Fresh(None), l)
            .unwrap();
        fx.fb.end_loop(lh).unwrap();
        let a = fx.print(t, sum);
        let j = fx.phi(a, t, c);
        fx.print_lit(j, 9)
    })
    .unwrap();
    vec![print_arms(), clock_arm, read_arm, loop_arm, pure_loop_arm]
}

#[test]
fn no_task_holds_an_acting_sites_work() {
    for ir in shapes() {
        clean(&ir);
        let f = main_of(&ir);
        let tasks = task_members(&ir, f);
        for s in token_sites(&ir, f) {
            let mut work = transitive(&ir, f, &s.on_true.own);
            work.extend(transitive(&ir, f, &s.on_false.own));
            work.push(s.phi);
            for m in work {
                assert!(!tasks.contains(&m), "{m:?} of an acting site is a task's");
            }
        }
    }
}

#[test]
fn an_arms_clock_and_read_are_checkpoints_not_tasks() {
    for ir in shapes() {
        let f = main_of(&ir);
        let plan = ir.path_plan(f);
        let order = ir.topo_order(f);
        let tasks = task_members(&ir, f);
        for m in ops(&ir, f, |op| matches!(op, Op::TimeMs | Op::Read)) {
            assert!(!tasks.contains(&m));
            let at = order.iter().position(|&x| x == m).unwrap() as u32;
            assert!(
                plan.checkpoints.iter().any(|cp| cp.topo == at),
                "the arm's {:?} keeps its checkpoint",
                ir.morphism(m).unwrap().op
            );
        }
    }
}

#[test]
fn a_gated_print_waits_for_traps_before_its_phi() {
    // P2: `100 / x` (a task, trap-capable) is written after the arm's print
    // and before the `Phi`. The oracle fires the arm at the `Phi`, after the
    // division ran (and trapped at x = 0): the print's checkpoint waits for
    // the division's trap site.
    let ir = program(None, |fx, t, x, _| {
        let c = fx.cmp(Op::Gt, x, 5);
        let a = fx.print_lit(t, 1);
        let hundred = fx.lit(100);
        let q = fx.bin(Op::Div, hundred, x);
        let j = fx.phi(a, t, c);
        fx.print(j, q)
    })
    .unwrap();
    clean(&ir);
    let f = main_of(&ir);
    let plan = ir.path_plan(f);
    let order = ir.topo_order(f);
    let at = |m: MorphismId| order.iter().position(|&x| x == m).unwrap() as u32;
    let print = prints(&ir, f)[0];
    let div = ops(&ir, f, |op| *op == Op::Div)[0];
    let phi = token_sites(&ir, f)[0].phi;
    assert!(
        at(print) < at(div) && at(div) < at(phi),
        "the shape P2 is about"
    );
    let task = plan
        .tasks
        .iter()
        .position(|t| match &t.kind {
            TaskKind::Seq { morphisms } => morphisms.contains(&div),
            TaskKind::Split { site, .. } => *site == div,
        })
        .expect("the division is a task");
    let cp = plan
        .checkpoints
        .iter()
        .find(|cp| cp.topo == at(print))
        .expect("the arm's print is a checkpoint");
    assert!(
        cp.wait.iter().any(|w| w.task == task),
        "the gated print waits for the division's trap: {:?}",
        cp.wait
    );
}

/// P2 inside a loop the arm owns (step-2 review p5): the arm's loop is
/// ready at once, so its prints sit before `s2`'s trapping division in
/// `topo_order`, and the `Phi` waits for `s2`. The `Phi` drives the loop
/// from its handle, so its members run at the `Phi` (`fired_at`), and each
/// print's checkpoint waits for the division's task.
#[test]
fn a_print_in_an_arms_loop_waits_for_traps_before_its_phi() {
    let ir = arm_loop_before_a_trap();
    clean(&ir);
    let f = main_of(&ir);
    let plan = ir.path_plan(f);
    let order = ir.topo_order(f);
    let at = |m: MorphismId| order.iter().position(|&x| x == m).unwrap() as u32;
    let phi = token_sites(&ir, f)[0].phi;
    let div = ops(&ir, f, |op| *op == Op::Div)[0];
    let arm_prints: Vec<MorphismId> = prints(&ir, f)
        .into_iter()
        .filter(|&p| at(p) < at(phi))
        .collect();
    assert!(!arm_prints.is_empty());
    let task = plan
        .tasks
        .iter()
        .position(|t| match &t.kind {
            TaskKind::Seq { morphisms } => morphisms.contains(&div),
            TaskKind::Split { site, .. } => *site == div,
        })
        .expect("the trapping sum is a task");
    for p in arm_prints {
        assert!(
            at(p) < at(div) && at(div) < at(phi),
            "the shape P2 is about"
        );
        assert_eq!(
            plan.fired_at.get(p).copied(),
            Some(at(phi)),
            "runs at its Phi"
        );
        let cp = plan
            .checkpoints
            .iter()
            .find(|cp| cp.topo == at(p))
            .expect("the arm's print is a checkpoint");
        assert!(
            cp.wait.iter().any(|w| w.task == task),
            "the print in the arm's loop waits for the sum's trap: {:?}",
            cp.wait
        );
    }
}
