//! Step-2 review, round 2 ([`super::phase_shapes`]): in a loop body, what an
//! acting arm's dead lines read is computed in its `Phi`'s phase of the trip
//! (`loop_plan`'s decide cone follows the gate `topo_order` keeps); an arm
//! reading what its own loop writes on leaving is refused by seal and
//! `validate` (I3); an arm's input written after a clock its `Phi` precedes
//! runs before that clock (the fence yields to the gate). Outcomes under the
//! interpreter: `mapal-rewrite` `token_phi/probes.rs`.

use super::phase_shapes::*;
use super::*;
use mapal_ir::{IrError, LoopPlan, Operation as Op};

/// The plan of `f`'s one loop.
fn the_loop(ir: &CategoryIr, f: FuncId) -> LoopPlan {
    let scc = ir.loop_structure(f);
    assert_eq!(scc.len(), 1, "one loop");
    ir.loop_plan(f, scc[0].merges[0]).expect("canonical")
}

/// Every morphism of `f` whose target an `op` morphism writes.
fn writers(ir: &CategoryIr, f: FuncId, op: Op) -> Vec<MorphismId> {
    ops(ir, f, |o| *o == op)
}

/// Every input of every token `Phi`'s arms in a loop body is computed in the
/// `Phi`'s phase or before the loop: never in the advance cone of a `Phi` in
/// the decide cone.
fn inputs_in_phase(ir: &CategoryIr, f: FuncId, name: &str) {
    let plan = the_loop(ir, f);
    for (phi, a) in ir.token_arms(f).iter() {
        if !plan.decide_order.contains(&phi) {
            continue;
        }
        for &o in &a.inputs {
            for &w in ir.in_edges(o) {
                assert!(
                    !plan.advance_order.contains(&w),
                    "{name}: input {o:?} of {phi:?}'s arms is in the advance cone"
                );
            }
        }
    }
}

/// q2: `w = i * 7`, read only by both arms' dead guards, is in the decide
/// cone with the token `Phi` (it was in the advance cone: the driver fired
/// the arm before writing it).
#[test]
fn a_body_value_only_dead_arm_lines_read_is_in_the_phis_cone() {
    let ir = shared_body_value(true);
    clean(&ir);
    let f = main_of(&ir);
    let plan = the_loop(&ir, f);
    let mul = writers(&ir, f, Op::Mul);
    assert_eq!(mul.len(), 1);
    assert!(plan.decide_order.contains(&mul[0]), "w in the decide cone");
    let phi = token_sites(&ir, f)
        .into_iter()
        .find(|s| plan.decide_order.contains(&s.phi))
        .expect("the token Phi decides");
    assert!(
        ir.token_arms(f)[phi.phi]
            .inputs
            .contains(&target(&ir, mul[0]))
    );
    inputs_in_phase(&ir, f, "q2");
    clean(&shared_body_value(false));
}

/// q2f / q2g: the carried `s2 = s + i` (the next state reads it, the exit
/// cone does not) that an arm's dead line divides by: in the decide cone,
/// so the arm reads this trip's `s2`, not the last trip's (a trap missed) or
/// an unwritten one.
#[test]
fn a_carried_value_an_arms_dead_line_reads_is_this_trips() {
    for (name, ir) in [
        ("q2f", dead_guard_on_the_next_state(true)),
        (
            "q2g",
            dead_line_on_the_next_state(true, "/nonexistent/effect-arms.bin"),
        ),
    ] {
        clean(&ir);
        let f = main_of(&ir);
        let plan = the_loop(&ir, f);
        // `s + i`: the writer of `s2 - 1`'s first operand.
        let sub = writers(&ir, f, Op::Sub)[0];
        let s2 = ir
            .in_edges(ir.morphism(sub).unwrap().source)
            .iter()
            .map(|&e| ir.morphism(e).unwrap().source)
            .find(|&o| !ir.in_edges(o).is_empty())
            .expect("s2");
        let sum = ir.in_edges(s2)[0];
        assert_eq!(ir.morphism(sum).unwrap().op, Op::Add);
        assert!(
            plan.decide_order.contains(&sum),
            "{name}: s2 in the decide cone"
        );
        inputs_in_phase(&ir, f, name);
    }
    clean(&dead_guard_on_the_next_state(false));
    clean(&dead_line_on_the_next_state(
        false,
        "/nonexistent/effect-arms.bin",
    ));
}

/// The control (q2c): the arms' dead guards read the merge's `i`, already
/// an ancestor of the `Phi` — nothing to move, `i + 1` stays where `go`
/// puts it.
#[test]
fn a_loop_whose_arms_read_only_ancestors_needs_no_move() {
    let ir = program(None, |fx, t, _x, _| {
        let body = |fx: &mut Fx<'_>, t: ObjectId, i: ObjectId| {
            let c = fx.cmp(Op::Gt, i, 0);
            let p = fx.clock(t);
            let a = fx.proj(p, 0);
            let ms = fx.proj(p, 1);
            let l = fx.loc();
            let k = fx.fb.constant(mapal_ir::Value::F64(-1.0), l).unwrap();
            let y = fx.bin(Op::Gt, ms, k);
            let _dead = fx.phi(i, i, y);
            let j = fx.phi(a, t, c);
            fx.print(j, i)
        };
        let t = fx.counted(t, 3, &body, None);
        fx.print_lit(t, 9)
    })
    .unwrap();
    clean(&ir);
    let f = main_of(&ir);
    let plan = the_loop(&ir, f);
    // The advance cone is the next state's: `i + 1` and its packing.
    let add = writers(&ir, f, Op::Add);
    assert!(
        add.iter().all(|m| plan.decide_order.contains(m)),
        "i + 1 feeds `go`"
    );
    inputs_in_phase(&ir, f, "q2c");
}

/// q1b: the loop's exit reads its merge, not the `Phi`, so `d = i_out *
/// i_out` after the loop is not downstream of the meet — but it is written
/// after every trip. An arm reading it is refused (I3); without the read the
/// shape seals.
#[test]
fn an_arm_reading_its_own_loops_exit_is_refused() {
    assert!(arm_reads_its_loops_exit(false).is_ok());
    assert_eq!(
        arm_reads_its_loops_exit(true).err(),
        Some(IrError::EffectEscapesArm)
    );
}

/// q4: the arm's dead guard reads `x > 7`, written after the clock read the
/// `Phi` precedes. The gate (the arm fires at the `Phi` and reads it) wins
/// over the fence (work written after a clock follows it): `x > 7` runs
/// before that clock, which keeps its own place — in the function and, in a
/// loop body, in the trip.
#[test]
fn an_arms_input_written_after_a_later_clock_runs_before_it() {
    for in_loop in [false, true] {
        let ir = gate_input_after_a_later_clock(in_loop);
        clean(&ir);
        let f = main_of(&ir);
        let order = ir.topo_order(f);
        assert_eq!(order.len(), ir.func(f).unwrap().morphisms.len());
        let at = |m: MorphismId| order.iter().position(|&x| x == m).unwrap();
        let s = token_sites(&ir, f);
        assert_eq!(s.len(), 1);
        let phi = s[0].phi;
        let clocks = writers(&ir, f, Op::TimeMs);
        let later = clocks
            .iter()
            .copied()
            .find(|&c| at(c) > at(phi))
            .expect("the clock after the meet");
        for (_, a) in ir.token_arms(f).iter() {
            for &o in &a.inputs {
                for &w in ir.in_edges(o) {
                    assert!(at(w) < at(phi) && at(phi) < at(later), "in_loop={in_loop}");
                }
            }
        }
        let epoch = ir.clock_epoch(f);
        let gt7 = order
            .iter()
            .copied()
            .filter(|&m| ir.morphism(m).unwrap().op == Op::Gt)
            .find(|&m| {
                let pair = ir.morphism(m).unwrap().source;
                ir.in_edges(pair).iter().any(|&e| {
                    let c = ir.object(ir.morphism(e).unwrap().source).unwrap();
                    c.value == Some(mapal_ir::Value::I32(7))
                })
            })
            .expect("x > 7");
        assert!(epoch[gt7] <= epoch[later], "x > 7 before the later clock");
        if in_loop {
            inputs_in_phase(&ir, f, "q4-loop");
        }
        // `path_plan` and `guard_plan` (their debug checks) hold too.
        let _ = ir.path_plan(f);
        let _ = ir.guard_plan(f);
    }
}
