//! ADR-0053 D6 twins: a sealed token-`Phi` graph corrupted into each shape
//! I4′ / I3 / I1 forbid is refused by seal's checks (`check_sealed`) and by
//! `validate`, independently — and the uncorrupted graph by neither.

use super::*;
use crate::validate::{IrViolation, validate};

/// `main : (IoToken, i32) → IoToken`: `x > 0 → { -> time -> (t, ms); }
/// else {}`, then `t -> println 7.0`. Returns the graph and the objects a
/// corruption rewires: `(ms, print pair's slot-1 edge, triple, arm token)`.
fn clock_guard() -> (CategoryIr, ObjectId, MorphismId, ObjectId, ObjectId) {
    let (mut b, f) = one_fn(Ty::Tuple(vec![Ty::IoToken, Ty::i32()]), Ty::IoToken);
    let (ms, arm_tok);
    {
        let mut fb = b.build_fn(f).unwrap();
        let inp = fb.input();
        let t = fb.proj(inp, 0, Dest::Fresh(None), L).unwrap();
        let x = fb.proj(inp, 1, Dest::Fresh(None), L).unwrap();
        let zero = fb.constant(Value::I32(0), L).unwrap();
        let c = fb
            .binop(Operation::Gt, x, zero, Dest::Fresh(None), L)
            .unwrap();
        let p = fb.time_ms(t, L).unwrap();
        arm_tok = fb.proj(p, 0, Dest::Fresh(None), L).unwrap();
        ms = fb.proj(p, 1, Dest::Fresh(None), L).unwrap();
        let j = fb.phi(arm_tok, t, c, Dest::Fresh(None), L).unwrap();
        let seven = fb.constant(Value::F64(7.0), L).unwrap();
        let t2 = fb.println(j, seven, L).unwrap();
        fb.output(t2, None, L).unwrap();
        fb.finish().unwrap();
    }
    let ir = b.seal(f).unwrap();
    let print = ir
        .morphisms()
        .find(|(_, m)| matches!(m.op, Operation::Print { .. }))
        .map(|(id, _)| id)
        .unwrap();
    let pair = ir.morphism(print).unwrap().source;
    let slot1 = ir
        .in_edges(pair)
        .iter()
        .copied()
        .find(|&e| matches!(ir.morphism(e).unwrap().op, Operation::Pair { slot: 1, .. }))
        .unwrap();
    let triple = ir
        .morphisms()
        .find(|(_, m)| m.op == Operation::Phi)
        .map(|(_, m)| m.source)
        .unwrap();
    (ir, ms, slot1, triple, arm_tok)
}

/// Point morphism `e`'s source at `to` (the edge lists kept consistent).
fn rewire(ir: &mut CategoryIr, e: MorphismId, to: ObjectId) {
    let from = ir.morphisms[e].source;
    ir.out_edges[from].retain(|&m| m != e);
    ir.morphisms[e].source = to;
    ir.out_edges[to].push(e);
}

#[test]
fn the_uncorrupted_clock_guard_is_clean() {
    let (ir, ..) = clock_guard();
    assert_eq!(seal_checks::check_sealed(&ir), Ok(()));
    assert!(validate(&ir).is_empty());
}

#[test]
fn an_escaping_clock_value_is_refused_by_both() {
    // The print after the meet reads the arm's milliseconds.
    let (mut ir, ms, slot1, ..) = clock_guard();
    rewire(&mut ir, slot1, ms);
    assert_eq!(
        seal_checks::check_sealed(&ir),
        Err(IrError::EffectEscapesArm)
    );
    let v = validate(&ir);
    assert!(
        v.iter()
            .any(|x| matches!(x, IrViolation::EffectEscapesArm(_))),
        "{v:?}"
    );
}

#[test]
fn a_token_phi_over_a_foreign_triple_is_refused_by_both() {
    // The condition's edge no longer belongs to a builder triple (arity 4):
    // the walks still meet at it, but the `Phi` reads no builder triple.
    let (mut ir, _, _, triple, _) = clock_guard();
    let cond = ir
        .in_edges(triple)
        .iter()
        .copied()
        .find(|&e| matches!(ir.morphism(e).unwrap().op, Operation::Pair { slot: 2, .. }))
        .unwrap();
    ir.morphisms[cond].op = Operation::Pair { slot: 2, arity: 4 };
    assert_eq!(
        seal_checks::check_sealed(&ir),
        Err(IrError::TokenPhiNotJoin)
    );
    let v = validate(&ir);
    assert!(
        v.iter()
            .any(|x| matches!(x, IrViolation::TokenPhiNotJoin(_))),
        "{v:?}"
    );
}

#[test]
fn a_second_reader_of_an_arms_token_is_refused_by_both() {
    // The print after the meet takes the arm's token instead of the meet's:
    // the arm's token has two consumers whose walks never combine.
    let (mut ir, _, slot1, _, arm_tok) = clock_guard();
    let pair = ir.morphisms[slot1].target;
    let slot0 = ir
        .in_edges(pair)
        .iter()
        .copied()
        .find(|&e| matches!(ir.morphism(e).unwrap().op, Operation::Pair { slot: 0, .. }))
        .unwrap();
    rewire(&mut ir, slot0, arm_tok);
    assert!(matches!(
        seal_checks::check_sealed(&ir),
        Err(IrError::TokenNotLinear | IrError::TokenDropped)
    ));
    let v = validate(&ir);
    assert!(
        v.iter()
            .any(|x| matches!(x, IrViolation::TokenNotLinear(_))),
        "{v:?}"
    );
}

/// `x > 0 → { -> time -> (t, ms); ms + ms -> d; }` (`d` unused), then
/// `-> time -> (t, ms2); t -> println 7.0`. Returns the graph, the `Pair`
/// writing `d`'s slot 1 and `ms2`.
fn dead_line_guard() -> (CategoryIr, MorphismId, ObjectId) {
    let (mut b, f) = one_fn(Ty::Tuple(vec![Ty::IoToken, Ty::i32()]), Ty::IoToken);
    let ms2;
    {
        let mut fb = b.build_fn(f).unwrap();
        let inp = fb.input();
        let t = fb.proj(inp, 0, Dest::Fresh(None), L).unwrap();
        let x = fb.proj(inp, 1, Dest::Fresh(None), L).unwrap();
        let zero = fb.constant(Value::I32(0), L).unwrap();
        let c = fb
            .binop(Operation::Gt, x, zero, Dest::Fresh(None), L)
            .unwrap();
        let p = fb.time_ms(t, L).unwrap();
        let arm_tok = fb.proj(p, 0, Dest::Fresh(None), L).unwrap();
        let ms = fb.proj(p, 1, Dest::Fresh(None), L).unwrap();
        fb.binop(Operation::Add, ms, ms, Dest::Fresh(None), L)
            .unwrap();
        let j = fb.phi(arm_tok, t, c, Dest::Fresh(None), L).unwrap();
        let q = fb.time_ms(j, L).unwrap();
        let after = fb.proj(q, 0, Dest::Fresh(None), L).unwrap();
        ms2 = fb.proj(q, 1, Dest::Fresh(None), L).unwrap();
        let seven = fb.constant(Value::F64(7.0), L).unwrap();
        let t2 = fb.println(after, seven, L).unwrap();
        fb.output(t2, None, L).unwrap();
        fb.finish().unwrap();
    }
    let ir = b.seal(f).unwrap();
    let add = ir
        .morphisms()
        .find(|(_, m)| m.op == Operation::Add)
        .map(|(id, _)| id)
        .unwrap();
    let pair = ir.morphism(add).unwrap().source;
    let slot1 = ir
        .in_edges(pair)
        .iter()
        .copied()
        .find(|&e| matches!(ir.morphism(e).unwrap().op, Operation::Pair { slot: 1, .. }))
        .unwrap();
    (ir, slot1, ms2)
}

#[test]
fn an_arms_dead_line_reading_a_value_after_the_meet_is_refused_by_both() {
    // Clean as built: `ms + ms` dies in the arm.
    let (mut ir, slot1, ms2) = dead_line_guard();
    assert_eq!(seal_checks::check_sealed(&ir), Ok(()));
    assert!(validate(&ir).is_empty());
    // `ms + ms2`: the arm fires at the `Phi`, before the later clock.
    rewire(&mut ir, slot1, ms2);
    assert_eq!(
        seal_checks::check_sealed(&ir),
        Err(IrError::EffectEscapesArm)
    );
    let v = validate(&ir);
    assert!(
        v.iter()
            .any(|x| matches!(x, IrViolation::EffectEscapesArm(_))),
        "{v:?}"
    );
}

/// A loop over `(token, i)` (`i < 3`) whose one exit is the merge's `(token,
/// i)`; the body's arm (`i >= 0`) reads the clock and an unused `(ms > -1.0)
/// -> { i } else { i }`; after the loop, `d = i_out * i_out` is printed.
/// Returns the graph, the `Pair` writing the dead triple's slot 0 and `d`.
fn loop_arm_guard() -> (CategoryIr, MorphismId, ObjectId) {
    let (mut b, f) = one_fn(Ty::Tuple(vec![Ty::IoToken, Ty::i32()]), Ty::IoToken);
    let d;
    {
        let mut fb = b.build_fn(f).unwrap();
        let inp = fb.input();
        let t = fb.proj(inp, 0, Dest::Fresh(None), L).unwrap();
        let zero = fb.constant(Value::I32(0), L).unwrap();
        let init = fb.pack(&[t, zero], Dest::Fresh(None), L).unwrap();
        let lh = fb.begin_loop(init, L).unwrap();
        let m = fb.merge_of(&lh);
        let tt = fb.proj(m, 0, Dest::Fresh(None), L).unwrap();
        let i = fb.proj(m, 1, Dest::Fresh(None), L).unwrap();
        let one = fb.constant(Value::I32(1), L).unwrap();
        let i2 = fb
            .binop(Operation::Add, i, one, Dest::Fresh(None), L)
            .unwrap();
        let three = fb.constant(Value::I32(3), L).unwrap();
        let go = fb
            .binop(Operation::Lt, i, three, Dest::Fresh(None), L)
            .unwrap();
        let payload = fb.pack(&[tt, i], Dest::Fresh(None), L).unwrap();
        let ex = fb
            .loop_exit(&lh, payload, go, Dest::Fresh(None), L)
            .unwrap();
        let c = fb
            .binop(Operation::Ge, i, zero, Dest::Fresh(None), L)
            .unwrap();
        let p = fb.time_ms(tt, L).unwrap();
        let a = fb.proj(p, 0, Dest::Fresh(None), L).unwrap();
        let ms = fb.proj(p, 1, Dest::Fresh(None), L).unwrap();
        let k = fb.constant(Value::F64(-1.0), L).unwrap();
        let y = fb
            .binop(Operation::Gt, ms, k, Dest::Fresh(None), L)
            .unwrap();
        fb.phi(i, i, y, Dest::Fresh(None), L).unwrap();
        let j = fb.phi(a, tt, c, Dest::Fresh(None), L).unwrap();
        let next = fb.pack(&[j, i2], Dest::Fresh(None), L).unwrap();
        fb.loop_back(&lh, next, go, L).unwrap();
        fb.end_loop(lh).unwrap();
        let tok = fb.proj(ex, 0, Dest::Fresh(None), L).unwrap();
        let i_out = fb.proj(ex, 1, Dest::Fresh(None), L).unwrap();
        d = fb
            .binop(Operation::Mul, i_out, i_out, Dest::Fresh(None), L)
            .unwrap();
        let t2 = fb.println(tok, d, L).unwrap();
        fb.output(t2, None, L).unwrap();
        fb.finish().unwrap();
    }
    let ir = b.seal(f).unwrap();
    // The dead triple: the one whose `Phi` writes an `i32`.
    let dead = ir
        .morphisms()
        .find(|(_, m)| m.op == Operation::Phi && ir.object(m.target).unwrap().ty == Ty::i32())
        .map(|(_, m)| m.source)
        .unwrap();
    let slot0 = ir
        .in_edges(dead)
        .iter()
        .copied()
        .find(|&e| matches!(ir.morphism(e).unwrap().op, Operation::Pair { slot: 0, .. }))
        .unwrap();
    (ir, slot0, d)
}

#[test]
fn an_arms_dead_line_reading_its_loops_exit_is_refused_by_both() {
    // Clean as built: the dead guard reads the merge's `i`.
    let (mut ir, slot0, d) = loop_arm_guard();
    assert_eq!(seal_checks::check_sealed(&ir), Ok(()));
    assert!(validate(&ir).is_empty());
    // It reads `d` instead: written from the loop's exit, after every trip's
    // meet — not downstream of the `Phi` (the exit reads the merge).
    rewire(&mut ir, slot0, d);
    assert_eq!(
        seal_checks::check_sealed(&ir),
        Err(IrError::EffectEscapesArm)
    );
    let v = validate(&ir);
    assert!(
        v.iter()
            .any(|x| matches!(x, IrViolation::EffectEscapesArm(_))),
        "{v:?}"
    );
}
