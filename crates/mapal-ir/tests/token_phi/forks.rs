//! I4′ and I3 at seal (FnBuilder graphs); the corrupted-graph twins of
//! `validate` live in-crate (`builder/tests/token_phis.rs`).

use super::*;
use mapal_ir::IrError;
use mapal_ir::Operation as Op;

#[test]
fn an_arms_clock_value_read_after_the_meet_escapes() {
    let e = program(None, |fx, t, x, _| {
        let c = fx.cmp(Op::Gt, x, 0);
        let p = fx.clock(t);
        let a = fx.proj(p, 0);
        let ms = fx.proj(p, 1);
        let j = fx.phi(a, t, c);
        fx.print(j, ms)
    })
    .unwrap_err();
    assert_eq!(e, IrError::EffectEscapesArm);
}

#[test]
fn a_value_of_both_arms_results_escapes() {
    // Dead, but computed from both arms' clocks: it runs in neither.
    let e = program(None, |fx, t, x, _| {
        let c = fx.cmp(Op::Gt, x, 0);
        let p = fx.clock(t);
        let a = fx.proj(p, 0);
        let ma = fx.proj(p, 1);
        let q = fx.clock(t);
        let b = fx.proj(q, 0);
        let mb = fx.proj(q, 1);
        let _both = fx.bin(Op::Add, ma, mb);
        let j = fx.phi(a, b, c);
        fx.print_lit(j, 9)
    })
    .unwrap_err();
    assert_eq!(e, IrError::EffectEscapesArm);
}

#[test]
fn an_arms_value_dead_inside_the_arm_is_contained() {
    let ir = program(None, |fx, t, x, _| {
        let c = fx.cmp(Op::Gt, x, 0);
        let p = fx.clock(t);
        let a = fx.proj(p, 0);
        let ms = fx.proj(p, 1);
        let _twice = fx.bin(Op::Add, ms, ms);
        let j = fx.phi(a, t, c);
        fx.print_lit(j, 9)
    })
    .unwrap();
    clean(&ir);
}

#[test]
fn a_token_read_by_an_arm_and_beside_the_guard_is_not_linear() {
    // `t` feeds the arm's print and, outside any guard, a second print.
    let e = program(None, |fx, t, x, _| {
        let c = fx.cmp(Op::Gt, x, 0);
        let a = fx.print_lit(t, 1);
        let j = fx.phi(a, a, c);
        let _side = fx.print_lit(t, 2);
        fx.print_lit(j, 9)
    })
    .unwrap_err();
    assert!(
        matches!(e, IrError::TokenNotLinear | IrError::TokenDropped),
        "{e:?}"
    );
}

#[test]
fn a_nested_fork_resolves_to_its_meet() {
    // `t` forks into "1" and "2"; "1"'s token forks again (both slots of
    // `j1`), and that meet's walk joins "2"'s at `j2`.
    let ir = program(None, |fx, t, x, _| {
        let c = fx.cmp(Op::Gt, x, 0);
        let a = fx.print_lit(t, 1);
        let b = fx.print_lit(t, 2);
        let j1 = fx.phi(a, a, c);
        let j2 = fx.phi(b, j1, c);
        fx.print_lit(j2, 9)
    })
    .unwrap();
    clean(&ir);
}

#[test]
fn every_lowered_shape_seals_and_validates() {
    // The step-1 shapes plus the loop / call ones; validate re-derives what
    // seal accepted (seal Ok ⇒ validate empty).
    let helper = |fx: &mut Fx<'_>, t, x| {
        let c = fx.cmp(Op::Eq, x, 3);
        let a = fx.print(t, x);
        fx.phi(a, t, c)
    };
    let ir = program(Some(&helper), |fx, t, x, h| {
        let h = h.unwrap();
        let c = fx.cmp(Op::Gt, x, 0);
        let a = call(fx, h, t, x);
        let body = |fx: &mut Fx<'_>, t, i| {
            let c = fx.cmp(Op::Eq, i, 1);
            let a = fx.print(t, i);
            fx.phi(a, t, c)
        };
        let a = fx.counted(a, 3, &body, None);
        let b = fx.print_lit(t, 0);
        let j = fx.phi(a, b, c);
        fx.print_lit(j, 9)
    })
    .unwrap();
    clean(&ir);
    for (f, _) in ir.funcs() {
        for s in token_sites(&ir, f) {
            assert!(s.gated());
        }
    }
}

/// I3 (step-2 review, probes p1 / p1b / p2): a value computed from an arm's
/// result with a value written after the meet (downstream of its `Phi`) is
/// computed after the meet — it escapes, dead or not. Each is a builder
/// shape only: lowering pops the arm's scope.
#[test]
fn an_arms_value_mixed_with_one_after_the_meet_escapes() {
    let mixed_with_a_later_clock = program(None, |fx, t, x, _| {
        let c = fx.cmp(Op::Gt, x, 0);
        let p = fx.clock(t);
        let a = fx.proj(p, 0);
        let ms_a = fx.proj(p, 1);
        let j = fx.phi(a, t, c);
        let q = fx.clock(j);
        let b = fx.proj(q, 0);
        let ms_b = fx.proj(q, 1);
        let _dead = fx.bin(Op::Sub, ms_b, ms_a);
        fx.print_lit(b, 7)
    });
    let false_arm_after_a_print = program(None, |fx, t, x, _| {
        let c = fx.cmp(Op::Gt, x, 0);
        let p = fx.clock(t);
        let a = fx.proj(p, 0);
        let ms_a = fx.proj(p, 1);
        let j = fx.phi(t, a, c);
        let j = fx.print_lit(j, 5);
        let q = fx.clock(j);
        let b = fx.proj(q, 0);
        let ms_b = fx.proj(q, 1);
        let _dead = fx.bin(Op::Add, ms_a, ms_b);
        fx.print_lit(b, 7)
    });
    let dead_guard_after_the_meet = program(None, |fx, t, x, _| {
        let c = fx.cmp(Op::Gt, x, 0);
        let p = fx.clock(t);
        let a = fx.proj(p, 0);
        let ms_a = fx.proj(p, 1);
        let j = fx.phi(a, t, c);
        let q = fx.clock(j);
        let b = fx.proj(q, 0);
        let ms_b = fx.proj(q, 1);
        let k = fx.bin(Op::Sub, ms_a, ms_a);
        let l = fx.loc();
        let z = fx.fb.constant(mapal_ir::Value::F64(0.0), l).unwrap();
        let cc = fx.bin(Op::Ge, k, z);
        let _dead = fx.phi(ms_b, ms_a, cc);
        fx.print_lit(b, 7)
    });
    for e in [
        mixed_with_a_later_clock,
        false_arm_after_a_print,
        dead_guard_after_the_meet,
    ] {
        assert_eq!(e.unwrap_err(), IrError::EffectEscapesArm);
    }
}

/// The controls: a dead guard over the arm's values alone, and a dead line
/// with a value written after the guard that does not follow the meet
/// (`x > 7`: `topo_order` places the `Phi` after it, `facts.rs`).
#[test]
fn an_arms_dead_value_with_one_written_beside_the_guard_is_contained() {
    let arm_values_only = program(None, |fx, t, x, _| {
        let c = fx.cmp(Op::Gt, x, 0);
        let p = fx.clock(t);
        let a = fx.proj(p, 0);
        let ms_a = fx.proj(p, 1);
        let j = fx.phi(a, t, c);
        let k = fx.bin(Op::Sub, ms_a, ms_a);
        let l = fx.loc();
        let z = fx.fb.constant(mapal_ir::Value::F64(0.0), l).unwrap();
        let cc = fx.bin(Op::Ge, k, z);
        let _dead = fx.phi(ms_a, k, cc);
        fx.print_lit(j, 7)
    })
    .unwrap();
    clean(&arm_values_only);
    clean(&written_after_the_guard());
}
