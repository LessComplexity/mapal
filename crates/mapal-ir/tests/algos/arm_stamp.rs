//! ADR-0053 step 2b — the arm stamp as the builder records it
//! (`CategoryIr::arm_at`, `guard_site`) and the fact read from it
//! (`arm_lines`), and guard ownership reading the fact: an unused line
//! written in an arm is that arm's work. A copy renames its sites afresh
//! (`FnBuilder::copying`), an inlining puts the copy in the call's arms.

use mapal_ir::{ArmKey, Stamp};

use super::*;

/// `f(c, d)`: `c -> { -true-> { 10 / d -> u; d + 1 } -false-> 7 }` with `u`
/// unused, the true arm stamped by `enter_arm`, the `Phi` closing the site.
fn unused_line() -> (mapal_ir::CategoryIr, mapal_ir::FuncId, MorphismId) {
    let mut b = IrBuilder::new();
    let f = b
        .declare(
            FuncKind::Named,
            "f",
            Ty::Tuple(vec![Ty::Bool, Ty::i32()]),
            Ty::i32(),
            L,
        )
        .unwrap();
    {
        let mut fb = b.build_fn(f).unwrap();
        let input = fb.input();
        let c = fb.proj(input, 0, Dest::Fresh(None), L).unwrap();
        let d = fb.proj(input, 1, Dest::Fresh(None), L).unwrap();
        let site = fb.new_guard_site();
        fb.enter_arm(site, 0);
        let ten = fb.constant(Value::I32(10), L).unwrap();
        fb.binop(Operation::Div, ten, d, Dest::Fresh(Some("u".into())), L)
            .unwrap();
        let one = fb.constant(Value::I32(1), L).unwrap();
        let t = fb
            .binop(Operation::Add, d, one, Dest::Fresh(None), L)
            .unwrap();
        fb.leave_arm();
        fb.enter_arm(site, 1);
        let seven = fb.constant(Value::I32(7), L).unwrap();
        fb.leave_arm();
        fb.closing_site(site);
        fb.phi(t, seven, c, Dest::Ret { slot: None }, L).unwrap();
        fb.finish().unwrap();
    }
    let ir = b.seal(f).unwrap();
    let div = ir
        .morphisms()
        .find(|(_, m)| m.op == Operation::Div)
        .map(|(id, _)| id)
        .unwrap();
    (ir, f, div)
}

#[test]
fn the_builder_stamps_arms_and_sites() {
    let (ir, f, div) = unused_line();
    assert!(validate(&ir).is_empty());
    let phi = ir
        .morphisms()
        .find(|(_, m)| m.op == Operation::Phi)
        .map(|(id, _)| id)
        .unwrap();
    let site = ir.guard_site(phi).expect("the Phi closes its site");
    assert_eq!(ir.arm_at(div), [ArmKey { site, arm: 0 }]);
    // Work outside every arm, and the Phi itself, carry none.
    assert!(ir.arm_at(phi).is_empty());
    let lines = ir.arm_lines(f);
    // The line: the division and the `Pair`s staging its operands.
    assert!(lines[phi].dead[0].contains(&div));
    assert_eq!(lines[phi].dead[0].len(), 3);
    for &m in &lines[phi].dead[0] {
        assert_eq!(ir.arm_at(m), [ArmKey { site, arm: 0 }]);
    }
    assert!(lines[phi].dead[1].is_empty());
    // What it reads from outside: `d` (a projection of the input) and `10`.
    assert_eq!(lines[phi].inputs.len(), 2);
}

#[test]
fn an_arms_unused_line_is_its_own_work() {
    let (ir, f, div) = unused_line();
    let sites = ir.guard_plan(f);
    assert_eq!(sites.len(), 1);
    assert!(sites[0].on_true.own.contains(&div));
    assert!(sites[0].on_true.can_trap && sites[0].gated());
}

#[test]
fn a_copy_renames_its_sites_and_an_inlining_takes_the_call_s_arms() {
    let mut b = IrBuilder::new();
    let f = b
        .declare(FuncKind::Named, "g", Ty::i32(), Ty::i32(), L)
        .unwrap();
    let mut fb = b.build_fn(f).unwrap();
    let x = fb.input();
    let old = [ArmKey { site: 40, arm: 1 }];
    // As the replay does, per copied object: copy, then restore the scope.
    let copy = |fb: &mut mapal_ir::FnBuilder<'_>| {
        let scope = fb.inline_scope();
        fb.copying(Stamp {
            at: &[],
            arms: &old,
            site: None,
        });
        let o = fb
            .binop(Operation::Add, x, x, Dest::Fresh(None), L)
            .unwrap();
        fb.set_inline_scope(scope);
        o
    };
    let a = copy(&mut fb);
    let b2 = copy(&mut fb);
    // A call in arm 0 of a fresh site, its callee's body copied into it.
    let s = fb.new_guard_site();
    fb.enter_arm(s, 0);
    let scope = fb.inline_scope();
    fb.enter_call(3);
    let c = copy(&mut fb);
    fb.set_inline_scope(scope);
    fb.leave_arm();
    fb.output(c, None, L).unwrap();
    fb.finish().unwrap();
    let ir = b.seal(f).unwrap();
    let w = |o: ObjectId| ir.in_edges(o)[0];
    // One copy (this function's body): one new name for old site 40.
    assert_eq!(ir.arm_at(w(a)), ir.arm_at(w(b2)));
    assert_ne!(ir.arm_at(w(a))[0].site, 40);
    // The inlined copy: the call's arm, then old site 40 renamed afresh.
    let inl = ir.arm_at(w(c));
    assert_eq!(inl.len(), 2);
    assert_eq!(inl[0], ArmKey { site: s, arm: 0 });
    assert_eq!(inl[1].arm, 1);
    assert_ne!(inl[1].site, ir.arm_at(w(a))[0].site);
}

/// `arm_traps`: the arm's division by a parameter may trap wherever it runs
/// (the stamp keeps it in its arm); the arm's `d + 1` and the morphisms
/// outside every arm are not in it.
#[test]
fn arm_traps_holds_an_arms_trap_capable_work() {
    let (ir, f, div) = unused_line();
    let traps = ir.arm_traps(f);
    assert!(traps.contains_key(div), "{traps:?}");
    assert_eq!(traps.len(), 1, "{traps:?}");
    for (m, x) in ir.morphisms() {
        if x.op == Operation::Add || ir.arm_at(m).is_empty() {
            assert!(!traps.contains_key(m), "{m:?} {:?}", x.op);
        }
    }
}
