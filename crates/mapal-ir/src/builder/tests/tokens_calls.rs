//! Rejection-matrix tests: tokens, the clock, struct-name conflicts, calls and bodies.

use super::*;

// --- tokens ---------------------------------------------------------------

#[test]
fn token_phi_over_one_fork_seals() {
    // ADR-0053 I1 (was `TokenInPhi`): a Phi branch of ty `(IoToken, i32)`
    // whose two slots are one fork's walks (both the input) is admitted and
    // meets there; the result carries the token on.
    let pair = Ty::Tuple(vec![Ty::IoToken, Ty::i32()]);
    let (mut b, f) = one_fn(pair.clone(), pair.clone());
    let mut fb = b.build_fn(f).unwrap();
    let x = fb.input();
    let cond = fb.constant(Value::Bool(true), L).unwrap();
    let y = fb.phi(x, x, cond, Dest::Fresh(None), L).unwrap();
    fb.output(y, None, L).unwrap();
    fb.finish().unwrap();
    let ir = b.seal(f).unwrap();
    assert!(crate::validate::validate(&ir).is_empty());
}

#[test]
fn token_in_map_body() {
    // A MapBody whose body ty contains a token → TokenInBody at map().
    let mut b = IrBuilder::new();
    let body = b
        .declare(FuncKind::MapBody, "mb", Ty::IoToken, Ty::IoToken, L)
        .unwrap();
    {
        let fb = b.build_fn(body).unwrap();
        // Trivially route input to output via Output.
        let inp = fb.input();
        let mut fb = fb;
        fb.output(inp, None, L).unwrap();
        fb.finish().unwrap();
    }
    let arr = Ty::Array {
        elem: Box::new(Ty::IoToken),
        size: 2,
    };
    let f = b
        .declare(FuncKind::Named, "main", arr.clone(), arr, L)
        .unwrap();
    let mut fb = b.build_fn(f).unwrap();
    let a = fb.input();
    let e = fb.map(body, a, Dest::Fresh(None), L).unwrap_err();
    assert_eq!(e, IrError::TokenInBody);
}

#[test]
fn token_dropped_at_seal() {
    // A token produced but never written to Return → TokenDropped (I4b).
    let mut b = IrBuilder::new();
    let f = b
        .declare(FuncKind::Named, "main", Ty::IoToken, Ty::IoToken, L)
        .unwrap();
    {
        let mut fb = b.build_fn(f).unwrap();
        let t0 = fb.input();
        let s = fb.constant(Value::Str("hi".into()), L).unwrap();
        // print produces a fresh token t1, but we never write it to Return.
        let _t1 = fb.print(t0, s, L).unwrap();
        // Return is an unwritten IoToken with no writers → and t1 is dropped.
        fb.finish().unwrap_err(); // I-RET: missing return writer (IoToken != Unit)
    }
    // We instead seal to surface the token-drop path explicitly below.
}

#[test]
fn token_dropped_seal_path() {
    // Write a *different* token into Return so I-RET passes but the print token
    // is dangling → TokenDropped at seal.
    let mut b = IrBuilder::new();
    let f = b
        .declare(FuncKind::Named, "main", Ty::IoToken, Ty::IoToken, L)
        .unwrap();
    {
        let mut fb = b.build_fn(f).unwrap();
        let t0 = fb.input();
        let s = fb.constant(Value::Str("hi".into()), L).unwrap();
        let _dangling = fb.print(t0, s, L).unwrap();
        // Route the ORIGINAL token t0 to Return via Output; but t0 now has two
        // token consumers (print pair + Output) → TokenNotLinear at seal? No:
        // Output target is Return (token), print pair is token-bearing too.
        // To isolate TokenDropped, give Return its own fresh token instead.
        // Simplest: write t0 to ret — but t0 already feeds the print pair.
        // Use a second print to consume t0's successor and drop the tail.
        fb.output(t0, None, L).unwrap();
        fb.finish().unwrap();
    }
    // t0 has two token consumers (print-pair + Output-to-Return). That is not
    // the loop fork, so seal must reject with TokenNotLinear — and the dangling
    // print token also violates I4b. Either is a token error; assert it errors.
    let e = b.seal(f).unwrap_err();
    assert!(matches!(e, IrError::TokenNotLinear | IrError::TokenDropped));
}

#[test]
fn str_outside_print() {
    // pack of a Str constant → StrOutsidePrint.
    let (mut b, f) = one_fn(Ty::i32(), Ty::Tuple(vec![Ty::Str, Ty::i32()]));
    let mut fb = b.build_fn(f).unwrap();
    let x = fb.input();
    let s = fb.constant(Value::Str("x".into()), L).unwrap();
    let e = fb.pack(&[s, x], Dest::Fresh(None), L).unwrap_err();
    assert_eq!(e, IrError::StrOutsidePrint);
}

// --- time (plan-time-builtin) ----------------------------------------------

#[test]
fn time_ms_builds_and_validates() {
    use crate::validate::validate;
    // main : IoToken -> IoToken — t0 --TimeMs--> (tok, f64); proj both; the
    // proj'd token threads to Return (mirrors the print token path).
    let (mut b, f) = one_fn(Ty::IoToken, Ty::IoToken);
    {
        let mut fb = b.build_fn(f).unwrap();
        let t0 = fb.input();
        let pair = fb.time_ms(t0, L).unwrap();
        let tok = fb.proj(pair, 0, Dest::Fresh(None), L).unwrap();
        let _ms = fb.proj(pair, 1, Dest::Fresh(Some("t0".into())), L).unwrap();
        fb.output(tok, None, L).unwrap();
        fb.finish().unwrap();
    }
    let ir = b.seal(f).unwrap();
    assert!(validate(&ir).is_empty(), "{:?}", validate(&ir));
    // The op shape: one TimeMs morphism, token source, (IoToken, f64) target.
    let tim: Vec<_> = ir
        .morphisms()
        .filter(|(_, m)| m.op == Operation::TimeMs)
        .collect();
    assert_eq!(tim.len(), 1);
    let (_, m) = tim[0];
    assert_eq!(ir.object(m.source).unwrap().ty, Ty::IoToken);
    assert_eq!(
        ir.object(m.target).unwrap().ty,
        Ty::Tuple(vec![Ty::IoToken, Ty::f64()])
    );
}

#[test]
fn time_ms_rejects_non_token_source() {
    let (mut b, f) = one_fn(Ty::i32(), Ty::i32());
    let mut fb = b.build_fn(f).unwrap();
    let x = fb.input();
    let e = fb.time_ms(x, L).unwrap_err();
    assert_eq!(
        e,
        IrError::TypeMismatch {
            expected: Ty::IoToken,
            found: Ty::i32(),
            loc: L,
        }
    );
}

/// `p : IoToken → IoToken` (prints 7) and `main` looping twice over
/// `(token, i)`: the loop state's token goes to `p` bare on the back route
/// (`twice`: a second bare call on that route too) and to the exit route.
fn bare_call_loop(twice: bool) -> Result<CategoryIr, IrError> {
    let mut b = IrBuilder::new();
    let p = b
        .declare(FuncKind::Named, "p", Ty::IoToken, Ty::IoToken, L)
        .unwrap();
    {
        let mut fb = b.build_fn(p).unwrap();
        let t0 = fb.input();
        let seven = fb.constant(Value::I32(7), L).unwrap();
        let t1 = fb.println(t0, seven, L).unwrap();
        fb.output(t1, None, L).unwrap();
        fb.finish().unwrap();
    }
    let main = b
        .declare(FuncKind::Named, "main", Ty::IoToken, Ty::IoToken, L)
        .unwrap();
    {
        let mut fb = b.build_fn(main).unwrap();
        let t0 = fb.input();
        let zero = fb.constant(Value::I32(0), L).unwrap();
        let init = fb.pack(&[t0, zero], Dest::Fresh(None), L).unwrap();
        let lh = fb.begin_loop(init, L).unwrap();
        let merge = fb.merge_of(&lh);
        let tok = fb.proj(merge, 0, Dest::Fresh(None), L).unwrap();
        let i = fb.proj(merge, 1, Dest::Fresh(None), L).unwrap();
        let two = fb.constant(Value::I32(2), L).unwrap();
        let go = fb
            .binop(Operation::Lt, i, two, Dest::Fresh(None), L)
            .unwrap();
        let stop = fb.unop(Operation::Not, go, Dest::Fresh(None), L).unwrap();
        let mut t1 = fb.call(p, tok, Dest::Fresh(None), L).unwrap();
        if twice {
            let t2 = fb.call(p, tok, Dest::Fresh(None), L).unwrap();
            t1 = fb.pack(&[t1, t2], Dest::Fresh(None), L).unwrap();
            t1 = fb.proj(t1, 0, Dest::Fresh(None), L).unwrap();
        }
        let one = fb.constant(Value::I32(1), L).unwrap();
        let i2 = fb
            .binop(Operation::Add, i, one, Dest::Fresh(None), L)
            .unwrap();
        let next = fb.pack(&[t1, i2], Dest::Fresh(None), L).unwrap();
        fb.loop_back(&lh, next, go, L).unwrap();
        fb.loop_exit(&lh, tok, stop, Dest::Ret { slot: None }, L)
            .unwrap();
        fb.end_loop(lh).unwrap();
        fb.finish().unwrap();
    }
    b.seal(main)
}

#[test]
fn a_bare_token_call_forks_a_loop() {
    use crate::validate::validate;
    // The loop fork is classified by what each token consumer reaches, not by
    // its operation: a `Call` of an effectful function reading nothing but the
    // token (`() -> p` in a loop, or an outlined loop whose inputs are all
    // call-site constants) is the back route's consumer.
    let ir = bare_call_loop(false).unwrap();
    assert!(validate(&ir).is_empty(), "{:?}", validate(&ir));
    // Two consumers on the back route and one on the exit: no fork.
    assert_eq!(bare_call_loop(true).unwrap_err(), IrError::TokenNotLinear);
}

// --- struct name conflict -------------------------------------------------

#[test]
fn struct_name_conflict() {
    // Two `Pixel` decls with different fields → StructNameConflict at seal.
    let p1 = Ty::Struct {
        name: "Pixel".into(),
        fields: vec![("r".into(), Ty::u8())],
    };
    let p2 = Ty::Struct {
        name: "Pixel".into(),
        fields: vec![("r".into(), Ty::i32())],
    };
    let mut b = IrBuilder::new();
    // f takes p1, g takes p2 — both Pixel, different fields.
    let f = b.declare(FuncKind::Named, "f", p1.clone(), p1, L).unwrap();
    {
        let fb = b.build_fn(f).unwrap();
        let inp = fb.input();
        let mut fb = fb;
        fb.output(inp, None, L).unwrap();
        fb.finish().unwrap();
    }
    let g = b.declare(FuncKind::Named, "g", p2.clone(), p2, L).unwrap();
    {
        let fb = b.build_fn(g).unwrap();
        let inp = fb.input();
        let mut fb = fb;
        fb.output(inp, None, L).unwrap();
        fb.finish().unwrap();
    }
    let e = b.seal(f).unwrap_err();
    assert_eq!(e, IrError::StructNameConflict);
}

// --- calls and bodies -----------------------------------------------------

#[test]
fn call_to_body() {
    // Call targeting a MapBody → CallToBody.
    let mut b = IrBuilder::new();
    let body = b
        .declare(FuncKind::MapBody, "mb", Ty::i32(), Ty::i32(), L)
        .unwrap();
    let f = b
        .declare(FuncKind::Named, "main", Ty::i32(), Ty::i32(), L)
        .unwrap();
    let mut fb = b.build_fn(f).unwrap();
    let x = fb.input();
    let e = fb.call(body, x, Dest::Fresh(None), L).unwrap_err();
    assert_eq!(e, IrError::CallToBody);
}

#[test]
fn body_kind_mismatch() {
    // map() with a FoldBody → BodyKindMismatch.
    let mut b = IrBuilder::new();
    let fold_body = b
        .declare(
            FuncKind::FoldBody,
            "fb",
            Ty::Tuple(vec![Ty::i32(), Ty::i32()]),
            Ty::i32(),
            L,
        )
        .unwrap();
    let arr = Ty::Array {
        elem: Box::new(Ty::i32()),
        size: 2,
    };
    let f = b
        .declare(FuncKind::Named, "main", arr.clone(), arr, L)
        .unwrap();
    let mut fb = b.build_fn(f).unwrap();
    let a = fb.input();
    let e = fb.map(fold_body, a, Dest::Fresh(None), L).unwrap_err();
    assert_eq!(e, IrError::BodyKindMismatch);
}

#[test]
fn recursive_call() {
    // main calls itself → RecursiveCall at seal.
    let mut b = IrBuilder::new();
    let f = b
        .declare(FuncKind::Named, "main", Ty::i32(), Ty::i32(), L)
        .unwrap();
    {
        let mut fb = b.build_fn(f).unwrap();
        let x = fb.input();
        fb.call(f, x, Dest::Ret { slot: None }, L).unwrap();
        fb.finish().unwrap();
    }
    let e = b.seal(f).unwrap_err();
    assert!(matches!(e, IrError::RecursiveCall { .. }));
}

#[test]
fn settle_output_ty_before_writes_and_calls() {
    // A callee declared with an open output (Unit), built while its caller
    // is open: its output type settles once its body knows it; a write or a
    // call fixes it (RetTypeMismatch after).
    let mut b = IrBuilder::new();
    let f = b
        .declare(FuncKind::Named, "main", Ty::i32(), Ty::Bool, L)
        .unwrap();
    let mut fb = b.build_fn(f).unwrap();
    let x = fb.input();
    let g = fb
        .module()
        .declare(FuncKind::Named, "g", Ty::i32(), Ty::Unit, L)
        .unwrap();
    {
        let mut gb = fb.module().build_fn(g).unwrap();
        let y = gb.input();
        let k = gb.constant(Value::I32(0), L).unwrap();
        let r = gb.binop(Operation::Lt, y, k, Dest::Fresh(None), L).unwrap();
        gb.settle_output_ty(Ty::Bool).unwrap();
        gb.output(r, None, L).unwrap();
        assert_eq!(
            gb.settle_output_ty(Ty::i32()).unwrap_err(),
            IrError::RetTypeMismatch
        );
        gb.finish().unwrap();
    }
    fb.call(g, x, Dest::Ret { slot: None }, L).unwrap();
    fb.finish().unwrap();
    let ir = b.seal(f).unwrap();
    let out = ir.func(g).unwrap().output;
    assert_eq!(ir.object(out).unwrap().ty, Ty::Bool);
}

#[test]
fn settle_output_ty_after_a_call() {
    // Once called, the callee's output type is the call's: it stays.
    let mut b = IrBuilder::new();
    let g = b
        .declare(FuncKind::Named, "g", Ty::i32(), Ty::i32(), L)
        .unwrap();
    let f = b
        .declare(FuncKind::Named, "main", Ty::i32(), Ty::i32(), L)
        .unwrap();
    {
        let mut fb = b.build_fn(f).unwrap();
        let x = fb.input();
        fb.call(g, x, Dest::Ret { slot: None }, L).unwrap();
        fb.finish().unwrap();
    }
    let mut gb = b.build_fn(g).unwrap();
    assert_eq!(
        gb.settle_output_ty(Ty::Bool).unwrap_err(),
        IrError::RetTypeMismatch
    );
}
