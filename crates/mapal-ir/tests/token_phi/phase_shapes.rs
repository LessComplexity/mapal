//! Step-2 review, round 2: acting arms in a loop body whose dead lines read
//! body values (the trip's phase they are computed in), an arm reading what
//! its own loop writes on leaving (I3), and an arm's input written after a
//! clock read its `Phi` precedes (the clock fence). Each loop shape has a
//! flat twin: the same statements once, the counter `x`.

use mapal_ir::{CategoryIr, Dest, IrError, ObjectId, Operation, Value};

use super::shapes::*;

/// `-1.0`, below every clock reading.
fn below(fx: &mut Fx<'_>) -> ObjectId {
    let l = fx.loc();
    fx.fb.constant(Value::F64(-1.0), l).unwrap()
}

/// `-> time -> ms; (ms > -1.0) -> { a } else { b }`, unused: the token
/// after the clock.
fn dead_guard(fx: &mut Fx<'_>, t: ObjectId, a: ObjectId, b: ObjectId) -> ObjectId {
    let p = fx.clock(t);
    let tok = fx.proj(p, 0);
    let ms = fx.proj(p, 1);
    let k = below(fx);
    let y = fx.bin(Operation::Gt, ms, k);
    let _dead = fx.phi(a, b, y);
    tok
}

/// q2: `i * 7 -> w; i > 0 -> { -true-> <dead guard on w> -false-> <dead
/// guard on w> }; i -> println` — `w` read only by the dead lines of both
/// arms (no arm owns it) — for `i < 3`, then `9 -> println`. Flat: `i = x`.
pub fn shared_body_value(in_loop: bool) -> CategoryIr {
    program(None, move |fx, t, x, _| {
        let body = |fx: &mut Fx<'_>, t: ObjectId, i: ObjectId| {
            let w = fx.cmp(Operation::Mul, i, 7);
            let c = fx.cmp(Operation::Gt, i, 0);
            let a = dead_guard(fx, t, w, w);
            let b = dead_guard(fx, t, w, w);
            let j = fx.phi(a, b, c);
            fx.print(j, i)
        };
        let t = match in_loop {
            true => fx.counted(t, 3, &body, None),
            false => body(fx, t, x),
        };
        fx.print_lit(t, 9)
    })
    .unwrap()
}

/// A counted loop of two trips over `(token, i, s)` from `(t, 0, 0)`: `s +
/// i -> s2` (the carried state: the next state reads it, nothing in the
/// exit cone does), `arm(fx, token, i, s2)` the trip's token. Its exit
/// token.
fn carried(fx: &mut Fx<'_>, t: ObjectId, arm: Block4<'_>) -> ObjectId {
    let zero = fx.lit(0);
    let l = fx.loc();
    let init = fx.fb.pack(&[t, zero, zero], Dest::Fresh(None), l).unwrap();
    let lh = fx.fb.begin_loop(init, l).unwrap();
    let m = fx.fb.merge_of(&lh);
    let tt = fx.proj(m, 0);
    let i = fx.proj(m, 1);
    let s = fx.proj(m, 2);
    let s2 = fx.bin(Operation::Add, s, i);
    let j = arm(fx, tt, i, s2);
    let one = fx.lit(1);
    let i2 = fx.bin(Operation::Add, i, one);
    let go = fx.cmp(Operation::Lt, i2, 2);
    let l = fx.loc();
    let next = fx.fb.pack(&[j, i2, s2], Dest::Fresh(None), l).unwrap();
    fx.fb.loop_back(&lh, next, go, l).unwrap();
    let out = fx.fb.loop_exit(&lh, j, go, Dest::Fresh(None), l).unwrap();
    fx.fb.end_loop(lh).unwrap();
    out
}

/// `(fx, token, i, s2) → token`.
type Block4<'b> = &'b dyn for<'x, 'y> Fn(&'y mut Fx<'x>, ObjectId, ObjectId, ObjectId) -> ObjectId;

/// q2f: [`carried`], the arm `i > 0 -> { -> time -> ms; (ms > -1.0) -> {
/// 100 / (s2 - 1) } else { 0 } }` (unused), then `i -> println`; then `9 ->
/// println`. On trip 1 `s2` is 1: the arm divides by zero. Flat: `i = s2 =
/// x`.
pub fn dead_guard_on_the_next_state(in_loop: bool) -> CategoryIr {
    program(None, move |fx, t, x, _| {
        let arm = |fx: &mut Fx<'_>, t: ObjectId, i: ObjectId, s2: ObjectId| {
            let c = fx.cmp(Operation::Gt, i, 0);
            let d = fx.cmp(Operation::Sub, s2, 1);
            let h = fx.lit(100);
            let q = fx.bin(Operation::Div, h, d);
            let z = fx.lit(0);
            let a = dead_guard(fx, t, q, z);
            let j = fx.phi(a, t, c);
            fx.print(j, i)
        };
        let t = match in_loop {
            true => carried(fx, t, &arm),
            false => arm(fx, t, x, x),
        };
        fx.print_lit(t, 9)
    })
    .unwrap()
}

/// q2g: as [`dead_guard_on_the_next_state`], the arm reading `path`
/// (`[i32; 2]`) and an unused `a[0] / (s2 - 1)` — a plain dead line.
pub fn dead_line_on_the_next_state(in_loop: bool, path: &str) -> CategoryIr {
    program(None, move |fx, t, x, _| {
        let arm = |fx: &mut Fx<'_>, t: ObjectId, i: ObjectId, s2: ObjectId| {
            let c = fx.cmp(Operation::Gt, i, 0);
            let p = fx.read(t, path);
            let a = fx.proj(p, 0);
            let arr = fx.proj(p, 1);
            let k0 = fx.lit(0);
            let l = fx.loc();
            let e = fx.fb.index(arr, k0, Dest::Fresh(None), l).unwrap();
            let d = fx.cmp(Operation::Sub, s2, 1);
            let _dead = fx.bin(Operation::Div, e, d);
            let j = fx.phi(a, t, c);
            fx.print(j, i)
        };
        let t = match in_loop {
            true => carried(fx, t, &arm),
            false => arm(fx, t, x, x),
        };
        fx.print_lit(t, 9)
    })
    .unwrap()
}

/// q1b: a loop over `(token, i)` whose one exit is the merge's `(token, i)`
/// (the merge's token forks three ways: the arm's clock, the passing arm,
/// the exit); the arm (`i >= 0`) reads the clock and, `dead`, an unused
/// `(ms > -1.0) -> { d } else { d }` with `d = i_out * i_out` computed after
/// the loop from its exit — written after every trip's meet. Prints `d`.
pub fn arm_reads_its_loops_exit(dead: bool) -> Result<CategoryIr, IrError> {
    program(None, move |fx, t, _x, _| {
        let zero = fx.lit(0);
        let l = fx.loc();
        let init = fx.fb.pack(&[t, zero], Dest::Fresh(None), l).unwrap();
        let lh = fx.fb.begin_loop(init, l).unwrap();
        let m = fx.fb.merge_of(&lh);
        let tt = fx.proj(m, 0);
        let i = fx.proj(m, 1);
        let one = fx.lit(1);
        let i2 = fx.bin(Operation::Add, i, one);
        let go = fx.cmp(Operation::Lt, i, 3);
        let l = fx.loc();
        let payload = fx.fb.pack(&[tt, i], Dest::Fresh(None), l).unwrap();
        let ex = fx
            .fb
            .loop_exit(&lh, payload, go, Dest::Fresh(None), l)
            .unwrap();
        let c = fx.cmp(Operation::Ge, i, 0);
        let p = fx.clock(tt);
        let a = fx.proj(p, 0);
        let ms = fx.proj(p, 1);
        let j = fx.phi(a, tt, c);
        let l = fx.loc();
        let next = fx.fb.pack(&[j, i2], Dest::Fresh(None), l).unwrap();
        fx.fb.loop_back(&lh, next, go, l).unwrap();
        fx.fb.end_loop(lh).unwrap();
        let tok = fx.proj(ex, 0);
        let i_out = fx.proj(ex, 1);
        let d = fx.bin(Operation::Mul, i_out, i_out);
        if dead {
            let k = below(fx);
            let y = fx.bin(Operation::Gt, ms, k);
            let _dead = fx.phi(d, d, y);
        }
        fx.print(tok, d)
    })
}

/// q4: `x > 0 -> { -> time -> ms; (ms > -1.0) -> { late } else { late } }`
/// (unused), `-> time` after the meet, then `x > 7 -> late` written after
/// that clock; prints 7. In a loop body (`i < 3`, `i` for `x`, printing `i`
/// each trip, then 9) the second clock is a trip's.
pub fn gate_input_after_a_later_clock(in_loop: bool) -> CategoryIr {
    program(None, move |fx, t, x, _| {
        let body = |fx: &mut Fx<'_>, t: ObjectId, v: ObjectId| {
            let c = fx.cmp(Operation::Gt, v, 0);
            let p = fx.clock(t);
            let a = fx.proj(p, 0);
            let ms = fx.proj(p, 1);
            let j = fx.phi(a, t, c);
            let q = fx.clock(j);
            let b = fx.proj(q, 0);
            let late = fx.cmp(Operation::Gt, v, 7);
            let k = below(fx);
            let y = fx.bin(Operation::Gt, ms, k);
            let _dead = fx.phi(late, late, y);
            b
        };
        match in_loop {
            true => {
                let each = |fx: &mut Fx<'_>, t: ObjectId, i: ObjectId| {
                    let b = body(fx, t, i);
                    fx.print(b, i)
                };
                let t = fx.counted(t, 3, &each, None);
                fx.print_lit(t, 9)
            }
            false => {
                let b = body(fx, t, x);
                fx.print_lit(b, 7)
            }
        }
    })
    .unwrap()
}
