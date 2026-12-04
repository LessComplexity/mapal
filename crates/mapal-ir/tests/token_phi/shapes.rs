//! Builder shapes of guards whose arms act (ADR-0053 step 2): a small DSL
//! over `FnBuilder` with distinct source positions (so `fence_clocks` sees
//! the written order), and `main : (IoToken, i32) → IoToken`.

use mapal_ir::{
    CategoryIr, Dest, FnBuilder, FuncId, FuncKind, IrBuilder, IrError, ObjectId, Operation,
    SourceLoc, Ty, Value,
};

/// A block of statements: `(fx, token, value) → token`.
pub type Block<'a, 'b> = &'b dyn Fn(&mut Fx<'a>, ObjectId, ObjectId) -> ObjectId;

/// A function's body over any builder: `(fx, token, x) → token`.
pub type Body<'b> = &'b dyn for<'x, 'y> Fn(&'y mut Fx<'x>, ObjectId, ObjectId) -> ObjectId;

/// One function under construction: the builder and a running position.
pub struct Fx<'a> {
    pub fb: FnBuilder<'a>,
    at: u32,
}

impl<'a> Fx<'a> {
    pub fn new(fb: FnBuilder<'a>, at: u32) -> Self {
        Fx { fb, at }
    }

    /// The next source position (each statement its own).
    pub fn loc(&mut self) -> SourceLoc {
        self.at += 2;
        SourceLoc {
            start: self.at,
            end: self.at + 1,
        }
    }

    pub fn lit(&mut self, v: i32) -> ObjectId {
        let l = self.loc();
        self.fb.constant(Value::I32(v), l).unwrap()
    }

    pub fn print(&mut self, tok: ObjectId, v: ObjectId) -> ObjectId {
        let l = self.loc();
        self.fb.println(tok, v, l).unwrap()
    }

    pub fn print_lit(&mut self, tok: ObjectId, v: i32) -> ObjectId {
        let c = self.lit(v);
        self.print(tok, c)
    }

    pub fn bin(&mut self, op: Operation, a: ObjectId, b: ObjectId) -> ObjectId {
        let l = self.loc();
        self.fb.binop(op, a, b, Dest::Fresh(None), l).unwrap()
    }

    pub fn cmp(&mut self, op: Operation, a: ObjectId, k: i32) -> ObjectId {
        let c = self.lit(k);
        self.bin(op, a, c)
    }

    pub fn proj(&mut self, p: ObjectId, k: u32) -> ObjectId {
        let l = self.loc();
        self.fb.proj(p, k, Dest::Fresh(None), l).unwrap()
    }

    /// `-> time`: the token and the milliseconds' `(token, ms)` pair.
    pub fn clock(&mut self, tok: ObjectId) -> ObjectId {
        let l = self.loc();
        self.fb.time_ms(tok, l).unwrap()
    }

    /// A `read` of `[i32; 2]` from `path`: the `(token, array)` pair.
    pub fn read(&mut self, tok: ObjectId, path: &str) -> ObjectId {
        let l = self.loc();
        let p = self.fb.constant(Value::Str(path.into()), l).unwrap();
        let ty = Ty::Array {
            elem: Box::new(Ty::i32()),
            size: 2,
        };
        self.fb.read(tok, p, &ty, l).unwrap()
    }

    pub fn phi(&mut self, a: ObjectId, b: ObjectId, c: ObjectId) -> ObjectId {
        let l = self.loc();
        self.fb.phi(a, b, c, Dest::Fresh(None), l).unwrap()
    }

    /// `trips` trips (≥ 1) over `(token, i)`: `body` before the routing (every
    /// trip, the exit trip included), `jump` on the back route only.
    pub fn counted(
        &mut self,
        tok: ObjectId,
        trips: i32,
        body: Block<'a, '_>,
        jump: Option<Block<'a, '_>>,
    ) -> ObjectId {
        let zero = self.lit(0);
        let l = self.loc();
        let init = self.fb.pack(&[tok, zero], Dest::Fresh(None), l).unwrap();
        let lh = self.fb.begin_loop(init, l).unwrap();
        let m = self.fb.merge_of(&lh);
        let t = self.proj(m, 0);
        let i = self.proj(m, 1);
        let t = body(self, t, i);
        let one = self.lit(1);
        let i2 = self.bin(Operation::Add, i, one);
        // Both routes read `go`: `LoopBack` fires on true, `LoopExit` on false.
        let go = self.cmp(Operation::Lt, i2, trips);
        let tj = match jump {
            Some(j) => j(self, t, i),
            None => t,
        };
        let l = self.loc();
        let next = self.fb.pack(&[tj, i2], Dest::Fresh(None), l).unwrap();
        self.fb.loop_back(&lh, next, go, l).unwrap();
        let out = self.fb.loop_exit(&lh, t, go, Dest::Fresh(None), l).unwrap();
        self.fb.end_loop(lh).unwrap();
        out
    }
}

/// The `(IoToken, i32)` input type of `main`.
pub fn main_in() -> Ty {
    Ty::Tuple(vec![Ty::IoToken, Ty::i32()])
}

/// `main : (IoToken, i32) → IoToken`, its body `body(fx, token, x)`
/// returning the last token; `helper` (if any) is `h : (IoToken, i32) →
/// IoToken`, built first and passed to `body`.
pub fn program(
    helper: Option<Body<'_>>,
    body: impl FnOnce(&mut Fx<'_>, ObjectId, ObjectId, Option<FuncId>) -> ObjectId,
) -> Result<CategoryIr, IrError> {
    let mut b = IrBuilder::new();
    let h = helper.map(|hb| {
        let h = b
            .declare(FuncKind::Named, "h", main_in(), Ty::IoToken, loc0())
            .unwrap();
        let fb = b.build_fn(h).unwrap();
        let mut fx = Fx::new(fb, 1000);
        let inp = fx.fb.input();
        let t = fx.proj(inp, 0);
        let x = fx.proj(inp, 1);
        let t = hb(&mut fx, t, x);
        let l = fx.loc();
        fx.fb.output(t, None, l).unwrap();
        fx.fb.finish().unwrap();
        h
    });
    let f = b
        .declare(FuncKind::Named, "main", main_in(), Ty::IoToken, loc0())
        .unwrap();
    {
        let fb = b.build_fn(f).unwrap();
        let mut fx = Fx::new(fb, 0);
        let inp = fx.fb.input();
        let t = fx.proj(inp, 0);
        let x = fx.proj(inp, 1);
        let t = body(&mut fx, t, x, h);
        let l = fx.loc();
        fx.fb.output(t, None, l).unwrap();
        fx.fb.finish().unwrap();
    }
    b.seal(f)
}

/// A call of `h` on `(tok, v)`.
pub fn call(fx: &mut Fx<'_>, h: FuncId, tok: ObjectId, v: ObjectId) -> ObjectId {
    let l = fx.loc();
    let arg = fx.fb.pack(&[tok, v], Dest::Fresh(None), l).unwrap();
    fx.fb.call(h, arg, Dest::Fresh(None), l).unwrap()
}

pub fn loc0() -> SourceLoc {
    SourceLoc { start: 0, end: 0 }
}

/// `if x > 0 { 1 } else { 0 }` printed, then `9`.
pub fn print_arms() -> CategoryIr {
    program(None, |fx, t, x, _| {
        let c = fx.cmp(Operation::Gt, x, 0);
        let a = fx.print_lit(t, 1);
        let b = fx.print_lit(t, 0);
        let j = fx.phi(a, b, c);
        fx.print_lit(j, 9)
    })
    .unwrap()
}

/// The `main` function of a sealed program.
pub fn main_of(ir: &CategoryIr) -> FuncId {
    ir.entry()
}

/// A pure counted loop of `trips` trips over `(i, s)` from `(0, s0)` (`s0`:
/// 0 when `None`): each trip adds `i`, or with `trap = Some(k)` adds
/// `60 / (i - k)` (it traps on trip `k`). Its exit value `s`.
pub fn sum_loop(fx: &mut Fx<'_>, s0: Option<ObjectId>, trips: i32, trap: Option<i32>) -> ObjectId {
    let zero = fx.lit(0);
    let s0 = s0.unwrap_or(zero);
    let l = fx.loc();
    let init = fx.fb.pack(&[zero, s0], Dest::Fresh(None), l).unwrap();
    let lh = fx.fb.begin_loop(init, l).unwrap();
    let m = fx.fb.merge_of(&lh);
    let i = fx.proj(m, 0);
    let s = fx.proj(m, 1);
    let q = match trap {
        Some(k) => {
            let k = fx.lit(k);
            let d = fx.bin(Operation::Sub, i, k);
            let n = fx.lit(60);
            fx.bin(Operation::Div, n, d)
        }
        None => i,
    };
    let s2 = fx.bin(Operation::Add, s, q);
    let one = fx.lit(1);
    let i2 = fx.bin(Operation::Add, i, one);
    let go = fx.cmp(Operation::Lt, i2, trips);
    let l = fx.loc();
    let next = fx.fb.pack(&[i2, s2], Dest::Fresh(None), l).unwrap();
    fx.fb.loop_back(&lh, next, go, l).unwrap();
    let out = fx.fb.loop_exit(&lh, s2, go, Dest::Fresh(None), l).unwrap();
    fx.fb.end_loop(lh).unwrap();
    out
}

/// Step-2 review p3: the arm reads the clock, and a dead pure guard on its
/// milliseconds (`ms > 5.0`) selects between `x > 7` twice — a value written
/// after the guard, which reads nothing of the meet. Prints 7 after the meet.
pub fn written_after_the_guard() -> CategoryIr {
    program(None, |fx, t, x, _| {
        let c = fx.cmp(Operation::Gt, x, 0);
        let p = fx.clock(t);
        let a = fx.proj(p, 0);
        let ms = fx.proj(p, 1);
        let j = fx.phi(a, t, c);
        let late = fx.cmp(Operation::Gt, x, 7);
        let l = fx.loc();
        let five = fx.fb.constant(Value::F64(5.0), l).unwrap();
        let y = fx.bin(Operation::Gt, ms, five);
        let _dead = fx.phi(late, late, y);
        fx.print_lit(j, 7)
    })
    .unwrap()
}

/// Step-2 review p4a (lowerable once statement guards land): `s` from a pure
/// sum written before the guard and printed after it; the arm reads the clock
/// and a dead `(ms > 5.0) -> { -true-> s -false-> s }` reads `s`. `s`'s
/// `LoopEnter` is deferred until nothing else is ready — after the `Phi`,
/// were the `Phi` not to follow its arms' inputs.
pub fn dead_guard_on_a_loop_result() -> CategoryIr {
    program(None, |fx, t, x, _| {
        let s = sum_loop(fx, None, 3, None);
        let c = fx.cmp(Operation::Gt, x, 0);
        let p = fx.clock(t);
        let a = fx.proj(p, 0);
        let ms = fx.proj(p, 1);
        let l = fx.loc();
        let five = fx.fb.constant(Value::F64(5.0), l).unwrap();
        let b = fx.bin(Operation::Gt, ms, five);
        let _dead = fx.phi(s, s, b);
        let j = fx.phi(a, t, c);
        fx.print(j, s)
    })
    .unwrap()
}

/// Step-2 review p4b: as [`dead_guard_on_a_loop_result`], the arm reading
/// `path` (`[i32; 2]`) and a dead `a[0] + s`.
pub fn dead_sum_with_a_read(path: &str) -> CategoryIr {
    program(None, |fx, t, x, _| {
        let s = sum_loop(fx, None, 3, None);
        let c = fx.cmp(Operation::Gt, x, 0);
        let p = fx.read(t, path);
        let a = fx.proj(p, 0);
        let arr = fx.proj(p, 1);
        let k0 = fx.lit(0);
        let l = fx.loc();
        let e = fx.fb.index(arr, k0, Dest::Fresh(None), l).unwrap();
        let _dead = fx.bin(Operation::Add, e, s);
        let j = fx.phi(a, t, c);
        fx.print(j, s)
    })
    .unwrap()
}

/// Step-2 review p5 (P2 in an arm's loop), as source writes it: `s1` a pure
/// sum, `s2 = s1 + Σ 60 / (i − 2)` (it traps on its third trip; its
/// `LoopEnter` waits for `s1`), then `s2 > 0 -> { -true-> loop i < 2 { i ->
/// println } }`. The arm's loop is ready at once, so its trips sit before
/// `s2`'s division in `topo_order`; the `Phi` waits for `s2`. The oracle
/// traps before the guard: nothing prints.
pub fn arm_loop_before_a_trap() -> CategoryIr {
    program(None, |fx, t, _x, _| {
        let s1 = sum_loop(fx, None, 2, None);
        let s2 = sum_loop(fx, Some(s1), 4, Some(2));
        let c = fx.cmp(Operation::Gt, s2, 0);
        let body = |fx: &mut Fx<'_>, t, i| fx.print(t, i);
        let a = fx.counted(t, 2, &body, None);
        let j = fx.phi(a, t, c);
        fx.print_lit(j, 9)
    })
    .unwrap()
}

/// A dead guard on an arm's clock in a loop body (found by the generated
/// property): `loop i < 2 { i == 0 -> { -true-> { -> time -> ms; (ms >= 0.0)
/// -> { -true-> i -false-> i } } } }`, then `9 -> println`. Ungated, the dead
/// guard's arms would be eager work in no cone of the loop: its driver never
/// runs them, and the arm's `Phi` read unwritten slots.
pub fn dead_guard_in_a_loop_body() -> CategoryIr {
    program(None, |fx, t, _x, _| {
        let body = |fx: &mut Fx<'_>, t, i| {
            let c = fx.cmp(Operation::Eq, i, 0);
            let p = fx.clock(t);
            let a = fx.proj(p, 0);
            let ms = fx.proj(p, 1);
            let l = fx.loc();
            let zero = fx.fb.constant(Value::F64(0.0), l).unwrap();
            let b = fx.bin(Operation::Ge, ms, zero);
            let _dead = fx.phi(i, i, b);
            fx.phi(a, t, c)
        };
        let t = fx.counted(t, 2, &body, None);
        fx.print_lit(t, 9)
    })
    .unwrap()
}
