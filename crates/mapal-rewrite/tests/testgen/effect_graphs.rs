//! ADR-0053 step 2: generated builder graphs whose guards act — none of them
//! a suite program, none designed on the step's probes. `main : (IoToken,
//! i32) → IoToken` runs a drawn statement list over `x`: prints of `x`, a
//! literal or a division `n / (x - k)` (it traps where `x = k`), clock reads
//! whose milliseconds are dropped, dead or printed (as `ms >= 0.0`), a read of
//! a missing file (it fails where it runs), calls of an effectful helper
//! `h : (IoToken, i32) → IoToken` (drawn the same way, without calls, and
//! total: no division, no read), and —
//! the point — guards whose arms act: a two-way guard on `x > k`, `x == k`
//! or a clock read, one arm possibly missing (it passes the token: nothing
//! happens), a three-way value match, nested to depth three, and counted
//! loops (one to three trips) whose body runs before the routing and whose
//! jump arm runs on continuing trips only — guards inside either, on the
//! counter, and loops inside arms. Inside a loop body the counter plays `x`.
//! And pure counted sums (step-2 review): `s` — the latest sum in scope,
//! else `x` — chains from the previous one (so its `LoopEnter` waits for that
//! loop), may trap on a trip (outside every arm; it then prints its value
//! where written), is printed and tested by later guards, and a
//! clock's milliseconds may feed a dead `(ms >= 0.0) -> { s } else { x }`:
//! a dead line of an arm that reads a loop's result written before the guard.
//! And body values (step-2 review, round 2): `w` — the latest `v * a + b`
//! in scope, or a loop's running value `r + i` carried to the next trip,
//! else `x` — that arms' dead guards on a clock reading read (`(ms >= 0.0)
//! -> { w } else { w }`, so two arms' dead lines may be its only readers),
//! or divide by (`(ms >= 0.0) -> { n / (w - k) } else { x }`, directly in an
//! arm: it traps where its arm runs with `w = k`).
//!
//! The model is the ADR's meaning (D1): exactly one arm runs; its effects
//! happen in order between the guard's neighbours; an untaken arm's effects,
//! traps and failing reads never happen. [`EffectProg::expect`] is that
//! outcome: the printed text, or the first trap / failed read.

use mapal_ir::{CategoryIr, Dest, FnBuilder, FuncId, FuncKind, IrBuilder, ObjectId, Operation};
use mapal_ir::{SourceLoc, Ty, Value};
use proptest::prelude::*;

/// A value: `x` (the counter in a loop body), a literal, `n / (x - k)`,
/// `s` (the latest sum in scope, else `x`), `w` (the latest body value in
/// scope, else `x`).
#[derive(Clone, Debug)]
pub enum EVal {
    X,
    Lit(i8),
    Div(i8, i8),
    S,
    W,
}

/// A guard's condition: `x > k`, `x == k`, or a clock read (`ms >= 0.0`,
/// always true, unknown to every rewrite).
#[derive(Clone, Debug)]
pub enum ECond {
    Gt(i8),
    Eq(i8),
    Clock,
    /// `s > k`.
    S(i8),
}

/// What a clock read's milliseconds do: nothing (no projection), a dead
/// projection, `ms >= 0.0` printed, or a dead guard on `ms >= 0.0` (always
/// true) reading other values ([`EDead`]).
#[derive(Clone, Copy, Debug)]
pub enum EYield {
    Unread,
    Dead,
    Printed,
    Mixed(EDead),
}

/// The arms of a dead `(ms >= 0.0) -> { .. } else { .. }`.
#[derive(Clone, Copy, Debug)]
pub enum EDead {
    /// `{ s } else { x }`.
    S,
    /// `{ w } else { w }`.
    W,
    /// `{ n / (w - k) } else { x }`: traps where it runs with `w = k`.
    Div(i8, i8),
}

/// A statement.
#[derive(Clone, Debug)]
pub enum EStmt {
    Print(EVal),
    Clock(EYield),
    /// A read of a missing file, its first element printed.
    Read,
    /// `h(token, v)`.
    Call(EVal),
    Guard {
        cond: ECond,
        on_true: Vec<EStmt>,
        /// `None`: the case is missing (the arm passes the token).
        on_false: Option<Vec<EStmt>>,
    },
    /// `x == k0 → arms[0] | x == k1 → arms[1] | _ → arms[2]`.
    Match {
        k0: i8,
        k1: i8,
        arms: Vec<Vec<EStmt>>,
    },
    /// `carry = Some(c)`: a running value `r` from `c`, `r + i -> w` at each
    /// trip's start (in scope in the body and the jump arm; the next state
    /// carries it, the exit cone does not read it).
    Loop {
        trips: u8,
        body: Vec<EStmt>,
        jump: Option<Vec<EStmt>>,
        carry: Option<i8>,
    },
    /// `w := v * a + b` (total).
    Let {
        a: i8,
        b: i8,
    },
    /// `s := s + Σ_{i < trips} q(i)` (from 0 with no `s` in scope) by a pure
    /// counted loop: `q(i) = i`, or `60 / (i - k)` with `trap = Some(k)`,
    /// then printed (so it runs where written, whatever reads it later).
    Sum {
        trips: u8,
        trap: Option<i8>,
    },
}

/// A generated program and the arguments it runs on.
#[derive(Clone, Debug)]
pub struct EffectProg {
    pub main: Vec<EStmt>,
    pub helper: Vec<EStmt>,
    pub args: Vec<i8>,
}

/// What a run gives.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EOut {
    Done(String),
    Trap,
    ReadFail,
}

/// A value; `total`: never a division.
fn val(total: bool) -> BoxedStrategy<EVal> {
    let mut alts: Vec<(u32, BoxedStrategy<EVal>)> = vec![
        (3, Just(EVal::X).boxed()),
        (2, (-3i8..4).prop_map(EVal::Lit).boxed()),
        (2, Just(EVal::S).boxed()),
        (1, Just(EVal::W).boxed()),
    ];
    if !total {
        let div = ((1i8..90), (-3i8..4)).prop_map(|(n, k)| EVal::Div(n, k));
        alts.push((2, div.boxed()));
    }
    proptest::strategy::Union::new_weighted(alts).boxed()
}

fn cond() -> impl Strategy<Value = ECond> {
    prop_oneof![
        3 => (-2i8..3).prop_map(ECond::Gt),
        3 => (-2i8..3).prop_map(ECond::Eq),
        1 => Just(ECond::Clock),
        2 => (-2i8..4).prop_map(ECond::S),
    ]
}

/// `traps`: a dead guard may divide (directly in an arm of a function that
/// may trap: the arm runs it with its clock).
fn yields(traps: bool) -> BoxedStrategy<EYield> {
    let mut dead: Vec<(u32, BoxedStrategy<EDead>)> =
        vec![(1, Just(EDead::S).boxed()), (2, Just(EDead::W).boxed())];
    if traps {
        let div = ((1i8..90), (-3i8..4)).prop_map(|(n, k)| EDead::Div(n, k));
        dead.push((2, div.boxed()));
    }
    let dead = proptest::strategy::Union::new_weighted(dead);
    prop_oneof![
        1 => Just(EYield::Unread),
        1 => Just(EYield::Dead),
        1 => Just(EYield::Printed),
        2 => dead.prop_map(EYield::Mixed),
    ]
    .boxed()
}

/// A statement at `depth` (0: no guard or loop), inside a loop body or not,
/// in `main` (`calls`: it calls the helper, may trap and read) or in the
/// helper (total: no division, no read — `Inline` moves a trap across an
/// inlined failure: `token_phi.rs`, `inline_moves_a_trap_before_an_inlined_read`), in an
/// arm or not (a read only in an arm: one outside every arm fails every run),
/// `direct`ly (not in a loop body inside it: a dead line there is the loop's
/// dead work, run on continuing trips only — ADR-0016 — which the model does
/// not follow, so a dead guard divides only directly in an arm).
fn stmt(depth: u32, in_loop: bool, calls: bool, arm: bool, direct: bool) -> BoxedStrategy<EStmt> {
    let total = !calls;
    let lets = ((-3i8..4), (-3i8..4)).prop_map(|(a, b)| EStmt::Let { a, b });
    let mut leaf: Vec<(u32, BoxedStrategy<EStmt>)> = vec![
        (6, val(total).prop_map(EStmt::Print).boxed()),
        (2, yields(direct && !total).prop_map(EStmt::Clock).boxed()),
        (2, lets.boxed()),
    ];
    if arm && !total {
        leaf.push((1, Just(EStmt::Read).boxed()));
    }
    if calls {
        leaf.push((2, val(false).prop_map(EStmt::Call).boxed()));
    }
    if !in_loop {
        // A loop: never in a loop body (canonical loops only). It may trap
        // only outside every arm: an unused one in an arm is a dead
        // trap-capable line, no arm's in a builder graph (only the lowering
        // stamps arms, ADR-0053 step 2b), so it would run whether or not its
        // arm is taken. A
        // trapping one prints its value where it is written: work only one
        // arm reads is that arm's wherever written (consumer closure, the
        // IR's laziness — ADR-0053 G5's "epoch over laziness"), so a sum
        // only an untaken arm reads would never run.
        let trap = match total || arm {
            true => Just(None).boxed(),
            false => prop::option::weighted(0.4, 0i8..4).boxed(),
        };
        let sum = ((1u8..5), trap).prop_map(|(trips, trap)| EStmt::Sum { trips, trap });
        leaf.push((3, sum.boxed()));
    }
    let leaf = proptest::strategy::Union::new_weighted(leaf).boxed();
    if depth == 0 {
        return leaf;
    }
    let inner = || block(depth - 1, in_loop, calls, true, true);
    let guard = (cond(), inner(), prop::option::weighted(0.7, inner()))
        .prop_map(|(cond, on_true, on_false)| EStmt::Guard {
            cond,
            on_true,
            on_false,
        })
        .boxed();
    let matched = ((-2i8..3), (-2i8..3), prop::collection::vec(inner(), 3))
        .prop_map(|(k0, k1, arms)| EStmt::Match { k0, k1, arms })
        .boxed();
    let mut alts: Vec<(u32, BoxedStrategy<EStmt>)> = vec![(4, leaf), (4, guard), (1, matched)];
    if !in_loop {
        let body = || block(depth - 1, true, calls, arm, false);
        let carry = prop::option::weighted(0.5, -3i8..4);
        let looped = ((1u8..4), body(), prop::option::weighted(0.5, body()), carry)
            .prop_map(|(trips, body, jump, carry)| EStmt::Loop {
                trips,
                body,
                jump,
                carry,
            })
            .boxed();
        alts.push((2, looped));
    }
    proptest::strategy::Union::new_weighted(alts).boxed()
}

fn block(
    depth: u32,
    in_loop: bool,
    calls: bool,
    arm: bool,
    direct: bool,
) -> BoxedStrategy<Vec<EStmt>> {
    prop::collection::vec(stmt(depth, in_loop, calls, arm, direct), 0..4).boxed()
}

/// Programs: `main` to depth three, the helper to depth two (no calls).
pub fn effect_prog_strategy() -> impl Strategy<Value = EffectProg> {
    (
        prop::collection::vec(stmt(3, false, true, false, false), 1..5),
        block(2, false, false, false, false),
        prop::collection::vec(-3i8..4, 2..4),
    )
        .prop_map(|(main, helper, args)| EffectProg { main, helper, args })
}

/// Why a run stopped early.
enum Stop {
    Trap,
    ReadFail,
}

/// The model's scope: `x` (the counter in a loop body), the latest sum and
/// body value.
#[derive(Clone, Copy)]
struct Env {
    v: i32,
    s: Option<i32>,
    w: Option<i32>,
}

impl Env {
    fn of(v: i32) -> Self {
        Env {
            v,
            s: None,
            w: None,
        }
    }
}

impl EffectProg {
    /// The ADR's outcome of `main(x)`.
    pub fn expect(&self, x: i32) -> EOut {
        self.expect_spared(x).0
    }

    /// [`Self::expect`], and whether the run skipped an arm that would have
    /// trapped or failed its read had it been taken.
    pub fn expect_spared(&self, x: i32) -> (EOut, bool) {
        let mut out = String::new();
        let mut spared = false;
        let r = match self.exec(&self.main, Env::of(x), &mut out, &mut spared) {
            Ok(()) => EOut::Done(out),
            Err(Stop::Trap) => EOut::Trap,
            Err(Stop::ReadFail) => EOut::ReadFail,
        };
        (r, spared)
    }

    /// Whether `arm` (not taken) would stop the run, had it run.
    fn would_stop(&self, arm: &[EStmt], e: Env, spared: &mut bool) {
        let mut scratch = String::new();
        let mut inner = false;
        if self.exec(arm, e, &mut scratch, &mut inner).is_err() {
            *spared = true;
        }
    }

    fn value(x: &EVal, e: Env) -> Result<i32, Stop> {
        match *x {
            EVal::X => Ok(e.v),
            EVal::S => Ok(e.s.unwrap_or(e.v)),
            EVal::W => Ok(e.w.unwrap_or(e.v)),
            EVal::Lit(k) => Ok(k as i32),
            EVal::Div(n, k) => match e.v - k as i32 {
                0 => Err(Stop::Trap),
                d => Ok((n as i32).wrapping_div(d)),
            },
        }
    }

    /// `stmts` in `e` (a sum or body value in `stmts` is theirs alone).
    fn exec(
        &self,
        stmts: &[EStmt],
        e: Env,
        out: &mut String,
        spared: &mut bool,
    ) -> Result<(), Stop> {
        let mut e = e;
        for st in stmts {
            match st {
                EStmt::Print(x) => out.push_str(&format!("{}\n", Self::value(x, e)?)),
                EStmt::Clock(y) => match *y {
                    EYield::Printed => out.push_str("true\n"),
                    // `ms >= 0.0` holds: the dead guard runs its first arm.
                    EYield::Mixed(EDead::Div(n, k)) => {
                        let _ = Self::value(
                            &EVal::Div(n, k),
                            Env {
                                v: e.w.unwrap_or(e.v),
                                ..e
                            },
                        )?;
                    }
                    _ => {}
                },
                EStmt::Read => return Err(Stop::ReadFail),
                EStmt::Call(x) => {
                    let a = Self::value(x, e)?;
                    self.exec(&self.helper, Env::of(a), out, spared)?;
                }
                EStmt::Let { a, b } => {
                    e.w = Some(e.v.wrapping_mul(*a as i32).wrapping_add(*b as i32));
                }
                EStmt::Sum { trips, trap } => {
                    let mut acc = e.s.unwrap_or(0);
                    for i in 0..*trips as i32 {
                        let q = match *trap {
                            Some(k) if i == k as i32 => return Err(Stop::Trap),
                            Some(k) => 60i32.wrapping_div(i - k as i32),
                            None => i,
                        };
                        acc = acc.wrapping_add(q);
                    }
                    e.s = Some(acc);
                    if trap.is_some() {
                        out.push_str(&format!("{acc}\n"));
                    }
                }
                EStmt::Guard {
                    cond,
                    on_true,
                    on_false,
                } => {
                    let c = match *cond {
                        ECond::Gt(k) => e.v > k as i32,
                        ECond::Eq(k) => e.v == k as i32,
                        ECond::Clock => true,
                        ECond::S(k) => e.s.unwrap_or(e.v) > k as i32,
                    };
                    match (c, on_false) {
                        (true, f) => {
                            if let Some(f) = f {
                                self.would_stop(f, e, spared);
                            }
                            self.exec(on_true, e, out, spared)?
                        }
                        (false, Some(b)) => {
                            self.would_stop(on_true, e, spared);
                            self.exec(b, e, out, spared)?
                        }
                        (false, None) => self.would_stop(on_true, e, spared),
                    }
                }
                EStmt::Match { k0, k1, arms } => {
                    let k = if e.v == *k0 as i32 {
                        0
                    } else if e.v == *k1 as i32 {
                        1
                    } else {
                        2
                    };
                    for (j, a) in arms.iter().enumerate() {
                        if j != k {
                            self.would_stop(a, e, spared);
                        }
                    }
                    self.exec(&arms[k], e, out, spared)?;
                }
                EStmt::Loop {
                    trips,
                    body,
                    jump,
                    carry,
                } => {
                    let mut r = carry.map(i32::from);
                    for i in 0..*trips as i32 {
                        let w = r.map(|r| r.wrapping_add(i));
                        let t = Env {
                            v: i,
                            w: w.or(e.w),
                            ..e
                        };
                        self.exec(body, t, out, spared)?;
                        if i + 1 < *trips as i32
                            && let Some(j) = jump
                        {
                            self.exec(j, t, out, spared)?;
                        }
                        r = w;
                    }
                }
            }
        }
        Ok(())
    }

    /// The sealed graph (seal must succeed: a generator bug otherwise).
    pub fn build(&self) -> CategoryIr {
        let mut b = IrBuilder::new();
        let in_ty = Ty::Tuple(vec![Ty::IoToken, Ty::i32()]);
        let h = b
            .declare(FuncKind::Named, "h", in_ty.clone(), Ty::IoToken, at(0))
            .unwrap();
        Gb::function(b.build_fn(h).unwrap(), None, &self.helper, 100_000);
        let main = b
            .declare(FuncKind::Named, "main", in_ty, Ty::IoToken, at(0))
            .unwrap();
        Gb::function(b.build_fn(main).unwrap(), Some(h), &self.main, 0);
        b.seal(main).expect("generator: seal must succeed")
    }

    /// Counters: (nested guards, guards in loop bodies, loops in arms, missing
    /// cases, value matches, calls in arms, clocks in arms, reads in arms,
    /// sums, trapping sums, dead mixed lines in arms, body values, dead
    /// lines in arms in a loop body reading `w`, guards in a loop body both
    /// of whose arms' dead lines read `w`, dividing dead lines in arms,
    /// carried loops).
    pub fn census(&self) -> [usize; CENSUS] {
        let mut c = [0; CENSUS];
        census(&self.main, 0, false, &mut c);
        census(&self.helper, 0, false, &mut c);
        c
    }
}

/// The number of [`EffectProg::census`] counters.
pub const CENSUS: usize = 16;

/// Whether `arm` holds a dead line reading `w` (not nested further).
fn reads_w(arm: &[EStmt]) -> bool {
    arm.iter()
        .any(|s| matches!(s, EStmt::Clock(EYield::Mixed(EDead::W | EDead::Div(..)))))
}

fn census(stmts: &[EStmt], arms: u32, in_loop: bool, c: &mut [usize; CENSUS]) {
    for s in stmts {
        match s {
            EStmt::Call(_) if arms > 0 => c[5] += 1,
            EStmt::Let { .. } => c[11] += 1,
            EStmt::Clock(y) if arms > 0 => {
                c[6] += 1;
                c[10] += usize::from(matches!(y, EYield::Mixed(_)));
                let w = matches!(y, EYield::Mixed(EDead::W | EDead::Div(..)));
                c[12] += usize::from(w && in_loop);
                c[14] += usize::from(matches!(y, EYield::Mixed(EDead::Div(..))));
            }
            EStmt::Sum { trap, .. } => {
                c[8] += 1;
                c[9] += usize::from(trap.is_some());
            }
            EStmt::Read if arms > 0 => c[7] += 1,
            EStmt::Guard {
                on_true, on_false, ..
            } => {
                c[0] += usize::from(arms > 0);
                c[1] += usize::from(in_loop);
                c[3] += usize::from(on_false.is_none());
                c[13] += usize::from(
                    in_loop && reads_w(on_true) && on_false.as_deref().is_some_and(reads_w),
                );
                census(on_true, arms + 1, in_loop, c);
                if let Some(f) = on_false {
                    census(f, arms + 1, in_loop, c);
                }
            }
            EStmt::Match { arms: a, .. } => {
                c[4] += 1;
                c[1] += usize::from(in_loop);
                for x in a {
                    census(x, arms + 1, in_loop, c);
                }
            }
            EStmt::Loop {
                body, jump, carry, ..
            } => {
                c[2] += usize::from(arms > 0);
                c[11] += usize::from(carry.is_some());
                c[15] += usize::from(carry.is_some());
                census(body, arms, true, c);
                if let Some(j) = jump {
                    census(j, arms, true, c);
                }
            }
            _ => {}
        }
    }
}

fn at(k: u32) -> SourceLoc {
    SourceLoc {
        start: k,
        end: k + 1,
    }
}

/// One function under construction.
struct Gb<'a> {
    fb: FnBuilder<'a>,
    h: Option<FuncId>,
    at: u32,
    /// The latest sum in scope.
    s: Option<ObjectId>,
    /// The latest body value in scope.
    w: Option<ObjectId>,
}

impl Gb<'_> {
    fn function(fb: FnBuilder<'_>, h: Option<FuncId>, stmts: &[EStmt], at: u32) {
        let mut g = Gb {
            fb,
            h,
            at,
            s: None,
            w: None,
        };
        let inp = g.fb.input();
        let t = g.proj(inp, 0);
        let x = g.proj(inp, 1);
        let t = g.block(stmts, t, x);
        let l = g.loc();
        g.fb.output(t, None, l).unwrap();
        g.fb.finish().unwrap();
    }

    fn loc(&mut self) -> SourceLoc {
        self.at += 2;
        at(self.at)
    }

    fn lit(&mut self, v: Value) -> ObjectId {
        let l = self.loc();
        self.fb.constant(v, l).unwrap()
    }

    fn proj(&mut self, p: ObjectId, k: u32) -> ObjectId {
        let l = self.loc();
        self.fb.proj(p, k, Dest::Fresh(None), l).unwrap()
    }

    fn bin(&mut self, op: Operation, a: ObjectId, b: ObjectId) -> ObjectId {
        let l = self.loc();
        self.fb.binop(op, a, b, Dest::Fresh(None), l).unwrap()
    }

    fn print(&mut self, tok: ObjectId, v: ObjectId) -> ObjectId {
        let l = self.loc();
        self.fb.println(tok, v, l).unwrap()
    }

    fn value(&mut self, e: &EVal, v: ObjectId) -> ObjectId {
        match *e {
            EVal::X => v,
            EVal::S => self.s.unwrap_or(v),
            EVal::W => self.w.unwrap_or(v),
            EVal::Lit(k) => self.lit(Value::I32(k as i32)),
            EVal::Div(n, k) => {
                let n = self.lit(Value::I32(n as i32));
                let k = self.lit(Value::I32(k as i32));
                let d = self.bin(Operation::Sub, v, k);
                self.bin(Operation::Div, n, d)
            }
        }
    }

    /// A clock read: the token after it and its milliseconds' `>= 0.0`.
    fn clock(&mut self, tok: ObjectId) -> (ObjectId, ObjectId) {
        let l = self.loc();
        let p = self.fb.time_ms(tok, l).unwrap();
        let t = self.proj(p, 0);
        let ms = self.proj(p, 1);
        let zero = self.lit(Value::F64(0.0));
        (t, self.bin(Operation::Ge, ms, zero))
    }

    /// `stmts` from `tok`; a sum or body value in them is theirs alone (a
    /// scope).
    fn block(&mut self, stmts: &[EStmt], mut tok: ObjectId, v: ObjectId) -> ObjectId {
        let outer = (self.s, self.w);
        for s in stmts {
            tok = self.stmt(s, tok, v);
        }
        (self.s, self.w) = outer;
        tok
    }

    /// A dead `(ms >= 0.0) -> { .. } else { .. }` ([`EDead`]) on `b`.
    fn dead(&mut self, d: EDead, b: ObjectId, v: ObjectId) {
        let w = self.w.unwrap_or(v);
        let (a, e) = match d {
            EDead::S => (self.s.unwrap_or(v), v),
            EDead::W => (w, w),
            EDead::Div(n, k) => (self.value(&EVal::Div(n, k), w), v),
        };
        let l = self.loc();
        let _dead = self.fb.phi(a, e, b, Dest::Fresh(None), l).unwrap();
    }

    /// `s := s + Σ q(i)` ([`EStmt::Sum`]).
    fn sum(&mut self, trips: u8, trap: Option<i8>) {
        let zero = self.lit(Value::I32(0));
        let s0 = self.s.unwrap_or(zero);
        let l = self.loc();
        let init = self.fb.pack(&[zero, s0], Dest::Fresh(None), l).unwrap();
        let lh = self.fb.begin_loop(init, l).unwrap();
        let m = self.fb.merge_of(&lh);
        let i = self.proj(m, 0);
        let acc = self.proj(m, 1);
        let q = match trap {
            Some(k) => {
                let k = self.lit(Value::I32(k as i32));
                let d = self.bin(Operation::Sub, i, k);
                let n = self.lit(Value::I32(60));
                self.bin(Operation::Div, n, d)
            }
            None => i,
        };
        let acc2 = self.bin(Operation::Add, acc, q);
        let one = self.lit(Value::I32(1));
        let i2 = self.bin(Operation::Add, i, one);
        let n = self.lit(Value::I32(trips as i32));
        let go = self.bin(Operation::Lt, i2, n);
        let l = self.loc();
        let next = self.fb.pack(&[i2, acc2], Dest::Fresh(None), l).unwrap();
        self.fb.loop_back(&lh, next, go, l).unwrap();
        let out = self
            .fb
            .loop_exit(&lh, acc2, go, Dest::Fresh(None), l)
            .unwrap();
        self.fb.end_loop(lh).unwrap();
        self.s = Some(out);
    }

    fn stmt(&mut self, s: &EStmt, tok: ObjectId, v: ObjectId) -> ObjectId {
        match s {
            EStmt::Print(e) => {
                let x = self.value(e, v);
                self.print(tok, x)
            }
            EStmt::Clock(y) => match y {
                EYield::Unread => {
                    let l = self.loc();
                    let p = self.fb.time_ms(tok, l).unwrap();
                    self.proj(p, 0)
                }
                EYield::Dead => {
                    let l = self.loc();
                    let p = self.fb.time_ms(tok, l).unwrap();
                    let _ = self.proj(p, 1);
                    self.proj(p, 0)
                }
                EYield::Printed => {
                    let (t, b) = self.clock(tok);
                    self.print(t, b)
                }
                EYield::Mixed(d) => {
                    let (t, b) = self.clock(tok);
                    self.dead(*d, b, v);
                    t
                }
            },
            EStmt::Let { a, b } => {
                let a = self.lit(Value::I32(*a as i32));
                let b = self.lit(Value::I32(*b as i32));
                let p = self.bin(Operation::Mul, v, a);
                self.w = Some(self.bin(Operation::Add, p, b));
                tok
            }
            EStmt::Sum { trips, trap } => {
                self.sum(*trips, *trap);
                match (trap, self.s) {
                    (Some(_), Some(s)) => self.print(tok, s),
                    _ => tok,
                }
            }
            EStmt::Read => {
                let path = self.lit(Value::Str("/nonexistent/mapal-effect-arms.bin".into()));
                let ty = Ty::Array {
                    elem: Box::new(Ty::i32()),
                    size: 2,
                };
                let l = self.loc();
                let p = self.fb.read(tok, path, &ty, l).unwrap();
                let t = self.proj(p, 0);
                let arr = self.proj(p, 1);
                let zero = self.lit(Value::I32(0));
                let l = self.loc();
                let e = self.fb.index(arr, zero, Dest::Fresh(None), l).unwrap();
                self.print(t, e)
            }
            EStmt::Call(e) => {
                let x = self.value(e, v);
                let l = self.loc();
                let arg = self.fb.pack(&[tok, x], Dest::Fresh(None), l).unwrap();
                let h = self.h.expect("main calls the helper");
                self.fb.call(h, arg, Dest::Fresh(None), l).unwrap()
            }
            EStmt::Guard {
                cond,
                on_true,
                on_false,
            } => {
                let (t0, c) = match *cond {
                    ECond::Gt(k) => {
                        let k = self.lit(Value::I32(k as i32));
                        (tok, self.bin(Operation::Gt, v, k))
                    }
                    ECond::Eq(k) => {
                        let k = self.lit(Value::I32(k as i32));
                        (tok, self.bin(Operation::Eq, v, k))
                    }
                    ECond::Clock => self.clock(tok),
                    ECond::S(k) => {
                        let k = self.lit(Value::I32(k as i32));
                        let s = self.s.unwrap_or(v);
                        (tok, self.bin(Operation::Gt, s, k))
                    }
                };
                let a = self.block(on_true, t0, v);
                let b = match on_false {
                    Some(f) => self.block(f, t0, v),
                    None => t0,
                };
                let l = self.loc();
                self.fb.phi(a, b, c, Dest::Fresh(None), l).unwrap()
            }
            EStmt::Match { k0, k1, arms } => {
                let k0 = self.lit(Value::I32(*k0 as i32));
                let c0 = self.bin(Operation::Eq, v, k0);
                let k1 = self.lit(Value::I32(*k1 as i32));
                let c1 = self.bin(Operation::Eq, v, k1);
                let a = self.block(&arms[0], tok, v);
                let b = self.block(&arms[1], tok, v);
                let c = self.block(&arms[2], tok, v);
                let l = self.loc();
                let j1 = self.fb.phi(b, c, c1, Dest::Fresh(None), l).unwrap();
                self.fb.phi(a, j1, c0, Dest::Fresh(None), l).unwrap()
            }
            EStmt::Loop {
                trips,
                body,
                jump,
                carry,
            } => {
                let zero = self.lit(Value::I32(0));
                let l = self.loc();
                let mut state = vec![tok, zero];
                if let Some(c) = carry {
                    state.push(self.lit(Value::I32(*c as i32)));
                }
                let init = self.fb.pack(&state, Dest::Fresh(None), l).unwrap();
                let lh = self.fb.begin_loop(init, l).unwrap();
                let m = self.fb.merge_of(&lh);
                let t = self.proj(m, 0);
                let i = self.proj(m, 1);
                // The running value: `r + i -> w`, carried (`(t, i2, w)`).
                let outer = self.w;
                let w = carry.map(|_| {
                    let r = self.proj(m, 2);
                    self.bin(Operation::Add, r, i)
                });
                self.w = w.or(outer);
                let t = self.block(body, t, i);
                let one = self.lit(Value::I32(1));
                let i2 = self.bin(Operation::Add, i, one);
                let n = self.lit(Value::I32(*trips as i32));
                // Both routes read `go`: `LoopBack` fires on true,
                // `LoopExit` on false.
                let go = self.bin(Operation::Lt, i2, n);
                let tj = match jump {
                    Some(j) => self.block(j, t, i),
                    None => t,
                };
                self.w = outer;
                let l = self.loc();
                let next: Vec<ObjectId> = [tj, i2].into_iter().chain(w).collect();
                let next = self.fb.pack(&next, Dest::Fresh(None), l).unwrap();
                self.fb.loop_back(&lh, next, go, l).unwrap();
                let out = self.fb.loop_exit(&lh, t, go, Dest::Fresh(None), l).unwrap();
                self.fb.end_loop(lh).unwrap();
                out
            }
        }
    }
}
