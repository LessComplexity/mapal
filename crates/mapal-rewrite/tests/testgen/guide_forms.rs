//! Drift-map D8.2 / D8.4 / D8.5 on generated programs: guards whose arms
//! write `mut`s declared before them (one arm, two arms, a value match with
//! or without `-_->`; nested; several names, a name written in some arms
//! only), and blocks that take another trip iff an arrow back was reached —
//! the one-arm routing guard (the arrow anywhere among its arm's steps, once
//! or twice), the leaving-arm form beside it, and the flag form: arrows in
//! nested guards, steps after the deciding guard, an inner block's arrow to
//! an enclosing label. Loops stand at the top of `main`, in guard arms and
//! in each other (up to three deep); their counters are declared before the
//! loop or reset before it (`0 -> c;`), and every counter and `mut` is read
//! after its loop (D8.5). None of the shapes is one of the guide's programs.
//!
//! The model is the designer's rule, run directly: a trip's steps run in
//! order, nothing is skipped; an arrow back marks its block; the block takes
//! another trip iff it was marked in the trip (twice means once); the next
//! trip starts from the last values; after the block every name holds its
//! last value. A guard runs exactly the arm its value picks, and a name an
//! arm writes keeps the value before the guard when the arm is not taken.
//!
//! Every loop ends: the arrows back to a block stand inside its gate arm
//! (`(c < trips) -true-> { … }`), which advances the block's counter.

use proptest::prelude::*;

/// An integer a step reads. `M(k)`: `main`'s `mut m{k % 3}`.
#[derive(Clone, Debug)]
pub enum GfExpr {
    Lit(i32),
    M(u8),
    /// `(m + k)`
    Add(u8, i32),
    /// `((ma + mb) % 97)`
    Mix(u8, u8),
    /// The innermost block's counter (`1` outside every block).
    Trip,
}

#[derive(Clone, Debug)]
pub enum GfCond {
    /// `(e > k)`
    Gt(GfExpr, i32),
    /// `(e % 2 == 0)`
    Even(GfExpr),
    /// `(ma < mb)`
    Lt(u8, u8),
}

#[derive(Clone, Debug)]
pub enum GfStmt {
    /// `(e) -> m;`
    Set(u8, GfExpr),
    /// `(e) -> println;`
    Print(GfExpr),
    /// `"x" -> println;`
    Say(u8),
    /// A guard on a condition: the arm of `pole`, and the other pole's when
    /// `other` is some; `block`: written `c -> { -true-> { … } … }`, else
    /// with its arrows on the scrutinee's line.
    If {
        cond: GfCond,
        pole: bool,
        body: Vec<GfStmt>,
        other: Option<Vec<GfStmt>>,
        block: bool,
    },
    /// `(e % 3) -> { -0-> { … } -1-> { … } [-_-> { … }] }`
    Match {
        on: GfExpr,
        zero: Vec<GfStmt>,
        one: Vec<GfStmt>,
        default: Option<Vec<GfStmt>>,
    },
    /// The arrow back to the `k`-th enclosing flag-form block whose gate arm
    /// holds this step (innermost first, modulo); `m0 + 1 -> m0;` where
    /// there is none.
    Arrow(u8),
    Loop(GfLoop),
}

/// How a block's own arrows back are written.
#[derive(Clone, Debug)]
pub enum GfKind {
    /// The gate is the block's last step and the arrow stands at the top of
    /// its arm, at `at` among the steps (`twice`: again at the arm's end):
    /// the canonical routing guard. `leave`: the leaving-arm form,
    /// `-false-> (e) -> r;`, `r` printed after the loop (only where no block
    /// encloses this one).
    Canon {
        at: u8,
        twice: bool,
        leave: Option<GfExpr>,
    },
    /// The flag form: the arrow inside a nested guard of the gate arm
    /// (`nested`), or at its top with `post` steps after the gate.
    Flag {
        nested: Option<GfCond>,
        at: u8,
        post: Vec<GfStmt>,
    },
}

#[derive(Clone, Debug)]
pub struct GfLoop {
    pub trips: i32,
    /// Steps before the gate: every trip.
    pub pre: Vec<GfStmt>,
    /// Steps in the gate arm.
    pub gate: Vec<GfStmt>,
    /// Where `c + 1 -> c;` stands among the gate arm's steps.
    pub bump: u8,
    pub kind: GfKind,
    /// `loop { … }` where no block encloses this one; `:lN { … }` otherwise.
    pub keyword: bool,
    /// The counter is one of `main`'s, reset before the block (`0 -> c;`);
    /// else declared before the block, where it stands.
    pub reset: bool,
}

#[derive(Clone, Debug)]
pub struct GuideForms {
    pub init: [i32; 3],
    pub body: Vec<GfStmt>,
}

const SAY: [&str; 3] = ["x", "y", "z"];

fn expr() -> impl Strategy<Value = GfExpr> {
    prop_oneof![
        1 => (-3i32..=5).prop_map(GfExpr::Lit),
        2 => any::<u8>().prop_map(GfExpr::M),
        2 => (any::<u8>(), -2i32..=3).prop_map(|(m, k)| GfExpr::Add(m, k)),
        1 => (any::<u8>(), any::<u8>()).prop_map(|(a, b)| GfExpr::Mix(a, b)),
        2 => Just(GfExpr::Trip),
    ]
}

fn cond() -> impl Strategy<Value = GfCond> {
    prop_oneof![
        (expr(), -1i32..=4).prop_map(|(e, k)| GfCond::Gt(e, k)),
        expr().prop_map(GfCond::Even),
        (any::<u8>(), any::<u8>()).prop_map(|(a, b)| GfCond::Lt(a, b)),
    ]
}

fn leaf() -> impl Strategy<Value = GfStmt> {
    prop_oneof![
        4 => (any::<u8>(), expr()).prop_map(|(m, e)| GfStmt::Set(m, e)),
        2 => expr().prop_map(GfStmt::Print),
        1 => (0u8..3).prop_map(GfStmt::Say),
        2 => any::<u8>().prop_map(GfStmt::Arrow),
    ]
}

/// Statements `depth` guards deep, with loops `loops` deep.
fn stmts(depth: u32, loops: u32, max: usize) -> BoxedStrategy<Vec<GfStmt>> {
    prop::collection::vec(stmt(depth, loops), 1..=max).boxed()
}

fn stmt(depth: u32, loops: u32) -> BoxedStrategy<GfStmt> {
    if depth == 0 {
        return leaf().boxed();
    }
    let guard = (
        cond(),
        any::<bool>(),
        stmts(depth - 1, loops, 3),
        prop::option::of(stmts(depth - 1, loops, 2)),
        any::<bool>(),
    )
        .prop_map(|(cond, pole, body, other, block)| GfStmt::If {
            cond,
            pole,
            body,
            other,
            block,
        });
    let value = (
        expr(),
        stmts(depth - 1, loops, 2),
        stmts(depth - 1, loops, 2),
        prop::option::of(stmts(depth - 1, loops, 2)),
    )
        .prop_map(|(on, zero, one, default)| GfStmt::Match {
            on,
            zero,
            one,
            default,
        });
    if loops == 0 {
        return prop_oneof![4 => leaf(), 3 => guard, 1 => value].boxed();
    }
    prop_oneof![
        4 => leaf(),
        3 => guard,
        1 => value,
        3 => gf_loop(depth - 1, loops - 1).prop_map(GfStmt::Loop),
    ]
    .boxed()
}

fn gf_loop(depth: u32, loops: u32) -> BoxedStrategy<GfLoop> {
    let kind = prop_oneof![
        3 => (any::<u8>(), any::<bool>(), prop::option::of(expr()))
            .prop_map(|(at, twice, leave)| GfKind::Canon { at, twice, leave }),
        3 => (
            prop::option::of(cond()),
            any::<u8>(),
            prop::collection::vec(stmt(depth, loops), 0..=2),
        )
            .prop_map(|(nested, at, post)| GfKind::Flag { nested, at, post }),
    ];
    (
        1i32..=4,
        prop::collection::vec(stmt(depth, loops), 0..=2),
        stmts(depth, loops, 3),
        any::<u8>(),
        kind,
        any::<bool>(),
        any::<bool>(),
    )
        .prop_map(|(trips, pre, gate, bump, kind, keyword, reset)| GfLoop {
            trips,
            pre,
            gate,
            bump,
            kind,
            keyword,
            reset,
        })
        .boxed()
}

pub fn guide_forms_strategy() -> impl Strategy<Value = GuideForms> {
    (
        [-2i32..=6, -2i32..=6, -2i32..=6],
        prop::collection::vec(stmt(3, 3), 2..=5),
    )
        .prop_map(|(init, body)| GuideForms { init, body })
}

/// One step of a gate arm, in the order written.
enum Item<'a> {
    Stmt(&'a GfStmt),
    Bump,
    /// The block's own arrow, at the arm's top.
    Own,
    /// The block's own arrow in a guard of its own: `(c) -true-> { -> l; }`.
    Nested(&'a GfCond),
}

fn gate_items(l: &GfLoop) -> Vec<Item<'_>> {
    let mut items: Vec<Item> = l.gate.iter().map(Item::Stmt).collect();
    let at = |k: u8, n: usize| usize::from(k) % (n + 1);
    match &l.kind {
        GfKind::Canon { at: a, twice, .. } => {
            items.insert(at(*a, items.len()), Item::Own);
            if *twice {
                items.push(Item::Own);
            }
        }
        GfKind::Flag { nested, at: a, .. } => {
            let own = match nested {
                Some(c) => Item::Nested(c),
                None => Item::Own,
            };
            items.insert(at(*a, items.len()), own);
        }
    }
    items.insert(at(l.bump, items.len()), Item::Bump);
    items
}

/// An enclosing block where a step stands: its number, whether it is in the
/// flag form, whether the step is inside its gate arm, whether it is written
/// with the keyword — and, in the model (which numbers none), its counter
/// and its mark.
#[derive(Clone)]
struct Open {
    id: u32,
    flag: bool,
    gated: bool,
    keyword: bool,
    c: i32,
    again: bool,
}

/// The block `Arrow(k)` names where `open` are the enclosing blocks.
fn target(open: &[Open], k: u8) -> Option<usize> {
    let c: Vec<usize> = (0..open.len())
        .rev()
        .filter(|&i| open[i].flag && open[i].gated)
        .collect();
    (!c.is_empty()).then(|| c[usize::from(k) % c.len()])
}

fn m(k: u8) -> String {
    format!("m{}", k % 3)
}

fn arrow(o: &Open) -> String {
    if o.keyword {
        "-> loop;\n".to_string()
    } else {
        format!("-> :l{};\n", o.id)
    }
}

/// What the rendering met: the coverage counters.
#[derive(Default, Clone, Copy)]
pub struct GfShapes {
    pub arm_writes: usize,
    pub nested_arm_writes: usize,
    pub partial_writes: usize,
    pub canon: usize,
    pub canon_mid_arrow: usize,
    pub leave: usize,
    pub flag_nested: usize,
    pub flag_post: usize,
    pub outer_arrows: usize,
    pub loops_in_arms: usize,
    pub nested_loops: usize,
    pub resets: usize,
    pub printing_loops: usize,
}

struct Render {
    s: String,
    open: Vec<Open>,
    next: u32,
    arms: usize,
    resets: Vec<u32>,
    /// Where the text stood after the last guard's `}`: an arrow back
    /// written straight after it would read as chained onto the guard, so
    /// the guard is ended with `;` there.
    guard_end: usize,
    k: GfShapes,
}

impl Render {
    fn expr(&self, e: &GfExpr) -> String {
        match e {
            GfExpr::Lit(k) => format!("({k})"),
            GfExpr::M(a) => m(*a),
            GfExpr::Add(a, k) => format!("({} + ({k}))", m(*a)),
            GfExpr::Mix(a, b) => format!("(({} + {}) % 97)", m(*a), m(*b)),
            GfExpr::Trip => match self.open.last() {
                Some(o) => format!("c{}", o.id),
                None => "1".to_string(),
            },
        }
    }

    fn cond(&self, c: &GfCond) -> String {
        match c {
            GfCond::Gt(e, k) => format!("({} > ({k}))", self.expr(e)),
            GfCond::Even(e) => format!("({} % 2 == 0)", self.expr(e)),
            GfCond::Lt(a, b) => format!("({} < {})", m(*a), m(*b)),
        }
    }

    /// The arrow back to `o`, a step of its own.
    fn put_arrow(&mut self, text: &str) {
        if self.s.len() == self.guard_end && self.s.ends_with("}\n") {
            self.s.insert(self.s.len() - 1, ';');
        }
        self.s += text;
    }

    fn arm(&mut self, body: &[GfStmt]) {
        self.arms += 1;
        self.stmts(body);
        self.arms -= 1;
    }

    fn stmts(&mut self, body: &[GfStmt]) {
        for st in body {
            self.stmt(st);
        }
    }

    fn stmt(&mut self, st: &GfStmt) {
        match st {
            GfStmt::Set(a, e) => {
                self.k.arm_writes += usize::from(self.arms > 0);
                self.k.nested_arm_writes += usize::from(self.arms > 1);
                // `m -> m;` writes nothing new (a guard of it alone does
                // nothing, L1413): written `(m + 0) -> m;`.
                let e = match e {
                    GfExpr::M(b) if a % 3 == b % 3 => format!("({} + 0)", m(*a)),
                    e => self.expr(e),
                };
                self.s += &format!("{e} -> {};\n", m(*a));
            }
            GfStmt::Print(e) => {
                self.k.printing_loops += usize::from(!self.open.is_empty());
                self.s += &format!("{} -> println;\n", self.expr(e));
            }
            GfStmt::Say(k) => self.s += &format!("\"{}\" -> println;\n", SAY[usize::from(*k)]),
            GfStmt::If {
                cond,
                pole,
                body,
                other,
                block,
            } => {
                self.k.partial_writes += usize::from(other.is_none());
                let (c, p) = (self.cond(cond), *pole);
                self.s += &c;
                self.s += if *block { " -> {\n" } else { " " };
                self.s += &format!("-{p}-> {{\n");
                self.arm(body);
                if let Some(o) = other {
                    self.s += if *block { "}\n" } else { "} " };
                    self.s += &format!("-{}-> {{\n", !p);
                    self.arm(o);
                }
                self.s += if *block { "}\n}\n" } else { "}\n" };
                self.guard_end = self.s.len();
            }
            GfStmt::Match {
                on,
                zero,
                one,
                default,
            } => {
                self.s += &format!("({} % 3) -> {{\n-0-> {{\n", self.expr(on));
                self.arm(zero);
                self.s += "}\n-1-> {\n";
                self.arm(one);
                if let Some(d) = default {
                    self.s += "}\n-_-> {\n";
                    self.arm(d);
                }
                self.s += "}\n}\n";
                self.guard_end = self.s.len();
            }
            GfStmt::Arrow(k) => match target(&self.open, *k) {
                Some(i) => {
                    self.k.outer_arrows += usize::from(i + 1 < self.open.len());
                    let text = arrow(&self.open[i]);
                    self.put_arrow(&text);
                }
                None => self.s += "m0 + 1 -> m0;\n",
            },
            GfStmt::Loop(l) => self.gf_loop(l),
        }
    }

    fn gf_loop(&mut self, l: &GfLoop) {
        let id = self.next;
        self.next += 1;
        let nested = !self.open.is_empty();
        let keyword = l.keyword && !nested;
        self.k.loops_in_arms += usize::from(self.arms > 0 && !nested);
        self.k.nested_loops += usize::from(nested);
        if l.reset {
            self.resets.push(id);
            self.k.resets += 1;
            self.s += &format!("0 -> c{id};\n");
        } else {
            self.s += &format!("mut c{id}: i32 <- 0;\n");
        }
        let flag = matches!(l.kind, GfKind::Flag { .. });
        let leave = match &l.kind {
            GfKind::Canon { leave: Some(e), .. } if !nested => Some(e),
            _ => None,
        };
        self.s += &if keyword {
            "loop {\n".to_string()
        } else {
            format!(":l{id} {{\n")
        };
        self.open.push(Open {
            id,
            flag,
            gated: false,
            keyword,
            c: 0,
            again: false,
        });
        self.stmts(&l.pre);
        let block = leave.is_some();
        self.s += &format!("(c{id} < {})", l.trips);
        self.s += if block {
            " -> {\n-true-> {\n"
        } else {
            " -true-> {\n"
        };
        self.open.last_mut().expect("this block").gated = true;
        let own = arrow(self.open.last().expect("this block"));
        self.arms += 1;
        let items = gate_items(l);
        let n = items.len();
        for (i, item) in items.into_iter().enumerate() {
            match item {
                Item::Stmt(st) => self.stmt(st),
                Item::Bump => self.s += &format!("c{id} + 1 -> c{id};\n"),
                Item::Own => {
                    self.k.canon_mid_arrow += usize::from(!flag && i + 1 < n);
                    self.put_arrow(&own);
                }
                Item::Nested(c) => {
                    self.k.flag_nested += 1;
                    self.s += &format!("{} -true-> {{\n{own}}}\n", self.cond(c));
                    self.guard_end = self.s.len();
                }
            }
        }
        self.arms -= 1;
        self.open.last_mut().expect("this block").gated = false;
        self.s += "}\n";
        if !block {
            self.guard_end = self.s.len();
        }
        match &l.kind {
            GfKind::Canon { .. } => {
                self.k.canon += 1;
                if let Some(e) = leave {
                    self.k.leave += 1;
                    self.s += &format!("-false-> {} -> r{id};\n}}\n", self.expr(e));
                }
            }
            GfKind::Flag { post, .. } => {
                self.k.flag_post += usize::from(!post.is_empty());
                self.stmts(post);
            }
        }
        self.open.pop();
        self.s += "}\n";
        // The counter after its loop (drift-map D8.5), and the leaving
        // arm's result.
        self.s += &format!("c{id} -> println;\n");
        if leave.is_some() {
            self.s += &format!("r{id} -> println;\n");
        }
    }
}

struct Model {
    m: [i32; 3],
    open: Vec<Open>,
    out: String,
}

impl Model {
    fn expr(&self, e: &GfExpr) -> i32 {
        let m = |k: &u8| self.m[usize::from(*k % 3)];
        match e {
            GfExpr::Lit(k) => *k,
            GfExpr::M(a) => m(a),
            GfExpr::Add(a, k) => m(a).wrapping_add(*k),
            GfExpr::Mix(a, b) => m(a).wrapping_add(m(b)).wrapping_rem(97),
            GfExpr::Trip => self.open.last().map_or(1, |o| o.c),
        }
    }

    fn cond(&self, c: &GfCond) -> bool {
        match c {
            GfCond::Gt(e, k) => self.expr(e) > *k,
            GfCond::Even(e) => self.expr(e).wrapping_rem(2) == 0,
            GfCond::Lt(a, b) => self.m[usize::from(*a % 3)] < self.m[usize::from(*b % 3)],
        }
    }

    fn stmts(&mut self, body: &[GfStmt]) {
        for st in body {
            self.stmt(st);
        }
    }

    fn stmt(&mut self, st: &GfStmt) {
        match st {
            GfStmt::Set(a, e) => self.m[usize::from(*a % 3)] = self.expr(e),
            GfStmt::Print(e) => self.out += &format!("{}\n", self.expr(e)),
            GfStmt::Say(k) => self.out += &format!("{}\n", SAY[usize::from(*k)]),
            GfStmt::If {
                cond,
                pole,
                body,
                other,
                ..
            } => {
                if self.cond(cond) == *pole {
                    self.stmts(body);
                } else if let Some(o) = other {
                    self.stmts(o);
                }
            }
            GfStmt::Match {
                on,
                zero,
                one,
                default,
            } => match (self.expr(on).wrapping_rem(3), default) {
                (0, _) => self.stmts(zero),
                (1, _) => self.stmts(one),
                (_, Some(d)) => self.stmts(d),
                (_, None) => {}
            },
            GfStmt::Arrow(k) => match target(&self.open, *k) {
                Some(i) => self.open[i].again = true,
                None => self.m[0] = self.m[0].wrapping_add(1),
            },
            GfStmt::Loop(l) => self.gf_loop(l),
        }
    }

    fn gf_loop(&mut self, l: &GfLoop) {
        let nested = !self.open.is_empty();
        let flag = matches!(l.kind, GfKind::Flag { .. });
        self.open.push(Open {
            id: 0,
            flag,
            gated: false,
            keyword: false,
            c: 0,
            again: false,
        });
        let mut left = None;
        loop {
            self.top().again = false;
            self.stmts(&l.pre);
            let taken = self.top().c < l.trips;
            if taken {
                self.top().gated = true;
                for item in gate_items(l) {
                    match item {
                        Item::Stmt(st) => self.stmt(st),
                        Item::Bump => self.top().c += 1,
                        Item::Own => self.top().again = true,
                        Item::Nested(c) => {
                            if self.cond(c) {
                                self.top().again = true;
                            }
                        }
                    }
                }
                self.top().gated = false;
            }
            match &l.kind {
                GfKind::Canon { leave: Some(e), .. } if !nested && !taken => {
                    left = Some(self.expr(e));
                }
                GfKind::Canon { .. } => {}
                GfKind::Flag { post, .. } => self.stmts(post),
            }
            if !self.top().again {
                break;
            }
        }
        let done = self.open.pop().expect("this block");
        self.out += &format!("{}\n", done.c);
        if let Some(v) = left {
            self.out += &format!("{v}\n");
        }
    }

    fn top(&mut self) -> &mut Open {
        self.open.last_mut().expect("an open block")
    }
}

impl GuideForms {
    fn rendered(&self) -> Render {
        let mut r = Render {
            s: String::new(),
            open: Vec::new(),
            next: 0,
            arms: 0,
            resets: Vec::new(),
            guard_end: usize::MAX,
            k: GfShapes::default(),
        };
        r.stmts(&self.body);
        r
    }

    /// The program: `main` declares the three `mut`s (from values the
    /// compiler cannot fold: the clock decides `one`) and the counters reset
    /// before their loops, runs the steps and prints the `mut`s.
    pub fn src(&self) -> String {
        let r = self.rendered();
        let mut s = String::from("fn main() {\n() -> time -> t;\n");
        s += "(t >= 0.0) -> {\n-true-> 1;\n-false-> 0;\n} -> one;\n";
        for (k, v) in self.init.iter().enumerate() {
            s += &format!("mut m{k}: i32 <- ({v}) * one;\n");
        }
        for id in &r.resets {
            s += &format!("mut c{id}: i32 <- 0;\n");
        }
        s += &r.s;
        s += "m0 -> println;\nm1 -> println;\nm2 -> println;\n}\n";
        s
    }

    pub fn shapes(&self) -> GfShapes {
        self.rendered().k
    }

    /// The designer's rule, run: the program's output.
    pub fn expect(&self) -> String {
        let mut md = Model {
            m: self.init,
            open: Vec::new(),
            out: String::new(),
        };
        md.stmts(&self.body);
        for v in md.m {
            md.out += &format!("{v}\n");
        }
        md.out
    }
}
