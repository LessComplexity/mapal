//! ADR-0053 step 3: generated statement guards — guards whose arms act
//! (print a number or a string, call an effectful helper, run a printing
//! loop), nested up to three deep, with cases no arm names (Q1 (a): nothing
//! happens), a `-_->` standing for a missing pole, value matches on an
//! integer and on a string (ADR-0052), trap-capable divisions (printed or
//! unused: L1414's line runs on match), pure value guards beside them, and
//! guards in loop bodies — before the routing guard (every trip, the exit
//! trip included) and in the jump arm (the trips that continue), blocks run
//! once (`:o { … }`, ADR-0012) and an enclosing `mut m` loops carry, read in
//! the other arms. None of the shapes is a probe of the step.
//!
//! The model is the ADR's meaning (D1): the scrutinee first, exactly one arm,
//! its effects in source order between the guard's neighbours; an untaken arm
//! never prints, calls or traps; a name bound in an arm is the arm's alone,
//! and each arm reads the scope before the guard (the user's rule: arm
//! membership is lexical). The programs do not read `m` after a loop that
//! carried it (LD9, the rule they were drawn under; drift-map D8.5 lets
//! them) — nor after the guard holding it, though in a sibling arm they do;
//! a block run once that assigns `m` in an arm writes it for the trips and
//! calls that take the arm (drift-map D8.2: after the guard `m` is the merge
//! of "written" and "kept"; L1408 before).
//! [`EffectArms::expect`] is the program's output and whether it traps;
//! [`EffectArms::writes_in_arm`] whether an arm writes `m`.

use proptest::prelude::*;

mod forms;
pub use forms::Form;

/// An integer an arm reads.
#[derive(Clone, Debug)]
pub enum EaVal {
    A,
    B,
    Lit(i32),
    /// The `k`-th binding in scope (modulo; `a` when none).
    Bound(u8),
    /// The innermost loop's counter (`a` outside every loop body).
    Trip,
    /// `go`'s `mut m` (`a` where a loop carrying it left it unreadable).
    M,
}

#[derive(Clone, Debug)]
pub enum EaScrut {
    /// `(v > k)`
    Gt(EaVal, i32),
    /// `(v % m)`, matched by integer cases
    Mod(EaVal, i32),
    /// a string binding, matched by string cases
    Str(u8),
}

#[derive(Clone, Debug, PartialEq)]
pub enum EaDiscr {
    True,
    False,
    Int(i32),
    Str(u8),
    Default,
}

#[derive(Clone, Debug)]
pub struct EaGuard {
    pub scrut: EaScrut,
    pub arms: Vec<(EaDiscr, Vec<EaStmt>)>,
}

/// `mut i <- 0; loop { pre; (i < trips) -> { -true-> { jump; i + 1 -> i;
/// -> loop; } -false-> i -> k; } }`, then `k -> println;` (`print_exit`).
/// `reads_exit`: the jump arm starts with the unused line `(k' + i) -> x;`,
/// `k'` the latest loop result in scope (`a` when none). `carries_m`: the
/// jump arm ends with `m + 1 -> m;` (where `m` is still readable). `exit`:
/// the exit arm is `-false-> { guard }` instead, binding nothing — a
/// statement guard run once after the loop (D4, `defer_exit_arm`), reading
/// the exit trip's values.
#[derive(Clone, Debug)]
pub struct EaLoop {
    pub trips: i32,
    pub pre: Vec<EaStmt>,
    pub jump: Vec<EaStmt>,
    pub print_exit: bool,
    pub reads_exit: bool,
    pub carries_m: bool,
    pub exit: Option<Box<EaStmt>>,
}

#[derive(Clone, Debug)]
pub enum EaStmt {
    /// `(v + k) -> println;`
    Print(EaVal, i32),
    /// `"x" -> println;`
    Say(u8),
    /// `(v + k) -> x;`
    Bind(EaVal, i32),
    /// `100 / (v) -> q;` and, when used, `q -> println;` (`q` is read by
    /// nothing else)
    Div(EaVal, bool),
    /// `(v) -> note;`: prints `n` and the value
    Call(EaVal),
    /// `(v > k) -> { -true-> x; -false-> y; } -> p;`: a pure value guard
    Pick(EaVal, i32, EaVal, EaVal),
    Guard(EaGuard),
    Loop(EaLoop),
    /// Two loops in a row: when the second reads the first's result in an
    /// unused line (`reads_exit`) and the first prints, the arm's token walk
    /// reaches into the second loop's body (step 3: the arm holds it whole).
    Loops(Box<(EaLoop, EaLoop)>),
    /// `:oN { body }`, a block run once, ending with `m + k -> m;` when
    /// `Some(k)` — in an arm, a write the guard merges (drift-map D8.2);
    /// where `go`'s body holds it, only while `m` is readable.
    Once(Vec<EaStmt>, Option<i32>),
    /// `:sN { mut m: i32 <- (v + k); m + 1 -> m; m -> println; }`: a `mut m`
    /// of the block's own, rebound there (no enclosing assignment). Never in
    /// a loop body (a loop's carried set does not see the block's own name).
    Shadow(EaVal, i32),
}

/// `fn go(a, b)` holding `body`, called once per `(a, b)` of `calls`.
#[derive(Clone, Debug)]
pub struct EffectArms {
    pub body: Vec<EaStmt>,
    pub calls: Vec<(i32, i32)>,
}

const SAY: [&str; 3] = ["x", "y", "z"];

fn val() -> impl Strategy<Value = EaVal> {
    prop_oneof![
        2 => Just(EaVal::A),
        2 => Just(EaVal::B),
        1 => (-2i32..=2).prop_map(EaVal::Lit),
        2 => any::<u8>().prop_map(EaVal::Bound),
        1 => Just(EaVal::Trip),
        1 => Just(EaVal::M),
    ]
}

/// Where a statement is written: it decides which divisions it may hold.
/// Whether work that may trap runs is the model's only where the line is
/// written in an arm (the arm stamp) or its value is printed at once: a
/// division written in a loop body outside every arm runs by ADR-0016's
/// cones (only on trips that continue when only the jump arm reads it; a
/// loop-invariant one before the loop), and one written outside every arm
/// that only a later arm reads by the consumer closure's laziness (the open
/// G5 decision). A division's value is never read again (out of scope), so
/// no later line's laziness decides it either.
#[derive(Clone, Copy, PartialEq)]
enum Place {
    /// `go`'s body: a division is printed at once.
    Top,
    /// a guard arm: a division may be unused (it runs on match).
    Arm,
    /// a loop body outside every arm: no division.
    Body,
}

fn stmts(depth: u32, in_loop: bool, place: Place, max: usize) -> BoxedStrategy<Vec<EaStmt>> {
    prop::collection::vec(stmt(depth, in_loop, place), 0..=max).boxed()
}

fn stmt(depth: u32, in_loop: bool, place: Place) -> BoxedStrategy<EaStmt> {
    let div = match place {
        Place::Top => 2,
        Place::Arm => 2,
        Place::Body => 0,
    };
    let leaf = prop_oneof![
        3 => (val(), -2i32..=2).prop_map(|(v, k)| EaStmt::Print(v, k)),
        1 => (0u8..3).prop_map(EaStmt::Say),
        2 => (val(), -2i32..=2).prop_map(|(v, k)| EaStmt::Bind(v, k)),
        div => (val(), any::<bool>())
            .prop_map(move |(v, u)| EaStmt::Div(v, u || place == Place::Top)),
        1 => val().prop_map(EaStmt::Call),
        1 => (val(), -1i32..=1, val(), val()).prop_map(|(v, k, x, y)| EaStmt::Pick(v, k, x, y)),
        u32::from(!in_loop) => (val(), -2i32..=2).prop_map(|(v, k)| EaStmt::Shadow(v, k)),
    ];
    if depth == 0 {
        return leaf.boxed();
    }
    let g = guard(depth, in_loop).prop_map(EaStmt::Guard);
    let once = (place != Place::Body) as u32;
    let o = (
        stmts(depth - 1, in_loop, place, 3),
        prop::option::weighted(0.2, -2i32..=2),
    )
        .prop_map(|(b, k)| EaStmt::Once(b, k));
    if in_loop {
        prop_oneof![3 => leaf, 2 => g, once => o].boxed()
    } else {
        // A loop's exit-arm guard nests one level down, as its body does.
        let exit = move || match depth {
            1 => Just(None).boxed(),
            _ => prop::option::weighted(0.25, guard(depth - 1, true)).boxed(),
        };
        let l = move || {
            (
                0i32..=3,
                stmts(depth - 1, true, Place::Body, 3),
                stmts(depth - 1, true, Place::Body, 2),
                any::<bool>(),
                any::<bool>(),
                any::<bool>(),
                exit(),
            )
                .prop_map(
                    |(trips, pre, jump, print_exit, reads_exit, carries_m, exit)| EaLoop {
                        trips,
                        pre,
                        jump,
                        print_exit,
                        reads_exit,
                        carries_m,
                        exit: exit.map(|g| Box::new(EaStmt::Guard(g))),
                    },
                )
        };
        prop_oneof![
            3 => leaf,
            2 => g,
            1 => l().prop_map(EaStmt::Loop),
            1 => (l(), l()).prop_map(|p| EaStmt::Loops(Box::new(p))),
            once => o,
        ]
        .boxed()
    }
}

fn guard(depth: u32, in_loop: bool) -> BoxedStrategy<EaGuard> {
    let arm = move || stmts(depth - 1, in_loop, Place::Arm, 3);
    let boolg = (val(), -2i32..=2, 0u8..6, arm(), arm()).prop_map(|(v, k, shape, x, y)| {
        use EaDiscr::*;
        let arms = match shape {
            0 => vec![(True, x), (False, y)],
            1 => vec![(True, x)],
            2 => vec![(False, x)],
            3 => vec![(True, x), (Default, y)],
            4 => vec![(False, x), (Default, y)],
            _ => vec![(Default, x), (True, y)],
        };
        EaGuard {
            scrut: EaScrut::Gt(v, k),
            arms,
        }
    });
    let intg = (
        val(),
        2i32..=3,
        prop::collection::vec((0i32..=2, arm()), 1..=3),
        prop::option::of(arm()),
    )
        .prop_map(|(v, m, cases, def)| {
            let mut arms: Vec<(EaDiscr, Vec<EaStmt>)> = Vec::new();
            for (k, s) in cases {
                if !arms.iter().any(|(d, _)| *d == EaDiscr::Int(k)) {
                    arms.push((EaDiscr::Int(k), s));
                }
            }
            arms.extend(def.map(|s| (EaDiscr::Default, s)));
            EaGuard {
                scrut: EaScrut::Mod(v, m),
                arms,
            }
        });
    let strg = (
        0u8..3,
        prop::collection::vec((0u8..3, arm()), 1..=3),
        prop::option::of(arm()),
    )
        .prop_map(|(s, cases, def)| {
            let mut arms: Vec<(EaDiscr, Vec<EaStmt>)> = Vec::new();
            for (k, b) in cases {
                if !arms.iter().any(|(d, _)| *d == EaDiscr::Str(k)) {
                    arms.push((EaDiscr::Str(k), b));
                }
            }
            arms.extend(def.map(|b| (EaDiscr::Default, b)));
            EaGuard {
                scrut: EaScrut::Str(s),
                arms,
            }
        });
    prop_oneof![3 => boolg, 2 => intg, 1 => strg]
        .prop_map(|mut g| {
            // A statement guard none of whose arms acts is L1413: one acts.
            if !g.arms.iter().any(|(_, s)| s.iter().any(acts)) {
                g.arms[0].1.push(EaStmt::Say(2));
            }
            g
        })
        .boxed()
}

fn loop_acts(l: &EaLoop) -> bool {
    l.print_exit || l.exit.is_some() || l.pre.iter().chain(&l.jump).any(acts)
}

/// A loop's statements: before the routing guard, its jump arm, its exit
/// arm's guard.
fn loop_stmts(l: &EaLoop) -> impl Iterator<Item = &[EaStmt]> {
    [&l.pre[..], &l.jump[..]]
        .into_iter()
        .chain(l.exit.as_deref().map(std::slice::from_ref))
}

fn acts(s: &EaStmt) -> bool {
    match s {
        EaStmt::Print(..)
        | EaStmt::Say(_)
        | EaStmt::Call(_)
        | EaStmt::Guard(_)
        | EaStmt::Shadow(..) => true,
        EaStmt::Div(_, used) => *used,
        EaStmt::Loop(l) => loop_acts(l),
        EaStmt::Loops(p) => loop_acts(&p.0) || loop_acts(&p.1),
        EaStmt::Once(b, _) => b.iter().any(acts),
        EaStmt::Bind(..) | EaStmt::Pick(..) => false,
    }
}

/// Whether `m` is unreadable after `stmts` (a loop carrying it ran, LD9),
/// from `p` before them: a guard poisons it when any arm does (lexically —
/// each arm reads the scope before the guard).
fn poisons(stmts: &[EaStmt], mut p: bool) -> bool {
    for st in stmts {
        p = match st {
            EaStmt::Loop(l) => p || l.carries_m,
            EaStmt::Loops(l) => p || l.0.carries_m || l.1.carries_m,
            EaStmt::Guard(g) => g.arms.iter().fold(p, |q, (_, b)| q || poisons(b, p)),
            EaStmt::Once(b, _) => poisons(b, p),
            _ => p,
        };
    }
    p
}

/// Whether `stmts` (in an arm when `arm`) hold a block run once assigning
/// `m` in an arm (drift-map D8.2).
fn assigns_in_arm(stmts: &[EaStmt], arm: bool) -> bool {
    stmts.iter().any(|st| match st {
        EaStmt::Once(b, k) => (arm && k.is_some()) || assigns_in_arm(b, arm),
        EaStmt::Guard(g) => g.arms.iter().any(|(_, b)| assigns_in_arm(b, true)),
        EaStmt::Loop(l) => loop_stmts(l).any(|b| assigns_in_arm(b, arm)),
        EaStmt::Loops(l) => [&l.0, &l.1]
            .iter()
            .any(|l| loop_stmts(l).any(|b| assigns_in_arm(b, arm))),
        _ => false,
    })
}

/// [`EffectArms`]: a body of up to five statements, one of them a guard
/// nesting up to three deep, called with two argument pairs.
pub fn effect_arms_strategy() -> impl Strategy<Value = EffectArms> {
    (
        prop::collection::vec(stmt(3, false, Place::Top), 0..=2),
        guard(3, false),
        prop::collection::vec(stmt(2, false, Place::Top), 0..=2),
        prop::collection::vec((-2i32..=2, -2i32..=2), 2..=2),
        // Step 6: a guard of prints (the value form's case), drawn here, not
        // in the recursion: a debug test thread's stack holds no more.
        prop::option::weighted(0.5, forms::print_guard()),
    )
        .prop_map(|(mut body, g, post, calls, prints)| {
            body.push(EaStmt::Guard(g));
            body.extend(prints.map(EaStmt::Guard));
            body.extend(post);
            EffectArms { body, calls }
        })
}

/// The program's run: its output and whether it traps.
#[derive(Clone, Debug, PartialEq)]
pub struct EaRun {
    pub out: String,
    pub trapped: bool,
}

/// A lexical scope: each binding's name and value (in the model, the value);
/// `go`'s `mut m`, whether a loop carrying it left it unreadable, and (when
/// rendering) how many lines read it.
#[derive(Clone, Default)]
struct Sc {
    names: Vec<String>,
    vals: Vec<i32>,
    trip: Option<(String, i32)>,
    m: i32,
    poisoned: bool,
    m_reads: usize,
    /// guards one arm of which carries `m` in a loop while another reads it
    sibling_m: usize,
    /// arms open at the rendered line
    arm: usize,
    /// loops carrying `m` in an arm
    carry_in_arm: usize,
    /// how statement guards are written (step 6's laws)
    form: Form,
}

impl Sc {
    fn val(&self, v: &EaVal, a: i32, b: i32) -> i32 {
        match v {
            EaVal::A => a,
            EaVal::B => b,
            EaVal::Lit(k) => *k,
            EaVal::Bound(k) if !self.vals.is_empty() => self.vals[*k as usize % self.vals.len()],
            EaVal::Bound(_) => a,
            EaVal::Trip => self.trip.as_ref().map_or(a, |t| t.1),
            EaVal::M if self.poisoned => a,
            EaVal::M => self.m,
        }
    }

    fn name(&mut self, v: &EaVal) -> String {
        match v {
            EaVal::A => "a".into(),
            EaVal::B => "b".into(),
            EaVal::Lit(k) if *k < 0 => format!("({k})"),
            EaVal::Lit(k) => k.to_string(),
            EaVal::Bound(k) if !self.names.is_empty() => {
                self.names[*k as usize % self.names.len()].clone()
            }
            EaVal::Bound(_) => "a".into(),
            EaVal::Trip => self.trip.as_ref().map_or("a".into(), |t| t.0.clone()),
            EaVal::M if self.poisoned => "a".into(),
            EaVal::M => {
                self.m_reads += 1;
                "m".into()
            }
        }
    }

    /// The latest loop result in scope (its index).
    fn exit(&self) -> Option<usize> {
        self.names.iter().rposition(|n| n.starts_with('k'))
    }

    fn push(&mut self, name: String, v: i32) {
        self.names.push(name);
        self.vals.push(v);
    }

    fn truncate(&mut self, n: usize) {
        self.names.truncate(n);
        self.vals.truncate(n);
    }
}

fn arrow(d: &EaDiscr) -> String {
    match d {
        EaDiscr::True => "-true->".into(),
        EaDiscr::False => "-false->".into(),
        EaDiscr::Int(k) => format!("-{k}->"),
        EaDiscr::Str(s) => format!("-\"{}\"->", SAY[*s as usize]),
        EaDiscr::Default => "-_->".into(),
    }
}

fn sum(sc: &mut Sc, v: &EaVal, k: i32) -> String {
    match k {
        0 => sc.name(v),
        k => format!("{} + {k}", sc.name(v)),
    }
}

fn fresh(p: &str, next: &mut u32) -> String {
    *next += 1;
    format!("{p}{next}")
}

/// The source of `stmts` (the model's names: the scope at each line).
fn render(stmts: &[EaStmt], sc: &mut Sc, next: &mut u32, s: &mut String) {
    for st in stmts {
        match st {
            EaStmt::Print(v, k) => s.push_str(&format!("({}) -> println;\n", sum(sc, v, *k))),
            EaStmt::Say(x) => s.push_str(&format!("\"{}\" -> println;\n", SAY[*x as usize])),
            EaStmt::Bind(v, k) => {
                let n = fresh("x", next);
                s.push_str(&format!("({}) -> {n};\n", sum(sc, v, *k)));
                sc.push(n, 0);
            }
            EaStmt::Div(v, used) => {
                let n = fresh("q", next);
                s.push_str(&format!("100 / ({}) -> {n};\n", sc.name(v)));
                if *used {
                    s.push_str(&format!("{n} -> println;\n"));
                }
            }
            EaStmt::Call(v) => s.push_str(&format!("({}) -> note;\n", sc.name(v))),
            EaStmt::Pick(v, k, x, y) => {
                let n = fresh("p", next);
                let (v, x, y) = (sc.name(v), sc.name(x), sc.name(y));
                s.push_str(&format!(
                    "({v} > {k}) -> {{\n-true-> {x};\n-false-> {y};\n}} -> {n};\n"
                ));
                sc.push(n, 0);
            }
            EaStmt::Guard(g) => {
                let head = match &g.scrut {
                    EaScrut::Gt(v, k) => format!("({} > {k})", sc.name(v)),
                    EaScrut::Mod(v, m) => format!("({} % {m})", sc.name(v)),
                    EaScrut::Str(x) => {
                        let n = fresh("s", next);
                        s.push_str(&format!("\"{}\" -> {n};\n", SAY[*x as usize]));
                        n
                    }
                };
                // Step 6: a guard of prints as a value guard, then a print.
                if sc.form == Form::ValuePrint && forms::prints_only(g) {
                    s.push_str(&format!("{head} -> {{\n"));
                    for (d, body) in &g.arms {
                        let [EaStmt::Print(v, k)] = body.as_slice() else {
                            unreachable!("prints_only")
                        };
                        s.push_str(&format!("{} ({});\n", arrow(d), sum(sc, v, *k)));
                    }
                    s.push_str("} -> println;\n");
                    continue;
                }
                // D3: the arrows on the scrutinee's line and each `}`'s.
                let one = forms::one_line(sc.form, g);
                s.push_str(&head);
                if !one {
                    s.push_str(" -> {\n");
                }
                // Each arm from the scope before the guard; `m` unreadable
                // after it when some arm's loop carried it.
                let pre = sc.poisoned;
                let mut arms: Vec<(bool, usize)> = Vec::new();
                for (i, (d, body)) in g.arms.iter().enumerate() {
                    if one {
                        s.push_str(if i == 0 { " " } else { "} " });
                    }
                    s.push_str(&format!("{} {{\n", arrow(d)));
                    let (n, r) = (sc.names.len(), sc.m_reads);
                    sc.poisoned = pre;
                    sc.arm += 1;
                    render(body, sc, next, s);
                    sc.arm -= 1;
                    sc.truncate(n);
                    arms.push((!pre && sc.poisoned, sc.m_reads - r));
                    if !one {
                        s.push_str("}\n");
                    }
                }
                s.push_str("}\n");
                sc.poisoned = pre || arms.iter().any(|a| a.0);
                let carry = arms.iter().position(|a| a.0);
                if let Some(c) = carry
                    && arms.iter().enumerate().any(|(i, a)| i != c && a.1 > 0)
                {
                    sc.sibling_m += 1;
                }
            }
            EaStmt::Loop(l) => render_loop(l, sc, next, s),
            EaStmt::Loops(p) => {
                render_loop(&p.0, sc, next, s);
                render_loop(&p.1, sc, next, s);
            }
            EaStmt::Shadow(v, k) => {
                let l = fresh("s", next);
                let v = sum(sc, v, *k);
                s.push_str(&format!(
                    ":{l} {{\nmut m: i32 <- ({v});\nm + 1 -> m;\nm -> println;\n}}\n"
                ));
            }
            EaStmt::Once(b, k) => {
                let l = fresh("o", next);
                s.push_str(&format!(":{l} {{\n"));
                let n = sc.names.len();
                render(b, sc, next, s);
                sc.truncate(n);
                // In an arm the line is written whatever `m` is (it reads
                // `m` after a loop that carried it too: its final value,
                // drift-map D8.5); in `go`'s body only while `m` is readable.
                if let Some(k) = k
                    && (sc.arm > 0 || !sc.poisoned)
                {
                    sc.m_reads += 1;
                    s.push_str(&format!("m + {k} -> m;\n"));
                }
                s.push_str("}\n");
            }
        }
    }
}

fn render_loop(l: &EaLoop, sc: &mut Sc, next: &mut u32, s: &mut String) {
    let i = fresh("i", next);
    let k = fresh("k", next);
    s.push_str(&format!("mut {i}: i32 <- 0;\nloop {{\n"));
    let n = sc.names.len();
    let prev = sc.exit().map_or("a".to_string(), |e| sc.names[e].clone());
    let outer = sc.trip.replace((i.clone(), 0));
    render(&l.pre, sc, next, s);
    s.push_str(&format!("({i} < {}) -> {{\n-true-> {{\n", l.trips));
    let m = sc.names.len();
    if l.reads_exit {
        let x = fresh("x", next);
        s.push_str(&format!("({prev} + {i}) -> {x};\n"));
        sc.push(x, 0);
    }
    render(&l.jump, sc, next, s);
    sc.truncate(m);
    let carries = l.carries_m && !sc.poisoned;
    if carries {
        sc.m_reads += 1;
        s.push_str("m + 1 -> m;\n");
    }
    s.push_str(&format!("{i} + 1 -> {i};\n-> loop;\n}}\n"));
    match &l.exit {
        // The exit trip's values: what `pre` bound, the counter, `m`.
        Some(g) => {
            s.push_str("-false-> {\n");
            render(std::slice::from_ref(g), sc, next, s);
            s.push_str("}\n}\n}\n");
        }
        None => s.push_str(&format!("-false-> {i} -> {k};\n}}\n}}\n")),
    }
    sc.truncate(n);
    sc.trip = outer;
    sc.poisoned |= carries;
    sc.carry_in_arm += usize::from(carries && sc.arm > 0);
    if l.exit.is_none() {
        if l.print_exit {
            s.push_str(&format!("{k} -> println;\n"));
        }
        sc.push(k, 0);
    }
}

/// Run `stmts` (the model). `false`: it trapped.
fn eval(stmts: &[EaStmt], sc: &mut Sc, a: i32, b: i32, out: &mut String, c: &mut Census) -> bool {
    for st in stmts {
        match st {
            EaStmt::Print(v, k) => out.push_str(&format!("{}\n", sc.val(v, a, b) + k)),
            EaStmt::Say(x) => out.push_str(&format!("{}\n", SAY[*x as usize])),
            EaStmt::Bind(v, k) => {
                let x = sc.val(v, a, b) + k;
                sc.push(String::new(), x);
            }
            EaStmt::Div(v, used) => {
                let d = sc.val(v, a, b);
                if d == 0 {
                    return false;
                }
                let q = 100i32.wrapping_div(d);
                if *used {
                    out.push_str(&format!("{q}\n"));
                }
            }
            EaStmt::Call(v) => out.push_str(&format!("n{}\n", sc.val(v, a, b))),
            EaStmt::Pick(v, k, x, y) => {
                let p = if sc.val(v, a, b) > *k {
                    sc.val(x, a, b)
                } else {
                    sc.val(y, a, b)
                };
                sc.push(String::new(), p);
            }
            EaStmt::Guard(g) => {
                let pick = |d: &EaDiscr| -> bool {
                    match (&g.scrut, d) {
                        (EaScrut::Gt(v, k), EaDiscr::True) => sc.val(v, a, b) > *k,
                        (EaScrut::Gt(v, k), EaDiscr::False) => sc.val(v, a, b) <= *k,
                        (EaScrut::Mod(v, m), EaDiscr::Int(x)) => {
                            sc.val(v, a, b).wrapping_rem(*m) == *x
                        }
                        (EaScrut::Str(s), EaDiscr::Str(x)) => s == x,
                        _ => false,
                    }
                };
                let chosen = g
                    .arms
                    .iter()
                    .position(|(d, _)| pick(d))
                    .or_else(|| g.arms.iter().position(|(d, _)| *d == EaDiscr::Default));
                if chosen.is_none() {
                    c.missed += 1;
                }
                for (i, (_, body)) in g.arms.iter().enumerate() {
                    if Some(i) == chosen {
                        continue;
                    }
                    // Would the untaken arm trap? (the census: spared)
                    let mut dry = sc.clone();
                    if !eval(
                        body,
                        &mut dry,
                        a,
                        b,
                        &mut String::new(),
                        &mut Census::default(),
                    ) {
                        c.spared += 1;
                    }
                }
                let pre = sc.poisoned;
                if let Some(i) = chosen {
                    let n = sc.names.len();
                    sc.arm += 1;
                    let ok = eval(&g.arms[i].1, sc, a, b, out, c);
                    sc.arm -= 1;
                    sc.truncate(n);
                    if !ok {
                        return false;
                    }
                }
                // Lexical: whichever arm ran, `m` is unreadable after the
                // guard when some arm's loop carried it.
                sc.poisoned = poisons(std::slice::from_ref(st), pre);
            }
            EaStmt::Loop(l) => {
                if !eval_loop(l, sc, a, b, out, c) {
                    return false;
                }
            }
            EaStmt::Loops(p) => {
                if !eval_loop(&p.0, sc, a, b, out, c) || !eval_loop(&p.1, sc, a, b, out, c) {
                    return false;
                }
            }
            EaStmt::Shadow(v, k) => {
                let x = sc.val(v, a, b).wrapping_add(*k).wrapping_add(1);
                out.push_str(&format!("{x}\n"));
            }
            EaStmt::Once(body, k) => {
                let n = sc.names.len();
                let ok = eval(body, sc, a, b, out, c);
                sc.truncate(n);
                if !ok {
                    return false;
                }
                // The line as rendered: in an arm always (the arm ran).
                if let Some(k) = k
                    && (sc.arm > 0 || !sc.poisoned)
                {
                    sc.m = sc.m.wrapping_add(*k);
                }
            }
        }
    }
    true
}

fn eval_loop(l: &EaLoop, sc: &mut Sc, a: i32, b: i32, out: &mut String, c: &mut Census) -> bool {
    let n = sc.names.len();
    let prev = sc.exit().map_or(a, |e| sc.vals[e]);
    let outer = sc.trip.take();
    let carries = l.carries_m && !sc.poisoned;
    for i in 0..=l.trips {
        sc.trip = Some((String::new(), i));
        if !eval(&l.pre, sc, a, b, out, c) {
            return false;
        }
        if i < l.trips {
            if l.reads_exit {
                sc.push(String::new(), prev + i);
            }
            if !eval(&l.jump, sc, a, b, out, c) {
                return false;
            }
            // The jump arm's own `m + 1 -> m;`, after its statements.
            if carries {
                sc.m = sc.m.wrapping_add(1);
            }
        } else if let Some(g) = &l.exit
            && !eval(std::slice::from_ref(g), sc, a, b, out, c)
        {
            return false;
        }
        sc.truncate(n);
    }
    sc.trip = outer;
    sc.poisoned |= carries;
    if l.exit.is_none() {
        if l.print_exit {
            out.push_str(&format!("{}\n", l.trips));
        }
        sc.push("k".into(), l.trips);
    }
    true
}

/// What the model met on the calls' paths.
#[derive(Default)]
struct Census {
    /// guards whose case no arm names (nothing ran)
    missed: usize,
    /// untaken arms that would have trapped
    spared: usize,
}

impl EffectArms {
    pub fn src(&self) -> String {
        self.rendered().0
    }

    /// The source, and the scope the rendering ended with (its counters).
    fn rendered(&self) -> (String, Sc) {
        self.rendered_in(Form::Block)
    }

    fn rendered_in(&self, form: Form) -> (String, Sc) {
        let mut s = String::from("fn note(x: i32) {\n\"n\" -> print;\nx -> println;\n}\n\n");
        s.push_str("fn go(a: i32, b: i32) {\nmut m: i32 <- a + b;\n");
        let mut sc = Sc {
            form,
            ..Sc::default()
        };
        render(&self.body, &mut sc, &mut 0, &mut s);
        s.push_str("}\n\nfn main() {\n() -> time -> t;\n");
        s.push_str("(t >= 0.0) -> {\n-true-> 1;\n-false-> 0;\n} -> one;\n");
        for (a, b) in &self.calls {
            s.push_str(&format!("({a} * one, {b} * one) -> go;\n"));
        }
        s.push_str("}\n");
        (s, sc)
    }

    /// Whether a block run once assigns `m` in an arm (drift-map D8.2: the
    /// guard merges the write; before, lowering refused the program, L1408).
    pub fn writes_in_arm(&self) -> bool {
        assigns_in_arm(&self.body, false)
    }

    /// The ADR's meaning: the output, and whether a call traps.
    pub fn expect(&self) -> EaRun {
        self.run_census().0
    }

    fn run_census(&self) -> (EaRun, Census) {
        let mut out = String::new();
        let mut c = Census::default();
        for &(a, b) in &self.calls {
            let mut sc = Sc {
                m: a.wrapping_add(b),
                ..Sc::default()
            };
            if !eval(&self.body, &mut sc, a, b, &mut out, &mut c) {
                return (EaRun { out, trapped: true }, c);
            }
        }
        (
            EaRun {
                out,
                trapped: false,
            },
            c,
        )
    }

    /// Census of the shapes the program holds: `[missing cases written,
    /// a default standing for a pole, integer matches, string matches,
    /// guards three deep, loops in arms, guards in loop bodies before the
    /// routing guard, guards in jump arms, effectful calls in arms, missed
    /// at run time (a case no arm names was picked), untaken arms that would
    /// trap, loops in arms reading the result of a printing loop before them
    /// in an unused line, blocks run once in arms, guards one arm of which
    /// carries `m` in a loop while another reads it, loops carrying `m` in
    /// arms, blocks declaring and rebinding their own `m` in arms, loop exit
    /// arms ending in a statement guard]`.
    pub fn census(&self) -> [usize; 17] {
        let mut k = [0usize; 17];
        shapes(&self.body, 0, false, &mut k);
        let (_, c) = self.run_census();
        k[9] = c.missed;
        k[10] = c.spared;
        let (_, sc) = self.rendered();
        k[13] = sc.sibling_m;
        k[14] = sc.carry_in_arm;
        k
    }
}

fn shapes(stmts: &[EaStmt], depth: usize, in_arm: bool, k: &mut [usize; 17]) {
    for st in stmts {
        match st {
            EaStmt::Guard(g) => {
                let has = |d: EaDiscr| g.arms.iter().any(|(x, _)| *x == d);
                let missing = match g.scrut {
                    EaScrut::Gt(..) => {
                        !(has(EaDiscr::True) && has(EaDiscr::False)) && !has(EaDiscr::Default)
                    }
                    _ => !has(EaDiscr::Default),
                };
                k[0] += usize::from(missing);
                k[1] += usize::from(matches!(g.scrut, EaScrut::Gt(..)) && has(EaDiscr::Default));
                k[2] += usize::from(matches!(g.scrut, EaScrut::Mod(..)));
                k[3] += usize::from(matches!(g.scrut, EaScrut::Str(_)));
                k[4] += usize::from(depth == 2);
                for (_, body) in &g.arms {
                    shapes(body, depth + 1, true, k);
                }
            }
            EaStmt::Loop(l) => loop_shapes(l, depth, in_arm, k),
            EaStmt::Loops(p) => {
                loop_shapes(&p.0, depth, in_arm, k);
                loop_shapes(&p.1, depth, in_arm, k);
                k[11] += usize::from(in_arm && p.1.reads_exit && loop_acts(&p.0));
            }
            EaStmt::Call(_) => k[8] += usize::from(in_arm),
            EaStmt::Once(b, _) => {
                k[12] += usize::from(in_arm);
                shapes(b, depth, in_arm, k);
            }
            EaStmt::Shadow(..) => k[15] += usize::from(in_arm),
            _ => {}
        }
    }
}

fn loop_shapes(l: &EaLoop, depth: usize, in_arm: bool, k: &mut [usize; 17]) {
    k[5] += usize::from(in_arm);
    k[6] += l
        .pre
        .iter()
        .filter(|s| matches!(s, EaStmt::Guard(_)))
        .count();
    k[7] += l
        .jump
        .iter()
        .filter(|s| matches!(s, EaStmt::Guard(_)))
        .count();
    k[16] += usize::from(l.exit.is_some());
    for b in loop_stmts(l) {
        shapes(b, depth, in_arm, k);
    }
}
