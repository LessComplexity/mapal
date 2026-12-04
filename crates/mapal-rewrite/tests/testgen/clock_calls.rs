//! clock-order: generated programs whose clock reads bracket inlined calls —
//! none of them a suite program. `main` reads the clock once (`seed`: the
//! inputs derive from it, so no compile-time evaluation folds them), makes
//! two arrays `a`, `b` before every bracket, then runs statements: clock
//! reads, calls, and maps of its own (the control). A call is a chain of
//! helpers `h{k}_0 → h{k}_1 → …` (nested calls), each doing tagged work
//! before calling the next; any of them may read the clock around its own
//! work (a bracket inside the callee). Each statement's helpers are written
//! above or below `main` (an inlined copy's source positions are the
//! callee's). A call reads `a` (made before every bracket: the shape whose
//! map ran before `t0`) or an earlier statement's output.
//!
//! Three more shapes: a call again of an earlier statement's helpers on the
//! same arguments — a warm-up before the first read, a repeat in a later
//! bracket (two inlined copies of one body: one value to CSE); a call in a
//! guard arm (no clock read there: effectful arms are not in the language),
//! and — drawn only by [`clock_calls_strategy_with`]`(true)` — the arm
//! reading a value made by a helper before a clock read (`pre`: only that
//! arm reads it, so it should run where it is written, not with the arm;
//! ADR-0053 step 1's guard ownership, G5);
//! and an effectful loop reading the clock once a trip, a helper chain on
//! the loop's state written before the read and another after it (the read
//! stays on the host: `path_plan`'s checkpoint waits). Statements after a
//! loop run after its last read — a pure loop among them. A helper holding
//! such a loop (`z{k}`, its chain before the trip's read) is never inlined:
//! `main` calls it, and the call is a clock read of `main`'s walks
//! (`CategoryIr::reads_clock`) — the work written after it runs after it.
//! A helper's work may hold a matrix product (form 3: a packed site in the
//! native walk, whose pack keeps the site's clock order).
//!
//! Review round 6's shapes: `z{k}` ends with work on its input the loop
//! does not read (`post`, held in its own walk until the loop ran); `main`
//! may call `z{k}` through `w{k}`, a helper whose loop calls it (kept: a
//! clock read of `main` only through a chain of calls); an effectful loop's
//! trip may read the clock only through a call of a `z{k}` holding its
//! after-chain (a loop fence through a call); and a guard arm may read
//! `bad`, an index not proven in bounds that `main` makes before every
//! statement (a trap site of the arm's own work: the arm's task straddles
//! every fence before the guard, and work written after one stays after it).
//!
//! Every piece of work carries an `f32` tag constant, distinct but for a
//! repeated call's, and the generator records each tag's clock epochs the
//! program's text gives it: the clock reads that run before it, counted
//! over the whole program (`abs`, the inlined arms; a read in a loop once,
//! at its place in the trip; a call of a helper that reads the clock once)
//! and in its own function (`local`, a helper kept as a call). The work of
//! a `z{k}` helper's chain (`kept`) counts in `z{k}`'s walk on every arm.

use proptest::prelude::*;

/// One statement of `main` after the inputs.
#[derive(Clone, Debug)]
pub enum ClockStmt {
    /// `() -> time -> t{j};`
    Clock,
    /// A call of a helper chain.
    Call(ClockCall),
    /// `main`'s own map of `a` / the input it reads.
    Own { reads_last: bool },
    /// Statement `of`'s helper chain called again on `(a, b)` (`of` a call
    /// reading `a`).
    Again { of: usize },
    /// A helper chain (no clock read) called in a guard arm; with `pre`, on
    /// a value `q{k}_0` made before a clock read (`e{k}`) the arm alone reads;
    /// with `trap`, the arm adds `bad` (made before every statement, an index
    /// not proven in bounds) to the chain's output, and the condition is
    /// `a[0] >= -100.0` (a task's value: the arm is a task, not the host's).
    Guard(ClockCall, bool, bool),
    /// A pure loop (no effect) of a helper chain over its state, from `a`.
    Pure(ClockCall, u8),
    /// An effectful loop reading the clock once a trip.
    Loop(ClockLoop),
    /// A call of a helper `z{k}` holding an effectful loop of `u8` trips
    /// (kept as a call): the chain on its state before the trip's clock read,
    /// and `post` after the loop. With `wrapped`, `main` calls `w{k}`, whose
    /// loop (two trips) calls `z{k}`.
    Timed(ClockCall, u8, bool),
}

/// One call statement's helper chain.
#[derive(Clone, Debug)]
pub struct ClockCall {
    /// Helpers below the first: 0 one helper, 1 an outer and an inner, 2 three.
    pub nest: u8,
    /// The work of each helper: 0 a map, 1 a fold, a scalar on its result and
    /// a map capturing both, 2 a matrix of `x` and `y` and its product with
    /// `x` (a tile site; the next helper's map of it an epilogue), 3 a
    /// matrix of `x` and `y` at most 16 square, its square (a matrix
    /// product: packed on the native walk) and `x` plus its cells.
    pub forms: [u8; 3],
    /// Helper `l` reads the clock before and after its own work (before it
    /// calls the next).
    pub clocks: [bool; 3],
    /// The helpers are written below `main`.
    pub below: bool,
    /// The call reads the last statement output (else `a`).
    pub reads_last: bool,
}

/// An effectful loop: `trips` trips over `acc` (the last output or `a`), a
/// chain `h{k}` on the state before the trip's clock read, `g{k}` after it.
/// `timed`: the trip reads the clock only through a call of `z{k}` (`trips`
/// trips of its own) holding the `g{k}` chain before its read.
#[derive(Clone, Debug)]
pub struct ClockLoop {
    pub before: ClockCall,
    pub after: ClockCall,
    pub trips: u8,
    pub timed: bool,
}

/// One generated program.
#[derive(Clone, Debug)]
pub struct ClockProg {
    /// The arrays' length.
    pub n: u64,
    pub stmts: Vec<ClockStmt>,
    pub law: [u8; 4],
}

/// A tag's expected epochs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TagEpoch {
    /// Clock reads before the work over the whole program's run (`kept`: in
    /// its `z{k}` helper's run).
    pub abs: u32,
    /// Clock reads before it in the function written around it.
    pub local: u32,
    /// The work of a `z{k}` helper's chain: in `z{k}` on every arm (inlined:
    /// its chain inlined into it), never in `main`.
    pub kept: bool,
}

fn call_strategy() -> impl Strategy<Value = ClockCall> {
    (
        0u8..3,
        prop::array::uniform3(0u8..4),
        any::<[bool; 4]>(),
        any::<bool>(),
        any::<bool>(),
    )
        .prop_map(
            |(nest, forms, [c0, c1, c2, outer], below, reads_last)| ClockCall {
                nest,
                forms,
                // An outer helper's clock one time in four, the innermost's one
                // in two: most chains keep a stretch without a bracket.
                clocks: [c0 && outer, c1 && outer, c2],
                below,
                reads_last,
            },
        )
}

/// `pre_guard`: a guard statement may read a value made before a clock read
/// (`ClockStmt::Guard(_, true)`); the draws are the same either way.
fn stmt_strategy(pre_guard: bool) -> impl Strategy<Value = ClockStmt> {
    prop_oneof![
        3 => Just(ClockStmt::Clock),
        4 => call_strategy().prop_map(ClockStmt::Call),
        1 => any::<bool>().prop_map(|reads_last| ClockStmt::Own { reads_last }),
        2 => (call_strategy(), any::<[bool; 2]>()).prop_map(move |(c, [pre, trap])| {
            ClockStmt::Guard(ClockCall { clocks: [false; 3], ..c }, pre && pre_guard, trap)
        }),
        1 => (call_strategy(), 1u8..3)
            .prop_map(|(c, trips)| ClockStmt::Pure(ClockCall { clocks: [false; 3], ..c }, trips)),
        1 => (call_strategy(), call_strategy(), 1u8..3, any::<bool>()).prop_map(
            |(before, after, trips, timed)| {
                ClockStmt::Loop(ClockLoop {
                    before,
                    after,
                    trips,
                    timed,
                })
            }
        ),
        1 => (call_strategy(), 1u8..3, any::<bool>())
            .prop_map(|(c, trips, wrapped)| ClockStmt::Timed(c, trips, wrapped)),
    ]
}

/// The programs without a guard arm on a value made before a clock read.
pub fn clock_calls_strategy() -> impl Strategy<Value = ClockProg> {
    clock_calls_strategy_with(false)
}

/// The programs; with `pre_guard`, a guard statement may read a value made
/// before a clock read that only its taken arm reads (`ClockStmt::Guard(_,
/// true)`, review round 2's finding 2 — open).
pub fn clock_calls_strategy_with(pre_guard: bool) -> impl Strategy<Value = ClockProg> {
    (
        prop::sample::select(vec![8u64, 16, 64]),
        prop::collection::vec(stmt_strategy(pre_guard), 2..8),
        any::<[u8; 4]>(),
        any::<[bool; 2]>(),
    )
        .prop_map(|(n, mut stmts, law, [warm, again])| {
            // Every program brackets: a read first, and one after the last call.
            if !matches!(stmts.first(), Some(ClockStmt::Clock)) {
                stmts.insert(0, ClockStmt::Clock);
            }
            if !stmts.iter().any(|s| matches!(s, ClockStmt::Call(_))) {
                stmts.push(ClockStmt::Call(ClockCall {
                    nest: 1,
                    forms: [law[0] % 3, law[1] % 3, 0],
                    clocks: [false; 3],
                    below: false,
                    reads_last: false,
                }));
            }
            if !matches!(stmts.last(), Some(ClockStmt::Clock)) {
                stmts.push(ClockStmt::Clock);
            }
            // A call of `a` again: in the last bracket, and as a warm-up
            // before the first read.
            let on_a = stmts.iter().position(|s| match s {
                ClockStmt::Call(c) => !c.reads_last,
                _ => false,
            });
            if let Some(of) = on_a {
                if again {
                    stmts.insert(stmts.len() - 1, ClockStmt::Again { of });
                }
                if warm {
                    for s in &mut stmts {
                        if let ClockStmt::Again { of } = s {
                            *of += 1;
                        }
                    }
                    stmts.insert(0, ClockStmt::Again { of: of + 1 });
                }
            }
            ClockProg { n, stmts, law }
        })
}

/// The tag of statement `k`'s helper at depth `level` (level 3: `main`'s own
/// map; 4 + `l`: a loop's helper after its read; 7: a guard's `pre` value):
/// exact in `f32`, unlike every other constant the programs use.
pub fn clock_tag(k: usize, level: usize) -> f32 {
    3.125 + 4.0 * (k * 8 + level) as f32
}

impl ClockProg {
    /// The helpers `{name}{k}_{l}` of chain `c`, tags from `base`.
    fn helpers(&self, name: &str, k: usize, base: usize, c: &ClockCall) -> String {
        let n = self.n;
        let mut s = String::new();
        for level in 0..=c.nest as usize {
            let tag = format!("{:?}", clock_tag(k, base + level));
            let inner = level == c.nest as usize;
            let read_clock = c.clocks[level];
            s.push_str(&format!(
                "fn {name}{k}_{level}(x: [f32; {n}], y: [f32; {n}]) -> [f32; {n}] {{\n"
            ));
            if read_clock {
                s.push_str("    () -> time -> s0;\n");
            }
            s.push_str(&format!("    {n} -> iota -> p;\n"));
            if c.forms[level] == 0 {
                s.push_str(&format!(
                    "    p -> map {{\n        i -> x[i] * {tag} + y[i]\n    }} -> u;\n"
                ));
            } else if c.forms[level] == 2 {
                s.push_str(&format!(
                    "    {} -> iota -> map {{\n        t -> x[t % {n}] * y[t / {n}] * {tag}\n    }} -> m;\n    p -> map {{\n        i -> (0.0, p) -> fold {{\n            acc, k -> acc + m[i * {n} + k] * x[k]\n        }}\n    }} -> u;\n",
                    n * n
                ));
            } else if c.forms[level] == 3 {
                // The square of the matrix's leading `w × w` block (`w` at
                // most 16: the oracle runs every program three times).
                let w = n.min(16);
                s.push_str(&format!(
                    "    {ww} -> iota -> q;\n    {w} -> iota -> r;\n    q -> map {{\n        t -> x[t % {w}] * y[t / {w}] * {tag}\n    }} -> m;\n    q -> map {{\n        t ->\n        t / {w} -> i;\n        t % {w} -> j;\n        (0.0, r) -> fold {{\n            acc, k -> acc + m[i * {w} + k] * m[k * {w} + j]\n        }}\n    }} -> mm;\n    p -> map {{\n        i -> x[i] + mm[i % {ww}]\n    }} -> u;\n",
                    ww = w * w
                ));
            } else {
                s.push_str(&format!(
                    "    (0.0, p) -> fold {{\n        acc, i -> acc + x[i] * {tag}\n    }} -> tot;\n    tot * 0.0625 + {tag} -> s;\n    p -> map {{\n        i -> x[i] * s + y[i] * {tag}\n    }} -> u;\n"
                ));
            }
            if read_clock {
                s.push_str("    () -> time -> s1;\n    (s1 >= s0) -> println;\n");
            }
            if inner {
                s.push_str("    u -> ret;\n");
            } else {
                s.push_str(&format!("    (u, y) -> {name}{k}_{} -> ret;\n", level + 1));
            }
            s.push_str("}\n\n");
        }
        s
    }

    /// `z{k}`: a helper holding an effectful loop of `trips` trips over
    /// `acc` (from `x`), the chain `{name}{k}_0` on the state before the
    /// trip's clock read; after the loop, `post` (tag level 3) on `x` — not
    /// read by the loop: its walk holds it until the loop ran — printed and
    /// added to the loop's exit.
    fn timed_helper(&self, k: usize, name: &str, trips: u8) -> String {
        let n = self.n;
        let tag = format!("{:?}", clock_tag(k, 3));
        format!(
            "fn z{k}(x: [f32; {n}], y: [f32; {n}]) -> [f32; {n}] {{\n    mut acc: [f32; {n}] <- x;\n    mut i: i32 <- 0;\n    loop {{\n        (i < {trips}) -> {{\n            -true-> {{\n                (acc, y) -> {name}{k}_0 -> v;\n                () -> time -> l;\n                (l >= 0.0) -> println;\n                v -> acc;\n                i + 1 -> i;\n                -> loop;\n            }}\n            -false-> acc -> res;\n        }}\n    }}\n    {n} -> iota -> p;\n    p -> map {{\n        i -> x[i] * {tag} + y[i]\n    }} -> post;\n    post[0] -> println;\n    p -> map {{\n        i -> res[i] + post[i]\n    }} -> out;\n    out -> ret;\n}}\n\n"
        )
    }

    /// The program's source (unformatted; the test formats it).
    pub fn src(&self) -> String {
        let n = self.n;
        let [l0, l1, l2, l3] = self.law.map(u64::from);
        let (mut above, mut below) = (String::new(), String::new());
        let mut place = |c: &ClockCall, text: String| match c.below {
            true => below.push_str(&text),
            false => above.push_str(&text),
        };
        let mut main = String::from("fn main() {\n    () -> time -> seed;\n");
        main.push_str(
            "    (seed >= 0.0) -> {\n        -true-> 1.0;\n        -false-> 2.0;\n    } -> one;\n",
        );
        main.push_str(&format!("    {n} -> iota -> p;\n"));
        main.push_str(&format!(
            "    p -> map {{\n        i ->\n        (i * {} + {}) % 7 - 3 -> widen<f32> -> w;\n        w * one\n    }} -> a;\n",
            1 + 2 * (l0 % 4),
            l1 % 5
        ));
        main.push_str(&format!(
            "    p -> map {{\n        i ->\n        (i * {} + {}) % 5 - 2 -> widen<f32> -> w;\n        w * one\n    }} -> b;\n",
            1 + 2 * (l2 % 3),
            l3 % 3
        ));
        // `bad`: `a[1]` on every run, its index not proven in bounds.
        if self
            .stmts
            .iter()
            .any(|s| matches!(s, ClockStmt::Guard(_, _, true)))
        {
            main.push_str(&format!(
                "    (a[0] < -100.0) -> {{\n        -true-> {};\n        -false-> 1;\n    }} -> jb;\n    a[jb] -> bad;\n",
                n + 3
            ));
        }
        let (mut clocks, mut outs) = (0usize, Vec::<String>::new());
        for (k, st) in self.stmts.iter().enumerate() {
            let last = outs.last().cloned().unwrap_or_else(|| "a".to_string());
            let arg = |reads_last: bool| if reads_last { last.clone() } else { "a".into() };
            match st {
                ClockStmt::Clock => {
                    main.push_str(&format!("    () -> time -> t{clocks};\n"));
                    clocks += 1;
                }
                ClockStmt::Own { reads_last } => {
                    let tag = format!("{:?}", clock_tag(k, 3));
                    main.push_str(&format!(
                        "    p -> map {{\n        i -> {}[i] * {tag} + b[i]\n    }} -> o{k};\n",
                        arg(*reads_last)
                    ));
                    outs.push(format!("o{k}"));
                }
                ClockStmt::Call(c) => {
                    main.push_str(&format!(
                        "    ({}, b) -> h{k}_0 -> c{k};\n",
                        arg(c.reads_last)
                    ));
                    outs.push(format!("c{k}"));
                    place(c, self.helpers("h", k, 0, c));
                }
                ClockStmt::Again { of } => {
                    main.push_str(&format!("    (a, b) -> h{of}_0 -> c{k};\n"));
                    outs.push(format!("c{k}"));
                }
                ClockStmt::Guard(c, pre, trap) => {
                    let x = arg(c.reads_last);
                    let mut y = x.clone();
                    if *pre {
                        let q = ClockCall {
                            nest: 0,
                            ..c.clone()
                        };
                        main.push_str(&format!(
                            "    ({x}, b) -> q{k}_0 -> e{k};\n    () -> time -> t{clocks};\n"
                        ));
                        clocks += 1;
                        place(c, self.helpers("q", k, 7, &q));
                        y = format!("e{k}");
                    }
                    // With `trap`, the condition is a task's value (always
                    // true): the `Phi` and its arm are a task, not the host's.
                    let (cond, arm) = match trap {
                        true => (
                            "a[0] >= -100.0",
                            format!(
                                "            p -> map {{\n                i -> r{k}[i] + bad\n            }} -> s{k};\n            s{k}\n"
                            ),
                        ),
                        false => ("seed >= 0.0", format!("            r{k}\n")),
                    };
                    main.push_str(&format!(
                        "    ({cond}) -> {{\n        -true-> {{\n            ({y}, b) -> h{k}_0 -> r{k};\n{arm}        }}\n        -false-> {x};\n    }} -> c{k};\n"
                    ));
                    outs.push(format!("c{k}"));
                    place(c, self.helpers("h", k, 0, c));
                }
                ClockStmt::Pure(c, trips) => {
                    // On `a`: seeded from an effectful loop's exit, a pure
                    // loop does not lower (`L1901 TokenNotEscaping`, as in
                    // the snapshot — not a clock-order matter).
                    main.push_str(&format!(
                        "    mut x{k}: [f32; {n}] <- a;\n    mut j{k}: i32 <- 0;\n    loop {{\n        (j{k} < {trips}) -> {{\n            -true-> {{\n                (x{k}, b) -> h{k}_0 -> y{k};\n                y{k} -> x{k};\n                j{k} + 1 -> j{k};\n                -> loop;\n            }}\n            -false-> x{k} -> c{k};\n        }}\n    }}\n"
                    ));
                    outs.push(format!("c{k}"));
                    place(c, self.helpers("h", k, 0, c));
                }
                ClockStmt::Timed(c, trips, wrapped) => {
                    let callee = if *wrapped { "w" } else { "z" };
                    main.push_str(&format!(
                        "    ({}, b) -> {callee}{k} -> c{k};\n",
                        arg(c.reads_last)
                    ));
                    outs.push(format!("c{k}"));
                    if *wrapped {
                        place(
                            c,
                            format!(
                                "fn w{k}(x: [f32; {n}], y: [f32; {n}]) -> [f32; {n}] {{\n    mut acc: [f32; {n}] <- x;\n    mut i: i32 <- 0;\n    loop {{\n        (i < 2) -> {{\n            -true-> {{\n                (acc, y) -> z{k} -> v;\n                v -> acc;\n                i + 1 -> i;\n                -> loop;\n            }}\n            -false-> acc -> res;\n        }}\n    }}\n    res -> ret;\n}}\n\n"
                            ),
                        );
                    }
                    place(c, self.timed_helper(k, "h", *trips));
                    place(c, self.helpers("h", k, 0, c));
                }
                ClockStmt::Loop(l) => {
                    // `timed`: the trip's read is the call of `z{k}`.
                    let read = match l.timed {
                        true => format!("                (v{k}, b) -> z{k} -> w{k};\n"),
                        false => format!(
                            "                () -> time -> l{k};\n                (l{k} >= seed) -> println;\n                (v{k}, b) -> g{k}_0 -> w{k};\n"
                        ),
                    };
                    main.push_str(&format!(
                        "    mut acc{k}: [f32; {n}] <- {};\n    mut i{k}: i32 <- 0;\n    loop {{\n        (i{k} < {}) -> {{\n            -true-> {{\n                (acc{k}, b) -> h{k}_0 -> v{k};\n{read}                w{k} -> acc{k};\n                i{k} + 1 -> i{k};\n                -> loop;\n            }}\n            -false-> acc{k} -> c{k};\n        }}\n    }}\n",
                        arg(l.before.reads_last),
                        l.trips
                    ));
                    if l.timed {
                        place(&l.after, self.timed_helper(k, "g", l.trips));
                    }
                    outs.push(format!("c{k}"));
                    place(&l.before, self.helpers("h", k, 0, &l.before));
                    place(&l.after, self.helpers("g", k, 4, &l.after));
                }
            }
        }
        for o in &outs {
            main.push_str(&format!(
                "    {o}[0] -> println;\n    {o}[{}] -> println;\n",
                n - 1
            ));
        }
        for j in 1..clocks {
            main.push_str(&format!("    (t{j} >= t{}) -> println;\n", j - 1));
        }
        main.push_str("}\n\n");
        format!("{above}{main}{below}")
    }

    /// Each tag's epochs as the text runs it: `seed` is the first read. A
    /// repeated call's tags appear once per call. A call of a helper that
    /// reads the clock is one read of `main`'s own walk (`local`): every
    /// helper is kept as a call on the lowered arm.
    pub fn tag_epochs(&self) -> Vec<(f32, TagEpoch)> {
        let mut out = Vec::new();
        let (mut abs, mut local) = (1u32, 1u32);
        let chain = |k: usize,
                     base: usize,
                     c: &ClockCall,
                     abs: &mut u32,
                     out: &mut Vec<(f32, TagEpoch)>| {
            for (level, &clock) in c.clocks.iter().enumerate().take(c.nest as usize + 1) {
                let read = u32::from(clock);
                *abs += read;
                let e = TagEpoch {
                    abs: *abs,
                    local: read,
                    kept: false,
                };
                out.push((clock_tag(k, base + level), e));
                *abs += read;
            }
        };
        // The call of chain `c` reads the clock: one read of `main`'s walk.
        let reads =
            |c: &ClockCall| u32::from(c.clocks.iter().take(c.nest as usize + 1).any(|&x| x));
        // `z{k}`'s walk: chain `c` before its trip's read, then `post`
        // (level 3) after its loop — after every read of the trip (inlined:
        // the chain's own; else its call's) and the loop's.
        let kept = |k: usize, base: usize, c: &ClockCall, out: &mut Vec<(f32, TagEpoch)>| {
            let (mut z, from) = (0, out.len());
            chain(k, base, c, &mut z, out);
            let post = TagEpoch {
                abs: z + 1,
                local: reads(c) + 1,
                kept: true,
            };
            out.push((clock_tag(k, 3), post));
            for (_, e) in &mut out[from..] {
                e.kept = true;
            }
        };
        for (k, st) in self.stmts.iter().enumerate() {
            match st {
                ClockStmt::Clock => {
                    abs += 1;
                    local += 1;
                }
                ClockStmt::Own { .. } => out.push((
                    clock_tag(k, 3),
                    TagEpoch {
                        abs,
                        local,
                        kept: false,
                    },
                )),
                ClockStmt::Guard(c, true, _) => {
                    let q = ClockCall {
                        nest: 0,
                        ..c.clone()
                    };
                    chain(k, 7, &q, &mut abs, &mut out);
                    abs += 1;
                    local += 1;
                    chain(k, 0, c, &mut abs, &mut out);
                }
                ClockStmt::Call(c) | ClockStmt::Guard(c, false, _) | ClockStmt::Pure(c, _) => {
                    chain(k, 0, c, &mut abs, &mut out);
                    local += reads(c);
                }
                ClockStmt::Again { of } => {
                    let ClockStmt::Call(c) = &self.stmts[*of] else {
                        unreachable!("an again of a call")
                    };
                    chain(*of, 0, c, &mut abs, &mut out);
                    local += reads(c);
                }
                ClockStmt::Loop(l) if l.timed => {
                    // The trip's read is the call of `z{k}`, its `g{k}` chain
                    // in `z{k}`'s walk.
                    chain(k, 0, &l.before, &mut abs, &mut out);
                    kept(k, 4, &l.after, &mut out);
                    abs += 1;
                    local += 1 + reads(&l.before);
                }
                ClockStmt::Loop(l) => {
                    chain(k, 0, &l.before, &mut abs, &mut out);
                    abs += 1;
                    local += 1 + reads(&l.before) + reads(&l.after);
                    chain(k, 4, &l.after, &mut abs, &mut out);
                }
                ClockStmt::Timed(c, _, _) => {
                    // In `z{k}`'s walk (a call of it, or of `w{k}`, one read).
                    kept(k, 0, c, &mut out);
                    abs += 1;
                    local += 1;
                }
            }
        }
        out
    }
}
