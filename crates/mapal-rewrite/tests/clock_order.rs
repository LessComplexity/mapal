//! clock-order: work inside a clock bracket stays inside it on every walk,
//! inlined calls included. An inlined copy keeps the callee body's source
//! positions; the walk keys on [`CategoryIr::text_pos`] — the call sites the
//! copy was made through, then its own position — so `t0; (a, r) -> square
//! -> c; t1` runs the square map between the reads (it ran before `t0` when
//! `square` was written above `main`, after `t1` when written below). A
//! clock read inside a loop cuts each trip the same way, and work written
//! after the loop runs after it (`fence_trips`; in the parallel walk its
//! task is held until the host has run the loop, `Task::release`); CSE
//! merges no work across a read (a warm-up call and the timed call of one
//! helper). A call of a helper that reads the clock (one holding a loop is
//! kept as a call) is a read of its caller's walks
//! (`CategoryIr::reads_clock`): the work written after it runs after it —
//! held, in the parallel walk, until the host has run the call.
//!
//! The property test draws programs from `testgen::clock_calls_strategy`
//! (helper chains nested up to three deep, written above or below `main`,
//! clock reads in any helper, inputs made before every bracket, a helper
//! called again on the same arguments — a warm-up, a later bracket —, calls
//! in guard arms, effectful loops reading the clock between two chains, pure
//! loops and calls after them, helpers holding a loop that reads the clock,
//! kept as calls) and
//! checks, on the lowered, rewritten (inlined into `main`) and statically
//! folded then rewritten arms, every walk against the epochs the program's
//! text gives each piece of tagged work: `topo_order` (the sequential
//! emitter and the interpreter), `clock_epoch` (map fusion's, CSE's and the
//! backend's launch groups' fence) and `path_plan` (the parallel walk: the
//! work's task waits for the read before it and the read after it waits for
//! the task; a loop's read on the host waits at its checkpoint for the tasks
//! written before it and for none written after, a task written after the
//! read starts only once the host has run the loop, and the host never
//! waits for itself); every repeated call's
//! work is found in each of its brackets; and the interpreter's output is
//! the same on every arm.

use mapal_ir::{CategoryIr, FuncId, FuncKind, MorphismId, ObjectKind, Operation, Value};
use proptest::strategy::{Strategy, ValueTree};
use proptest::test_runner::{Config, RngAlgorithm, TestRng, TestRunner};
use slotmap::SecondaryMap;

#[path = "clock_order/cases.rs"]
mod cases;
#[path = "clock_order/plan.rs"]
mod plan;
mod testgen;

fn lower(src: &str) -> CategoryIr {
    let po = mapal_syntax::parse(src);
    assert!(
        po.diagnostics.is_empty(),
        "parse: {:?}\n{src}",
        po.diagnostics
    );
    mapal_lower::lower(src, &po.program).unwrap_or_else(|d| panic!("lower: {d:?}\n{src}"))
}

/// The arms every program is checked on: lowered, rewritten, static + rewritten.
fn arms(src: &str) -> [(&'static str, CategoryIr); 3] {
    let (folded, _) = mapal_rewrite::fold_static(lower(src));
    [
        ("raw", lower(src)),
        ("rw", mapal_rewrite::rewrite(lower(src)).ir),
        ("st", mapal_rewrite::rewrite(folded).ir),
    ]
}

/// Whether `m` reads the clock: a `TimeMs`, or a call of a function that
/// holds one, through any chain of calls (the test's own walk of the
/// callees, not `CategoryIr::reads_clock`).
fn reads_clock(ir: &CategoryIr, m: MorphismId) -> bool {
    let mut stack = match ir.morphism(m).unwrap().op {
        Operation::TimeMs => return true,
        Operation::Call(g) => vec![g],
        _ => return false,
    };
    let mut seen = std::collections::HashSet::new();
    while let Some(g) = stack.pop() {
        if !seen.insert(g) {
            continue;
        }
        for &x in &ir.func(g).unwrap().morphisms {
            match ir.morphism(x).unwrap().op {
                Operation::TimeMs => return true,
                Operation::Call(h) => stack.push(h),
                _ => {}
            }
        }
    }
    false
}

/// Clock reads (`reads_clock`) before each morphism of `f`'s walk.
fn epochs(ir: &CategoryIr, f: FuncId) -> SecondaryMap<MorphismId, u32> {
    let mut out = SecondaryMap::new();
    let mut n = 0;
    for m in ir.topo_order(f) {
        out.insert(m, n);
        n += u32::from(reads_clock(ir, m));
    }
    out
}

const PROBE: &str = "fn square(x: [f32; 4096], r: [i32; 4096]) -> [f32; 4096] {
    r -> map {
        t -> x[t] * x[t]
    }
}

fn main() {
    4096 -> iota -> r;
    r -> map {
        t -> t % 7 -> widen<f32>
    } -> a;
    () -> time -> t0;
    (a, r) -> square -> c;
    () -> time -> t1;
    c[3] -> println;
    t1 - t0 -> println;
}
";

/// The review's probe (`square` above `main`) and its mirror (below): after
/// inlining, one map runs before `t0` (the input) and one between the reads.
#[test]
fn the_probe_runs_the_square_inside_the_bracket() {
    let (head, tail) = PROBE.split_at(PROBE.find("fn main()").unwrap());
    let below = format!("{tail}\n{head}");
    for (tag, src) in [("above", PROBE.to_string()), ("below", below)] {
        let ir = mapal_rewrite::rewrite(lower(&src)).ir;
        let f = ir.entry();
        let ep = epochs(&ir, f);
        let mut maps = [0usize; 3];
        for m in ir.topo_order(f) {
            let mm = ir.morphism(m).unwrap();
            if let Operation::Map { .. } = mm.op {
                maps[ep[m] as usize] += 1;
                // The inlined map carries its call site, written in `main`.
                let at = ir.inlined_at(m);
                if ep[m] == 1 {
                    let call = src.find("(a, r) -> square").unwrap() as u32;
                    assert!(
                        at.len() == 1 && at[0] >= call && at[0] < call + 30,
                        "{tag}: {at:?}"
                    );
                    assert_eq!(ir.text_pos(m), vec![at[0], mm.loc.start]);
                } else {
                    assert!(at.is_empty(), "{tag}: main's own map {at:?}");
                }
            }
        }
        assert_eq!(maps, [1, 1, 0], "{tag}: maps per epoch");
        assert_eq!(ir.clock_epoch(f), ep, "{tag}");
    }
}

/// A warm-up call then the timed call of one helper on the same arguments:
/// one map in each bracket (CSE merges no work across the read); the OFF arm
/// (`clock_fence: false`) keeps one map, before `t0`.
#[test]
fn the_timed_call_is_not_the_warm_up() {
    let src = PROBE.replace(
        "    () -> time -> t0;",
        "    (a, r) -> square -> w;\n    w[3] -> println;\n    () -> time -> t0;",
    );
    let count = |opts| {
        let ir = mapal_rewrite::rewrite_opts(lower(&src), opts).ir;
        let f = ir.entry();
        let ep = epochs(&ir, f);
        let mut maps = [0usize; 3];
        for m in ir.topo_order(f) {
            if let Operation::Map { .. } = ir.morphism(m).unwrap().op {
                maps[ep[m] as usize] += 1;
            }
        }
        maps
    };
    assert_eq!(count(mapal_rewrite::RewriteOpts::default()), [2, 1, 0]);
    let off = mapal_rewrite::RewriteOpts { clock_fence: false };
    assert_eq!(count(off), [2, 0, 0], "the OFF arm merges the timed call");
}

const LOOP: &str = "fn sq(x: [f32; 64], k: f32) -> [f32; 64] {
    64 -> iota -> p;
    p -> map {
        i -> x[i] * x[i] * k
    }
}

fn main() {
    () -> time -> seed;
    (seed >= 0.0) -> {
        -true-> 1.0;
        -false-> 2.0;
    } -> one;
    64 -> iota -> p;
    p -> map {
        i ->
        i -> widen<f32> -> w;
        w * one
    } -> a;
    () -> time -> t0;
    mut acc: [f32; 64] <- a;
    mut n: i32 <- 0;
    loop {
        (n < 3) -> {
            -true-> {
                p -> map {
                    i -> acc[i] * 5001.0
                } -> own;
                () -> time -> tn;
                (own, 3001.0) -> sq -> s;
                (tn >= t0) -> println;
                s -> acc;
                n + 1 -> n;
                -> loop;
            }
            -false-> acc -> res;
        }
    }
    (a, 3002.0) -> sq -> after;
    () -> time -> t1;
    res[3] -> println;
    after[3] -> println;
    t1 - t0 -> println;
}
";

/// A clock read inside a loop cuts each trip (`fence_trips`): `main`'s own
/// map written before it runs before it, the inlined `sq` written after it
/// after it (Kahn released the read with its token, at the trip's start:
/// both ran after it); and the call written after the loop, on `a` (no
/// loop state: the deferral rule put it before the loop's enter, in the
/// first trip's bracket) runs after the loop. Lowered and rewritten alike.
#[test]
fn a_clock_in_a_loop_cuts_each_trip() {
    for (arm, ir) in [
        ("raw", lower(LOOP)),
        ("rw", mapal_rewrite::rewrite(lower(LOOP)).ir),
    ] {
        let f = ir.entry();
        let ep = epochs(&ir, f);
        let mut got: Vec<(f32, u32)> = Vec::new();
        for m in ir.topo_order(f) {
            // A map, or (lowered) the call of `sq` its arguments tag.
            if let Operation::Map { .. } | Operation::Call(_) = ir.morphism(m).unwrap().op {
                for t in tags(&ir, m) {
                    if t > 3000.0 {
                        got.push((t, ep[m]));
                    }
                }
            }
        }
        got.sort_by(|a, b| a.0.total_cmp(&b.0));
        assert_eq!(got, [(3001.0, 3), (3002.0, 3), (5001.0, 2)], "{arm}");
        assert_eq!(ir.clock_epoch(f), ep, "{arm}");
    }
}

/// The `f32` tags a morphism carries: constants it reads through its
/// source's slots, and those of its body (nested bodies too).
fn tags(ir: &CategoryIr, m: MorphismId) -> Vec<f32> {
    let mut out = Vec::new();
    let mm = ir.morphism(m).unwrap();
    let push = |o, out: &mut Vec<f32>| {
        let obj = ir.object(o).unwrap();
        if obj.kind == ObjectKind::Constant
            && let Some(Value::F32(v)) = &obj.value
        {
            out.push(*v);
        }
    };
    for &p in ir.in_edges(mm.source) {
        push(ir.morphism(p).unwrap().source, &mut out);
    }
    let mut bodies = match mm.op {
        Operation::Map { body, .. } | Operation::Fold { body, .. } => vec![body],
        _ => vec![],
    };
    while let Some(b) = bodies.pop() {
        for (o, _) in ir.objects().filter(|(o, _)| ir.owner(*o) == b) {
            push(o, &mut out);
        }
        for &x in &ir.func(b).unwrap().morphisms {
            if let Operation::Map { body, .. } | Operation::Fold { body, .. } =
                ir.morphism(x).unwrap().op
            {
                bodies.push(body);
            }
        }
    }
    out.sort_by(f32::total_cmp);
    out.dedup();
    out
}

/// What one arm showed.
#[derive(Default, Clone, Copy)]
struct Seen {
    tagged: usize,
    inlined: usize,
    nested: usize,
    tasks: usize,
    host: usize,
    /// Clock reads on the host spine (a loop's) whose checkpoint was checked.
    spine: usize,
    /// Tasks held until the host has run a loop reading the clock.
    held: usize,
    /// Calls on the host spine of a helper that reads the clock.
    calls: usize,
    /// Of `held`, those in a helper's own walk (`z{k}`'s `post`).
    helper_held: usize,
    /// Tasks holding work written before their fence (a gated arm's) that
    /// start only once the host has run it. None since ADR-0053's G5
    /// decision (work written before a guard runs where written: a value
    /// arm holds no work written before a fence ahead of its guard); still
    /// checked, and counted, wherever one appears.
    straddle: usize,
    /// Gated arm morphisms of a `Phi` the host runs, checked on the host
    /// (P0).
    host_arms: usize,
}

/// Every walk of every named function of `ir` against the text's epochs.
fn check_arm(ir: &CategoryIr, p: &testgen::ClockProg, arm: &str) -> Seen {
    let want = p.tag_epochs();
    let inlined = !arm.ends_with("/raw");
    let epoch_of = |i: usize| match inlined {
        true => want[i].1.abs,
        false => want[i].1.local,
    };
    let mut seen = Seen::default();
    let mut found = vec![false; want.len()];
    let named: Vec<FuncId> = ir
        .funcs()
        .filter(|(_, d)| d.kind == FuncKind::Named)
        .map(|(f, _)| f)
        .collect();
    for f in named {
        let main = f == ir.entry();
        // Inlined: every helper but one holding a loop (`z{k}`).
        assert!(
            !inlined || main || !ir.loop_structure(f).is_empty(),
            "{arm}: a helper kept as a call"
        );
        let ep = epochs(ir, f);
        assert_eq!(ir.clock_epoch(f), ep, "{arm}: clock_epoch is the walk's");
        let topo = ir.topo_order(f);
        let clocks: Vec<MorphismId> = topo
            .iter()
            .copied()
            .filter(|&m| reads_clock(ir, m))
            .collect();
        let view = plan::PlanView::new(ir, f);
        seen.host_arms += view.check_host_arms(ir, f, arm).0;
        let (plan, task_of, pos) = (&view.plan, &view.task_of, &view.pos);
        let waits = |from: usize, to: usize| view.waits(from, to);
        let loop_of = |m: MorphismId| view.loop_of(m);
        // The emitted form only (inlined: the raw arm's pinned call's task
        // runs at its first member, before a pinned task it depends on —
        // `b`'s map reading the clock's value; no clock-order matter).
        if inlined {
            let held = view.check_host_waits(arm);
            seen.held += held;
            seen.helper_held += if main { 0 } else { held };
            for (t, task) in plan.tasks.iter().enumerate() {
                if let Some(at) = task.fence
                    && view.first(t) < at
                {
                    assert!(
                        view.starts_after(t, at, at),
                        "{arm}: task {t} straddles the fence at {at} and may start before it"
                    );
                    seen.straddle += 1;
                }
            }
        }
        // Each tagged morphism of the walk and its epoch in the text.
        let mut tagged: Vec<(MorphismId, u32)> = Vec::new();
        let mut text_epochs: SecondaryMap<MorphismId, Vec<u32>> = SecondaryMap::new();
        for &m in &topo {
            let ts = tags(ir, m);
            // The epochs every tag of `m` admits (a repeated call's tag one
            // per call): one morphism, one bracket.
            let mut e: Option<Vec<u32>> = None;
            for t in &ts {
                let es: Vec<u32> = (0..want.len())
                    .filter(|&i| want[i].0 == *t)
                    .map(epoch_of)
                    .collect();
                // A kept helper's chain in that helper, every other in `main`.
                assert!(
                    !inlined || want.iter().all(|w| w.0 != *t || w.1.kept != main),
                    "{arm}: tag {t} in the wrong function"
                );
                if es.is_empty() {
                    continue;
                }
                e = Some(match e {
                    None => es,
                    Some(prev) => prev.into_iter().filter(|x| es.contains(x)).collect(),
                });
            }
            let Some(es) = e else {
                continue;
            };
            let mm = ir.morphism(m).unwrap();
            text_epochs.insert(m, es.clone());
            assert!(
                es.contains(&ep[m]),
                "{arm}: {:?} (tags {ts:?}, at {:?}) runs after {} clock reads, written after {es:?}",
                mm.op,
                ir.text_pos(m),
                ep[m]
            );
            for t in &ts {
                for (i, w) in want.iter().enumerate() {
                    if w.0 == *t && epoch_of(i) == ep[m] {
                        found[i] = true;
                    }
                }
            }
            tagged.push((m, ep[m]));
            seen.tagged += 1;
            seen.inlined += usize::from(!ir.inlined_at(m).is_empty());
            seen.nested += usize::from(ir.inlined_at(m).len() > 1);
            let Some(&t) = task_of.get(m) else {
                seen.host += 1;
                continue;
            };
            seen.tasks += 1;
            let e = ep[m];
            if e >= 1
                && let Some(&c) = task_of.get(clocks[e as usize - 1])
            {
                assert!(waits(t, c), "{arm}: {:?} does not wait for its read", mm.op);
            } else if e >= 1 {
                // A read on the host (a loop's, or a call of a helper that
                // reads the clock): the task starts only once the host has
                // run the loop or the call (released, or after a pinned run).
                let read = clocks[e as usize - 1];
                let enter = match loop_of(read) {
                    Some((enter, _)) => *enter,
                    None => {
                        assert!(
                            matches!(ir.morphism(read).unwrap().op, Operation::Call(_)),
                            "{arm}: a host clock read is in a loop or a call"
                        );
                        pos[read]
                    }
                };
                assert!(
                    view.starts_after(t, enter, pos[read]),
                    "{arm}: {:?} (tags {ts:?}) may start before the host's read {}",
                    mm.op,
                    e - 1
                );
            }
            if let Some(&c) = clocks.get(e as usize).and_then(|&c| task_of.get(c)) {
                assert!(
                    waits(c, t),
                    "{arm}: the read after {:?} does not wait",
                    mm.op
                );
            }
        }
        // A read on the host spine (a loop's, a call's): its checkpoint waits
        // for every task holding work written before it, and for none holding
        // work written after it (a task the host runs after the loop).
        for (ci, &c) in clocks.iter().enumerate() {
            if task_of.contains_key(c) {
                continue;
            }
            seen.calls += usize::from(matches!(ir.morphism(c).unwrap().op, Operation::Call(_)));
            let at = topo.iter().position(|&x| x == c).unwrap() as u32;
            let cp = plan
                .checkpoints
                .iter()
                .find(|cp| cp.topo == at)
                .unwrap_or_else(|| panic!("{arm}: a host clock read without a checkpoint"));
            seen.spine += 1;
            for &(m, e) in &tagged {
                let Some(&t) = task_of.get(m) else {
                    continue;
                };
                if e <= ci as u32 {
                    assert!(
                        cp.wait.iter().any(|w| waits(w.task, t)),
                        "{arm}: read {ci} on the host does not wait for {:?} written before it",
                        ir.morphism(m).unwrap().op
                    );
                } else {
                    assert!(
                        cp.wait.iter().all(|w| w.task != t),
                        "{arm}: read {ci} on the host waits for {:?} written after it",
                        ir.morphism(m).unwrap().op
                    );
                }
            }
        }
        // Every checkpoint inside a loop waits at the loop's entry: for no
        // task holding work written after the loop's first trip began (an
        // epoch past the loop's own) — it would run before the loop.
        for cp in plan.checkpoints.iter().filter(|cp| cp.topo != u32::MAX) {
            let Some((enter, _)) = loop_of(topo[cp.topo as usize]) else {
                continue;
            };
            let e_loop = ep[topo[*enter as usize]];
            for &(m, e) in &tagged {
                let Some(&t) = task_of.get(m) else {
                    continue;
                };
                if e > e_loop {
                    assert!(
                        cp.wait.iter().all(|w| !waits(w.task, t)),
                        "{arm}: a checkpoint in the loop at {enter} waits for {:?} written after it",
                        ir.morphism(m).unwrap().op
                    );
                }
            }
        }
        // A gated arm fires its own work at its `Phi`: tagged work there must
        // be written in the `Phi`'s bracket (work written before a read the
        // `Phi` is after is review round 2's finding 2: open, drawn only by
        // `generated_pre_read_work_of_a_guard_arm_stays_before_the_read`).
        for site in ir.guard_plan(f) {
            if !site.gated() {
                continue;
            }
            for arm_ in [&site.on_true, &site.on_false] {
                for &m in &arm_.own {
                    if let Some(es) = text_epochs.get(m) {
                        assert!(
                            es.contains(&ep[site.phi]),
                            "{arm}: {:?} written after {es:?} reads fires with its arm after {}",
                            ir.morphism(m).unwrap().op,
                            ep[site.phi]
                        );
                    }
                }
            }
        }
    }
    if inlined {
        let lost: Vec<(f32, u32)> = want
            .iter()
            .enumerate()
            .filter(|&(i, _)| !found[i])
            .map(|(i, w)| (w.0, epoch_of(i)))
            .collect();
        assert!(
            lost.is_empty(),
            "{arm}: tagged work not found in its bracket {lost:?}"
        );
    }
    seen
}

/// `MAPAL_CLOCK_SEED` (one byte) draws another program set,
/// `MAPAL_CLOCK_CASES` more of it; the default is the deterministic one.
fn draw<T>(strat: impl Strategy<Value = T>, n: usize) -> Vec<T> {
    let seed = std::env::var("MAPAL_CLOCK_SEED")
        .ok()
        .and_then(|v| v.parse::<u8>().ok());
    let mut runner = match seed {
        Some(b) => TestRunner::new_with_rng(
            Config::default(),
            TestRng::from_seed(RngAlgorithm::ChaCha, &[b; 32]),
        ),
        None => TestRunner::deterministic(),
    };
    (0..n)
        .map(|_| strat.new_tree(&mut runner).unwrap().current())
        .collect()
}

#[test]
fn generated_brackets_keep_their_inlined_work() {
    generated(false);
}

/// Review round 2's finding 2, closed by ADR-0053 step 1 (guard ownership
/// G5, `guard_structure`). The same programs with guard
/// statements on a value `e{k}` a helper makes before a clock read that only
/// the guard's taken (gated) arm reads after it:
/// `(x, b) -> q{k}_0 -> e{k}; () -> time -> t{j}; (seed >= 0.0) -> { -true->
/// { (e{k}, b) -> h{k}_0 -> r{k}; r{k} } -false-> x; } -> c{k};`. The text
/// runs `q{k}_0`'s work before `t{j}`; before step 1 every walk ran it after
/// (the arm's own work, fired at the `Phi`; in `path_plan` the arm's task,
/// which neither waited for `t{j}` nor was waited for by it). Now `q{k}_0`'s
/// work runs where it is written —
/// outside every gated arm's own work, its task before `t{j}`'s — whether
/// or not running it there could trap (an unproven index, a division by a
/// run-time value, a call or a loop: work written before a guard runs where
/// written, the user's G5 decision of 2026-12-04; before it, such work
/// stayed gated and was timed in the arm's bracket).
#[test]
fn generated_pre_read_work_of_a_guard_arm_stays_before_the_read() {
    generated(true);
}

fn generated(pre_guard: bool) {
    let n = std::env::var("MAPAL_CLOCK_CASES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(256);
    let progs = draw(testgen::clock_calls_strategy_with(pre_guard), n);
    let counts = testgen::par_count(&progs, |i, p| {
        let src = mapal_syntax::format_source(&p.src())
            .unwrap_or_else(|d| panic!("clock{i}: format {d:?}\n{}", p.src()));
        // `MAPAL_CLOCK_DUMP=i`: program `i`'s source, to rerun it alone;
        // `MAPAL_CLOCK_SRC_DIR=dir`: every program's, as `dir/clock{i}.mapal`.
        if std::env::var("MAPAL_CLOCK_DUMP").is_ok_and(|v| v == i.to_string()) {
            eprintln!("clock{i}:\n{src}");
        }
        if let Ok(dir) = std::env::var("MAPAL_CLOCK_SRC_DIR") {
            std::fs::write(format!("{dir}/clock{i}.mapal"), &src).unwrap();
        }
        let mut out = None;
        let mut sum = Seen::default();
        for (arm, ir) in arms(&src) {
            let s = check_arm(&ir, p, &format!("clock{i}/{arm}"));
            sum.tagged += s.tagged;
            sum.inlined += s.inlined;
            sum.nested += s.nested;
            sum.tasks += s.tasks;
            sum.host += s.host;
            sum.spine += s.spine;
            sum.held += s.held;
            sum.calls += s.calls;
            sum.helper_held += s.helper_held;
            sum.straddle += s.straddle;
            sum.host_arms += s.host_arms;
            let got = mapal_interp::run(&ir, 50_000_000).output;
            let want = out.get_or_insert_with(|| got.clone());
            assert_eq!(&got, want, "clock{i}/{arm}: output\n{src}");
        }
        let (mut below, mut deep, mut inner, mut again, mut guard, mut loops) = (0, 0, 0, 0, 0, 0);
        let (mut pre, mut pure, mut timed) = (0, 0, 0);
        let (mut trap, mut loop_call, mut wrapped) = (0, 0, 0);
        for s in &p.stmts {
            let calls: Vec<&testgen::ClockCall> = match s {
                testgen::ClockStmt::Call(c) => vec![c],
                testgen::ClockStmt::Guard(c, p, t) => {
                    guard += 1;
                    pre += usize::from(*p);
                    trap += usize::from(*t);
                    vec![c]
                }
                testgen::ClockStmt::Pure(c, _) => {
                    pure += 1;
                    vec![c]
                }
                testgen::ClockStmt::Loop(l) => {
                    loops += 1;
                    loop_call += usize::from(l.timed);
                    vec![&l.before, &l.after]
                }
                testgen::ClockStmt::Timed(c, _, w) => {
                    timed += 1;
                    wrapped += usize::from(*w);
                    vec![c]
                }
                testgen::ClockStmt::Again { .. } => {
                    again += 1;
                    vec![]
                }
                _ => vec![],
            };
            for c in calls {
                below += usize::from(c.below);
                deep += usize::from(c.nest == 2);
                inner += usize::from(c.clocks.iter().any(|&x| x));
            }
        }
        [
            sum.tagged,
            sum.inlined,
            sum.nested,
            sum.tasks,
            sum.host,
            sum.spine,
            below,
            deep,
            inner,
            again,
            guard,
            loops,
            pre,
            pure,
            sum.held,
            timed,
            sum.calls,
            trap,
            loop_call,
            wrapped,
            sum.helper_held,
            sum.straddle,
            sum.host_arms,
        ]
    });
    let [
        tagged,
        inlined,
        nested,
        tasks,
        host,
        spine,
        below,
        deep,
        inner,
        again,
        guard,
        loops,
        pre,
        pure,
        held,
        timed,
        calls,
        trap,
        loop_call,
        wrapped,
        helper_held,
        straddle,
        host_arms,
    ] = counts;
    eprintln!(
        "clock-order: {} programs, {tagged} tagged morphisms ({inlined} inlined, {nested} through nested calls), \
         {tasks} in tasks, {host} on the host, {spine} host clock reads' waits checked; calls below main {below}, \
         three deep {deep}, reading the clock {inner}, again {again}, in guard arms {guard} ({pre} on a value made \
         before a read), loops {loops}, pure loops {pure}, helpers timing a loop {timed} ({calls} host \
         calls reading the clock checked), tasks held until a loop or a call ran {held} ({helper_held} in a \
         helper's own walk); guard arms reading `bad` {trap}, loops reading the clock through a call \
         {loop_call}, timed helpers called through a kept helper {wrapped}, tasks holding work written \
         before their fence started after it {straddle}, gated arm morphisms of host Phis on the host \
         {host_arms}",
        progs.len()
    );
    assert!(
        nested > 0
            && below > 0
            && deep > 0
            && inner > 0
            && tasks > 0
            && spine > 0
            && again > 0
            && guard > 0
            && loops > 0
            && (pre > 0) == pre_guard
            && pure > 0
            && held > 0
            && timed > 0
            && calls > 0
            && trap > 0
            && loop_call > 0
            && wrapped > 0
            && helper_held > 0
            && host_arms > 0,
        "every shape reached"
    );
}
