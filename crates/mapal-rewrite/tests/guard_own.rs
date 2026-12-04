//! ADR-0053 step 1: guard ownership — the arm owns its work through nested
//! guards (G1), loops with a dead sink (G4),
//! sites nested in gated arms fire from their `Phi` (`GuardSite::enclosed`),
//! and work written before a clock read leaves an arm after it unless it
//! could trap (G5; `clock_order` pins the plan side). Before step 1 each
//! probe below trapped on an arm its condition does not take: the old
//! re-close dropped a producer a nested site consumed, so it ran
//! unconditionally.

mod testgen;

/// Review rounds of step 1: sibling sites, clock epochs, labeled loops.
#[path = "guard_own/siblings.rs"]
mod siblings;

/// Step 2b: the arm stamp (unused lines run only with their arm).
#[path = "guard_own/stamp.rs"]
mod stamp;

/// Review of step 2b: a site the loop does not move whose line reads the
/// trip's state runs each trip.
#[path = "guard_own/trip_lines.rs"]
mod trip_lines;

/// G5, the user's decision: work written before a guard runs where written.
#[path = "guard_own/lexical.rs"]
mod lexical;

use mapal_interp::{Outcome, RValue, eval_call, run};
use mapal_ir::{
    CategoryIr, Dest, FuncId, FuncKind, GuardSite, IrBuilder, MorphismId, Operation, SourceLoc, Ty,
    Value, validate,
};
use proptest::strategy::{Strategy, ValueTree};
use proptest::test_runner::{Config, RngAlgorithm, TestRng, TestRunner};

const BUDGET: u64 = 5_000_000;

fn lower(src: &str) -> CategoryIr {
    let src = mapal_syntax::format_source(src).unwrap_or_else(|d| panic!("format {d:?}\n{src}"));
    let po = mapal_syntax::parse(&src);
    assert!(po.diagnostics.is_empty(), "{:?}\n{src}", po.diagnostics);
    mapal_lower::lower(&src, &po.program).unwrap_or_else(|d| panic!("lower: {d:?}\n{src}"))
}

/// Raw, rewritten, statically folded then rewritten.
fn arms(src: &str) -> [(&'static str, CategoryIr); 3] {
    let (folded, _) = mapal_rewrite::fold_static(lower(src));
    [
        ("raw", lower(src)),
        ("rw", mapal_rewrite::rewrite(lower(src)).ir),
        ("st", mapal_rewrite::rewrite(folded).ir),
    ]
}

fn func(ir: &CategoryIr, name: &str) -> FuncId {
    ir.funcs()
        .find(|(_, d)| d.name == name)
        .map(|(f, _)| f)
        .unwrap_or_else(|| panic!("no fn {name}"))
}

/// The `op`-kind morphism of `f` writing the object named `name`.
fn writer(ir: &CategoryIr, f: FuncId, name: &str, op: fn(&Operation) -> bool) -> MorphismId {
    ir.topo_order(f)
        .into_iter()
        .find(|&m| {
            let mm = ir.morphism(m).unwrap();
            op(&mm.op) && ir.object(mm.target).unwrap().name.as_deref() == Some(name)
        })
        .unwrap_or_else(|| panic!("no writer of {name}"))
}

fn is_div(op: &Operation) -> bool {
    matches!(op, Operation::Div)
}

/// The site whose arm (`true`: its true arm) owns `m`.
fn owner(ir: &CategoryIr, f: FuncId, m: MorphismId) -> Option<(GuardSite, bool)> {
    ir.guard_plan(f).into_iter().find_map(|s| {
        if s.on_true.own.contains(&m) {
            Some((s, true))
        } else if s.on_false.own.contains(&m) {
            Some((s, false))
        } else {
            None
        }
    })
}

/// `src` prints `want` and ends normally on every arm (the probes: the
/// arm a trap sits in is never taken).
fn untaken(src: &str, want: &str) {
    for (arm, ir) in arms(src) {
        assert!(validate(&ir).is_empty(), "{arm}: {:?}", validate(&ir));
        let r = run(&ir, BUDGET);
        assert!(
            matches!(r.outcome, Outcome::Done(_)),
            "{arm}: {:?}\n{src}",
            r.outcome
        );
        assert_eq!(r.output, want, "{arm}\n{src}");
    }
}

const NESTTRAP: &str = "fn pick(c: bool, z: i32) -> i32 {
    c -> {
        -true-> {
            10 / z -> q;
            (q > 0) -> {
                -true-> q;
                -false-> 0;
            }
        }
        -false-> 6;
    } -> ret;
}

fn main() {
    (false, 0) -> pick -> println;
}
";

const NESTED_RECLOSE: &str = "fn f(c: bool, d: i32) -> i32 {
    c -> {
        -true-> {
            100 / d -> q;
            (q > 3) -> {
                -true-> q;
                -false-> 0;
            }
        }
        -false-> 7;
    } -> ret;
}

fn main() {
    (false, 0) -> f -> println;
}
";

/// The review panel's probes (`.claude/sprints/effectful-guard-arms/critic-*`):
/// a division in an arm the condition does not take, read by a nested guard.
#[test]
fn probes_take_only_the_chosen_arm() {
    untaken(NESTTRAP, "6\n");
    untaken(&NESTTRAP.replace("-true-> q;", "-true-> 1;"), "6\n");
    untaken(NESTED_RECLOSE, "7\n");
    // nestcascade: the nested guard's value is bound, then the block's tail.
    untaken(
        "fn main() {
    0 -> z;
    (z > 0) -> {
        -true-> {
            10 / z -> q;
            (q > 3) -> {
                -true-> q * 2;
                -false-> q;
            } -> k;
            k
        }
        -false-> 7
    } -> r;
    r -> println;
}
",
        "7\n",
    );
    // nestgated: no nested guard, a chain of arm work.
    untaken(
        "fn main() {
    0 -> z;
    (z > 0) -> {
        -true-> {
            10 / z -> q;
            q + 1 -> k;
            k
        }
        -false-> 7
    } -> r;
    r -> println;
}
",
        "7\n",
    );
}

/// G1 + `enclosed`: `100 / d` stays the outer true arm's own work though a
/// nested site reads it (condition and arm); the nested site, total by
/// itself, is gated because a gated arm holds its `Phi`.
#[test]
fn a_nested_site_keeps_its_encloser_s_work() {
    let ir = lower(NESTED_RECLOSE);
    let f = func(&ir, "f");
    let q = writer(&ir, f, "q", is_div);
    let (outer, pole) = owner(&ir, f, q).expect("q is an arm's own work");
    assert!(pole && outer.gated() && !outer.enclosed);
    let sites = ir.guard_plan(f);
    let nested = sites
        .iter()
        .find(|s| s.phi != outer.phi)
        .expect("the nested site");
    assert!(outer.on_true.own.contains(&nested.phi));
    assert!(nested.enclosed && nested.gated());
    assert!(!nested.on_true.can_trap && !nested.on_true.heavy);
    // Sites come nested-first.
    let at = |phi: MorphismId| sites.iter().position(|s| s.phi == phi).unwrap();
    assert!(at(nested.phi) < at(outer.phi));
}

/// G1's limit (step 1 review): the work an arm keeps only because a site
/// nested in it reads it stays there only when it must — `q = 100 / d` may
/// trap, so it stays the outer arm's; the map `m` and its `iota` are total
/// and read nothing the arm keeps, so they run where written (a task, a
/// split, a device cell) as before G1, not as sequential code in the branch.
/// The nested site reads `q`, which only the gated arm computes: enclosed.
const SHARED: &str = "fn f(c: bool, d: i32, e: i32) -> i32 {
    c -> {
        -true-> {
            4096 -> iota -> p;
            p -> map {
                i -> i % 7 + e
            } -> m;
            100 / d -> q;
            (e > 1) -> {
                -true-> m[3] + q;
                -false-> {
                    (0, p) -> fold {
                        s, i -> s + m[i]
                    } -> tot;
                    tot + q
                }
            }
        }
        -false-> 7;
    } -> ret;
}

fn g(c: bool, d: i32, e: i32) -> i32 {
    c -> {
        -true-> {
            100 / d -> q;
            (e > 1) -> {
                -true-> e + 1;
                -false-> e - 1;
            } -> y;
            q + y
        }
        -false-> 7;
    } -> ret;
}

fn main() {
    () -> time -> t;
    (t >= 0.0) -> {
        -true-> 1;
        -false-> 0;
    } -> one;
    (one < 0, 0 * one, 2 * one) -> f -> println;
    (one > 0, 1 * one, 2 * one) -> f -> println;
    (one < 0, 0 * one, 2 * one) -> g -> println;
    (one > 0, 5 * one, 2 * one) -> g -> println;
}
";

#[test]
fn shared_total_work_runs_where_written() {
    let ir = lower(SHARED);
    let f = func(&ir, "f");
    let is_map = |op: &Operation| matches!(op, Operation::Map { .. });
    assert!(
        owner(&ir, f, writer(&ir, f, "m", is_map)).is_none(),
        "m runs where written"
    );
    let (outer, pole) = owner(&ir, f, writer(&ir, f, "q", is_div)).expect("q is an arm's");
    assert!(pole && outer.gated());
    let sites = ir.guard_plan(f);
    let nested = sites.iter().find(|s| s.phi != outer.phi).unwrap();
    assert!(nested.enclosed && nested.gated(), "the nested site reads q");
    // `g`'s nested site is total, light and reads only `e`: it stays a
    // select (not enclosed), its arms eager wherever they run.
    let g = func(&ir, "g");
    let sites = ir.guard_plan(g);
    let (outer, _) = owner(&ir, g, writer(&ir, g, "q", is_div)).unwrap();
    let nested = sites.iter().find(|s| s.phi != outer.phi).unwrap();
    assert!(outer.on_true.own.contains(&nested.phi));
    assert!(!nested.enclosed && !nested.gated());
    untaken(SHARED, "7\n105\n7\n23\n");
}

/// G1's limit never hoists a nested site's `Phi` whose arms may trap: firing
/// it fires them. Inlined, `h`'s guard is a site nested in `f`'s false arm,
/// both arms of `f`'s nested guard read its `Phi`, and `h`'s true arm divides
/// by `y` — hoisted out of the untaken arm (a review draw, `p138`), it trapped.
#[test]
fn a_trapping_nested_site_stays_in_its_arm() {
    let src = "fn h(x: i32, y: i32) -> i32 {
    (x > -1) -> {
        -true-> {
            100 / y -> w;
            (w > 1) -> {
                -true-> w;
                -false-> x;
            }
        }
        -false-> x + y;
    } -> ret;
}

fn f(c: bool, d: i32, e: i32) -> i32 {
    c -> {
        -true-> 7;
        -false-> {
            (d, e) -> h -> q;
            (q + q + 1 > 1) -> {
                -true-> q + 1;
                -false-> q - 1;
            }
        }
    } -> ret;
}

fn main() {
    () -> time -> t;
    (t >= 0.0) -> {
        -true-> 1;
        -false-> 0;
    } -> one;
    (one > 0, 7 * one, 0 * one) -> f -> println;
    (one < 0, 7 * one, 5 * one) -> f -> println;
}
";
    untaken(src, "7\n21\n");
}

/// Step 1 review: rewrites keep a loop body's gated arm work where it runs.
/// `LiftLoops` copied `10 / d` (an in-body arm's loop-invariant work) out as
/// a capture the fold computed before its first trip, and cloned a gated
/// `Phi` outside the loop (`h`'s) into the body with its trapping arm a
/// capture; CSE merged the two arms' equal `h / d` of a site in a loop into
/// one value hoisted before a loop of no trips. Each gave `Trapped`
/// rewritten, the value raw.
#[test]
fn loop_body_arms_keep_their_work_under_rewrites() {
    let lift = "fn f(d: i32, e: i32) -> i32 {
    mut k: i32 <- 0;
    mut s: i32 <- 0;
    loop {
        (k < 1) -> {
            -true-> {
                (k == 3) -> {
                    -true-> 10 / d;
                    -false-> e + 2;
                } -> w;
                s + w -> s;
                k + 1 -> k;
                -> loop;
            }
            -false-> s -> ret;
        }
    }
}

fn h(x: i32, y: i32) -> i32 {
    (x > 0) -> {
        -true-> 100 / y;
        -false-> x + y;
    } -> ret;
}

fn g(d: i32, e: i32) -> i32 {
    (d, d) -> h -> q;
    mut k: i32 <- 0;
    mut s: i32 <- 0;
    loop {
        (k < 1) -> {
            -true-> {
                (k == 2) -> {
                    -true-> e + 10 / q;
                    -false-> k - 1;
                } -> w;
                s + w -> s;
                k + 1 -> k;
                -> loop;
            }
            -false-> s -> t;
        }
    }
    t + q
}

fn c(n: i32, d: i32, x: i32) -> i32 {
    mut k: i32 <- 0;
    mut s: i32 <- 0;
    loop {
        (k < n) -> {
            -true-> {
                (k == 1) -> {
                    -true-> x / d + 1;
                    -false-> x / d + 2;
                } -> w;
                s + w -> s;
                k + 1 -> k;
                -> loop;
            }
            -false-> s -> ret;
        }
    }
}

fn main() {
    () -> time -> t;
    (t >= 0.0) -> {
        -true-> 1;
        -false-> 0;
    } -> one;
    (0 * one, 1 * one) -> f -> println;
    (0 * one, -1 * one) -> g -> println;
    (0 * one, 0 * one, 100 * one) -> c -> println;
}
";
    untaken(lift, "3\n-1\n0\n");
}

/// Two draws of the review's generator (helpers with guards, inlined, and
/// guards in loop bodies) on which rewriting panicked in replay ("feeder …
/// is not mapped": `LiftLoops` copied a gated arm's work, or a gated `Phi`
/// outside the loop, into a lifted body only in part) — base too. The first
/// is fixed by moving the arm's work whole, the second by capturing the
/// `Phi` as a value. They rewrite now and give the
/// model's answer: the first prints `8` then traps, the second `98 98 0`.
#[test]
fn lifted_guarded_bodies_replay() {
    for (src, want, traps) in [
        (include_str!("guard_own/lift_replay_a.mapal"), "8\n", true),
        (
            include_str!("guard_own/lift_replay_b.mapal"),
            "98\n98\n0\n",
            false,
        ),
    ] {
        for (arm, ir) in arms(src) {
            let r = run(&ir, BUDGET);
            assert_eq!(
                matches!(r.outcome, Outcome::Trapped(_)),
                traps,
                "{arm}: {:?}",
                r.outcome
            );
            // A trapped run's output is what it printed before the trap (the
            // interpreter may keep none of it).
            assert!(
                if traps {
                    want.starts_with(r.output.as_str())
                } else {
                    r.output == want
                },
                "{arm}: {:?}",
                r.output
            );
        }
    }
}

/// G3 by the arm stamp (ADR-0053 step 2b; pinned the other way in step 1):
/// a dead line that divides by an arm value is written in the arm, so it is
/// the arm's work and keeps that value in the arm — the untaken arm runs
/// neither, on every walk alike (raw, rewritten, folded).
#[test]
fn dead_arm_work_runs_only_with_its_arm() {
    let src = "fn f(c: bool, d: i32) -> i32 {
    c -> {
        -true-> {
            d + 1 -> x;
            10 / x -> w;
            x
        }
        -false-> 7;
    } -> ret;
}

fn main() {
    (false, -1) -> f -> println;
}
";
    let ir = lower(src);
    let f = func(&ir, "f");
    let w = writer(&ir, f, "w", is_div);
    assert!(matches!(owner(&ir, f, w), Some((_, true))));
    assert!(!ir.arm_at(w).is_empty(), "the lowering stamps the line");
    untaken(src, "7\n");
}

/// The wider face of the same gap (step 1 review, pinned the other way
/// then): a dead *total* line that reads an arm's work (`q + 1 -> x`, `x`
/// unused) is written in the arm, so it is the arm's and the arm's
/// trap-capable producer `100 / d` stays with it — the untaken arm traps on
/// no walk (raw, rewritten, folded; the clock keeps the arguments run-time).
#[test]
fn a_dead_total_line_keeps_its_producer_in_its_arm() {
    let src = "fn f(c: bool, d: i32) -> i32 {
    c -> {
        -true-> {
            100 / d -> q;
            q + 1 -> x;
            q * 2
        }
        -false-> 7;
    } -> ret;
}

fn main() {
    () -> time -> t;
    (t < 0.0) -> c;
    c -> {
        -true-> 5;
        -false-> 0;
    } -> z;
    (c, z) -> f -> println;
}
";
    let ir = lower(src);
    let f = func(&ir, "f");
    assert!(matches!(
        owner(&ir, f, writer(&ir, f, "q", is_div)),
        Some((_, true))
    ));
    untaken(src, "7\n");
}

/// `bounds_alone` (G5's question "may this run where it is written?") holds
/// no guard arm's condition: an index in bounds only under its arm's
/// condition is proven by `bounds_proof`, not by the alone proof; one in
/// bounds everywhere is proven by both.
#[test]
fn the_alone_proof_holds_no_arm_condition() {
    let src = "fn f(xs: [i32; 4], i: i32) -> i32 {
    xs[2] -> two;
    (i >= 0 && i < 4) -> {
        -true-> xs[i] + two;
        -false-> two;
    } -> ret;
}

fn main() {
    (1, 4) -> fill -> xs;
    (xs, 9) -> f -> println;
}
";
    let ir = lower(src);
    let f = func(&ir, "f");
    let index: Vec<MorphismId> = ir
        .topo_order(f)
        .into_iter()
        .filter(|&m| ir.morphism(m).unwrap().op == Operation::Index)
        .collect();
    assert_eq!(index.len(), 2);
    let (proof, alone) = (ir.bounds_proof(f), ir.bounds_alone(f));
    let guarded = index
        .iter()
        .copied()
        .find(|&m| owner(&ir, f, m).is_some())
        .expect("xs[i] is the arm's");
    let everywhere = index.iter().copied().find(|&m| m != guarded).unwrap();
    assert!(proof.proven(guarded) && !alone.proven(guarded));
    assert!(proof.proven(everywhere) && alone.proven(everywhere));
}

/// CSE merges a value only within its guard scope (`graph_rewrites.rs`
/// `guard_scope`): a dead division every walk runs and the same division a
/// gated arm computes stay two, so the rewritten program traps where the raw
/// one does. Before, the arm's copy merged into the dead one, which then fired
/// only with the arm (`Trapped` raw, `Done` rewritten — a pre-existing hole the
/// property tests' seeds found during this step).
#[test]
fn cse_keeps_a_dead_division_out_of_its_twin_arm() {
    let src = "fn f(c: bool, x: i32, y: i32) -> i32 {
    x / y -> w;
    c -> {
        -true-> x / y;
        -false-> 0;
    } -> ret;
}

fn main() {
    (false, 7, 0) -> f -> println;
}
";
    for (arm, ir) in arms(src) {
        assert!(
            matches!(run(&ir, BUDGET).outcome, Outcome::Trapped(_)),
            "{arm}: the dead division runs on every walk"
        );
    }
}

/// G4: a loop in an arm whose body computes a dead value (a sink of the
/// unit) joins the arm whole; before, the sink refused the join and the
/// loop — and its `7 / (i - 1)` — ran when the arm was not taken.
#[test]
fn a_loop_with_a_dead_sink_joins_its_arm() {
    const L: SourceLoc = SourceLoc { start: 0, end: 0 };
    let mut b = IrBuilder::new();
    let f = b
        .declare(FuncKind::Named, "f", Ty::i32(), Ty::i32(), L)
        .unwrap();
    {
        let mut fb = b.build_fn(f).unwrap();
        let p = fb.input();
        let zero = fb.constant(Value::I32(0), L).unwrap();
        let c = fb
            .binop(Operation::Gt, p, zero, Dest::Fresh(None), L)
            .unwrap();
        let one = fb.constant(Value::I32(1), L).unwrap();
        let lh = fb.begin_loop(one, L).unwrap();
        let i = fb.merge_of(&lh);
        let ten = fb.constant(Value::I32(10), L).unwrap();
        let go = fb
            .binop(Operation::Lt, i, ten, Dest::Fresh(None), L)
            .unwrap();
        let one_b = fb.constant(Value::I32(1), L).unwrap();
        let im1 = fb
            .binop(Operation::Sub, i, one_b, Dest::Fresh(None), L)
            .unwrap();
        let seven = fb.constant(Value::I32(7), L).unwrap();
        // The dead sink: nothing reads `7 / (i - 1)`.
        fb.binop(Operation::Div, seven, im1, Dest::Fresh(None), L)
            .unwrap();
        let one_c = fb.constant(Value::I32(1), L).unwrap();
        let next = fb
            .binop(Operation::Add, i, one_c, Dest::Fresh(None), L)
            .unwrap();
        fb.loop_back(&lh, next, go, L).unwrap();
        let ex = fb.loop_exit(&lh, i, go, Dest::Fresh(None), L).unwrap();
        fb.end_loop(lh).unwrap();
        let two = fb.constant(Value::I32(2), L).unwrap();
        let v = fb
            .binop(Operation::Mul, ex, two, Dest::Fresh(None), L)
            .unwrap();
        let five = fb.constant(Value::I32(5), L).unwrap();
        fb.phi(v, five, c, Dest::Ret { slot: None }, L).unwrap();
        fb.finish().unwrap();
    }
    let ir = b.seal(f).unwrap();
    assert!(validate(&ir).is_empty());
    let site = &ir.guard_plan(f)[0];
    assert!(
        site.on_true
            .own
            .iter()
            .any(|&m| ir.morphism(m).unwrap().op == Operation::LoopEnter),
        "the loop is the true arm's"
    );
    assert!(site.gated() && site.on_true.can_trap);
    let arg = |v: i32| RValue::Scalar(Value::I32(v));
    let not_taken = eval_call(&ir, f, arg(-1), BUDGET);
    assert!(
        matches!(not_taken, Outcome::Done(RValue::Scalar(Value::I32(5)))),
        "{not_taken:?}"
    );
    assert!(matches!(
        eval_call(&ir, f, arg(1), BUDGET),
        Outcome::Trapped(_)
    ));
    let rw = mapal_rewrite::rewrite(ir).ir;
    let f = rw.entry();
    assert!(matches!(
        eval_call(&rw, f, arg(-1), BUDGET),
        Outcome::Done(RValue::Scalar(Value::I32(5)))
    ));
}

/// `pre` (total) and `bad` (`10 / z`, `z` ranging over 0: it may trap)
/// written before the clock read `t0` and a guard after it whose untaken arm
/// alone reads them; `zt`: `z`'s run-time value.
fn pre_read_src(zt: i32) -> String {
    format!(
        "fn main() {{
    () -> time -> seed;
    (seed >= 0.0) -> {{
        -true-> {zt};
        -false-> 1 - {zt};
    }} -> z;
    z + 3 -> pre;
    10 / z -> bad;
    () -> time -> t0;
    (seed < 0.0) -> {{
        -true-> pre * bad;
        -false-> 2;
    }} -> r;
    () -> time -> t1;
    r -> println;
    (t1 >= t0) -> println;
}}
"
    )
}

/// G5: work written before a clock read and a guard runs where it is
/// written, before the read — total (`pre`, by the clock epoch) or not
/// (`bad`, by the user's decision of 2026-12-04: work written before a guard
/// runs where written, and traps there if it traps). Before the decision
/// `bad` stayed with the arm, was timed in its bracket and, the arm
/// untaken, never trapped; now `z = 0` traps on every walk.
#[test]
fn pre_read_work_runs_where_written_even_if_it_can_trap() {
    for (zt, traps) in [(1, false), (0, true)] {
        let src = pre_read_src(zt);
        for (arm, ir) in arms(&src) {
            let f = ir.entry();
            let ep = ir.clock_epoch(f);
            let in_arm = |m: MorphismId| owner(&ir, f, m).is_some();
            let bad = writer(&ir, f, "bad", is_div);
            assert_eq!(ep[bad], 1, "{zt}/{arm}");
            assert!(!in_arm(bad), "{zt}/{arm}: bad is fired by its arm after t0");
            if let Some(pre) = ir.topo_order(f).into_iter().find(|&m| {
                let mm = ir.morphism(m).unwrap();
                mm.op == Operation::Add
                    && ir.object(mm.target).unwrap().name.as_deref() == Some("pre")
            }) {
                assert_eq!(ep[pre], 1, "{zt}/{arm}");
                assert!(!in_arm(pre), "{zt}/{arm}: pre is fired by its arm after t0");
            }
            let r = run(&ir, BUDGET);
            match traps {
                true => assert!(
                    matches!(r.outcome, Outcome::Trapped(_)),
                    "{zt}/{arm}: {:?}",
                    r.outcome
                ),
                false => {
                    assert!(
                        matches!(r.outcome, Outcome::Done(_)),
                        "{zt}/{arm}: {:?}",
                        r.outcome
                    );
                    assert_eq!(r.output, "2\ntrue\n", "{zt}/{arm}");
                }
            }
        }
    }
}

/// `MAPAL_GUARD_CASES` programs (default 192) of nested guards whose arms
/// hold trap-capable work, drawn by [`testgen::guard_nest_strategy`]
/// — the raw, rewritten and statically folded then rewritten programs give
/// the ADR's meaning (`GuardNest::expect`), and every function's guard plan
/// holds its postcondition: one owning arm per morphism (the debug build
/// also asserts that nothing outside every gated arm reads gated work).
/// Sibling guards bound in a block and read by later guards check that a
/// site reading work its encloser keeps stays enclosed.
/// Loops whose body is a guard on the counter put loop-invariant trap-capable
/// work in gated in-body arms: the rewritten arms check `LiftLoops` keeps it
/// in the lifted body. Unused lines in arms (step 2b, the arm stamp) run only
/// with their arm: the law is that an untaken arm never traps, its unused
/// lines included, and a taken one runs them all — in a loop body too, where
/// they read the trip's counter and sum under a guard the loop does not move
/// (the step-2b review: such a `Phi` must run each trip), labeled loops
/// included — and twins in the two arms of one guard (the second review:
/// CSE merged one arm's pack into the other's): the same unused lines, and
/// the same binding `d / p` that may trap (`arm_traps`: kept in its arm).
/// A binding that may trap written before a guard whose condition does not
/// read it runs where written, whichever arm reads it (ADR-0053 G5, the
/// user's decision of 2026-12-04).
#[test]
fn generated_nested_guards_take_only_their_arm() {
    let n = std::env::var("MAPAL_GUARD_CASES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(192);
    let mut runner = TestRunner::new_with_rng(
        Config::default(),
        TestRng::from_seed(RngAlgorithm::ChaCha, &[53; 32]),
    );
    let strat = testgen::guard_nest_strategy();
    let progs: Vec<_> = (0..n)
        .map(|_| strat.new_tree(&mut runner).unwrap().current())
        .collect();
    let [
        nested,
        traps,
        spared,
        enclosed,
        loops,
        sibs,
        deads,
        by_line,
        trip_lines,
        labeled,
        twins,
        live_twins,
        bare,
    ] = testgen::par_count(&progs, |i, p| {
        let src = p.src();
        let want = p.expect();
        let mut enclosed = 0;
        for (arm, ir) in arms(&src) {
            assert!(validate(&ir).is_empty(), "nest{i}/{arm}");
            for (f, _) in ir.funcs() {
                let sites = ir.guard_plan(f);
                let mut seen: Vec<MorphismId> = Vec::new();
                for s in &sites {
                    enclosed += usize::from(s.enclosed);
                    for &m in s.on_true.own.iter().chain(&s.on_false.own) {
                        assert!(!seen.contains(&m), "nest{i}/{arm}: {m:?} owned twice");
                        seen.push(m);
                    }
                }
            }
            let r = run(&ir, BUDGET);
            match want {
                testgen::NestOutcome::Value(v) => {
                    assert!(
                        matches!(r.outcome, Outcome::Done(_)),
                        "nest{i}/{arm}: {:?}, want {v}\n{src}",
                        r.outcome
                    );
                    assert_eq!(r.output, format!("{v}\n"), "nest{i}/{arm}\n{src}");
                }
                testgen::NestOutcome::Trap => assert!(
                    matches!(r.outcome, Outcome::Trapped(_)),
                    "nest{i}/{arm}: {:?}, want a trap\n{src}",
                    r.outcome
                ),
            }
        }
        // A program whose untaken arm divides by zero (with these arguments).
        let flipped = testgen::GuardNest {
            c: !p.c,
            ..p.clone()
        };
        let spared = usize::from(
            matches!(want, testgen::NestOutcome::Value(_))
                && flipped.expect() == testgen::NestOutcome::Trap,
        );
        [
            usize::from(p.nested() > 0),
            usize::from(want == testgen::NestOutcome::Trap),
            spared,
            enclosed,
            usize::from(p.loops() > 0),
            usize::from(p.siblings() > 0),
            usize::from(p.deads() > 0),
            // The taken path traps only in an unused line (it runs on match).
            usize::from(
                want == testgen::NestOutcome::Trap
                    && p.expect_lines(false) != testgen::NestOutcome::Trap,
            ),
            usize::from(p.trip_lines() > 0),
            usize::from(p.labeled() > 0),
            usize::from(p.twins(false) > 0),
            usize::from(p.twins(true) > 0),
            usize::from(p.bare() > 0),
        ]
    });
    eprintln!(
        "{n} programs: {nested} with nested guards, {traps} trapping on the taken path, \
         {spared} sparing a trapping untaken arm, {enclosed} enclosed sites, {loops} with \
         loops guarding in their body, {sibs} with sibling guards, {deads} with unused \
         lines in arms, {by_line} trapping in an unused line of the taken path, \
         {trip_lines} with unused lines reading a trip's state under a guard the loop \
         does not move, {labeled} with labeled loops, {twins} with twin unused lines in \
         the two arms of a guard, {live_twins} with twin bindings `d / p` that may trap, \
         {bare} with a binding that may trap before a guard whose condition does not read it"
    );
    assert!(
        nested > 0
            && traps > 0
            && spared > 0
            && enclosed > 0
            && loops > 0
            && sibs > 0
            && deads > 0
            && by_line > 0
            && trip_lines > 0
            && labeled > 0
            && twins > 0
            && live_twins > 0
            && bare > 0
    );
}
