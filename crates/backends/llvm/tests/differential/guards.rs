//! ADR-0053 step 1: guard ownership, compiled. The review panel's probes —
//! a division in an arm the condition does not take, read by a nested guard
//! (before step 1 every build trapped) — and generated nested guards whose
//! arms hold trap-capable work and dead lines (`testgen::guard_nest`), raw
//! and rewritten, at `-O0` and `-O2`, against the interpreter and the
//! generator's model. The review's sibling sites (a site that reads work its
//! encloser keeps stays enclosed) and a body several inlined sites share (a
//! trap records the running site's position: the output before it is the
//! oracle's, byte for byte). Step 2b: unused lines in arms (the arm stamp)
//! run only with their arm — in a loop body under a guard the loop does not
//! move too, each trip its arm is taken.

use super::*;
use proptest::test_runner::{Config, RngAlgorithm, TestRng};

const PROBES: &[(&str, &str, &str)] = &[
    (
        "nesttrap",
        "fn pick(c: bool, z: i32) -> i32 {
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
",
        "6\n",
    ),
    (
        "nested_reclose",
        "fn f(c: bool, d: i32) -> i32 {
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
",
        "7\n",
    ),
    (
        "nestcascade",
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
    ),
];

#[test]
fn differential_guard_ownership_probes() {
    let Some(clang) = clang() else {
        return;
    };
    for (name, src, want) in PROBES {
        for (arm, ir) in [("raw", lower_src(src)), ("rw", rewrite(lower_src(src)).ir)] {
            let rr = run(&ir, BUDGET);
            assert!(
                matches!(rr.outcome, Outcome::Done(_)),
                "{name}/{arm}: {:?}",
                rr.outcome
            );
            assert_eq!(rr.output, *want, "{name}/{arm}");
            assert_parity(&clang, &ir, &rr, &format!("guard-{name}-{arm}"));
        }
    }
}

/// `MAPAL_GUARD_NATIVE` programs (default 12), raw and rewritten.
#[test]
fn differential_generated_nested_guards() {
    let Some(clang) = clang() else {
        return;
    };
    let n = std::env::var("MAPAL_GUARD_NATIVE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(12);
    let mut runner = TestRunner::new_with_rng(
        Config::default(),
        TestRng::from_seed(RngAlgorithm::ChaCha, &[59; 32]),
    );
    let strat = testgen::guard_nest_strategy();
    let progs: Vec<_> = (0..n)
        .map(|_| strat.new_tree(&mut runner).unwrap().current())
        .collect();
    testgen::par_check(&progs, |i, p| {
        let src = mapal_syntax::format_source(&p.src()).expect("formats");
        let want = match p.expect() {
            testgen::NestOutcome::Value(v) => Some(format!("{v}\n")),
            testgen::NestOutcome::Trap => None,
        };
        for (arm, ir) in [
            ("raw", lower_src(&src)),
            ("rw", rewrite(lower_src(&src)).ir),
        ] {
            let rr = run(&ir, BUDGET);
            match &want {
                Some(w) => assert_eq!(&rr.output, w, "nest{i}/{arm}\n{src}"),
                None => assert!(matches!(rr.outcome, Outcome::Trapped(_)), "nest{i}/{arm}"),
            }
            assert_parity(&clang, &ir, &rr, &format!("guard-nest{i}-{arm}"));
        }
    });
}

/// ADR-0053 step 2b (the arm stamp): an unused line written in an arm runs
/// only when the arm is taken — the step-1 review's G3 probes (`deadtotal1`,
/// `g3_gap`, `deadtrap`, `deadtrap_sem`) and the rewrites that changed a
/// dataflow attribution (an inlined callee ignoring its argument, `x * 0`, a
/// dead loop, a body site's line in a lifted loop). Each untaken (the other
/// arm's value) and taken (the line runs on match: a trap), raw and
/// rewritten, `-O0` and `-O2`, against the interpreter.
#[test]
fn differential_unused_arm_lines_run_only_with_their_arm() {
    let Some(clang) = clang() else {
        return;
    };
    let arm = |lines: &str, value: &str| {
        format!(
            "fn f(c: bool, d: i32, e: i32) -> i32 {{
    c -> {{
        -true-> {{
            {lines}
            {value}
        }}
        -false-> 7;
    }} -> ret;
}}

fn hdiv(x: i32, y: i32) -> i32 {{
    10 / y
}}
"
        )
    };
    let probes = [
        ("deadtotal1", 0, arm("100 / d -> q;\nq + 1 -> x;", "q * 2")),
        ("g3_gap", -1, arm("d + 1 -> x;\n10 / x -> w;", "x")),
        ("deadtrap", 1, arm("1 / e -> q;", "5")),
        (
            "inline_ignores",
            1,
            arm("100 / d -> q;\n(q, e) -> hdiv -> u;", "q * 2"),
        ),
        (
            "times_zero",
            1,
            arm("100 / d -> q;\nq * 0 -> z;\n10 / (z + e) -> u;", "q"),
        ),
        (
            "dead_loop",
            1,
            arm(
                "mut i: i32 <- 0;
            mut s: i32 <- 0;
            loop {
                (i < 3) -> {
                    -true-> {
                        s + 100 / e -> s;
                        i + 1 -> i;
                        -> loop;
                    }
                    -false-> s -> u;
                }
            }",
                "d",
            ),
        ),
    ];
    // `d` per probe, `e` 0: taken, each arm traps.
    for (name, d, fns) in &probes {
        for (taken, c) in [(false, "one == 0"), (true, "one == 1")] {
            let src = mapal_syntax::format_source(&format!(
                "{fns}\n{ONE}    ({c}, {d} * one, 0 * one) -> f -> println;\n}}\n"
            ))
            .expect("formats");
            for (walk, ir) in [
                ("raw", lower_src(&src)),
                ("rw", rewrite(lower_src(&src)).ir),
            ] {
                let rr = run(&ir, BUDGET);
                match taken {
                    true => assert!(
                        matches!(rr.outcome, Outcome::Trapped(_)),
                        "{name}/{walk}: {:?}",
                        rr.outcome
                    ),
                    false => assert_eq!(rr.output, "7\n", "{name}/{walk}"),
                }
                let tag = format!("guard-stamp-{name}-{taken}-{walk}");
                assert_parity(&clang, &ir, &rr, &tag);
            }
        }
    }
    // The static fold of a decided guard (`deadtrap_sem`): its untaken arm's
    // line goes with it.
    let sem = "fn main() {
    0 -> z;
    (z > 0) -> {
        -true-> {
            10 / z -> q;
            1
        }
        -false-> 2;
    } -> r;
    r -> println;
}
";
    let (folded, _) = mapal_rewrite::fold_static(lower_src(sem));
    for (walk, ir) in [
        ("raw", lower_src(sem)),
        ("rw", rewrite(lower_src(sem)).ir),
        ("st", rewrite(folded).ir),
    ] {
        let rr = run(&ir, BUDGET);
        assert_eq!(rr.output, "2\n", "deadtrap_sem/{walk}");
        assert_parity(&clang, &ir, &rr, &format!("guard-stamp-sem-{walk}"));
    }
}

/// Review of step 2b: a guard in a loop body whose condition and values the
/// loop does not move, holding an unused line that reads the trip's state
/// (`testgen::trip_probes`: the reviewer's `o6b`, `o8`, `o11`, `o3`/`o4`, an
/// arm holding the loop, three loops, a clock in the trip). Before the fix the
/// raw build printed 0 and the rewrite's replay panicked. Untaken and taken,
/// raw and rewritten, `-O0` and `-O2`, against the interpreter and the
/// probe's own answer.
#[test]
fn differential_trip_lines_run_each_trip_their_arm_is_taken() {
    let Some(clang) = clang() else {
        return;
    };
    for p in testgen::trip_probes() {
        for (taken, call, want) in [
            (false, p.quiet, Some(p.want)),
            (true, p.taken, p.taken_want),
        ] {
            let src =
                mapal_syntax::format_source(&testgen::trip_prog(&p.fns, call)).expect("formats");
            for (walk, ir) in [
                ("raw", lower_src(&src)),
                ("rw", rewrite(lower_src(&src)).ir),
            ] {
                let rr = run(&ir, BUDGET);
                match want {
                    Some(w) => assert_eq!(rr.output, w, "{}/{taken}/{walk}", p.name),
                    None => assert!(
                        matches!(rr.outcome, Outcome::Trapped(_)),
                        "{}/{taken}/{walk}: {:?}",
                        p.name,
                        rr.outcome
                    ),
                }
                let tag = format!("guard-trip-{}-{taken}-{walk}", p.name);
                assert_parity(&clang, &ir, &rr, &tag);
            }
        }
    }
}

/// Second review of step 2b: twin unused lines in the two arms of one site
/// (`testgen::twin_probes`: a pack, helper calls, a nested guard `ConstFold`
/// decides, an unused pack with a live twin). CSE merged the false arm's pack
/// into the true arm's: compiled, the false arm divided by a slot never
/// written (a random `div_zero` on a program that prints 0). Untaken and
/// taken, raw and rewritten, `-O0` and `-O2`, against the interpreter and
/// the probe's own answer.
#[test]
fn differential_twin_unused_lines_stay_in_their_arm() {
    let Some(clang) = clang() else {
        return;
    };
    for p in testgen::twin_probes() {
        for (taken, call, want) in [
            (false, p.quiet, Some(p.want)),
            (true, p.taken, p.taken_want),
        ] {
            let src =
                mapal_syntax::format_source(&testgen::trip_prog(&p.fns, call)).expect("formats");
            for (walk, ir) in [
                ("raw", lower_src(&src)),
                ("rw", rewrite(lower_src(&src)).ir),
            ] {
                let rr = run(&ir, BUDGET);
                match want {
                    Some(w) => assert_eq!(rr.output, w, "{}/{taken}/{walk}", p.name),
                    None => assert!(
                        matches!(rr.outcome, Outcome::Trapped(_)),
                        "{}/{taken}/{walk}: {:?}",
                        p.name,
                        rr.outcome
                    ),
                }
                let tag = format!("guard-twin-{}-{taken}-{walk}", p.name);
                assert_parity(&clang, &ir, &rr, &tag);
            }
        }
    }
}

/// The run-time `one` the review probes build their arguments from.
const ONE: &str = "fn main() {
    -> time -> t;
    (t >= 0.0) -> {
        -true-> 1;
        -false-> 0;
    } -> one;
";

/// Review of G1's limit (blocker; `r2`, `r6`, `r8`): a sibling site whose
/// arm reads the encloser's kept `10 / z` stays enclosed. Hoisted, compiled
/// code read `q` before the arm wrote it and printed a wrong value on the
/// taken path.
#[test]
fn differential_sibling_sites_read_kept_work() {
    let Some(clang) = clang() else {
        return;
    };
    let head = "fn f(a: bool, b: bool, c: bool, z: i32) -> i32 {
    a -> {
        -true-> {
            10 / z -> q;
            b -> {
                -true-> q;
                -false-> 1;
            } -> x;
";
    let tail = "        }
        -false-> 4;
    } -> ret;
}

";
    let probes = [
        (
            "r2",
            format!(
                "{head}            (x > 1) -> {{\n-true-> q;\n-false-> x;\n}}\n{tail}{ONE}    \
                 (one == 1, one == 1, one == 0, 5 * one) -> f -> println;\n}}\n"
            ),
            "2\n",
        ),
        (
            "r6",
            format!(
                "{head}            c -> {{\n-true-> x + q;\n-false-> x * 2;\n}}\n{tail}{ONE}    \
                 (one == 1, one == 1, one == 0, 5 * one) -> f -> println;\n    \
                 (one == 0, one == 1, one == 0, 0 * one) -> f -> println;\n}}\n"
            ),
            "4\n4\n",
        ),
        (
            "r8",
            format!(
                "fn f(a: bool, b: bool, z: i32, n: i32) -> i32 {{
    mut i: i32 <- 0;
    mut s: i32 <- 0;
    loop {{
        (i < n) -> {{
            -true-> {{
                a -> {{
                    -true-> {{
                        10 / z -> q;
                        b -> {{
                            -true-> q;
                            -false-> 1;
                        }} -> x;
                        (x > 1) -> {{
                            -true-> q;
                            -false-> x;
                        }}
                    }}
                    -false-> i;
                }} -> k;
                s + k -> s;
                i + 1 -> i;
                -> loop;
            }}
            -false-> s -> ret;
        }}
    }}
}}

{ONE}    (one == 1, one == 1, 5 * one, 3 * one) -> f -> println;
    (one == 0, one == 1, 0 * one, 3 * one) -> f -> println;
}}
"
            ),
            "6\n3\n",
        ),
    ];
    for (name, src, want) in &probes {
        let src = mapal_syntax::format_source(src).expect("formats");
        for (arm, ir) in [
            ("raw", lower_src(&src)),
            ("rw", rewrite(lower_src(&src)).ir),
        ] {
            let rr = run(&ir, BUDGET);
            assert_eq!(rr.output, *want, "{name}/{arm}");
            assert_parity(&clang, &ir, &rr, &format!("guard-{name}-{arm}"));
        }
    }
}

/// Review (`p175` of a generated set): `f`'s loop, lifted to a fold whose
/// body divides, is inlined at three calls — three fold sites share one
/// body. The first call traps before any print; the body recorded the last
/// site's position, so the trap arrived after the later calls' prints.
/// Each site now sets the position its shared body records (`@mapal_site`):
/// the output before the trap is the oracle's (none), at the exact and the
/// default face.
#[test]
fn differential_a_shared_body_traps_at_its_site() {
    let Some(clang) = clang() else {
        return;
    };
    let src = "fn h0(x: i32, y: i32) -> i32 {
    (x > 2) -> {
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

fn f(d: i32, e: i32) -> i32 {
    -7 / d -> q1;
    mut k2: i32 <- 0;
    mut s3: i32 <- 0;
    loop {
        (k2 < 3) -> {
            -true-> {
                (k2 == 0) -> {
                    -true-> {
                        100 / q1 -> q5;
                        (d + q5 + 2 > 0) -> {
                            -true-> {
                                (k2 > 2) -> {
                                    -true-> k2 + 1;
                                    -false-> d - 2;
                                }
                            }
                            -false-> {
                                10 / e -> q6;
                                (e, q1) -> h0 -> q7;
                                (-2 + q6 + q7 + 1 > 0) -> {
                                    -true-> q5 - 1;
                                    -false-> e - 1;
                                }
                            }
                        }
                    }
                    -false-> q1 + 2;
                } -> wk2;
                s3 + wk2 -> s3;
                k2 + 1 -> k2;
                -> loop;
            }
            -false-> s3 -> t4;
        }
    }
    t4 + q1
}

fn main() {
    () -> time -> t;
    (t >= 0.0) -> {
        -true-> 1;
        -false-> 0;
    } -> one;
    (2 * one, 0 * one) -> f -> println;
    (1 * one, 1 * one) -> f -> println;
    (2 * one, 2 * one) -> f -> println;
}
";
    let src = mapal_syntax::format_source(src).expect("formats");
    for (arm, ir) in [
        ("raw", lower_src(&src)),
        ("rw", rewrite(lower_src(&src)).ir),
    ] {
        let rr = run(&ir, BUDGET);
        assert!(
            matches!(rr.outcome, Outcome::Trapped(_)),
            "{arm}: {:?}",
            rr.outcome
        );
        for (face, opts) in [
            ("exact", mapal_backend_llvm::EmitOpts::exact()),
            ("default", mapal_backend_llvm::EmitOpts::default()),
        ] {
            let ll = mapal_backend_llvm::emit_with_opts(
                &ir,
                &mapal_backend_llvm::EmitOpts {
                    target: "generic",
                    ..opts
                },
            )
            .expect("emits");
            for opt in ["-O0", "-O2"] {
                let tag = format!("guard-p175-{arm}-{face}{opt}");
                let (out, code) = compile_run(&clang, &ll, &tag, opt).expect("runs");
                assert_eq!(code, 101, "{tag}: a trap");
                assert_eq!(
                    String::from_utf8_lossy(&out),
                    rr.output,
                    "{tag}: output before it"
                );
            }
        }
    }
}
