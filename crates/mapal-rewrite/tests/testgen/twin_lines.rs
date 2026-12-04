//! Second review of ADR-0053 step 2b (the arm stamp): fixed probes of twin
//! unused lines — the same line written in both arms of one guard. CSE keyed
//! an op's unused line by its stamp, but a pack (`(e, e) -> p`, a helper
//! call's argument pack after `Inline`) has no single op writer, and both
//! arms of a site outside a loop share one guard scope: the false arm's pack
//! merged into the true arm's, which only that arm fires, and the false arm's
//! line read a value never written (the interpreter panicked on the rewritten
//! graph; compiled code divided by an unwritten slot). The reviewer's `s3`
//! (a pack), `s2b` (two helper calls), `t1` (`ConstFold` decides a nested
//! guard, then CSE) and `s2g` (an unused pack in one arm, its live twin in the
//! other), beside live twins that may trap (`d / e` in each arm: merged,
//! one ran before the `Phi`, out of its arm — `arm_traps` keeps them
//! apart). Shared by mapal-rewrite's `guard_own` (every walk; in debug
//! builds `guard_plan`'s stamp postcondition) and the LLVM differential
//! (compiled).

use super::TripProbe;

/// The helper the call probes inline: it ignores `x`.
const HDIV: &str = "fn hdiv(x: i32, y: i32) -> i32 {
    10 / y
}
";

/// The probes: the untaken call takes the arm that reads the twin (its
/// value), the taken call divides by zero in an unused line of the arm that
/// runs (it traps).
pub fn twin_probes() -> Vec<TripProbe> {
    let p = |name, fns, quiet, want, taken, taken_want| TripProbe {
        name,
        fns,
        quiet,
        want,
        taken,
        taken_want,
    };
    vec![
        // `s3`: a pack in each arm's unused line.
        p(
            "twin_packs",
            "fn pick(c: bool, e: i32) -> i32 {
    c -> {
        -true-> {
            (e, e) -> p1;
            10 / p1.1 -> u1;
            e - 2
        }
        -false-> {
            (e, e) -> p2;
            10 / p2.1 -> u2;
            0
        }
    } -> ret;
}
"
            .to_string(),
            "(one < 0, one) -> pick",
            "0\n",
            "(one > 0, 0 * one) -> pick",
            None,
        ),
        // `s2b`: a helper call in each arm's unused line (`Inline` leaves
        // the argument pack in each arm).
        p(
            "twin_calls",
            format!(
                "fn pick(c: bool, d: i32, e: i32) -> i32 {{
    c -> {{
        -true-> {{
            (e, e) -> hdiv -> u1;
            e - 2
        }}
        -false-> {{
            (e, e) -> hdiv -> u2;
            0
        }}
    }} -> ret;
}}

{HDIV}"
            ),
            "(one < 0, 0 * one, one) -> pick",
            "0\n",
            "(one > 0, 0 * one, 0 * one) -> pick",
            None,
        ),
        // `t1`: `ConstFold` decides the nested guard (`-3 > 0`); its arms'
        // helper calls on `(e, e)` and `(d, e)` then meet in CSE.
        p(
            "twin_folded",
            format!(
                "fn pick(c: bool, d: i32, e: i32) -> i32 {{
    c -> {{
        -true-> {{
            10 / e -> q0;
            (-3 > 0) -> {{
                -true-> {{
                    -7 / (d % 3 + 4) -> q3;
                    (e, e) -> hdiv -> u4;
                    q3 + q3 + 1
                }}
                -false-> {{
                    100 / q0 -> q5;
                    (d, e) -> hdiv -> u6;
                    (q5 + d > 1) -> {{
                        -true-> 0;
                        -false-> 0;
                    }}
                }}
            }} -> x2;
            0 -> r21;
            r21 + x2
        }}
        -false-> 0;
    }} -> ret;
}}

{HDIV}"
            ),
            "(one > 0, one, one) -> pick",
            "0\n",
            "(one > 0, one, 0 * one) -> pick",
            None,
        ),
        // Live twins that may trap: each arm's value reads its own `d / e`
        // (on the parameters, so CSE keys the two alike). Merged, the value
        // ran before the `Phi`, out of its arm (the stamp's postcondition
        // fired in debug builds); they merge only within their own arm.
        p(
            "twin_live_divisions",
            "fn pick(c: bool, d: i32, e: i32) -> i32 {
    c -> {
        -true-> {
            d / e -> a;
            a + 1
        }
        -false-> {
            d / e -> b;
            b + 2
        }
    } -> ret;
}
"
            .to_string(),
            "(one < 0, 4 * one, one) -> pick",
            "6\n",
            "(one > 0, 0 * one, 0 * one) -> pick",
            None,
        ),
        // `s2g`: the true arm's pack is unused, the false arm's twin is
        // live (its value reads it).
        p(
            "twin_live_pack",
            "fn pick(c: bool, d: i32, e: i32) -> i32 {
    c -> {
        -true-> {
            (e, 10 / e) -> p1;
            1
        }
        -false-> {
            (e, 10 / e) -> p2;
            p2.0 + 1
        }
    } -> ret;
}
"
            .to_string(),
            "(one < 0, 0 * one, one) -> pick",
            "2\n",
            "(one > 0, 0 * one, 0 * one) -> pick",
            None,
        ),
    ]
}
