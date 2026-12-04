//! Review rounds of ADR-0053 step 1: a sibling site that reads work its
//! encloser keeps (G1's limit), the clock epoch of shared pre-read work
//! (G5), and the invariant a labeled inner loop reads (lowering's call).

use super::*;

/// The run-time `one` the review's sibling probes build their arguments
/// from (no compile-time evaluation folds them).
const ONE: &str = "fn main() {
    -> time -> t;
    (t >= 0.0) -> {
        -true-> 1;
        -false-> 0;
    } -> one;
";

/// `f`: the outer true arm keeps `10 / z` (trap-capable, both sibling sites
/// read it); the first site's value `x` is read by the second site's
/// condition and arm (`tail`: the block's value).
fn siblings(tail: &str) -> String {
    format!(
        "fn f(a: bool, b: bool, c: bool, z: i32) -> i32 {{
    a -> {{
        -true-> {{
            10 / z -> q;
            b -> {{
                -true-> q;
                -false-> 1;
            }} -> x;
            {tail}
        }}
        -false-> 4;
    }} -> ret;
}}

"
    )
}

/// Review of G1's limit (blocker): a site nested in an arm whose own arms
/// read work the arm keeps (`b -> { -true-> q; … }` beside a kept
/// `10 / z -> q`) stays in the arm, enclosed. Hoisted, it lost its
/// encloser, ran in the flat walk and read `q` before the arm wrote it:
/// the interpreter panicked (read before write), compiled code returned a
/// wrong value on the taken path. `r2`, `r6`, `r8`, `a6` of the review.
#[test]
fn a_sibling_site_reading_kept_work_stays_enclosed() {
    let r2 = siblings(
        "(x > 1) -> {
                -true-> q;
                -false-> x;
            }",
    );
    let calls = |cs: &[&str]| -> String {
        let mut m = ONE.to_string();
        for c in cs {
            m.push_str(&format!("    {c} -> f -> println;\n"));
        }
        m + "}\n"
    };
    untaken(
        &(r2.clone() + &calls(&["(one == 1, one == 1, one == 0, 5 * one)"])),
        "2\n",
    );
    // r6: `x` read by both arms of the sibling site.
    let r6 = siblings(
        "c -> {
                -true-> x + q;
                -false-> x * 2;
            }",
    );
    untaken(
        &(r6 + &calls(&[
            "(one == 1, one == 1, one == 0, 5 * one)",
            "(one == 0, one == 1, one == 0, 0 * one)",
        ])),
        "4\n4\n",
    );
    // a6: three sibling sites; the untaken call divides by zero.
    let a6 = siblings(
        "c -> {
                -true-> 2;
                -false-> q * 3;
            } -> y;
            (x > y) -> {
                -true-> q;
                -false-> x + y;
            } -> w;
            w + q",
    );
    untaken(
        &(a6 + &calls(&[
            "(one == 0, one == 1, one == 1, 0 * one)",
            "(one == 1, one == 1, one == 0, 5 * one)",
            "(one == 1, one == 0, one == 1, 2 * one)",
        ])),
        "4\n10\n8\n",
    );
    // r8: the same shape in a loop body (the encloser an in-body arm).
    let r8 = "fn f(a: bool, b: bool, z: i32, n: i32) -> i32 {
    mut i: i32 <- 0;
    mut s: i32 <- 0;
    loop {
        (i < n) -> {
            -true-> {
                a -> {
                    -true-> {
                        10 / z -> q;
                        b -> {
                            -true-> q;
                            -false-> 1;
                        } -> x;
                        (x > 1) -> {
                            -true-> q;
                            -false-> x;
                        }
                    }
                    -false-> i;
                } -> k;
                s + k -> s;
                i + 1 -> i;
                -> loop;
            }
            -false-> s -> ret;
        }
    }
}

"
    .to_string();
    untaken(
        &(r8 + &calls(&[
            "(one == 1, one == 1, 5 * one, 3 * one)",
            "(one == 0, one == 1, 0 * one, 3 * one)",
        ])),
        "6\n3\n",
    );
    // The fact: the site writing `x` keeps its `Phi` in the arm and is
    // enclosed (its true arm reads the kept `q`).
    let ir = lower(&(r2 + &calls(&["(true, true, false, 5)"])));
    let f = func(&ir, "f");
    let q = writer(&ir, f, "q", is_div);
    let (outer, true) = owner(&ir, f, q).expect("the arm keeps q") else {
        panic!("q in the true arm");
    };
    let sites = ir.guard_plan(f);
    let x = sites
        .iter()
        .find(|s| {
            ir.object(s.on_true.value).unwrap().name.as_deref() == Some("q")
                && s.phi != outer.phi
                && ir
                    .object(ir.morphism(s.phi).unwrap().target)
                    .unwrap()
                    .name
                    .as_deref()
                    == Some("x")
        })
        .expect("the site writing x");
    assert!(x.enclosed, "the site writing x is enclosed");
    assert!(
        outer.on_true.own.contains(&x.phi),
        "its Phi stays in the arm"
    );
}

/// `pre`, a fold written before the clock read `t1`, read by both arms of a
/// site nested in `c`'s true arm after it; `div` is the fold's divisor.
fn epoch_src(div: &str) -> String {
    format!(
        "fn main() {{
    -> time -> t0;
    (t0 >= 0.0) -> c;
    c -> {{
        -true-> 0;
        -false-> 5;
    }} -> z;
    64 -> iota -> pos;
    (0, pos) -> fold {{
        s, i -> s + (i * 7 + z) % ({div})
    }} -> pre;
    -> time -> t1;
    c -> {{
        -true-> {{
            (z == 0) -> {{
                -true-> pre + 1;
                -false-> pre / z;
            }}
        }}
        -false-> 0;
    }} -> r;
    -> time -> t2;
    r -> println;
    (t2 >= t1) -> println;
}}
"
    )
}

/// Review of G5 (`a11`): work written before a clock read that sibling arms
/// of a nested site share after it is timed in its own epoch: it runs where
/// written. Total by the alone proof's divisor range (`13 + z`, `z ∈ [0, 5]`:
/// `BoundsProof::divisor_total`) it leaves the arm by its clock epoch; one
/// that may trap (`i + 1 - z` ranges over 0) by the user's G5 decision
/// (2026-12-04: work written before a guard runs where written). Before
/// the decision the latter stayed with the arm and fired at its `Phi`, after
/// the read.
#[test]
fn shared_pre_read_work_keeps_its_epoch() {
    fn is_fold(op: &Operation) -> bool {
        matches!(op, Operation::Fold { .. })
    }
    for (div, total) in [("13 + z", true), ("i + 1 - z", false)] {
        let src = epoch_src(div);
        for (arm, ir) in arms(&src) {
            let r = run(&ir, BUDGET);
            assert!(
                matches!(r.outcome, Outcome::Done(_)),
                "{div}/{arm}: {:?}",
                r.outcome
            );
            let f = ir.entry();
            if let Some(pre) = ir.topo_order(f).into_iter().find(|&m| {
                let mm = ir.morphism(m).unwrap();
                is_fold(&mm.op) && ir.object(mm.target).unwrap().name.as_deref() == Some("pre")
            }) {
                assert!(owner(&ir, f, pre).is_none(), "{div}/{arm}: the fold's arm");
            }
            if arm == "raw" {
                let pre = writer(&ir, f, "pre", is_fold);
                // The fact: the body's `%` is total by its divisor's range
                // (the capture `z` seeded from `main`'s alone proof).
                let Operation::Fold { body, .. } = ir.morphism(pre).unwrap().op else {
                    unreachable!()
                };
                let rem = ir
                    .func(body)
                    .unwrap()
                    .morphisms
                    .iter()
                    .copied()
                    .find(|&m| matches!(ir.morphism(m).unwrap().op, Operation::Mod));
                let rem = rem.expect("the body's remainder");
                assert_eq!(ir.bounds_alone(body).divisor_total(rem), total, "{div}");
            }
        }
    }
}

/// Review (pre-existing, `a5c`): a labeled inner loop is lowered as a call
/// (`f:inner(q, s)`) in the outer loop's body, so an invariant only its
/// in-body arm reads (`100 / d -> q`) is a call argument — evaluated with the
/// call, whenever the enclosing arm runs, though the in-body arm is never
/// taken (the unlabeled loop gives 0: there the in-body arm owns `q`).
/// Pinned until ownership reaches through the lowering's call (ADR-0053,
/// "Step 1 as landed").
#[test]
fn a_labeled_inner_loop_reads_its_invariant_at_the_call() {
    let src = "fn f(c: bool, d: i32, n: i32) -> i32 {
    c -> {
        -true-> {
            100 / d -> q;
            mut i: i32 <- 0;
            mut j: i32 <- 0;
            mut s: i32 <- 0;
            :outer {
                (i < n) -> {
                    -true-> {
                        0 -> j;
                        :inner {
                            (j < 2) -> {
                                -true-> {
                                    (j == 5) -> {
                                        -true-> s + q;
                                        -false-> s + j;
                                    } -> s;
                                    j + 1 -> j;
                                    -> :inner;
                                }
                                -false-> {
                                    i + 1 -> i;
                                    -> :outer;
                                }
                            }
                        }
                    }
                    -false-> s -> t;
                }
            }
            t
        }
        -false-> 7;
    } -> ret;
}

fn main() {
    (true, 0, 0) -> f -> println;
}
";
    for (arm, ir) in arms(src) {
        let r = run(&ir, BUDGET);
        assert!(
            matches!(r.outcome, Outcome::Trapped(_)),
            "{arm}: {:?}",
            r.outcome
        );
    }
}

/// A generated program (the second review's `p80`): two identical helpers
/// inlined into two ungated arms give two equal `x + y`; the one created
/// first comes later in `topo_order` (source position), which replay walks.
/// CSE merges a pair only when its representative is complete before every
/// consumer of the value it replaces (here it is not: replay panicked,
/// `feeder … is not mapped`).
#[test]
fn cse_merges_only_in_replay_order() {
    let src = include_str!("cse_replay_order.mapal");
    for (arm, ir) in arms(src) {
        let r = run(&ir, BUDGET);
        assert!(
            matches!(r.outcome, Outcome::Done(_)),
            "{arm}: {:?}",
            r.outcome
        );
        assert_eq!(r.output, "-9\n-9\n-9\n", "{arm}");
    }
}
