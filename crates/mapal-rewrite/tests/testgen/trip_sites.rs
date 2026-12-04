//! Review of ADR-0053 step 2b (the arm stamp): fixed probes of a guard in a
//! loop body whose condition and values the loop does not move, holding an
//! unused line that reads the trip's state — dataflow makes its `Phi`
//! loop-invariant, the stamp makes it run each trip its arm is taken. The
//! reviewer's `o6b`, `o8`, `o11` (labeled), `o3`/`o4` (a nested dead guard),
//! a loop the arm itself holds (`gen3` `p6`), three loops (the deferred-loop
//! gate) and a clock read in the trip (its fence). Shared by mapal-rewrite's
//! `guard_own` (every walk) and the LLVM differential (compiled).

/// The run-time `one` the probes build their arguments from (no
/// compile-time evaluation folds them).
const ONE: &str = "fn main() {
    -> time -> t;
    (t >= 0.0) -> {
        -true-> 1;
        -false-> 0;
    } -> one;
";

/// `fns` then a `main` printing `call` (arguments scaled by the run-time
/// `one`).
pub fn trip_prog(fns: &str, call: &str) -> String {
    format!("{fns}\n{ONE}    {call} -> println;\n}}\n")
}

/// `f(d, e)`: three trips of `w = (d > 0) ? { lines; 3 } : 4; s += w`
/// (`head`: the loop's opening, `back`: its jump back).
fn invariant_site(lines: &str, head: &str, back: &str) -> String {
    format!(
        "fn f(d: i32, e: i32) -> i32 {{
    mut k: i32 <- 0;
    mut s: i32 <- 0;
    {head} {{
        (k < 3) -> {{
            -true-> {{
                (d > 0) -> {{
                    -true-> {{
                        {lines}
                        3
                    }}
                    -false-> 4;
                }} -> w;
                s + w -> s;
                k + 1 -> k;
                {back};
            }}
            -false-> s -> ret;
        }}
    }}
}}
"
    )
}

/// One probe: its functions, the call whose arm is not taken and its
/// output, the call whose arm is taken and its output (`None`: it traps).
#[derive(Clone, Debug)]
pub struct TripProbe {
    pub name: &'static str,
    pub fns: String,
    pub quiet: &'static str,
    pub want: &'static str,
    pub taken: &'static str,
    pub taken_want: Option<&'static str>,
}

/// The probes (see the module doc).
pub fn trip_probes() -> Vec<TripProbe> {
    let p = |name, fns, quiet, want, taken, taken_want| TripProbe {
        name,
        fns,
        quiet,
        want,
        taken,
        taken_want,
    };
    vec![
        // The review's `o6b`: a total line (the taken arm runs it, no trap).
        p(
            "total_line",
            invariant_site("k * 3 - 1 -> u;", "loop", "-> loop"),
            "(0 * one, -1 * one) -> f",
            "12\n",
            "(one, -1 * one) -> f",
            Some("9\n"),
        ),
        // `o8`: the line traps on the second trip when its arm is taken.
        p(
            "trip_division",
            invariant_site("10 / (k - 1) -> u;", "loop", "-> loop"),
            "(0 * one, one) -> f",
            "12\n",
            "(one, one) -> f",
            None,
        ),
        // `o11`: the same loop written as a labeled block.
        p(
            "labeled",
            invariant_site("10 / (k - 1) -> u;", ":outer", "-> :outer"),
            "(0 * one, one) -> f",
            "12\n",
            "(one, one) -> f",
            None,
        ),
        // `o3` / `o4`: a dead guard the loop does not move, nested in an
        // in-body arm on the counter, whose arm divides by the trip's state
        // (the shape that exhausted memory).
        p(
            "nested_dead_guard",
            "fn f(d: i32, e: i32) -> i32 {
    mut k: i32 <- 0;
    mut s: i32 <- 0;
    loop {
        (k < 3) -> {
            -true-> {
                (k == 1) -> {
                    -true-> {
                        (d > 0) -> {
                            -true-> 3;
                            -false-> {
                                10 / (k - 1) -> ub;
                                2
                            }
                        } -> u;
                        2
                    }
                    -false-> 1;
                } -> w;
                s + w -> s;
                k + 1 -> k;
                -> loop;
            }
            -false-> s -> ret;
        }
    }
}
"
            .to_string(),
            "(one, one) -> f",
            "4\n",
            "(0 * one, one) -> f",
            None,
        ),
        // A loop the arm holds: its in-body site's line reads the trip's
        // state, which is the outer arm's own work, never its `Phi`'s wait
        // (waiting on it pulled the outer `Phi` into the loop).
        p(
            "arm_holds_the_loop",
            "fn f(c: bool, d: i32, e: i32) -> i32 {
    c -> {
        -true-> {
            mut k: i32 <- 0;
            mut s: i32 <- 0;
            loop {
                (k < 3) -> {
                    -true-> {
                        (k == 1) -> {
                            -true-> {
                                10 / (k - d) -> u;
                                2
                            }
                            -false-> 1;
                        } -> w;
                        s + w -> s;
                        k + 1 -> k;
                        -> loop;
                    }
                    -false-> s -> t;
                }
            }
            t + 10 / e
        }
        -false-> 7;
    } -> ret;
}
"
            .to_string(),
            "(one == 0, one, 0 * one) -> f",
            "7\n",
            "(one == 1, one, one) -> f",
            None,
        ),
        // Three loops: the third reads the second's result in its body and
        // its entry state is ready first; the second holds the site. Its
        // `Phi` is the loop's, so the deferred-loop gate must count it in
        // the loop's region (outside, it was an input never complete, and
        // the third loop ran first).
        p(
            "three_loops",
            "fn f(d: i32, e: i32) -> i32 {
    mut i: i32 <- 0;
    mut a: i32 <- 0;
    loop {
        (i < 2) -> {
            -true-> {
                a + i + e -> a;
                i + 1 -> i;
                -> loop;
            }
            -false-> a -> s0;
        }
    }
    mut k: i32 <- s0;
    mut s: i32 <- 0;
    loop {
        (k < s0 + 3) -> {
            -true-> {
                (d > 0) -> {
                    -true-> {
                        10 / (k - s0 - 1) -> u;
                        3
                    }
                    -false-> 4;
                } -> w;
                s + w -> s;
                k + 1 -> k;
                -> loop;
            }
            -false-> s -> s1;
        }
    }
    mut j: i32 <- 0;
    mut b: i32 <- 0;
    loop {
        (j < 2) -> {
            -true-> {
                b + s1 -> b;
                j + 1 -> j;
                -> loop;
            }
            -false-> b -> ret;
        }
    }
}
"
            .to_string(),
            "(0 * one, one) -> f",
            "24\n",
            "(one, one) -> f",
            None,
        ),
        // A clock read in the trip before the site: the site's condition is
        // written after it, and the trip's fence must see that the loop
        // reads it (moved past the loop, the trip read it unwritten).
        p(
            "clock_in_trip",
            invariant_site("10 / (k - 1) -> u;", "loop", "-> loop").replace(
                "(d > 0) -> {",
                "-> time -> t0;\n                (d > 0) -> {",
            ),
            "(0 * one, one) -> f",
            "12\n",
            "(one, one) -> f",
            None,
        ),
    ]
}
