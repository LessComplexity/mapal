//! ADR-0053 step 3, review: an arm's scope and a loop's exit arm.
//! `sibling_*`: a loop in one arm carries an enclosing `mut`; the other arm
//! reads the value before the guard (each arm is lowered from the scope
//! before it; the name is unreadable only after the guard, LD9).
//! `*_shadow`: a `mut` an arm (or a block run once in it) declares is its
//! own — rebinding it is no write to the enclosing one (the guard merges
//! only what its arms wrote to names around it, drift-map D8.2). `exit_arm_*`: a loop's exit arm ending in a statement
//! guard runs once after the loop (D4, `defer_exit_arm`), an untaken arm's
//! division included.

use super::ProbeEnd;

/// `(name, source, output, end)`, as [`super::effect_probes`].
pub fn scope_probes() -> Vec<(&'static str, &'static str, &'static str, ProbeEnd)> {
    vec![
        (
            "sibling_reads_before_loop",
            r#"fn f(c: bool) {
    mut k: i32 <- 0;
    c -> {
        -true-> {
            loop {
                (k < 3) -> {
                    -true-> {
                        k + 1 -> k;
                        -> loop;
                    }
                    -false-> k -> r;
                }
            }
            r -> println;
        }
        -false-> {
            k -> println;
        }
    }
}

fn main() {
    true -> f;
    false -> f;
}
"#,
            "3\n0\n",
            ProbeEnd::Done,
        ),
        (
            "sibling_reads_before_loop_value",
            r#"fn f(c: bool) -> i32 {
    mut k: i32 <- 0;
    c -> {
        -true-> {
            loop {
                (k < 3) -> {
                    -true-> {
                        k + 1 -> k;
                        -> loop;
                    }
                    -false-> k -> r;
                }
            }
            r
        }
        -false-> k;
    }
}

fn main() {
    true -> f -> println;
    false -> f -> println;
}
"#,
            "3\n0\n",
            ProbeEnd::Done,
        ),
        (
            "arm_local_shadow",
            r#"fn f(c: bool) {
    mut k: i32 <- 10;
    c -> {
        -true-> {
            mut k: i32 <- 1;
            k + 1 -> k;
            k -> println;
        }
        -false-> {
            "f" -> println;
        }
    }
    k -> println;
}

fn main() {
    true -> f;
    false -> f;
}
"#,
            "2\n10\nf\n10\n",
            ProbeEnd::Done,
        ),
        (
            "once_local_shadow",
            r#"fn f(c: bool) {
    mut j: i32 <- 10;
    c -> {
        -true-> {
            :once {
                mut j: i32 <- 1;
                j + 1 -> j;
                j -> println;
            }
            :twice {
                3 -> mut j;
                j * 2 -> j;
                j -> println;
            }
            j -> println;
        }
        -false-> {
            "f" -> println;
        }
    }
    j -> println;
}

fn main() {
    true -> f;
    false -> f;
}
"#,
            "2\n6\n10\n10\nf\n10\n",
            ProbeEnd::Done,
        ),
        (
            "exit_arm_statement_guard",
            r#"fn main() {
    mut n: i32 <- 3;
    loop {
        (n > 0) -> {
            -true-> {
                n -> println;
                n - 1 -> n;
                -> loop;
            }
            -false-> {
                (n == 0) -> {
                    -true-> {
                        "zero" -> println;
                    }
                    -false-> {
                        "nz" -> println;
                    }
                }
            }
        }
    }
}
"#,
            "3\n2\n1\nzero\n",
            ProbeEnd::Done,
        ),
        (
            "exit_arm_one_pole_after_effect",
            r#"fn main() {
    mut n: i32 <- 3;
    loop {
        (n > 0) -> {
            -true-> {
                n -> println;
                n - 1 -> n;
                -> loop;
            }
            -false-> {
                "end" -> println;
                (n == 0) -> {
                    -true-> {
                        "zero" -> println;
                    }
                }
            }
        }
    }
    "after" -> println;
}
"#,
            "3\n2\n1\nend\nzero\nafter\n",
            ProbeEnd::Done,
        ),
        (
            "exit_arm_statement_guard_partial",
            r#"fn f(m: i32) {
    mut n: i32 <- m;
    loop {
        (n > 0) -> {
            -true-> {
                n - 1 -> n;
                -> loop;
            }
            -false-> (n == 0) -> {
                -true-> {
                    "zero" -> println;
                }
                -false-> {
                    10 / n -> q;
                    q -> println;
                }
            }
        }
    }
}

fn main() {
    2 -> f;
    (0 - 2) -> f;
    "end" -> println;
}
"#,
            "zero\n-5\nend\n",
            ProbeEnd::Done,
        ),
    ]
}
