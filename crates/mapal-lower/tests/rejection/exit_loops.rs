//! A loop ending a loop's exit arm, and the token through loops run one
//! after another: the arm runs once, after its loop (`defer_exit_arm`), so a
//! loop ending it runs after that loop too — in sequence, not nested — its
//! exit binding or return the arm's (review cases r1–r6, ADR-0052 D5); a
//! loop that threads no token returns from an effectful fn after its exit; a
//! loop run after a printing one keeps its own exits (the seal's token rule).
//! Values against hand-computed ones and the sequential twin.

use super::*;

fn run(src: &str) -> String {
    mapal_interp::run(&lower_ok(src), 10_000_000).output
}

/// Review case r2: a labeled loop in the exit arm binds the value read after.
const EXIT_LOOP_BIND: &str = r#"fn main() {
    mut i: i32 <- 0;
    mut j: i32 <- 0;
    mut s: i32 <- 0;
    :a {
        (i < 3) -> {
            -true-> {
                s + i -> s;
                i + 1 -> i;
                -> :a;
            }
            -false-> {
                0 -> j;
                :b {
                    (j < 3) -> {
                        -true-> {
                            s * 2 -> s;
                            j + 1 -> j;
                            -> :b;
                        }
                        -false-> s -> d;
                    }
                }
            }
        }
    }
    d -> println;
}
"#;

/// Review case r7: the same as two loops in sequence.
const SEQUENTIAL: &str = r#"fn main() {
    mut i: i32 <- 0;
    mut j: i32 <- 0;
    mut s: i32 <- 0;
    :a {
        (i < 3) -> {
            -true-> {
                s + i -> s;
                i + 1 -> i;
                -> :a;
            }
            -false-> s -> s1;
        }
    }
    mut t: i32 <- s1;
    :b {
        (j < 3) -> {
            -true-> {
                t * 2 -> t;
                j + 1 -> j;
                -> :b;
            }
            -false-> t -> d;
        }
    }
    d -> println;
}
"#;

/// Review case r1: the exit arm's loop returns (called with 3 and 0).
const EXIT_LOOP_RET: &str = r#"fn f(n: i32) -> i32 {
    mut i: i32 <- 0;
    mut j: i32 <- 0;
    mut s: i32 <- 0;
    :a {
        (i < n) -> {
            -true-> {
                s + i -> s;
                i + 1 -> i;
                -> :a;
            }
            -false-> {
                0 -> j;
                :b {
                    (j < 3) -> {
                        -true-> {
                            s * 2 -> s;
                            j + 1 -> j;
                            -> :b;
                        }
                        -false-> s -> ret;
                    }
                }
            }
        }
    }
}

fn main() {
    3 -> f -> println;
    0 -> f -> println;
}
"#;

/// Review case r5: keyword loops both.
const KEYWORD_KEYWORD: &str = r#"fn f(n: i32) -> i32 {
    mut i: i32 <- 0;
    mut j: i32 <- 0;
    mut s: i32 <- 1;
    loop {
        (i < n) -> {
            -true-> {
                s + i -> s;
                i + 1 -> i;
                -> loop;
            }
            -false-> {
                0 -> j;
                loop {
                    (j < 2) -> {
                        -true-> {
                            s * 3 -> s;
                            j + 1 -> j;
                            -> loop;
                        }
                        -false-> s + 1 -> ret;
                    }
                }
            }
        }
    }
}

fn main() {
    2 -> f -> println;
}
"#;

/// A printing loop whose exit arm prints, then runs a printing loop that
/// returns: the token runs through both, in order.
const EFFECTFUL: &str = r#"fn f(n: i32) -> i32 {
    mut i: i32 <- 0;
    mut j: i32 <- 0;
    mut s: i32 <- 0;
    :a {
        (i < n) -> {
            -true-> {
                i -> println;
                s + i -> s;
                i + 1 -> i;
                -> :a;
            }
            -false-> {
                100 -> println;
                0 -> j;
                :b {
                    (j < 2) -> {
                        -true-> {
                            j + 200 -> println;
                            s * 2 -> s;
                            j + 1 -> j;
                            -> :b;
                        }
                        -false-> s -> ret;
                    }
                }
            }
        }
    }
}

fn main() {
    3 -> f -> println;
}
"#;

/// An exit arm ending in a loop whose own exit arm ends in a loop.
const CHAIN_OF_THREE: &str = r#"fn main() {
    mut i: i32 <- 0;
    mut j: i32 <- 0;
    mut k: i32 <- 0;
    mut s: i32 <- 1;
    loop {
        (i < 2) -> {
            -true-> {
                s + i -> s;
                i + 1 -> i;
                -> loop;
            }
            -false-> {
                0 -> j;
                :b {
                    (j < 2) -> {
                        -true-> {
                            s * 3 -> s;
                            j + 1 -> j;
                            -> :b;
                        }
                        -false-> {
                            0 -> k;
                            :c {
                                (k < 2) -> {
                                    -true-> {
                                        s + 5 -> s;
                                        k + 1 -> k;
                                        -> :c;
                                    }
                                    -false-> s -> d;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    d -> println;
}
"#;

/// An exit arm ending in a block run once that prints and returns.
const ONCE_RET: &str = r#"fn f(n: i32) -> i32 {
    mut i: i32 <- 0;
    mut s: i32 <- 1;
    loop {
        (i < n) -> {
            -true-> {
                s + i -> s;
                i + 1 -> i;
                -> loop;
            }
            -false-> {
                :w {
                    s -> println;
                    s * 2 -> ret;
                }
            }
        }
    }
}

fn main() {
    3 -> f -> println;
}
"#;

/// A printing loop whose exit arm ends in a pure loop that returns.
const PRINT_THEN_PURE_RET: &str = r#"fn nest() -> i32 {
    mut acc: i32 <- 1;
    mut c0: i32 <- 0;
    mut z: i32 <- 0;
    loop {
        (c0 < 2) -> {
            -false-> {
                0 -> z;
                :tail {
                    (z < 2) -> {
                        -true-> {
                            acc * 7 + z -> acc;
                            z + 1 -> z;
                            -> :tail;
                        }
                        -false-> acc -> ret;
                    }
                }
            }
            -true-> {
                acc + c0 -> acc;
                acc -> println;
                c0 + 1 -> c0;
                -> loop;
            }
        }
    }
}

fn main() {
    () -> nest -> println;
}
"#;

/// A printing loop, then a pure loop over its exit value (in sequence).
const PRINT_THEN_PURE: &str = r#"fn nest() -> i32 {
    mut acc: i32 <- 1;
    mut c0: i32 <- 0;
    mut z: i32 <- 0;
    loop {
        (c0 < 2) -> {
            -false-> acc -> a1;
            -true-> {
                acc + c0 -> acc;
                acc -> println;
                c0 + 1 -> c0;
                -> loop;
            }
        }
    }
    mut b: i32 <- a1;
    loop {
        (z < 2) -> {
            -true-> {
                b * 7 + z -> b;
                z + 1 -> z;
                -> loop;
            }
            -false-> b -> d;
        }
    }
    d -> ret;
}

fn main() {
    () -> nest -> println;
}
"#;

/// A pure loop returning from an effectful fn.
const PURE_RET_IN_EFFECTFUL: &str = r#"fn f() -> i32 {
    1 -> println;
    mut i: i32 <- 0;
    loop {
        (i < 3) -> {
            -true-> {
                i + 1 -> i;
                -> loop;
            }
            -false-> i -> ret;
        }
    }
}

fn main() {
    () -> f -> println;
}
"#;

#[test]
fn a_loop_ending_an_exit_arm_runs_after_its_loop() {
    assert_eq!(run(EXIT_LOOP_BIND), "24\n");
    assert_eq!(run(EXIT_LOOP_BIND), run(SEQUENTIAL));
    assert_eq!(run(EXIT_LOOP_RET), "24\n0\n");
    assert_eq!(run(KEYWORD_KEYWORD), "19\n");
    assert_eq!(run(EFFECTFUL), "0\n1\n2\n100\n200\n201\n12\n");
    assert_eq!(run(CHAIN_OF_THREE), "28\n");
    assert_eq!(run(ONCE_RET), "4\n8\n");
}

#[test]
fn a_binding_in_a_block_run_once_stays_in_it() {
    // The exit arm's trailing block runs once after the loop; the loop in it
    // binds `d` in the block, which ends there.
    let src = r#"fn main() {
    mut i: i32 <- 0;
    mut j: i32 <- 0;
    mut s: i32 <- 1;
    loop {
        (i < 2) -> {
            -true-> {
                s + i -> s;
                i + 1 -> i;
                -> loop;
            }
            -false-> {
                0 -> j;
                :w {
                    :b {
                        (j < 2) -> {
                            -true-> {
                                s * 3 -> s;
                                j + 1 -> j;
                                -> :b;
                            }
                            -false-> s -> d;
                        }
                    }
                }
            }
        }
    }
    d -> println;
}
"#;
    assert_rejects(src, "L1101");
}

#[test]
fn the_token_runs_through_loops_one_after_another() {
    assert_eq!(run(PRINT_THEN_PURE_RET), "1\n2\n99\n");
    assert_eq!(run(PRINT_THEN_PURE), "1\n2\n99\n");
    assert_eq!(run(PURE_RET_IN_EFFECTFUL), "1\n3\n");
}

/// The lowering diagnostics of `src` (parse-clean), as (code, message).
fn diags_of(src: &str) -> Vec<(String, String)> {
    let po = mapal_syntax::parse(src);
    assert!(po.diagnostics.is_empty(), "{:?}", po.diagnostics);
    match mapal_lower::lower(src, &po.program) {
        Ok(_) => Vec::new(),
        Err(ds) => ds
            .iter()
            .map(|d| (d.code.0.to_string(), d.message.clone()))
            .collect(),
    }
}

#[test]
fn a_guard_inside_a_block_run_once_is_no_leaving_arm() {
    // Review case p5: the guard holding `-> :a` stands in `:b`, a block run
    // once — the arrow back is a statement there (drift-map D8.4; before,
    // L1409), and the guard is no routing guard: what its other arm binds
    // is the arm's own (L1101 after the block).
    let ds = diags_of(
        r#"fn main() {
    mut i: i32 <- 0;
    :a {
        :b {
            (i < 2) -> {
                -true-> {
                    i + 1 -> i;
                    -> :a;
                }
                -false-> i -> d;
            }
        }
    }
    d -> println;
}
"#,
    );
    assert_eq!(ds[0].0, "L1101", "{ds:?}");
    assert!(ds[0].1.contains("`d`"), "{ds:?}");
    // Reading the `mut` after the block gives its final value (D8.5).
    lower_ok(
        "fn main() {\n mut i: i32 <- 0;\n :a {\n :b {\n (i < 2) -true-> {\n i + 1 -> i;\n -> :a;\n }\n }\n }\n i -> println;\n}\n",
    );
}

#[test]
fn an_inner_loop_sharing_a_mut_is_said_as_it_is() {
    // `j` is reset before every use: the outer loop does not carry it (ADR-0052
    // D5), it assigns it — the nested keyword loop shares it.
    let src = r#"fn f(n: i32) -> i32 {
    mut i: i32 <- 0;
    mut j: i32 <- 0;
    loop {
        (i < n) -> {
            -true-> {
                0 -> j;
                loop {
                    (j < 2) -> {
                        -true-> {
                            j + 1 -> j;
                            -> loop;
                        }
                        -false-> j -> ret;
                    }
                }
                i + 1 -> i;
                -> loop;
            }
            -false-> i -> ret;
        }
    }
}

fn main() {
    2 -> f -> println;
}
"#;
    let ds = diags_of(src);
    assert_eq!(ds[0].0, "L1504", "{ds:?}");
    assert!(
        ds[0].1.contains("which its enclosing loop also assigns"),
        "{ds:?}"
    );
    assert!(!ds[0].1.contains("carried"), "{ds:?}");
}
