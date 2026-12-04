//! String-literal guard arms and labeled blocks / jumps (ADR-0012): both sides
//! of each boundary — the forms that lower, and the L-codes the ones that do
//! not draw (L1402 / L1401 / L1403 / L1406 for string arms; L1505 / L1506 /
//! L1304 / L1409 / L1405 / L1502 / L1504 for labels). The arrow back is a
//! statement (drift-map D8.4): `guide_forms.rs` holds its boundaries. Values:
//! `mapal-rewrite`'s `testgen_labels` and the backend's `labels_strings`.

use super::*;

fn main_with(body: &str) -> String {
    format!("fn main() {{\n{body}\n}}\n")
}

// --- string guard arms --------------------------------------------------------

#[test]
fn string_arms_lower() {
    lower_ok(&main_with(
        "\"a\" -> s; s -> { -\"a\"-> 10; -\"\"-> 11; -\"x->y\\t\\\"\"-> 12; -_-> 20; } -> r; \
         r -> println;",
    ));
    // String equality outside a guard: the same IR equality.
    lower_ok(&main_with(
        "\"a\" -> s; (s == \"b\") -> println; (s != \"b\") -> println;",
    ));
}

#[test]
fn string_arm_duplicates_compare_by_value() {
    // The same literal twice, and two spellings of one value (`\t` / a tab).
    assert_rejects(
        &main_with("\"a\" -> s; s -> { -\"a\"-> 1; -\"a\"-> 2; -_-> 3; } -> r; r -> println;"),
        "L1402",
    );
    assert_rejects(
        &main_with("\"a\" -> s; s -> { -\"\\t\"-> 1; -\"\t\"-> 2; -_-> 3; } -> r; r -> println;"),
        "L1402",
    );
    assert_rejects(
        &main_with("\"a\" -> s; s -> { -\"a\"-> 1; -_-> 2; -_-> 3; } -> r; r -> println;"),
        "L1402",
    );
}

#[test]
fn string_match_needs_a_default() {
    assert_rejects(
        &main_with("\"a\" -> s; s -> { -\"a\"-> 1; -\"b\"-> 2; } -> r; r -> println;"),
        "L1401",
    );
}

#[test]
fn string_arms_match_strings_only() {
    // On an integer or a bool scrutinee; mixed with integer or bool arms.
    assert_rejects(
        &main_with("3 -> s; s -> { -\"a\"-> 1; -_-> 2; } -> r; r -> println;"),
        "L1406",
    );
    assert_rejects(
        &main_with("true -> s; s -> { -\"a\"-> 1; -_-> 2; } -> r; r -> println;"),
        "L1406",
    );
    assert_rejects(
        &main_with("\"a\" -> s; s -> { -\"a\"-> 1; -3-> 2; -_-> 3; } -> r; r -> println;"),
        "L1403",
    );
    assert_rejects(
        &main_with("true -> s; s -> { -true-> 1; -\"a\"-> 2; } -> r; r -> println;"),
        "L1403",
    );
    // An integer match on a string.
    assert_rejects(
        &main_with("\"a\" -> s; s -> { -1-> 1; -_-> 2; } -> r; r -> println;"),
        "L1406",
    );
}

#[test]
fn a_string_arm_may_hold_the_arrow_back() {
    // A string (or integer) arm is no routing arm — a loop's routing guard
    // routes on a bool — so the other arm is no leaving arm: it cannot
    // return (L1405; before, L1409 named the routing).
    let src = "fn f() -> i32 {\n mut k: i32 <- 0;\n \"a\" -> s;\n loop {\n s -> {\n \
               -\"a\"-> { k + 1 -> k; -> loop; }\n -_-> k -> ret;\n }\n }\n}\nfn main() {}\n";
    assert_rejects(src, "L1405");
    // With the result read after the loop it is a loop (drift-map D8.4 /
    // D8.5): the arrow back sets the block's flag.
    let src = "fn main() {\n mut k: i32 <- 0;\n loop {\n k -> {\n -0-> { k + 1 -> k; -> loop; }\n \
               -1-> { k + 2 -> k; -> loop; }\n -_-> { k -> println; }\n }\n }\n k -> println;\n}\n";
    assert_eq!(lower_and_run(src), "3\n3\n");
}

#[test]
fn string_values_stay_literals() {
    // An arm yielding a string is a string outside `print` (I9s).
    assert_rejects(
        &main_with("\"a\" -> s; s -> { -\"a\"-> \"x\"; -_-> \"y\"; } -> r; r -> println;"),
        "L1206",
    );
}

// --- labeled blocks and jumps -----------------------------------------------------

const COUNT: &str = "fn count() -> i32 {
    mut k: i32 <- 0;
    :outer {
        (k < 3) -> {
            -true-> {
                k + 1 -> k;
                -> :outer;
            }
            -false-> k -> ret;
        }
    }
}
fn main() {
    () -> count -> println;
}
";

#[test]
fn labeled_loop_with_mut_state_and_ret_lowers() {
    let ir = lower_ok(COUNT);
    // One canonical loop, as `loop` gives.
    let loops: usize = ir.funcs().map(|(f, _)| ir.loop_structure(f).len()).sum();
    assert_eq!(loops, 1);
}

/// A two-level nest; the inner loop exits with `-> :rows`.
const NEST: &str = "fn grid(n: i32) -> i32 {
    mut i: i32 <- 0;
    mut j: i32 <- 0;
    mut acc: i32 <- 0;
    :rows {
        (i < n) -> {
            -true-> {
                0 -> j;
                :cols {
                    (j < n) -> {
                        -true-> {
                            acc + i * j -> acc;
                            j + 1 -> j;
                            -> :cols;
                        }
                        -false-> {
                            i + 1 -> i;
                            -> :rows;
                        }
                    }
                }
            }
            -false-> acc -> ret;
        }
    }
}
fn main() {
    4 -> grid -> println;
}
";

#[test]
fn nested_jump_to_the_outer_label_outlines_the_inner_loop() {
    let ir = lower_ok(NEST);
    // `grid`, `main` and the inner loop's own function; every loop canonical.
    let names: Vec<&str> = ir.funcs().map(|(_, d)| d.name.as_str()).collect();
    assert_eq!(names.len(), 3, "{names:?}");
    assert!(names.contains(&"grid:cols"), "{names:?}");
    for (f, _) in ir.funcs() {
        for scc in ir.loop_structure(f) {
            assert_eq!(scc.merges.len(), 1);
            assert!(ir.loop_plan(f, scc.merges[0]).is_some());
        }
    }
}

#[test]
fn labeled_block_without_a_jump_runs_once() {
    let ir = lower_ok(
        "fn f(x: i32) -> i32 {\n mut y: i32 <- x;\n :step {\n y * 2 -> t;\n t + 1 -> y;\n }\n \
         y -> ret;\n}\nfn main() {\n 5 -> f -> println;\n}\n",
    );
    let loops: usize = ir.funcs().map(|(f, _)| ir.loop_structure(f).len()).sum();
    assert_eq!(loops, 0, "a block no jump targets is no loop");
}

#[test]
fn sibling_blocks_may_share_a_label() {
    lower_ok(
        "fn f() -> i32 {\n mut k: i32 <- 0;\n :x {\n k + 1 -> k;\n }\n :x {\n k * 3 -> k;\n }\n \
         k -> ret;\n}\nfn main() {\n () -> f -> println;\n}\n",
    );
}

#[test]
fn unknown_label_and_jump_outside_its_block_are_l1505() {
    assert_rejects(&COUNT.replace("-> :outer;", "-> :nope;"), "L1505");
    // `:a` exists, but the jump is not inside it.
    let src = "fn f() -> i32 {\n mut k: i32 <- 0;\n :a {\n k + 1 -> k;\n }\n :b {\n (k < 3) -> {\n \
               -true-> { k + 1 -> k; -> :a; }\n -false-> k -> ret;\n }\n }\n}\nfn main() {}\n";
    assert_rejects(src, "L1505");
    // `-> loop` jumps to a keyword loop; a labeled block is not one.
    assert_rejects(&COUNT.replace("-> :outer;", "-> loop;"), "L1505");
    // A map body is its own function: no label outside reaches in.
    let src = "fn f() -> i32 {\n mut k: i32 <- 0;\n :o {\n (k < 3) -> {\n -true-> {\n \
               [1, 2] -> map { x -> x -> :o } -> q;\n k + 1 -> k;\n -> :o;\n }\n \
               -false-> k -> ret;\n }\n }\n}\nfn main() {}\n";
    assert_rejects(src, "L1505");
}

#[test]
fn an_enclosing_label_may_not_be_shadowed() {
    assert_rejects(
        &COUNT.replace(
            "k + 1 -> k;\n                -> :outer;",
            ":outer {\n k + 1 -> k;\n -> :outer;\n }",
        ),
        "L1506",
    );
}

#[test]
fn the_arrow_back_is_a_statement() {
    // Drift-map D8.4. Before the arm's other steps: they still run.
    let moved = COUNT.replace(
        "k + 1 -> k;\n                -> :outer;",
        "-> :outer;\n k + 1 -> k;",
    );
    assert_eq!(lower_and_run(&moved), lower_and_run(COUNT));
    // Twice in one arm means once.
    let twice = COUNT.replace(
        "k + 1 -> k;\n                -> :outer;",
        "k + 1 -> k;\n -> :outer;\n k + 2 -> k;\n -> :outer;",
    );
    assert_eq!(lower_and_run(&twice), "3\n");
    // Outside every guard arm it is reached on every trip: L1304.
    let src = "fn f() -> i32 {\n mut k: i32 <- 0;\n :o {\n k + 1 -> k;\n -> :o;\n }\n k -> ret;\n}\n\
               fn main() {}\n";
    let ds = diags_of(src);
    assert_eq!(ds[0].0, "L1304", "{ds:?}");
    assert!(ds[0].1.contains("reached on every trip"), "{ds:?}");
    // An inner loop leaving with `-> :rows`, before the arm's other steps:
    // `:rows` then has two arrows, so its last guard is no routing guard and
    // its other arm cannot return (L1405) …
    let nest = |end: &str| {
        format!(
            "fn f(n: i32) -> i32 {{
    mut i: i32 <- 0;
    mut j: i32 <- 0;
    :rows {{
        (i < n) -> {{
            -true-> {{
                0 -> j;
                :cols {{
                    (j < n) -> {{
                        -true-> {{
                            j + 1 -> j;
                            -> :cols;
                        }}
                        -false-> -> :rows;
                    }}
                }}
                i + 1 -> i;
                -> :rows;
            }}
            {end}
        }}
    }}
    i * 10 + j
}}
fn main() {{
    3 -> f -> println;
}}
"
        )
    };
    assert_rejects(&nest("-false-> i -> ret;"), "L1405");
    // … and with the result read after the loop it runs: every arrow says
    // "another trip of `:rows`", once a trip.
    assert_eq!(lower_and_run(&nest("")), "33\n");
}

#[test]
fn a_labeled_loop_needs_state() {
    assert_rejects(
        "fn f(n: i32) -> i32 {\n mut k: i32 <- 0;\n :o {\n (n < 3) -> {\n -true-> -> :o;\n \
         -false-> k -> ret;\n }\n }\n}\nfn main() {}\n",
        "L1502",
    );
}

#[test]
fn a_ret_inside_a_loop_exiting_to_an_outer_label_is_l1504() {
    // A loop inside the inner one returns from `grid`: the inner loop's own
    // function cannot.
    let src = NEST.replace(
        "acc + i * j -> acc;",
        "acc + i * j -> acc;\n mut t: i32 <- 0;\n loop {\n (t < 2) -> {\n \
         -true-> { t + 1 -> t; -> loop; }\n -false-> acc -> ret;\n }\n }",
    );
    assert_rejects(&src, "L1504");
}

#[test]
fn sibling_loops_outlined_from_one_function_get_distinct_names() {
    // Two nests in one function, each inner loop labeled `:cols`.
    let src = "fn twice(n: i32) -> i32 {
    mut i: i32 <- 0;
    mut j: i32 <- 0;
    mut acc: i32 <- 0;
    :rows {
        (i < n) -> {
            -true-> {
                0 -> j;
                :cols {
                    (j < n) -> {
                        -true-> {
                            acc + j -> acc;
                            j + 1 -> j;
                            -> :cols;
                        }
                        -false-> {
                            i + 1 -> i;
                            -> :rows;
                        }
                    }
                }
            }
            -false-> acc -> first;
        }
    }
    mut k: i32 <- 0;
    mut l: i32 <- 0;
    mut total: i32 <- first;
    :rows {
        (k < n) -> {
            -true-> {
                0 -> l;
                :cols {
                    (l < n) -> {
                        -true-> {
                            total + l -> total;
                            l + 1 -> l;
                            -> :cols;
                        }
                        -false-> {
                            k + 1 -> k;
                            -> :rows;
                        }
                    }
                }
            }
            -false-> total -> ret;
        }
    }
}
fn main() {
    3 -> twice -> println;
}
";
    let ir = lower_ok(src);
    let names: Vec<&str> = ir.funcs().map(|(_, d)| d.name.as_str()).collect();
    assert_eq!(names.len(), 4, "{names:?}");
    assert!(names.contains(&"twice:cols"), "{names:?}");
    assert!(
        names.iter().any(|n| n.starts_with("twice:cols@")),
        "{names:?}"
    );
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

/// [`NEST`] with its result read after the loops (drift-map D8.5) instead of
/// returned by a leaving arm.
fn nest_after() -> String {
    NEST.replace("            -false-> acc -> ret;\n", "")
        .replace("    }\n}\nfn main()", "    }\n    acc\n}\nfn main()")
}

#[test]
fn an_arrow_back_in_a_nested_guard_continues_its_block() {
    // `-> :rows` from a guard inside `:cols`'s continuing arm (drift-map
    // D8.4; before, L1409 "routes no loop"): `:rows` has another trip when it
    // is reached. With a leaving arm that returns, `:rows`'s last guard is no
    // routing guard, and that arm cannot return (L1405).
    let early = |src: &str| {
        let out = src.replace(
            "acc + i * j -> acc;\n                            j + 1 -> j;\n                            \
             -> :cols;",
            "(i * j == 6) -> {\n -true-> { i + 1 -> i; -> :rows; }\n \
             -false-> { acc + 1 -> acc; j + 1 -> j; -> :cols; }\n }",
        );
        assert_ne!(out, src);
        out
    };
    let ds = diags_of(&early(NEST));
    assert_eq!(ds[0].0, "L1405", "{ds:?}");
    // Rows 0, 1: four columns each (8); row 2 counts columns 0..2 and leaves
    // at column 3 (2 * 3 == 6); row 3 counts columns 0, 1 and leaves at
    // column 2 (3 * 2 == 6): 8 + 3 + 2.
    assert_eq!(lower_and_run(&early(&nest_after())), "13\n");
}

#[test]
fn a_block_nothing_jumps_to_runs_once() {
    // `:cols` has no arrow back to it: it runs once. Its guard's arrow to
    // `:rows` is a statement of `:rows` (before: L1409).
    let once = |src: &str| {
        let out = src.replace(
            "j + 1 -> j;\n                            -> :cols;",
            "j + 1 -> j;",
        );
        assert_ne!(out, src);
        out
    };
    let ds = diags_of(&once(NEST));
    assert_eq!(ds[0].0, "L1405", "{ds:?}");
    // Each row adds `i * 0` and advances: acc stays 0.
    assert_eq!(lower_and_run(&once(&nest_after())), "0\n");
}

#[test]
fn a_jump_chained_onto_a_step_is_l1304() {
    // `j -> :cols;`: the arrow back carries no value — a step of its own.
    let src = NEST.replace(
        "j + 1 -> j;\n                            -> :cols;",
        "j + 1 -> j -> :cols;",
    );
    assert_ne!(src, NEST);
    let ds = diags_of(&src);
    assert_eq!(ds[0].0, "L1304", "{ds:?}");
    assert!(ds[0].1.contains("a step of its own"), "{ds:?}");
}

#[test]
fn an_arrow_back_after_a_guards_brace_is_the_next_step() {
    // `… } -> :cols;` (no `;` after the guard): the arrow carries no value,
    // so it is never chained onto the guard — it is the arm's next step.
    // Each row: j = 1, 2, 3, 4 add 2, 1, 2, 2.
    let src = NEST.replace(
        "acc + i * j -> acc;\n                            j + 1 -> j;\n                            \
         -> :cols;",
        "j + 1 -> j;\n (j == 2) -> {\n -true-> acc + 1 -> acc;\n \
         -false-> acc + 2 -> acc;\n } -> :cols;",
    );
    assert_ne!(src, NEST);
    assert_eq!(lower_and_run(&src), "28\n");
}

#[test]
fn loops_in_the_arms_of_a_guard_continue_the_outer_block() {
    // Two inner loops in the arms of a guard, each leaving with `-> :rows`
    // (drift-map D8.4; before, L1304: neither ended a routing arm). With a
    // leaving arm that returns, `:rows`'s last guard routes nothing (L1405).
    let inner = |n: u32| {
        format!(
            ":cols {{\n (j < {n}) -> {{\n -true-> {{ acc + 1 -> acc; j + 1 -> j; -> :cols; }}\n \
             -false-> {{ i + 1 -> i; -> :rows; }}\n }}\n }}"
        )
    };
    let src = |leave: &str, after: &str| {
        format!(
            "fn f() -> i32 {{
    mut i: i32 <- 0;
    mut j: i32 <- 0;
    mut acc: i32 <- 0;
    :rows {{
        (i < 4) -> {{
            -true-> {{
                0 -> j;
                (i % 2 == 0) -> {{
                    -true-> {{ {} }}
                    -false-> {{ {} }}
                }}
            }}
            {leave}
        }}
    }}
    {after}
}}
fn main() {{ () -> f -> println; }}
",
            inner(2),
            inner(3)
        )
    };
    let ds = diags_of(&src("-false-> acc -> ret;", ""));
    assert_eq!(ds[0].0, "L1405", "{ds:?}");
    assert_eq!(lower_and_run(&src("", "acc")), "10\n");
}

#[test]
fn swapped_routing_arms_lower_in_a_nest() {
    // The exit on `-true->` (`j >= n`), the jump back on `-false->`, two
    // muts through the call: the inner loop stays canonical.
    let src = NEST.replace("(j < n) -> {", "(j >= n) -> {").replace(
        "-true-> {\n                            acc + i * j -> acc;",
        "-false-> {\n                            acc + i * j -> acc;",
    );
    let src = src.replace(
        "                        -false-> {\n                            i + 1 -> i;",
        "                        -true-> {\n                            i + 1 -> i;",
    );
    assert!(
        src.contains("-true-> {\n                            i + 1"),
        "{src}"
    );
    let ir = lower_ok(&src);
    for (f, _) in ir.funcs() {
        for scc in ir.loop_structure(f) {
            assert!(ir.loop_plan(f, scc.merges[0]).is_some(), "{src}");
        }
    }
    let rr = mapal_interp::run(&ir, 10_000_000);
    assert_eq!(rr.output, lower_and_run(NEST), "{src}");
}

fn lower_and_run(src: &str) -> String {
    mapal_interp::run(&lower_ok(src), 10_000_000).output
}

/// Review case tok8: a two-level nest whose inner loop prints its counter and
/// reads only call-site constants (the counter's reset, the bound): the
/// outlined call takes the bare token, which the loop fork admits.
const BARE_TOKEN_NEST: &str = "fn f(n: i32) -> i32 {
    mut i: i32 <- 0;
    mut j: i32 <- 0;
    :rows {
        (i < n) -> {
            -true-> {
                0 -> j;
                :cols {
                    j -> println;
                    (j < 2) -> {
                        -true-> {
                            j + 1 -> j;
                            -> :cols;
                        }
                        -false-> {
                            i + 1 -> i;
                            -> :rows;
                        }
                    }
                }
            }
            -false-> i -> ret;
        }
    }
}

fn main() {
    2 -> f -> println;
}
";

/// Its helper twin (review case tok14).
const BARE_TOKEN_HELPER: &str = "fn cols() {
    mut j: i32 <- 0;
    loop {
        j -> println;
        (j < 2) -> {
            -true-> {
                j + 1 -> j;
                -> loop;
            }
            -false-> 0 -> done;
        }
    }
}

fn f(n: i32) -> i32 {
    mut i: i32 <- 0;
    :rows {
        (i < n) -> {
            -true-> {
                () -> cols;
                i + 1 -> i;
                -> :rows;
            }
            -false-> i -> ret;
        }
    }
}

fn main() {
    2 -> f -> println;
}
";

#[test]
fn an_effectful_loop_reading_only_constants_lowers() {
    assert_eq!(lower_and_run(BARE_TOKEN_NEST), "0\n1\n2\n0\n1\n2\n2\n");
    assert_eq!(
        lower_and_run(BARE_TOKEN_HELPER),
        lower_and_run(BARE_TOKEN_NEST)
    );
    // Review case tok18: a keyword loop calling a zero-argument effectful fn.
    let src = "fn p() {\n 7 -> println;\n}\nfn f(n: i32) -> i32 {\n mut i: i32 <- 0;\n loop {\n \
               (i < n) -> {\n -true-> {\n () -> p;\n i + 1 -> i;\n -> loop;\n }\n \
               -false-> i -> ret;\n }\n }\n}\nfn main() {\n 2 -> f -> println;\n}\n";
    assert_eq!(lower_and_run(src), "7\n7\n2\n");
}

#[test]
fn steps_after_the_arrow_back_still_run() {
    // The inner loop's leaving arm holds `-> :a` before its other step
    // (review case e05; before, L1304 "stands before"): both run.
    let src = "fn f() -> i32 {
    mut i: i32 <- 0;
    mut j: i32 <- 0;
    mut n: i32 <- 0;
    :a {
        (i < 3) -true-> {
            0 -> j;
            :b {
                (j < 3) -> {
                    -true-> {
                        j + 1 -> j;
                        n + 1 -> n;
                        -> :b;
                    }
                    -false-> {
                        -> :a;
                        i + 1 -> i;
                    }
                }
            }
        }
    }
    n * 10 + i
}
fn main() { () -> f -> println; }
";
    assert_eq!(lower_and_run(src), "93\n");
    // A one-level loop whose arrow precedes a print (review case e01).
    let src = "fn main() {\n mut k: i32 <- 0;\n :a {\n (k < 3) -> {\n -true-> {\n k + 1 -> k;\n \
               -> :a;\n k -> println;\n }\n -false-> k -> done;\n }\n }\n done -> println;\n}\n";
    assert_eq!(lower_and_run(src), "1\n2\n3\n3\n");
}

#[test]
fn a_phi_arm_error_in_a_block_run_once_says_it_runs_once() {
    // The inner loop returns (`-> ret`) and nothing jumps to `:rows`: it runs
    // once, its guard is in Phi position (review case r6). ADR-0053 step 3:
    // a loop in an arm is the arm's, so its `-> ret` is the first Phi-arm
    // error (L1405).
    let src = "fn f(n: i32) -> i32 {
    mut i: i32 <- 0;
    mut j: i32 <- 0;
    mut s: i32 <- 0;
    :rows {
        (i < n) -> {
            -true-> {
                0 -> j;
                :cols {
                    (j < 3) -> {
                        -true-> {
                            s + j -> s;
                            j + 1 -> j;
                            -> :cols;
                        }
                        -false-> s -> ret;
                    }
                }
            }
            -false-> s + 100 -> ret;
        }
    }
}
fn main() {}
";
    let ds = diags_of(src);
    assert_eq!(ds.len(), 1, "{ds:?}");
    assert_eq!(ds[0].0, "L1405", "{ds:?}");
    assert!(
        ds[0]
            .1
            .contains("(`:rows` runs once: no jump inside it targets it)"),
        "{ds:?}"
    );
}
