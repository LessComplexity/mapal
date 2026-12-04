//! ADR-0053 step 3: statement-guard probes — the ADR's test list (D1's
//! order rules, Q1's missing cases, partiality boundaries both sides, loops,
//! string and integer matches) with the oracle's output and end, shared by
//! the in-process walks (`mapal-rewrite` `effect_arms`) and the compiled
//! differential (`mapal-backend-llvm`). `loop_cone*`: an unused line in a
//! later loop of an acting arm reads a printing loop's result (the token
//! walk's cone enters that loop's body: the arm holds the loop whole —
//! before, `guard_structure` never ended and the interpreter read a route
//! before it was built).

// A probe that needs a condition the compiler cannot fold reads the clock and
// tests `t >= 0.0`, never `t > 0.0`: the first read can be exactly 0.0 (the
// oracle's and the runtime's clocks count from their own first use; seen on
// the macOS runner), and a probe's output must not depend on the clock's value.

mod scopes;

/// How a probe ends.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ProbeEnd {
    Done,
    Trap,
    ReadFailed,
    Diverged,
}

/// `(name, source, output, end)`: the output is everything printed before
/// the end, in order. The step's review probes (`scopes`) close the list.
pub fn effect_probes() -> Vec<(&'static str, &'static str, &'static str, ProbeEnd)> {
    let mut probes = vec![
        (
            "snippet1",
            r#"fn main() {
    5 -> v;
    (v > 0) -> {
        -true-> {
            1 -> println;
        }
        -false-> {
            0 -> println;
        }
    }
}
"#,
            "1\n",
            ProbeEnd::Done,
        ),
        (
            "snippet1_neg",
            r#"fn main() {
    -5 -> v;
    (v > 0) -> {
        -true-> {
            1 -> println;
        }
        -false-> {
            0 -> println;
        }
    }
}
"#,
            "0\n",
            ProbeEnd::Done,
        ),
        (
            "order",
            r#"fn show(c: i32) {
    "a" -> println;
    (c > 0) -> {
        -true-> {
            "b" -> println;
            "c" -> println;
        }
        -false-> {
            "d" -> println;
        }
    }
    "e" -> println;
}

fn main() {
    1 -> show;
    0 -> show;
}
"#,
            "a\nb\nc\ne\na\nd\ne\n",
            ProbeEnd::Done,
        ),
        (
            "scrutinee_call",
            r#"fn note(x: i32) -> bool {
    x -> println;
    x > 0
}

fn main() {
    5 -> note -> {
        -true-> {
            "pos" -> println;
        }
        -false-> {
            "neg" -> println;
        }
    }
        - 3 -> note -> {
            -true-> {
                "pos" -> println;
            }
            -false-> {
                "neg" -> println;
            }
        }
}
"#,
            "5\npos\n-3\nneg\n",
            ProbeEnd::Done,
        ),
        (
            "callee_in_arm",
            r#"fn log(x: i32) {
    "log" -> print;
    x -> println;
}

fn twice(x: i32) -> i32 {
    x -> println;
    x * 2
}

fn main() {
    () -> time -> t;
    (t >= 0.0) -> {
        -true-> {
            7 -> log;
            8 -> twice -> y;
            y -> println;
        }
        -false-> {
            9 -> log;
        }
    }
    "end" -> println;
}
"#,
            "log7\n8\n16\nend\n",
            ProbeEnd::Done,
        ),
        (
            "seq_in_arm",
            r#"fn main() {
    3 -> x;
    (x > 2) -> {
        -true-> {
            x -> seq {
                x -> println;
                x + 1 -> a;
                a -> println;
            }
        }
        -false-> {
            0 -> println;
        }
    }
}
"#,
            "3\n4\n",
            ProbeEnd::Done,
        ),
        (
            "nested_three_deep",
            r#"fn g(a: bool, b: bool, c: bool) {
    "[" -> print;
    a -> {
        -true-> {
            "a" -> print;
            b -> {
                -true-> {
                    "b" -> print;
                    c -> {
                        -true-> {
                            "c" -> print;
                        }
                        -false-> {
                            "C" -> print;
                        }
                    }
                    "b2" -> print;
                }
                -false-> {
                    "B" -> print;
                    c -> {
                        -true-> {
                            "c" -> print;
                        }
                    }
                }
            }
        }
        -false-> {
            "A" -> print;
            c -> {
                -false-> {
                    "nc" -> print;
                }
            }
        }
    }
    "]" -> println;
}

fn main() {
    (true, true, true) -> g;
    (true, true, false) -> g;
    (true, false, true) -> g;
    (true, false, false) -> g;
    (false, true, true) -> g;
    (false, true, false) -> g;
    (false, false, true) -> g;
    (false, false, false) -> g;
}
"#,
            "[abcb2]\n[abCb2]\n[aBc]\n[aB]\n[A]\n[Anc]\n[A]\n[Anc]\n",
            ProbeEnd::Done,
        ),
        (
            "value_match_five",
            r#"fn m(k: i32) {
    k -> {
        -1-> {
            "one" -> println;
        }
        -2-> {
            "two" -> println;
        }
        -3-> {
            "three" -> println;
        }
        -4-> {
            "four" -> println;
        }
        -5-> {
            "five" -> println;
        }
        -_-> {
            "other" -> println;
        }
    }
}

fn s(k: i32) {
    k -> {
        -2-> {
            "two" -> println;
        }
        -4-> {
            "four" -> println;
        }
    }
    "." -> println;
}

fn main() {
    1 -> m;
    3 -> m;
    5 -> m;
    9 -> m;
    2 -> s;
    3 -> s;
    4 -> s;
}
"#,
            "one\nthree\nfive\nother\ntwo\n.\n.\nfour\n.\n",
            ProbeEnd::Done,
        ),
        (
            "string_match",
            r#"fn main() {
    "y" -> name;
    name -> {
        -"x"-> {
            "is x" -> println;
        }
        -"y"-> {
            "is y" -> println;
        }
    }
    name -> {
        -"z"-> {
            "is z" -> println;
        }
    }
    "end" -> println;
}
"#,
            "is y\nend\n",
            ProbeEnd::Done,
        ),
        (
            "one_pole",
            r#"fn main() {
    () -> time -> t;
    (t >= 0.0) -> {
        -true-> {
            "yes" -> println;
        }
    }
    (t < 0.0) -> {
        -true-> {
            "no" -> println;
        }
    }
    (t < 0.0) -> {
        -_-> {
            "default" -> println;
        }
        -true-> {
            "neg" -> println;
        }
    }
}
"#,
            "yes\ndefault\n",
            ProbeEnd::Done,
        ),
        (
            "trap_untaken_then_taken",
            r#"fn main() {
    () -> time -> t;
    (t < 0.0) -> {
        -true-> 1;
        -false-> 0;
    } -> d;
    (d > 0) -> {
        -true-> {
            100 / d -> q;
            q -> println;
        }
        -false-> {
            "skip" -> println;
        }
    }
    (d == 0) -> {
        -true-> {
            "a" -> println;
            100 / d -> q;
            q -> println;
        }
    }
    "unreached" -> println;
}
"#,
            "skip\na\n",
            ProbeEnd::Trap,
        ),
        (
            "read_untaken_then_taken",
            r#"fn main() {
    () -> time -> t;
    (t < 0.0) -> {
        -true-> {
            "no_such_file.bin" -> read -> xs: [i32; 4];
            xs[0] -> println;
        }
        -false-> {
            "skip" -> println;
        }
    }
    (t >= 0.0) -> {
        -true-> {
            "before" -> println;
            "no_such_file.bin" -> read -> ys: [i32; 4];
            ys[0] -> println;
        }
    }
    "unreached" -> println;
}
"#,
            "skip\nbefore\n",
            ProbeEnd::ReadFailed,
        ),
        (
            "diverge_untaken",
            r#"fn main() {
    () -> time -> t;
    (t < 0.0) -> {
        -true-> {
            "spin" -> println;
            mut i: i32 <- 0;
            loop {
                (i >= 0) -> {
                    -true-> {
                        i + 1 - 1 -> i;
                        -> loop;
                    }
                    -false-> i -> r;
                }
            }
            r -> println;
        }
        -false-> {
            "skip" -> println;
        }
    }
    "end" -> println;
}
"#,
            "skip\nend\n",
            ProbeEnd::Done,
        ),
        (
            "diverge_taken",
            r#"fn main() {
    () -> time -> t;
    (t >= 0.0) -> {
        -true-> {
            "spin" -> println;
            mut i: i32 <- 0;
            loop {
                (i >= 0) -> {
                    -true-> {
                        i + 1 - 1 -> i;
                        -> loop;
                    }
                    -false-> i -> r;
                }
            }
            r -> println;
        }
        -false-> {
            "skip" -> println;
        }
    }
    "end" -> println;
}
"#,
            "spin\n",
            ProbeEnd::Diverged,
        ),
        (
            "effectful_call_untaken",
            r#"fn show(x: i32) -> i32 {
    x -> println;
    x + 1
}

fn main() {
    () -> time -> t;
    (t < 0.0) -> {
        -true-> {
            5 -> show;
            () -> time -> u;
        }
        -false-> {
            "skip" -> println;
        }
    }
}
"#,
            "skip\n",
            ProbeEnd::Done,
        ),
        (
            "clock_untaken",
            r#"fn main() {
    () -> time -> t;
    (t < 0.0) -> {
        -true-> {
            () -> time -> u;
        }
        -false-> {
            "skip" -> println;
        }
    }
}
"#,
            "skip\n",
            ProbeEnd::Done,
        ),
        (
            "bounds_by_condition",
            r#"fn main() {
    [10, 20, 30, 40] -> xs;
    () -> time -> t;
    (t >= 0.0) -> {
        -true-> 9;
        -false-> 1;
    } -> i;
    (i >= 0 && i < 4) -> {
        -true-> {
            xs[i] -> println;
        }
    }
    "end" -> println;
}
"#,
            "end\n",
            ProbeEnd::Done,
        ),
        (
            "unused_line_runs_on_match",
            r#"fn main() {
    () -> time -> t;
    (t < 0.0) -> {
        -true-> 1;
        -false-> 0;
    } -> z;
    (t < 0.0) -> {
        -true-> {
            10 / z -> q;
            "never" -> println;
        }
        -false-> {
            "skip" -> println;
            10 / z -> r;
        }
    }
    "unreached" -> println;
}
"#,
            "skip\n",
            ProbeEnd::Trap,
        ),
        (
            "loop_before_routing",
            r#"fn main() {
    mut n: i32 <- 3;
    loop {
        (n == 2) -> {
            -true-> {
                "two" -> println;
            }
        }
        (n % 2 == 1) -> {
            -true-> {
                "odd" -> println;
            }
            -false-> {
                "even" -> println;
            }
        }
        (n > 0) -> {
            -true-> {
                n -> println;
                n - 1 -> n;
                -> loop;
            }
            -false-> n -> r;
        }
    }
    r -> println;
}
"#,
            "odd\n3\ntwo\neven\n2\nodd\n1\neven\n0\n",
            ProbeEnd::Done,
        ),
        (
            "loop_jump_and_exit_arm",
            r#"fn hi() {
    "hi" -> println;
}

fn main() {
    mut n: i32 <- 3;
    loop {
        (n > 0) -> {
            -true-> {
                () -> hi;
                (n == 2) -> {
                    -true-> {
                        "two" -> println;
                    }
                }
                n - 1 -> n;
                -> loop;
            }
            -false-> {
                (n == 0) -> {
                    -true-> {
                        "zero" -> println;
                    }
                    -false-> {
                        "nonzero" -> println;
                    }
                }
                n -> r;
            }
        }
    }
    r -> println;
}
"#,
            "hi\nhi\ntwo\nhi\nzero\n0\n",
            ProbeEnd::Done,
        ),
        (
            "printing_loop_in_arm",
            r#"fn f(c: bool) {
    c -> {
        -true-> {
            mut i: i32 <- 0;
            loop {
                (i < 3) -> {
                    -true-> {
                        i -> println;
                        i + 1 -> i;
                        -> loop;
                    }
                    -false-> i -> k;
                }
            }
            k -> println;
        }
        -false-> {
            "none" -> println;
        }
    }
    "after" -> println;
}

fn main() {
    true -> f;
    false -> f;
}
"#,
            "0\n1\n2\n3\nafter\nnone\nafter\n",
            ProbeEnd::Done,
        ),
        (
            "match_in_loop_jump_arm",
            r#"fn main() {
    mut i: i32 <- 0;
    mut s: i32 <- 0;
    loop {
        (i < 6) -> {
            -true-> {
                i % 3 -> {
                    -0-> {
                        "fizz" -> print;
                        (i == 3) -> {
                            -true-> {
                                "!" -> print;
                            }
                        }
                    }
                    -1-> {
                        "one" -> print;
                    }
                }
                i -> println;
                s + i -> s;
                i + 1 -> i;
                -> loop;
            }
            -false-> s -> r;
        }
    }
    r -> println;
}
"#,
            "fizz0\none1\n2\nfizz!3\none4\n5\n15\n",
            ProbeEnd::Done,
        ),
        (
            "guard_ends_unit_fn",
            r#"fn say(c: bool) {
    c -> {
        -true-> {
            "yes" -> println;
        }
    }
}

fn count(c: bool) -> i32 {
    c -> {
        -true-> {
            "counted" -> println;
        }
    }
    7
}

fn main() {
    true -> say;
    false -> say;
    true -> count -> k;
    k -> println;
    false -> count -> println;
}
"#,
            "yes\ncounted\n7\n7\n",
            ProbeEnd::Done,
        ),
        (
            "in_block_run_once",
            r#"fn main() {
    () -> time -> t;
    :once {
        (t >= 0.0) -> {
            -true-> {
                "in block" -> println;
            }
        }
        "block end" -> println;
    }
    "end" -> println;
}
"#,
            "in block\nblock end\nend\n",
            ProbeEnd::Done,
        ),
        (
            "in_seq_stage",
            r#"fn main() {
    4 -> x;
    x -> seq {
        (x > 3) -> {
            -true-> {
                "big" -> println;
            }
        }
        x + 1 -> y;
        y
    } -> z;
    z -> println;
}
"#,
            "big\n5\n",
            ProbeEnd::Done,
        ),
        (
            "discarded_tail",
            r#"fn main() {
    5 -> v;
    (v > 0) -> {
        -true-> {
            "pos" -> println;
            v * 2
        }
        -false-> v + 1;
    }
    "x" -> println;
}
"#,
            "pos\nx\n",
            ProbeEnd::Done,
        ),
        (
            "loop_cone",
            r#"fn go(a: i32, b: i32) {
    (a > 5) -> {
        -true-> {
            mut i10: i32 <- 0;
            loop {
                (i10 < 2) -> {
                    -true-> {
                        i10 -> println;
                        i10 + 1 -> i10;
                        -> loop;
                    }
                    -false-> i10 -> k11;
                }
            }
            mut i12: i32 <- 0;
            loop {
                (i12 < 3) -> {
                    -true-> {
                        (k11 + i12) -> p14;
                        i12 + 1 -> i12;
                        -> loop;
                    }
                    -false-> i12 -> k13;
                }
            }
            "q" -> println;
        }
        -false-> 0 -> println;
    }
}

fn main() {
    (6, 2) -> go;
    (1, 2) -> go;
}
"#,
            "0\n1\nq\n0\n",
            ProbeEnd::Done,
        ),
        (
            "loop_cone_nested",
            r#"fn go(a: i32, b: i32) {
    (a > 5) -> {
        -true-> {
            mut i10: i32 <- 0;
            loop {
                (i10 < 2) -> {
                    -true-> {
                        i10 -> println;
                        i10 + 1 -> i10;
                        -> loop;
                    }
                    -false-> i10 -> k11;
                }
            }
            (a > 2) -> {
                -true-> {
                    mut i12: i32 <- 0;
                    loop {
                        (i12 < 3) -> {
                            -true-> {
                                (b > 1) -> {
                                    -true-> i12;
                                    -false-> k11;
                                } -> p14;
                                i12 + 1 -> i12;
                                -> loop;
                            }
                            -false-> i12 -> k13;
                        }
                    }
                    k13 -> println;
                }
            }
        }
    }
}

fn main() {
    (6, 2) -> go;
    (1, 2) -> go;
}
"#,
            "0\n1\n3\n",
            ProbeEnd::Done,
        ),
        (
            "in_labeled_loops",
            r#"fn main() {
    mut i: i32 <- 0;
    mut j: i32 <- 0;
    :rows {
        (i < 3) -> {
            -true-> {
                0 -> j;
                :cols {
                    (j == 1) -> {
                        -true-> {
                            "one" -> println;
                        }
                        -false-> {
                            j -> println;
                        }
                    }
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
            -false-> i -> r;
        }
    }
    r -> println;
}
"#,
            "0\none\n2\n0\none\n2\n0\none\n2\n3\n",
            ProbeEnd::Done,
        ),
    ];
    probes.extend(scopes::scope_probes());
    probes
}
