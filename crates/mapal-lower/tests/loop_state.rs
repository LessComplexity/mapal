//! A loop carries an enclosing `mut` only where some path from its head reads
//! it before writing it (`live.rs`): a value made anew every trip is no state,
//! whatever the loop's spelling; a value written on some paths only, or read
//! where a trip skips its write, is. Values on the oracle.

mod common;
use common::lower_ok;
use mapal_ir::{CategoryIr, FuncId, Ty};

fn func(ir: &CategoryIr, name: &str) -> FuncId {
    ir.funcs()
        .find(|(_, d)| d.name == name)
        .map(|(f, _)| f)
        .unwrap_or_else(|| panic!("no function `{name}`"))
}

/// The state types of `f`'s loops.
fn states(ir: &CategoryIr, f: FuncId) -> Vec<Ty> {
    ir.loop_structure(f)
        .iter()
        .map(|scc| ir.object(scc.merges[0]).unwrap().ty.clone())
        .collect()
}

fn oracle(src: &str) -> String {
    let rr = mapal_interp::run(&lower_ok(src), 10_000_000);
    assert!(
        matches!(rr.outcome, mapal_interp::Outcome::Done(_)),
        "{:?}",
        rr.outcome
    );
    rr.output
}

fn pair() -> Ty {
    Ty::Tuple(vec![Ty::i32(), Ty::i32()])
}

/// `g` over `a = [1, 2, 3, 4]`, its body `body` (a loop over `j`, `s`, `t`).
fn program(head: &str, jump: &str, body: &str, exit: &str) -> String {
    format!(
        "fn g(a: [i32; 4]) -> i32 {{
    mut j: i32 <- 0;
    mut s: i32 <- 0;
    mut t: i32 <- 0;
    {head} {{
{body}
        (j < 4) -> {{
            -true-> {{
                s + t -> s;
                j + 1 -> j;
                {jump}
            }}
            -false-> {exit} -> ret;
        }}
    }}
}}

fn main() {{
    [1, 2, 3, 4] -> g -> println;
}}
"
    )
}

#[test]
fn a_value_made_every_trip_is_not_state() {
    // `t` is written before every read: (j, s) is the state, in either
    // spelling; the exit reads the last trip's `t`.
    for (head, jump) in [("loop", "-> loop;"), (":l", "-> :l;")] {
        let src = program(head, jump, "        a[j % 4] * 2 -> t;", "s + t");
        let ir = lower_ok(&src);
        assert_eq!(states(&ir, func(&ir, "g")), vec![pair()], "\n{src}");
        // Σ 2·a = 20, plus the exit trip's t = a[0]·2.
        assert_eq!(oracle(&src), "22\n", "{head}");
    }
}

#[test]
fn a_value_the_exit_reads_unwritten_is_state() {
    // `t` written in the jump arm only: the exit trip reads the previous
    // trip's value — carried.
    let src = program("loop", "-> loop;", "", "s + t")
        .replace("s + t -> s;\n", "s + t -> s;\na[j] -> t;\n");
    let ir = lower_ok(&src);
    let triple = Ty::Tuple(vec![Ty::i32(), Ty::i32(), Ty::i32()]);
    assert_eq!(states(&ir, func(&ir, "g")), vec![triple], "\n{src}");
    // s = 0 + 1 + 2 + 3 (t lags one trip), plus t = a[3] at the exit.
    assert_eq!(oracle(&src), "10\n");
}

#[test]
fn an_outlined_loop_returns_what_the_outer_loop_reads() {
    // `last` is made anew by the inner loop's every trip, but the outer
    // exit reads it after the call: returned. `j`, reset before every call,
    // is not.
    let src = "fn g(a: [i32; 4]) -> i32 {
    mut i: i32 <- 0;
    mut j: i32 <- 0;
    mut s: i32 <- 0;
    mut last: i32 <- 0;
    :outer {
        (i < 2) -> {
            -true-> {
                0 -> j;
                :inner {
                    a[j % 4] -> last;
                    (j < 4) -> {
                        -true-> {
                            s + last -> s;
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
            -false-> s * 10 + last -> ret;
        }
    }
}

fn main() {
    [1, 2, 3, 4] -> g -> println;
}
";
    let ir = lower_ok(src);
    let inner = ir.func(func(&ir, "g:inner")).unwrap();
    assert_eq!(ir.object(inner.output).unwrap().ty, pair());
    // The outer loop: (i, s, last) — `last` read at its exit, `j` not.
    let triple = Ty::Tuple(vec![Ty::i32(), Ty::i32(), Ty::i32()]);
    assert_eq!(states(&ir, func(&ir, "g")), vec![triple]);
    // s = 2·10; the last inner exit trip reads a[4 % 4] = 1.
    assert_eq!(oracle(src), "201\n");
}
