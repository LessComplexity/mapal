//! ADR-0053 D3, step 5: the one-line guard `s -3-> { … }` is the statement
//! guard with one arm — the cases it does not name do nothing — and its
//! arrows chained on a `}`'s line are one statement guard. It never gives a
//! value (L1411), `-_->` alone always runs (L1412), it may hold the arrow
//! back (drift-map D8.4; before: L1409)
//! and an arm cannot return (L1405); every other statement-guard rule holds
//! as in the block form.

use super::*;

/// The token-bearing `Phi`s of a lowered program.
fn token_phis(src: &str) -> usize {
    let ir = lower_ok(src);
    ir.morphisms()
        .filter(|(_, m)| {
            m.op == mapal_ir::Operation::Phi
                && ir
                    .object(m.target)
                    .is_some_and(|o| o.ty == mapal_ir::Ty::IoToken)
        })
        .count()
}

/// The lowered graph's operations, in morphism order: the one-line guard and
/// the block form it stands for lower to the same steps.
fn ops(src: &str) -> Vec<String> {
    let ir = lower_ok(src);
    ir.morphisms().map(|(_, m)| format!("{:?}", m.op)).collect()
}

#[test]
fn a_one_line_guard_is_the_block_form_with_one_arm() {
    // Snippet 2 of the ADR.
    let one = "fn main() {\n    3 -> s;\n    s -3-> {\n        7 -> println;\n    }\n}\n";
    let block = "fn main() {\n    3 -> s;\n    s -> {\n        -3-> {\n            7 -> println;\n        }\n    }\n}\n";
    assert_eq!(token_phis(one), 1);
    assert_eq!(ops(one), ops(block));
    // A bool and a string one-liner, `-false->` alone included.
    for (one, block) in [
        (
            "fn main() {\n    true -> c;\n    c -false-> {\n        0 -> println;\n    }\n}\n",
            "fn main() {\n    true -> c;\n    c -> {\n        -false-> {\n            0 -> println;\n        }\n    }\n}\n",
        ),
        (
            "fn main() {\n    \"a\" -> s;\n    s -\"a\"-> {\n        1 -> println;\n    }\n}\n",
            "fn main() {\n    \"a\" -> s;\n    s -> {\n        -\"a\"-> {\n            1 -> println;\n        }\n    }\n}\n",
        ),
    ] {
        assert_eq!(ops(one), ops(block), "{one}");
    }
}

#[test]
fn chained_arrows_are_one_statement_guard() {
    let chained = "fn main() {\n    4 -> s;\n    s -3-> {\n        3 -> println;\n    } -4-> {\n        4 -> println;\n    }\n}\n";
    let block = "fn main() {\n    4 -> s;\n    s -> {\n        -3-> {\n            3 -> println;\n        }\n        -4-> {\n            4 -> println;\n        }\n    }\n}\n";
    assert_eq!(token_phis(chained), 2);
    assert_eq!(ops(chained), ops(block));
    let bool_pair = "fn main() {\n    true -> c;\n    c -true-> {\n        1 -> println;\n    } -false-> {\n        0 -> println;\n    }\n}\n";
    assert_eq!(token_phis(bool_pair), 1);
    // A default after named cases is the statement guard's last arm.
    lower_ok(
        "fn main() {\n    4 -> s;\n    s -3-> {\n        3 -> println;\n    } -_-> {\n        0 -> println;\n    }\n}\n",
    );
    // Duplicate and mixed arms: the block form's codes.
    assert_rejects(
        "fn main() {\n    4 -> s;\n    s -3-> {\n        3 -> println;\n    } -3-> {\n        4 -> println;\n    }\n}\n",
        "L1402",
    );
    assert_rejects(
        "fn main() {\n    true -> c;\n    c -true-> {\n        3 -> println;\n    } -3-> {\n        4 -> println;\n    }\n}\n",
        "L1403",
    );
}

#[test]
fn l1411_a_one_line_guard_gives_no_value() {
    // The chain goes on after it.
    assert_rejects(
        "fn main() {\n    3 -> s;\n    s -3-> {\n        7 -> println;\n    } -> r;\n    r -> println;\n}\n",
        "L1411",
    );
    assert_rejects(
        "fn main() {\n    true -> c;\n    c -true-> {\n        1 -> println;\n    } -false-> {\n        0 -> println;\n    } -> println;\n}\n",
        "L1411",
    );
    assert_rejects(
        "fn f(s: i32) -> i32 {\n    s -3-> {\n        7 -> println;\n    } -> ret;\n}\nfn main() {\n    3 -> f -> println;\n}\n",
        "L1411",
    );
    // It ends a chain whose value is read: a function's result.
    assert_rejects(
        "fn f(s: i32) -> i32 {\n    s -3-> {\n        7 -> println;\n        1\n    } -_-> {\n        0\n    }\n}\nfn main() {\n    3 -> f -> println;\n}\n",
        "L1411",
    );
    // A Unit function's tail is a statement.
    lower_ok(
        "fn f(s: i32) {\n    s -3-> {\n        7 -> println;\n    }\n}\nfn main() {\n    3 -> f;\n}\n",
    );
}

#[test]
fn l1412_a_lone_default_arrow_always_runs() {
    assert_rejects(
        "fn main() {\n    3 -> s;\n    s -_-> {\n        7 -> println;\n    }\n}\n",
        "L1412",
    );
}

#[test]
fn a_one_line_guard_may_hold_the_arrow_back() {
    // Drift-map D8.4: the arrow back is a statement. Before the routing
    // guard (the flag form), as the body's last step (the canonical loop,
    // the block ending when the arm is not taken), with a second arrow.
    lower_ok(
        "fn main() {\n    mut i: i32 <- 0;\n    loop {\n        i -3-> {\n            -> loop;\n        }\n        (i < 5) -> {\n            -true-> {\n                i + 1 -> i;\n                -> loop;\n            }\n            -false-> {\n                i -> println;\n            }\n        }\n    }\n}\n",
    );
    lower_ok(
        "fn main() {\n    mut i: i32 <- 0;\n    loop {\n        i + 1 -> i;\n        (i < 5) -true-> {\n            -> loop;\n        }\n    }\n}\n",
    );
    lower_ok(
        "fn main() {\n    mut i: i32 <- 0;\n    :outer {\n        i + 1 -> i;\n        (i < 5) -true-> {\n            -> :outer;\n        } -false-> {\n            i -> println;\n        }\n    }\n}\n",
    );
}

#[test]
fn the_arm_rules_hold_in_a_one_line_guard() {
    // L1405: an arm cannot return yet.
    assert_rejects(
        "fn f(s: i32) -> i32 {\n    s -3-> {\n        5 -> ret;\n    }\n    s\n}\nfn main() {\n    3 -> f -> println;\n}\n",
        "L1405",
    );
    // It may assign an enclosing `mut` (drift-map D8.2; before: L1408).
    lower_ok(
        "fn main() {\n    mut k: i32 <- 0;\n    3 -> s;\n    s -3-> {\n        k + 1 -> k;\n        k -> println;\n    }\n    k -> println;\n}\n",
    );
    // L1413: a block that neither acts nor gives a value.
    assert_rejects(
        "fn main() {\n    3 -> s;\n    s -3-> {\n        7 -> x;\n    }\n}\n",
        "L1413",
    );
}

#[test]
fn a_one_line_guard_in_a_loop_is_a_body_statement() {
    // Before the routing guard, in the jump arm and in the exit arm (D4).
    assert_eq!(
        token_phis(
            "fn main() {\n    mut i: i32 <- 0;\n    loop {\n        i -2-> {\n            \"two\" -> println;\n        }\n        (i < 4) -> {\n            -true-> {\n                i -1-> {\n                    \"one\" -> println;\n                }\n                i + 1 -> i;\n                -> loop;\n            }\n            -false-> {\n                i -4-> {\n                    \"four\" -> println;\n                }\n            }\n        }\n    }\n}\n"
        ),
        3
    );
}
