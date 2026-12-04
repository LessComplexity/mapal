//! ADR-0053 step 3: statement guards. A guard whose value flows on needs every
//! case (L1401) and a value from every arm (L1410), and an arm that acts
//! cannot give it yet (L1404, narrowed: until slice 2); a statement guard's
//! arms may act and a case it does not name does nothing (Q1 (a)); one that
//! neither acts nor gives a value is L1413. Whether an arm acts is decided by
//! the token it leaves — a printing loop in an arm acts (hole 3). An arm
//! cannot return (L1405), a loop in it included; an effect in a fanout branch
//! of an arm stays L1404.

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

#[test]
fn a_statement_guard_whose_arms_print_lowers_to_a_token_phi() {
    // Snippet 1 of the ADR.
    assert_eq!(
        token_phis(
            "fn main() { 5 -> v; (v > 0) -> { -true-> { 1 -> println; } -false-> { 0 -> println; } } }\n"
        ),
        1
    );
    // A value match: one `Phi` per case, right-folded; a missing default
    // passes the token before the guard (Q1 (a)).
    assert_eq!(
        token_phis(
            "fn main() { 3 -> s; s -> { -1-> { \"one\" -> println; } -3-> { \"three\" -> println; } } }\n"
        ),
        2
    );
    // One pole, and a string match without a default.
    assert_eq!(
        token_phis(
            "fn main() { 5 -> v; (v > 0) -> { -true-> { 1 -> println; } } \"y\" -> s; s -> { -\"x\"-> { 2 -> println; } } }\n"
        ),
        2
    );
}

#[test]
fn the_old_l1404_shapes_lower_as_statements() {
    // `l1404_guard_arm_effectful`, `l1404_effectful_seq_in_phi_arm` and
    // `atk_03_effectful_call_in_phi_arm_rejected` with the guard's value
    // unused: the effect runs only when its arm is taken.
    for src in [
        "fn f(b: bool, x: i32) { b -> { -true-> { x -> print; } -false-> { x + 1 -> print; } } }\nfn main() { (true, 1) -> f; }\n",
        "fn f(b: bool, x: i32) { b -> { -true-> { x -> seq { x -> println; x -> a; a } } -false-> { 0 -> println; } } }\nfn main() { (true, 1) -> f; }\n",
        "fn log(x: i32) { x -> print; }\nfn main() { (1 > 0) -> { -true-> { 5 -> log; 9 } -false-> 7; } \"done\" -> print; }\n",
    ] {
        assert_eq!(token_phis(src), 1, "{src}");
    }
}

#[test]
fn a_printing_loop_in_an_arm_acts() {
    // Hole 3: the scan missed loops; the token does not. As a statement it
    // lowers; giving the guard's value it is L1404 until slice 2.
    let arm = "mut i: i32 <- 0; loop { (i < 3) -> { -true-> { i -> println; i + 1 -> i; -> loop; } -false-> i -> k; } }";
    assert_eq!(
        token_phis(&format!(
            "fn main() {{ () -> time -> t; (t < 0.0) -> {{ -true-> {{ {arm} }} -false-> {{ 0 -> println; }} }} }}\n"
        )),
        1
    );
    assert_rejects(
        &format!(
            "fn main() {{ () -> time -> t; (t < 0.0) -> {{ -true-> {{ {arm} k }} -false-> 0; }} -> r; r -> println; }}\n"
        ),
        "L1404",
    );
}

#[test]
fn l1404_an_acting_arm_cannot_give_the_value() {
    for src in [
        "fn main() { 5 -> v; (v > 0) -> { -true-> { 1 -> println; 1 } -false-> 0; } -> r; r -> println; }\n",
        // A statement guard inside a value guard's arm acts for that arm.
        "fn main() { 5 -> v; (v > 0) -> { -true-> { (v > 3) -> { -true-> { 1 -> println; } } 1 } -false-> 0; } -> r; r -> println; }\n",
        // A function's tail is a value position.
        "fn f(v: i32) -> i32 { (v > 0) -> { -true-> { \"pos\" -> println; 1 } -false-> 0; } }\nfn main() { 5 -> f -> println; }\n",
    ] {
        assert_rejects(src, "L1404");
    }
}

#[test]
fn l1404_an_effect_in_a_fanout_branch_of_an_arm() {
    assert_rejects(
        "fn main() { 5 -> x; (x > 0) -> { -true-> { x -> { -> println; -> a; } } } }\n",
        "L1404",
    );
}

#[test]
fn l1410_an_arm_without_a_value_where_one_is_needed() {
    assert_rejects(
        "fn main() { 5 -> v; (v > 0) -> { -true-> { v + 1 -> w; } -false-> 0; } -> r; r -> println; }\n",
        "L1410",
    );
    assert_rejects(
        "fn f(k: i32) -> i32 { k -> { -1-> { k + 1 -> w; } -_-> 0; } -> ret; }\nfn main() {}\n",
        "L1410",
    );
}

#[test]
fn l1413_a_statement_guard_that_does_nothing() {
    for src in [
        "fn main() { 5 -> v; (v > 0) -> { -true-> { v + 1 -> w; } -false-> { v - 1 -> u; } } \"x\" -> println; }\n",
        "fn main() { 5 -> v; v -> { -3-> 4; } \"x\" -> println; }\n",
        "fn main() { 5 -> v; (v > 0) -> { -true-> 1; } \"x\" -> println; }\n",
    ] {
        assert_rejects(src, "L1413");
    }
    // A pure statement guard whose arms give values stays legal (its value
    // is dead), as before.
    lower_ok("fn main() { 5 -> v; (v > 0) -> { -true-> 1; -false-> 0; } \"x\" -> println; }\n");
}

#[test]
fn l1401_a_missing_case_where_the_value_flows_on() {
    assert_rejects(
        "fn main() { 5 -> v; (v > 0) -> { -true-> 1; } -> r; r -> println; }\n",
        "L1401",
    );
    assert_rejects(
        "fn main() { 5 -> v; v -> { -5-> 1; } -> r; r -> println; }\n",
        "L1401",
    );
    // `-_->` alone cannot stand for both poles, statement or not (ATK-15a).
    assert_rejects(
        "fn main() { 5 -> v; (v > 0) -> { -_-> { 1 -> println; } } }\n",
        "L1401",
    );
}

#[test]
fn l1405_a_loop_in_an_arm_cannot_return() {
    assert_rejects(
        "fn f(b: bool, n: i32) -> i32 {
    b -> {
        -true-> {
            mut i: i32 <- 0;
            loop {
                (i < n) -> {
                    -true-> {
                        i + 1 -> i;
                        -> loop;
                    }
                    -false-> {
                        i -> ret;
                    }
                }
            }
            0
        }
        -false-> 1;
    } -> ret;
}
fn main() {}
",
        "L1405",
    );
}
