//! ADR-0053 step 3, review: an arm's scope. Arm membership is lexical (the
//! user's rule): a block run once in an arm (`:once { … }`, ADR-0012) is the
//! arm's own steps, so an enclosing `mut` it rebinds — a chain rebind, an
//! indexed update, through a nested block or a `seq` — is the arm assigning
//! it, in a statement guard and in a value guard alike: legal (drift-map
//! D8.2 — after the guard the name holds the merge of "written" and "kept";
//! L1408 is retired); a `-> ret` in it is L1405. A name the arm (or a block
//! in it) declares is its own: rebinding it is no enclosing assignment, and
//! reading it after the guard is L1101. Each arm is lowered from the scope
//! before the guard, so a loop in one arm carrying an enclosing `mut` leaves
//! it readable in the sibling arm; after the guard it holds the merge of the
//! loop's final value and the value before (D8.5).

use super::*;

/// `fn f(c: bool)` whose guard's true arm holds `arm` and false arm prints;
/// `after` follows the guard.
fn in_arm(arm: &str, after: &str) -> String {
    format!(
        "fn f(c: bool) {{\nmut k: i32 <- 10;\nmut a: [i32; 3] <- [1, 2, 3];\nc -> {{\n-true-> {{\n{arm}\n\"t\" -> println;\n}}\n-false-> {{\n\"f\" -> println;\n}}\n}}\n{after}\n}}\nfn main() {{ false -> f; }}\n"
    )
}

#[test]
fn a_block_run_once_in_an_arm_assigns_for_the_arm() {
    for arm in [
        // A chain rebind (b11, b14).
        ":once { k * 2 -> k; }",
        // An indexed update (b21).
        ":once { a[0] <- 9; }",
        // Through a nested block run once, and a `seq` in one.
        ":a { :b { k * 3 -> k; } }",
        ":a { k -> seq { k + 1 -> k; } }",
        // A trap-capable one (b23).
        ":once { k / 0 -> k; }",
    ] {
        lower_ok(&in_arm(arm, "k -> println; a[0] -> println;"));
    }
    // A value guard's arm (b12).
    lower_ok(
        "fn main() { () -> time -> t; mut k: i32 <- 0; (t < 0.0) -> { -true-> { :once { k + 1 -> k; } 5 } -false-> 6; } -> r; r -> println; k -> println; }\n",
    );
    // A loop's carried counter, rebound in a block run once in an arm of a
    // guard before the routing guard (b25).
    lower_ok(
        "fn main() { mut i: i32 <- 0; loop { (i == 2) -> { -true-> { :once { i + 10 -> i; } \"x\" -> println; } } (i < 4) -> { -true-> { i -> println; i + 1 -> i; -> loop; } -false-> i -> r; } } }\n",
    );
}

#[test]
fn l1405_a_block_run_once_in_an_arm_cannot_return() {
    assert_rejects(
        "fn f(c: bool) -> i32 { c -> { -true-> { :a { 5 -> ret; } \"t\" -> println; } -false-> { \"f\" -> println; } } 7 }\nfn main() { false -> f -> println; }\n",
        "L1405",
    );
}

#[test]
fn a_name_the_arm_declares_is_its_own() {
    for arm in [
        // The arm's own `mut`, shadowing the enclosing one.
        "mut k: i32 <- 1; k + 1 -> k; k -> println;",
        // In a block run once, by statement and by chain.
        ":once { mut k: i32 <- 1; k + 1 -> k; k -> println; }",
        ":once { 3 -> mut k; k * 2 -> k; k -> println; }",
        // An array the arm declares, updated in place.
        "mut a: [i32; 2] <- [0, 0]; :once { a[1] <- 4; } a[1] -> println;",
    ] {
        lower_ok(&in_arm(arm, "k -> println;"));
    }
    // Declared in a block run once, it closes with the block: the rebind
    // after it is the enclosing `mut`'s (a write the guard merges).
    lower_ok(&in_arm(
        ":once { mut k: i32 <- 1; k -> println; } k + 1 -> k;",
        "k -> println;",
    ));
    // A name created inside an arm is the arm's: read after the guard, it
    // is unknown (drift-map D8.2).
    assert_rejects(&in_arm("7 -> made;", "made -> println;"), "L1101");
    assert_rejects(
        &in_arm(":once { mut made: i32 <- 1; }", "made -> println;"),
        "L1101",
    );
}

#[test]
fn a_loop_in_an_arm_writes_the_enclosing_mut_it_carries() {
    let lp = "loop { (k < 13) -> { -true-> { k + 1 -> k; -> loop; } -false-> k -> r; } }";
    // The sibling arm reads the value before the guard (b15).
    lower_ok(&format!(
        "fn f(c: bool) {{ mut k: i32 <- 10; c -> {{ -true-> {{ {lp} r -> println; }} -false-> {{ k -> println; }} }} }}\nfn main() {{ true -> f; false -> f; }}\n"
    ));
    // As a value guard (b17).
    lower_ok(&format!(
        "fn f(c: bool) -> i32 {{ mut k: i32 <- 10; c -> {{ -true-> {{ {lp} r }} -false-> k; }} }}\nfn main() {{ true -> f -> println; }}\n"
    ));
    // After the guard it holds the merge of the loop's final value and the
    // value before the guard (drift-map D8.2 / D8.5; before: L1107).
    lower_ok(&in_arm(lp, "k -> println;"));
}

#[test]
fn l1413_says_the_guard_neither_acts_nor_gives_a_value() {
    // k01: the arm's line is unused (L1414's warning, at check) and may
    // trap; the guard does not act by D2's token definition, and the message
    // says so without claiming it does nothing.
    let src = "fn main() { () -> time -> t; (t < 0.0) -> { -true-> 1; -false-> 0; } -> z; (t >= 0.0) -> { -true-> { 10 / z -> q; } } \"end\" -> println; }\n";
    let po = mapal_syntax::parse(src);
    let ds = mapal_lower::lower(src, &po.program).expect_err("L1413");
    let d = ds.iter().find(|d| d.code.0 == "L1413").expect("L1413");
    assert!(
        d.message.contains("neither acts nor gives a value") && !d.message.contains("does nothing"),
        "{}",
        d.message
    );
}

#[test]
fn an_exit_arm_ending_in_a_statement_guard_runs_after_the_loop() {
    // c05: the exit binds nothing, so the guard's value is unread — a
    // statement guard, deferred past the loop (D4).
    for exit in [
        "-false-> { (n == 0) -> { -true-> { \"zero\" -> println; } -false-> { \"nz\" -> println; } } }",
        "-false-> (n == 0) -> { -true-> { \"zero\" -> println; } }",
        "-false-> { \"end\" -> println; (n == 0) -> { -true-> { \"zero\" -> println; } } }",
    ] {
        let ir = lower_ok(&format!(
            "fn main() {{ mut n: i32 <- 3; loop {{ (n > 0) -> {{ -true-> {{ n -> println; n - 1 -> n; -> loop; }} {exit} }} }} }}\n"
        ));
        assert_eq!(
            ir.morphisms()
                .filter(|(_, m)| {
                    m.op == mapal_ir::Operation::Phi
                        && ir
                            .object(m.target)
                            .is_some_and(|o| o.ty == mapal_ir::Ty::IoToken)
                })
                .count(),
            1,
            "{exit}"
        );
    }
    // A headless one reads the routing condition and is not deferred: its
    // arms would run in the loop's decide phase, every trip — the exit-arm
    // L1404, not the value-position one (nothing reads a bare exit's value).
    let src = "fn main() { mut n: i32 <- 3; loop { (n > 0) -> { -true-> { n - 1 -> n; -> loop; } -false-> { -> { -true-> { \"t\" -> println; } -false-> { \"f\" -> println; } } } } } }\n";
    let po = mapal_syntax::parse(src);
    let ds = mapal_lower::lower(src, &po.program).expect_err("L1404");
    assert!(
        ds.iter()
            .any(|d| d.code.0 == "L1404" && d.message.contains("cannot run after its loop")),
        "{ds:?}"
    );
    // Its value flowing into an exit binding still needs every arm's value.
    assert_rejects(
        "fn main() { mut n: i32 <- 3; loop { (n > 0) -> { -true-> { n - 1 -> n; -> loop; } -false-> (n == 0) -> { -true-> { \"zero\" -> println; 1 } -false-> 2; } -> r; } } r -> println; }\n",
        "L1404",
    );
}
