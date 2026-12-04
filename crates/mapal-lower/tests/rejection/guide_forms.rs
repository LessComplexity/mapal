//! The designer's rules of 2026-12-04 (drift-map D8.2 / D8.4 / D8.5), both
//! sides of each boundary — the forms that lower (their values on the
//! interpreter) and the codes the ones that do not draw:
//!
//! - D8.2: an arm writes a `mut` declared before its guard; after the guard
//!   the name holds the merge of "written" and "kept". A name made inside an
//!   arm is unknown outside it (L1101).
//! - D8.4: the arrow back is a statement — legal in a one-arm guard, in
//!   nested guards, before other steps of its arm, in an inner block naming
//!   an enclosing one. Illegal: chained onto a step, or with no guard arm
//!   before it (L1304); every arm of a guard that names every case (L1409);
//!   `-> ret` in an arm that is no leaving arm (L1405).
//! - D8.5: a `mut` read after its loop holds its final value; the
//!   leaving-arm form stands beside it. Where a loop's exit cannot carry the
//!   name (a headless leaving arm), reading it stays L1107.
//!
//! Generated programs: `mapal-rewrite`'s `testgen_guide_forms`; compiled:
//! `mapal-backend-llvm`'s `differential::guide_forms`.

use super::*;

fn run(src: &str) -> String {
    mapal_interp::run(&lower_ok(src), 10_000_000).output
}

/// `main` with the clock's `one` (1 at run time, nothing the compiler folds)
/// and `body`.
fn main_with(body: &str) -> String {
    format!(
        "fn main() {{\n() -> time -> t;\n(t >= 0.0) -> {{\n-true-> 1;\n-false-> 0;\n}} -> one;\n{body}\n}}\n"
    )
}

#[test]
fn an_arm_writes_a_mut_declared_before_its_guard() {
    // The arm taken, and not taken: the value before the guard is kept.
    for (limit, want) in [(0, "1\n"), (5, "0\n")] {
        let src = main_with(&format!(
            "mut fan: i32 <- 0;\n(one > {limit}) -true-> {{\n1 -> fan;\n}}\nfan -> println;"
        ));
        assert_eq!(run(&src), want);
    }
    // Several names, one written in some arms only; a nested arm; a value
    // match with a case no arm names.
    let src = main_with(
        "mut a: i32 <- 10;\nmut b: i32 <- 20;\n(one * 4) -> {\n-1-> {\n1 -> a;\n}\n-4-> {\n4 -> a;\n(a > 3) -true-> {\nb + a -> b;\n}\n}\n-7-> {\n7 -> b;\n}\n}\na -> println;\nb -> println;",
    );
    assert_eq!(run(&src), "4\n24\n");
    let src = main_with(
        "mut a: i32 <- 10;\n(one * 3) -> {\n-1-> {\n1 -> a;\n}\n-4-> {\n4 -> a;\n}\n}\na -> println;",
    );
    assert_eq!(run(&src), "10\n");
    // Beside the guard's value, and beside its effects.
    let src = main_with(
        "mut a: i32 <- 1;\n(one > 0) -> {\n-true-> {\na + 1 -> a;\na * 10\n}\n-false-> 0;\n} -> r;\nr -> println;\na -> println;",
    );
    assert_eq!(run(&src), "20\n2\n");
    let src = main_with(
        "mut a: i32 <- 1;\n(one > 0) -true-> {\n\"in\" -> println;\na + 1 -> a;\n} -false-> {\n\"out\" -> println;\n}\na -> println;",
    );
    assert_eq!(run(&src), "in\n2\n");
    // Writing the value the name already holds is a write (a trap-capable
    // line beside it runs only with its arm).
    let src = main_with(
        "mut a: i32 <- 1;\none -> x;\nx -> a;\n(one == 0) -true-> {\n10 / (one - 1) -> q;\nx -> a;\n}\na -> println;",
    );
    assert_eq!(run(&src), "1\n");
}

#[test]
fn a_name_made_in_an_arm_is_unknown_outside_it() {
    for arm in [
        "7 -> made;",
        "mut made: i32 <- 7;",
        "(one > 0) -true-> {\n7 -> made;\nmade -> println;\n}",
        ":once {\n7 -> made;\nmade -> println;\n}",
    ] {
        let src = main_with(&format!(
            "(one > 0) -true-> {{\n{arm}\n\"x\" -> println;\n}}\nmade -> println;"
        ));
        assert_rejects(&src, "L1101");
    }
    // A guard that only makes names of its own neither acts nor gives a value.
    assert_rejects(&main_with("(one > 0) -true-> {\n7 -> made;\n}"), "L1413");
    // An arm that acts cannot also give the guard's value yet (a write
    // beside it changes nothing there).
    assert_rejects(
        &main_with(
            "mut a: i32 <- 1;\n(one > 0) -> {\n-true-> {\n\"in\" -> println;\n2 -> a;\n5\n}\n-false-> 6;\n} -> r;\nr -> println;",
        ),
        "L1404",
    );
    // A name that is not `mut` is not written (declared before the guard or not).
    assert_rejects(
        &main_with("3 -> a;\n(one > 0) -true-> {\n4 -> a;\n}\na -> println;"),
        "L1104",
    );
}

#[test]
fn the_arrow_back_is_a_statement() {
    // The one-arm guard; the arrow before the arm's other steps; twice.
    for arm in [
        "n -> println;\nn - 1 -> n;\n-> loop;",
        "-> loop;\nn -> println;\nn - 1 -> n;",
        "n -> println;\n-> loop;\nn - 1 -> n;\n-> loop;",
    ] {
        let src = format!(
            "fn main() {{\nmut n: i32 <- 3;\nloop {{\n(n > 0) -true-> {{\n{arm}\n}}\n}}\nn -> println;\n}}\n"
        );
        assert_eq!(run(&src), "3\n2\n1\n0\n", "{arm}");
    }
    // In a nested guard; with steps after the deciding guard (every trip,
    // the last one included).
    let src = "fn main() {\nmut n: i32 <- 0;\nmut odd: i32 <- 0;\nloop {\n(n < 5) -true-> {\nn + 1 -> n;\n(n % 2 == 1) -true-> {\nodd + 1 -> odd;\n}\n(n < 5) -true-> {\n-> loop;\n}\n}\nn -> println;\n}\nodd -> println;\n}\n";
    assert_eq!(run(src), "1\n2\n3\n4\n5\n3\n");
    // In a value match's arms.
    let src = "fn main() {\nmut k: i32 <- 0;\nloop {\nk -> {\n-0-> {\nk + 2 -> k;\n-> loop;\n}\n-2-> {\nk + 1 -> k;\n-> loop;\n}\n-_-> {\nk -> println;\n}\n}\n}\nk -> println;\n}\n";
    assert_eq!(run(src), "3\n3\n");
    // An inner block's arrow to the enclosing label: the outer block has
    // another trip (once, however many times it is reached).
    let src = "fn main() {\nmut row: i32 <- 0;\nmut col: i32 <- 0;\nmut cells: i32 <- 0;\n:rows {\n0 -> col;\n:cols {\n(col < 3) -true-> {\ncells + 1 -> cells;\ncol + 1 -> col;\n-> :cols;\n(row < 2) -true-> {\n-> :rows;\n}\n}\n}\nrow + 1 -> row;\n}\nrow -> println;\ncells -> println;\n}\n";
    assert_eq!(run(src), "3\n9\n");
}

#[test]
fn what_the_arrow_back_leaves_illegal() {
    let lp = |body: &str| {
        format!("fn main() {{\nmut k: i32 <- 0;\n:o {{\n{body}\n}}\nk -> println;\n}}\n")
    };
    // No guard arm before it: every trip would reach it.
    assert_rejects(&lp("k + 1 -> k;\n-> :o;"), "L1304");
    assert_rejects(&lp(":once {\nk + 1 -> k;\n-> :o;\n}"), "L1304");
    // Chained onto a value: a step of its own. After a guard's `}` it is
    // the next step, with or without a `;` between them.
    assert_rejects(&lp("(k < 3) -true-> {\nk + 1 -> k;\nk -> :o;\n}"), "L1304");
    lower_ok(&lp(
        "(k < 3) -true-> {\n(k < 9) -true-> {\nk + 1 -> k;\n}\n-> :o;\n}",
    ));
    lower_ok(&lp(
        "(k < 3) -true-> {\n(k < 9) -true-> {\nk + 1 -> k;\n};\n-> :o;\n}",
    ));
    // Every arm of a guard naming every case: the block would never end —
    // unless an arm stands before the guard.
    assert_rejects(
        &lp("(k < 3) -> {\n-true-> {\nk + 1 -> k;\n-> :o;\n}\n-false-> {\n-> :o;\n}\n}"),
        "L1409",
    );
    lower_ok(&lp(
        "(k < 9) -true-> {\n(k < 3) -> {\n-true-> {\nk + 1 -> k;\n-> :o;\n}\n-false-> {\nk + 2 -> k;\n-> :o;\n}\n}\n}",
    ));
    // A keyword loop no arrow back names has no exit.
    assert_rejects(
        "fn main() {\nmut k: i32 <- 0;\nloop {\nk + 1 -> k;\n}\n}\n",
        "L1501",
    );
    // An unknown label, and a block from outside it.
    assert_rejects(&lp("(k < 3) -true-> {\nk + 1 -> k;\n-> :p;\n}"), "L1505");
    // `-> ret` belongs in a leaving arm: not in the flag form.
    assert_rejects(
        "fn f(n: i32) -> i32 {\nmut i: i32 <- 0;\nloop {\n(i < n) -> {\n-true-> {\n(i < 9) -true-> {\n-> loop;\n}\ni + 1 -> i;\n}\n-false-> i -> ret;\n}\n}\n}\nfn main() {\n3 -> f -> println;\n}\n",
        "L1405",
    );
}

#[test]
fn a_mut_read_after_its_loop_holds_its_final_value() {
    // No leaving arm; returned after the loop; captured by a map body.
    let src = "fn f(n: i32) -> i32 {\nmut i: i32 <- 0;\nmut s: i32 <- 0;\nloop {\n(i < n) -true-> {\ns + i -> s;\ni + 1 -> i;\n-> loop;\n}\n}\ns * 100 + i\n}\nfn main() {\n4 -> f -> println;\n}\n";
    assert_eq!(run(src), "604\n");
    let src = "fn main() {\nmut i: i32 <- 0;\nmut last: i32 <- 0;\n[10, 20, 30] -> xs: [i32; 3];\nloop {\n(i < 3) -true-> {\nxs[i] -> last;\ni + 1 -> i;\n-> loop;\n}\n}\nxs -> map {\nx -> x + last + i\n} -> ys: [i32; 3];\nys[0] -> println;\n}\n";
    assert_eq!(run(src), "43\n");
    // The leaving-arm form stays, and the `mut`s are readable beside its
    // result; a write after the loop gives the name a value again.
    let src = "fn main() {\nmut i: i32 <- 0;\nmut s: i32 <- 0;\nloop {\n(i < 4) -> {\n-true-> {\ns + i -> s;\ni + 1 -> i;\n-> loop;\n}\n-false-> s -> total;\n}\n}\ntotal -> println;\ni -> println;\ns -> println;\n0 -> i;\ni -> println;\n}\n";
    assert_eq!(run(src), "6\n4\n6\n0\n");
    // After a nest: the inner loop stands as a function of its own and
    // hands the names back.
    let src = "fn main() {\nmut i: i32 <- 0;\nmut j: i32 <- 0;\nmut n: i32 <- 0;\n:a {\n(i < 3) -true-> {\n0 -> j;\n:b {\n(j < i) -true-> {\nn + 1 -> n;\nj + 1 -> j;\n-> :b;\n}\n}\ni + 1 -> i;\n-> :a;\n}\n}\nn -> println;\nj -> println;\ni -> println;\n}\n";
    assert_eq!(run(src), "3\n2\n3\n");
    // A headless leaving arm reads the routing condition in the loop: its
    // exit carries no other name, and reading one stays L1107.
    assert_rejects(
        "fn main() {\nmut i: i32 <- 0;\nloop {\n(i < 3) -> {\n-true-> {\ni + 1 -> i;\n-> loop;\n}\n-false-> -> done;\n}\n}\ndone -> println;\ni -> println;\n}\n",
        "L1107",
    );
}

/// The one-arm routing guard is the routing guard with an empty leaving arm:
/// the same IR, spans aside.
#[test]
fn the_one_arm_loop_is_its_two_arm_twin() {
    let spanless = |src: &str| {
        format!("{:#?}", lower_ok(src))
            .lines()
            .filter(|l| {
                let t = l.trim_start();
                !(t.starts_with("start: ") || t.starts_with("end: "))
            })
            .collect::<Vec<_>>()
            .join("\n")
    };
    let head = "fn main() {\nmut n: i32 <- 3;\nloop {\nn -> println;\n";
    let tail = "}\nn -> println;\n}\n";
    let one = format!("{head}(n > 1) -true-> {{\nn - 1 -> n;\n-> loop;\n}}\n{tail}");
    let two = format!(
        "{head}(n > 1) -> {{\n-true-> {{\nn - 1 -> n;\n-> loop;\n}}\n-false-> {{\n}}\n}}\n{tail}"
    );
    assert_eq!(spanless(&one), spanless(&two));
    assert_eq!(run(&one), "3\n2\n1\n1\n");
}

/// Steps after the deciding guard (drift-map D8.4: nothing in the trip is
/// skipped) are the same block with those steps at the end of the arm and in
/// a leaving arm of their own: the same IR, spans aside — the canonical loop,
/// not the flag form.
#[test]
fn steps_after_the_deciding_guard_are_the_routing_guard_loop() {
    let spanless = |src: &str| {
        format!("{:#?}", lower_ok(src))
            .lines()
            .filter(|l| {
                let t = l.trim_start();
                !(t.starts_with("start: ") || t.starts_with("end: "))
            })
            .collect::<Vec<_>>()
            .join("\n")
    };
    let head = "fn main() {\nmut i: i32 <- 0;\nmut s: i32 <- 0;\nloop {\ni * 2 -> d;\n";
    let tail = "}\ns -> println;\ni -> println;\n}\n";
    let after = "s + d -> s;\ns -> println;\n";
    let written = format!("{head}(i < 4) -true-> {{\ni + 1 -> i;\n-> loop;\n}}\n{after}{tail}");
    let moved = format!(
        "{head}(i < 4) -> {{\n-true-> {{\ni + 1 -> i;\n-> loop;\n{after}}}\n-false-> {{\n{after}}}\n}}\n{tail}"
    );
    assert_eq!(spanless(&written), spanless(&moved));
    assert_eq!(run(&written), "0\n2\n6\n12\n20\n20\n4\n");
    // The `false` pole, and the arrow first among the arm's steps.
    let src = "fn main() {\nmut i: i32 <- 0;\nmut s: i32 <- 0;\nloop {\n(i >= 3) -false-> {\n-> loop;\ni + 1 -> i;\n}\ns + i -> s;\n}\ns -> println;\ni -> println;\n}\n";
    assert_eq!(run(src), "9\n3\n");
    // Left as written (the flag form), with the same values: the arm
    // declares a name a later step mentions — inside the arm that step
    // would read the arm's `d`, after the guard it reads the block's.
    let src = "fn main() {\nmut i: i32 <- 0;\nmut s: i32 <- 0;\nloop {\n10 -> d;\n(i < 3) -true-> {\ni + 1 -> i;\ni * 100 -> d: i32;\ns + d -> s;\n-> loop;\n}\ns + d -> s;\n}\ns -> println;\ni -> println;\n}\n";
    assert_eq!(run(src), "640\n3\n");
    // A name made by a step after the guard is the block's own: unseen
    // after the loop, last step or not (a leaving arm's last binding names
    // the loop's result; a step of the body does not).
    let made = |steps: &str| {
        format!(
            "fn main() {{\nmut i: i32 <- 0;\nmut s: i32 <- 0;\nloop {{\n(i < 3) -true-> {{\ni + 1 -> i;\n-> loop;\n}}\n{steps}}}\nmade -> println;\ns -> println;\n}}\n"
        )
    };
    assert_rejects(&made("7 -> made;\n"), "L1101");
    assert_rejects(&made("7 -> made: i32;\n"), "L1101");
    assert_rejects(&made("7 -> made;\ns + made -> s;\n"), "L1101");
    // A step after the guard that is itself a loop stays where it is.
    let src = "fn main() {\nmut i: i32 <- 0;\nmut j: i32 <- 0;\nmut s: i32 <- 0;\n:a {\n(i < 3) -true-> {\ni + 1 -> i;\n-> :a;\n}\n0 -> j;\n:b {\n(j < i) -true-> {\ns + 1 -> s;\nj + 1 -> j;\n-> :b;\n}\n}\n}\ns -> println;\n}\n";
    assert_eq!(run(src), "9\n");
}

/// What a block with an arrow back still needs (ADR-0053, "what stays
/// illegal"): a `mut` from outside written in it, and a continue condition
/// some trip can change — else it would run once or never end.
#[test]
fn a_block_no_trip_can_change_is_rejected() {
    // The arrow's condition reads nothing the block writes.
    assert_rejects(
        "fn main() {\nmut n: i32 <- 0;\nmut t: i32 <- 7;\nloop {\n\"trip\" -> println;\n(n > 5) -true-> {\nt + 1 -> t;\n-> loop;\n}\n}\nn -> println;\nt -> println;\n}\n",
        "L1503",
    );
    // The block writes nothing.
    assert_rejects(
        "fn main() {\nmut n: i32 <- 0;\nmut t: i32 <- 7;\nloop {\n\"trip\" -> println;\n(n > 5) -true-> {\n(t > 0) -true-> {\n-> loop;\n}\n}\n}\nt -> println;\n}\n",
        "L1502",
    );
}

/// A leaving arm's steps run once, after the loop (drift-map D8.5): a `mut`
/// they write holds that value after the loop, and a write under a guard
/// merges with the loop's final value — whether or not the code after the
/// loop reads the name (found by the generated programs).
#[test]
fn a_leaving_arms_write_holds_after_the_loop() {
    // `m1`: an earlier loop wrote it and nothing read it since; the second
    // loop's leaving arm writes it; read after the guard both stand in.
    let src = "fn main() {\nmut m1: i32 <- 2;\nmut c8: i32 <- 0;\nmut c9: i32 <- 0;\n(m1 > 0) -true-> {\nloop {\n(c8 < 4) -true-> {\nc8 + 1 -> c8;\nm1 + m1 -> m1;\n-> loop;\n}\n}\n:l9 {\n(c9 < 1) -> {\n-true-> {\nc9 + 1 -> c9;\n-> :l9;\n}\n-false-> {\nc9 -> println;\nc9 -> m1;\n}\n}\n}\n}\nm1 -> println;\n}\n";
    assert_eq!(run(src), "1\n1\n");
    // `m2`: written each trip, then under a guard in the leaving arm, in an
    // arm of a guard that acts; nothing reads it after. The merge's "kept"
    // side is the loop's exit value, not a value inside the loop.
    let src = "fn main() {\nmut m1: i32 <- 4;\nmut m2: i32 <- 0;\nmut c: i32 <- 0;\n(m1 % 3) -> {\n-0-> {\n7 -> println;\n}\n-_-> {\nloop {\n(c < 2) -> {\n-true-> {\nc -> println;\nc + 1 -> c;\nm2 + 10 -> m2;\n-> loop;\n}\n-false-> {\n(m1 % 2) -> {\n-1-> {\nm2 + 1 -> m2;\n}\n}\n}\n}\n}\n}\n}\n\"after\" -> println;\n}\n";
    assert_eq!(run(src), "0\n1\nafter\n");
    let read = src.replace("\"after\" -> println;", "m2 -> println;");
    assert_eq!(run(&read), "0\n1\n20\n");
}
