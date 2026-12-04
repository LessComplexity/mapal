//! ADR-0053 G5, the user's decision (2026-12-04): work written before a guard
//! runs where written. A line above a guard belongs to the enclosing scope:
//! it runs there whether or not the arm that reads it is taken, and if it can
//! trap it traps there. Total work may still run lazily with an arm
//! (unobservable); work that may trap or not end never moves into one — by
//! ownership (`guard_fence`) or by a rewrite (map fusion into a later arm's
//! map).

use super::*;

/// The run-time `one` the probes build their arguments from (no
/// compile-time evaluation folds them).
const ONE: &str = "fn main() {
    -> time -> t;
    (t >= 0.0) -> {
        -true-> 1;
        -false-> 0;
    } -> one;
";

/// `fns`, then a `main` printing `call` (its arguments scaled by `one`).
fn prog(fns: &str, call: &str) -> String {
    format!("{fns}\n{ONE}    {call} -> println;\n}}\n")
}

/// Every walk (raw, rewritten, statically folded then rewritten) traps.
fn traps(src: &str) {
    for (arm, ir) in arms(src) {
        assert!(validate(&ir).is_empty(), "{arm}: {:?}", validate(&ir));
        let r = run(&ir, BUDGET);
        assert!(
            matches!(r.outcome, Outcome::Trapped(_)),
            "{arm}: {:?}, want a trap\n{src}",
            r.outcome
        );
    }
}

/// `10 / z` written before a guard, read only by its true arm — as the arm's
/// value (`b9`'s `g`) or by an unused line of it (`b9f`). Before the
/// decision the consumer closure made it the arm's: untaken, it never ran.
/// Now it runs where written: with `z = 0` every walk traps whichever arm is
/// taken; with `z = 5` the untaken arm's value is the false arm's.
#[test]
fn a_division_before_a_guard_runs_where_written() {
    let live = "fn g(c: bool, z: i32) -> i32 {
    10 / z -> q;
    c -> {
        -true-> q + 1;
        -false-> 2;
    } -> ret;
}
";
    let unused_line = "fn g(c: bool, z: i32) -> i32 {
    10 / z -> q;
    c -> {
        -true-> {
            q + 1 -> w;
            1
        }
        -false-> 2;
    } -> ret;
}
";
    for fns in [live, unused_line] {
        traps(&prog(fns, "(one == 0, 0 * one) -> g"));
        traps(&prog(fns, "(one == 1, 0 * one) -> g"));
        untaken(&prog(fns, "(one == 0, 5 * one) -> g"), "2\n");
        // The fact: the division is no arm's work.
        let ir = lower(&prog(fns, "(one == 0, 5 * one) -> g"));
        let g = func(&ir, "g");
        let q = writer(&ir, g, "q", is_div);
        assert!(owner(&ir, g, q).is_none(), "q runs where written\n{fns}");
    }
}

/// A map written before a guard whose body may trap (`10 / (x - 3)`), read
/// only by a map in the guard's arm: map fusion would put both in the arm's
/// map, where the division ran only when the arm is taken. It fuses no
/// such map into a later arm's (`functor_laws.rs`), so every walk traps
/// with the arm untaken; a total producer still fuses.
#[test]
fn map_fusion_keeps_a_map_that_may_trap_where_written() {
    let fns = |body: &str| {
        format!(
            "fn f(c: bool, xs: [i32; 8]) -> i32 {{
    xs -> map {{
        x -> {body}
    }} -> ys;
    c -> {{
        -true-> {{
            ys -> map {{
                y -> y + 1
            }} -> zs;
            zs[0]
        }}
        -false-> 7;
    }} -> ret;
}}
"
        )
    };
    let call = "8 -> iota -> p;
    p -> map {
        i -> i * one
    } -> xs;
    (one == 0, xs) -> f";
    traps(&prog(&fns("10 / (x - 3)"), call));
    untaken(&prog(&fns("x * 3"), call), "7\n");
    // The total producer fuses with the arm's map: one map is left in `f`'s
    // place (inlined into `main`, beside `main`'s own `xs`).
    let maps = |src: &str| {
        let ir = mapal_rewrite::rewrite(lower(src)).ir;
        let f = ir.entry();
        ir.topo_order(f)
            .into_iter()
            .filter(|&m| matches!(ir.morphism(m).unwrap().op, Operation::Map { .. }))
            .count()
    };
    assert!(
        maps(&prog(&fns("x * 3"), call)) < maps(&prog(&fns("10 / (x - 3)"), call)),
        "a total producer fuses into the arm's map, one that may trap does not"
    );
}
