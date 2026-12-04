//! Nested loops sharing `mut` arrays, compiled (`testgen::nest_arrays_strategy`,
//! programs the rule was not designed on): what the interpreter prints, raw,
//! rewritten and statically folded, at `-O0` and `-O2`, and with the `by-ref`
//! rung off — and the movement the facts require.
//!
//! **Intent.** A nested loop is a function of its own (ADR-0012); the arrays
//! its trips write are arguments it carries through its loop
//! (`CategoryIr::carry_through`). Where the argument is dead after the call
//! (`LastUsePlan`, the rule an in-place `Update` follows) the result stands
//! in the argument's buffer: the call line says `carry=…:inplace`, and no
//! array moves in any trip of any loop — no `memcpy`, no array loaded or
//! stored whole (`trip_copies`). Where the argument is read again (a
//! snapshot of the array kept across the inner loop) or the versions merge
//! under a guard, the one copy the facts require is made (`carry=…:copy`).

use super::effect_arms::graphs;
use super::movement::{emit_by_ref, trip_copies};
use super::*;

/// `MAPAL_NEST_ARRAYS_NATIVE` programs (default 64).
#[test]
fn differential_nests_sharing_arrays() {
    let Some(clang) = clang() else {
        return;
    };
    let n = std::env::var("MAPAL_NEST_ARRAYS_NATIVE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    let progs = testgen::draw(testgen::nest_arrays_strategy, 93, n);
    let counts = testgen::par_check(&progs, |i, p| {
        let src = mapal_syntax::format_source(&p.src()).expect("formats");
        let mut want = None;
        let (mut inplace, mut copy) = (0, 0);
        for (arm, ir) in graphs(&src) {
            let rr = run(&ir, BUDGET);
            assert!(
                matches!(rr.outcome, Outcome::Done(_)),
                "na{i}/{arm}: {:?}\n{src}",
                rr.outcome
            );
            let want = want.get_or_insert(rr.output.clone());
            assert_eq!(rr.output, *want, "na{i}/{arm}: the oracle\n{src}");
            let on = emit_by_ref(&ir, true);
            for (rung, ll) in [("on", &on), ("off", &emit_by_ref(&ir, false))] {
                for opt in ["-O0", "-O2"] {
                    let tag = format!("na{i}-{arm}-{rung}{opt}");
                    let (out, code) = compile_run(&clang, ll, &tag, opt)
                        .unwrap_or_else(|| panic!("{tag}: native run timed out"));
                    assert_eq!(code, 0, "{tag}: exit code\n{src}");
                    assert_eq!(String::from_utf8_lossy(&out), *want, "{tag}\n{src}");
                }
            }
            let (ins, cps) = (on.matches(":inplace").count(), on.matches(":copy").count());
            if p.plain() {
                assert_eq!(cps, 0, "na{i}/{arm}: a call copies its array\n{src}\n{on}");
                assert_eq!(
                    trip_copies(&on),
                    (0, 0),
                    "na{i}/{arm}: an array moves in a trip\n{src}\n{on}"
                );
                if p.nest_writes() {
                    assert!(ins > 0, "na{i}/{arm}: no call in place\n{src}\n{on}");
                }
            }
            inplace += ins;
            copy += cps;
        }
        (inplace, copy, usize::from(p.plain()))
    });
    let sum = counts
        .iter()
        .fold((0, 0, 0), |a, c| (a.0 + c.0, a.1 + c.1, a.2 + c.2));
    println!(
        "nest_arrays compiled: {n} programs, {} plain — {} calls in place, {} with the required copy",
        sum.2, sum.0, sum.1
    );
    assert!(sum.0 > 0 && sum.1 > 0 && sum.2 > 0, "{sum:?}");
}
