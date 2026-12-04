//! L1414 (ADR-0053 D5): an unused value in a guard arm is a **warning** (the
//! user's decision of 2026-12-04; it was drafted as an error). The line runs
//! when its arm is taken, and only then (the arm stamp); the program is
//! accepted. One warning per unused binding — a value read only by other
//! unused lines is reported at the last of them — and none for an unused
//! value written outside every arm.

use mapal_check::check;
use mapal_syntax::{Diagnostic, Severity};

fn check_src(src: &str) -> Vec<Diagnostic> {
    let po = mapal_syntax::parse(src);
    assert!(po.diagnostics.is_empty(), "parse: {:?}", po.diagnostics);
    let ir = mapal_lower::lower(src, &po.program).unwrap_or_else(|d| panic!("lower: {d:?}"));
    check(src, &po.program, &ir)
}

/// The L1414 warnings of `src`, by the name each reports (and no error).
fn unused(src: &str) -> Vec<String> {
    let ds = check_src(src);
    assert!(
        ds.iter().all(|d| d.severity == Severity::Warning),
        "accepted: {ds:?}"
    );
    ds.iter()
        .map(|d| {
            assert_eq!(d.code.0, "L1414");
            let name = d.message.split('`').nth(1).expect("a quoted name");
            // The span is on the line that binds it.
            let line = src[..d.span.start as usize].lines().count().max(1);
            let text = src.lines().nth(line - 1).unwrap_or("");
            assert!(text.contains(&format!("-> {name}")), "{name} at {text:?}");
            name.to_string()
        })
        .collect()
}

fn f_with(arm: &str) -> String {
    format!(
        "fn f(c: bool, d: i32) -> i32 {{
    d + 1 -> pre;
    c -> {{
        -true-> {{
            {arm}
        }}
        -false-> 7;
    }} -> ret;
}}

fn main() {{
    (false, 0) -> f -> println;
}}
"
    )
}

#[test]
fn an_unused_value_in_an_arm_is_a_warning() {
    assert_eq!(unused(&f_with("10 / d -> q;\n            5")), ["q"]);
    // Total too: every unused value of an arm.
    assert_eq!(unused(&f_with("d * 2 -> q;\n            5")), ["q"]);
}

#[test]
fn a_value_the_arm_reads_is_no_warning() {
    assert!(unused(&f_with("10 / d -> q;\n            q + 1")).is_empty());
}

#[test]
fn a_chain_of_unused_values_is_one_warning_at_its_end() {
    assert_eq!(
        unused(&f_with(
            "100 / d -> q;\n            q + 1 -> x;\n            x * 2 -> y;\n            q"
        )),
        ["y"]
    );
}

#[test]
fn a_nested_arm_s_unused_value_is_one_warning() {
    let arm = "(d > 0) -> {
                -true-> {
                    10 / d -> u;
                    1
                }
                -false-> 2;
            }";
    assert_eq!(unused(&f_with(arm)), ["u"]);
}

#[test]
fn an_unused_value_outside_every_arm_is_not_l1414() {
    let src = "fn main() {
    7 -> unused;
    1 -> println;
}
";
    assert!(check_src(src).is_empty());
}
