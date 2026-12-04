//! Drift-map D8.2 / D8.4 / D8.5, compiled: a guard arm writing a `mut`
//! declared before the guard, the arrow back as a statement (the one-arm
//! routing guard, the flag form, an inner block's arrow to an enclosing one)
//! and a `mut` read after its loop. The guide's three programs
//! (`docs/guide/programs/{carry-out,countdown,labels}.mapal`) print their
//! recorded outputs, and generated programs (`testgen::guide_forms_strategy`)
//! their model's: raw, rewritten and statically folded then rewritten, at
//! `-O0` and `-O2` — what the interpreter prints (`mapal-rewrite`'s
//! `testgen_guide_forms`).

use super::effect_arms::{graphs, native_prints};
use super::*;

#[test]
fn differential_guide_programs() {
    let Some(clang) = clang() else {
        return;
    };
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../docs/guide/programs");
    let cases: Vec<(&str, String, String)> = ["carry-out", "countdown", "labels"]
        .into_iter()
        .map(|name| {
            let read =
                |f: String| std::fs::read_to_string(&f).unwrap_or_else(|e| panic!("{f}: {e}"));
            (
                name,
                read(format!("{dir}/{name}.mapal")),
                read(format!("{dir}/{name}.expected.txt")),
            )
        })
        .collect();
    testgen::par_check(&cases, |_, (name, src, want)| {
        for (arm, ir) in graphs(src) {
            assert_eq!(run(&ir, BUDGET).output, *want, "{name}/{arm}: the oracle");
            native_prints(&clang, &ir, want, 0, false, &format!("guide-{name}-{arm}"));
        }
    });
}

/// `MAPAL_GUIDE_FORMS_NATIVE` programs (default 12).
#[test]
fn differential_generated_guide_forms() {
    let Some(clang) = clang() else {
        return;
    };
    let n = std::env::var("MAPAL_GUIDE_FORMS_NATIVE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(12);
    let progs = testgen::draw(testgen::guide_forms_strategy, 87, n);
    testgen::par_check(&progs, |i, p| {
        let src = mapal_syntax::format_source(&p.src()).expect("formats");
        let want = p.expect();
        for (arm, ir) in graphs(&src) {
            let rr = run(&ir, BUDGET);
            assert!(
                matches!(rr.outcome, Outcome::Done(_)),
                "gf{i}/{arm}: {:?}\n{src}",
                rr.outcome
            );
            assert_eq!(rr.output, want, "gf{i}/{arm}\n{src}");
            native_prints(&clang, &ir, &want, 0, false, &format!("gf{i}-{arm}"));
        }
    });
}
