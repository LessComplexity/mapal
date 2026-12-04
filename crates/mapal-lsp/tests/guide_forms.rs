//! Drift-map D8.2 / D8.4 / D8.5 through the language server: the guide's
//! three programs (`docs/guide/programs/`) report no diagnostic; what stays
//! illegal is reported as the compiler reports it (code, span, message); an
//! arrow back resolves to its block's label and hovers as "another trip";
//! a `mut` written in an arm resolves to its declaration before the guard.

use mapal_lsp::Analysis;
use mapal_lsp::analysis::{Class, DefKind};
use mapal_lsp::server::{compile_diagnostics, hover_def};

fn guide(name: &str) -> String {
    let path = format!(
        "{}/../../docs/guide/programs/{name}.mapal",
        env!("CARGO_MANIFEST_DIR")
    );
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"))
}

#[test]
fn the_guide_programs_report_no_diagnostic() {
    for name in ["carry-out", "countdown", "labels"] {
        let ds = compile_diagnostics(&guide(name));
        assert!(ds.is_empty(), "{name}: {ds:?}");
    }
}

/// The arrow back after a guard's `}` is the next step, with or without a
/// `;` between them, and steps after the deciding guard run on every trip.
#[test]
fn an_arrow_back_after_a_guard_reports_no_diagnostic() {
    for sep in ["", ";"] {
        let src = format!(
            "fn main() {{\n    mut k: i32 <- 0;\n    mut s: i32 <- 0;\n    loop {{\n        (k < 3) -true-> {{\n            (k < 9) -true-> {{\n                k + 1 -> k;\n            }}{sep}\n            -> loop;\n        }}\n        s + k -> s;\n    }}\n    s -> println;\n}}\n"
        );
        let ds = compile_diagnostics(&src);
        assert!(ds.is_empty(), "{ds:?}\n{src}");
    }
}

#[test]
fn what_stays_illegal_is_reported_as_the_compiler_reports_it() {
    let cases = [
        // An arrow back no guard arm stands before.
        (
            "L1304",
            "fn main() {\n    mut k: i32 <- 0;\n    :o {\n        k + 1 -> k;\n        -> :o;\n    }\n}\n",
        ),
        // An arrow back chained onto a value.
        (
            "L1304",
            "fn main() {\n    mut k: i32 <- 0;\n    loop {\n        (k < 3) -true-> {\n            k + 1 -> k -> loop;\n        }\n    }\n}\n",
        ),
        // `-> loop` no `loop { … }` encloses: in a guard arm, in a helper.
        (
            "L1505",
            "fn main() {\n    mut i: i32 <- 0;\n    (i < 3) -true-> {\n        i + 1 -> i;\n        -> loop;\n    }\n    i -> println;\n}\n",
        ),
        (
            "L1505",
            "fn f(x: i32) -> i32 {\n    mut i: i32 <- x;\n    (i < 3) -true-> {\n        i + 1 -> i;\n        -> loop;\n    }\n    i\n}\n\nfn main() {\n    1 -> f -> println;\n}\n",
        ),
        // Every arm continues the block.
        (
            "L1409",
            "fn main() {\n    mut k: i32 <- 0;\n    loop {\n        (k < 3) -> {\n            -true-> {\n                k + 1 -> k;\n                -> loop;\n            }\n            -false-> {\n                -> loop;\n            }\n        }\n    }\n}\n",
        ),
        // A name made inside an arm, read after the guard.
        (
            "L1101",
            "fn main() {\n    3 -> s;\n    (s > 2) -true-> {\n        7 -> made;\n        made -> println;\n    }\n    made -> println;\n}\n",
        ),
        // `-> ret` in an arm that is no leaving arm.
        (
            "L1405",
            "fn f(n: i32) -> i32 {\n    mut i: i32 <- 0;\n    loop {\n        (i < n) -> {\n            -true-> {\n                i + 1 -> i;\n                -> loop;\n            }\n            -false-> i -> ret;\n        }\n        i -> println;\n    }\n}\n\nfn main() {\n    3 -> f -> println;\n}\n",
        ),
    ];
    for (code, src) in cases {
        let po = mapal_syntax::parse(src);
        assert!(po.diagnostics.is_empty(), "{:?}\n{src}", po.diagnostics);
        let want = mapal_lower::lower(src, &po.program).expect_err(code);
        assert!(want.iter().any(|d| d.code.0 == code), "{want:?}\n{src}");
        let got = compile_diagnostics(src);
        assert_eq!(got.len(), want.len(), "{got:?}");
        for (g, w) in got.iter().zip(&want) {
            assert_eq!(
                (g.code.0, g.span, &g.message),
                (w.code.0, w.span, &w.message),
                "{src}"
            );
        }
    }
}

#[test]
fn an_arrow_back_resolves_to_its_label_and_a_write_to_its_mut() {
    let text = guide("labels");
    let a = Analysis::new(&text);
    for label in ["rows", "columns"] {
        let arrow = format!("-> :{label};");
        let at = text.find(&arrow).expect("the arrow back") + 4;
        let def = a.def_at(at as u32).expect("the arrow names the label");
        assert_eq!(a.defs[def].kind, DefKind::Label);
        assert_eq!(a.defs[def].name, label);
        // The label's own occurrence and the arrow's: one definition.
        assert_eq!(a.occurrences(def).count(), 2, "`:{label}`");
        let hover = hover_def(&a, def);
        assert!(
            hover.contains(&format!(":{label} {{ … }}")) && hover.contains("has another trip"),
            "{hover}"
        );
    }
    // `pairs + 1 -> pairs;` in the inner arm writes `main`'s `mut pairs`.
    let decl = text.find("mut pairs").expect("the declaration") + 4;
    let write = text.find("-> pairs;").expect("the write") + 3;
    let def = a.def_at(write as u32).expect("the write names the mut");
    assert_eq!(a.def_at(decl as u32), Some(def));
    let occ = a.occ_at(write as u32).expect("an occurrence");
    assert_eq!(a.class_of(occ), Some(Class::Rebind));
    // And the read after the loops is the same name (drift-map D8.5).
    let read = text.rfind("pairs -> println").expect("the read");
    assert_eq!(a.def_at(read as u32), Some(def));
}
