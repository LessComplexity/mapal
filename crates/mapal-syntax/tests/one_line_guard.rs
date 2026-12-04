//! ADR-0053 D3 / D10: the one-line guard `s -3-> { … }` and its chained arrows
//! — the lexer's second gate, the parser's stage, the formatter's layout, and
//! the corpus pin that no committed source reads differently.

use mapal_syntax::{
    ArmPayload, BlockItem, GuardDiscr, GuardKind, Item, StageKind, StmtKind, TokenKind,
    format_source, lex, parse,
};

fn kinds(source: &str) -> Vec<TokenKind> {
    lex(source).tokens.into_iter().map(|t| t.kind).collect()
}

/// The guard tokens of `source` and the kinds before them.
fn guards_after(source: &str) -> Vec<Option<TokenKind>> {
    let ks = kinds(source);
    (0..ks.len())
        .filter(|&i| matches!(ks[i], TokenKind::Guard(_)))
        .map(|i| i.checked_sub(1).map(|j| ks[j]))
        .collect()
}

#[test]
fn the_one_line_gate_lexes_a_guard_after_an_operand_on_its_line() {
    use TokenKind::*;
    let g = |k| Guard(k);
    assert_eq!(
        kinds("s -3-> {")[..3],
        [Ident, g(GuardKind::Int(3)), LBrace]
    );
    assert_eq!(
        kinds("s\t-3->\t{")[..3],
        [Ident, g(GuardKind::Int(3)), LBrace]
    );
    assert_eq!(kinds("s -3->{")[..3], [Ident, g(GuardKind::Int(3)), LBrace]);
    assert_eq!(
        kinds("(c) -true-> {")[2..5],
        [RParen, g(GuardKind::True), LBrace]
    );
    assert_eq!(
        kinds("xs[i] -false-> {")[3..6],
        [RBracket, g(GuardKind::False), LBrace]
    );
    assert_eq!(
        kinds("s -\"a\"-> {")[..3],
        [Ident, g(GuardKind::Str), LBrace]
    );
    assert_eq!(kinds("3 -_-> {")[..3], [Int, g(GuardKind::Default), LBrace]);
    assert_eq!(
        kinds("true -true-> {")[..3],
        [KwTrue, g(GuardKind::True), LBrace]
    );
    // The accepted wart (D10): a space before the minus, none after.
    assert_eq!(
        kinds("x -1-> {")[..3],
        [Ident, g(GuardKind::Int(1)), LBrace]
    );
}

#[test]
fn every_other_reading_is_unchanged() {
    use TokenKind::*;
    // No space before the `-`: subtraction into a block stage, as before.
    assert_eq!(kinds("s-3->{")[..5], [Ident, Minus, Int, Arrow, LBrace]);
    // No `{` after the arrow: a stage.
    assert_eq!(kinds("s -3-> x")[..4], [Ident, Minus, Int, Arrow]);
    assert_eq!(kinds("a - 3 -> {")[..4], [Ident, Minus, Int, Arrow]);
    assert_eq!(kinds("a-1->c")[..4], [Ident, Minus, Int, Arrow]);
    // A newline (or a comment) between the operand and the arrow.
    assert_eq!(kinds("s\n-3-> {")[..4], [Ident, Minus, Int, Arrow]);
    assert_eq!(kinds("s // c\n -3-> {")[..4], [Ident, Minus, Int, Arrow]);
    // The block on the next line.
    assert_eq!(kinds("s -3->\n{")[..4], [Ident, Minus, Int, Arrow]);
    // After `}` (not an operand end) the statement gate keeps its reading.
    assert_eq!(kinds("{ } -3-> {")[2], Guard(GuardKind::Int(3)));
    assert_eq!(kinds("{ -7->x;")[1], Guard(GuardKind::Int(7)));
    // An operand end other than a name, literal, `)` or `]`: none.
    assert_eq!(kinds("-> -3-> {")[..4], [Arrow, Minus, Int, Arrow]);
}

/// `main`'s statements.
fn main_items(source: &str) -> Vec<BlockItem> {
    let out = parse(source);
    assert!(out.diagnostics.is_empty(), "{:?}", out.diagnostics);
    let Item::Fn(fd) = &out.program.items[0] else {
        panic!("a function");
    };
    let mut items = fd.body.items.clone();
    if let Some(t) = &fd.body.tail {
        items.push(BlockItem::Stmt(mapal_syntax::Stmt {
            kind: StmtKind::Chain(t.clone()),
            span: t.span,
        }));
    }
    items
}

fn stage_of(item: &BlockItem) -> &mapal_syntax::Stage {
    let BlockItem::Stmt(s) = item else {
        panic!("a statement");
    };
    let StmtKind::Chain(c) = &s.kind else {
        panic!("a chain");
    };
    &c.stages[0]
}

#[test]
fn a_one_line_guard_is_one_guard_stage_and_its_chained_arrows_its_arms() {
    let items = main_items(
        "fn main() {\n    s -3-> { 7 -> println; }\n    c -true-> { 1 -> println; } -false-> { 0 -> println; }\n    t -\"a\"-> { } -\"b\"-> { } -_-> { }\n    s -> { -3-> { 7 -> println; } }\n}\n",
    );
    let arms = |i: usize| match &stage_of(&items[i]).kind {
        StageKind::Guard(arms) => arms
            .iter()
            .map(|a| {
                assert!(matches!(a.payload, ArmPayload::Block(_)));
                a.discr
            })
            .collect::<Vec<_>>(),
        k => panic!("a guard stage: {k:?}"),
    };
    assert_eq!(arms(0), [GuardDiscr::Int(3)]);
    assert_eq!(arms(1), [GuardDiscr::True, GuardDiscr::False]);
    assert_eq!(arms(2).len(), 3);
    assert_eq!(arms(2)[2], GuardDiscr::Default);
    for (i, item) in items.iter().take(3).enumerate() {
        assert!(stage_of(item).is_one_line_guard(), "{i}");
    }
    // The block form is no one-line guard.
    assert!(!stage_of(&items[3]).is_one_line_guard());
}

#[test]
fn a_one_line_guard_after_a_stage_and_before_one_parses() {
    // The scrutinee is the chain so far; a stage after it is lowering's L1411.
    let items = main_items("fn main() {\n    x -> log -3-> { 1 -> println; } -> r;\n}\n");
    let BlockItem::Stmt(s) = &items[0] else {
        panic!()
    };
    let StmtKind::Chain(c) = &s.kind else {
        panic!()
    };
    assert_eq!(c.stages.len(), 3);
    assert!(c.stages[1].is_one_line_guard());
}

fn codes(source: &str) -> Vec<(String, String)> {
    parse(source)
        .diagnostics
        .into_iter()
        .map(|d| (d.code.0.to_string(), d.message))
        .collect()
}

#[test]
fn misplaced_arrows_say_what_a_one_line_guard_wants() {
    // Each P0004 names the cause alone: the block its recovery reads draws no
    // P0115 (anonymous block stage) after it.
    let only = |d: &[(String, String)]| d.iter().all(|(c, _)| c == "P0004");
    // A next arm on the next line: P0004, with the same-line rule.
    let d = codes(
        "fn main() {\n    s -3-> {\n        7 -> println;\n    }\n    -4-> {\n        8 -> println;\n    }\n}\n",
    );
    assert_eq!(d[0].0, "P0004");
    assert!(d[0].1.contains("follows its `}` on the same line"), "{d:?}");
    assert!(only(&d), "{d:?}");
    // An arm at a statement start inside the block.
    let d = codes("fn main() {\n    s -3-> { -4-> 1; }\n}\n");
    assert_eq!(d[0].0, "P0004");
    assert!(d[0].1.contains("for several cases write"), "{d:?}");
    let d = codes(
        "fn main() {\n    s -3-> {\n        7 -> println;\n        -4-> { 8 -> println; }\n    }\n}\n",
    );
    assert!(d[0].1.contains("for several cases write"), "{d:?}");
    assert!(only(&d), "{d:?}");
    // After another `}` on its line: bind the value first.
    let d = codes("fn main() {\n    s -> { -true-> 1; -false-> 2; } -3-> { 7 -> println; }\n}\n");
    assert_eq!(d[0].0, "P0004");
    assert!(d[0].1.contains("bind it first"), "{d:?}");
    assert!(only(&d), "{d:?}");
    // A stage of a guard arm's chain: P0016.
    let d = codes(
        "fn main() {\n    c -> {\n        -true-> s -3-> { 7 -> println; }\n        -false-> { 0 -> println; }\n    }\n}\n",
    );
    assert_eq!(d[0].0, "P0016", "{d:?}");
    // In a block arm it is a statement.
    assert!(
        codes("fn main() {\n    c -> {\n        -true-> {\n            s -3-> { 7 -> println; }\n        }\n        -false-> { 0 -> println; }\n    }\n}\n")
            .is_empty()
    );
}

fn stable(source: &str) -> String {
    let f = format_source(source).unwrap_or_else(|e| panic!("{e:?}\n{source}"));
    assert_eq!(format_source(&f).unwrap(), f, "idempotent");
    let t = |s: &str| {
        lex(s)
            .tokens
            .into_iter()
            .map(|t| {
                (
                    t.kind,
                    s[t.span.start as usize..t.span.end as usize].to_string(),
                )
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(t(source), t(&f), "tokens");
    f
}

#[test]
fn the_formatter_keeps_the_arrow_after_its_operand_and_chained_arrows_on_the_brace_line() {
    assert_eq!(
        stable("fn main() {\n3 -> s;\ns   -3->{7 -> println;}\n}\n"),
        "fn main() {\n    3 -> s;\n    s -3-> {\n        7 -> println;\n    }\n}\n"
    );
    assert_eq!(
        stable("fn main(){(v > 0) -true-> {\"pos\" -> println;} -false-> {loop{-> :x;}}}"),
        "fn main() {\n    (v > 0) -true-> {\n        \"pos\" -> println;\n    } -false-> {\n        loop {\n            -> :x;\n        }\n    }\n}\n"
    );
    assert_eq!(
        stable(
            "fn main() {\nt -\"a\"-> { s -3-> { 1 -> println; } -4-> { } } -_-> { }\n\"e\" -> println;\n}\n"
        ),
        "fn main() {\n    t -\"a\"-> {\n        s -3-> {\n            1 -> println;\n        } -4-> {\n        }\n    } -_-> {\n    }\n    \"e\" -> println;\n}\n"
    );
    // A chain going on after it (lowering's L1411) keeps its layout too.
    assert_eq!(
        stable("fn main() {\ns -3-> { 1 -> println; } -> r;\n}\n"),
        "fn main() {\n    s -3-> {\n        1 -> println;\n    } -> r;\n}\n"
    );
}

/// Drift-map D8.2 / D8.4: the shapes of the designer's rules of 2026-12-04 —
/// a one-arm guard writing a `mut`, the arrow back among its arm's steps and
/// in a nested guard, a nest of labeled one-arm loops, an arrow back after a
/// guard's `}` — keep their tokens and are stable under `mapal fmt`.
#[test]
fn the_formatter_keeps_the_arrow_back_a_step_of_its_own() {
    assert_eq!(
        stable("fn main(){mut fan: i32 <- 0;(t > 25) -true-> {1 -> fan;}\nfan -> println;}"),
        "fn main() {\n    mut fan: i32 <- 0;\n    (t > 25) -true-> {\n        1 -> fan;\n    }\n    fan -> println;\n}\n"
    );
    assert_eq!(
        stable(
            "fn main(){mut n: i32 <- 3;loop{n -> println;(n > 1) -true-> {-> loop;n - 1 -> n;}}}"
        ),
        "fn main() {\n    mut n: i32 <- 3;\n    loop {\n        n -> println;\n        (n > 1) -true-> {\n            -> loop;\n            n - 1 -> n;\n        }\n    }\n}\n"
    );
    assert_eq!(
        stable(
            "fn main() {\n:rows {(r < 5) -true-> {0 -> c;:columns {(c < r) -true-> {c + 1 -> c;-> :columns;}}\nr + 1 -> r;-> :rows;}}\n}\n"
        ),
        "fn main() {\n    :rows {\n        (r < 5) -true-> {\n            0 -> c;\n            :columns {\n                (c < r) -true-> {\n                    c + 1 -> c;\n                    -> :columns;\n                }\n            }\n            r + 1 -> r;\n            -> :rows;\n        }\n    }\n}\n"
    );
    // The arrow back after a guard's `}` is the next step, with or without a
    // `;` between them (it carries no value: nothing chains it onto the
    // guard). A `;` written there stays; without one the arrow stands at
    // the step's indent, on the keyword loop and on a label.
    let ended = "fn main() {\n    loop {\n        (k < 3) -true-> {\n            (k < 9) -true-> {\n                k + 1 -> k;\n            };\n            -> loop;\n        }\n    }\n}\n";
    assert_eq!(stable(ended), ended);
    let bare = ended.replace("};", "}");
    assert_eq!(stable(&bare), bare);
    assert_eq!(
        stable(&bare.replace("}\n            -> loop", "} -> loop")),
        bare
    );
    let labeled = bare
        .replace("    loop {", "    :o {")
        .replace("-> loop;", "-> :o;");
    assert_eq!(stable(&labeled), labeled);
    for src in [&bare, &labeled] {
        let po = mapal_syntax::parse(src);
        assert!(po.diagnostics.is_empty(), "{:?}", po.diagnostics);
        let dump = format!("{:?}", po.program);
        // The inner guard's chain ends at its `}`: the jump heads its own.
        assert!(
            dump.contains("Chain { head: None, stages: [Stage {")
                && dump.matches("LoopJump").count() == 1,
            "{dump}"
        );
    }
}

/// Committed Mapal sources: bounded, nonrecursive reads of the directories that
/// hold them, and the `flow` / `mapal` blocks of the documents (never a walk
/// of archived worktrees, vendored libraries or generated bundles).
fn corpus() -> Vec<(String, String)> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut out = Vec::new();
    for dir in [
        "examples",
        "benches/algorithms",
        "benches/algorithms/ladder",
        "benches/shapes",
        "benches/matmul",
        "benches/nn",
        "benches/sme",
        "docs/exposition",
        "crates/backends/llvm/tests/structure",
        "crates/backends/llvm/tests/fixtures",
        "crates/backends/llvm/tests/fixtures/read",
        "crates/mapal-syntax/tests/fixtures",
        "crates/mapal-lsp/tests/programs",
        "editors/test",
    ] {
        for e in std::fs::read_dir(root.join(dir)).unwrap() {
            let p = e.unwrap().path();
            if p.extension().and_then(|s| s.to_str()) == Some("mapal") {
                out.push((
                    p.display().to_string(),
                    std::fs::read_to_string(&p).unwrap(),
                ));
            }
        }
    }
    for dir in ["docs", "docs/decisions", "docs/spec"] {
        for e in std::fs::read_dir(root.join(dir)).unwrap() {
            let p = e.unwrap().path();
            if p.extension().and_then(|s| s.to_str()) != Some("md") {
                continue;
            }
            let text = std::fs::read_to_string(&p).unwrap();
            let mut block: Option<String> = None;
            for line in text.lines() {
                let fence = line.trim_start();
                match &mut block {
                    None if fence == "```flow" || fence == "```mapal" => {
                        block = Some(String::new())
                    }
                    Some(b) if fence.starts_with("```") => {
                        out.push((p.display().to_string(), std::mem::take(b)));
                        block = None;
                    }
                    Some(b) => {
                        b.push_str(line);
                        b.push('\n');
                    }
                    None => {}
                }
            }
        }
    }
    // A one-off sweep may add a directory of sources (`MAPAL_LEX_CORPUS`).
    if let Ok(dir) = std::env::var("MAPAL_LEX_CORPUS") {
        for e in std::fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            out.push((
                p.display().to_string(),
                std::fs::read_to_string(&p).unwrap(),
            ));
        }
    }
    out
}

/// The sources that write the one-line guard on purpose: its decision, the
/// syntax reference and the editors' fixture.
const NEW_FORMS: [&str; 3] = [
    "ADR-0053-effectful-guard-arms.md",
    "docs/syntax.md",
    "editors/test/fixture.mapal",
];

/// D10's corpus pin: the one-line gate makes a guard only after an operand
/// end, where the statement gate never did — so a source in which no guard
/// follows an operand end lexes exactly as before, and no source but those
/// writing the new form on purpose has one.
#[test]
fn no_committed_source_reads_differently() {
    let corpus = corpus();
    assert!(
        corpus.len() >= 400,
        "corpus unexpectedly small: {}",
        corpus.len()
    );
    let mut guards = 0;
    for (path, source) in &corpus {
        if NEW_FORMS.iter().any(|n| path.ends_with(n)) {
            continue;
        }
        for prev in guards_after(source) {
            guards += 1;
            assert!(
                !prev.is_some_and(TokenKind::ends_operand),
                "{path}: a guard arrow after an operand now reads as a one-line guard"
            );
        }
    }
    assert!(guards > 1000, "the corpus holds guards: {guards}");
    eprintln!(
        "lex corpus: {} sources, {guards} guard arrows, none after an operand",
        corpus.len()
    );
}
