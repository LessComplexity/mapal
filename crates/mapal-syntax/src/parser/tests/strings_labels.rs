//! Parser tests: string-literal guard arms and labeled blocks / jumps
//! (ADR-0012) as Mapal-Core forms.

use super::*;

fn arms_of(src: &str) -> Vec<GuardArm> {
    let f = parse_one_fn(src);
    let c = first_chain(&f);
    match &c.stages[0].kind {
        StageKind::Guard(arms) => arms.clone(),
        other => panic!("expected a guard stage, got {other:?}"),
    }
}

#[test]
fn string_arms_parse_clean() {
    let src = "fn m() { s -> { -\"a\"-> 10; -\"\"-> 11; -_-> 20; } -> r; }";
    no_diags(src);
    let arms = arms_of(src);
    match arms[0].discr {
        GuardDiscr::Str(lit) => assert_eq!(&src[lit.start as usize..lit.end as usize], "\"a\""),
        other => panic!("expected a string arm, got {other:?}"),
    }
    match arms[1].discr {
        GuardDiscr::Str(lit) => assert_eq!(&src[lit.start as usize..lit.end as usize], "\"\""),
        other => panic!("expected a string arm, got {other:?}"),
    }
    assert_eq!(arms[2].discr, GuardDiscr::Default);
}

#[test]
fn spaced_string_arm_is_p0005_with_the_literal_kept() {
    // `- "a" ->` is the meant arm, with a fix that keeps the literal's spelling.
    let src = "fn m() { s -> { - \"a\\t\" -> 10; -_-> 20; } -> r; }";
    let out = parse(src);
    let d = out
        .diagnostics
        .iter()
        .find(|d| d.code.0 == "P0005")
        .expect("a P0005");
    assert_eq!(d.fix.as_ref().unwrap().replacement, "-\"a\\t\"->");
    let arms = arms_of(src);
    assert!(matches!(arms[0].discr, GuardDiscr::Str(_)));
}

/// The codes in source order (lexer and parser).
fn codes_in_order(src: &str) -> Vec<&'static str> {
    parse(src).diagnostics.iter().map(|d| d.code.0).collect()
}

#[test]
fn an_unclosed_arm_literal_is_l0002_first_and_no_block_stage() {
    // `-"a-> 1;`: the literal runs to the line's end — no guard lexeme. The
    // block holds no arm, but its first error is the literal's L0002, not
    // the anonymous-block-stage fallback.
    let src = "fn m() {\n    s -> {\n        -\"a-> 1;\n        -_-> 3;\n    } -> r;\n}\n";
    let codes = codes_in_order(src);
    assert_eq!(codes.first(), Some(&"L0002"), "{codes:?}");
    assert!(!codes.contains(&"P0115"), "{codes:?}");
    // A raw newline inside the literal: the same.
    let src = "fn m() {\n    s -> {\n        -\"a\nb\"-> 1;\n        -_-> 3;\n    } -> r;\n}\n";
    let codes = codes_in_order(src);
    assert_eq!(codes.first(), Some(&"L0002"), "{codes:?}");
    assert!(!codes.contains(&"P0115"), "{codes:?}");
    // A closed literal in a statement block stage still draws P0115.
    let src = "fn m() { s -> { -\"a\"; 1 } -> r; }";
    assert!(pcodes(src).contains(&"P0115"), "{:?}", pcodes(src));
}

#[test]
fn stray_string_guard_is_p0004() {
    let src = "fn m() { -\"a\"-> x; }";
    assert!(pcodes(src).contains(&"P0004"), "{:?}", pcodes(src));
}

#[test]
fn labeled_loop_with_state_and_ret_parses_clean() {
    no_diags(
        "fn count() -> i32 { mut k: i32 <- 0; :outer { (k < 3) -> { -true-> { k + 1 -> k; \
         -> :outer; } -false-> k -> ret; } } }",
    );
}

#[test]
fn nested_jump_to_an_outer_label_parses_clean() {
    no_diags(
        "fn f() { :a { (c) -> { -true-> { :b { (d) -> { -true-> -> :b; -false-> -> :a; } } } \
         -false-> x -> ret; } } }",
    );
}

#[test]
fn colon_loop_is_one_p0110_each() {
    // `:loop { … }` and `-> :loop`: the keyword loop is the block labeled
    // `loop` — one diagnostic per spelling, parsed as `loop { … }` / `-> loop`.
    let src = "fn m() { mut i: i32 <- 0; :loop { (i < 3) -> { -true-> { i + 1 -> i; \
               -> :loop; } -false-> i -> println; } } }";
    assert_eq!(pcodes(src), vec!["P0110", "P0110"], "{:?}", pcodes(src));
    let f = parse_one_fn(src);
    let Some(BlockItem::Stmt(Stmt {
        kind: StmtKind::Loop(l),
        ..
    })) = f.body.items.get(1)
    else {
        panic!("the block parses as a loop: {:?}", f.body.items);
    };
    assert!(matches!(l.label, LoopLabel::Loop(_)));
}

#[test]
fn a_labeled_block_takes_a_compute_type() {
    // ADR-0041 D2: `:label: compute { … }`, as `loop: compute { … }` (and the
    // spaced `:label : compute`).
    for src in [
        "fn m() { mut i: i32 <- 0; :acc: bf16 | f32 { (i < 3) -> { -true-> { i + 1 -> i; \
         -> :acc; } -false-> i -> println; } } }",
        "fn m() { mut i: i32 <- 0; :acc : bf16 | f32 { (i < 3) -> { -true-> { i + 1 -> i; \
         -> :acc; } -false-> i -> println; } } }",
    ] {
        no_diags(src);
        let f = parse_one_fn(src);
        let Some(BlockItem::Stmt(Stmt {
            kind: StmtKind::Loop(l),
            ..
        })) = f.body.items.get(1)
        else {
            panic!("a labeled block: {:?}", f.body.items);
        };
        assert!(matches!(l.label, LoopLabel::Custom(_)));
        let c = l.body.compute.expect("a compute type");
        assert!(c.bf16 && c.f32 && !c.tf32 && !c.f16);
    }
}

#[test]
fn likely_label_mistakes_are_one_p0110_each() {
    // `:outer loop { … }`: the label is the loop's introducer.
    let src = "fn m() { mut i: i32 <- 0; :outer loop { (i < 3) -> { -true-> { i + 1 -> i; \
               -> :outer; } -false-> i -> println; } } }";
    assert_eq!(pcodes(src), vec!["P0110"], "{:?}", pcodes(src));
    let f = parse_one_fn(src);
    assert!(matches!(
        f.body.items.get(1),
        Some(BlockItem::Stmt(Stmt {
            kind: StmtKind::Loop(LoopStmt {
                label: LoopLabel::Custom(_),
                ..
            }),
            ..
        }))
    ));
    // A keyword is no label: once at the block, once at its jump.
    let src = "fn m() { mut i: i32 <- 0; :ret { (i < 3) -> { -true-> { i + 1 -> i; \
               -> :ret; } -false-> i -> println; } } }";
    assert_eq!(pcodes(src), vec!["P0110", "P0110"], "{:?}", pcodes(src));
}
