//! ADR-0012: a labeled loop keeps the loop facts its one-level twin has. A
//! loop whose exit jumps to an enclosing label is outlined into its own
//! function; a value the call site knows as a constant (the counter's reset
//! `0 -> j`) is that function's own constant, so its loop starts where the
//! twin's does, and the exit arm's steps (the outer counter's advance) run
//! after the call, so the outer loop's counter stays affine in its state.
//! Each routing form (`<` on `-true->`, `>=` / `==` / `!=` on `-false->`,
//! flipped operands, a default exit arm) is counted by `trip_split` and its
//! counter ranged by `bounds_proof`, standalone and outlined alike; values
//! on the oracle.

mod common;
use common::lower_ok;
use mapal_ir::{CategoryIr, FuncId, Operation, Ty};

/// The routing forms: (condition, jump pole, exit pole).
const FORMS: [(&str, &str, &str); 6] = [
    ("j < 4", "-true->", "-false->"),
    ("j >= 4", "-false->", "-true->"),
    ("j == 4", "-false->", "-true->"),
    ("4 > j", "-true->", "-false->"),
    ("j != 4", "-true->", "-false->"),
    ("j < 4", "-true->", "-_->"),
];

/// One loop over `a[j]`, alone in `g`.
fn standalone(cond: &str, jump: &str, exit: &str) -> String {
    format!(
        "fn g(a: [i32; 4]) -> i32 {{
    mut j: i32 <- 0;
    mut s: i32 <- 0;
    :inner {{
        ({cond}) -> {{
            {jump} {{
                s + a[j] -> s;
                j + 1 -> j;
                -> :inner;
            }}
            {exit} s -> ret;
        }}
    }}
}}

fn main() {{
    [1, 2, 3, 4] -> g -> println;
}}
"
    )
}

/// The same loop inside `:outer` (three trips), its exit advancing the outer
/// counter and jumping back to `:outer`; the exit arm reads a body local.
fn nested(cond: &str, jump: &str, exit: &str) -> String {
    format!(
        "fn g(a: [i32; 4]) -> i32 {{
    mut i: i32 <- 0;
    mut j: i32 <- 0;
    mut s: i32 <- 0;
    :outer {{
        (i < 3) -> {{
            -true-> {{
                0 -> j;
                :inner {{
                    j * 10 -> t;
                    ({cond}) -> {{
                        {jump} {{
                            s + a[j] * (i + 1) -> s;
                            j + 1 -> j;
                            -> :inner;
                        }}
                        {exit} {{
                            s + t -> s;
                            i + 1 -> i;
                            -> :outer;
                        }}
                    }}
                }}
            }}
            -false-> s -> ret;
        }}
    }}
}}

fn main() {{
    [1, 2, 3, 4] -> g -> println;
}}
"
    )
}

fn func(ir: &CategoryIr, name: &str) -> FuncId {
    ir.funcs()
        .find(|(_, d)| d.name == name)
        .map(|(f, _)| f)
        .unwrap_or_else(|| panic!("no function `{name}`"))
}

/// `f`'s loops' trip intervals and whether every `Index` of it is proven.
fn facts(ir: &CategoryIr, f: FuncId) -> (Vec<(i64, i64)>, bool) {
    let trips = ir.trip_split(f).iter().map(|t| (t.lo, t.hi)).collect();
    let bp = ir.bounds_proof(f);
    let def = ir.func(f).unwrap();
    let reads: Vec<_> = def
        .morphisms
        .iter()
        .copied()
        .filter(|&m| ir.morphism(m).is_some_and(|x| x.op == Operation::Index))
        .collect();
    assert!(!reads.is_empty(), "`{}` reads the array", def.name);
    (trips, reads.iter().all(|&m| bp.proven(m)))
}

fn oracle(src: &str) -> String {
    let rr = mapal_interp::run(&lower_ok(src), 10_000_000);
    assert!(
        matches!(rr.outcome, mapal_interp::Outcome::Done(_)),
        "{:?}",
        rr.outcome
    );
    rr.output
}

#[test]
fn every_routing_form_is_a_counted_proven_loop() {
    for (cond, jump, exit) in FORMS {
        let src = standalone(cond, jump, exit);
        let ir = lower_ok(&src);
        assert_eq!(
            facts(&ir, func(&ir, "g")),
            (vec![(0, 4)], true),
            "{cond}\n{src}"
        );
        assert_eq!(oracle(&src), "10\n", "{cond}");
    }
}

#[test]
fn an_outlined_loop_keeps_its_twin_facts() {
    for (cond, jump, exit) in FORMS {
        let twin = lower_ok(&standalone(cond, jump, exit));
        let src = nested(cond, jump, exit);
        let ir = lower_ok(&src);
        // The inner loop: its own function, the twin's facts.
        assert_eq!(
            facts(&ir, func(&ir, "g:inner")),
            facts(&twin, func(&twin, "g")),
            "{cond}\n{src}"
        );
        // The outer counter advances in `g`, after the call: counted too.
        assert_eq!(ir.trip_split(func(&ir, "g")).len(), 1, "{cond}\n{src}");
        assert_eq!(ir.trip_split(func(&ir, "g"))[0].hi, 3, "{cond}\n{src}");
        // Σ_i (i+1)·10 + 40 (t at the exit) per outer trip.
        assert_eq!(oracle(&src), "180\n", "{cond}");
    }
}

#[test]
fn the_exit_arm_runs_after_the_call() {
    // The outlined function holds the loop alone: no `i` (assigned only in
    // the exit arm) among what it returns, no constant parameter, and no `j`
    // (reset before every call: nothing reads it after one).
    let ir = lower_ok(&nested("j < 4", "-true->", "-false->"));
    let inner = ir.func(func(&ir, "g:inner")).unwrap();
    let ty = |o| ir.object(o).unwrap().ty.clone();
    let i32 = Ty::i32();
    let a = Ty::Array {
        elem: Box::new(Ty::i32()),
        size: 4,
    };
    // In: (a, i, s) — `j`'s reset is the callee's constant. Out: (s, t),
    // the body's `t` the exit arm reads beside the accumulator.
    assert_eq!(
        ty(inner.input),
        Ty::Tuple(vec![a, i32.clone(), i32.clone()])
    );
    assert_eq!(ty(inner.output), Ty::Tuple(vec![i32.clone(); 2]));
    // The outer loop carries (i, s): `j` is reset before every read.
    let g = func(&ir, "g");
    let merges: Vec<Ty> = ir
        .loop_structure(g)
        .iter()
        .map(|scc| ty(scc.merges[0]))
        .collect();
    assert_eq!(merges, vec![Ty::Tuple(vec![i32.clone(), i32])]);
}

/// The precisions `f`'s products admit, as their `Debug` text (sorted).
fn admitted(ir: &CategoryIr, f: FuncId) -> Vec<String> {
    let mut out: Vec<String> = ir
        .func(f)
        .unwrap()
        .morphisms
        .iter()
        .filter(|&&m| ir.morphism(m).is_some_and(|x| x.op == Operation::Mul))
        .map(|&m| format!("{:?}", ir.precision(m)))
        .collect();
    out.sort();
    out
}

#[test]
fn a_labeled_blocks_compute_type_is_the_keyword_loops() {
    // ADR-0041 D2: `:acc: c { … }` admits what `loop: c { … }` admits — a
    // loop, a block run once and an outlined loop alike.
    let body = |head: &str, jump: &str| {
        format!(
            "fn g(xs: [f32; 4]) -> f32 {{
    mut k: i32 <- 0;
    mut s: f32 <- 0.0;
    {head} {{
        (k < 4) -> {{
            -true-> {{
                s + xs[k] * xs[k] -> s;
                k + 1 -> k;
                {jump}
            }}
            -false-> s -> ret;
        }}
    }}
}}

fn main() {{
    [1.0, 2.0, 3.0, 4.0] -> g -> println;
}}
"
        )
    };
    let lab = lower_ok(&body(":acc: bf16 | f32", "-> :acc;"));
    let kw = lower_ok(&body("loop: bf16 | f32", "-> loop;"));
    let plain = lower_ok(&body(":acc", "-> :acc;"));
    let got = admitted(&lab, func(&lab, "g"));
    assert_eq!(got, admitted(&kw, func(&kw, "g")));
    assert_ne!(got, admitted(&plain, func(&plain, "g")));
    // Run once: `:blk: c { … }` around a product.
    let once = |head: &str| {
        lower_ok(&format!(
            "fn main() {{
    2.0 -> a;
    {head} {{
        a * a -> b;
        b -> println;
    }}
}}
"
        ))
    };
    let (o, p) = (once(":blk: bf16 | f32"), once(":blk"));
    assert_ne!(
        admitted(&o, func(&o, "main")),
        admitted(&p, func(&p, "main"))
    );
    // Outlined: the inner block's own compute type governs its function.
    let nest = |head: &str| {
        lower_ok(&format!(
            "fn g(xs: [f32; 4]) -> f32 {{
    mut i: i32 <- 0;
    mut s: f32 <- 0.0;
    :outer {{
        (i < 2) -> {{
            -true-> {{
                mut k: i32 <- 0;
                {head} {{
                    (k < 4) -> {{
                        -true-> {{
                            s + xs[k] * xs[k] -> s;
                            k + 1 -> k;
                            -> :acc;
                        }}
                        -false-> {{
                            i + 1 -> i;
                            -> :outer;
                        }}
                    }}
                }}
            }}
            -false-> s -> ret;
        }}
    }}
}}

fn main() {{
    [1.0, 2.0, 3.0, 4.0] -> g -> println;
}}
"
        ))
    };
    let (n, q) = (nest(":acc: bf16 | f32"), nest(":acc"));
    assert_eq!(admitted(&n, func(&n, "g:acc")), got);
    assert_ne!(
        admitted(&n, func(&n, "g:acc")),
        admitted(&q, func(&q, "g:acc"))
    );
}
