//! Drift-map D8.2 / D8.4 / D8.5 — the designer's rules of 2026-12-04 — on
//! generated programs the change was not designed on
//! (`testgen::guide_forms_strategy`):
//!
//! - a guard arm writes a `mut` declared before the guard; after it the name
//!   holds the merge of "written" and "kept";
//! - the arrow back (`-> loop`, `-> :label`) is a statement: its block takes
//!   another trip iff one was reached in the trip, nothing is skipped, twice
//!   means once, an inner block's arrow continues an enclosing one;
//! - a `mut` read after its loop holds its final value; the leaving-arm form
//!   stands beside it.
//!
//! Each program prints its model's output on the interpreter — raw,
//! rewritten, and statically folded then rewritten — every graph validates,
//! every loop of every function is canonical (one merge per SCC, a
//! `loop_plan`), and `mapal fmt` is idempotent on the source. The one-arm
//! loop is the routing-guard loop: the same IR as its two-arm twin, counted
//! by `trip_split` and proven by `bounds_proof` as the leaving-arm twin is.
//! The guide's three programs print their recorded outputs. Compiled:
//! `mapal-backend-llvm`'s `differential::guide_forms`.

mod testgen;

use mapal_interp::{Outcome, run};
use mapal_ir::{CategoryIr, Operation, validate};

const BUDGET: u64 = 20_000_000;

fn lower(src: &str) -> CategoryIr {
    let po = mapal_syntax::parse(src);
    assert!(po.diagnostics.is_empty(), "{:?}\n{src}", po.diagnostics);
    mapal_lower::lower(src, &po.program).unwrap_or_else(|d| {
        let at: Vec<&str> = d
            .iter()
            .map(|d| &src[d.span.start as usize..(d.span.end as usize).min(src.len())])
            .collect();
        panic!("lower: {d:?}\nat {at:?}\n{src}")
    })
}

/// Raw, rewritten, statically folded then rewritten.
fn arms(src: &str) -> [(&'static str, CategoryIr); 3] {
    let (folded, _) = mapal_rewrite::fold_static(lower(src));
    [
        ("raw", lower(src)),
        ("rw", mapal_rewrite::rewrite(lower(src)).ir),
        ("st", mapal_rewrite::rewrite(folded).ir),
    ]
}

fn output(ir: &CategoryIr, tag: &str, src: &str) -> String {
    let r = run(ir, BUDGET);
    assert!(
        matches!(r.outcome, Outcome::Done(_)),
        "{tag}: {:?}\n{src}",
        r.outcome
    );
    r.output
}

/// Every loop of every function canonical; how many there are.
fn canonical_loops(ir: &CategoryIr, tag: &str, src: &str) -> usize {
    let mut n = 0;
    for (f, _) in ir.funcs() {
        for scc in ir.loop_structure(f) {
            assert_eq!(scc.merges.len(), 1, "{tag}: a multi-merge SCC\n{src}");
            assert!(
                ir.loop_plan(f, scc.merges[0]).is_some(),
                "{tag}: a loop without a plan\n{src}"
            );
            n += 1;
        }
    }
    n
}

/// The IR's `Debug` text without source spans.
fn spanless(ir: &CategoryIr) -> String {
    format!("{ir:#?}")
        .lines()
        .filter(|l| {
            let t = l.trim_start();
            !(t.starts_with("start: ") || t.starts_with("end: "))
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// `MAPAL_GUIDE_FORMS_CASES` programs (default 256); `MAPAL_GUIDE_FORMS_DUMP`
/// names a directory to write them to.
#[test]
fn generated_guide_forms_run_their_model() {
    let n = std::env::var("MAPAL_GUIDE_FORMS_CASES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(256);
    let progs = testgen::draw(testgen::guide_forms_strategy, 83, n);
    let counts = testgen::par_count(&progs, |i, p| {
        let src = mapal_syntax::format_source(&p.src())
            .unwrap_or_else(|d| panic!("gf{i}: format {d:?}\n{}", p.src()));
        assert_eq!(
            mapal_syntax::format_source(&src).ok().as_deref(),
            Some(src.as_str()),
            "gf{i}: fmt is idempotent"
        );
        // `MAPAL_GUIDE_FORMS_DUMP=<dir>`: each program and its model's output.
        if let Ok(dir) = std::env::var("MAPAL_GUIDE_FORMS_DUMP") {
            std::fs::write(format!("{dir}/gf{i}.mapal"), &src).expect("dump");
            std::fs::write(format!("{dir}/gf{i}.want"), p.expect()).expect("dump");
        }
        let want = p.expect();
        let mut loops = 0;
        for (arm, ir) in arms(&src) {
            let tag = format!("gf{i}/{arm}");
            assert!(validate(&ir).is_empty(), "{tag}: {:?}", validate(&ir));
            let l = canonical_loops(&ir, &tag, &src);
            if arm == "raw" {
                loops = l;
            }
            assert_eq!(output(&ir, &tag, &src), want, "{tag}\n{src}");
        }
        let k = p.shapes();
        [
            usize::from(loops > 0),
            usize::from(k.arm_writes > 0),
            usize::from(k.nested_arm_writes > 0),
            usize::from(k.partial_writes > 0),
            usize::from(k.canon > 0),
            usize::from(k.canon_mid_arrow > 0),
            usize::from(k.leave > 0),
            usize::from(k.flag_nested > 0),
            usize::from(k.flag_post > 0),
            usize::from(k.outer_arrows > 0),
            usize::from(k.loops_in_arms > 0),
            usize::from(k.nested_loops > 0),
            usize::from(k.resets > 0),
            usize::from(k.printing_loops > 0),
        ]
    });
    let [
        loops,
        arm_writes,
        nested_writes,
        partial,
        canon,
        mid_arrow,
        leave,
        flag_nested,
        flag_post,
        outer,
        in_arms,
        nested,
        resets,
        printing,
    ] = counts;
    eprintln!(
        "{n} programs: {loops} with loops, {arm_writes} writing a `mut` in an arm, \
         {nested_writes} in a nested arm, {partial} with a guard that names one case, {canon} \
         with a one-arm routing guard, {mid_arrow} with steps after its arrow back, {leave} in \
         the leaving-arm form, {flag_nested} with an arrow back in a nested guard, {flag_post} \
         with steps after the deciding guard, {outer} with an arrow to an enclosing block, \
         {in_arms} with loops in guard arms, {nested} with nested loops, {resets} resetting a \
         counter before its loop, {printing} printing in a loop"
    );
    assert!(counts.iter().all(|&c| c > 0), "{counts:?}");
}

/// A counted loop summing `xs[c]`, in five spellings.
fn counted(bound: u32, step: &str, form: u8) -> String {
    let arm = format!("s + xs[c] {step} -> s;\nc + 1 -> c;\n-> :sum;\n");
    let guard = match form {
        // The one-arm guard: the block ends when the arm is not taken.
        0 => format!("(c < {bound}) -true-> {{\n{arm}}}\n"),
        // Its two-arm twin, the leaving arm empty.
        1 => format!("(c < {bound}) -> {{\n-true-> {{\n{arm}}}\n-false-> {{\n}}\n}}\n"),
        // The leaving-arm form: the result named by the arm.
        2 => format!("(c < {bound}) -> {{\n-true-> {{\n{arm}}}\n-false-> s -> out;\n}}\n"),
        // Steps after the deciding guard: they run on every trip, the last
        // included (`crate::normal` in mapal-lower: the routing-guard loop).
        3 => format!("(c < {bound}) -true-> {{\n{arm}}}\nt + c -> t;\n"),
        // The arrow in a nested guard: the flag form.
        _ => format!(
            "(c < {bound}) -true-> {{\ns + xs[c] {step} -> s;\nc + 1 -> c;\n(c > t) -true-> {{\n-> :sum;\n}}\n}}\n"
        ),
    };
    let read = if form == 2 { "out" } else { "s" };
    let more = if form >= 3 { "mut t: i32 <- 0;\n" } else { "" };
    format!(
        "fn main() {{\n{bound} -> iota -> xs;\nmut c: i32 <- 0;\nmut s: i32 <- 0;\n{more}:sum {{\n{guard}}}\n{read} -> println;\n}}\n"
    )
}

/// The one-arm loop is the routing-guard loop: the IR of its two-arm twin
/// (spans aside), and the loop facts of the leaving-arm twin — `trip_split`
/// counts it over `[0, bound)`, `bounds_proof` proves its `xs[c]` read —
/// over drawn bounds and steps. So is the loop with steps after its guard;
/// the loop whose arrow stands in a nested guard keeps the proof.
#[test]
fn the_one_arm_loop_is_the_routing_guard_loop() {
    use proptest::prelude::*;
    let cases = testgen::draw(
        || {
            (
                1u32..=48,
                prop_oneof![Just("+ 1"), Just("* 2 - c"), Just("- (c * c)"), Just("")],
            )
        },
        85,
        48,
    );
    testgen::par_check(&cases, |i, (bound, step)| {
        let srcs: Vec<String> = (0..5)
            .map(|f| mapal_syntax::format_source(&counted(*bound, step, f)).expect("formats"))
            .collect();
        let irs: Vec<CategoryIr> = srcs.iter().map(|s| lower(s)).collect();
        assert_eq!(
            spanless(&irs[0]),
            spanless(&irs[1]),
            "#{i}: the one-arm loop is its two-arm twin\n{}",
            srcs[0]
        );
        let facts = |ir: &CategoryIr, src: &str| {
            let mut trips = Vec::new();
            let mut proven = 0;
            for (f, def) in ir.funcs() {
                for ts in ir.trip_split(f) {
                    trips.push((ts.lo, ts.hi));
                }
                let bp = ir.bounds_proof(f);
                for &m in &def.morphisms {
                    if ir.morphism(m).is_some_and(|x| x.op == Operation::Index) {
                        assert!(bp.proven(m), "#{i}: an unproven read\n{src}");
                        proven += 1;
                    }
                }
            }
            (trips, proven)
        };
        let one = facts(&irs[0], &srcs[0]);
        assert_eq!(one.0, vec![(0, i64::from(*bound))], "#{i}\n{}", srcs[0]);
        assert!(one.1 > 0, "#{i}: a read\n{}", srcs[0]);
        assert_eq!(one, facts(&irs[2], &srcs[2]), "#{i}: the leaving-arm twin");
        // Steps after the guard: the same counted loop, the same proof.
        assert_eq!(one, facts(&irs[3], &srcs[3]), "#{i}: steps after the guard");
        // The arrow in a nested guard: no fact counts the trips (the inner
        // condition decides them), and the read is proven — the counter's
        // step stands under the gate, whose bound it keeps
        // (`bounds_proof`: a merge of affine leaves).
        let nested = facts(&irs[4], &srcs[4]);
        assert_eq!(
            nested.1, one.1,
            "#{i}: the nested arrow's read\n{}",
            srcs[4]
        );
        let want = output(&irs[2], "leave", &srcs[2]);
        for (src, ir) in srcs.iter().zip(&irs) {
            assert_eq!(output(ir, "raw", src), want, "#{i}\n{src}");
            let rw = mapal_rewrite::rewrite(lower(src)).ir;
            assert_eq!(output(&rw, "rw", src), want, "#{i}\n{src}");
        }
    });
}

/// The guide's three programs (`docs/guide/programs/`) print their recorded
/// outputs: raw, rewritten, statically folded.
#[test]
fn the_guide_programs_print_their_recorded_outputs() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../docs/guide/programs");
    for name in ["carry-out", "countdown", "labels"] {
        let src = std::fs::read_to_string(format!("{dir}/{name}.mapal")).expect("the program");
        let want = std::fs::read_to_string(format!("{dir}/{name}.expected.txt")).expect("output");
        assert_eq!(
            mapal_syntax::format_source(&src).ok().as_deref(),
            Some(src.as_str()),
            "{name}: formatted"
        );
        for (arm, ir) in arms(&src) {
            let tag = format!("{name}/{arm}");
            assert!(validate(&ir).is_empty(), "{tag}: {:?}", validate(&ir));
            canonical_loops(&ir, &tag, &src);
            assert_eq!(output(&ir, &tag, &src), want, "{tag}");
        }
    }
}
