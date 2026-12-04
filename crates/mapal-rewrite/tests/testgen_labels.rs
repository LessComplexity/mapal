//! ADR-0012 labeled blocks and string-literal guard arms on generated programs
//! (`testgen::label_prog_strategy`, `testgen::str_guard_prog_strategy`), over
//! programs the change was not designed on:
//!
//! - a labeled loop tree (children jumping back to their parent's label,
//!   exit-arm successors jumping past it, swapped / `>=` / `==` / default
//!   routing arms, exit arms reading body locals, array reads) computes its
//!   model's values on the interpreter before and after `rewrite`; every loop
//!   of it is a canonical loop (one merge per SCC, a `loop_plan`) in some
//!   function — one per loop and nest, every loop whose exit jumps to an
//!   enclosing label outlined into its own;
//! - every loop keeps the facts its one-level twin (the same counted loop
//!   alone in a function) has: `trip_split` counts it over `[0, bound)` and
//!   `bounds_proof` proves its `xs[c]` reads — outlining moves no counter
//!   across the call (a call-site constant is the callee's init; the exit
//!   arm's steps run in the caller);
//! - a one-loop nest lowers to the IR its keyword twin (`loop` / `-> loop`)
//!   lowers to, spans aside — the same canonical loop, so every loop fact reads
//!   it unchanged;
//! - each outlined loop is lifted by R-LF / R-LM exactly when its one-level
//!   twin is: the program's helper twin (`LabelProg::helper_twin`, each loop
//!   below the root a function written by hand from the tree, taking what it
//!   reads and returning the muts read after it) computes the same values,
//!   lifts as many loops before `rewrite` and has the same shape after it
//!   (loops left, lifted functions, unproven reads); and the count is the
//!   generator's lift model's (`LabelProg::liftable`: the form the lift reads,
//!   one value out) — outlining returns no dead counter and adds no state;
//! - loops reading through an enclosing counter (`ys[cT * 4 + c]`), counting
//!   to a bound the call passes (`cT + 1`) or filling an array in the nest
//!   (`row[c] <- …`) compute their model too, raw and rewritten, and so does
//!   a printing loop that reads only call-site constants (its call takes the
//!   bare token: the loop fork through a `Call`), and a leaf overwriting a
//!   `mut` its exit reads (`c * 3 + 2 -> v`: lifted, a fold whose every trip
//!   overwrites its accumulator), under printing levels or not; and a root
//!   whose exit arm ends in a loop of its own (`:tail`, returning or binding
//!   the value: run after the root, not nested in it);
//! - a string guard program prints its model's matches and equalities.
//!
//! Coverage counters: nested nests, outlined functions, skip-level jumps,
//! swapped routing arms, exit arms reading body locals, array reads, keyword
//! levels, blocks run once, printing nests, sibling nests reusing labels,
//! guards in loops, enclosing-counter reads, passed bounds, filled rows,
//! lifted outlined loops, loops printing their own counter, overwriting
//! leaves, lifted overwriting leaves in a printing nest.

mod testgen;

use mapal_interp::{Outcome, run};
use mapal_ir::{CategoryIr, Operation, Ty};
use proptest::strategy::{Strategy, ValueTree};
use proptest::test_runner::TestRunner;

const BUDGET: u64 = 50_000_000;

fn lower(src: &str) -> CategoryIr {
    let po = mapal_syntax::parse(src);
    assert!(
        po.diagnostics.is_empty(),
        "parse: {:?}\n{src}",
        po.diagnostics
    );
    mapal_lower::lower(src, &po.program).unwrap_or_else(|d| panic!("lower: {d:?}\n{src}"))
}

fn output(ir: &CategoryIr, src: &str) -> String {
    let r = run(ir, BUDGET);
    assert!(
        matches!(r.outcome, Outcome::Done(_)),
        "{:?}\n{src}",
        r.outcome
    );
    r.output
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

/// Every loop of every function canonical; how many there are.
fn canonical_loops(ir: &CategoryIr, src: &str) -> usize {
    let mut n = 0;
    for (f, _) in ir.funcs() {
        for scc in ir.loop_structure(f) {
            assert_eq!(scc.merges.len(), 1, "a multi-merge SCC\n{src}");
            assert!(
                ir.loop_plan(f, scc.merges[0]).is_some(),
                "a loop without a plan\n{src}"
            );
            n += 1;
        }
    }
    n
}

/// Every loop counted over `[0, bound)` (the multiset of trip counts is the
/// model's) and every array read proven in bounds — what each loop's one-level
/// twin has. Not `plain`: a bound the call passes is no constant in the
/// callee, nor is an enclosing counter's range (as in a helper function
/// written by hand) — each constant-bound loop is still counted.
fn counted_and_proven(ir: &CategoryIr, want: &[i64], plain: bool, src: &str) {
    let mut trips: Vec<i64> = Vec::new();
    for (f, def) in ir.funcs() {
        for ts in ir.trip_split(f) {
            assert_eq!(ts.lo, 0, "a loop counted from {}\n{src}", ts.lo);
            trips.push(ts.hi - ts.lo);
        }
        let bp = ir.bounds_proof(f);
        for &m in def.morphisms.iter().filter(|_| plain) {
            if ir.morphism(m).is_some_and(|x| x.op == Operation::Index) {
                assert!(bp.proven(m), "an unproven read in `{}`\n{src}", def.name);
            }
        }
    }
    let mut want = want.to_vec();
    want.sort_unstable();
    trips.sort_unstable();
    if plain {
        assert_eq!(trips, want, "trip counts\n{src}");
    } else {
        for w in want {
            let at = trips.iter().position(|&t| t == w);
            let at = at.unwrap_or_else(|| panic!("no loop counted to {w}\n{src}"));
            trips.remove(at);
        }
    }
}

/// Whether some `Call` in a loop takes the bare token (an effectful outlined
/// loop whose every input is a call-site constant): the loop fork through a
/// `Call`. Every call outside `main` stands in a loop.
fn bare_token_call(ir: &CategoryIr) -> bool {
    ir.morphisms().any(|(_, m)| {
        matches!(m.op, Operation::Call(_))
            && ir.object(m.source).is_some_and(|o| o.ty == Ty::IoToken)
            && ir
                .func(ir.owner(m.source))
                .is_some_and(|d| d.name != "main")
    })
}

/// How many loops R-LF / R-LM lift in functions other than `nest` / `main`
/// (the outlined loops `owner:label`, or a twin's helpers).
fn lifted_outlined(ir: &CategoryIr) -> usize {
    let plan = mapal_rewrite::analyze_lift(ir);
    ir.funcs()
        .filter(|(_, d)| d.name != "nest" && d.name != "main")
        .flat_map(|(f, _)| ir.loop_structure(f))
        .filter(|scc| plan.lift.contains_key(scc.merges[0]))
        .count()
}

fn programs<T>(strat: impl Strategy<Value = T>, default: usize) -> Vec<T> {
    let n: usize = std::env::var("MAPAL_TESTGEN_N")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default);
    let mut runner = TestRunner::deterministic();
    (0..n)
        .map(|_| strat.new_tree(&mut runner).unwrap().current())
        .collect()
}

#[test]
fn labeled_nests_compute_their_model_in_canonical_loops() {
    let progs = programs(testgen::label_prog_strategy(), 128);
    let [
        total,
        nested,
        outlined,
        skips,
        swapped,
        locals,
        arrays,
        keyword,
        once,
        prints,
        siblings,
        twins,
        outer,
        dep,
        fill,
        lifted,
        mut_locals,
        own,
        bare,
        overwrite,
        overwrite_fx,
        tail,
    ] = testgen::par_count(&progs, |i, p| {
        let src = p.source();
        if let Ok(dir) = std::env::var("MAPAL_TESTGEN_DUMP") {
            std::fs::write(format!("{dir}/labels_{i:03}.mapal"), &src).unwrap();
        }
        let want = p.model();
        let ir = lower(&src);
        let nests = 1 + usize::from(p.second());
        let loops = p.loops();
        // `:tail` stays in `nest`: a loop in sequence after the root.
        let tails = usize::from(p.tail());
        assert_eq!(
            canonical_loops(&ir, &src),
            (loops + tails) * nests,
            "\n{src}"
        );
        // A loop whose exit jumps to an enclosing label is its own
        // function: one per loop below the root, per nest.
        let fns = ir.funcs().count();
        assert_eq!(fns, 2 + (loops - 1) * nests, "\n{src}");
        let plain = p.plain();
        counted_and_proven(&ir, &p.trips(), plain, &src);
        let t = p.tree();
        let liftable = (0..t.len())
            .filter(|&k| testgen::LabelProg::liftable(&t, k))
            .count();
        let lifted = lifted_outlined(&ir);
        assert_eq!(lifted, liftable * nests, "lifted outlined loops\n{src}");
        assert_eq!(output(&ir, &src), want, "\n{src}");
        let rewritten = mapal_rewrite::rewrite(lower(&src)).ir;
        assert_eq!(output(&rewritten, &src), want, "rewritten\n{src}");
        // The helper twin, written by hand from the tree (not from lowering):
        // the same values, the same loops lifted before `rewrite`, the same
        // shape after it (loops left, lifted functions, unproven reads).
        let twin_src = p.helper_twin();
        let twin = lower(&twin_src);
        assert_eq!(output(&twin, &twin_src), want, "helper twin\n{twin_src}");
        assert_eq!(
            lifted_outlined(&twin),
            lifted,
            "lifted: helper twin vs outlined\n{src}\n{twin_src}"
        );
        let twin_rewritten = mapal_rewrite::rewrite(twin).ir;
        assert_eq!(
            rewritten_shape(&rewritten),
            rewritten_shape(&twin_rewritten),
            "rewritten shape: outlined vs helper twin\n{src}\n{twin_src}"
        );
        let twin = p.keyword_twin().map(|t| {
            assert_eq!(spanless(&ir), spanless(&lower(&t)), "\n{src}\n{t}");
        });
        let any = |f: &dyn Fn(&testgen::LabelNode) -> bool| usize::from(t.iter().any(f));
        [
            1,
            usize::from(loops > 1),
            fns - 2,
            any(&|n| n.then.is_some()),
            any(&|n| n.style != 0),
            any(&|n| n.local && n.target.is_some()),
            any(&|n| n.array),
            usize::from(p.keyword().is_some()),
            any(&|n| n.wrapped),
            any(&|n| n.prints || n.exit_print || n.own),
            usize::from(p.second()),
            usize::from(twin.is_some()),
            any(&|n| n.outer && !n.fill),
            any(&|n| n.dep),
            any(&|n| n.fill),
            lifted,
            any(&|n| n.mut_local),
            any(&|n| n.own),
            usize::from(bare_token_call(&ir)),
            any(&|n| n.last),
            usize::from(
                (0..t.len()).any(|k| t[k].last && testgen::LabelProg::liftable(&t, k))
                    && t.iter().any(|n| n.prints || n.exit_print || n.own),
            ),
            usize::from(p.tail()),
        ]
    });
    eprintln!(
        "labels: {total} programs, {nested} nested, {outlined} outlined functions, \
         {skips} with skip-level jumps, {swapped} with swapped / `>=` / `==` / default \
         routing, {locals} with exit arms reading body locals, {arrays} reading arrays, \
         {keyword} with a keyword level, {once} with a block run once, {prints} printing, \
         {siblings} with sibling nests, {twins} keyword twins, {outer} reading through an \
         enclosing counter, {dep} with a passed bound, {fill} filling a row, {lifted} \
         outlined loops lifted, {mut_locals} with a `mut` made anew every trip, {own} \
         printing a loop that reads only call-site constants, {bare} calling one with the \
         bare token, {overwrite} with a leaf overwriting a `mut` its exit reads, \
         {overwrite_fx} lifting one in a printing nest, {tail} with a loop ending the \
         root's exit arm"
    );
    assert!(nested > total / 3 && outlined > 0 && keyword > 0 && once > 0);
    assert!(skips > 0 && swapped > 0 && locals > 0 && arrays > 0);
    assert!(prints > 0 && siblings > 0 && twins > 0);
    assert!(outer > 0 && dep > 0 && fill > 0 && lifted > 0 && mut_locals > 0 && own > 0);
    assert!(bare > 0 && overwrite > 0 && overwrite_fx > 0 && tail > 0);
}

#[test]
fn string_guards_compute_their_model() {
    let progs = programs(testgen::str_guard_prog_strategy(), 128);
    let [total, guards, looped, matched, defaulted] = testgen::par_count(&progs, |i, p| {
        let src = p.source();
        if let Ok(dir) = std::env::var("MAPAL_TESTGEN_DUMP") {
            std::fs::write(format!("{dir}/strings_{i:03}.mapal"), &src).unwrap();
        }
        let want = p.model();
        assert_eq!(output(&lower(&src), &src), want, "\n{src}");
        let rewritten = mapal_rewrite::rewrite(lower(&src)).ir;
        assert_eq!(output(&rewritten, &src), want, "rewritten\n{src}");
        let n = p.guards.len();
        let hits = (0..n)
            .filter(|&g| {
                let (s, arms) = p.draw(g);
                arms.iter()
                    .any(|&a| testgen::STRINGS[a].1 == testgen::STRINGS[s].1)
            })
            .count();
        [
            1,
            n,
            (0..n).filter(|&g| p.in_loop(g)).count(),
            hits,
            n - hits,
        ]
    });
    eprintln!(
        "string guards: {total} programs, {guards} guards, {looped} in loops, {matched} \
         matched an arm, {defaulted} took the default"
    );
    assert!(looped > 0 && matched > 0 && defaulted > 0);
}

/// A nest written with labels and the same nest with its inner loop a helper
/// function: the rewrite lifts the same loops (R-LF / R-LM: no loop left in
/// either), and every read is proven in both; values equal.
const HELPER_TWINS: [(&str, &str); 3] = [
    (
        // A 2-D sum: the inner loop reads through the outer counter.
        "fn f(xs: [i32; 12]) -> i32 {
    mut i: i32 <- 0;
    mut j: i32 <- 0;
    mut s: i32 <- 0;
    :rows {
        (i < 3) -> {
            -true-> {
                0 -> j;
                :cols {
                    (j < 4) -> {
                        -true-> {
                            s + xs[i * 4 + j] -> s;
                            j + 1 -> j;
                            -> :cols;
                        }
                        -false-> {
                            i + 1 -> i;
                            -> :rows;
                        }
                    }
                }
            }
            -false-> s -> ret;
        }
    }
}
",
        "fn cols(xs: [i32; 12], i: i32, mut s: i32) -> i32 {
    mut j: i32 <- 0;
    :cols {
        (j < 4) -> {
            -true-> {
                s + xs[i * 4 + j] -> s;
                j + 1 -> j;
                -> :cols;
            }
            -false-> s -> ret;
        }
    }
}

fn f(xs: [i32; 12]) -> i32 {
    mut i: i32 <- 0;
    mut s: i32 <- 0;
    :rows {
        (i < 3) -> {
            -true-> {
                (xs, i, s) -> cols -> s;
                i + 1 -> i;
                -> :rows;
            }
            -false-> s -> ret;
        }
    }
}
",
    ),
    (
        // The counter declared in the arm.
        "fn f(xs: [i32; 12]) -> i32 {
    mut i: i32 <- 0;
    mut s: i32 <- 0;
    :rows {
        (i < 3) -> {
            -true-> {
                mut j: i32 <- 0;
                :cols {
                    (j < 4) -> {
                        -true-> {
                            s + xs[i * 4 + j] -> s;
                            j + 1 -> j;
                            -> :cols;
                        }
                        -false-> {
                            i + 1 -> i;
                            -> :rows;
                        }
                    }
                }
            }
            -false-> s -> ret;
        }
    }
}
",
        "fn cols(xs: [i32; 12], i: i32, mut s: i32) -> i32 {
    mut j: i32 <- 0;
    loop {
        (j < 4) -> {
            -true-> {
                s + xs[i * 4 + j] -> s;
                j + 1 -> j;
                -> loop;
            }
            -false-> s -> ret;
        }
    }
}

fn f(xs: [i32; 12]) -> i32 {
    mut i: i32 <- 0;
    mut s: i32 <- 0;
    loop {
        (i < 3) -> {
            -true-> {
                (xs, i, s) -> cols -> s;
                i + 1 -> i;
                -> loop;
            }
            -false-> s -> ret;
        }
    }
}
",
    ),
    (
        // A row filled in the nest (R-LM), the row made per outer trip.
        "fn f(xs: [i32; 8]) -> i32 {
    mut i: i32 <- 0;
    mut s: i32 <- 0;
    :rows {
        (i < 5) -> {
            -true-> {
                mut j: i32 <- 0;
                mut row: [i32; 8] <- [0, 0, 0, 0, 0, 0, 0, 0];
                :cols {
                    (j < 8) -> {
                        -true-> {
                            row[j] <- xs[j] * i;
                            j + 1 -> j;
                            -> :cols;
                        }
                        -false-> {
                            s + row[3] -> s;
                            i + 1 -> i;
                            -> :rows;
                        }
                    }
                }
            }
            -false-> s -> ret;
        }
    }
}
",
        "fn cols(xs: [i32; 8], i: i32) -> [i32; 8] {
    mut j: i32 <- 0;
    mut row: [i32; 8] <- [0, 0, 0, 0, 0, 0, 0, 0];
    :cols {
        (j < 8) -> {
            -true-> {
                row[j] <- xs[j] * i;
                j + 1 -> j;
                -> :cols;
            }
            -false-> row -> ret;
        }
    }
}

fn f(xs: [i32; 8]) -> i32 {
    mut i: i32 <- 0;
    mut s: i32 <- 0;
    :rows {
        (i < 5) -> {
            -true-> {
                (xs, i) -> cols -> row;
                s + row[3] -> s;
                i + 1 -> i;
                -> :rows;
            }
            -false-> s -> ret;
        }
    }
}
",
    ),
];

/// After `rewrite`: (loops left, lifted functions, unproven reads).
fn rewritten_shape(ir: &CategoryIr) -> (usize, usize, usize) {
    let mut shape = (0, 0, 0);
    for (f, def) in ir.funcs() {
        shape.0 += ir.loop_structure(f).len();
        shape.1 += usize::from(def.name.starts_with("lift_"));
        let bp = ir.bounds_proof(f);
        shape.2 += def
            .morphisms
            .iter()
            .filter(|&&m| ir.morphism(m).is_some_and(|x| x.op == Operation::Index))
            .filter(|&&m| !bp.proven(m))
            .count();
    }
    shape
}

#[test]
fn a_labeled_nest_rewrites_as_its_helper_twin() {
    for (labeled, helper) in HELPER_TWINS {
        let main = if labeled.contains("[i32; 8]") {
            "fn main() {\n    [1, 2, 3, 4, 5, 6, 7, 8] -> f -> println;\n}\n"
        } else {
            "fn main() {\n    [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12] -> f -> println;\n}\n"
        };
        let (a, b) = (format!("{labeled}\n{main}"), format!("{helper}\n{main}"));
        let (ra, rb) = (
            mapal_rewrite::rewrite(lower(&a)).ir,
            mapal_rewrite::rewrite(lower(&b)).ir,
        );
        assert_eq!(output(&ra, &a), output(&rb, &b), "\n{a}");
        let shape = rewritten_shape(&ra);
        assert_eq!(shape, rewritten_shape(&rb), "\n{a}");
        assert_eq!(shape.0, 0, "a loop left unlifted\n{a}");
    }
}
