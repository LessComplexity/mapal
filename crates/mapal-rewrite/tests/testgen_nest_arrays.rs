//! Nested loops sharing `mut` arrays (`testgen::nest_arrays_strategy`), on
//! programs the change was not designed on: the interpreter prints the same
//! on the raw, the rewritten and the statically folded graph; every graph
//! validates, every loop is canonical; and the fact the backends read to
//! keep a call from copying the array — `CategoryIr::carry_through`: an
//! output position that is an input array carried through the function's
//! loop — holds for every array a nested loop's function returns. Its
//! boundaries on hand-written helpers below. Compiled, with the movement
//! intent: `mapal-backend-llvm`'s `differential::nest_arrays`.

mod testgen;

use mapal_interp::{Outcome, run};
use mapal_ir::{CategoryIr, FuncKind, Ty, validate};

const BUDGET: u64 = 20_000_000;

fn lower(src: &str) -> CategoryIr {
    let po = mapal_syntax::parse(src);
    assert!(po.diagnostics.is_empty(), "{:?}\n{src}", po.diagnostics);
    mapal_lower::lower(src, &po.program).unwrap_or_else(|d| panic!("lower: {d:?}\n{src}"))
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

/// The array positions (one deep) of each non-entry Named function's output
/// and the ones `carry_through` covers.
fn carried(ir: &CategoryIr) -> (usize, usize) {
    let (mut arrays, mut pairs) = (0, 0);
    for (f, fd) in ir.funcs() {
        if f == ir.entry() || fd.kind != FuncKind::Named {
            continue;
        }
        let out = &ir.object(fd.output).expect("output").ty;
        arrays += match out {
            Ty::Array { .. } => 1,
            Ty::Tuple(ts) => ts.iter().filter(|t| matches!(t, Ty::Array { .. })).count(),
            _ => 0,
        };
        pairs += ir.carry_through(f).len();
    }
    (arrays, pairs)
}

/// `MAPAL_NEST_ARRAYS_CASES` programs (default 192).
#[test]
fn generated_nests_share_their_arrays() {
    let n = std::env::var("MAPAL_NEST_ARRAYS_CASES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(192);
    let progs = testgen::draw(testgen::nest_arrays_strategy, 91, n);
    let counts = testgen::par_check(&progs, |i, p| {
        let src = mapal_syntax::format_source(&p.src()).expect("formats");
        assert_eq!(
            mapal_syntax::format_source(&src).ok().as_deref(),
            Some(src.as_str()),
            "#{i}: fmt is idempotent"
        );
        let raw = lower(&src);
        let want = output(&raw, "raw", &src);
        let (folded, _) = mapal_rewrite::fold_static(lower(&src));
        let graphs = [
            ("raw", raw),
            ("rw", mapal_rewrite::rewrite(lower(&src)).ir),
            ("st", mapal_rewrite::rewrite(folded).ir),
        ];
        let mut through = 0;
        for (arm, ir) in &graphs {
            let tag = format!("#{i}/{arm}");
            assert!(validate(ir).is_empty(), "{tag}: {:?}\n{src}", validate(ir));
            for (f, _) in ir.funcs() {
                for scc in ir.loop_structure(f) {
                    assert_eq!(scc.merges.len(), 1, "{tag}: a multi-merge SCC\n{src}");
                    assert!(ir.loop_plan(f, scc.merges[0]).is_some(), "{tag}\n{src}");
                }
            }
            assert_eq!(output(ir, &tag, &src), want, "{tag}\n{src}");
            // Every array a loop's function returns is one of its arguments
            // carried through the loop.
            let (arrays, pairs) = carried(ir);
            assert_eq!(arrays, pairs, "{tag}: carried through\n{src}");
            through += pairs;
        }
        [
            through,
            usize::from(p.two),
            usize::from(p.deep.is_some()),
            usize::from(p.leave),
            usize::from(p.snapshot),
            usize::from(p.plain()),
        ]
    });
    let mut sum = [0usize; 6];
    for c in &counts {
        for (s, x) in sum.iter_mut().zip(c) {
            *s += x;
        }
    }
    println!(
        "nest_arrays: {n} programs — {} carried-through arrays, {} with two arrays, {} three \
         deep, {} with a leaving arm, {} with a snapshot, {} plain",
        sum[0], sum[1], sum[2], sum[3], sum[4], sum[5]
    );
    assert!(sum.iter().all(|&c| c > 0), "{sum:?}");
}

/// The fact's boundaries, on helpers written by hand.
#[test]
fn carry_through_boundaries() {
    let fact = |helper: &str| {
        let src = format!(
            "{helper}\nfn main() {{\n4 -> iota -> xs;\n(xs, 3) -> f -> ys;\nys[0] -> println;\n}}\n"
        );
        let ir = lower(&mapal_syntax::format_source(&src).expect("formats"));
        let f = ir
            .funcs()
            .find(|(f, fd)| *f != ir.entry() && fd.kind == FuncKind::Named)
            .map(|(f, _)| f)
            .expect("the helper");
        ir.carry_through(f)
            .iter()
            .map(|c| (c.out.clone(), c.slot))
            .collect::<Vec<_>>()
    };
    let body = |trip: &str, leave: &str| {
        format!(
            "fn f(a: [i32; 4], n: i32) -> [i32; 4] {{\nmut x: [i32; 4] <- a;\nmut i: i32 <- 0;\n\
             loop {{\n(i < n) -> {{\n-true-> {{\n{trip}\ni + 1 -> i;\n-> loop;\n}}\n-false-> {leave};\n}}\n}}\n}}"
        )
    };
    // The loop's state leaves as the result; the argument only starts it.
    assert_eq!(
        fact(&body("x[i % 4] <- x[i % 4] + 1;", "x -> ret")),
        vec![(vec![], Some(0))]
    );
    // A version written under a guard is still a version of the state.
    assert_eq!(
        fact(&body(
            "(i % 2 == 0) -true-> {\nx[i % 4] <- x[0] + 1;\n}",
            "x -> ret"
        )),
        vec![(vec![], Some(0))]
    );
    // A trip that makes the state anew hands on another array every trip.
    assert_eq!(
        fact(&body("x -> map {\nv -> v + i\n} -> x;", "x -> ret")),
        vec![]
    );
    // The argument read beside the state: the callee may not write over it.
    assert_eq!(fact(&body("x[i % 4] <- a[0] + 1;", "x -> ret")), vec![]);
    // The result is not the state (another array, made in the leaving arm).
    assert_eq!(
        fact(&body(
            "x[i % 4] <- x[i % 4] + 1;",
            "x -> map {\nv -> v + 1\n} -> ret"
        )),
        vec![]
    );
}
