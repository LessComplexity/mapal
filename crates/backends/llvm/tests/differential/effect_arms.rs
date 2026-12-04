//! ADR-0053 step 3: statement guards, compiled. Each arm's effects are
//! emitted inside its branch (the token `Phi` is erased, D9), so the
//! executable prints exactly what the oracle's model says, in order — the
//! output before a trap or a failed `read` included, which the interpreter
//! does not hand back (its log reaches the caller only when the run ends).
//! The ADR's probes (`testgen::effect_probes`) and generated statement
//! guards (`testgen::effect_arms_strategy`): raw, rewritten and statically
//! folded then rewritten, at `-O0` and `-O2`.

use super::*;
use testgen::ProbeEnd;

/// Emit `ir` and run it at `-O0` and `-O2`: each exits with `code` and
/// prints `want` — or, with `prefix`, a prefix of it: a run that traps may
/// stop early, never print otherwise (pre-existing, not a statement guard's:
/// pure trap-capable work written after a loop runs before it — `topo_order`
/// releases a `LoopEnter` only when nothing else is ready — in the oracle
/// and compiled alike; ADR-0053's open trap-vs-effect order).
pub(crate) fn native_prints(
    clang: &str,
    ir: &CategoryIr,
    want: &str,
    code: i32,
    prefix: bool,
    tag: &str,
) {
    let ll = mapal_backend_llvm::emit_with_opts(
        ir,
        &mapal_backend_llvm::EmitOpts {
            target: "generic",
            ..mapal_backend_llvm::EmitOpts::exact()
        },
    )
    .unwrap_or_else(|e| panic!("{tag}: emit failed: {e:?}"));
    for opt in ["-O0", "-O2"] {
        let tag_o = format!("{tag}{opt}");
        let (out, got) = compile_run(clang, &ll, &tag_o, opt)
            .unwrap_or_else(|| panic!("{tag_o}: native run timed out ({TIMEOUT_SECS}s)"));
        assert_eq!(got, code, "{tag_o}: exit code");
        let out = String::from_utf8_lossy(&out);
        if prefix {
            assert!(
                want.starts_with(&*out),
                "{tag_o}: stdout {out:?} of {want:?}"
            );
        } else {
            assert_eq!(out, want, "{tag_o}: stdout");
        }
    }
}

/// Raw, rewritten, statically folded then rewritten.
pub(crate) fn graphs(src: &str) -> [(&'static str, CategoryIr); 3] {
    let (folded, _) = mapal_rewrite::fold_static(lower_src(src));
    [
        ("raw", lower_src(src)),
        ("rw", rewrite(lower_src(src)).ir),
        ("st", rewrite(folded).ir),
    ]
}

#[test]
fn differential_statement_guard_probes() {
    let Some(clang) = clang() else {
        return;
    };
    let probes = testgen::effect_probes();
    testgen::par_check(&probes, |_, (name, src, want, end)| {
        let code = match end {
            ProbeEnd::Done => 0,
            ProbeEnd::Trap => 101,
            ProbeEnd::ReadFailed => mapal_ir::read::EXIT_CODE,
            // A run that never ends is the interpreter's to show.
            ProbeEnd::Diverged => return,
        };
        let src = mapal_syntax::format_source(src).expect("formats");
        for (arm, ir) in graphs(&src) {
            native_prints(&clang, &ir, want, code, false, &format!("ea-{name}-{arm}"));
        }
    });
}

/// `MAPAL_EFFECT_ARMS_NATIVE` programs (default 12), raw, rewritten and
/// statically folded: the model's output (a prefix of it before a trap) and
/// end, and the interpreter's end and (when it ends normally) output.
#[test]
fn differential_generated_statement_guards() {
    let Some(clang) = clang() else {
        return;
    };
    let n = std::env::var("MAPAL_EFFECT_ARMS_NATIVE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(12);
    let progs = testgen::draw(testgen::effect_arms_strategy, 67, n);
    testgen::par_check(&progs, |i, p| {
        let src = mapal_syntax::format_source(&p.src()).expect("formats");
        let want = p.expect();
        let code = if want.trapped { 101 } else { 0 };
        for (arm, ir) in graphs(&src) {
            let rr = run(&ir, BUDGET);
            assert_eq!(
                matches!(rr.outcome, Outcome::Trapped(_)),
                want.trapped,
                "ea{i}/{arm}: {:?}\n{src}",
                rr.outcome
            );
            if !want.trapped {
                assert_eq!(rr.output, want.out, "ea{i}/{arm}\n{src}");
            }
            native_prints(
                &clang,
                &ir,
                &want.out,
                code,
                want.trapped,
                &format!("ea{i}-{arm}"),
            );
        }
    });
}

/// Pinned, not the ADR's order (O4): a division written after a statement
/// guard whose arm runs a printing loop traps before the loop prints — the
/// guard form of the open trap-vs-effect order (`topo_order` releases a
/// `LoopEnter` only when nothing else is ready; the same with no guard, and
/// in the oracle). O4 wants `0\n1\n`, then the trap; a guard whose arm acts by
/// a call keeps it. Flips when the user's decision on that order lands.
#[test]
fn differential_trap_after_an_acting_guard_keeps_the_open_order() {
    let Some(clang) = clang() else {
        return;
    };
    let src = "fn main() {
() -> time -> t;
(t < 0.0) -> {
-true-> 1;
-false-> 0;
} -> z;
(t >= 0.0) -> {
-true-> {
mut i: i32 <- 0;
loop {
(i < 2) -> {
-true-> {
i -> println;
i + 1 -> i;
-> loop;
}
-false-> i -> k;
}
}
}
-false-> {
\"o\" -> println;
}
}
10 / z -> q;
q -> println;
}
";
    let src = mapal_syntax::format_source(src).expect("formats");
    for (arm, ir) in graphs(&src) {
        assert!(matches!(run(&ir, BUDGET).outcome, Outcome::Trapped(_)));
        native_prints(&clang, &ir, "", 101, false, &format!("g01-{arm}"));
    }
}

fn sample<S, F>(strat: F, seed: u8, var: &str, default: usize) -> Vec<S::Value>
where
    S: proptest::strategy::Strategy,
    S::Value: Send,
    F: FnOnce() -> S + Send,
{
    let n = std::env::var(var)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default);
    testgen::draw(strat, seed, n)
}

/// ADR-0053 step 6, compiled: generated statement guards written one-line
/// (chained arrows included), as a value guard of prints, and with every
/// scrutinee a literal — each prints the model's output (`MAPAL_EFFECT_ARMS_NATIVE`
/// programs, default 12; the rewritten graph at `-O0` and `-O2`).
#[test]
fn differential_generated_guard_forms() {
    use testgen::Form;
    let Some(clang) = clang() else {
        return;
    };
    let progs = sample(
        testgen::effect_arms_strategy,
        79,
        "MAPAL_EFFECT_ARMS_NATIVE",
        12,
    );
    testgen::par_check(&progs, |i, p| {
        let constant = p.constant();
        for (form, src, want) in [
            ("one", p.src_in(Form::OneLine), p.expect()),
            ("value", p.src_in(Form::ValuePrint), p.expect()),
            ("const", constant.src_in(Form::OneLine), constant.expect()),
        ] {
            let src = mapal_syntax::format_source(&src).expect("formats");
            let ir = rewrite(lower_src(&src)).ir;
            let code = if want.trapped { 101 } else { 0 };
            let tag = format!("ef{i}-{form}");
            native_prints(&clang, &ir, &want.out, code, want.trapped, &tag);
        }
    });
}

/// ADR-0053 step 6, compiled: the core generator's programs with
/// [`testgen::Step::EffectGuard`]s over their whole pool, against the
/// interpreter, raw and rewritten (`MAPAL_EFFECT_ARMS_NATIVE`, default 12).
#[test]
fn differential_generated_effect_guard_dags() {
    let Some(clang) = clang() else {
        return;
    };
    let progs = sample(
        || testgen::effect_guard_prog_strategy(false),
        83,
        "MAPAL_EFFECT_ARMS_NATIVE",
        12,
    );
    testgen::par_check(&progs, |i, p| {
        for (arm, ir) in [
            ("raw", testgen::build(p).ir),
            ("rw", rewrite(testgen::build(p).ir).ir),
        ] {
            let rr = run(&ir, BUDGET);
            assert_parity(&clang, &ir, &rr, &format!("eg{i}-{arm}"));
        }
    });
}
