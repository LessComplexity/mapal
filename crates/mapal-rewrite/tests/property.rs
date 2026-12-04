//! DESIGN §8.2 (headline) + §8.5 (adversarial). For every generated program
//! (both strategies, both modes) × per-pass and full rewrite:
//!   - `run(rewritten) ≈ run(original)` per R1 (`≈`: `Done`+output byte-exact;
//!     `Trapped(_) ≈ Trapped(_)`; `Diverged ≈ Diverged`; classes never cross),
//!   - `validate(rewritten)` empty (R2),
//!   - determinism (same input ⇒ byte-identical `to_mermaid`),
//!   - idempotence (a second rewrite applies nothing).
//!
//! Plus hand-built adversarial cases: dead trapping code stays `Trapped`, two
//! independent traps stay `Trapped` under rebuild-order permutation, a float
//! `x + 0.0` is untouched, a divergent loop stays `Diverged`.

mod testgen;

use mapal_interp::{Outcome, RunResult, TrapKind, eval_call, run};
use mapal_ir::{CategoryIr, Dest, FuncKind, IrBuilder, Operation, SourceLoc, Ty, Value, validate};
use mapal_rewrite::{PassId, RewriteResult, is_canonical, rewrite, rewrite_with};
use proptest::prelude::*;
use proptest::test_runner::TestCaseError;

use testgen::{
    GuardBuild, Prog, Step, build, build_guards, effect_guard_prog_strategy, printed_conds,
    prog_strategy,
};

const BUDGET: u64 = 200_000;
const L: SourceLoc = SourceLoc { start: 0, end: 0 };

/// The order `rewrite()` actually runs (driver.rs). Mirrored here so the composition
/// bisect below walks the real pipeline rather than an invented order.
const DEFAULT_ORDER: &[PassId] = &[
    PassId::Inline,
    PassId::LiftLoops,
    PassId::ConstFold,
    PassId::Cse,
    PassId::Dce,
    PassId::MapFusion,
];

const ALL: &[PassId] = &[
    PassId::ConstFold,
    PassId::Cse,
    PassId::Dce,
    PassId::MapFusion,
    PassId::Inline,
    PassId::LiftLoops,
];

/// R1's `≈` on whole-program runs.
fn approx(a: &RunResult, b: &RunResult) -> bool {
    match (&a.outcome, &b.outcome) {
        (Outcome::Done(x), Outcome::Done(y)) => x == y && a.output == b.output,
        (Outcome::Trapped(_), Outcome::Trapped(_)) => true,
        (Outcome::Diverged, Outcome::Diverged) => true,
        _ => false,
    }
}

/// R1's `≈` on a single `eval_call` outcome.
fn approx_outcome(a: &Outcome, b: &Outcome) -> bool {
    match (a, b) {
        (Outcome::Done(x), Outcome::Done(y)) => x == y,
        (Outcome::Trapped(_), Outcome::Trapped(_)) => true,
        (Outcome::Diverged, Outcome::Diverged) => true,
        _ => false,
    }
}

/// The full R1/R2/determinism/idempotence battery on one closed program.
fn check_closed(prog: &Prog) -> Result<(), TestCaseError> {
    let orig = build(prog);
    prop_assert!(
        is_canonical(&orig.ir),
        "generated program must be canonical"
    );
    let before = run(&orig.ir, BUDGET);
    prop_assert!(validate(&orig.ir).is_empty(), "generated ir invalid");

    // Per-pass: each pass alone preserves R1 + R2.
    for &pass in ALL {
        let res = rewrite_with(build(prog).ir, std::slice::from_ref(&pass));
        prop_assert!(
            validate(&res.ir).is_empty(),
            "{pass:?}: invalid: {:?}",
            validate(&res.ir)
        );
        let after = run(&res.ir, BUDGET);
        prop_assert!(approx(&after, &before), "{pass:?}: {before:?} !≈ {after:?}");
    }

    // Full rewrite: R1 + R2.
    let res = rewrite(build(prog).ir);
    prop_assert!(validate(&res.ir).is_empty(), "full: invalid");
    let after = run(&res.ir, BUDGET);
    prop_assert!(approx(&after, &before), "full: {before:?} !≈ {after:?}");

    check_determinism_idempotence(prog, &res)
}

/// Untaken arms never act (ADR-0053 O2): where the run of each guard's
/// condition ends, the program runs as its twin with each guard replaced by
/// the arm its condition picked (outputs and outcome, raw and rewritten).
/// Where it does not end — work written before a guard traps (G5: it runs
/// where written, whatever reads it) — raw and rewritten end as it does.
fn check_chosen_arms(prog: &Prog) -> Result<(), TestCaseError> {
    let conds = run(&build_guards(prog, GuardBuild::Conds).ir, BUDGET);
    if !matches!(conds.outcome, Outcome::Done(_)) {
        for (arm, ir) in [("raw", build(prog).ir), ("rw", rewrite(build(prog).ir).ir)] {
            let got = run(&ir, BUDGET);
            prop_assert!(
                approx_outcome(&got.outcome, &conds.outcome),
                "{arm}: {:?}, the conditions' run {:?}",
                got.outcome,
                conds.outcome
            );
        }
        return Ok(());
    }
    let bits = printed_conds(&conds.output);
    let twin = run(&build_guards(prog, GuardBuild::Chosen(bits)).ir, BUDGET);
    for (arm, ir) in [("raw", build(prog).ir), ("rw", rewrite(build(prog).ir).ir)] {
        let got = run(&ir, BUDGET);
        prop_assert!(
            approx(&got, &twin),
            "{arm}: {got:?} !≈ chosen arms {twin:?}"
        );
    }
    Ok(())
}

/// The effect-guard programs hold acting guards: of 64 drawn from a fixed
/// seed, most build a token `Phi`, and some guard's chosen arm differs from
/// another's (both directions are taken).
#[test]
fn effect_guard_programs_hold_token_phis() {
    use proptest::strategy::ValueTree;
    use proptest::test_runner::{Config, RngAlgorithm, TestRng, TestRunner};
    let mut runner = TestRunner::new_with_rng(
        Config::default(),
        TestRng::from_seed(RngAlgorithm::ChaCha, &[73; 32]),
    );
    let strat = effect_guard_prog_strategy(false);
    let (mut phis, mut taken, mut untaken) = (0, 0, 0);
    for _ in 0..64 {
        let p = strat.new_tree(&mut runner).unwrap().current();
        phis += usize::from(!testgen_token_phis(&build(&p).ir).is_empty());
        let conds = run(&build_guards(&p, GuardBuild::Conds).ir, BUDGET);
        let bits = printed_conds(&conds.output);
        taken += bits.iter().filter(|&&b| b).count();
        untaken += bits.iter().filter(|&&b| !b).count();
    }
    eprintln!("64 programs: {phis} with token Phis; {taken} true and {untaken} false conditions");
    assert!(
        phis > 32 && taken > 0 && untaken > 0,
        "{phis} {taken} {untaken}"
    );
}

/// The token-bearing `Phi`s of `ir`.
fn testgen_token_phis(ir: &CategoryIr) -> Vec<mapal_ir::MorphismId> {
    ir.morphisms()
        .filter(|(_, m)| {
            m.op == Operation::Phi && ir.object(m.target).is_some_and(|o| o.ty == Ty::IoToken)
        })
        .map(|(id, _)| id)
        .collect()
}

/// The battery on one open pure fn, exercised on each random arg.
fn check_open(prog: &Prog) -> Result<(), TestCaseError> {
    let orig = build(prog);
    prop_assert!(is_canonical(&orig.ir));
    prop_assert!(validate(&orig.ir).is_empty());
    let befores: Vec<Outcome> = orig
        .args
        .iter()
        .map(|a| eval_call(&orig.ir, orig.entry, a.clone(), BUDGET))
        .collect();

    for &pass in ALL {
        let res = rewrite_with(build(prog).ir, std::slice::from_ref(&pass));
        prop_assert!(validate(&res.ir).is_empty(), "{pass:?}: invalid");
        for (arg, before) in orig.args.iter().zip(&befores) {
            let after = eval_call(&res.ir, res.ir.entry(), arg.clone(), BUDGET);
            prop_assert!(
                approx_outcome(&after, before),
                "{pass:?}: {before:?} !≈ {after:?}"
            );
        }
    }

    // Pass-COMPOSITION bisect. The loop above proves every pass is individually
    // behaviour-preserving, so a pipeline failure is an INTERACTION and `full:` alone
    // does not say between what. Walking prefixes of the real pipeline order names the
    // shortest composition that breaks, which is the difference between a clue and an
    // answer. Added after `open_default` failed with only `full:` to go on.
    for n in 1..=DEFAULT_ORDER.len() {
        let prefix = &DEFAULT_ORDER[..n];
        let res = rewrite_with(build(prog).ir, prefix);
        prop_assert!(validate(&res.ir).is_empty(), "prefix {prefix:?}: invalid");
        for (arg, before) in orig.args.iter().zip(&befores) {
            let after = eval_call(&res.ir, res.ir.entry(), arg.clone(), BUDGET);
            prop_assert!(
                approx_outcome(&after, before),
                "prefix {prefix:?}: {before:?} !≈ {after:?}"
            );
        }
    }

    let res = rewrite(build(prog).ir);
    prop_assert!(validate(&res.ir).is_empty());
    for (arg, before) in orig.args.iter().zip(&befores) {
        let after = eval_call(&res.ir, res.ir.entry(), arg.clone(), BUDGET);
        prop_assert!(
            approx_outcome(&after, before),
            "full: {before:?} !≈ {after:?}"
        );
    }

    check_determinism_idempotence(prog, &res)
}

fn check_determinism_idempotence(prog: &Prog, res: &RewriteResult) -> Result<(), TestCaseError> {
    // Determinism: an independent rewrite of an identical build → same mermaid.
    let res2 = rewrite(build(prog).ir);
    prop_assert_eq!(
        res.ir.to_mermaid(),
        res2.ir.to_mermaid(),
        "nondeterministic"
    );

    // Idempotence: a second rewrite of the fixpoint applies nothing.
    let again = rewrite(build(prog).ir);
    let twice = rewrite(again.ir);
    prop_assert!(
        twice.report.applied.is_empty(),
        "not idempotent: {:?}",
        twice.report.applied
    );
    Ok(())
}

#[test]
fn sequential_generated_lifts_with_intervening_fold() {
    let prog = Prog {
        trap_free: true,
        open: false,
        effectful: false,
        helpers: vec![],
        map_bodies: vec![],
        fold_bodies: vec![],
        map_cap_bodies: vec![],
        map_acap_bodies: vec![],
        fold_cap_bodies: vec![vec![]],
        nest_bodies: vec![],
        main: vec![
            Step::LiftMap { arr: 0, cap: 0 },
            Step::Phi { t: 0, e: 0, c: 0 },
            Step::FoldCapScalar {
                arr: 0,
                seed: 0,
                cap: 0,
                body: 0,
            },
            Step::LiftFold {
                k: 0,
                seed: 0,
                cap: 34,
            },
        ],
        prints: vec![],
        ret: 0,
        args: vec![0],
    };
    check_closed(&prog).unwrap();
}

#[test]
fn guarded_mod_one_after_independent_loop_preserves_class() {
    let prog = Prog {
        trap_free: false,
        open: true,
        effectful: false,
        helpers: vec![],
        map_bodies: vec![],
        fold_bodies: vec![],
        map_cap_bodies: vec![],
        map_acap_bodies: vec![],
        fold_cap_bodies: vec![],
        nest_bodies: vec![],
        main: vec![
            Step::LiftMap { arr: 0, cap: 0 },
            Step::Index { arr: 0, idx: 207 },
            Step::LoopCapMap {
                k: 0,
                arr: 0,
                body: 0,
            },
            Step::PhiTrapArm {
                a: 58,
                b: 139,
                c: 0,
                on_true: false,
                modulo: true,
            },
        ],
        prints: vec![],
        ret: 0,
        args: vec![0],
    };
    check_open(&prog).unwrap();
}

/// Cases per generated property: `MAPAL_PROPERTY_CASES`, else
/// `PROPTEST_CASES`, else 48 (`with_cases` alone ignores the environment).
fn cases() -> u32 {
    ["MAPAL_PROPERTY_CASES", "PROPTEST_CASES"]
        .iter()
        .find_map(|k| std::env::var(k).ok()?.parse().ok())
        .unwrap_or(48)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(cases()))]

    #[test]
    fn closed_default(prog in prog_strategy(false, false)) {
        check_closed(&prog)?;
    }

    #[test]
    fn closed_trap_free(prog in prog_strategy(true, false)) {
        check_closed(&prog)?;
    }

    /// ADR-0053 step 6: statement guards whose arms act, over the whole
    /// pool — the battery, and the law: the program means its straight-line
    /// twin that runs only each guard's chosen arm.
    #[test]
    fn closed_effect_guards(prog in effect_guard_prog_strategy(false)) {
        check_closed(&prog)?;
        check_chosen_arms(&prog)?;
    }

    #[test]
    fn closed_effect_guards_trap_free(prog in effect_guard_prog_strategy(true)) {
        check_closed(&prog)?;
        check_chosen_arms(&prog)?;
    }

    #[test]
    fn open_default(prog in prog_strategy(false, true)) {
        check_open(&prog)?;
    }

    #[test]
    fn open_trap_free(prog in prog_strategy(true, true)) {
        check_open(&prog)?;
    }
}

// --- §8.5 adversarial (hand-built) ----------------------------------------

/// Dead code that traps stays `Trapped` end-to-end (R4): a dead `1 / 0` is
/// evaluated by the oracle (interp §2) and DCE must keep it.
#[test]
fn dead_trapping_div_stays_trapped() {
    let mut b = IrBuilder::new();
    let f = b
        .declare(FuncKind::Named, "main", Ty::Unit, Ty::i32(), L)
        .unwrap();
    {
        let mut fb = b.build_fn(f).unwrap();
        let one = fb.constant(Value::I32(1), L).unwrap();
        let zero = fb.constant(Value::I32(0), L).unwrap();
        // Dead: result never reaches Return.
        let _dead = fb
            .binop(Operation::Div, one, zero, Dest::Fresh(None), L)
            .unwrap();
        let ret = fb.constant(Value::I32(42), L).unwrap();
        fb.output(ret, None, L).unwrap();
        fb.finish().unwrap();
    }
    let ir = b.seal(f).unwrap();
    assert!(matches!(
        run(&ir, BUDGET).outcome,
        Outcome::Trapped(TrapKind::DivZero)
    ));

    let res = rewrite(ir);
    assert!(validate(&res.ir).is_empty());
    assert!(
        matches!(
            run(&res.ir, BUDGET).outcome,
            Outcome::Trapped(TrapKind::DivZero)
        ),
        "DCE dropped a dead trapping Div"
    );
}

/// A map body that returns its parameter *and* computes a dead trapping `Div`
/// denotes `id ∘ trap`, not `id` — so `map(id) → id` must NOT fire and delete it
/// (S34, `plan-s34-identity-map-trap.md`). This is the hand-written form of the
/// proptest counterexample: there, `proj₀ ∘ pack` folded to the parameter first,
/// which is how a body reaches identity shape with a live trap still in it.
#[test]
fn identity_map_body_with_dead_trap_stays_trapped() {
    let mut b = IrBuilder::new();
    let body = b
        .declare(FuncKind::MapBody, "id_with_trap", Ty::i32(), Ty::i32(), L)
        .unwrap();
    {
        let mut fb = b.build_fn(body).unwrap();
        let x = fb.input();
        let zero = fb.constant(Value::I32(0), L).unwrap();
        // Dead inside the body, and impure: DCE keeps it (R4), so must fusion.
        let _dead = fb
            .binop(Operation::Div, x, zero, Dest::Fresh(None), L)
            .unwrap();
        fb.output(x, None, L).unwrap();
        fb.finish().unwrap();
    }
    let f = b
        .declare(FuncKind::Named, "main", Ty::Unit, Ty::i32(), L)
        .unwrap();
    {
        let mut fb = b.build_fn(f).unwrap();
        let n = fb.constant(Value::I32(4), L).unwrap();
        let arr = fb.iota(n, Dest::Fresh(None), L).unwrap();
        let mapped = fb.map(body, arr, Dest::Fresh(None), L).unwrap();
        let zero = fb.constant(Value::I32(0), L).unwrap();
        let elem = fb.index(mapped, zero, Dest::Fresh(None), L).unwrap();
        fb.output(elem, None, L).unwrap();
        fb.finish().unwrap();
    }
    let ir = b.seal(f).unwrap();
    assert!(matches!(
        run(&ir, BUDGET).outcome,
        Outcome::Trapped(TrapKind::DivZero)
    ));

    let res = rewrite(ir);
    assert!(validate(&res.ir).is_empty());
    assert!(
        matches!(
            run(&res.ir, BUDGET).outcome,
            Outcome::Trapped(TrapKind::DivZero)
        ),
        "map(id) eliminated a body whose dead Div must trap: {:?}",
        res.report.applied
    );
}

/// The positive control for the guard above: a genuinely pure identity body IS
/// still forwarded (`map(id) → id`), so the arm keeps its reason to exist.
#[test]
fn pure_identity_map_is_still_eliminated() {
    let mut b = IrBuilder::new();
    let body = b
        .declare(FuncKind::MapBody, "ident", Ty::i32(), Ty::i32(), L)
        .unwrap();
    {
        let mut fb = b.build_fn(body).unwrap();
        let x = fb.input();
        fb.output(x, None, L).unwrap();
        fb.finish().unwrap();
    }
    let f = b
        .declare(FuncKind::Named, "main", Ty::Unit, Ty::i32(), L)
        .unwrap();
    {
        let mut fb = b.build_fn(f).unwrap();
        let n = fb.constant(Value::I32(4), L).unwrap();
        let arr = fb.iota(n, Dest::Fresh(None), L).unwrap();
        let mapped = fb.map(body, arr, Dest::Fresh(None), L).unwrap();
        let zero = fb.constant(Value::I32(0), L).unwrap();
        let elem = fb.index(mapped, zero, Dest::Fresh(None), L).unwrap();
        fb.output(elem, None, L).unwrap();
        fb.finish().unwrap();
    }
    let ir = b.seal(f).unwrap();
    let before = run(&ir, BUDGET);

    let res = rewrite(ir);
    assert!(validate(&res.ir).is_empty());
    assert!(
        res.report
            .applied
            .iter()
            .any(|&(p, n)| p == PassId::MapFusion && n > 0),
        "map(id) no longer fires on a pure identity body: {:?}",
        res.report.applied
    );
    assert!(approx(&run(&res.ir, BUDGET), &before));
}

/// Two independent traps: the run traps regardless of rebuild-order permutation
/// (`Trapped(k₁) ≈ Trapped(k₂)`).
#[test]
fn two_independent_traps_stay_trapped() {
    let mut b = IrBuilder::new();
    let f = b
        .declare(FuncKind::Named, "main", Ty::Unit, Ty::i32(), L)
        .unwrap();
    {
        let mut fb = b.build_fn(f).unwrap();
        let one = fb.constant(Value::I32(1), L).unwrap();
        let zero = fb.constant(Value::I32(0), L).unwrap();
        let _div = fb
            .binop(Operation::Div, one, zero, Dest::Fresh(None), L)
            .unwrap();
        let a0 = fb.constant(Value::I32(7), L).unwrap();
        let a1 = fb.constant(Value::I32(8), L).unwrap();
        let arr = fb.pack_array(&[a0, a1], Dest::Fresh(None), L).unwrap();
        let big = fb.constant(Value::I32(99), L).unwrap();
        let _oob = fb.index(arr, big, Dest::Fresh(None), L).unwrap();
        let ret = fb.constant(Value::I32(0), L).unwrap();
        fb.output(ret, None, L).unwrap();
        fb.finish().unwrap();
    }
    let ir = b.seal(f).unwrap();
    assert!(matches!(run(&ir, BUDGET).outcome, Outcome::Trapped(_)));
    let res = rewrite(ir);
    assert!(validate(&res.ir).is_empty());
    assert!(matches!(run(&res.ir, BUDGET).outcome, Outcome::Trapped(_)));
}

/// A float `x + 0.0` is NOT an algebraic-identity rewrite (RW4: IEEE-unsound,
/// `-0.0 + 0.0 = 0.0`). ConstFold must find nothing on a pure open `f32 -> f32`.
#[test]
fn float_add_zero_untouched() {
    let mut b = IrBuilder::new();
    let f = b
        .declare(FuncKind::Named, "f", Ty::f32(), Ty::f32(), L)
        .unwrap();
    {
        let mut fb = b.build_fn(f).unwrap();
        let x = fb.input();
        let z = fb.constant(Value::F32(0.0), L).unwrap();
        fb.binop(Operation::Add, x, z, Dest::Ret { slot: None }, L)
            .unwrap();
        fb.finish().unwrap();
    }
    let ir = b.seal(f).unwrap();
    let res = rewrite_with(ir, &[PassId::ConstFold]);
    assert!(
        res.report.applied.is_empty(),
        "ConstFold rewrote a float x+0.0: {:?}",
        res.report.applied
    );
    // And the run is unchanged where -0.0 would expose a wrong fold.
    let out = eval_call(&res.ir, res.ir.entry(), RValue_f32(-0.0), BUDGET);
    assert_eq!(out, Outcome::Done(RValue_f32(0.0)));
}

#[allow(non_snake_case)]
fn RValue_f32(x: f32) -> mapal_interp::RValue {
    mapal_interp::RValue::Scalar(Value::F32(x))
}

/// A hand-built non-terminating loop stays `Diverged` under rewrite.
#[test]
fn divergent_loop_stays_diverged() {
    let ir = divergent_loop();
    assert!(is_canonical(&ir));
    assert!(matches!(run(&ir, 5_000).outcome, Outcome::Diverged));
    let res = rewrite(ir);
    assert!(validate(&res.ir).is_empty());
    assert!(
        matches!(run(&res.ir, 5_000).outcome, Outcome::Diverged),
        "rewrite changed a divergent loop"
    );
}

/// `main() -> i32 { i = 0; while true { i += 1 } }` — canonical shape, never exits.
fn divergent_loop() -> CategoryIr {
    let mut b = IrBuilder::new();
    let f = b
        .declare(FuncKind::Named, "main", Ty::Unit, Ty::i32(), L)
        .unwrap();
    {
        let mut fb = b.build_fn(f).unwrap();
        let zero = fb.constant(Value::I32(0), L).unwrap();
        let tru = fb.constant(Value::Bool(true), L).unwrap();
        let lh = fb.begin_loop(zero, L).unwrap();
        let i = fb.merge_of(&lh);
        let one = fb.constant(Value::I32(1), L).unwrap();
        let next = fb
            .binop(Operation::Add, i, one, Dest::Fresh(None), L)
            .unwrap();
        fb.loop_back(&lh, next, tru, L).unwrap(); // back on true = always
        fb.loop_exit(&lh, i, tru, Dest::Ret { slot: None }, L)
            .unwrap(); // exit on false = never
        fb.end_loop(lh).unwrap();
        fb.finish().unwrap();
    }
    b.seal(f).unwrap()
}

/// ADR-0053 G5, decided (the user, 2026-12-04: work written before a guard
/// runs where written; found by the effect-guard programs before the
/// decision): an out-of-bounds `Index` written before a guard that only an
/// arm and dead code read (a pack's unread component, then an unused add).
/// Before, the dead reader kept it out of the untaken arm, so the raw graph
/// trapped, and DCE, removing the reader, made it the arm's, so the
/// rewritten graph ended normally. Now the guard's stamp places it before
/// the guard and it may trap, so it runs there: both trap, as does the
/// straight-line twin running only the chosen arm.
#[test]
fn work_before_a_guard_a_dead_line_reads_runs_where_written() {
    let prog = Prog {
        trap_free: false,
        open: false,
        effectful: true,
        helpers: vec![],
        map_bodies: vec![],
        fold_bodies: vec![],
        map_cap_bodies: vec![],
        map_acap_bodies: vec![],
        fold_cap_bodies: vec![],
        nest_bodies: vec![],
        main: vec![
            Step::LiftMap { arr: 0, cap: 0 },
            Step::Index { arr: 0, idx: 92 },
            Step::PackProj {
                a: 51,
                b: 28,
                snd: true,
            },
            Step::Bin {
                op: 0,
                a: 114,
                b: 14,
            },
            Step::EffectGuard {
                c: 0,
                on_true: vec![],
                on_false: Some(vec![15]),
                div: None,
            },
        ],
        prints: vec![],
        ret: 0,
        args: vec![0],
    };
    let raw = run(&build(&prog).ir, BUDGET);
    let rw = run(&rewrite(build(&prog).ir).ir, BUDGET);
    for r in [&raw, &rw] {
        assert!(
            matches!(r.outcome, Outcome::Trapped(TrapKind::IndexOob)),
            "{r:?}"
        );
    }
    check_closed(&prog).unwrap();
    check_chosen_arms(&prog).unwrap();
}

/// The slice review's draw of `closed_effect_guards`: an out-of-bounds
/// `Index` written before the guard reaches the untaken arm as a division
/// operand (a dead pack the other reader), the case above through the
/// divisor. Before the G5 decision the raw graph trapped and the rewritten
/// one ended, and the generator's arms read only printed values; now the
/// `Index` runs where written in both.
#[test]
fn an_arms_division_by_work_before_the_guard_traps_where_written() {
    let prog = Prog {
        trap_free: false,
        open: false,
        effectful: true,
        helpers: vec![],
        map_bodies: vec![],
        fold_bodies: vec![],
        map_cap_bodies: vec![],
        map_acap_bodies: vec![],
        fold_cap_bodies: vec![],
        nest_bodies: vec![],
        main: vec![
            Step::Iota,
            Step::Index { arr: 0, idx: 53 },
            Step::PackProj {
                a: 19,
                b: 1,
                snd: false,
            },
            Step::EffectGuard {
                c: 0,
                on_true: vec![],
                on_false: Some(vec![]),
                div: Some((38, 0, false)),
            },
        ],
        prints: vec![146],
        ret: 0,
        args: vec![0],
    };
    check_closed(&prog).unwrap();
    check_chosen_arms(&prog).unwrap();
    let raw = run(&build(&prog).ir, BUDGET);
    let rw = run(&rewrite(build(&prog).ir).ir, BUDGET);
    for r in [&raw, &rw] {
        assert!(
            matches!(r.outcome, Outcome::Trapped(TrapKind::IndexOob)),
            "{r:?}"
        );
    }
}

/// Found re-running `closed_effect_guards_trap_free` at 4,000 cases in the
/// slice review: a `trap_free` program's helper keeps default-mode traps
/// (`declare_scalar_bodies`), so its call — written before the guard, read
/// only by an arm's division — may trap. Before the G5 decision the raw
/// graph left the call in the untaken arm (no trap) and `Inline`, bringing
/// the helper's dead `Fill` into `main` as a dead reader outside the arm,
/// ran its work (a trap). Now the call runs where written: the raw graph
/// traps, as the inlined one does (its division, and the helper's guard
/// that fires it, are written before the guard too).
#[test]
fn a_trap_free_programs_helper_traps_where_its_call_is_written() {
    let prog = Prog {
        trap_free: true,
        open: false,
        effectful: true,
        helpers: vec![vec![
            Step::Cmp { op: 73, a: 0, b: 0 },
            Step::PhiTrapArm {
                a: 0,
                b: 0,
                c: 0,
                on_true: false,
                modulo: false,
            },
            Step::Fill { a: 61 },
        ]],
        map_bodies: vec![],
        fold_bodies: vec![],
        map_cap_bodies: vec![],
        map_acap_bodies: vec![],
        fold_cap_bodies: vec![],
        nest_bodies: vec![],
        main: vec![
            Step::Bin {
                op: 83,
                a: 0,
                b: 15,
            },
            Step::LoopCapMap {
                k: 0,
                arr: 0,
                body: 0,
            },
            Step::Call { a: 3, helper: 0 },
            Step::EffectGuard {
                c: 0,
                on_true: vec![],
                on_false: Some(vec![]),
                div: Some((47, 0, false)),
            },
        ],
        prints: vec![],
        ret: 0,
        args: vec![0],
    };
    check_closed(&prog).unwrap();
    check_chosen_arms(&prog).unwrap();
    let raw = run(&build(&prog).ir, BUDGET);
    let inl = run(&rewrite_with(build(&prog).ir, &[PassId::Inline]).ir, BUDGET);
    for r in [&raw, &inl] {
        assert!(
            matches!(r.outcome, Outcome::Trapped(TrapKind::DivZero)),
            "{r:?}"
        );
    }
}
