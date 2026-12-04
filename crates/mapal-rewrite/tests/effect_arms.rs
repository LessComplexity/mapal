//! ADR-0053 step 3: statement guards — guards whose arms act, lowered by the
//! token each arm leaves (`mapal-lower` `emit/effect_guards.rs`). Exactly one
//! arm runs, its effects in source order between the guard's neighbours; a
//! case no arm names does nothing (Q1 (a)); an untaken arm never prints,
//! reads, reads the clock, calls, traps or diverges. Checked on the raw, the
//! rewritten and the statically folded then rewritten graph: the ADR's
//! probes (`testgen::effect_probes`) and generated programs
//! (`testgen::effect_arms_strategy`) against their model.

mod testgen;

use mapal_interp::{Outcome, run};
use mapal_ir::{CategoryIr, Operation, Ty, validate};
use testgen::ProbeEnd;

const BUDGET: u64 = 2_000_000;

fn lower(src: &str) -> CategoryIr {
    let src = mapal_syntax::format_source(src).unwrap_or_else(|d| panic!("format {d:?}\n{src}"));
    let po = mapal_syntax::parse(&src);
    assert!(po.diagnostics.is_empty(), "{:?}\n{src}", po.diagnostics);
    mapal_lower::lower(&src, &po.program).unwrap_or_else(|d| panic!("lower: {d:?}\n{src}"))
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

fn end_of(o: &Outcome) -> ProbeEnd {
    match o {
        Outcome::Done(_) => ProbeEnd::Done,
        Outcome::Trapped(_) => ProbeEnd::Trap,
        Outcome::ReadFailed(_) => ProbeEnd::ReadFailed,
        Outcome::Diverged => ProbeEnd::Diverged,
    }
}

/// The token-bearing `Phi`s of `ir` (statement guards that act).
fn token_phis(ir: &CategoryIr) -> Vec<mapal_ir::MorphismId> {
    ir.morphisms()
        .filter(|(_, m)| {
            m.op == Operation::Phi && ir.object(m.target).is_some_and(|o| o.ty == Ty::IoToken)
        })
        .map(|(id, _)| id)
        .collect()
}

/// D7's postcondition, as the plan states it: every token `Phi` is a gated
/// site that acts.
fn token_phis_gated(ir: &CategoryIr, tag: &str) -> usize {
    let phis = token_phis(ir);
    for (f, _) in ir.funcs() {
        for s in ir.guard_plan(f) {
            if phis.contains(&s.phi) {
                assert!(s.gated(), "{tag}: a token Phi's site is not gated");
                assert!(
                    s.on_true.effects || s.on_false.effects,
                    "{tag}: a token Phi's site does not act"
                );
            }
        }
    }
    phis.len()
}

#[test]
fn probes_run_only_the_picked_arm_in_order() {
    for (name, src, want, end) in testgen::effect_probes() {
        for (arm, ir) in arms(src) {
            let tag = format!("{name}/{arm}");
            assert!(validate(&ir).is_empty(), "{tag}: {:?}", validate(&ir));
            token_phis_gated(&ir, &tag);
            let r = run(&ir, BUDGET);
            assert_eq!(end_of(&r.outcome), end, "{tag}: {:?}", r.outcome);
            // The oracle's log reaches the caller only when the run ends
            // normally; the output before a trap is the compiled
            // differential's to check (`mapal-backend-llvm`).
            if end == ProbeEnd::Done {
                assert_eq!(r.output, want, "{tag}");
            }
        }
    }
}

/// Snippet 1 lowers to one token `Phi` whose site acts, each print in its
/// own arm; an untaken arm's clock read is in that arm's work (the clock is
/// not read when it is not taken).
#[test]
fn a_statement_guard_is_a_gated_token_phi() {
    let src = testgen::effect_probes()
        .into_iter()
        .find(|p| p.0 == "snippet1")
        .unwrap()
        .1;
    let ir = lower(src);
    assert_eq!(token_phis(&ir).len(), 1);
    let main = ir.funcs().find(|(_, d)| d.name == "main").unwrap().0;
    let sites = ir.guard_plan(main);
    assert_eq!(sites.len(), 1);
    let s = &sites[0];
    assert!(s.gated() && s.on_true.effects && s.on_false.effects);
    let prints = |own: &[mapal_ir::MorphismId]| {
        own.iter()
            .filter(|&&m| matches!(ir.morphism(m).unwrap().op, Operation::Print { .. }))
            .count()
    };
    assert_eq!((prints(&s.on_true.own), prints(&s.on_false.own)), (1, 1));

    let src = testgen::effect_probes()
        .into_iter()
        .find(|p| p.0 == "clock_untaken")
        .unwrap()
        .1;
    let ir = lower(src);
    let main = ir.funcs().find(|(_, d)| d.name == "main").unwrap().0;
    let site = ir.guard_plan(main).into_iter().next().unwrap();
    assert!(
        site.on_true
            .own
            .iter()
            .any(|&m| ir.morphism(m).unwrap().op == Operation::TimeMs),
        "the arm's clock read is the arm's work"
    );
}

/// The token walk's cone (G2) enters a later loop of the arm through an
/// unused line reading a printing loop's result (`loop_cone`): the arm holds
/// that loop whole — its `LoopEnter` in the arm's walk work, its body no
/// input of the `Phi` (before, the `Phi` waited on the loop's state while the
/// loop's line fired at the `Phi`: `guard_structure` never ended, the
/// interpreter read a route before it was built).
#[test]
fn an_arm_holds_a_loop_its_effect_results_reach() {
    let src = testgen::effect_probes()
        .into_iter()
        .find(|p| p.0 == "loop_cone")
        .unwrap()
        .1;
    let ir = lower(src);
    let go = ir.funcs().find(|(_, d)| d.name == "go").unwrap().0;
    let enters: Vec<_> = ir
        .topo_order(go)
        .into_iter()
        .filter(|&m| ir.morphism(m).unwrap().op == Operation::LoopEnter)
        .collect();
    assert_eq!(enters.len(), 2);
    let arms = ir.token_arms(go);
    let (_, ta) = arms.iter().next().expect("one token Phi");
    for &e in &enters {
        assert!(ta.work[0].contains(&e), "{e:?} is the true arm's");
        assert!(
            !ta.inputs.contains(&ir.morphism(e).unwrap().target),
            "a loop the arm holds is no input"
        );
    }
}

/// A pure guard lowers as before: a value `Phi`, no token `Phi`, whether
/// its value is used or not (its arms give values).
#[test]
fn a_pure_guard_keeps_its_value_phi() {
    for src in [
        "fn main() {\n5 -> v;\n(v > 0) -> {\n-true-> 1;\n-false-> 0;\n} -> r;\nr -> println;\n}\n",
        "fn main() {\n5 -> v;\n(v > 0) -> {\n-true-> 1;\n-false-> 0;\n}\n\"x\" -> println;\n}\n",
    ] {
        let ir = lower(src);
        assert!(token_phis(&ir).is_empty());
        assert_eq!(
            ir.morphisms()
                .filter(|(_, m)| m.op == Operation::Phi)
                .count(),
            1
        );
    }
}

/// `MAPAL_EFFECT_ARMS_CASES` programs (default 192) of statement guards
/// drawn by [`testgen::effect_arms_strategy`]: each graph validates, every
/// token `Phi` is a gated site that acts, and the raw, rewritten and
/// statically folded then rewritten programs print the model's output and
/// end as it does (the output before a trap is the compiled differential's
/// to compare: the oracle returns its log only when the run ends); a
/// program one of whose arms writes `m` (a block run once assigning it,
/// drift-map D8.2; refused with L1408 before) prints its model's output
/// like the others. `mapal fmt` is idempotent on each source.
#[test]
fn generated_statement_guards_act_only_in_their_arm() {
    let n = std::env::var("MAPAL_EFFECT_ARMS_CASES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(192);
    let progs = testgen::draw(testgen::effect_arms_strategy, 61, n);
    let counts = testgen::par_count(&progs, |i, p| {
        let src = mapal_syntax::format_source(&p.src())
            .unwrap_or_else(|d| panic!("ea{i}: format {d:?}\n{}", p.src()));
        assert_eq!(
            mapal_syntax::format_source(&src).ok().as_deref(),
            Some(src.as_str()),
            "ea{i}: fmt is idempotent"
        );
        let k = p.census();
        let want = p.expect();
        let mut phis = 0;
        for (arm, ir) in arms(&src) {
            let tag = format!("ea{i}/{arm}");
            assert!(validate(&ir).is_empty(), "{tag}: {:?}", validate(&ir));
            phis += token_phis_gated(&ir, &tag);
            let r = run(&ir, BUDGET);
            assert_eq!(
                matches!(r.outcome, Outcome::Trapped(_)),
                want.trapped,
                "{tag}: {:?}\n{src}",
                r.outcome
            );
            if !want.trapped {
                assert!(
                    matches!(r.outcome, Outcome::Done(_)),
                    "{tag}: {:?}",
                    r.outcome
                );
                assert_eq!(r.output, want.out, "{tag}\n{src}");
            }
        }
        [
            usize::from(phis > 0),
            usize::from(want.trapped),
            usize::from(k[10] > 0),
            usize::from(k[0] > 0),
            usize::from(k[9] > 0),
            usize::from(k[1] > 0),
            usize::from(k[2] > 0),
            usize::from(k[3] > 0),
            usize::from(k[4] > 0),
            usize::from(k[5] > 0),
            usize::from(k[6] > 0),
            usize::from(k[7] > 0),
            usize::from(k[8] > 0),
            usize::from(k[11] > 0),
            usize::from(p.writes_in_arm()),
            usize::from(k[12] > 0),
            usize::from(k[13] > 0),
            usize::from(k[14] > 0),
            usize::from(k[15] > 0),
            usize::from(k[16] > 0),
        ]
    });
    let [
        acting,
        traps,
        spared,
        missing,
        missed,
        default_pole,
        int_match,
        str_match,
        deep,
        loop_in_arm,
        loop_pre,
        loop_jump,
        calls,
        loop_cone,
        writes,
        once_in_arm,
        sibling_m,
        carry_in_arm,
        own_m,
        exit_guard,
    ] = counts;
    eprintln!(
        "{n} programs: {acting} with token Phis, {traps} trapping, {spared} sparing an untaken \
         arm that would trap, {missing} writing a missing case, {missed} picking one at run \
         time, {default_pole} with `-_->` for a pole, {int_match} integer matches, \
         {str_match} string matches, {deep} three deep, {loop_in_arm} loops in arms, \
         {loop_pre} guards before a routing guard, {loop_jump} guards in jump arms, {calls} \
         effectful calls in arms, {loop_cone} loops in arms reading a printing loop's result \
         in an unused line, {writes} writing `m` in an arm, {once_in_arm} with blocks run once in \
         arms, {sibling_m} reading `m` in an arm while a sibling's loop carries it, \
         {carry_in_arm} carrying `m` in an arm's loop, {own_m} rebinding a block's own `m` in \
         an arm, {exit_guard} with a loop exit arm ending in a statement guard"
    );
    assert!(counts.iter().all(|&c| c > 0), "{counts:?}");
}

/// ADR-0053 step 6's laws over the generated statement guards, each against
/// the one model: written one-line (chained arrows included) the program
/// means its block form; a guard of prints means its value guard and a print;
/// with every scrutinee a literal it runs the chosen arm (the model's) and
/// nothing else. Raw, rewritten and statically folded; `mapal fmt` keeps each
/// form (idempotent, the same tokens: `format_source` checks them).
#[test]
fn generated_forms_mean_the_block_form() {
    use testgen::Form;
    let n = std::env::var("MAPAL_EFFECT_ARMS_CASES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(192);
    let progs = testgen::draw(testgen::effect_arms_strategy, 71, n);
    let counts = testgen::par_count(&progs, |i, p| {
        let k = p.form_census();
        let constant = p.constant();
        let cases = [
            ("one", p.src_in(Form::OneLine), p.expect()),
            ("value", p.src_in(Form::ValuePrint), p.expect()),
            ("const", constant.src_in(Form::OneLine), constant.expect()),
        ];
        let mut picked = 0;
        for (form, src, want) in cases {
            let src = mapal_syntax::format_source(&src)
                .unwrap_or_else(|d| panic!("ea{i}/{form}: format {d:?}\n{src}"));
            assert_eq!(
                mapal_syntax::format_source(&src).ok().as_deref(),
                Some(src.as_str()),
                "ea{i}/{form}: fmt is idempotent"
            );
            for (arm, ir) in arms(&src) {
                let tag = format!("ea{i}/{form}/{arm}");
                assert!(validate(&ir).is_empty(), "{tag}: {:?}", validate(&ir));
                token_phis_gated(&ir, &tag);
                let r = run(&ir, BUDGET);
                assert_eq!(
                    matches!(r.outcome, Outcome::Trapped(_)),
                    want.trapped,
                    "{tag}: {:?}\n{src}",
                    r.outcome
                );
                if !want.trapped {
                    assert_eq!(r.output, want.out, "{tag}\n{src}");
                }
            }
            picked += usize::from(form == "const" && !want.trapped);
        }
        [
            usize::from(k[0] > 0),
            usize::from(k[1] > 0),
            usize::from(k[2] > 0),
            usize::from(constant.form_census()[3] > 0),
            usize::from(picked > 0),
        ]
    });
    let [one, chained, value, constant, ran] = counts;
    eprintln!(
        "{n} programs: {one} with one-line guards, {chained} with chained arrows, {value} with a \
         guard of prints, {constant} with constant scrutinees ({ran} ending normally)"
    );
    assert!(counts.iter().all(|&c| c > 0), "{counts:?}");
}
