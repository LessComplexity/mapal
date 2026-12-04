//! ADR-0053 step 2 over generated builder graphs whose guards act
//! ([`testgen::effect_prog_strategy`]): every graph seals and validates (the
//! twins agree), holds the D7 postcondition — every token `Phi` is a gated
//! site and each token operation on one of its arms' walks lies in that arm's
//! transitive work only (checked here independently of `guard_plan`'s own
//! walk: by forward reach to the arms' slots) — keeps every acting site off
//! the launch tasks (`path_plan` P1; its acyclicity is asserted on every
//! build), waits each checkpoint in gated work for every task trap before
//! the outermost gated `Phi` that fires it (P2), places every token `Phi`
//! after what its arms read from outside (the arms fire there), and runs as
//! the ADR means it: the interpreter (raw, each rewrite pass alone, the full
//! rewrite) gives the model's output and outcome. The step-2 review's probe
//! shapes run in `token_phi/probes.rs`.

mod testgen;

#[allow(dead_code)]
#[path = "../../mapal-ir/tests/token_phi/shapes.rs"]
mod shapes;

#[allow(dead_code)]
#[path = "../../mapal-ir/tests/token_phi/phase_shapes.rs"]
mod phase_shapes;

#[path = "token_phi/probes.rs"]
mod probes;

use mapal_interp::{Outcome, RValue, eval_call};
use mapal_ir::{
    CategoryIr, FuncId, MorphismId, ObjectId, Operation, TaskKind, Value, ty_contains_token,
    validate,
};
use mapal_rewrite::{PassId, rewrite, rewrite_with};
use proptest::strategy::{Strategy, ValueTree};
use proptest::test_runner::{Config, RngAlgorithm, TestRng, TestRunner};
use testgen::EOut;

const BUDGET: u64 = 1_000_000;

/// The generated property's counter of runs whose stop differs from the
/// model's in kind (after the outcomes, the sites and the census); the
/// gated checkpoints' count follows it.
const SWAPS: usize = 5 + testgen::CENSUS;

const PASSES: &[PassId] = &[
    PassId::Inline,
    PassId::LiftLoops,
    PassId::ConstFold,
    PassId::Cse,
    PassId::Dce,
    PassId::MapFusion,
];

/// The run relation: a `Done` run prints exactly the model's text; a run
/// the model stops (a trap, a failed read) stops — either way: which of a
/// trap and a failed read comes first follows `topo_order`'s placement of
/// pure work (a `LoopEnter` is deferred until nothing else is ready, so a
/// trap written after an arm's loop runs before it; `Inline` keeps the
/// callee's positions), not the source order the model walks — the same
/// rule as before acting guards (a trap written after a printing loop).
fn same(got: &EOut, want: &EOut) -> bool {
    match (got, want) {
        (EOut::Done(a), EOut::Done(b)) => a == b,
        (EOut::Done(_), _) | (_, EOut::Done(_)) => false,
        _ => true,
    }
}

/// `main(x)` under the interpreter.
fn outcome(ir: &CategoryIr, x: i32) -> EOut {
    let arg = RValue::Tuple(vec![
        RValue::Token(String::new()),
        RValue::Scalar(Value::I32(x)),
    ]);
    match eval_call(ir, ir.entry(), arg, BUDGET) {
        Outcome::Done(RValue::Token(log)) => EOut::Done(log),
        Outcome::Trapped(_) => EOut::Trap,
        Outcome::ReadFailed(_) => EOut::ReadFail,
        other => panic!("unexpected outcome {other:?}"),
    }
}

fn is_token(ir: &CategoryIr, o: ObjectId) -> bool {
    ty_contains_token(&ir.object(o).unwrap().ty)
}

/// Token operations of `f`: prints, clock and file reads, token calls, the
/// entries of token-carrying loops.
fn token_ops(ir: &CategoryIr, f: FuncId) -> Vec<MorphismId> {
    ir.topo_order(f)
        .into_iter()
        .filter(|&m| {
            let x = ir.morphism(m).unwrap();
            match x.op {
                Operation::Print { .. } | Operation::TimeMs | Operation::Read => true,
                Operation::Call(_) | Operation::LoopEnter => is_token(ir, x.source),
                _ => false,
            }
        })
        .collect()
}

/// The token-bearing objects forward of `o` (itself included), back edges
/// aside.
fn reach(ir: &CategoryIr, o: ObjectId) -> Vec<ObjectId> {
    let mut seen = vec![o];
    let mut stack = vec![o];
    while let Some(x) = stack.pop() {
        for &m in ir.out_edges(x) {
            let mm = ir.morphism(m).unwrap();
            if mm.op == Operation::LoopBack || !is_token(ir, mm.target) {
                continue;
            }
            if !seen.contains(&mm.target) {
                seen.push(mm.target);
                stack.push(mm.target);
            }
        }
    }
    seen
}

/// An arm's transitive work: own list, nested gated sites' (through their
/// `Phi`; an ungated one's arms are eager work), the members of the loops it
/// owns (by SCC).
fn transitive(ir: &CategoryIr, f: FuncId, own: &[MorphismId]) -> Vec<MorphismId> {
    let sites: Vec<_> = ir.guard_plan(f).into_iter().filter(|s| s.gated()).collect();
    let loops = ir.loop_structure(f);
    let mut out: Vec<MorphismId> = Vec::new();
    let mut stack: Vec<MorphismId> = own.to_vec();
    while let Some(m) = stack.pop() {
        if out.contains(&m) {
            continue;
        }
        out.push(m);
        if let Some(s) = sites.iter().find(|s| s.phi == m) {
            stack.extend(s.on_true.own.iter().chain(&s.on_false.own));
        }
        let x = ir.morphism(m).unwrap();
        if x.op == Operation::LoopEnter
            && let Some(scc) = loops.iter().find(|l| l.merges.contains(&x.target))
        {
            for (mm, y) in ir.morphisms() {
                if ir.owner(y.source) == f
                    && (scc.objects.contains(&y.source) || scc.objects.contains(&y.target))
                {
                    stack.push(mm);
                }
            }
        }
    }
    out
}

/// ADR-0053 P2 on `f`: every checkpoint in a gated site's transitive work
/// waits for every task with a trap site before the outermost gated `Phi`
/// that fires it — where the oracle runs it, after those traps. And every
/// morphism of that work reads only that work or what `topo_order` places
/// before that `Phi` — in a loop body, nothing of the advance cone when the
/// `Phi` is in the decide cone (the trip runs them in that order). The
/// number of gated checkpoints checked.
fn waits_hold(ir: &CategoryIr, f: FuncId, tag: &str) -> usize {
    let plan = ir.path_plan(f);
    let order = ir.topo_order(f);
    let at = |m: MorphismId| order.iter().position(|&x| x == m).unwrap() as u32;
    let gated: Vec<(MorphismId, Vec<MorphismId>)> = ir
        .guard_plan(f)
        .into_iter()
        .filter(|s| s.gated())
        .map(|s| {
            let mut w = transitive(ir, f, &s.on_true.own);
            w.extend(transitive(ir, f, &s.on_false.own));
            (s.phi, w)
        })
        .collect();
    let token_ops = token_ops(ir, f);
    // Each loop's decide and advance cones: the driver runs the first before
    // the second, so a `Phi` in the one reads nothing of the other.
    let cones: Vec<(Vec<MorphismId>, Vec<MorphismId>)> = ir
        .loop_structure(f)
        .iter()
        .flat_map(|scc| scc.merges.iter().filter_map(|&m| ir.loop_plan(f, m)))
        .map(|p| (p.decide_order, p.advance_order))
        .collect();
    let mut n = 0;
    for (phi, work) in &gated {
        if gated.iter().any(|(p, w)| p != phi && w.contains(phi)) {
            continue;
        }
        let top = at(*phi);
        let advance: Vec<MorphismId> = cones
            .iter()
            .filter(|(d, _)| d.contains(phi))
            .flat_map(|(_, a)| a.iter().copied())
            .collect();
        for &m in work {
            for &w in ir.in_edges(ir.morphism(m).unwrap().source) {
                assert!(
                    work.contains(&w) || (at(w) < top && !advance.contains(&w)),
                    "{tag}: gated {m:?} reads {w:?}, placed after its Phi {phi:?} (in the \
                     order or the trip)"
                );
            }
            // A token operation's checkpoint (a host read's wait names only
            // the task it reads).
            if !token_ops.contains(&m) {
                continue;
            }
            let Some(cp) = plan.checkpoints.iter().find(|cp| cp.topo == at(m)) else {
                continue;
            };
            n += 1;
            for (t, task) in plan.tasks.iter().enumerate() {
                if task.trap_min.is_some_and(|p| p < top) {
                    assert!(
                        cp.wait.iter().any(|w| w.task == t),
                        "{tag}: checkpoint {m:?} under {phi:?} does not wait for task {t} \
                         (trap at {:?} < {top})",
                        task.trap_min
                    );
                }
            }
        }
    }
    n
}

/// The D7 postcondition, P1 and P2 on every function of `ir`; the number of
/// token sites and of gated checkpoints.
fn facts_hold(ir: &CategoryIr, tag: &str) -> (usize, usize) {
    let mut n = 0;
    let mut waits = 0;
    for (f, _) in ir.funcs() {
        waits += waits_hold(ir, f, tag);
        let sites = ir.guard_plan(f);
        let ops = token_ops(ir, f);
        let mut tasks: Vec<MorphismId> = Vec::new();
        for t in ir.path_plan(f).tasks {
            match t.kind {
                TaskKind::Seq { morphisms } => tasks.extend(morphisms),
                TaskKind::Split { site, .. } => tasks.push(site),
            }
        }
        for m in ir.topo_order(f) {
            let x = ir.morphism(m).unwrap();
            if x.op != Operation::Phi || !is_token(ir, x.target) {
                continue;
            }
            n += 1;
            let s = sites
                .iter()
                .find(|s| s.phi == m)
                .unwrap_or_else(|| panic!("{tag}: token Phi {m:?} has no site"));
            assert!(s.gated(), "{tag}: token Phi {m:?} is not gated");
            let slot = |e: MorphismId| ir.morphism(e).unwrap().source;
            let slots = [slot(s.on_true.edge), slot(s.on_false.edge)];
            let work = [
                transitive(ir, f, &s.on_true.own),
                transitive(ir, f, &s.on_false.own),
            ];
            for &op in &ops {
                let r = reach(ir, ir.morphism(op).unwrap().target);
                let hit = [r.contains(&slots[0]), r.contains(&slots[1])];
                for k in 0..2 {
                    if hit[k] && !hit[1 - k] {
                        assert!(
                            work[k].contains(&op) && !work[1 - k].contains(&op),
                            "{tag}: {op:?} on arm {k} of {m:?} is not that arm's work alone"
                        );
                    }
                }
            }
            for w in work.iter().flatten().chain([&m]) {
                assert!(
                    !tasks.contains(w),
                    "{tag}: {w:?} of an acting site is a task's"
                );
            }
        }
    }
    (n, waits)
}

/// `MAPAL_EFFECT_CASES` programs (default 160: under the slow-test bar in a
/// debug build), each run on its arguments.
#[test]
fn generated_token_guards_take_only_their_arm() {
    let n = std::env::var("MAPAL_EFFECT_CASES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(160);
    let mut runner = TestRunner::new_with_rng(
        Config::default(),
        TestRng::from_seed(RngAlgorithm::ChaCha, &[59; 32]),
    );
    let strat = testgen::effect_prog_strategy();
    let progs: Vec<_> = (0..n)
        .map(|_| strat.new_tree(&mut runner).unwrap().current())
        .collect();
    let sums = testgen::par_count(&progs, |i, p| {
        let ir = p.build();
        let v = validate(&ir);
        assert!(v.is_empty(), "prog{i}: seal Ok but validate: {v:?}\n{p:?}");
        let (sites, waits) = facts_hold(&ir, &format!("prog{i}"));
        let mut c = [0usize; 7 + testgen::CENSUS];
        c[SWAPS + 1] = waits;
        let mut arms = vec![("raw", ir)];
        let rewritten = |name: &str, f: &dyn Fn() -> CategoryIr| {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(f))
                .unwrap_or_else(|_| panic!("prog{i}: {name} panicked\n{p:?}"))
        };
        for &pass in PASSES {
            let ir = rewritten(&format!("{pass:?}"), &|| {
                rewrite_with(p.build(), &[pass]).ir
            });
            arms.push(("pass", ir));
        }
        arms.push(("full", rewritten("rewrite", &|| rewrite(p.build()).ir)));
        for &x in &p.args {
            let (want, spared) = p.expect_spared(x as i32);
            for (k, (arm, ir)) in arms.iter().enumerate() {
                if k > 0 {
                    let v = validate(ir);
                    assert!(v.is_empty(), "prog{i}/{arm}{k}: {v:?}");
                }
                let got = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    outcome(ir, x as i32)
                }))
                .unwrap_or_else(|_| {
                    panic!("prog{i}/{arm}{k} x={x}: the interpreter panicked\n{p:?}")
                });
                assert!(
                    same(&got, &want),
                    "prog{i}/{arm}{k} x={x}: {got:?}, want {want:?}\n{p:?}"
                );
                c[SWAPS] += usize::from(got != want);
            }
            c[0] += usize::from(matches!(want, EOut::Done(_)));
            c[1] += usize::from(want == EOut::Trap);
            c[2] += usize::from(want == EOut::ReadFail);
            c[3] += usize::from(spared);
        }
        for (_, ir) in &arms[1..] {
            c[SWAPS + 1] += facts_hold(ir, &format!("prog{i}/rewritten")).1;
        }
        c[4] = sites;
        for (k, v) in p.census().into_iter().enumerate() {
            c[5 + k] = usize::from(v > 0);
        }
        c
    });
    let [
        done,
        trap,
        fail,
        spared,
        sites,
        nested,
        in_loop,
        loop_arm,
        missing,
        matched,
        calls,
        clocks,
        reads,
        sum,
        trap_sum,
        mixed,
        lets,
        w_in_loop,
        w_shared,
        w_div,
        carried,
        swaps,
        waits,
    ] = sums;
    eprintln!(
        "{n} programs: {sites} token sites, {waits} gated checkpoints; runs {done} done, \
         {trap} trapped, {fail} failed reads, {spared} sparing a failing untaken arm; \
         programs with nested acting guards {nested}, guards in loop bodies {in_loop}, loops \
         in arms {loop_arm}, missing cases {missing}, value matches {matched}, calls in arms \
         {calls}, clocks in arms {clocks}, reads in arms {reads}, sums {sum}, trapping sums \
         {trap_sum}, dead lines mixing an arm's clock with another value {mixed}, body values \
         {lets}, carried loops {carried}, arms' dead lines in loop bodies reading a body value \
         {w_in_loop}, guards in loop bodies both of whose arms' dead lines read it {w_shared}, \
         dividing dead lines {w_div}; {swaps} stopped runs whose trap and failed read came in \
         the other order"
    );
    for (name, v) in [
        ("done", done),
        ("trap", trap),
        ("fail", fail),
        ("spared", spared),
        ("nested", nested),
        ("in_loop", in_loop),
        ("loop_arm", loop_arm),
        ("missing", missing),
        ("matched", matched),
        ("calls", calls),
        ("clocks", clocks),
        ("reads", reads),
        ("sum", sum),
        ("trap_sum", trap_sum),
        ("mixed", mixed),
        ("lets", lets),
        ("w_in_loop", w_in_loop),
        ("w_shared", w_shared),
        ("w_div", w_div),
        ("carried", carried),
        ("waits", waits),
    ] {
        assert!(v > 0, "coverage: no {name}");
    }
}

/// Pre-existing, not a guard's (found by this generator): `Inline` keeps
/// the callee's source positions on the work it copies, and `topo_order`
/// breaks ties on them, so a trap written after a call can run before the
/// inlined callee's failing read — raw `ReadFailed`, rewritten `Trapped`,
/// with no guard in the program. Pinned as it is; the generated helpers are
/// total so it does not confound the property above. The generic direction:
/// order inlined work at its call site (`text_pos`, as `fence_clocks` does).
#[test]
fn inline_moves_a_trap_before_an_inlined_read() {
    let p = testgen::EffectProg {
        main: vec![
            testgen::EStmt::Call(testgen::EVal::X),
            testgen::EStmt::Print(testgen::EVal::Div(14, 0)),
        ],
        helper: vec![testgen::EStmt::Read],
        args: vec![0],
    };
    assert_eq!(p.expect(0), EOut::ReadFail);
    assert_eq!(outcome(&p.build(), 0), EOut::ReadFail);
    let inlined = rewrite_with(p.build(), &[PassId::Inline]).ir;
    assert_eq!(outcome(&inlined, 0), EOut::Trap, "fixed? update this pin");
}
