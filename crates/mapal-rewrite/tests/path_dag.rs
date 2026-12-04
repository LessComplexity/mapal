//! path-dag: `path_plan`'s task graph on generated programs — the glue shapes
//! that closed a dependency cycle (`testgen::glue_strategy`) and the
//! generator's other program families, each lowered (helpers' plans
//! included), rewritten (inlined into `main`) and statically folded then
//! rewritten (the shipped pipeline). Every function's plan is checked by its
//! own walk, not by the fact's assertion, so it holds the same on every build:
//! - acyclic, and no task merged by the backstop (`PathRepair::merged`);
//! - every morphism in at most one task, a product's writers in one;
//! - every task waits for the task producing each member's source;
//! - every clock task waits for each task entirely before it in topo order,
//!   and each task entirely after it waits for it; no task does work on
//!   both sides of it (a loop's region aside; a product completed after it
//!   may take a constant slot before);
//! - no host wait needs a pinned task the host runs after it (the task or
//!   one it depends on): else the host waits for itself.
//!
//! Coverage: plans whose first grouping was cut (`PathRepair::split`: each
//! had a cycle), and clock tasks with a member written above the clock but
//! run after it (an inlined callee inside a bracket: the fence's old cycle).

use mapal_ir::{CategoryIr, FuncId, ObjectId, Operation, PathPlan, TaskKind};
use proptest::strategy::{Strategy, ValueTree};
use proptest::test_runner::{Config, RngAlgorithm, TestRng, TestRunner};
use slotmap::SecondaryMap;

mod testgen;

fn members(kind: &TaskKind) -> Vec<mapal_ir::MorphismId> {
    match kind {
        TaskKind::Split { site, .. } => vec![*site],
        TaskKind::Seq { morphisms } => morphisms.clone(),
    }
}

/// What one plan showed: cut by the split, a fence over an inlined member.
#[derive(Default, Clone, Copy)]
struct Seen {
    plans: usize,
    cut: usize,
    inlined_fence: usize,
    across: usize,
}

fn check_plan(ir: &CategoryIr, f: FuncId, tag: &str) -> Seen {
    let plan: PathPlan = ir.path_plan(f);
    let topo = ir.topo_order(f);
    let pos: SecondaryMap<_, usize> = topo.iter().enumerate().map(|(i, &m)| (m, i)).collect();
    let n = plan.tasks.len();
    // Acyclic: Kahn over `deps`.
    let mut remaining: Vec<usize> = plan.tasks.iter().map(|t| t.deps.len()).collect();
    let mut order: Vec<usize> = (0..n).filter(|&t| remaining[t] == 0).collect();
    let mut i = 0;
    while i < order.len() {
        let done = order[i];
        i += 1;
        for (t, task) in plan.tasks.iter().enumerate() {
            if task.deps.contains(&done) {
                remaining[t] -= 1;
                if remaining[t] == 0 {
                    order.push(t);
                }
            }
        }
    }
    assert_eq!(order.len(), n, "{tag}: a cyclic plan {:?}", plan.tasks);
    assert!(plan.repair.merged.is_empty(), "{tag}: {:?}", plan.repair);
    // One task a morphism; the producer of each object.
    let mut task_of: SecondaryMap<mapal_ir::MorphismId, usize> = SecondaryMap::new();
    let mut producer: SecondaryMap<ObjectId, usize> = SecondaryMap::new();
    for (t, task) in plan.tasks.iter().enumerate() {
        for m in members(&task.kind) {
            assert!(task_of.insert(m, t).is_none(), "{tag}: {m:?} in two tasks");
            let target = ir.morphism(m).unwrap().target;
            if let Some(old) = producer.insert(target, t) {
                assert_eq!(old, t, "{tag}: a product's writers in two tasks");
            }
        }
    }
    let span = |t: usize| {
        let p: Vec<usize> = members(&plan.tasks[t].kind)
            .iter()
            .map(|&m| pos[m])
            .collect();
        (*p.iter().min().unwrap(), *p.iter().max().unwrap())
    };
    for c in plan.checkpoints.iter().filter(|c| c.topo != u32::MAX) {
        let mut stack: Vec<usize> = c.wait.iter().map(|e| e.task).collect();
        let mut walked = vec![false; n];
        while let Some(t) = stack.pop() {
            if std::mem::replace(&mut walked[t], true) {
                continue;
            }
            let task = &plan.tasks[t];
            let first = pos[members(&task.kind)[0]];
            assert!(
                !task.pinned || first as u32 <= c.at,
                "{tag}: the wait at topo {} (checkpoint {}) needs pinned task {t} (topo {first})",
                c.at,
                c.topo
            );
            stack.extend(task.deps.iter().copied());
        }
    }
    let mut seen = Seen {
        plans: 1,
        cut: usize::from(plan.repair.split > 0),
        ..Seen::default()
    };
    for (t, task) in plan.tasks.iter().enumerate() {
        for m in members(&task.kind) {
            if let Some(&p) = producer.get(ir.morphism(m).unwrap().source)
                && p != t
            {
                assert!(
                    task.deps.contains(&p),
                    "{tag}: task {t} reads task {p}'s object without waiting"
                );
            }
        }
        let TaskKind::Seq { morphisms } = &task.kind else {
            continue;
        };
        let [clock] = morphisms[..] else {
            continue;
        };
        let read = ir.morphism(clock).unwrap();
        if read.op != Operation::TimeMs {
            continue;
        }
        let at = pos[clock];
        for u in (0..n).filter(|&u| u != t) {
            let (lo, hi) = span(u);
            if hi < at {
                assert!(task.deps.contains(&u), "{tag}: the clock skips task {u}");
            } else if lo > at {
                assert!(
                    plan.tasks[u].deps.contains(&t),
                    "{tag}: task {u} runs before the clock it follows"
                );
                seen.inlined_fence += usize::from(
                    members(&plan.tasks[u].kind)
                        .iter()
                        .any(|&m| ir.morphism(m).unwrap().loc.start < read.loc.start),
                );
            } else {
                // Across the read: a loop's region (it runs as one unit at its
                // header), or a product completed after it whose other slots
                // the walk writes before it (a constant operand: no work of
                // its own) — never work of both sides in one task.
                let ms = members(&plan.tasks[u].kind);
                let looped = ms.iter().any(|&m| {
                    matches!(
                        ir.morphism(m).unwrap().op,
                        Operation::LoopEnter | Operation::LoopBack
                    )
                });
                let slots_only = ms.iter().filter(|&&m| pos[m] < at).all(|&m| {
                    let mm = ir.morphism(m).unwrap();
                    matches!(mm.op, Operation::Pair { .. })
                        && ms
                            .iter()
                            .any(|&w| pos[w] > at && ir.morphism(w).unwrap().target == mm.target)
                });
                assert!(
                    looped || slots_only,
                    "{tag}: task {u} does work on both sides of the clock"
                );
                seen.across += 1;
            }
        }
    }
    seen
}

fn check_ir(ir: &CategoryIr, tag: &str) -> Seen {
    let fs: Vec<FuncId> = ir.funcs().map(|(f, _)| f).collect();
    fs.into_iter().fold(Seen::default(), |acc, f| {
        let s = check_plan(ir, f, tag);
        Seen {
            plans: acc.plans + s.plans,
            cut: acc.cut + s.cut,
            inlined_fence: acc.inlined_fence + s.inlined_fence,
            across: acc.across + s.across,
        }
    })
}

fn lower(src: &str) -> CategoryIr {
    let po = mapal_syntax::parse(src);
    assert!(
        po.diagnostics.is_empty(),
        "parse: {:?}\n{src}",
        po.diagnostics
    );
    mapal_lower::lower(src, &po.program).unwrap_or_else(|d| panic!("lower: {d:?}\n{src}"))
}

/// A source program's three arms: lowered, rewritten, static + rewritten.
fn check_src(src: &str, tag: &str) -> Seen {
    let raw = check_ir(&lower(src), &format!("{tag}/raw"));
    let rewritten = check_ir(&mapal_rewrite::rewrite(lower(src)).ir, &format!("{tag}/rw"));
    let (folded, _) = mapal_rewrite::fold_static(lower(src));
    let shipped = check_ir(&mapal_rewrite::rewrite(folded).ir, &format!("{tag}/st"));
    [raw, rewritten, shipped]
        .into_iter()
        .fold(Seen::default(), |a, s| Seen {
            plans: a.plans + s.plans,
            cut: a.cut + s.cut,
            inlined_fence: a.inlined_fence + s.inlined_fence,
            across: a.across + s.across,
        })
}

/// `MAPAL_PATH_SEED` (one byte) draws another program set, `MAPAL_PATH_CASES`
/// more of it; the default is the deterministic one.
fn draw<T>(strat: impl Strategy<Value = T>, n: usize) -> Vec<T> {
    let seed = std::env::var("MAPAL_PATH_SEED")
        .ok()
        .and_then(|v| v.parse::<u8>().ok());
    let mut runner = match seed {
        Some(b) => TestRunner::new_with_rng(
            Config::default(),
            TestRng::from_seed(RngAlgorithm::ChaCha, &[b; 32]),
        ),
        None => TestRunner::deterministic(),
    };
    (0..n)
        .map(|_| strat.new_tree(&mut runner).unwrap().current())
        .collect()
}

fn cases(default: usize) -> usize {
    std::env::var("MAPAL_PATH_CASES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// The glue programs: every plan acyclic with nothing merged; the cut and
/// the inlined-fence shapes both reached.
#[test]
fn glue_programs_plan_a_dag() {
    let progs = draw(testgen::glue_strategy(), cases(96));
    let counts = testgen::par_count(&progs, |i, p| {
        let src = mapal_syntax::format_source(&p.src())
            .unwrap_or_else(|d| panic!("glue{i}: format {d:?}\n{}", p.src()));
        let s = check_src(&src, &format!("glue{i}"));
        [
            s.plans,
            s.cut,
            s.inlined_fence,
            usize::from(p.scalar_x()),
            usize::from(p.clock),
            usize::from(p.spine_after()),
            s.across,
        ]
    });
    let [plans, cut, fence, scalar_x, clocks, spine, across] = counts;
    eprintln!(
        "path-dag glue: {} programs, {plans} plans, cut {cut}, inlined fences {fence}, scalar x {scalar_x}, clocks {clocks}, spine clock + later inlined norm {spine}, tasks across a clock (a loop, a product's constant slot) {across}",
        progs.len()
    );
    assert!(cut > 0 && fence > 0 && spine > 0, "every shape reached");
}

/// The generator's other families: closed scripts (both modes), carried
/// loops, decode / prefill / block / flash sources.
#[test]
fn generated_programs_plan_a_dag() {
    let n = cases(48);
    let mut seen = Seen::default();
    let mut add = |s: Seen| {
        seen.plans += s.plans;
        seen.cut += s.cut;
        seen.inlined_fence += s.inlined_fence;
        seen.across += s.across;
    };
    for (k, strat) in [
        testgen::prog_strategy(true, false).boxed(),
        testgen::prog_strategy(false, false).boxed(),
        testgen::carry_prog_strategy(true).boxed(),
    ]
    .into_iter()
    .enumerate()
    {
        for (i, p) in draw(strat, n).into_iter().enumerate() {
            let tag = format!("script{k}.{i}");
            add(check_ir(&testgen::build(&p).ir, &format!("{tag}/raw")));
            add(check_ir(
                &mapal_rewrite::rewrite(testgen::build(&p).ir).ir,
                &format!("{tag}/rw"),
            ));
        }
    }
    let mut srcs: Vec<(String, String)> = Vec::new();
    for (i, p) in draw(testgen::decode_strategy(), n / 4).iter().enumerate() {
        srcs.push((format!("decode{i}"), testgen::decode_prog_src(p)));
    }
    for (i, p) in draw(testgen::prefill_strategy(), n / 4).iter().enumerate() {
        srcs.push((format!("prefill{i}"), testgen::prefill_prog_src(p)));
    }
    for (i, p) in draw(testgen::block_strategy(), n / 4).iter().enumerate() {
        srcs.push((format!("block{i}"), testgen::block_src(p, i % 2 == 0)));
    }
    for (i, p) in draw(testgen::flash_strategy(), n / 4).iter().enumerate() {
        srcs.push((format!("flash{i}"), testgen::flash_src(p)));
    }
    let counts = testgen::par_count(&srcs, |_, (tag, src)| {
        let s = check_src(src, tag);
        [s.plans, s.cut, s.inlined_fence, s.across]
    });
    add(Seen {
        plans: counts[0],
        cut: counts[1],
        inlined_fence: counts[2],
        across: counts[3],
    });
    eprintln!(
        "path-dag generated: {} plans, cut {}, inlined fences {}, tasks across a clock (a loop, a product's constant slot) {}",
        seen.plans, seen.cut, seen.inlined_fence, seen.across
    );
    assert!(seen.plans > 0);
}
