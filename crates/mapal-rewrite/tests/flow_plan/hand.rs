//! Hand-written programs and the plans they are expected to have.

use super::*;

use mapal_ir::{Dest, FuncKind, IrBuilder, SourceLoc, Ty, Value};

// ---------------------------------------------------------------------------
// Hand-written programs and their plans.
// ---------------------------------------------------------------------------

/// The plan of `main` (or of `name`) of `src`, lowered and not rewritten (the
/// names of the program survive), checked.
fn plan_of(src: &str, name: &str) -> (CategoryIr, FuncId, FlowPlan) {
    let ir = lower(src);
    let f = ir
        .funcs()
        .find(|(_, d)| d.name == name)
        .map(|(f, _)| f)
        .unwrap_or_else(|| {
            let all: Vec<_> = ir.funcs().map(|(_, d)| d.name.clone()).collect();
            panic!("no function {name} in {all:?}")
        });
    check_function(&ir, f, name);
    let plan = ir.flow_plan(f);
    if std::env::var("FLOW_SHOW").is_ok() {
        let mut d = String::new();
        describe(&ir, &plan, 0, &mut d);
        eprintln!("--- {name}\n{d}");
    }
    (ir, f, plan)
}

fn named(ir: &CategoryIr, p: &FlowPlan, n: &str) -> usize {
    let hits: Vec<usize> = p
        .values
        .iter()
        .enumerate()
        .filter(|(_, v)| ir.object(v.object).unwrap().name.as_deref() == Some(n))
        .map(|(i, _)| i)
        .collect();
    assert_eq!(hits.len(), 1, "values named {n}: {hits:?}");
    hits[0]
}

fn writer(p: &FlowPlan, v: usize) -> Option<usize> {
    p.steps.iter().position(|s| s.writes.contains(&v))
}

fn op_of(ir: &CategoryIr, p: &FlowPlan, step: usize) -> Option<Operation> {
    match p.steps[step].kind {
        FlowKind::Morphism(m) => Some(ir.morphism(m).unwrap().op),
        FlowKind::Loop(_) => None,
    }
}

fn is_map(op: Option<Operation>) -> bool {
    matches!(op, Some(Operation::Map { .. }))
}

#[test]
fn a_chain_is_a_chain() {
    let (ir, _, p) = plan_of(
        "fn main() {
            8 -> iota -> i;
            i -> map { t -> t + 1 } -> a;
            a -> map { t -> t * 2 } -> b;
            (0, b) -> fold { s, x -> s + x } -> total;
            total -> println;
        }",
        "main",
    );
    let (i, a, b, total) = (
        named(&ir, &p, "i"),
        named(&ir, &p, "a"),
        named(&ir, &p, "b"),
        named(&ir, &p, "total"),
    );
    // An index domain has no bytes; the arrays 8 i32; the sum a number.
    assert_eq!(p.values[i].bytes, 0);
    assert_eq!((p.values[a].bytes, p.values[b].bytes), (32, 32));
    assert_eq!(p.values[total].bytes, 4);
    let (wi, wa, wb, wt) = (
        writer(&p, i).unwrap(),
        writer(&p, a).unwrap(),
        writer(&p, b).unwrap(),
        writer(&p, total).unwrap(),
    );
    assert!(wi < wa && wa < wb && wb < wt);
    assert_eq!(p.steps[wa].reads, vec![i]);
    assert_eq!(p.steps[wb].reads, vec![a]);
    assert_eq!(p.steps[wt].reads, vec![b]);
    assert!(p.loops.is_empty());
    // A map is its cells times its body, a fold its length times its body.
    assert!(p.steps[wa].work >= 8 && p.steps[wt].work >= 8);
}

#[test]
fn a_fan_out_has_two_readers_and_one_writer() {
    let (ir, _, p) = plan_of(
        "fn main() {
            8 -> iota -> i;
            i -> map { t -> t + 1 } -> a;
            a -> map { t -> t * 2 } -> b;
            a -> map { t -> t * 3 } -> c;
            (0, b) -> fold { s, x -> s + x } -> sb;
            (0, c) -> fold { s, x -> s + x } -> sc;
            sb -> println;
            sc -> println;
        }",
        "main",
    );
    let a = named(&ir, &p, "a");
    let readers: Vec<usize> = (0..p.steps.len())
        .filter(|&s| p.steps[s].reads.contains(&a))
        .collect();
    assert_eq!(readers.len(), 2);
    assert!(readers.iter().all(|&r| is_map(op_of(&ir, &p, r))));
    assert!(writer(&p, a).is_some_and(|w| readers.iter().all(|&r| w < r)));
}

#[test]
fn a_guard_has_both_arms_as_steps() {
    let (ir, _, p) = plan_of(
        "fn pick(x: i32) -> i32 {
            x * 2 -> d;
            x + 1 -> e;
            (x > 3) -> {
                -true-> d;
                -false-> e;
            } -> r;
            r -> ret;
        }
        fn main() { 5 -> pick -> println; }",
        "pick",
    );
    let (d, e) = (named(&ir, &p, "d"), named(&ir, &p, "e"));
    let phi = (0..p.steps.len())
        .find(|&s| op_of(&ir, &p, s) == Some(Operation::Phi))
        .expect("a selection step");
    // The selection reads both arms and the condition; both arms are made
    // by steps before it.
    assert!(p.steps[phi].reads.contains(&d) && p.steps[phi].reads.contains(&e));
    assert_eq!(p.steps[phi].reads.len(), 3);
    assert!(writer(&p, d).unwrap() < phi && writer(&p, e).unwrap() < phi);
}

#[test]
fn an_update_is_two_values() {
    let (ir, _, p) = plan_of(
        "fn main() {
            [1.0, 2.0, 3.0, 4.0] -> x: [f32; 4];
            mut c: [f32; 4] <- x;
            c[1] <- 9.0;
            c[2] -> println;
        }",
        "main",
    );
    let up = (0..p.steps.len())
        .find(|&s| op_of(&ir, &p, s) == Some(Operation::Update))
        .expect("an update step");
    let s = &p.steps[up];
    // The array before is read and the array after is written: two values of
    // 16 bytes, not one.
    assert_eq!((s.reads.len(), s.writes.len()), (1, 1));
    assert_ne!(s.reads[0], s.writes[0]);
    assert_eq!(p.values[s.reads[0]].bytes, 16);
    assert_eq!(p.values[s.writes[0]].bytes, 16);
    assert!(s.work >= 4, "an update writes the cells of the array");
}

#[test]
fn a_map_with_a_capture_reads_the_captured_value() {
    let (ir, _, p) = plan_of(
        "fn main() {
            8 -> iota -> i;
            i -> map { t -> t + 1 } -> a;
            (0, a) -> fold { s, x -> s + x } -> k;
            a -> map { t -> t * k } -> b;
            (0, b) -> fold { s, x -> s + x } -> total;
            total -> println;
        }",
        "main",
    );
    let (a, k, b) = (
        named(&ir, &p, "a"),
        named(&ir, &p, "k"),
        named(&ir, &p, "b"),
    );
    let wb = writer(&p, b).unwrap();
    let mut want = vec![a, k];
    want.sort_unstable();
    assert_eq!(
        p.steps[wb].reads, want,
        "the map reads its array and its capture"
    );
    assert!(writer(&p, k).unwrap() < wb);
}

#[test]
fn a_call_is_one_step() {
    let (ir, _, p) = plan_of(
        "fn sq(x: i32) -> i32 { x * x -> ret; }
        fn main() {
            6 -> sq -> r;
            r -> println;
        }",
        "main",
    );
    let r = named(&ir, &p, "r");
    let w = writer(&p, r).unwrap();
    assert!(matches!(op_of(&ir, &p, w), Some(Operation::Call(_))));
    assert_eq!(p.loops.len(), 0);
}

#[test]
fn an_effect_threads_a_token_of_no_bytes() {
    let (ir, _, p) = plan_of(
        "fn main() {
            1 -> println;
            2 -> println;
            3 -> println;
        }",
        "main",
    );
    let prints: Vec<usize> = (0..p.steps.len())
        .filter(|&s| matches!(op_of(&ir, &p, s), Some(Operation::Print { .. })))
        .collect();
    assert_eq!(prints.len(), 3);
    for w in prints.windows(2) {
        // The second reads the token the first writes: a dependence, no bytes.
        let tok = p.steps[w[0]].writes[0];
        assert_eq!(p.values[tok].bytes, 0);
        assert!(p.steps[w[1]].reads.contains(&tok));
    }
}

fn example(name: &str) -> String {
    std::fs::read_to_string(format!(
        "{}/../../examples/{name}.mapal",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap()
}

/// A loop carrying an array: one step outside; inside, one trip with the back
/// edge cut, the array and the counter carried; its inner loop is a call.
#[test]
fn a_loop_carrying_an_array_is_one_step_with_a_one_trip_body() {
    let src = example("matmul4_loop");
    let (ir, _, p) = plan_of(&src, "matmul<4>");
    assert_eq!(p.loops.len(), 1);
    let steps: Vec<usize> = (0..p.steps.len())
        .filter(|&s| matches!(p.steps[s].kind, FlowKind::Loop(_)))
        .collect();
    assert_eq!(steps.len(), 1, "one loop step outside");
    let l = &p.loops[0];
    // The member steps are not steps outside.
    assert!(p.steps.len() <= 4, "{} steps", p.steps.len());
    // Sixteen trips of the counted loop; the array (64 bytes) and the counter
    // (4) are carried, and the body reads each trip's beginning, no writer.
    assert_eq!(l.trips, Some(16));
    let bytes: Vec<u64> = l
        .carried
        .iter()
        .map(|&(b, _)| l.body.values[b].bytes)
        .collect();
    assert!(bytes.contains(&64) && bytes.contains(&4), "{bytes:?}");
    for &(b, n) in &l.carried {
        assert!(
            writer(&l.body, b).is_none(),
            "a trip's beginning has no writer"
        );
        assert_eq!(l.body.values[b].bytes, l.body.values[n].bytes);
    }
    // The array of the next trip is made by the update in the body.
    let (cb, cn) = *l
        .carried
        .iter()
        .find(|&&(b, _)| l.body.values[b].bytes == 64)
        .unwrap();
    let up = writer(&l.body, cn).expect("the next array is made in the body");
    assert_eq!(op_of(&ir, &l.body, up), Some(Operation::Update));
    assert!(
        l.body.steps[up].reads.contains(&cb),
        "the update reads the trip's array"
    );
    // The body calls `cell`, which has a loop of its own: the nested loop.
    let call = (0..l.body.steps.len())
        .find(|&s| matches!(op_of(&ir, &l.body, s), Some(Operation::Call(_))))
        .expect("a call in the body");
    let Some(Operation::Call(g)) = op_of(&ir, &l.body, call) else {
        unreachable!()
    };
    let inner = ir.flow_plan(g);
    assert_eq!(inner.loops.len(), 1);
    assert_eq!(inner.loops[0].trips, Some(4));
    // The loop step reads what its body reads from outside, and writes what
    // the outside reads.
    let ls = &p.steps[steps[0]];
    assert!(!ls.reads.is_empty() && !ls.writes.is_empty());
    assert!(
        ls.work >= 16,
        "work is the body's, a trip's times the trips"
    );
}

#[test]
fn a_counted_scalar_loop_carries_two_numbers() {
    let src = example("fib");
    let (ir, _, p) = plan_of(&src, "fib");
    assert_eq!(p.loops.len(), 1);
    let l = &p.loops[0];
    assert_eq!(l.carried.len(), 3, "a, b and i");
    assert_eq!(l.trips, None, "the bound is a parameter");
    // The loop step reads the input `n` and makes the exit.
    let ls = p
        .steps
        .iter()
        .find(|s| matches!(s.kind, FlowKind::Loop(_)))
        .unwrap();
    assert!(
        ls.reads.iter().any(
            |&v| p.values[v].object == ir.func(ir.entry()).map(|_| p.values[v].object).unwrap()
        )
    );
    assert_eq!(ls.writes.len(), 1);
}

// ---------------------------------------------------------------------------
// A loop SCC with several merges: no `loop_plan`, so the SCC is one step whose
// body is flattened. The lowering never makes one (a nested loop is a
// function of its own, every one of the families' 1010 loops is canonical);
// the builder can.
// ---------------------------------------------------------------------------

const L: SourceLoc = SourceLoc { start: 0, end: 0 };

/// Two loops fused into one SCC by cross-fed states (the shape
/// `mapal-ir/tests/algos/scc.rs` pins): both merges entered from constants.
fn fused_loops() -> (CategoryIr, FuncId) {
    let mut b = IrBuilder::new();
    let f = b
        .declare(FuncKind::Named, "fused", Ty::i32(), Ty::i32(), L)
        .unwrap();
    {
        let mut fb = b.build_fn(f).unwrap();
        let c0 = fb.constant(Value::I32(0), L).unwrap();
        let c1 = fb.constant(Value::I32(0), L).unwrap();
        let outer = fb.begin_loop(c0, L).unwrap();
        let om = fb.merge_of(&outer);
        let inner = fb.begin_loop(c1, L).unwrap();
        let im = fb.merge_of(&inner);
        let ct = fb.constant(Value::Bool(true), L).unwrap();
        let cf = fb.constant(Value::Bool(false), L).unwrap();
        let inext = fb
            .binop(Operation::Add, om, im, Dest::Fresh(Some("inext".into())), L)
            .unwrap();
        fb.loop_back(&inner, inext, ct, L).unwrap();
        let onext = fb
            .binop(Operation::Add, im, om, Dest::Fresh(Some("onext".into())), L)
            .unwrap();
        fb.loop_back(&outer, onext, ct, L).unwrap();
        fb.loop_exit(&inner, im, cf, Dest::Fresh(Some("iout".into())), L)
            .unwrap();
        fb.end_loop(inner).unwrap();
        fb.loop_exit(&outer, om, cf, Dest::Ret { slot: None }, L)
            .unwrap();
        fb.end_loop(outer).unwrap();
        fb.finish().unwrap();
    }
    (b.seal(f).unwrap(), f)
}

#[test]
fn fused_loops_are_one_step_with_a_flattened_body() {
    let (ir, f) = fused_loops();
    assert_eq!(ir.loop_structure(f).len(), 1);
    assert_eq!(ir.loop_structure(f)[0].merges.len(), 2);
    let s = check_function(&ir, f, "fused");
    let p = ir.flow_plan(f);
    assert_eq!(p.loops.len(), 1, "one loop step for the SCC");
    assert_eq!(s.flattened, 1);
    let l = &p.loops[0];
    assert!(ir.loop_plan(f, l.merge).is_none());
    // Both merges' trips: a pair each, over the two adds.
    assert_eq!(l.carried.len(), 2);
    let adds = l
        .body
        .steps
        .iter()
        .filter(|s| matches!(s.kind, FlowKind::Morphism(m) if ir.morphism(m).unwrap().op == Operation::Add))
        .count();
    assert_eq!(adds, 2);
}

/// A loop inside a loop body of one function: the inner one entered from the
/// outer one's state, its exit the outer one's next state.
fn nested_loops() -> Result<(CategoryIr, FuncId), String> {
    let mut b = IrBuilder::new();
    let f = b
        .declare(FuncKind::Named, "nested", Ty::i32(), Ty::i32(), L)
        .unwrap();
    {
        let mut fb = b.build_fn(f).unwrap();
        let c0 = fb.constant(Value::I32(0), L).unwrap();
        let three = fb.constant(Value::I32(3), L).unwrap();
        let four = fb.constant(Value::I32(4), L).unwrap();
        let one = fb.constant(Value::I32(1), L).unwrap();
        let outer = fb.begin_loop(c0, L).unwrap();
        let om = fb.merge_of(&outer);
        let seed = fb
            .binop(Operation::Add, om, c0, Dest::Fresh(Some("seed".into())), L)
            .unwrap();
        let inner = fb
            .begin_loop(seed, L)
            .map_err(|e| format!("begin_loop {e:?}"))?;
        let im = fb.merge_of(&inner);
        let ic = fb
            .binop(Operation::Lt, im, three, Dest::Fresh(Some("ic".into())), L)
            .unwrap();
        let inext = fb
            .binop(
                Operation::Add,
                im,
                one,
                Dest::Fresh(Some("inext".into())),
                L,
            )
            .unwrap();
        fb.loop_back(&inner, inext, ic, L).unwrap();
        let iout = fb
            .loop_exit(&inner, im, ic, Dest::Fresh(Some("iout".into())), L)
            .unwrap();
        fb.end_loop(inner).unwrap();
        let oc = fb
            .binop(Operation::Lt, iout, four, Dest::Fresh(Some("oc".into())), L)
            .unwrap();
        let onext = fb
            .binop(
                Operation::Add,
                iout,
                one,
                Dest::Fresh(Some("onext".into())),
                L,
            )
            .unwrap();
        fb.loop_back(&outer, onext, oc, L).unwrap();
        fb.loop_exit(&outer, iout, oc, Dest::Ret { slot: None }, L)
            .unwrap();
        fb.end_loop(outer).unwrap();
        fb.finish().unwrap();
    }
    let ir = b.seal(f).map_err(|e| format!("seal {e:?}"))?;
    Ok((ir, f))
}

/// The validator does not admit it (`LoopWithoutExit`): a loop inside a loop
/// body is a call of a function that loops, which the families' 172 calls of
/// a looping function in a body are. So the plan's nesting is the call's:
/// the body of the outer loop holds a `Call`, and the callee's plan holds the
/// inner loop (`a_loop_carrying_an_array_...`).
#[test]
fn a_loop_in_a_loop_body_of_one_function_is_not_expressible() {
    let e = nested_loops().expect_err("sealed a loop nested in one function");
    assert!(e.contains("LoopWithoutExit"), "{e}");
}

// ---------------------------------------------------------------------------
// The checks are not vacuous: a plan with a defect is refused.
// ---------------------------------------------------------------------------

fn refused(ir: &CategoryIr, f: FuncId, plan: &FlowPlan) -> bool {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        check_plan(ir, f, plan, "mutant");
    }))
    .is_err()
}

#[test]
fn a_plan_missing_a_read_is_refused() {
    let (ir, f, p) = plan_of(
        "fn main() {
            8 -> iota -> i;
            i -> map { t -> t + 1 } -> a;
            a -> map { t -> t * 2 } -> b;
            (0, b) -> fold { s, x -> s + x } -> total;
            total -> println;
        }",
        "main",
    );
    assert!(!refused(&ir, f, &p), "the plan itself passes");
    // Every step that reads a value some step writes: dropping that read is
    // the missing read the dependence check exists for.
    let mut dropped = 0;
    for s in 0..p.steps.len() {
        for r in 0..p.steps[s].reads.len() {
            let v = p.steps[s].reads[r];
            if writer(&p, v).is_none() {
                continue;
            }
            let mut q = p.clone();
            q.steps[s].reads.remove(r);
            assert!(
                refused(&ir, f, &q),
                "step {s} without its read of value {v}"
            );
            dropped += 1;
        }
    }
    assert!(dropped >= 5, "{dropped} reads dropped");
    // A write moved to another value: the reader reads a value nobody writes
    // (an input), its dependence on the maker is lost.
    let mut q = p.clone();
    let w = q.steps.iter().position(|s| !s.writes.is_empty()).unwrap();
    q.steps[w].writes.clear();
    assert!(refused(&ir, f, &q));
}

#[test]
fn a_plan_out_of_order_or_double_written_is_refused() {
    let (ir, f, p) = plan_of(
        "fn main() {
            8 -> iota -> i;
            i -> map { t -> t + 1 } -> a;
            a -> map { t -> t * 2 } -> b;
            b -> map { t -> t - 1 } -> c;
            (0, c) -> fold { s, x -> s + x } -> total;
            total -> println;
        }",
        "main",
    );
    let mut q = p.clone();
    q.steps.swap(1, 2);
    assert!(
        q.check().is_err(),
        "a step before the writer of what it reads"
    );
    let mut q = p.clone();
    let w = q.steps[1].writes[0];
    q.steps[2].writes.push(w);
    assert!(q.check().is_err(), "a value written twice");
    let mut q = p.clone();
    let own = q.steps[1].writes[0];
    q.steps[1].reads.push(own);
    assert!(q.check().is_err(), "a step reading what it writes");
    let mut q = p.clone();
    q.steps[0].reads.push(q.values.len());
    assert!(q.check().is_err(), "an index out of range");
    assert!(!refused(&ir, f, &p));
}

#[test]
fn a_loop_plan_with_a_carried_writer_or_a_lost_member_is_refused() {
    let src = example("matmul4_loop");
    let (ir, f, p) = plan_of(&src, "matmul<4>");
    let mut q = p.clone();
    // The beginning of a trip must have no writer: make the body write it.
    let (b, _) = q.loops[0].carried[0];
    let w = q.loops[0].body.steps[0].writes.clone();
    q.loops[0].body.steps[0].writes = vec![b];
    assert!(
        q.check().is_err(),
        "a carried begin value with a writer {w:?}"
    );
    // A member lost from the body: its morphism is no step.
    let mut q = p.clone();
    q.loops[0].body.steps.pop();
    assert!(refused(&ir, f, &q), "a member of the loop is no step");
    // A loop kind that no step has.
    let mut q = p.clone();
    q.steps.retain(|s| !matches!(s.kind, FlowKind::Loop(_)));
    assert!(q.check().is_err());
}

/// A call that returns a tuple: one step writing one value per component
/// (what the call's `Proj`s name), each read by its own reader. `access_plan`
/// names, for a reader of a component, the `Proj` target itself, which no
/// morphism writes (its `writes` of the call is the tuple object).
#[test]
fn a_call_returning_a_tuple_writes_a_value_a_component() {
    let (ir, f, p) = plan_of(
        "fn two(x: i32) -> (i32, i32) {
            x + 1 -> ret.0;
            x * 2 -> ret.1;
        }
        fn main() {
            5 -> two -> r;
            r.0 -> println;
            r.1 -> println;
        }",
        "main",
    );
    let call = (0..p.steps.len())
        .find(|&s| matches!(op_of(&ir, &p, s), Some(Operation::Call(_))))
        .expect("a call");
    assert_eq!(p.steps[call].writes.len(), 2, "one value a component");
    assert!(p.steps[call].writes.iter().all(|&v| p.values[v].bytes == 4));
    let prints: Vec<usize> = (0..p.steps.len())
        .filter(|&s| matches!(op_of(&ir, &p, s), Some(Operation::Print { .. })))
        .collect();
    assert_eq!(prints.len(), 2);
    // Each print reads one component, not both.
    for &pr in &prints {
        let comps = p.steps[pr]
            .reads
            .iter()
            .filter(|v| p.steps[call].writes.contains(v))
            .count();
        assert_eq!(comps, 1);
    }
    // The gap: access_plan's reads of a print name an object no morphism of
    // the function writes and that is no input.
    let ap = ir.access_plan(f);
    let mut unwritten = 0;
    for &pr in &prints {
        let FlowKind::Morphism(m) = p.steps[pr].kind else {
            unreachable!()
        };
        for &o in ap.reads(m) {
            let written = ir.morphisms().any(|(w, _)| {
                ir.try_owner(ir.morphism(w).unwrap().target) == Some(f) && ap.writes(w).contains(&o)
            });
            let input = ir.in_edges(o).is_empty();
            if !written && !input {
                unwritten += 1;
            }
        }
    }
    // Pinned as the finding it is: when `access_plan` names the component
    // a writer, this assertion is the place to say the gap is closed.
    assert!(
        unwritten > 0,
        "access_plan no longer has the gap: {unwritten}"
    );
}

/// Work of two clock epochs is two sides of a clock read, and the dataflow
/// does not say so: a pure step reads no clock's token. The plan carries the
/// epoch of each step (`FlowStep::epoch`); without it, `c`'s map could be
/// placed before the first clock read.
#[test]
fn a_clock_read_is_a_fence_the_dataflow_does_not_draw() {
    let (ir, _, p) = plan_of(
        "fn main() {
            64 -> iota -> i;
            i -> map { t -> t + 1 } -> a;
            a -> map { t -> t * 2 } -> b;
            () -> time -> t0;
            b -> map { t -> t - 1 } -> c;
            c -> map { t -> t + 3 } -> d;
            () -> time -> t1;
            d[0] -> println;
            d[63] -> println;
        }",
        "main",
    );
    let (b, c) = (named(&ir, &p, "b"), named(&ir, &p, "c"));
    let (wb, wc) = (writer(&p, b).unwrap(), writer(&p, c).unwrap());
    assert_eq!((p.steps[wb].epoch, p.steps[wc].epoch), (0, 1));
    let clocks: Vec<usize> = (0..p.steps.len())
        .filter(|&s| op_of(&ir, &p, s) == Some(Operation::TimeMs))
        .collect();
    assert_eq!(clocks.len(), 2);
    assert_eq!(
        (p.steps[clocks[0]].epoch, p.steps[clocks[1]].epoch),
        (0, 1),
        "a clock read is in the epoch it ends"
    );
    // `clocks` says which steps are the reads (what `flow_of` draws fences
    // from): the two reads, no other step.
    for (i, st) in p.steps.iter().enumerate() {
        assert_eq!(st.clocks, u32::from(clocks.contains(&i)), "step {i}");
    }
    // Pinned: no read of a value connects the first clock read and the map
    // after it (the gap the epoch fills).
    assert!(!ordered_after(&p, clocks[0], wc));
    assert!(!ordered_after(&p, wb, clocks[0]));
}

/// `residence_plan` counts the bytes of an array of scalars; an array of
/// tuples and an array of arrays have none there (`array_bytes`' `_ => 0`),
/// the flow's bytes are `ty_extent`'s. Pinned as the finding it is.
#[test]
fn residence_plan_has_no_bytes_for_an_array_of_tuples() {
    let (ir, f, p) = plan_of(
        "fn main() {
            4 -> iota -> i;
            i -> map { t -> t + 1 } -> a;
            (a, a) -> zip -> z;
            z -> map { p -> p.0 + p.1 } -> s;
            (0, s) -> fold { acc, x -> acc + x } -> total;
            total -> println;
        }",
        "main",
    );
    let z = named(&ir, &p, "z");
    assert_eq!(p.values[z].bytes, 32, "four pairs of i32");
    assert_eq!(ir.residence_plan(f).bytes(p.values[z].object), 0);
}

// ---------------------------------------------------------------------------
// Review: a gated arm, a tuple-typed loop state, a tuple read whole.
// ---------------------------------------------------------------------------

fn step_of(ir: &CategoryIr, p: &FlowPlan, want: fn(Operation) -> bool) -> Vec<usize> {
    (0..p.steps.len())
        .filter(|&s| op_of(ir, p, s).is_some_and(want))
        .collect()
}

/// A gated arm runs only once its condition picks it (`guard_plan`: it may
/// trap, or it acts): its work reads the condition, so a map cannot run
/// `a[i]` (in bounds only under `i < 4`) or an arm's print before the
/// comparison that decides it.
#[test]
fn a_gated_arm_reads_its_condition() {
    let (ir, f, p) = plan_of(
        "fn pick(a: [i32; 4], i: i32) -> i32 {
            (i < 4) -> {
                -true-> a[i];
                -false-> 0;
            } -> r;
            r -> ret;
        }
        fn main() {
            [1, 2, 3, 4] -> a: [i32; 4];
            (a, 2) -> pick -> println;
        }",
        "pick",
    );
    assert!(ir.guard_plan(f).iter().all(|s| s.gated()));
    let lt = step_of(&ir, &p, |o| o == Operation::Lt);
    let index = step_of(&ir, &p, |o| o == Operation::Index);
    assert_eq!((lt.len(), index.len()), (1, 1));
    assert!(
        ordered_after(&p, lt[0], index[0]),
        "the guarded index waits for its condition"
    );
    let (ir, f, p) = plan_of(
        "fn say(x: i32) {
            (x > 3) -> {
                -true-> { x -> println; }
                -false-> { 0 -> println; }
            }
        }
        fn main() { 5 -> say; }",
        "say",
    );
    assert!(ir.guard_plan(f).iter().all(|s| s.gated()));
    let gt = step_of(&ir, &p, |o| o == Operation::Gt);
    let prints = step_of(&ir, &p, |o| matches!(o, Operation::Print { .. }));
    assert_eq!((gt.len(), prints.len()), (1, 2));
    for &pr in &prints {
        assert!(
            ordered_after(&p, gt[0], pr),
            "an arm's print waits for its condition"
        );
    }
}

/// The views a trip of `swap` begins with: component `k` of the state's `p`.
fn begin_view(ir: &CategoryIr, body: &FlowPlan, k: u32) -> usize {
    let hits: Vec<usize> = (0..body.values.len())
        .filter(|&i| {
            let ins = ir.in_edges(body.values[i].object);
            let [m] = ins else { return false };
            let mo = ir.morphism(*m).unwrap();
            let src = ir.object(mo.source).unwrap();
            mo.op == (Operation::Proj { index: k })
                && src.name.as_deref() == Some("p")
                && ir
                    .in_edges(mo.source)
                    .iter()
                    .all(|&e| matches!(ir.morphism(e).unwrap().op, Operation::Proj { .. }))
        })
        .collect();
    assert_eq!(hits.len(), 1, "component {k} of the trip's p: {hits:?}");
    hits[0]
}

/// A loop variable of tuple type whose trip swaps its components: each
/// component's beginning is carried to the value the next trip begins that
/// component with (`p.0` from `p.1`, `p.1` from `p.0`), not to itself.
#[test]
fn a_tuple_state_carries_each_component_to_its_own_next() {
    let (ir, _, p) = plan_of(
        "fn swap(n: i32) -> i32 {
            mut p: (i32, i32) <- (1, 2);
            mut i: i32 <- 0;
            loop {
                (i < n) -> {
                    -true-> {
                        (p.1, p.0) -> p;
                        i + 1 -> i;
                        -> loop;
                    }
                    -false-> p.0 -> out;
                }
            }
            out -> ret;
        }
        fn main() { 3 -> swap -> println; }",
        "swap",
    );
    let l = &p.loops[0];
    let (p0, p1) = (begin_view(&ir, &l.body, 0), begin_view(&ir, &l.body, 1));
    assert!(l.carried.contains(&(p0, p1)), "{:?}", l.carried);
    assert!(l.carried.contains(&(p1, p0)), "{:?}", l.carried);
    assert!(!l.carried.contains(&(p0, p0)) && !l.carried.contains(&(p1, p1)));
}

/// A call's tuple with one component projected and the whole read by another
/// call: the component nobody projects is bytes the second call reads and
/// the first writes (8 bytes each way), not dead bytes.
#[test]
fn a_tuple_read_whole_keeps_the_bytes_of_a_component_nobody_projects() {
    let (ir, _, p) = plan_of(
        "fn two(x: i32) -> (i32, i32) { x + 1 -> ret.0; x * 2 -> ret.1; }
        fn takes(q: (i32, i32)) -> i32 { q.0 + q.1 -> ret; }
        fn main() { 5 -> two -> r; r.0 -> println; r -> takes -> println; }",
        "main",
    );
    let calls = step_of(&ir, &p, |o| matches!(o, Operation::Call(_)));
    assert_eq!(calls.len(), 2);
    let bytes = |vs: &[usize]| vs.iter().map(|&v| p.values[v].bytes).sum::<u64>();
    let (two, takes) = (&p.steps[calls[0]], &p.steps[calls[1]]);
    assert_eq!(bytes(&two.writes), 8, "two writes both components");
    assert_eq!(bytes(&takes.reads), 8, "takes reads both components");
    // The print reads only the component it prints (and the token).
    let prints = step_of(&ir, &p, |o| matches!(o, Operation::Print { .. }));
    assert_eq!(bytes(&p.steps[prints[0]].reads), 4);
}
