//! clock-order: `CategoryIr::inlined_at` / `text_pos` as the builder stamps
//! them, and the clock fence keyed on them. The fixture is what an inliner
//! makes of `t0; x -> callee -> z; t1` with `x` made before `t0`: the
//! callee's maps keep the callee's source lines (above `main`, line 0..2; or
//! below it, line 9) but carry the call site (line 4). No dataflow orders
//! them after `t0`: only the text position does.

use super::*;

fn at(line: u32) -> SourceLoc {
    SourceLoc {
        start: line * 10,
        end: line * 10 + 9,
    }
}

/// `main`: `x` (line 2), `t0` (3), the call (4) — the callee's map `w`, its
/// own clock read and map `v` when `inner_clock`, nested one call deeper
/// (the callee's line 1) when `nested` — then `t1` (5), printing both maps.
/// `callee_line` is where the callee's text starts.
fn bracket(
    callee_line: u32,
    inner_clock: bool,
    nested: bool,
) -> (mapal_ir::CategoryIr, mapal_ir::FuncId) {
    let mut b = IrBuilder::new();
    let body = identity_map_body(&mut b);
    let f = b
        .declare(FuncKind::Named, "main", Ty::IoToken, Ty::IoToken, at(1))
        .unwrap();
    {
        let mut fb = b.build_fn(f).unwrap();
        let token = fb.input();
        let eight = fb.constant(Value::I32(8), at(2)).unwrap();
        let x = fb.iota(eight, Dest::Fresh(None), at(2)).unwrap();
        let start = fb.time_ms(token, at(3)).unwrap();
        let mut token = fb.proj(start, 0, Dest::Fresh(None), at(3)).unwrap();
        // The inlined body: the call at line 4.
        let outer = fb.inline_scope();
        fb.enter_call(at(4).start);
        if nested {
            // The callee's own call (its line 1) of a second helper.
            fb.enter_call(at(callee_line + 1).start);
        }
        let w = fb.map(body, x, Dest::Fresh(None), at(callee_line)).unwrap();
        let mut v = w;
        if inner_clock {
            let s = fb.time_ms(token, at(callee_line + 1)).unwrap();
            token = fb
                .proj(s, 0, Dest::Fresh(None), at(callee_line + 1))
                .unwrap();
            v = fb
                .map(body, x, Dest::Fresh(None), at(callee_line + 2))
                .unwrap();
        }
        fb.set_inline_scope(outer);
        let stop = fb.time_ms(token, at(5)).unwrap();
        let token = fb.proj(stop, 0, Dest::Fresh(None), at(5)).unwrap();
        let zero = fb.constant(Value::I32(0), at(6)).unwrap();
        let mut token = token;
        for a in [w, v] {
            let head = fb.index(a, zero, Dest::Fresh(None), at(6)).unwrap();
            token = fb.print(token, head, at(6)).unwrap();
        }
        fb.output(token, None, at(7)).unwrap();
        fb.finish().unwrap();
    }
    let ir = b.seal(f).unwrap();
    assert!(validate(&ir).is_empty(), "{:?}", validate(&ir));
    (ir, f)
}

#[test]
fn inlined_work_runs_at_its_call_site() {
    for callee_line in [0, 9] {
        for nested in [false, true] {
            let tag = format!("callee line {callee_line}, nested {nested}");
            let (ir, f) = bracket(callee_line, false, nested);
            let reads = func_ops(&ir, f, |op| op == Operation::TimeMs);
            let maps = func_ops(&ir, f, |op| matches!(op, Operation::Map { .. }));
            let mut sites = vec![40];
            if nested {
                sites.push((callee_line + 1) * 10);
            }
            assert_eq!(ir.inlined_at(maps[0]), &sites[..], "{tag}");
            assert!(ir.inlined_at(reads[0]).is_empty(), "{tag}");
            let mut pos = sites.clone();
            pos.push(callee_line * 10);
            assert_eq!(ir.text_pos(maps[0]), pos, "{tag}");
            assert_eq!(ir.text_pos(reads[1]), vec![50], "{tag}");
            // The walk: `t0 < map < t1`; the epoch between them.
            let (t0, m, t1) = (
                topo_pos(&ir, f, reads[0]),
                topo_pos(&ir, f, maps[0]),
                topo_pos(&ir, f, reads[1]),
            );
            assert!(t0 < m && m < t1, "{tag}: {t0} {m} {t1}");
            assert_eq!(ir.clock_epoch(f)[maps[0]], 1, "{tag}");
            // The parallel walk: the map waits for `t0`, `t1` for the map.
            let plan = ir.path_plan(f);
            assert_acyclic(&plan);
            let (c0, c1, w) = (
                task_for(&plan, reads[0]),
                task_for(&plan, reads[1]),
                task_for(&plan, maps[0]),
            );
            assert!(plan.tasks[w].deps.contains(&c0), "{tag}: {:?}", plan.tasks);
            assert!(plan.tasks[c1].deps.contains(&w), "{tag}: {:?}", plan.tasks);
        }
    }
}

/// A clock read inside the inlined callee cuts at its place in the callee:
/// `w` (the callee's line before it) between `t0` and it, `v` (after it)
/// between it and `t1` — wherever the callee is written.
#[test]
fn a_clock_inside_the_callee_cuts_at_its_place_there() {
    for callee_line in [0, 9] {
        let (ir, f) = bracket(callee_line, true, true);
        let reads = func_ops(&ir, f, |op| op == Operation::TimeMs);
        let maps = func_ops(&ir, f, |op| matches!(op, Operation::Map { .. }));
        assert_eq!(reads.len(), 3);
        let ep = ir.clock_epoch(f);
        assert_eq!(
            [ep[maps[0]], ep[maps[1]]],
            [1, 2],
            "callee line {callee_line}"
        );
        assert_eq!(ep[reads[2]], 2, "t1 after the callee's read");
    }
}

/// A scope taken before an inlining restores the enclosing one: a morphism
/// minted after it carries no call site.
#[test]
fn the_scope_restores() {
    let (ir, f) = bracket(0, false, true);
    let reads = func_ops(&ir, f, |op| op == Operation::TimeMs);
    let prints = func_ops(&ir, f, |op| matches!(op, Operation::Print { .. }));
    assert!(ir.inlined_at(reads[1]).is_empty());
    assert!(prints.iter().all(|&p| ir.inlined_at(p).is_empty()));
}

/// clock-order, review round 3: a function reads the clock when it holds a
/// `TimeMs` or calls one that does, through any chain of calls
/// (`fn_reads_clock`; `quiet`, a pure call, does not), and its call is a clock
/// read of the caller (`reads_clock`): `w0` (line 2) before the call (line 3),
/// `w1` (line 4) after it in the walk and its epoch; in the parallel walk `w1`
/// is held until the host has run the call (`Task::fence` / `release`), and
/// the call waits for `w0`, as a clock read waits for the work before it.
#[test]
fn a_call_of_a_function_reading_the_clock_is_a_read() {
    let mut b = IrBuilder::new();
    let body = identity_map_body(&mut b);
    let leaf = b
        .declare(FuncKind::Named, "leaf", Ty::IoToken, Ty::IoToken, at(10))
        .unwrap();
    {
        let mut fb = b.build_fn(leaf).unwrap();
        let token = fb.input();
        let s = fb.time_ms(token, at(10)).unwrap();
        fb.proj(s, 0, Dest::Ret { slot: None }, at(10)).unwrap();
        fb.finish().unwrap();
    }
    let middle = b
        .declare(FuncKind::Named, "middle", Ty::IoToken, Ty::IoToken, at(11))
        .unwrap();
    {
        let mut fb = b.build_fn(middle).unwrap();
        let token = fb.input();
        fb.call(leaf, token, Dest::Ret { slot: None }, at(11))
            .unwrap();
        fb.finish().unwrap();
    }
    let quiet = b
        .declare(FuncKind::Named, "quiet", Ty::i32(), Ty::i32(), at(12))
        .unwrap();
    {
        let mut fb = b.build_fn(quiet).unwrap();
        let x = fb.input();
        fb.binop(Operation::Add, x, x, Dest::Ret { slot: None }, at(12))
            .unwrap();
        fb.finish().unwrap();
    }
    let f = b
        .declare(FuncKind::Named, "main", Ty::IoToken, Ty::IoToken, at(1))
        .unwrap();
    {
        let mut fb = b.build_fn(f).unwrap();
        let token = fb.input();
        let eight = fb.constant(Value::I32(8), at(1)).unwrap();
        let x = fb.iota(eight, Dest::Fresh(None), at(1)).unwrap();
        let w0 = fb.map(body, x, Dest::Fresh(None), at(2)).unwrap();
        let mut token = fb.call(middle, token, Dest::Fresh(None), at(3)).unwrap();
        let w1 = fb.map(body, x, Dest::Fresh(None), at(4)).unwrap();
        let three = fb.constant(Value::I32(3), at(5)).unwrap();
        let q = fb.call(quiet, three, Dest::Fresh(None), at(5)).unwrap();
        let zero = fb.constant(Value::I32(0), at(6)).unwrap();
        for a in [w0, w1] {
            let head = fb.index(a, zero, Dest::Fresh(None), at(6)).unwrap();
            token = fb.print(token, head, at(6)).unwrap();
        }
        token = fb.print(token, q, at(6)).unwrap();
        fb.output(token, None, at(7)).unwrap();
        fb.finish().unwrap();
    }
    let ir = b.seal(f).unwrap();
    assert!(validate(&ir).is_empty(), "{:?}", validate(&ir));
    let reading: Vec<bool> = [leaf, middle, quiet, f]
        .iter()
        .map(|&g| ir.fn_reads_clock(g))
        .collect();
    assert_eq!(reading, [true, true, false, true]);
    let calls = func_ops(&ir, f, |op| matches!(op, Operation::Call(_)));
    let maps = func_ops(&ir, f, |op| matches!(op, Operation::Map { .. }));
    let [call, pure] = calls[..] else {
        panic!("two calls: {calls:?}")
    };
    assert!(ir.reads_clock(call) && !ir.reads_clock(pure));
    let (m0, c, m1) = (
        topo_pos(&ir, f, maps[0]),
        topo_pos(&ir, f, call),
        topo_pos(&ir, f, maps[1]),
    );
    assert!(m0 < c && c < m1, "{m0} {c} {m1}");
    let ep = ir.clock_epoch(f);
    assert_eq!([ep[maps[0]], ep[maps[1]], ep[pure]], [0, 1, 1]);
    let plan = ir.path_plan(f);
    assert_acyclic(&plan);
    let w1 = &plan.tasks[task_for(&plan, maps[1])];
    assert_eq!(
        (w1.fence, w1.release),
        (Some(c), Some(c)),
        "{:?}",
        plan.tasks
    );
    let w0 = task_for(&plan, maps[0]);
    assert!(plan.tasks[w0].fence.is_none());
    let cp = plan
        .checkpoints
        .iter()
        .find(|cp| cp.topo == c)
        .expect("the call's checkpoint");
    assert!(
        cp.wait
            .iter()
            .any(|w| w.task == w0 && w.threshold.is_none()),
        "the call waits for `w0`: {cp:?}"
    );
}
