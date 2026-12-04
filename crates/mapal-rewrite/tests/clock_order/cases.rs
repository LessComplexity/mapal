//! clock-order, review round 2's findings. Finding 1: the parallel walk
//! holds the work written after a loop that reads the clock until the host
//! has run the loop (`Task::release`), and a scalar component across such a
//! loop is cut (else the host waited, before the loop, for a task held until
//! after it); the same after a call of a helper that reads the clock (round
//! 3), and when a gated arm after it reads it beside work written before
//! (round 6). Finding 2 (closed by ADR-0053 step 1, guard ownership G5): a
//! guard arm fires no work written before a clock read the guard is after —
//! since the user's G5 decision (2026-12-04) not even work that could trap
//! there: work written before a guard runs where written.

use super::{LOOP, lower, plan::PlanView, tags};
use mapal_ir::{CategoryIr, FuncId, MorphismId, Operation};

/// The morphism writing the object named `name` in `f`, of `op`'s kind.
fn writer(ir: &CategoryIr, f: FuncId, name: &str, op: fn(&Operation) -> bool) -> MorphismId {
    ir.topo_order(f)
        .into_iter()
        .find(|&m| {
            let mm = ir.morphism(m).unwrap();
            op(&mm.op) && ir.object(mm.target).unwrap().name.as_deref() == Some(name)
        })
        .unwrap_or_else(|| panic!("no writer of {name}"))
}

fn is_map(op: &Operation) -> bool {
    matches!(op, Operation::Map { .. })
}

/// `LOOP`'s call written after the loop (`(a, 3002.0) -> sq`, on no loop
/// state): its task starts only once the host has run the loop — before,
/// dispatched at launch, it ran during the first trips (timed by their reads)
/// and a checkpoint inside the loop, hoisted to its entry, waited for it.
#[test]
fn work_after_a_clock_loop_starts_after_it() {
    let ir = mapal_rewrite::rewrite(lower(LOOP)).ir;
    let f = ir.entry();
    let view = PlanView::new(&ir, f);
    let held = view.check_host_waits("loop");
    assert!(held > 0, "a task held until the loop ran");
    let tn = view
        .topo
        .iter()
        .copied()
        .find(|&m| ir.morphism(m).unwrap().op == Operation::TimeMs && view.loop_of(m).is_some())
        .expect("the trip's read");
    let (enter, _) = view.loop_of(tn).unwrap();
    let after = view
        .topo
        .iter()
        .copied()
        .find(|&m| tags(&ir, m).contains(&3002.0) && is_map(&ir.morphism(m).unwrap().op))
        .expect("the call after the loop");
    let t = view.task_of[after];
    assert!(view.starts_after(t, *enter, view.pos[tn]));
    for cp in view
        .plan
        .checkpoints
        .iter()
        .filter(|cp| cp.topo != u32::MAX)
    {
        if view.loop_of(view.topo[cp.topo as usize]).is_some() {
            assert!(cp.wait.iter().all(|w| !view.waits(w.task, t)));
        }
    }
}

const CALL: &str = "fn heavy(x: [f32; 256], k: f32) -> [f32; 256] {
    256 -> iota -> p;
    p -> map {
        i -> x[i] * x[(i + 1) % 256] * k
    }
}

fn timed(x: [f32; 256], one: f32) -> [f32; 256] {
    mut acc: [f32; 256] <- x;
    mut n: i32 <- 0;
    loop {
        (n < 3) -> {
            -true-> {
                (acc, one) -> heavy -> own;
                () -> time -> tn;
                (tn >= 0.0) -> println;
                own -> acc;
                n + 1 -> n;
                -> loop;
            }
            -false-> acc -> res;
        }
    }
    res -> ret;
}

fn main() {
    () -> time -> seed;
    (seed >= 0.0) -> {
        -true-> 1.0;
        -false-> 2.0;
    } -> one;
    256 -> iota -> p;
    p -> map {
        i ->
        i % 13 -> widen<f32> -> w;
        w * one * 0.001
    } -> a;
    () -> time -> t0;
    (a, 4001.0) -> heavy -> pre;
    (a, one) -> timed -> r;
    (a, 4002.0) -> heavy -> after;
    () -> time -> t1;
    pre[3] -> println;
    r[3] -> println;
    after[3] -> println;
    (t1 >= t0) -> println;
}
";

/// Review round 3's finding 1: `timed` holds a loop, so it stays a call, and
/// it reads the clock — the call is a clock read of `main`
/// (`CategoryIr::reads_clock`). `after`, written after it on `a` (made
/// before every read), runs after it in the walk (`topo_order` cuts at the
/// call, `clock_epoch` counts it), and in the parallel walk its task is held
/// until the host has run the call (dispatched at launch, it ran during the
/// helper's trips: the bracket after the call timed nothing). `pre`, written
/// before the call and not read by it, is waited for by the call's
/// checkpoint (the source-order wait of a clock read).
#[test]
fn work_after_a_call_reading_the_clock_starts_after_it() {
    let ir = mapal_rewrite::rewrite(lower(CALL)).ir;
    let f = ir.entry();
    let view = PlanView::new(&ir, f);
    let held = view.check_host_waits("call");
    assert!(held > 0, "a task held until the call ran");
    let call = view
        .topo
        .iter()
        .copied()
        .find(|&m| matches!(ir.morphism(m).unwrap().op, Operation::Call(_)))
        .expect("`timed` stays a call");
    assert!(ir.reads_clock(call), "the call reads the clock");
    let tag = |t: f32| {
        view.topo
            .iter()
            .copied()
            .find(|&m| tags(&ir, m).contains(&t) && is_map(&ir.morphism(m).unwrap().op))
            .unwrap_or_else(|| panic!("the map tagged {t}"))
    };
    let (pre, after) = (tag(4001.0), tag(4002.0));
    let ep = ir.clock_epoch(f);
    assert_eq!(ep[pre], ep[call], "`pre` before the call");
    assert_eq!(ep[after], ep[call] + 1, "`after` after the call");
    let at = view.pos[call];
    assert!(view.pos[pre] < at && at < view.pos[after]);
    let t = view.task_of[after];
    assert_eq!(
        view.plan.tasks[t].fence,
        Some(at),
        "`after`'s fence is the call"
    );
    assert!(view.starts_after(t, at, at), "`after` waits for the call");
    let cp = view
        .plan
        .checkpoints
        .iter()
        .find(|cp| cp.topo == at)
        .expect("the call's checkpoint");
    assert!(
        cp.wait
            .iter()
            .any(|w| w.task == view.task_of[pre] && w.threshold.is_none()),
        "the call waits for `pre` to complete: {:?}",
        cp.wait
    );
    assert!(cp.wait.iter().all(|w| !view.waits(w.task, t)));
    let out = mapal_interp::run(&ir, 50_000_000).output;
    assert_eq!(out.lines().filter(|l| *l == "true").count(), 4, "{out}");
}

const SCALAR: &str = "fn main() {
    () -> time -> seed;
    4096 -> iota -> p;
    p -> map {
        i -> i % 7 -> widen<f32>
    } -> a;
    () -> time -> t0;
    a[5] * 0.5 -> k;
    mut acc: [f32; 4096] <- a;
    mut n: i32 <- 0;
    loop {
        (n < 3) -> {
            -true-> {
                p -> map {
                    i -> acc[i] * k
                } -> own;
                () -> time -> tn;
                (tn >= t0) -> println;
                own -> acc;
                n + 1 -> n;
                -> loop;
            }
            -false-> acc -> res;
        }
    }
    p -> map {
        i -> a[i] * 3.0
    } -> after;
    p -> map {
        i -> after[i] + k
    } -> both;
    () -> time -> t1;
    res[3] -> println;
    both[3] -> println;
    (t1 >= t0) -> println;
}
";

/// `k`, made before the loop that reads it, is read again by the capture
/// glue of `both`, after the loop, beside `after`'s output: one scalar
/// component across the loop. Uncut, it is one task that waits for `after`
/// (held until the host has run the loop) and the loop's entry waits for
/// it — the host waits for itself. `path_dag` cuts it at the loop, as at a
/// clock task.
#[test]
fn a_scalar_across_a_clock_loop_is_cut() {
    let ir = mapal_rewrite::rewrite(lower(SCALAR)).ir;
    let f = ir.entry();
    let view = PlanView::new(&ir, f);
    view.check_host_waits("scalar");
    assert!(
        view.plan.repair.split >= 1,
        "the component across the loop is cut"
    );
    let k = writer(&ir, f, "k", |op| matches!(op, Operation::Mul));
    let both = writer(&ir, f, "both", is_map);
    let (enter, _) = view
        .loops
        .iter()
        .find(|(e, _)| view.pos[k] < *e)
        .expect("the loop");
    assert!(
        view.first(view.task_of[k]) < *enter,
        "k's task is before the loop"
    );
    assert!(view.starts_after(view.task_of[both], *enter, *enter));
    let out = mapal_interp::run(&ir, 50_000_000).output;
    assert_eq!(out.lines().filter(|l| *l == "true").count(), 4, "{out}");
}

const GUARD: &str = "fn light(x: [f32; 256], k: f32) -> [f32; 256] {
    256 -> iota -> p;
    p -> map {
        i -> x[i] * k
    }
}

fn main() {
    () -> time -> seed;
    256 -> iota -> p;
    p -> map {
        i -> i % 13 -> widen<f32>
    } -> a;
    p -> map {
        i -> (0.0, p) -> fold {
            acc, j -> acc + a[j] * a[(i + j) % 256]
        }
    } -> pre;
    (seed < 0.0) -> {
        -true-> 300;
        -false-> 1;
    } -> j;
    a[j] -> bad;
    () -> time -> t0;
    (seed >= 0.0) -> {
        -true-> {
            (pre, 0.25) -> light -> r;
            r
        }
        -false-> a;
    } -> c;
    (seed < 0.0) -> {
        -true-> {
            (a, bad) -> light -> s;
            s
        }
        -false-> a;
    } -> d;
    () -> time -> t1;
    c[3] -> println;
    d[3] -> println;
    (t1 >= t0) -> println;
}
";

/// Review round 2's finding 2, closed by ADR-0053 step 1 (guard ownership
/// G5, `guard_structure`). `pre` (a heavy map) is written before `t0` and
/// read only by `c`'s taken arm, after it. Before, it was that arm's own
/// work: the gated arm fired it at its `Phi`, after `t0`, in every walk (the
/// interpreter, the sequential and the parallel emitter), so `[t0, t1]` timed
/// it; in `path_plan` it shared the arm's task, which `t0` did not wait for.
/// Now `pre` runs where it is written — in no gated arm's own work, its task
/// waited for by `t0` and not waiting for it.
/// `bad` (`a[j]`, `j` 300 or 1: not proven in bounds, so it may trap) is
/// read only by `d`'s arm, never taken. Work written before a guard runs
/// where written (ADR-0053 G5, the user's decision of 2026-12-04): it is no
/// arm's either and runs before `t0` (here `j` is 1, so it does not trap);
/// before the decision it stayed with its arm, fired after `t0`.
#[test]
fn work_written_before_a_read_runs_there_trap_capable_or_not() {
    for (arm, ir) in [
        ("raw", lower(GUARD)),
        ("rw", mapal_rewrite::rewrite(lower(GUARD)).ir),
    ] {
        let f = ir.entry();
        let pre = writer(&ir, f, "pre", is_map);
        let bad = writer(&ir, f, "bad", |op| matches!(op, Operation::Index));
        assert_eq!(ir.clock_epoch(f)[pre], 1, "{arm}: pre is written before t0");
        let sites = ir.guard_plan(f);
        let gated_own = |m: MorphismId| {
            sites
                .iter()
                .filter(|s| s.gated())
                .any(|s| s.on_true.own.contains(&m) || s.on_false.own.contains(&m))
        };
        assert_eq!(ir.clock_epoch(f)[bad], 1, "{arm}: bad is written before t0");
        assert!(
            !gated_own(bad),
            "{arm}: bad is fired by a gated arm after t0"
        );
        assert!(
            !gated_own(pre),
            "{arm}: pre is fired by a gated arm after t0"
        );
        if arm == "rw" {
            // The parallel walk: `pre`'s task is before `t0`, `t0` waits for
            // it; `bad`'s too, where a task holds it (else the host runs it,
            // in order, before the read).
            let view = PlanView::new(&ir, f);
            let t0 = writer(&ir, f, "t0", |op| matches!(op, Operation::Proj { .. }));
            let read = ir.in_edges(ir.morphism(t0).unwrap().source)[0];
            let r = view.task_of[read];
            assert!(view.task_of.contains_key(pre), "{arm}: pre is a task");
            for (name, m) in [("pre", pre), ("bad", bad)] {
                let Some(&q) = view.task_of.get(m) else {
                    continue;
                };
                assert!(view.waits(r, q), "{arm}: t0 does not wait for {name}");
                assert!(!view.waits(q, r), "{arm}: {name}'s task waits for t0");
            }
        }
        let run = mapal_interp::run(&ir, 500_000_000);
        assert!(
            matches!(run.outcome, mapal_interp::Outcome::Done(_)),
            "{arm}: {:?}",
            run.outcome
        );
    }
}

const STRADDLE: &str = "fn main() {
    () -> time -> seed;
    (seed >= 0.0) -> {
        -true-> 1.0;
        -false-> 2.0;
    } -> one;
    256 -> iota -> p;
    p -> map {
        i ->
        i % 13 -> widen<f32> -> w;
        w * one
    } -> a;
    (0.0, p) -> fold {
        s, i -> s + a[i]
    } -> tot;
    (tot < 0.0) -> {
        -true-> 300;
        -false-> 1;
    } -> j;
    a[j] -> bad;
    () -> time -> t0;
    mut acc: [f32; 256] <- a;
    mut n: i32 <- 0;
    loop {
        (n < 3) -> {
            -true-> {
                p -> map {
                    i -> acc[i] * 0.5
                } -> own;
                () -> time -> tn;
                (tn >= t0) -> println;
                own -> acc;
                n + 1 -> n;
                -> loop;
            }
            -false-> acc -> res;
        }
    }
    p -> map {
        i -> a[i] * 3.0
    } -> after;
    (tot < 0.0) -> {
        -true-> {
            p -> map {
                i -> after[i] + bad
            } -> s;
            s
        }
        -false-> a;
    } -> d;
    () -> time -> t1;
    res[3] -> println;
    d[3] -> println;
    after[5] -> println;
    (t1 >= t0) -> println;
}
";

const STRADDLE_CALL: &str = "fn scale(x: [f32; 256], k: f32) -> [f32; 256] {
    256 -> iota -> p;
    p -> map {
        i -> x[i] * k
    }
}

fn timed(x: [f32; 256], one: f32) -> [f32; 256] {
    mut acc: [f32; 256] <- x;
    mut n: i32 <- 0;
    loop {
        (n < 3) -> {
            -true-> {
                (acc, one) -> scale -> own;
                () -> time -> tn;
                (tn >= 0.0) -> println;
                own -> acc;
                n + 1 -> n;
                -> loop;
            }
            -false-> acc -> res;
        }
    }
    res -> ret;
}

fn main() {
    () -> time -> seed;
    (seed >= 0.0) -> {
        -true-> 1.0;
        -false-> 2.0;
    } -> one;
    256 -> iota -> p;
    p -> map {
        i ->
        i % 13 -> widen<f32> -> w;
        w * one
    } -> a;
    (0.0, p) -> fold {
        s, i -> s + a[i]
    } -> tot;
    (tot < 0.0) -> {
        -true-> 300;
        -false-> 1;
    } -> j;
    a[j] -> bad;
    () -> time -> t0;
    (a, one) -> timed -> r;
    p -> map {
        i -> a[i] * 3.0
    } -> after;
    (tot < 0.0) -> {
        -true-> {
            p -> map {
                i -> after[i] + bad
            } -> s;
            s
        }
        -false-> a;
    } -> d;
    () -> time -> t1;
    r[3] -> println;
    d[3] -> println;
    after[5] -> println;
    (t1 >= t0) -> println;
}
";

/// Review round 6's finding (round 2's finding 1, its last corner): `after`,
/// written after a loop that reads the clock (`STRADDLE`) or after a call of
/// a helper whose loop reads it (`STRADDLE_CALL`), is read by `d`'s gated arm
/// beside `bad` — written before the loop or the call, an index not proven in
/// bounds (a trap site) that only that arm reads. `after` is held until the
/// host has run the loop or the call, and the host waits for itself nowhere.
/// Before ADR-0053's G5 decision `bad` was the arm's own work, one task with
/// the arm's map that straddled the fence and fired `bad` at the `Phi`
/// (`PathPlan::fired_at`); now work written before a guard runs where
/// written (the user's decision of 2026-12-04): `bad` is no arm's, it runs
/// before the fence, and the arm's task holds only work written after it.
#[test]
fn work_a_gated_arm_reads_after_a_clock_fence_is_held() {
    for (what, src) in [("loop", STRADDLE), ("call", STRADDLE_CALL)] {
        let ir = mapal_rewrite::rewrite(lower(src)).ir;
        let f = ir.entry();
        let view = PlanView::new(&ir, f);
        assert!(view.check_host_waits(what) > 0, "{what}: a task held");
        let bad = writer(&ir, f, "bad", |op| matches!(op, Operation::Index));
        let after = writer(&ir, f, "after", is_map);
        let phi = writer(&ir, f, "d", |op| matches!(op, Operation::Phi));
        let fence = match what {
            "loop" => view.loops[0].0,
            _ => {
                let call = view
                    .topo
                    .iter()
                    .copied()
                    .find(|&m| matches!(ir.morphism(m).unwrap().op, Operation::Call(_)))
                    .expect("`timed` stays a call");
                assert!(ir.reads_clock(call), "the call reads the clock");
                view.pos[call]
            }
        };
        let (arm, held) = (view.task_of[phi], view.task_of[after]);
        assert!(
            view.pos[bad] < fence && fence < view.pos[after],
            "{what}: `bad` before the fence, `after` past it"
        );
        assert!(
            ir.guard_plan(f)
                .iter()
                .all(|s| !s.on_true.own.contains(&bad) && !s.on_false.own.contains(&bad)),
            "{what}: `bad` is no arm's work"
        );
        assert_ne!(
            view.task_of.get(bad),
            Some(&arm),
            "{what}: `bad` runs where written, not in the arm's task"
        );
        assert!(
            view.waits(arm, held),
            "{what}: the arm's task waits for `after`"
        );
        assert_eq!(
            view.plan.fired_at.get(bad).copied(),
            None,
            "{what}: `bad`'s trap is observed where it is written"
        );
        assert_eq!(
            view.plan.tasks[held].fence,
            Some(fence),
            "{what}: `after`'s fence"
        );
        assert!(
            view.starts_after(held, fence, fence),
            "{what}: `after` starts only once the host has run the fence"
        );
        for cp in view
            .plan
            .checkpoints
            .iter()
            .filter(|cp| cp.topo < view.pos[phi])
        {
            assert!(
                cp.wait.iter().all(|w| !view.waits(w.task, arm)),
                "{what}: the checkpoint at {} waits for the arm's task",
                cp.topo
            );
        }
        let out = mapal_interp::run(&ir, 50_000_000).output;
        assert!(out.lines().any(|l| l == "true"), "{what}: {out}");
    }
}

/// `path_plan`'s P0 (ADR-0053 step 1, the clock-order hand-off): a guard on
/// a clock value runs its `Phi` on the host; its gated arm — a fold over a
/// map task's array, a site nested in it and a loop it owns — runs there
/// too, inside the branch, never in a task dispatched at launch (which the
/// emitter left empty while the host ran the work with no wait), and its
/// reads of the map's array wait for the map's task. (`h` may trap where
/// written — `one` can be 0 there — so the arm stays gated rewritten too,
/// where `LiftLoops` makes the loop a fold.)
const HOST_ARM: &str = "fn main() {
    () -> time -> t;
    (t >= 0.0) -> {
        -true-> 1;
        -false-> 0;
    } -> one;
    65536 -> iota -> p;
    64 -> iota -> q;
    p -> map {
        i -> (0, q) -> fold {
            s, j -> s + (i + j) % 7
        } -> to<f32>
    } -> a;
    (t >= 0.0) -> {
        -true-> {
            (0.0, p) -> fold {
                s, i -> s + a[i]
            } -> tot;
            100 / (one + one) -> h;
            h -> to<f32> -> hf;
            mut k: i32 <- 0;
            mut acc: f32 <- tot;
            loop {
                (k < 3) -> {
                    -true-> {
                        acc + a[k] -> acc;
                        k + 1 -> k;
                        -> loop;
                    }
                    -false-> acc -> fin;
                }
            }
            (fin > 1.0) -> {
                -true-> fin / 2.0 + hf;
                -false-> a[3];
            }
        }
        -false-> 1.0;
    } -> r;
    r -> println;
    a[65535] -> println;
}
";

#[test]
fn a_host_phi_runs_its_arm_on_the_host() {
    for (arm, ir) in [
        ("raw", lower(HOST_ARM)),
        ("rw", mapal_rewrite::rewrite(lower(HOST_ARM)).ir),
    ] {
        let f = ir.entry();
        let view = PlanView::new(&ir, f);
        let sites = ir.guard_plan(f);
        // The outermost gated site: its `Phi` in no arm's work (`one`'s
        // site is total: it runs where written).
        let outer = sites
            .iter()
            .find(|s| {
                s.gated()
                    && !sites
                        .iter()
                        .any(|o| o.on_true.own.contains(&s.phi) || o.on_false.own.contains(&s.phi))
            })
            .unwrap_or_else(|| panic!("{arm}: an outermost site"));
        // Raw, the arm owns the loop (rewritten, `LiftLoops` made it a fold).
        assert!(
            arm != "raw"
                || outer
                    .on_true
                    .own
                    .iter()
                    .any(|&m| ir.morphism(m).unwrap().op == Operation::LoopEnter),
            "{arm}: the arm owns the loop"
        );
        assert!(
            outer.gated() && !view.task_of.contains_key(outer.phi),
            "{arm}: a gated host Phi"
        );
        let nested = outer
            .on_true
            .own
            .iter()
            .filter(|&&m| sites.iter().any(|s| s.phi == m))
            .count();
        assert!(nested > 0, "{arm}: a site nested in the arm");
        let map = writer(&ir, f, "a", is_map);
        assert!(view.task_of.contains_key(map), "{arm}: the map is a task");
        let (checked, reads) = view.check_host_arms(&ir, f, arm);
        assert!(
            checked > outer.on_true.own.len() && reads > 0,
            "{arm}: nested and loop work checked too, and the reads of the map's array"
        );
        // The same output as the oracle on the lowered graph.
        let got = mapal_interp::run(&ir, 50_000_000).output;
        assert_eq!(
            got,
            mapal_interp::run(&lower(HOST_ARM), 50_000_000).output,
            "{arm}"
        );
    }
}
