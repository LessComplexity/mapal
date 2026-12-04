//! clock-order on the native parallel walk (`generic`): the work written
//! after a loop that reads the clock, or a call of a helper that reads it,
//! is held until the host has run the loop or the call (`Task::release`),
//! each release right after its own fence; a packed site's pack keeps the
//! site's clock order; a gated arm's work — a pinned arm's run, its traps —
//! is keyed at the `Phi` that fires it (`PathPlan::fired_at`, `run_at`).

use super::*;

/// What a native parallel walk showed: tasks held, packs registered, packs
/// held with their site, packs waiting for a clock task.
type Holds = [usize; 4];

/// The native parallel walk (`generic`) — `mapal_main`'s, the only one: a
/// helper's walk is sequential (`topo_order`'s, which the rewrite's test
/// checks with its plan): its held tasks (`path_plan`'s `Task::release`, and
/// each packed site's pack whose site has a `Task::fence`) — each registered
/// held before the launch, released once after it and before the finish,
/// right after its own fence: outside every loop of the text, past exactly
/// the clock reads the host walk runs up to and through the fence (its
/// loop's or its call); and each pack waiting for every clock task its site
/// waits for. `fence`: the `clock-fence` rung (its OFF arm holds none).
fn check_holds(ir: &CategoryIr, fence: bool, name: &str) -> Holds {
    let mut gpu = GpuArms::default();
    *gpu.off.rung("clock-fence").unwrap() = !fence;
    let host = emit_detailed(
        ir,
        &EmitOpts {
            host: "generic",
            target: "generic",
            gpu,
            ..EmitOpts::default()
        },
    )
    .expect("emits")
    .text;
    let start = host
        .find("define internal void @mapal_main(")
        .expect("mapal_main");
    let end = start + host[start..].find("\n}\n").expect("end") + 3;
    let lines: Vec<&str> = host[start..end].lines().collect();
    assert_eq!(
        host.matches("call ptr @mapal_par_begin(").count(),
        host[start..end]
            .matches("call ptr @mapal_par_begin(")
            .count(),
        "{name}: a parallel walk outside mapal_main"
    );
    let clocks = clock_fns(&host);
    let plan = ir.path_plan(ir.entry());
    let view = plan::PlanView::new(ir, ir.entry());
    let at = |what: &str| -> Vec<usize> {
        let call = format!("call void @{what}(ptr %h, i32 ");
        lines
            .iter()
            .enumerate()
            .filter(|(_, l)| l.contains(&call))
            .map(|(i, _)| i)
            .collect()
    };
    let one = |what: &str| -> Option<usize> {
        let found: Vec<usize> = lines
            .iter()
            .enumerate()
            .filter(|(_, l)| l.contains(&format!("call void @{what}(")))
            .map(|(i, _)| i)
            .collect();
        assert!(found.len() <= 1, "{name}: {what} twice");
        found.first().copied()
    };
    let ints = |l: &str| -> Vec<usize> {
        l.split("i32 ")
            .skip(1)
            .filter_map(|p| {
                p.split(|c: char| !c.is_ascii_digit())
                    .next()
                    .and_then(|d| d.parse().ok())
            })
            .collect()
    };
    // Each pack: its id and its site's task.
    let packs: Vec<(usize, usize)> = at("mapal_par_task")
        .into_iter()
        .filter_map(|i| {
            let site = pack_site(lines[i])?;
            Some((ints(lines[i])[0], site))
        })
        .collect();
    let deps: BTreeSet<(usize, usize)> = at("mapal_par_dep")
        .into_iter()
        .map(|i| {
            let v = ints(lines[i]);
            (v[0], v[1])
        })
        .collect();
    let mut held: Vec<usize> = plan
        .tasks
        .iter()
        .enumerate()
        .filter(|(_, t)| t.release.is_some())
        .map(|(i, _)| i)
        .collect();
    held.extend(
        packs
            .iter()
            .filter(|&&(_, site)| plan.tasks[site].fence.is_some())
            .map(|&(p, _)| p),
    );
    held.sort_unstable();
    let mut seen = [0, packs.len(), 0, 0];
    if !fence || one("mapal_par_launch").is_none() {
        assert!(at("mapal_par_hold").is_empty(), "{name}: a hold");
        assert!(at("mapal_par_release").is_empty(), "{name}: a release");
        return seen;
    }
    // A pack waits for every clock task its site waits for (they are its
    // site's dependencies, `path_plan`): the site's work, in its bracket.
    for &(p, site) in &packs {
        for &d in &plan.tasks[site].deps {
            if ir.clock_task(&plan.tasks[d]) {
                assert!(
                    deps.contains(&(d, p)),
                    "{name}: pack {p} of task {site} does not wait for clock task {d}"
                );
                seen[3] += 1;
            }
        }
    }
    let (launch, finish) = (
        one("mapal_par_launch").unwrap(),
        one("mapal_par_finish").unwrap(),
    );
    let task_of_pin = |l: &str| -> usize {
        let n = l.rsplit("i32 ").next().unwrap().trim_end_matches(')');
        n.parse().unwrap_or_else(|_| panic!("{name}: {l}"))
    };
    let task_of = |i: usize| -> usize { task_of_pin(lines[i]) };
    let mut holds: Vec<usize> = at("mapal_par_hold").into_iter().map(task_of).collect();
    holds.sort_unstable();
    assert_eq!(
        holds, held,
        "{name}: holds are the plan's and its sites' packs"
    );
    assert!(
        at("mapal_par_hold").iter().all(|&i| i < launch),
        "{name}: hold after launch"
    );
    // The text's clock reads: `mapal_time_ms`, a call of a host function
    // that reads the clock, the run of a clock task.
    let text_read = |l: &str| -> bool {
        let callee = l
            .split_once("call ")
            .and_then(|(_, r)| r.split_once('@'))
            .and_then(|(_, r)| r.split('(').next());
        callee.is_some_and(|g| g == "mapal_time_ms" || clocks.contains(g))
            || l.contains("call void @mapal_par_run_pinned(ptr %h, i32 ")
                && ir.clock_task(&plan.tasks[task_of_pin(l)])
    };
    // The host walk's clock reads up to and through the fence at `at`: those
    // before it, and its loop's (a `LoopEnter`) or the call itself.
    let through = |at: u32| -> usize {
        let m = view.topo[at as usize];
        let lp = view.loop_of(m).filter(|(enter, _)| *enter == at);
        view.topo
            .iter()
            .enumerate()
            .filter(|&(i, &r)| {
                ir.reads_clock(r)
                    && ((i as u32) < at || r == m || lp.is_some_and(|(_, ms)| ms.contains_key(r)))
            })
            .count()
    };
    // The text's loops: a block and the last branch back to it.
    let mut labels: BTreeMap<&str, usize> = BTreeMap::new();
    let mut loops: Vec<(usize, usize)> = Vec::new();
    for (i, l) in lines.iter().enumerate() {
        if let Some(label) = l.strip_suffix(':') {
            labels.insert(label, i);
        }
        if l.trim_start().starts_with("br ") {
            for part in l.split("label %").skip(1) {
                let target = part.split(|c: char| c == ',' || c.is_whitespace()).next();
                if let Some(&head) = target.and_then(|t| labels.get(t)) {
                    loops.push((head, i));
                }
            }
        }
    }
    let mut released: Vec<usize> = Vec::new();
    for i in at("mapal_par_release") {
        let t = task_of(i);
        assert!(launch < i && i < finish, "{name}: release outside the run");
        assert!(
            loops.iter().all(|&(head, back)| i < head || back < i),
            "{name}: task {t} released inside a loop"
        );
        let fence = match plan.tasks.get(t) {
            Some(task) => task.release,
            None => packs
                .iter()
                .find(|&&(p, _)| p == t)
                .and_then(|&(_, site)| plan.tasks[site].fence),
        }
        .unwrap_or_else(|| panic!("{name}: task {t} released without a fence"));
        let got = lines[launch..i].iter().filter(|l| text_read(l)).count();
        assert_eq!(
            got,
            through(fence),
            "{name}: task {t} released after {got} clock reads, not right after its fence at {fence}"
        );
        released.push(t);
    }
    released.sort_unstable();
    assert_eq!(released, held, "{name}: each held task released once");
    seen[0] = held.len();
    seen[2] = packs.iter().filter(|&&(p, _)| held.contains(&p)).count();
    seen
}

/// A pack's registration (`ptr @task{site}_pack, …`): its site's task.
fn pack_site(line: &str) -> Option<usize> {
    let (site, rest) = line.split("ptr @task").nth(1)?.split_once('_')?;
    rest.starts_with("pack,")
        .then(|| site.parse().ok())
        .flatten()
}

fn call(forms: [u8; 3], reads_last: bool) -> testgen::ClockCall {
    testgen::ClockCall {
        nest: 0,
        forms,
        clocks: [false; 3],
        below: false,
        reads_last,
    }
}

/// `stmts` between `seed` and the arrays and a last read, over `n` cells.
fn prog(n: u64, stmts: Vec<testgen::ClockStmt>) -> (String, CategoryIr) {
    let p = testgen::ClockProg {
        n,
        stmts,
        law: [1, 2, 3, 4],
    };
    let src = mapal_syntax::format_source(&p.src()).expect("formats");
    let ir = lower(&src, true);
    (src, ir)
}

/// A call written after a loop that reads the clock, on no loop state (review
/// round 2's finding 1), and after a call of a helper whose loop reads it
/// (round 3's): held until the host has run the loop or the call; the OFF
/// arm launches it free. The same for a guard arm after either that reads
/// `bad` (made before it, a trap site: the arm's task straddles the fence —
/// round 6), after a loop reading the clock only through a call of `z{k}`,
/// and after a call of `w{k}` (whose loop calls `z{k}`). A matrix product
/// after a read: its pack waits for the read; after a loop that reads the
/// clock: its pack is held with it (round 3's finding 2). And every
/// generated program's holds and packs, as above.
#[test]
fn work_after_a_clock_loop_is_released_after_it() {
    use testgen::ClockStmt::{Call, Clock, Guard, Loop, Timed};
    let lp_with = |timed: bool| {
        Loop(testgen::ClockLoop {
            before: call([0; 3], false),
            after: call([0; 3], false),
            trips: 3,
            timed,
        })
    };
    let lp = || lp_with(false);
    for (tag, n, stmts) in [
        (
            "loopcall",
            4096,
            vec![Clock, lp(), Call(call([0; 3], false)), Clock],
        ),
        (
            "timedcall",
            4096,
            vec![
                Clock,
                Timed(call([0; 3], false), 2, false),
                Call(call([0; 3], false)),
                Clock,
            ],
        ),
        (
            "loopguard",
            4096,
            vec![Clock, lp(), Guard(call([0; 3], false), false, true), Clock],
        ),
        (
            "timedguard",
            4096,
            vec![
                Clock,
                Timed(call([0; 3], false), 2, false),
                Guard(call([0; 3], false), false, true),
                Clock,
            ],
        ),
        (
            "loopviacall",
            4096,
            vec![Clock, lp_with(true), Call(call([0; 3], false)), Clock],
        ),
        (
            "wrapped",
            4096,
            vec![
                Clock,
                Timed(call([0; 3], false), 2, true),
                Call(call([0; 3], false)),
                Clock,
            ],
        ),
    ] {
        let (src, ir) = prog(n, stmts);
        assert!(
            check_holds(&ir, true, tag)[0] > 0,
            "{tag}: the call is held\n{src}"
        );
        if tag.ends_with("guard") {
            // The arm reading `bad` (an `Index` written before every
            // statement: no arm's, it runs where written — ADR-0053 G5, the
            // user's decision): its task starts once the host has run the
            // fence.
            let view = plan::PlanView::new(&ir, ir.entry());
            let bad = view
                .topo
                .iter()
                .copied()
                .find(|&m| {
                    let mm = ir.morphism(m).unwrap();
                    matches!(mm.op, mapal_ir::Operation::Index)
                        && ir.object(mm.target).unwrap().name.as_deref() == Some("bad")
                })
                .unwrap_or_else(|| panic!("{tag}: no `bad`\n{src}"));
            let read = ir.morphism(bad).unwrap().target;
            let site = ir
                .guard_plan(ir.entry())
                .into_iter()
                .filter(|s| s.gated())
                .find(|s| {
                    s.on_true
                        .own
                        .iter()
                        .any(|&m| ir.morphism(m).unwrap().source == read)
                })
                .unwrap_or_else(|| panic!("{tag}: the arm reads `bad`\n{src}"));
            assert!(
                !site.on_true.own.contains(&bad),
                "{tag}: `bad` runs where written\n{src}"
            );
            let t = view.task_of[site.phi];
            let fence = view.plan.tasks[t].fence.expect("the arm's fence");
            assert!(
                view.starts_after(t, fence, fence),
                "{tag}: the arm's task may start before the host ran its fence\n{src}"
            );
        }
        let off = lower(&src, false);
        assert_eq!(check_holds(&off, false, &format!("{tag}-off"))[0], 0);
    }
    let (src, ir) = prog(64, vec![Clock, Call(call([3, 0, 0], false)), Clock]);
    let s = check_holds(&ir, true, "matmul");
    assert!(
        s[1] > 0 && s[3] > 0,
        "a pack waits for the read {s:?}\n{src}"
    );
    let (src, ir) = prog(64, vec![Clock, lp(), Call(call([3, 0, 0], false)), Clock]);
    let s = check_holds(&ir, true, "loopmatmul");
    assert!(s[2] > 0, "a pack held with its site {s:?}\n{src}");

    let progs = programs();
    let [held, packs, packs_held, packs_clock] = testgen::par_count(&progs, |i, p| {
        let src = mapal_syntax::format_source(&p.src()).expect("formats");
        check_holds(&lower(&src, true), true, &format!("clock{i}"))
    });
    eprintln!(
        "clock-order native: {} programs, {held} tasks held until a loop or a call ran; \
         {packs} packs, {packs_held} held with their site, {packs_clock} waits on a clock task",
        progs.len()
    );
    assert!(
        held > 0 && packs > 0,
        "a generated program holds a task and packs a site"
    );
}

/// A pinned arm: `walk` holds a loop with a data-dependent exit (kept as a
/// call) and its index is not proven in bounds, so the gated arm calling it
/// is a pinned task (the host runs it). The arm's work runs at its `Phi`,
/// after `t0` (`PathPlan::fired_at`), so the task starts there
/// (`PathPlan::run_at`), waits for `t0`, and the host runs it after the read.
/// The arm also reads `bad`, written before `t0`: before ADR-0053's G5
/// decision the arm held it (its task's first member was written before
/// `t0`, and run there it waited for a read the host makes later); now work
/// written before a guard runs where written — `bad` is no arm's, before
/// `t0`, and the arm holds only work written after it.
const PINNED: &str = "fn walk(x: [f32; 256], j: i32) -> f32 {
    mut acc: f32 <- 0.0;
    mut i: i32 <- j;
    loop {
        (acc < 2.0) -> {
            -true-> {
                acc + x[i] + 0.5 -> acc;
                i + 1 -> i;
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
    (a[0] < -100.0) -> {
        -true-> 300;
        -false-> 1;
    } -> j;
    a[j] -> bad;
    () -> time -> t0;
    (a[1] >= 0.0) -> {
        -true-> {
            (a, j) -> walk -> w;
            w + bad
        }
        -false-> 0.0;
    } -> c;
    () -> time -> t1;
    c -> println;
    a[2] -> println;
    (t1 >= t0) -> println;
}
";

#[test]
fn a_pinned_arm_runs_after_the_read_its_phi_is_after() {
    let ir = lower(PINNED, true);
    let f = ir.entry();
    let view = plan::PlanView::new(&ir, f);
    view.check_host_waits("pinned");
    let of = |pick: &dyn Fn(&mapal_ir::Operation) -> bool| {
        view.topo
            .iter()
            .copied()
            .filter(|&m| pick(&ir.morphism(m).unwrap().op))
            .collect::<Vec<_>>()
    };
    let call = of(&|op| matches!(op, mapal_ir::Operation::Call(_)))[0];
    let reads = of(&|op| matches!(op, mapal_ir::Operation::TimeMs));
    let t0 = reads[1];
    let arm = view.task_of[call];
    assert!(view.plan.tasks[arm].pinned, "the arm's task is pinned");
    assert!(
        view.first(arm) > view.pos[t0],
        "the arm holds no work written before t0"
    );
    let bad = view
        .topo
        .iter()
        .copied()
        .find(|&m| {
            let mm = ir.morphism(m).unwrap();
            matches!(mm.op, mapal_ir::Operation::Index)
                && ir.object(mm.target).unwrap().name.as_deref() == Some("bad")
        })
        .expect("bad");
    assert!(view.pos[bad] < view.pos[t0], "`bad` runs before t0");
    assert_ne!(
        view.task_of.get(bad),
        Some(&arm),
        "`bad` is no arm's: it runs where written"
    );
    assert!(view.run_at(arm) > view.pos[t0], "the host runs it after t0");
    assert!(view.waits(arm, view.task_of[t0]), "the arm waits for t0");
    let host = emit_detailed(
        &ir,
        &EmitOpts {
            host: "generic",
            target: "generic",
            ..EmitOpts::default()
        },
    )
    .expect("emits")
    .text;
    let run = |t: usize| {
        host.find(&format!("call void @mapal_par_run_pinned(ptr %h, i32 {t})"))
            .unwrap_or_else(|| panic!("task {t} runs pinned"))
    };
    assert!(
        run(view.task_of[t0]) < run(arm),
        "the host runs the arm after t0"
    );
}

/// A gated arm traps where the oracle does: at its `Phi`. `bad` (`a[300]` of
/// 256 elements, the arm taken) is written in `d`'s arm, after a loop
/// printing a line a trip, beside `after` (written after the loop); it reads
/// only work written before the loop, so `topo_order` places it ahead of the
/// loop (a `LoopEnter` waits until nothing else is ready). The oracle's walk
/// fires the arm at the `Phi`, after the loop: the loop's three lines, then
/// the trap (the interpreter keeps no output of a trapped run —
/// `native_observable` compares the exit code only — so the lines are stated
/// here). The arm's work, its trap and its watermark are keyed at the `Phi`
/// (`PathPlan::fired_at`), so the native parallel walk prints them too —
/// before, the loop's checkpoint waited for the arm's task to pass `bad` (its
/// own topo position) and delivered its trap before the first line. (`bad`
/// was written before `t0` until ADR-0053's G5 decision: work written before
/// a guard runs where written, so there it traps before the loop.)
const TRAP: &str = "fn main() {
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
    (tot >= 0.0) -> {
        -true-> 300;
        -false-> 1;
    } -> j;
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
    (tot >= 0.0) -> {
        -true-> {
            a[j] -> bad;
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
    (t1 >= t0) -> println;
}
";

#[test]
fn a_gated_arm_traps_at_its_phi_natively() {
    let Some(clang) = emu::clang() else {
        return;
    };
    let ir = lower(TRAP, true);
    let rr = mapal_interp::run(&ir, 50_000_000);
    assert!(
        matches!(rr.outcome, mapal_interp::Outcome::Trapped(_)),
        "the oracle traps: {:?}",
        rr.outcome
    );
    let lines = "true\ntrue\ntrue\n";
    let ll = emit_detailed(
        &ir,
        &EmitOpts {
            host: "generic",
            target: "generic",
            ..EmitOpts::default()
        },
    )
    .expect("emits")
    .text;
    assert!(ll.contains("call ptr @mapal_par_begin("), "a parallel walk");
    // The arm's task records `bad`'s trap at the `Phi` and publishes no
    // watermark for it (one at an arm's site would claim its later sites,
    // also at the `Phi`, decided).
    let view = plan::PlanView::new(&ir, ir.entry());
    let named = |name: &str, op: fn(&mapal_ir::Operation) -> bool| {
        view.topo
            .iter()
            .copied()
            .find(|&m| {
                let mm = ir.morphism(m).unwrap();
                op(&mm.op) && ir.object(mm.target).unwrap().name.as_deref() == Some(name)
            })
            .unwrap_or_else(|| panic!("no {name}"))
    };
    let bad = named("bad", |op| matches!(op, mapal_ir::Operation::Index));
    let phi = named("d", |op| matches!(op, mapal_ir::Operation::Phi));
    let arm = view.task_of[bad];
    let start = ll
        .find(&format!("define internal void @task{arm}("))
        .expect("the arm's task");
    let body = &ll[start..start + ll[start..].find("\n}\n").expect("end")];
    assert!(
        body.contains(&format!("@mapal_par_trap(i64 {},", view.pos[phi])),
        "`bad`'s trap at the `Phi`"
    );
    for at in [
        format!("@mapal_par_trap(i64 {},", view.pos[bad]),
        format!("@mapal_par_watermark(i64 {})", view.pos[bad]),
        format!("@mapal_par_watermark(i64 {})", view.pos[phi]),
    ] {
        assert!(
            !body.contains(&at),
            "`bad`'s trap or watermark misplaced: {at}"
        );
    }
    let dir = tempfile::tempdir().unwrap();
    let (src, exe) = (dir.path().join("p.ll"), dir.path().join("p"));
    std::fs::write(&src, &ll).unwrap();
    let ok = std::process::Command::new(&clang)
        .args(["-O2", "-Wno-override-module"])
        .arg(&src)
        .arg(emu::rt_lib())
        .args(["-lpthread", "-ldl", "-lm", "-o"])
        .arg(&exe)
        .status()
        .is_ok_and(|s| s.success());
    assert!(ok, "clang failed");
    for run in 0..3 {
        let out = std::process::Command::new(&exe)
            .env("MAPAL_PAR", "8")
            .output()
            .unwrap();
        assert_eq!(
            out.status.code(),
            Some(101),
            "run {run}: the native run traps"
        );
        assert_eq!(
            String::from_utf8_lossy(&out.stdout),
            lines,
            "run {run}: the lines before the trap"
        );
    }
}
