//! cpu-track `panel-split` (+ `pack-deps`, `line-align`, `core-lanes`):
//! generated packed tile sites on the host — values against the interpreter
//! (bit for bit: integer operands, every sum exact) at one, two and four lanes
//! and with forced slice sizes that straddle panels, plus the emission's
//! intents: a site of at least `cores` panels registers the panel-major slice
//! space (`rows · panels` units, quantum one register block, two pieces a
//! lane, `width = cores − 1`: those lanes and the host one a core), packs
//! into its lane's buffer and has no pack task;
//! a site of fewer panels keeps the shared pack; every bulk frame field sits on
//! a cache line; a packed tile's core-lanes width (a panel task, or a
//! shared-pack tile: `core-shared`) is registered core-lanes
//! (`mapal_par_core_lanes`, `pin-task`: its lanes pinned only while they run
//! it — the binaries below run that way), no other task is.
//!
//! ONE `#[test]`: `native`'s dispatch fact is read once per process, so the
//! binary pins `MAPAL_NATIVE_DISPATCH` (a 4-lane pool) before anything
//! resolves `native` — with this host's SMT width, `cores = 4 / smt`.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use std::process::Command;

use mapal_backend_llvm::{EmitOpts, emit_with_opts};
use mapal_interp::run;
use mapal_ir::CategoryIr;
use proptest::strategy::{Strategy, ValueTree};
use proptest::test_runner::{Config, TestRunner};

mod emu;
#[path = "../../../mapal-rewrite/tests/testgen/mod.rs"]
mod testgen;

const LANES: u64 = 4;

fn lower(src: &str) -> CategoryIr {
    let po = mapal_syntax::parse(src);
    assert!(
        po.diagnostics.is_empty(),
        "parse: {:?}\n{src}",
        po.diagnostics
    );
    let ir = mapal_lower::lower(src, &po.program).unwrap_or_else(|d| panic!("lower: {d:?}\n{src}"));
    mapal_rewrite::rewrite(ir).ir
}

fn smt() -> u64 {
    std::fs::read_to_string("/sys/devices/system/cpu/cpu0/topology/thread_siblings_list").map_or(
        1,
        |s| {
            s.trim()
                .split(',')
                .map(|r| match r.split_once('-') {
                    Some((a, b)) => b.parse::<u64>().unwrap() - a.parse::<u64>().unwrap() + 1,
                    None => 1,
                })
                .sum()
        },
    )
}

/// `(task, kind, n, quantum, oversub, width)` of every registration.
fn registrations(ll: &str) -> Vec<(String, u64, u64, u64, u64, u64)> {
    ll.lines()
        .filter_map(|l| l.split("call void @mapal_par_task(").nth(1))
        .map(|args| {
            let v: Vec<&str> = args.trim_end_matches(')').split(", ").collect();
            let num = |i: usize| v[i].rsplit(' ').next().unwrap().parse::<u64>().unwrap();
            let f = v[3].rsplit(' ').next().unwrap().to_string();
            (f, num(2), num(4), num(6), num(7), num(8))
        })
        .collect()
}

fn build(clang: &str, ll: &str, dir: &std::path::Path) -> std::path::PathBuf {
    let (src, exe) = (dir.join("p.ll"), dir.join("p"));
    std::fs::write(&src, ll).unwrap();
    let ok = Command::new(clang)
        .args(["-O2", "-march=native", "-Wno-override-module"])
        .arg(&src)
        .arg(emu::rt_lib())
        .args(["-lpthread", "-ldl", "-lm", "-o"])
        .arg(&exe)
        .status()
        .is_ok_and(|s| s.success());
    assert!(ok, "clang failed");
    exe
}

/// The task function (`@taskN` / `@taskN_slice`) whose body calls
/// `mapal_rt_lane_buf`.
fn lane_buf_task(ll: &str) -> Option<String> {
    let mut current = None;
    for l in ll.lines() {
        if let Some(rest) = l.strip_prefix("define internal void @") {
            current = rest.split('(').next().map(|n| format!("@{n}"));
        } else if l.contains("= call ptr @mapal_rt_lane_buf(") {
            return current;
        }
    }
    None
}

/// `pin-task`: the bodies of the tasks registered core-lanes
/// (`mapal_par_core_lanes(ptr %h, i32 N)` → task `N`'s registration).
fn core_lanes_bodies(ll: &str) -> Vec<String> {
    let marked: Vec<&str> = ll
        .lines()
        .filter_map(|l| {
            l.split("call void @mapal_par_core_lanes(ptr %h, i32 ")
                .nth(1)
        })
        .map(|rest| rest.trim_end_matches(')'))
        .collect();
    marked
        .iter()
        .map(|idx| {
            let head = format!("call void @mapal_par_task(ptr %h, i32 {idx}, ");
            let line = ll
                .lines()
                .find(|l| l.contains(&head))
                .unwrap_or_else(|| panic!("core-lanes mark of an unregistered task {idx}"));
            let v: Vec<&str> = line.split(", ").collect();
            v[3].rsplit(' ').next().unwrap().to_string()
        })
        .collect()
}

/// `(before, after)` of every `mapal_par_dep` edge.
fn dep_edges(ll: &str) -> Vec<(usize, usize)> {
    ll.lines()
        .filter_map(|l| l.split("call void @mapal_par_dep(ptr %h, ").nth(1))
        .map(|args| {
            let v: Vec<usize> = args
                .trim_end_matches(')')
                .split(", ")
                .map(|a| a.rsplit(' ').next().unwrap().parse().unwrap())
                .collect();
            (v[0], v[1])
        })
        .collect()
}

/// Whether the registration's dependency edges form a cycle (Kahn).
fn has_cycle(edges: &[(usize, usize)]) -> bool {
    let n = edges.iter().map(|&(a, b)| a.max(b) + 1).max().unwrap_or(0);
    let mut indeg = vec![0usize; n];
    for &(_, b) in edges {
        indeg[b] += 1;
    }
    let mut ready: Vec<usize> = (0..n).filter(|&t| indeg[t] == 0).collect();
    let mut seen = 0;
    while let Some(t) = ready.pop() {
        seen += 1;
        for &(a, b) in edges {
            if a == t {
                indeg[b] -= 1;
                if indeg[b] == 0 {
                    ready.push(b);
                }
            }
        }
    }
    seen < n
}

/// Run under a deadline: a cyclic registration hangs, it does not fail.
fn run_exe(exe: &std::path::Path, par: u64, slice: Option<u64>) -> String {
    let mut cmd = Command::new("timeout");
    cmd.arg("120").arg(exe);
    cmd.env("MAPAL_PAR", par.to_string());
    if let Some(s) = slice {
        cmd.env("MAPAL_SLICE", s.to_string());
    }
    let out = cmd.output().unwrap();
    assert!(out.status.success(), "exit {:?} (124: hung)", out.status);
    String::from_utf8_lossy(&out.stdout).into_owned()
}

#[test]
fn panel_split_values_and_intents() {
    // SAFETY: the only test in this binary, before any thread reads the env.
    unsafe {
        std::env::set_var("MAPAL_NATIVE_DISPATCH", format!("80000,{LANES},280,117"));
    }
    let Some(clang) = emu::clang() else {
        return;
    };
    let cores = (LANES / smt()).max(1);
    let profile = mapal_backend_llvm::TargetProfile::named("native").expect("native resolves");
    let tj = profile.tile_j(&mapal_ir::Ty::Float { bits: 32 });
    let cases: u32 = std::env::var("MAPAL_PANEL_CASES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(40);
    // `MAPAL_PANEL_SEED` (one byte) draws another set, `MAPAL_PANEL_CASES`
    // more of it; the default is the deterministic 40.
    let algo = proptest::test_runner::RngAlgorithm::ChaCha;
    let rng = match std::env::var("MAPAL_PANEL_SEED")
        .ok()
        .and_then(|v| v.parse::<u8>().ok())
    {
        Some(b) => proptest::test_runner::TestRng::from_seed(algo, &[b; 32]),
        None => proptest::test_runner::TestRng::deterministic_rng(algo),
    };
    let mut runner = TestRunner::new_with_rng(Config::default(), rng);
    let strat = testgen::panel_prog_strategy();
    let (mut split, mut shared, mut ragged, mut layered, mut f64s) = (0, 0, 0, 0, 0);
    let (mut core_marked, mut shared_marked) = (0, 0);
    let mut updated = 0;
    for z in 0..cases {
        let prog = strat.new_tree(&mut runner).unwrap().current();
        let tj = if prog.f64 { tj / 2 } else { tj };
        let src = prog.src(tj);
        let ir = lower(&src);
        let want = run(&ir, 2_000_000_000).output;
        let ll = emit_with_opts(&ir, &EmitOpts::exact()).unwrap();
        let tag = format!("case {z} {prog:?}");
        let panels = prog.panels;
        let regs = registrations(&ll);
        let units = prog.rows * panels;
        let owned = panels >= cores && cores >= 1 && profile.cores().is_some();
        // Intents: the slice space, the lane buffer, no pack task.
        // The site's registration: its cells, or its panel units when split
        // (inline — `kind` 0 — where one lane's work is under a wave).
        // The split site's task is the one whose body takes a lane buffer
        // (matching on `n == units` alone can take another task of that many
        // cells — a drawn `rows · panels` equal to a generator's extent).
        let buf_task = lane_buf_task(&ll);
        // `pin-task`: only a packed tile's core-lanes width is marked — the
        // panel task (below) or a shared-pack tile (`@taskN_slice`, whose
        // pack is `@taskN_pack`; `core-shared`) — and the declaration only
        // where a mark is emitted.
        let marks = core_lanes_bodies(&ll);
        let shared_tile = |b: &String| {
            b.strip_suffix("_slice")
                .is_some_and(|t| regs.iter().any(|r| r.0 == format!("{t}_pack")))
        };
        assert!(
            marks
                .iter()
                .all(|m| Some(m) == buf_task.as_ref() || shared_tile(m))
                && ll.contains("declare void @mapal_par_core_lanes(") == !marks.is_empty(),
            "{tag}: core-lanes marks {marks:?} (panel task {buf_task:?})"
        );
        // A shared-pack tile dispatched at a core-lanes width is marked.
        for r in regs
            .iter()
            .filter(|r| shared_tile(&r.0) && r.1 == 1 && r.5 != 0)
        {
            shared_marked += 1;
            assert!(marks.contains(&r.0), "{tag}: shared tile {} unmarked", r.0);
        }
        let panel_reg = regs
            .iter()
            .find(|r| Some(&r.0) == buf_task.as_ref() && r.2 == units);
        // The registration is a DAG (`pack-deps`: a pack waits only on what
        // the tile task waits on — never on a later writer of `b`'s storage).
        assert!(
            !has_cycle(&dep_edges(&ll)),
            "{tag}: cyclic registration\n{src}"
        );
        updated += u32::from(prog.update && regs.iter().any(|r| r.0.ends_with("_pack")));
        if owned {
            split += 1;
            let r = panel_reg
                .unwrap_or_else(|| panic!("{tag}: no panel-major registration in {regs:?}\n{src}"));
            if r.1 == 1 {
                assert_eq!(
                    (r.3, r.4),
                    (profile.tile_i(), 2),
                    "{tag}: quantum, pieces a lane"
                );
                assert!(
                    r.5 == (cores - 1).max(1) || r.5 == 0,
                    "{tag}: width {} (cores {cores}: the host and cores - 1 lanes)",
                    r.5
                );
                // `pin-task`: the core-lanes width is registered as such —
                // exactly this task (its lanes pinned while they run it).
                if r.5 != 0 {
                    core_marked += 1;
                    assert!(
                        core_lanes_bodies(&ll).contains(&r.0),
                        "{tag}: core-lanes mark"
                    );
                }
            }
            assert!(ll.contains("@mapal_rt_lane_buf("), "{tag}: no lane buffer");
            if !prog.layer2 {
                assert!(
                    !regs.iter().any(|r| r.0.ends_with("_pack")),
                    "{tag}: a pack task remains"
                );
            }
        } else if !owned {
            shared += 1;
            assert!(
                !ll.contains("@mapal_rt_lane_buf("),
                "{tag}: lane buffer below cores panels"
            );
        }
        // `line-align`: the frame block is line-aligned (its arrays padded to
        // lines inside it; the values below run on that layout).
        if ll.lines().any(|l| l.starts_with("%Frame = type")) {
            assert!(
                ll.contains(", i64 64)\n") && ll.contains("@mapal_rt_alloc(")
                    || ll.contains("alloca %Frame, align 64"),
                "{tag}: frame not line-aligned"
            );
        }
        ragged += u32::from(prog.ragged > 0);
        layered += u32::from(prog.layer2);
        f64s += u32::from(prog.f64);
        let dir = tempfile::tempdir().unwrap();
        let exe = build(&clang, &ll, dir.path());
        for (par, slice) in [
            (1, None),
            (2, None),
            (LANES, None),
            (LANES, Some(3)),
            (LANES, Some(prog.rows + 1)),
        ] {
            assert_eq!(
                run_exe(&exe, par, slice),
                want,
                "{tag} par={par} slice={slice:?}\n{src}"
            );
        }
        // OFF arms: the shared pack, and the old frame layout — same values.
        let mut off = EmitOpts::exact();
        mapal_backend_llvm::flags::apply(&mut off, "--gpu-off=panel-split,line-align").unwrap();
        let ll_off = emit_with_opts(&ir, &off).unwrap();
        assert!(
            !ll_off.contains("@mapal_rt_lane_buf("),
            "{tag}: OFF arm splits"
        );
        let exe = build(&clang, &ll_off, dir.path());
        assert_eq!(run_exe(&exe, LANES, None), want, "{tag} OFF\n{src}");
        // `core-lanes` off: the whole pool, no core-lanes mark;
        // `core-shared` off: marks on the panel task alone.
        let mut lanes_off = EmitOpts::exact();
        mapal_backend_llvm::flags::apply(&mut lanes_off, "--gpu-off=core-lanes").unwrap();
        assert!(
            core_lanes_bodies(&emit_with_opts(&ir, &lanes_off).unwrap()).is_empty(),
            "{tag}: core-lanes OFF arm marks a task"
        );
        let mut shared_off = EmitOpts::exact();
        mapal_backend_llvm::flags::apply(&mut shared_off, "--gpu-off=core-shared").unwrap();
        let off_marks = core_lanes_bodies(&emit_with_opts(&ir, &shared_off).unwrap());
        assert!(
            off_marks.iter().all(|m| Some(m) == buf_task.as_ref()),
            "{tag}: core-shared OFF arm marks {off_marks:?}"
        );
        // The default face (FMA contraction, free order) — the face the
        // benchmarks compile on — splits the same sites; integer operands
        // keep every partial sum exact, so its values are the same bits.
        let ll_def = emit_with_opts(&ir, &EmitOpts::default()).unwrap();
        assert_eq!(
            ll_def.contains("@mapal_rt_lane_buf("),
            owned,
            "{tag}: default face split differs from the exact face"
        );
        let exe = build(&clang, &ll_def, dir.path());
        for (par, slice) in [(LANES, None), (LANES, Some(3))] {
            assert_eq!(
                run_exe(&exe, par, slice),
                want,
                "{tag} default face par={par} slice={slice:?}\n{src}"
            );
        }
        // `panel-kc` forced on where a panel is deeper than its depth is the
        // same values (it fires only past `panel_kc`, so short folds are the
        // byte-identical negative control).
        if owned && prog.k > profile.panel_kc(&mapal_ir::Ty::Float { bits: 32 }) {
            let mut kc = EmitOpts::exact();
            mapal_backend_llvm::flags::apply(&mut kc, "--gpu-on=panel-kc").unwrap();
            let exe = build(&clang, &emit_with_opts(&ir, &kc).unwrap(), dir.path());
            assert_eq!(run_exe(&exe, LANES, None), want, "{tag} panel-kc\n{src}");
        }
    }
    // `panel-kc` (forced on): a fold deeper than one k-block, a ragged last
    // block and panel, a row tail — the KC sweep's values.
    let kc_depth = profile.panel_kc(&mapal_ir::Ty::Float { bits: 32 });
    let deep = testgen::PanelProg {
        rows: 6,
        panels: cores.max(2),
        ragged: 7,
        k: kc_depth + 37,
        a_t: false,
        off: [3, 0],
        seed: 1,
        layer2: false,
        law: [5, 9],
        f64: false,
        update: false,
    };
    let src = deep.src(tj);
    let ir = lower(&src);
    let want = run(&ir, 2_000_000_000).output;
    let mut kc = EmitOpts::exact();
    mapal_backend_llvm::flags::apply(&mut kc, "--gpu-on=panel-kc").unwrap();
    let ll = emit_with_opts(&ir, &kc).unwrap();
    assert!(ll.contains("@mapal_rt_lane_buf("), "deep: not split");
    let dir = tempfile::tempdir().unwrap();
    let exe = build(&clang, &ll, dir.path());
    for (par, slice) in [(1, None), (LANES, None), (LANES, Some(5))] {
        assert_eq!(
            run_exe(&exe, par, slice),
            want,
            "deep panel-kc par={par}\n{src}"
        );
    }
    // `pin-task`: a panel-split and a shared-pack tile past one wave and
    // compute-bound at one lane (the drawn sites are smaller than the pinned
    // profile's 80 µs wave): each registers the core-lanes width, marked, and
    // runs to the interpreter's values with its lanes pinned while they run
    // it (the runtime's default) and with `MAPAL_PIN=0`.
    for (what, rows, panels, k) in [("panel", 256, 16, 256), ("shared", 512, 1, 1024)] {
        if cores >= LANES {
            break; // no SMT: `cores = lanes`, the rule declines
        }
        let big = testgen::PanelProg {
            rows,
            panels,
            ragged: 0,
            k,
            a_t: false,
            off: [0, 0],
            seed: 0,
            layer2: false,
            law: [1, 2],
            f64: false,
            update: false,
        };
        let src = big.src(tj);
        let ir = lower(&src);
        let rr = run(&ir, 4_000_000_000);
        assert!(
            matches!(rr.outcome, mapal_interp::Outcome::Done(_)),
            "{what}: the oracle {:?}",
            rr.outcome
        );
        let want = rr.output;
        // The exact face: at this size the weighted checksum passes 2^24, so
        // only the oracle's order gives its bits; the default face (what the
        // benchmarks compile) marks the same tile.
        let ll = emit_with_opts(&ir, &EmitOpts::exact()).unwrap();
        let regs = registrations(&ll);
        let marks = core_lanes_bodies(&ll);
        assert_eq!(
            core_lanes_bodies(&emit_with_opts(&ir, &EmitOpts::default()).unwrap()),
            marks,
            "{what}: default face marks"
        );
        let tile = regs
            .iter()
            .find(|r| marks.contains(&r.0))
            .unwrap_or_else(|| panic!("{what}: no core-lanes mark in {regs:?}\n{src}"));
        assert_eq!(
            (tile.1, tile.5),
            (1, (cores - 1).max(1)),
            "{what}: kind, width"
        );
        assert_eq!(
            tile.0.ends_with("_slice"),
            what == "shared",
            "{what}: tile {}",
            tile.0
        );
        core_marked += u32::from(what == "panel");
        shared_marked += u32::from(what == "shared");
        let dir = tempfile::tempdir().unwrap();
        let exe = build(&clang, &ll, dir.path());
        for par in [1, 2, LANES] {
            assert_eq!(run_exe(&exe, par, None), want, "{what} par={par}\n{src}");
        }
        let out = Command::new("timeout")
            .arg("120")
            .arg(&exe)
            .env("MAPAL_PAR", LANES.to_string())
            .env("MAPAL_PIN", "0")
            .output()
            .unwrap();
        assert_eq!(
            String::from_utf8_lossy(&out.stdout),
            want,
            "{what} MAPAL_PIN=0"
        );
    }
    eprintln!(
        "panel-split: {cases} cases, split {split}, shared {shared}, ragged {ragged}, layer2 {layered}, f64 {f64s}, updated {updated}, core-lanes {core_marked}, core-shared {shared_marked}, cores {cores}"
    );
    assert!(split > 0 && shared > 0 && ragged > 0 && layered > 0 && f64s > 0 && updated > 0);
    assert!(
        core_marked > 0 && shared_marked > 0 || cores >= LANES,
        "no core-lanes site"
    );
}
