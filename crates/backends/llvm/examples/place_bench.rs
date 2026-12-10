//! Deterministic mechanism & ABBA timing benchmark for ADR-0055 soundness + D5.3.
//!
//! Modes:
//!   --report
//!       Print deterministic mechanism tables across a 14-program multi-workload
//!       suite (GEMM/MLP, attention/softmax/decode, FIR/sepia window, chains/fan-out,
//!       loops/reductions) on `native` CPU and `rtx-5080` GPU, plus tight-memory
//!       feasibility, `PeriodicMap` vs sequential `β^n` across 5 GPU profiles,
//!       and Stage 0 emitted-IR digests (`machine_place: false`).
//!   --time --arm <legacy|new|best> --program <path> --machine <profile> --iters <N>
//!       Pre-build `(flow, machine, ends)` once, then time `N` iterations of the
//!       chosen placement arm and emit `TIME_NS=<elapsed_ns>` for `benches/local/bench_ab.py`.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

use mapal_backend_llvm::{
    EmitOpts, device_of, emit_detailed, flow_of, home_of, machine_of, resolve_profile,
};
use mapal_ir::CategoryIr;
use mapal_place::map::{
    Flow, Law, PlaceOpts, check, check_ends, check_with, eval_map, place_best, place_with,
};
use mapal_place::{
    Bind, Bound, CheckMode, Declared, Ends, FactClock, Fmt, Fold, Home, LaunchMode, Layout, Level,
    Machine, Map, Move, Policy, Schedule, Site, Traversal, schedule_to_map,
};

const SUITE: &[(&str, &str)] = &[
    ("gemm", "examples/matmul128.mapal"),
    ("gemm", "benches/algorithms/mm_128x1024x1024.mapal"),
    ("mlp", "benches/algorithms/deep_rmlp256x512_128.mapal"),
    ("attn", "examples/softmax.mapal"),
    ("attn", "examples/llama.mapal"),
    ("decode", "benches/algorithms/decode_1024_256.mapal"),
    ("window", "examples/fir.mapal"),
    ("window", "examples/sepia.mapal"),
    ("fanout", "examples/fanout.mapal"),
    ("chain", "examples/pipeline.mapal"),
    ("chain", "benches/algorithms/chain_256.mapal"),
    ("cell", "benches/algorithms/cell_16x512x256.mapal"),
    ("loop", "examples/matmul4_loop.mapal"),
    ("loop", "benches/algorithms/loop_mm_1024_8.mapal"),
    ("reduce", "examples/sum_to_n.mapal"),
];

fn load_ir(path: &str) -> CategoryIr {
    let src = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let po = mapal_syntax::parse(&src);
    assert!(
        po.diagnostics.is_empty(),
        "parse {path}: {:?}",
        po.diagnostics
    );
    let ir =
        mapal_lower::lower(&src, &po.program).unwrap_or_else(|d| panic!("lower {path}: {d:?}"));
    mapal_rewrite::rewrite(ir).ir
}

fn pick_flow(ir: &CategoryIr) -> Flow {
    let best_plan = ir
        .funcs()
        .map(|(fid, _)| ir.flow_plan(fid))
        .max_by_key(|p| (p.steps.len(), p.values.len()))
        .expect("at least one function");
    let (flow, _) = flow_of(&best_plan);
    assert_eq!(flow.check(), Ok(()));
    flow
}

fn ends_for(flow: &Flow, inputs: mapal_place::PlaceAt, results: mapal_place::PlaceAt) -> Ends {
    Ends {
        inputs: vec![inputs; flow.inputs().len()],
        results: vec![results; flow.outputs().len()],
    }
}

fn map_metrics(
    flow: &Flow,
    m: &Machine,
    map: &Map,
    ends: &Ends,
) -> (u64, f64, usize, u64, u64, usize) {
    let dur = map.span();
    let cost = eval_map(flow, m, map, Bound::Value);
    let moves = map.moves.len();
    let moved_bytes: u64 = map.moves.iter().map(|mv| flow.values[mv.value].bytes).sum();
    let mut peak: u64 = 0;
    for (p_idx, _) in m.places.iter().enumerate() {
        let mut events: Vec<(u64, i128)> = Vec::new();
        for (v, ss) in map.stays.iter().enumerate() {
            let b = flow.values[v].bytes as i128;
            if b == 0 {
                continue;
            }
            for s in ss {
                if s.at.place == p_idx && s.from < s.to {
                    events.push((s.from, b));
                    events.push((s.to, -b));
                }
            }
        }
        events.sort_by_key(|&(t, d)| (t, d));
        let mut cur: i128 = 0;
        for (_, d) in events {
            cur += d;
            if cur > peak as i128 {
                peak = cur as u64;
            }
        }
    }
    let mut v_count = check(flow, m, map).len() + check_ends(flow, m, map, ends).len();
    // Law 5 is optional for legacy/un-tightened; count hard Law 1/4 + ends separately.
    let hard = check(flow, m, map)
        .into_iter()
        .filter(|v| v.law() != Some(Law::Independence))
        .count()
        + check_ends(flow, m, map, ends).len();
    v_count = hard.max(v_count - (v_count - hard));
    (dur, cost.total_ns, moves, moved_bytes, peak, v_count)
}

fn tight_machine(m: &Machine, flow: &Flow, mult_num: u64, mult_den: u64) -> Machine {
    let mut tm = m.clone();
    // Compute minimal working set: max sum of bytes simultaneously touched by one op,
    // plus inputs/results floor.
    let mut min_ws = 0u64;
    for op in &flow.ops {
        let mut s = 0u64;
        for &v in op.reads.iter().chain(op.writes.iter()) {
            s = s.saturating_add(flow.values[v].bytes);
        }
        min_ws = min_ws.max(s);
    }
    let outputs = flow.outputs();
    let io_ws: u64 = (0..flow.values.len())
        .filter(|&v| flow.producer(v).is_none() || outputs.contains(&v))
        .map(|v| flow.values[v].bytes)
        .sum();
    let cap = min_ws.max(io_ws).saturating_mul(mult_num) / mult_den.max(1);
    let cap = cap.max(64);
    for p in &mut tm.places {
        let cur = p.capacity.v;
        if cur > cap {
            p.capacity.v = cap;
            p.capacity.lo = p.capacity.lo.min(cap);
            p.capacity.hi = p.capacity.hi.max(cap);
        }
    }
    tm
}

fn hash_str(s: &str) -> u64 {
    let mut h = DefaultHasher::new();
    s.hash(&mut h);
    h.finish()
}

fn run_report() {
    let clock = FactClock {
        bound: Bound::Value,
    };
    println!("=== 1. Multi-Workload Placement Matrix (legacy vs new vs place_best) ===");
    println!(
        "family\tprogram\tmachine\tops\tvals\tleg_ok\tleg_dur\tleg_ns\tleg_mv\tnew_ok\tnew_dur\tnew_ns\tnew_mv\tbest_dur\tbest_ns\tbest_mv\tbest_law5\ttight_leg\ttight_new"
    );

    let mut total_cases = 0usize;
    let mut tight_leg_ok = 0usize;
    let mut tight_new_ok = 0usize;
    let mut new_strict_wins = 0usize;
    let mut best_strict_wins = 0usize;

    for &(family, path) in SUITE {
        if !Path::new(path).exists() {
            continue;
        }
        let ir = load_ir(path);
        let flow = pick_flow(&ir);
        let short = Path::new(path).file_stem().unwrap().to_str().unwrap();

        for mach_name in ["native", "rtx-5080"] {
            let p = resolve_profile(mach_name).unwrap();
            let m = machine_of(p).unwrap();
            let home = home_of(p, &m);
            let dev = device_of(p, &m);
            let ends = if p.gpu().is_some() {
                ends_for(&flow, home, dev)
            } else {
                Ends::at(&flow, home)
            };

            let leg_opts = PlaceOpts {
                seed: 0,
                one_worker: false,
                keep_stays: true,
            };
            let new_opts = PlaceOpts {
                seed: 0,
                one_worker: false,
                keep_stays: false,
            };

            let leg = place_with(&flow, &m, &ends, &clock, leg_opts);
            let newm = place_with(&flow, &m, &ends, &clock, new_opts);
            let best = place_best(&flow, &m, &ends, Bound::Value);

            let (ld, lns, lmv) = leg
                .as_ref()
                .map(|mp| {
                    let (d, ns, mv, _, _, hc) = map_metrics(&flow, &m, mp, &ends);
                    assert_eq!(hc, 0, "legacy hard violation on {short} {mach_name}");
                    (d, ns, mv)
                })
                .unwrap_or((0, f64::NAN, 0));
            let (nd, nns, nmv) = newm
                .as_ref()
                .map(|mp| {
                    let (d, ns, mv, _, _, hc) = map_metrics(&flow, &m, mp, &ends);
                    assert_eq!(hc, 0, "new hard violation on {short} {mach_name}");
                    (d, ns, mv)
                })
                .unwrap_or((0, f64::NAN, 0));
            let (bd, bns, bmv, b_law5) = best
                .as_ref()
                .map(|(mp, cost)| {
                    let all_v = check(&flow, &m, mp);
                    let hard_v = all_v
                        .iter()
                        .filter(|v| v.law() != Some(Law::Independence))
                        .count()
                        + check_ends(&flow, &m, mp, &ends).len();
                    assert_eq!(hard_v, 0, "best hard violation on {short} {mach_name}");
                    let l5 = all_v
                        .iter()
                        .filter(|v| v.law() == Some(Law::Independence))
                        .count();
                    (mp.span(), cost.total_ns, mp.moves.len(), l5)
                })
                .unwrap_or((0, f64::NAN, 0, 999));

            // Tight-memory stress: cap places at 1.25x single-op/IO working set.
            let tm = tight_machine(&m, &flow, 5, 4);
            let t_leg = place_with(&flow, &tm, &ends, &clock, leg_opts).is_some();
            let t_new = place_with(&flow, &tm, &ends, &clock, new_opts).is_some();
            total_cases += 1;
            if t_leg {
                tight_leg_ok += 1;
            }
            if t_new {
                tight_new_ok += 1;
            }
            if leg.is_some() && newm.is_some() && (nns < lns - 1e-6 || nd < ld || nmv < lmv) {
                new_strict_wins += 1;
            }
            if leg.is_some() && best.is_some() && (bns < lns - 1e-6 || bd < ld) {
                best_strict_wins += 1;
            }

            println!(
                "{family}\t{short}\t{mach_name}\t{}\t{}\t{}\t{ld}\t{lns:.1}\t{lmv}\t{}\t{nd}\t{nns:.1}\t{nmv}\t{bd}\t{bns:.1}\t{bmv}\t{b_law5}\t{t_leg}\t{t_new}",
                flow.ops.len(),
                flow.values.len(),
                leg.is_some(),
                newm.is_some(),
            );
        }
    }
    println!(
        "SUMMARY\tcases={total_cases}\ttight_leg_ok={tight_leg_ok}\ttight_new_ok={tight_new_ok}\tnew_strict_wins={new_strict_wins}\tbest_strict_wins={best_strict_wins}"
    );

    println!(
        "\n=== 2. PeriodicMap vs Sequential beta^16 (schedule_to_map across 5 GPU profiles) ==="
    );
    println!(
        "profile\tper_unit\tbody_span\tii\tseq16_span\tpipe16_span\tspeedup\tseq16_ns\tpipe16_ns\tns_speedup\tviolations"
    );
    let site = Site {
        m: 1024,
        n: 1024,
        k: 512,
        batch: 1,
        ea: 2,
        eb: 2,
        eo: 4,
        epi: 0,
        fold: Fold::Free,
        kcut: true,
        fmts: vec![Fmt::F32, Fmt::Bf16],
        warm: [false, false],
        alias_ab: false,
    };
    for name in ["rtx-5080", "h100", "a100", "rtx-4090", "rtx-3090"] {
        let p = resolve_profile(name).unwrap();
        let m = machine_of(p).unwrap();
        let smem = m.unit_scratch().unwrap();
        let home = Some(Home {
            place: smem,
            layout: Layout::K,
            depth: 2,
        });
        let sched = Schedule {
            lowering: "gpu-gemm",
            op: 0,
            swap: false,
            levels: vec![
                Level {
                    ext: [8, 8, 1],
                    bind: Bind::Exec(m.exec.len() - 1),
                    homes: [None, None],
                },
                Level {
                    ext: [128, 128, 32],
                    bind: Bind::Slot,
                    homes: [home, home],
                },
            ],
            groups: [4, 2],
            producers: 0,
            regs: [0, 0],
            cluster: [1, 1],
            multicast: [false, false],
            trav: Traversal::Ordered { h: 1 },
            launch: LaunchMode::Plain,
            policy: [Policy::Default; 2],
            per_unit: 2,
            params: vec![],
        };
        let decl = Declared {
            threads: 256,
            regs: 64,
            smem: 32 << 10,
            groups: 8,
            chains: 4,
            scratch: (128 + 128) * 32 * 2,
            barriers: 1.0,
            mover: Move::Copy(16),
            whole_stores: true,
            ..Declared::default()
        };
        let exp = schedule_to_map(&m, &site, &sched, &decl, Bound::Value).unwrap();
        let kl = exp.k_loop.as_ref().unwrap();
        let trips = 16usize;
        let (uf, um) = kl.unfold(trips).unwrap();
        let viols = check_with(&uf, &m, &um, CheckMode::CacheSoft)
            .into_iter()
            .filter(|v| v.law() != Some(Law::Independence))
            .count();
        assert_eq!(viols, 0);
        let body_span = kl.body_map.span();
        let seq_span = (trips as u64) * body_span;
        let pipe_span = um.span();
        let body_ns = eval_map(&kl.body, &m, &kl.body_map, Bound::Value).total_ns;
        let seq_ns = (trips as f64) * body_ns;
        let pipe_ns = eval_map(&uf, &m, &um, Bound::Value).total_ns;
        println!(
            "{name}\t{}\t{body_span}\t{}\t{seq_span}\t{pipe_span}\t{:.3}x\t{seq_ns:.1}\t{pipe_ns:.1}\t{:.3}x\t{viols}",
            exp.per_unit,
            kl.ii,
            seq_span as f64 / pipe_span as f64,
            seq_ns / pipe_ns,
        );
    }

    println!("\n=== 3. Stage 0 Shipped Emitted-Text Determinism (`machine_place: false`) ===");
    println!("program\tprofile\thost_bytes\thost_hash\tdev_bytes\tdev_hash\trepeat_identical");
    for &(_, path) in &[SUITE[0], SUITE[3], SUITE[6], SUITE[8], SUITE[12]] {
        let ir = load_ir(path);
        let short = Path::new(path).file_stem().unwrap().to_str().unwrap();
        for target in ["generic", "rtx-5080"] {
            let opts = EmitOpts {
                target,
                host: "generic",
                ..EmitOpts::default()
            };
            let e1 = emit_detailed(&ir, &opts).unwrap();
            let e2 = emit_detailed(&ir, &opts).unwrap();
            let same = e1.text == e2.text && e1.device == e2.device;
            assert!(same);
            let dev_len = e1.device.as_ref().map(|s| s.len()).unwrap_or(0);
            let dev_h = e1.device.as_deref().map(hash_str).unwrap_or(0);
            println!(
                "{short}\t{target}\t{}\t{:016x}\t{dev_len}\t{:016x}\t{same}",
                e1.text.len(),
                hash_str(&e1.text),
                dev_h,
            );
        }
    }
}

fn run_time(arm: &str, path: &str, mach_name: &str, iters: usize) {
    let ir = load_ir(path);
    let flow = pick_flow(&ir);
    let p = resolve_profile(mach_name).unwrap();
    let m = machine_of(p).unwrap();
    let home = home_of(p, &m);
    let dev = device_of(p, &m);
    let ends = if p.gpu().is_some() {
        ends_for(&flow, home, dev)
    } else {
        Ends::at(&flow, home)
    };
    let clock = FactClock {
        bound: Bound::Value,
    };
    let leg_opts = PlaceOpts {
        seed: 0,
        one_worker: false,
        keep_stays: true,
    };
    let new_opts = PlaceOpts {
        seed: 0,
        one_worker: false,
        keep_stays: false,
    };

    let t0 = Instant::now();
    let mut acc: u64 = 0;
    for _ in 0..iters {
        match arm {
            "legacy" => {
                if let Some(mp) = place_with(black_box(&flow), &m, &ends, &clock, leg_opts) {
                    acc = acc.wrapping_add(mp.span());
                }
            }
            "new" => {
                if let Some(mp) = place_with(black_box(&flow), &m, &ends, &clock, new_opts) {
                    acc = acc.wrapping_add(mp.span());
                }
            }
            "best" => {
                if let Some((mp, _)) = place_best(black_box(&flow), &m, &ends, Bound::Value) {
                    acc = acc.wrapping_add(mp.span());
                }
            }
            other => panic!("unknown arm: {other}"),
        }
    }
    let dt = t0.elapsed().as_nanos();
    println!("ACC={acc}");
    println!("TIME_NS={dt}");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--report") {
        run_report();
        return;
    }
    if args.iter().any(|a| a == "--time") {
        let get = |flag: &str| {
            args.iter()
                .position(|a| a == flag)
                .and_then(|i| args.get(i + 1))
                .unwrap_or_else(|| panic!("missing {flag}"))
                .as_str()
        };
        let arm = get("--arm");
        let prog = get("--program");
        let mach = get("--machine");
        let iters: usize = get("--iters").parse().unwrap();
        run_time(arm, prog, mach, iters);
        return;
    }
    eprintln!(
        "usage: place_bench --report | --time --arm <legacy|new|best> --program <path> --machine <name> --iters <N>"
    );
    std::process::exit(2);
}
