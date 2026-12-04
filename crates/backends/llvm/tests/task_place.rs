//! ADR-0054 `place-desc`: every split task the roofline estimates carries
//! its placement descriptor (`mapal_par_place`: serial ns at one lane, the
//! working set, compute-bound), and the runtime's placement never changes a
//! value.
//!
//! Over generated programs — map chains (maps, cells, tile sites, windows,
//! row and whole folds, loops) and window programs (FIRs, 2-D convolutions,
//! epilogues), none a suite program's shape — and a saxpy ladder, on the
//! exact face:
//! - intent: each descriptor follows its task's registration, the task a
//!   split (`kind = 1`), `ns > 0`, the bytes at least the task's output
//!   elements, the flag 0 or 1; the flag the classification its distinct
//!   bytes give — saxpy's every task bandwidth-bound, a 64-tap FIR's window
//!   compute-bound (128 flops an output against 8 distinct bytes; its dense
//!   taps, 260 bytes, said otherwise), a 2-tap FIR's not; the OFF arm
//!   (`--gpu-off=place-desc`) is the same text without the descriptor lines;
//! - values: the binary's output is the interpreter's, bit for bit, under the
//!   default placement (homes on the ranked order), with every eligible task
//!   forced to spread its lanes over the domains (`MAPAL_PLACE_SPREAD=force`:
//!   the interleaved seeding and the fence that admits it), with the per-task
//!   arm (`MAPAL_PIN=task`), unplaced (`MAPAL_PIN=0`) and on two lanes.
//!
//! ONE `#[test]`: `native`'s dispatch fact is read once per process, so the
//! binary pins `MAPAL_NATIVE_DISPATCH` before anything resolves `native` —
//! an 800 ns wave over 8 lanes, 1 flop and 1 byte a nanosecond: the small
//! generated sites get partial widths and descriptors of both bounds.
#![cfg(target_os = "linux")]

use std::process::Command;

use mapal_backend_llvm::{EmitOpts, emit_with_opts, flags};
use mapal_interp::run;
use mapal_ir::CategoryIr;
use proptest::strategy::{Strategy, ValueTree};
use proptest::test_runner::TestRunner;

mod emu;
#[path = "../../../mapal-rewrite/tests/testgen/mod.rs"]
mod testgen;

const LANES: u64 = 8;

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

fn args(line: &str, call: &str) -> Option<Vec<u64>> {
    let rest = line.split(call).nth(1)?;
    Some(
        rest.trim_end_matches(')')
            .split(", ")
            .skip(1)
            .filter_map(|a| a.rsplit(' ').next()?.parse().ok())
            .collect(),
    )
}

/// One descriptor: `(ns, bytes, flag)`.
type Desc = (u64, u64, u64);

/// The descriptors' invariants on one emission; returns them in text order.
fn check_descriptors(ll: &str, tag: &str) -> Vec<Desc> {
    // task → (kind, n) of its registration, in text order.
    let mut registered: Vec<(u64, u64, u64)> = Vec::new();
    let mut descs = Vec::new();
    for line in ll.lines() {
        if let Some(v) = args(line, "call void @mapal_par_task(") {
            // idx, kind, n (the function argument is skipped: not a number).
            registered.push((v[0], v[1], v[2]));
        }
        if let Some(v) = args(line, "call void @mapal_par_place(") {
            let [idx, ns, bytes, flag] = v[..] else {
                panic!("{tag}: descriptor {line}");
            };
            let Some(&(_, kind, n)) = registered.iter().find(|r| r.0 == idx) else {
                panic!("{tag}: descriptor before its task's registration: {line}");
            };
            assert_eq!(kind, 1, "{tag}: descriptor of an inline task: {line}");
            assert!(ns > 0, "{tag}: no time: {line}");
            assert!(
                bytes >= n,
                "{tag}: bytes {bytes} under the {n} outputs: {line}"
            );
            assert!(flag <= 1, "{tag}: flag {flag}: {line}");
            descs.push((ns, bytes, flag));
        }
    }
    descs
}

fn build(clang: &str, ll: &str, dir: &std::path::Path, tag: &str) -> std::path::PathBuf {
    let (src, exe) = (dir.join("p.ll"), dir.join("p"));
    std::fs::write(&src, ll).unwrap();
    let ok = Command::new(clang)
        .args(["-O2", "-Wno-override-module"])
        .arg(&src)
        .arg(emu::rt_lib())
        .args(["-lpthread", "-ldl", "-lm", "-o"])
        .arg(&exe)
        .status()
        .is_ok_and(|s| s.success());
    assert!(ok, "{tag}: clang failed");
    exe
}

/// The output under each placement arm, each against `want`.
fn check_values(exe: &std::path::Path, want: &str, tag: &str) {
    let arms: [(&str, &[(&str, &str)]); 5] = [
        ("default", &[]),
        ("spread", &[("MAPAL_PLACE_SPREAD", "force")]),
        ("task", &[("MAPAL_PIN", "task")]),
        ("off", &[("MAPAL_PIN", "0")]),
        ("two lanes", &[("MAPAL_PAR", "2")]),
    ];
    for (arm, envs) in arms {
        let mut cmd = Command::new(exe);
        cmd.env("MAPAL_PAR", LANES.to_string())
            .env_remove("MAPAL_PIN")
            .env_remove("MAPAL_PLACE_SPREAD");
        for (k, v) in envs {
            cmd.env(k, v);
        }
        let out = cmd.output().unwrap();
        assert!(out.status.success(), "{tag} {arm}: exit {:?}", out.status);
        assert_eq!(String::from_utf8_lossy(&out.stdout), want, "{tag} {arm}");
    }
}

fn saxpy(n: u64) -> String {
    format!(
        "fn main() {{
    {n} -> iota -> ix;
    ix -> map {{ t -> (t * 7 + 13) % 101 - 50 -> widen<f32> }} -> x;
    ix -> map {{ t -> (t * 5 + 3) % 31 - 15 -> widen<f32> }} -> y0;
    (x, y0) -> zip -> map {{ p -> 2.5 * p.0 + p.1 }} -> y;
    y[0] -> println;
    y[{last}] -> println;
}}
",
        last = n - 1
    )
}

/// A 1-D FIR of `taps` taps over `n` outputs (`y[t] = Σₖ w[k]·x[t + k]`).
fn fir(n: u64, taps: u64) -> String {
    format!(
        "fn main() {{
    {len} -> iota -> tx;
    tx -> map {{
        t -> (t * 7 + 13) % 101 - 50 -> widen<f32>
    }} -> x;
    {taps} -> iota -> kr;
    kr -> map {{
        t -> (t * 5 + 3) % 31 - 15 -> widen<f32>
    }} -> w;
    {n} -> iota -> ts;
    ts -> map {{
        t ->
        (0.0, kr) -> fold {{
            acc, k -> acc + w[k] * x[t + k]
        }}
    }} -> y;
    y[0] -> println;
    y[{last}] -> println;
}}
",
        len = n + taps - 1,
        last = n - 1
    )
}

/// One program: emit (ON and OFF), the intents, the values under each arm.
fn check(clang: &str, src: &str, tag: &str) -> Vec<Desc> {
    let ir = lower(src);
    let on = emit_with_opts(&ir, &EmitOpts::exact()).unwrap();
    let mut off_opts = EmitOpts::exact();
    flags::apply(&mut off_opts, "--gpu-off=place-desc").unwrap();
    let off = emit_with_opts(&ir, &off_opts).unwrap();
    let got = check_descriptors(&on, tag);
    assert!(
        !off.contains("@mapal_par_place("),
        "{tag}: the OFF arm describes a task"
    );
    let stripped: Vec<&str> = on
        .lines()
        .filter(|l| !l.contains("@mapal_par_place("))
        .collect();
    assert_eq!(
        stripped,
        off.lines().collect::<Vec<_>>(),
        "{tag}: the OFF arm changes more than the descriptors"
    );
    let rr = run(&ir, 400_000_000);
    let dir = tempfile::tempdir().unwrap();
    let exe = build(clang, &on, dir.path(), tag);
    check_values(&exe, &rr.output, &format!("{tag}\n{src}"));
    got
}

#[test]
fn descriptors_on_generated_programs() {
    // SAFETY: the only test in this binary, before any thread reads the env.
    unsafe { std::env::set_var("MAPAL_NATIVE_DISPATCH", format!("800,{LANES},1,1")) };
    let Some(clang) = emu::clang() else {
        return;
    };
    let (mut descs, mut compute) = (0, 0);
    let mut add = |d: Vec<Desc>| {
        descs += d.len();
        compute += d.iter().filter(|x| x.2 == 1).count();
        d
    };
    for n in [256u64, 4096, 65_536] {
        let d = add(check(&clang, &saxpy(n), &format!("saxpy_{n}")));
        assert!(d.iter().all(|x| x.2 == 0), "saxpy_{n}: compute-bound {d:?}");
    }
    // The window task, the costliest: compute-bound at 64 taps, not at 2.
    for (taps, want) in [(64u64, 1u64), (2, 0)] {
        let d = add(check(&clang, &fir(65_536, taps), &format!("fir_{taps}")));
        let window = d.iter().max_by_key(|x| x.0).expect("a described task");
        assert_eq!(window.2, want, "fir_{taps}: {d:?}");
    }
    let mut runner = TestRunner::deterministic();
    let chains = testgen::chain_strategy();
    for z in 0..24 {
        let src = chains.new_tree(&mut runner).unwrap().current().source();
        add(check(&clang, &src, &format!("chain#{z}")));
    }
    let windows = testgen::window_prog_strategy();
    for z in 0..16 {
        let src = windows.new_tree(&mut runner).unwrap().current().src();
        add(check(&clang, &src, &format!("window#{z}")));
    }
    // Both bounds described.
    assert!(
        descs > compute && compute > 0,
        "descriptors {descs}, compute-bound {compute}"
    );
    eprintln!("task_place: {descs} descriptors, {compute} compute-bound");
}
