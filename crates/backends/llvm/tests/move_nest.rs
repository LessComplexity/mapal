//! cpu-track `move-nest`: generated move maps (a transpose of an `r × c`
//! array, with an offset into the source, a scale and a shift in the body, in
//! `f32`, `f64` and `i32`) walked as the loop nest over a move panel's digits —
//! values against the interpreter (bit for bit: every value is an integer)
//! at one, two and four lanes and with forced slice sizes below and past one
//! panel, plus the intents: where the nest fires on a dispatched map the
//! registration's quantum is one `b × b` panel and four pieces a lane; the OFF
//! arm (`--gpu-off=move-nest`) is the flat counter with the same values.
//!
//! The panel is forced (`MovePanel::Force`) over every `b` that divides both
//! sides, so the nest is drawn on shapes the L1D rule would not pick; two
//! drawn shapes are left to the rule (`Deduce`). None is a suite program's.
//!
//! ONE `#[test]`: `MAPAL_NATIVE_DISPATCH` (a 4-lane pool) is pinned before
//! anything resolves `native`.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use std::process::Command;

use mapal_backend_llvm::{EmitOpts, MovePanel, emit_with_opts};
use mapal_interp::run;
use mapal_ir::CategoryIr;
use proptest::prelude::*;
use proptest::strategy::ValueTree;
use proptest::test_runner::{Config, RngAlgorithm, TestRng, TestRunner};

mod emu;

#[derive(Clone, Debug)]
struct MoveProg {
    rows: u64,
    cols: u64,
    off: u64,
    scale: i64,
    shift: i64,
    ty: &'static str,
    /// The forced panel side (a divisor of both sides), `None`: the rule's.
    block: Option<u64>,
}

fn strategy() -> impl Strategy<Value = MoveProg> {
    (
        prop::sample::select(vec![8u64, 16, 24, 32, 48, 64, 96, 128, 256, 384, 512]),
        prop::sample::select(vec![8u64, 16, 32, 40, 64, 96, 128, 256, 512, 640]),
        prop::sample::select(vec![0u64, 0, 3, 17]),
        prop::sample::select(vec![1i64, 1, 3, -2]),
        prop::sample::select(vec![0i64, 0, 5, -7]),
        prop::sample::select(vec!["f32", "f32", "f64", "i32"]),
        prop::sample::select(vec![2u64, 4, 8, 8, 16, 32]),
        prop::bool::weighted(0.9),
    )
        .prop_map(|(rows, cols, off, scale, shift, ty, b, forced)| {
            let g = gcd(rows, cols);
            // The largest drawn side that divides both, so the nest can fire.
            let b = [b, 32, 16, 8, 4, 2]
                .into_iter()
                .find(|&s| g % s == 0)
                .unwrap_or(1);
            MoveProg {
                rows,
                cols,
                off,
                scale,
                shift,
                ty,
                block: forced.then_some(b),
            }
        })
}

fn lit_zero(ty: &str) -> &'static str {
    if ty == "i32" { "0" } else { "0.0" }
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

impl MoveProg {
    /// `b` (`r × c`) is the transpose of `a` (`c × r`, read past `off`
    /// cells), scaled and shifted; five cells and a weighted checksum.
    fn src(&self) -> String {
        let (r, c, off) = (self.rows, self.cols, self.off);
        let n = r * c;
        let conv = match self.ty {
            "i32" => String::new(),
            t => format!(" -> widen<{t}>"),
        };
        let lit = |v: i64| {
            let m = match self.ty {
                "i32" => v.unsigned_abs().to_string(),
                _ => format!("{}.0", v.unsigned_abs()),
            };
            if v < 0 {
                format!("({} - {m})", lit_zero(self.ty))
            } else {
                m
            }
        };
        let mut s = format!(
            "fn main() {{
    {na} -> iota -> ia;
    ia -> map {{
        t -> (t * 7 + 13) % 101 - 50{conv}
    }} -> a;
    {n} -> iota -> ib;
    ib -> map {{
        t -> a[{off} + (t % {c}) * {r} + t / {c}] * {scale} + {shift}
    }} -> b;
",
            na = off + n,
            scale = lit(self.scale),
            shift = lit(self.shift),
        );
        for cell in [0, 1, c - 1, n / 2 + 1, n - 1] {
            s.push_str(&format!("    b[{cell}] -> println;\n"));
        }
        // Every cell, weighted by its index mod 3 (−1, 0, 1): integers well
        // below 2^24, so exact in every order.
        s.push_str(&format!(
            "    ({zero}, ib) -> fold {{
        acc, q -> q % 3 - 1{conv} -> g;
        acc + b[q] * g
    }} -> cs;
    cs -> println;
}}
",
            zero = lit(0)
        ));
        s
    }
}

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

/// `(kind, n, quantum, oversub)` of every registration.
fn registrations(ll: &str) -> Vec<(u64, u64, u64, u64)> {
    ll.lines()
        .filter_map(|l| l.split("call void @mapal_par_task(").nth(1))
        .map(|args| {
            let v: Vec<&str> = args.trim_end_matches(')').split(", ").collect();
            let num = |i: usize| v[i].rsplit(' ').next().unwrap().parse::<u64>().unwrap();
            (num(2), num(4), num(6), num(7))
        })
        .collect()
}

fn build(clang: &str, ll: &str, dir: &std::path::Path, name: &str) -> std::path::PathBuf {
    let (src, exe) = (dir.join(format!("{name}.ll")), dir.join(name));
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

fn run_exe(exe: &std::path::Path, par: u64, slice: Option<u64>) -> String {
    let mut cmd = Command::new(exe);
    cmd.env("MAPAL_PAR", par.to_string());
    if let Some(s) = slice {
        cmd.env("MAPAL_SLICE", s.to_string());
    }
    let out = cmd.output().unwrap();
    assert!(out.status.success(), "exit {:?}", out.status);
    String::from_utf8_lossy(&out.stdout).into_owned()
}

#[test]
fn move_nest_values_and_intents() {
    // SAFETY: the only test in this binary, before any thread reads the env.
    unsafe {
        std::env::set_var("MAPAL_NATIVE_DISPATCH", "80000,4,280,117");
    }
    let Some(clang) = emu::clang() else {
        return;
    };
    // `MAPAL_MOVE_SEED` (one byte) draws another set, `MAPAL_MOVE_CASES`
    // more of it; the default is the deterministic 40.
    let env = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<u64>().ok());
    let mut runner = match env("MAPAL_MOVE_SEED") {
        Some(b) => TestRunner::new_with_rng(
            Config::default(),
            TestRng::from_seed(RngAlgorithm::ChaCha, &[b as u8; 32]),
        ),
        None => TestRunner::deterministic(),
    };
    let strat = strategy();
    let (mut nested, mut dispatched, mut deduced) = (0, 0, 0);
    for z in 0..env("MAPAL_MOVE_CASES").unwrap_or(40) {
        let prog = strat.new_tree(&mut runner).unwrap().current();
        let src = prog.src();
        let ir = lower(&src);
        let want = run(&ir, 2_000_000_000).output;
        let tag = format!("case {z} {prog:?}");
        let panel = match prog.block {
            Some(b) => MovePanel::Force(prog.cols, b),
            None => MovePanel::Deduce,
        };
        let on = EmitOpts {
            move_panel: panel,
            ..EmitOpts::default()
        };
        let ll = emit_with_opts(&ir, &on).unwrap();
        let mut off = on;
        mapal_backend_llvm::flags::apply(&mut off, "--gpu-off=move-nest").unwrap();
        let ll_off = emit_with_opts(&ir, &off).unwrap();
        let n = prog.rows * prog.cols;
        // The nest fires where the panel tiles both sides (`move_nest`).
        let fires = prog
            .block
            .is_some_and(|b| prog.rows >= 2 && prog.rows % b == 0 && prog.cols % b == 0);
        if fires {
            nested += 1;
            assert_ne!(ll, ll_off, "{tag}: the nest did not change the text");
            let b = prog.block.unwrap();
            for r in registrations(&ll).iter().filter(|r| r.0 == 1 && r.1 == n) {
                dispatched += 1;
                assert_eq!((r.2, r.3), (b * b, 4), "{tag}: quantum, pieces a lane");
            }
        }
        deduced += u32::from(prog.block.is_none());
        let dir = tempfile::tempdir().unwrap();
        let exe = build(&clang, &ll, dir.path(), "on");
        for (par, slice) in [
            (1, None),
            (2, None),
            (4, None),
            (4, Some(3)),
            (4, Some(n / 5 + 1)),
        ] {
            assert_eq!(
                run_exe(&exe, par, slice),
                want,
                "{tag} par={par} slice={slice:?}\n{src}"
            );
        }
        let exe = build(&clang, &ll_off, dir.path(), "off");
        assert_eq!(run_exe(&exe, 4, None), want, "{tag} OFF\n{src}");
    }
    eprintln!("move-nest: nested {nested}, dispatched {dispatched}, deduced {deduced}");
    assert!(nested > 0 && dispatched > 0 && deduced > 0);
}
