//! window-tiles `window-tile`: a window site the tile does not take (a FIR, a
//! strided or dilated signal, a 2-D convolution's taps; an epilogue in the
//! body or as its own map) runs the register-blocked window kernel where the
//! cost model prices it below one cell a thread — `R × V` cells a thread,
//! straight-line, each operand's distinct elements over the thread's block
//! loaded once — on generated programs none of which is a suite shape: the
//! interpreter's bytes on both arms in every emulator mode, the default
//! face's bits equal on both arms (each cell's chain is the one-cell
//! kernel's), and the kernel intents read off the device text (its loads a
//! cell below the one-cell kernel's two a step, no divide or remainder, no
//! loop, `R · V · K` products).

use mapal_backend_llvm::{Emission, EmitOpts, emit_detailed};
use mapal_interp::{Outcome, run};
use mapal_ir::CategoryIr;
use proptest::strategy::{Strategy, ValueTree};
use proptest::test_runner::{Config, RngAlgorithm, TestRng, TestRunner};

mod emu;
#[path = "../../../mapal-rewrite/tests/testgen/mod.rs"]
mod testgen;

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

/// The RTX 5080, every capable site on the device (`place` off), the
/// window rung on or off (over `base`'s arms).
fn emission(ir: &CategoryIr, base: EmitOpts, off: &[&str]) -> Emission {
    let mut gpu = base.gpu;
    for r in [
        "place",
        "async",
        "pdl",
        "streams",
        "pinned",
        "horizontal",
        "calls",
    ]
    .iter()
    .chain(off)
    {
        *gpu.off.rung(r).expect("rung") = true;
    }
    let opts = EmitOpts {
        host: "generic",
        target: "rtx-5080",
        gpu,
        ..base
    };
    emit_detailed(ir, &opts).expect("emits")
}

fn field(line: &str, key: &str) -> Option<u64> {
    line.split_whitespace()
        .find_map(|w| w.strip_prefix(&format!("{key}=")))
        .and_then(|v| v.parse().ok())
}

/// Each window kernel's plan line and body.
fn windows(dev: &str) -> Vec<(String, String)> {
    dev.lines()
        .filter(|l| l.starts_with("; mapal.plan ") && l.contains(" kind=window "))
        .map(|l| {
            let name = l
                .split_whitespace()
                .find_map(|w| w.strip_prefix("kernel="))
                .unwrap_or("");
            let head = format!("define ptx_kernel void @{name}(");
            let body = dev.find(&head).map_or("", |i| {
                let end = dev[i..].find("\n}\n").map_or(dev.len(), |e| i + e);
                &dev[i..end]
            });
            (l.to_string(), body.to_string())
        })
        .collect()
}

const MODES: [[(&str, &str); 2]; 3] = [
    [("MAPAL_EMU_SERIAL", "0"), ("MAPAL_EMU_GRID", "3")],
    [("MAPAL_EMU_SERIAL", "2"), ("MAPAL_EMU_GRID", "2")],
    [("MAPAL_EMU_REVERSE", "1"), ("MAPAL_EMU_GRID", "1")],
];

#[derive(Debug, Default, Clone, Copy)]
struct Cover {
    programs: u64,
    taken: u64,
    declined: u64,
    conv: u64,
    fir: u64,
    vectors: u64,
    epilogue: u64,
    rows_blocked: u64,
    /// Taken at a non-zero element offset, in `f64`, as a sum of two
    /// windows, with every cell checksummed.
    offset: u64,
    wide: u64,
    linear: u64,
    summed: u64,
    /// `linear` on: a site table (` terms=`) emitted.
    tables: u64,
}

impl std::ops::AddAssign for Cover {
    fn add_assign(&mut self, o: Cover) {
        self.programs += o.programs;
        self.taken += o.taken;
        self.declined += o.declined;
        self.conv += o.conv;
        self.fir += o.fir;
        self.vectors += o.vectors;
        self.epilogue += o.epilogue;
        self.rows_blocked += o.rows_blocked;
        self.offset += o.offset;
        self.wide += o.wide;
        self.linear += o.linear;
        self.summed += o.summed;
        self.tables += o.tables;
    }
}

fn check(clang: &str, p: &testgen::WindowProg) -> Cover {
    let src = p.src();
    let ir = lower(&src);
    let rr = run(&ir, 2_000_000_000);
    assert!(matches!(rr.outcome, Outcome::Done(_)), "{src}");
    let want = rr.output.clone();
    let mut c = Cover {
        programs: 1,
        ..Cover::default()
    };
    // The exact face: the interpreter's bytes on both arms, every mode.
    for off in [&[][..], &["window-tile"][..]] {
        let e = emission(&ir, EmitOpts::exact(), off);
        let dev = e.device.as_deref().unwrap_or("").to_string();
        let ws = windows(&dev);
        if !off.is_empty() {
            assert!(ws.is_empty(), "OFF: no window kernel\n{src}");
        }
        for (l, body) in &ws {
            let (r, v, k) = (
                field(l, "win_r").expect("win_r"),
                field(l, "win_v").expect("win_v"),
                field(l, "k").expect("k"),
            );
            let loads = body.matches(" = load ").count() as u64;
            // Intents: every load one the schedule planned, fewer a cell
            // than the one-cell kernel's two a step; the taps straight-line
            // (no loop; the PTX's divides are the evidence pass's `window-tile`).
            assert_eq!(
                loads,
                field(l, "win_loads").expect("win_loads"),
                "{l}\n{src}"
            );
            assert!(loads < 2 * k * r * v, "{l}\n{src}");
            assert!(
                body.matches(" fmul ").count() as u64 >= r * v * k,
                "{l}\n{src}"
            );
            assert!(!body.contains("label %kloop"), "{l}\n{src}");
            c.taken += 1;
            c.vectors += u64::from(body.contains("load <"));
            c.epilogue += u64::from(l.contains(" epi=1") || l.contains(" post="));
            c.rows_blocked += u64::from(r > 1);
        }
        if off.is_empty() {
            c.declined += u64::from(ws.is_empty() && dev.contains(" kind=naive "));
        }
        let built = emu::build_emulated(clang, &e.text, &dev);
        for mode in MODES {
            let (got, _) = built.run(&mode);
            assert_eq!(got, want, "exact {off:?} {mode:?}\n{src}");
        }
    }
    // A forced row block (`--geom=win_r=2`, the measurement knob): the
    // generated sites are too small for the price to block rows, so the
    // `R > 1` schedules are checked at the geometry they would take.
    if p.conv && p.rows.is_multiple_of(2) {
        let mut opts = EmitOpts::exact();
        mapal_backend_llvm::flags::apply(&mut opts, "--geom=win_r=2").expect("a flag");
        let e = emission(&ir, opts, &[]);
        let dev = e.device.as_deref().unwrap_or("").to_string();
        let ws = windows(&dev);
        assert!(
            ws.iter().all(|(l, _)| field(l, "win_r") == Some(2)),
            "{src}"
        );
        c.rows_blocked += ws.len() as u64;
        let (got, _) = emu::build_emulated(clang, &e.text, &dev).run(&MODES[1]);
        assert_eq!(got, want, "win_r=2\n{src}");
    }
    // A sum of two window maps (a linear site): the `linear` rung's site
    // table (one atomic kernel over both terms, the rung's OFF default made
    // ON) keeps the values — its kernel's grid is its own, never a window
    // tile's.
    if p.epi == 6 {
        let mut opts = EmitOpts::default();
        opts.gpu.on.linear = true;
        let e = emission(&ir, opts, &[]);
        let dev = e.device.as_deref().unwrap_or("").to_string();
        c.tables += u64::from(dev.contains(" terms="));
        // A site table's kernel is the one-cell atomic kernel over its
        // terms: its plan line (and launch) never a window tile's.
        for l in dev
            .lines()
            .filter(|l| l.starts_with("; mapal.plan ") && l.contains(" terms="))
        {
            assert!(!l.contains(" kind=window "), "{l}\n{src}");
        }
        let (got, _) = emu::build_emulated(clang, &e.text, &dev).run(&MODES[0]);
        assert_eq!(got, want, "linear on\n{src}");
    }
    // The default face (contracted, order free): both arms the same bits.
    let outs: Vec<String> = [&[][..], &["window-tile"][..]]
        .iter()
        .map(|off| {
            let e = emission(&ir, EmitOpts::default(), off);
            let dev = e.device.as_deref().unwrap_or("").to_string();
            emu::build_emulated(clang, &e.text, &dev).run(&MODES[0]).0
        })
        .collect();
    // The laws are integers in `-2 ..= 2`: every order of the sum is exact,
    // so the default face's bits are the interpreter's too.
    assert_eq!(outs[1], want, "default face OFF\n{src}");
    assert_eq!(outs[0], want, "default face ON\n{src}");
    let took = u64::from(c.taken > 0);
    c.conv += u64::from(p.conv) * took;
    c.fir += u64::from(!p.conv) * took;
    c.offset += u64::from(p.off > 0) * took;
    c.wide += u64::from(p.f64) * took;
    c.linear += u64::from(p.epi >= 5) * took;
    c.summed += u64::from(p.sum) * took;
    c
}

/// **96 generated window programs** — 2-D taps up to 4 × 6 over 1–64 rows,
/// FIRs over 4–6144 lanes with strided signals and dilated taps, at element
/// offsets and in `f64`, epilogues in the body (a residual among them), as
/// their own map and as a sum of two windows, a weighted checksum of every
/// cell: values as the interpreter on both arms in every emulator mode, the
/// default face's bits equal on both arms, the window kernel's intents,
/// every coverage counter non-zero.
#[test]
fn window_tile_on_generated_programs() {
    let Some(clang) = emu::clang() else {
        return;
    };
    // `MAPAL_WINDOW_SEED` (one byte) draws another set, `MAPAL_WINDOW_CASES`
    // more of it; the default is the deterministic 96.
    let env = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<u64>().ok());
    let mut runner = match env("MAPAL_WINDOW_SEED") {
        Some(b) => TestRunner::new_with_rng(
            Config::default(),
            TestRng::from_seed(RngAlgorithm::ChaCha, &[b as u8; 32]),
        ),
        None => TestRunner::deterministic(),
    };
    let progs: Vec<testgen::WindowProg> = (0..env("MAPAL_WINDOW_CASES").unwrap_or(96))
        .map(|_| {
            testgen::window_prog_strategy()
                .new_tree(&mut runner)
                .unwrap()
                .current()
        })
        .collect();
    let mut c = Cover::default();
    for k in testgen::par_check(&progs, |_, p| check(&clang, p)) {
        c += k;
    }
    eprintln!("window-tile generated: {c:?}");
    let all = [
        c.programs,
        c.taken,
        c.declined,
        c.conv,
        c.fir,
        c.vectors,
        c.epilogue,
        c.rows_blocked,
        c.offset,
        c.wide,
        c.linear,
        c.summed,
    ];
    assert!(all.iter().all(|&x| x > 0), "{c:?}");
}

/// **SMEM-halo window kernel** (Tier 3 Item 12B): 1-D FIR (unrolled `k = 32`
/// and looped `k = 160` plus non-multiple-of-4 `k = 37`) and 2-D stencil
/// (unrolled `5 × 5` forced via `--geom=win_halo=1`, unaligned stride `7 × 7`,
/// and looped `17 × 17`) match the interpreter byte-for-byte on the GPU
/// emulator across all three thread/grid orders, with `@mapal_smem` staging,
/// `barrier0()`, and zero integer divides.
#[test]
fn window_halo_matches_oracle_1d_and_2d() {
    let Some(clang) = emu::clang() else {
        return;
    };
    let fir = |n: u64, k: u64, off: u64| {
        format!(
            "fn main() {{\n\
             \t{k} -> iota -> ic;\n\
             \tic -> map {{ t -> (t * 5 + 3) % 5 - 2 -> widen<f32> }} -> c;\n\
             \t{} -> iota -> is;\n\
             \tis -> map {{ t -> (t * 7 + 1) % 5 - 2 -> widen<f32> }} -> s;\n\
             \t{n} -> iota -> oy;\n\
             \t{k} -> iota -> ky;\n\
             \toy -> map {{ t -> (0.0, ky) -> fold {{ acc, k -> acc + c[k] * s[t + k + {off}] }} }} -> y;\n\
             \ty[0] -> println; y[{}] -> println; y[{}] -> println;\n\
             }}\n",
            n + k + off,
            n / 2,
            n - 1
        )
    };
    let conv2d = |h: u64, w: u64, kw: u64| {
        let sh = h + kw - 1;
        let sw = w + kw - 1;
        format!(
            "fn main() {{\n\
             \t{} -> iota -> iw;\n\
             \tiw -> map {{ t -> (t * 3 + 1) % 5 - 2 -> widen<f32> }} -> wf;\n\
             \t{} -> iota -> ii;\n\
             \tii -> map {{ t -> (t * 7 + 2) % 5 - 2 -> widen<f32> }} -> img;\n\
             \t{} -> iota -> oy;\n\
             \t{} -> iota -> ky;\n\
             \toy -> map {{ t -> t / {w} -> i; t % {w} -> j; (0.0, ky) -> fold {{ acc, k -> acc + wf[k] * img[(i + k / {kw}) * {sw} + j + k % {kw}] }} }} -> y;\n\
             \ty[0] -> println; y[{}] -> println; y[{}] -> println;\n\
             }}\n",
            kw * kw,
            sh * sw,
            h * w,
            kw * kw,
            (h / 2) * w + w / 2,
            h * w - 1
        )
    };
    let cases = [
        ("fir_k32_unrolled", fir(2048, 32, 0), None, "win_halo=1d"),
        ("fir_k37_tail_off", fir(2048, 37, 2), None, "win_halo=1d"),
        ("fir_k160_looped", fir(2048, 160, 0), None, "win_halo=1d"),
        (
            "conv_5x5_2d",
            conv2d(32, 128, 5),
            Some("--geom=win_halo=1"),
            "win_halo=2d",
        ),
        (
            "conv_7x7_unaligned",
            conv2d(32, 128, 7),
            Some("--geom=win_halo=1"),
            "win_halo=2d",
        ),
        (
            "conv_17x17_looped",
            conv2d(32, 128, 17),
            None,
            "win_halo=2d",
        ),
    ];
    for (label, src, flag, tag) in cases {
        let ir = lower(&src);
        let rr = run(&ir, 2_000_000_000);
        assert!(matches!(rr.outcome, Outcome::Done(_)), "{label}");
        let mut opts = EmitOpts::exact();
        if let Some(f) = flag {
            mapal_backend_llvm::flags::apply(&mut opts, f).expect("flag");
        }
        let e = emission(&ir, opts, &[]);
        let dev = e.device.as_deref().unwrap_or("");
        let ws = windows(dev);
        assert!(
            ws.iter().any(|(l, body)| l.contains(tag)
                && body.contains("@mapal_smem")
                && body.contains("@llvm.nvvm.barrier0()")),
            "{label}: expected {tag} kernel with SMEM staging\n{ws:?}"
        );
        let built = emu::build_emulated(&clang, &e.text, dev);
        for mode in MODES {
            let (got, _) = built.run(&mode);
            assert_eq!(got, rr.output, "{label} {mode:?}");
        }
    }
}
