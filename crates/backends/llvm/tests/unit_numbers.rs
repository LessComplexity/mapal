//! host-issue `unit-numbers`: a cell that reads numbers — the loop counter
//! (a by-value launch argument), a device-made number (a whole fold of the
//! same unit, or a one-element buffer a fold made before the loop) — joins
//! a flow unit, and a whole fold reading a member grows it, on generated
//! step loops none of which is a suite shape (`testgen::TripUnitProg`: a
//! trip's reduction, a guarded cell over it and the counter, a second
//! whole fold, a consumer). Checked: the interpreter's bytes on both arms
//! in every emulator mode and on the exact face, and the intents read off
//! the emitted text — ON, the unit holding the cell, its folds and its
//! argument, fewer launches than OFF; OFF, no unit holds a number-reading
//! cell.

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

/// The RTX 5080, every capable site on the device (`place` off), the rungs
/// in `off` off (over `base`'s arms).
fn emission(ir: &CategoryIr, base: EmitOpts, off: &[&str]) -> Emission {
    let mut gpu = base.gpu;
    for r in ["place", "async", "pinned"].iter().chain(off) {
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

fn field<'l>(line: &'l str, key: &str) -> Option<&'l str> {
    line.split_whitespace()
        .find_map(|w| w.strip_prefix(&format!("{key}=")))
}

/// Each flow kernel's intent line, how many by-value number arguments its
/// kernel takes (`i64 %a<j>`) and how many of them it reads as a float
/// (`uniform_from_i64`'s bitcast to `float` / `double`).
fn units(dev: &str) -> Vec<(String, usize, usize)> {
    dev.lines()
        .filter(|l| l.starts_with("; mapal.flow kernel="))
        .map(|l| {
            let name = field(l, "kernel").unwrap_or("");
            let head = format!("define ptx_kernel void @{name}(");
            let (args, floats) = dev.find(&head).map_or((0, 0), |i| {
                let end = dev[i..].find('\n').map_or(dev.len(), |e| i + e);
                let body = dev[i..].find("\n}\n").map_or(dev.len(), |e| i + e);
                let args = dev[i..end].matches("i64 %a").count();
                let floats = (0..args)
                    .filter(|j| {
                        let b = &dev[i..body];
                        b.contains(&format!("%av{j}.b to float"))
                            || b.contains(&format!("%a{j} to double"))
                    })
                    .count();
                (args, floats)
            });
            (l.to_string(), args, floats)
        })
        .collect()
}

/// The launches the host intent counts (`; mapal.flow.host launches=`).
fn launches(host: &str) -> Option<u64> {
    host.lines()
        .find(|l| l.contains("; mapal.flow.host "))
        .and_then(|l| field(l, "launches"))
        .and_then(|v| v.parse().ok())
}

const MODES: [[(&str, &str); 2]; 3] = [
    [("MAPAL_EMU_SERIAL", "0"), ("MAPAL_EMU_GRID", "3")],
    [("MAPAL_EMU_SERIAL", "2"), ("MAPAL_EMU_GRID", "2")],
    [("MAPAL_EMU_REVERSE", "1"), ("MAPAL_EMU_GRID", "1")],
];

#[derive(Debug, Default, Clone, Copy)]
struct Cover {
    programs: u64,
    /// ON: a unit holding the number-reading cell `p`.
    joined: u64,
    /// ... with the counter as its argument; with the device number `bs`
    /// as an operand; with the second whole fold `den` too.
    arg: u64,
    dev: u64,
    den: u64,
    /// The consumer in the unit as well (a cell reading `den`).
    consumer: u64,
    /// Fewer launches than OFF.
    fewer: u64,
    guarded: u64,
    wide: u64,
    /// `unit_numbers_on_wider_programs`: programs over several rows; the
    /// joined unit over several rows; over one long row (2048 cells or
    /// more); sliced (`slices=`); taking two numbers; reading one as a float.
    multi: u64,
    rows: u64,
    long: u64,
    sliced: u64,
    two: u64,
    float: u64,
    /// ... with an element of the carried row (`o[3]`) among its numbers.
    view: u64,
}

impl std::ops::AddAssign for Cover {
    fn add_assign(&mut self, o: Cover) {
        self.programs += o.programs;
        self.joined += o.joined;
        self.arg += o.arg;
        self.dev += o.dev;
        self.den += o.den;
        self.consumer += o.consumer;
        self.fewer += o.fewer;
        self.guarded += o.guarded;
        self.wide += o.wide;
        self.multi += o.multi;
        self.rows += o.rows;
        self.long += o.long;
        self.sliced += o.sliced;
        self.two += o.two;
        self.float += o.float;
        self.view += o.view;
    }
}

fn check(clang: &str, p: &testgen::TripUnitProg) -> Cover {
    let src = p.src();
    let ir = lower(&src);
    let rr = run(&ir, 2_000_000_000);
    assert!(matches!(rr.outcome, Outcome::Done(_)), "{src}");
    let want = rr.output.clone();
    let mut c = Cover {
        programs: 1,
        multi: u64::from(p.rows > 1),
        ..Cover::default()
    };
    let ex = emission(&ir, EmitOpts::exact(), &[]);
    let dev = ex.device.as_deref().unwrap_or("").to_string();
    let (got, _) = emu::build_emulated(clang, &ex.text, &dev).run(&MODES[0]);
    assert_eq!(got, want, "exact\n{src}");
    let mut n = [None, None];
    for (i, (arm, off)) in [("on", &[][..]), ("off", &["unit-numbers"][..])]
        .into_iter()
        .enumerate()
    {
        let em = emission(&ir, EmitOpts::default(), off);
        let dev = em.device.as_deref().unwrap_or("").to_string();
        let us = units(&dev);
        let holds = |l: &str, m: &str| {
            field(l, "members").is_some_and(|ms| ms.split(';').any(|x| x.starts_with(m)))
        };
        let joined: Vec<&(String, usize, usize)> =
            us.iter().filter(|(l, _, _)| holds(l, "p:cell")).collect();
        match arm {
            "off" => assert!(
                joined.is_empty() && us.iter().all(|(_, a, _)| *a == 0),
                "OFF: no unit takes a number\n{src}"
            ),
            _ => {
                if let Some((l, a, fl)) = joined.first() {
                    c.joined += 1;
                    // The counter is the cell's number: its unit's argument.
                    assert!(*a > 0, "the counter as an argument: {l}\n{src}");
                    // A float the trip makes is one more, read as a float.
                    if p.num == 1 {
                        assert!(*fl > 0, "the trip's float as an argument: {l}\n{src}");
                    }
                    c.arg += u64::from(*a > 0);
                    c.rows += u64::from(p.rows > 1);
                    c.long += u64::from(p.rows == 1 && p.len >= 2048);
                    c.sliced += u64::from(l.contains(" slices="));
                    c.two += u64::from(*a > 1);
                    c.float += u64::from(*fl > 0);
                    c.view += u64::from(p.num == 2);
                    c.dev += u64::from(
                        field(l, "gmem").is_some_and(|g| g.split(';').any(|x| x == "bs")),
                    );
                    c.den += u64::from(holds(l, "den:rowfold"));
                    c.consumer += u64::from(holds(l, "o:cell"));
                    c.guarded += u64::from(p.guard < 2);
                    c.wide += u64::from(p.f64);
                }
            }
        }
        n[i] = launches(&em.text);
        let built = emu::build_emulated(clang, &em.text, &dev);
        let modes: &[_] = match arm {
            "on" => &MODES,
            _ => &MODES[..1],
        };
        for mode in modes {
            let (got, _) = built.run(mode);
            // Integer laws: every order of every sum is exact.
            assert_eq!(got, want, "{arm} {mode:?}\n{src}");
        }
    }
    if c.joined > 0 {
        let (on, off) = (n[0].unwrap_or(0), n[1].unwrap_or(0));
        assert!(on < off, "fewer launches ON ({on}) than OFF ({off})\n{src}");
        c.fewer += 1;
    }
    c
}

/// **48 generated step loops** — rows of 32–1024 cells over 2–9 trips, a
/// `max` / `min` / `Σ` reduction, a cell over it guarded by the counter
/// (`r <= t`, a residue of `r + t`) or reading it plainly, a device number
/// made before the loop or none, a consumer cell or a nested fold, `f32` /
/// `f64`: values as the interpreter on both arms and faces in every
/// emulator mode, the unit intents, every coverage counter non-zero.
#[test]
fn unit_numbers_on_generated_programs() {
    let Some(clang) = emu::clang() else {
        return;
    };
    // `MAPAL_TRIPUNIT_SEED` (one byte) draws another set,
    // `MAPAL_TRIPUNIT_CASES` more of it; the default is the deterministic 48.
    let env = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<u64>().ok());
    let mut runner = match env("MAPAL_TRIPUNIT_SEED") {
        Some(b) => TestRunner::new_with_rng(
            Config::default(),
            TestRng::from_seed(RngAlgorithm::ChaCha, &[b as u8; 32]),
        ),
        None => TestRunner::deterministic(),
    };
    let progs: Vec<testgen::TripUnitProg> = (0..env("MAPAL_TRIPUNIT_CASES").unwrap_or(48))
        .map(|_| {
            testgen::trip_unit_strategy()
                .new_tree(&mut runner)
                .unwrap()
                .current()
        })
        .collect();
    let mut c = Cover::default();
    for k in testgen::par_check(&progs, |_, p| check(&clang, p)) {
        c += k;
    }
    eprintln!("unit-numbers generated: {c:?}");
    let all = [
        c.programs, c.joined, c.arg, c.dev, c.den, c.consumer, c.fewer, c.guarded, c.wide,
    ];
    assert!(all.iter().all(|&x| x > 0), "{c:?}");
}

/// **48 generated step loops of the shapes the first set never draws**
/// (`testgen::trip_unit_wide_strategy`): one long row (2048–8192 cells),
/// a float the trip makes from the counter before the maps (a second
/// by-value argument, `float` / `double`), an element of the carried row
/// read as a number (`o[3]`), and a multi-row trip state (2–8 rows, each
/// its own `m` / `den` row folds and the cell over its row) —
/// values as the interpreter on both arms and faces in every emulator mode,
/// the unit intents (a float number read as one), the coverage counters.
/// A multi-row state forms no unit on either arm (its row folds run on the
/// host, `p:phase`: the trip's `s` and `p` copied back each trip — open, not
/// this rung's), so it is a value check of both arms only; no long row is
/// sliced at these lengths.
#[test]
fn unit_numbers_on_wider_programs() {
    let Some(clang) = emu::clang() else {
        return;
    };
    // `MAPAL_TRIPUNIT_SEED` / `MAPAL_TRIPUNIT_CASES` as above.
    let env = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<u64>().ok());
    let seed = env("MAPAL_TRIPUNIT_SEED").unwrap_or(0x5a) as u8;
    let mut runner = TestRunner::new_with_rng(
        Config::default(),
        TestRng::from_seed(RngAlgorithm::ChaCha, &[seed; 32]),
    );
    let progs: Vec<testgen::TripUnitProg> = (0..env("MAPAL_TRIPUNIT_CASES").unwrap_or(48))
        .map(|_| {
            testgen::trip_unit_wide_strategy()
                .new_tree(&mut runner)
                .unwrap()
                .current()
        })
        .collect();
    let mut c = Cover::default();
    for k in testgen::par_check(&progs, |_, p| check(&clang, p)) {
        c += k;
    }
    eprintln!("unit-numbers wider: {c:?}");
    let all = [
        c.programs, c.joined, c.multi, c.long, c.two, c.float, c.view, c.fewer,
    ];
    assert!(all.iter().all(|&x| x > 0), "{c:?}");
}
