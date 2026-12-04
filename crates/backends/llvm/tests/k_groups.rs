//! fill-along-k `k-groups`: an under-filled one-cell kernel on the free face
//! cuts each cell's fold inside the block — `kg` groups of `256 / kg` cells,
//! the partials combined by a shared-memory tree before one plain store —
//! where the cost model prices it below one chain a cell, on generated
//! programs none of which is a suite shape: whole GEMV-shaped sites (their
//! split rungs off, so the ordered kernel runs them; and as the rules ship
//! them) and the retained row of a decode-shaped loop. Checked: the
//! interpreter's bytes on both arms in every emulator mode and on the exact
//! face (which never groups: its fold walks `k` in order), and the kernel
//! intents read off the device text — `log₂ kg` barriers, no atomic, one
//! plain store, `256 · e` bytes of shared memory, every cell once.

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

fn field(line: &str, key: &str) -> Option<u64> {
    line.split_whitespace()
        .find_map(|w| w.strip_prefix(&format!("{key}=")))
        .and_then(|v| v.parse().ok())
}

/// Each k-groups kernel's plan line and body.
fn grouped(dev: &str) -> Vec<(String, String)> {
    dev.lines()
        .filter(|l| l.starts_with("; mapal.plan ") && field(l, "kg").is_some_and(|g| g > 1))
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

/// The split rungs off: a whole site's rules give the ordered kernel.
const UNSPLIT: [&str; 3] = ["splitk", "splitk-atomic", "streamk"];

#[derive(Debug, Default, Clone, Copy)]
struct Cover {
    programs: u64,
    /// Programs with a k-groups kernel: a whole site, a retained row.
    whole: u64,
    retained: u64,
    /// Taken by the rules as they ship (split rungs on).
    shipped: u64,
    /// Group counts seen: 2–4, 8–32.
    few: u64,
    many: u64,
    across: u64,
    epilogue: u64,
    wide: u64,
    /// Grouped with a non-zero fold seed (the first group's alone).
    seeded: u64,
    /// Under-filled sites the price kept at one chain a cell.
    declined: u64,
}

impl std::ops::AddAssign for Cover {
    fn add_assign(&mut self, o: Cover) {
        self.programs += o.programs;
        self.whole += o.whole;
        self.retained += o.retained;
        self.shipped += o.shipped;
        self.few += o.few;
        self.many += o.many;
        self.across += o.across;
        self.epilogue += o.epilogue;
        self.wide += o.wide;
        self.seeded += o.seeded;
        self.declined += o.declined;
    }
}

/// The kernel intents of every k-groups kernel in `dev`; the group counts.
fn intents(dev: &str, e: u64, src: &str) -> Vec<u64> {
    grouped(dev)
        .iter()
        .map(|(l, body)| {
            let kg = field(l, "kg").expect("kg");
            let (rows, c, k) = (
                field(l, "rows").expect("rows"),
                field(l, "c").expect("c"),
                field(l, "k").expect("k"),
            );
            assert!(kg.is_power_of_two() && k % kg == 0, "{l}\n{src}");
            assert_eq!(
                field(l, "gx").expect("gx") * (256 / kg),
                rows * c,
                "every cell once: {l}\n{src}"
            );
            assert_eq!(field(l, "smem"), Some(256 * e), "{l}\n{src}");
            assert_eq!(
                body.matches("@llvm.nvvm.barrier0()").count() as u64,
                u64::from(kg.ilog2()),
                "a barrier a tree level: {l}\n{src}"
            );
            assert!(!body.contains("atomicrmw"), "no atomic: {l}\n{src}");
            assert_eq!(
                body.lines()
                    .filter(|x| x.trim_start().starts_with("store ") && x.contains("addrspace(1)"))
                    .count(),
                1,
                "one plain store: {l}\n{src}"
            );
            kg
        })
        .collect()
}

fn check(clang: &str, p: &testgen::KGroupProg) -> Cover {
    let src = p.src();
    let ir = lower(&src);
    let rr = run(&ir, 2_000_000_000);
    assert!(matches!(rr.outcome, Outcome::Done(_)), "{src}");
    let want = rr.output.clone();
    let e = if p.f64 { 8 } else { 4 };
    let mut c = Cover {
        programs: 1,
        ..Cover::default()
    };
    // The exact face: one chain a cell (the fold walks `k` in order).
    let ex = emission(&ir, EmitOpts::exact(), &UNSPLIT);
    let dev = ex.device.as_deref().unwrap_or("").to_string();
    assert!(grouped(&dev).is_empty(), "exact: no groups\n{src}");
    let (got, _) = emu::build_emulated(clang, &ex.text, &dev).run(&MODES[0]);
    assert_eq!(got, want, "exact\n{src}");
    // The default face: the ordered kernel (split rungs off) on both arms,
    // and the rules as they ship.
    for (arm, off) in [
        ("on", &UNSPLIT[..]),
        ("off", &[UNSPLIT[0], UNSPLIT[1], UNSPLIT[2], "k-groups"][..]),
        ("shipped", &[][..]),
    ] {
        let em = emission(&ir, EmitOpts::default(), off);
        let dev = em.device.as_deref().unwrap_or("").to_string();
        let kgs = intents(&dev, e, &src);
        match arm {
            "off" => assert!(kgs.is_empty(), "OFF: no groups\n{src}"),
            "shipped" => c.shipped += u64::from(!kgs.is_empty()),
            _ => {
                let took = !kgs.is_empty();
                c.whole += u64::from(took && !p.looped);
                c.retained += u64::from(took && p.looped);
                c.few += u64::from(kgs.iter().any(|&g| g <= 4));
                c.many += u64::from(kgs.iter().any(|&g| g >= 8));
                c.across += u64::from(took && p.across);
                c.epilogue += u64::from(took && p.epi > 0);
                c.wide += u64::from(took && p.f64);
                c.seeded += u64::from(took && p.seed() > 0);
                c.declined += u64::from(!took && dev.contains(" kind=naive "));
            }
        }
        let built = emu::build_emulated(clang, &em.text, &dev);
        let modes: &[_] = match arm {
            "on" => &MODES,
            _ => &MODES[..1],
        };
        for mode in modes {
            let (got, _) = built.run(mode);
            // Integer laws: every order of every sum is exact, so the free
            // face's bits are the interpreter's on every arm.
            assert_eq!(got, want, "{arm} {mode:?}\n{src}");
        }
    }
    // A forced small count (`--geom=kg=`, the measurement knob): the price
    // takes 8-32 groups on nearly every generated site, so the short trees
    // (one or two levels) are checked at the counts they would take.
    let cells = p.rows * p.c;
    let row = if p.looped { p.c } else { cells };
    if let Some(g) = [4u64, 2]
        .into_iter()
        .find(|&g| p.k % g == 0 && row % (256 / g) == 0)
    {
        let mut opts = EmitOpts::default();
        mapal_backend_llvm::flags::apply(&mut opts, &format!("--geom=kg={g}")).expect("a flag");
        let em = emission(&ir, opts, &UNSPLIT);
        let dev = em.device.as_deref().unwrap_or("").to_string();
        let kgs = intents(&dev, e, &src);
        c.few += u64::from(kgs.iter().any(|&x| x <= 4));
        let (got, _) = emu::build_emulated(clang, &em.text, &dev).run(&MODES[1]);
        assert_eq!(got, want, "kg={g}\n{src}");
    }
    c
}

/// **64 generated under-filled GEMV programs** — whole sites of 1–4 rows ×
/// 8–256 lanes folding 2–512 steps (weights down or across their rows, an
/// epilogue in the body or as its own map, a seeded fold, `f32` / `f64`;
/// forced 2 or 4 groups where they divide) and the retained
/// row of decode-shaped loops: values as the interpreter on every arm and
/// face in every emulator mode, the k-groups kernel's intents, every
/// coverage counter non-zero.
#[test]
fn k_groups_on_generated_programs() {
    let Some(clang) = emu::clang() else {
        return;
    };
    // `MAPAL_KGROUP_SEED` (one byte) draws another set, `MAPAL_KGROUP_CASES`
    // more of it; the default is the deterministic 64.
    let env = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<u64>().ok());
    let mut runner = match env("MAPAL_KGROUP_SEED") {
        Some(b) => TestRunner::new_with_rng(
            Config::default(),
            TestRng::from_seed(RngAlgorithm::ChaCha, &[b as u8; 32]),
        ),
        None => TestRunner::deterministic(),
    };
    let progs: Vec<testgen::KGroupProg> = (0..env("MAPAL_KGROUP_CASES").unwrap_or(64))
        .map(|_| {
            testgen::kgroup_prog_strategy()
                .new_tree(&mut runner)
                .unwrap()
                .current()
        })
        .collect();
    let mut c = Cover::default();
    for k in testgen::par_check(&progs, |_, p| check(&clang, p)) {
        c += k;
    }
    eprintln!("k-groups generated: {c:?}");
    let all = [
        c.programs, c.whole, c.retained, c.shipped, c.few, c.many, c.across, c.epilogue, c.wide,
        c.seeded,
    ];
    assert!(all.iter().all(|&x| x > 0), "{c:?}");
}
