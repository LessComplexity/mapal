//! half-precision (ADR-0043): `bf16` / `f16` storage on the host and the
//! device. The conversions are the oracle's bits on every face (the host's
//! integer sequence for `bf16` and `fptrunc` for `f16`, the device's
//! `cvt.rn`); a sum of products over a narrow operand is a device tile site
//! (`tile_plan_narrow`) whose kernel loads the 2-byte format and widens it;
//! generated programs print the interpreter's bytes on the exact face (host,
//! emulated device in every emulator mode) and stay within ADR-0040 D2 /
//! ADR-0043 D3 on the default face — built as the base host compiles it and
//! as a target with an FMA unit does (`emu::fused_flags`: the device's
//! `fma.rn`, AArch64's `fmadd`), where a product that overflows when rounded
//! alone stays exact in its fused step; a non-finite value by its composed
//! bound's `past` (`run_bound`).

use mapal_backend_llvm::{Emission, EmitOpts, GpuArms, emit_detailed};
use mapal_interp::{Outcome, run, run_bound};
use mapal_ir::{CategoryIr, FaceValues, NarrowFloat, Operation, face_admits};
use proptest::strategy::{Strategy, ValueTree};
use proptest::test_runner::TestRunner;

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

/// The emission on `target` at `base`'s face, the rungs `off` off; the
/// emulator's rungs off and `place` off, so every capable map is a device
/// cell (the `exp.rs` harness).
fn emission(ir: &CategoryIr, target: &'static str, base: EmitOpts, off: &[&str]) -> Emission {
    emission_on(ir, target, base, off, &[])
}

/// [`emission`] with the rungs `on` forced on.
fn emission_on(
    ir: &CategoryIr,
    target: &'static str,
    base: EmitOpts,
    off: &[&str],
    on: &[&str],
) -> Emission {
    let mut gpu = GpuArms::default();
    for r in on {
        *gpu.on.rung(r).expect("rung") = true;
    }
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
    .filter(|r| !on.contains(r))
    {
        *gpu.off.rung(r).expect("rung") = true;
    }
    let opts = EmitOpts {
        host: "generic",
        target,
        gpu,
        ..base
    };
    emit_detailed(ir, &opts).expect("emits")
}

/// [`mapal_ir::face_admits`] on printed text: a printed value `a` of the
/// default face against the exact face's `b`, the bound a relative `tol` of
/// the exact value (the gate's proxy of D2's `γ·M`), `past` the value's
/// composed bound's (`run_bound`): where a deviation reaching it may decide
/// an overflow (a fused step, a free order, a deviating operand at the
/// range's end), the values its realizations may take — else a non-finite
/// exact value is the same special value on every face (an operand read as
/// is, an overflow no deviation reaches).
fn admits(a: &str, b: &str, tol: f64, past: Option<&FaceValues>) -> bool {
    a == b
        || match (a.parse::<f64>(), b.parse::<f64>()) {
            (Ok(x), Ok(y)) => face_admits(x, y, tol * y.abs().max(1e-30), past),
            _ => false,
        }
}

/// Threads one at a time in thread order, one block at a time: the same
/// order every run (a base and a fused build compared value by value).
const SERIAL: [(&str, &str); 2] = [("MAPAL_EMU_SERIAL", "1"), ("MAPAL_EMU_GRID", "1")];

const MODES: [[(&str, &str); 2]; 4] = [
    [("MAPAL_EMU_SERIAL", "0"), ("MAPAL_EMU_GRID", "3")],
    [("MAPAL_EMU_SERIAL", "1"), ("MAPAL_EMU_GRID", "3")],
    [("MAPAL_EMU_SERIAL", "2"), ("MAPAL_EMU_GRID", "2")],
    [("MAPAL_EMU_REVERSE", "1"), ("MAPAL_EMU_GRID", "1")],
];

const GEMV: &str = "fn main() {
    64 -> iota -> tk;
    6144 -> iota -> tw;
    96 -> iota -> tn;
    tk -> map { e -> (e * 7 + 3) % 31 - 15 -> widen<f32> -> v; v / 29.0 } -> x;
    tw -> map { e -> (e % 103 * 11 + 57) % 103 - 51 -> widen<f32> -> v; v / 1856.0 -> to<bf16> } -> w;
    96 -> iota -> tb;
    tb -> map { e -> e -> widen<f32> -> v; v * 1000.5 -> to<f16> } -> h;
    tw -> map { e -> (e % 97 * 5 + 3) % 97 - 48 -> widen<f32> -> v; v / 1856.0 } -> g;
    tn -> map { j -> (0.0, tk) -> fold { acc, k -> w[k * 96 + j] -> widen<f32> -> b; acc + x[k] * b } -> s; h[j] -> widen<f32> -> hv; s + hv } -> y;
    tn -> map { j -> (0.0, tk) -> fold { acc, k -> acc + x[k] * g[k * 96 + j] } } -> f;
    y[0] -> println;
    y[95] -> println;
    f[3] -> println;
}
";

/// D8: `tile_plan_narrow` holds the sum of products over the narrow
/// operand (with its epilogue), its read carries the format, the f32 sum of
/// products is in `tile_plan` and not there; `precision_plan` records each
/// rounding's form and the narrow site's bound (the f32 site's).
#[test]
fn narrow_sites_and_roundings_are_facts() {
    let src = GEMV.replace(" -> s; h[j] -> widen<f32> -> hv; s + hv", "");
    let ir = lower(&src);
    let f = ir.entry();
    let narrow = ir.tile_plan_narrow(f);
    let strict = ir.tile_plan(f);
    assert_eq!(narrow.sites.len(), 1, "{src}");
    assert_eq!(strict.sites.len(), 1);
    let (m, s) = narrow.sites.iter().next().unwrap();
    assert!(!strict.sites.contains_key(m), "disjoint plans");
    assert_eq!(s.b.narrow, Some(NarrowFloat::Bf16));
    assert_eq!(s.a.narrow, None);
    assert_eq!((s.rows, s.c, s.k), (1, 96, 64));
    assert_eq!(s.b.elem_bytes(&s.elem), 2);
    let pp = ir.precision_plan(f);
    let roundings: Vec<_> = ir
        .funcs()
        .flat_map(|(g, _)| ir.precision_plan(g).narrow.into_iter().map(|(_, n)| n))
        .collect();
    assert_eq!(roundings.len(), 2, "to<bf16> and to<f16>");
    assert!(roundings.iter().any(|n| n.u == 2f64.powi(-8)));
    assert!(
        roundings
            .iter()
            .any(|n| n.u == 2f64.powi(-11) && n.max == 65504.0)
    );
    assert_eq!(
        pp.bound.get(m).copied(),
        Some(mapal_ir::gamma(65, 2f64.powi(-24)))
    );
    // With its epilogue (`+ h[j]`), still a narrow site — carrying the post.
    let ir = lower(GEMV);
    let narrow = ir.tile_plan_narrow(ir.entry());
    assert_eq!(narrow.sites.len(), 1);
    assert!(narrow.sites.iter().next().unwrap().1.post.is_some());
    assert!(ir.funcs().any(|(_, d)| {
        d.morphisms
            .iter()
            .any(|&m| ir.morphism(m).unwrap().op == Operation::Narrow)
    }));
}

/// D5 / D6 / D8 intents: the host defines `to<bf16>` as the integer
/// sequence and `to<f16>` as `fptrunc`; the device both as `fptrunc`
/// (`cvt.rn`); the narrow site's kernel loads `bfloat` and widens it (one
/// thread a cell), its pointer an allocation's — aligned as the kernel's
/// other operands (regressions: `align 2` kept the bf16 KV cache's scores
/// kernel to 2-byte loads); `--gpu-off=narrow-tile`: no tile kernel reads
/// the format.
#[test]
fn realization_per_side() {
    let ir = lower(GEMV);
    let on = emission(&ir, "rtx-5080", EmitOpts::default(), &[]);
    let host = &on.text;
    let bf = "define internal bfloat @mapal.to_bf16(float %x)";
    let hf = "define internal half @mapal.to_f16(float %x)";
    let body = |t: &str, d: &str| -> String {
        t.split(d)
            .nth(1)
            .unwrap_or_else(|| panic!("{d} missing"))
            .split("\n}\n")
            .next()
            .unwrap()
            .to_string()
    };
    let dev = on.device.as_deref().expect("device");
    if host.contains("@mapal.to_bf16(") {
        assert!(body(host, bf).contains("add i32 %b, %k") && !body(host, bf).contains("fptrunc"));
    }
    assert!(body(dev, bf).contains("fptrunc float %x to bfloat"));
    assert!(body(dev, hf).contains("fptrunc float %x to half"));
    let tile = dev
        .split("define ptx_kernel void @mapal_tile_")
        .skip(1)
        .find(|k| k.contains("load bfloat"))
        .expect("a tile kernel loads the narrow operand");
    assert!(tile.contains("fpext bfloat"), "{tile}");
    let align = |p: &str| {
        let head = tile.lines().next().unwrap_or("");
        let i = head
            .find(&format!(" {p},"))
            .or_else(|| head.find(&format!(" {p})")));
        i.and_then(|i| head[..i].rsplit(" align ").next().map(str::to_string))
    };
    assert!(
        align("%b").is_some() && align("%b") == align("%a"),
        "{tile}"
    );
    let off = emission(&ir, "rtx-5080", EmitOpts::default(), &["narrow-tile"]);
    let dev_off = off.device.as_deref().unwrap_or("");
    let sites = |d: &str| d.lines().filter(|l| l.starts_with("; mapal.site ")).count();
    assert_eq!(sites(dev), 2, "the narrow and the f32 site");
    assert_eq!(
        sites(dev_off),
        1,
        "OFF: the f32 site alone; the narrow map a cell"
    );
    assert!(dev_off.contains("kind=cell"));
    // The PTX carries the conversions (where llc is installed).
    if let Ok(o) = std::process::Command::new("llc")
        .args(["-O3", "-mcpu=sm_120", "-o", "-"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .and_then(|mut c| {
            use std::io::Write;
            c.stdin.take().unwrap().write_all(dev.as_bytes())?;
            c.wait_with_output()
        })
        && o.status.success()
    {
        let ptx = String::from_utf8_lossy(&o.stdout);
        for i in [
            "cvt.rn.bf16.f32",
            "cvt.rn.f16.f32",
            "cvt.f32.bf16",
            "ld.global.nc.b16",
        ] {
            assert!(ptx.contains(i), "no {i} in the PTX");
        }
    }
}

/// One generated program's checks; the coverage counters it adds.
#[derive(Default, Clone, Copy, Debug)]
struct Cover {
    programs: u64,
    f16: u64,
    bf16: u64,
    narrow_sites: u64,
    both: u64,
    strided: u64,
    post: u64,
    device_narrow_tile: u64,
    device_narrow_staged: u64,
    device_narrow_streamed: u64,
    device_narrow_cell: u64,
    inf: u64,
    nan: u64,
    subnormal: u64,
    guard: u64,
    looped: u64,
    /// A non-finite exact value the fused build prints otherwise than the
    /// base build (a product past the range kept exact by its fused step).
    fused_overflow: u64,
    /// A non-finite exact value some default-face build prints finite (a
    /// fused step keeping every partial inside the range): admitted by its
    /// values past the range, not by the exact face's special value.
    finite_past: u64,
    /// A non-finite exact value no deviation decides (not `past`): the gate
    /// demands that special value itself.
    special_fixed: u64,
    /// A non-finite exact value past the range: any non-finite value.
    special_past: u64,
}

impl std::ops::AddAssign for Cover {
    fn add_assign(&mut self, o: Cover) {
        self.programs += o.programs;
        self.f16 += o.f16;
        self.bf16 += o.bf16;
        self.narrow_sites += o.narrow_sites;
        self.both += o.both;
        self.strided += o.strided;
        self.post += o.post;
        self.device_narrow_tile += o.device_narrow_tile;
        self.device_narrow_staged += o.device_narrow_staged;
        self.device_narrow_streamed += o.device_narrow_streamed;
        self.device_narrow_cell += o.device_narrow_cell;
        self.inf += o.inf;
        self.nan += o.nan;
        self.subnormal += o.subnormal;
        self.guard += o.guard;
        self.looped += o.looped;
        self.fused_overflow += o.fused_overflow;
        self.finite_past += o.finite_past;
        self.special_fixed += o.special_fixed;
        self.special_past += o.special_past;
    }
}

fn check_narrow(clang: &str, p: &testgen::NarrowProg) -> Cover {
    let (src, tight) = testgen::narrow_src(p);
    let ir = lower(&src);
    let (rr, bounds) = run_bound(&ir, 2_000_000_000);
    assert!(matches!(rr.outcome, Outcome::Done(_)), "{src}");
    let want = rr.output.clone();
    assert_eq!(bounds.len(), want.lines().count(), "a bound a line\n{src}");
    // Exact face: the interpreter's bytes on the host and the emulated device
    // in every emulator mode.
    let host = emission(&ir, "generic", EmitOpts::exact(), &[]);
    let got = emu::run_emulated(clang, &host.text, host.device.as_deref().unwrap_or(""));
    assert_eq!(got, want, "exact host\n{src}");
    let ex = emission(&ir, "rtx-5080", EmitOpts::exact(), &[]);
    let dev = ex.device.as_deref().unwrap_or("");
    let built = emu::build_emulated(clang, &ex.text, dev);
    for mode in MODES {
        let (got, _) = built.run(&mode);
        assert_eq!(got, want, "exact device {mode:?}\n{src}");
    }
    // tensor-cores `narrow-async`: the `cp.async` pipeline forced on — a
    // narrow `b` panel streamed in its format, widened per fragment — keeps
    // each cell's order: the interpreter's bytes in every mode.
    let st = emission_on(&ir, "rtx-5080", EmitOpts::exact(), &[], &["async"]);
    let dev_st = st.device.as_deref().unwrap_or("").to_string();
    let streamed = dev_st
        .split("define ptx_kernel void @mapal_tile_")
        .skip(1)
        .filter(|k| k.contains("cp.async.ca.shared.global.8") && k.contains("fpext <"))
        .count() as u64;
    let built = emu::build_emulated(clang, &st.text, &dev_st);
    for mode in MODES {
        let (got, _) = built.run(&mode);
        assert_eq!(got, want, "exact device, async forced {mode:?}\n{src}");
    }
    // Default face: the f32 sums within D2 (a relative 1e-4 at these k), the
    // values through a rounding within D3's flips (4 ulps of the format
    // after the loop's three roundings and the update's); a non-finite exact
    // value by its composed bound's `past` (`face_admits`: past the range any
    // non-finite value — the realization's overflow —, else itself).
    let ulp = if p.f16 { 2f64.powi(-10) } else { 2f64.powi(-7) };
    let finite_past = std::cell::Cell::new(0u64);
    let check_default = |got: &str, what: &str| {
        let (g, w): (Vec<&str>, Vec<&str>) = (got.lines().collect(), want.lines().collect());
        assert_eq!(g.len(), w.len(), "{what}\n{src}");
        for (i, (a, b)) in g.iter().zip(&w).enumerate() {
            let finite = |t: &str| t.parse::<f64>().is_ok_and(f64::is_finite);
            if finite(a) && !finite(b) {
                finite_past.set(1);
            }
            let tol = if i < tight { 1e-4 } else { 5.0 * ulp };
            assert!(
                admits(a, b, tol, bounds[i].past.as_ref()),
                "{what} line {i}: {a} vs {b} (composed {:e}, past {:?})\n{src}",
                bounds[i].total,
                bounds[i].past.map(|v| v.token())
            );
        }
    };
    // A special value no deviation decides is the gate's to demand: `NaN`
    // or the other infinity in its place fails (a default-face path that
    // turns an overflow's infinity into `NaN`, or flips its sign, is caught);
    // past the range, a value its realizations may not take fails too.
    let special: Vec<(usize, f64)> = want
        .lines()
        .enumerate()
        .filter_map(|(i, w)| {
            w.parse::<f64>()
                .ok()
                .filter(|x| !x.is_finite())
                .map(|x| (i, x))
        })
        .collect();
    for &(i, x) in &special {
        for m in [f64::NAN, -x, f64::INFINITY, f64::NEG_INFINITY] {
            let fixed = !m.is_nan() && m == x || m.is_nan() && x.is_nan();
            let reached = bounds[i].past.is_some_and(|v| v.has(m));
            assert_eq!(
                fixed || reached,
                admits(
                    &format!("{m}"),
                    &format!("{x}"),
                    1e-4,
                    bounds[i].past.as_ref()
                ),
                "line {i}: {m} for {x}"
            );
        }
    }
    let on = emission(&ir, "rtx-5080", EmitOpts::default(), &[]);
    let dev_on = on.device.as_deref().unwrap_or("").to_string();
    let built = emu::build_emulated(clang, &on.text, &dev_on);
    for mode in MODES {
        let (got, _) = built.run(&mode);
        check_default(&got, &format!("default device {mode:?}"));
    }
    let off = emission(&ir, "rtx-5080", EmitOpts::default(), &["narrow-tile"]);
    let built_off = emu::build_emulated(clang, &off.text, off.device.as_deref().unwrap_or(""));
    let (got, _) = built_off.run(&[]);
    check_default(&got, "default device narrow-tile OFF");
    // Both arms built as a target with an FMA unit compiles them, where that
    // differs from the base build (`emu::fused_rebuild`, probed: x86-64
    // `-mfma`; AArch64's base build already fuses — its arms above are the
    // fused ones —, and so does `MAPAL_EMU_FUSED=1`'s). The nightly macOS
    // arm64 failure, reproduced on x86-64: a column over a `−inf` weight
    // whose finite products overflow to `+inf` when rounded alone — the
    // exact face's `NaN` — and stay exact fused: `−inf`. Covered where a
    // non-finite exact value prints otherwise fused than in the base build,
    // both run in one fixed order (not explicit `llvm.fma` calls or a split
    // order the base build has too).
    let mut fused_overflow = 0;
    if let Some(flags) = emu::fused_rebuild(clang) {
        for (e, base, what) in [
            (&on, &built, "fused default device"),
            (&off, &built_off, "fused narrow-tile OFF"),
        ] {
            let fused =
                emu::build_emulated_with(clang, &e.text, e.device.as_deref().unwrap_or(""), flags);
            let (got, _) = fused.run(&MODES[0]);
            check_default(&got, what);
            let (f, b) = (fused.run(&SERIAL).0, base.run(&SERIAL).0);
            check_default(&f, what);
            let (f, b): (Vec<&str>, Vec<&str>) = (f.lines().collect(), b.lines().collect());
            fused_overflow |= u64::from(special.iter().any(|&(i, _)| f[i] != b[i]));
        }
    }
    let sites = ir.tile_plan_narrow(ir.entry());
    let tile_kernels = dev_on
        .split("define ptx_kernel void @mapal_tile_")
        .skip(1)
        .filter(|k| k.contains("%kloop") && (k.contains("load bfloat") || k.contains("load half")))
        .count() as u64;
    // The register-staged tile over a narrow operand (its panel widened as it
    // is copied): a plan line of kind `tile` naming the format.
    let staged = dev_on
        .lines()
        .filter(|l| {
            l.starts_with("; mapal.plan ") && l.contains(" kind=tile ") && l.contains(" narrow=")
        })
        .count() as u64;
    let cell_kernels = dev_on
        .split("define ")
        .filter(|d| d.contains("store bfloat") || d.contains("store half"))
        .count() as u64;
    Cover {
        programs: 1,
        f16: u64::from(p.f16),
        bf16: u64::from(!p.f16),
        narrow_sites: sites.sites.len() as u64,
        both: u64::from(
            sites
                .sites
                .iter()
                .any(|(_, s)| s.a.narrow.is_some() && s.b.narrow.is_some()),
        ),
        strided: u64::from(
            sites
                .sites
                .iter()
                .any(|(_, s)| s.b.clane > 1 || s.a.clane > 1),
        ),
        post: u64::from(sites.sites.iter().any(|(_, s)| s.post.is_some())),
        device_narrow_tile: u64::from(tile_kernels > 0),
        device_narrow_staged: u64::from(staged > 0),
        device_narrow_streamed: u64::from(streamed > 0),
        device_narrow_cell: u64::from(cell_kernels > 0),
        inf: u64::from(want.contains("inf")),
        nan: u64::from(want.contains("NaN")),
        subnormal: u64::from(p.scale == 3),
        guard: u64::from(p.guard),
        looped: u64::from(p.looped),
        fused_overflow,
        finite_past: finite_past.get(),
        special_fixed: u64::from(special.iter().any(|(i, _)| bounds[*i].past.is_none())),
        special_past: u64::from(special.iter().any(|(i, _)| bounds[*i].past.is_some())),
    }
}

/// 64 generated programs: exact face bytes (host; emulated device under
/// every emulator mode), default face within the bounds (every mode), the
/// OFF arm too, both built fused where that differs from the base build;
/// every coverage counter non-zero (non-finite exact values both past the
/// range and fixed). How many print a non-finite value otherwise fused than
/// in the base build is reported, not required (one program in 64 at this
/// seed: [`generated_overflow_under_contraction`] covers it).
#[test]
fn generated_programs_exact_bytes_and_default_bounds() {
    let Some(clang) = emu::clang() else {
        return;
    };
    let mut runner = TestRunner::deterministic();
    let progs: Vec<testgen::NarrowProg> = (0..64)
        .map(|_| {
            testgen::narrow_prog_strategy()
                .new_tree(&mut runner)
                .unwrap()
                .current()
        })
        .collect();
    let covers = testgen::par_check(&progs, |_, p| check_narrow(&clang, p));
    let mut c = Cover::default();
    for k in covers {
        c += k;
    }
    eprintln!("narrow generated: {c:?}");
    let all = [
        c.programs,
        c.f16,
        c.bf16,
        c.narrow_sites,
        c.both,
        c.strided,
        c.post,
        c.device_narrow_tile,
        c.device_narrow_staged,
        c.device_narrow_streamed,
        c.device_narrow_cell,
        c.inf,
        c.nan,
        c.subnormal,
        c.guard,
        c.looped,
        c.special_fixed,
        c.special_past,
    ];
    eprintln!(
        "narrow: {} of 64 print a non-finite value otherwise fused (fused rebuild {:?})",
        c.fused_overflow,
        emu::fused_rebuild(&clang)
    );
    assert!(all.iter().all(|&x| x > 0), "{c:?}");
}

/// Overflow under contraction on generated programs (x86-64 too): the
/// generator's shapes and laws with the `bf16` weights past `f32`'s largest
/// value (`scale` 2: columns mixing infinite weights with finite products
/// past the range), every check of [`check_narrow`] — both default-face arms
/// built fused where that differs from the base build, gated by
/// `face_admits` and the composed bound's `past` — and in some program a
/// non-finite exact value the fused build prints otherwise than the base.
#[test]
fn generated_overflow_under_contraction() {
    let Some(clang) = emu::clang() else {
        return;
    };
    let mut runner = TestRunner::deterministic();
    let progs: Vec<testgen::NarrowProg> = (0..16)
        .map(|_| {
            testgen::narrow_prog_strategy()
                .new_tree(&mut runner)
                .unwrap()
                .current()
        })
        .map(|p| testgen::NarrowProg {
            f16: false,
            scale: 2,
            ..p
        })
        .collect();
    let covers = testgen::par_check(&progs, |_, p| check_narrow(&clang, p));
    let (fused, nonfinite) = covers.iter().fold((0, 0), |(f, n), c| {
        (f + c.fused_overflow, n + u64::from(c.inf + c.nan > 0))
    });
    let (fixed, past) = covers.iter().fold((0, 0), |(f, p), c| {
        (f + c.special_fixed, p + c.special_past)
    });
    eprintln!(
        "overflow under contraction: {fused} fused otherwise than base, {nonfinite} non-finite \
         ({past} past the range, {fixed} fixed), of 16"
    );
    assert!(nonfinite > 0);
    assert!(fused > 0 || emu::fused_rebuild(&clang).is_none());
}

/// A fused step that avoids the exact face's overflow, on generated
/// programs (x86-64 too, the review's shape): every `bf16` weight finite
/// near the format's end (`scale` 4), the largest products past `f32`'s
/// range, of both signs — rounded alone an infinity (the exact face:
/// `±inf`, `NaN`), kept by a fused step whose partials stay inside the
/// range a finite value near the extended-range reference. Eight-term
/// columns (more terms carry the partials past the range on every face): a
/// program in seven has a printed column of that shape, so 48. Every check
/// of [`check_narrow`] (both arms fused where that differs from the base
/// build); where any build fuses, some program prints a finite value
/// against a non-finite exact one — admitted by its values past the range
/// (`Bound::past`), not refused.
#[test]
fn generated_fused_steps_avoid_the_overflow() {
    let Some(clang) = emu::clang() else {
        return;
    };
    let mut runner = TestRunner::deterministic();
    let progs: Vec<testgen::NarrowProg> = (0..48)
        .map(|_| {
            testgen::narrow_prog_strategy()
                .new_tree(&mut runner)
                .unwrap()
                .current()
        })
        .map(|p| testgen::NarrowProg {
            f16: false,
            scale: 4,
            k: 8,
            ..p
        })
        .collect();
    let covers = testgen::par_check(&progs, |_, p| check_narrow(&clang, p));
    let finite: u64 = covers.iter().map(|c| c.finite_past).sum();
    let past: u64 = covers.iter().map(|c| c.special_past).sum();
    let fuses = emu::fused_rebuild(&clang).is_some() || emu::base_fuses(&clang);
    eprintln!(
        "fused steps avoiding the overflow: {finite} of 48 print a finite value against a \
         non-finite exact one ({past} with values past the range; a build fuses: {fuses})"
    );
    assert!(past > 0);
    assert!(finite > 0 || !fuses);
}

/// tensor-cores `narrow-radix`: a decode step over a `bf16` KV cache
/// (`benches/algorithms/px_llm_dec_b2_l16_bf16kv`, the cache rows rounded
/// once as written): attention's scores and `P·V` read the cache through its
/// widening at the head digits — mixed-radix tile sites whose `b` is narrow
/// (`tile_plan_radix`, a `narrow=b:bf16 … radix=b` plan); the exact face is
/// the interpreter's bytes on the emulated device in every mode. OFF
/// (`--gpu-off=narrow-radix`): no such site.
#[test]
fn bf16_cache_attention_is_a_narrow_radix_site() {
    let src = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../benches/algorithms/px_llm_dec_b2_l16_bf16kv.mapal"
    ))
    .expect("the bf16-cache decode twin");
    let ir = lower(&src);
    let narrow_radix = ir
        .funcs()
        .flat_map(|(f, _)| ir.tile_plan_radix(f).into_iter().map(|(_, s)| s))
        .filter(|s| s.b.narrow == Some(NarrowFloat::Bf16) || s.a.narrow.is_some())
        .count();
    assert!(narrow_radix >= 2, "scores and P·V: {narrow_radix}");
    let lines = |e: &Emission| {
        e.device
            .as_deref()
            .unwrap_or("")
            .lines()
            .filter(|l| {
                l.starts_with("; mapal.plan ") && l.contains(" narrow=") && l.contains(" radix=")
            })
            .count()
    };
    let ex = emission(&ir, "rtx-5080", EmitOpts::exact(), &[]);
    assert!(lines(&ex) >= 2, "the narrow radix tiles");
    let off = emission(&ir, "rtx-5080", EmitOpts::exact(), &["narrow-radix"]);
    assert_eq!(lines(&off), 0, "OFF: per-cell maps");
    let Some(clang) = emu::clang() else {
        return;
    };
    let want = run(&ir, 4_000_000_000).output;
    let built = emu::build_emulated(&clang, &ex.text, ex.device.as_deref().unwrap_or(""));
    for mode in MODES {
        let (got, _) = built.run(&mode);
        assert_eq!(got, want, "exact device {mode:?}");
    }
}
