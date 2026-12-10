//! clock-order on the GPU walk: every launch of device work stays in its
//! clock bracket. A launch runs its members at one place — a `flow` unit at
//! its first member, a `horizontal` group and a `calls` chain at their last,
//! an epilogue chain at its site, a linear site table at its latest term —
//! so under the rung `clock-fence` no launch takes members of two clock
//! epochs ([`mapal_ir::CategoryIr::clock_epoch`]), and a clock read closes
//! the groups a sequence builds.
//!
//! Over the generated programs of `testgen::clock_calls_strategy` (inlined
//! helper chains between clock reads, warm-up and repeated calls, calls in
//! guard arms, loops reading the clock), emitted for the rtx-5080 with every
//! capable site on the device (`place` off, the emulator's arms): each launch
//! in `mapal_main`'s text sits after some number of `mapal_time_ms` calls —
//! its bracket — and every tag constant its kernel computes (through the
//! device functions it calls) must be one the program's text puts in that
//! bracket. The OFF arm (`--gpu-off=clock-fence`) fails it: a unit of the
//! inputs and the first bracket's call launches before `t0`.
//!
//! The native parallel walk's holds, releases, packs, pinned arms and arm
//! traps: `clock_order/native.rs`.

use std::collections::{BTreeMap, BTreeSet};

use mapal_backend_llvm::{EmitOpts, GpuArms, emit_detailed};
use mapal_ir::CategoryIr;
use proptest::strategy::{Strategy, ValueTree};
use proptest::test_runner::{Config, RngAlgorithm, TestRng, TestRunner};

#[path = "../../../mapal-rewrite/tests/testgen/mod.rs"]
mod testgen;

#[allow(dead_code)]
#[path = "../../../mapal-rewrite/tests/clock_order/plan.rs"]
mod plan;

#[allow(dead_code)]
mod emu;

#[path = "clock_order/native.rs"]
mod native;

fn lower(src: &str, fence: bool) -> CategoryIr {
    let po = mapal_syntax::parse(src);
    assert!(
        po.diagnostics.is_empty(),
        "parse: {:?}\n{src}",
        po.diagnostics
    );
    let ir = mapal_lower::lower(src, &po.program).unwrap_or_else(|d| panic!("lower: {d:?}\n{src}"));
    let opts = mapal_rewrite::RewriteOpts { clock_fence: fence };
    mapal_rewrite::rewrite_opts(ir, opts).ir
}

/// The emulator's emission (`place` off: every capable site on the
/// device), `clock-fence` on or off, every grouping rung at its default —
/// or, `force`, every `horizontal` group and `calls` chain the bytes allow
/// (`--hz=force --calls=force`: the rtx-5080 prices few of them in).
fn emit(ir: &CategoryIr, fence: bool, force: bool) -> (String, String) {
    let mut gpu = GpuArms {
        hz_force: force,
        calls_force: force,
        ..GpuArms::default()
    };
    for r in ["place", "async", "pdl", "streams", "pinned"] {
        *gpu.off.rung(r).unwrap() = true;
    }
    *gpu.off.rung("clock-fence").unwrap() = !fence;
    let em = emit_detailed(
        ir,
        &EmitOpts {
            host: "generic",
            target: "rtx-5080",
            gpu,
            ..EmitOpts::default()
        },
    )
    .expect("emits");
    (em.text, em.device.unwrap_or_default())
}

/// Per device function, the `f32` constants it and its callees hold.
fn device_consts(dev: &str) -> BTreeMap<String, BTreeSet<String>> {
    let mut own: BTreeMap<String, (BTreeSet<String>, BTreeSet<String>)> = BTreeMap::new();
    let mut cur: Option<String> = None;
    for line in dev.lines() {
        if line.starts_with("define ") {
            let name = line
                .split('@')
                .nth(1)
                .and_then(|r| r.split('(').next())
                .unwrap_or("")
                .to_string();
            own.entry(name.clone()).or_default();
            cur = Some(name);
            continue;
        }
        if line == "}" {
            cur = None;
            continue;
        }
        let Some(f) = &cur else {
            continue;
        };
        let e = own.get_mut(f).expect("entry");
        for w in line.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '.')) {
            if w.len() == 18 && w.starts_with("0x") {
                e.0.insert(w.to_string());
            }
        }
        for part in line.split('@').skip(1) {
            if let Some(name) = part.split('(').next() {
                e.1.insert(name.to_string());
            }
        }
    }
    let mut out = BTreeMap::new();
    for f in own.keys() {
        let (mut seen, mut stack, mut consts) = (BTreeSet::new(), vec![f.clone()], BTreeSet::new());
        while let Some(g) = stack.pop() {
            if !seen.insert(g.clone()) {
                continue;
            }
            if let Some((c, calls)) = own.get(&g) {
                consts.extend(c.iter().cloned());
                stack.extend(calls.iter().cloned());
            }
        }
        out.insert(f.clone(), consts);
    }
    out
}

/// The host functions that read the clock: a `@mapal_time_ms` call of
/// their own or a call of one that does (a helper kept as a call).
fn clock_fns(host: &str) -> BTreeSet<String> {
    let mut calls: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut cur: Option<String> = None;
    for line in host.lines() {
        if let Some(rest) = line.strip_prefix("define ") {
            let name = rest
                .split('@')
                .nth(1)
                .and_then(|r| r.split('(').next())
                .unwrap_or("")
                .to_string();
            calls.entry(name.clone()).or_default();
            cur = Some(name);
            continue;
        }
        if line == "}" {
            cur = None;
            continue;
        }
        if let Some(f) = &cur
            && line.contains("call ")
        {
            for part in line.split('@').skip(1) {
                if let Some(g) = part.split('(').next() {
                    calls.get_mut(f).expect("entry").insert(g.to_string());
                }
            }
        }
    }
    let mut reads: BTreeSet<String> = BTreeSet::new();
    loop {
        let more: Vec<String> = calls
            .iter()
            .filter(|(f, gs)| {
                !reads.contains(*f) && gs.iter().any(|g| g == "mapal_time_ms" || reads.contains(g))
            })
            .map(|(f, _)| f.clone())
            .collect();
        if more.is_empty() {
            return reads;
        }
        reads.extend(more);
    }
}

/// Whether `line` reads the clock: a `@mapal_time_ms` call, or a call of a
/// host function that reads it (`clocks`).
fn reads_clock(line: &str, clocks: &BTreeSet<String>) -> bool {
    line.contains("@mapal_time_ms(")
        || line.contains("call ")
            && line
                .split('@')
                .skip(1)
                .filter_map(|p| p.split('(').next())
                .any(|g| clocks.contains(g))
}

/// `mapal_main`'s launches: the bracket (clock reads before it in the
/// text: a call of a helper that reads the clock is one) and the kernel id
/// of each.
fn launches(host: &str) -> Vec<(u32, u64)> {
    let start = host
        .find("define internal void @mapal_main(")
        .expect("mapal_main");
    let end = start + host[start..].find("\n}\n").expect("end") + 3;
    let clocks = clock_fns(host);
    let mut out = Vec::new();
    let mut reads = 0u32;
    for line in host[start..end].lines() {
        if reads_clock(line, &clocks) {
            reads += 1;
            continue;
        }
        let Some(at) = line.find("@mapal_gpu_") else {
            continue;
        };
        let Some(arg) = line[at..].split("(i64 ").nth(1) else {
            continue;
        };
        let id: String = arg
            .chars()
            .take_while(|c| *c == '-' || c.is_ascii_digit())
            .collect();
        if let Ok(id) = id.parse::<i64>() {
            out.push((reads, id as u64));
        }
    }
    out
}

/// What one program showed on both arms (shipped, forced): launches
/// checked, those with a tag, tags, parallel host walks (not checked here)
/// and `calls` chains formed.
fn check(p: &testgen::ClockProg, fence: bool, name: &str) -> [usize; 5] {
    let src = mapal_syntax::format_source(&p.src()).expect("formats");
    let ir = lower(&src, fence);
    let mut seen = [0usize; 5];
    for force in [false, true] {
        let (host, dev) = emit(&ir, fence, force);
        let s = check_text(p, &src, &host, &dev, &format!("{name}/force={force}"));
        for (a, b) in seen.iter_mut().zip(s) {
            *a += b;
        }
    }
    seen
}

fn check_text(p: &testgen::ClockProg, src: &str, host: &str, dev: &str, name: &str) -> [usize; 5] {
    // A parallel host walk (no device work left: every site in a guard
    // arm, on the host) is `path_plan`'s, which the rewrite's test checks.
    if host.contains("@mapal_par_") {
        assert!(
            !host.contains("call void @mapal_gpu_"),
            "{name}: device launches in a parallel host walk"
        );
        return [0, 0, 0, 1, 0];
    }
    let formed: usize = host
        .lines()
        .filter_map(|l| l.trim().strip_prefix("; mapal.calls.host "))
        .filter_map(|l| {
            l.split_whitespace()
                .find_map(|f| f.strip_prefix("formed="))
                .and_then(|v| v.parse::<usize>().ok())
        })
        .sum();
    let want = p.tag_epochs();
    let hex = |t: f32| format!("0x{:016X}", f64::from(t).to_bits());
    let consts = device_consts(dev);
    let kernel = |id: u64| {
        let suffix = format!("_{id:016x}");
        consts
            .iter()
            .find(|(k, _)| k.ends_with(&suffix))
            .map(|(_, c)| c)
    };
    let mut seen = [0, 0, 0, 0, formed];
    for (bracket, id) in launches(host) {
        let Some(cs) = kernel(id) else {
            continue;
        };
        seen[0] += 1;
        let mut tagged = false;
        for (t, e) in &want {
            if !cs.contains(&hex(*t)) {
                continue;
            }
            tagged = true;
            seen[2] += 1;
            let ok: Vec<u32> = want
                .iter()
                .filter(|(u, _)| u == t)
                .map(|(_, e)| e.abs)
                .collect();
            assert!(
                ok.contains(&bracket),
                "{name}: a launch after {bracket} clock reads computes tag {t} (epoch {}, \
                 brackets {ok:?})\n{src}",
                e.abs
            );
        }
        seen[1] += usize::from(tagged);
    }
    seen
}

/// The generated programs: `MAPAL_CLOCK_CASES` of them (default 96),
/// `MAPAL_CLOCK_SEED` (one byte) another set than the deterministic one.
fn programs() -> Vec<testgen::ClockProg> {
    let n = std::env::var("MAPAL_CLOCK_CASES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(96);
    let mut runner = match std::env::var("MAPAL_CLOCK_SEED")
        .ok()
        .and_then(|v| v.parse::<u8>().ok())
    {
        Some(b) => TestRunner::new_with_rng(
            Config::default(),
            TestRng::from_seed(RngAlgorithm::ChaCha, &[b; 32]),
        ),
        None => TestRunner::deterministic(),
    };
    let strat = testgen::clock_calls_strategy();
    (0..n)
        .map(|_| strat.new_tree(&mut runner).unwrap().current())
        .collect()
}

#[test]
fn generated_launches_keep_their_bracket() {
    let progs = programs();
    let [launched, tagged, tags, parallel, chains] =
        testgen::par_count(&progs, |i, p| check(p, true, &format!("clock{i}")));
    eprintln!(
        "clock-order gpu: {} programs x 2 arms, {launched} launches of known kernels, {tagged} \
         computing tagged work ({tags} tags checked), {chains} calls chains; {parallel} parallel \
         host walks without device work",
        progs.len()
    );
    assert!(tagged > 0 && tags > 0 && chains > 0, "device work reached");
}

/// The OFF arm groups across a read: the review's probe shape (`a` made
/// before `t0`, the call's map after it) is one `flow` unit launched before
/// `t0` — the check above catches it.
#[test]
fn the_off_arm_launches_across_a_read() {
    let p = testgen::ClockProg {
        n: 64,
        stmts: vec![
            testgen::ClockStmt::Clock,
            testgen::ClockStmt::Call(testgen::ClockCall {
                nest: 0,
                forms: [0; 3],
                clocks: [false; 3],
                below: false,
                reads_last: false,
            }),
            testgen::ClockStmt::Clock,
        ],
        law: [1, 2, 3, 4],
    };
    assert!(check(&p, true, "probe")[1] > 0);
    let off = std::panic::catch_unwind(|| check(&p, false, "probe-off"));
    assert!(
        off.is_err(),
        "the OFF arm keeps the bracket: no longer a fence to test"
    );
}

/// Pure constant-offset views of a pre-clock `Read` record (e.g. `model.w`,
/// `model.layers[1]` projected inside an inlined callee after `() -> time`)
/// upload immediately after `mapal_read` (before `mapal_time_ms`) via GEP
/// without a host `memcpy`, while the callee's compute kernel stays inside its
/// clock bracket; a `Pair`-built array literal uploads once when complete.
#[test]
fn read_record_views_upload_before_clock_and_pair_literal_uploads_once() {
    let src = r#"
type Layer {
    v: [f32; 4096],
}

type Weights {
    w: [f32; 4096],
    layers: [Layer; 2],
}

fn forward(x: [f32; 4096], m: Weights) -> [f32; 4096] {
    [1.0, 2.0, 3.0, 4.0] -> coef;
    m.layers[1] -> lay;
    64 -> iota -> ks;
    4096 -> iota -> map {
        c ->
        c / 64 -> r;
        c % 64 -> col;
        (0.0, ks) -> fold {
            s, k -> s + x[r * 64 + k] * m.w[k * 64 + col]
        } -> p;
        p + lay.v[c] * coef[c % 4]
    } -> ret;
}

fn main() {
    "weights.bin" -> read -> m: Weights;
    () -> time -> t0;
    4096 -> iota -> map {
        i -> i -> widen<f32>
    } -> x;
    (x, m) -> forward -> y;
    () -> time -> t1;
    y[0] -> print;
    t1 - t0 -> println;
}
"#;
    let ir = lower(src, true);
    let (host, _dev) = emit(&ir, true, false);
    let mut bracket = 0usize;
    let mut weight_h2d_before_t0 = 0usize;
    let mut weight_h2d_after_t0 = 0usize;
    let mut coef_h2d = 0usize;
    let mut launches_in_b1 = 0usize;
    for line in host.lines() {
        let s = line.trim();
        if s.contains("call double @mapal_time_ms()") {
            bracket += 1;
        } else if s.contains("call void @mapal_gpu_h2d(") {
            if s.contains(", i64 16384)") {
                if bracket == 0 {
                    weight_h2d_before_t0 += 1;
                } else {
                    weight_h2d_after_t0 += 1;
                }
            } else if s.contains(", i64 16)") {
                coef_h2d += 1;
            }
        } else if (s.contains("call void @mapal_gpu_launch")
            || s.contains("call void @mapal_gpu_site("))
            && bracket == 1
        {
            launches_in_b1 += 1;
        }
    }
    assert_eq!(
        weight_h2d_before_t0, 2,
        "both weight views upload before t0 (after={weight_h2d_after_t0}, coef={coef_h2d}, launches={launches_in_b1}):\n{host}"
    );
    assert_eq!(
        weight_h2d_after_t0, 0,
        "no weight upload inside timed window"
    );
    assert_eq!(coef_h2d, 1, "4-element literal uploads once, not 4 times");
    assert!(launches_in_b1 >= 1, "compute stays inside [t0, t1]");
    assert!(
        !host.contains("call void @llvm.memcpy"),
        "Proj of immutable Read struct must not memcpy:\n{host}"
    );
}
