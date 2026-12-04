//! ADR-0053 step 4: statement guards in the GPU build. Device code never
//! acts (bodies, cells and sites are token-free), so an acting arm is host
//! code: a device-resident condition is read back before the branch, and a
//! device site an acting arm owns launches — and the host array only it
//! reads is uploaded — inside the arm's branch block, never before it (the
//! walk emits a gated arm's own work in its branch; placement reads no
//! other fact). Values and order against the interpreter, on the emulated
//! device; the same programs ran on the RTX 5080
//! (`benches/results/evidence/local-rtx-5080/effect-arms/backends.md`).

use super::*;
use mapal_backend_llvm::{Emission, EmitOpts, emit_detailed};
use testgen::ProbeEnd;

/// Two emulator modes: grid order forward, several blocks at once, and
/// reversed, one block at a time.
const EMU_MODES: [[(&str, &str); 2]; 2] = [
    [("MAPAL_EMU_SERIAL", "0"), ("MAPAL_EMU_GRID", "3")],
    [("MAPAL_EMU_REVERSE", "1"), ("MAPAL_EMU_GRID", "1")],
];

fn gpu_emission(ir: &CategoryIr) -> Emission {
    emit_detailed(
        ir,
        &EmitOpts {
            host: "generic",
            target: "rtx-5080",
            ..EmitOpts::exact()
        },
    )
    .expect("emits")
}

/// A 128×128×128 product decides the guard by one element read back
/// (`c[5]`, positive); the arm `cmp` picks holds a second product over `w`,
/// an array read from a file outside the guard that only the arm reads.
/// Integer-valued `f32` sums below 2²⁴: exact in every order.
fn site_arm(cmp: &str) -> String {
    let src = format!(
        "fn main() {{
16384 -> iota -> ta;
ta -> map {{
t -> (t * 7 + 13) % 101 - 50 -> widen<f32>
}} -> a;
\"w.bin\" -> read -> w: [f32; 16384];
128 -> iota -> krange;
ta -> map {{
t ->
t / 128 -> i;
t % 128 -> j;
(0.0, krange) -> fold {{
acc, k -> acc + a[i * 128 + k] * a[k * 128 + j]
}}
}} -> c;
\"before\" -> println;
(c[5] {cmp} 0.0) -> {{
-true-> {{
ta -> map {{
t ->
t / 128 -> i;
t % 128 -> j;
(0.0, krange) -> fold {{
acc, k -> acc + w[i * 128 + k] * a[k * 128 + j]
}}
}} -> d;
d[16383] -> println;
}}
-false-> {{
\"other\" -> println;
}}
}}
\"after\" -> println;
}}
"
    );
    mapal_syntax::format_source(&src).expect("formats")
}

/// `@mapal_main`'s lines.
fn main_lines(ll: &str) -> Vec<&str> {
    let head = "define internal void @mapal_main() {";
    let body = &ll[ll.find(head).expect("@mapal_main") + head.len()..];
    body[..body.find("\n}\n").expect("end of @mapal_main")]
        .lines()
        .collect()
}

fn is_launch(l: &str) -> bool {
    l.contains("call void @mapal_gpu_site(") || l.contains("call void @mapal_gpu_launch(")
}

/// The host text's movement around the acting guard: the condition's
/// read-back and the first product's launch precede the branch; the arm's
/// launch and every upload lie between the branch and its false label; the
/// false arm launches and uploads nothing.
fn check_host(ll: &str, tag: &str) {
    let lines = main_lines(ll);
    let find = |p: &dyn Fn(&str) -> bool| -> Vec<usize> {
        (0..lines.len()).filter(|&i| p(lines[i])).collect()
    };
    let uploads = find(&|l| l.contains("call void @mapal_gpu_h2d("));
    assert!(!uploads.is_empty(), "{tag}: `w` is uploaded");
    let br = (0..uploads[0])
        .rev()
        .find(|&i| lines[i].trim_start().starts_with("br i1 "))
        .unwrap_or_else(|| panic!("{tag}: no branch before the upload:\n{ll}"));
    let labels: Vec<&str> = lines[br].split("label %").skip(1).collect();
    let (t, f) = (labels[0].trim_end_matches(", "), labels[1].trim());
    let at = |name: &str| {
        let want = format!("{name}:");
        (0..lines.len())
            .find(|&i| lines[i] == want)
            .unwrap_or_else(|| panic!("{tag}: label {name}"))
    };
    let (ti, fi) = (at(t), at(f));
    assert_eq!(ti, br + 1, "{tag}: the true arm follows the branch");
    let join = (fi..lines.len())
        .find(|&i| lines[i].trim_start().starts_with("br label %"))
        .expect("the false arm's exit");
    let launches = find(&is_launch);
    let reads = find(&|l| l.contains("call void @mapal_gpu_d2h("));
    assert!(
        launches.iter().any(|&i| i < br) && reads.iter().any(|&i| i < br),
        "{tag}: the deciding product launches and its element is read back before the branch"
    );
    assert!(
        launches.iter().any(|&i| ti < i && i < fi),
        "{tag}: the arm's product launches in its branch"
    );
    for &i in &uploads {
        assert!(
            ti < i && i < fi,
            "{tag}: an upload outside the arm:\n{}",
            lines[i]
        );
    }
    for &i in launches.iter().chain(&uploads) {
        assert!(!(fi < i && i <= join), "{tag}: the false arm moves bytes");
    }
}

#[test]
fn differential_acting_arm_device_site_moves_only_in_its_branch() {
    let Some(clang) = clang() else {
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    let w: Vec<u8> = (0..16384i64)
        .flat_map(|t| ((((t * 11 + 57) % 103) - 51) as f32).to_le_bytes())
        .collect();
    std::fs::write(dir.path().join("w.bin"), w).unwrap();
    let cases = [(">", true), ("<", false)];
    let mut totals = Vec::new();
    for (cmp, taken) in cases {
        let src = site_arm(cmp);
        let lower = || {
            let po = mapal_syntax::parse(&src);
            mapal_lower::lower(&src, &po.program)
                .unwrap_or_else(|d| panic!("lower: {d:?}"))
                .with_data_dir(Some(dir.path().display().to_string()))
        };
        let rr = run(&lower(), 400_000_000);
        let Outcome::Done(_) = rr.outcome else {
            panic!("{cmp}: {:?}", rr.outcome);
        };
        let want = rr.output.clone();
        assert_eq!(want.contains("other"), !taken, "{cmp}: {want}");
        for (arm, ir) in [("raw", lower()), ("rw", rewrite(lower()).ir)] {
            let tag = format!("site-arm{cmp}-{arm}");
            let em = gpu_emission(&ir);
            let dev = em
                .device
                .as_deref()
                .unwrap_or_else(|| panic!("{tag}: the products are device sites"));
            check_host(&em.text, &tag);
            let ex = emu::build_emulated(&clang, &em.text, dev);
            for mode in &EMU_MODES {
                let (out, err, code) = ex.run_status(mode);
                assert_eq!((out.as_str(), code), (want.as_str(), 0), "{tag} {mode:?}");
                totals.push((taken, emu::totals(&err)));
            }
        }
    }
    // Run time: the untaken arm uploads nothing and launches one product
    // fewer than the taken one.
    let of = |taken: bool| {
        totals
            .iter()
            .filter(move |(t, _)| *t == taken)
            .map(|(_, x)| *x)
    };
    for x in of(false) {
        assert_eq!(x[0], 0, "no upload when the arm is not taken: {x:?}");
    }
    for (x, y) in of(true).zip(of(false)) {
        assert!(x[0] >= 1 && x[3] >= 65536, "the arm uploads `w`: {x:?}");
        assert!(x[2] > y[2], "the arm launches its product: {x:?} vs {y:?}");
    }
}

/// The ADR's statement-guard probes built for the GPU profile: none holds a
/// device site, so each is the host's build, and prints what the oracle's
/// model says, in order.
#[test]
fn differential_statement_guard_probes_gpu_build() {
    let Some(clang) = clang() else {
        return;
    };
    let probes = testgen::effect_probes();
    testgen::par_check(&probes, |_, (name, src, want, end)| {
        let code = match end {
            ProbeEnd::Done => 0,
            ProbeEnd::Trap => 101,
            ProbeEnd::ReadFailed => mapal_ir::read::EXIT_CODE,
            ProbeEnd::Diverged => return,
        };
        let src = mapal_syntax::format_source(src).expect("formats");
        let ir = rewrite(lower_src(&src)).ir;
        let em = gpu_emission(&ir);
        let tag = format!("gpu-{name}");
        let (out, got) = match em.device.as_deref() {
            Some(dev) => {
                let (out, _, got) = emu::build_emulated(&clang, &em.text, dev).run_status(&[]);
                (out, got)
            }
            None => {
                let (out, got) = compile_run(&clang, &em.text, &tag, "-O2")
                    .unwrap_or_else(|| panic!("{tag}: timed out"));
                (String::from_utf8_lossy(&out).into_owned(), got)
            }
        };
        assert_eq!((out.as_str(), got), (*want, code), "{tag}");
    });
}

/// Sampled generated programs built for the GPU profile (their arrays are
/// small: the host's build) — statement guards written one-line, and the
/// core generator's effect guards over its pool — against the model and the
/// interpreter (`MAPAL_EFFECT_ARMS_GPU` each, default 4).
#[test]
fn differential_generated_guards_gpu_build() {
    let Some(clang) = clang() else {
        return;
    };
    let n = std::env::var("MAPAL_EFFECT_ARMS_GPU")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4);
    let surface = testgen::draw(testgen::effect_arms_strategy, 89, n);
    let dags = testgen::draw(|| testgen::effect_guard_prog_strategy(false), 97, n);
    let mut cases: Vec<(String, CategoryIr, String, i32)> = Vec::new();
    for (i, (p, d)) in surface.iter().zip(&dags).enumerate() {
        {
            let src =
                mapal_syntax::format_source(&p.src_in(testgen::Form::OneLine)).expect("formats");
            let want = p.expect();
            // A trapping program's output is checked by the CPU legs.
            if !want.trapped {
                cases.push((format!("gs{i}"), rewrite(lower_src(&src)).ir, want.out, 0));
            }
        }
        let ir = rewrite(testgen::build(d).ir).ir;
        let rr = run(&ir, BUDGET);
        if let Outcome::Done(_) = rr.outcome {
            cases.push((format!("gd{i}"), ir, rr.output.clone(), 0));
        }
    }
    assert!(!cases.is_empty());
    testgen::par_check(&cases, |_, (tag, ir, want, code)| {
        let em = gpu_emission(ir);
        let (out, got) = match em.device.as_deref() {
            Some(dev) => {
                let (out, _, got) = emu::build_emulated(&clang, &em.text, dev).run_status(&[]);
                (out, got)
            }
            None => {
                let (out, got) = compile_run(&clang, &em.text, tag, "-O2")
                    .unwrap_or_else(|| panic!("{tag}: timed out"));
                (String::from_utf8_lossy(&out).into_owned(), got)
            }
        };
        assert_eq!((out.as_str(), got), (want.as_str(), *code), "{tag}");
    });
}
