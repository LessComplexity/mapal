//! The default face's gate on emulated runs and the builds a target with
//! an FMA unit makes: each printed value against the exact face's
//! ([`mapal_ir::face_admits`], its `past` from `run_bound`), two
//! realizations against each other, and the clang flags (probed) that fuse
//! the default face's `contract` pairs as the device and AArch64 do.

use std::process::Command;
use std::sync::OnceLock;

/// Each printed line's tokens' `past` (`mapal_interp::Bound::past`, in
/// print order): a float print's one token its own, a text print's (a
/// string, an integer, a bool: exact on every face) none per whitespace
/// token of its text — the values a print past the format's range may take
/// on the default face (`mapal_ir::face_admits`).
#[allow(dead_code)]
pub fn past_lines(bounds: &[mapal_interp::Bound]) -> Vec<Vec<Option<mapal_ir::FaceValues>>> {
    let mut lines = vec![Vec::new()];
    for b in bounds {
        let line = lines.last_mut().expect("a line");
        match &b.text {
            Some(t) => line.extend(t.split_whitespace().map(|_| None)),
            None => line.push(b.past),
        }
        if b.newline {
            lines.push(Vec::new());
        }
    }
    lines
}

/// The `past` of token `k` of a line of `n` tokens ([`past_lines`]); none
/// where the line's tokens are not its prints' (prints run together: D2 as
/// written — a value past the range fails loudly, never another print's
/// values).
#[allow(dead_code)]
pub fn token_past(
    line: &[Option<mapal_ir::FaceValues>],
    n: usize,
    k: usize,
) -> Option<mapal_ir::FaceValues> {
    if line.len() == n { line[k] } else { None }
}

/// Each whitespace token of `want`'s `past` in order ([`token_past`] line by
/// line): a gate that reads the output as one token stream.
#[allow(dead_code)]
pub fn flat_past(
    want: &str,
    past: &[Vec<Option<mapal_ir::FaceValues>>],
) -> Vec<Option<mapal_ir::FaceValues>> {
    want.lines()
        .enumerate()
        .flat_map(|(i, l)| {
            let line = past.get(i).map_or(&[][..], Vec::as_slice);
            let n = l.split_whitespace().count();
            (0..n).map(move |k| token_past(line, n, k))
        })
        .collect()
}

/// The default face's printed text `got` against the exact face's `want`,
/// line by line and value by value: [`mapal_ir::face_admits`] with the bound
/// a relative `tol` of the exact value and each value's `past` ([`past_lines`]:
/// else a non-finite exact value — a builtin's special value, an operand
/// read as is — is the same special value on every face); other text equal.
#[allow(dead_code)]
pub fn within_face(
    got: &str,
    want: &str,
    tol: f64,
    past: &[Vec<Option<mapal_ir::FaceValues>>],
) -> bool {
    within_face_by(got, want, |y| tol * y.abs().max(1e-30), past)
}

/// [`within_face`] with each value's bound `bound(exact)`: a gate's own
/// proxy of D2's `γ·M` (a relative tolerance with an absolute floor).
#[allow(dead_code)]
pub fn within_face_by(
    got: &str,
    want: &str,
    bound: impl Fn(f64) -> f64,
    past: &[Vec<Option<mapal_ir::FaceValues>>],
) -> bool {
    let (g, w): (Vec<&str>, Vec<&str>) = (got.lines().collect(), want.lines().collect());
    g.len() == w.len()
        && g.iter().zip(&w).enumerate().all(|(i, (gl, wl))| {
            let (gt, wt): (Vec<&str>, Vec<&str>) = (
                gl.split_whitespace().collect(),
                wl.split_whitespace().collect(),
            );
            let line = past.get(i).map_or(&[][..], Vec::as_slice);
            gt.len() == wt.len()
                && gt.iter().zip(&wt).enumerate().all(|(k, (a, b))| {
                    a == b
                        || match (a.parse::<f64>(), b.parse::<f64>()) {
                            (Ok(x), Ok(y)) => mapal_ir::face_admits(
                                x,
                                y,
                                bound(y),
                                token_past(line, wt.len(), k).as_ref(),
                            ),
                            _ => false,
                        }
                })
        })
}

/// The clang flags that build an emulated program as a target with an FMA
/// unit compiles it: the default face's `contract` pairs (ADR-0040 D1, the
/// `step_algebra` pairs) become one rounding — the device's `fma.rn`,
/// AArch64's `fmadd` — where the base x86-64 build keeps `mulss` + `addss`.
/// No flag on AArch64 (the base build fuses), `-mfma` on an x86-64 host
/// with the unit; `None` where the host cannot run fused code.
#[allow(dead_code)]
pub fn fused_flags() -> Option<&'static [&'static str]> {
    if cfg!(target_arch = "aarch64") {
        Some(&[])
    } else if host_fma() {
        Some(&["-mfma"])
    } else {
        None
    }
}

/// The flags [`build_emulated`] builds with (`MAPAL_EMU_FUSED=1`:
/// [`fused_flags`]).
pub(super) fn base_flags() -> &'static [&'static str] {
    if std::env::var("MAPAL_EMU_FUSED").is_ok_and(|v| v == "1") {
        fused_flags().expect("MAPAL_EMU_FUSED=1 on a host without an FMA unit")
    } else {
        &[]
    }
}

/// Whether `clang` with `flags` builds a `contract` pair as one rounding,
/// as the emulated programs are built: a probe whose `(1 + 2⁻²³)² −
/// (1 + 2⁻²²)` is `2⁻⁴⁶` fused and 0 rounded twice (its operands loaded
/// volatile: no constant folding).
#[allow(dead_code)]
pub fn fuses(clang: &str, flags: &[&str]) -> bool {
    const PROBE: &str = "@a = global float 0x3FF0000020000000
@c = global float 0xBFF0000040000000
define i32 @main() {
  %a = load volatile float, ptr @a
  %c = load volatile float, ptr @c
  %p = fmul contract float %a, %a
  %s = fadd contract float %p, %c
  %z = fcmp oeq float %s, 0.0
  %r = select i1 %z, i32 0, i32 1
  ret i32 %r
}
";
    let dir = tempfile::tempdir().unwrap();
    let (ll, exe) = (dir.path().join("probe.ll"), dir.path().join("probe"));
    std::fs::write(&ll, PROBE).unwrap();
    let ok = Command::new(clang)
        .args(["-O1", "-Wno-override-module"])
        .args(flags)
        .arg(&ll)
        .arg("-o")
        .arg(&exe)
        .status()
        .is_ok_and(|s| s.success());
    assert!(ok, "the fusion probe does not build with {flags:?}");
    match Command::new(&exe).status().ok().and_then(|s| s.code()) {
        Some(0) => false,
        Some(1) => true,
        c => panic!("the fusion probe exited {c:?}"),
    }
}

/// The flags of a fused build that differs from [`build_emulated`]'s:
/// [`fused_flags`] where the base build does not already fuse (probed with
/// the flags it uses — `MAPAL_EMU_FUSED=1`, AArch64, a `CC` that fuses by
/// default: it does) and they do.
#[allow(dead_code)]
pub fn fused_rebuild(clang: &str) -> Option<&'static [&'static str]> {
    static R: OnceLock<Option<&'static [&'static str]>> = OnceLock::new();
    *R.get_or_init(|| {
        let f = fused_flags()?;
        (!fuses(clang, base_flags()) && fuses(clang, f)).then_some(f)
    })
}

/// [`build_emulated`](super::build_emulated)'s own build fuses `contract`
/// pairs (AArch64, `MAPAL_EMU_FUSED=1`, a `CC` that fuses by default).
#[allow(dead_code)]
pub fn base_fuses(clang: &str) -> bool {
    static R: OnceLock<bool> = OnceLock::new();
    *R.get_or_init(|| fuses(clang, base_flags()))
}

#[cfg(target_arch = "x86_64")]
fn host_fma() -> bool {
    std::arch::is_x86_feature_detected!("fma")
}

#[cfg(not(target_arch = "x86_64"))]
fn host_fma() -> bool {
    false
}
