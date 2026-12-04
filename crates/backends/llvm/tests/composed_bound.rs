//! bound-blkdec: the default face of a program whose products admit `bf16`
//! answers to the composed bound (ADR-0041 D5 `bound(o)`, ADR-0049 D1:
//! `mapal_interp::run_bound`), not to one site's coefficient. On generated
//! decode blocks (`testgen::BlockProg`, every fold `: bf16 | f32`: arrays
//! stored bf16 by `round-store`, the attention output's epilogue ending in
//! the stored rounding by `round-post`, a bf16 cache written with values that
//! carry the default face's deviation): the emulated device's values against
//! the exact oracle within each printed value's composed bound, in every
//! emulator mode and under the `round-store` OFF arm, and the weakest-member
//! oracle (another admitted realization) within it too. Coverage non-zero:
//! programs with stored arrays and a stored epilogue rounding; device values
//! outside the one-site coefficient the probe gate used before
//! (`value_gate.py --bf16`, the five-GPU round's `px_llm_blkdec_b2_l16_bf16`)
//! — this test fails on that bound; and device values outside the f32 twin's
//! composed bound (the same program without `: bf16 | f32`: the roundings,
//! not admitted there, are caught).

use mapal_backend_llvm::{Emission, EmitOpts, GpuArms, emit_detailed};
use mapal_interp::{Bound, Outcome, run_bound, run_weakest};
use mapal_ir::{CategoryIr, NarrowFloat, bound_coef_unit};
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

/// The default face on the rtx-5080, the rungs `off` off; the emulator's
/// rungs off (`pdl`, `streams`, `pinned`), `place` off (every capable site on
/// the device), `horizontal` / `calls` off.
fn emission(ir: &CategoryIr, off: &[&str]) -> Emission {
    let mut gpu = GpuArms::default();
    for r in ["place", "pdl", "streams", "pinned", "horizontal", "calls"]
        .iter()
        .chain(off)
    {
        *gpu.off.rung(r).expect("rung") = true;
    }
    let opts = EmitOpts {
        host: "generic",
        target: "rtx-5080",
        gpu,
        ..EmitOpts::default()
    };
    emit_detailed(ir, &opts).expect("emits")
}

/// The emulator modes: free threads, each block's threads serialized between
/// barriers, a block at a time, blocks in reverse.
const MODES: [[(&str, &str); 2]; 4] = [
    [("MAPAL_EMU_SERIAL", "0"), ("MAPAL_EMU_GRID", "3")],
    [("MAPAL_EMU_SERIAL", "1"), ("MAPAL_EMU_GRID", "3")],
    [("MAPAL_EMU_SERIAL", "2"), ("MAPAL_EMU_GRID", "2")],
    [("MAPAL_EMU_REVERSE", "1"), ("MAPAL_EMU_GRID", "1")],
];

fn floats(out: &str) -> Vec<f64> {
    out.split_whitespace()
        .map(|x| x.parse().expect("a float"))
        .collect()
}

/// The longest fold of `ir` (`value_gate.py`'s `K` at its least).
fn longest_fold(ir: &CategoryIr) -> u64 {
    ir.morphisms()
        .filter_map(|(_, m)| match m.op {
            mapal_ir::Operation::Fold { captures, .. } => {
                match ir.object(m.source)?.ty.component_ty(captures + 1)? {
                    mapal_ir::Ty::Array { size, .. } => Some(*size),
                    _ => None,
                }
            }
            _ => None,
        })
        .max()
        .unwrap_or(1)
}

/// The oracle's exact values and each one's composed bound.
fn oracle(ir: &CategoryIr, src: &str) -> (Vec<f64>, Vec<Bound>) {
    let (rr, bounds) = run_bound(ir, 4_000_000_000);
    assert!(matches!(rr.outcome, Outcome::Done(_)), "{src}");
    let want = floats(&rr.output);
    assert_eq!(want.len(), bounds.len(), "one bound a printed value\n{src}");
    (want, bounds)
}

/// One program's checks; coverage `[programs, stored, round-post, outside
/// one-site, outside twin, runs]`.
fn check(clang: &str, p: &testgen::BlockProg) -> [u64; 6] {
    let src = testgen::block_src(p, true);
    let ir = lower(&src);
    let (want, bounds) = oracle(&ir, &src);
    // The f32 twin: the same exact face, no permission to round.
    let twin = testgen::block_src(p, false);
    let (want2, twin_bounds) = oracle(&lower(&twin), &twin);
    assert_eq!(want, want2, "the twin's exact face\n{src}");
    let mut cover = [1, 0, 0, 0, 0, 0];
    if let Some(g) = ir.narrow_stored() {
        cover[1] = 1;
        let rounded = g.funcs().any(|(f, _)| {
            let post = g.tile_plan_post(f).sites;
            let radix = g.tile_plan_radix(f);
            let narrow = g.tile_plan_narrow(f).sites;
            post.into_iter().chain(radix).chain(narrow).any(|(_, s)| {
                s.post
                    .as_ref()
                    .is_some_and(|x| x.round == Some(NarrowFloat::Bf16))
            })
        });
        cover[2] = u64::from(rounded);
    }
    // value_gate.py `--bf16` before: relative `2·((1 + u_t)²·(1 + γ_{K+1}) − 1)`.
    let one_site = 2.0 * bound_coef_unit(longest_fold(&ir), Some(2f64.powi(-8)));
    let mut judge = |got: &[f64], what: &str| {
        assert_eq!(got.len(), want.len(), "{what}\n{src}");
        for ((g, w), (b, t)) in got.iter().zip(&want).zip(bounds.iter().zip(&twin_bounds)) {
            let d = (g - w).abs();
            assert!(
                mapal_ir::face_admits(*g, *w, b.total, b.past.as_ref()),
                "{what}: {g} vs {w}: |d| {d:e} > composed {:e} ({b:?})\n{src}",
                b.total
            );
            cover[3] |= u64::from(d > one_site * w.abs());
            cover[4] |= u64::from(d > t.total);
        }
    };
    judge(
        &floats(&run_weakest(&ir, 4_000_000_000, &[]).output),
        "weakest",
    );
    let mut runs = 0;
    for off in [&[][..], &["round-store"][..]] {
        let em = emission(&ir, off);
        let built = emu::build_emulated(clang, &em.text, em.device.as_deref().unwrap_or(""));
        let modes: &[[(&str, &str); 2]] = if off.is_empty() { &MODES } else { &MODES[..1] };
        for (mode, (got, _)) in modes.iter().zip(built.run_each(modes)) {
            judge(&floats(&got), &format!("{off:?} {mode:?}"));
            runs += 1;
        }
    }
    cover[5] = runs;
    cover
}

/// CLAUDE.md "format generated source too": both forms of every generated
/// decode block are the formatter's layout, as `mapal fmt --check` wants.
#[test]
fn block_sources_are_formatted() {
    let mut runner = TestRunner::deterministic();
    for i in 0..64 {
        let p = testgen::block_strategy()
            .new_tree(&mut runner)
            .unwrap()
            .current();
        for member in [true, false] {
            let src = testgen::block_src(&p, member);
            testgen::assert_formatted(&src, &format!("block #{i} member={member}"));
        }
    }
}

#[test]
fn composed_bound_on_generated_decode_blocks() {
    let Some(clang) = emu::clang() else {
        return;
    };
    let mut runner = TestRunner::deterministic();
    let progs: Vec<testgen::BlockProg> = std::iter::repeat_with(|| {
        testgen::block_strategy()
            .new_tree(&mut runner)
            .unwrap()
            .current()
    })
    .take(32)
    .collect();
    let covers = testgen::par_check(&progs, |_, p| check(&clang, p));
    let mut c = [0u64; 6];
    for k in covers {
        for (a, b) in c.iter_mut().zip(k) {
            *a += b;
        }
    }
    eprintln!(
        "composed bound: programs, stored, round-post, outside one-site, outside twin, runs: {c:?}"
    );
    assert!(c.iter().all(|&x| x > 0), "{c:?}");
}

// --- the end of f32's range (`testgen::NearEndProg`) -----------------------

/// A print of `x` read back, as a gate reads it.
fn printed(x: f32) -> f64 {
    format!("{x}").parse().expect("a float")
}

/// A product's realizations in some orders a regrouping one may take (ADR-0040
/// D1): in order, reversed, a pairwise tree, the magnitudes ascending and
/// descending, `w` lane partials combined in order and as a tree.
fn product_orders(xs: &[f32]) -> Vec<f32> {
    fn tree(xs: &[f32]) -> f32 {
        match xs.len() {
            0 => 1.0,
            1 => xs[0],
            n => tree(&xs[..n / 2]) * tree(&xs[n / 2..]),
        }
    }
    let seq = |xs: &mut dyn Iterator<Item = f32>| xs.fold(1.0f32, |a, x| a * x);
    let mut sorted = xs.to_vec();
    sorted.sort_by(|a, b| a.abs().total_cmp(&b.abs()));
    let mut v = vec![
        seq(&mut xs.iter().copied()),
        seq(&mut xs.iter().rev().copied()),
        tree(xs),
        seq(&mut sorted.iter().copied()),
        seq(&mut sorted.iter().rev().copied()),
    ];
    for w in [2, 4, 8] {
        let lanes: Vec<f32> = (0..w)
            .map(|l| seq(&mut xs.iter().skip(l).step_by(w).copied()))
            .collect();
        v.push(seq(&mut lanes.iter().copied()));
        v.push(tree(&lanes));
    }
    v
}

/// One near-end program: the realizations the rules admit — the fma pair
/// rounded alone (the exact face) and fused, each guard's value on either
/// sum, each product row in several orders (Rust's `f32`) — and the
/// emulated device's (the base build, and fused where that differs) within
/// each print's composed bound or its values (`face_admits`). Coverage
/// `[a fused finite value against the exact face's infinity, a guard whose
/// arm the fusion flips, a product row past the range, a guard past the range
/// whose values are its arms' (not any value), a gated guard's the same (its
/// other arm run aside), a gated guard over a past sum that never flips (not
/// past)]`.
fn check_near_end(clang: Option<&str>, p: &testgen::NearEndProg) -> [u64; 6] {
    let src = testgen::near_end_src(p);
    let ir = lower(&src);
    let (want, bounds) = oracle(&ir, &src);
    let admits = |i: usize, g: f64| {
        mapal_ir::face_admits(g, want[i], bounds[i].total, bounds[i].past.as_ref())
    };
    let same = |w: f64, x: f32| (w.is_nan() && x.is_nan()) || w == printed(x);
    let mut cover = [0u64; 6];
    // The gated arms' fold: `seed + 0 + 1 + …` in order (the exact face's).
    let fold = |seed: f32| (0..testgen::NEAR_END_W).fold(seed, |acc, x| acc + x as f32);
    for (e, &(a, b, c)) in testgen::near_end_cells(p).iter().enumerate() {
        let (sep, fused) = if p.sub {
            (c - a * b, (-a).mul_add(b, c))
        } else {
            (a * b + c, a.mul_add(b, c))
        };
        let flips = |y: f32| y.abs() > f32::MAX;
        let arm = |y: f32| if flips(y) { c * 0.5 } else { a * 2.0 };
        let gated = |y: f32| if flips(y) { fold(c * 0.5) } else { a * 2.0 };
        // `y > 1` (`y < −1`): every value of the sum, fused or not.
        let never = fold(a);
        let i = 4 * e;
        for (i, (exact, other)) in [
            (i, (sep, fused)),
            (i + 1, (arm(sep), arm(fused))),
            (i + 2, (gated(sep), gated(fused))),
            (i + 3, (never, never)),
        ] {
            assert!(
                same(want[i], exact),
                "line {i}: the exact face {exact}\n{src}"
            );
            for g in [exact, other] {
                assert!(
                    admits(i, printed(g)),
                    "line {i}: {g} vs {} ({:?})\n{src}",
                    want[i],
                    bounds[i]
                );
            }
        }
        // Never the other sign's infinity, `NaN`, or a far-off value: the
        // sum overflows one way only; the guards' arms are finite (the
        // values their hull: past both arms' magnitudes, `|c|/2 < 3·10³¹`);
        // the unflipped guard's value its arm's, within its bound.
        let wrong = if p.sub {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        };
        for (i, g) in [(i, wrong), (i, f64::NAN), (i, 1e30)] {
            assert!(!admits(i, g), "line {i}: {g} ({:?})\n{src}", bounds[i]);
        }
        for i in [i + 1, i + 2] {
            for g in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e35, -1e35] {
                assert!(!admits(i, g), "line {i}: {g} ({:?})\n{src}", bounds[i]);
            }
        }
        for g in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 2.0, 1e30] {
            let i = i + 3;
            assert!(!admits(i, g), "line {i}: {g} ({:?})\n{src}", bounds[i]);
        }
        assert!(bounds[i + 3].past.is_none(), "{:?}\n{src}", bounds[i + 3]);
        cover[0] |= u64::from(sep.is_infinite() && fused.is_finite());
        cover[1] |= u64::from(arm(sep) != arm(fused));
        cover[3] |= u64::from(bounds[i + 1].past.is_some_and(|v| !v.nan));
        cover[4] |= u64::from(bounds[i + 2].past.is_some_and(|v| !v.nan));
        cover[5] |= u64::from(bounds[i].past.is_some() && bounds[i + 3].past.is_none());
    }
    let base = 4 * testgen::NEAR_END_PRINTS;
    for (r, row) in testgen::near_end_rows(p).iter().enumerate() {
        let i = base + r;
        let orders = product_orders(row);
        assert!(
            same(want[i], orders[0]),
            "row {r}: the exact face {}\n{src}",
            orders[0]
        );
        for g in orders {
            assert!(
                admits(i, printed(g)),
                "row {r}: {g} vs {} ({:?})\n{src}",
                want[i],
                bounds[i]
            );
        }
        // Every factor positive: never a negative value or `−inf`.
        for g in [f64::NEG_INFINITY, -1.0] {
            assert!(!admits(i, g), "row {r}: {g} ({:?})\n{src}", bounds[i]);
        }
        cover[2] |= u64::from(bounds[i].past.is_some());
    }
    // The emulated device: the base build, and fused where that differs.
    if let Some(clang) = clang {
        let em = emission(&ir, &[]);
        let dev = em.device.as_deref().unwrap_or("");
        let mut builds = vec![emu::build_emulated(clang, &em.text, dev)];
        if let Some(flags) = emu::fused_rebuild(clang) {
            builds.push(emu::build_emulated_with(clang, &em.text, dev, flags));
        }
        for (k, built) in builds.iter().enumerate() {
            let got = floats(&built.run(&MODES[0]).0);
            assert_eq!(got.len(), want.len(), "build {k}\n{src}");
            for (i, g) in got.iter().enumerate() {
                assert!(
                    admits(i, *g),
                    "build {k} line {i}: {g} vs {} ({:?})\n{src}",
                    want[i],
                    bounds[i]
                );
            }
        }
    }
    cover
}

/// CLAUDE.md "format generated source too": every near-end program is the
/// formatter's layout.
#[test]
fn near_end_sources_are_formatted() {
    let mut runner = TestRunner::deterministic();
    for i in 0..16 {
        let p = testgen::near_end_strategy()
            .new_tree(&mut runner)
            .unwrap()
            .current();
        testgen::assert_formatted(&testgen::near_end_src(&p), &format!("near end #{i}"));
    }
}

/// The composed bound past the range on generated programs (the review's
/// `round_up`, `guard_any`, `gated_heavy` and `prod_fold` shapes): an fma
/// pair outside a fold whose product's rounding decides the overflow —
/// fused a finite `±f32::MAX` where the exact face ties to an infinity, or
/// the other way —, guards on it whose arm the fusion flips (either arm's
/// value, not any value: a gated arm's run aside), a gated guard over it
/// that never flips (its arm's value within its bound), product rows whose
/// order decides which partial overflows or vanishes; every such
/// realization admitted, the emulated device's too (base and fused builds).
#[test]
fn realizations_at_the_range_end_within_the_composed_bound() {
    let clang = emu::clang();
    let mut runner = TestRunner::deterministic();
    let progs: Vec<testgen::NearEndProg> = std::iter::repeat_with(|| {
        testgen::near_end_strategy()
            .new_tree(&mut runner)
            .unwrap()
            .current()
    })
    .take(8)
    .collect();
    let covers = testgen::par_check(&progs, |_, p| check_near_end(clang.as_deref(), p));
    let mut c = [0u64; 6];
    for k in covers {
        for (a, b) in c.iter_mut().zip(k) {
            *a += b;
        }
    }
    eprintln!(
        "near end: fused finite against inf, guard flips, product rows past, guards past \
         with their arms' values, gated guards the same, gated guards past that never flip: \
         {c:?} of 8 (clang {})",
        clang.is_some()
    );
    assert!(c.iter().all(|&x| x > 0), "{c:?}");
}
