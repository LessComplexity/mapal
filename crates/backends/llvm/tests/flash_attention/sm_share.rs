//! endcheck-regressions `sm-share`: a DRAM-bound stream grid whose blocks do
//! not divide over the SMs is priced to its busiest SMs' tail
//! (`rules::sm_share_ns`: each SM one share of the saturated DRAM, the
//! busiest's last block's worth at its own pace). Over programs the rule was
//! not written on — a model's masked decode step (`masked_src`) with its KV
//! heads, query groups, keys, head width and position drawn, and the
//! generator's attention forms (`testgen::flash_strategy`: single-head,
//! model-scale head-major and token-major, causal or not, the head-group
//! loop) scaled to model sizes (the caches streaming from DRAM, grids past
//! the part's 84 SMs): the rung only raises the stream's price and leaves the
//! split realization's alone, an even grid keeps OFF's price and pick, a pick
//! moves only off an uneven grid, and every moved stream geometry's values —
//! forced on the same template at interpreter size — match the interpreter
//! through the emulator in every mode. The prices need no clang; the values
//! do (`MAPAL_REQUIRE_CLANG` makes a missing one a failure).

use super::*;

/// The emission on the rtx-5080 as shipped (the placement on: at model
/// scale `place` off puts the cache's generators beside the unit), the
/// emulator's rungs off (`pdl`, `streams`, `pinned`) and the rungs `off`.
fn shipped(ir: &CategoryIr, off: &[&str]) -> Emission {
    let mut gpu = GpuArms::default();
    for r in ["pdl", "streams", "pinned"].iter().chain(off) {
        *gpu.off.rung(r).expect("rung") = true;
    }
    let opts = mapal_backend_llvm::EmitOpts {
        host: "generic",
        target: "rtx-5080",
        gpu,
        ..mapal_backend_llvm::EmitOpts::default()
    };
    emit_detailed(ir, &opts).expect("emits")
}

/// A stream group's decision: the picked stream's label and plan grid (`gx`;
/// `None`: the split realization taken), and the two prices it weighed —
/// from the streamed unit's flow line, or from the host's refusal comment
/// (`stream=<root>:cost:<stream>/<split>`).
#[derive(Debug, PartialEq)]
struct Priced {
    label: Option<String>,
    gx: u64,
    stream: u64,
    split: u64,
    /// The busiest SMs' tail the picked stream's price carries (`smtail=`).
    tail: u64,
}

fn priced(em: &Emission) -> Option<Priced> {
    let dev = em.device.as_deref().unwrap_or("");
    if let Some(l) = stream_lines(em).into_iter().next() {
        let k = field(&l, "kernel").to_string();
        let gx = dev
            .lines()
            .find(|p| p.starts_with(&format!("; mapal.plan kernel={k} kind=flow")))
            .map(|p| field(p, "gx").parse().unwrap_or(0))
            .unwrap_or(0);
        return Some(Priced {
            label: Some(field(&l, "stream").to_string()),
            gx,
            stream: field(&l, "ns_stream").parse().ok()?,
            split: field(&l, "ns_split").parse().ok()?,
            tail: field(&l, "smtail").parse().ok()?,
        });
    }
    let host = em.text.lines().find(|l| l.contains("; mapal.flow.host"))?;
    let why = host
        .split_whitespace()
        .find_map(|f| f.strip_prefix("stream="))?;
    let (_, cost) = why.split_once(":cost:")?;
    let (s, p) = cost.split_once('/')?;
    let p = p.split(|c: char| !c.is_ascii_digit()).next()?;
    Some(Priced {
        label: None,
        gx: 0,
        stream: s.parse().ok()?,
        split: p.parse().ok()?,
        tail: 0,
    })
}

/// A stream label's forced geometry (`b4xkb16:rt1g16t64:cp:s8` → `b` 4,
/// `kb` 16, `rt` 1, `s` 8, 64 threads; the `--stream=` override's order).
fn force_of(label: &str) -> Option<(u64, u64, u64, u64, u64)> {
    let mut parts = label.split(':');
    let (b, kb) = parts.next()?.strip_prefix('b')?.split_once("xkb")?;
    let geo = parts.next()?.strip_prefix("rt")?;
    let (rt, rest) = geo.split_once('g')?;
    let threads = rest
        .split_once('t')?
        .1
        .split(|c: char| !c.is_ascii_digit())
        .next()?;
    let s = parts
        .find_map(|p| p.strip_prefix('s'))
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    Some((
        b.parse().ok()?,
        kb.parse().ok()?,
        rt.parse().ok()?,
        s,
        threads.parse().ok()?,
    ))
}

/// One drawn program: its model-scale source, and the same template at
/// interpreter size for a moved geometry's values (given the forced `b`).
type Small = Box<dyn Fn(u64) -> String + Send + Sync>;

/// A decode step at model scale (`masked_src`); its interpreter-size copy
/// a few KV heads (whole blocks of the forced `b` query heads) over 256 keys.
fn decode(kv: u64, g: u64, l: u64, d: u64, back: u64) -> (String, Small) {
    let src = super::lanes::masked_src(kv * g, g, l, d, l - 1 - back.min(l - 1));
    let small = move |b: u64| {
        let kv = 3 * b.div_ceil(g).max(1);
        super::lanes::masked_src(kv * g, g, 256, d, 255 - back % 16)
    };
    (src, Box::new(small))
}

/// A generator program (`testgen::flash_strategy`) scaled to model sizes —
/// single-head: a few query rows against 8K–128K keys; model-scale: 256–1024
/// tokens of 8–32 heads — its drawn interpreter-size self the copy.
fn generated(p: testgen::FlashProg, pick: (u64, u64, u64)) -> (String, Small) {
    let mut big = p.clone();
    if big.heads > 0 {
        big.n = [256, 512, 1024][pick.0 as usize % 3];
        big.heads = [8, 16, 32][pick.1 as usize % 3];
        big.group = big.group.min(big.heads);
        big.d = [64, 128][pick.2 as usize % 2];
    } else {
        big.n = [1, 4, 8, 32][pick.0 as usize % 4];
        big.w = [8192, 32768, 131_072][pick.1 as usize % 3];
        big.d = [64, 128][pick.2 as usize % 2];
        big.c = big.d;
    }
    let src = testgen::flash_src(&big);
    (src, Box::new(move |_| testgen::flash_src(&p)))
}

#[test]
fn sm_share_on_drawn_attention() {
    let clang = emu::clang();
    if clang.is_none() {
        eprintln!(
            "sm-share: no clang (CC unset, `which clang` empty): prices checked, values skipped"
        );
    }
    // `MAPAL_SM_SHARE_SEED` (one byte) draws another set.
    let mut runner = match std::env::var("MAPAL_SM_SHARE_SEED")
        .ok()
        .and_then(|v| v.parse::<u8>().ok())
    {
        Some(b) => TestRunner::new_with_rng(
            proptest::test_runner::Config::default(),
            proptest::test_runner::TestRng::from_seed(
                proptest::test_runner::RngAlgorithm::ChaCha,
                &[b; 32],
            ),
        ),
        None => TestRunner::deterministic(),
    };
    use proptest::prelude::*;
    // KV heads around the SM count (a grid of `kv · g / b` blocks), a
    // query group, keys, head width and the position's distance from the end.
    let draw = (
        (8u64..400),
        prop::sample::select(vec![1u64, 2, 4, 8]),
        prop::sample::select(vec![128u64, 256, 512, 1024, 2048, 4096]),
        prop::sample::select(vec![32u64, 64, 128]),
        (0u64..64),
    );
    let mut progs: Vec<(String, Small)> = (0..64)
        .map(|_| draw.new_tree(&mut runner).unwrap().current())
        .map(|(kv, g, l, d, back)| decode(kv, g, l, d, back))
        .collect();
    let drawn = (testgen::flash_strategy(), (0u64..3, 0u64..3, 0u64..2));
    progs.extend((0..24).map(|_| {
        let (p, pick) = drawn.new_tree(&mut runner).unwrap().current();
        generated(p, pick)
    }));
    let results = testgen::par_check(&progs, |i, (src, small)| {
        let ir = lower(src);
        let mut out: Vec<(&'static str, u64)> = vec![("programs", 1)];
        let on = shipped(&ir, &[]);
        let off = shipped(&ir, &["sm-share"]);
        let (Some(pon), Some(poff)) = (priced(&on), priced(&off)) else {
            out.push(("no stream group", 1));
            return out;
        };
        out.push(("priced", 1));
        // The rung only raises the stream's price; the split's is OFF's.
        assert!(
            pon.stream >= poff.stream,
            "#{i}: stream ON {pon:?} OFF {poff:?}"
        );
        assert_eq!(pon.split, poff.split, "#{i}: split ON {pon:?} OFF {poff:?}");
        out.push(("streamed", u64::from(poff.label.is_some())));
        out.push(("tail priced", u64::from(pon.stream > poff.stream)));
        // intent.py `sm-share`: a tail the pick carries is its launched
        // grid's (more blocks than SMs, not a multiple of them); OFF none.
        assert_eq!(poff.tail, 0, "#{i}: OFF carries a tail {poff:?}");
        if pon.tail > 0 {
            assert!(
                pon.gx > 84 && !pon.gx.is_multiple_of(84),
                "#{i}: a tail on an even grid {pon:?}\n{src}"
            );
            out.push(("tail carried", 1));
        }
        // The generator's forms (after the 64 decode steps).
        let drawn_form = i >= 64;
        out.push(("generated priced", u64::from(drawn_form)));
        out.push((
            "generated streamed",
            u64::from(drawn_form && poff.label.is_some()),
        ));
        out.push((
            "generated tail priced",
            u64::from(drawn_form && pon.stream > poff.stream),
        ));
        assert!(
            poff.label.is_some() || pon.label.is_none(),
            "#{i}: ON streams where OFF does not\n{src}"
        );
        let uneven = poff.label.is_some() && poff.gx > 84 && !poff.gx.is_multiple_of(84);
        out.push(("uneven grids", u64::from(uneven)));
        out.push(("even grids", u64::from(poff.label.is_some() && !uneven)));
        if poff.label.is_some() && !uneven {
            // Every block alike: OFF's stream price, and its pick.
            assert_eq!(
                (&pon.label, pon.stream),
                (&poff.label, poff.stream),
                "#{i}: an even grid moved\n{src}"
            );
            return out;
        }
        if pon.label == poff.label {
            let kept = if uneven {
                "uneven, pick kept"
            } else {
                "split on both"
            };
            out.push((kept, 1));
            return out;
        }
        // A pick moves only off an uneven grid.
        assert!(
            uneven,
            "#{i}: moved off an even grid {pon:?} {poff:?}\n{src}"
        );
        out.push(("moved", 1));
        // At OFF's price: OFF's tie between geometries broken toward the one
        // whose busiest SMs still share the DRAM (no tail).
        out.push(("moved at OFF's price", u64::from(pon.stream == poff.stream)));
        out.push(("moved grid", u64::from(pon.gx != poff.gx)));
        let Some(label) = pon.label.as_deref() else {
            out.push(("moved to the split", 1));
            return out;
        };
        // The moved geometry forced on the template at interpreter size,
        // its values against the interpreter in every emulator mode.
        let (Some(clang), Some(force)) = (clang.as_deref(), force_of(label)) else {
            return out;
        };
        let ssrc = small(force.0);
        let sir = lower(&ssrc);
        let em = emission(&sir, Some(force), &[]);
        let got = stream_lines(&em)
            .first()
            .map(|l| field(l, "stream").to_string());
        if got.as_deref() != Some(label) {
            out.push(("moved geometry not admitted small", 1));
            return out;
        }
        let (rr, rr_bounds) = run_bound(&sir, 2_000_000_000);
        let rr_past = emu::past_lines(&rr_bounds);
        let Outcome::Done(_) = rr.outcome else {
            return out;
        };
        let ex = emu::build_emulated(clang, &em.text, em.device.as_deref().unwrap_or(""));
        for (mode, (got, _)) in MODES.iter().zip(ex.run_each(&MODES)) {
            assert!(
                within(&got, &rr.output, &rr_past),
                "#{i} {label} {mode:?}: {got:?} vs {:?}\n{ssrc}",
                rr.output
            );
        }
        out.push(("moved runs", 1));
        out
    });
    let mut c = std::collections::BTreeMap::<&str, u64>::new();
    for r in results.into_iter().flatten() {
        *c.entry(r.0).or_default() += r.1;
    }
    eprintln!("sm-share generated: {c:?}");
    let mut need = vec![
        "programs",
        "streamed",
        "uneven grids",
        "even grids",
        "moved",
        "tail carried",
    ];
    if clang.is_some() {
        need.push("moved runs");
    }
    for key in need {
        assert!(c.get(key).copied().unwrap_or(0) > 0, "{key}: {c:?}");
    }
}

/// The forced-geometry parse the value check reads.
#[test]
fn sm_share_force_of_a_label() {
    assert_eq!(force_of("b4xkb16:rt1g16t64:cp:s8"), Some((4, 16, 1, 8, 64)));
    assert_eq!(force_of("b4xkb32:rt1g32t128:cp"), Some((4, 32, 1, 1, 128)));
    assert_eq!(
        force_of("b1xkb32:rt1g32t256:ln8:s16"),
        Some((1, 32, 1, 16, 256))
    );
}
