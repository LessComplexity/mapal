//! mojo-gaps `split-skip`: a masked stream's windows split over blocks, each
//! slice walking its share of the row block's visible band and voting on the
//! rest by its own states. Values through the emulator (every mode) against
//! the interpreter on drawn masked decode attentions the rung was not written
//! on: query heads in groups sharing a KV head, a cache of `l` keys, the band
//! a prefix (`r ≤ p`: a decode step) or a suffix (`r ≥ p`: the band rotated
//! off window 0), the masked value far (`−1e9`) or near (`−8`: the vote may
//! fail and the slice walks), positions on and off slice boundaries, the
//! slice past the band (it walks all its windows), the position a literal or
//! a decode loop's counter (the band decided in the kernel) — at forced
//! row-group splits and the rule's pick; the OFF arm never splits a masked
//! stream.

use super::*;

/// Drawn masked decode attention: `h` query heads in groups of `g` sharing a
/// KV head, `l` cached keys of width `d`, the scores of keys outside the band
/// `masked` (a prefix `r ≤ p`, else a suffix `r ≥ p`); `stepped`: three
/// decode steps of a loop at positions `p + t` (the band's side a launch
/// argument decided in the kernel, as the LLM decode rows'), their outputs
/// summed.
struct Masked {
    h: u64,
    g: u64,
    l: u64,
    d: u64,
    p: u64,
    prefix: bool,
    stepped: bool,
    masked: &'static str,
}

fn masked_src(m: &Masked) -> String {
    let (h, g, l, d) = (m.h, m.g, m.l, m.d);
    let kv = h / g;
    let pos = match m.stepped {
        true => "p".to_string(),
        false => m.p.to_string(),
    };
    let cond = match m.prefix {
        true => format!("r <= {pos}"),
        false => format!("r >= {pos}"),
    };
    let attention = format!(
        "    rhl -> map {{ e ->
        e / {l} -> hh;
        e % {l} -> r;
        ({cond}) -> {{
            -true-> {{
                (0.0, rd) -> fold {{ acc, i -> acc + q[hh * {d} + i] * kc[(r * {kv} + hh / {g}) * {d} + i] }} -> dt;
                dt / 2.0
            }}
            -false-> {masked};
        }}
    }} -> s;
    rh -> map {{ hh -> (-1000000000.0, rl) -> fold {{ acc, r -> s[hh * {l} + r] -> se; (se > acc) -> {{ -true-> se; -false-> acc; }} }} }} -> mx;
    rhl -> map {{ e -> s[e] - mx[e / {l}] -> exp }} -> pe;
    rh -> map {{ hh -> (0.0, rl) -> fold {{ acc, r -> acc + pe[hh * {l} + r] }} }} -> den;
    rhd -> map {{ e ->
        e / {d} -> hh;
        e % {d} -> i;
        (0.0, rl) -> fold {{ acc, r -> acc + pe[hh * {l} + r] * vc[(r * {kv} + hh / {g}) * {d} + i] }} -> av;
        av / den[hh]
    }} -> att;
",
        masked = m.masked,
    );
    let body = match m.stepped {
        false => attention,
        true => format!(
            "    mut y: [f32; {hd}] <- q;
    mut t: i32 <- 0;
    loop {{
        (t < 3) -> {{
            -true-> {{
                {p0} + t -> p;
{attention}                rhd -> map {{ e -> y[e] + att[e] }} -> y;
                t + 1 -> t;
                -> loop;
            }}
            -false-> y -> att;
        }}
    }}
",
            hd = h * d,
            p0 = m.p,
        ),
    };
    testgen::formatted(format!(
        "fn main() {{
    {hd} -> iota -> iq;
    iq -> map {{ t -> (t * 7 + 13) % 9 - 4 -> widen<f32> -> x; x / 4.0 }} -> q;
    {kd} -> iota -> ik;
    ik -> map {{ t -> (t * 5 + 3) % 7 - 3 -> widen<f32> -> x; x / 4.0 }} -> kc;
    ik -> map {{ t -> (t * 3 + 1) % 11 - 5 -> widen<f32> -> x; x / 4.0 }} -> vc;
    {hl} -> iota -> rhl;
    {h} -> iota -> rh;
    {l} -> iota -> rl;
    {d} -> iota -> rd;
    {hd} -> iota -> rhd;
{body}    att[0] -> println;
    att[{last}] -> println;
    0.0 -> zero: f32;
    (zero, att) -> fold {{ acc, v -> acc + v }} -> total;
    total -> println;
}}
",
        hd = h * d,
        kd = l * kv * d,
        hl = h * l,
        last = h * d - 1,
    ))
}

/// One drawn program's checks: the rule's pick and each forced row-group
/// split that streams masked, against the interpreter in every emulator mode;
/// the OFF arm's masked streams one block a row block.
fn check_skip(clang: &str, i: usize, m: &Masked) -> Vec<(&'static str, u64)> {
    let src = masked_src(m);
    let ir = lower(&src);
    let (rr, rr_bounds) = run_bound(&ir, 2_000_000_000);
    let rr_past = emu::past_lines(&rr_bounds);
    if !matches!(rr.outcome, Outcome::Done(_)) {
        return Vec::new();
    }
    let mut out = vec![("programs", 1)];
    let mut builds: Vec<Emission> = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    // A block one KV head's query heads (the panel) or one query head, its
    // row groups a lane a key, windows of 16 or 32 keys, 2 to 16 slices.
    let mut forced: Vec<Option<(u64, u64, u64, u64, u64)>> = vec![None];
    for b in [m.g, 1] {
        for kb in [32u64, 16] {
            let t = b * kb;
            if !(32..=256).contains(&t) {
                continue;
            }
            for s in [2u64, 4, 8, 16] {
                forced.push(Some((b, kb, 1, s, t)));
            }
        }
    }
    for (j, force) in forced.into_iter().enumerate() {
        let em = emission(&ir, force, &[]);
        let lines = stream_lines(&em);
        let Some(l) = lines.iter().find(|l| field(l, "skip") == "on") else {
            continue;
        };
        let label = field(l, "stream").to_string();
        let Some(s) = label
            .rsplit(':')
            .next()
            .and_then(|x| x.strip_prefix('s'))
            .and_then(|x| x.parse::<u64>().ok())
        else {
            continue;
        };
        if !seen.insert(label.clone()) {
            continue;
        }
        let kb: u64 = label
            .split("xkb")
            .nth(1)
            .unwrap()
            .split(':')
            .next()
            .unwrap()
            .parse()
            .unwrap();
        let nb = m.l.div_ceil(kb);
        let per = nb / s;
        // The band's windows (the visible keys' first to last; a loop's at
        // its first step).
        let (lo, hi) = match m.prefix {
            true => (0, m.p.min(m.l - 1) / kb),
            false => (m.p / kb, nb - 1),
        };
        let band = hi + 1 - lo;
        out.push(("masked splits", 1));
        out.push(("rule's pick", u64::from(j == 0)));
        out.push(("suffix band", u64::from(!m.prefix)));
        out.push(("near mask", u64::from(m.masked == "-8.0")));
        out.push(("stepped", u64::from(m.stepped)));
        out.push(("slice past the band", u64::from(band < nb - per + 1)));
        out.push((
            "band off a slice edge",
            u64::from(!band.is_multiple_of(per)),
        ));
        out.push(("sixteen slices", u64::from(s == 16)));
        builds.push(em);
    }
    if !builds.is_empty() && i % 3 == 0 {
        // OFF: a masked stream is one block a row block, whatever is forced.
        for force in [None, Some((m.g, 32, 1, 4, m.g * 32))] {
            let off = emission(&ir, force, &["split-skip"]);
            for l in stream_lines(&off) {
                if field(&l, "skip") == "on" {
                    let st = field(&l, "stream");
                    assert!(!st.rsplit(':').next().unwrap().starts_with('s'), "{l}");
                }
            }
        }
        out.push(("off checked", 1));
    }
    for em in &builds {
        let ex = emu::build_emulated(clang, &em.text, em.device.as_deref().unwrap_or(""));
        for (mode, (got, _)) in MODES.iter().zip(ex.run_each(&MODES)) {
            assert!(
                within(&got, &rr.output, &rr_past),
                "#{i} {mode:?}: {got:?} vs {:?}\n{src}",
                rr.output
            );
            out.push(("runs", 1));
        }
    }
    out
}

#[test]
fn split_skip_on_drawn_masks() {
    let Some(clang) = emu::clang() else {
        return;
    };
    // `MAPAL_SPLIT_SKIP_SEED` draws another set (a xorshift seed).
    let mut x: u64 = std::env::var("MAPAL_SPLIT_SKIP_SEED")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0x5eed_5ca1e);
    let mut draw = |n: u64| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x % n
    };
    let cases: u64 = std::env::var("MAPAL_SPLIT_SKIP_CASES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(24);
    let progs: Vec<Masked> = (0..cases)
        .map(|_| {
            let g = [1u64, 2, 4][draw(3) as usize];
            let h = g * [1u64, 2][draw(2) as usize];
            let l = [128u64, 256, 384, 512, 1024][draw(5) as usize];
            let d = [32u64, 64][draw(2) as usize];
            // Positions on a window's edge, inside one, near either end.
            let p = match draw(4) {
                0 => draw(l / 32) * 32,
                1 => draw(l / 32) * 32 + 31,
                2 => draw(48),
                _ => draw(l),
            }
            .min(l - 1);
            let stepped = draw(2) == 0;
            Masked {
                h,
                g,
                l,
                d,
                p: if stepped { p.min(l - 3) } else { p },
                prefix: draw(3) != 0,
                stepped,
                masked: ["-1000000000.0", "-8.0"][usize::from(draw(4) == 0)],
            }
        })
        .collect();
    let results = testgen::par_check(&progs, |i, m| check_skip(&clang, i, m));
    let mut c = std::collections::BTreeMap::<&str, u64>::new();
    for r in results.into_iter().flatten() {
        *c.entry(r.0).or_default() += r.1;
    }
    eprintln!("split-skip drawn: {c:?}");
    for key in [
        "programs",
        "masked splits",
        "slice past the band",
        "band off a slice edge",
        "suffix band",
        "near mask",
        "stepped",
        "off checked",
        "runs",
    ] {
        assert!(c.get(key).copied().unwrap_or(0) > 0, "{key}: {c:?}");
    }
}
