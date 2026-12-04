//! mojo-gaps `lane-stream`: a stream unit of few rows a block whose threads
//! outnumber its row groups — the producer along its own `k` (a key's
//! lanes, a butterfly), the cells and folds a lane a key in copies, each
//! copy's consumer over its share of the window's keys, summed after the
//! last window. Values through the emulator (every mode) against the
//! interpreter on generated programs the layout was not written on: the
//! one-query attention of [`testgen::FlashProg`] (`n` of 1, 2 or 4 rows; the
//! extreme, `exp`, the sum, `P·V`; tails, seeds, a rescale up or down) at
//! head widths a key's lanes divide, its model-scale forms (query heads
//! sharing a KV head, causal masks whose windows are skipped), and a decode
//! step's bare `s = q·Kᵀ`, `o = sᵀ·V` (no fold: `P·V` over the scores) —
//! each at forced lane geometries (one to eight copies, splits of the
//! windows over blocks) and the rule's; the OFF arm declares none.

use super::*;

/// A decode step's attention without a softmax (`pt_decode_1024_256`'s):
/// one query row of width `d` against `w` cached keys, `P·V` over the raw
/// scores into `c` columns. Data are small multiples of `¼`: every sum is
/// exact in any order.
fn bare_src(w: u64, d: u64, c: u64) -> String {
    testgen::formatted(format!(
        "fn main() {{
    {kd} -> iota -> ik;
    ik -> map {{ t -> (t * 7 + 13) % 9 - 4 -> widen<f32> -> x; x / 4.0 }} -> kk;
    {vd} -> iota -> iv;
    iv -> map {{ t -> (t * 5 + 3) % 7 - 3 -> widen<f32> -> x; x / 4.0 }} -> vv;
    {d} -> iota -> dr;
    dr -> map {{ k -> (k * 3 + 1) % 5 - 2 -> widen<f32> -> x; x / 4.0 }} -> q;
    {w} -> iota -> rr;
    {c} -> iota -> cr;
    rr -> map {{ r -> (0.0, dr) -> fold {{ acc, k -> acc + q[k] * kk[r * {d} + k] }} }} -> s;
    cr -> map {{ j -> (0.0, rr) -> fold {{ acc, r -> acc + s[r] * vv[r * {c} + j] }} }} -> o;
    o[0] -> println;
    o[{cl}] -> println;
    0.0 -> zero: f32;
    (zero, o) -> fold {{ acc, v -> acc + v }} -> total;
    total -> println;
}}
",
        kd = w * d,
        vd = w * c,
        cl = c - 1,
    ))
}

/// A model's decode step's attention (`pt_llm_dec_*`'s): `h` query heads,
/// one query row each, in groups of `g` sharing a KV head, each against `l`
/// cached keys of width `d` masked past position `p` (`r ≤ p`, else
/// `−1e9`): the scaled scores, the row max, `exp` shifted by it, the sum,
/// `P·V` divided by the sum (a factor after the combine).
pub(crate) fn masked_src(h: u64, g: u64, l: u64, d: u64, p: u64) -> String {
    let kv = h / g;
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
    rhl -> map {{ e ->
        e / {l} -> hh;
        e % {l} -> r;
        (r <= {p}) -> {{
            -true-> {{
                (0.0, rd) -> fold {{ acc, i -> acc + q[hh * {d} + i] * kc[(r * {kv} + hh / {g}) * {d} + i] }} -> dt;
                dt / 2.0
            }}
            -false-> -1000000000.0;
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
    att[0] -> println;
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

/// One program's checks: each forced lane geometry (and the rule's) that
/// streams, against the interpreter in every emulator mode.
fn check_lanes(
    clang: &str,
    i: usize,
    src: &str,
    rows_b: &[u64],
    model: bool,
) -> Vec<(&'static str, u64)> {
    let ir = lower(src);
    let (rr, rr_bounds) = run_bound(&ir, 2_000_000_000);
    let rr_past = emu::past_lines(&rr_bounds);
    if !matches!(rr.outcome, Outcome::Done(_)) {
        return Vec::new();
    }
    let mut out = vec![("programs", 1)];
    let mut builds: Vec<(&'static str, Emission)> = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    let forced: Vec<Option<(u64, u64, u64, u64, u64)>> = std::iter::once(None)
        .chain(rows_b.iter().flat_map(|&b| {
            // Eight copies of a one-row block, four of two rows, two of four
            // (`kb = 32`, 256 threads: 8 lanes a key); windows of 16 at 128
            // and 256 threads (16 lanes a key); splits of the windows.
            [
                (b, 32, 1, 0, 256),
                (b, 32, 1, 2, 256),
                (b, 32, 1, 4, 256),
                (b, 16, 1, 0, 128),
                (b, 16, 1, 2, 128),
                (b, 16, 1, 4, 256),
                (b, 16, 1, 8, 256),
            ]
            .map(Some)
        }))
        .collect();
    for (j, force) in forced.into_iter().enumerate() {
        let em = emission(&ir, force, &[]);
        let lines = stream_lines(&em);
        let Some(l) = lines.iter().find(|l| field(l, "stream").contains(":ln")) else {
            continue;
        };
        let label = field(l, "stream").to_string();
        if !seen.insert(label.clone()) {
            continue;
        }
        out.push(("lane streams", 1));
        out.push(("rule's pick", u64::from(j == 0)));
        let t: u64 = label
            .split(':')
            .nth(1)
            .and_then(|x| x.rsplit('t').next())
            .and_then(|x| x.parse().ok())
            .unwrap_or(0);
        let b: u64 = label[1..].split('x').next().unwrap().parse().unwrap();
        let kb: u64 = label
            .split("xkb")
            .nth(1)
            .unwrap()
            .split(':')
            .next()
            .unwrap()
            .parse()
            .unwrap();
        let copies = t / (b * kb);
        out.push(("copies>2", u64::from(copies > 2)));
        out.push(("split", u64::from(label.contains(":s"))));
        out.push(("one row a block", u64::from(b == 1)));
        out.push((
            "tails",
            u64::from(field(l, "axis").parse::<u64>().unwrap_or(0) % kb != 0),
        ));
        out.push(("skip", u64::from(field(l, "skip") == "on")));
        out.push((
            "split skip",
            u64::from(field(l, "skip") == "on" && label.contains(":s")),
        ));
        out.push(("model-scale", u64::from(model)));
        builds.push(("lanes", em));
        if i % 4 == j % 4 {
            // OFF: no lane geometry, whatever is forced.
            let off = emission(&ir, force, &["lane-stream"]);
            for l in stream_lines(&off) {
                assert!(!field(&l, "stream").contains(":ln"), "{l}");
            }
            out.push(("off checked", 1));
            builds.push(("off", off));
        }
    }
    for (arm, em) in &builds {
        let ex = emu::build_emulated(clang, &em.text, em.device.as_deref().unwrap_or(""));
        let modes: &[[(&str, &str); 2]] = match *arm {
            "lanes" => &MODES,
            _ => &MODES[..1],
        };
        for (mode, (got, _)) in modes.iter().zip(ex.run_each(modes)) {
            assert!(
                within(&got, &rr.output, &rr_past),
                "#{i} {arm} {mode:?}: {got:?} vs {:?}\n{src}",
                rr.output
            );
            out.push(("runs", 1));
        }
    }
    out
}

#[test]
fn lane_streams_on_generated_attention() {
    let Some(clang) = emu::clang() else {
        return;
    };
    // `MAPAL_LANES_SEED` (one byte) draws another set.
    let mut runner = match std::env::var("MAPAL_LANES_SEED")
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
    let mut progs: Vec<(String, Vec<u64>, bool)> = Vec::new();
    let mut flash = std::iter::repeat_with(|| {
        testgen::flash_strategy()
            .new_tree(&mut runner)
            .unwrap()
            .current()
    });
    // One-query and few-row attention, at head widths a key's lanes divide.
    for (i, mut p) in (&mut flash)
        .filter(|p| p.heads == 0 && p.form == 0 && p.w >= 16)
        .take(24)
        .enumerate()
    {
        p.n = [1, 2, 4][i % 3];
        p.d = [32, 64, 128][i / 3 % 3];
        let b = vec![1, p.n];
        progs.push((testgen::flash_src(&p), b, false));
    }
    // The model-scale forms: query heads in groups sharing a KV head (a
    // block one group's rows), causal or not.
    for (i, mut p) in (&mut flash)
        .filter(|p| p.heads > 0 && p.form == 0 && !p.lp && p.heads * p.n * p.n <= 16384)
        .take(16)
        .enumerate()
    {
        p.d = [32, 64][i % 2];
        let b = vec![1, p.group];
        progs.push((testgen::flash_src(&p), b, true));
    }
    // A decode step's bare attention.
    for (i, (w, d, c)) in [
        (64u64, 32u64, 16u64),
        (100, 64, 64),
        (256, 128, 32),
        (96, 32, 128),
        (512, 64, 8),
        (48, 128, 4),
    ]
    .into_iter()
    .enumerate()
    {
        let _ = i;
        progs.push((bare_src(w, d, c), vec![1], false));
    }
    // A model's masked decode attention (split windows each skipping their
    // own masked ones: `split-skip`).
    for (h, g, l, d, p) in [
        (4u64, 2u64, 256u64, 32u64, 200u64),
        (8, 4, 512, 64, 300),
        (2, 1, 128, 32, 127),
        (4, 4, 1024, 64, 1000),
        (8, 2, 256, 128, 100),
        (4, 1, 384, 32, 383),
    ] {
        progs.push((masked_src(h, g, l, d, p), vec![1, g], true));
    }
    let results = testgen::par_check(&progs, |i, p| check_lanes(&clang, i, &p.0, &p.1, p.2));
    let mut c = std::collections::BTreeMap::<&str, u64>::new();
    for r in results.into_iter().flatten() {
        *c.entry(r.0).or_default() += r.1;
    }
    eprintln!("lane-stream generated: {c:?}");
    for key in [
        "programs",
        "lane streams",
        "copies>2",
        "split",
        "one row a block",
        "tails",
        "skip",
        "split skip",
        "model-scale",
        "off checked",
        "runs",
    ] {
        assert!(c.get(key).copied().unwrap_or(0) > 0, "{key}: {c:?}");
    }
}
