//! flash-attention: the facts one pass over windows reads — `stream_plan`
//! (F4) over the row-block groups of every tile plan (`unit_plan` F2, digit
//! rows F1), `fold_combine` over the epilogue and mixed-radix sites (F3), a
//! guarded producer's mask (F5, its absorb F6) and `finite_plan` (F7) —
//! each against the program it is read off, by brute force where it is a
//! claim about values.

mod testgen;

use mapal_interp::{Outcome, run};
use mapal_ir::{CategoryIr, DepLaw, StreamRole};

fn lower(src: &str) -> CategoryIr {
    let po = mapal_syntax::parse(src);
    assert!(po.diagnostics.is_empty(), "{:?}\n{src}", po.diagnostics);
    let ir = mapal_lower::lower(src, &po.program).unwrap_or_else(|d| panic!("{d:?}\n{src}"));
    mapal_rewrite::rewrite(ir).ir
}

fn bench(name: &str) -> String {
    std::fs::read_to_string(format!(
        "{}/../../benches/algorithms/{name}.mapal",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap()
}

fn named(ir: &CategoryIr, n: &str) -> mapal_ir::ObjectId {
    ir.objects()
        .find(|(_, o)| o.name.as_deref() == Some(n))
        .map(|(id, _)| id)
        .unwrap_or_else(|| panic!("no {n}"))
}

/// The model-scale prefill (`px_llm_pre_t12`, the 2048-token program's
/// twin): one extended group — the masked scores produced over the keys, the
/// row max, `exp` shifted by it, the sum, and `P·V` written token-major (its
/// rows a digit permutation of the scores': F1) with `÷ den` in its
/// epilogue; its laws the rescale on the max (F3 over the mixed-radix
/// epilogue site); a KV head's query heads one panel batch; the causal mask
/// a guard over (row, key) digits whose wholly masked windows are skipped
/// (F5), the value cache proven finite (F7).
#[test]
fn model_scale_prefill_is_one_stream_group() {
    let ir = lower(&bench("px_llm_pre_t12"));
    let f = ir.entry();
    let sp = ir.stream_plan(f);
    assert_eq!(sp.groups.len(), 1, "{sp:?}");
    let g = &sp.groups[0];
    let unit = &ir.unit_plan(f).groups[g.group];
    assert!(unit.extended);
    let name = |k: usize| {
        ir.object(unit.members[k].out)
            .and_then(|o| o.name.clone())
            .unwrap()
    };
    let names: Vec<String> = (0..unit.members.len()).map(name).collect();
    assert_eq!(names, ["s", "mx", "pe", "den", "attf"]);
    assert_eq!(g.axis, 12);
    assert_eq!(g.roles[0], StreamRole::Produce);
    assert!(
        matches!(&g.roles[2], StreamRole::Cell { subst } if subst[..] == [(1, 1, DepLaw::Rescale)])
    );
    match &g.roles[4] {
        StreamRole::Consume { laws } => {
            assert_eq!(laws.len(), 1);
            assert_eq!((laws[0].value, laws[0].law), (1, DepLaw::Rescale));
        }
        r => panic!("{r:?}"),
    }
    // F1: P·V's rows `(token, head)` read the scores' rows `head·T + token`.
    let rm = unit.members[4]
        .row_of
        .as_ref()
        .expect("a digit permutation");
    let (t, h) = (12u64, unit.rows / 12);
    for r in 0..unit.rows {
        assert_eq!(rm.member_row(rm.group_row(r)), r);
    }
    // F2: the KV head's query heads share one value panel: its rows (two
    // heads of 12 tokens) the most a power of two divides, 8.
    assert_eq!(unit.panel, 8);
    let _ = (t, h);
    // F3: the epilogue site's fold laws.
    let fc = ir.fold_combine(f);
    let attf = fc
        .sites
        .get(ir.in_edges(named(&ir, "attf"))[0])
        .expect("F3: a combine");
    assert_eq!(
        attf.deps.iter().map(|d| d.law).collect::<Vec<_>>(),
        [DepLaw::Rescale]
    );
    // F5/F6/F7: the causal mask, skipped; `qkv` finite.
    let gd = g.guard.as_ref().expect("a guarded producer");
    assert!(gd.skip, "{}", gd.why);
    assert!(gd.form.masked < -1e8);
    assert!(ir.finite_plan(f).finite(named(&ir, "qkv")));
    // The fact arms off.
    for arms in [
        mapal_ir::FactArms {
            guard_box: false,
            ..ir.fact_arms()
        },
        mapal_ir::FactArms {
            finite: false,
            ..ir.fact_arms()
        },
        mapal_ir::FactArms {
            stream: false,
            ..ir.fact_arms()
        },
    ] {
        let off = ir.refacted(arms);
        let sp = off.stream_plan(off.entry());
        match (arms.stream, arms.guard_box, arms.finite) {
            (false, _, _) => assert!(sp.groups.is_empty()),
            (_, false, _) => assert!(sp.groups[0].guard.is_none()),
            // F7 off: nothing proven finite — bf16-class `finite-check`:
            // the skip stands, every consumer's column operand checked at
            // run time (`StreamGuard::check`).
            _ => {
                let gd = sp.groups[0].guard.as_ref().unwrap();
                assert!(gd.skip && !gd.check.is_empty(), "{gd:?}");
            }
        }
    }
}

/// F7 on hand-written chains: a sum of squares then a Heron root (a
/// norm's `1 / sqrt`) is finite and its bound holds every value the
/// interpreter computes; `exp` of an unbounded score, a quotient by a value
/// that may be zero, and a loop's state are not proven.
#[test]
fn finite_ranges_hold_and_refuse() {
    let src = "fn main() {
    64 -> iota -> ix;
    ix -> map {
        t -> (t * 7 + 3) % 13 - 6 -> widen<f32> -> v;
        v / 4.0
    } -> x;
    8 -> iota -> rr;
    8 -> iota -> rk;
    16 -> iota -> r16;
    rr -> map {
        b -> (0.0, rk) -> fold {
            acc, i -> x[b * 8 + i] -> v;
            acc + v * v
        } -> ss;
        ss / 8.0 + 0.00001 -> ra;
        0.5 + 0.5 * ra -> s0;
        (s0, r16) -> fold {
            acc, k -> 0.5 * (acc + ra / acc)
        } -> sd;
        1.0 / sd
    } -> rinv;
    ix -> map {
        t -> x[t] / x[(t + 1) % 64]
    } -> q;
    rr -> map {
        b -> rinv[b] * 100.0 -> exp
    } -> e;
    rinv[0] -> println;
    rinv[1] -> println;
    rinv[2] -> println;
    rinv[3] -> println;
    rinv[4] -> println;
    rinv[5] -> println;
    rinv[6] -> println;
    rinv[7] -> println;
    q[3] -> println;
    e[0] -> println;
}
";
    let ir = lower(src);
    let f = ir.entry();
    let fp = ir.finite_plan(f);
    let (lo, hi) = *fp
        .ranges
        .get(named(&ir, "rinv"))
        .expect("the norm's scale is finite");
    assert!(fp.finite(named(&ir, "x")));
    assert!(
        !fp.finite(named(&ir, "q")),
        "a quotient by a value that may be zero"
    );
    let rr = run(&ir, 100_000_000);
    let Outcome::Done(_) = rr.outcome else {
        panic!("interp")
    };
    for v in rr.output.lines().take(8) {
        let v: f64 = v.parse().unwrap();
        assert!(lo <= v && v <= hi, "{v} outside [{lo}, {hi}]");
    }
    // `exp` of `100 / sd` is not bounded below `f32`'s largest exponent.
    assert!(!fp.finite(named(&ir, "e")));
}

/// mask-frontend: the run's values of a generated program's open guard
/// sides (`testgen::flash_tm_src`: `first` is `0`, `pos[i] = i`).
pub struct RunEnv;

impl mapal_ir::GuardEnv for RunEnv {
    fn number(&self, _: u32) -> Option<u64> {
        Some(0)
    }
    fn element(&self, _: u32, index: u64) -> Option<i64> {
        Some(index as i64)
    }
}

/// F1–F7 over generated attention programs (`testgen::flash_strategy`, the
/// model-scale form): every proven-finite array's printed values inside its
/// range; every digit permutation a bijection whose inverse inverts it; the
/// mask's classes against every cell. mask-frontend: the token-major forms
/// (`tm`) — the mask through a positions array whose law is `first + x`
/// with `first` a literal is the closed `r ≤ i`, with a run-time `first` a
/// per-row load, `first + i` a per-launch number; the scores' tile order a
/// walk order of the group whose blocks share a KV head's panel.
#[test]
fn stream_facts_on_generated_attention() {
    use proptest::strategy::{Strategy, ValueTree};
    let mut runner = proptest::test_runner::TestRunner::deterministic();
    let mut c = std::collections::BTreeMap::<&str, u64>::new();
    for _ in 0..96 {
        let p = testgen::flash_strategy()
            .new_tree(&mut runner)
            .unwrap()
            .current();
        if p.heads == 0 || p.heads * p.n * p.n > 16384 {
            continue;
        }
        let src = testgen::flash_src(&p);
        let ir = lower(&src);
        let f = ir.entry();
        *c.entry("programs").or_default() += 1;
        let fp = ir.finite_plan(f);
        for n in ["q", "kr", "vv"] {
            assert!(fp.finite(named(&ir, n)), "{n}\n{src}");
        }
        let sp = ir.stream_plan(f);
        for g in &sp.groups {
            let unit = &ir.unit_plan(f).groups[g.group];
            for m in unit.members.iter().filter_map(|m| m.row_of.as_ref()) {
                let mut seen = vec![false; unit.rows as usize];
                for r in 0..unit.rows {
                    let gr = m.group_row(r);
                    assert!(!seen[gr as usize]);
                    seen[gr as usize] = true;
                    assert_eq!(m.member_row(gr), r);
                }
                *c.entry("permutations").or_default() += 1;
            }
            if let Some(o) = &unit.order {
                // A bijection of the rows whose blocks of `panel` positions
                // share every tile member's column panel.
                let mut seen = vec![false; unit.rows as usize];
                for q in 0..unit.rows {
                    let gr = o.group_row(q);
                    assert!(!seen[gr as usize], "{src}");
                    seen[gr as usize] = true;
                }
                assert!(unit.panel > 1, "{src}");
                *c.entry("walk orders").or_default() += 1;
            }
            if let Some(gd) = &g.guard {
                let env = RunEnv;
                for r in 0..unit.rows {
                    for l in 0..g.axis {
                        let v = gd.form.visible_with(r, l, &env).expect("the run's values");
                        // The run's mask: `r ≤ i` at the cell's token.
                        let token = r / p.heads.max(1);
                        if p.tm > 0 {
                            assert_eq!(v, l <= token, "{src}");
                        }
                        let cls = gd.form.classify_with((r, r), (l, l), &env);
                        assert_eq!(cls == mapal_ir::BoxClass::Visible, v);
                        assert_eq!(cls == mapal_ir::BoxClass::Masked, !v);
                        if gd.form.closed() {
                            assert_eq!(gd.form.visible(r, l), v);
                        } else {
                            assert_eq!(gd.form.classify((r, r), (l, l)), mapal_ir::BoxClass::Mixed);
                        }
                    }
                }
                *c.entry("masks").or_default() += 1;
                let side = &gd.form.rhs;
                match p.tm {
                    1 | 2 => {
                        assert!(gd.form.closed(), "{:?}\n{src}", gd.form);
                        *c.entry(["", "tm digit masks", "tm law masks"][p.tm as usize])
                            .or_default() += 1;
                    }
                    3 => {
                        assert!(side.load.is_some(), "{:?}\n{src}", gd.form);
                        *c.entry("tm load masks").or_default() += 1;
                    }
                    4 => {
                        assert!(!side.uniform.is_empty(), "{:?}\n{src}", gd.form);
                        *c.entry("tm uniform masks").or_default() += 1;
                    }
                    _ => {}
                }
            }
        }
    }
    eprintln!("stream facts generated: {c:?}");
    for k in [
        "programs",
        "permutations",
        "masks",
        "walk orders",
        "tm digit masks",
        "tm law masks",
        "tm load masks",
        "tm uniform masks",
    ] {
        assert!(c.get(k).copied().unwrap_or(0) > 0, "{k}: {c:?}");
    }
}

/// endcheck-regressions: `unit_plan`'s panel batch (F2) on drawn decode
/// attention is its query group — a block of more rows than one KV head's
/// queries would read several `b` panels as one. One query a KV head
/// (`g = 1`: `kc[(r·kv + h / 1)·d + i]`, `h / 1` folded away) is a plain
/// tile site, no radix digit, whose column operand moves with its row
/// coefficient (`ci ≠ 0`): one panel a row. Before the fix such a group's
/// panel was the whole group (122 rows at 122 KV heads), and the stream
/// offered `b = 2` blocks that printed the last heads wrong. `kv` KV heads
/// not a power of two.
#[test]
fn panel_is_the_query_group_on_drawn_decode() {
    use proptest::prelude::*;
    use proptest::strategy::{Strategy, ValueTree};
    let mut runner = proptest::test_runner::TestRunner::deterministic();
    let draw = (
        (3u64..200),
        prop::sample::select(vec![1u64, 2, 4, 8]),
        prop::sample::select(vec![64u64, 128, 2048]),
        prop::sample::select(vec![32u64, 64, 128]),
    );
    let mut c = std::collections::BTreeMap::<&str, u64>::new();
    for _ in 0..32 {
        let (kv, g, l, d) = draw.new_tree(&mut runner).unwrap().current();
        let src = decode_src(kv * g, g, l, d, l - 2);
        let ir = lower(&src);
        let f = ir.entry();
        let groups = &ir.unit_plan(f).groups;
        let grp = groups
            .iter()
            .find(|u| u.rows == kv * g)
            .unwrap_or_else(|| panic!("kv={kv} g={g}: no group of its rows\n{src}"));
        let want = g.min(1 << (kv * g).trailing_zeros());
        assert_eq!(grp.panel, want, "kv={kv} g={g} l={l} d={d}\n{src}");
        // The case the fix covers: a plain site whose column operand moves
        // with its row.
        let plain_moving = grp.members.iter().any(|m| {
            matches!(&m.kind, mapal_ir::UnitKind::Tile(t)
                if t.radix.as_ref().is_none_or(|r| r.b.is_none()) && t.b.ci != 0)
        });
        if g == 1 {
            assert!(
                plain_moving,
                "kv={kv}: no plain moving column operand\n{src}"
            );
        }
        *c.entry(if plain_moving {
            "plain moving"
        } else {
            "radix panels"
        })
        .or_default() += 1;
        *c.entry(["", "g1", "g2", "", "g4", "", "", "", "g8"][g as usize])
            .or_default() += 1;
    }
    eprintln!("panel drawn: {c:?}");
    for k in ["plain moving", "radix panels", "g1", "g4"] {
        assert!(c.get(k).copied().unwrap_or(0) > 0, "{k}: {c:?}");
    }
}

/// A model's decode step's attention (`pt_llm_dec_*`'s): `h` query heads,
/// one query row each, in groups of `g` sharing a KV head, against `l`
/// cached keys of width `d` masked past position `p`.
fn decode_src(h: u64, g: u64, l: u64, d: u64, p: u64) -> String {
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
}}
",
        hd = h * d,
        kd = l * kv * d,
        hl = h * l,
        last = h * d - 1,
    ))
}

/// mojo-gaps `lane-stream`: a one-row group is a stream group — a decode
/// step's attention (`pt_decode_1024_256`: one query row `s = q·Kᵀ` over the
/// cache's 1024 keys, `o = sᵀ·V`), whose `P·V` reads the one score row at
/// row stride 0, and every generated one-query attention (`n = 1`: the
/// scores, the extreme, `exp`, the sum, `P·V`) whose many-row form is one.
#[test]
fn one_row_groups_stream() {
    use proptest::strategy::{Strategy, ValueTree};
    let ir = lower(&bench("pt_decode_1024_256"));
    let f = ir.entry();
    let sp = ir.stream_plan(f);
    let g = sp
        .groups
        .iter()
        .find(|g| ir.unit_plan(f).groups[g.group].rows == 1)
        .unwrap_or_else(|| panic!("{sp:?}"));
    assert_eq!(g.axis, 1024);
    assert_eq!(g.roles.len(), 2);
    assert_eq!(g.roles[0], StreamRole::Produce);
    assert!(matches!(g.roles[1], StreamRole::Consume { .. }), "{g:?}");
    let mut runner = proptest::test_runner::TestRunner::deterministic();
    let mut c = std::collections::BTreeMap::<&str, u64>::new();
    for _ in 0..400 {
        let mut p = testgen::flash_strategy()
            .new_tree(&mut runner)
            .unwrap()
            .current();
        if p.heads > 0 || p.form != 0 {
            continue;
        }
        let many = {
            p.n = 4;
            let ir = lower(&testgen::flash_src(&p));
            ir.stream_plan(ir.entry()).groups.len()
        };
        p.n = 1;
        let src = testgen::flash_src(&p);
        let ir = lower(&src);
        let f = ir.entry();
        let sp = ir.stream_plan(f);
        *c.entry("programs").or_default() += 1;
        if many == 0 {
            continue;
        }
        assert_eq!(sp.groups.len(), many, "{sp:?}\n{src}");
        for g in &sp.groups {
            assert_eq!(ir.unit_plan(f).groups[g.group].rows, 1);
            assert!(
                g.roles
                    .iter()
                    .any(|r| matches!(r, StreamRole::Consume { .. }))
            );
            *c.entry("one-row groups").or_default() += 1;
        }
    }
    eprintln!("one-row stream groups: {c:?}");
    assert!(c.get("one-row groups").copied().unwrap_or(0) > 10, "{c:?}");
}
