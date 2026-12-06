//! Programs of every generator family (bounded draws a family), as sources
//! or as built graphs, for the invariants of `flow_plan` to be checked on.

use mapal_ir::CategoryIr;

use super::testgen;

pub type Build = Box<dyn Fn() -> CategoryIr + Send + Sync>;

pub enum Item {
    Src(String),
    Built(Build),
}

pub fn families() -> Vec<(&'static str, Vec<Item>)> {
    use testgen as g;
    let mut out: Vec<(&'static str, Vec<Item>)> = Vec::new();
    macro_rules! src {
        ($name:expr, $n:expr, $seed:expr, $strat:expr, |$p:ident| $text:expr) => {{
            let items = g::draw(|| $strat, $seed, $n)
                .into_iter()
                .map(|$p| Item::Src($text))
                .collect();
            out.push(($name, items));
        }};
    }
    macro_rules! built {
        ($name:expr, $n:expr, $seed:expr, $strat:expr, |$p:ident| $ir:expr) => {{
            let items = g::draw(|| $strat, $seed, $n)
                .into_iter()
                .map(|$p| Item::Built(Box::new(move || $ir)))
                .collect();
            out.push(($name, items));
        }};
    }
    built!("script", 24, 1, g::prog_strategy(false, false), |p| {
        g::build(&p).ir
    });
    built!(
        "script-trap-free",
        24,
        2,
        g::prog_strategy(true, false),
        |p| g::build(&p).ir
    );
    built!("script-open", 8, 3, g::prog_strategy(true, true), |p| {
        g::build(&p).ir
    });
    built!("carry-prog", 16, 4, g::carry_prog_strategy(true), |p| {
        g::build(&p).ir
    });
    built!(
        "effect-guard",
        16,
        5,
        g::effect_guard_prog_strategy(false),
        |p| g::build(&p).ir
    );
    built!("effect-prog", 16, 6, g::effect_prog_strategy(), |p| p
        .build());
    src!(
        "device",
        8,
        7,
        g::device_prog_strategy(),
        |p| g::device_src(&p)
    );
    src!("chain", 8, 8, g::chain_strategy(), |p| p.source());
    src!("wide-chain", 8, 9, g::wide_chain_strategy(), |p| p.source());
    src!("read-chain", 8, 10, g::read_chain_strategy(), |p| p
        .source());
    src!("twin", 8, 11, g::twin_prog_strategy(), |p| g::twin_src(
        &p, true, None
    ));
    src!("twin-number", 8, 12, g::twin_number_strategy(), |p| {
        g::twin_src(&p, true, None)
    });
    src!("recur", 10, 13, g::recur_prog_strategy(), |p| g::recur_src(
        &p
    ));
    src!("radix", 8, 14, g::radix_prog_strategy(), |p| g::radix_src(
        &p
    )
    .0);
    src!("tf32", 6, 15, g::tf32_prog_strategy(), |p| g::tf32_src(&p)
        .0);
    src!("geom", 8, 16, g::geom_prog_strategy(), |p| g::geom_src(&p)
        .0);
    src!("tile", 8, 17, g::tile_prog_strategy(), |p| g::tile_src(
        &p, false
    )
    .0);
    src!("zero", 8, 18, g::zero_prog_strategy(), |p| g::zero_src(&p));
    src!("hz", 8, 19, g::hz_prog_strategy(), |p| g::hz_src(&p));
    src!("calls", 8, 20, g::calls_prog_strategy(), |p| g::hz_src(&p));
    src!("long-row", 6, 21, g::long_row_strategy(), |p| {
        g::long_row_src(&p)
    });
    src!("decode", 6, 22, g::decode_strategy(), |p| {
        g::decode_prog_src(&p)
    });
    src!("prefill", 6, 23, g::prefill_strategy(), |p| {
        g::prefill_prog_src(&p)
    });
    src!("carry", 6, 24, g::carry_strategy(), |p| g::carry_prog_src(
        &p
    ));
    src!("block", 6, 25, g::block_strategy(), |p| g::block_src(
        &p, true
    ));
    src!("clock-calls", 8, 26, g::clock_calls_strategy(), |p| p.src());
    src!("label", 8, 27, g::label_prog_strategy(), |p| p.source());
    src!("str-guard", 8, 28, g::str_guard_prog_strategy(), |p| p
        .source());
    src!("guide-forms", 8, 29, g::guide_forms_strategy(), |p| p.src());
    src!("guard-nest", 8, 30, g::guard_nest_strategy(), |p| p.src());
    src!("narrow", 6, 31, g::narrow_prog_strategy(), |p| {
        g::narrow_src(&p).0
    });
    src!("half", 6, 32, g::half_prog_strategy(), |p| g::half_src(&p)
        .0);
    src!("shared-cell", 6, 33, g::shared_cell_strategy(), |p| {
        g::shared_cell_src(&p)
    });
    src!("shared-store", 6, 34, g::shared_store_strategy(), |p| {
        g::shared_store_src(&p).0
    });
    src!("trip-unit", 6, 35, g::trip_unit_strategy(), |p| p.src());
    // A drawn attention program without heads, or past the size the sibling
    // stream tests bound it at, is no program of the family.
    for (name, seed, text) in [
        ("flash", 36, g::flash_src as fn(&g::FlashProg) -> String),
        (
            "flash-loop",
            37,
            g::flash_loop_src as fn(&g::FlashProg) -> String,
        ),
    ] {
        let items = g::draw(g::flash_strategy, seed, 24)
            .into_iter()
            .filter(|p| p.heads > 0 && p.heads * p.n * p.n <= 16384)
            .take(4)
            .map(|p| Item::Src(text(&p)))
            .collect();
        out.push((name, items));
    }
    src!("kdec", 4, 38, g::kdec_strategy(), |p| g::kdec_src(&p));
    src!("f8", 6, 39, g::f8_prog_strategy(), |p| g::f8_src(&p).0);
    src!("history", 6, 40, g::history_strategy(), |p| {
        g::history_prog_src(&p)
    });
    src!("gemv", 6, 41, g::gemv_prog_strategy(), |p| g::gemv_src(&p));
    src!("kgroup", 6, 42, g::kgroup_prog_strategy(), |p| p.src());
    src!("nest-arrays", 8, 43, g::nest_arrays_strategy(), |p| p.src());
    src!("generic", 8, 44, g::generic_prog_strategy(), |p| p.source());
    src!("split", 6, 45, g::split_prog_strategy(), |p| g::split_src(
        &p
    )
    .0);
    src!("wgmma", 6, 46, g::wgmma_prog_strategy(), |p| g::wgmma_src(
        &p
    )
    .0);
    src!("wgmma16", 6, 47, g::wgmma16_prog_strategy(), |p| {
        g::wgmma16_src(&p).0
    });
    src!("exp", 6, 48, g::exp_prog_strategy(), |p| g::exp_src(&p));
    src!("math", 6, 49, g::math_prog_strategy(), |p| g::math_src(&p));
    src!("gemm", 6, 50, g::gemm_prog_strategy(), |p| g::gemm_src(&p)
        .0);
    src!("format", 6, 51, g::format_prog_strategy(), |p| p.source());
    src!("widen-law", 6, 52, g::widen_law_strategy(), |p| p
        .source("to"));
    src!("panel", 6, 53, g::panel_prog_strategy(), |p| p.src(8));
    src!("onto", 6, 54, g::onto_prog_strategy(), |p| g::onto_src(&p));
    src!("bounds-fuzz", 6, 55, g::bounds_fuzz_strategy(), |p| {
        g::bounds_fuzz_src(&p)
    });
    src!("host-par", 6, 56, g::host_par_strategy(), |p| {
        g::host_par_src(&p)
    });
    src!("layer", 4, 57, g::layer_strategy(), |p| g::layer_prog_src(
        &p
    ));
    src!("slice", 4, 58, g::slice_strategy(), |p| g::slice_prog_src(
        &p
    ));
    src!("glue", 6, 59, g::glue_strategy(), |p| p.src());
    src!("near-end", 6, 60, g::near_end_strategy(), |p| {
        g::near_end_src(&p)
    });
    src!("window", 6, 61, g::window_prog_strategy(), |p| p.src());
    src!("effect-arms", 12, 62, g::effect_arms_strategy(), |p| p
        .src());
    out
}
