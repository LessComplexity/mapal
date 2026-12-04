//! window-tiles `clock-fence`: the clock epoch of every morphism
//! (`CategoryIr::clock_epoch`) and map fusion fenced by it — a map before a
//! clock read never fuses into one after it (the fused map would run the
//! earlier one's work inside the timed region), maps on one side still fuse,
//! and the OFF arm (`RewriteOpts { clock_fence: false }`) fuses across. The
//! interpreter's output is the same on every arm.

use mapal_interp::run;
use mapal_ir::{CategoryIr, Operation};
use mapal_rewrite::{RewriteOpts, rewrite_opts};

fn lower(src: &str) -> CategoryIr {
    let po = mapal_syntax::parse(src);
    assert!(po.diagnostics.is_empty(), "{:?}", po.diagnostics);
    mapal_lower::lower(src, &po.program).expect("lowers")
}

/// The entry function's maps over an array (not the bodies' own).
fn maps(ir: &CategoryIr) -> usize {
    let f = ir.entry();
    ir.topo_order(f)
        .into_iter()
        .filter(|&m| matches!(ir.morphism(m).map(|x| &x.op), Some(Operation::Map { .. })))
        .count()
}

const SRC: &str = "fn main() {
    64 -> iota -> i;
    i -> map {
        t -> (t * 7 + 3) % 11 -> widen<f32>
    } -> a;
    a -> map {
        v -> v * 2.0
    } -> b;
    () -> time -> t0;
    b -> map {
        v -> v + 1.0
    } -> c;
    c -> map {
        v -> v * 0.5
    } -> d;
    () -> time -> t1;
    d[0] -> println;
    d[63] -> println;
}
";

#[test]
fn clock_epochs_count_the_reads_before_each_morphism() {
    let ir = lower(SRC);
    let f = ir.entry();
    let ep = ir.clock_epoch(f);
    let order = ir.topo_order(f);
    let times: Vec<usize> = order
        .iter()
        .enumerate()
        .filter(|(_, m)| ir.morphism(**m).map(|x| &x.op) == Some(&Operation::TimeMs))
        .map(|(i, _)| i)
        .collect();
    assert_eq!(times.len(), 2);
    for (i, m) in order.iter().enumerate() {
        let want = times.iter().filter(|&&t| t < i).count() as u32;
        assert_eq!(ep[*m], want, "position {i}");
    }
}

#[test]
fn map_fusion_never_crosses_a_clock_read() {
    let ir = lower(SRC);
    let want = run(&ir, 1_000_000).output;
    let on = rewrite_opts(lower(SRC), RewriteOpts::default()).ir;
    let off = rewrite_opts(lower(SRC), RewriteOpts { clock_fence: false }).ir;
    // Fenced: `a ∘ i`, `b ∘ a` fuse before the read and `d ∘ c` after it —
    // two maps; across: one.
    assert_eq!(maps(&on), 2, "fenced");
    assert_eq!(maps(&off), 1, "across");
    assert_eq!(run(&on, 1_000_000).output, want);
    assert_eq!(run(&off, 1_000_000).output, want);
}
