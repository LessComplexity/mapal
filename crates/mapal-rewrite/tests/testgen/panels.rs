//! cpu-track `panel-split`: generated packed tile sites — an `m × k · k × c`
//! product whose right operand is the same for every row (the class the host
//! cuts along its column panels, each slice packing the panels it consumes)
//! — none of them a suite program's shape: `c` a few panels wide with a
//! ragged last panel or not, rows below and past the register block with a
//! tail, `k` from one step to a few hundred, the left operand read along `k`
//! or across its rows, an offset into either operand, the product's seed and
//! a second layer reading the first (a network's chained sites), the packed
//! operand copied and updated in place from a product cell after the product
//! (a writer of its storage class the pack must not wait on), in `f32` and
//! `f64`. Operand values are integers in `-2 ..= 2`: every order of every sum
//! is exact, so the interpreter's bits are the oracle.

use proptest::prelude::*;

/// One generated program.
#[derive(Clone, Debug)]
pub struct PanelProg {
    /// Output rows, the panel count (one: below a two-core pool's panels, the
    /// shared pack) and the last panel's missing lanes (`0`: whole panels),
    /// the fold's length.
    pub rows: u64,
    pub panels: u64,
    pub ragged: u64,
    pub k: u64,
    /// `a` read down its columns (`a[kk·rows + i]`), else along its rows.
    pub a_t: bool,
    /// An offset into `a` and `b` (a capture's tail).
    pub off: [u64; 2],
    /// The fold's seed (`0`, `1` or `2`).
    pub seed: u8,
    /// A second layer `y2 = y · b2` (`c × c` weights) reading the first.
    pub layer2: bool,
    pub law: [u8; 2],
    pub f64: bool,
    /// After the product, `mut bu <- b; bu[q] <- y[1]`: an `Update` of `b`'s
    /// storage class that reads the product — it runs after the tile task, so
    /// the pack waiting on it would be a cycle (review of `pack-deps`).
    pub update: bool,
}

pub fn panel_prog_strategy() -> impl Strategy<Value = PanelProg> {
    (
        prop::sample::select(vec![2u64, 3, 4, 5, 7, 8, 9, 13, 16, 21, 33]),
        prop::sample::select(vec![1u64, 1, 2, 3, 4]),
        prop::sample::select(vec![0u64, 0, 1, 7, 33]),
        prop::sample::select(vec![1u64, 2, 3, 8, 17, 64, 100, 257]),
        any::<bool>(),
        prop::sample::select(vec![[0u64, 0], [0, 0], [3, 0], [0, 5], [11, 2]]),
        0u8..3,
        prop::bool::weighted(0.3),
        any::<[u8; 2]>(),
        prop::bool::weighted(0.25),
        prop::bool::weighted(0.3),
    )
        .prop_map(
            |(rows, panels, ragged, k, a_t, off, seed, layer2, law, f64, update)| PanelProg {
                rows,
                panels,
                ragged,
                k,
                a_t,
                off,
                seed,
                layer2,
                law,
                f64,
                update,
            },
        )
}

impl PanelProg {
    /// The site's lanes for a panel `tj` lanes wide.
    pub fn c(&self, tj: u64) -> u64 {
        self.panels * tj - self.ragged.min(tj - 1)
    }

    /// The program: operands from laws in `-2 ..= 2`, the product as a map
    /// over its `rows × c` cells folding `k` (and the second layer over the
    /// first), five cells and a weighted checksum of every cell printed.
    pub fn src(&self, tj: u64) -> String {
        let (r, k, c) = (self.rows, self.k, self.c(tj));
        let (oa, ob) = (self.off[0], self.off[1]);
        let (la, lb) = (
            3 + 2 * u64::from(self.law[0] % 7),
            5 + 2 * u64::from(self.law[1] % 5),
        );
        let t = if self.f64 { "f64" } else { "f32" };
        let a_at = match self.a_t {
            true => format!("a[{oa} + kk * {r} + i]"),
            false => format!("a[{oa} + i * {k} + kk]"),
        };
        let layer = |name: &str, x: &str, w: &str, kd: u64, wo: u64| {
            format!(
                "    cells -> map {{
        e ->
        e / {c} -> i;
        e % {c} -> j;
        ({seed}.0, k{kd}) -> fold {{
            acc, kk -> acc + {x} * {w}[{wo} + kk * {c} + j]
        }}
    }} -> {name};
",
                seed = self.seed
            )
        };
        let mut s = format!(
            "fn main() {{
    {na} -> iota -> ia;
    ia -> map {{
        t -> (t * {la} + 1) % 5 - 2 -> widen<{t}>
    }} -> a;
    {nb} -> iota -> ib;
    ib -> map {{
        t -> (t * {lb} + 2) % 5 - 2 -> widen<{t}>
    }} -> b;
    {k} -> iota -> k{k};
    {n} -> iota -> cells;
",
            na = oa + r * k,
            nb = ob + k * c,
            n = r * c,
        );
        s.push_str(&layer("y", &a_at, "b", k, ob));
        let out = if self.layer2 {
            s.push_str(&format!(
                "    {nw} -> iota -> iw;
    iw -> map {{
        t -> (t * {lb} + 3) % 5 - 2 -> widen<{t}>
    }} -> b2;
",
                nw = c * c
            ));
            if k != c {
                s.push_str(&format!("    {c} -> iota -> k{c};\n"));
            }
            s.push_str(&layer("y2", &format!("y[i * {c} + kk]"), "b2", c, 0));
            "y2"
        } else {
            "y"
        };
        if self.update {
            let q = ob + 1;
            s.push_str(&format!(
                "    mut bu: [{t}; {nb}] <- b;
    bu[{q}] <- y[1];
    bu[{q}] -> println;
    bu[{ob}] -> println;
",
                nb = ob + k * c
            ));
        }
        let n = r * c;
        for cell in [0, 1, c - 1, n / 2, n - 1] {
            s.push_str(&format!("    {out}[{cell}] -> println;\n"));
        }
        // Every cell, weighted by its index mod 3 (−1, 0, 1): exact.
        s.push_str(&format!(
            "    (0.0, cells) -> fold {{
        acc, q -> q % 3 - 1 -> widen<{t}> -> g;
        acc + {out}[q] * g
    }} -> cs;
    cs -> println;
}}
"
        ));
        s
    }
}
