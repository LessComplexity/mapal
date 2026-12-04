//! window-tiles: generated window programs — 1-D FIRs (unit, strided and
//! dilated signals) and 2-D convolutions (`k÷q`, `k%q` taps) of every small
//! shape, with an optional elementwise epilogue — the class the
//! register-blocked window kernel (`window-tile`) takes, none of them a
//! suite program's shape — at element offsets (a vector load's residue), in
//! `f64`, with a residual epilogue, as a sum of two windows (a linear site),
//! and with a weighted checksum of every output cell.

use proptest::prelude::*;

/// One generated window program.
#[derive(Clone, Debug)]
pub struct WindowProg {
    /// 2-D taps (`rows × cols` outputs over a `(rows + p − 1) × (cols + q −
    /// 1)` image), or a 1-D FIR (`rows` 1).
    pub conv: bool,
    pub rows: u64,
    pub cols: u64,
    /// Tap rows and tap columns (1-D: `q` taps, `p` 1).
    pub p: u64,
    pub q: u64,
    /// 1-D: the signal's lane stride and tap dilation (`s[t·st + k·dil]`).
    pub st: u64,
    pub dil: u64,
    /// The epilogue after the fold: 0 none, 1 relu, 2 `·0.5 + 0.25` (in
    /// the map's body: a `tile-post` site), 3 relu as its own map (an
    /// epilogue group, `firew`'s form), 4 the residual `u + x[t]` (an
    /// epilogue reading memory at the cell), 5 a second window over the same
    /// signal added in the body (`fold + fold`: a nested cell), 6 that
    /// window as its own map and the two maps summed by a third (a linear
    /// site of two terms, `linear_plan`).
    pub epi: u8,
    pub law: [u8; 2],
    /// The window read's element offset (`x[… + off]`: the thread bases'
    /// residue modulo a vector) and the taps' (`w[k + woff]`).
    pub off: u64,
    pub woff: u64,
    /// Every output cell in a weighted checksum (`Σ out[t]·(t % 3 − 1)`,
    /// exact: integers below 2²⁴), beside the five cells printed.
    pub sum: bool,
    /// `f64` signal, taps and folds.
    pub f64: bool,
}

pub fn window_prog_strategy() -> impl Strategy<Value = WindowProg> {
    (
        any::<bool>(),
        prop::sample::select(vec![1u64, 2, 3, 5, 8, 16, 24, 64]),
        prop::sample::select(vec![4u64, 8, 12, 16, 20, 32, 64, 100, 256]),
        1u64..=4,
        1u64..=6,
        prop::sample::select(vec![1u64, 1, 1, 2, 3]),
        prop::sample::select(vec![1u64, 1, 2]),
        0u8..7,
        any::<[u8; 2]>(),
        (
            0u64..=3,
            0u64..=2,
            any::<bool>(),
            prop::sample::select(vec![false, false, false, true]),
        ),
    )
        .prop_map(
            |(conv, rows, cols, p, q, st, dil, epi, law, (off, woff, sum, f64))| WindowProg {
                conv,
                rows: if conv { rows } else { 1 },
                cols: if conv { cols } else { cols * rows.min(24) },
                p: if conv { p } else { 1 },
                q: if conv { q } else { q * 2 + p },
                st: if conv { 1 } else { st },
                dil: if conv { 1 } else { dil },
                epi,
                law,
                off,
                woff,
                sum,
                f64,
            },
        )
}

impl WindowProg {
    /// The fold's taps.
    pub fn k(&self) -> u64 {
        self.p * self.q
    }

    /// The window operand's elements.
    pub fn len(&self) -> u64 {
        self.off
            + match self.conv {
                true => (self.rows + self.p - 1) * (self.cols + self.q - 1),
                false => (self.cols - 1) * self.st + (self.q - 1) * self.dil + 1,
            }
    }

    /// The program's source: the taps and the signal from laws in `-2 ..= 2`
    /// (integer-valued: every order of the sum is exact), the window as a
    /// map over the output's cells folding the taps, five cells printed.
    pub fn src(&self) -> String {
        let (a1, a2) = (
            3 + 2 * u64::from(self.law[0] % 7),
            5 + 2 * u64::from(self.law[1] % 5),
        );
        let (k, n) = (self.k(), self.rows * self.cols);
        let w = self.cols + self.q - 1;
        let at = match self.off {
            0 => String::new(),
            o => format!(" + {o}"),
        };
        let wk = match self.woff {
            0 => "k".to_string(),
            o => format!("k + {o}"),
        };
        let read = match self.conv {
            true => format!("x[(i + k / {q}) * {w} + j + k % {q}{at}]", q = self.q),
            false => format!("x[t * {} + k * {}{at}]", self.st, self.dil),
        };
        let cell = match self.conv {
            true => format!(
                "        t ->\n        t / {c} -> i;\n        t % {c} -> j;\n",
                c = self.cols
            ),
            false => "        t ->\n".to_string(),
        };
        let fold = format!(
            "(0.0, kr) -> fold {{\n            acc, k -> acc + w[{wk}] * {read}\n        }}"
        );
        let body = match self.epi {
            0 => format!("        {fold}\n"),
            1 => format!(
                "        {fold} -> u;\n        (u > 0.0) -> {{\n            -true-> u;\n            -false-> 0.0;\n        }}\n"
            ),
            2 => format!("        {fold} -> u;\n        u * 0.5 + 0.25\n"),
            4 => format!("        {fold} -> u;\n        u + x[t]\n"),
            5 => format!(
                "        {fold} -> u;\n        (0.0, kr) -> fold {{\n            acc, k -> acc + w2[k] * {read}\n        }} -> u2;\n        u + u2\n"
            ),
            _ => format!("        {fold}\n"),
        };
        let mut s = format!(
            "fn main() {{
    {kw} -> iota -> iw;
    iw -> map {{
        t -> (t * {a1} + 13) % 5 - 2 -> widen<f32>
    }} -> w;
    iw -> map {{
        t -> (t * {a2} + 3) % 5 - 2 -> widen<f32>
    }} -> w2;
    {len} -> iota -> ix;
    ix -> map {{
        t -> (t * {a2} + 7) % 5 - 2 -> widen<f32>
    }} -> x;
    {k} -> iota -> kr;
    {n} -> iota -> ic;
    ic -> map {{
{cell}{body}    }} -> y;
",
            len = self.len(),
            kw = k + self.woff
        );
        let out = match self.epi {
            6 => {
                s += &format!(
                    "    ic -> map {{\n{cell}        (0.0, kr) -> fold {{\n            acc, k -> acc + w2[k] * {read}\n        }}\n    }} -> y2;\n    ic -> map {{\n        t -> y[t] + y2[t]\n    }} -> z;\n"
                );
                "z"
            }
            3 => {
                s += "    y -> map {\n        v -> v -> u;\n        (u > 0.0) -> {\n            -true-> u;\n            -false-> 0.0;\n        }\n    } -> z;\n";
                "z"
            }
            _ => "y",
        };
        let last = n - 1;
        for c in [0, last, n / 2, n / 3 + 1, self.cols.min(last)] {
            s += &format!("    {out}[{}] -> println;\n", c.min(last));
        }
        if self.sum {
            s += &format!(
                "    (0.0, ic) -> fold {{\n        acc, t -> t % 3 - 1 -> widen<f32> -> g;\n        acc + {out}[t] * g\n    }} -> cs;\n    cs -> println;\n"
            );
        }
        s += "}\n";
        match self.f64 {
            true => s.replace("f32", "f64"),
            false => s,
        }
    }
}
