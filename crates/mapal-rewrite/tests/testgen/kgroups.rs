//! fill-along-k: generated programs whose tile sites are under-filled
//! GEMV-shaped folds — few output cells against a long `k`, the class the
//! one-cell kernel's `k-groups` form cuts along its fold inside the block —
//! none of them a suite program's shape: a whole site (rows 1–4, lanes along
//! the weights' rows or across them, an epilogue in the body or as its own
//! map), and a decode-shaped loop whose carried rows change one a trip (the
//! site's retained row pass, `x[t] · W` each trip), in `f32` and `f64`.
//! Values are integers in `-2 ..= 2`: every order of every sum is exact.
//! The fold's seed is drawn too (`0`, `1` or `2`): a cut fold adds it once
//! (only its first group or partition takes it).

use proptest::prelude::*;

/// One generated program.
#[derive(Clone, Debug)]
pub struct KGroupProg {
    /// Output rows and lanes of the site, its fold's length.
    pub rows: u64,
    pub c: u64,
    pub k: u64,
    /// The weights read across their rows (`w[j·k + kk]`: a lane's run along
    /// `k`), else down them (`w[kk·c + j]`: lanes adjacent).
    pub across: bool,
    /// The site as the retained row of a decode-shaped loop: `rows` trips,
    /// trip `t` rewriting row `t` of the carried `x` and folding every row.
    pub looped: bool,
    /// The epilogue: 0 none, 1 `+ b[j]` in the map's body (a `tile-post`
    /// site), 2 relu as its own map (an epilogue group).
    pub epi: u8,
    pub law: [u8; 2],
    pub f64: bool,
}

pub fn kgroup_prog_strategy() -> impl Strategy<Value = KGroupProg> {
    (
        prop::sample::select(vec![1u64, 1, 2, 3, 4]),
        prop::sample::select(vec![8u64, 16, 24, 32, 40, 64, 96, 128, 256]),
        prop::sample::select(vec![2u64, 6, 16, 24, 64, 96, 128, 256, 384, 512]),
        any::<bool>(),
        prop::sample::select(vec![false, false, true]),
        0u8..3,
        any::<[u8; 2]>(),
        prop::sample::select(vec![false, false, false, true]),
    )
        .prop_map(|(rows, c, k, across, looped, epi, law, f64)| KGroupProg {
            rows: if looped { rows.max(2) } else { rows },
            c,
            k,
            across,
            looped,
            epi: if looped { 0 } else { epi },
            law,
            f64,
        })
}

impl KGroupProg {
    /// The fold's seed (`0`, `1` or `2`), from `law`'s high bits.
    pub fn seed(&self) -> u8 {
        (self.law[0] / 7) % 3
    }

    /// The program's source: the weights and rows from laws in `-2 ..= 2`,
    /// the site as a map over its `rows × c` cells folding `k`, five cells
    /// and a weighted checksum of every cell printed.
    pub fn src(&self) -> String {
        let (a1, a2) = (
            3 + 2 * u64::from(self.law[0] % 7),
            5 + 2 * u64::from(self.law[1] % 5),
        );
        let (r, c, k) = (self.rows, self.c, self.k);
        let (n, rk) = (r * c, r * k);
        let w = match self.across {
            true => format!("w[j * {k} + kk]"),
            false => format!("w[kk * {c} + j]"),
        };
        let fold = format!(
            "e / {c} -> i;\n{ind}e % {c} -> j;\n{ind}({seed}.0, kr) -> fold {{\n{ind}    acc, kk -> acc + x[i * {k} + kk] * {w}\n{ind}}}",
            seed = self.seed(),
            ind = if self.looped {
                "                    "
            } else {
                "        "
            }
        );
        let mut s = format!(
            "fn main() {{
    {kc} -> iota -> iw;
    iw -> map {{
        t -> (t * {a1} + 13) % 5 - 2 -> widen<f32>
    }} -> w;
    {c} -> iota -> ib;
    ib -> map {{
        t -> (t * {a2} + 1) % 5 - 2 -> widen<f32>
    }} -> b;
    {rk} -> iota -> ix;
    {k} -> iota -> kr;
    {n} -> iota -> ic;
    {c} -> iota -> jc;
    {r} -> iota -> rr;
",
            kc = k * c,
        );
        let out = match self.looped {
            false => {
                s += &format!(
                    "    ix -> map {{\n        t -> (t * {a2} + 7) % 5 - 2 -> widen<f32>\n    }} -> x;\n"
                );
                let body = match self.epi {
                    1 => format!("        {fold} -> u;\n        u + b[j]\n"),
                    _ => format!("        {fold}\n"),
                };
                s += &format!("    ic -> map {{\n        e ->\n{body}    }} -> y;\n");
                match self.epi {
                    2 => {
                        s += "    y -> map {\n        v -> v -> u;\n        (u > 0.0) -> {\n            -true-> u;\n            -false-> 0.0;\n        }\n    } -> z;\n";
                        "z"
                    }
                    _ => "y",
                }
            }
            true => {
                // decode-shaped: trip `t` rewrites row `t` of `x` (the rest
                // its own previous value: a one-row delta), then folds every
                // row against the weights and sums the rows into `o`.
                s += &format!(
                    "    (0.0, {rk}) -> fill -> x0;
    (0.0, {c}) -> fill -> o0;
    mut x: [f32; {rk}] <- x0;
    mut o: [f32; {c}] <- o0;
    mut t: i32 <- 0;
    loop {{
        (t < {r}) -> {{
            -true-> {{
                ix -> map {{
                    e -> (e / {k} == t) -> {{
                        -true-> (e * {a2} + t * 3 + 7) % 5 - 2 -> widen<f32>;
                        -false-> x[e];
                    }}
                }} -> x;
                ic -> map {{
                    e ->
                    {fold}
                }} -> y;
                jc -> map {{
                    j -> (0.0, rr) -> fold {{
                        acc, q -> acc + y[q * {c} + j]
                    }}
                }} -> o;
                t + 1 -> t;
                -> loop;
            }}
            -false-> o -> out;
        }}
    }}
"
                );
                "out"
            }
        };
        let len = if self.looped { c } else { n };
        let last = len - 1;
        for i in [0, last, len / 2, len / 3 + 1, c.min(last)] {
            s += &format!("    {out}[{}] -> println;\n", i.min(last));
        }
        s += &format!(
            "    {len} -> iota -> is;\n    (0.0, is) -> fold {{\n        acc, q -> q % 3 - 1 -> widen<f32> -> g;\n        acc + {out}[q] * g\n    }} -> cs;\n    cs -> println;\n}}\n"
        );
        match self.f64 {
            true => s.replace("f32", "f64"),
            false => s,
        }
    }
}
