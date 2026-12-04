//! path-dag: generated programs of the two shapes that closed a dependency
//! cycle in `path_plan` — none of them a suite program — beside controls that
//! never did:
//! - a normalization (`norm(x, g)`: a fold over `x`, a scalar chain on its
//!   result — inline, through a helper call or none — and a map capturing
//!   `x`, `g` and the chain's value) whose `x` one scalar morphism makes: an
//!   input field (the helper's own plan), an element view `rows[r]`, a
//!   struct field `pack.w` or an array literal (after inlining, `main`'s
//!   plan); or a map's output (the control);
//! - a clock bracket around work the inlined callee does on data made after
//!   `t0` (the callee's positions are above `main`);
//! - a clock read on the host spine (the looped norm printing each trip: an
//!   effectful loop) and, after the loop, an inlined norm of its exit — a
//!   task the host runs after the loop although its positions are above the
//!   read (a source-position wait for it never returned).
//!
//! Drawn too: a second norm (chained on the first's output, or on an
//! independent input), the norm in a counted loop carrying its state, the
//! fold's form (sum of squares, sum, maximum through a guard) and the map's,
//! and the output stored into an array of structs at an index computed at
//! run time (an `Update` of an element of arrays: written field by field, on
//! the host spine and in a task alike).

use proptest::prelude::*;

/// One generated program.
#[derive(Clone, Debug)]
pub struct GlueProg {
    /// The arrays' length.
    pub n: u64,
    /// What makes the norm's `x` in `main`: 0 a map's output, 1 an element
    /// view `rows[1]`, 2 a struct field `pack.w`, 3 an array literal.
    pub producer: u8,
    /// The fold: 0 sum of squares, 1 sum, 2 maximum (a guard; seed `x[0]`).
    pub reduce: u8,
    /// The scalar chain on the fold's result: 0 inline, 1 a helper call, 2 none.
    pub post: u8,
    /// The map: 0 `x[i] · g[i] · s`, 1 `x[i] − s`, 2 `(x[i] + g[i]) · s`.
    pub consume: u8,
    /// A second norm: 0 none, 1 of the first's output, 2 of `(g, x)`.
    pub second: u8,
    /// A clock bracket around a map of `x` and the norm of that map's output.
    pub clock: bool,
    /// The first norm in a counted loop carrying its output (3 trips).
    pub looped: bool,
    /// The loop reads the clock and prints each trip (an effectful loop:
    /// the read stays on the host spine).
    pub spine: bool,
    /// `y` stored as `slots[k].w` (`k` from `y`'s sign) and read back.
    pub cache: bool,
    pub law: [u8; 4],
}

pub fn glue_strategy() -> impl Strategy<Value = GlueProg> {
    (
        prop::sample::select(vec![4u64, 8, 16]),
        0u8..4,
        0u8..3,
        0u8..3,
        0u8..3,
        0u8..3,
        any::<bool>(),
        prop::sample::select(vec![false, false, true]),
        any::<bool>(),
        any::<bool>(),
        any::<[u8; 4]>(),
    )
        .prop_map(
            |(n, producer, reduce, post, consume, second, clock, looped, spine, cache, law)| {
                GlueProg {
                    n,
                    producer,
                    reduce,
                    post,
                    consume,
                    second,
                    clock,
                    looped,
                    spine,
                    cache,
                    law,
                }
            },
        )
}

impl GlueProg {
    /// Whether `main`'s norm input is made by a scalar morphism (the shape
    /// whose inlined norm closed a cycle).
    pub fn scalar_x(&self) -> bool {
        self.producer != 0
    }

    /// A clock read on the host spine with an inlined norm of the loop's
    /// exit after it (the shape whose wait never returned).
    pub fn spine_after(&self) -> bool {
        self.looped && self.spine && self.second == 1
    }

    fn norm_fn(&self) -> String {
        let n = self.n;
        let fold = match self.reduce {
            0 => "(0.0, positions) -> fold {\n        acc, i -> acc + x[i] * x[i]\n    } -> total;"
                .to_string(),
            1 => "(0.0, positions) -> fold {\n        acc, i -> acc + x[i]\n    } -> total;"
                .to_string(),
            _ => "(x[0], positions) -> fold {\n        top, i -> (x[i] > top) -> {\n            -true-> x[i];\n            -false-> top;\n        }\n    } -> total;"
                .to_string(),
        };
        let post = match self.post {
            0 => format!("total / {n}.0 + 1.0 -> scale;"),
            1 => "total -> settle -> scale;".to_string(),
            _ => "total -> scale;".to_string(),
        };
        let cell = match self.consume {
            0 => "x[i] * g[i] * scale",
            1 => "x[i] - scale",
            _ => "(x[i] + g[i]) * scale",
        };
        format!(
            "fn norm(x: [f32; {n}], g: [f32; {n}]) -> [f32; {n}] {{\n    {n} -> iota -> positions;\n    {fold}\n    {post}\n    positions -> map {{\n        i -> {cell}\n    }} -> ret;\n}}\n"
        )
    }

    /// The program's source: the helpers above `main` (an inlined callee's
    /// positions are above every statement of `main`), `main` printing two
    /// cells and a weighted checksum of each norm's output.
    pub fn src(&self) -> String {
        let n = self.n;
        let [l0, l1, l2, l3] = self.law.map(u64::from);
        let mut s = String::new();
        s.push_str(&format!(
            "type Pack {{\n    w: [f32; {n}],\n    g: [f32; {n}],\n}}\n\n"
        ));
        s.push_str("fn settle(a: f32) -> f32 {\n    a * 0.5 + 1.0 -> ret;\n}\n\n");
        s.push_str(&self.norm_fn());
        s.push_str("\nfn main() {\n");
        s.push_str(&format!(
            "    {n} -> iota -> map {{\n        i -> (i * {} + {}) % 7 - 3 -> widen<f32>\n    }} -> a;\n",
            1 + 2 * (l0 % 4),
            l1 % 5
        ));
        s.push_str(&format!(
            "    {n} -> iota -> map {{\n        i -> (i * {} + {}) % 5 - 2 -> widen<f32>\n    }} -> g;\n",
            1 + 2 * (l2 % 3),
            l3 % 3
        ));
        match self.producer {
            0 => s.push_str("    a -> map {\n        v -> v + 0.5\n    } -> x;\n"),
            1 => s.push_str("    [g, a] -> rows;\n    rows[1] -> x;\n"),
            2 => s.push_str("    Pack { w: a, g: g } -> pack;\n    pack.w -> x;\n"),
            _ => {
                let cells: Vec<String> = (0..n)
                    .map(|i| format!("{}.0", ((i * (l0 + 3) + l1) % 9) as i64 - 4))
                    .collect();
                s.push_str(&format!("    [{}] -> x;\n", cells.join(", ")));
            }
        }
        if self.looped {
            let spine = if self.spine {
                "                () -> time -> now;\n                (now >= 0.0) -> println;\n"
            } else {
                ""
            };
            s.push_str(&format!(
                "    mut state: [f32; {n}] <- x;\n    mut step: i32 <- 0;\n    loop {{\n        (step < 3) -> {{\n            -true-> {{\n{spine}                (state, g) -> norm -> state;\n                step + 1 -> step;\n                -> loop;\n            }}\n            -false-> state -> y;\n        }}\n    }}\n"
            ));
        } else {
            s.push_str("    (x, g) -> norm -> y;\n");
        }
        let mut outs = vec!["y"];
        match self.second {
            1 => {
                s.push_str("    (y, g) -> norm -> z;\n");
                outs.push("z");
            }
            2 => {
                s.push_str("    (g, x) -> norm -> z;\n");
                outs.push("z");
            }
            _ => {}
        }
        if self.clock {
            s.push_str(&format!(
                "    () -> time -> t0;\n    {n} -> iota -> map {{\n        i -> x[i] * 2.0 - g[i]\n    }} -> moved;\n    (moved, g) -> norm -> w;\n    () -> time -> t1;\n"
            ));
            outs.push("w");
        }
        if self.cache {
            s.push_str(&format!(
                "    Pack {{ w: g, g: g }} -> blank;\n    mut slots: [Pack; 2] <- [blank, blank];\n    (y[0] > 0.0) -> {{\n        -true-> 1;\n        -false-> 0;\n    }} -> k;\n    Pack {{ w: y, g: a }} -> fresh;\n    slots[k] <- fresh;\n    slots[1].w[{}] -> println;\n    slots[0].g[0] -> println;\n",
                n - 1
            ));
        }
        s.push_str(&format!("    {n} -> iota -> cells;\n"));
        for o in outs {
            s.push_str(&format!(
                "    {o}[0] -> println;\n    {o}[{}] -> println;\n    (0.0, cells) -> fold {{\n        acc, i ->\n        i + 1 -> widen<f32> -> k;\n        acc + {o}[i] * k\n    }} -> sum_{o};\n    sum_{o} -> println;\n",
                n - 1
            ));
        }
        s.push_str("}\n");
        s
    }
}
