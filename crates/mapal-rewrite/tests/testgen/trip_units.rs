//! host-issue `unit-numbers`: generated step loops whose trip runs a chain
//! of whole folds and cells over one row — a reduction (`max`, `min` or
//! `Σ`) of a trip vector, a cell reading that number, the loop counter
//! and (drawn) a number a device fold made before the loop, a second whole
//! fold over the cell, then a consumer reading the second number — the
//! shape a softmax over one decode step takes, none of them a suite
//! program's: its row length, trip count, reduction, guard on the counter
//! (`r <= t`, a residue of `r + t`, none), consumer and float width are
//! drawn. Values are integers of small magnitude, so every order of every
//! sum is exact: the free face's bits are the interpreter's.

use proptest::prelude::*;

/// One generated program.
#[derive(Clone, Debug)]
pub struct TripUnitProg {
    /// The trip vector's length and the loop's trips.
    pub len: u64,
    pub trips: u64,
    /// The first reduction: 0 `max`, 1 `min`, 2 `Σ`.
    pub red: u8,
    /// The cell's guard on the counter: 0 `r <= t`, 1 `(r + t) % 3 == 0`,
    /// 2 none (the counter read as a value).
    pub guard: u8,
    /// The cell also reads a number a device whole fold made earlier in the
    /// trip, outside the unit (`bs`).
    pub base: bool,
    /// The consumer: 0 a cell reading the second number, 1 a cell reading
    /// it through a guard, 2 a nested fold per cell (the attention's `o`).
    pub consumer: u8,
    pub law: [u8; 2],
    pub f64: bool,
    /// The trip state's rows (`trip_unit_wide_strategy`; 1 in
    /// `trip_unit_strategy`): more than one, each row its own row folds
    /// (`m`, `den`) and the cell's row `c / len` — a multi-row unit whose
    /// cell reads the host's numbers.
    pub rows: u64,
    /// The cell's host number: 0 the counter `t`, widened in the cell; 1
    /// also a float the trip makes from it before the maps (`tf`, a second
    /// by-value argument of the cell's own float type); 2 also an element
    /// of the carried row (`o[3]`, a device array's view the trip reads
    /// before the maps).
    pub num: u8,
}

pub fn trip_unit_strategy() -> impl Strategy<Value = TripUnitProg> {
    (
        prop::sample::select(vec![32u64, 64, 96, 128, 160, 256, 512, 1024]),
        2u64..10,
        0u8..3,
        0u8..3,
        any::<bool>(),
        0u8..3,
        any::<[u8; 2]>(),
        prop::sample::select(vec![false, false, false, true]),
    )
        .prop_map(
            |(len, trips, red, guard, base, consumer, law, f64)| TripUnitProg {
                len,
                trips,
                red,
                guard,
                base,
                consumer,
                law,
                f64,
                rows: 1,
                num: 0,
            },
        )
}

/// The shapes [`trip_unit_strategy`] never draws: a multi-row trip state
/// (2–8 rows of 32–1024 cells), one long row (2048–8192 cells: the row
/// slices' range), a float number the host makes in the trip, and an
/// element of the carried (device) row read as a number.
pub fn trip_unit_wide_strategy() -> impl Strategy<Value = TripUnitProg> {
    (
        trip_unit_strategy(),
        prop::sample::select(vec![1u64, 1, 1, 1, 2, 8]),
        prop::sample::select(vec![0u64, 0, 2048, 4096, 8192]),
        0u8..3,
    )
        .prop_map(|(p, rows, long, num)| {
            // A long row's emulated trips are few (2-3): the shape, not the
            // trip count, is what this set adds.
            let (len, trips) = match (rows, long) {
                (1, 0) | (2.., _) => (p.len, p.trips),
                (_, l) => (l, 2 + p.trips % 2),
            };
            TripUnitProg {
                len,
                trips,
                rows,
                num,
                ..p
            }
        })
}

impl TripUnitProg {
    /// The program's source: an invariant vector `xr` from a law in
    /// `-3 ..= 3`, the carried `o` (zero at entry), each trip
    /// `s = xr + o` shifted by one, `m` its reduction, `p` the guarded
    /// cell over `s`, `m`, `t` (and `bs`), `den = Σ p`, then `o` from `p`
    /// and `den`; five cells of the final `o` and a weighted checksum
    /// printed.
    pub fn src(&self) -> String {
        if self.rows > 1 {
            return self.src_rows();
        }
        let (n, trips) = (self.len, self.trips);
        let (a1, a2) = (
            3 + 2 * u64::from(self.law[0] % 7),
            5 + 2 * u64::from(self.law[1] % 5),
        );
        let ind = "                ";
        let red = match self.red {
            0 => format!(
                "(-1000.0, ir) -> fold {{\n{ind}    acc, r -> s[r] -> e;\n{ind}    (e > acc) -> {{\n{ind}        -true-> e;\n{ind}        -false-> acc;\n{ind}    }}\n{ind}}} -> m;"
            ),
            1 => format!(
                "(1000.0, ir) -> fold {{\n{ind}    acc, r -> s[r] -> e;\n{ind}    (e < acc) -> {{\n{ind}        -true-> e;\n{ind}        -false-> acc;\n{ind}    }}\n{ind}}} -> m;"
            ),
            _ => format!("(0.0, ir) -> fold {{\n{ind}    acc, r -> acc + s[r]\n{ind}}} -> m;"),
        };
        let bs = if self.base { " + bs" } else { "" };
        // A running extreme shifts the row; a sum (it grows with the row)
        // is read through its sign.
        let val = match self.red {
            2 => format!(
                "(m > 0.0) -> {{\n{ind}        -true-> s[r] + tf{bs};\n{ind}        -false-> s[r] - tf{bs};\n{ind}    }}"
            ),
            _ => format!("s[r] - m + tf{bs}"),
        };
        let p = match self.guard {
            0 => format!(
                "(r <= t) -> {{\n{ind}        -true-> {{\n{ind}            {val}\n{ind}        }}\n{ind}        -false-> 0.0;\n{ind}    }}"
            ),
            1 => format!(
                "((r + t) % 3 == 0) -> {{\n{ind}        -true-> {{\n{ind}            {val}\n{ind}        }}\n{ind}        -false-> 1.0;\n{ind}    }}"
            ),
            _ => val,
        };
        let o = match self.consumer {
            0 => format!(
                "ir -> map {{\n{ind}    r -> (den > 0.0) -> {{\n{ind}        -true-> p[r] - 1.0;\n{ind}        -false-> p[r] + 1.0;\n{ind}    }}\n{ind}}} -> o;"
            ),
            1 => format!(
                "ir -> map {{\n{ind}    r -> (den < p[r]) -> {{\n{ind}        -true-> p[r] - 1.0;\n{ind}        -false-> p[r] + 1.0;\n{ind}    }}\n{ind}}} -> o;"
            ),
            _ => format!(
                "ir -> map {{\n{ind}    j -> (-1000.0, kr) -> fold {{\n{ind}        acc, q -> p[(j + q) % {n}] -> e;\n{ind}        (e > acc) -> {{\n{ind}            -true-> e;\n{ind}            -false-> acc;\n{ind}        }}\n{ind}    }} -> a;\n{ind}    (den > 0.0) -> {{\n{ind}        -true-> a - 1.0;\n{ind}        -false-> a + 1.0;\n{ind}    }}\n{ind}}} -> o;"
            ),
        };
        // A number a device whole fold makes earlier in the trip, outside
        // the unit (`bs`: the running max of the carried row's first cells;
        // it grows additively).
        let base = match self.base {
            true => format!(
                "(-1000.0, kr) -> fold {{\n{ind}    acc, q -> o[q] -> e;\n{ind}    (e > acc) -> {{\n{ind}        -true-> e;\n{ind}        -false-> acc;\n{ind}    }}\n{ind}}} -> bs;\n{ind}"
            ),
            false => String::new(),
        };
        let (pre, head) = self.number(ind);
        let mut s = format!(
            "fn main() {{
    {n} -> iota -> ir;
    8 -> iota -> kr;
    ir -> map {{
        r -> (r * {a1} + {a2}) % 7 - 3 -> widen<f32>
    }} -> xr;
    (0.0, {n}) -> fill -> o0;
    mut o: [f32; {n}] <- o0;
    mut t: i32 <- 0;
    loop {{
        (t < {trips}) -> {{
            -true-> {{
                {base}{pre}ir -> map {{
                    r -> xr[r] + o[(r + 1) % {n}]
                }} -> s;
                {red}
                ir -> map {{
                    r ->{head}
                    {p}
                }} -> p;
                (0.0, ir) -> fold {{
                    acc, r -> acc + p[r]
                }} -> den;
                {o}
                t + 1 -> t;
                -> loop;
            }}
            -false-> o -> out;
        }}
    }}
"
        );
        let last = n - 1;
        for i in [0, last, n / 2, n / 3 + 1, 7] {
            s += &format!("    out[{}] -> println;\n", i.min(last));
        }
        s += "    (0.0, ir) -> fold {\n        acc, q -> q % 3 - 1 -> widen<f32> -> g;\n        acc + out[q] * g\n    } -> cs;\n    cs -> println;\n}\n";
        self.width(s)
    }

    fn width(&self, s: String) -> String {
        match self.f64 {
            true => s.replace("f32", "f64"),
            false => s,
        }
    }

    /// The cell's `tf`: the counter widened in the cell (`num` 0), a float
    /// the trip makes before the maps (`num` 1: a half-integer, exact in
    /// every sum), or the counter plus an element of the carried row (`num`
    /// 2) — the text before the maps and the cell's head.
    fn number(&self, ind: &str) -> (String, String) {
        match self.num {
            0 => (String::new(), " t -> widen<f32> -> tf;".to_string()),
            2 => (
                format!("o[3] -> tq;\n{ind}"),
                format!(" t -> widen<f32> -> tw;\n{ind}    tw + tq -> tf;"),
            ),
            _ => (
                format!("t -> widen<f32> -> tq;\n{ind}tq * 0.5 + 0.5 -> tf;\n{ind}"),
                String::new(),
            ),
        }
    }

    /// [`Self::src`] over `rows` rows of `len` cells, one flat state of
    /// `rows · len`: per row the reduction `m`, the cell `p` over its row's
    /// `m[i]` and the host's numbers, `den` per row, the consumer per cell.
    fn src_rows(&self) -> String {
        let (n, trips, rows) = (self.len, self.trips, self.rows);
        let cells = rows * n;
        let (a1, a2) = (
            3 + 2 * u64::from(self.law[0] % 7),
            5 + 2 * u64::from(self.law[1] % 5),
        );
        let ind = "                ";
        let pick = |cmp: &str, seed: &str| {
            format!(
                "ri -> map {{\n{ind}    i -> ({seed}, ir) -> fold {{\n{ind}        acc, r -> s[i * {n} + r] -> e;\n{ind}        (e {cmp} acc) -> {{\n{ind}            -true-> e;\n{ind}            -false-> acc;\n{ind}        }}\n{ind}    }}\n{ind}}} -> m;"
            )
        };
        let red = match self.red {
            0 => pick(">", "-1000.0"),
            1 => pick("<", "1000.0"),
            _ => format!(
                "ri -> map {{\n{ind}    i -> (0.0, ir) -> fold {{\n{ind}        acc, r -> acc + s[i * {n} + r]\n{ind}    }}\n{ind}}} -> m;"
            ),
        };
        let bs = if self.base { " + bs" } else { "" };
        let val = match self.red {
            2 => format!(
                "(m[i] > 0.0) -> {{\n{ind}        -true-> s[c] + tf{bs};\n{ind}        -false-> s[c] - tf{bs};\n{ind}    }}"
            ),
            _ => format!("s[c] - m[i] + tf{bs}"),
        };
        let p = match self.guard {
            0 => format!(
                "(r <= t) -> {{\n{ind}        -true-> {{\n{ind}            {val}\n{ind}        }}\n{ind}        -false-> 0.0;\n{ind}    }}"
            ),
            1 => format!(
                "((r + t) % 3 == 0) -> {{\n{ind}        -true-> {{\n{ind}            {val}\n{ind}        }}\n{ind}        -false-> 1.0;\n{ind}    }}"
            ),
            _ => val,
        };
        let o = match self.consumer {
            0 => format!(
                "ic -> map {{\n{ind}    c ->\n{ind}    c / {n} -> i;\n{ind}    (den[i] > 0.0) -> {{\n{ind}        -true-> p[c] - 1.0;\n{ind}        -false-> p[c] + 1.0;\n{ind}    }}\n{ind}}} -> o;"
            ),
            1 => format!(
                "ic -> map {{\n{ind}    c ->\n{ind}    c / {n} -> i;\n{ind}    (den[i] < p[c]) -> {{\n{ind}        -true-> p[c] - 1.0;\n{ind}        -false-> p[c] + 1.0;\n{ind}    }}\n{ind}}} -> o;"
            ),
            _ => format!(
                "ic -> map {{\n{ind}    c ->\n{ind}    c / {n} -> i;\n{ind}    c % {n} -> j;\n{ind}    (-1000.0, kr) -> fold {{\n{ind}        acc, q -> p[i * {n} + (j + q) % {n}] -> e;\n{ind}        (e > acc) -> {{\n{ind}            -true-> e;\n{ind}            -false-> acc;\n{ind}        }}\n{ind}    }} -> a;\n{ind}    (den[i] > 0.0) -> {{\n{ind}        -true-> a - 1.0;\n{ind}        -false-> a + 1.0;\n{ind}    }}\n{ind}}} -> o;"
            ),
        };
        let base = match self.base {
            true => format!(
                "(-1000.0, kr) -> fold {{\n{ind}    acc, q -> o[q] -> e;\n{ind}    (e > acc) -> {{\n{ind}        -true-> e;\n{ind}        -false-> acc;\n{ind}    }}\n{ind}}} -> bs;\n{ind}"
            ),
            false => String::new(),
        };
        let (pre, head) = self.number(ind);
        let mut s = format!(
            "fn main() {{
    {cells} -> iota -> ic;
    {rows} -> iota -> ri;
    {n} -> iota -> ir;
    8 -> iota -> kr;
    ic -> map {{
        c -> (c * {a1} + {a2}) % 7 - 3 -> widen<f32>
    }} -> xr;
    (0.0, {cells}) -> fill -> o0;
    mut o: [f32; {cells}] <- o0;
    mut t: i32 <- 0;
    loop {{
        (t < {trips}) -> {{
            -true-> {{
                {base}{pre}ic -> map {{
                    c -> xr[c] + o[(c + 1) % {cells}]
                }} -> s;
                {red}
                ic -> map {{
                    c ->{head}
                    c / {n} -> i;
                    c % {n} -> r;
                    {p}
                }} -> p;
                ri -> map {{
                    i -> (0.0, ir) -> fold {{
                        acc, r -> acc + p[i * {n} + r]
                    }}
                }} -> den;
                {o}
                t + 1 -> t;
                -> loop;
            }}
            -false-> o -> out;
        }}
    }}
"
        );
        let last = cells - 1;
        for i in [0, last, cells / 2, n + 1, 7] {
            s += &format!("    out[{}] -> println;\n", i.min(last));
        }
        s += "    (0.0, ic) -> fold {\n        acc, q -> q % 3 - 1 -> widen<f32> -> g;\n        acc + out[q] * g\n    } -> cs;\n    cs -> println;\n}\n";
        self.width(s)
    }
}
