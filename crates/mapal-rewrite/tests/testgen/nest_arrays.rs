//! Nested loops that share `mut` arrays: an outer block whose trips run an
//! inner one (and that a third), each a function of its own where nested
//! (ADR-0012), all writing cells of the same one or two arrays and summing
//! what they read. The shape the guide's forms made ordinary (drift-map
//! D8.4: any nested loop, a `mut` shared across the nest), and the one a
//! call's by-value array would copy whole on every outer trip.
//!
//! Drawn: the array length and trip counts, one or two arrays, the cells
//! each level writes and reads (index forms over the counters of the levels
//! around the step), writes under a guard (a merge of two versions), a
//! third level, a leaving arm on the inner loop, and a snapshot of the array
//! read after the inner loop (so the argument is not dead at its call).
//! Indices are reduced modulo the length: every read is in bounds.
//!
//! There is no model: the interpreter is the oracle (raw graph), against the
//! rewritten and statically folded graphs and the compiled program.

use proptest::prelude::*;

/// An index: over the counters of the levels around the step.
#[derive(Clone, Copy, Debug)]
pub enum NaIdx {
    /// The innermost counter around the step.
    Own,
    /// The sum of the two innermost.
    Sum,
    Const(u32),
}

#[derive(Clone, Debug)]
pub enum NaStmt {
    /// `dst[at] <- src[from] + add;` (`b`: the second array, where drawn).
    Set {
        dst_b: bool,
        at: NaIdx,
        src_b: bool,
        from: NaIdx,
        add: i32,
    },
    /// `s + arr[at] % 7 -> s;`
    Acc { b: bool, at: NaIdx },
    /// `(arr[at] % 2 == 0) -true-> { … }`
    If {
        b: bool,
        at: NaIdx,
        body: Box<NaStmt>,
    },
}

#[derive(Clone, Debug)]
pub struct NestArrays {
    pub n: u32,
    pub trips: [u32; 3],
    pub two: bool,
    pub pre: Vec<NaStmt>,
    pub inner: Vec<NaStmt>,
    /// The third level's steps (none: two levels).
    pub deep: Option<Vec<NaStmt>>,
    pub post: Vec<NaStmt>,
    /// The inner loop written with a leaving arm.
    pub leave: bool,
    /// `a -> old;` before the inner loop, `old[0]` read after it.
    pub snapshot: bool,
}

const COUNTERS: [&str; 3] = ["i", "j", "k"];

impl NestArrays {
    fn idx(&self, x: NaIdx, level: usize) -> String {
        let n = self.n;
        match x {
            NaIdx::Own => format!("{} % {n}", COUNTERS[level]),
            NaIdx::Sum if level > 0 => {
                format!("({} + {}) % {n}", COUNTERS[level - 1], COUNTERS[level])
            }
            NaIdx::Sum => format!("(i + 1) % {n}"),
            NaIdx::Const(c) => (c % n).to_string(),
        }
    }

    fn arr(&self, b: bool) -> &'static str {
        if b && self.two { "b" } else { "a" }
    }

    fn stmt(&self, s: &NaStmt, level: usize, out: &mut String) {
        match s {
            NaStmt::Set {
                dst_b,
                at,
                src_b,
                from,
                add,
            } => out.push_str(&format!(
                "{}[{}] <- {}[{}] + ({add});\n",
                self.arr(*dst_b),
                self.idx(*at, level),
                self.arr(*src_b),
                self.idx(*from, level)
            )),
            NaStmt::Acc { b, at } => out.push_str(&format!(
                "s + {}[{}] % 7 -> s;\n",
                self.arr(*b),
                self.idx(*at, level)
            )),
            NaStmt::If { b, at, body } => {
                out.push_str(&format!(
                    "({}[{}] % 2 == 0) -true-> {{\n",
                    self.arr(*b),
                    self.idx(*at, level)
                ));
                self.stmt(body, level, out);
                out.push_str("}\n");
            }
        }
    }

    fn stmts(&self, ss: &[NaStmt], level: usize, out: &mut String) {
        for s in ss {
            self.stmt(s, level, out);
        }
    }

    /// No step that needs a copy: every read of an array is of the version
    /// the trip's writes before it made. So no snapshot read after the inner
    /// loop; no guard (an array written in an arm is a merge of two
    /// versions, one read in an arm is read whenever the arm runs); no sum
    /// of a cell before a later write of the trip (the read and the write
    /// are independent work: placed after the write, the read keeps the old
    /// version alive, and the write takes another buffer — as it does
    /// without any call); and, with two arrays, no cell of one copied into
    /// the other (the same, across the arrays).
    pub fn plain(&self) -> bool {
        let guarded = |ss: &[NaStmt]| ss.iter().any(|s| matches!(s, NaStmt::If { .. }));
        let sums = |ss: &[NaStmt]| ss.iter().any(|s| matches!(s, NaStmt::Acc { .. }));
        // Every sum after every write of the level.
        let sums_last = |ss: &[NaStmt]| {
            let last_set = ss.iter().rposition(|s| matches!(s, NaStmt::Set { .. }));
            let first_acc = ss.iter().position(|s| matches!(s, NaStmt::Acc { .. }));
            !matches!((last_set, first_acc), (Some(w), Some(r)) if r < w)
        };
        let own = |ss: &[NaStmt]| {
            !self.two
                || ss
                    .iter()
                    .all(|s| !matches!(s, NaStmt::Set { dst_b, src_b, .. } if dst_b != src_b))
        };
        let levels: [&[NaStmt]; 4] = [
            &self.pre,
            &self.inner,
            self.deep.as_deref().unwrap_or(&[]),
            &self.post,
        ];
        !self.snapshot
            && levels
                .iter()
                .all(|ss| !guarded(ss) && own(ss) && sums_last(ss))
            && !sums(&self.pre)
            && !(self.deep.is_some() && sums(&self.inner))
    }

    /// Whether some level below the outermost writes an array.
    pub fn nest_writes(&self) -> bool {
        fn writes(s: &NaStmt) -> bool {
            match s {
                NaStmt::Set { .. } => true,
                NaStmt::Acc { .. } => false,
                NaStmt::If { body, .. } => writes(body),
            }
        }
        self.inner.iter().any(writes) || self.deep.as_deref().is_some_and(|d| d.iter().any(writes))
    }

    pub fn src(&self) -> String {
        let n = self.n;
        let mut o = format!("fn main() {{\n{n} -> iota -> xs;\nmut a: [i32; {n}] <- xs;\n");
        if self.two {
            o.push_str(&format!("mut b: [i32; {n}] <- xs;\n"));
        }
        o.push_str("mut s: i32 <- 0;\nmut i: i32 <- 0;\nmut j: i32 <- 0;\n");
        if self.deep.is_some() {
            o.push_str("mut k: i32 <- 0;\n");
        }
        o.push_str(&format!(":o {{\n(i < {}) -true-> {{\n", self.trips[0]));
        if self.snapshot {
            o.push_str("a -> old;\n");
        }
        self.stmts(&self.pre, 0, &mut o);
        o.push_str("0 -> j;\n:m {\n");
        let mut arm = String::new();
        self.stmts(&self.inner, 1, &mut arm);
        if let Some(deep) = &self.deep {
            arm.push_str(&format!(
                "0 -> k;\n:n {{\n(k < {}) -true-> {{\n",
                self.trips[2]
            ));
            self.stmts(deep, 2, &mut arm);
            arm.push_str("k + 1 -> k;\n-> :n;\n}\n}\n");
        }
        arm.push_str("j + 1 -> j;\n-> :m;\n");
        if self.leave {
            o.push_str(&format!(
                "(j < {}) -> {{\n-true-> {{\n{arm}}}\n-false-> {{\ns + 1 -> s;\n}}\n}}\n",
                self.trips[1]
            ));
        } else {
            o.push_str(&format!("(j < {}) -true-> {{\n{arm}}}\n", self.trips[1]));
        }
        o.push_str("}\n");
        self.stmts(&self.post, 0, &mut o);
        if self.snapshot {
            o.push_str("s + old[0] -> s;\n");
        }
        o.push_str("i + 1 -> i;\n-> :o;\n}\n}\n");
        for c in [0, n / 2, n - 1] {
            o.push_str(&format!("a[{c}] -> println;\n"));
        }
        if self.two {
            o.push_str(&format!("b[0] -> println;\nb[{}] -> println;\n", n - 1));
        }
        o.push_str("s -> println;\ni -> println;\nj -> println;\n}\n");
        o
    }
}

fn idx() -> impl Strategy<Value = NaIdx> {
    prop_oneof![
        Just(NaIdx::Own),
        Just(NaIdx::Sum),
        (0u32..8).prop_map(NaIdx::Const)
    ]
}

fn stmt() -> impl Strategy<Value = NaStmt> {
    let set = (any::<bool>(), idx(), any::<bool>(), idx(), -3i32..4).prop_map(
        |(dst_b, at, src_b, from, add)| NaStmt::Set {
            dst_b,
            at,
            src_b,
            from,
            add,
        },
    );
    let acc = (any::<bool>(), idx()).prop_map(|(b, at)| NaStmt::Acc { b, at });
    let leaf = prop_oneof![3 => set, 2 => acc];
    prop_oneof![
        4 => leaf.clone(),
        1 => (any::<bool>(), idx(), leaf).prop_map(|(b, at, body)| NaStmt::If {
            b,
            at,
            body: Box::new(body)
        }),
    ]
}

pub fn nest_arrays_strategy() -> impl Strategy<Value = NestArrays> {
    let steps = |lo: usize, hi: usize| prop::collection::vec(stmt(), lo..hi);
    (
        (3u32..9, [1u32..4, 1u32..4, 1u32..3], any::<bool>()),
        (
            steps(0, 2),
            steps(1, 4),
            prop::option::of(steps(1, 3)),
            steps(0, 3),
        ),
        (prop::bool::weighted(0.3), prop::bool::weighted(0.25)),
    )
        .prop_map(
            |((n, trips, two), (pre, inner, deep, post), (leave, snapshot))| NestArrays {
                n,
                trips,
                two,
                pre,
                inner,
                deep,
                post,
                leave,
                snapshot,
            },
        )
}
