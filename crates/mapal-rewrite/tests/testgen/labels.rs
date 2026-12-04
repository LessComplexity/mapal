//! Mapal-source generators: labeled (nested) loops (ADR-0012) and string-literal
//! guard arms, each with its values modelled here.

use super::*;

// --- labeled loops ----------------------------------------------------------

/// A tree of counted loops written with labeled blocks (ADR-0012). Each node
/// counts `c{k}` from 0 to its bound under one of several routing guards
/// (`c < B` jumping on `-true->`, `c >= B` / `c == B` jumping on `-false->`, a
/// default exit arm). Its jump arm folds the counter (and an array element
/// `xs[c]`) into `acc`, may print, then either advances itself and jumps back
/// or enters its CHILD — a node whose exit jumps back to this one (`-> :label`,
/// a jump to an OUTER label). Its exit arm may read the body-local `t{k}`
/// (made before the guard every trip), fold the counter, print, then either
/// advance its TARGET's counter and jump there, or enter its THEN node — a
/// node in the exit arm, which inherits the target: its exit jumps past this
/// node's own label (a skip-level jump). The root returns `acc` (or a value
/// computed from it), or binds it and a second nest, reusing the labels,
/// starts from it — directly, or from the exit of a loop ending its exit arm
/// (`:tail`, run after the root). At most one node is the keyword `loop`
/// (jumped to with `-> loop`); a node below the root may sit in a block run
/// once (`:w{k}`).
/// A node below the root may read `ys[cT * 4 + c]` through its target's
/// counter `cT` (an enclosing counter), count to `cT + 1` (a bound the call
/// passes), or — a leaf — fill the array `row` (`row[c] <- …`, an update in
/// the nest) instead of folding into `acc`, or print its own counter instead
/// (a loop whose every input is a call-site constant: its call takes the bare
/// token), or overwrite a `mut` `v{k}` its exit arm reads (`expr -> v`, no
/// trip reading it: lifted, an accumulator every trip overwrites).
#[derive(Clone, Debug)]
pub struct LabelProg {
    /// Per node draw: shape, bound, coefficient, condition style, work, label.
    pub nodes: Vec<[u8; 6]>,
    pub seed: u8,
    /// bit 0: a second nest follows; bits 1–2: the root exit's value; bit 3:
    /// the root's exit arm ends in a loop of its own (`:tail`), whose exit
    /// returns or binds the value.
    pub flags: u8,
}

pub fn label_prog_strategy() -> impl Strategy<Value = LabelProg> {
    (
        prop::collection::vec(prop::array::uniform6(any::<u8>()), 1..7),
        any::<u8>(),
        any::<u8>(),
    )
        .prop_map(|(nodes, seed, flags)| LabelProg { nodes, seed, flags })
}

const LABELS: [&str; 6] = ["outer", "inner", "rows", "cols", "scan", "step"];
const MODULUS: i64 = 1_000_003;
/// The array the jump arms read (`xs[c]`, `c < 4`).
const XS: [i64; 8] = [3, 1, 4, 1, 5, 9, 2, 6];
/// The array read through an enclosing counter (`ys[cT * 4 + c]`, both `< 4`).
const YS: [i64; 16] = [2, 7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 5, 9, 0, 4, 5];
/// The array a filling node updates (`row[c]`, `c < 4`).
const ROW: usize = 4;

/// One loop of the tree (`k` its index: draw, counter `c{k}`, local `t{k}`).
#[derive(Clone, Debug)]
pub struct LabelNode {
    pub bound: i64,
    pub coef: i64,
    /// The routing guard's form (0–3, see [`LabelProg`]).
    pub style: u8,
    pub work: bool,
    pub array: bool,
    pub prints: bool,
    /// The exit arm reads the body-local `t{k} = 2·c + 1`.
    pub local: bool,
    /// `t{k}` is a `mut` declared before the nest, assigned every trip before
    /// the guard: never read before written, so no loop carries it.
    pub mut_local: bool,
    pub exit_work: bool,
    pub exit_print: bool,
    pub wrapped: bool,
    /// The jump arm reads `ys[cT * 4 + c]` (`cT` the target's counter).
    pub outer: bool,
    /// The bound is `cT + 1`, not `bound`.
    pub dep: bool,
    /// A leaf whose jump arm writes `row[c]` (and no `acc`); its exit arm
    /// folds `row[0]`.
    pub fill: bool,
    /// A leaf whose jump arm only prints its counter, under a constant bound:
    /// it reads nothing but call-site constants (its counter's reset, the
    /// bound), so its outlined call's argument is the bare token.
    pub own: bool,
    /// A leaf whose jump arm only overwrites the `mut` `v{k}` (`c·coef + k +
    /// 1`, or `xs[c]·coef + c` with `array`) without reading it; its exit arm
    /// folds `v{k}` into `acc`. The loop carries `v{k}` (its exit reads it);
    /// lifted, its accumulator is overwritten every trip — a state view only
    /// the exit route reads.
    pub last: bool,
    pub label: String,
    pub depth: usize,
    /// The node in the jump arm (its exit jumps back here).
    pub child: Option<usize>,
    /// The node in the exit arm (its exit jumps to this node's target).
    pub then: Option<usize>,
    /// The node whose counter the exit advances and jumps to (none: the root).
    pub target: Option<usize>,
}

impl LabelNode {
    /// Whether the jump arm folds into `acc` (the counter, `ys`, `xs`).
    fn jump_acc(&self) -> bool {
        !self.fill
            && !self.last
            && (!self.own && (self.work || self.child.is_none()) || self.outer || self.array)
    }
}

impl LabelProg {
    /// The tree, nodes in draw order (the root first).
    pub fn tree(&self) -> Vec<LabelNode> {
        let mut out = Vec::new();
        self.make(&mut 0, None, 0, &[], &mut out);
        let kw = self.keyword_of(out.len());
        if let Some(k) = kw {
            out[k].label = "loop".to_string();
        }
        out
    }

    fn make(
        &self,
        next: &mut usize,
        target: Option<usize>,
        depth: usize,
        outer: &[String],
        out: &mut Vec<LabelNode>,
    ) -> usize {
        let k = *next;
        *next += 1;
        let d = self.nodes[k];
        let root = k == 0;
        let pick = usize::from(d[5]) % LABELS.len();
        let mut label = LABELS[pick].to_string();
        let mut n = 1;
        while outer.contains(&label) {
            label = format!("{}{n}", LABELS[pick]);
            n += 1;
        }
        out.push(LabelNode {
            bound: 1 + i64::from(d[1] % 4),
            coef: 1 + i64::from(d[2] % 7),
            style: d[3] % 4,
            work: d[4] & 1 != 0,
            array: d[4] & 2 != 0,
            prints: d[4] & 4 != 0 && d[4] & 8 != 0,
            local: d[4] & 16 != 0,
            mut_local: d[4] & 16 != 0 && d[0] & 64 != 0,
            exit_work: d[4] & 32 != 0,
            exit_print: !root && d[4] & 64 != 0 && d[4] & 128 != 0,
            wrapped: !root && d[0] & 4 != 0,
            outer: !root && d[0] & 16 != 0,
            dep: !root && d[0] & 32 != 0,
            fill: false,
            own: false,
            last: false,
            label: label.clone(),
            depth,
            child: None,
            then: None,
            target,
        });
        let mut inside = outer.to_vec();
        inside.push(label);
        let room = |next: usize| next < self.nodes.len() && depth < 3;
        if d[0] & 1 != 0 && room(*next) {
            let c = self.make(next, Some(k), depth + 1, &inside, out);
            out[k].child = Some(c);
        }
        if !root && d[0] & 2 != 0 && room(*next) {
            let t = self.make(next, target, depth + 1, &inside, out);
            out[k].then = Some(t);
        }
        out[k].fill = !root && d[0] & 8 != 0 && out[k].child.is_none();
        out[k].own = !root
            && out[k].child.is_none()
            && !out[k].fill
            && !out[k].dep
            && d[0] & 128 != 0
            && d[1] & 64 != 0;
        if out[k].own {
            // Its jump arm reads nothing else: no `acc`, `xs` or `ys`.
            out[k].work = false;
            out[k].array = false;
            out[k].outer = false;
            out[k].prints = false;
        }
        out[k].last =
            !root && out[k].child.is_none() && !out[k].fill && !out[k].own && d[3] & 4 != 0;
        if out[k].last {
            // Its jump arm writes `v{k}` alone (from the counter, or `xs[c]`).
            out[k].work = false;
            out[k].outer = false;
            out[k].prints = false;
        }
        if out[k].last && d[3] & 8 != 0 {
            // Half of them the form a lift reads (`c < B` over a constant,
            // `v` its one value out): a fold whose every trip overwrites its
            // accumulator.
            out[k].style = 0;
            out[k].dep = false;
            out[k].local = false;
            out[k].mut_local = false;
            out[k].exit_work = false;
        }
        k
    }

    /// Whether node `k`'s outlined loop is the form R-LF / R-LM lift — what
    /// its one-level twin (a helper function holding it) lifts: `c < B`
    /// jumping on `-true->` over a constant `B`; no token (no print in it, nor
    /// in what its jump arm runs: its child's subtree, called or its exit
    /// steps); two values of state (the counter and `acc` — no row its
    /// subtree fills — or the counter and the row it fills, as long as the
    /// count); one value out (no body local or counter the exit arm reads).
    /// A leaf printing its own counter has a token.
    pub fn liftable(t: &[LabelNode], k: usize) -> bool {
        let n = &t[k];
        let mut below: Vec<usize> = n.child.into_iter().collect();
        let mut i = 0;
        while i < below.len() {
            below.extend(t[below[i]].child);
            below.extend(t[below[i]].then);
            i += 1;
        }
        // An overwriting leaf below adds its `v` to the state.
        let quiet = below.iter().all(|&j| {
            let m = &t[j];
            !(m.prints && !m.fill) && !m.exit_print && !m.fill && !m.own && !m.last
        });
        k > 0
            && n.style == 0
            && quiet
            && !(n.prints && !n.fill)
            && !n.own
            && !n.local
            && !n.exit_work
            && !n.dep
            && (!n.fill || n.bound == ROW as i64)
    }

    /// Whether every loop counts to a constant and reads only through its
    /// own counter (each loop's facts are its one-level twin's alone).
    pub fn plain(&self) -> bool {
        self.tree().iter().all(|n| !n.outer && !n.dep)
    }

    fn keyword_of(&self, n: usize) -> Option<usize> {
        let k = usize::from(self.seed / 16) % (n + 2);
        (k < n).then_some(k)
    }

    /// The keyword node, if any (one at most).
    pub fn keyword(&self) -> Option<usize> {
        self.keyword_of(self.tree().len())
    }

    /// How many loops one nest has.
    pub fn loops(&self) -> usize {
        self.tree().len()
    }

    /// The nest's depth (1: one loop).
    pub fn depth(&self) -> usize {
        1 + self.tree().iter().map(|n| n.depth).max().unwrap_or(0)
    }

    pub fn second(&self) -> bool {
        self.flags & 1 != 0
    }

    /// The root exit's value: `acc` or computed from it.
    fn computed_exit(&self) -> bool {
        self.flags & 2 != 0
    }

    /// The root's exit arm ends in the loop `:tail` (two trips folding its
    /// counter `z` into `acc`), whose exit returns or binds the root's value:
    /// a loop in sequence after the root (the arm runs once), not nested.
    pub fn tail(&self) -> bool {
        self.flags & 8 != 0
    }

    /// The root's exit terminal `end` (`… -> ret;`, `… -> first;`), behind
    /// the `:tail` loop when there is one.
    fn root_exit(&self, p: &str, end: &str) -> String {
        if !self.tail() {
            return end.to_string();
        }
        format!(
            "0 -> {p}z;\n:tail {{\n({p}z < 2) -> {{\n-true-> {{\n\
             ({p}acc * 7 + {p}z) % {MODULUS} -> {p}acc;\n{p}z + 1 -> {p}z;\n-> :tail;\n}}\n\
             -false-> {end}\n}}\n}}"
        )
    }

    fn head(t: &[LabelNode], k: usize) -> String {
        if t[k].label == "loop" {
            "loop".to_string()
        } else {
            format!(":{}", t[k].label)
        }
    }

    fn jump(t: &[LabelNode], k: usize) -> String {
        if t[k].label == "loop" {
            "-> loop;".to_string()
        } else {
            format!("-> :{};", t[k].label)
        }
    }

    /// Node `k`'s block over counters `{p}c…`, accumulator `{p}acc`; `root_exit`
    /// is the root's exit terminal. `twin`: each node below the root is a call
    /// of its helper (`helper`), its exit steps after the call; node `k`'s own
    /// exit arm (`k` a helper's loop) returns the helper's outputs.
    fn block(
        &self,
        t: &[LabelNode],
        p: &str,
        k: usize,
        root_exit: &str,
        twin: bool,
        out: &mut String,
    ) {
        let n = &t[k];
        let c = format!("{p}c{k}");
        let acc = format!("{p}acc");
        // The target's counter (`cT`), for an enclosing read or bound.
        let ct = n.target.map(|tg| format!("{p}c{tg}")).unwrap_or_default();
        let b = if n.dep {
            format!("({ct} + 1)")
        } else {
            n.bound.to_string()
        };
        let wrapped = n.wrapped && !twin;
        if wrapped {
            out.push_str(&format!(":w{k} {{\n"));
        }
        out.push_str(&format!("{} {{\n", Self::head(t, k)));
        if n.local {
            out.push_str(&format!("{c} * 2 + 1 -> {p}t{k};\n"));
        }
        // The jump arm.
        let mut jump = String::from("{\n");
        if n.own {
            jump.push_str(&format!("{c} -> println;\n"));
        } else if n.fill {
            jump.push_str(&format!("{p}row[{c}] <- {c} * {} + {};\n", n.coef, k + 1));
        } else if n.last && n.array {
            jump.push_str(&format!("xs[{c}] * {} + {c} -> {p}v{k};\n", n.coef));
        } else if n.last {
            jump.push_str(&format!("{c} * {} + {} -> {p}v{k};\n", n.coef, k + 1));
        }
        if !n.own && !n.fill && !n.last && (n.work || n.child.is_none()) {
            jump.push_str(&format!(
                "({acc} * 3 + {c} * {} + {}) % {MODULUS} -> {acc};\n",
                n.coef,
                k + 1
            ));
        }
        if n.outer && !n.fill {
            jump.push_str(&format!(
                "({acc} + ys[{ct} * 4 + {c}] * {}) % {MODULUS} -> {acc};\n",
                k + 5
            ));
        }
        if n.array && !n.fill && !n.last {
            jump.push_str(&format!(
                "({acc} + xs[{c}] * {}) % {MODULUS} -> {acc};\n",
                k + 2
            ));
        }
        if n.prints && !n.fill {
            jump.push_str(&format!("{acc} -> println;\n"));
        }
        match n.child {
            Some(ch) if twin => self.call(t, p, ch, root_exit, &mut jump),
            Some(ch) => {
                jump.push_str(&format!("0 -> {p}c{ch};\n"));
                self.block(t, p, ch, root_exit, false, &mut jump);
            }
            None => jump.push_str(&format!("{c} + 1 -> {c};\n{}\n", Self::jump(t, k))),
        }
        jump.push('}');
        // The exit arm.
        let mut exit = String::from("{\n");
        if twin && k > 0 {
            let outs: Vec<String> = Self::outputs(t, p, k).into_iter().map(|o| o.0).collect();
            // No output: the loop's exit binds a value nothing reads (a unit
            // function's loop exits so; `() -> ret` there is L1301).
            exit.push_str(&match outs.len() {
                0 => "0 -> done;\n".to_string(),
                1 => format!("{} -> ret;\n", outs[0]),
                _ => format!("({}) -> ret;\n", outs.join(", ")),
            });
        } else {
            self.exit_steps(t, p, k, root_exit, twin, &mut exit);
        }
        exit.push('}');
        let guard = match n.style {
            0 => format!("({c} < {b}) -> {{\n-true-> {jump}\n-false-> {exit}\n}}\n"),
            1 => format!("({c} >= {b}) -> {{\n-true-> {exit}\n-false-> {jump}\n}}\n"),
            2 => format!("({c} == {b}) -> {{\n-true-> {exit}\n-false-> {jump}\n}}\n"),
            _ => format!("({b} > {c}) -> {{\n-true-> {jump}\n-_-> {exit}\n}}\n"),
        };
        out.push_str(&guard);
        out.push_str("}\n");
        if wrapped {
            out.push_str("}\n");
        }
    }

    /// Node `k`'s exit arm's steps (in the twin, where its helper is called).
    fn exit_steps(
        &self,
        t: &[LabelNode],
        p: &str,
        k: usize,
        root_exit: &str,
        twin: bool,
        out: &mut String,
    ) {
        let n = &t[k];
        let acc = format!("{p}acc");
        if n.fill {
            out.push_str(&format!(
                "({acc} + {p}row[0] * {}) % {MODULUS} -> {acc};\n",
                k + 3
            ));
        }
        if n.last {
            out.push_str(&format!(
                "({acc} + {p}v{k} * {}) % {MODULUS} -> {acc};\n",
                k + 4
            ));
        }
        if n.local {
            out.push_str(&format!("({acc} + {p}t{k} * 7) % {MODULUS} -> {acc};\n"));
        }
        if n.exit_work {
            out.push_str(&format!("({acc} * 5 + {p}c{k}) % {MODULUS} -> {acc};\n"));
        }
        if n.exit_print {
            out.push_str(&format!("{acc} -> println;\n"));
        }
        match (n.then, n.target) {
            (Some(th), _) if twin => self.call(t, p, th, root_exit, out),
            (Some(th), _) => {
                out.push_str(&format!("0 -> {p}c{th};\n"));
                self.block(t, p, th, root_exit, false, out);
            }
            (None, Some(tg)) => out.push_str(&format!(
                "{p}c{tg} + 1 -> {p}c{tg};\n{}\n",
                Self::jump(t, tg)
            )),
            (None, None) => out.push_str(&format!("{root_exit}\n")),
        }
    }

    /// The nodes node `k`'s loop runs: itself, its child's subtree (and the
    /// exit steps of each, which run in `k`'s jump arm).
    fn subtree(t: &[LabelNode], k: usize) -> Vec<usize> {
        let mut below: Vec<usize> = vec![k];
        below.extend(t[k].child);
        let mut i = 1;
        while i < below.len() {
            below.extend(t[below[i]].child);
            below.extend(t[below[i]].then);
            i += 1;
        }
        below
    }

    /// Helper `k`'s inputs, as written by hand: the arrays its loop reads, the
    /// target's counter (a bound or a read through it), `acc` when the loop
    /// reads it, `row` when it fills it — (parameter, argument).
    fn inputs(t: &[LabelNode], p: &str, k: usize) -> Vec<(String, String)> {
        let sub = Self::subtree(t, k);
        let n = &t[k];
        let mut ins = Vec::new();
        if sub.iter().any(|&j| t[j].array && !t[j].fill) {
            ins.push(("xs: [i32; 8]".to_string(), "xs".to_string()));
        }
        if sub.iter().any(|&j| t[j].outer && !t[j].fill) {
            ins.push(("ys: [i32; 16]".to_string(), "ys".to_string()));
        }
        if let Some(tg) = n.target.filter(|_| n.dep || (n.outer && !n.fill)) {
            ins.push((format!("{p}c{tg}: i32"), format!("{p}c{tg}")));
        }
        let reads_acc = sub.iter().any(|&j| {
            let m = &t[j];
            let exit = j != k && (m.fill || m.last || m.local || m.exit_work || m.exit_print);
            m.jump_acc() || exit || (m.prints && !m.fill)
        });
        if reads_acc {
            ins.push((format!("mut {p}acc: i32"), format!("{p}acc")));
        }
        if sub.iter().any(|&j| t[j].fill) {
            ins.push((format!("mut {p}row: [i32; {ROW}]"), format!("{p}row")));
        }
        // An overwriting leaf's `v`: its exit reads it, no trip must write it.
        for &j in sub.iter().filter(|&&j| t[j].last) {
            ins.push((format!("mut {p}v{j}: i32"), format!("{p}v{j}")));
        }
        ins
    }

    /// Helper `k`'s outputs, as written by hand: the muts its loop assigns
    /// that the caller reads after (`acc`, `row`), its counter and body local
    /// when its exit steps read them — (name, type).
    fn outputs(t: &[LabelNode], p: &str, k: usize) -> Vec<(String, String)> {
        let sub = Self::subtree(t, k);
        let n = &t[k];
        let mut outs = Vec::new();
        let writes_acc = sub.iter().any(|&j| {
            let m = &t[j];
            m.jump_acc() || (j != k && (m.fill || m.last || m.local || m.exit_work))
        });
        if writes_acc {
            outs.push((format!("{p}acc"), "i32".to_string()));
        }
        if sub.iter().any(|&j| t[j].fill) {
            outs.push((format!("{p}row"), format!("[i32; {ROW}]")));
        }
        for &j in sub.iter().filter(|&&j| t[j].last) {
            outs.push((format!("{p}v{j}"), "i32".to_string()));
        }
        if n.exit_work {
            outs.push((format!("{p}c{k}"), "i32".to_string()));
        }
        if n.local {
            outs.push((format!("{p}t{k}"), "i32".to_string()));
        }
        outs
    }

    /// Node `k` as the twin's call of its helper, then its exit steps.
    fn call(&self, t: &[LabelNode], p: &str, k: usize, root_exit: &str, out: &mut String) {
        if t[k].wrapped {
            out.push_str(&format!(":w{k} {{\n"));
        }
        let args: Vec<String> = Self::inputs(t, p, k).into_iter().map(|i| i.1).collect();
        let arg = match args.len() {
            1 => args[0].clone(),
            _ => format!("({})", args.join(", ")),
        };
        let outs = Self::outputs(t, p, k);
        match outs.len() {
            0 => out.push_str(&format!("{arg} -> {p}h{k};\n")),
            1 => out.push_str(&format!("{arg} -> {p}h{k} -> {};\n", outs[0].0)),
            _ => {
                out.push_str(&format!("{arg} -> {p}h{k} -> {p}r{k};\n"));
                for (i, (name, _)) in outs.iter().enumerate() {
                    out.push_str(&format!("{p}r{k}.{i} -> {name};\n"));
                }
            }
        }
        self.exit_steps(t, p, k, root_exit, true, out);
        if t[k].wrapped {
            out.push_str("}\n");
        }
    }

    /// Node `k`'s helper: its loop alone, its counter (and a `mut` it makes
    /// anew every trip) its own, its exit returning the outputs.
    fn helper(&self, t: &[LabelNode], p: &str, k: usize) -> String {
        let params: Vec<String> = Self::inputs(t, p, k).into_iter().map(|i| i.0).collect();
        let outs: Vec<String> = Self::outputs(t, p, k).into_iter().map(|o| o.1).collect();
        let ret = match outs.len() {
            0 => String::new(),
            1 => format!(" -> {}", outs[0]),
            _ => format!(" -> ({})", outs.join(", ")),
        };
        let mut out = format!(
            "fn {p}h{k}({}){ret} {{\nmut {p}c{k}: i32 <- 0;\n",
            params.join(", ")
        );
        if t[k].mut_local {
            out.push_str(&format!("mut {p}t{k}: i32 <- {};\n", t[k].coef));
        }
        self.block(t, p, k, "", true, &mut out);
        out.push_str("}\n\n");
        out
    }

    /// The program: `nest` returns the last nest's exit value; `main` prints it.
    pub fn source(&self) -> String {
        self.program(false)
    }

    /// The program's helper twin: each loop below the root a function holding
    /// it alone, written by hand — taking what it reads (`acc`, `row`, the
    /// arrays, its target's counter) and returning the muts it assigns that
    /// the caller reads after (`acc`, `row`, its counter and body local when
    /// its exit steps read them), its exit arm's steps run by the caller.
    /// What an outlined loop must be (ADR-0052 D5), built independently of
    /// lowering.
    pub fn helper_twin(&self) -> String {
        self.program(true)
    }

    fn program(&self, twin: bool) -> String {
        let t = self.tree();
        let mut out = String::new();
        if twin {
            let nests: &[&str] = if self.second() { &["", "b"] } else { &[""] };
            for p in nests {
                for k in 1..t.len() {
                    out.push_str(&self.helper(&t, p, k));
                }
            }
        }
        out.push_str("fn nest() -> i32 {\n[3, 1, 4, 1, 5, 9, 2, 6] -> xs;\n");
        if t.iter().any(|n| n.outer && !n.fill) {
            let ys: Vec<String> = YS.iter().map(i64::to_string).collect();
            out.push_str(&format!("[{}] -> ys;\n", ys.join(", ")));
        }
        let fills = t.iter().any(|n| n.fill);
        let decls = |p: &str, seed: &str, out: &mut String| {
            out.push_str(&format!("mut {p}acc: i32 <- {seed};\n"));
            if fills {
                out.push_str(&format!("mut {p}row: [i32; {ROW}] <- [0, 0, 0, 0];\n"));
            }
            for (k, n) in t.iter().enumerate().filter(|(_, n)| n.mut_local) {
                out.push_str(&format!("mut {p}t{k}: i32 <- {};\n", n.coef));
            }
            for (k, n) in t.iter().enumerate().filter(|(_, n)| n.last) {
                out.push_str(&format!("mut {p}v{k}: i32 <- {};\n", n.coef));
            }
            for k in 0..t.len() {
                out.push_str(&format!("mut {p}c{k}: i32 <- 0;\n"));
            }
            if self.tail() {
                out.push_str(&format!("mut {p}z: i32 <- 0;\n"));
            }
        };
        let value = |p: &str| {
            if self.computed_exit() {
                format!("({p}acc * 2 + {p}c0) % {MODULUS}")
            } else {
                format!("{p}acc")
            }
        };
        decls("", &self.seed.to_string(), &mut out);
        if self.second() {
            let first = self.root_exit("", &format!("{} -> first;", value("")));
            self.block(&t, "", 0, &first, twin, &mut out);
            decls("b", "first + 1", &mut out);
            let last = self.root_exit("b", &format!("{} -> ret;", value("b")));
            self.block(&t, "b", 0, &last, twin, &mut out);
        } else {
            let last = self.root_exit("", &format!("{} -> ret;", value("")));
            self.block(&t, "", 0, &last, twin, &mut out);
        }
        out.push_str("}\n\nfn main() {\n() -> nest -> println;\n}\n");
        out
    }

    /// The same program with the root written as the keyword loop — the twin
    /// a one-loop nest lowers identically to (`None` with more loops, or a
    /// keyword root already).
    pub fn keyword_twin(&self) -> Option<String> {
        let t = self.tree();
        if t.len() != 1 || t[0].label == "loop" {
            return None;
        }
        let label = &t[0].label;
        Some(
            self.source()
                .replace(&format!(":{label} {{"), "loop {")
                .replace(&format!("-> :{label};"), "-> loop;"),
        )
    }

    /// Each constant-bound loop's trip count, one per node (and `:tail`) per
    /// nest.
    pub fn trips(&self) -> Vec<i64> {
        let nests = 1 + usize::from(self.second());
        let t = self.tree();
        let tail = self.tail().then_some(2);
        (0..nests)
            .flat_map(|_| t.iter().filter(|n| !n.dep).map(|n| n.bound).chain(tail))
            .collect()
    }

    /// The stdout `main` prints, run here.
    pub fn model(&self) -> String {
        let t = self.tree();
        let mut out = String::new();
        let mut v = self.run(&t, i64::from(self.seed), &mut out);
        if self.second() {
            v = self.run(&t, v + 1, &mut out);
        }
        out.push_str(&format!("{v}\n"));
        out
    }

    fn run(&self, t: &[LabelNode], acc: i64, out: &mut String) -> i64 {
        let v = t.iter().map(|n| n.coef).collect();
        let mut st = (acc, vec![0i64; t.len()], [0i64; ROW], v);
        self.node(t, 0, &mut st, out);
        let (mut acc, c, _, _) = st;
        if self.tail() {
            for z in 0..2 {
                acc = (acc * 7 + z) % MODULUS;
            }
        }
        if self.computed_exit() {
            (acc * 2 + c[0]) % MODULUS
        } else {
            acc
        }
    }

    fn node(&self, t: &[LabelNode], k: usize, st: &mut State, out: &mut String) {
        let n = &t[k];
        let ct = n.target.map_or(0, |tg| st.1[tg]);
        let bound = if n.dep { ct + 1 } else { n.bound };
        loop {
            let c = st.1[k];
            let local = c * 2 + 1;
            if c < bound {
                if n.own {
                    out.push_str(&format!("{c}\n"));
                } else if n.fill {
                    st.2[c as usize] = c * n.coef + k as i64 + 1;
                } else if n.last && n.array {
                    st.3[k] = XS[c as usize] * n.coef + c;
                } else if n.last {
                    st.3[k] = c * n.coef + k as i64 + 1;
                }
                if !n.own && !n.fill && !n.last && (n.work || n.child.is_none()) {
                    st.0 = (st.0 * 3 + c * n.coef + k as i64 + 1) % MODULUS;
                }
                if n.outer && !n.fill {
                    st.0 = (st.0 + YS[(ct * 4 + c) as usize] * (k as i64 + 5)) % MODULUS;
                }
                if n.array && !n.fill && !n.last {
                    st.0 = (st.0 + XS[c as usize] * (k as i64 + 2)) % MODULUS;
                }
                if n.prints && !n.fill {
                    out.push_str(&format!("{}\n", st.0));
                }
                match n.child {
                    Some(ch) => {
                        st.1[ch] = 0;
                        self.node(t, ch, st, out);
                    }
                    None => st.1[k] += 1,
                }
            } else {
                if n.fill {
                    st.0 = (st.0 + st.2[0] * (k as i64 + 3)) % MODULUS;
                }
                if n.last {
                    st.0 = (st.0 + st.3[k] * (k as i64 + 4)) % MODULUS;
                }
                if n.local {
                    st.0 = (st.0 + local * 7) % MODULUS;
                }
                if n.exit_work {
                    st.0 = (st.0 * 5 + c) % MODULUS;
                }
                if n.exit_print {
                    out.push_str(&format!("{}\n", st.0));
                }
                match (n.then, n.target) {
                    (Some(th), _) => {
                        st.1[th] = 0;
                        self.node(t, th, st, out);
                    }
                    (None, Some(tg)) => st.1[tg] += 1,
                    (None, None) => {}
                }
                return;
            }
        }
    }
}

/// The model's state: `acc`, each node's counter, `row`, each node's `v`.
type State = (i64, Vec<i64>, [i64; ROW], Vec<i64>);

// --- string guard arms --------------------------------------------------------

/// Mapal spelling and value of the string literals the guards draw from
/// (escapes, an arrow and a guard lexeme inside, the empty string, two
/// spellings of one value).
pub const STRINGS: &[(&str, &str)] = &[
    ("\"a\"", "a"),
    ("\"b\"", "b"),
    ("\"\"", ""),
    ("\"x->y\"", "x->y"),
    ("\"tab\\t\"", "tab\t"),
    ("\"q\\\"t\"", "q\"t"),
    ("\"back\\\\\"", "back\\"),
    ("\"é\"", "é"),
    ("\"ab\"", "ab"),
    ("\"-_->\"", "-_->"),
    ("\"\\t\"", "\t"),
    ("\"\t\"", "\t"),
];

/// A `main` of string guards: each binds a literal, matches it against
/// distinct literals (each arm a value over a counter `k`) with a default,
/// prints the match and the literal's equality with its first arm. With a
/// loop flag the guard sits in a labeled loop's body (a Phi there), summed
/// over three trips.
#[derive(Clone, Debug)]
pub struct StrGuardProg {
    /// Per guard: the scrutinee, arm draws, arm count, loop flag.
    pub guards: Vec<[u8; 4]>,
}

pub fn str_guard_prog_strategy() -> impl Strategy<Value = StrGuardProg> {
    prop::collection::vec(prop::array::uniform4(any::<u8>()), 1..5)
        .prop_map(|guards| StrGuardProg { guards })
}

impl StrGuardProg {
    /// Guard `g`: its scrutinee (a pool index) and arms (pool indices, distinct
    /// by value).
    pub fn draw(&self, g: usize) -> (usize, Vec<usize>) {
        let [s, a, n, _] = self.guards[g];
        let scrut = usize::from(s) % STRINGS.len();
        let mut arms: Vec<usize> = Vec::new();
        for k in 0..1 + usize::from(n % 4) {
            let pick = (usize::from(a) + 5 * k + usize::from(n / 4)) % STRINGS.len();
            if arms.iter().all(|&x| STRINGS[x].1 != STRINGS[pick].1) {
                arms.push(pick);
            }
        }
        (scrut, arms)
    }

    pub fn in_loop(&self, g: usize) -> bool {
        self.guards[g][3] & 1 != 0
    }

    pub fn source(&self) -> String {
        let mut out = String::from("fn main() {\n");
        for g in 0..self.guards.len() {
            let (scrut, arms) = self.draw(g);
            out.push_str(&format!("{} -> s{g};\n", STRINGS[scrut].0));
            let guard = |k: &str| {
                let mut t = format!("s{g} -> {{\n");
                for (j, &a) in arms.iter().enumerate() {
                    t.push_str(&format!("-{}-> {k} * {} + {j};\n", STRINGS[a].0, g + 2));
                }
                t.push_str(&format!("-_-> {k} + {};\n}}", 100 + g));
                t
            };
            if self.in_loop(g) {
                out.push_str(&format!(
                    "mut t{g}: i32 <- 0;\nmut k{g}: i32 <- 0;\n:scan{g} {{\n(k{g} < 3) -> {{\n\
                     -true-> {{\n{} -> u{g};\nt{g} + u{g} -> t{g};\nk{g} + 1 -> k{g};\n\
                     -> :scan{g};\n}}\n-false-> t{g} -> r{g};\n}}\n}}\n",
                    guard(&format!("k{g}"))
                ));
            } else {
                out.push_str(&format!("{} -> r{g};\n", guard(&(g + 1).to_string())));
            }
            out.push_str(&format!("r{g} -> println;\n"));
            out.push_str(&format!("(s{g} == {}) -> println;\n", STRINGS[arms[0]].0));
        }
        out.push_str("}\n");
        out
    }

    pub fn model(&self) -> String {
        let mut out = String::new();
        for g in 0..self.guards.len() {
            let (scrut, arms) = self.draw(g);
            let value = |k: i64| match arms.iter().position(|&a| STRINGS[a].1 == STRINGS[scrut].1) {
                Some(j) => k * (g as i64 + 2) + j as i64,
                None => k + 100 + g as i64,
            };
            let r = if self.in_loop(g) {
                (0..3).map(value).sum()
            } else {
                value(g as i64 + 1)
            };
            out.push_str(&format!("{r}\n"));
            out.push_str(&format!("{}\n", STRINGS[scrut].1 == STRINGS[arms[0]].1));
        }
        out
    }
}
