//! mojo-gaps `lane-stream`: the few-row block's producer along its own `k`
//! and its consumer copies' sums ([`Stream::lanes`]).
use super::*;

impl UnitGen<'_> {
    /// **`lane-stream`'s producer `k` over one window**: thread `l` takes key
    /// `κ = l ÷ lanes` of the window and lane `λ = l % lanes` of its `k`
    /// (16-byte steps `λ + lanes·z` of the shared panel and window), a
    /// partial for each of the block's `b` rows; the `lanes` partials of a
    /// key combined by a butterfly (the key's lanes are consecutive threads
    /// of one warp), the fold's seed once after them; lane 0 writes the
    /// scores' window `S[r][κ]` for the cells to read after the barrier
    /// ([`Self::lane_scores`]).
    pub(super) fn produce_lanes(&mut self, st: &Stream, lay: &Layout, k: usize) {
        let UKind::Tile { site } = &self.u.members[k].kind else {
            unreachable!("a producer is a tile")
        };
        let site = site.clone();
        let (qoff, dp) = lay.q[k].expect("panel");
        let (koff, _) = lay.k[k].expect("window");
        let (soff, sp) = lay.s[k].expect("scores");
        let (b, lanes) = (st.b, st.lanes);
        let d = site.k;
        let v = if d.is_multiple_of(4) { 4 } else { 1 };
        let key = self.op("udiv", "%l", lanes);
        let lane = self.op("urem", "%l", lanes);
        let lv = self.op("mul", &lane, v);
        let krow = self.op("mul", &key, dp);
        let krow = self.op("add", &krow, &lv);
        let qrow: Vec<String> = (0..b).map(|y| self.op("add", &lv, y * dp)).collect();
        for y in 0..b {
            self.line(format!("store float -0.0, ptr %PL{k}_{y}"));
        }
        let up = st.unroll.0;
        self.counted_unrolled(
            &format!("PL{k}"),
            ("0", lanes * v, d),
            None,
            up,
            &mut |g, kk, _| {
                let load = |g: &mut Self, off: u64, base: &str| -> Vec<String> {
                    let i = g.op("add", base, kk);
                    let p = g.smem(off, "float", &i);
                    if v == 4 {
                        let x = g.tmp();
                        g.line(format!(
                            "{x} = load <4 x float>, ptr addrspace(3) {p}, align 16"
                        ));
                        (0..4)
                            .map(|e| {
                                let s = g.tmp();
                                g.line(format!("{s} = extractelement <4 x float> {x}, i32 {e}"));
                                s
                            })
                            .collect()
                    } else {
                        let x = g.tmp();
                        g.line(format!("{x} = load float, ptr addrspace(3) {p}"));
                        vec![x]
                    }
                };
                let ks = load(g, koff, &krow);
                for (y, q) in qrow.iter().enumerate() {
                    let qs = load(g, qoff, q);
                    let a = format!("%PL{k}_{y}");
                    let mut acc = g.tmp();
                    g.line(format!("{acc} = load float, ptr {a}"));
                    for e in 0..v as usize {
                        let o = g.tmp();
                        g.tile_step(&site, "float", &acc, &qs[e], &ks[e], &o);
                        acc = o;
                    }
                    g.line(format!("store float {acc}, ptr {a}"));
                }
            },
        );
        let add = mapal_ir::RowFoldOp::Arith {
            op: Operation::Add,
            acc_first: site.add_acc_first,
        };
        let seed = const_literal(&site.seed);
        let lead = self.tmp();
        self.line(format!("{lead} = icmp eq i64 {lane}, 0"));
        for y in 0..b {
            let p = self.tmp();
            self.line(format!("{p} = load float, ptr %PL{k}_{y}"));
            let tot = self.butterfly(&p, lanes, add);
            let res = self.tmp();
            self.step(&add, "float", &seed, &tot, &res);
            let at = self.op("add", &key, y * sp);
            let q = self.smem(soff, "float", &at);
            self.cond(&format!("PLs{k}_{y}"), &lead, |gg| {
                gg.line(format!("store float {res}, ptr addrspace(3) {q}"))
            });
        }
    }

    /// `lane-stream`: producer `k`'s scores at the thread's cells of the
    /// row-group layout (`rt = 1`, `g = kb`: row `rloc`, key `x`), after the
    /// barrier that follows [`Self::produce_lanes`].
    pub(super) fn lane_scores(
        &mut self,
        lay: &Layout,
        k: usize,
        rloc: &[String],
        jl: &[String],
    ) -> Vals {
        let (soff, sp) = lay.s[k].expect("scores");
        let mut out = Vec::new();
        for r in rloc {
            let row = self.op("mul", r, sp);
            for j in jl {
                let at = self.op("add", &row, j);
                let q = self.smem(soff, "float", &at);
                let s = self.tmp();
                self.line(format!("{s} = load float, ptr addrspace(3) {q}"));
                out.push(s);
            }
        }
        out
    }

    /// `lane-stream`: after the last window, each consumer's copies'
    /// accumulators summed — every copy writes its own (copy `c`, row
    /// `rloc`, lane `x`, column `q`), then reads all `rep` back in copy
    /// order, so every copy holds the same total (the windows' split of
    /// keys across copies combined by `+`).
    pub(super) fn reduce_copies(&mut self, st: &Stream, lay: &Layout, rloc: &[String], x: &str) {
        let u = self.u;
        let rep = st.rep();
        let per_copy = st.b / st.rt * st.g;
        let copy = self.op("udiv", "%l", per_copy);
        let mut any = false;
        let mut slots: Vec<(usize, u64, u64)> = Vec::new();
        for (k, mb) in u.members.iter().enumerate() {
            let (StreamRole::Consume { .. }, UKind::Tile { site }) = (&st.group.roles[k], &mb.kind)
            else {
                continue;
            };
            let (off, row) = lay.red[k].expect("the copies' sums");
            let oc = st.oc(site.c).0;
            slots.push((k, off, row));
            any = true;
            for (y, r) in rloc.iter().enumerate() {
                let cr = self.op("mul", &copy, st.b);
                let cr = self.op("add", &cr, r);
                let base = self.op("mul", &cr, row);
                let xb = self.op("mul", x, oc);
                let base = self.op("add", &base, &xb);
                for q in 0..oc {
                    let at = self.op("add", &base, q);
                    let p = self.smem(off, "float", &at);
                    let v = self.tmp();
                    self.line(format!("{v} = load float, ptr %O{k}_{}", y as u64 * oc + q));
                    self.line(format!("store float {v}, ptr addrspace(3) {p}"));
                }
            }
        }
        if !any {
            return;
        }
        self.barrier();
        for (k, off, row) in slots {
            let UKind::Tile { site } = &u.members[k].kind else {
                unreachable!("a consumer is a tile")
            };
            let oc = st.oc(site.c).0;
            for (y, r) in rloc.iter().enumerate() {
                let xb = self.op("mul", x, oc);
                for q in 0..oc {
                    let mut acc = "-0.0".to_string();
                    for c in 0..rep {
                        let cr = self.op("add", r, c * st.b);
                        let base = self.op("mul", &cr, row);
                        let base = self.op("add", &base, &xb);
                        let at = self.op("add", &base, q);
                        let p = self.smem(off, "float", &at);
                        let v = self.tmp();
                        self.line(format!("{v} = load float, ptr addrspace(3) {p}"));
                        let o = self.tmp();
                        self.line(format!("{o} = fadd float {acc}, {v}"));
                        acc = o;
                    }
                    self.line(format!(
                        "store float {acc}, ptr %O{k}_{}",
                        y as u64 * oc + q
                    ));
                }
            }
        }
    }
}
