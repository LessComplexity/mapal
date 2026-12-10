//! window-tiles `window-tile`: the register-blocked window kernel — a thread
//! folds `R × V` cells, straight-line, each operand's distinct elements over
//! its block loaded once ([`win_sched`]).

use super::*;
use mapal_ir::TileOperand;

impl Kernel<'_> {
    /// **`R × V` cells a thread** ([`WinTile`], [`window_fit`]): thread `th`
    /// folds rows `i0 .. i0 + R` by lanes `l0 .. l0 + V` (`th` row-major over
    /// the `(rows / R) × (c / V)` blocks: a warp's threads adjacent lanes).
    /// Each operand's base is the block's first element, `ci·i0 + clane·l0`
    /// past the read's own; every element a step reads is that base plus a
    /// constant ([`mapal_ir::TileRead::at`]), so the taps are unrolled with
    /// no divide or remainder. The loads come in the schedule's order, each
    /// right before the first step that reads it — a 16-byte vector where
    /// [`win_sched`] proved one, else the element — and each cell's steps in
    /// `k` order (the oracle's chain, as [`Self::naive`]). Stores: a row's
    /// lanes in 16-byte vectors where its cells start whole ones, through the
    /// epilogue where the site has one; column-major cell by cell.
    pub(super) fn window_cells(&mut self, name: &str, threads: u64, w: WinTile) {
        if let Some(h) = w.halo {
            self.window_halo(name, threads, w, h);
            return;
        }
        let s = self.site;
        let t = self.t.clone();
        let ix = self.idx;
        let seed = const_literal(&s.seed);
        let e = elem_bytes_of(&s.elem);
        let (r, v) = (w.r, w.v);
        let sched = win_sched(s, r, v);
        self.header(name, threads, e, w.blocks_per_sm);
        let tid = self.sreg("tid.x");
        let bx = self.sreg("ctaid.x");
        let th0 = self.op("mul", &bx, threads);
        let th = self.op("add", &th0, &tid);
        let inside = self.tmp();
        self.line(format!("{inside} = icmp ult {ix} {th}, {}", w.threads(s)));
        self.line(format!("br i1 {inside}, label %body, label %done"));
        self.out.push_str("body:\n");
        let lanes = s.c / v;
        let (tr, tl) = match s.rows / r {
            1 => ("0".to_string(), th.clone()),
            _ => (self.op("udiv", &th, lanes), self.op("urem", &th, lanes)),
        };
        let i0 = self.op("mul", &tr, r);
        let l0 = self.op("mul", &tl, v);
        // Each operand's aligned base: its block's first element less the
        // read's residue modulo the vector width.
        let bases: Vec<String> = [TileOperand::A, TileOperand::B]
            .iter()
            .enumerate()
            .map(|(o, &op)| {
                let rd = s.read(op);
                let x = self.op("mul", &i0, rd.ci);
                let y = self.op("mul", &l0, rd.clane);
                let z = self.op("add", &x, &y);
                self.plus(z, rd.base - sched.residue[o])
            })
            .collect();
        let mut vals: Vec<Option<Vec<String>>> = vec![None; sched.loads.len()];
        let mut accs: Vec<String> = vec![seed.clone(); (r * v) as usize];
        for st in &sched.steps {
            let mut x = [String::new(), String::new()];
            for (o, &(li, lane)) in [st.a, st.b].iter().enumerate() {
                if vals[li].is_none() {
                    let ld = &sched.loads[li];
                    let arr = if ld.op == TileOperand::A { "%a" } else { "%b" };
                    let idx = self.plus(bases[o].clone(), ld.at);
                    let p = self.gep(1, arr, &idx);
                    let got = match ld.width {
                        1 => {
                            let y = self.tmp();
                            self.line(format!("{y} = load {t}, ptr addrspace(1) {p}, align {e}"));
                            vec![y; 1]
                        }
                        n => {
                            let vt = format!("<{n} x {t}>");
                            let y = self.gload(&vt, n * e, &p, GPU_VEC_BYTES, false);
                            (0..n)
                                .map(|j| match ld.lanes.contains(&j) {
                                    true => {
                                        let z = self.tmp();
                                        self.line(format!(
                                            "{z} = extractelement {vt} {y}, i64 {j}"
                                        ));
                                        z
                                    }
                                    false => String::new(),
                                })
                                .collect()
                        }
                    };
                    vals[li] = Some(got);
                }
                x[o] = vals[li].as_ref().expect("loaded")[lane as usize].clone();
            }
            let acc = accs[st.cell].clone();
            accs[st.cell] = self.step(&acc, &x[0], &x[1]);
        }
        self.streamed = [false, false];
        self.store_window_cells(&i0, &l0, r, v, &accs);
        self.line("br label %done");
        self.out.push_str("done:\n  ret void\n}\n");
    }

    fn store_window_cells(&mut self, i0: &str, l0: &str, r: u64, v: u64, accs: &[String]) {
        let s = self.site;
        let e = elem_bytes_of(&s.elem);
        let widest = self.epi.map_or(e, |ep| {
            ep.calls
                .iter()
                .filter(|c| c.store)
                .map(|c| if c.ret == "double" { 8 } else { 4 })
                .fold(e, u64::max)
        });
        let mut chunk = (GPU_VEC_BYTES / widest).clamp(1, v);
        while chunk > 1 && !(s.c.is_multiple_of(chunk) && v.is_multiple_of(chunk)) {
            chunk /= 2;
        }
        for q in 0..r {
            let row = self.plus(i0.to_string(), q);
            let cells = &accs[(q * v) as usize..((q + 1) * v) as usize];
            if self.col {
                for (j, acc) in cells.iter().enumerate() {
                    let lj = self.plus(l0.to_string(), j as u64);
                    let jr = self.op("mul", &lj, s.rows);
                    let oc = self.op("add", &jr, &row);
                    match self.epi.is_some() {
                        true => self.store_cells(std::slice::from_ref(acc), &oc),
                        false => self.store_o(std::slice::from_ref(acc), &oc),
                    }
                }
                continue;
            }
            let rc = self.op("mul", &row, s.c);
            let oc = self.op("add", &rc, l0);
            for (n, part) in cells.chunks(chunk as usize).enumerate() {
                let at = self.plus(oc.clone(), n as u64 * chunk);
                match self.epi.is_some() {
                    true => self.store_cells(part, &at),
                    false => self.store_o(part, &at),
                }
            }
        }
    }

    fn halo_step(&mut self, acc: &str, s_val: &str, f_val: &str, win_a: bool) -> String {
        if win_a {
            self.step(acc, s_val, f_val)
        } else {
            self.step(acc, f_val, s_val)
        }
    }

    fn load_smem_vec(&mut self, sidx: &str, v_w: u64) -> String {
        let t = self.t.clone();
        let vt = format!("<{v_w} x {t}>");
        let sp = self.gep(3, "@mapal_smem", sidx);
        let y = self.tmp();
        self.line(format!(
            "{y} = load {vt}, ptr addrspace(3) {sp}, align {GPU_VEC_BYTES}"
        ));
        y
    }

    fn extract_vec(&mut self, vec_val: &str, v_w: u64, take: u64) -> Vec<String> {
        let t = self.t.clone();
        let vt = format!("<{v_w} x {t}>");
        (0..take)
            .map(|j| {
                let z = self.tmp();
                self.line(format!("{z} = extractelement {vt} {vec_val}, i64 {j}"));
                z
            })
            .collect()
    }

    /// **Cooperative shared-memory halo window kernel** ([`WinHalo`]): stages
    /// the overlapping operand's input tile (plus halo) and the broadcast
    /// filter into `@mapal_smem` once per block, synchronizes once, and folds
    /// each thread's `R × V` cells in exact `k = 0 .. site.k` order using
    /// bank-conflict-free 16-byte shared-memory loads.
    fn window_halo(&mut self, name: &str, threads: u64, w: WinTile, h: WinHalo) {
        let s = self.site;
        let t = self.t.clone();
        let ix = self.idx;
        let seed = const_literal(&s.seed);
        let e = elem_bytes_of(&s.elem);
        let v_w = GPU_VEC_BYTES / e;
        let (r, v) = (w.r, w.v);
        let (bm, bn) = (h.by * r, h.bx * v);
        let (win_arr, flt_arr, rd, frd) = if h.win_a {
            ("%a", "%b", s.a.clone(), s.b.clone())
        } else {
            ("%b", "%a", s.b.clone(), s.a.clone())
        };

        self.header(name, threads, e, w.blocks_per_sm);
        let tid = self.sreg("tid.x");
        let bx_id = self.sreg("ctaid.x");
        let by_id = if s.rows > bm {
            self.sreg("ctaid.y")
        } else {
            "0".to_string()
        };
        let l0_blk = self.op("mul", &bx_id, bn);
        let i0_blk = self.op("mul", &by_id, bm);

        let (tx, ty, th_row_off, th_col_off) = if h.is_2d {
            let tx = self.op("and", &tid, h.bx - 1);
            let ty = self.op("lshr", &tid, h.bx.trailing_zeros());
            let ro = self.op("mul", &ty, r);
            let co = self.op("mul", &tx, v);
            (tx, ty, ro, co)
        } else {
            let co = self.op("mul", &tid, v);
            (tid.clone(), "0".to_string(), "0".to_string(), co)
        };
        let i0 = if h.is_2d {
            self.op("add", &i0_blk, &th_row_off)
        } else {
            i0_blk.clone()
        };
        let l0 = self.op("add", &l0_blk, &th_col_off);

        // 1. Cooperative load of broadcast filter `[0 .. s.k)` into `@mapal_smem[flt_off ..]`.
        for step in (0..s.k).step_by(threads as usize) {
            let ff = self.plus(tid.clone(), step);
            let need_guard = step + threads > s.k;
            if need_guard {
                let c = self.tmp();
                self.line(format!("{c} = icmp ult {ix} {ff}, {}", s.k));
                self.line(format!("br i1 {c}, label %fl_{step}, label %fle_{step}"));
                self.out.push_str(&format!("fl_{step}:\n"));
            }
            let fmul = self.op("mul", &ff, frd.ck);
            let gidx = self.plus(fmul, frd.base);
            let gp = self.gep(1, flt_arr, &gidx);
            let val = self.tmp();
            self.line(format!(
                "{val} = load {t}, ptr addrspace(1) {gp}, align {e}"
            ));
            let sidx = self.plus(ff, h.flt_off);
            let sp = self.gep(3, "@mapal_smem", &sidx);
            self.line(format!("store {t} {val}, ptr addrspace(3) {sp}, align {e}"));
            if need_guard {
                self.line(format!("br label %fle_{step}"));
                self.out.push_str(&format!("fle_{step}:\n"));
            }
        }

        // 2. Cooperative load of overlapping window operand into `@mapal_smem`.
        let gvec_align = h.gvec * e;
        let gvec_ty = if h.gvec == 1 {
            t.clone()
        } else {
            format!("<{} x {t}>", h.gvec)
        };
        if !h.is_2d {
            let row_mul = self.op("mul", &i0_blk, rd.ci);
            let row_base = self.plus(row_mul, rd.base);
            let blk_base = self.op("add", &row_base, &l0_blk);
            let chunks = v / h.gvec;
            for p in 0..chunks {
                let lane_t = self.plus(tid.clone(), p * threads);
                let off = self.op("mul", &lane_t, h.gvec);
                let gidx = self.op("add", &blk_base, &off);
                let gp = self.gep(1, win_arr, &gidx);
                let val = self.gload(&gvec_ty, gvec_align, &gp, gvec_align, false);
                let sp = self.gep(3, "@mapal_smem", &off);
                self.line(format!(
                    "store {gvec_ty} {val}, ptr addrspace(3) {sp}, align {gvec_align}"
                ));
            }
            let halo = s.k - 1;
            for step in (0..halo).step_by(threads as usize) {
                let hh = self.plus(tid.clone(), step);
                let need_guard = step + threads > halo;
                if need_guard {
                    let c = self.tmp();
                    self.line(format!("{c} = icmp ult {ix} {hh}, {halo}"));
                    self.line(format!("br i1 {c}, label %hl_{step}, label %hle_{step}"));
                    self.out.push_str(&format!("hl_{step}:\n"));
                }
                let sidx = self.plus(hh, bn);
                let gidx = self.op("add", &blk_base, &sidx);
                let gp = self.gep(1, win_arr, &gidx);
                let val = self.tmp();
                self.line(format!(
                    "{val} = load {t}, ptr addrspace(1) {gp}, align {e}"
                ));
                let sp = self.gep(3, "@mapal_smem", &sidx);
                self.line(format!("store {t} {val}, ptr addrspace(3) {sp}, align {e}"));
                if need_guard {
                    self.line(format!("br label %hle_{step}"));
                    self.out.push_str(&format!("hle_{step}:\n"));
                }
            }
        } else {
            let ks = rd.ksplit.expect("2-D halo has ksplit");
            let kw = ks.div;
            let halo_w = kw - 1;
            let chunks = v / h.gvec;
            for step in (0..h.sh).step_by(h.by as usize) {
                let sy = self.plus(ty.clone(), step);
                let need_guard = step + h.by > h.sh;
                if need_guard {
                    let c = self.tmp();
                    self.line(format!("{c} = icmp ult {ix} {sy}, {}", h.sh));
                    self.line(format!("br i1 {c}, label %b2_{step}, label %b2e_{step}"));
                    self.out.push_str(&format!("b2_{step}:\n"));
                }
                let gy_row = self.op("add", &i0_blk, &sy);
                let gmul = self.op("mul", &gy_row, rd.ci);
                let gplus = self.plus(gmul, rd.base);
                let gbase = self.op("add", &gplus, &l0_blk);
                let sbase = self.op("mul", &sy, h.sw);
                for p in 0..chunks {
                    let txp = self.plus(tx.clone(), p * h.bx);
                    let col = self.op("mul", &txp, h.gvec);
                    let gidx = self.op("add", &gbase, &col);
                    let sidx = self.op("add", &sbase, &col);
                    let gp = self.gep(1, win_arr, &gidx);
                    let val = self.gload(&gvec_ty, gvec_align, &gp, gvec_align, false);
                    let sp = self.gep(3, "@mapal_smem", &sidx);
                    self.line(format!(
                        "store {gvec_ty} {val}, ptr addrspace(3) {sp}, align {gvec_align}"
                    ));
                }
                if need_guard {
                    self.line(format!("br label %b2e_{step}"));
                    self.out.push_str(&format!("b2e_{step}:\n"));
                }
            }
            let h_stride = halo_w.next_power_of_two();
            let h_row_step = threads / h_stride;
            let h_col = if h_stride == 1 {
                "0".to_string()
            } else {
                self.op("and", &tid, h_stride - 1)
            };
            let h_row0 = if h_stride == 1 {
                tid.clone()
            } else {
                self.op("lshr", &tid, h_stride.trailing_zeros())
            };
            for step in (0..h.sh).step_by(h_row_step as usize) {
                let hr = self.plus(h_row0.clone(), step);
                let row_guard = step + h_row_step > h.sh;
                let col_guard = halo_w < h_stride;
                let need_guard = row_guard || col_guard;
                if need_guard {
                    let cond = match (row_guard, col_guard) {
                        (true, true) => {
                            let cr = self.tmp();
                            let cc = self.tmp();
                            let ca = self.tmp();
                            self.line(format!("{cr} = icmp ult {ix} {hr}, {}", h.sh));
                            self.line(format!("{cc} = icmp ult {ix} {h_col}, {halo_w}"));
                            self.line(format!("{ca} = and i1 {cr}, {cc}"));
                            ca
                        }
                        (true, false) => {
                            let cr = self.tmp();
                            self.line(format!("{cr} = icmp ult {ix} {hr}, {}", h.sh));
                            cr
                        }
                        (false, true) => {
                            let cc = self.tmp();
                            self.line(format!("{cc} = icmp ult {ix} {h_col}, {halo_w}"));
                            cc
                        }
                        (false, false) => unreachable!(),
                    };
                    self.line(format!("br i1 {cond}, label %rh_{step}, label %rhe_{step}"));
                    self.out.push_str(&format!("rh_{step}:\n"));
                }
                let gy_row = self.op("add", &i0_blk, &hr);
                let gmul = self.op("mul", &gy_row, rd.ci);
                let gplus = self.plus(gmul, rd.base);
                let gbase = self.op("add", &gplus, &l0_blk);
                let gbn = self.plus(gbase, bn);
                let gidx = self.op("add", &gbn, &h_col);
                let smul = self.op("mul", &hr, h.sw);
                let sbn = self.plus(smul, bn);
                let sidx = self.op("add", &sbn, &h_col);
                let gp = self.gep(1, win_arr, &gidx);
                let val = self.tmp();
                self.line(format!(
                    "{val} = load {t}, ptr addrspace(1) {gp}, align {e}"
                ));
                let sp = self.gep(3, "@mapal_smem", &sidx);
                self.line(format!("store {t} {val}, ptr addrspace(3) {sp}, align {e}"));
                if need_guard {
                    self.line(format!("br label %rhe_{step}"));
                    self.out.push_str(&format!("rhe_{step}:\n"));
                }
            }
        }

        // 3. One CTA barrier before reading from `@mapal_smem`.
        self.line("call void @llvm.nvvm.barrier0()");

        // 4. Compute every thread's `R × V` cells in exact `k = 0 .. site.k` order.
        let mut accs: Vec<String> = vec![seed.clone(); (r * v) as usize];
        if !h.is_2d {
            let n_win = (v / v_w) as usize;
            let k_main = (s.k / v_w) * v_w;
            let mut init_w = Vec::with_capacity(n_win);
            for p in 0..n_win {
                let sidx = self.plus(th_col_off.clone(), p as u64 * v_w);
                init_w.push(self.load_smem_vec(&sidx, v_w));
            }
            if !h.looped {
                let mut cur_w = init_w;
                for kc in (0..k_main).step_by(v_w as usize) {
                    let nxt_idx = self.plus(th_col_off.clone(), v + kc);
                    let nxt = self.load_smem_vec(&nxt_idx, v_w);
                    let flt_idx = format!("{}", h.flt_off + kc);
                    let fvec = self.load_smem_vec(&flt_idx, v_w);
                    let mut sigs = Vec::with_capacity((v + v_w) as usize);
                    for wv in &cur_w {
                        sigs.extend(self.extract_vec(wv, v_w, v_w));
                    }
                    sigs.extend(self.extract_vec(&nxt, v_w, v_w));
                    let flts = self.extract_vec(&fvec, v_w, v_w);
                    for dk in 0..v_w as usize {
                        for j in 0..v as usize {
                            let acc = accs[j].clone();
                            accs[j] = self.halo_step(&acc, &sigs[j + dk], &flts[dk], h.win_a);
                        }
                    }
                    cur_w.rotate_left(1);
                    cur_w[n_win - 1] = nxt;
                }
            } else if k_main > 0 {
                let vt = format!("<{v_w} x {t}>");
                let sig_nxt_base = self.plus(th_col_off.clone(), v);
                self.line("br label %pre_kloop");
                self.out.push_str("pre_kloop:\n");
                self.line("br label %kloop");
                self.out.push_str("kloop:\n");
                let kc = self.tmp();
                let kc_next_name = self.tmp();
                let acc_phis: Vec<String> = (0..v as usize).map(|_| self.tmp()).collect();
                let acc_nexts: Vec<String> = (0..v as usize).map(|_| self.tmp()).collect();
                let w_phis: Vec<String> = (0..n_win).map(|_| self.tmp()).collect();
                let w_nexts: Vec<String> = (0..n_win).map(|_| self.tmp()).collect();
                self.line(format!(
                    "{kc} = phi {ix} [0, %pre_kloop], [{kc_next_name}, %kloop]"
                ));
                for j in 0..v as usize {
                    self.line(format!(
                        "{} = phi {t} [{}, %pre_kloop], [{}, %kloop]",
                        acc_phis[j], accs[j], acc_nexts[j]
                    ));
                }
                for p in 0..n_win {
                    self.line(format!(
                        "{} = phi {vt} [{}, %pre_kloop], [{}, %kloop]",
                        w_phis[p], init_w[p], w_nexts[p]
                    ));
                }
                let nxt_idx = self.op("add", &sig_nxt_base, &kc);
                let nxt = self.load_smem_vec(&nxt_idx, v_w);
                let flt_idx = self.plus(kc.clone(), h.flt_off);
                let fvec = self.load_smem_vec(&flt_idx, v_w);
                let mut sigs = Vec::with_capacity((v + v_w) as usize);
                for wv in &w_phis {
                    sigs.extend(self.extract_vec(wv, v_w, v_w));
                }
                sigs.extend(self.extract_vec(&nxt, v_w, v_w));
                let flts = self.extract_vec(&fvec, v_w, v_w);
                let mut cur_accs = acc_phis;
                for dk in 0..v_w as usize {
                    for j in 0..v as usize {
                        let acc = cur_accs[j].clone();
                        cur_accs[j] = self.halo_step(&acc, &sigs[j + dk], &flts[dk], h.win_a);
                    }
                }
                // Bind PHI back-edge names cleanly via identity select/copy?
                // Instead, emit directly by using `cur_accs` and `nxt` in a
                // tiny latch block `%klatch` — wait: emit `%kloop` back-edge
                // using `bitcast`? No: just replace placeholders!
                for j in 0..v as usize {
                    self.out = self.out.replace(&acc_nexts[j], &cur_accs[j]);
                }
                for p in 0..n_win {
                    let src = if p + 1 < n_win { &w_phis[p + 1] } else { &nxt };
                    self.out = self.out.replace(&w_nexts[p], src);
                }
                self.line(format!("{kc_next_name} = add {ix} {kc}, {v_w}"));
                let cmp = self.tmp();
                self.line(format!("{cmp} = icmp ult {ix} {kc_next_name}, {k_main}"));
                self.line(format!("br i1 {cmp}, label %kloop, label %ktail"));
                self.out.push_str("ktail:\n");
                accs = cur_accs;
            }
            for k in k_main..s.k {
                let fp = self.gep(3, "@mapal_smem", &format!("{}", h.flt_off + k));
                let f_val = self.tmp();
                self.line(format!(
                    "{f_val} = load {t}, ptr addrspace(3) {fp}, align {e}"
                ));
                for j in 0..v as usize {
                    let sidx = self.plus(th_col_off.clone(), k + j as u64);
                    let sp = self.gep(3, "@mapal_smem", &sidx);
                    let s_val = self.tmp();
                    self.line(format!(
                        "{s_val} = load {t}, ptr addrspace(3) {sp}, align {e}"
                    ));
                    let acc = accs[j].clone();
                    accs[j] = self.halo_step(&acc, &s_val, &f_val, h.win_a);
                }
            }
        } else {
            let ks = rd.ksplit.expect("2-D halo has ksplit");
            let kw = ks.div;
            let kh = s.k / kw;
            let n_rvec = (v + kw - 1).div_ceil(v_w) as usize;
            let need_elems = (v + kw - 1) as usize;
            let load_row_vecs = |this: &mut Self, sr_idx: &str| -> Vec<String> {
                let rmul = this.op("mul", sr_idx, h.sw);
                let rbase = this.op("add", &rmul, &th_col_off);
                (0..n_rvec)
                    .map(|c| {
                        let sidx = this.plus(rbase.clone(), c as u64 * v_w);
                        this.load_smem_vec(&sidx, v_w)
                    })
                    .collect()
            };
            let extract_row = |this: &mut Self, vecs: &[String]| -> Vec<String> {
                let mut out = Vec::with_capacity(need_elems);
                for (c, wv) in vecs.iter().enumerate() {
                    let rem = (need_elems - c * v_w as usize).min(v_w as usize) as u64;
                    out.extend(this.extract_vec(wv, v_w, rem));
                }
                out
            };

            let mut init_rows: Vec<Vec<String>> = Vec::with_capacity(r as usize);
            for ry in 0..r {
                let sr = self.plus(th_row_off.clone(), ry);
                init_rows.push(load_row_vecs(self, &sr));
            }
            if !h.looped {
                let mut rows: Vec<Vec<String>> =
                    init_rows.iter().map(|rv| extract_row(self, rv)).collect();
                for ky in 0..kh {
                    if ky > 0 {
                        rows.rotate_left(1);
                        let sr = self.plus(th_row_off.clone(), r - 1 + ky);
                        let rv = load_row_vecs(self, &sr);
                        rows[r as usize - 1] = extract_row(self, &rv);
                    }
                    for kx in 0..kw {
                        let fp =
                            self.gep(3, "@mapal_smem", &format!("{}", h.flt_off + ky * kw + kx));
                        let f_val = self.tmp();
                        self.line(format!(
                            "{f_val} = load {t}, ptr addrspace(3) {fp}, align {e}"
                        ));
                        for ry in 0..r as usize {
                            for vx in 0..v as usize {
                                let cell = ry * v as usize + vx;
                                let acc = accs[cell].clone();
                                accs[cell] = self.halo_step(
                                    &acc,
                                    &rows[ry][vx + kx as usize],
                                    &f_val,
                                    h.win_a,
                                );
                            }
                        }
                    }
                }
            } else {
                let vt = format!("<{v_w} x {t}>");
                self.line("br label %pre_kloop");
                self.out.push_str("pre_kloop:\n");
                self.line("br label %kloop");
                self.out.push_str("kloop:\n");
                let ky = self.tmp();
                let ky_next = self.tmp();
                let acc_phis: Vec<String> = (0..(r * v) as usize).map(|_| self.tmp()).collect();
                let acc_nexts: Vec<String> = (0..(r * v) as usize).map(|_| self.tmp()).collect();
                let row_phis: Vec<Vec<String>> = (0..r as usize)
                    .map(|_| (0..n_rvec).map(|_| self.tmp()).collect())
                    .collect();
                let row_nexts: Vec<Vec<String>> = (0..r as usize)
                    .map(|_| (0..n_rvec).map(|_| self.tmp()).collect())
                    .collect();
                self.line(format!(
                    "{ky} = phi {ix} [0, %pre_kloop], [{ky_next}, %knext]"
                ));
                for c in 0..(r * v) as usize {
                    self.line(format!(
                        "{} = phi {t} [{}, %pre_kloop], [{}, %knext]",
                        acc_phis[c], accs[c], acc_nexts[c]
                    ));
                }
                for ry in 0..r as usize {
                    for c in 0..n_rvec {
                        self.line(format!(
                            "{} = phi {vt} [{}, %pre_kloop], [{}, %knext]",
                            row_phis[ry][c], init_rows[ry][c], row_nexts[ry][c]
                        ));
                    }
                }
                let rows: Vec<Vec<String>> =
                    row_phis.iter().map(|rv| extract_row(self, rv)).collect();
                let mut cur_accs = acc_phis;
                let flt_mul = self.op("mul", &ky, kw);
                let flt_row = self.plus(flt_mul, h.flt_off);
                for kx in 0..kw {
                    let fidx = self.plus(flt_row.clone(), kx);
                    let fp = self.gep(3, "@mapal_smem", &fidx);
                    let f_val = self.tmp();
                    self.line(format!(
                        "{f_val} = load {t}, ptr addrspace(3) {fp}, align {e}"
                    ));
                    for ry in 0..r as usize {
                        for vx in 0..v as usize {
                            let cell = ry * v as usize + vx;
                            let acc = cur_accs[cell].clone();
                            cur_accs[cell] =
                                self.halo_step(&acc, &rows[ry][vx + kx as usize], &f_val, h.win_a);
                        }
                    }
                }
                self.line(format!("{ky_next} = add {ix} {ky}, 1"));
                let cmp = self.tmp();
                self.line(format!("{cmp} = icmp ult {ix} {ky_next}, {kh}"));
                self.line(format!("br i1 {cmp}, label %knext, label %ktail"));
                self.out.push_str("knext:\n");
                let base_sr = self.plus(th_row_off.clone(), r - 1);
                let next_sr = self.op("add", &base_sr, &ky_next);
                let next_rv = load_row_vecs(self, &next_sr);
                for c in 0..(r * v) as usize {
                    self.out = self.out.replace(&acc_nexts[c], &cur_accs[c]);
                }
                for ry in 0..r as usize {
                    for c in 0..n_rvec {
                        let src = if ry + 1 < r as usize {
                            &row_phis[ry + 1][c]
                        } else {
                            &next_rv[c]
                        };
                        self.out = self.out.replace(&row_nexts[ry][c], src);
                    }
                }
                self.line("br label %kloop");
                self.out.push_str("ktail:\n");
                accs = cur_accs;
            }
        }

        // 5. Store every thread's `R × V` output cells.
        self.streamed = [false, false];
        self.store_window_cells(&i0, &l0, r, v, &accs);
        self.line("ret void");
        self.out.push_str("}\n");
    }
}
