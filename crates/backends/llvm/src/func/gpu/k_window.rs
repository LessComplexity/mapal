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
        // The stores: row `i0 + q`, lanes `l0 .. l0 + V`.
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
            let row = self.plus(i0.clone(), q);
            let cells = &accs[(q * v) as usize..((q + 1) * v) as usize].to_vec();
            if self.col {
                for (j, acc) in cells.iter().enumerate() {
                    let lj = self.plus(l0.clone(), j as u64);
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
            let oc = self.op("add", &rc, &l0);
            for (n, part) in cells.chunks(chunk as usize).enumerate() {
                let at = self.plus(oc.clone(), n as u64 * chunk);
                match self.epi.is_some() {
                    true => self.store_cells(part, &at),
                    false => self.store_o(part, &at),
                }
            }
        }
        self.line("br label %done");
        self.out.push_str("done:\n  ret void\n}\n");
    }
}
