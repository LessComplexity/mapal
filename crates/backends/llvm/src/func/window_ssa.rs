//! cpu-track `window-ssa`: the FIR 1-D window rung's full block with its
//! `TI × TJ` accumulators carried in SSA — one `<TJ x elem>` value a subrow,
//! seeded by a splat, `phi`-carried through the k loop and stored once as a
//! vector — instead of a `[TI·TJ x elem]` scratch the lane loops seed, update
//! and copy out (mojo-gaps CPU shapes: the 4×64 FIR tile kept 16 zero stores,
//! 16 spills and 12 reload / store pairs a block). The matmul trio's
//! `plan-s30` carve-out (`emit_tile_vec_step`), over the window's addresses:
//! one scalar `a` load a step shared by every subrow, subrow `r` reading
//! `b[b.base + b.ck·k + jb + r·TJ + lane]`. Each cell keeps its k-ascending
//! chain and the recorded operand orders, so the values are the scratch
//! form's.

use super::*;

impl<'a> FnEmit<'a> {
    pub(super) fn emit_tile_window_block_ssa(
        &mut self,
        site: &TileSite,
        ctx: &TileCtx,
        jb: &str,
        a_base: &Option<String>,
    ) {
        let vllt = tile_vec_llt(ctx);
        let rows = ctx.tile_i as usize;
        let seed = self.emit_vec_splat(ctx, &ctx.seed);
        let pre = self.label();
        self.line(format!("br label %{pre}"));
        self.label_line(&pre);
        let (head, body, done) = (self.label(), self.label(), self.label());
        self.line(format!("br label %{head}"));
        self.label_line(&head);
        let kk = self.tmp();
        let kk_next = self.tmp();
        let accs: Vec<String> = (0..rows).map(|_| self.tmp()).collect();
        let nexts: Vec<String> = (0..rows).map(|_| self.tmp()).collect();
        self.line(format!("{kk} = phi i64 [0, %{pre}], [{kk_next}, %{body}]"));
        for (acc, next) in accs.iter().zip(&nexts) {
            self.line(format!(
                "{acc} = phi {vllt} [{seed}, %{pre}], [{next}, %{body}]"
            ));
        }
        let all = self.tmp();
        self.line(format!("{all} = icmp uge i64 {kk}, {}", site.k));
        self.line(format!("br i1 {all}, label %{done}, label %{body}"));

        self.label_line(&body);
        let a_index = self
            .emit_tile_index(a_base.clone(), &[(site.a.ck, kk.as_str())])
            .unwrap_or_else(|| "0".to_owned());
        let a_ptr = self.tmp();
        self.line(format!(
            "{a_ptr} = getelementptr {}, ptr {}, i64 0, i64 {a_index}",
            ctx.a_llt, ctx.a_ptr
        ));
        let a = self.tmp();
        self.line(format!("{a} = load {}, ptr {a_ptr}", ctx.elem_llt));
        let a_vec = self.emit_vec_splat(ctx, &a);
        let align = crate::profile::elem_bytes(&site.elem);
        for r in 0..rows {
            let b_base = site.b.base + r as u64 * ctx.tile_j;
            let b_start = self
                .emit_tile_index(
                    (b_base != 0).then(|| b_base.to_string()),
                    &[(site.b.ck, kk.as_str()), (1, jb)],
                )
                .expect("window b has lane term");
            let b_ptr = self.tmp();
            self.line(format!(
                "{b_ptr} = getelementptr {}, ptr {}, i64 0, i64 {b_start}",
                ctx.b_llt, ctx.b_ptr
            ));
            let b = self.tmp();
            self.line(format!("{b} = load {vllt}, ptr {b_ptr}, align {align}"));
            let product = self.tmp();
            let (lhs, rhs) = if site.mul_a_first {
                (&a_vec, &b)
            } else {
                (&b, &a_vec)
            };
            self.line(format!(
                "{product} = {}{} {vllt} {lhs}, {rhs}",
                ctx.mul_op, ctx.contract_flag
            ));
            let (lhs, rhs) = if site.add_acc_first {
                (&accs[r], &product)
            } else {
                (&product, &accs[r])
            };
            self.line(format!(
                "{} = {}{} {vllt} {lhs}, {rhs}",
                nexts[r], ctx.add_op, ctx.contract_flag
            ));
        }
        self.line(format!("{kk_next} = add i64 {kk}, 1"));
        self.line(format!("br label %{head}"));

        self.label_line(&done);
        for (r, acc) in accs.iter().enumerate() {
            let out_index = if r == 0 {
                jb.to_owned()
            } else {
                let shifted = self.tmp();
                self.line(format!(
                    "{shifted} = add i64 {jb}, {}",
                    r as u64 * ctx.tile_j
                ));
                shifted
            };
            let out_ptr = self.tmp();
            self.line(format!(
                "{out_ptr} = getelementptr {}, ptr {}, i64 0, i64 {out_index}",
                ctx.out_llt, ctx.out_ptr
            ));
            self.line(format!("store {vllt} {acc}, ptr {out_ptr}, align {align}"));
        }
    }
}
