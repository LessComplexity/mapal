//! Parallel whole-fold emission for regroupable CPU folds (`emit_fold_slice` and
//! `emit_fold_combine`), split out of `bulk.rs` to stay under the file-size cap.

use super::*;

impl<'a> FnEmit<'a> {
    /// Identity element for a regroupable CPU fold slice (`+`: `-0.0` / `0`,
    /// `*`: `1.0` / `1`, `Select`: the idempotent initial seed `acc0`).
    fn fold_identity(
        &mut self,
        op: mapal_ir::RowFoldOp,
        acc_ty: &mapal_ir::Ty,
        source: ObjectId,
        captures: u32,
    ) -> String {
        let is_float = matches!(acc_ty, mapal_ir::Ty::Float { .. });
        match op {
            mapal_ir::RowFoldOp::Arith {
                op: Operation::Mul, ..
            } => {
                if is_float {
                    "1.0".to_string()
                } else {
                    "1".to_string()
                }
            }
            mapal_ir::RowFoldOp::Arith { .. } => {
                if is_float {
                    "-0.0".to_string()
                } else {
                    "0".to_string()
                }
            }
            mapal_ir::RowFoldOp::Select { .. } => {
                self.load_component(source, captures).expect("fold acc").1
            }
        }
    }

    /// `a ⊕ b` for combining two partials of a regroupable CPU fold.
    fn combine_fold_step(
        &mut self,
        op: mapal_ir::RowFoldOp,
        acc_ty: &mapal_ir::Ty,
        acc_llt: &str,
        a: &str,
        b: &str,
    ) -> String {
        let r = self.tmp();
        match (op, acc_ty) {
            (mapal_ir::RowFoldOp::Arith { op, .. }, mapal_ir::Ty::Float { .. }) => {
                let code = if op == Operation::Mul { "fmul" } else { "fadd" };
                self.line(format!("{r} = {code} reassoc {acc_llt} {a}, {b}"));
            }
            (mapal_ir::RowFoldOp::Arith { op, .. }, _) => {
                let code = if op == Operation::Mul { "mul" } else { "add" };
                self.line(format!("{r} = {code} {acc_llt} {a}, {b}"));
            }
            (
                mapal_ir::RowFoldOp::Select {
                    cmp,
                    acc_lhs,
                    acc_if_true,
                },
                mapal_ir::Ty::Float { .. },
            ) => {
                let pred = match cmp {
                    Operation::Lt => "olt",
                    Operation::Gt => "ogt",
                    Operation::Le => "ole",
                    _ => "oge",
                };
                let (x, y) = if acc_lhs { (a, b) } else { (b, a) };
                let (p, q) = if acc_if_true { (a, b) } else { (b, a) };
                let c = self.tmp();
                self.line(format!("{c} = fcmp {pred} {acc_llt} {x}, {y}"));
                self.line(format!("{r} = select i1 {c}, {acc_llt} {p}, {acc_llt} {q}"));
            }
            (
                mapal_ir::RowFoldOp::Select {
                    cmp,
                    acc_lhs,
                    acc_if_true,
                },
                mapal_ir::Ty::Int { signed, .. },
            ) => {
                let pred = match (cmp, signed) {
                    (Operation::Lt, true) => "slt",
                    (Operation::Gt, true) => "sgt",
                    (Operation::Le, true) => "sle",
                    (_, true) => "sge",
                    (Operation::Lt, false) => "ult",
                    (Operation::Gt, false) => "ugt",
                    (Operation::Le, false) => "ule",
                    (_, false) => "uge",
                };
                let (x, y) = if acc_lhs { (a, b) } else { (b, a) };
                let (p, q) = if acc_if_true { (a, b) } else { (b, a) };
                let c = self.tmp();
                self.line(format!("{c} = icmp {pred} {acc_llt} {x}, {y}"));
                self.line(format!("{r} = select i1 {c}, {acc_llt} {p}, {acc_llt} {q}"));
            }
            _ => unreachable!("split_fold_info admits only float/int scalar accumulators"),
        }
        r
    }

    /// Parallel slice body (`@task{id}_fold`) for a regroupable CPU whole fold:
    /// reduces `[%lo, %hi)` from the step identity using the body callee (so
    /// LLVM inlines & vectorizes across `%lo..%hi`), stores its partial to
    /// `partials[b0][0]`, and fills owned trailing block slots `(b0+1)..b1`
    /// with the identity element (exact disjoint partition, zero atomics).
    pub(super) fn emit_fold_slice(&mut self, info: &super::drive::SplitFoldInfo) {
        let morph = self.ir.morphism(info.site).expect("fold resolves");
        let source = morph.source;
        let captures = info.captures;
        let body = info.body;
        let src_ty = self.obj_ty(source);
        let arr_ty = src_ty
            .component_ty(captures + 1)
            .cloned()
            .expect("fold array");
        let (tllt, _n) = array_parts(&arr_ty);
        let arr_llt = lower_ty(&arr_ty).expect("fold array lowers");
        let arr_ptr = self
            .array_operand_ptr(source, Some(captures + 1))
            .expect("fold array ptr");
        let callee = self.fnames[body].clone();
        let pair_ty = self.obj_ty(self.ir.func(body).expect("fold body").input);
        let pair_llt = lower_body_input_ty(&pair_ty, captures).expect("fold pair lowers");
        let acc_llt = info.acc_llt.clone();

        let (run, done) = (self.label(), self.label());
        let empty = self.tmp();
        self.line(format!("{empty} = icmp uge i64 %lo, %hi"));
        self.line(format!("br i1 {empty}, label %{done}, label %{run}"));
        self.label_line(&run);

        let identity = self.fold_identity(info.op, &info.acc_ty, source, captures);
        let accslot = self.scratch(&acc_llt);
        let ctr = self.scratch("i64");
        let bctr = self.scratch("i64");
        self.line(format!("store {acc_llt} {identity}, ptr {accslot}"));
        self.line("store i64 %lo, ptr ".to_owned() + &ctr);

        let (lh, lb, ld) = (self.label(), self.label(), self.label());
        self.line(format!("br label %{lh}"));
        self.label_line(&lh);
        let iv = self.tmp();
        self.line(format!("{iv} = load i64, ptr {ctr}"));
        let fin_cmp = self.tmp();
        self.line(format!("{fin_cmp} = icmp uge i64 {iv}, %hi"));
        self.line(format!("br i1 {fin_cmp}, label %{ld}, label %{lb}"));
        self.label_line(&lb);
        let folded = self.pair_source(source, captures + 1);
        let law = folded.and_then(|o| self.elem_law(o));
        let inlined = law
            .filter(|l| !matches!(l, ElemSrc::Load { .. }))
            .zip(arr_ty.component_ty(0).cloned())
            .and_then(|(l, elem_ty)| self.emit_elem(&l, &elem_ty, &iv));
        let e = match inlined {
            Some((_, v)) => v,
            None => {
                let ep = self.tmp();
                self.line(format!(
                    "{ep} = getelementptr {arr_llt}, ptr {arr_ptr}, i64 0, i64 {iv}"
                ));
                let e = self.tmp();
                self.line(format!("{e} = load {tllt}, ptr {ep}"));
                e
            }
        };
        let a = self.tmp();
        self.line(format!("{a} = load {acc_llt}, ptr {accslot}"));
        let arg = self.body_call_arg(
            source,
            captures,
            &pair_ty,
            &pair_llt,
            &[(&acc_llt, &a), (&tllt, &e)],
        );
        let na = self.tmp();
        self.line(format!("{na} = call {acc_llt} @{callee}({arg})"));
        self.line(format!("store {acc_llt} {na}, ptr {accslot}"));
        let iv1 = self.tmp();
        self.line(format!("{iv1} = add i64 {iv}, 1"));
        self.line(format!("store i64 {iv1}, ptr {ctr}"));
        self.line(format!("br label %{lh}, !llvm.loop !@HOST_FOLD_LOOP@"));

        self.label_line(&ld);
        let fin = self.tmp();
        self.line(format!("{fin} = load {acc_llt}, ptr {accslot}"));
        let fp = self
            .frame
            .as_ref()
            .expect("split fold has frame")
            .fold_partials[info.site]
            .clone();
        let pt_ty = format!("[{} x [{} x {}]]", fp.blocks, fp.stride, fp.acc_llt);
        let partials = self.tmp();
        self.line(format!(
            "{partials} = getelementptr %Frame, ptr %frame, i32 0, i32 {}",
            fp.index
        ));
        let b0 = self.tmp();
        self.line(format!("{b0} = udiv i64 %lo, {}", info.quantum));
        let hi_adj = self.tmp();
        self.line(format!("{hi_adj} = add i64 %hi, {}", info.quantum - 1));
        let b1 = self.tmp();
        self.line(format!("{b1} = udiv i64 {hi_adj}, {}", info.quantum));
        let p0 = self.tmp();
        self.line(format!(
            "{p0} = getelementptr {pt_ty}, ptr {partials}, i64 0, i64 {b0}, i64 0"
        ));
        self.line(format!("store {acc_llt} {fin}, ptr {p0}"));

        let bstart = self.tmp();
        self.line(format!("{bstart} = add i64 {b0}, 1"));
        self.line(format!("store i64 {bstart}, ptr {bctr}"));
        let (fh, fb) = (self.label(), self.label());
        self.line(format!("br label %{fh}"));
        self.label_line(&fh);
        let bi = self.tmp();
        self.line(format!("{bi} = load i64, ptr {bctr}"));
        let fdone = self.tmp();
        self.line(format!("{fdone} = icmp uge i64 {bi}, {b1}"));
        self.line(format!("br i1 {fdone}, label %{done}, label %{fb}"));
        self.label_line(&fb);
        let pi = self.tmp();
        self.line(format!(
            "{pi} = getelementptr {pt_ty}, ptr {partials}, i64 0, i64 {bi}, i64 0"
        ));
        self.line(format!("store {acc_llt} {identity}, ptr {pi}"));
        let bi1 = self.tmp();
        self.line(format!("{bi1} = add i64 {bi}, 1"));
        self.line(format!("store i64 {bi1}, ptr {bctr}"));
        self.line(format!("br label %{fh}"));
        self.label_line(&done);
    }

    /// Final combine body (`@task{id}`) for a regroupable CPU whole fold:
    /// reduces the `<= 64` cache-line-padded partials + `acc0` into `target`.
    pub(super) fn emit_fold_combine(&mut self, info: &super::drive::SplitFoldInfo) {
        let morph = self.ir.morphism(info.site).expect("fold resolves");
        let source = morph.source;
        let target = morph.target;
        let (acc_llt, acc0) = self
            .load_component(source, info.captures)
            .expect("fold acc");
        let fp = self
            .frame
            .as_ref()
            .expect("split fold has frame")
            .fold_partials[info.site]
            .clone();
        let pt_ty = format!("[{} x [{} x {}]]", fp.blocks, fp.stride, fp.acc_llt);
        let partials = self.tmp();
        self.line(format!(
            "{partials} = getelementptr %Frame, ptr %frame, i32 0, i32 {}",
            fp.index
        ));
        let accslot = self.scratch(&acc_llt);
        let bctr = self.scratch("i64");
        self.line(format!("store {acc_llt} {acc0}, ptr {accslot}"));
        self.line(format!("store i64 0, ptr {bctr}"));
        let (ch, cb, cd) = (self.label(), self.label(), self.label());
        self.line(format!("br label %{ch}"));
        self.label_line(&ch);
        let bi = self.tmp();
        self.line(format!("{bi} = load i64, ptr {bctr}"));
        let cdone = self.tmp();
        self.line(format!("{cdone} = icmp uge i64 {bi}, {}", fp.blocks));
        self.line(format!("br i1 {cdone}, label %{cd}, label %{cb}"));
        self.label_line(&cb);
        let pi = self.tmp();
        self.line(format!(
            "{pi} = getelementptr {pt_ty}, ptr {partials}, i64 0, i64 {bi}, i64 0"
        ));
        let v = self.tmp();
        self.line(format!("{v} = load {acc_llt}, ptr {pi}"));
        let a = self.tmp();
        self.line(format!("{a} = load {acc_llt}, ptr {accslot}"));
        let na = self.combine_fold_step(info.op, &info.acc_ty, &acc_llt, &a, &v);
        self.line(format!("store {acc_llt} {na}, ptr {accslot}"));
        let bi1 = self.tmp();
        self.line(format!("{bi1} = add i64 {bi}, 1"));
        self.line(format!("store i64 {bi1}, ptr {bctr}"));
        self.line(format!("br label %{ch}, !llvm.loop !@HOST_COMBINE_LOOP@"));
        self.label_line(&cd);
        let fin = self.tmp();
        self.line(format!("{fin} = load {acc_llt}, ptr {accslot}"));
        self.store_obj(target, &acc_llt, &fin);
    }
}
