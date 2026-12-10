//! the function drivers: `emit`, `emit_parallel`, `emit_task`, the `topo_order` walks
//!
//! Split out of the former single-file `func.rs` (S41); behaviour is byte-identical.

use super::*;

mod parallel;
mod task;

/// Metadata for a regroupable CPU whole `Fold` split into a parallel partial
/// pass (`@task{id}_fold`) and a tiny scalar combine (`@task{id}`).
#[derive(Clone)]
pub(in crate::func) struct SplitFoldInfo {
    pub(in crate::func) task_id: usize,
    pub(in crate::func) site: MorphismId,
    pub(in crate::func) body: FuncId,
    pub(in crate::func) captures: u32,
    pub(in crate::func) op: mapal_ir::RowFoldOp,
    pub(in crate::func) acc_ty: mapal_ir::Ty,
    pub(in crate::func) acc_llt: String,
    pub(in crate::func) k: u64,
    pub(in crate::func) quantum: u64,
    pub(in crate::func) blocks: u64,
    pub(in crate::func) stride: u64,
    pub(in crate::func) ns: u64,
    pub(in crate::func) live_bytes: u64,
    pub(in crate::func) compute: bool,
    pub(in crate::func) width: u64,
}

const MAX_FOLD_BLOCKS: u64 = 64;

/// `(kind, width)` a split of serial `ns` registers under the profile's
/// per-lane wave ([`crate::profile::DispatchCost::width`]): one lane is
/// `kind = 0` (inline), the whole pool `width = 0`; without the fact `(1, 0)`,
/// the registration every build made before it.
fn registration(profile: &TargetProfile, ns: u64) -> (u64, u64) {
    match profile.dispatch.and_then(|c| c.width(ns)) {
        Some(1) => (0, 0),
        Some(w) => (1, w),
        None => (1, 0),
    }
}

impl<'a> FnEmit<'a> {
    /// Whether a split task's estimated SERIAL time is under what one dispatch
    /// costs — in which case the pool is a net loss and it should run inline
    /// (plan-s50 P3).
    ///
    /// A roofline, not an operation count: `max(flops / flops_per_ns,
    /// bytes / bytes_per_ns)`. The compute term alone gets `conv2d` wrong by
    /// 3.7x in the wrong direction, because half the flops of an `nn4_256` layer
    /// take nearly four times as long when the kernel is memory-bound.
    ///
    /// `None` dispatch economics — every profile except the one part these were
    /// measured on — means this always answers false, i.e. exactly the
    /// behaviour before the rule existed.
    pub(super) fn under_dispatch_cost(&self, task: &mapal_ir::Task) -> bool {
        let Some(cost) = self.profile.dispatch else {
            return false;
        };
        // local-rtx-5080: with the wave priced per lane, "inline" is the width
        // rule's one-lane answer, for every site the facts can estimate.
        if cost.lanes >= 2 {
            return self.task_width(task) == Some(1);
        }
        let TaskKind::Split { site, n } = &task.kind else {
            return false;
        };
        let n = *n;
        // ONLY A RECOGNISED TILE SITE IS ESTIMATED, and the reason is that a
        // wrong verdict is not symmetric: dispatching something small costs one
        // wave, while inlining something large costs the whole parallel
        // speedup. The first build estimated elementwise maps too, as
        // `3 * n * width` bytes at the streaming rate, and got two of fourteen
        // shapes wrong in exactly that expensive direction — `transpose_512`
        // (estimated 25 us, real serial 142 us, parallel is 1.85x) because a
        // permutation does not run at streaming rate, and `fir_65536`
        // (estimated 6 us, real 91 us, parallel is 1.38x) because a 64-tap
        // window reads far more than three values per output.
        //
        // A tile record carries `rows`, `c`, `k` and `elem`, which is exactly
        // what the roofline needs. Without one there is no basis, so there is no
        // verdict — the task is dispatched, as it was before this rule.
        let Some(record) = self.tile_plan.as_ref().and_then(|p| p.sites.get(*site)) else {
            return false;
        };
        // `k` multiply-adds per output element; each operand panel and the
        // output walked once (the roofline S62 `place` reads too).
        let flops = 2u64.saturating_mul(n).saturating_mul(record.k);
        let bytes = crate::profile::tile_bytes(record.rows, record.c, record.k, &record.elem);
        let ns = crate::profile::roofline_ns(flops, bytes, cost.flops_per_ns, cost.bytes_per_ns);
        ns < cost.dispatch_ns
    }

    /// A split task's serial nanoseconds at one lane's rates, from the facts
    /// that carry its work: a tile site's record (as [`Self::under_dispatch_cost`])
    /// or a cell site's (`cell_plan`: `work` element steps per cell, each a
    /// multiply-add; every read and the write one element each). `None` for a
    /// task neither recognizer describes.
    ///
    /// A LOWER bound: a strided read (a transpose) moves a line per element
    /// and a window re-reads; neither is priced. That is the direction the
    /// width rule tolerates ([`crate::profile::DispatchCost::lanes`]).
    fn serial_ns(&self, task: &mapal_ir::Task) -> Option<u64> {
        let cost = self.profile.dispatch?;
        let (flops, bytes) = self.task_work(task)?;
        Some(crate::profile::roofline_ns(
            flops,
            bytes,
            cost.flops_per_ns,
            cost.bytes_per_ns,
        ))
    }

    /// ADR-0054: a split task's placement descriptor — its serial ns at one
    /// lane ([`Self::serial_ns`]), the working set it runs in (its distinct
    /// bytes, [`Self::task_bytes`], or the `residence_plan` working set of its
    /// output, whichever is larger) and whether it is compute-bound at one
    /// lane (its flops at the lane's FMA rate past its distinct bytes at the
    /// lane's stream rate — the bytes it streams once its windows' re-reads
    /// hit in cache: a FIR's 64 taps compute-bound, a 3×3 convolution's 9
    /// not): the roofline's own inputs, no new estimate. `None` where the
    /// width rule has none either (no per-lane dispatch fact).
    pub(super) fn task_desc(&self, task: &mapal_ir::Task) -> Option<(u64, u64, bool)> {
        // With the width rule's own fact only (a pool measured per lane): a
        // hand-measured profile's emission is byte-identical to before.
        let cost = self.profile.dispatch.filter(|c| c.lanes >= 2)?;
        let (flops, bytes) = self.task_work(task)?;
        let ns = crate::profile::roofline_ns(flops, bytes, cost.flops_per_ns, cost.bytes_per_ns);
        let distinct = self.task_bytes(task).unwrap_or(bytes);
        let compute = flops / cost.flops_per_ns.max(1) >= distinct / cost.bytes_per_ns.max(1);
        // The working set it runs in: its own distinct bytes, or — larger —
        // the peak bytes live while its output waits for its last reader
        // (`residence_plan`: its producers' and siblings' arrays too).
        let live = match &task.kind {
            TaskKind::Split { site, .. } => self
                .ir
                .morphism(*site)
                .map_or(0, |m| self.ir.residence_plan(self.f).working_set(m.target)),
            TaskKind::Seq { .. } => 0,
        };
        Some((ns, distinct.max(live), compute))
    }

    /// ADR-0054: the distinct bytes a split task touches — its working set,
    /// set against an L3 domain: a tile site's operands' distinct elements
    /// and output ([`crate::profile::site_bytes`]); a cell site's output and,
    /// for each read edge of [`mapal_ir::CategoryIr::footprint_plan`], the
    /// producer elements its cells reach (`Edge::distinct`: a window's run
    /// once, not its taps — FIR's 64 taps over `x` are `n + 63` elements; a
    /// strided read its points; an unproven read the producer whole; a law
    /// none). `None` without a split site.
    fn task_bytes(&self, task: &mapal_ir::Task) -> Option<u64> {
        let TaskKind::Split { site, n } = &task.kind else {
            return None;
        };
        if let Some(r) = self.tile_plan.as_ref().and_then(|p| p.sites.get(*site)) {
            // Each operand's distinct elements (a window's run, not its taps).
            return Some(crate::profile::site_bytes(r, true));
        }
        if let Some(rf) = self.ir.row_fold(self.f).get(*site) {
            let elem = crate::profile::elem_bytes(&rf.elem);
            let read_elems = if rf.a.ci == 0 {
                rf.k
            } else {
                n.saturating_mul(rf.k)
            };
            return Some(n.saturating_add(read_elems).saturating_mul(elem));
        }
        // An array's leaf elements and their bytes (a pair's fields summed).
        fn flat(ty: &mapal_ir::Ty) -> (u64, u64) {
            match ty {
                mapal_ir::Ty::Array { elem, size } => {
                    let (n, b) = flat(elem);
                    (size.saturating_mul(n), b)
                }
                mapal_ir::Ty::Tuple(fields) => (1, fields.iter().map(|f| flat(f).1).sum()),
                leaf => (1, crate::profile::elem_bytes(leaf)),
            }
        }
        let m = self.ir.morphism(*site)?;
        let (_, out_b) = flat(&self.ir.object(m.target)?.ty);
        let mut bytes = n.saturating_mul(out_b);
        for edge in self.ir.footprint_plan(self.f).of(*site) {
            let b = self.ir.object(edge.producer).map_or(4, |o| flat(&o.ty).1);
            bytes = bytes.saturating_add(edge.distinct.saturating_mul(b));
        }
        Some(bytes)
    }

    /// A split task's `(flops, bytes)`: a tile site's record, a row-fold
    /// site's (`row_fold`), or a cell site's (`cell_plan`), as
    /// [`Self::serial_ns`] prices them.
    fn task_work(&self, task: &mapal_ir::Task) -> Option<(u64, u64)> {
        let TaskKind::Split { site, n } = &task.kind else {
            return None;
        };
        let work = if let Some(record) = self.tile_plan.as_ref().and_then(|p| p.sites.get(*site)) {
            (
                2u64.saturating_mul(*n).saturating_mul(record.k),
                crate::profile::tile_bytes(record.rows, record.c, record.k, &record.elem),
            )
        } else if let Some(rf) = self.ir.row_fold(self.f).get(*site) {
            let elem = crate::profile::elem_bytes(&rf.elem);
            (
                n.saturating_mul(rf.k.max(1)),
                n.saturating_mul(rf.k.saturating_add(1))
                    .saturating_mul(elem),
            )
        } else {
            let cells = self.ir.cell_plan(self.f);
            let cell = cells.get(*site)?;
            let m = self.ir.morphism(*site)?;
            let elem = match self.ir.object(m.target).map(|o| &o.ty) {
                Some(mapal_ir::Ty::Array { elem, .. }) => crate::profile::elem_bytes(elem),
                _ => 4,
            };
            (
                2u64.saturating_mul(*n).saturating_mul(cell.work.max(1)),
                n.saturating_mul(cell.reads.len() as u64 + 1)
                    .saturating_mul(elem),
            )
        };
        Some(work)
    }

    /// Whether a non-pinned `Seq` task holding a single regroupable `Fold`
    /// should split into a parallel slice reduction (`@task{id}_fold`) + scalar
    /// combine (`@task{id}`).
    ///
    /// Derived purely from IR & machine facts:
    /// - `step_algebra(body).regroup` proves associativity (`+`, `*`, running
    ///   `max`/`min`) and exactness;
    /// - `traps_where_written` / `reads_clock` guarantee trap- & effect-freedom;
    /// - ADR-0040 order rules admit integer exact folds whenever order is not
    ///   `Sequential` and float folds only under `Order::Free` (`gpu_arms.regroup`);
    /// - `DispatchCost` roofline (`registration`) splits only when parallel
    ///   dispatch beats 1-lane execution.
    pub(in crate::func) fn split_fold_info(
        &self,
        task_id: usize,
        task: &mapal_ir::Task,
    ) -> Option<SplitFoldInfo> {
        if task.pinned || !self.gpu_arms.regroup {
            return None;
        }
        let TaskKind::Seq { morphisms } = &task.kind else {
            return None;
        };
        let &[m] = morphisms.as_slice() else {
            return None;
        };
        let morph = self.ir.morphism(m)?;
        let Operation::Fold { body, captures } = morph.op else {
            return None;
        };
        if self.ir.traps_where_written(m) || self.ir.reads_clock(m) {
            return None;
        }
        let alg = self.ir.step_algebra(body);
        let regroup = alg.regroup.as_ref()?;
        if regroup.k < 4096 {
            return None;
        }
        let allowed = if regroup.exact {
            self.order != crate::Order::Sequential
        } else {
            self.order == crate::Order::Free
        };
        if !allowed {
            return None;
        }
        let acc_ty = self.obj_ty(morph.target);
        let (acc_llt, acc_bytes) = match &acc_ty {
            mapal_ir::Ty::Float { bits: 32 } => ("float".to_owned(), 4u64),
            mapal_ir::Ty::Float { bits: 64 } => ("double".to_owned(), 8u64),
            mapal_ir::Ty::Int { bits: 32, .. } => ("i32".to_owned(), 4u64),
            mapal_ir::Ty::Int { bits: 64, .. } => ("i64".to_owned(), 8u64),
            _ => return None,
        };
        let src_ty = self.obj_ty(morph.source);
        let arr_ty = src_ty.component_ty(captures + 1)?;
        let elem_b = match arr_ty {
            mapal_ir::Ty::Array { elem, .. } => crate::profile::elem_bytes(elem),
            _ => return None,
        };
        let folded_obj = self.pair_source(morph.source, captures + 1);
        let folded_elided_law = folded_obj.is_some_and(|o| {
            self.elided_arrays.contains_key(o)
                && self
                    .elem_law(o)
                    .is_some_and(|l| !matches!(l, ElemSrc::Load { .. }))
        });
        if folded_obj.is_some_and(|o| self.elided_arrays.contains_key(o)) && !folded_elided_law {
            return None;
        }
        let mut foot_bytes = 0u64;
        for edge in self.ir.footprint_plan(self.f).of(m) {
            let b = self.ir.object(edge.producer).map_or(4, |o| match &o.ty {
                mapal_ir::Ty::Array { elem, .. } => crate::profile::elem_bytes(elem),
                leaf => crate::profile::elem_bytes(leaf),
            });
            foot_bytes = foot_bytes.saturating_add(edge.distinct.saturating_mul(b));
        }
        let base_bytes = if folded_elided_law {
            regroup.k
        } else {
            regroup.k.saturating_mul(elem_b)
        };
        let bytes = foot_bytes.max(base_bytes).max(regroup.k);
        let res = self.ir.residence_plan(self.f);
        let live_bytes = bytes
            .max(res.working_set(morph.target))
            .max(folded_obj.map_or(0, |o| res.working_set(o)));
        let flops = if alg.fma.is_empty() {
            regroup.k
        } else {
            2u64.saturating_mul(regroup.k)
        };
        let (ns, compute, width) = match self.profile.dispatch {
            Some(cost) if cost.lanes >= 2 => {
                let ns =
                    crate::profile::roofline_ns(flops, bytes, cost.flops_per_ns, cost.bytes_per_ns);
                let (kind, w) = registration(self.profile, ns);
                if kind == 0 {
                    return None;
                }
                let compute = flops / cost.flops_per_ns.max(1) >= bytes / cost.bytes_per_ns.max(1);
                (ns.max(1), compute, w)
            }
            Some(cost) => {
                let ns =
                    crate::profile::roofline_ns(flops, bytes, cost.flops_per_ns, cost.bytes_per_ns);
                if ns < cost.dispatch_ns {
                    return None;
                }
                (ns.max(1), false, 0)
            }
            None => {
                if regroup.k < 65_536 {
                    return None;
                }
                (0, false, 0)
            }
        };
        let quantum = regroup
            .k
            .div_ceil(MAX_FOLD_BLOCKS)
            .max(4096)
            .next_multiple_of(64);
        let blocks = regroup.k.div_ceil(quantum);
        if blocks < 2 {
            return None;
        }
        let line = self
            .profile
            .l1d
            .map_or(64, |l| l.line_bytes.max(self.profile.vec_bytes));
        let stride = (line / acc_bytes).max(1);
        Some(SplitFoldInfo {
            task_id,
            site: m,
            body,
            captures,
            op: regroup.op,
            acc_ty,
            acc_llt,
            k: regroup.k,
            quantum,
            blocks,
            stride,
            ns,
            live_bytes,
            compute,
            width,
        })
    }

    /// The `width` a split task registers (mapal-rt `TaskDef::width`): the
    /// lanes [`crate::profile::DispatchCost::width`] gives its serial estimate,
    /// `None` without a per-lane fact or an estimate (registered `0`, the whole
    /// pool, as before).
    pub(super) fn task_width(&self, task: &mapal_ir::Task) -> Option<u64> {
        self.profile.dispatch?.width(self.serial_ns(task)?)
    }

    /// Emit the function body: prologue store, the topo walk, epilogue return.
    pub fn emit(self) -> String {
        self.emit_ordered().0
    }

    /// [`Self::emit`] and the split folds it compiled under
    /// [`crate::Order::Fixed`] (ADR-0040 D3).
    pub fn emit_ordered(mut self) -> (String, Vec<crate::FoldOrder>) {
        let fd = self.ir.func(self.f).expect("func resolves");
        let ret_ty = self.obj_ty(fd.output);
        let fname = if self.cell_slots.is_empty() {
            self.fnames[self.f].clone()
        } else {
            format!("{}{}", self.fnames[self.f], self.cell_suffix)
        };

        // Only the entry function's frame is once-per-program (plan-s29
        // composition rule 4); the parallel entry goes through `emit_parallel`,
        // so reaching here as the entry IS the sequential flavor.
        self.heap_ok = self.f == self.ir.entry();
        // structure: a non-entry Named fn (a decode step called per token)
        // takes its big blocks from the per-call arena instead of its stack.
        let named = self.ir.func(self.f).expect("func resolves").kind == FuncKind::Named;
        if !self.heap_ok && named && self.cell_slots.is_empty() && self.lanes.is_none() {
            self.heap_ok = true;
            self.frame_heap = true;
        }

        let in_llt = self.prepare_storage();
        self.allocate_local_slots(&in_llt);

        // Prologue: store the incoming parameter into its slot.
        if let Some(t) = &in_llt
            && let Some(ps) = self.slot(fd.input)
        {
            self.line(format!("store {t} %arg, ptr {ps}"));
        }

        // The topo walk (DESIGN §2/§3).
        self.walk();

        // Epilogue: return the output slot (or void). structure: an output of
        // arrays was written through `%out` already.
        let sig_ret = match lower_ty(&ret_ty) {
            Some(_) if self.out_ptr => {
                if self.perf_timing {
                    self.line("call void @mapal_perf_end()");
                }
                self.resident_teardown();
                self.heap_teardown();
                self.line("ret void");
                "void".to_string()
            }
            Some(t) => {
                let os = self.slot(fd.output).expect("non-void return has a slot");
                let v = self.tmp();
                self.line(format!("{v} = load {t}, ptr {os}"));
                if self.perf_timing {
                    self.line("call void @mapal_perf_end()");
                }
                self.resident_teardown();
                self.heap_teardown();
                self.line(format!("ret {t} {v}"));
                t
            }
            None => {
                if self.perf_timing {
                    self.line("call void @mapal_perf_end()");
                }
                self.resident_teardown();
                self.heap_teardown();
                self.line("ret void");
                "void".to_string()
            }
        };

        // Truthful fn attributes (suggestions #7; `FnAttrs`): clean fns are
        // `readonly nounwind` (+ `willreturn` when the closure can't loop or
        // recurse); a clean fn's bare-`ptr` by-ref array parameter additionally
        // carries `noalias nocapture readonly` (the callee never writes through
        // it, never lets it escape, and — the single pointer argument — it
        // aliases nothing else the fn accesses). Unclean fns stay bare.
        let clean = self.attrs.clean(self.f) && !self.runtime_write && !self.perf_timing;
        let param = match &in_llt {
            Some(t) if clean && t == "ptr" && self.byref.is_some() && !self.out_ptr => {
                format!("{t} noalias nocapture readonly %arg")
            }
            Some(t) => format!("{t} %arg"),
            None => String::new(),
        };
        // structure: the caller's storage for an output of arrays.
        let (param, clean) = match (self.out_ptr, param.is_empty()) {
            (false, _) => (param, clean),
            (true, true) => ("ptr noalias %out".to_string(), false),
            (true, false) => (format!("{param}, ptr noalias %out"), false),
        };
        // `cell-lanes`: the lane variant meets its warp in shuffles — a
        // convergent call no optimizer may sink under the lane-0 store.
        let fn_attrs = if self.lanes.is_some() {
            " convergent nounwind"
        } else if clean {
            if self.attrs.loopy(self.f) {
                " readonly nounwind"
            } else {
                " readonly nounwind willreturn"
            }
        } else {
            ""
        };
        let perf_begin = if self.perf_timing {
            "  call void @mapal_perf_begin()\n"
        } else {
            ""
        };
        // `cell-law`'s device variant: its own name, the values after `%arg`.
        let fname = if self.cell_vals.is_empty() {
            fname
        } else {
            gpu::cell_variant(&fname)
        };
        let fname = match (self.lanes.is_some(), self.lane_trips) {
            (false, _) => fname,
            (true, crate::profile::NAIVE_UNROLL) => gpu::lanes_variant(&fname),
            // residency `fly-unroll`: its own depth, its own name.
            (true, t) => format!("{}_u{t}", gpu::lanes_variant(&fname)),
        };
        let fname = if self.device_trap {
            gpu::trap_variant(&fname)
        } else {
            fname
        };
        let param = self
            .cell_vals
            .iter()
            .fold(param, |p, (s, t)| format!("{p}, {t} %cv{s}"));
        // `tile-post`: the epilogue variant, its fold's value after `%arg`.
        let (fname, param) = match self.post_fold {
            Some(fold) => {
                let t = self.ir.morphism(fold).expect("fold resolves").target;
                let llt = lower_ty(&self.obj_ty(t)).expect("a fold value lowers");
                (gpu::post_variant(&fname), format!("{param}, {llt} %fv"))
            }
            None => (fname, param),
        };
        self.zero_slots_rest();
        if self.frame_heap && self.heap_used {
            self.allocas
                .insert_str(0, "  %hmark = call i64 @mapal_rt_frame_mark()\n");
        }
        let text = format!(
            "define internal {sig_ret} @{fname}({param}){fn_attrs} {{\nentry:\n{}{}{}}}\n{}{}",
            perf_begin, self.allocas, self.body, self.cand_tables, self.host_par_fns
        );
        (text, self.orders)
    }
}
