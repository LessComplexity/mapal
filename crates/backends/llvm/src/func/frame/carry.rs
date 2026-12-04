//! Carry-through calls: an array a callee's loop carries from an argument to
//! its output stands in the argument's own buffer.
//!
//! The fact is the callee's (`CategoryIr::carry_through`: output position `q`
//! is input slot `p` carried through its loop, nothing else reading the
//! slot). The ABI over it, for a Named function whose output goes through
//! `%out`: **the callee leaves position `q`'s bytes in the buffer argument
//! `p` points at, and writes nothing at `%out`'s position `q`.** Its loop
//! then needs no copy of its own on entry (the trips write the argument's
//! buffer) and none into `%out` on exit.
//!
//! The caller decides what that buffer is, by the rule an in-place `Update`
//! follows (`writes_in_place`: its bytes are this function's — or its loop's
//! state — and no view of them is read after the call, `LastUsePlan`):
//!
//! - **in place**: the argument's own buffer. The result is the argument
//!   written in place — the object that holds it (the call's target, or the
//!   one projection of the target's position) shares the argument's storage,
//!   exactly as an `Update`'s target does. No byte moves per call.
//! - **a copy**: the output's own storage at `q`, filled with the argument
//!   first (the one copy the facts require: the argument is read again).
//!
//! OFF: the `by-ref` rung's (`--gpu-off=by-ref`), with which it shares the
//! view layout.

use super::*;
use mapal_ir::CarryThrough;

impl<'a> FnEmit<'a> {
    /// The pairs callee `g` carries through under the ABI (module doc): a
    /// Named function writing through `%out`, positions at most one deep.
    pub(in crate::func) fn carry_of(&self, g: FuncId) -> Vec<CarryThrough> {
        if !self.by_ref || g == self.ir.entry() {
            return Vec::new();
        }
        let Some(fd) = self.ir.func(g) else {
            return Vec::new();
        };
        if fd.kind != FuncKind::Named || !out_by_ptr(&self.obj_ty(fd.output)) {
            return Vec::new();
        }
        let mut pairs = self.ir.carry_through(g);
        pairs.retain(|c| c.out.len() <= 1);
        pairs
    }

    /// The pairs this function carries through, as its callers read them.
    pub(in crate::func) fn carry_here(&self) -> Vec<CarryThrough> {
        if !self.out_ptr || !self.cell_slots.is_empty() || self.lanes.is_some() {
            return Vec::new();
        }
        self.carry_of(self.f)
    }

    /// The object that holds position `out` of a call's `target`: the target
    /// itself, or the one projection of that position when the target is
    /// read through projections alone.
    pub(in crate::func) fn carry_holder(&self, target: ObjectId, out: &[u32]) -> Option<ObjectId> {
        let &[k] = out else {
            return out.is_empty().then_some(target);
        };
        let mut holder = None;
        for &e in self.ir.out_edges(target) {
            let mo = self.ir.morphism(e).expect("m");
            match mo.op {
                Operation::Proj { index } if index == k => {
                    if holder.replace(mo.target).is_some() {
                        return None;
                    }
                }
                Operation::Proj { .. } => {}
                _ => return None,
            }
        }
        holder
    }

    /// For `m` the morphism that makes a carried-through result's holder (a
    /// `Call`, or the projection of a call's position): the call and the
    /// argument array it would write in place — when no other argument of
    /// the call may be the same bytes.
    pub(in crate::func) fn call_in_place(&self, m: MorphismId) -> Option<(MorphismId, ObjectId)> {
        let morph = self.ir.morphism(m).expect("morphism resolves");
        let (call, out) = match morph.op {
            Operation::Call(_) => (m, Vec::new()),
            Operation::Proj { index } => match self.ir.in_edges(morph.source) {
                &[c] => (c, vec![index]),
                _ => return None,
            },
            _ => return None,
        };
        let cm = self.ir.morphism(call).expect("morphism resolves");
        let Operation::Call(g) = cm.op else {
            return None;
        };
        let c = self.carry_of(g).into_iter().find(|c| c.out == out)?;
        if self.carry_holder(cm.target, &out) != Some(morph.target) {
            return None;
        }
        let arr = match c.slot {
            Some(p) => self.pair_source(cm.source, p)?,
            None => cm.source,
        };
        if let Some(p) = c.slot {
            let mine = self.roots(arr, &[], true);
            let shared = array_paths(&self.obj_ty(cm.source))
                .into_iter()
                .filter(|q| q.as_slice() != [p])
                .any(|q| {
                    self.roots(cm.source, &q, true)
                        .iter()
                        .any(|r| *r == Root::Other || mine.contains(r))
                });
            if shared {
                return None;
            }
        }
        Some((call, arr))
    }

    /// `memcpy(dst, src)` of an `llt` unless the two are one buffer (decided
    /// where it runs: a zero length).
    fn copy_unless_same(&mut self, dst: &str, src: &str, llt: &str) {
        if dst == src {
            return;
        }
        let (e, n) = (self.tmp(), self.tmp());
        self.line(format!("{e} = icmp eq ptr {dst}, {src}"));
        self.line(format!(
            "{n} = select i1 {e}, i64 0, i64 ptrtoint (ptr getelementptr ({llt}, ptr null, i64 1) to i64)"
        ));
        self.line(format!(
            "call void @llvm.memcpy.p0.p0.i64(ptr {dst}, ptr {src}, i64 {n}, i1 false)"
        ));
    }

    /// Callee, loop entry: the state position `path` of `merge` is carried
    /// through from an argument — the trips write the argument's buffer.
    pub(in crate::func) fn carried_state(&self, merge: ObjectId, path: &[u32]) -> bool {
        self.carry_here()
            .iter()
            .any(|c| c.merge == merge && c.state == path)
    }

    /// Callee, loop exit into `%out` (component `k` of `route` → the
    /// output): every position but the carried-through ones is copied to
    /// `%out`; each of those is left in its argument's buffer (copied there
    /// only where the loop ended in another buffer). `false`: this function
    /// carries nothing through — the exit is the ordinary one.
    pub(in crate::func) fn carry_exit(&mut self, route: ObjectId, k: u32, to: ObjectId) -> bool {
        let fd = self.ir.func(self.f).expect("func resolves");
        let (input, output) = (fd.input, fd.output);
        if to != output {
            return false;
        }
        let pairs = self.carry_here();
        if pairs.is_empty() {
            return false;
        }
        let Some(cty) = self.obj_ty(route).component_ty(k).cloned() else {
            return false;
        };
        for c in &pairs {
            let at: Vec<String> = c.out.iter().map(u32::to_string).collect();
            let slot = c.slot.map_or("-".to_string(), |p| p.to_string());
            self.line(format!(
                "; mapal.carry out={} slot={slot} left in the argument's buffer",
                if at.is_empty() {
                    "-".into()
                } else {
                    at.join(".")
                }
            ));
        }
        let arg_ptr = |em: &mut Self, slot: Option<u32>| {
            em.array_operand_ptr(input, slot)
                .expect("a carried-through argument's address")
        };
        if matches!(cty, Ty::Array { .. }) {
            let src = self
                .array_operand_ptr(route, Some(k))
                .expect("array route source ptr");
            let llt = lower_ty(&cty).expect("array lowers");
            let dst = arg_ptr(self, pairs[0].slot);
            self.copy_unless_same(&dst, &src, &llt);
            return true;
        }
        let Some((_, src)) = self.component_ptr(route, k) else {
            return false;
        };
        let sp = sub_paths(&self.slot_paths(route), k);
        let skip: Vec<Vec<u32>> = pairs.iter().map(|c| c.out.clone()).collect();
        self.copy_layout_skip(&cty, "%out", &[], &src, &sp, &skip);
        let sllt = lower_ptr_paths(&cty, &sp).expect("exit payload lowers");
        for c in &pairs {
            let q = c.out[0];
            let aty = cty.component_ty(q).cloned().expect("carried position");
            let llt = lower_ty(&aty).expect("array lowers");
            let field = self
                .field_ptr(&src, &cty, &sllt, q)
                .expect("carried position's field");
            let from = if sp.iter().any(|p| p.as_slice() == [q]) {
                let p = self.tmp();
                self.line(format!("{p} = load ptr, ptr {field}"));
                p
            } else {
                field
            };
            let dst = arg_ptr(self, c.slot);
            self.copy_unless_same(&dst, &from, &llt);
        }
        true
    }

    /// Caller: the carried-through positions of the call `source → target`
    /// to `g`, each with whether its result stands in the argument's buffer
    /// (`Some(arr)`: in place, the holder shares `arr`'s storage).
    pub(in crate::func) fn call_carries(
        &self,
        target: ObjectId,
        g: FuncId,
    ) -> Vec<(CarryThrough, Option<ObjectId>)> {
        self.carry_of(g)
            .into_iter()
            .map(|c| {
                let arr = self
                    .carry_holder(target, &c.out)
                    .and_then(|h| self.update_aliases.get(h).copied());
                (c, arr)
            })
            .collect()
    }
}
