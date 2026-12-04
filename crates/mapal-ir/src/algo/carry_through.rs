//! **`carry_through`**: the outputs of a function that are an input array,
//! carried through its loop.
//!
//! A loop that stands as a function of its own (a nested loop, ADR-0012; a
//! helper written by hand) takes the arrays its trips write as arguments and
//! returns them. As values, the argument and the result are two arrays; as
//! bytes they need not be: when the function reads input slot `p` only to
//! start the loop state the output position `q` leaves with, every version
//! of that array between the two is the one before it with some cells
//! written (`Update`, a `Phi` of versions, a call that carries it through in
//! turn). So the result may stand in the argument's own buffer — a caller
//! whose argument is dead after the call passes its buffer and reads the
//! result there, and no byte moves per call. Whether a caller may is its own
//! question (`last_use_plan`, `access_plan`, its buffers); this fact is the
//! callee's half: which `(q, p)` pairs it has.
//!
//! Derived from the graph alone: the output is a canonical loop's exit
//! (`loop_plan`), the exit payload's position `q` traces back to one state
//! position of the merge through forwarding and in-place versions, each
//! trip's next state at that position does too (a trip that makes the array
//! anew — a map over the state — hands on another array: nothing is carried
//! through), and that state's init is input slot `p` through products each
//! read once.

use crate::graph::{CategoryIr, FuncId, ObjectId, Operation};
use crate::ty::Ty;

/// One pair of [`CategoryIr::carry_through`]: output position `out` (a
/// component path; empty: the output is the array) is input slot `slot`
/// (`None`: the input is the array) carried through the function's loop.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CarryThrough {
    pub out: Vec<u32>,
    pub slot: Option<u32>,
    /// The loop's merge and the state position the array is carried at.
    pub merge: ObjectId,
    pub state: Vec<u32>,
}

/// The array positions of `ty` (component paths; `[]`: `ty` is an array).
fn array_paths(ty: &Ty, at: &mut Vec<u32>, out: &mut Vec<Vec<u32>>) {
    match ty {
        Ty::Array { .. } => out.push(at.clone()),
        Ty::Tuple(ts) => {
            for (k, t) in ts.iter().enumerate() {
                at.push(k as u32);
                array_paths(t, at, out);
                at.pop();
            }
        }
        Ty::Struct { fields, .. } => {
            for (k, (_, t)) in fields.iter().enumerate() {
                at.push(k as u32);
                array_paths(t, at, out);
                at.pop();
            }
        }
        _ => {}
    }
}

fn ty_at<'t>(ty: &'t Ty, path: &[u32]) -> Option<&'t Ty> {
    path.iter().try_fold(ty, |t, &k| match t {
        Ty::Array { .. } => None,
        _ => t.component_ty(k),
    })
}

impl CategoryIr {
    /// The carry-through pairs of `f` (module doc). Stored on the graph.
    pub fn carry_through(&self, f: FuncId) -> Vec<CarryThrough> {
        self.fact(
            f,
            |s| &s.carry_through,
            || self.carry_through_in(f, &mut Vec::new()),
        )
    }

    /// [`Self::carry_through`] with the functions being computed (a callee
    /// that reaches one of them carries nothing through: recursion).
    fn carry_through_in(&self, f: FuncId, open: &mut Vec<FuncId>) -> Vec<CarryThrough> {
        let mut out = Vec::new();
        let Some(fd) = self.func(f) else {
            return out;
        };
        if open.contains(&f) {
            return out;
        }
        let &[exit] = self.in_edges(fd.output) else {
            return out;
        };
        if self.morphisms[exit].op != Operation::LoopExit {
            return out;
        }
        let route = self.morphisms[exit].source;
        let Some(plan) = self
            .loop_structure(f)
            .iter()
            .flat_map(|scc| scc.merges.iter())
            .filter_map(|&mg| self.loop_plan(f, mg))
            .find(|p| p.exit_route == route && p.exits == [exit])
        else {
            return out;
        };
        let Some(payload) = self.pair_slot_source(route, 0) else {
            return out;
        };
        let (in_ty, out_ty) = (&self.objects[fd.input].ty, &self.objects[fd.output].ty);
        let mut paths = Vec::new();
        array_paths(out_ty, &mut Vec::new(), &mut paths);
        open.push(f);
        let next = self.pair_slot_source(plan.back_route, 0);
        for q in paths {
            let Some(state) = self.carried_state(payload, &q, plan.merge, open) else {
                continue;
            };
            // Each trip hands on a version of the same array (a trip that
            // makes the next state anew — a map over it — carries nothing
            // through: its bytes are another buffer's every trip).
            if next.and_then(|n| self.carried_state(n, &state, plan.merge, open))
                != Some(state.clone())
            {
                continue;
            }
            let Some(slot) = self.init_slot(fd.input, plan.init, &state) else {
                continue;
            };
            let arg_ty = match slot {
                Some(p) => in_ty.component_ty(p),
                None => Some(in_ty),
            };
            if arg_ty.is_none() || arg_ty != ty_at(out_ty, &q) {
                continue;
            }
            // One output a slot, one a state position.
            if out
                .iter()
                .any(|c: &CarryThrough| c.slot == slot || c.state == state)
            {
                out.retain(|c| c.slot != slot && c.state != state);
                continue;
            }
            out.push(CarryThrough {
                out: q,
                slot,
                merge: plan.merge,
                state,
            });
        }
        open.pop();
        out
    }

    /// The state position of `merge` every version at position `path` of `o`
    /// is a version of: back through products, projections, both arms of a
    /// `Phi`, an `Update`'s array and a call's carried-through argument.
    fn carried_state(
        &self,
        o: ObjectId,
        path: &[u32],
        merge: ObjectId,
        open: &mut Vec<FuncId>,
    ) -> Option<Vec<u32>> {
        let mut found: Option<Vec<u32>> = None;
        let mut stack = vec![(o, path.to_vec())];
        let mut steps = 0;
        while let Some((o, path)) = stack.pop() {
            steps += 1;
            if steps > 1024 {
                return None;
            }
            if o == merge {
                match &found {
                    Some(s) if *s != path => return None,
                    _ => found = Some(path),
                }
                continue;
            }
            let &[m] = self.in_edges(o) else {
                // A product: its `Pair` of that slot.
                let (&k, rest) = path.split_first()?;
                stack.push((self.pair_slot_source(o, k)?, rest.to_vec()));
                continue;
            };
            let morph = &self.morphisms[m];
            match morph.op {
                Operation::Pair { slot, .. } => {
                    let (&k, rest) = path.split_first()?;
                    if k != slot {
                        return None;
                    }
                    stack.push((morph.source, rest.to_vec()));
                }
                Operation::Proj { index } => {
                    let mut p = vec![index];
                    p.extend(&path);
                    stack.push((morph.source, p));
                }
                Operation::Phi => {
                    stack.push((self.pair_slot_source(morph.source, 0)?, path.clone()));
                    stack.push((self.pair_slot_source(morph.source, 1)?, path));
                }
                Operation::Update if path.is_empty() => {
                    stack.push((self.pair_slot_source(morph.source, 0)?, path));
                }
                Operation::Call(g) => {
                    let through = self.carry_through_in(g, open);
                    let c = through.iter().find(|c| c.out == path)?;
                    let arg = match c.slot {
                        Some(p) => self.pair_slot_source(morph.source, p)?,
                        None => morph.source,
                    };
                    stack.push((arg, Vec::new()));
                }
                _ => return None,
            }
        }
        found
    }

    /// The input slot the loop's init holds at `state`, when nothing else
    /// reads it: `Some(None)` — the input itself.
    fn init_slot(&self, input: ObjectId, init: ObjectId, state: &[u32]) -> Option<Option<u32>> {
        let mut o = init;
        for &k in state {
            if self.out_edges(o).len() != 1 {
                return None;
            }
            o = self.pair_slot_source(o, k)?;
        }
        if self.out_edges(o).len() != 1 {
            return None;
        }
        if o == input {
            return Some(None);
        }
        let &[m] = self.in_edges(o) else {
            return None;
        };
        let morph = &self.morphisms[m];
        let Operation::Proj { index } = morph.op else {
            return None;
        };
        if morph.source != input {
            return None;
        }
        // Every reader of the input is a projection; this slot's is the one.
        let mut same = 0;
        for &e in self.out_edges(input) {
            match self.morphisms[e].op {
                Operation::Proj { index: k } => same += usize::from(k == index),
                _ => return None,
            }
        }
        (same == 1).then_some(Some(index))
    }
}
