//! I4′ token exclusivity and I3 containment — seal's half (ADR-0053 D6; the
//! independent twin is `validate/token_forks.rs`, "seal Ok ⇒ validate empty").
//!
//! **I4′.** A token-bearing object's token consumers (out-edges whose target
//! carries the token, of any operation) are one, or they split. Each starts a
//! *token walk*: it follows the unique token consumer of every token-bearing
//! object it reaches, resolves a nested fork to its meet and goes on from that
//! `Phi`, and steps over a loop from its `LoopEnter` to the loop's one
//! token-carrying `LoopExit`. A walk stops at slot 0 or 1 of a `Phi` triple,
//! at a `LoopBack`, at a `LoopExit` leaving the fork's SCC, or stuck (a sink,
//! a loop with no single token exit, a loop fork reached from outside it).
//! The fork is legal iff its walks combine into one: two stopping at slots 0
//! and 1 of one triple combine there (the walk goes on from its `Phi`), and,
//! as the last step only, one stopping at a `LoopBack` into the fork's SCC
//! combines with one stopping at a `LoopExit` out of it (today's loop fork).
//! Graph-local: it reads Tarjan SCCs only, so seal runs it before
//! `check_loops`. Forks are resolved downstream-first (a reverse Kahn order of
//! the token edges, back edges aside), so a walk finds every fork it reaches
//! already resolved — no recursion (J1).
//!
//! **I3.** At each meet, the non-token results of an arm's token objects (a
//! clock's milliseconds, a read's array, an effectful call's result, a loop's
//! payload) and everything computed from them reach a token-bearing object
//! only inside that arm, and never the function's output: they die in the
//! arm or flow into its own slot; no value is computed from both arms', and
//! none reads a value written after the meet (downstream of its `Phi`, back
//! edges aside, or of the exits of a loop whose body holds the meet) — the
//! arm fires at the `Phi`, so such a value would be computed after the meet
//! (and `topo_order`, which places the `Phi` after everything its arms read,
//! would have a cycle).

use super::*;

/// Where a token walk stops.
#[derive(Clone, Copy, PartialEq, Eq)]
enum End {
    /// A `Pair { slot, arity: 3 }` (slot 0 or 1) into this `Phi` triple.
    Slot(ObjectId, u32),
    /// A `LoopBack` into this merge.
    Back(ObjectId),
    /// A `LoopExit` writing this object, outside the fork's SCC.
    Exit(ObjectId),
    /// Nothing combines with it.
    Stuck,
}

/// One walk: where it stopped and the token-bearing objects it visited.
struct Walk {
    end: End,
    region: Vec<ObjectId>,
}

/// A resolved fork: the `Phi` its walks became one at (`None`: the loop fork,
/// a terminal) and the token-bearing objects of its arms.
#[derive(Clone)]
struct Resolved {
    meet: Option<MorphismId>,
    region: Vec<ObjectId>,
}

struct Forks<'a> {
    ir: &'a CategoryIr,
    scc_of: SecondaryMap<ObjectId, usize>,
    resolved: SecondaryMap<ObjectId, Resolved>,
    /// Per stepped-over `LoopMerge`: its loop's token-bearing objects and its
    /// token-carrying exits (exit attribution stops at a `LoopExit`, ADR-0052).
    loops: SecondaryMap<ObjectId, (Vec<ObjectId>, Vec<MorphismId>)>,
    /// Triples two walks met at.
    met: SecondaryMap<ObjectId, ()>,
    /// More steps than morphisms: a walk on a cycle of token edges.
    limit: usize,
}

fn tok(ir: &CategoryIr, o: ObjectId) -> bool {
    ir.object(o)
        .map(|x| ty::ty_contains_token(&x.ty))
        .unwrap_or(false)
}

fn token_consumers(ir: &CategoryIr, o: ObjectId) -> Vec<MorphismId> {
    ir.out_edges(o)
        .iter()
        .copied()
        .filter(|&m| tok(ir, ir.morphism(m).unwrap().target))
        .collect()
}

/// The `Phi` reading triple `t`, if `t` is one.
fn phi_of(ir: &CategoryIr, t: ObjectId) -> Option<MorphismId> {
    ir.out_edges(t)
        .iter()
        .copied()
        .find(|&m| ir.morphism(m).unwrap().op == Operation::Phi)
}

/// I4′ + I3 + `TokenPhiNotJoin` over the whole graph.
pub(super) fn check_token_forks(ir: &CategoryIr) -> Result<(), IrError> {
    let mut scc_of: SecondaryMap<ObjectId, usize> = SecondaryMap::new();
    let mut base = 0usize;
    for (f, _) in ir.funcs() {
        let comps = ir.sccs(f);
        for (i, comp) in comps.iter().enumerate() {
            for &o in comp {
                scc_of.insert(o, base + i);
            }
        }
        base += comps.len();
    }
    let mut cx = Forks {
        ir,
        scc_of,
        resolved: SecondaryMap::new(),
        loops: SecondaryMap::new(),
        met: SecondaryMap::new(),
        limit: ir.morphisms().count() + 1,
    };

    // Kahn over the token-bearing objects, back edges aside: a walk only
    // moves downstream, so resolving in reverse order meets resolved forks.
    let mut indeg: SecondaryMap<ObjectId, u32> = SecondaryMap::new();
    for (o, _) in ir.objects() {
        if tok(ir, o) {
            indeg.insert(o, 0);
        }
    }
    let forward = |o: ObjectId| {
        ir.out_edges(o).iter().copied().filter(|&m| {
            let mm = ir.morphism(m).unwrap();
            mm.op != Operation::LoopBack && tok(ir, mm.target)
        })
    };
    let toks: Vec<ObjectId> = indeg.keys().collect();
    for &o in &toks {
        for m in forward(o) {
            let t = ir.morphism(m).unwrap().target;
            if let Some(d) = indeg.get_mut(t) {
                *d += 1;
            }
        }
    }
    let mut order: Vec<ObjectId> = toks.iter().copied().filter(|&o| indeg[o] == 0).collect();
    let mut cursor = 0;
    while cursor < order.len() {
        let o = order[cursor];
        cursor += 1;
        for m in forward(o) {
            let t = ir.morphism(m).unwrap().target;
            if let Some(d) = indeg.get_mut(t) {
                *d -= 1;
                if *d == 0 {
                    order.push(t);
                }
            }
        }
    }
    for &o in order.iter().rev() {
        let consumers = token_consumers(ir, o);
        if consumers.len() > 1 {
            let r = cx.resolve(o, &consumers)?;
            cx.resolved.insert(o, r);
        }
    }
    // A fork no order reached sits on a cycle of token edges: never legal.
    for &o in &toks {
        if token_consumers(ir, o).len() > 1 && !cx.resolved.contains_key(o) {
            return Err(IrError::TokenNotLinear);
        }
    }

    // I1: a token-bearing Phi reads a builder triple two walks met at.
    for (_, m) in ir.morphisms() {
        if m.op != Operation::Phi || !tok(ir, m.target) {
            continue;
        }
        let t = m.source;
        let ins = ir.in_edges(t);
        let mut slots = [false; 3];
        for &e in ins {
            if let Operation::Pair { slot, arity: 3 } = ir.morphism(e).unwrap().op
                && slot < 3
            {
                slots[slot as usize] = true;
            }
        }
        let triple = ins.len() == 3 && slots == [true; 3] && ir.out_edges(t).len() == 1;
        if !triple || !cx.met.contains_key(t) {
            return Err(IrError::TokenPhiNotJoin);
        }
    }
    Ok(())
}

impl Forks<'_> {
    /// Combine the walks of fork `o`'s `consumers` into one.
    fn resolve(&mut self, o: ObjectId, consumers: &[MorphismId]) -> Result<Resolved, IrError> {
        let scc = self.scc_of.get(o).copied();
        let mut walks: Vec<Walk> = Vec::with_capacity(consumers.len());
        for &c in consumers {
            walks.push(self.walk(c, scc, Vec::new())?);
        }
        loop {
            let pair = walks.iter().enumerate().find_map(|(i, w)| match w.end {
                End::Slot(t, 0) => walks
                    .iter()
                    .position(|v| v.end == End::Slot(t, 1))
                    .map(|j| (i, j, t)),
                _ => None,
            });
            if let Some((i, j, t)) = pair {
                let (hi, lo) = if i > j { (i, j) } else { (j, i) };
                let a = walks.swap_remove(hi);
                let b = walks.swap_remove(lo);
                let ca = self.contain(&a, t)?;
                let cb = self.contain(&b, t)?;
                // A value computed from both arms' results runs in neither.
                if ca.keys().any(|x| cb.contains_key(x)) {
                    return Err(IrError::EffectEscapesArm);
                }
                self.met.insert(t, ());
                let phi = phi_of(self.ir, t).expect("a slot end is a Phi triple");
                self.before_meet(phi, &[(&a, &ca), (&b, &cb)])?;
                let mut region = a.region;
                region.extend(b.region);
                region.push(t);
                if walks.is_empty() {
                    return Ok(Resolved {
                        meet: Some(phi),
                        region,
                    });
                }
                let w = self.walk(phi, scc, region)?;
                walks.push(w);
                continue;
            }
            if let [a, b] = &walks[..] {
                let fork = |back: End, exit: End| match (back, exit) {
                    (End::Back(m), End::Exit(x)) => {
                        scc.is_some()
                            && self.scc_of.get(m).copied() == scc
                            && self.scc_of.get(x).copied() != scc
                    }
                    _ => false,
                };
                if fork(a.end, b.end) || fork(b.end, a.end) {
                    let mut region = a.region.clone();
                    region.extend(b.region.iter().copied());
                    return Ok(Resolved { meet: None, region });
                }
            }
            return Err(IrError::TokenNotLinear);
        }
    }

    /// The walk from morphism `start` (its first step), for a fork in SCC
    /// `scc`, extending `region`.
    fn walk(
        &mut self,
        start: MorphismId,
        scc: Option<usize>,
        mut region: Vec<ObjectId>,
    ) -> Result<Walk, IrError> {
        let ir = self.ir;
        let mut cur = start;
        let mut steps = 0usize;
        loop {
            steps += 1;
            if steps > self.limit {
                return Err(IrError::TokenNotLinear);
            }
            let m = ir.morphism(cur).unwrap();
            let mut o = m.target;
            match m.op {
                Operation::LoopBack => {
                    return Ok(Walk {
                        end: End::Back(o),
                        region,
                    });
                }
                Operation::LoopExit if self.scc_of.get(o).copied() != scc => {
                    return Ok(Walk {
                        end: End::Exit(o),
                        region,
                    });
                }
                Operation::LoopEnter => {
                    let (objs, exits) = self.loop_of(o);
                    region.extend(objs);
                    let [e] = exits[..] else {
                        return Ok(Walk {
                            end: End::Stuck,
                            region,
                        });
                    };
                    o = ir.morphism(e).unwrap().target;
                }
                Operation::Pair { slot, arity: 3 } if slot < 2 && phi_of(ir, o).is_some() => {
                    return Ok(Walk {
                        end: End::Slot(o, slot),
                        region,
                    });
                }
                _ => {}
            }
            region.push(o);
            let next = token_consumers(ir, o);
            match next[..] {
                [] => {
                    return Ok(Walk {
                        end: End::Stuck,
                        region,
                    });
                }
                [n] => cur = n,
                _ => {
                    let Some(r) = self.resolved.get(o) else {
                        return Err(IrError::TokenNotLinear);
                    };
                    region.extend(r.region.iter().copied());
                    match r.meet {
                        Some(phi) => cur = phi,
                        None => {
                            return Ok(Walk {
                                end: End::Stuck,
                                region,
                            });
                        }
                    }
                }
            }
        }
    }

    /// The loop entered at `merge`: its token-bearing objects (reached from
    /// the merge without leaving by a `LoopExit`) and its token-carrying exits.
    fn loop_of(&mut self, merge: ObjectId) -> (Vec<ObjectId>, Vec<MorphismId>) {
        if let Some(r) = self.loops.get(merge) {
            return r.clone();
        }
        let ir = self.ir;
        let scc = self.scc_of.get(merge).copied();
        let mut seen: SecondaryMap<ObjectId, ()> = SecondaryMap::new();
        let mut stack = vec![merge];
        seen.insert(merge, ());
        let mut objs = Vec::new();
        let mut exits = Vec::new();
        while let Some(o) = stack.pop() {
            if tok(ir, o) {
                objs.push(o);
            }
            for &m in ir.out_edges(o) {
                let mm = ir.morphism(m).unwrap();
                if mm.op == Operation::LoopExit {
                    if self.scc_of.get(mm.target).copied() != scc && tok(ir, mm.target) {
                        exits.push(m);
                    }
                    continue;
                }
                if seen.insert(mm.target, ()).is_none() {
                    stack.push(mm.target);
                }
            }
        }
        self.loops.insert(merge, (objs.clone(), exits.clone()));
        (objs, exits)
    }

    /// I3 at the meet `phi`: no object an arm's cone reads from outside the
    /// arm (a co-writer's operand) is written after the meet — downstream of
    /// the `Phi`'s target, `LoopBack` edges aside, or of what a loop around
    /// the meet writes on leaving ([`Self::exits_around`]).
    fn before_meet(
        &self,
        phi: MorphismId,
        arms: &[(&Walk, &SecondaryMap<ObjectId, ()>)],
    ) -> Result<(), IrError> {
        let ir = self.ir;
        let mut outside: Vec<ObjectId> = Vec::new();
        for (w, cone) in arms {
            let region: SecondaryMap<ObjectId, ()> = w.region.iter().map(|&o| (o, ())).collect();
            for x in cone.keys() {
                for &e in ir.in_edges(x) {
                    let src = ir.morphism(e).unwrap().source;
                    if !cone.contains_key(src) && !region.contains_key(src) {
                        outside.push(src);
                    }
                }
            }
        }
        if outside.is_empty() {
            return Ok(());
        }
        let mut after: SecondaryMap<ObjectId, ()> = SecondaryMap::new();
        let target = ir.morphism(phi).unwrap().target;
        let mut stack = vec![target];
        stack.extend(self.exits_around(target));
        while let Some(o) = stack.pop() {
            if after.insert(o, ()).is_some() {
                continue;
            }
            for &e in ir.out_edges(o) {
                let m = ir.morphism(e).unwrap();
                if m.op != Operation::LoopBack {
                    stack.push(m.target);
                }
            }
        }
        match outside.iter().any(|&o| after.contains_key(o)) {
            true => Err(IrError::EffectEscapesArm),
            false => Ok(()),
        }
    }

    /// The objects a loop around `o` exits to: for each `LoopMerge` of `o`'s
    /// function whose body — what it reaches without leaving by a `LoopExit`
    /// — holds `o`, the targets of the `LoopExit`s leaving that body. They
    /// are written after the body's last trip, so after every meet in it
    /// (step-2 review: a loop's exit reads its merge, not the `Phi`).
    fn exits_around(&self, o: ObjectId) -> Vec<ObjectId> {
        let ir = self.ir;
        let f = ir.owner(o);
        let mut out = Vec::new();
        for (merge, x) in ir.objects() {
            if x.kind != ObjectKind::LoopMerge || ir.owner(merge) != f {
                continue;
            }
            let mut body: SecondaryMap<ObjectId, ()> = SecondaryMap::new();
            let mut exits = Vec::new();
            let mut stack = vec![merge];
            body.insert(merge, ());
            while let Some(b) = stack.pop() {
                for &e in ir.out_edges(b) {
                    let m = ir.morphism(e).unwrap();
                    if m.op == Operation::LoopExit {
                        exits.push(m.target);
                    } else if body.insert(m.target, ()).is_none() {
                        stack.push(m.target);
                    }
                }
            }
            if body.contains_key(o) {
                out.extend(exits);
            }
        }
        out
    }

    /// I3 for walk `w` meeting at triple `t`: the objects computed from its
    /// non-token results (its cone).
    fn contain(&self, w: &Walk, t: ObjectId) -> Result<SecondaryMap<ObjectId, ()>, IrError> {
        let ir = self.ir;
        let region: SecondaryMap<ObjectId, ()> = w.region.iter().map(|&o| (o, ())).collect();
        let output = ir.func(ir.owner(t)).map(|d| d.output);
        let mut stack: Vec<MorphismId> = Vec::new();
        for &o in &w.region {
            for &e in ir.out_edges(o) {
                if !tok(ir, ir.morphism(e).unwrap().target) {
                    stack.push(e);
                }
            }
        }
        let mut seen: SecondaryMap<ObjectId, ()> = SecondaryMap::new();
        while let Some(e) = stack.pop() {
            let m = ir.morphism(e).unwrap();
            let x = m.target;
            if m.op == Operation::Output || Some(x) == output {
                return Err(IrError::EffectEscapesArm);
            }
            if tok(ir, x) {
                if region.contains_key(x) {
                    continue;
                }
                return Err(IrError::EffectEscapesArm);
            }
            if seen.insert(x, ()).is_none() {
                stack.extend_from_slice(ir.out_edges(x));
            }
        }
        Ok(seen)
    }
}
