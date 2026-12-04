//! I4′ / I3 / I1 re-derived for `validate` (ADR-0053 D6) — no builder code
//! shared (DESIGN §11); seal's twin is `builder/token_forks.rs`.
//!
//! A fork (a token-bearing object with several token consumers) is legal iff
//! its consumers' token walks combine into one: at a `Phi` triple (one walk
//! into slot 0, one into slot 1; the joined walk goes on from the `Phi`), or,
//! last, a walk into a `LoopBack` of the fork's SCC with one into a `LoopExit`
//! out of it. A walk follows each token-bearing object's single token
//! consumer, jumps over a resolved fork to its meet, and over a loop from its
//! `LoopEnter` to its single token exit. Forks are settled sinks-first (a
//! depth-first post-order of the token edges, back edges aside; iterative).
//! At every meet, each arm's non-token results stay in the arm, no value is
//! computed from both arms', and none from a value written after the meet
//! — downstream of its `Phi`, or of what a loop around it writes on leaving
//! (I3).

use super::*;

/// The stop of one token walk.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Stop {
    /// Into this slot (0 / 1) of this `Phi` triple.
    Arm(ObjectId, u32),
    /// A `LoopBack` into this merge.
    Again(ObjectId),
    /// A `LoopExit` writing this object (outside the fork's SCC).
    Out(ObjectId),
    /// No continuation that can combine.
    Dead,
}

/// A settled fork: the `Phi` its walks joined at (`None`: a loop fork) and
/// the token-bearing objects its arms hold.
#[derive(Clone)]
struct Settled {
    join: Option<MorphismId>,
    held: Vec<ObjectId>,
}

struct Check<'a> {
    ir: &'a CategoryIr,
    comp: SecondaryMap<ObjectId, usize>,
    settled: SecondaryMap<ObjectId, Settled>,
    /// Per merge: (token-bearing objects of its loop, token exits).
    loop_info: SecondaryMap<ObjectId, (Vec<ObjectId>, Vec<MorphismId>)>,
    joined: SecondaryMap<ObjectId, MorphismId>,
    budget: usize,
}

fn carries(ir: &CategoryIr, o: ObjectId) -> bool {
    ir.object(o).is_some_and(|x| ty::ty_contains_token(&x.ty))
}

fn tok_outs(ir: &CategoryIr, o: ObjectId) -> Vec<MorphismId> {
    let mut v = Vec::new();
    for &m in ir.out_edges(o) {
        if carries(ir, ir.morphism(m).unwrap().target) {
            v.push(m);
        }
    }
    v
}

fn reads_triple(ir: &CategoryIr, t: ObjectId) -> Option<MorphismId> {
    ir.out_edges(t)
        .iter()
        .copied()
        .find(|&m| ir.morphism(m).unwrap().op == Operation::Phi)
}

/// I4′ (`TokenNotLinear`), I3 (`EffectEscapesArm`), I1 (`TokenPhiNotJoin`).
pub(super) fn check_token_forks(ir: &CategoryIr, v: &mut Vec<IrViolation>) {
    let mut cx = Check {
        ir,
        comp: build_scc_membership(ir),
        settled: SecondaryMap::new(),
        loop_info: SecondaryMap::new(),
        joined: SecondaryMap::new(),
        budget: ir.morphisms().count() + 1,
    };
    // Sinks-first: an iterative depth-first post-order over token edges.
    let next = |o: ObjectId| -> Vec<ObjectId> {
        ir.out_edges(o)
            .iter()
            .filter_map(|&m| {
                let mm = ir.morphism(m).unwrap();
                (mm.op != Operation::LoopBack && carries(ir, mm.target)).then_some(mm.target)
            })
            .collect()
    };
    let mut state: SecondaryMap<ObjectId, u8> = SecondaryMap::new();
    let mut post: Vec<ObjectId> = Vec::new();
    for (root, _) in ir.objects() {
        if !carries(ir, root) || state.contains_key(root) {
            continue;
        }
        let mut stack: Vec<(ObjectId, Vec<ObjectId>, usize)> = vec![(root, next(root), 0)];
        state.insert(root, 1);
        while let Some((o, succ, at)) = stack.last_mut() {
            if *at < succ.len() {
                let s = succ[*at];
                *at += 1;
                if !state.contains_key(s) {
                    state.insert(s, 1);
                    let ns = next(s);
                    stack.push((s, ns, 0));
                }
            } else {
                post.push(*o);
                stack.pop();
            }
        }
    }
    for &o in &post {
        let outs = tok_outs(ir, o);
        if outs.len() < 2 {
            continue;
        }
        match cx.settle(o, &outs) {
            Ok(s) => {
                cx.settled.insert(o, s);
            }
            Err(Some(phi)) => v.push(IrViolation::EffectEscapesArm(phi)),
            Err(None) => v.push(IrViolation::TokenNotLinear(o)),
        }
    }
    for (mid, m) in ir.morphisms() {
        if m.op != Operation::Phi || !carries(ir, m.target) {
            continue;
        }
        let t = m.source;
        let mut seen = [0u8; 3];
        let mut ok = ir.in_edges(t).len() == 3 && ir.out_edges(t).len() == 1;
        for &e in ir.in_edges(t) {
            match ir.morphism(e).unwrap().op {
                Operation::Pair { slot, arity: 3 } if slot < 3 => seen[slot as usize] += 1,
                _ => ok = false,
            }
        }
        if !ok || seen != [1, 1, 1] || cx.joined.get(t) != Some(&mid) {
            v.push(IrViolation::TokenPhiNotJoin(mid));
        }
    }
}

impl Check<'_> {
    /// Join the walks of fork `o`. `Err(None)`: they do not combine;
    /// `Err(Some(phi))`: an arm meeting at `phi` lets a result escape (I3).
    fn settle(&mut self, o: ObjectId, outs: &[MorphismId]) -> Result<Settled, Option<MorphismId>> {
        let home = self.comp.get(o).copied();
        let mut open: Vec<(Stop, Vec<ObjectId>)> = Vec::new();
        for &c in outs {
            open.push(self.go(c, home, Vec::new()).ok_or(None)?);
        }
        while open.len() > 1 {
            let mut hit = None;
            'find: for (i, (si, _)) in open.iter().enumerate() {
                if let Stop::Arm(t, 0) = *si {
                    for (j, (sj, _)) in open.iter().enumerate() {
                        if *sj == Stop::Arm(t, 1) {
                            hit = Some((i, j, t));
                            break 'find;
                        }
                    }
                }
            }
            let Some((i, j, t)) = hit else {
                if let [(x, hx), (y, hy)] = &open[..] {
                    let looped = |p: Stop, q: Stop| {
                        matches!((p, q), (Stop::Again(m), Stop::Out(e))
                            if home.is_some()
                                && self.comp.get(m).copied() == home
                                && self.comp.get(e).copied() != home)
                    };
                    if looped(*x, *y) || looped(*y, *x) {
                        let mut held = hx.clone();
                        held.extend(hy.iter().copied());
                        return Ok(Settled { join: None, held });
                    }
                }
                return Err(None);
            };
            let phi = reads_triple(self.ir, t).ok_or(None)?;
            let (first, second) = if i < j { (j, i) } else { (i, j) };
            let (_, ha) = open.remove(first);
            let (_, hb) = open.remove(second);
            let (Some(ka), Some(kb)) = (self.kept(&ha), self.kept(&hb)) else {
                return Err(Some(phi));
            };
            if ka.keys().any(|x| kb.contains_key(x)) {
                return Err(Some(phi));
            }
            if self.reads_after(phi, &[(&ka, &ha), (&kb, &hb)]) {
                return Err(Some(phi));
            }
            self.joined.insert(t, phi);
            let mut held = ha;
            held.extend(hb);
            held.push(t);
            if open.is_empty() {
                return Ok(Settled {
                    join: Some(phi),
                    held,
                });
            }
            open.push(self.go(phi, home, held).ok_or(None)?);
        }
        Err(None)
    }

    /// One walk from `first`; `None` when it runs past the budget or into an
    /// unsettled fork.
    fn go(
        &mut self,
        first: MorphismId,
        home: Option<usize>,
        mut held: Vec<ObjectId>,
    ) -> Option<(Stop, Vec<ObjectId>)> {
        let ir = self.ir;
        let mut at = first;
        for _ in 0..self.budget {
            let m = ir.morphism(at).unwrap();
            let mut tgt = m.target;
            match m.op {
                Operation::LoopBack => return Some((Stop::Again(tgt), held)),
                Operation::LoopExit if self.comp.get(tgt).copied() != home => {
                    return Some((Stop::Out(tgt), held));
                }
                Operation::LoopEnter => {
                    let (inner, exits) = self.loop_info(tgt);
                    held.extend(inner);
                    if exits.len() != 1 {
                        return Some((Stop::Dead, held));
                    }
                    tgt = ir.morphism(exits[0]).unwrap().target;
                }
                Operation::Pair { slot, arity: 3 }
                    if (slot == 0 || slot == 1) && reads_triple(ir, tgt).is_some() =>
                {
                    return Some((Stop::Arm(tgt, slot), held));
                }
                _ => {}
            }
            held.push(tgt);
            let outs = tok_outs(ir, tgt);
            if outs.is_empty() {
                return Some((Stop::Dead, held));
            }
            if outs.len() == 1 {
                at = outs[0];
                continue;
            }
            let s = self.settled.get(tgt)?;
            held.extend(s.held.iter().copied());
            match s.join {
                Some(phi) => at = phi,
                None => return Some((Stop::Dead, held)),
            }
        }
        None
    }

    /// The loop at `merge`: its token-bearing objects and token exits (a
    /// `LoopExit` ends the search: a later loop's exit is not this one's).
    fn loop_info(&mut self, merge: ObjectId) -> (Vec<ObjectId>, Vec<MorphismId>) {
        if let Some(x) = self.loop_info.get(merge) {
            return x.clone();
        }
        let ir = self.ir;
        let home = self.comp.get(merge).copied();
        let mut inner = Vec::new();
        let mut exits = Vec::new();
        let mut seen: SecondaryMap<ObjectId, ()> = SecondaryMap::new();
        seen.insert(merge, ());
        let mut queue = vec![merge];
        while let Some(o) = queue.pop() {
            if carries(ir, o) {
                inner.push(o);
            }
            for &m in ir.out_edges(o) {
                let mm = ir.morphism(m).unwrap();
                if mm.op == Operation::LoopExit {
                    if carries(ir, mm.target) && self.comp.get(mm.target).copied() != home {
                        exits.push(m);
                    }
                } else if seen.insert(mm.target, ()).is_none() {
                    queue.push(mm.target);
                }
            }
        }
        self.loop_info.insert(merge, (inner.clone(), exits.clone()));
        (inner, exits)
    }

    /// I3: whether an arm's cone (`kept`) takes an operand from outside the
    /// cone and the arm's token objects (`held`) that the `Phi` `phi` reaches
    /// by forward edges, the next trip's (`LoopBack`) aside — or that a loop
    /// around the `Phi` writes on leaving ([`Self::loop_outs`]).
    fn reads_after(
        &self,
        phi: MorphismId,
        arms: &[(&SecondaryMap<ObjectId, ()>, &Vec<ObjectId>)],
    ) -> bool {
        let ir = self.ir;
        let mut foreign: SecondaryMap<ObjectId, ()> = SecondaryMap::new();
        for &(cone, held) in arms {
            let own: SecondaryMap<ObjectId, ()> = held.iter().map(|&o| (o, ())).collect();
            for o in cone.keys() {
                for &m in ir.in_edges(o) {
                    let from = ir.morphism(m).unwrap().source;
                    if !cone.contains_key(from) && !own.contains_key(from) {
                        foreign.insert(from, ());
                    }
                }
            }
        }
        if foreign.is_empty() {
            return false;
        }
        let mut seen: SecondaryMap<ObjectId, ()> = SecondaryMap::new();
        let at = ir.morphism(phi).unwrap().target;
        let mut queue = vec![at];
        queue.extend(self.loop_outs(at));
        while let Some(o) = queue.pop() {
            if foreign.contains_key(o) {
                return true;
            }
            if seen.insert(o, ()).is_some() {
                continue;
            }
            for &m in ir.out_edges(o) {
                let mm = ir.morphism(m).unwrap();
                if mm.op != Operation::LoopBack {
                    queue.push(mm.target);
                }
            }
        }
        false
    }

    /// What the loops whose body holds `at` write on leaving: per
    /// `LoopMerge` of `at`'s function reaching `at` before any `LoopExit`,
    /// the objects its body's `LoopExit`s write — after its last trip, so
    /// after every meet in the body.
    fn loop_outs(&self, at: ObjectId) -> Vec<ObjectId> {
        let ir = self.ir;
        let home = ir.owner(at);
        let mut outs = Vec::new();
        for (merge, obj) in ir.objects() {
            if obj.kind != ObjectKind::LoopMerge || ir.owner(merge) != home {
                continue;
            }
            let mut inside: SecondaryMap<ObjectId, ()> = SecondaryMap::new();
            inside.insert(merge, ());
            let mut leaving = Vec::new();
            let mut queue = vec![merge];
            while let Some(o) = queue.pop() {
                for &m in ir.out_edges(o) {
                    let mm = ir.morphism(m).unwrap();
                    match mm.op {
                        Operation::LoopExit => leaving.push(mm.target),
                        _ if inside.insert(mm.target, ()).is_none() => queue.push(mm.target),
                        _ => {}
                    }
                }
            }
            if inside.contains_key(at) {
                outs.append(&mut leaving);
            }
        }
        outs
    }

    /// I3: the non-token out-edges of an arm's token objects, and everything
    /// downstream of them, reach a token-bearing object only among `held` and
    /// never the function's output. `Some(cone)`: the objects computed from
    /// them; `None`: one escapes.
    fn kept(&self, held: &[ObjectId]) -> Option<SecondaryMap<ObjectId, ()>> {
        let ir = self.ir;
        let Some(&any) = held.first() else {
            return Some(SecondaryMap::new());
        };
        let ret = ir.func(ir.owner(any)).map(|d| d.output);
        let inside: SecondaryMap<ObjectId, ()> = held.iter().map(|&o| (o, ())).collect();
        let mut visited: SecondaryMap<ObjectId, ()> = SecondaryMap::new();
        let mut queue: Vec<ObjectId> = Vec::new();
        for &o in held {
            for &m in ir.out_edges(o) {
                let t = ir.morphism(m).unwrap().target;
                if carries(ir, t) {
                    continue;
                }
                if ir.morphism(m).unwrap().op == Operation::Output || Some(t) == ret {
                    return None;
                }
                if visited.insert(t, ()).is_none() {
                    queue.push(t);
                }
            }
        }
        while let Some(o) = queue.pop() {
            for &m in ir.out_edges(o) {
                let mm = ir.morphism(m).unwrap();
                if mm.op == Operation::Output || Some(mm.target) == ret {
                    return None;
                }
                if carries(ir, mm.target) {
                    if inside.contains_key(mm.target) {
                        continue;
                    }
                    return None;
                }
                if visited.insert(mm.target, ()).is_none() {
                    queue.push(mm.target);
                }
            }
        }
        Some(visited)
    }
}
