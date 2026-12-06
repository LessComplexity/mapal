//! **`flow_plan`: the dataflow of one function as a placement reads it**
//! (`docs/components/place/ARCHITECTURE.md` §5).
//!
//! *Values* are the function's objects that are not views. A product (a tuple
//! or struct assembled by `Pair` edges) is a view of the objects its slots come
//! from (an *array* assembled by `Pair`s, a `pack_array` literal, is a value:
//! one step when some element is not a literal, else an input); so is a `Proj` of one; so is a `Proj` of an object a morphism made as
//! a tuple (a call's result, a `read`'s `(token, array)` pair, a multi-input's
//! parameters, a loop's state): that object stands for the targets of its
//! `Proj`s, one value a component, and the second `Proj` of one component is
//! the first's alias; the components nobody projects are the object itself
//! (their bytes) when something reads it whole, else dead. A scalar literal
//! is no value (an immediate); an array literal is an input.
//!
//! *Steps* are the morphisms that make bytes, in [`CategoryIr::topo_order`]
//! (a collapsed loop at its first member): each reads the values its source
//! reaches through views and writes the values its target reaches through
//! views. Numbers and tokens are values like arrays (a token has no bytes),
//! so every edge of the graph is a dependence of the flow. The work of a
//! gated guard's arms ([`CategoryIr::guard_plan`]) also reads the guard's
//! condition: it runs only once the condition picks it. `Pair`, `Proj` and
//! the loop routing (`LoopEnter`, `LoopBack`, `LoopExit`) are never steps.
//!
//! *Loops* ([`CategoryIr::loop_plan`]): the members of one loop (its decide
//! and advance cones) are **one** step of the enclosing plan; its body is the
//! plan of one trip with the back edge cut. The values a trip begins with
//! (the views of the merge) have no writer; [`LoopFlow::carried`] pairs each
//! with the value the trip leaves for the next, leaf by leaf of the state's
//! type (a tuple-typed loop variable is its components). A nested loop that stands as
//! a function is a call step (its callee has its own plan); a loop SCC with
//! several merges (no `loop_plan`) is one step whose body is the flattened
//! SCC (see [`LoopFlow`]).
//!
//! Bytes are [`crate::ty_extent`] (the arithmetic `static_plan` rounds
//! against), 0 for an `Iota`'s array (its readers evaluate the index). Work is
//! the larger of the cells the step writes and `static_plan`'s accounting of
//! the morphism ([`CategoryIr::step_work`]: a map `n` times its body, a call
//! its callee's); a loop's is its body's, times the trips `trip_split` counts.

use std::cell::RefCell;

use slotmap::SecondaryMap;

use crate::algo::ty_extent;
use crate::graph::{CategoryIr, FuncId, MorphismId, ObjectId, ObjectKind, Operation};
use crate::ty::Ty;

/// One value of a flow.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlowValue {
    pub object: ObjectId,
    pub bytes: u64,
}

/// What a step is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlowKind {
    Morphism(MorphismId),
    /// A collapsed loop: index into [`FlowPlan::loops`].
    Loop(usize),
}

/// One step: the values it reads and writes (indices into
/// [`FlowPlan::values`], sorted) and its work.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlowStep {
    pub kind: FlowKind,
    pub reads: Vec<usize>,
    pub writes: Vec<usize>,
    pub work: u64,
    /// The clock reads before the step in `topo_order` ([`CategoryIr::clock_epoch`]):
    /// work of two epochs is two sides of a clock read, which no dataflow edge
    /// says (a pure step reads no clock's token); a mapping that moves a step
    /// across one changes what the program times. A loop's is its first
    /// member's.
    pub epoch: u32,
    /// The clock reads the step is ([`CategoryIr::reads_clock`], the reads
    /// `clock_epoch` counts): 1 for a morphism that reads the clock (a
    /// `TimeMs`, or a `Call` of a function that does), the members of a
    /// loop that do for a collapsed loop (each once, as `clock_epoch` counts
    /// a read in a loop), 0 for any other step. The steps after it have
    /// `epoch` at least its `epoch + clocks`.
    pub clocks: u32,
}

/// A loop as one step's inside.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoopFlow {
    /// The loop's first merge object: its identity.
    pub merge: ObjectId,
    /// One trip, back edges cut. Its values are the ones the trip touches:
    /// the values made outside (inputs with no writer here), the values the
    /// trip begins with and those it makes. A loop SCC with several merges
    /// (no canonical `loop_plan`) is flattened: one body for the whole SCC,
    /// a merge entered from a value the SCC makes begins with a writer
    /// (its `LoopEnter`, a step) and has no `carried` pair.
    pub body: FlowPlan,
    /// In `body`: (the value a trip begins with, the value it leaves for the
    /// next).
    pub carried: Vec<(usize, usize)>,
    /// The trips, where `trip_split` counts the loop.
    pub trips: Option<u64>,
}

/// The flow of one function (or of one trip of a loop).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FlowPlan {
    pub values: Vec<FlowValue>,
    pub steps: Vec<FlowStep>,
    pub loops: Vec<LoopFlow>,
}

impl FlowPlan {
    /// The invariants, for the plan and every body: indices in range; a
    /// value has at most one writing step; no step reads what it writes; a
    /// step reads only values no step writes or values an earlier step
    /// writes; each loop is the kind of exactly one step; a `carried` pair
    /// is (a value with no writer, any value).
    pub fn check(&self) -> Result<(), String> {
        let n = self.values.len();
        let mut writer: Vec<Option<usize>> = vec![None; n];
        let mut seen_loop = vec![0usize; self.loops.len()];
        for (i, s) in self.steps.iter().enumerate() {
            for &v in s.reads.iter().chain(&s.writes) {
                if v >= n {
                    return Err(format!("step {i}: value {v} out of range ({n})"));
                }
            }
            if let FlowKind::Loop(l) = s.kind {
                match seen_loop.get_mut(l) {
                    Some(c) => *c += 1,
                    None => return Err(format!("step {i}: loop {l} out of range")),
                }
            }
            for &v in &s.writes {
                if let Some(w) = writer[v] {
                    return Err(format!("value {v} written by steps {w} and {i}"));
                }
                writer[v] = Some(i);
            }
        }
        if let Some(l) = seen_loop.iter().position(|&c| c != 1) {
            return Err(format!("loop {l} is the kind of {} steps", seen_loop[l]));
        }
        for (i, s) in self.steps.iter().enumerate() {
            for &v in &s.reads {
                match writer[v] {
                    Some(w) if w == i => {
                        return Err(format!("step {i} reads what it writes ({v})"));
                    }
                    Some(w) if w > i => {
                        return Err(format!("step {i} reads value {v} written later by {w}"));
                    }
                    _ => {}
                }
            }
        }
        for (l, lf) in self.loops.iter().enumerate() {
            lf.body.check().map_err(|e| format!("loop {l}: {e}"))?;
            let m = lf.body.values.len();
            let mut wr = vec![false; m];
            for s in &lf.body.steps {
                for &v in &s.writes {
                    wr[v] = true;
                }
            }
            for &(b, x) in &lf.carried {
                if b >= m || x >= m {
                    return Err(format!("loop {l}: carried ({b}, {x}) out of range ({m})"));
                }
                if wr[b] {
                    return Err(format!("loop {l}: carried begin value {b} has a writer"));
                }
            }
        }
        Ok(())
    }

    /// Every loop of the plan and of its bodies, outermost first: `(depth,
    /// loop)`.
    pub fn all_loops(&self) -> Vec<(usize, &LoopFlow)> {
        fn go<'a>(p: &'a FlowPlan, d: usize, out: &mut Vec<(usize, &'a LoopFlow)>) {
            for l in &p.loops {
                out.push((d, l));
                go(&l.body, d + 1, out);
            }
        }
        let mut out = Vec::new();
        go(self, 0, &mut out);
        out
    }
}

fn is_routing(op: Operation) -> bool {
    matches!(
        op,
        Operation::LoopEnter | Operation::LoopBack | Operation::LoopExit
    )
}

fn has_array(t: &Ty) -> bool {
    match t {
        Ty::Array { .. } => true,
        Ty::Tuple(ts) => ts.iter().any(has_array),
        Ty::Struct { fields, .. } => fields.iter().any(|(_, t)| has_array(t)),
        _ => false,
    }
}

/// A step before its values are indexed.
struct Raw {
    kind: Option<MorphismId>,
    reads: Vec<ObjectId>,
    writes: Vec<ObjectId>,
    work: u64,
    key: usize,
    epoch: u32,
    clocks: u32,
}

/// One loop of the function: what `loop_plan` (or, for a loop SCC with
/// several merges, the SCC) says it is.
struct Region {
    merges: Vec<ObjectId>,
    members: Vec<MorphismId>,
    enters: Vec<MorphismId>,
    backs: Vec<MorphismId>,
    exits: Vec<MorphismId>,
}

struct Ctx<'a> {
    ir: &'a CategoryIr,
    f: FuncId,
    roots: RefCell<SecondaryMap<ObjectId, Vec<ObjectId>>>,
    pos: SecondaryMap<MorphismId, usize>,
    epoch: SecondaryMap<MorphismId, u32>,
    seq: SecondaryMap<ObjectId, usize>,
    /// The conditions each step waits for ([`Ctx::gates`]).
    waits: SecondaryMap<MorphismId, Vec<ObjectId>>,
}

/// The leaves of a type: a tuple's or a struct's fields, recursively; any
/// other type one.
fn leaf_count(t: &Ty) -> usize {
    match t {
        Ty::Tuple(ts) => ts.iter().map(leaf_count).sum(),
        Ty::Struct { fields, .. } => fields.iter().map(|(_, t)| leaf_count(t)).sum(),
        _ => 1,
    }
}

/// Field `k` of a tuple or a struct.
fn field(t: &Ty, k: u32) -> Option<&Ty> {
    match t {
        Ty::Tuple(ts) => ts.get(k as usize),
        Ty::Struct { fields, .. } => fields.get(k as usize).map(|(_, t)| t),
        _ => None,
    }
}

impl Ctx<'_> {
    fn seq(&self, o: ObjectId) -> usize {
        self.seq.get(o).copied().unwrap_or(usize::MAX)
    }

    fn pair_product(&self, o: ObjectId) -> bool {
        let ins = self.ir.in_edges(o);
        matches!(self.ir.objects[o].ty, Ty::Tuple(_) | Ty::Struct { .. })
            && !ins.is_empty()
            && ins
                .iter()
                .all(|&m| matches!(self.ir.morphisms[m].op, Operation::Pair { .. }))
    }

    /// The array a `Pair` packs an element of (a `pack_array` literal).
    fn packed(&self, m: MorphismId) -> Option<ObjectId> {
        let mo = &self.ir.morphisms[m];
        (matches!(mo.op, Operation::Pair { .. })
            && matches!(self.ir.objects[mo.target].ty, Ty::Array { .. }))
        .then_some(mo.target)
    }

    /// The values the elements of the packed array `t` are.
    fn pack_reads(&self, t: ObjectId) -> Vec<ObjectId> {
        self.ir
            .in_edges(t)
            .iter()
            .flat_map(|&e| self.roots(self.ir.morphisms[e].source))
            .collect()
    }

    /// Whether `m` makes bytes: not a `Proj`, a `Pair` into a product or a
    /// loop's routing; of the `Pair`s packing an array, the first — and only
    /// when an element is not a literal (else the array is an input).
    fn is_step(&self, m: MorphismId) -> bool {
        let op = self.ir.morphisms[m].op;
        match op {
            Operation::Proj { .. } => false,
            Operation::Pair { .. } => match self.packed(m) {
                Some(t) => self.ir.in_edges(t)[0] == m && !self.pack_reads(t).is_empty(),
                None => false,
            },
            _ => !is_routing(op),
        }
    }

    /// `m`, or the first `Pair` of the array it packs an element of.
    fn canon(&self, m: MorphismId) -> MorphismId {
        match self.packed(m) {
            Some(t) => self.ir.in_edges(t)[0],
            None => m,
        }
    }

    /// The target of the first `Proj { k }` of `s`.
    fn first_view(&self, s: ObjectId, k: u32) -> Option<ObjectId> {
        self.ir.out_edges(s).iter().find_map(|&m| {
            let mo = &self.ir.morphisms[m];
            (mo.op == Operation::Proj { index: k }).then_some(mo.target)
        })
    }

    fn slots(&self, o: ObjectId) -> u32 {
        match &self.ir.objects[o].ty {
            Ty::Tuple(ts) => ts.len() as u32,
            Ty::Struct { fields, .. } => fields.len() as u32,
            _ => 0,
        }
    }

    /// The values whose bytes `o` stands for (module doc).
    fn roots(&self, o: ObjectId) -> Vec<ObjectId> {
        if let Some(r) = self.roots.borrow().get(o) {
            return r.clone();
        }
        let ob = &self.ir.objects[o];
        let mut r = if ob.kind == ObjectKind::Constant && !has_array(&ob.ty) {
            Vec::new()
        } else if self.pair_product(o) {
            let mut v = Vec::new();
            for &m in self.ir.in_edges(o) {
                v.extend(self.roots(self.ir.morphisms[m].source));
            }
            v
        } else {
            match self.ir.in_edges(o) {
                &[m] if matches!(self.ir.morphisms[m].op, Operation::Proj { .. }) => {
                    let Operation::Proj { index: k } = self.ir.morphisms[m].op else {
                        unreachable!()
                    };
                    let s = self.ir.morphisms[m].source;
                    self.slot_roots(s, k, o)
                }
                _ => self.own(o),
            }
        };
        r.sort_by_key(|&x| self.seq(x));
        r.dedup();
        self.roots.borrow_mut().insert(o, r.clone());
        r
    }

    /// The values of component `k` of `s` (`me`: the `Proj` target asking,
    /// which is the value when it is the first view).
    fn slot_roots(&self, s: ObjectId, k: u32, me: ObjectId) -> Vec<ObjectId> {
        if self.pair_product(s) {
            return match self.ir.pair_slot_source(s, k) {
                Some(x) => self.roots(x),
                None => Vec::new(),
            };
        }
        match self.first_view(s, k) {
            Some(c) if c != me => self.roots(c),
            Some(c) => self.own(c),
            None => self.roots(s),
        }
    }

    /// `o` as itself, or, a tuple something projects, as its components; the
    /// components nobody projects are `o` itself when something reads `o`
    /// whole (a call's argument, a product's slot), else dead bytes.
    fn own(&self, o: ObjectId) -> Vec<ObjectId> {
        let n = self.slots(o);
        let mut v = Vec::new();
        let mut rest = false;
        for k in 0..n {
            match self.first_view(o, k) {
                Some(c) => v.extend(self.roots(c)),
                None => rest = true,
            }
        }
        let whole = || {
            self.ir
                .out_edges(o)
                .iter()
                .any(|&m| !matches!(self.ir.morphisms[m].op, Operation::Proj { .. }))
        };
        if v.is_empty() || (rest && whole()) {
            v.push(o);
        }
        v
    }

    /// The values of `o` leaf by leaf of its type (one entry a leaf, empty
    /// where no value holds it): a product's slots, a view's component, a
    /// made tuple's projected components; any other object its values.
    fn leaves(&self, o: ObjectId) -> Vec<Vec<ObjectId>> {
        let ty = &self.ir.objects[o].ty;
        let n = self.slots(o);
        if n == 0 {
            return vec![self.roots(o)];
        }
        let empty = |t: Option<&Ty>| vec![Vec::new(); t.map_or(1, leaf_count)];
        if let &[m] = self.ir.in_edges(o)
            && let Operation::Proj { index: k } = self.ir.morphisms[m].op
        {
            let s = self.ir.morphisms[m].source;
            if self.pair_product(s) {
                return match self.ir.pair_slot_source(s, k) {
                    Some(x) => self.leaves(x),
                    None => empty(Some(ty)),
                };
            }
            if let Some(c) = self.first_view(s, k)
                && c != o
            {
                return self.leaves(c);
            }
        }
        (0..n)
            .flat_map(|k| {
                let part = if self.pair_product(o) {
                    self.ir.pair_slot_source(o, k)
                } else {
                    self.first_view(o, k)
                };
                match part {
                    Some(x) => self.leaves(x),
                    None => empty(field(ty, k)),
                }
            })
            .collect()
    }

    /// An object's bytes; a made tuple some of whose components are views
    /// of their own, the components nobody projects ([`Ctx::own`]).
    fn bytes(&self, o: ObjectId) -> u64 {
        if self
            .ir
            .in_edges(o)
            .iter()
            .any(|&m| self.ir.morphisms[m].op == Operation::Iota)
        {
            return 0;
        }
        let ty = &self.ir.objects[o].ty;
        let n = self.slots(o);
        if n == 0 || self.pair_product(o) {
            return ty_extent(ty).0;
        }
        (0..n)
            .filter(|&k| self.first_view(o, k).is_none())
            .filter_map(|k| field(ty, k))
            .map(|t| ty_extent(t).0)
            .fold(0u64, u64::saturating_add)
    }

    /// The conditions each morphism waits for: a gated guard's
    /// ([`CategoryIr::guard_plan`], [`crate::GuardSite::gated`]) for the
    /// work of its arms and, transitively, for the work of every site whose
    /// `Phi` an arm of it fires — an arm that may trap or acts runs only
    /// once its condition picks it. Keyed by step ([`Ctx::canon`]).
    fn gates(&self) -> SecondaryMap<MorphismId, Vec<ObjectId>> {
        let sites = self.ir.guard_plan(self.f);
        let arms = |i: usize| {
            let s = &sites[i];
            s.on_true.own.iter().chain(&s.on_false.own).copied()
        };
        let mut out: SecondaryMap<MorphismId, Vec<ObjectId>> = SecondaryMap::new();
        for (i, s) in sites.iter().enumerate() {
            if !s.gated() {
                continue;
            }
            let mut fired: Vec<MorphismId> = arms(i).collect();
            let mut at = 0;
            while at < fired.len() {
                let m = fired[at];
                at += 1;
                for j in 0..sites.len() {
                    if sites[j].phi == m {
                        fired.extend(arms(j));
                    }
                }
            }
            for m in fired {
                let conds = out.entry(self.canon(m)).expect("a live morphism");
                conds.or_default().push(s.cond);
            }
        }
        out
    }

    /// `r` (a step of `region`: a loop's body, or `None`, outside every
    /// loop) also reads the conditions it waits for that are made in its
    /// region or outside every loop. A guard in a loop body can own work
    /// written outside the loop (total work, ADR-0053 G5: the compiler moves
    /// only work that cannot trap, end or act); the flow cannot run that
    /// work a trip, so it stays where it is written and draws no gate.
    fn gate(&self, r: &mut Raw, region: Option<usize>, home: &SecondaryMap<ObjectId, usize>) {
        let Some(m) = r.kind else { return };
        for &c in self.waits.get(m).into_iter().flatten() {
            for v in self.roots(c) {
                let at = home.get(v).copied();
                if at.is_none() || at == region {
                    r.reads.push(v);
                }
            }
        }
    }

    fn epoch_of(&self, m: MorphismId) -> u32 {
        self.epoch.get(m).copied().unwrap_or(0)
    }

    fn raw(&self, m: MorphismId) -> Raw {
        let mo = &self.ir.morphisms[m];
        let cells = ty_extent(&self.ir.objects[mo.target].ty).1.max(1);
        if let Some(t) = self.packed(m) {
            return Raw {
                kind: Some(m),
                reads: self.pack_reads(t),
                writes: vec![t],
                work: cells,
                // The array is complete at its last `Pair` (`topo_order`).
                key: self
                    .ir
                    .in_edges(t)
                    .iter()
                    .filter_map(|&e| self.pos.get(e).copied())
                    .max()
                    .unwrap_or(usize::MAX),
                epoch: self
                    .ir
                    .in_edges(t)
                    .iter()
                    .map(|&e| self.epoch_of(e))
                    .max()
                    .unwrap_or(0),
                clocks: 0,
            };
        }
        let w = self.ir.step_work(mo.op, mo.source, mo.target).unwrap_or(0);
        Raw {
            kind: Some(m),
            reads: self.roots(mo.source),
            writes: self.roots(mo.target),
            work: w.max(cells),
            key: self.pos.get(m).copied().unwrap_or(usize::MAX),
            epoch: self.epoch_of(m),
            clocks: u32::from(self.ir.reads_clock(m)),
        }
    }

    /// The plan of `raws` (stable Kahn order by `key`); `extra` values are
    /// listed even when no step touches them; `loops` are the bodies of the
    /// raws with `kind: None`, in order.
    fn assemble(
        &self,
        raws: Vec<(Raw, Option<usize>)>,
        extra: &[ObjectId],
        loops: Vec<LoopFlow>,
    ) -> FlowPlan {
        let mut objs: Vec<ObjectId> = extra.to_vec();
        for (r, _) in &raws {
            objs.extend(r.reads.iter().chain(&r.writes));
        }
        objs.sort_by_key(|&x| self.seq(x));
        objs.dedup();
        let idx = |o: ObjectId| {
            objs.binary_search_by_key(&self.seq(o), |&x| self.seq(x))
                .expect("a listed value")
        };
        let mut writer: Vec<Option<usize>> = vec![None; objs.len()];
        for (i, (r, _)) in raws.iter().enumerate() {
            for &w in &r.writes {
                writer[idx(w)].get_or_insert(i);
            }
        }
        let n = raws.len();
        let mut waits = vec![0usize; n];
        let mut after: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (i, (r, _)) in raws.iter().enumerate() {
            let mut ws: Vec<usize> = r
                .reads
                .iter()
                .filter_map(|&x| writer[idx(x)])
                .filter(|&w| w != i)
                .collect();
            ws.sort_unstable();
            ws.dedup();
            waits[i] = ws.len();
            for w in ws {
                after[w].push(i);
            }
        }
        let mut order = Vec::with_capacity(n);
        let mut done = vec![false; n];
        while order.len() < n {
            let next = (0..n)
                .filter(|&i| !done[i] && waits[i] == 0)
                .min_by_key(|&i| (raws[i].0.key, i))
                // a cycle (a defect `check` reports): the rest by key.
                .or_else(|| {
                    (0..n)
                        .filter(|&i| !done[i])
                        .min_by_key(|&i| (raws[i].0.key, i))
                })
                .expect("a step left");
            done[next] = true;
            order.push(next);
            for &j in &after[next] {
                waits[j] = waits[j].saturating_sub(1);
            }
        }
        let steps = order
            .into_iter()
            .map(|i| {
                let (r, l) = &raws[i];
                let mut reads: Vec<usize> = r.reads.iter().map(|&x| idx(x)).collect();
                let mut writes: Vec<usize> = r.writes.iter().map(|&x| idx(x)).collect();
                reads.sort_unstable();
                reads.dedup();
                writes.sort_unstable();
                writes.dedup();
                FlowStep {
                    kind: match (r.kind, l) {
                        (Some(m), _) => FlowKind::Morphism(m),
                        (None, Some(l)) => FlowKind::Loop(*l),
                        (None, None) => unreachable!("a step is a morphism or a loop"),
                    },
                    reads,
                    writes,
                    work: r.work,
                    epoch: r.epoch,
                    clocks: r.clocks,
                }
            })
            .collect();
        FlowPlan {
            values: objs
                .iter()
                .map(|&o| FlowValue {
                    object: o,
                    bytes: self.bytes(o),
                })
                .collect(),
            steps,
            loops,
        }
    }

    fn regions(&self) -> Vec<Region> {
        let ir = self.ir;
        let mut out = Vec::new();
        for scc in ir.loop_structure(self.f) {
            let plan = match scc.merges.as_slice() {
                &[m] => ir.loop_plan(self.f, m),
                _ => None,
            };
            let mut members = Vec::new();
            let (enters, backs, exits) = if let Some(lp) = &plan {
                for &m in lp.decide_order.iter().chain(&lp.advance_order) {
                    members.push(m);
                }
                (
                    self.edges_of(&scc.merges, Operation::LoopEnter),
                    self.edges_of(&scc.merges, Operation::LoopBack),
                    lp.exits.clone(),
                )
            } else {
                for &o in &scc.objects {
                    members.extend(ir.in_edges(o).iter().copied());
                }
                let exits = ir
                    .func(self.f)
                    .map(|d| d.morphisms.clone())
                    .unwrap_or_default()
                    .into_iter()
                    .filter(|&m| {
                        let mo = &ir.morphisms[m];
                        mo.op == Operation::LoopExit
                            && ir.in_edges(mo.source).iter().any(|&p| {
                                matches!(ir.morphisms[p].op, Operation::Pair { .. })
                                    && scc.objects.contains(&ir.morphisms[p].source)
                            })
                    })
                    .collect();
                (
                    self.edges_of(&scc.merges, Operation::LoopEnter),
                    self.edges_of(&scc.merges, Operation::LoopBack),
                    exits,
                )
            };
            members = members.into_iter().map(|m| self.canon(m)).collect();
            members.retain(|&m| self.is_step(m));
            members.sort_by_key(|&m| self.pos.get(m).copied().unwrap_or(usize::MAX));
            members.dedup();
            out.push(Region {
                merges: scc.merges.clone(),
                members,
                enters,
                backs,
                exits,
            });
        }
        out
    }

    fn edges_of(&self, merges: &[ObjectId], op: Operation) -> Vec<MorphismId> {
        merges
            .iter()
            .flat_map(|&m| self.ir.in_edges(m).iter().copied())
            .filter(|&e| self.ir.morphisms[e].op == op)
            .collect()
    }

    /// The values a trip begins with, leaf by leaf of the merge's type (a
    /// tuple-typed loop variable is its components).
    fn begins(&self, merge: ObjectId) -> Vec<Vec<ObjectId>> {
        self.leaves(merge)
    }

    /// The values the next trip begins with, leaf by leaf of the merge's
    /// type: the back edge's state.
    fn nexts(&self, back: MorphismId) -> Vec<Vec<ObjectId>> {
        let route = self.ir.morphisms[back].source;
        match self.ir.pair_slot_source(route, 0) {
            Some(state) => self.leaves(state),
            None => Vec::new(),
        }
    }
}

impl CategoryIr {
    /// **The flow of `f`** (module doc): stored on the graph, built from the
    /// morphisms' sources and targets, `topo_order`, `loop_structure`,
    /// `loop_plan`, `trip_split` and `static_plan`'s work accounting.
    pub fn flow_plan(&self, f: FuncId) -> FlowPlan {
        self.fact(f, |s| &s.flow_plan, || self.flow_plan_compute(f))
    }

    fn flow_plan_compute(&self, f: FuncId) -> FlowPlan {
        let Some(fd) = self.func(f) else {
            return FlowPlan::default();
        };
        let mut pos = SecondaryMap::new();
        for (i, m) in self.topo_order(f).into_iter().enumerate() {
            pos.insert(m, i);
        }
        let mut cx = Ctx {
            ir: self,
            f,
            roots: RefCell::new(SecondaryMap::new()),
            pos,
            epoch: self.clock_epoch(f),
            seq: self
                .func_objects(f)
                .into_iter()
                .enumerate()
                .map(|(i, o)| (o, i))
                .collect(),
            waits: SecondaryMap::new(),
        };
        cx.waits = cx.gates();
        let regions = cx.regions();
        let mut member_of: SecondaryMap<MorphismId, usize> = SecondaryMap::new();
        for (r, reg) in regions.iter().enumerate() {
            for &m in &reg.members {
                member_of.insert(m, r);
            }
        }
        // Where each value is made: inside a loop (its members' writes, its
        // trip's beginning, what it leaves) or outside every loop.
        let mut home: SecondaryMap<ObjectId, usize> = SecondaryMap::new();
        let mut begins: Vec<Vec<Vec<Vec<ObjectId>>>> = Vec::new();
        for (r, reg) in regions.iter().enumerate() {
            for &m in &reg.members {
                for w in cx.raw(m).writes {
                    home.insert(w, r);
                }
            }
            let b: Vec<Vec<Vec<ObjectId>>> = reg.merges.iter().map(|&m| cx.begins(m)).collect();
            for v in b.iter().flatten().flatten() {
                home.insert(*v, r);
            }
            begins.push(b);
            for &x in &reg.exits {
                for w in cx.roots(self.morphisms[x].target) {
                    home.insert(w, r);
                }
            }
        }
        // Steps of the function, outside every loop.
        let top: Vec<MorphismId> = fd
            .morphisms
            .iter()
            .copied()
            .filter(|&m| cx.is_step(m) && !member_of.contains_key(m))
            .collect();
        let mut top_raws: Vec<Raw> = top.iter().map(|&m| cx.raw(m)).collect();
        for r in &mut top_raws {
            cx.gate(r, None, &home);
        }
        let member_raws: Vec<Vec<Raw>> = regions
            .iter()
            .enumerate()
            .map(|(i, reg)| {
                reg.members
                    .iter()
                    .map(|&m| {
                        let mut r = cx.raw(m);
                        cx.gate(&mut r, Some(i), &home);
                        r
                    })
                    .collect()
            })
            .collect();
        // What the loop reads besides its members: its inits, and the next state
        // and the exit it routes (a value no member reads, passed through).
        let init_reads: Vec<Vec<ObjectId>> = regions
            .iter()
            .map(|reg| {
                reg.enters
                    .iter()
                    .chain(&reg.backs)
                    .chain(&reg.exits)
                    .flat_map(|&e| cx.roots(self.morphisms[e].source))
                    .collect()
            })
            .collect();
        // What leaves each loop: the exits' values and every value of it that
        // something outside it reads.
        let mut exposed: Vec<Vec<ObjectId>> = vec![Vec::new(); regions.len()];
        let note = |reads: &[ObjectId], by: Option<usize>, exposed: &mut Vec<Vec<ObjectId>>| {
            for &v in reads {
                if let Some(&r) = home.get(v)
                    && Some(r) != by
                {
                    exposed[r].push(v);
                }
            }
        };
        for r in &top_raws {
            note(&r.reads, None, &mut exposed);
        }
        for (r, rs) in member_raws.iter().enumerate() {
            for x in rs {
                note(&x.reads, Some(r), &mut exposed);
            }
            note(&init_reads[r], Some(r), &mut exposed);
        }
        for (r, reg) in regions.iter().enumerate() {
            for &x in &reg.exits {
                let tgt = cx.roots(self.morphisms[x].target);
                exposed[r].extend(tgt);
            }
        }
        // The body of each loop.
        let mut loops: Vec<LoopFlow> = Vec::new();
        let mut loop_raws: Vec<(Raw, Option<usize>)> = Vec::new();
        let trips = self.trip_split(f);
        for (r, reg) in regions.iter().enumerate() {
            let mut steps: Vec<(Raw, Option<usize>)> = Vec::new();
            let mut extra: Vec<ObjectId> = Vec::new();
            let mut carried_objs: Vec<(ObjectId, ObjectId)> = Vec::new();
            for x in &member_raws[r] {
                steps.push((
                    Raw {
                        kind: x.kind,
                        reads: x.reads.clone(),
                        writes: x.writes.clone(),
                        work: x.work,
                        key: x.key,
                        epoch: x.epoch,
                        clocks: x.clocks,
                    },
                    None,
                ));
            }
            for (i, &m) in reg.merges.iter().enumerate() {
                let b = &begins[r][i];
                extra.extend(b.iter().flatten());
                let Some(&back) = reg.backs.iter().find(|&&e| self.morphisms[e].target == m) else {
                    continue;
                };
                let nx = cx.nexts(back);
                for (k, n) in nx.iter().enumerate() {
                    extra.extend(n);
                    let bs = b.get(k).cloned().unwrap_or_default();
                    if bs.len() == n.len() {
                        carried_objs.extend(bs.iter().copied().zip(n.iter().copied()));
                    } else {
                        for &x in &bs {
                            carried_objs.extend(n.iter().map(|&y| (x, y)));
                        }
                    }
                }
            }
            let body = cx.assemble(steps, &extra, Vec::new());
            let at = |o: ObjectId| {
                body.values
                    .iter()
                    .position(|v| v.object == o)
                    .expect("a body value")
            };
            let carried = carried_objs.iter().map(|&(b, n)| (at(b), at(n))).collect();
            let work = body
                .steps
                .iter()
                .fold(0u64, |a, s| a.saturating_add(s.work));
            let n = trips
                .iter()
                .find(|t| t.merge == reg.merges[0])
                .map(|t| u64::try_from(t.hi - t.lo).unwrap_or(0));
            let mut reads: Vec<ObjectId> = Vec::new();
            for x in &member_raws[r] {
                reads.extend(x.reads.iter().copied());
            }
            reads.extend(init_reads[r].iter().copied());
            reads.retain(|v| home.get(*v) != Some(&r));
            let mut writes = std::mem::take(&mut exposed[r]);
            writes.sort_by_key(|&x| cx.seq(x));
            writes.dedup();
            let key = reg
                .members
                .iter()
                .chain(&reg.enters)
                .chain(&reg.exits)
                .filter_map(|&m| cx.pos.get(m).copied())
                .min()
                .unwrap_or(usize::MAX);
            loop_raws.push((
                Raw {
                    kind: None,
                    reads,
                    writes,
                    work: work.saturating_mul(n.unwrap_or(1).max(1)),
                    key,
                    epoch: reg
                        .members
                        .iter()
                        .chain(&reg.enters)
                        .chain(&reg.exits)
                        .map(|&m| cx.epoch_of(m))
                        .min()
                        .unwrap_or(0),
                    clocks: reg
                        .members
                        .iter()
                        .map(|&m| u32::from(cx.ir.reads_clock(m)))
                        .sum(),
                },
                Some(loops.len()),
            ));
            loops.push(LoopFlow {
                merge: reg.merges[0],
                body,
                carried,
                trips: n,
            });
        }
        let mut raws: Vec<(Raw, Option<usize>)> = top_raws.into_iter().map(|r| (r, None)).collect();
        raws.extend(loop_raws);
        // Every value made outside a loop, and every value a loop leaves,
        // is a value of the plan, read or not.
        let mut extra: Vec<ObjectId> = Vec::new();
        for &o in &cx.ir.func_objects(f) {
            if home.contains_key(o) {
                continue;
            }
            if cx.roots(o) == [o] {
                extra.push(o);
            }
        }
        cx.assemble(raws, &extra, loops)
    }
}
