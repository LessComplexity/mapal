//! Which names a block's head may read: liveness over the structured body of
//! one function (or one map / fold body). A loop carries an enclosing `mut`
//! only where some path from its head reads it before writing it; a loop
//! outlined into its own function (ADR-0012) returns only the muts its exit
//! arm's steps — and the loop they jump back to — read before writing.
//!
//! The facts are the least fixpoint of the usual backward equations over the
//! tree: a jump continues at its block's head, `-> ret` ends every path, an
//! arm that falls through continues after its guard, a loop's exit continues
//! after the loop. Heads start empty and only grow; a pass over the tree
//! recomputes every head from the last pass's, until none changes (each pass
//! is linear in the tree, and each pass that is not the last adds a name to a
//! head).
//!
//! What follows a block (`live_after`, drift-map D8.5: a `mut` read after its
//! loop holds its final value, so the loop's exit carries the ones read
//! there) is a second run of the same equations over every name, with
//! scopes: a name a block declares is that block's from its declaration to
//! the block's end, and the name around it keeps, across the block, the
//! liveness it has where the block ends.
//!
//! Only a name declared once in the body (a parameter, `mut x <- …`, a binding
//! stage, a map / fold parameter) is followed: a name declared twice may be
//! two variables, and every query answers "live" for it. Reads are an
//! expression's free names (`typing::expr_reads`), a nested map / fold body's
//! captures among them; fanout branches and `seq` bodies add their reads and
//! kill nothing.

use std::collections::{BTreeMap, BTreeSet};

use mapal_syntax::{
    self as syn, ArmPayload, Block, BlockItem, Chain, ExprKind, GuardDiscr, LoopStmt, SourceLoc,
    Stage, StageKind, StmtKind,
};

use crate::labels::{jump_text, jumped, label_text, routing, routing_arms};
use crate::typing::{FnSig, body_reads, expr_reads};
use crate::tys::name_text;

type Names = BTreeSet<String>;

fn key(sp: SourceLoc) -> (u32, u32) {
    (sp.start, sp.end)
}

/// The liveness facts of one body.
#[derive(Default, Clone)]
pub(crate) struct Live {
    /// The names followed (declared once).
    tracked: Names,
    /// Loop span → the followed names its head may read.
    heads: BTreeMap<(u32, u32), Names>,
    /// Guard arm payload span → the followed names live where the arm begins.
    arms: BTreeMap<(u32, u32), Names>,
    /// Loop span → the names live after the block, and the loop heads of
    /// the scoped run they come from.
    after: BTreeMap<(u32, u32), Names>,
    scoped_heads: BTreeMap<(u32, u32), Names>,
}

impl Live {
    /// The facts of `body`, whose parameters are `params`.
    pub(crate) fn of(
        source: &str,
        body: &Block,
        params: &[&str],
        fn_sigs: &BTreeMap<String, FnSig>,
    ) -> Live {
        let mut decls: BTreeMap<String, usize> = BTreeMap::new();
        for p in params {
            *decls.entry((*p).to_string()).or_default() += 1;
        }
        count_decls(source, body, &mut decls);
        let tracked: Names = decls
            .into_iter()
            .filter(|(_, n)| *n == 1)
            .map(|(name, _)| name)
            .collect();
        let mut live = Live {
            tracked,
            ..Live::default()
        };
        for scoped in [false, true] {
            loop {
                let mut w = Walk {
                    source,
                    fn_sigs,
                    live: &mut live,
                    stack: Vec::new(),
                    routes: Vec::new(),
                    scoped,
                    shadow: Vec::new(),
                    changed: false,
                };
                w.block(body, Names::new());
                if !w.changed {
                    break;
                }
            }
        }
        live
    }

    /// Whether no path from loop `l`'s head reads `name` before writing it.
    pub(crate) fn dead_at_head(&self, l: &LoopStmt, name: &str) -> bool {
        self.tracked.contains(name)
            && self
                .heads
                .get(&key(l.span))
                .is_some_and(|h| !h.contains(name))
    }

    /// Whether some path from the end of block `l` may read `name` before
    /// writing it (the scoped run: every name).
    pub(crate) fn live_after(&self, l: &LoopStmt, name: &str) -> bool {
        self.after
            .get(&key(l.span))
            .is_none_or(|a| a.contains(name))
    }

    /// Whether some path from loop `l`'s head may read `name` before writing
    /// it (the scoped run: every name).
    pub(crate) fn head_reads(&self, l: &LoopStmt, name: &str) -> bool {
        self.scoped_heads
            .get(&key(l.span))
            .is_none_or(|h| h.contains(name))
    }

    /// Whether no path from the start of the arm whose payload is `p` reads
    /// `name` before writing it.
    pub(crate) fn dead_in_arm(&self, p: &ArmPayload, name: &str) -> bool {
        self.tracked.contains(name)
            && self
                .arms
                .get(&key(payload_span(p)))
                .is_some_and(|h| !h.contains(name))
    }
}

fn payload_span(p: &ArmPayload) -> SourceLoc {
    match p {
        ArmPayload::Chain(c) => c.span,
        ArmPayload::Block(b) => b.span,
    }
}

/// One pass over a body.
struct Walk<'a, 'l> {
    source: &'a str,
    fn_sigs: &'a BTreeMap<String, FnSig>,
    live: &'l mut Live,
    /// The enclosing blocks, innermost last: (label, span key).
    stack: Vec<(&'a str, (u32, u32))>,
    /// The routing guards of the enclosing canonical loops ([`routing`]):
    /// the guard's arms, the arm that continues, the loop's span key. That
    /// arm does not fall through to what follows the loop: its end is the
    /// loop's head.
    routes: Vec<(*const syn::GuardArm, usize, (u32, u32))>,
    /// The scoped run: every name is followed, and a declaration shadows.
    scoped: bool,
    /// The scoped run's open scopes, innermost last: the names each declares
    /// that were live where it ends (the names around it, live across it).
    shadow: Vec<Names>,
    changed: bool,
}

impl<'a> Walk<'a, '_> {
    fn followed(&self, names: impl IntoIterator<Item = String>) -> Names {
        names
            .into_iter()
            .filter(|n| self.scoped || self.live.tracked.contains(n))
            .collect()
    }

    /// This run's loop heads.
    fn heads(&mut self) -> &mut BTreeMap<(u32, u32), Names> {
        if self.scoped {
            &mut self.live.scoped_heads
        } else {
            &mut self.live.heads
        }
    }

    /// Open a scope that declares `decls`, ending where `out` is live: the
    /// names around it that it shadows are set aside (scoped run only).
    fn open(&mut self, decls: Names, out: Names) -> Names {
        if !self.scoped {
            return out;
        }
        let (saved, live): (Names, Names) = out.into_iter().partition(|n| decls.contains(n));
        self.shadow.push(saved);
        live
    }

    /// The scope's start: a name it declared and never killed (no
    /// declaration met on the way: none) is the one around it again.
    fn close(&mut self, mut live: Names) -> Names {
        if self.scoped {
            live.extend(self.shadow.pop().unwrap_or_default());
        }
        live
    }

    /// A declaration of `name` met walking backward: the name is dead above
    /// it — and, shadowing one around it, that one is live again if it was
    /// live where the scope ends.
    fn declare(&self, live: &mut Names, name: &str) {
        live.remove(name);
        if self.scoped && self.shadow.last().is_some_and(|s| s.contains(name)) {
            live.insert(name.to_string());
        }
    }

    fn block(&mut self, b: &'a Block, out: Names) -> Names {
        let decls = if self.scoped {
            block_decls(self.source, b)
        } else {
            Names::new()
        };
        let live = self.open(decls, out);
        let live = self.block_in(b, live);
        self.close(live)
    }

    fn block_in(&mut self, b: &'a Block, out: Names) -> Names {
        let mut live = out;
        if let Some(t) = &b.tail {
            live = self.chain(t, live);
        }
        for item in b.items.iter().rev() {
            live = match item {
                BlockItem::Stmt(s) => match &s.kind {
                    StmtKind::Chain(c) => self.chain(c, live),
                    StmtKind::Bind(bind) => {
                        let name = name_text(self.source, bind.name).to_string();
                        // `c[i] <- v` writes one element: the rest is read.
                        if bind.index.is_some() {
                            live.insert(name);
                        } else {
                            self.declare(&mut live, &name);
                        }
                        for e in bind.index.iter().chain([&bind.value]) {
                            live.extend(self.followed(expr_reads(self.source, e, self.fn_sigs)));
                        }
                        live
                    }
                    StmtKind::Loop(l) => self.loop_head(l, live),
                    StmtKind::Error => live,
                },
                // A stray arm: an optional path that kills nothing.
                BlockItem::Arm(a) => {
                    let r = self.payload(&a.payload, live.clone());
                    live.extend(r);
                    live
                }
            };
        }
        live
    }

    /// A block (a loop, or one run once — it has no jump back, so its head is
    /// its body's start either way): its body, falling through to `out`.
    fn loop_head(&mut self, l: &'a LoopStmt, out: Names) -> Names {
        let k = key(l.span);
        if self.scoped {
            let after = self.live.after.entry(k).or_default();
            after.extend(out.iter().cloned());
        }
        self.stack.push((label_text(self.source, l), k));
        // The arrow back is a statement (drift-map D8.4): a block's body
        // falls through to what follows it — and, in the flag form, to its
        // own head where an arrow was reached. In the canonical form only the
        // routing guard's continuing arm goes back (`stage`).
        let route = routing(self.source, l);
        let mut end = out;
        match route {
            Some(r) => {
                let arms = routing_arms(&l.body).expect("a routing guard's arms");
                self.routes.push((arms.as_ptr(), r.jump, k));
            }
            None if jumped(self.source, l) => {
                end.extend(self.heads().get(&k).into_iter().flatten().cloned());
            }
            None => {}
        }
        let mut head = self.block(&l.body, end);
        if route.is_some() {
            self.routes.pop();
        }
        self.stack.pop();
        let prev = self.heads().entry(k).or_default();
        head.extend(prev.iter().cloned());
        if *prev != head {
            *prev = head.clone();
            self.changed = true;
        }
        head
    }

    fn payload(&mut self, p: &'a ArmPayload, out: Names) -> Names {
        let r = match p {
            // An arm is a scope of its own, written as a chain too.
            ArmPayload::Chain(c) => {
                let mut decls = Names::new();
                if self.scoped {
                    chain_decls(self.source, c, &mut decls);
                }
                let live = self.open(decls, out);
                let live = self.chain(c, live);
                self.close(live)
            }
            ArmPayload::Block(b) => self.block(b, out),
        };
        if !self.scoped {
            self.live.arms.insert(key(payload_span(p)), r.clone());
        }
        r
    }

    fn chain(&mut self, c: &'a Chain, out: Names) -> Names {
        let mut live = out;
        for st in c.stages.iter().rev() {
            live = self.stage(st, live);
        }
        if let Some(h) = &c.head {
            live.extend(self.followed(expr_reads(self.source, h, self.fn_sigs)));
        }
        live
    }

    fn stage(&mut self, st: &'a Stage, mut live: Names) -> Names {
        match &st.kind {
            // `-> name`: an assignment (or a fresh binding) — a write.
            StageKind::Expr(e) => match &e.kind {
                ExprKind::Var(n) => {
                    live.remove(name_text(self.source, *n));
                    live
                }
                _ => {
                    live.extend(self.followed(expr_reads(self.source, e, self.fn_sigs)));
                    live
                }
            },
            StageKind::OpShorthand { expr } => {
                live.extend(self.followed(expr_reads(self.source, expr, self.fn_sigs)));
                live
            }
            StageKind::Bind { name, .. } => {
                self.declare(&mut live, name_text(self.source, *name));
                live
            }
            StageKind::Ret { .. } => Names::new(),
            // The arrow back is a statement: the trip goes on, and its
            // block's head follows the trip.
            StageKind::LoopJump { label } => {
                let t = jump_text(self.source, label);
                match self.stack.iter().rev().find(|(l, _)| *l == t) {
                    Some(&(_, k)) => {
                        live.extend(self.heads().get(&k).into_iter().flatten().cloned());
                        live
                    }
                    // No block of that label (an error elsewhere): all live.
                    None => self.live.tracked.clone(),
                }
            }
            StageKind::Guard(arms) => {
                // Without `-_->` or both poles, no arm may be taken.
                let has = |d: fn(&GuardDiscr) -> bool| arms.iter().any(|a| d(&a.discr));
                let total = has(|d| matches!(d, GuardDiscr::Default))
                    || (has(|d| matches!(d, GuardDiscr::True))
                        && has(|d| matches!(d, GuardDiscr::False)));
                let mut acc = if total { Names::new() } else { live.clone() };
                // A canonical loop's continuing arm ends at the loop's head.
                let route = self
                    .routes
                    .last()
                    .filter(|r| std::ptr::eq(r.0, arms.as_ptr()))
                    .map(|r| (r.1, r.2));
                // A name an arm writes holds, after the guard, the merge of
                // "written" and "kept" (drift-map D8.2): the guard reads the
                // value before it (scoped run; a routing guard merges none).
                if self.scoped && route.is_none() {
                    for a in arms {
                        payload_writes(self.source, &a.payload, &mut acc);
                    }
                }
                for (i, a) in arms.iter().enumerate() {
                    let out = match route {
                        Some((jump, k)) if jump == i => {
                            self.heads().get(&k).cloned().unwrap_or_default()
                        }
                        _ => live.clone(),
                    };
                    acc.extend(self.payload(&a.payload, out));
                }
                acc
            }
            StageKind::Fanout { branches, .. } => {
                for b in branches {
                    let r = self.chain(b, live.clone());
                    live.extend(r);
                }
                live
            }
            StageKind::SeqBlock(b) | StageKind::StmtBlock(b) => {
                let r = self.block(b, live.clone());
                live.extend(r);
                live
            }
            StageKind::MapFold { params, body, .. } => {
                let params: Vec<&str> = params.iter().map(|p| name_text(self.source, *p)).collect();
                live.extend(self.followed(body_reads(self.source, body, &params, self.fn_sigs)));
                live
            }
            StageKind::Error(_) => live,
        }
    }
}

/// The names written in an arm: `… -> name` stages and indexed binds, through
/// nested guards, `seq` bodies, fan-out branches, blocks run once and loops
/// (a name the arm declares itself among them: it reaches no further than
/// the arm's own scope).
fn payload_writes(source: &str, p: &ArmPayload, out: &mut Names) {
    match p {
        ArmPayload::Chain(c) => chain_writes(source, c, out),
        ArmPayload::Block(b) => block_writes(source, b, out),
    }
}

pub(crate) fn block_writes(source: &str, b: &Block, out: &mut Names) {
    for item in &b.items {
        match item {
            BlockItem::Stmt(s) => match &s.kind {
                StmtKind::Chain(c) => chain_writes(source, c, out),
                StmtKind::Bind(bind) if bind.index.is_some() => {
                    out.insert(name_text(source, bind.name).to_string());
                }
                StmtKind::Loop(l) => block_writes(source, &l.body, out),
                _ => {}
            },
            BlockItem::Arm(a) => payload_writes(source, &a.payload, out),
        }
    }
    if let Some(t) = &b.tail {
        chain_writes(source, t, out);
    }
}

fn chain_writes(source: &str, c: &Chain, out: &mut Names) {
    for st in &c.stages {
        match &st.kind {
            StageKind::Expr(e) => {
                if let ExprKind::Var(n) = &e.kind {
                    out.insert(name_text(source, *n).to_string());
                }
            }
            StageKind::Guard(arms) => {
                for a in arms {
                    payload_writes(source, &a.payload, out);
                }
            }
            StageKind::Fanout { branches, .. } => {
                for b in branches {
                    chain_writes(source, b, out);
                }
            }
            StageKind::SeqBlock(b) | StageKind::StmtBlock(b) => block_writes(source, b, out),
            _ => {}
        }
    }
}

/// The names block `b` declares itself: `mut x <- …` / `x <- …` and the
/// binding stages of its own chains (fan-out branches lower in its scope).
pub(crate) fn block_decls(source: &str, b: &Block) -> Names {
    let mut out = Names::new();
    for item in &b.items {
        if let BlockItem::Stmt(s) = item {
            match &s.kind {
                StmtKind::Chain(c) => chain_decls(source, c, &mut out),
                StmtKind::Bind(bind) if bind.index.is_none() => {
                    out.insert(name_text(source, bind.name).to_string());
                }
                _ => {}
            }
        }
    }
    if let Some(t) = &b.tail {
        chain_decls(source, t, &mut out);
    }
    out
}

pub(crate) fn chain_decls(source: &str, c: &Chain, out: &mut Names) {
    for st in &c.stages {
        match &st.kind {
            StageKind::Bind { name, .. } => {
                out.insert(name_text(source, *name).to_string());
            }
            StageKind::Fanout { branches, .. } => {
                for b in branches {
                    chain_decls(source, b, out);
                }
            }
            _ => {}
        }
    }
}

/// Count each name's declarations in `b`: `mut x <- …` / `x <- …`, binding
/// stages, map / fold parameters (nested bodies included).
fn count_decls(source: &str, b: &Block, out: &mut BTreeMap<String, usize>) {
    let mut add = |n: &str| *out.entry(n.to_string()).or_default() += 1;
    let mut stack: Vec<&Block> = vec![b];
    let mut chains: Vec<&Chain> = Vec::new();
    while let Some(b) = stack.pop() {
        for item in &b.items {
            match item {
                BlockItem::Stmt(s) => match &s.kind {
                    StmtKind::Chain(c) => chains.push(c),
                    StmtKind::Bind(bind) if bind.index.is_none() => {
                        add(name_text(source, bind.name))
                    }
                    StmtKind::Loop(l) => stack.push(&l.body),
                    _ => {}
                },
                BlockItem::Arm(a) => match &a.payload {
                    ArmPayload::Chain(c) => chains.push(c),
                    ArmPayload::Block(b) => stack.push(b),
                },
            }
        }
        if let Some(t) = &b.tail {
            chains.push(t);
        }
        while let Some(c) = chains.pop() {
            for st in &c.stages {
                match &st.kind {
                    StageKind::Bind { name, .. } => add(name_text(source, *name)),
                    StageKind::MapFold { params, body, .. } => {
                        for p in params {
                            add(name_text(source, *p));
                        }
                        stack.push(body);
                    }
                    StageKind::Guard(arms) => {
                        for a in arms {
                            match &a.payload {
                                ArmPayload::Chain(c) => chains.push(c),
                                ArmPayload::Block(b) => stack.push(b),
                            }
                        }
                    }
                    StageKind::Fanout { branches, .. } => chains.extend(branches),
                    StageKind::SeqBlock(b) | StageKind::StmtBlock(b) => stack.push(b),
                    _ => {}
                }
            }
        }
    }
}
