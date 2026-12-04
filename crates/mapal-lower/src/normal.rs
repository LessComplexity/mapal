//! **Steps after the deciding guard** (drift-map D8.4). The arrow back is a
//! statement: `loop { S; (c) -true-> { A; -> loop; } B; }` runs `S`, `A`
//! where `c` holds, then `B`, and takes another trip iff `c` held. Nothing in
//! that reading depends on `B` standing after the guard rather than in it:
//! the trip is `S; A; B` and goes round where `c` holds, `S; B` and leaves
//! where it does not. This pass writes the block that way — the steps after
//! the guard moved to the end of its arm, and into a leaving arm of their
//! own — so the block has a routing guard ([`crate::labels::routing`]) and
//! lowers to the canonical loop `loop_plan`, `trip_split` and `bounds_proof`
//! read: the continue condition is the guard's own, the counter's step sits
//! in the advance cone. Without it the block would lower through its flag,
//! its continue condition and every carried value a merge.
//!
//! The pass is syntactic and runs once per function before typing; every
//! later pass sees the same tree. It leaves a block alone (the flag form)
//! where the two readings could differ in scope or would duplicate a block:
//!
//! - the guard is not a one-arm `true` / `false` guard whose arm holds every
//!   arrow back to the block among its own steps;
//! - a step after the guard is a block or loop, returns, or holds an arrow
//!   (duplicating it would duplicate a function or a jump);
//! - the arm declares a name a step after the guard mentions (inside the arm
//!   that step would read the arm's name, after the guard the one around it);
//! - the last step after the guard binds a name (a leaving arm's last
//!   binding names the loop's result, seen after the loop — a name made in
//!   the block's body is not): it must write a name declared before it.

use std::collections::BTreeSet;

use mapal_syntax::{
    ArmPayload, Block, BlockItem, Chain, GuardArm, GuardDiscr, Item, LoopStmt, Program, SourceLoc,
    StageKind, Stmt, StmtKind,
};

use crate::labels::{deciding_arm, routing};
use crate::live::{block_decls, chain_decls};
use crate::tys::name_text;

/// The names declared where the walk stands, innermost last: a block's
/// names end with it ([`Scope::close`]).
struct Scope(Vec<String>);

impl Scope {
    fn close(&mut self, mark: usize) {
        self.0.truncate(mark);
    }

    /// What a chain declares or writes by name: binding stages and `-> name`.
    fn chain(&mut self, source: &str, c: &Chain) {
        for st in &c.stages {
            match &st.kind {
                StageKind::Bind { name, .. } => self.0.push(name_text(source, *name).to_string()),
                StageKind::Expr(e) => {
                    if let mapal_syntax::ExprKind::Var(n) = &e.kind {
                        self.0.push(name_text(source, *n).to_string());
                    }
                }
                _ => {}
            }
        }
    }

    fn stmt(&mut self, source: &str, s: &Stmt) {
        match &s.kind {
            StmtKind::Chain(c) => self.chain(source, c),
            StmtKind::Bind(b) if b.index.is_none() => {
                self.0.push(name_text(source, b.name).to_string())
            }
            _ => {}
        }
    }
}

/// `program` with every block [`normal_loop`] applies to rewritten; `None`
/// where there is none (the common case: no copy).
pub(crate) fn normal_program(source: &str, program: &Program) -> Option<Program> {
    let mut out: Option<Program> = None;
    // The names every function sees: the functions, the builtin stages (a
    // step ending in `-> println` binds nothing) and the top-level values.
    let mut globals = Scope(
        crate::builtin_names()
            .into_iter()
            .map(str::to_string)
            .collect(),
    );
    for item in &program.items {
        match item {
            Item::Fn(fd) => globals.0.push(name_text(source, fd.name).to_string()),
            Item::Bind(b) => globals.chain(source, &b.chain),
            _ => {}
        }
    }
    for (k, item) in program.items.iter().enumerate() {
        let Item::Fn(fd) = item else { continue };
        let mut body = fd.body.clone();
        let mut scope = Scope(globals.0.clone());
        scope.0.extend(
            fd.params
                .iter()
                .map(|p| name_text(source, p.name).to_string()),
        );
        if block(source, &mut body, &mut scope) {
            let p = out.get_or_insert_with(|| program.clone());
            if let Item::Fn(f) = &mut p.items[k] {
                f.body = body;
            }
        }
    }
    out
}

/// Rewrite every block nested in `b`, innermost first; whether any changed.
fn block(source: &str, b: &mut Block, scope: &mut Scope) -> bool {
    let mark = scope.0.len();
    let mut changed = false;
    for item in &mut b.items {
        changed |= match item {
            BlockItem::Stmt(s) => {
                let ch = match &mut s.kind {
                    StmtKind::Chain(c) => chain(source, c, scope),
                    StmtKind::Loop(l) => {
                        let inner = block(source, &mut l.body, scope);
                        normal_loop(source, l, scope) || inner
                    }
                    StmtKind::Bind(_) | StmtKind::Error => false,
                };
                scope.stmt(source, s);
                ch
            }
            BlockItem::Arm(a) => payload(source, &mut a.payload, scope),
        };
    }
    if let Some(t) = &mut b.tail {
        changed |= chain(source, t, scope);
    }
    scope.close(mark);
    changed
}

fn payload(source: &str, p: &mut ArmPayload, scope: &mut Scope) -> bool {
    let mark = scope.0.len();
    let changed = match p {
        ArmPayload::Chain(c) => chain(source, c, scope),
        ArmPayload::Block(b) => block(source, b, scope),
    };
    scope.close(mark);
    changed
}

fn chain(source: &str, c: &mut Chain, scope: &mut Scope) -> bool {
    let mut changed = false;
    for st in &mut c.stages {
        changed |= match &mut st.kind {
            StageKind::Guard(arms) => arms
                .iter_mut()
                .fold(false, |ch, a| payload(source, &mut a.payload, scope) || ch),
            StageKind::Fanout { branches, .. } => branches
                .iter_mut()
                .fold(false, |ch, b| chain(source, b, scope) || ch),
            StageKind::SeqBlock(b) | StageKind::StmtBlock(b) => block(source, b, scope),
            StageKind::MapFold { params, body, .. } => {
                let mark = scope.0.len();
                scope
                    .0
                    .extend(params.iter().map(|p| name_text(source, *p).to_string()));
                let ch = block(source, body, scope);
                scope.close(mark);
                ch
            }
            _ => false,
        };
    }
    changed
}

/// Whether a step that may not be written twice stands in `b`: a block or
/// loop (its own function where nested), a return, an arrow back.
fn single(b: &Block) -> bool {
    fn in_chain(c: &Chain) -> bool {
        c.stages.iter().any(|st| match &st.kind {
            StageKind::Ret { .. } | StageKind::LoopJump { .. } | StageKind::Error(_) => true,
            StageKind::Guard(arms) => arms.iter().any(|a| match &a.payload {
                ArmPayload::Chain(c) => in_chain(c),
                ArmPayload::Block(b) => single(b),
            }),
            StageKind::Fanout { branches, .. } => branches.iter().any(in_chain),
            StageKind::SeqBlock(b) | StageKind::StmtBlock(b) => single(b),
            StageKind::MapFold { body, .. } => single(body),
            _ => false,
        })
    }
    b.tail.as_ref().is_some_and(in_chain)
        || b.items.iter().any(|it| match it {
            BlockItem::Stmt(s) => match &s.kind {
                StmtKind::Chain(c) => in_chain(c),
                StmtKind::Loop(_) | StmtKind::Error => true,
                StmtKind::Bind(_) => false,
            },
            BlockItem::Arm(_) => true,
        })
}

/// The identifiers written in `source[span]`.
fn idents(source: &str, span: SourceLoc) -> BTreeSet<&str> {
    let text = source
        .get(span.start as usize..span.end as usize)
        .unwrap_or("");
    let word = |c: char| c.is_alphanumeric() || c == '_';
    text.split(|c: char| !word(c))
        .filter(|w| w.chars().next().is_some_and(|c| !c.is_ascii_digit()))
        .collect()
}

/// Whether the last of the steps `after` binds a name: a binding stage, or
/// `-> name` of a name declared neither around the block (`scope`), nor by
/// the block's steps up to its guard (`before`), nor by an earlier one of
/// `after`.
fn ends_binding(source: &str, scope: &Scope, before: &[BlockItem], after: &[Stmt]) -> bool {
    let Some((last, earlier)) = after.split_last() else {
        return false;
    };
    let StmtKind::Chain(c) = &last.kind else {
        return false;
    };
    match c.stages.last().map(|st| &st.kind) {
        Some(StageKind::Bind { .. }) => true,
        Some(StageKind::Expr(e)) => match &e.kind {
            mapal_syntax::ExprKind::Var(n) => {
                let name = name_text(source, *n);
                let mut own = Scope(Vec::new());
                for item in before {
                    if let BlockItem::Stmt(s) = item {
                        own.stmt(source, s);
                    }
                }
                for s in earlier {
                    own.stmt(source, s);
                }
                !scope.0.iter().chain(&own.0).any(|d| d == name)
            }
            _ => false,
        },
        _ => false,
    }
}

/// The module's rewrite on one block; whether it applied. `scope`: the
/// names declared around the block.
fn normal_loop(source: &str, l: &mut LoopStmt, scope: &Scope) -> bool {
    if routing(source, l).is_some() {
        return false;
    }
    let Some(g) = deciding_arm(source, l) else {
        return false;
    };
    let body = &l.body;
    let mut after: Vec<Stmt> = Vec::new();
    for item in &body.items[g + 1..] {
        match item {
            BlockItem::Stmt(s) => after.push(s.clone()),
            BlockItem::Arm(_) => return false,
        }
    }
    if let Some(t) = &body.tail {
        after.push(Stmt {
            kind: StmtKind::Chain(t.clone()),
            span: t.span,
        });
    }
    let (Some(first), Some(last)) = (after.first(), after.last()) else {
        return false;
    };
    let span = SourceLoc {
        start: first.span.start,
        end: last.span.end,
    };
    let leave = Block {
        items: after.iter().cloned().map(BlockItem::Stmt).collect(),
        tail: None,
        span,
        compute: None,
    };
    if single(&leave) || ends_binding(source, scope, &body.items[..g], &after) {
        return false;
    }
    let BlockItem::Stmt(Stmt {
        kind: StmtKind::Chain(c),
        ..
    }) = &body.items[g]
    else {
        return false;
    };
    let Some(StageKind::Guard(arms)) = c.stages.last().map(|s| &s.kind) else {
        return false;
    };
    let [arm] = arms.as_slice() else {
        return false;
    };
    // The arm as a block, its tail a step like the others.
    let mut go = match &arm.payload {
        ArmPayload::Block(b) => b.clone(),
        ArmPayload::Chain(c) => Block {
            items: Vec::new(),
            tail: Some(c.clone()),
            span: c.span,
            compute: None,
        },
    };
    let mut decls = block_decls(source, &go);
    if let Some(t) = &go.tail {
        chain_decls(source, t, &mut decls);
    }
    let mentioned = idents(source, span);
    if decls.iter().any(|d| mentioned.contains(d.as_str())) {
        return false;
    }
    if let Some(t) = go.tail.take() {
        go.items.push(BlockItem::Stmt(Stmt {
            span: t.span,
            kind: StmtKind::Chain(t),
        }));
    }
    go.items.extend(after.into_iter().map(BlockItem::Stmt));
    let other = match arm.discr {
        GuardDiscr::True => GuardDiscr::False,
        _ => GuardDiscr::True,
    };
    let arms = vec![
        GuardArm {
            payload: ArmPayload::Block(go),
            ..arm.clone()
        },
        GuardArm {
            discr: other,
            discr_span: arm.discr_span,
            payload: ArmPayload::Block(leave),
            span,
        },
    ];
    let body = &mut l.body;
    body.items.truncate(g + 1);
    body.tail = None;
    if let BlockItem::Stmt(Stmt {
        kind: StmtKind::Chain(c),
        ..
    }) = &mut body.items[g]
        && let Some(st) = c.stages.last_mut()
    {
        st.kind = StageKind::Guard(arms);
    }
    routing(source, l).is_some()
}
