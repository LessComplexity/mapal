//! Labeled blocks and jumps (ADR-0012). `:name { … }` marks a block and
//! `-> :name` jumps back to its head; `-> loop` jumps to the innermost
//! `loop { … }` — the keyword loop is the block labeled `loop`. A labeled block
//! some jump inside targets is a loop, lowered exactly as `loop` is; one no
//! jump targets runs once. A loop whose exit arm jumps to an ENCLOSING label
//! (`-> :outer` from inside `:inner`) leaves the inner loop and continues the
//! outer one: it is outlined into its own function (one canonical loop per
//! function, as the IR's loop facts read them), called where it stands.
//!
//! **The arrow back is a statement** (drift-map D8.4, the designer's rule of
//! 2026-12-04): `-> loop` / `-> :name` says "this block has another trip". A
//! block takes another trip iff an arrow back to it was reached in the trip;
//! nothing in the trip is skipped, reaching it twice means once. Where the
//! arrows of a block all stand at the top of one arm of its last guard
//! ([`routing`]) the block is the canonical routing-guard loop (that arm
//! continues, the other — written or not — leaves); any other placement
//! (nested guards, a guard that is not the last step, several arms, an inner
//! block's arrow to this one) lowers through a flag the arrows set
//! ([`flag_name`]), the continue condition "an arrow back was reached".
//!
//! Resolution is lexical and syntactic: a jump targets an enclosing label, and
//! a labeled block may not reuse an enclosing label's name ([`check`], L1505 /
//! L1506), so a label's text names one block wherever it is read — the
//! structural helpers below need no table.

use std::collections::BTreeSet;

use mapal_syntax::{
    ArmPayload, Block, BlockItem, Chain, Diagnostic, ExprKind, FnDecl, GuardArm, LoopLabel,
    LoopStmt, Name, SourceLoc, StageKind, StmtKind,
};

use crate::diag::{LCode, diag};
use crate::tys::name_text;

/// The keyword loop's label: `loop { … }` is the block labeled `loop`.
pub(crate) const LOOP: &str = "loop";

/// A block's label text (`loop` for the keyword loop).
pub(crate) fn label_text<'s>(source: &'s str, l: &LoopStmt) -> &'s str {
    match &l.label {
        LoopLabel::Loop(_) => LOOP,
        LoopLabel::Custom(n) => name_text(source, *n),
    }
}

/// The label a jump targets (`loop` for `-> loop`).
pub(crate) fn jump_text<'s>(source: &'s str, label: &Option<Name>) -> &'s str {
    label.map_or(LOOP, |n| name_text(source, n))
}

/// How a jump to label `t` is written (`-> loop`, `-> :name`).
pub(crate) fn jump_spelling(t: &str) -> String {
    if t == LOOP {
        "`-> loop`".to_string()
    } else {
        format!("`-> :{t}`")
    }
}

/// How a block is written in a message (`:name`, `loop { … }`).
fn block_spelling(source: &str, l: &LoopStmt) -> String {
    match &l.label {
        LoopLabel::Loop(_) => "`loop { … }`".to_string(),
        LoopLabel::Custom(n) => format!("`:{}`", name_text(source, *n)),
    }
}

/// How a block lowers.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Shape {
    /// A loop (a keyword loop, or a labeled block a jump inside targets).
    Loop,
    /// A labeled block no jump targets: its steps run once, in place.
    Once,
    /// A loop whose exit arm jumps to an enclosing label: its own function.
    Outlined,
}

pub(crate) fn shape(source: &str, l: &LoopStmt) -> Shape {
    if runs_once(source, l) {
        Shape::Once
    } else if exit_target(source, l).is_some() {
        Shape::Outlined
    } else {
        Shape::Loop
    }
}

/// A labeled block no jump inside targets.
fn runs_once(source: &str, l: &LoopStmt) -> bool {
    matches!(l.label, LoopLabel::Custom(_)) && !jumped(source, l)
}

/// The last thing a block does: its tail, else its last statement.
enum Last<'a> {
    Chain(&'a Chain),
    Block(&'a LoopStmt),
    Other,
}

fn block_last(b: &Block) -> Last<'_> {
    if let Some(t) = &b.tail {
        return Last::Chain(t);
    }
    match b.items.last() {
        Some(BlockItem::Stmt(s)) => match &s.kind {
            StmtKind::Chain(c) => Last::Chain(c),
            StmtKind::Loop(l) => Last::Block(l),
            _ => Last::Other,
        },
        _ => Last::Other,
    }
}

fn last_target<'s>(source: &'s str, last: Last<'_>) -> Option<&'s str> {
    match last {
        Last::Chain(c) => match c.stages.last().map(|s| &s.kind) {
            Some(StageKind::LoopJump { label }) if c.head.is_none() => {
                Some(jump_text(source, label))
            }
            _ => None,
        },
        Last::Block(l) => block_end(source, l),
        Last::Other => None,
    }
}

/// The label an arm's control ends at: the target of its final jump, seen
/// through a trailing labeled block (a block run once ends where its body
/// does, a loop where its exit arm does). `None`: the arm does not end in a
/// jump (it yields a value, binds or returns).
pub(crate) fn arm_target<'s>(source: &'s str, payload: &ArmPayload) -> Option<&'s str> {
    match payload {
        ArmPayload::Chain(c) => last_target(source, Last::Chain(c)),
        ArmPayload::Block(b) => last_target(source, block_last(b)),
    }
}

/// Where control goes once block `l` is done. Each block's end is read once
/// per walk (one `exit_target` a level, not one through `shape` and another
/// here): the walk is linear in the nest, not exponential in its depth.
fn block_end<'s>(source: &'s str, l: &LoopStmt) -> Option<&'s str> {
    if runs_once(source, l) {
        last_target(source, block_last(&l.body))
    } else {
        exit_target(source, l)
    }
}

/// The enclosing label a loop's exit arm jumps to: the one arm of its routing
/// guard (its body's final chain's guard) that does not jump back to it.
pub(crate) fn exit_target<'s>(source: &'s str, l: &LoopStmt) -> Option<&'s str> {
    exit_arm(source, l).map(|(_, t)| t)
}

/// The name a block's "another trip" flag is bound under while the block is
/// lowered through one (no identifier spells it): an arrow back to `label`
/// that the block's routing guard does not account for sets it.
pub(crate) fn flag_name(label: &str) -> String {
    format!("->:{label}")
}

/// Whether `name` is a block's flag ([`flag_name`]).
pub(crate) fn is_flag(name: &str) -> bool {
    name.starts_with("->:")
}

/// A block's routing guard: the arm that continues it and the arm that
/// leaves (none: the one-arm form, the block leaves when the arm is not
/// taken).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Routing {
    pub(crate) jump: usize,
    pub(crate) exit: Option<usize>,
}

/// Whether `c` is the bare arrow back (`-> loop;`, `-> :name;`): its span and
/// label.
pub(crate) fn bare_arrow<'s>(source: &'s str, c: &Chain) -> Option<(SourceLoc, &'s str)> {
    match c.stages.as_slice() {
        [st] if c.head.is_none() => match &st.kind {
            StageKind::LoopJump { label } => Some((st.span, jump_text(source, label))),
            _ => None,
        },
        _ => None,
    }
}

/// The arrows back to `me` an arm's routing accounts for: the ones standing
/// as steps of the arm itself (anywhere in it: steps after an arrow still
/// run), and the one its control ends in through trailing blocks ([`follow`]).
fn accounted(source: &str, p: &ArmPayload, me: &str) -> BTreeSet<(u32, u32)> {
    let mut out = BTreeSet::new();
    if arm_target(source, p) == Some(me) {
        let mut ends = Vec::new();
        follow(source, p, &mut ends);
        out.extend(ends.iter().map(|sp| (sp.start, sp.end)));
    }
    let mut top = |c: &Chain| {
        if let Some((sp, t)) = bare_arrow(source, c)
            && t == me
        {
            out.insert((sp.start, sp.end));
        }
    };
    match p {
        ArmPayload::Chain(c) => top(c),
        ArmPayload::Block(b) => {
            for item in &b.items {
                if let BlockItem::Stmt(s) = item
                    && let StmtKind::Chain(c) = &s.kind
                {
                    top(c);
                }
            }
            if let Some(t) = &b.tail {
                top(t);
            }
        }
    }
    out
}

/// Every arrow back to block `l` written in its body (a nested block of the
/// same label shadows it; map / fold bodies are their own functions).
fn arrows_to(source: &str, l: &LoopStmt) -> BTreeSet<(u32, u32)> {
    let me = label_text(source, l);
    let mut out = BTreeSet::new();
    walk_block(source, &l.body, &mut |ev| match ev {
        Event::Jump(t, _, sp) if t == me => {
            out.insert((sp.start, sp.end));
            Walk::Go
        }
        Event::Enter(inner) if label_text(source, inner) == me => Walk::Skip,
        Event::Body => Walk::Skip,
        _ => Walk::Go,
    });
    out
}

/// **The routing guard of block `l`**, when it has one: the block's last step
/// is a guard over `true` / `false` of at most two arms, and every arrow back
/// to `l` is accounted for by one of them ([`accounted`]) — that arm
/// continues the block, the other leaves it. This is the canonical loop the
/// IR's loop facts read (`loop_plan`, `trip_split`, `bounds_proof`): the
/// continue condition is the guard's own. `None`: the block runs once, or its
/// arrows stand elsewhere (the flag form).
pub(crate) fn routing(source: &str, l: &LoopStmt) -> Option<Routing> {
    let me = label_text(source, l);
    let arms = routing_arms(&l.body)?;
    if arms.is_empty() || arms.len() > 2 {
        return None;
    }
    let pole = |a: &GuardArm| match a.discr {
        mapal_syntax::GuardDiscr::True => Some(Some(true)),
        mapal_syntax::GuardDiscr::False => Some(Some(false)),
        mapal_syntax::GuardDiscr::Default => Some(None),
        _ => None,
    };
    let poles: Vec<Option<bool>> = arms.iter().map(pole).collect::<Option<_>>()?;
    let all = arrows_to(source, l);
    if all.is_empty() {
        return None;
    }
    let mut jump = None;
    for (k, a) in arms.iter().enumerate() {
        let mine = accounted(source, &a.payload, me);
        if mine.is_empty() {
            continue;
        }
        if jump.is_some() || mine != all {
            return None;
        }
        jump = Some(k);
    }
    let jump = jump?;
    let exit = (arms.len() == 2).then_some(1 - jump);
    match exit {
        // Both arms name the same pole, or neither names one: not routing.
        Some(e) if poles[jump] == poles[e] => None,
        // The one-arm form needs its pole (`-_->` alone always runs).
        None if poles[jump].is_none() => None,
        _ => Some(Routing { jump, exit }),
    }
}

/// The step of block `l` that decides it where its routing guard would, were
/// it the last: a one-arm `true` / `false` guard, a step of the block itself
/// with steps after it, whose arm accounts for every arrow back to `l`
/// ([`accounted`]). `crate::normal` moves the steps after it into its arms.
pub(crate) fn deciding_arm(source: &str, l: &LoopStmt) -> Option<usize> {
    let me = label_text(source, l);
    let all = arrows_to(source, l);
    if all.is_empty() {
        return None;
    }
    l.body.items.iter().position(|item| {
        let BlockItem::Stmt(s) = item else {
            return false;
        };
        let StmtKind::Chain(c) = &s.kind else {
            return false;
        };
        let Some(StageKind::Guard(arms)) = c.stages.last().map(|st| &st.kind) else {
            return false;
        };
        let [arm] = arms.as_slice() else {
            return false;
        };
        matches!(
            arm.discr,
            mapal_syntax::GuardDiscr::True | mapal_syntax::GuardDiscr::False
        ) && accounted(source, &arm.payload, me) == all
    })
}

/// The routing guard's exit arm (its index among the guard's arms) and the
/// enclosing label it jumps to, when it jumps to one.
fn exit_arm<'s>(source: &'s str, l: &LoopStmt) -> Option<(usize, &'s str)> {
    let k = routing(source, l)?.exit?;
    let arms = routing_arms(&l.body)?;
    arm_target(source, &arms[k].payload).map(|t| (k, t))
}

/// `l` with arm `k` of its last guard emptied, and that arm's steps.
fn take_arm(l: &LoopStmt, k: usize) -> Option<(LoopStmt, ArmPayload)> {
    let mut inner = l.clone();
    let body = &mut inner.body;
    let chain = match &mut body.tail {
        Some(t) => t,
        None => match body.items.last_mut() {
            Some(BlockItem::Stmt(s)) => match &mut s.kind {
                StmtKind::Chain(c) => c,
                _ => return None,
            },
            _ => return None,
        },
    };
    let Some(StageKind::Guard(arms)) = chain.stages.last_mut().map(|s| &mut s.kind) else {
        return None;
    };
    let span = match &arms[k].payload {
        ArmPayload::Chain(c) => c.span,
        ArmPayload::Block(b) => b.span,
    };
    let empty = ArmPayload::Block(Block {
        items: Vec::new(),
        tail: None,
        span,
        compute: None,
    });
    let steps = std::mem::replace(&mut arms[k].payload, empty);
    Some((inner, steps))
}

/// A block that will stand as its own function where it is nested in another
/// (one canonical loop a function): the block with its leaving arm's steps
/// taken out (they run after the call), when its routing guard has a leaving
/// arm; the block as written otherwise (the one-arm and the flag forms leave
/// with their state).
pub(crate) fn split_leave(source: &str, l: &LoopStmt) -> (LoopStmt, Option<ArmPayload>) {
    let Some(k) = routing(source, l).and_then(|r| r.exit) else {
        return (l.clone(), None);
    };
    match take_arm(l, k) {
        Some((inner, steps)) => (inner, Some(steps)),
        None => (l.clone(), None),
    }
}

/// Whether a jump inside `l`'s body targets `l` (map / fold bodies are their
/// own functions: a jump there never leaves them; a nested keyword loop
/// shadows `loop`).
pub(crate) fn jumped(source: &str, l: &LoopStmt) -> bool {
    let me = label_text(source, l);
    let mut found = false;
    walk_block(source, &l.body, &mut |ev| match ev {
        Event::Jump(t, _, _) if t == me => {
            found = true;
            Walk::Stop
        }
        Event::Enter(inner) if label_text(source, inner) == me => Walk::Skip,
        Event::Body => Walk::Skip,
        _ => Walk::Go,
    });
    found
}

/// A Phi-arm error (L1404 / L1405) met in the guard that is the last
/// step of a labeled block nothing jumps to: the guard is in Phi position
/// because the block runs once, which the message says (the jump back to it
/// is likely missing or misplaced).
pub(crate) fn once_hint(source: &str, l: &LoopStmt, mut d: Diagnostic) -> Diagnostic {
    let phi_arm = [LCode::GuardArmEffectful, LCode::GuardRetInPhiArm];
    let in_guard = match block_last(&l.body) {
        Last::Chain(c) => {
            matches!(c.stages.last().map(|s| &s.kind), Some(StageKind::Guard(_)))
                && c.span.start <= d.span.start
                && d.span.end <= c.span.end
        }
        _ => false,
    };
    if in_guard && phi_arm.iter().any(|c| d.code.0 == c.code()) {
        d.message = format!(
            "{} ({} runs once: no jump inside it targets it)",
            d.message,
            block_spelling(source, l)
        );
    }
    d
}

/// L1505 / L1506 over one function: every jump targets an enclosing block of
/// its label (`-> loop` an enclosing `loop { … }`), and no labeled block reuses
/// an enclosing label's name. A `-> loop` no `loop { … }` encloses is L1505
/// like its labeled twin, wherever it stands (a guard arm included: the arrow
/// would set a flag no block owns).
pub(crate) fn check(source: &str, fd: &FnDecl, diags: &mut Vec<Diagnostic>) {
    // Every label the function declares (a jump to one of them from outside
    // its block is told so, not called unknown).
    let mut declared: BTreeSet<&str> = BTreeSet::new();
    walk_block(source, &fd.body, &mut |ev| {
        if let Event::Enter(l) = ev
            && let LoopLabel::Custom(n) = &l.label
        {
            declared.insert(name_text(source, *n));
        }
        Walk::Go
    });
    let mut stack: Vec<Vec<&str>> = vec![Vec::new()];
    walk_block(source, &fd.body, &mut |ev| {
        let open = stack.last_mut().expect("a label frame");
        match ev {
            Event::Enter(l) => {
                let me = label_text(source, l);
                if let LoopLabel::Custom(n) = &l.label
                    && open.contains(&me)
                {
                    diags.push(diag(
                        LCode::LabelShadow,
                        n.span,
                        format!(
                            "`:{me}` shadows the enclosing block of the same label: a jump to \
                             `:{me}` must name one block (rename one of them)"
                        ),
                    ));
                }
                open.push(me);
            }
            Event::Leave => {
                open.pop();
            }
            Event::Guard => {}
            // `-> outer;` inside `:outer`: no value flows into it (headless) —
            // the jump its label names is written `-> :outer`.
            Event::Bare(t, span) if open.contains(&t) => diags.push(diag(
                LCode::LabelUnknown,
                span,
                format!("`-> {t}` names no value here: a jump to the labeled block `:{t}` is written `-> :{t}`"),
            )),
            Event::Bare(..) => {}
            Event::Body => stack.push(Vec::new()),
            Event::BodyEnd => {
                stack.pop();
            }
            Event::Jump(t, label, span) => {
                if open.contains(&t) {
                    return Walk::Go;
                }
                match label {
                    None => diags.push(diag(
                        LCode::LabelUnknown,
                        span,
                        "`-> loop` says the enclosing `loop { … }` has another trip, and none \
                         encloses this arrow (a labeled block is continued with `-> :name`)",
                    )),
                    Some(n) => {
                        let msg = if declared.contains(t) {
                            format!(
                                "`-> :{t}` jumps from outside the block `:{t}`: a jump targets \
                                 an enclosing labeled block (ADR-0012)"
                            )
                        } else {
                            format!("no labeled block `:{t}` encloses this jump (unknown label)")
                        };
                        diags.push(diag(LCode::LabelUnknown, n.span, msg));
                    }
                }
            }
        }
        Walk::Go
    });
}

/// L1304 / L1409 over one function — what the arrow back (drift-map D8.4)
/// leaves illegal:
///
/// - **L1304**: an arrow chained onto a step (`x -> loop;`, `… } -> :l;`): it
///   is a step of its own; and an arrow no guard arm stands between its block
///   and it: every trip would reach it, so the block would never end.
/// - **L1409**: a guard naming every case each of whose arms reaches the
///   arrow back to one block: whatever the value, the block has another trip.
///
/// Every other placement is legal: inside a one-arm guard, in nested guards,
/// before other steps of its arm, several of them, an inner block's arrow to
/// an enclosing one.
pub(crate) fn check_routing(source: &str, fd: &FnDecl, diags: &mut Vec<Diagnostic>) {
    let mut c = Routes {
        source,
        open: Vec::new(),
        found: None,
    };
    c.block(&fd.body);
    diags.extend(c.found);
}

/// The walk of [`check_routing`]: the open blocks, innermost last, each with
/// whether a guard arm stands between it and the walk's point.
struct Routes<'s> {
    source: &'s str,
    open: Vec<(&'s str, bool)>,
    found: Option<Diagnostic>,
}

impl<'s> Routes<'s> {
    fn report(&mut self, d: Diagnostic) {
        self.found.get_or_insert(d);
    }

    fn block(&mut self, b: &Block) {
        for item in &b.items {
            match item {
                BlockItem::Stmt(s) => match &s.kind {
                    StmtKind::Chain(c) => self.chain(c),
                    StmtKind::Loop(l) => {
                        self.open.push((label_text(self.source, l), false));
                        self.block(&l.body);
                        self.open.pop();
                    }
                    StmtKind::Bind(_) | StmtKind::Error => {}
                },
                BlockItem::Arm(a) => self.arm(&a.payload),
            }
        }
        if let Some(t) = &b.tail {
            self.chain(t);
        }
    }

    /// An arm: every open block is guarded inside it.
    fn arm(&mut self, p: &ArmPayload) {
        let saved: Vec<bool> = self.open.iter().map(|o| o.1).collect();
        for o in &mut self.open {
            o.1 = true;
        }
        match p {
            ArmPayload::Chain(c) => self.chain(c),
            ArmPayload::Block(b) => self.block(b),
        }
        for (o, g) in self.open.iter_mut().zip(saved) {
            o.1 = g;
        }
    }

    fn chain(&mut self, c: &Chain) {
        let bare = bare_arrow(self.source, c).is_some();
        for stage in &c.stages {
            match &stage.kind {
                StageKind::LoopJump { label } => {
                    let t = jump_text(self.source, label);
                    if !bare {
                        self.report(diag(
                            LCode::JumpMisplaced,
                            stage.span,
                            format!(
                                "{} is a step of its own: end the step before it with `;` \
                                 (the arrow back says its block has another trip; it carries \
                                 no value)",
                                jump_spelling(t)
                            ),
                        ));
                    } else if let Some((_, false)) = self.open.iter().rev().find(|o| o.0 == t) {
                        self.report(diag(
                            LCode::JumpMisplaced,
                            stage.span,
                            format!(
                                "{} is reached on every trip, so its block would never end: \
                                 write it inside a guard arm — `(n > 1) -true-> {{ …; {}; }}`",
                                jump_spelling(t),
                                jump_spelling(t).trim_matches('`')
                            ),
                        ));
                    }
                }
                StageKind::Guard(arms) => {
                    self.every_arm(arms, stage.span);
                    for a in arms {
                        self.arm(&a.payload);
                    }
                }
                StageKind::Fanout { branches, .. } => {
                    for b in branches {
                        self.chain(b);
                    }
                }
                StageKind::SeqBlock(b) | StageKind::StmtBlock(b) => self.block(b),
                // A map / fold body is its own function (L1505 for a jump in it).
                StageKind::MapFold { .. } => {}
                _ => {}
            }
        }
    }

    /// L1409: a guard naming every case whose every arm reaches the arrow
    /// back to one block.
    fn every_arm(&mut self, arms: &[GuardArm], sp: SourceLoc) {
        use mapal_syntax::GuardDiscr as D;
        let has = |d: fn(&D) -> bool| arms.iter().any(|a| d(&a.discr));
        let total = has(|d| matches!(d, D::Default))
            || (has(|d| matches!(d, D::True)) && has(|d| matches!(d, D::False)));
        if !total || arms.is_empty() {
            return;
        }
        // Only where no arm stands between the block and this guard: under
        // an arm the block still ends when that arm is not taken.
        let Some(t) = self
            .open
            .iter()
            .rev()
            .filter(|o| !o.1)
            .map(|o| o.0)
            .find(|t| {
                arms.iter()
                    .all(|a| !accounted(self.source, &a.payload, t).is_empty())
            })
        else {
            return;
        };
        self.report(diag(
            LCode::RoutingGuardArms,
            sp,
            format!(
                "every arm of this guard reaches {}, so its block would never end: leave \
                 the arrow back out of the arm that ends the block",
                jump_spelling(t)
            ),
        ));
    }
}

/// The jumps an arm's control ends in: its trailing jump, through trailing
/// blocks run once, and through a trailing loop's exit arm (the loop ends
/// the arm: its exit continues where the arm goes).
fn follow(source: &str, p: &ArmPayload, out: &mut Vec<SourceLoc>) {
    if let Some((sp, _)) = trailing_jump(source, p) {
        out.push(sp);
        return;
    }
    let last = match p {
        ArmPayload::Chain(_) => return,
        ArmPayload::Block(b) => block_last(b),
    };
    let Last::Block(l) = last else {
        return;
    };
    if runs_once(source, l) {
        follow(source, &ArmPayload::Block(l.body.clone()), out);
    } else if let (Some((k, _)), Some(arms)) = (exit_arm(source, l), routing_arms(&l.body)) {
        follow(source, &arms[k].payload, out);
    }
}

/// The arms of a block's routing-position guard: the last stage of its last
/// chain.
pub(crate) fn routing_arms(b: &Block) -> Option<&[GuardArm]> {
    match block_last(b) {
        Last::Chain(c) => match c.stages.last().map(|s| &s.kind) {
            Some(StageKind::Guard(arms)) => Some(arms.as_slice()),
            _ => None,
        },
        _ => None,
    }
}

/// The jump an arm's payload ends in, directly (its span and label).
fn trailing_jump<'s>(source: &'s str, p: &ArmPayload) -> Option<(SourceLoc, &'s str)> {
    let last = match p {
        ArmPayload::Chain(c) => Last::Chain(c),
        ArmPayload::Block(b) => block_last(b),
    };
    let Last::Chain(c) = last else {
        return None;
    };
    match c.stages.last() {
        Some(st) if c.head.is_none() => match &st.kind {
            StageKind::LoopJump { label } => Some((st.span, jump_text(source, label))),
            _ => None,
        },
        _ => None,
    }
}

/// What the label walk meets.
#[derive(Clone, Copy)]
enum Event<'a, 's> {
    /// A labeled block or `loop` opens.
    Enter(&'a LoopStmt),
    /// A guard's arms (before the walk enters them).
    Guard,
    /// It closes.
    Leave,
    /// A jump to the label (`loop` for `-> loop`), the stage's span.
    Jump(&'s str, Option<Name>, SourceLoc),
    /// A headless `-> name;` (a jump that forgot its sigil?), the name's span.
    Bare(&'s str, SourceLoc),
    /// A map / fold body opens (its own function: no label reaches in).
    Body,
    BodyEnd,
}

#[derive(PartialEq, Eq)]
enum Walk {
    Go,
    /// Do not descend (an `Enter` / `Body` event).
    Skip,
    Stop,
}

fn walk_block<'a, 's>(
    source: &'s str,
    b: &'a Block,
    f: &mut dyn FnMut(Event<'a, 's>) -> Walk,
) -> bool {
    for item in &b.items {
        let go = match item {
            BlockItem::Stmt(s) => match &s.kind {
                StmtKind::Chain(c) => walk_chain(source, c, f),
                StmtKind::Bind(_) | StmtKind::Error => true,
                StmtKind::Loop(l) => match f(Event::Enter(l)) {
                    Walk::Stop => false,
                    Walk::Skip => true,
                    Walk::Go => {
                        let go = walk_block(source, &l.body, f);
                        go && f(Event::Leave) != Walk::Stop
                    }
                },
            },
            BlockItem::Arm(a) => walk_payload(source, &a.payload, f),
        };
        if !go {
            return false;
        }
    }
    match &b.tail {
        Some(t) => walk_chain(source, t, f),
        None => true,
    }
}

fn walk_payload<'a, 's>(
    source: &'s str,
    p: &'a ArmPayload,
    f: &mut dyn FnMut(Event<'a, 's>) -> Walk,
) -> bool {
    match p {
        ArmPayload::Chain(c) => walk_chain(source, c, f),
        ArmPayload::Block(b) => walk_block(source, b, f),
    }
}

fn walk_chain<'a, 's>(
    source: &'s str,
    c: &'a Chain,
    f: &mut dyn FnMut(Event<'a, 's>) -> Walk,
) -> bool {
    if c.head.is_none()
        && let [stage] = c.stages.as_slice()
        && let StageKind::Expr(e) = &stage.kind
        && let ExprKind::Var(n) = &e.kind
        && f(Event::Bare(name_text(source, *n), n.span)) == Walk::Stop
    {
        return false;
    }
    for stage in &c.stages {
        let go = match &stage.kind {
            StageKind::LoopJump { label } => {
                f(Event::Jump(jump_text(source, label), *label, stage.span)) != Walk::Stop
            }
            StageKind::Guard(arms) => match f(Event::Guard) {
                Walk::Stop => false,
                Walk::Skip => true,
                Walk::Go => arms.iter().all(|a| walk_payload(source, &a.payload, f)),
            },
            StageKind::Fanout { branches, .. } => branches.iter().all(|b| walk_chain(source, b, f)),
            StageKind::SeqBlock(b) | StageKind::StmtBlock(b) => walk_block(source, b, f),
            StageKind::MapFold { body, .. } => match f(Event::Body) {
                Walk::Stop => false,
                Walk::Skip => true,
                Walk::Go => walk_block(source, body, f) && f(Event::BodyEnd) != Walk::Stop,
            },
            _ => true,
        };
        if !go {
            return false;
        }
    }
    true
}
