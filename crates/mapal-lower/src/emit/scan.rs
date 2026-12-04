//! Syntactic scans over blocks and chains: Phi-arm contents, loop assigns, effects, routing guards.

use super::*;

/// What a Phi-arm scan found (for the L1404 / L1405 checks). ADR-0053
/// step 3: whether an arm acts is decided by its token, not by this scan;
/// `effect_span` (loops in the arm included) only places L1404's message.
/// What an arm writes to the `mut`s around it is read off its scope
/// (`effect_guards.rs`, drift-map D8.2), and the arrow back in it is a
/// statement (D8.4): neither is scanned for.
#[derive(Default)]
pub(super) struct PhiArmScan {
    pub(super) ret_span: Option<syn::SourceLoc>,
    pub(super) effect_span: Option<syn::SourceLoc>,
    /// An effect in a parallel fanout branch inside the arm (ADR-0003:
    /// effects never fan out; L1404 at lowering, T0201 at check).
    pub(super) fanout_effect_span: Option<syn::SourceLoc>,
}

pub(super) fn scan_phi_arm(
    source: &str,
    fn_sigs: &BTreeMap<String, FnSig>,
    payload: &ArmPayload,
) -> PhiArmScan {
    let mut scan = PhiArmScan::default();
    match payload {
        ArmPayload::Chain(c) => scan_chain(source, fn_sigs, c, &mut scan),
        ArmPayload::Block(b) => scan_block(source, fn_sigs, b, &mut scan),
    }
    scan
}

pub(super) fn scan_block(
    source: &str,
    fn_sigs: &BTreeMap<String, FnSig>,
    block: &Block,
    scan: &mut PhiArmScan,
) {
    for item in &block.items {
        if let BlockItem::Stmt(s) = item {
            scan_stmt(source, fn_sigs, s, scan);
        }
    }
    if let Some(t) = &block.tail {
        scan_chain(source, fn_sigs, t, scan);
    }
}

pub(super) fn scan_stmt(
    source: &str,
    fn_sigs: &BTreeMap<String, FnSig>,
    stmt: &Stmt,
    scan: &mut PhiArmScan,
) {
    match &stmt.kind {
        StmtKind::Chain(c) => scan_chain(source, fn_sigs, c, scan),
        StmtKind::Bind(_) => {}
        // A labeled block no arrow names runs once, in place (ADR-0012): its
        // steps are the arm's own. ADR-0053 step 3: a loop in the arm is the
        // arm's too — a `-> ret` in its exit arm returns from the arm
        // (L1405), and its effects are the arm's (L1404's span).
        StmtKind::Loop(l) => scan_block(source, fn_sigs, &l.body, scan),
        StmtKind::Error => {}
    }
}

pub(super) fn scan_chain(
    source: &str,
    fn_sigs: &BTreeMap<String, FnSig>,
    chain: &Chain,
    scan: &mut PhiArmScan,
) {
    for stage in &chain.stages {
        match &stage.kind {
            StageKind::Ret { .. } if scan.ret_span.is_none() => {
                scan.ret_span = Some(stage.span);
            }
            StageKind::Expr(e) => {
                if let ExprKind::Var(n) = &e.kind {
                    let text = name_text(source, *n);
                    // A bare-name stage that resolves to `print`/`time` or to
                    // a user-defined effectful fn is an effect in a Phi arm
                    // (L1404; tokens cannot pass a Phi). Mirror typing.rs's
                    // L1605 check.
                    let effectful = crate::is_print_builtin(text)
                        || crate::is_time_builtin(text)
                        || crate::is_read_builtin(text)
                        || fn_sigs.get(text).map(|s| s.effectful).unwrap_or(false);
                    if effectful && scan.effect_span.is_none() {
                        scan.effect_span = Some(stage.span);
                    }
                }
            }
            StageKind::Guard(arms) => {
                for arm in arms {
                    match &arm.payload {
                        ArmPayload::Chain(c) => scan_chain(source, fn_sigs, c, scan),
                        ArmPayload::Block(b) => scan_block(source, fn_sigs, b, scan),
                    }
                }
            }
            // Fanout branches and seq bodies lower in the enclosing scope (pin b /
            // LD8), so an effect / `-> ret` inside one is still an effect / ret
            // in the Phi arm — exactly the hazard L1404 / L1405 exist to catch.
            // Descend into both, matching `effect_chain` (ADR-0019 §8.10).
            StageKind::Fanout { branches, .. } => {
                for b in branches {
                    let mut inner = PhiArmScan::default();
                    scan_chain(source, fn_sigs, b, &mut inner);
                    scan.fanout_effect_span = scan
                        .fanout_effect_span
                        .or(inner.fanout_effect_span)
                        .or(inner.effect_span);
                    scan.ret_span = scan.ret_span.or(inner.ret_span);
                    scan.effect_span = scan.effect_span.or(inner.effect_span);
                }
            }
            StageKind::SeqBlock(body) => scan_block(source, fn_sigs, body, scan),
            _ => {}
        }
    }
}

/// How an exit arm terminates.
pub(super) enum ExitTerminal {
    Ret,
    Bind(String, bool),
    BareValue,
}

/// Whether block `l`, nested in a loop, stays in that loop's function: the
/// one nested shape of before — a loop whose leaving arm returns (`-> ret`).
/// Every other nested loop stands as a function of its own, called where it
/// is written (one canonical loop a function; `labeled.rs`).
pub(super) fn nested_inline(source: &str, l: &syn::LoopStmt) -> bool {
    let (Some(r), Some(arms)) = (
        crate::labels::routing(source, l),
        crate::labels::routing_arms(&l.body),
    ) else {
        return false;
    };
    r.exit
        .is_some_and(|k| exit_payload_is_ret(&arms[k].payload))
}

/// **The names loop `l` assigns**, in source order (the caller keeps the
/// ones that resolve to a `mut` around the loop): every bare-name stage and
/// indexed bind in its body — through blocks run once and through the nested
/// loops that stand as their own functions (their calls hand the names they
/// assign back to this loop) — and the flag of each enclosing block an arrow
/// back in it names ([`crate::labels::flag_name`]; an arrow to `l` itself, or
/// to a block nested in it, is that block's own). A loop in `l`'s leaving arm
/// runs after `l`, in sequence: what it assigns is its own.
pub(super) fn loop_assigns(source: &str, l: &syn::LoopStmt, out: &mut Vec<String>) {
    let leave = crate::labels::routing(source, l)
        .and_then(|r| r.exit)
        .and_then(|k| crate::labels::routing_arms(&l.body).map(|arms| &arms[k] as *const GuardArm));
    let mut c = Assigns {
        source,
        own: vec![crate::labels::label_text(source, l)],
        leave,
        after: false,
        out,
    };
    c.block(&l.body);
}

struct Assigns<'a, 'o> {
    source: &'a str,
    /// The labels of `l` and of the nested blocks open at the walk's point.
    own: Vec<&'a str>,
    /// `l`'s leaving arm.
    leave: Option<*const GuardArm>,
    /// Inside the leaving arm: nested loops are not entered.
    after: bool,
    out: &'o mut Vec<String>,
}

impl<'a> Assigns<'a, '_> {
    fn block(&mut self, block: &'a Block) {
        for item in &block.items {
            match item {
                BlockItem::Stmt(s) => self.stmt(s),
                BlockItem::Arm(a) => self.payload(&a.payload),
            }
        }
        if let Some(t) = &block.tail {
            self.chain(t);
        }
    }

    fn stmt(&mut self, stmt: &'a Stmt) {
        match &stmt.kind {
            StmtKind::Chain(c) => self.chain(c),
            // An *indexed* bind `c[i] <- v` (ADR-0021 §2 wiring b) rebinds `c`
            // — a mut array written in a loop body joins the carried set (else
            // it is dropped from the merge and the loop miscompiles). A plain
            // bind is a fresh local, not an assignment to an enclosing name.
            StmtKind::Bind(b) if b.index.is_some() => {
                self.out.push(name_text(self.source, b.name).to_string());
            }
            StmtKind::Bind(_) => {}
            StmtKind::Loop(l) => {
                let enter = match crate::labels::shape(self.source, l) {
                    crate::labels::Shape::Once | crate::labels::Shape::Outlined => true,
                    // A loop that keeps its own function's place (its exit
                    // returns), or one run after this loop: its own.
                    crate::labels::Shape::Loop => !self.after && !nested_inline(self.source, l),
                };
                if enter {
                    self.own.push(crate::labels::label_text(self.source, l));
                    self.block(&l.body);
                    self.own.pop();
                }
            }
            StmtKind::Error => {}
        }
    }

    fn payload(&mut self, p: &'a ArmPayload) {
        match p {
            ArmPayload::Chain(c) => self.chain(c),
            ArmPayload::Block(b) => self.block(b),
        }
    }

    fn chain(&mut self, chain: &'a Chain) {
        for stage in &chain.stages {
            match &stage.kind {
                StageKind::Expr(e) => {
                    if let ExprKind::Var(n) = &e.kind {
                        self.out.push(name_text(self.source, *n).to_string());
                    }
                }
                // The arrow back to a block around `l` writes that block's
                // "another trip" flag (drift-map D8.4).
                StageKind::LoopJump { label } => {
                    let t = crate::labels::jump_text(self.source, label);
                    if !self.own.contains(&t) {
                        self.out.push(crate::labels::flag_name(t));
                    }
                }
                StageKind::Guard(arms) => {
                    for arm in arms {
                        let was = self.after;
                        self.after |= self.leave == Some(arm as *const GuardArm);
                        self.payload(&arm.payload);
                        self.after = was;
                    }
                }
                // Fanout branches and seq bodies lower in the enclosing scope
                // (pin b / LD8), so a rebind of an enclosing loop `mut` inside
                // one is a loop-carried assignment — it MUST reach the
                // carried-set discovery, else the state is dropped and the
                // loop miscompiles. Descend into both, matching
                // `effect_chain` (ADR-0019 §8.10).
                StageKind::Fanout { branches, .. } => {
                    for b in branches {
                        self.chain(b);
                    }
                }
                StageKind::SeqBlock(body) => self.block(body),
                _ => {}
            }
        }
    }
}

/// Whether a loop body contains a direct `print` (the loop then carries a token).
/// Whether a loop body carries an effect (ATK-02): a direct `print`, **or** a
/// bare-name stage resolving (past locals) to an effectful fn. Uses the same
/// predicate as typing's `body_effect_span` (§6.1) so the loop-body effect
/// detector and the L1605 detector agree — otherwise an effectful call hoists
/// out of the loop cycle (token absent from `U`).
pub(super) fn loop_body_has_effect(
    source: &str,
    block: &Block,
    fn_sigs: &BTreeMap<String, FnSig>,
) -> bool {
    let mut found = false;
    effect_block(source, block, fn_sigs, &mut found);
    found
}

pub(super) fn effect_block(
    source: &str,
    block: &Block,
    fn_sigs: &BTreeMap<String, FnSig>,
    found: &mut bool,
) {
    for item in &block.items {
        match item {
            BlockItem::Stmt(s) => effect_stmt(source, s, fn_sigs, found),
            BlockItem::Arm(a) => effect_payload(source, &a.payload, fn_sigs, found),
        }
    }
    if let Some(t) = &block.tail {
        effect_chain(source, t, fn_sigs, found);
    }
}

pub(super) fn effect_stmt(
    source: &str,
    stmt: &Stmt,
    fn_sigs: &BTreeMap<String, FnSig>,
    found: &mut bool,
) {
    match &stmt.kind {
        StmtKind::Chain(c) => effect_chain(source, c, fn_sigs, found),
        StmtKind::Loop(l) => effect_block(source, &l.body, fn_sigs, found),
        _ => {}
    }
}

pub(super) fn effect_payload(
    source: &str,
    p: &ArmPayload,
    fn_sigs: &BTreeMap<String, FnSig>,
    found: &mut bool,
) {
    match p {
        ArmPayload::Chain(c) => effect_chain(source, c, fn_sigs, found),
        ArmPayload::Block(b) => effect_block(source, b, fn_sigs, found),
    }
}

pub(super) fn effect_chain(
    source: &str,
    chain: &Chain,
    fn_sigs: &BTreeMap<String, FnSig>,
    found: &mut bool,
) {
    for stage in &chain.stages {
        match &stage.kind {
            StageKind::Expr(e) => {
                if let ExprKind::Var(n) = &e.kind {
                    let text = name_text(source, *n);
                    let effectful = fn_sigs.get(text).map(|s| s.effectful).unwrap_or(false);
                    if crate::is_print_builtin(text)
                        || crate::is_time_builtin(text)
                        || crate::is_read_builtin(text)
                        || effectful
                    {
                        *found = true;
                    }
                }
            }
            StageKind::Guard(arms) => {
                for arm in arms {
                    effect_payload(source, &arm.payload, fn_sigs, found);
                }
            }
            StageKind::Fanout { branches, .. } => {
                for b in branches {
                    effect_chain(source, b, fn_sigs, found);
                }
            }
            StageKind::SeqBlock(body) => effect_block(source, body, fn_sigs, found),
            _ => {}
        }
    }
}

/// A routing guard's arms by [`crate::labels::routing`]: the arm that
/// continues the loop and the pole it stands for, and the arm that leaves
/// (none in the one-arm form: the loop leaves when the arm is not taken).
pub(super) fn classify_routing(
    arms: &[GuardArm],
    r: crate::labels::Routing,
    sp: syn::SourceLoc,
) -> ER<(&GuardArm, bool, Option<&GuardArm>)> {
    let pole = |a: &GuardArm| match a.discr {
        GuardDiscr::True => Some(true),
        GuardDiscr::False => Some(false),
        _ => None,
    };
    let jump = &arms[r.jump];
    let exit = r.exit.map(|k| &arms[k]);
    let jp = pole(jump)
        .or_else(|| exit.and_then(pole).map(|e| !e))
        .ok_or_else(|| {
            diag(
                LCode::RoutingGuardArms,
                sp,
                "routing guard with no concrete poles",
            )
        })?;
    Ok((jump, jp, exit))
}

/// Whether an expression produces a fresh value via a primitive that can take a
/// `Dest` (so `<expr> -> ret` can write Return directly; pin 2). A bare
/// `Var`/literal is a pre-existing wire (uses `output()` for `-> ret`); a
/// negative-literal fold is a fresh Constant and still uses `output()` (it has
/// no producing primitive to redirect), so it is NOT value-producing here.
pub(super) fn expr_is_value_producing(kind: &ExprKind) -> bool {
    match kind {
        ExprKind::Binary { .. }
        | ExprKind::Member { .. }
        | ExprKind::Index { .. }
        | ExprKind::Tuple(_)
        | ExprKind::Array(_)
        | ExprKind::Struct { .. } => true,
        ExprKind::Unary { op, operand, .. } => {
            // A folded negative literal is a Constant (pre-existing); a real
            // unop is value-producing.
            !matches!(
                (op, &operand.kind),
                (UnOp::Neg, ExprKind::Int(_)) | (UnOp::Neg, ExprKind::Float)
            )
        }
        _ => false,
    }
}

/// Whether a chain's final stage is a `-> ret` marker.
pub(super) fn chain_ends_in_ret(chain: &Chain) -> bool {
    matches!(
        chain.stages.last().map(|s| &s.kind),
        Some(StageKind::Ret { .. })
    )
}

/// Whether an exit-arm payload terminates in `-> ret` (for the L1504 nested
/// inner-exit-via-ret check). For a `;`-terminated Block (`tail: None`) the
/// terminal is the LAST chain item (LD21: statement-vs-tail identical; ATK-11).
pub(super) fn exit_payload_is_ret(payload: &ArmPayload) -> bool {
    let chain: Option<&Chain> = match payload {
        ArmPayload::Chain(c) => Some(c),
        ArmPayload::Block(b) => match b.tail.as_ref() {
            Some(t) => Some(t),
            None => b.items.iter().rev().find_map(|it| match it {
                BlockItem::Stmt(s) => match &s.kind {
                    StmtKind::Chain(c) => Some(c),
                    _ => None,
                },
                _ => None,
            }),
        },
    };
    match chain {
        Some(c) => matches!(
            c.stages.last().map(|s| &s.kind),
            Some(StageKind::Ret { .. })
        ),
        None => false,
    }
}

/// The first `ret.k` slot a loop exit arm block writes as a statement, if any
/// ([`Emitter::slot_exit_value`]).
/// The slot a `… -> ret.k` chain writes.
pub(super) fn ret_slot_of(c: &Chain) -> Option<u64> {
    match c.stages.last().map(|st| &st.kind) {
        Some(StageKind::Ret { proj: Some((k, _)) }) => Some(*k),
        _ => None,
    }
}

pub(super) fn slot_exit(b: &Block) -> Option<u64> {
    b.items.iter().find_map(|item| match item {
        BlockItem::Stmt(s) => match &s.kind {
            StmtKind::Chain(c) => match c.stages.last().map(|st| &st.kind) {
                Some(StageKind::Ret { proj: Some((k, _)) }) => Some(*k),
                _ => None,
            },
            _ => None,
        },
        _ => None,
    })
}
