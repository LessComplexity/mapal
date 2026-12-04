//! ADR-0053 D3: the one-line guard's own rules, said before anything else
//! meets the stage — a one-line guard (`s -3-> { … }`, its chained arrows
//! included) is a statement guard: never a value.
//!
//! - **L1412**: `e -_-> { … }` always runs — write the block without the guard.
//! - An arm may hold the arrow back (`-> loop`, `-> :label`; drift-map D8.4):
//!   the block has another trip when the arm runs, and ends when it does not
//!   (L1409 no longer names a one-line guard).
//! - **L1411**: a chain that goes on after it (`s -3-> { … } -> r;`). A one-line
//!   guard ending a chain whose value is read is the same code, said where
//!   emission decides the value is needed (`emit/chains.rs`).

use mapal_syntax::{
    ArmPayload, Block, BlockItem, Chain, Diagnostic, FnDecl, GuardDiscr, StageKind, StmtKind,
};

use crate::diag::{LCode, diag};

/// The fix-it every L1411 names: a guard whose value flows on needs every
/// case, in the block form.
pub(crate) const VALUE_FIX: &str = "a one-line guard gives no value: for a value write every case in a block — \
     `s -> { -3-> 7; -_-> 0; } -> r;`";

/// Report the one-line guards' L1412 / L1411 in `fd`.
pub(crate) fn check(source: &str, fd: &FnDecl, diags: &mut Vec<Diagnostic>) {
    block(source, &fd.body, diags);
}

fn block(source: &str, b: &Block, diags: &mut Vec<Diagnostic>) {
    for item in &b.items {
        match item {
            BlockItem::Stmt(s) => match &s.kind {
                StmtKind::Chain(c) => chain(source, c, diags),
                StmtKind::Loop(l) => block(source, &l.body, diags),
                StmtKind::Bind(_) | StmtKind::Error => {}
            },
            BlockItem::Arm(a) => payload(source, &a.payload, diags),
        }
    }
    if let Some(t) = &b.tail {
        chain(source, t, diags);
    }
}

fn payload(source: &str, p: &ArmPayload, diags: &mut Vec<Diagnostic>) {
    match p {
        ArmPayload::Chain(c) => chain(source, c, diags),
        ArmPayload::Block(b) => block(source, b, diags),
    }
}

fn chain(source: &str, c: &Chain, diags: &mut Vec<Diagnostic>) {
    let n = c.stages.len();
    for (i, stage) in c.stages.iter().enumerate() {
        if stage.is_one_line_guard()
            && let StageKind::Guard(arms) = &stage.kind
        {
            if arms[0].discr == GuardDiscr::Default {
                diags.push(diag(
                    LCode::OneLineDefault,
                    arms[0].discr_span,
                    "`-_->` alone always runs: write the block without the guard",
                ));
            }
            // An arrow back written straight after the guard's `}` reads as
            // chained onto it: `labels::check_routing` says so (L1304: end
            // the guard with `;`).
            if i + 1 < n && !matches!(c.stages[i + 1].kind, StageKind::LoopJump { .. }) {
                diags.push(diag(LCode::OneLineValue, c.stages[i + 1].span, VALUE_FIX));
            }
        }
        match &stage.kind {
            StageKind::Guard(arms) => {
                for a in arms {
                    payload(source, &a.payload, diags);
                }
            }
            StageKind::Fanout { branches, .. } => {
                for b in branches {
                    chain(source, b, diags);
                }
            }
            StageKind::MapFold { body, .. }
            | StageKind::SeqBlock(body)
            | StageKind::StmtBlock(body) => block(source, body, diags),
            _ => {}
        }
    }
}
