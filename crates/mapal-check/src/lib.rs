//! `mapal-check`: the completion of the pipeline's partial functor
//! (DESIGN `docs/components/check/DESIGN.md`; ADR-0003). Consumes the sealed,
//! `validate()`-clean [`mapal_ir::CategoryIr`] **plus** the
//! [`mapal_syntax::Program`] tree and emits structured diagnostics only,
//! discharging exactly the obligations interp assumes (interp §9, IN3):
//!
//! - **Pass 1 — Return exclusivity** (T0101, `exclusivity`): at most one
//!   full-value writer per Return (§3), so interp's "takes the writer that
//!   fires" is vacuous-safe.
//! - **Pass 2 — E2 effect legality** (T0201, `effects`): no effectful morphism
//!   inside a parallel-fanout branch (§4), the node-kind-keyed walk (`Fanout`
//!   opens the illegal context; `SeqBlock` recurses sticky — ADR-0019).
//! - **Pass 3 — unused values in guard arms** (L1414, a warning: ADR-0053,
//!   `unused_arm`): a named value written in an arm that nothing reads. It
//!   runs only when its arm is taken; the program is accepted.
//!
//! Determinism is sacred (C-check-5): no `HashMap` anywhere; exclusivity
//! findings in `funcs()` insertion order, then effect findings in tree walk
//! order. Two runs on equal inputs yield an identical `Vec<Diagnostic>`.

mod diag;
mod effects;
mod exclusivity;
mod unused_arm;

// `diag` (TCode + the diag constructor) stays crate-private, mirroring
// mapal-lower (only `pub fn lower` is exported; LCode/diag are internal). The
// passes reach it via `crate::diag::...`; nothing external consumes it.

use mapal_ir::{CategoryIr, validate};
use mapal_syntax::{Diagnostic, Program};

/// Check a sealed, `validate()`-clean program (DESIGN §1).
///
/// No error = accept: an `Error` diagnostic (a T-code) rejects, a `Warning`
/// (L1414) is reported and accepted; `fix: None`.
///
/// `source`, `program`, and `ir` must be the same source's `parse`/`lower`
/// (the standard `parse → lower → check` pipeline). Mismatched inputs are a
/// caller bug (debug-territory).
///
/// Boundary (CK2): `debug_assert!(validate(ir).is_empty())` — a dirty sealed
/// graph is unconstructible through the public builder, so there is no
/// release-mode re-validation and no T-code for dirty input.
pub fn check(source: &str, program: &Program, ir: &CategoryIr) -> Vec<Diagnostic> {
    debug_assert!(
        validate(ir).is_empty(),
        "check's precondition is a validate-clean graph (CK2): {:?}",
        validate(ir)
    );

    let mut out = Vec::new();
    // Exclusivity findings first (funcs() insertion order), then effects
    // findings (tree walk order) — the C-check-5 determinism order.
    exclusivity::check(ir, &mut out);
    effects::check(source, program, ir, &mut out);
    unused_arm::check(ir, &mut out);
    out
}
