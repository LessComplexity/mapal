//! The check-stage diagnostic catalogue (DESIGN §2): the `T####` code space
//! (reserved in mapal-syntax diag.rs). Diagnostics reuse
//! [`mapal_syntax::Diagnostic`] (pub fields, constructed directly); severity is
//! `Error` for every T-code, `fix` is `None` (DESIGN §1). Mirror of lower's
//! `diag.rs` in style. One warning lives here too: L1414 (ADR-0053), an unused
//! value in a guard arm — it reads the lowered graph's arm stamp, which the
//! lowering's error-only result cannot carry back.
//!
//! Every T-code in DESIGN §2 has a `pub fn` constructor here (via [`diag`]) and
//! `≥1` rejection test exercises each (DESIGN §2 / §7).

use mapal_syntax::{DiagCode, Diagnostic, Severity, SourceLoc};

/// The check-stage T-codes (DESIGN §2). One variant per catalogue row; the
/// discriminant string is the stable machine code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TCode {
    MultipleReturnWriters, // T0101
    EffectInFanout,        // T0201
}

impl TCode {
    /// The stable machine code string (e.g. `"T0101"`).
    pub fn code(self) -> &'static str {
        match self {
            TCode::MultipleReturnWriters => "T0101",
            TCode::EffectInFanout => "T0201",
        }
    }
}

/// L1414 (ADR-0053 D5, a warning since the user's decision of 2026-12-04):
/// `name`, written in a guard arm, is never read. The line still runs when
/// its arm is taken (arm membership is lexical), and only then.
pub fn warn_unused_in_arm(span: SourceLoc, name: &str) -> Diagnostic {
    Diagnostic {
        code: DiagCode("L1414"),
        severity: Severity::Warning,
        span,
        message: format!(
            "`{name}` is never used: it is computed whenever its arm is taken (and only then); \
             use it or delete it"
        ),
        fix: None,
    }
}

/// Build a check diagnostic at `span` with `message` and the given T-code. The
/// `&'static str` returned by [`TCode::code`] is exactly what [`DiagCode`]
/// wants.
pub fn diag(code: TCode, span: SourceLoc, message: impl Into<String>) -> Diagnostic {
    Diagnostic {
        code: DiagCode(code.code()),
        severity: Severity::Error,
        span,
        message: message.into(),
        fix: None,
    }
}
