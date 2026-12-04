//! The lower-stage diagnostic catalogue (DESIGN §4): the L1000–L1999 band of
//! the `L` code space (LD16). Diagnostics reuse [`mapal_syntax::Diagnostic`]
//! (pub fields, constructed directly); severity is always `Error` in v1, `fix`
//! is `None` (DESIGN §1). Message text is plain, no color (C3).
//!
//! Every L-code in DESIGN §4 has a `pub fn` constructor here, and `≥1` rejection
//! test exercises each (DESIGN §14.4) — except L1901, raised only by a builder
//! call escaping during emission (a lower bug by definition).

use mapal_syntax::{DiagCode, Diagnostic, Severity, SourceLoc};

/// The lower-stage L-codes (DESIGN §4). One variant per catalogue row; the
/// discriminant string is the stable machine code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LCode {
    UncleanTree,           // L1000
    NoMain,                // L1001
    MainShape,             // L1002
    DuplicateFn,           // L1003
    DuplicateType,         // L1004
    DuplicateField,        // L1005
    DuplicateParam,        // L1006
    RecursiveType,         // L1007
    RecursiveCall,         // L1008
    ReservedName,          // L1009
    EmptyType,             // L1010
    UnknownName,           // L1101
    UnknownType,           // L1102
    UnknownField,          // L1103
    AssignImmutable,       // L1104
    FunctionAsValue,       // L1105
    NamedParamApplication, // L1106
    ReadAfterLoop,         // L1107
    CaptureInBody,         // L1108
    TypeMismatch,          // L1201
    LiteralOutOfRange,     // L1202
    LiteralTypeConflict,   // L1203
    NotAProduct,           // L1204
    SlotOutOfRange,        // L1205
    StrOutsidePrint,       // L1206
    Unprintable,           // L1207
    EmptyArray,            // L1208
    TypeTooDeep,           // L1209
    HeadlessChain,         // L1301
    ExprStage,             // L1302
    RetMidChain,           // L1303
    JumpMisplaced,         // L1304
    FanoutNoValue,         // L1305
    IncompleteReturn,      // L1306
    EffectfulReturnShape,  // L1307
    GuardArmMissing,       // L1401
    GuardArmDuplicate,     // L1402
    GuardArmMixed,         // L1403
    GuardArmEffectful,     // L1404
    GuardRetInPhiArm,      // L1405
    GuardScrutineeType,    // L1406
    RoutingGuardShape,     // L1407
    // L1408 (an enclosing-`mut` assignment in an arm) is retired: the guard
    // merges the write (drift-map D8.2, 2026-12-04). The number is not reused.
    RoutingGuardArms,  // L1409
    GuardArmNoValue,   // L1410 (ADR-0053 D2)
    OneLineValue,      // L1411 (ADR-0053 D3)
    OneLineDefault,    // L1412 (ADR-0053 D3)
    GuardDoesNothing,  // L1413 (ADR-0053 D2)
    LoopNoExit,        // L1501
    LoopNoState,       // L1502
    LoopGuardShape,    // L1503
    NestedLoopShape,   // L1504
    LabelUnknown,      // L1505
    LabelShadow,       // L1506
    BlockArity,        // L1601
    MapNonArray,       // L1602
    FoldShape,         // L1603
    BodyNoValue,       // L1604
    BodyEffectful,     // L1605
    ZipNonTuple,       // L1606
    ZipNonArray,       // L1607
    ZipSizeMismatch,   // L1608
    EnumerateNonArray, // L1609
    EnumerateOverflow, // L1610
    SeqNoValue,        // L1611
    IotaArgs,          // L1612
    FillArgs,          // L1613
    InvalidWiden,      // L1614
    InvalidExp,        // L1615 (every math builtin: exp, sqrt, sin, cos)
    InvalidNarrow,     // L1616
    ReadAnnotation,    // L1617
    ReadSource,        // L1618
    // ADR-0047: size-generic functions (the L17xx band).
    UnknownSize,     // L1701
    DuplicateSize,   // L1702
    SizeRebound,     // L1703
    SizeConflict,    // L1704
    SizeNotIntegral, // L1705
    SizeUnbound,     // L1706
    SizeOutOfRange,  // L1707
    // ADR-0051: format generics (the L17xx band continued).
    FormatUndetermined, // L1708
    FormatConflict,     // L1709
    FormatKind,         // L1710
    UnknownKind,        // L1711
    GenericArgs,        // L1712
    RemovedConversion,  // L1713
    // ADR-0048: top-level bindings, compile-time evaluation, `_` and
    // size-generic types (the L18xx band).
    TopMutable,    // L1801
    TopNameReused, // L1802
    TopStage,      // L1803
    TopDuplicate,  // L1804
    TopNoBinding,  // L1805
    TopEffect,     // L1806
    TopCycle,      // L1807
    NotComputable, // L1808
    TypeSizes,     // L1809
    Internal,      // L1901
}

impl LCode {
    /// The stable machine code string (e.g. `"L1306"`).
    pub fn code(self) -> &'static str {
        match self {
            LCode::UncleanTree => "L1000",
            LCode::NoMain => "L1001",
            LCode::MainShape => "L1002",
            LCode::DuplicateFn => "L1003",
            LCode::DuplicateType => "L1004",
            LCode::DuplicateField => "L1005",
            LCode::DuplicateParam => "L1006",
            LCode::RecursiveType => "L1007",
            LCode::RecursiveCall => "L1008",
            LCode::ReservedName => "L1009",
            LCode::EmptyType => "L1010",
            LCode::UnknownName => "L1101",
            LCode::UnknownType => "L1102",
            LCode::UnknownField => "L1103",
            LCode::AssignImmutable => "L1104",
            LCode::FunctionAsValue => "L1105",
            LCode::NamedParamApplication => "L1106",
            LCode::ReadAfterLoop => "L1107",
            LCode::CaptureInBody => "L1108",
            LCode::TypeMismatch => "L1201",
            LCode::LiteralOutOfRange => "L1202",
            LCode::LiteralTypeConflict => "L1203",
            LCode::NotAProduct => "L1204",
            LCode::SlotOutOfRange => "L1205",
            LCode::StrOutsidePrint => "L1206",
            LCode::Unprintable => "L1207",
            LCode::EmptyArray => "L1208",
            LCode::TypeTooDeep => "L1209",
            LCode::HeadlessChain => "L1301",
            LCode::ExprStage => "L1302",
            LCode::RetMidChain => "L1303",
            LCode::JumpMisplaced => "L1304",
            LCode::FanoutNoValue => "L1305",
            LCode::IncompleteReturn => "L1306",
            LCode::EffectfulReturnShape => "L1307",
            LCode::GuardArmMissing => "L1401",
            LCode::GuardArmDuplicate => "L1402",
            LCode::GuardArmMixed => "L1403",
            LCode::GuardArmEffectful => "L1404",
            LCode::GuardRetInPhiArm => "L1405",
            LCode::GuardScrutineeType => "L1406",
            LCode::RoutingGuardShape => "L1407",
            LCode::RoutingGuardArms => "L1409",
            LCode::GuardArmNoValue => "L1410",
            LCode::OneLineValue => "L1411",
            LCode::OneLineDefault => "L1412",
            LCode::GuardDoesNothing => "L1413",
            LCode::LoopNoExit => "L1501",
            LCode::LoopNoState => "L1502",
            LCode::LoopGuardShape => "L1503",
            LCode::NestedLoopShape => "L1504",
            LCode::LabelUnknown => "L1505",
            LCode::LabelShadow => "L1506",
            LCode::BlockArity => "L1601",
            LCode::MapNonArray => "L1602",
            LCode::FoldShape => "L1603",
            LCode::BodyNoValue => "L1604",
            LCode::BodyEffectful => "L1605",
            LCode::ZipNonTuple => "L1606",
            LCode::ZipNonArray => "L1607",
            LCode::ZipSizeMismatch => "L1608",
            LCode::EnumerateNonArray => "L1609",
            LCode::EnumerateOverflow => "L1610",
            LCode::SeqNoValue => "L1611",
            LCode::IotaArgs => "L1612",
            LCode::FillArgs => "L1613",
            LCode::InvalidWiden => "L1614",
            LCode::InvalidExp => "L1615",
            LCode::InvalidNarrow => "L1616",
            LCode::ReadAnnotation => "L1617",
            LCode::ReadSource => "L1618",
            LCode::UnknownSize => "L1701",
            LCode::DuplicateSize => "L1702",
            LCode::SizeRebound => "L1703",
            LCode::SizeConflict => "L1704",
            LCode::SizeNotIntegral => "L1705",
            LCode::SizeUnbound => "L1706",
            LCode::SizeOutOfRange => "L1707",
            LCode::FormatUndetermined => "L1708",
            LCode::FormatConflict => "L1709",
            LCode::FormatKind => "L1710",
            LCode::UnknownKind => "L1711",
            LCode::GenericArgs => "L1712",
            LCode::RemovedConversion => "L1713",
            LCode::TopMutable => "L1801",
            LCode::TopNameReused => "L1802",
            LCode::TopStage => "L1803",
            LCode::TopDuplicate => "L1804",
            LCode::TopNoBinding => "L1805",
            LCode::TopEffect => "L1806",
            LCode::TopCycle => "L1807",
            LCode::NotComputable => "L1808",
            LCode::TypeSizes => "L1809",
            LCode::Internal => "L1901",
        }
    }
}

/// Build a lower diagnostic at `span` with `message` and the given L-code. The
/// `&'static str` returned by [`LCode::code`] is exactly what [`DiagCode`]
/// wants.
pub fn diag(code: LCode, span: SourceLoc, message: impl Into<String>) -> Diagnostic {
    Diagnostic {
        code: DiagCode(code.code()),
        severity: Severity::Error,
        span,
        message: message.into(),
        fix: None,
    }
}
