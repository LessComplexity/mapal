//! L1414 — an unused value in a guard arm (ADR-0053 D5; the user's decision of
//! 2026-12-04: a **warning**, not an error). Arm membership is lexical: the
//! line runs when, and only when, its arm is taken, like every line of the
//! arm (`mapal_ir::CategoryIr::arm_lines`, the arm stamp); the warning says
//! its value is never read. Reported once per unused binding: a named value
//! written in an arm that nothing reads (a value read only by other unused
//! lines is reported at the last of them).

use mapal_ir::CategoryIr;
use mapal_syntax::{Diagnostic, SourceLoc};

use crate::diag::warn_unused_in_arm;

/// Append one L1414 warning per unused named value written in a guard arm.
pub(crate) fn check(ir: &CategoryIr, out: &mut Vec<Diagnostic>) {
    for (f, _) in ir.funcs() {
        let mut found: Vec<(u32, u32, String)> = Vec::new();
        for (_, lines) in ir.arm_lines(f).iter() {
            for &m in lines.dead.iter().flatten() {
                let Some(t) = ir.morphism(m).map(|x| x.target) else {
                    continue;
                };
                let Some(obj) = ir.object(t) else {
                    continue;
                };
                let Some(name) = obj.name.as_deref() else {
                    continue;
                };
                if !ir.out_edges(t).is_empty() || name.starts_with('_') {
                    continue;
                }
                found.push((obj.loc.start, obj.loc.end, name.to_string()));
            }
        }
        // A line of a nested arm is a line of every arm around it: once each.
        found.sort();
        found.dedup();
        for (start, end, name) in found {
            out.push(warn_unused_in_arm(SourceLoc::new(start, end), &name));
        }
    }
}
