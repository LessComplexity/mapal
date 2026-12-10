//! ADR-0055 D2's five laws as checked properties: generated flows x generated
//! machines (`tests/gen/mod.rs`), the crate's `place`, the literal execution
//! of a map and the meaning-keeping rewrites (all test instruments under
//! `tests/laws/`; nothing there is a cost model or a rule of the compiler).

#[path = "laws/capacity.rs"]
mod capacity;
#[path = "laws/common.rs"]
mod common;
#[path = "laws/composition.rs"]
mod composition;
#[path = "laws/d53.rs"]
mod d53;
#[path = "laws/ends.rs"]
mod ends;
#[path = "laws/exec.rs"]
mod exec;
#[path = "laws/flows.rs"]
mod flows;
mod r#gen;
#[path = "laws/hand.rs"]
mod hand;
#[path = "laws/independence.rs"]
mod independence;
#[path = "laws/naturality.rs"]
mod naturality;
#[path = "laws/paths.rs"]
mod paths;
#[path = "laws/rewrite.rs"]
mod rewrite;
#[path = "laws/soundness.rs"]
mod soundness;
#[path = "toy/mod.rs"]
mod toy;
#[path = "laws/zero.rs"]
mod zero;
