//! I9s's string-equality pair: the `(Str, Str)` product is admitted only as
//! what `Eq` / `Neq` reads. The builder makes it inside `binop` alone, so a
//! pair no comparison reads is never built; this corrupts a sealed graph (the
//! in-crate privilege noted in `graph.rs`) to check the shared predicate
//! rejects it — a rewrite that drops the comparison must drop the pair.

use super::{str_admitted, validate};
use crate::builder::{Dest, IrBuilder};
use crate::graph::{FuncKind, Operation};
use crate::loc::SourceLoc;
use crate::ty::{Ty, Value};

const L: SourceLoc = SourceLoc { start: 0, end: 0 };

#[test]
fn a_string_pair_is_admitted_only_while_compared() {
    let mut b = IrBuilder::new();
    let f = b
        .declare(FuncKind::Named, "main", Ty::Unit, Ty::Bool, L)
        .unwrap();
    {
        let mut fb = b.build_fn(f).unwrap();
        let x = fb.constant(Value::Str("a".into()), L).unwrap();
        let y = fb.constant(Value::Str("b".into()), L).unwrap();
        fb.binop(Operation::Eq, x, y, Dest::Ret { slot: None }, L)
            .unwrap();
        fb.finish().unwrap();
    }
    let mut ir = b.seal(f).unwrap();
    assert!(validate(&ir).is_empty());
    let pair = ir
        .objects()
        .find(|(_, o)| o.ty == Ty::Tuple(vec![Ty::Str, Ty::Str]))
        .map(|(id, _)| id)
        .expect("the compared pair");
    assert!(str_admitted(&ir, pair));
    // No reader left: a dangling string pair.
    ir.out_edges.insert(pair, Vec::new());
    assert!(!str_admitted(&ir, pair));
}
