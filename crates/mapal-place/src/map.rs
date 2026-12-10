//! **The map of a dataflow onto the machine graph** (ADR-0055 D2) and its laws.
//!
//! A [`Flow`] is the dataflow as the map reads it: values (bytes) and
//! operations. A [`Map`] gives each operation an executor instance and an
//! interval, each value its *stays* (a place instance and an interval each) and
//! the *moves* between place instances. [`check()`] says where a map breaks
//! the laws of `docs/components/place/ARCHITECTURE.md` section 4; it reads the
//! graph's morphisms ([`Machine::reaches`], [`Machine::joins`]) and nothing a
//! placer decides. [`Map::then`] and [`Map::restrict`] are law 2's morphisms.
//!
//! The crate root re-exports the map's types except [`Flow`], which the
//! evaluator already names; use `mapal_place::map::Flow`.

mod check;
mod clock;
mod compose;
mod ends;
mod eval;
mod expand;
mod flow;
mod loop_map;
mod place;
mod place_state;
mod rename;
mod search;
mod tighten;

pub use check::{CheckMode, check, check_with};
pub use clock::{CANNOT_RUN, Clock, FactClock, UnitClock};
pub use compose::instance_chain;
pub use ends::{Ends, check_ends, check_goes};
pub use eval::{MapCost, eval_map};
pub use expand::{ExpandedSite, schedule_to_map};
pub use flow::{Flow, FlowError, FlowOp, Value};
pub use loop_map::PeriodicMap;
pub use place::{PlaceOpts, place, place_keeping, place_with};
pub use rename::Renaming;
pub use search::{place_best, place_best_keeping, place_best_with};

use crate::graph::{ExecAt, PlaceAt};

/// A value of the flow: an index into [`Flow::values`].
pub type ValueId = usize;
/// An operation of the flow: an index into [`Flow::ops`].
pub type FlowOpId = usize;
/// Ticks.
pub type Time = u64;

/// Where and when one operation runs: `[start, end)` on an executor instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OpAt {
    pub exec: ExecAt,
    pub start: Time,
    pub end: Time,
}

/// A value's bytes are at a place instance during `[from, to)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stay {
    pub at: PlaceAt,
    pub from: Time,
    pub to: Time,
}

/// A value's bytes go from one place instance to another over `[start, end)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoveAt {
    pub value: ValueId,
    pub from: PlaceAt,
    pub to: PlaceAt,
    pub start: Time,
    pub end: Time,
}

/// A map of a [`Flow`]: one [`OpAt`] an operation, one stay list a value, the
/// moves.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Map {
    pub ops: Vec<OpAt>,
    pub stays: Vec<Vec<Stay>>,
    pub moves: Vec<MoveAt>,
}

/// The five laws (ADR-0055 D2). Only 1, 4 and 5 have violations a map can
/// show; 2 and 3 are properties of [`Map::then`] / [`Map::restrict`] and of
/// the rewrites' actions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Law {
    Paths,
    Composition,
    Naturality,
    Capacity,
    Independence,
}

/// One place where a map breaks a law.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Violation {
    /// The map is not of the right shape (ids, indices, intervals).
    Shape(String),
    /// A read of `value` by `op` has no stay at a place instance the executor
    /// reaches that covers the operation.
    Unreached { op: FlowOpId, value: ValueId },
    /// A write of `value` by `op` has no stay beginning at its end at a place
    /// instance the executor reaches.
    Unwritten { op: FlowOpId, value: ValueId },
    /// `op` starts before the producer of `value` ends.
    Causality { op: FlowOpId, value: ValueId },
    /// Stay number `stay` of `value` has no source.
    Unsourced { value: ValueId, stay: usize },
    /// Move number `mv` runs over no move edge that joins its two instances.
    NoEdge { mv: usize },
    /// The bytes staying at `place` at time `at` are `bytes`, over its `room`.
    Over {
        place: PlaceAt,
        at: Time,
        bytes: u64,
        room: u64,
    },
    /// Two operations on executor instances that cover one another overlap.
    Busy { a: FlowOpId, b: FlowOpId },
    /// `op` waits for no reason the graph shows.
    Needless { op: FlowOpId },
    /// Input `value` does not begin at 0 at the instance the ends give it.
    Misplaced { value: ValueId },
    /// Result `value` has no sourced stay at the instance the ends give it
    /// that holds at the map's span.
    Lost { value: ValueId },
}

impl Violation {
    /// The law this violation is of (`None`: the map's shape).
    pub fn law(&self) -> Option<Law> {
        match self {
            Violation::Shape(_) => None,
            Violation::Unreached { .. }
            | Violation::Unwritten { .. }
            | Violation::Causality { .. }
            | Violation::Unsourced { .. }
            | Violation::NoEdge { .. }
            | Violation::Misplaced { .. }
            | Violation::Lost { .. } => Some(Law::Paths),
            Violation::Over { .. } | Violation::Busy { .. } => Some(Law::Capacity),
            Violation::Needless { .. } => Some(Law::Independence),
        }
    }
}
