//! **mapal-place — the machine model** (ADR-0050).
//!
//! The compiler holds two kinds of facts: the dataflow's (`mapal-ir`) and the
//! hardware's. This crate is the second kind, target-agnostic: a [`Machine`]
//! of places (a graph of instances: explicit scratchpads and caches with
//! their instances, keeps and banking), executors of the target's own depth
//! with operations as rows of geometry, movers and dispatch — every value a
//! [`Fact`] with its provenance and interval. A [`Schedule`] places one site
//! on it; one [`evaluate`] prices every schedule; reuse is counted by
//! *distinct* bytes ([`reuse`]), checked against an exact LRU trace
//! simulation ([`lru`]). A backend contributes only its translation
//! (`Machine::of`) and its lowerings' declarations ([`Lowering`]).

pub mod eval;
pub mod fact;
pub mod graph;
pub mod lower;
pub mod lru;
pub mod machine;
pub mod map;
pub mod reuse;
pub mod schedule;
pub mod search;
pub mod space;

pub use eval::{
    Corner, Flow, Phase, Terms, efficiency, evaluate, evaluate_corner, evaluate_floor, lower_bound,
    pipeline, steady,
};
pub use fact::{Bound, Fact, Row, Src};
pub use graph::{ExecAt, GraphError, IdKind, Issuer, MoveEdge, PlaceAt, ReachEdge, ZeroKind};
pub use lower::{Declared, Lowering, Move, Refusal, TravKind};
pub use machine::{
    Atomics, Banking, Cache, CapacityGroup, Class, Cost, Dispatch, EffPoint, Exec, ExecId,
    ExecKind, Fmt, InstanceMap, Keep, LaunchCost, LaunchMode, Layout, Machine, Major, Mgmt, Mover,
    MoverKind, NSet, Op, OpId, Pattern, Pipe, Place, PlaceId, Policy, Prim, PrimOf, Reach, Res,
    Resource, Start,
};
pub use map::{
    CANNOT_RUN, CheckMode, Clock, Ends, ExpandedSite, FactClock, FlowError, FlowOp, FlowOpId, Law,
    Map, MapCost, MoveAt, OpAt, PeriodicMap, PlaceOpts, Renaming, Stay, Time, UnitClock,
    Value as FlowValue, ValueId, Violation, check_ends, check_goes, check_with, eval_map, place,
    place_best, place_best_keeping, place_best_with, place_keeping, place_with, schedule_to_map,
};
pub use reuse::{Grid, Order, Reads};
pub use schedule::{Bind, Comb, Fold, Home, Level, Schedule, Site, Traversal};
pub use search::{Cand, Opts, Ranked, Stats, Verdict, point_bound, search, tile_bound, verdict};
