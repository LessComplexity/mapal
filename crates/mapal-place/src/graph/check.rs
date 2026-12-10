//! [`Machine::check`]: whether a machine is a well-formed graph.

use std::fmt;

use crate::machine::{ExecId, InstanceMap, Machine, Mgmt, PlaceId, Res};

/// What an id names, in [`GraphError::Id`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IdKind {
    /// `Exec::parent` of a level.
    ExecParent,
    /// `Place::exec`.
    PlaceExec,
    /// `Place::backing`.
    PlaceBacking,
    /// `Reach::from` of a place's edge.
    ReachFrom,
    /// `Mover::from`.
    MoverFrom,
    /// `Mover::to`.
    MoverTo,
    /// `Mover::issuer`.
    MoverIssuer,
    /// `Op::exec`.
    OpExec,
    /// A place in `Op::homes`.
    OpHome,
    /// `Dispatch::unit`.
    DispatchUnit,
    /// A place of a capacity group.
    GroupPlace,
    /// The place of a `Res::Bytes` resource.
    ResourcePlace,
}

/// What is zero, in [`GraphError::Zero`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ZeroKind {
    /// `Exec::per_parent` of a level.
    PerParent,
    /// `Place::capacity`.
    Capacity,
    /// A cache's `instances`.
    CacheInstances,
    /// A cache's `line`.
    CacheLine,
    /// A cache's cyclic keep.
    KeepCyclic,
    /// A cache's cyclic keep divided by its instances is 0 (`room == 0`).
    KeepPerInstance,
    /// An `InstanceMap::Executor { per }`.
    ExecutorPer,
}

/// One way a [`Machine`] is not a well-formed graph. `at` is the index of
/// the level, place, mover, operation, group or resource that carries the
/// defect, and `id` the offending id.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GraphError {
    /// An id out of range.
    Id { what: IdKind, at: usize, id: usize },
    /// A level's parent is not listed before it.
    ParentOrder { level: ExecId },
    /// A count, capacity or size of 0.
    Zero { what: ZeroKind, at: usize },
    /// A fact whose value is outside its own interval (`rows()`'s name).
    Interval { name: String },
    /// `place` is on a backing chain that returns to it.
    BackingCycle { place: PlaceId },
    /// A mover from a place to itself.
    SelfMove { mover: usize },
    /// A reach edge with neither a per-instance nor an aggregate bandwidth
    /// above 0.
    Bandwidth { place: PlaceId, from: ExecId },
    /// A reach edge with a negative latency.
    Latency { place: PlaceId, from: ExecId },
    /// No executor can ever use `place`: it is not reached (no explicit edge,
    /// not direct) and no chain of move edges joins it to a reached place.
    Unused { place: PlaceId },
    /// An `Executor` cache with no dispatch unit at or below its level.
    NoUnit { place: PlaceId },
    /// An `Executor` cache whose `per × instances` is below the dispatch units
    /// an owner holds.
    ShortMap { place: PlaceId, units: u64 },
    /// A reach edge from `level`, which is on no root path with the place's
    /// owner level: no instance of it can reach any instance of the place.
    OffPath { place: PlaceId, level: ExecId },
}

impl fmt::Display for GraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GraphError::Id { what, at, id } => write!(f, "{what:?} of #{at}: id {id} out of range"),
            GraphError::ParentOrder { level } => {
                write!(f, "level {level}: its parent is not listed before it")
            }
            GraphError::Zero { what, at } => write!(f, "{what:?} of #{at} is 0"),
            GraphError::Interval { name } => write!(f, "{name}: value outside its interval"),
            GraphError::BackingCycle { place } => {
                write!(f, "place {place}: its backing chain returns to it")
            }
            GraphError::SelfMove { mover } => write!(f, "mover {mover} moves a place to itself"),
            GraphError::Bandwidth { place, from } => {
                write!(f, "place {place}: reach from level {from} has no bandwidth")
            }
            GraphError::Latency { place, from } => {
                write!(
                    f,
                    "place {place}: reach from level {from} has a negative latency"
                )
            }
            GraphError::Unused { place } => {
                write!(
                    f,
                    "place {place}: no executor reaches it, nor any move edge joins it to one that is"
                )
            }
            GraphError::NoUnit { place } => {
                write!(
                    f,
                    "place {place}: an executor-mapped cache needs a dispatch unit at or below its level"
                )
            }
            GraphError::OffPath { place, level } => {
                write!(
                    f,
                    "place {place}: reach from level {level}, which is on no root path with the place's owner level"
                )
            }
            GraphError::ShortMap { place, units } => {
                write!(
                    f,
                    "place {place}: per x instances is below the {units} units an owner holds"
                )
            }
        }
    }
}

impl std::error::Error for GraphError {}

impl Machine {
    /// Well-formedness (ADR-0055 D1): empty means a graph. Checked in
    /// layers, each only meaningful when the one before found nothing: ids in
    /// range and levels in order, counts of 0, the graph's own rules, and the
    /// facts' intervals (read through `rows()`, which needs valid ids).
    pub fn check(&self) -> Vec<GraphError> {
        let mut out = self.check_ids();
        if !out.is_empty() {
            return out;
        }
        out = self.check_zero();
        if out.is_empty() {
            out = self.check_graph();
        }
        out.extend(self.check_intervals());
        out
    }

    fn check_ids(&self) -> Vec<GraphError> {
        let mut out = Vec::new();
        let (ne, np) = (self.exec.len(), self.places.len());
        let mut bad = |what, at, id: usize, n: usize| {
            if id >= n {
                out.push(GraphError::Id { what, at, id });
            }
        };
        for (i, e) in self.exec.iter().enumerate() {
            if let Some(p) = e.parent {
                bad(IdKind::ExecParent, i, p, ne);
            }
        }
        for (i, p) in self.places.iter().enumerate() {
            bad(IdKind::PlaceExec, i, p.exec, ne);
            if let Some(b) = p.backing {
                bad(IdKind::PlaceBacking, i, b, np);
            }
            for r in &p.reach {
                bad(IdKind::ReachFrom, i, r.from, ne);
            }
        }
        for (i, m) in self.movers.iter().enumerate() {
            bad(IdKind::MoverFrom, i, m.from, np);
            bad(IdKind::MoverTo, i, m.to, np);
            bad(IdKind::MoverIssuer, i, m.issuer, ne);
        }
        for (i, o) in self.ops.iter().enumerate() {
            bad(IdKind::OpExec, i, o.exec, ne);
            for &p in o.homes.iter().flat_map(|h| h.iter()) {
                bad(IdKind::OpHome, i, p, np);
            }
        }
        bad(IdKind::DispatchUnit, 0, self.dispatch.unit, ne);
        for (i, g) in self.groups.iter().enumerate() {
            for &p in &g.places {
                bad(IdKind::GroupPlace, i, p, np);
            }
        }
        for (i, r) in self.res.iter().enumerate() {
            if let Res::Bytes(p) = r.what {
                bad(IdKind::ResourcePlace, i, p, np);
            }
        }
        if out.is_empty() {
            for (i, e) in self.exec.iter().enumerate() {
                if e.parent.is_some_and(|p| p >= i) {
                    out.push(GraphError::ParentOrder { level: i });
                }
            }
        }
        out
    }

    fn check_zero(&self) -> Vec<GraphError> {
        let mut out = Vec::new();
        let mut zero = |what, at, v: u64| {
            if v == 0 {
                out.push(GraphError::Zero { what, at });
            }
        };
        for (i, e) in self.exec.iter().enumerate() {
            zero(ZeroKind::PerParent, i, e.per_parent.v);
        }
        for (i, p) in self.places.iter().enumerate() {
            zero(ZeroKind::Capacity, i, p.capacity.v);
            if let Mgmt::Cache(c) = &p.mgmt {
                zero(ZeroKind::CacheInstances, i, c.instances.v);
                zero(ZeroKind::CacheLine, i, c.line);
                zero(ZeroKind::KeepCyclic, i, c.keep.cyclic.v);
                if c.instances.v > 0 && c.keep.cyclic.v > 0 {
                    zero(
                        ZeroKind::KeepPerInstance,
                        i,
                        c.keep.cyclic.v / c.instances.v,
                    );
                }
                if let InstanceMap::Executor { per } = c.map {
                    zero(ZeroKind::ExecutorPer, i, per);
                }
            }
        }
        out
    }

    fn check_graph(&self) -> Vec<GraphError> {
        let mut out = Vec::new();
        // Backing chains that return to their start.
        for p in 0..self.places.len() {
            let mut at = self.places[p].backing;
            for _ in 0..self.places.len() {
                match at {
                    Some(q) if q == p => {
                        out.push(GraphError::BackingCycle { place: p });
                        break;
                    }
                    Some(q) => at = self.places[q].backing,
                    None => break,
                }
            }
        }
        for (i, m) in self.movers.iter().enumerate() {
            if m.from == m.to {
                out.push(GraphError::SelfMove { mover: i });
            }
        }
        for (p, pl) in self.places.iter().enumerate() {
            for r in &pl.reach {
                if r.bytes_per_ns.v <= 0.0 && r.total_bytes_per_ns.v <= 0.0 {
                    out.push(GraphError::Bandwidth {
                        place: p,
                        from: r.from,
                    });
                }
                if r.latency_ns.v < 0.0 {
                    out.push(GraphError::Latency {
                        place: p,
                        from: r.from,
                    });
                }
            }
            for r in &pl.reach {
                if !self.on_one_path(r.from, pl.exec) {
                    out.push(GraphError::OffPath {
                        place: p,
                        level: r.from,
                    });
                }
            }
            if let Mgmt::Cache(c) = &pl.mgmt {
                if let InstanceMap::Executor { per } = c.map {
                    let unit = self.dispatch.unit;
                    if !self.is_above(pl.exec, unit) {
                        out.push(GraphError::NoUnit { place: p });
                    } else {
                        let units = self.count(unit, pl.exec);
                        if per.saturating_mul(c.instances.v) < units {
                            out.push(GraphError::ShortMap { place: p, units });
                        }
                    }
                }
            }
        }
        // Places no executor can use: reached, or joined to a reached place.
        let n = self.places.len();
        let mut live: Vec<bool> = (0..n)
            .map(|p| {
                let owner = self.places[p].exec;
                self.reach_edges(p)
                    .iter()
                    .any(|e| self.on_one_path(e.from, owner))
            })
            .collect();
        let edges = self.moves();
        loop {
            let mut grew = false;
            for e in &edges {
                if live[e.from] != live[e.to] {
                    live[e.from] = true;
                    live[e.to] = true;
                    grew = true;
                }
            }
            if !grew {
                break;
            }
        }
        out.extend(
            (0..n)
                .filter(|&p| !live[p])
                .map(|place| GraphError::Unused { place }),
        );
        out
    }

    /// Whether two levels lie on one root path (one is the other's
    /// ancestor-or-self): only then can an instance of one reach the other.
    fn on_one_path(&self, a: ExecId, b: ExecId) -> bool {
        self.is_above(a, b) || self.is_above(b, a)
    }

    fn check_intervals(&self) -> Vec<GraphError> {
        self.rows()
            .into_iter()
            .filter(|r| !(r.lo <= r.v && r.v <= r.hi))
            .map(|r| GraphError::Interval { name: r.name })
            .collect()
    }
}
