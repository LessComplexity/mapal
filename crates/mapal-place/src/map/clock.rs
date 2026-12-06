//! How long an operation takes on an executor instance and a move takes over
//! an edge: the [`Clock`] a placer builds a map by.
//!
//! [`UnitClock`] is for tests (`work + 1`, `bytes + 1` ticks). [`FactClock`]
//! reads the machine's own facts at one [`Bound`], in picoseconds, through
//! [`Machine::cost`] where that already derives the primitive: it holds no
//! number of its own.

use super::Time;
use crate::fact::Bound;
use crate::graph::{ExecAt, Issuer, MoveEdge};
use crate::machine::{Machine, MoverKind, PlaceId, PrimOf, Reach};

/// The time an operation of `work` takes on an instance, and a move of
/// `bytes` over a move edge. Both are at least one tick.
pub trait Clock {
    /// An operation of `work` on this instance. A time of at least
    /// [`Time::MAX`]` / 4` says the instance cannot run it: a placer must not
    /// use it.
    fn run(&self, m: &Machine, exec: ExecAt, work: u64) -> Time;
    /// `bytes` over `e`; `None`: this edge cannot be timed, and a placer does
    /// not use it.
    fn carry(&self, m: &Machine, e: MoveEdge, bytes: u64) -> Option<Time>;
}

/// What [`Clock::run`] returns for an instance that cannot run an operation.
pub const CANNOT_RUN: Time = Time::MAX / 4;

/// For tests: `work + 1` ticks an operation, `bytes + 1` a move, every edge.
#[derive(Clone, Copy, Debug, Default)]
pub struct UnitClock;

impl Clock for UnitClock {
    fn run(&self, _m: &Machine, _exec: ExecAt, work: u64) -> Time {
        work.saturating_add(1).min(CANNOT_RUN - 1)
    }
    fn carry(&self, _m: &Machine, _e: MoveEdge, bytes: u64) -> Option<Time> {
        Some(bytes.saturating_add(1).min(CANNOT_RUN - 1))
    }
}

/// The machine's facts read at `bound`; one tick is a picosecond.
///
/// - `run`: `work` flops over the best rate of the operation rows issued at
///   or under the instance's level — a row's rate is flops a dispatch unit
///   (`Machine::cost` of `PrimOf::Op`: the measured row, else the row's rate
///   times `Machine::ghz`) — times the dispatch units the instance holds (a
///   fraction of one for an instance under the unit). No row at or under the
///   level: [`CANNOT_RUN`].
/// - `carry`: a hardware edge takes the cache side's `Reach` (`bytes_per_ns`,
///   else `total_bytes_per_ns` where the former is unstated, plus
///   `latency_ns`) — of a place reached several ways, the edge quickest for
///   the bytes, so the time is monotone in the bound and in the bytes; a
///   mover edge its own facts — a bulk engine's `copy_ns` a copy, a link its
///   `bytes_per_ns` and the host's issue, a lane copy the `Load` / `Copy`
///   primitive from its source — the destination's or the source's `Reach`
///   where the machine derives no finite rate for it. No rate anywhere, or a
///   time that is not finite: `None`.
#[derive(Clone, Copy, Debug)]
pub struct FactClock {
    pub bound: Bound,
}

/// Nanoseconds as ticks (at least one); none when not a finite time.
fn ps(ns: f64) -> Option<Time> {
    (ns.is_finite() && ns >= 0.0).then(|| ((ns * 1000.0).ceil() as u64).clamp(1, CANNOT_RUN - 1))
}

impl FactClock {
    /// `bytes` over the quickest of a place's reach edges. An edge's rate is
    /// its `bytes_per_ns`, or `total_bytes_per_ns` where that is unstated —
    /// chosen by what the fact states, not by the bound, so each edge's time
    /// falls as the bound speeds up and the quickest's does too.
    fn reach_time(&self, m: &Machine, p: PlaceId, bytes: u64) -> Option<Time> {
        let b = self.bound;
        m.places[p]
            .reach
            .iter()
            .filter_map(|r: &Reach| {
                let bw = match r.bytes_per_ns.v > 0.0 {
                    true => r.bytes_per_ns.rate(b),
                    false => r.total_bytes_per_ns.rate(b),
                };
                self.stream(bytes, bw, r.latency_ns.cost(b))
            })
            .min()
    }

    fn stream(&self, bytes: u64, rate: f64, latency: f64) -> Option<Time> {
        (rate > 0.0 && rate.is_finite())
            .then(|| ps(latency + bytes as f64 / rate))
            .flatten()
    }
}

impl Clock for FactClock {
    fn run(&self, m: &Machine, exec: ExecAt, work: u64) -> Time {
        let rows: Vec<usize> = (0..m.ops.len())
            .filter(|&o| m.is_above(exec.level, m.ops[o].exec))
            .collect();
        let best = rows
            .iter()
            .map(|&o| m.cost(PrimOf::Op(o), self.bound).rate)
            .fold(0.0_f64, f64::max);
        if rows.is_empty() || best <= 0.0 || !best.is_finite() {
            return CANNOT_RUN;
        }
        let unit = m.dispatch.unit;
        let units = if m.is_above(exec.level, unit) {
            m.count(unit, exec.level) as f64
        } else if m.is_above(unit, exec.level) {
            1.0 / m.count(exec.level, unit).max(1) as f64
        } else {
            1.0
        };
        ps(work as f64 / (best * units)).unwrap_or(CANNOT_RUN)
    }

    fn carry(&self, m: &Machine, e: MoveEdge, bytes: u64) -> Option<Time> {
        let b = self.bound;
        let Issuer::Mover(i) = e.by else {
            // The cache side is the place whose `backing` is the other end.
            let side = if m.places[e.to].backing == Some(e.from) {
                e.to
            } else {
                e.from
            };
            let other = if side == e.to { e.from } else { e.to };
            return self
                .reach_time(m, side, bytes)
                .or_else(|| self.reach_time(m, other, bytes));
        };
        let mv = &m.movers[i];
        match &mv.kind {
            MoverKind::Bulk {
                tx_bytes,
                copy_ns,
                in_flight,
                ..
            } => {
                let copies = bytes.div_ceil((*tx_bytes).max(1)).max(1);
                let waves = copies.div_ceil(in_flight.rate(b).max(1));
                ps(copy_ns.cost(b) * waves as f64)
            }
            MoverKind::Link { bytes_per_ns, .. } => {
                let issue = m.cost(PrimOf::Issue, b).latency;
                self.stream(bytes, bytes_per_ns.rate(b), issue)
            }
            MoverKind::Lane {
                bytes: lane,
                asynchronous,
            } => {
                let prim = match asynchronous {
                    true => PrimOf::Copy {
                        from: mv.from,
                        bytes: *lane,
                    },
                    false => PrimOf::Load {
                        from: mv.from,
                        bytes: *lane,
                    },
                };
                let c = m.cost(prim, b);
                if c.rate > 0.0 && c.rate.is_finite() {
                    return self.stream(bytes, c.rate, c.latency);
                }
                self.reach_time(m, mv.to, bytes)
                    .or_else(|| self.reach_time(m, mv.from, bytes))
            }
            MoverKind::Prefetch { .. } => self
                .reach_time(m, mv.to, bytes)
                .or_else(|| self.reach_time(m, mv.from, bytes)),
        }
    }
}
