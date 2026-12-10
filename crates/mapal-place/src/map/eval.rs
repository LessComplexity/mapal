//! **Contention-aware map evaluator** (`eval_map`, ADR-0055 D5.3).
//!
//! Scores any [`Map`] on a [`Machine`] by sweeping its operation, move, and stay
//! intervals:
//! - `span_ns`: makespan (`map.span()` in nanoseconds, at `FactClock`'s 1 ps/tick);
//! - `contention_ns`: extra delay when concurrent moves sharing a place exceed
//!   its aggregate bandwidth;
//! - `cache_miss_bytes` / `cache_miss_ns`: excess bytes above `room` on a
//!   [`Mgmt::Cache`] with a `backing` (allowed under [`super::CheckMode::CacheSoft`]),
//!   priced via `FactClock::carry` on the hardware backing edge.

use std::collections::BTreeMap;

use super::{Clock, FactClock, Flow, Map, Time};
use crate::fact::Bound;
use crate::graph::{Issuer, MoveEdge, PlaceAt};
use crate::machine::{Machine, Mgmt, PlaceId};

/// Contention- and cache-miss-aware cost breakdown of a [`Map`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MapCost {
    /// Makespan (`map.span()` converted from picoseconds to nanoseconds).
    pub span_ns: f64,
    /// Sum of operation durations (ns).
    pub compute_ns: f64,
    /// Sum of explicit move durations (ns).
    pub move_ns: f64,
    /// Extra time (ns) when concurrent moves saturate a shared place's aggregate bandwidth.
    pub contention_ns: f64,
    /// Extra time (ns) from soft-cache (`Mgmt::Cache` with `backing`) overflow miss traffic.
    pub cache_miss_ns: f64,
    /// Total overflow miss bytes fetched from backing stores.
    pub cache_miss_bytes: u64,
    /// Peak live bytes held simultaneously at any single place instance.
    pub peak_bytes: u64,
    /// Total bytes transferred across `map.moves`.
    pub moved_bytes: u64,
    /// Combined estimated wall time (`span_ns + contention_ns + cache_miss_ns`).
    pub total_ns: f64,
}

/// Aggregate bandwidth (bytes / ns) of place `p` at `bound`, if declared.
fn aggregate_bw(m: &Machine, p: PlaceId, bound: Bound) -> f64 {
    let insts = m.place_instances(p).max(1) as f64;
    m.places[p]
        .reach
        .iter()
        .map(|r| {
            let agg = r.total_bytes_per_ns.rate(bound);
            if agg > 0.0 && agg.is_finite() {
                agg
            } else {
                let per = r.bytes_per_ns.rate(bound);
                if per > 0.0 && per.is_finite() {
                    per * insts
                } else {
                    0.0
                }
            }
        })
        .fold(0.0_f64, f64::max)
}

/// Bytes of distinct values staying at `q` at instant `t`.
fn held_at(flow: &Flow, map: &Map, q: PlaceAt, t: Time) -> u64 {
    (0..flow.values.len())
        .filter(|&v| {
            map.stays
                .get(v)
                .is_some_and(|ss| ss.iter().any(|s| s.at == q && s.from <= t && t < s.to))
        })
        .map(|v| flow.values[v].bytes)
        .sum()
}

/// Evaluate `map` of `flow` on `m` at `bound`.
pub fn eval_map(flow: &Flow, m: &Machine, map: &Map, bound: Bound) -> MapCost {
    let ps_to_ns = |t: Time| t as f64 / 1000.0;
    let span_ns = ps_to_ns(map.span());
    let compute_ns: f64 = map
        .ops
        .iter()
        .map(|o| ps_to_ns(o.end.saturating_sub(o.start)))
        .sum();
    let move_ns: f64 = map
        .moves
        .iter()
        .map(|mv| ps_to_ns(mv.end.saturating_sub(mv.start)))
        .sum();
    let moved_bytes: u64 = map
        .moves
        .iter()
        .filter_map(|mv| flow.values.get(mv.value).map(|v| v.bytes))
        .sum();

    // 1. Move bandwidth contention across concurrent moves sharing a place.
    let mut mv_pts: Vec<Time> = Vec::with_capacity(map.moves.len() * 2);
    for mv in &map.moves {
        if mv.end > mv.start {
            mv_pts.push(mv.start);
            mv_pts.push(mv.end);
        }
    }
    mv_pts.sort_unstable();
    mv_pts.dedup();
    let mut contention_ns = 0.0_f64;
    for win in mv_pts.windows(2) {
        let (t0, t1) = (win[0], win[1]);
        if t1 <= t0 {
            continue;
        }
        let mut demand: BTreeMap<PlaceId, (usize, f64)> = BTreeMap::new();
        for mv in &map.moves {
            if mv.start <= t0 && t1 <= mv.end && mv.end > mv.start {
                let bytes = flow.values.get(mv.value).map_or(0, |v| v.bytes) as f64;
                let rate = bytes / ps_to_ns(mv.end - mv.start).max(1e-6);
                for p in [mv.from.place, mv.to.place] {
                    if p < m.places.len() {
                        let e = demand.entry(p).or_default();
                        e.0 += 1;
                        e.1 += rate;
                    }
                }
            }
        }
        let mut worst_excess = 0.0_f64;
        for (p, (cnt, bw)) in demand {
            if cnt < 2 {
                continue;
            }
            let agg = aggregate_bw(m, p, bound);
            if agg > 0.0 && bw > agg {
                worst_excess = worst_excess.max(bw / agg - 1.0);
            }
        }
        contention_ns += worst_excess * ps_to_ns(t1 - t0);
    }

    // 2. Peak occupancy & soft-cache overflow miss pricing.
    let mut place_times: BTreeMap<PlaceAt, Vec<Time>> = BTreeMap::new();
    for ss in &map.stays {
        for s in ss {
            if s.to > s.from {
                let e = place_times.entry(s.at).or_default();
                e.push(s.from);
                e.push(s.to);
            }
        }
    }
    let clock = FactClock { bound };
    let mut peak_bytes: u64 = 0;
    let mut cache_miss_bytes: u64 = 0;
    let mut cache_miss_ns = 0.0_f64;
    for (q, mut ts) in place_times {
        if q.place >= m.places.len() {
            continue;
        }
        ts.sort_unstable();
        ts.dedup();
        let room = m.room(q.place);
        let soft_back = match (&m.places[q.place].mgmt, m.places[q.place].backing) {
            (Mgmt::Cache(_), Some(back)) => Some(back),
            _ => None,
        };
        let mut prev_excess: u64 = 0;
        for t in ts {
            let h = held_at(flow, map, q, t);
            if h > peak_bytes {
                peak_bytes = h;
            }
            if let Some(back) = soft_back {
                let excess = h.saturating_sub(room);
                if excess > prev_excess {
                    let delta = excess - prev_excess;
                    cache_miss_bytes = cache_miss_bytes.saturating_add(delta);
                    let edge = MoveEdge {
                        from: back,
                        to: q.place,
                        by: Issuer::Hardware,
                    };
                    if let Some(ps) = clock.carry(m, edge, delta) {
                        cache_miss_ns += ps_to_ns(ps);
                    }
                }
                prev_excess = excess;
            }
        }
    }

    let total_ns = span_ns + contention_ns + cache_miss_ns;
    MapCost {
        span_ns,
        compute_ns,
        move_ns,
        contention_ns,
        cache_miss_ns,
        cache_miss_bytes,
        peak_bytes,
        moved_bytes,
        total_ns,
    }
}
