//! **A map constructor** (`docs/components/place/ARCHITECTURE.md` section 5):
//! [`place`] builds *a* valid map of a flow on a machine, not the best one.
//!
//! The placer reads the graph's own morphisms — [`Machine::reaches`],
//! [`Machine::near`], [`Machine::joins`] (through [`instance_chain`]),
//! [`Machine::path`] and [`Machine::room`] — and a [`Clock`]; it shares no
//! helper with `check`, which decides the laws. Law 5 holds by construction:
//! operations leave in time order, of the enabled ones the one that can start
//! first starts, and a move starts no earlier than the latest start decided,
//! so an operation never waits for a reason the graph does not show.
//!
//! **Workers.** The instances of `dispatch.unit` (at most 8, evenly spread)
//! when some operation row is issued at or under the unit; else the instances
//! of the levels that issue a row (at most 8 a level). An operation that no
//! instance of the first set can run falls back to the second (the row
//! levels), so a machine whose unit holds no reachable place still has a map.
//! An instance the clock cannot time ([`CANNOT_RUN`]) is not a worker for
//! that operation.
//!
//! **Places.** Inputs begin at their [`Ends`] at time 0. An operation's reads
//! are brought within reach of its worker along [`instance_chain`] into the
//! nearest reached place instance with room; its writes go to the nearest
//! reached place instance with room from which the value can still go on (a
//! result to its end, any other to the inputs' home). After the last
//! operation every result is brought to its end, and a result already there
//! stays. A stay lasts to the end of the map, nothing is freed, so a place
//! instance's room is a budget over every value ever put there. An edge the
//! clock cannot time is not used.
//!
//! **Two passes.** The first asks of every intermediate value a way back to
//! the inputs' home (the hub every value can go on from). A machine whose
//! home is behind a one-way link (a device's host memory) has none: the second
//! pass drops that ask and fails only where a reader cannot be served.

use std::collections::{BTreeMap, BTreeSet};

use super::{CANNOT_RUN, Clock, Ends, Flow, Map, MoveAt, OpAt, Stay, Time, instance_chain};
use crate::graph::{ExecAt, PlaceAt};
use crate::machine::Machine;

/// How [`place_with`] picks.
#[derive(Clone, Copy, Debug, Default)]
pub struct PlaceOpts {
    /// Varies the worker choice: 0, the first worker that fits finishing
    /// earliest; any other, the first that fits in a shuffle the seed draws.
    pub seed: u64,
    /// Every operation on one worker instance (one that reaches every end,
    /// where there is one).
    pub one_worker: bool,
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

/// A write's planned place and, for a result, the chain on to its end (each
/// hop: the instance reached and the ticks the move takes).
type WritePlan = (PlaceAt, Vec<(PlaceAt, Time)>);

#[derive(Clone)]
struct St {
    stays: Vec<Vec<(PlaceAt, Time)>>,
    ops: Vec<Option<OpAt>>,
    moves: Vec<MoveAt>,
    held: BTreeSet<(usize, PlaceAt)>,
    used: BTreeMap<PlaceAt, u64>,
    plan: Vec<Vec<WritePlan>>,
    /// The latest start decided.
    front: Time,
}

struct Ctx<'a> {
    flow: &'a Flow,
    m: &'a Machine,
    clock: &'a dyn Clock,
    /// Where each result must end (indexed by value).
    end_of: Vec<Option<PlaceAt>>,
    /// Where the inputs begin: a place any value can still go on to.
    hub: Option<PlaceAt>,
    /// An intermediate value must be written where it can still go back to
    /// the hub (the first pass); the second pass drops that, for a machine
    /// whose hub cannot be reached again (a one-way link into a device).
    strict: bool,
}

impl St {
    fn reserve(&mut self, c: &Ctx, v: usize, q: PlaceAt) -> bool {
        if self.held.contains(&(v, q)) {
            return true;
        }
        let used = self.used.get(&q).copied().unwrap_or(0);
        let b = c.flow.values[v].bytes;
        if used.saturating_add(b) > c.m.room(q.place) {
            return false;
        }
        self.used.insert(q, used + b);
        self.held.insert((v, q));
        true
    }

    /// The first moment `v`'s bytes are at a place instance `x` reaches.
    fn avail(&self, c: &Ctx, v: usize, x: ExecAt) -> Option<Time> {
        if c.flow.values[v].bytes == 0 {
            // No bytes to be anywhere: within reach from the producer's end
            // (from 0 for an input).
            return Some(match c.flow.producer(v) {
                Some(p) => self.ops[p].map_or(0, |o| o.end),
                None => 0,
            });
        }
        self.stays[v]
            .iter()
            .filter(|(q, _)| c.m.reaches(x, *q))
            .map(|&(_, f)| f)
            .min()
    }
}

/// The reached place instances of `x`, nearest first: the places no cache
/// manages, then the smaller rooms.
fn near_order(c: &Ctx, x: ExecAt) -> Vec<PlaceAt> {
    let m = c.m;
    let mut ps: Vec<usize> = (0..m.places.len()).collect();
    ps.sort_by_key(|&p| (!m.places[p].direct, m.room(p), p));
    ps.into_iter().filter_map(|p| m.near(x, p)).collect()
}

/// A chain from `from` to `to` whose every edge the clock can time: each hop's
/// instance and ticks.
fn timed_chain(c: &Ctx, from: PlaceAt, to: PlaceAt, bytes: u64) -> Option<Vec<(PlaceAt, Time)>> {
    instance_chain(c.m, from, to)?
        .into_iter()
        .map(|(e, n)| c.clock.carry(c.m, e, bytes).map(|t| (n, t.max(1))))
        .collect()
}

/// Move `v` into the place instance `q` from the stay that gets it there
/// first (nothing to do when it is there): along [`instance_chain`], each hop
/// reserved and timed by the clock.
fn move_to(st: &mut St, c: &Ctx, v: usize, q: PlaceAt) -> bool {
    if st.stays[v].iter().any(|&(at, _)| at == q) {
        return true;
    }
    let bytes = c.flow.values[v].bytes;
    let mut sources = st.stays[v].clone();
    sources.sort_by_key(|&(at, f)| (f, at));
    for &(src, from) in &sources {
        let Some(chain) = timed_chain(c, src, q, bytes) else {
            continue;
        };
        let mut t = st.clone();
        if !chain.iter().all(|&(n, _)| t.reserve(c, v, n)) {
            continue;
        }
        let mut now = from.max(t.front);
        let mut cur = src;
        for &(n, ticks) in &chain {
            let end = now + ticks;
            t.moves.push(MoveAt {
                value: v,
                from: cur,
                to: n,
                start: now,
                end,
            });
            t.stays[v].push((n, end));
            now = end;
            cur = n;
        }
        *st = t;
        return true;
    }
    false
}

/// Into the nearest place instance `x` reaches that `v` can be moved to.
fn move_near(st: &mut St, c: &Ctx, v: usize, x: ExecAt) -> bool {
    near_order(c, x).into_iter().any(|q| move_to(st, c, v, q))
}

/// Bring `v` to a place `x` reaches (nothing to do when it is there): from a
/// stay it has, else by way of the inputs' home, where every value can go.
fn bring(st: &mut St, c: &Ctx, v: usize, x: ExecAt) -> bool {
    if st.avail(c, v, x).is_some() || move_near(st, c, v, x) {
        return true;
    }
    let Some(h) = c.hub else {
        return false;
    };
    let mut t = st.clone();
    if move_to(&mut t, c, v, h) && (t.avail(c, v, x).is_some() || move_near(&mut t, c, v, x)) {
        *st = t;
        return true;
    }
    false
}

/// Choose where each write of `o` goes (reserving its room and, for a result,
/// the chain to its end).
fn plan_writes(st: &mut St, c: &Ctx, o: usize, x: ExecAt) -> bool {
    let mut plans: Vec<WritePlan> = Vec::new();
    for &w in &c.flow.ops[o].writes {
        let bytes = c.flow.values[w].bytes;
        if bytes == 0 {
            // No stay, no move: the plan entry only keeps the write's place
            // in the list.
            plans.push((PlaceAt { place: 0, index: 0 }, Vec::new()));
            continue;
        }
        let mut chosen = None;
        for q in near_order(c, x) {
            let mut t = st.clone();
            if !t.reserve(c, w, q) {
                continue;
            }
            // A result needs the way to its end; any other value the way
            // back to the inputs' home (its room kept, no move yet).
            let (way, keep) = match (c.end_of[w], c.hub) {
                (Some(end), _) => (timed_chain(c, q, end, bytes), true),
                (None, Some(h)) => (
                    timed_chain(c, q, h, bytes).or_else(|| (!c.strict).then(Vec::new)),
                    false,
                ),
                (None, None) => (Some(Vec::new()), false),
            };
            let Some(way) = way else {
                continue;
            };
            if !way.iter().all(|&(n, _)| t.reserve(c, w, n)) {
                continue;
            }
            let chain = if keep { way } else { Vec::new() };
            *st = t;
            chosen = Some((q, chain));
            break;
        }
        match chosen {
            Some(p) => plans.push(p),
            None => return false,
        }
    }
    st.plan[o] = plans;
    true
}

/// The earliest start of `o` on `x`, for `d` ticks, that the reads and the
/// busy executors allow.
fn earliest(st: &St, c: &Ctx, o: usize, x: ExecAt, d: Time) -> Time {
    let mut t = c.flow.ops[o]
        .reads
        .iter()
        .map(|&v| st.avail(c, v, x).expect("brought"))
        .max()
        .unwrap_or(0);
    loop {
        let next = st
            .ops
            .iter()
            .flatten()
            .filter(|p| c.m.covers(p.exec, x) && p.start < t + d && t < p.end)
            .map(|p| p.end)
            .min();
        match next {
            Some(e) => t = e,
            None => return t,
        }
    }
}

/// At most 8 instances, evenly spread, of each of `levels`.
fn instances(m: &Machine, levels: &[usize]) -> Vec<ExecAt> {
    let mut out = Vec::new();
    for &l in levels {
        let n = m.instances(l);
        let k = n.min(8);
        out.extend((0..k).map(|i| ExecAt {
            level: l,
            index: i * n / k,
        }));
    }
    out
}

/// The workers: the first set and the fall-back (see the module's doc).
fn workers(m: &Machine) -> (Vec<ExecAt>, Vec<ExecAt>) {
    let mut rows: Vec<usize> = m.ops.iter().map(|o| o.exec).collect();
    rows.sort_unstable();
    rows.dedup();
    let by_rows = instances(m, &rows);
    if rows.iter().any(|&l| m.is_above(m.dispatch.unit, l)) {
        (instances(m, &[m.dispatch.unit]), by_rows)
    } else {
        (by_rows, Vec::new())
    }
}

/// The map of `flow` on `m` with the ends `ends` and the durations of
/// `clock`: [`place_with`] at `seed`.
pub fn place(flow: &Flow, m: &Machine, ends: &Ends, clock: &dyn Clock, seed: u64) -> Option<Map> {
    place_with(
        flow,
        m,
        ends,
        clock,
        PlaceOpts {
            seed,
            one_worker: false,
        },
    )
}

/// `place` with its options. `None`: the inputs of `ends` do not fit where
/// they begin, some operation has no worker that can have every operand in
/// reach (and its results where they may go), or a result cannot reach its
/// end.
pub fn place_with(
    flow: &Flow,
    m: &Machine,
    ends: &Ends,
    clock: &dyn Clock,
    o: PlaceOpts,
) -> Option<Map> {
    place_pass(flow, m, ends, clock, o, true).or_else(|| place_pass(flow, m, ends, clock, o, false))
}

fn place_pass(
    flow: &Flow,
    m: &Machine,
    ends: &Ends,
    clock: &dyn Clock,
    o: PlaceOpts,
    strict: bool,
) -> Option<Map> {
    let (ins, outs) = (flow.inputs(), flow.outputs());
    if flow.check().is_err() || ends.inputs.len() != ins.len() || ends.results.len() != outs.len() {
        return None;
    }
    for q in ends.inputs.iter().chain(&ends.results) {
        if q.place >= m.places.len() || q.index >= m.place_instances(q.place) {
            return None;
        }
    }
    let mut end_of = vec![None; flow.values.len()];
    for (&v, &q) in outs.iter().zip(&ends.results) {
        if flow.producer(v).is_some() {
            end_of[v] = Some(q);
        }
    }
    let c = Ctx {
        flow,
        m,
        clock,
        end_of,
        hub: ends.inputs.first().or(ends.results.first()).copied(),
        strict,
    };
    let (mut first, mut fallback) = workers(m);
    if o.one_worker {
        let homes: Vec<PlaceAt> = ends.inputs.iter().chain(&ends.results).copied().collect();
        let all: Vec<ExecAt> = first.iter().chain(&fallback).copied().collect();
        let pick = all
            .iter()
            .find(|&&x| homes.iter().all(|&q| m.reaches(x, q)))
            .or(all.first())
            .copied();
        first = pick.into_iter().collect();
        fallback = Vec::new();
    }
    let n = flow.ops.len();
    let mut st = St {
        stays: vec![Vec::new(); flow.values.len()],
        ops: vec![None; n],
        moves: Vec::new(),
        held: BTreeSet::new(),
        used: BTreeMap::new(),
        plan: vec![Vec::new(); n],
        front: 0,
    };
    for (&v, &q) in ins.iter().zip(&ends.inputs) {
        if flow.values[v].bytes == 0 {
            continue;
        }
        if !st.reserve(&c, v, q) {
            return None;
        }
        st.stays[v].push((q, 0));
    }
    let mut rng = Rng(o.seed);
    let mut assigned: Vec<Option<(ExecAt, Time)>> = vec![None; n];
    // The work given to a worker and not yet started: an operation enabled in the same round counts it, or every
    // operation of the round would see the first worker free and take it.
    let mut queued: Vec<(ExecAt, Time)> = Vec::new();
    let mut started = vec![false; n];
    while started.iter().any(|s| !s) {
        // Enable: choose a worker for each operation whose producers started.
        for i in 0..n {
            if started[i] || assigned[i].is_some() {
                continue;
            }
            let enabled = flow.ops[i]
                .reads
                .iter()
                .all(|&v| flow.producer(v).is_none_or(|p| started[p]));
            if !enabled {
                continue;
            }
            let mut chosen: Option<(St, ExecAt, Time)> = None;
            for tier in [&first, &fallback] {
                let mut cands = tier.clone();
                if o.seed != 0 {
                    for j in (1..cands.len()).rev() {
                        cands.swap(j, rng.below(j + 1));
                    }
                }
                let mut best: Option<(Time, St, ExecAt, Time)> = None;
                for x in cands {
                    let d = clock.run(m, x, flow.ops[i].work);
                    if d >= CANNOT_RUN {
                        continue;
                    }
                    let d = d.max(1);
                    let mut t = st.clone();
                    let ok = flow.ops[i].reads.iter().all(|&v| bring(&mut t, &c, v, x))
                        && plan_writes(&mut t, &c, i, x);
                    if !ok {
                        continue;
                    }
                    if o.seed != 0 {
                        best = Some((0, t, x, d));
                        break;
                    }
                    let wait: Time = queued
                        .iter()
                        .filter(|(y, _)| m.covers(x, *y))
                        .map(|(_, d)| *d)
                        .sum();
                    let fin = earliest(&t, &c, i, x, d) + wait + d;
                    if best.as_ref().is_none_or(|b| fin < b.0) {
                        best = Some((fin, t, x, d));
                    }
                }
                if let Some((_, t, x, d)) = best {
                    chosen = Some((t, x, d));
                    break;
                }
            }
            let (t, x, d) = chosen?;
            st = t;
            assigned[i] = Some((x, d));
            queued.push((x, d));
        }
        // Start the one that can start first.
        let (t, i) = (0..n)
            .filter(|&i| assigned[i].is_some() && !started[i])
            .map(|i| {
                let (x, d) = assigned[i].expect("assigned");
                (earliest(&st, &c, i, x, d), i)
            })
            .min()?;
        let (x, d) = assigned[i].expect("assigned");
        if let Some(k) = queued.iter().position(|e| *e == (x, d)) {
            queued.swap_remove(k);
        }
        let end = t + d;
        st.ops[i] = Some(OpAt {
            exec: x,
            start: t,
            end,
        });
        st.front = st.front.max(t);
        started[i] = true;
        for (k, &w) in flow.ops[i].writes.iter().enumerate() {
            if flow.values[w].bytes > 0 {
                st.stays[w].push((st.plan[i][k].0, end));
            }
        }
    }
    let ops: Vec<OpAt> = st.ops.iter().map(|o| o.expect("started")).collect();
    // After the last operation every result is brought to its end.
    let last = ops.iter().map(|o| o.end).max().unwrap_or(0);
    for i in 0..n {
        for (k, &w) in flow.ops[i].writes.iter().enumerate() {
            let (q, chain) = st.plan[i][k].clone();
            if c.end_of[w].is_none() || flow.values[w].bytes == 0 {
                continue;
            }
            let mut now = last.max(ops[i].end);
            let mut cur = q;
            for (nx, ticks) in chain {
                let e = now + ticks;
                st.moves.push(MoveAt {
                    value: w,
                    from: cur,
                    to: nx,
                    start: now,
                    end: e,
                });
                st.stays[w].push((nx, e));
                now = e;
                cur = nx;
            }
        }
    }
    let span = ops
        .iter()
        .map(|o| o.end)
        .chain(st.moves.iter().map(|m| m.end))
        .max()
        .unwrap_or(0);
    Some(Map {
        ops,
        stays: st
            .stays
            .into_iter()
            .map(|ss| {
                ss.into_iter()
                    .map(|(at, from)| Stay { at, from, to: span })
                    .collect()
            })
            .collect(),
        moves: st.moves,
    })
}
