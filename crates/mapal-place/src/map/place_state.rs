//! State, interval-room accounting, move-chain planning, and write planning
//! helpers for [`super::place`].

use std::collections::{BTreeMap, BTreeSet};

use super::{Clock, Flow, MoveAt, OpAt, Stay, Time, ValueId, instance_chain};
use crate::graph::{ExecAt, PlaceAt};
use crate::machine::Machine;

/// A write's planned place and, for a result, the chain on to its end (each
/// hop: the instance reached and the ticks the move takes).
pub(super) type WritePlan = (PlaceAt, Vec<(PlaceAt, Time)>);

#[derive(Clone)]
pub(super) struct St {
    /// Stays per value (`to == Time::MAX` means still open/live).
    pub stays: Vec<Vec<Stay>>,
    pub ops: Vec<Option<OpAt>>,
    pub moves: Vec<MoveAt>,
    /// Legacy monotonic reservations (used only when `keep_stays == true`).
    pub held: BTreeSet<(usize, PlaceAt)>,
    pub used: BTreeMap<PlaceAt, u64>,
    /// Bytes permanently reserved at result ends (passthroughs + results).
    pub result_budget: BTreeMap<PlaceAt, u64>,
    /// Values that have ever held a stay at each place instance (fast index).
    pub at_place: BTreeMap<PlaceAt, Vec<ValueId>>,
    /// Latest finite (`< Time::MAX`) stay end at each place instance (fast O(1) guard).
    pub max_closed: BTreeMap<PlaceAt, Time>,
    /// Remaining unstarted distinct readers of each value.
    pub rem_reads: Vec<usize>,
    pub plan: Vec<Vec<WritePlan>>,
    /// The latest start decided.
    pub front: Time,
}

pub(super) struct Ctx<'a> {
    pub flow: &'a Flow,
    pub m: &'a Machine,
    pub clock: &'a dyn Clock,
    /// Precomputed producer op of each value.
    pub producer: Vec<Option<usize>>,
    /// Precomputed distinct reader ops of each value.
    pub readers: Vec<Vec<usize>>,
    /// Where each produced result must end (indexed by value).
    pub end_of: Vec<Option<PlaceAt>>,
    /// Inputs that are also outputs (0 readers, passthroughs): stay to `span`.
    pub passthrough: Vec<bool>,
    /// Where the inputs begin: a place any value can still go on to.
    pub hub: Option<PlaceAt>,
    /// First pass asks intermediates for a path back to `hub`.
    pub strict: bool,
    /// Legacy never-freeing mode.
    pub keep_stays: bool,
}

impl St {
    pub(super) fn push_stay(&mut self, v: ValueId, s: Stay) {
        self.stays[v].push(s);
        let list = self.at_place.entry(s.at).or_default();
        if !list.contains(&v) {
            list.push(v);
        }
        if s.to < Time::MAX {
            let e = self.max_closed.entry(s.at).or_insert(0);
            if s.to > *e {
                *e = s.to;
            }
        }
    }

    pub(super) fn close_stay(&mut self, v: ValueId, idx: usize, to: Time) {
        let at = self.stays[v][idx].at;
        self.stays[v][idx].to = to;
        if to < Time::MAX {
            let e = self.max_closed.entry(at).or_insert(0);
            if to > *e {
                *e = to;
            }
        }
    }

    pub(super) fn reserve_legacy(&mut self, c: &Ctx, v: usize, q: PlaceAt) -> bool {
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

    /// Bytes occupying `q` at instant `t`, excluding any value in `skip`.
    pub(super) fn held_at(&self, c: &Ctx, q: PlaceAt, t: Time, skip: &[ValueId]) -> u64 {
        let Some(vs) = self.at_place.get(&q) else {
            return 0;
        };
        let mut total: u64 = 0;
        for &v in vs {
            if skip.contains(&v) {
                continue;
            }
            let b = c.flow.values[v].bytes;
            if b == 0 {
                continue;
            }
            if self.stays[v]
                .iter()
                .any(|s| s.at == q && s.from <= t && t < s.to)
            {
                total = total.saturating_add(b);
            }
        }
        total
    }

    /// Open (`to == Time::MAX`) bytes at `q`, excluding `skip`.
    pub(super) fn open_at(&self, c: &Ctx, q: PlaceAt, skip: &[ValueId]) -> u64 {
        let Some(vs) = self.at_place.get(&q) else {
            return 0;
        };
        let mut total: u64 = 0;
        for &v in vs {
            if skip.contains(&v) {
                continue;
            }
            let b = c.flow.values[v].bytes;
            if b == 0 {
                continue;
            }
            if self.stays[v].iter().any(|s| s.at == q && s.to == Time::MAX) {
                total = total.saturating_add(b);
            }
        }
        total
    }

    /// Whether `q` has room for `adding` throughout `[from, to)`, assuming
    /// values in `dying` are freed at `from`.
    pub(super) fn fits_interval(
        &self,
        c: &Ctx,
        q: PlaceAt,
        from: Time,
        to: Time,
        adding: &[ValueId],
        dying: &[ValueId],
    ) -> bool {
        if to <= from {
            return true;
        }
        let room = c.m.room(q.place);
        let extra: u64 = adding.iter().map(|&v| c.flow.values[v].bytes).sum();
        let mut skip: Vec<ValueId> = adding.to_vec();
        skip.extend_from_slice(dying);
        if to == Time::MAX && self.open_at(c, q, &skip).saturating_add(extra) > room {
            return false;
        }
        // Fast path: if no closed stay ends after `from`, only open stays can
        // overlap `[from, to)` — already bounded above by `open_at`!
        let max_cl = self.max_closed.get(&q).copied().unwrap_or(0);
        if from >= max_cl {
            return self.open_at(c, q, &skip).saturating_add(extra) <= room;
        }
        let Some(vs) = self.at_place.get(&q) else {
            return extra <= room;
        };
        let mut ts: Vec<Time> = vec![from];
        for &v in vs {
            for s in &self.stays[v] {
                if s.at == q && from <= s.from && s.from < to {
                    ts.push(s.from);
                }
            }
        }
        ts.sort_unstable();
        ts.dedup();
        ts.into_iter()
            .all(|u| self.held_at(c, q, u, &skip).saturating_add(extra) <= room)
    }

    /// Earliest `t >= after` such that `v` fits in `q` over `[t, t + dur)`
    /// (`dur == Time::MAX` means an open stay `[t, MAX)`).
    pub(super) fn earliest_room(
        &self,
        c: &Ctx,
        q: PlaceAt,
        v: ValueId,
        after: Time,
        dur: Time,
        dying: &[ValueId],
    ) -> Option<Time> {
        let b = c.flow.values[v].bytes;
        if b == 0 {
            return Some(after);
        }
        let room = c.m.room(q.place);
        if b > room {
            return None;
        }
        let mut skip: Vec<ValueId> = vec![v];
        skip.extend_from_slice(dying);
        if dur == Time::MAX && self.open_at(c, q, &skip).saturating_add(b) > room {
            return None;
        }
        let max_cl = self.max_closed.get(&q).copied().unwrap_or(0);
        if after >= max_cl {
            return (self.open_at(c, q, &skip).saturating_add(b) <= room).then_some(after);
        }
        let mut cand: Vec<Time> = vec![after];
        if let Some(vs) = self.at_place.get(&q) {
            for &u in vs {
                for s in &self.stays[u] {
                    if s.at == q && s.to < Time::MAX && s.to > after {
                        cand.push(s.to);
                    }
                }
            }
        }
        cand.sort_unstable();
        cand.dedup();
        for t in cand {
            let to = if dur == Time::MAX {
                Time::MAX
            } else {
                t.saturating_add(dur)
            };
            if self.fits_interval(c, q, t, to, &[v], dying) {
                return Some(t);
            }
        }
        None
    }

    /// The first moment `v`'s bytes are at a live place instance `x` reaches.
    pub(super) fn avail(&self, c: &Ctx, v: usize, x: ExecAt) -> Option<Time> {
        if c.flow.values[v].bytes == 0 {
            return Some(match c.producer[v] {
                Some(p) => self.ops[p].map_or(0, |o| o.end),
                None => 0,
            });
        }
        self.stays[v]
            .iter()
            .filter(|s| s.to == Time::MAX && c.m.reaches(x, s.at))
            .map(|s| s.from)
            .min()
    }

    /// Values read by `o` whose last remaining reader is `o` itself and which
    /// will be freed once `o` finishes (at `max(o.end, last_use_end)`).
    pub(super) fn dying_reads(&self, c: &Ctx, o: usize) -> Vec<ValueId> {
        if c.keep_stays {
            return Vec::new();
        }
        let mut reads = c.flow.ops[o].reads.clone();
        reads.sort_unstable();
        reads.dedup();
        reads
            .into_iter()
            .filter(|&v| {
                c.flow.values[v].bytes > 0
                    && self.rem_reads[v] == 1
                    && c.end_of[v].is_none()
                    && !c.passthrough[v]
            })
            .collect()
    }

    /// Latest end time of any already-started reader of `v`, outgoing move of
    /// `v` from `q`, or open stay start of `v` at `q`.
    pub(super) fn last_use_end(&self, c: &Ctx, v: ValueId, q: PlaceAt) -> Time {
        let max_read = c.readers[v]
            .iter()
            .filter_map(|&i| self.ops[i].map(|o| o.end))
            .max()
            .unwrap_or(0);
        let max_mv = self
            .moves
            .iter()
            .filter(|mv| mv.value == v && mv.from == q)
            .map(|mv| mv.end)
            .max()
            .unwrap_or(0);
        let max_from = self.stays[v]
            .iter()
            .filter(|s| s.at == q && s.to == Time::MAX)
            .map(|s| s.from)
            .max()
            .unwrap_or(0);
        max_read.max(max_mv).max(max_from)
    }

    /// Close all stays of `v` once its last reader has started (non-results only).
    pub(super) fn free_value(&mut self, c: &Ctx, v: ValueId) {
        if c.keep_stays || c.flow.values[v].bytes == 0 || c.end_of[v].is_some() || c.passthrough[v]
        {
            return;
        }
        let max_read = c.readers[v]
            .iter()
            .filter_map(|&i| self.ops[i].map(|o| o.end))
            .max()
            .unwrap_or(0);
        for idx in 0..self.stays[v].len() {
            if self.stays[v][idx].to == Time::MAX {
                let s = self.stays[v][idx];
                let max_mv = self
                    .moves
                    .iter()
                    .filter(|mv| mv.value == v && mv.from == s.at)
                    .map(|mv| mv.end)
                    .max()
                    .unwrap_or(0);
                let to = s.from.max(max_read).max(max_mv);
                self.close_stay(v, idx, to);
            }
        }
    }
}

/// The reached place instances of `x`, nearest first: direct places, then
/// smaller rooms.
pub(super) fn near_order(c: &Ctx, x: ExecAt) -> Vec<PlaceAt> {
    let m = c.m;
    let mut ps: Vec<usize> = (0..m.places.len()).collect();
    ps.sort_by_key(|&p| (!m.places[p].direct, m.room(p), p));
    ps.into_iter().filter_map(|p| m.near(x, p)).collect()
}

/// A chain from `from` to `to` whose every edge the clock can time.
pub(super) fn timed_chain(
    c: &Ctx,
    from: PlaceAt,
    to: PlaceAt,
    bytes: u64,
) -> Option<Vec<(PlaceAt, Time)>> {
    instance_chain(c.m, from, to)?
        .into_iter()
        .map(|(e, n)| c.clock.carry(c.m, e, bytes).map(|t| (n, t.max(1))))
        .collect()
}

/// Move `v` along `chain` starting from an open stay `(src, from)`.
/// Intermediate hops close when their outgoing move completes; the final hop
/// remains open (`to = Time::MAX`).
pub(super) fn apply_chain(
    st: &St,
    c: &Ctx,
    v: usize,
    src: PlaceAt,
    from: Time,
    chain: &[(PlaceAt, Time)],
) -> Option<(Time, St)> {
    if chain.is_empty() {
        return Some((from, st.clone()));
    }
    let mut t = st.clone();
    if c.keep_stays {
        if !chain.iter().all(|&(n, _)| t.reserve_legacy(c, v, n)) {
            return None;
        }
        let mut now = from.max(t.front);
        let mut cur = src;
        for &(n, ticks) in chain {
            let end = now + ticks;
            t.moves.push(MoveAt {
                value: v,
                from: cur,
                to: n,
                start: now,
                end,
            });
            t.push_stay(
                v,
                Stay {
                    at: n,
                    from: end,
                    to: Time::MAX,
                },
            );
            now = end;
            cur = n;
        }
        return Some((now, t));
    }
    let last_idx = chain.len() - 1;
    let mut now = from;
    let mut cur = src;
    for (idx, &(n, ticks)) in chain.iter().enumerate() {
        let hold_dur = if idx == last_idx {
            Time::MAX
        } else {
            chain[idx + 1].1
        };
        let arrive = t.earliest_room(c, n, v, now + ticks, hold_dur, &[])?;
        let start = arrive - ticks;
        if idx > 0 {
            if let Some(prev) = t.stays[v].last().copied() {
                if prev.at == cur && prev.to < arrive {
                    if !t.fits_interval(c, cur, prev.to, arrive, &[v], &[]) {
                        return None;
                    }
                    let last_i = t.stays[v].len() - 1;
                    t.close_stay(v, last_i, arrive);
                }
            }
        }
        t.moves.push(MoveAt {
            value: v,
            from: cur,
            to: n,
            start,
            end: arrive,
        });
        let to = if idx == last_idx {
            Time::MAX
        } else {
            arrive + chain[idx + 1].1
        };
        t.push_stay(
            v,
            Stay {
                at: n,
                from: arrive,
                to,
            },
        );
        now = arrive;
        cur = n;
    }
    Some((now, t))
}

fn move_to(st: &mut St, c: &Ctx, v: usize, q: PlaceAt) -> bool {
    if st.stays[v].iter().any(|s| s.at == q && s.to == Time::MAX) {
        return true;
    }
    let bytes = c.flow.values[v].bytes;
    let mut sources: Vec<(PlaceAt, Time)> = st.stays[v]
        .iter()
        .filter(|s| s.to == Time::MAX)
        .map(|s| (s.at, s.from))
        .collect();
    sources.sort_by_key(|&(at, f)| (f, at));
    for (src, from) in sources {
        let Some(chain) = timed_chain(c, src, q, bytes) else {
            continue;
        };
        if let Some((_, next_st)) = apply_chain(st, c, v, src, from, &chain) {
            *st = next_st;
            return true;
        }
    }
    false
}

fn move_near(st: &mut St, c: &Ctx, v: usize, x: ExecAt) -> bool {
    if c.keep_stays {
        return near_order(c, x).into_iter().any(|q| move_to(st, c, v, q));
    }
    let bytes = c.flow.values[v].bytes;
    let mut sources: Vec<(PlaceAt, Time)> = st.stays[v]
        .iter()
        .filter(|s| s.to == Time::MAX)
        .map(|s| (s.at, s.from))
        .collect();
    sources.sort_by_key(|&(at, f)| (f, at));
    let mut best: Option<(Time, usize, u64, St)> = None;
    for q in near_order(c, x) {
        for &(src, from) in &sources {
            let Some(full_chain) = timed_chain(c, src, q, bytes) else {
                continue;
            };
            let cut = full_chain
                .iter()
                .position(|&(hop, _)| c.m.reaches(x, hop))
                .map(|pos| pos + 1);
            let tries: [&[(PlaceAt, Time)]; 2] = match cut {
                Some(len) if len < full_chain.len() => [&full_chain[..len], &full_chain[..]],
                _ => [&full_chain[..], &[]],
            };
            for chain in tries {
                if chain.is_empty() {
                    continue;
                }
                let hops = chain.len();
                let last_place = chain.last().map_or(src, |&(h, _)| h);
                if st.stays[v]
                    .iter()
                    .any(|s| s.at == last_place && s.to == Time::MAX)
                {
                    return true;
                }
                if let Some((arr, next_st)) = apply_chain(st, c, v, src, from, chain) {
                    let key = (arr, hops, c.m.room(last_place.place));
                    if best.as_ref().is_none_or(|b| key < (b.0, b.1, b.2)) {
                        best = Some((arr, hops, c.m.room(last_place.place), next_st));
                    }
                    break;
                }
            }
        }
    }
    if let Some((_, _, _, next_st)) = best {
        *st = next_st;
        return true;
    }
    false
}

/// Bring `v` to a place `x` reaches (nothing to do when it is there): from a
/// stay it has, else by way of the inputs' home.
pub(super) fn bring(st: &mut St, c: &Ctx, v: usize, x: ExecAt) -> bool {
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

/// Choose where each write of `o` goes (reserving room and, for a result, the
/// chain to its end).
pub(super) fn plan_writes(st: &mut St, c: &Ctx, o: usize, x: ExecAt) -> bool {
    let dying = st.dying_reads(c, o);
    let mut plans: Vec<WritePlan> = Vec::new();
    let mut op_add: BTreeMap<PlaceAt, u64> = BTreeMap::new();
    for &w in &c.flow.ops[o].writes {
        let bytes = c.flow.values[w].bytes;
        if bytes == 0 {
            plans.push((PlaceAt { place: 0, index: 0 }, Vec::new()));
            continue;
        }
        let mut chosen = None;
        for q in near_order(c, x) {
            let mut t = st.clone();
            if c.keep_stays {
                if !t.reserve_legacy(c, w, q) {
                    continue;
                }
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
                if !way.iter().all(|&(n, _)| t.reserve_legacy(c, w, n)) {
                    continue;
                }
                let chain = if keep { way } else { Vec::new() };
                *st = t;
                chosen = Some((q, chain));
                break;
            }
            let room_q = c.m.room(q.place);
            let same_op = op_add.get(&q).copied().unwrap_or(0);
            let open_q = t.open_at(c, q, &dying);
            if open_q.saturating_add(same_op).saturating_add(bytes) > room_q {
                continue;
            }
            let (way, is_res) = match (c.end_of[w], c.hub) {
                (Some(end), _) => (timed_chain(c, q, end, bytes), true),
                (None, Some(h)) => (
                    timed_chain(c, q, h, bytes)
                        .filter(|ch| ch.iter().all(|&(n, _)| bytes <= c.m.room(n.place)))
                        .or_else(|| (!c.strict).then(Vec::new)),
                    false,
                ),
                (None, None) => (Some(Vec::new()), false),
            };
            let Some(way) = way else {
                continue;
            };
            if is_res {
                if !way.iter().all(|&(n, _)| bytes <= c.m.room(n.place)) {
                    continue;
                }
                let end = c.end_of[w].expect("result");
                let used_end = t.result_budget.get(&end).copied().unwrap_or(0);
                if used_end.saturating_add(bytes) > c.m.room(end.place) {
                    continue;
                }
                t.result_budget.insert(end, used_end + bytes);
            }
            *op_add.entry(q).or_default() += bytes;
            let chain = if is_res { way } else { Vec::new() };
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

/// Earliest start of `o` on `x`, for `d` ticks, allowed by reads, busy
/// executors, and (when `!keep_stays`) write-place room.
pub(super) fn earliest(st: &St, c: &Ctx, o: usize, x: ExecAt, d: Time) -> Option<Time> {
    let mut t = c.flow.ops[o]
        .reads
        .iter()
        .map(|&v| st.avail(c, v, x))
        .collect::<Option<Vec<_>>>()?
        .into_iter()
        .max()
        .unwrap_or(0);
    let mut by_place: Vec<(PlaceAt, Vec<ValueId>)> = Vec::new();
    if !c.keep_stays && !st.plan[o].is_empty() {
        for (k, &w) in c.flow.ops[o].writes.iter().enumerate() {
            if c.flow.values[w].bytes == 0 {
                continue;
            }
            let q = st.plan[o][k].0;
            match by_place.iter_mut().find(|(p, _)| *p == q) {
                Some((_, ws)) => ws.push(w),
                None => by_place.push((q, vec![w])),
            }
        }
    }
    let dying = st.dying_reads(c, o);
    loop {
        if let Some(e) = st
            .ops
            .iter()
            .flatten()
            .filter(|p| c.m.covers(p.exec, x) && p.start < t + d && t < p.end)
            .map(|p| p.end)
            .min()
        {
            t = e;
            continue;
        }
        let mut bumped = false;
        for (q, ws) in &by_place {
            let land = t + d;
            let dying_now: Vec<ValueId> = dying
                .iter()
                .copied()
                .filter(|&v| st.last_use_end(c, v, *q) <= land)
                .collect();
            if !st.fits_interval(c, *q, land, Time::MAX, ws, &dying_now) {
                let finite_end = st
                    .at_place
                    .get(q)
                    .into_iter()
                    .flatten()
                    .flat_map(|&u| st.stays[u].iter())
                    .filter(|s| s.at == *q && s.to < Time::MAX && s.to > land)
                    .map(|s| s.to)
                    .min();
                let dying_end = dying
                    .iter()
                    .copied()
                    .filter(|&v| !dying_now.contains(&v))
                    .map(|v| st.last_use_end(c, v, *q))
                    .filter(|&e| e > land)
                    .min();
                let next_end = match (finite_end, dying_end) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (a, b) => a.or(b),
                }?;
                t = next_end.saturating_sub(d).max(t + 1);
                bumped = true;
                break;
            }
        }
        if !bumped {
            return Some(t);
        }
    }
}
