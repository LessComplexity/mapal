//! **A map constructor** (`docs/components/place/ARCHITECTURE.md` section 5):
//! [`place`] builds *a* valid map of a flow on a machine, not the best one.
//!
//! The placer reads the graph's own morphisms — [`Machine::reaches`],
//! [`Machine::near`], [`Machine::joins`] (through [`super::instance_chain`]),
//! [`Machine::path`] and [`Machine::room`] — and a [`Clock`]; it shares no
//! helper with `check`, which decides the laws.
//!
//! **Time-aware stay freeing & earliest-reached-hop** (ADR-0055 D5.3): by
//! default (`PlaceOpts::keep_stays == false`), every non-result stay is closed
//! once its final reader and outgoing moves have ended (intermediate move hops
//! close when their next hop ends), so place room is reused over time instead
//! of budgeted monotonically across the whole map. `bring`/`move_near` also
//! truncates chains at the earliest hop reached by the target executor. Setting
//! `PlaceOpts::keep_stays = true` preserves the legacy never-freeing behavior
//! for A/B benchmarking.

use std::collections::{BTreeMap, BTreeSet};

use super::place_state::{Ctx, St, apply_chain, bring, earliest, plan_writes};
use super::{CANNOT_RUN, CheckMode, Clock, Ends, Flow, Map, MoveAt, OpAt, Stay, Time, ValueId};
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
    /// Legacy never-freeing mode (`false`, default: time-aware stay freeing
    /// and stop-at-earliest-reached-hop; `true`: holds every stay to `span`).
    pub keep_stays: bool,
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

/// The workers: the first set and the fall-back.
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

/// The map of `flow` on `m` with the ends `ends` and the durations of `clock`.
pub fn place(flow: &Flow, m: &Machine, ends: &Ends, clock: &dyn Clock, seed: u64) -> Option<Map> {
    place_with(
        flow,
        m,
        ends,
        clock,
        PlaceOpts {
            seed,
            one_worker: false,
            keep_stays: false,
        },
    )
}

/// `place` with its options.
pub fn place_with(
    flow: &Flow,
    m: &Machine,
    ends: &Ends,
    clock: &dyn Clock,
    o: PlaceOpts,
) -> Option<Map> {
    place_keeping(flow, m, ends, &[], clock, o)
}

/// [`place_with`] keeping extra escaping values `keep` (such as loop-carried
/// next states that are also read inside the loop body) live at their target
/// place instance until the map's span.
pub fn place_keeping(
    flow: &Flow,
    m: &Machine,
    ends: &Ends,
    keep: &[(ValueId, PlaceAt)],
    clock: &dyn Clock,
    o: PlaceOpts,
) -> Option<Map> {
    let tried = place_pass(flow, m, ends, keep, clock, o, true)
        .or_else(|| place_pass(flow, m, ends, keep, clock, o, false));
    if tried.is_some() || o.keep_stays {
        return tried;
    }
    let legacy = PlaceOpts {
        keep_stays: true,
        ..o
    };
    place_pass(flow, m, ends, keep, clock, legacy, true)
        .or_else(|| place_pass(flow, m, ends, keep, clock, legacy, false))
}

fn place_pass(
    flow: &Flow,
    m: &Machine,
    ends: &Ends,
    keep: &[(ValueId, PlaceAt)],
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
    let mut producer: Vec<Option<usize>> = vec![None; flow.values.len()];
    for (i, fo) in flow.ops.iter().enumerate() {
        for &w in &fo.writes {
            producer[w] = Some(i);
        }
    }
    let mut end_of = vec![None; flow.values.len()];
    let mut passthrough = vec![false; flow.values.len()];
    for (&v, &q) in outs.iter().zip(&ends.results) {
        if producer[v].is_some() {
            end_of[v] = Some(q);
        } else {
            passthrough[v] = true;
        }
    }
    for &(v, q) in keep {
        if v >= flow.values.len()
            || q.place >= m.places.len()
            || q.index >= m.place_instances(q.place)
        {
            return None;
        }
        if producer[v].is_some() {
            end_of[v] = Some(q);
        } else {
            passthrough[v] = true;
        }
    }
    let mut readers: Vec<Vec<usize>> = vec![Vec::new(); flow.values.len()];
    let mut rem_reads = vec![0usize; flow.values.len()];
    for (i, fo) in flow.ops.iter().enumerate() {
        let mut rs = fo.reads.clone();
        rs.sort_unstable();
        rs.dedup();
        for v in rs {
            readers[v].push(i);
            rem_reads[v] += 1;
        }
    }
    let c = Ctx {
        flow,
        m,
        clock,
        producer,
        readers,
        end_of,
        passthrough,
        hub: ends.inputs.first().or(ends.results.first()).copied(),
        strict,
        keep_stays: o.keep_stays,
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
        result_budget: BTreeMap::new(),
        at_place: BTreeMap::new(),
        max_closed: BTreeMap::new(),
        rem_reads,
        plan: vec![Vec::new(); n],
        front: 0,
    };
    for (&v, &q) in ins.iter().zip(&ends.inputs) {
        let b = flow.values[v].bytes;
        if b == 0 {
            continue;
        }
        if o.keep_stays {
            if !st.reserve_legacy(&c, v, q) {
                return None;
            }
        } else {
            if !st.fits_interval(&c, q, 0, Time::MAX, &[v], &[]) {
                return None;
            }
            if c.passthrough[v] {
                *st.result_budget.entry(q).or_default() += b;
            }
        }
        st.push_stay(
            v,
            Stay {
                at: q,
                from: 0,
                to: Time::MAX,
            },
        );
    }
    let mut rng = Rng(o.seed);
    let mut started = vec![false; n];
    if o.keep_stays {
        let mut assigned: Vec<Option<(ExecAt, Time)>> = vec![None; n];
        let mut queued: Vec<(ExecAt, Time)> = Vec::new();
        while started.iter().any(|s| !s) {
            for i in 0..n {
                if started[i] || assigned[i].is_some() {
                    continue;
                }
                let enabled = flow.ops[i]
                    .reads
                    .iter()
                    .all(|&v| c.producer[v].is_none_or(|p| started[p]));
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
                        let fin = earliest(&t, &c, i, x, d)? + wait + d;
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
            let (t, i) = (0..n)
                .filter(|&i| assigned[i].is_some() && !started[i])
                .filter_map(|i| {
                    let (x, d) = assigned[i].expect("assigned");
                    earliest(&st, &c, i, x, d).map(|t| (t, i))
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
                    st.push_stay(
                        w,
                        Stay {
                            at: st.plan[i][k].0,
                            from: end,
                            to: Time::MAX,
                        },
                    );
                }
            }
        }
    } else {
        while started.iter().any(|s| !s) {
            let mut pick: Option<(Time, Time, usize, ExecAt, St)> = None;
            for i in 0..n {
                if started[i] {
                    continue;
                }
                let enabled = flow.ops[i]
                    .reads
                    .iter()
                    .all(|&v| c.producer[v].is_none_or(|p| started[p]));
                if !enabled {
                    continue;
                }
                let prod_lb = flow.ops[i]
                    .reads
                    .iter()
                    .filter_map(|&v| c.producer[v].and_then(|p| st.ops[p]).map(|o| o.end))
                    .max()
                    .unwrap_or(0);
                if pick.as_ref().is_some_and(|p| p.0 < prod_lb) {
                    continue;
                }
                let mut op_best: Option<(Time, Time, ExecAt, St)> = None;
                for tier in [&first, &fallback] {
                    let mut cands = tier.clone();
                    if o.seed != 0 {
                        for j in (1..cands.len()).rev() {
                            cands.swap(j, rng.below(j + 1));
                        }
                    }
                    for x in cands {
                        let d = clock.run(m, x, flow.ops[i].work);
                        if d >= CANNOT_RUN {
                            continue;
                        }
                        let d = d.max(1);
                        let mut t_st = st.clone();
                        let ok = flow.ops[i]
                            .reads
                            .iter()
                            .all(|&v| bring(&mut t_st, &c, v, x))
                            && plan_writes(&mut t_st, &c, i, x);
                        if !ok {
                            continue;
                        }
                        let Some(start_t) = earliest(&t_st, &c, i, x, d) else {
                            continue;
                        };
                        let fin = start_t + d;
                        if o.seed != 0 {
                            op_best = Some((start_t, fin, x, t_st));
                            break;
                        }
                        if op_best.as_ref().is_none_or(|b| (start_t, fin) < (b.0, b.1)) {
                            op_best = Some((start_t, fin, x, t_st));
                            if start_t <= prod_lb {
                                break;
                            }
                        }
                    }
                    if op_best.is_some() {
                        break;
                    }
                }
                if let Some((start_t, fin, x, t_st)) = op_best {
                    if pick
                        .as_ref()
                        .is_none_or(|p| (start_t, fin, i) < (p.0, p.1, p.2))
                    {
                        pick = Some((start_t, fin, i, x, t_st));
                        if start_t == 0 {
                            break;
                        }
                    }
                }
            }
            let (t, end, i, x, mut next_st) = pick?;
            next_st.ops[i] = Some(OpAt {
                exec: x,
                start: t,
                end,
            });
            next_st.front = next_st.front.max(t);
            started[i] = true;
            let mut reads_i = flow.ops[i].reads.clone();
            reads_i.sort_unstable();
            reads_i.dedup();
            for v in reads_i {
                next_st.rem_reads[v] = next_st.rem_reads[v].saturating_sub(1);
                if next_st.rem_reads[v] == 0 {
                    next_st.free_value(&c, v);
                }
            }
            for (k, &w) in flow.ops[i].writes.iter().enumerate() {
                if flow.values[w].bytes > 0 {
                    let q = next_st.plan[i][k].0;
                    let to = if next_st.rem_reads[w] == 0 && c.end_of[w].is_none() {
                        end
                    } else {
                        Time::MAX
                    };
                    next_st.push_stay(
                        w,
                        Stay {
                            at: q,
                            from: end,
                            to,
                        },
                    );
                }
            }
            st = next_st;
        }
    }
    let ops: Vec<OpAt> = st.ops.iter().map(|o| o.expect("started")).collect();
    let last = ops.iter().map(|o| o.end).max().unwrap_or(0);
    let mut res_jobs: Vec<(usize, ValueId, PlaceAt, Vec<(PlaceAt, Time)>)> = Vec::new();
    for i in 0..n {
        for (k, &w) in flow.ops[i].writes.iter().enumerate() {
            let (q, chain) = st.plan[i][k].clone();
            if c.end_of[w].is_none() || flow.values[w].bytes == 0 || chain.is_empty() {
                continue;
            }
            res_jobs.push((i, w, q, chain));
        }
    }
    if o.keep_stays {
        for (i, w, q, chain) in res_jobs {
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
                st.stays[w].push(Stay {
                    at: nx,
                    from: e,
                    to: Time::MAX,
                });
                now = e;
                cur = nx;
            }
        }
    } else {
        res_jobs.sort_by_key(|(_, _, _, ch)| ch.len());
        while !res_jobs.is_empty() {
            let mut progressed = false;
            let mut idx = 0;
            while idx < res_jobs.len() {
                let (i, w, q, ref chain) = res_jobs[idx];
                let start_after = last.max(ops[i].end);
                let saved_front = st.front;
                st.front = start_after;
                if let Some((_, mut next_st)) = apply_chain(&st, &c, w, q, start_after, chain) {
                    next_st.front = saved_front;
                    if let Some(first_mv_end) = next_st
                        .moves
                        .iter()
                        .rev()
                        .find(|mv| mv.value == w && mv.from == q)
                        .map(|mv| mv.end)
                    {
                        for s_idx in 0..next_st.stays[w].len() {
                            if next_st.stays[w][s_idx].at == q
                                && next_st.stays[w][s_idx].to == Time::MAX
                            {
                                next_st.close_stay(w, s_idx, first_mv_end);
                            }
                        }
                    }
                    st = next_st;
                    res_jobs.remove(idx);
                    progressed = true;
                } else {
                    st.front = saved_front;
                    idx += 1;
                }
            }
            if !progressed {
                return None;
            }
        }
    }
    let span = ops
        .iter()
        .map(|o| o.end)
        .chain(st.moves.iter().map(|m| m.end))
        .max()
        .unwrap_or(0);
    let stays = st
        .stays
        .into_iter()
        .map(|ss| {
            ss.into_iter()
                .map(|s| Stay {
                    at: s.at,
                    from: s.from,
                    to: if s.to == Time::MAX { span } else { s.to },
                })
                .collect()
        })
        .collect();
    let mut out = Map {
        ops,
        stays,
        moves: st.moves,
    };
    if !o.keep_stays {
        let old_span = out.span();
        out = out.tighten(flow, m, CheckMode::Strict);
        let new_span = out.span();
        if new_span < old_span {
            for ss in &mut out.stays {
                for s in ss {
                    if s.to == old_span {
                        s.to = new_span.max(s.from);
                    }
                }
            }
        }
    }
    Some(out)
}
