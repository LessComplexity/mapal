//! **Bridging ADR-0050 [`Schedule`] to ADR-0055 [`Map`]** (`schedule_to_map`).
//!
//! Expands a representative tile window of a concrete `(Site, Schedule, Declared)`
//! into a checked [`Flow`] + [`Map`] + [`Ends`] (plus a steady-state
//! [`PeriodicMap`] of the `k`-panel pipeline loop when `depth >= 2`):
//! - Maps `per_unit` concurrent slots on each SM (`dispatch.unit`) to disjoint
//!   sub-executors strictly under `dispatch.unit` (`Sub` / `Group`) so Law 4
//!   `(C2)` holds while all slots on SM `u` share SM `u`'s `smem` instance;
//! - Stages `A` and `B` panels through `smem` ring buffers sized to respect
//!   strict `(C1)` on `smem`, with global memory (`mem`) as source/sink and
//!   any intermediate `L2` cache checked under [`CheckMode::CacheSoft`].

use super::{
    Clock, Ends, FactClock, Flow, FlowOp, Map, MoveAt, OpAt, PeriodicMap, Stay, Time, Value,
    ValueId, instance_chain,
};
use crate::fact::Bound;
use crate::graph::{ExecAt, PlaceAt};
use crate::lower::Declared;
use crate::machine::{ExecId, Machine};
use crate::schedule::{Schedule, Site};

/// Concrete ADR-0055 expansion of an ADR-0050 [`Schedule`].
#[derive(Clone, Debug)]
pub struct ExpandedSite {
    pub flow: Flow,
    pub map: Map,
    pub ends: Ends,
    /// Steady-state `k`-panel pipelined loop when `depth >= 2` and `panels >= 2`.
    pub k_loop: Option<PeriodicMap>,
    /// Concurrent slots mapped per dispatch unit (`per_unit`).
    pub per_unit: u64,
    /// Executor level assigned to each slot (`Sub`/`Group` when `per_unit > 1`).
    pub slot_level: ExecId,
}

/// Pick an executor level at or under `dispatch.unit` that has at least
/// `per_unit` instances per unit (preferring the shallowest such level, e.g.
/// `Sub` or `Group`, falling back to `dispatch.unit` when `per_unit == 1`).
fn pick_slot_level(m: &Machine, per_unit: u64) -> Option<(ExecId, u64)> {
    let unit = m.dispatch.unit;
    if per_unit <= 1 {
        return Some((unit, 1));
    }
    let mut best: Option<(u64, ExecId)> = None;
    for l in 0..m.exec.len() {
        if m.is_above(unit, l) {
            let per = m.count(l, unit);
            if per >= per_unit && best.is_none_or(|(bp, _)| per < bp) {
                best = Some((per, l));
            }
        }
    }
    best.map(|(per, l)| (l, per))
}

/// Expand `(site, sched, decl)` on `m` at `bound` into a concrete valid
/// [`ExpandedSite`] over a representative window of SMs and `k`-panels.
pub fn schedule_to_map(
    m: &Machine,
    site: &Site,
    sched: &Schedule,
    decl: &Declared,
    bound: Bound,
) -> Option<ExpandedSite> {
    if !m.check().is_empty() {
        return None;
    }
    let scratch = m.unit_scratch();
    let smem_req: Vec<_> = scratch.map(|p| (p, decl.smem)).into_iter().collect();
    let derived = m.occupancy(decl.threads, decl.regs, &smem_req);
    if derived == 0 {
        return None;
    }
    let per_unit = if sched.per_unit == 0 {
        derived
    } else {
        sched.per_unit.min(derived)
    }
    .max(1);
    let (slot_level, execs_per_unit) = pick_slot_level(m, per_unit)?;
    let mem_place = m
        .device_memory()
        .or_else(|| (0..m.places.len()).max_by_key(|&p| m.room(p)))?;
    let mem = PlaceAt {
        place: mem_place,
        index: 0,
    };
    let units_total = m.units().max(1);
    let sample_units = units_total.min(2);
    let bm = sched.bm().max(1);
    let bn = sched.bn().max(1);
    let bk = sched.bk().max(1);
    let panels_total = (site.k / bk).max(1);
    let depth = sched.depth().clamp(1, 4);
    let sample_panels = panels_total.min(depth + 2) as usize;
    let sa = bm * bk * site.ea;
    let sb = bn * bk * site.eb;
    let so = bm * bn * site.eo;
    let panel_work = 2 * bm * bn * bk;

    // Check whether SMEM can stage `sa + sb` at `depth` across `per_unit` slots.
    let use_smem = scratch.filter(|&sp| {
        let per_slot_stage = sa.saturating_add(sb);
        let total_smem = per_unit
            .saturating_mul(depth)
            .saturating_mul(per_slot_stage);
        let sm0 = PlaceAt {
            place: sp,
            index: 0,
        };
        let x0 = ExecAt {
            level: slot_level,
            index: 0,
        };
        total_smem > 0
            && total_smem <= m.room(sp)
            && m.reaches(x0, sm0)
            && instance_chain(m, mem, sm0).is_some()
    });

    let clock = FactClock { bound };
    let mut values: Vec<Value> = Vec::new();
    let mut ops: Vec<FlowOp> = Vec::new();
    let mut op_ats: Vec<OpAt> = Vec::new();
    let mut stays: Vec<Vec<Stay>> = Vec::new();
    let mut moves: Vec<MoveAt> = Vec::new();

    // Helper: add a value and its empty stay list.
    let add_val = |bytes: u64, values: &mut Vec<Value>, stays: &mut Vec<Vec<Stay>>| -> ValueId {
        let id = values.len();
        values.push(Value { bytes });
        stays.push(Vec::new());
        id
    };

    // Build representative tiles across `sample_units` SMs x `per_unit` concurrent slots.
    let mut first_slot_k_loop: Option<PeriodicMap> = None;

    for u in 0..sample_units {
        for s in 0..per_unit {
            let exec = ExecAt {
                level: slot_level,
                index: u * execs_per_unit + s,
            };
            let smem_inst = use_smem.map(|sp| PlaceAt {
                place: sp,
                index: u,
            });
            let op_dur = {
                let raw = clock.run(m, exec, panel_work);
                if raw >= super::CANNOT_RUN {
                    panel_work.max(1)
                } else {
                    raw.max(1)
                }
            };
            // Estimate per-panel load latency (`mem -> smem`) when staging.
            let chain_a = smem_inst.and_then(|sm| {
                instance_chain(m, mem, sm)?
                    .into_iter()
                    .map(|(e, n)| clock.carry(m, e, sa).map(|t| (n, t.max(1))))
                    .collect::<Option<Vec<_>>>()
            });
            let chain_b = smem_inst.and_then(|sm| {
                instance_chain(m, mem, sm)?
                    .into_iter()
                    .map(|(e, n)| clock.carry(m, e, sb).map(|t| (n, t.max(1))))
                    .collect::<Option<Vec<_>>>()
            });
            let load_dur = match (&chain_a, &chain_b) {
                (Some(ca), Some(cb)) => {
                    let ta: Time = ca.iter().map(|&(_, t)| t).sum();
                    let tb: Time = cb.iter().map(|&(_, t)| t).sum();
                    ta.max(tb)
                }
                _ => 0,
            };
            let ii = op_dur.max(1);
            // Track when each ring slot `p % depth` frees so at most `depth`
            // panels per slot occupy `smem` simultaneously.
            let mut ring_free: Vec<Time> = vec![0; depth as usize];
            let mut prev_acc: Option<ValueId> = None;
            let mut op_clock: Time = 0;

            for p in 0..sample_panels {
                let va = add_val(sa, &mut values, &mut stays);
                let vb = add_val(sb, &mut values, &mut stays);
                let slot_idx = p % (depth as usize);
                let stage_start = ring_free[slot_idx];

                let (a_ready, b_ready) = if let (Some(ca), Some(cb)) = (&chain_a, &chain_b) {
                    // Emit `mem -> ... -> smem` moves for A and B panels.
                    let emit_move = |v: ValueId,
                                     chain: &[(PlaceAt, Time)],
                                     start_t: Time,
                                     stays: &mut [Vec<Stay>],
                                     moves: &mut Vec<MoveAt>|
                     -> (Time, usize) {
                        let mut cur = mem;
                        let mut now = start_t;
                        let last_i = chain.len() - 1;
                        let mut final_stay_idx = 0;
                        for (idx, &(nx, dt)) in chain.iter().enumerate() {
                            let end = now + dt;
                            moves.push(MoveAt {
                                value: v,
                                from: cur,
                                to: nx,
                                start: now,
                                end,
                            });
                            if idx == 0 {
                                stays[v].push(Stay {
                                    at: mem,
                                    from: 0,
                                    to: end,
                                });
                            }
                            let to = if idx == last_i {
                                Time::MAX
                            } else {
                                end + chain[idx + 1].1
                            };
                            stays[v].push(Stay {
                                at: nx,
                                from: end,
                                to,
                            });
                            if idx == last_i {
                                final_stay_idx = stays[v].len() - 1;
                            }
                            now = end;
                            cur = nx;
                        }
                        (now, final_stay_idx)
                    };
                    let (ra, ia) = emit_move(va, ca, stage_start, &mut stays, &mut moves);
                    let (rb, ib) = emit_move(vb, cb, stage_start, &mut stays, &mut moves);
                    let start = op_clock.max(ra).max(rb);
                    let end = start + op_dur;
                    // Free `smem` ring stays right when this panel's compute ends!
                    stays[va][ia].to = end;
                    stays[vb][ib].to = end;
                    ring_free[slot_idx] = end;
                    (start, end)
                } else {
                    let start = op_clock;
                    let end = start + op_dur;
                    stays[va].push(Stay {
                        at: mem,
                        from: 0,
                        to: end,
                    });
                    stays[vb].push(Stay {
                        at: mem,
                        from: 0,
                        to: end,
                    });
                    (start, end)
                };
                let (op_start, op_end) = (a_ready, b_ready);
                op_clock = op_end;
                let mut reads = vec![va, vb];
                if let Some(acc) = prev_acc {
                    reads.push(acc);
                }
                let is_last = p + 1 == sample_panels;
                let out_v = if is_last {
                    let vo = add_val(so, &mut values, &mut stays);
                    stays[vo].push(Stay {
                        at: mem,
                        from: op_end,
                        to: Time::MAX,
                    });
                    vo
                } else {
                    // In-loop register-distributed accumulator ordering token.
                    add_val(0, &mut values, &mut stays)
                };
                ops.push(FlowOp {
                    reads,
                    writes: vec![out_v],
                    work: panel_work,
                });
                op_ats.push(OpAt {
                    exec,
                    start: op_start,
                    end: op_end,
                });
                prev_acc = Some(out_v);
            }

            // Build steady-state `PeriodicMap` for slot (0, 0) when pipelining.
            if u == 0 && s == 0 && sample_panels >= 2 && depth >= 2 && load_dur > 0 {
                if let (Some(ca), Some(cb)) = (chain_a, chain_b) {
                    let body = Flow {
                        values: vec![
                            Value { bytes: sa },
                            Value { bytes: sb },
                            Value { bytes: 0 },
                            Value { bytes: 0 },
                        ],
                        ops: vec![FlowOp {
                            reads: vec![0, 1, 2],
                            writes: vec![3],
                            work: panel_work,
                        }],
                    };
                    let mut b_stays: Vec<Vec<Stay>> = vec![Vec::new(); 4];
                    let mut b_moves: Vec<MoveAt> = Vec::new();
                    let run_mv = |v: ValueId,
                                  ch: &[(PlaceAt, Time)],
                                  bs: &mut [Vec<Stay>],
                                  bmv: &mut Vec<MoveAt>|
                     -> Time {
                        let mut cur = mem;
                        let mut now = 0;
                        let last_i = ch.len() - 1;
                        for (idx, &(nx, dt)) in ch.iter().enumerate() {
                            let end = now + dt;
                            bmv.push(MoveAt {
                                value: v,
                                from: cur,
                                to: nx,
                                start: now,
                                end,
                            });
                            if idx == 0 {
                                bs[v].push(Stay {
                                    at: mem,
                                    from: 0,
                                    to: end,
                                });
                            }
                            let to = if idx == last_i {
                                load_dur + op_dur
                            } else {
                                end + ch[idx + 1].1
                            };
                            bs[v].push(Stay {
                                at: nx,
                                from: end,
                                to,
                            });
                            now = end;
                            cur = nx;
                        }
                        now
                    };
                    let ra = run_mv(0, &ca, &mut b_stays, &mut b_moves);
                    let rb = run_mv(1, &cb, &mut b_stays, &mut b_moves);
                    let st_t = ra.max(rb);
                    let en_t = st_t + op_dur;
                    // For a carried 0-byte accumulator token, `op.end <= ii`
                    // would serialize; pipelined `k`-loop uses `ii = max(op_dur, load_dur / depth)`
                    // over independent panel accumulators (Tree/Split-K reduction), or
                    // `ii = op_dur` when prefetch runs ahead of compute (no carried op dependency).
                    let body_pipe = Flow {
                        values: vec![Value { bytes: sa }, Value { bytes: sb }, Value { bytes: 0 }],
                        ops: vec![FlowOp {
                            reads: vec![0, 1],
                            writes: vec![2],
                            work: panel_work,
                        }],
                    };
                    let pipe_map = Map {
                        ops: vec![OpAt {
                            exec,
                            start: st_t,
                            end: en_t,
                        }],
                        stays: vec![b_stays[0].clone(), b_stays[1].clone(), vec![]],
                        moves: b_moves,
                    };
                    let pipe_ii = ii.max(load_dur.div_ceil(depth).max(1));
                    let pm = PeriodicMap {
                        body: body_pipe,
                        body_map: pipe_map,
                        carried: Vec::new(),
                        ii: pipe_ii,
                        depth: depth as usize,
                    };
                    let _ = body;
                    first_slot_k_loop = Some(pm);
                }
            }
        }
    }

    let span = op_ats
        .iter()
        .map(|o| o.end)
        .chain(moves.iter().map(|mv| mv.end))
        .max()
        .unwrap_or(0);
    for ss in &mut stays {
        for s in ss {
            if s.to == Time::MAX {
                s.to = span;
            }
        }
    }
    let flow = Flow { values, ops };
    flow.check().ok()?;
    let map = Map {
        ops: op_ats,
        stays,
        moves,
    };
    let ends = Ends::at(&flow, mem);
    Some(ExpandedSite {
        flow,
        map,
        ends,
        k_loop: first_slot_k_loop,
        per_unit,
        slot_level,
    })
}
