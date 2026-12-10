//! **The bridge from a program to a map** (`docs/components/place/ARCHITECTURE.md`
//! section 5; `openspec/changes/ir-map-bridge` part B): the IR's
//! [`mapal_ir::FlowPlan`] in the map's terms, the place a program's data
//! begins and ends on a profile's machine, and a map of the program there.
//!
//! Nothing here is read by an emitter: it is for tests and for whoever asks
//! for a map (ADR-0055 D5.3, first step).

use super::*;
use mapal_ir::{CategoryIr, FlowKind, FlowPlan, FuncId, ObjectId};
use mapal_place::FlowOpId;
use mapal_place::map::{Flow, FlowOp, Value};
use mapal_place::{Bound, Ends, Machine, Map, PlaceAt, UnitClock, place, place_best_keeping};

/// The tables back to the IR: object `values[v]` is the flow's value `v`;
/// `ops[o]` is the plan's step `o` (a morphism, or a collapsed loop).
///
/// The flow has more values than the plan: the **clock fences**, the flow
/// values `fences` (one range, after the plan's values), each of zero bytes.
/// They stand for no object: they say that a step of a later epoch comes
/// after a clock read, and a clock read after the steps of its epoch. The
/// plan's values are the flow's values `0..fences.start`; the operations are
/// the plan's steps one for one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlowIndex {
    pub values: Vec<ObjectId>,
    pub ops: Vec<FlowKind>,
    pub fences: std::ops::Range<usize>,
}

/// The flow of a plan in the map's terms: a value per plan value (its bytes),
/// an operation per step (reads, writes, work), in the plan's order, and the
/// clock fences. The plan's invariants are the flow's ([`Flow::check`]).
///
/// **Clock fences become dependences** (`FlowStep::epoch`, `FlowStep::clocks`:
/// the clock reads before a step, and the reads it is). The `k`-th clock read
/// of the plan (the step with `epoch <= k - 1 < epoch + clocks`; a collapsed
/// loop holding clock reads is those reads) writes a zero-byte fence `F_k`,
/// which every step of epoch `k` reads; and it reads a zero-byte value
/// `C_{k,j}` that each other step `j` of epoch `k - 1` writes (a value has
/// one writer, so one per step: the model's "a value each step writes"). A
/// value of zero bytes only
/// orders, so a map keeps every step on its side of every clock read without
/// moving anything. A loop body's plan is a plan: the same rule over its own
/// steps; a read outside the plan (before a loop, say) draws no fence in it.
pub fn flow_of(plan: &FlowPlan) -> (Flow, FlowIndex) {
    let mut flow = Flow {
        values: plan
            .values
            .iter()
            .map(|v| Value { bytes: v.bytes })
            .collect(),
        ops: plan
            .steps
            .iter()
            .map(|s| FlowOp {
                reads: s.reads.clone(),
                writes: s.writes.clone(),
                work: s.work,
            })
            .collect(),
    };
    let fences_from = flow.values.len();
    let base = flow.clone();
    // The closer of the k-th read, for each k that has one.
    let closer = |k: u32| {
        plan.steps
            .iter()
            .position(|s| s.epoch + 1 <= k && k <= s.epoch + s.clocks)
    };
    let last = plan
        .steps
        .iter()
        .map(|s| s.epoch + s.clocks)
        .max()
        .unwrap_or(0);
    let mut fence: Vec<Option<(usize, FlowOpId)>> = vec![None; last as usize + 1];
    for k in 1..=last {
        if let Some(r) = closer(k) {
            let f = flow.values.len();
            flow.values.push(Value { bytes: 0 });
            fence[k as usize] = Some((f, r));
            flow.ops[r].writes.push(f);
            // The steps of the epoch the read closes, but the read itself:
            // each writes a value of its own (a value has one writer), and
            // the read reads them all. A step that reads what the read makes
            // (through data) is after it whatever its epoch says (the epoch
            // of a step after a loop that holds a read can lag the loop's own
            // read): the data already orders it, and a fence would be a cycle.
            for (i, s) in plan.steps.iter().enumerate() {
                if i != r && s.epoch == k - 1 && !base.depends(i, r) {
                    let c = flow.values.len();
                    flow.values.push(Value { bytes: 0 });
                    flow.ops[i].writes.push(c);
                    flow.ops[r].reads.push(c);
                }
            }
        }
    }
    for (i, s) in plan.steps.iter().enumerate() {
        if let Some(Some((f, r))) = fence.get(s.epoch as usize) {
            // (The same exception: a step the read itself reads from is
            // before it.)
            if !base.depends(*r, i) {
                flow.ops[i].reads.push(*f);
            }
        }
    }
    let index = FlowIndex {
        values: plan.values.iter().map(|v| v.object).collect(),
        ops: plan.steps.iter().map(|s| s.kind).collect(),
        fences: fences_from..flow.values.len(),
    };
    (flow, index)
}

/// **Where a program's data is before it runs, and where its results go**, on
/// the machine `m` of profile `p`: a CPU machine's `ram`, a GPU machine's
/// `host`. The one piece of translation knowledge the bridge holds.
pub fn home_of(p: &TargetProfile, m: &Machine) -> PlaceAt {
    let place = match p.gpu() {
        Some(_) => HOST,
        None => machine_cpu::RAM,
    };
    debug_assert!(place < m.places.len(), "the home is a place of the machine");
    PlaceAt { place, index: 0 }
}

/// The memory the machine's executors work out of: a GPU machine's `dram`
/// (the host memory is behind the link, no executor reaches it), a CPU's
/// `ram`. Where a result may stay instead of coming home (the link carries
/// bytes both ways, so home is always possible).
pub fn device_of(p: &TargetProfile, _m: &Machine) -> PlaceAt {
    let place = match p.gpu() {
        Some(_) => DRAM,
        None => machine_cpu::RAM,
    };
    PlaceAt { place, index: 0 }
}

/// A function's flow, its machine, the ends and a map of it.
#[derive(Clone, Debug)]
pub struct Mapped {
    pub flow: Flow,
    pub index: FlowIndex,
    pub machine: Machine,
    pub ends: Ends,
    pub map: Map,
}

/// Why [`place`] found no map of a program on a machine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Why {
    /// The profile has no machine.
    NoMachine,
    /// The plan's flow is not a flow (`Flow::check`).
    BadFlow(String),
    /// `place` found no map. `unit_clock`: it finds one with `UnitClock`
    /// (the facts' time, not the shape, refuses); `returns`: the machine has
    /// a path from where its executors work to the results' end (`false`:
    /// results cannot come back).
    NoMap { unit_clock: bool, returns: bool },
}

/// The bridge with every end given: the flow of `plan`, the machine `m`, the
/// inputs at `inputs`, the results at `results`, a map by [`place_best_keeping`]
/// with the facts' clock (`FactClock`, the values).
pub fn map_on(
    plan: &FlowPlan,
    p: &TargetProfile,
    m: &Machine,
    inputs: PlaceAt,
    results: PlaceAt,
) -> Result<Mapped, Why> {
    map_body_on(plan, &[], p, m, inputs, results)
}

/// [`map_on`] for a loop body whose `carried` pairs `(begin, next)` keep each
/// `next` value live at `results` through the trip's span even when another
/// step inside the body also reads `next`.
pub fn map_body_on(
    plan: &FlowPlan,
    carried: &[(usize, usize)],
    p: &TargetProfile,
    m: &Machine,
    inputs: PlaceAt,
    results: PlaceAt,
) -> Result<Mapped, Why> {
    let (flow, index) = flow_of(plan);
    flow.check().map_err(|e| Why::BadFlow(format!("{e:?}")))?;
    let mut ends = Ends::at(&flow, inputs);
    ends.results = vec![results; ends.results.len()];
    let keep: Vec<(usize, PlaceAt)> = carried.iter().map(|&(_, next)| (next, results)).collect();
    match place_best_keeping(&flow, m, &ends, &keep, Bound::Value) {
        Some((map, _)) => Ok(Mapped {
            flow,
            index,
            machine: m.clone(),
            ends,
            map,
        }),
        None => {
            let unit_clock = place(&flow, m, &ends, &UnitClock, 0).is_some();
            let from = device_of(p, m).place;
            let returns = from == results.place || m.path(from, results.place).is_some();
            Err(Why::NoMap {
                unit_clock,
                returns,
            })
        }
    }
}

/// [`map_on`] on the profile's own machine.
pub fn map_in(
    ir: &CategoryIr,
    f: FuncId,
    p: &TargetProfile,
    inputs: PlaceAt,
    results: PlaceAt,
) -> Result<Mapped, Why> {
    let m = machine_of(p).ok_or(Why::NoMachine)?;
    map_on(&ir.flow_plan(f), p, &m, inputs, results)
}

/// **The bridge**: a cost-guided, tightened map of function `f` on the
/// profile's machine graph ([`place_best`], with time-aware stay freeing),
/// inputs and results at its [`home_of`]. `None`: [`place_best`] found none
/// ([`map_in`] says why).
pub fn map_of(ir: &CategoryIr, f: FuncId, p: &TargetProfile) -> Option<Mapped> {
    let m = machine_of(p)?;
    let home = home_of(p, &m);
    map_in(ir, f, p, home, home).ok()
}
