//! **One evaluator for every schedule** (ADR-0050 D4) — **the cost model's
//! pipeline calculation** over the primitives (`cost-model.md`): every term
//! reads a measured or declared fact ([`Machine::cost`]: a primitive's rate,
//! its one use's latency and the concurrency that saturates it).
//!
//! - **a trip's steady state** — the slowest of compute (the operation at
//!   its measured efficiency for the resident groups), issue (the declared
//!   counts against the pipes), the scratchpad's fragment loads, and every
//!   mover: the panels into the unit by the declared mover (its rate, or —
//!   where the ring keeps less than its loaded latency × rate in flight —
//!   latency × work ÷ in flight), the device cache's feed, and the memory's
//!   pages by each operand's run and the rows the units stream at once
//!   ([`Flow`], [`steady`]);
//! - **a wave** — each piece's fill (the ring's first stage at its loaded
//!   latency) + trips × (steady + the declared barriers at their measured
//!   cost) + the drain (the last trip's shorter half) + the result's
//!   movement: the epilogue's stores and the partial adds at their measured
//!   rates, after the loop where the lowering declares it so ([`pipeline`]);
//! - **the grid** — its waves on the busiest unit (whole waves and the tail,
//!   each at its own residency) by the traversal: ordered, split, the walk
//!   and the hybrid's phases (misses by distinct bytes, [`crate::reuse`]);
//! - **fixed** — the zero pass, the workspace's reduce and the launches.
//!
//! No term reads a fit of a kernel's time; a marked fact read is named in
//! [`Terms::marked`].

use crate::fact::Bound;
use crate::lower::{Declared, Move};
use crate::machine::{Class, EffPoint, Machine, Pattern, PlaceId, PrimOf, Start};
use crate::reuse::{self, Grid, Order, Reads};
use crate::schedule::{Comb, Schedule, Site, Traversal};

/// **Evaluate** schedule `x` of site `s` on machine `m` with its lowering's
/// declared counts `d`, every fact at bound `b`.
pub fn evaluate(m: &Machine, s: &Site, x: &Schedule, d: &Declared, b: Bound) -> Terms {
    evaluate_at(m, s, x, d, Corner::all(b), false)
}

/// [`evaluate`] at corner `c`: each fact group at its own bound.
pub fn evaluate_corner(m: &Machine, s: &Site, x: &Schedule, d: &Declared, c: Corner) -> Terms {
    evaluate_at(m, s, x, d, c, false)
}

/// **The evaluation's floor** (the search's cheap admissible bound, D5):
/// [`evaluate`] with the device cache missing every operand byte exactly
/// once — no term falls as misses rise (memory bytes, the miss ratio's
/// latency: a miss waits at least a hit's, and fill), so no schedule's time
/// is below it (`place_replay.rs` test `place_floor_is_admissible`, every
/// replay arm); it skips the reuse closed forms (a walk's per-reader
/// windows).
pub fn evaluate_floor(m: &Machine, s: &Site, x: &Schedule, d: &Declared, b: Bound) -> Terms {
    evaluate_at(m, s, x, d, Corner::all(b), true)
}

fn evaluate_at(m: &Machine, s: &Site, x: &Schedule, d: &Declared, c: Corner, floor: bool) -> Terms {
    let mut t = Terms::default();
    let mark = |t: &mut Terms, what: String| {
        if !t.marked.contains(&what) {
            t.marked.push(what);
        }
    };
    let units = m.units().max(1);
    let scratch = m.unit_scratch();
    let bytes: Vec<_> = scratch.map(|p| (p, d.smem)).into_iter().collect();
    let derived = m.occupancy(d.threads, d.regs, &bytes);
    if derived == 0 {
        t.infeasible = format!(
            "footprint: {} lanes x {} regs, {} B scratch fit no slot",
            d.threads, d.regs, d.smem
        );
        t.ns = f64::INFINITY;
        return t;
    }
    let u = if x.per_unit == 0 {
        derived
    } else {
        x.per_unit.min(derived)
    };
    let w = units * u;
    t.per_unit = u;
    t.slots = w;
    let op = &m.ops[x.op];
    let ghz = m.ghz(c.compute);
    if m.dispatch.clock_khz.marked() {
        mark(&mut t, "dispatch.clock_khz".into());
    }
    let (bm, bn, bk) = (x.bm().max(1), x.bn().max(1), x.bk().max(1));
    let batch = s.batch.max(1);
    let (gx, gy) = (s.n / bn, batch * (s.m / bm));
    let tiles = gx * gy;
    let panels = (s.k / bk).max(1);
    if tiles == 0 {
        t.infeasible = "no tile divides the site".into();
        t.ns = f64::INFINITY;
        return t;
    }
    let (sa, sb, so) = (bm * bk * s.ea, bn * bk * s.eb, bm * bn * s.eo);
    // The device cache and the memory behind it.
    let cache = m.device_cache();
    let mem = m.device_memory();
    let pattern = match x.trav {
        Traversal::Walk { .. } | Traversal::Hybrid { .. } => Pattern::Rotated,
        _ => Pattern::Cyclic,
    };
    let keep_f = cache
        .and_then(|c| m.places[c].cache())
        .map(|c| c.keep.of(pattern));
    let keep = keep_f.map_or(0, |k| k.rate(c.cache));
    if keep_f.is_some_and(|k| k.marked()) {
        mark(&mut t, format!("keep.{pattern:?}"));
    }
    t.keep = keep;
    let dram_bw = mem
        .and_then(|p| m.reach(p, crate::machine::ExecKind::Device))
        .map(|r| {
            if r.total_bytes_per_ns.marked() {
                mark(&mut t, "memory.bw".into());
            }
            r.total_bytes_per_ns.rate(c.memory)
        })
        .unwrap_or(1.0)
        .max(1e-9);
    let (cache_bw, unit_bw) = cache
        .map(|p| {
            let b = c.cache;
            let dev = m.reach(p, crate::machine::ExecKind::Device);
            let unit = m.reach(p, crate::machine::ExecKind::Unit);
            if dev.is_some_and(|r| r.total_bytes_per_ns.marked())
                || unit.is_some_and(|r| r.bytes_per_ns.marked())
            {
                mark(&mut t, "cache.bw".into());
            }
            (
                dev.map_or(f64::INFINITY, |r| r.total_bytes_per_ns.rate(b)),
                unit.map_or(f64::INFINITY, |r| r.bytes_per_ns.rate(b)),
            )
        })
        .unwrap_or((f64::INFINITY, f64::INFINITY));
    // Start timing: a measured start is read; an unmeasured one is the
    // worse of the two at the slow bound, the better at the fast one.
    let starts: Vec<Start> = match (m.dispatch.start_src.marked(), c.dispatch) {
        (false, _) | (true, Bound::Value) => vec![m.dispatch.start],
        (true, _) => {
            mark(&mut t, "dispatch.start".into());
            vec![Start::Lockstep, Start::Stagger]
        }
    };
    let grid = |order: Order, zero: bool| Grid {
        gx,
        gy,
        panels,
        slots: w,
        sa,
        sb,
        so,
        order,
        zero,
    };
    let (s_parts, atomic) = match x.trav {
        Traversal::Split { s, comb, .. } => (s.max(1), comb == Comb::Atomic),
        _ => (1, false),
    };
    let zero = matches!(
        x.trav,
        Traversal::Split {
            comb: Comb::Atomic,
            ..
        } | Traversal::Walk { .. }
            | Traversal::Hybrid { .. }
    );
    let reads_of = |start: Start| -> Reads {
        let h = x.trav.raster();
        let order = match (x.trav, start) {
            (Traversal::Walk { h, ctas, iters }, _) => Order::Walk { h, ctas, iters },
            (Traversal::Hybrid { h, ctas, iters }, _) => Order::Hybrid { h, ctas, iters },
            (_, Start::Lockstep) => Order::Lockstep {
                h,
                s: s_parts,
                atomic,
            },
            (_, Start::Stagger) => Order::Stagger {
                h,
                s: s_parts,
                atomic,
            },
        };
        // The zero pass streams the output through the cache first.
        reuse::reads(&grid(order, zero), keep)
    };
    let out_bytes = batch * s.m * s.n * s.eo;
    // The zero pass's bytes: the whole output, or a hybrid's prefix where
    // its whole pieces store (the walked tiles are the raster order's first
    // `tiles − whole`: the lowering's layout); none without one.
    let zeroed = match x.trav {
        _ if !zero => 0,
        Traversal::Hybrid { h, .. } if d.whole_stores => {
            let whole = tiles / w * w;
            let h = h.max(1);
            let rows = (bm * h * (tiles - whole).div_ceil(gx * h)).min(batch * s.m);
            rows * s.n * s.eo
        }
        _ => out_bytes,
    };
    // Warm operands (resident from the previous call: `residence_plan`):
    // their first reads find them where they, and the zero pass streamed
    // through the cache ahead of the kernel, fit the keep — `a` first.
    // When `a` and `b` alias one buffer (`alias_ab`), their shared bytes count
    // once against the keep (`PMap.rename_valid`).
    let once_a = gy * panels * sa;
    let once_b = gx * panels * sb;
    let warm = if s.alias_ab {
        let shared = once_a.max(once_b);
        if (s.warm[0] || s.warm[1]) && zeroed + shared <= keep {
            [true, true]
        } else {
            [false, false]
        }
    } else {
        let mut held = zeroed;
        let mut w = [false; 2];
        for (i, once) in [(0, once_a), (1, once_b)] {
            if s.warm[i] && held + once <= keep {
                held += once;
                w[i] = true;
            }
        }
        w
    };
    // Per phase (a hybrid's waves and its walk; one phase else): the misses
    // by the closed form, or every operand slice once on the floor, less
    // each warm operand's first reads in that phase.
    let hybrid = match x.trav {
        Traversal::Hybrid { h, ctas, iters } => Some((h, ctas, iters)),
        _ => None,
    };
    let mut phase_reads: Vec<Reads> = match (floor, hybrid) {
        (true, None) => vec![Reads {
            a: once_a,
            b: once_b,
            out: tiles * so,
        }],
        (true, Some((h, ..))) => {
            let (wv, tl) = reuse::hybrid_first(
                &grid(
                    Order::Walk {
                        h,
                        ctas: 0,
                        iters: 0,
                    },
                    false,
                ),
                h,
            );
            vec![wv, tl]
        }
        (false, Some((h, ctas, iters))) => {
            let (wv, tl) = reuse::hybrid_split(&grid(Order::Hybrid { h, ctas, iters }, zero), keep);
            vec![wv, tl]
        }
        (false, None) => vec![
            starts
                .iter()
                .map(|&st| reads_of(st))
                .max_by_key(|r| match c.dispatch {
                    Bound::Fast => u64::MAX - r.operands(),
                    _ => r.operands(),
                })
                .unwrap_or_default(),
        ],
    };
    let firsts: Vec<Reads> = match hybrid {
        Some((h, ..)) => {
            let (wv, tl) = reuse::hybrid_first(
                &grid(
                    Order::Walk {
                        h,
                        ctas: 0,
                        iters: 0,
                    },
                    false,
                ),
                h,
            );
            vec![wv, tl]
        }
        None => vec![Reads {
            a: once_a,
            b: once_b,
            out: 0,
        }],
    };
    for (r, f) in phase_reads.iter_mut().zip(&firsts) {
        if warm[0] {
            r.a = r.a.saturating_sub(f.a);
        }
        if warm[1] {
            r.b = r.b.saturating_sub(f.b);
        } else if s.alias_ab {
            // Shared input buffer read once on first touch (both `floor` and
            // `actual` drop the same `min(f.a, f.b)`, preserving admissibility).
            r.b = r.b.saturating_sub(f.a.min(f.b));
        }
    }
    // Cluster TMA multicast (`x.multicast`, `x.cluster`): each cluster of `c`
    // slots fetches a multicasted operand once from L2/memory instead of `c`
    // times, dividing re-reads beyond the cold-miss floor `once_a` / `once_b`
    // (preserving `evaluate_floor <= evaluate`) and dividing per-panel L2 feed.
    let mc_a = if x.multicast[0] {
        x.cluster[0].max(1)
    } else {
        1
    };
    let mc_b = if x.multicast[1] {
        x.cluster[1].max(1)
    } else {
        1
    };
    if !floor && (mc_a > 1 || mc_b > 1) && phase_reads.len() == 1 {
        let r = &mut phase_reads[0];
        if mc_a > 1 {
            let base_a = if warm[0] { 0 } else { once_a };
            r.a = base_a + r.a.saturating_sub(base_a) / mc_a;
        }
        if mc_b > 1 {
            let base_b = if warm[1] { 0 } else { once_b };
            r.b = base_b + r.b.saturating_sub(base_b) / mc_b;
        }
    }
    let reads = phase_reads.iter().fold(Reads::default(), |a, r| Reads {
        a: a.a + r.a,
        b: a.b + r.b,
        out: a.out + r.out,
    });
    t.reads = reads;
    let epi_bytes = batch * s.m * s.n * s.epi;
    // The output: stored once; partial adds past the keep read and write it
    // again from memory each partition.
    let out_fits = out_bytes <= keep;
    let rmw = match x.trav {
        Traversal::Split {
            comb: Comb::Atomic,
            s,
            ..
        } if !out_fits => 2 * s * out_bytes,
        _ => 0,
    };
    let ws_bytes = match x.trav {
        Traversal::Split {
            comb: Comb::Workspace,
            s,
            ..
        } => s * out_bytes,
        _ => 0,
    };
    let dram_bytes = reads.operands() + out_bytes + epi_bytes + rmw;
    t.dram_bytes = dram_bytes;
    // The operation's rate a unit and its efficiency.
    if op.rate.marked() {
        mark(&mut t, format!("op.{}.rate", op.name));
    }
    let rate_unit = op.rate.rate(c.compute) * ghz; // flops / ns
    let groups_per_sub = |slots: u64| (slots * d.groups) as f64 / m.subs().max(1) as f64;
    let eff_at = |t: &mut Terms, slots: u64| -> f64 {
        let (e, rule) = efficiency(m, x.op, d.chains as f64, groups_per_sub(slots), c.compute);
        let what = format!("op.{}.eff", op.name);
        if rule && !t.marked.contains(&what) {
            t.marked.push(what);
        }
        e.max(1e-3)
    };
    let issue_ns = |trips: f64| -> f64 {
        // Per class against its pipe, and every class against the unit's
        // dispatch (one group-instruction a scheduler a clock).
        let mut worst: f64 = 0.0;
        let mut all = 0.0;
        for (class, n) in &d.issue {
            all += n;
            if let Some(p) = m.pipe(*class) {
                worst = worst.max(trips * n / (p.per_clk.rate(c.compute) * ghz));
            }
        }
        worst.max(trips * all / (m.subs().max(1) as f64 * ghz))
    };
    // ---- the cost model's primitives at their corners ----
    // A cost read from a marked fact is marked by its term; one borrowed
    // from a neighbouring measured row names that row (`term<-row`).
    let mark_cost = |t: &mut Terms, what: &str, c: &crate::machine::Cost| {
        let what = match c.borrowed {
            Some(row) => format!("{what}<-{row}"),
            None => what.to_string(),
        };
        if c.marked && !t.marked.iter().any(|x| *x == what) {
            t.marked.push(what);
        }
    };
    // The panels' mover from the cache (its unit rate, loaded latency) and
    // from the memory (loaded latency).
    let mover = |from: PlaceId, b: Bound| {
        let of = match d.mover {
            Move::Load(w) => PrimOf::Load { from, bytes: w },
            Move::Bulk(w) => PrimOf::Bulk { from, bytes: w },
            Move::Copy(w) => PrimOf::Copy { from, bytes: w },
            Move::Unsaid => PrimOf::Copy { from, bytes: 16 },
        };
        m.cost(of, b)
    };
    let (mv_cache, mv_mem) = match (cache, mem) {
        (Some(cp), Some(mp)) => (mover(cp, c.cache), mover(mp, c.memory)),
        (Some(cp), None) => (mover(cp, c.cache), mover(cp, c.cache)),
        (None, Some(mp)) => (mover(mp, c.memory), mover(mp, c.memory)),
        (None, None) => {
            let z = crate::machine::Cost {
                rate: f64::INFINITY,
                latency: 0.0,
                loaded: 0.0,
                marked: false,
                borrowed: None,
            };
            (z, z)
        }
    };
    mark_cost(&mut t, "prim.mover.cache", &mv_cache);
    mark_cost(&mut t, "prim.mover.memory", &mv_mem);
    // A miss's path is a hit's and then the memory's: a request that misses
    // waits at least what a hit waits (the memory's measured knee sits at
    // its own concurrency, the cache's at its own — on a part whose cache
    // knee lies further out, the RTX 3090's and the A100's, the memory's
    // loaded latency reads below the cache's). The latency the phase's
    // requests wait on so never falls as misses rise: the floor (misses at
    // their least) stays admissible.
    let miss_loaded = mv_mem.loaded.max(mv_cache.loaded);
    // The unit's ingress: its reach from the cache (one unit alone); the
    // device cache's feed: the mover's rate over the units, at most the
    // cache's device reach.
    let unit_rate = unit_bw;
    let feed_rate = (mv_cache.rate * units as f64).min(cache_bw);
    // The memory's rate for the operands' misses: the mover's stream from
    // the memory over the units, at most the memory's device reach. (The
    // panel stream's rate by run and rows, `PrimOf::Panel`, is a measured
    // fact no term reads: the replay contradicts it — cost-model.md.)
    let mem_rate = (mv_mem.rate * units as f64).min(dram_bw);
    let scratch = m.cost(
        PrimOf::Scratch {
            bytes: 16,
            matrix: d.scratch_matrix,
        },
        c.compute,
    );
    if d.scratch > 0 {
        mark_cost(&mut t, "prim.scratch", &scratch);
    }
    let bar = m.cost(PrimOf::Barrier { lanes: d.threads }, c.dispatch);
    if d.barriers > 0.0 {
        mark_cost(&mut t, "prim.barrier", &bar);
    }
    // The epilogue's stores: into the cache where the output fits its keep
    // (written back later), else to the memory.
    let out_fits = out_bytes <= keep;
    let store = match (out_fits, cache, mem) {
        (true, Some(p), _) | (false, _, Some(p)) => m.cost(
            PrimOf::Store {
                to: p,
                bytes: match d.store {
                    0 => 16,
                    w => w,
                },
            },
            if out_fits { c.cache } else { c.memory },
        ),
        _ => crate::machine::Cost {
            rate: dram_bw / units as f64,
            latency: 0.0,
            loaded: 0.0,
            marked: true,
            borrowed: None,
        },
    };
    let red = m.cost(
        PrimOf::Reduce {
            at: cache.unwrap_or(0),
            sharing: 1,
            sectors: match d.add_sectors {
                0 => 4,
                x => x,
            },
        },
        c.dispatch,
    );
    // ---- the pipeline: a phase of `blocks` slots of `trips` trips ----
    // `miss`: the share of the bytes the phase's requests wait on together
    // that come from memory (the loaded latency between the cache's and the
    // memory's); `mem_a` / `mem_b`: each operand's bytes from memory a slot
    // a trip; `ends`: a block's result movement — tiles stored, cells added,
    // pieces (each a fill).
    #[derive(Clone, Copy)]
    struct Ends {
        stores: f64,
        adds: f64,
        pieces: f64,
    }
    let pb = (sa + sb) as f64;
    let pb_l2 = (sa as f64 / mc_a as f64) + (sb as f64 / mc_b as f64);
    let phase = |t: &mut Terms,
                 blocks: u64,
                 trips: u64,
                 flops_trip: f64,
                 miss: f64,
                 mem_ab: [f64; 2],
                 ends: Ends,
                 floor_bytes: f64|
     -> Phase {
        let nb = blocks.div_ceil(units); // the busiest unit's slots
        let r = u.min(nb).max(1);
        let lat = (1.0 - miss) * mv_cache.loaded + miss * miss_loaded;
        let mut ph = Phase::default();
        // Whole waves of `r` slots a unit, then the tail's.
        let per_wave = units * r;
        let full = blocks / per_wave;
        let rest = blocks % per_wave;
        // (count, slots a unit, slots in all)
        let waves = [
            (full, r, per_wave),
            (u64::from(rest > 0), rest.div_ceil(units), rest),
        ];
        let tr = trips as f64;
        let mut last = 0.0;
        for (count, rw, sw) in waves.into_iter().filter(|w| w.0 > 0) {
            let k = count as f64;
            let eff = eff_at(t, rw);
            t.eff = eff;
            let rwf = rw as f64;
            let swf = sw as f64;
            // Compute and issue: the unit's.
            let compute = Flow::rate_only(rwf * flops_trip, rate_unit * eff);
            let issue = Flow::time(issue_ns(rwf));
            // The panels into the unit: the mover's rate, its loaded latency
            // against the ring's bytes in flight.
            let unit_in = Flow::rate_only(rwf * pb, unit_rate);
            let fly = Flow {
                work: rwf * pb,
                rate: f64::INFINITY,
                latency: lat,
                fly: (rw * d.in_flight).max(1) as f64,
            };
            // The device cache's feed.
            let l2 = Flow::rate_only(swf * pb_l2, feed_rate);
            // The scratchpad's fragment loads.
            let sh = Flow {
                work: rwf * d.scratch as f64,
                rate: scratch.rate,
                latency: scratch.loaded,
                fly: match d.scratch_fly {
                    0 => f64::INFINITY,
                    f => (rw * f) as f64,
                },
            };
            let serial = d.barriers * bar.latency;
            // Each piece's fill: the ring's first stage at its loaded latency.
            let fill = ends.pieces * lat;
            // The result's movement — the epilogue's stores (into the cache
            // where the output fits its keep, else to the memory) and the
            // partial adds (the reductions' rate; past the keep their
            // read-modify-write in the memory) — is issued and left (a store,
            // a `red`): a throughput beside the next wave's loops, a trip's
            // share of it, the memory's bytes in the memory's flow; only the
            // last wave's waits (the phase's drain, below).
            let st_bytes = swf * ends.stores * (so as f64);
            let st = st_bytes / (store.rate * units as f64).max(1e-12);
            let add_ops = swf * ends.adds;
            let adds = add_ops / (red.rate * units as f64).max(1e-12);
            let mem_bytes = match out_fits {
                true => 0.0,
                false => st_bytes + add_ops * 2.0 * s.eo as f64,
            };
            let dram = Flow::time(
                swf * (mem_ab[0] + mem_ab[1]) / mem_rate + mem_bytes / tr.max(1.0) / dram_bw,
            );
            let result = Flow::time((st + adds) / tr.max(1.0));
            let moving = [unit_in, fly, l2, dram, sh, result];
            let loop_ns = pipeline(tr, &[compute, issue], &moving, 0.0, serial);
            let wave = fill + loop_ns;
            // What is left at the wave's end: a lockstep wave's whole result
            // (its slots end together), a walk's blocks' last pieces only
            // (their pieces end at every offset: `1 / pieces` of it).
            let tail = match ends.pieces > 1.0 {
                true => 1.0 / ends.pieces,
                false => 1.0,
            };
            last = tail * (st + adds)
                + if st > 0.0 { store.latency } else { 0.0 }
                + if adds > 0.0 { red.latency } else { 0.0 };
            ph.ns += k * wave;
            ph.compute += k * tr * compute.ns();
            ph.issue += k * tr * issue.ns();
            ph.unit_in += k * tr * unit_in.ns();
            ph.latency += k * tr * fly.ns();
            ph.cache += k * tr * l2.ns();
            ph.dram += k * tr * dram.ns();
            ph.scratch += k * tr * sh.ns();
            ph.barrier += k * tr * serial;
            ph.drain += k * steady(&[compute, issue]).min(steady(&moving));
            ph.prologue += k * fill;
            ph.epilogue += k * st;
            ph.atomics += k * adds;
        }
        // The drain: the last wave's result, waited on (unless the lowering
        // overlaps its epilogue with the loop).
        if !d.epi_overlap {
            ph.ns += last;
        }
        // Never below the phase's memory bytes at the memory's rate.
        let floor_ns = floor_bytes / dram_bw;
        ph.dram = ph.dram.max(floor_ns);
        ph.ns = ph.ns.max(floor_ns);
        ph
    };
    // The operation's work a trip: the useful flops, or what the lowering
    // declares it issues (a split form's passes).
    let flops_trip = match d.work {
        w if w > 0.0 => w,
        _ => (2 * bm * bn * bk) as f64,
    };
    let miss_of = |cache_reads: f64, needed: f64| (cache_reads / needed.max(1.0)).clamp(0.0, 1.0);
    let per_trip = |r: &Reads, blocks: u64, trips: u64| {
        let n = (blocks * trips).max(1) as f64;
        [r.a as f64 / n, r.b as f64 / n]
    };
    let (bmn, epi_out) = ((bm * bn) as f64, (out_bytes + epi_bytes) as f64);
    match x.trav {
        Traversal::Ordered { .. } | Traversal::Split { .. } | Traversal::Persistent { .. } => {
            let blocks = tiles * s_parts;
            let trips = panels / s_parts;
            let needed = needed_of(
                floor,
                &grid(
                    Order::Walk {
                        h: 1,
                        ctas: 0,
                        iters: 0,
                    },
                    false,
                ),
                x.trav.raster(),
                s_parts,
            );
            let ends = match (x.trav, atomic) {
                (Traversal::Split { .. }, true) => Ends {
                    stores: 0.0,
                    adds: bmn,
                    pieces: 1.0,
                },
                _ => Ends {
                    stores: 1.0,
                    adds: 0.0,
                    pieces: 1.0,
                },
            };
            let p = phase(
                &mut t,
                blocks,
                trips,
                flops_trip,
                miss_of(reads.operands() as f64, needed as f64),
                per_trip(&reads, blocks, trips),
                ends,
                dram_bytes as f64,
            );
            t.phases.push(p);
        }
        Traversal::Walk { ctas, iters, .. } => {
            let requested = (tiles * panels * (sa + sb)) as f64;
            let ends = walk_ends(tiles, panels, iters, ctas, floor, bmn, d.whole_stores);
            let p = phase(
                &mut t,
                ctas,
                iters,
                flops_trip,
                miss_of(reads.operands() as f64, requested),
                per_trip(&reads, ctas, iters),
                Ends {
                    stores: ends.0,
                    adds: ends.1,
                    pieces: ends.2,
                },
                dram_bytes as f64,
            );
            t.phases.push(p);
        }
        Traversal::Hybrid { ctas, iters, .. } => {
            let whole = tiles / w * w;
            let tail = tiles - whole;
            let frac = |n: u64| n as f64 / tiles as f64;
            if whole > 0 {
                let needed = needed_of(
                    floor,
                    &grid(
                        Order::Walk {
                            h: 1,
                            ctas: 0,
                            iters: 0,
                        },
                        false,
                    ),
                    x.trav.raster(),
                    1,
                ) as f64;
                let r = phase_reads[0];
                let p = phase(
                    &mut t,
                    whole,
                    panels,
                    flops_trip,
                    miss_of(r.operands() as f64, needed * frac(whole)),
                    per_trip(&r, whole, panels),
                    Ends {
                        stores: 1.0,
                        adds: 0.0,
                        pieces: 1.0,
                    },
                    r.operands() as f64 + epi_out * frac(whole),
                );
                t.phases.push(p);
            }
            if tail > 0 {
                let r = phase_reads[1];
                let requested = (tail * panels * (sa + sb)) as f64;
                let ends = walk_ends(tail, panels, iters, ctas, floor, bmn, d.whole_stores);
                let p = phase(
                    &mut t,
                    ctas,
                    iters,
                    flops_trip,
                    miss_of(r.operands() as f64, requested),
                    per_trip(&r, ctas, iters),
                    Ends {
                        stores: ends.0,
                        adds: ends.1,
                        pieces: ends.2,
                    },
                    r.operands() as f64 + epi_out * frac(tail),
                );
                t.phases.push(p);
            }
        }
    }
    // Combine: the workspace's reduce; the zero pass once.
    if ws_bytes > 0 {
        let rbytes = (ws_bytes + out_bytes) as f64;
        let bw = if ws_bytes <= keep { cache_bw } else { dram_bw };
        t.combine = rbytes / bw;
    }
    if zero {
        if m.dispatch.zero_bytes_per_ns.marked() {
            mark(&mut t, "dispatch.zero_bytes_per_ns".into());
        }
        t.zero = m.dispatch.zero_ns.cost(c.dispatch)
            + zeroed as f64 / m.dispatch.zero_bytes_per_ns.rate(c.dispatch).max(1e-9);
    }
    // Fixed: the launches beyond their work (the reduce is its own).
    let launches = 1 + u64::from(ws_bytes > 0);
    let blocks = match x.trav {
        Traversal::Walk { ctas, .. } | Traversal::Persistent { ctas, .. } => ctas,
        _ => tiles * s_parts,
    };
    if let Some(l) = m.launch(x.launch) {
        if l.ns.marked() {
            mark(&mut t, "dispatch.launch".into());
        }
        t.fixed = launches as f64 * l.ns.cost(c.dispatch)
            + blocks.saturating_sub(units) as f64 * l.per_slot_ps.cost(c.dispatch) / 1e3;
    }
    t.ns = t.phases.iter().map(|p| p.ns).sum::<f64>() + t.combine + t.zero + t.fixed;
    t
}

mod terms;
mod walk;

pub use self::terms::*;
pub use self::walk::*;
