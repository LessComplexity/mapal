//! window-tiles `window-tile`: the register-blocked window kernel's geometry
//! ([`WinTile`]), its load schedule ([`win_sched`]) and the rule that takes it
//! ([`window_fit`]): a site whose operand's axes overlap (a FIR, a box filter,
//! a convolution's taps — [`mapal_ir::TileSite::overlaps`]) folds `R × V`
//! cells a thread, each operand's distinct elements over the thread's block
//! ([`mapal_ir::TileSite::distinct`]) loaded once, where the cost model prices
//! it below one cell a thread.
//!
//! The one-cell-a-thread kernel loads both operands at every `(cell, k)`:
//! 0.5 FFMA a load, load-issue bound (conv_2048_5 59.5 µs, fir_4194304_16 38.4
//! at 0.5 warp-loads a clock an SM, mojo-gaps "GPU stencils"). A block of
//! `R × V` cells reads a window's `(R + Q − 1)·(V + D − 1)` elements, not
//! `R·V·K`, and the broadcast taps once.

use super::*;
use mapal_ir::TileOperand;

/// Accumulators one thread may hold (`R · V`): the search's bound (an eighth
/// of the 255 registers a thread addresses), the rest the schedule's live
/// operands and addressing. ponytail: a literal; the register budget that
/// admits a candidate is the property's ([`Gpu::regs_per_thread`],
/// [`Gpu::regs_per_sm`]) — this only bounds the candidates it prices.
pub(crate) const WIN_ACC: u64 = 32;

/// The unrolled steps one thread's code holds (`R · V · K` FMAs): a code-size
/// bound, not a machine fact (the taps are straight-line).
pub(crate) const WIN_STEPS: u64 = 2048;

/// Registers a thread spends on its indices, bases and the loop-free
/// control (`tid`, the block's origin, one base per operand).
const WIN_ADDR_REGS: u64 = 12;

/// The register-blocked window kernel's geometry (`func::gpu::k_window`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WinTile {
    /// Output rows a thread folds.
    pub r: u64,
    /// Adjacent lanes of each of those rows.
    pub v: u64,
    /// Load instructions a thread issues (16-byte vectors counted once).
    pub loads: u64,
    /// The thread's registers the geometry was sized for: accumulators, the
    /// schedule's peak live operands, addressing (a multiple of 8, the
    /// allocation unit).
    pub regs: u64,
    /// Blocks one SM holds at `regs` (the header's `.minnctapersm`).
    pub blocks_per_sm: u64,
}

impl WinTile {
    /// Threads the launch runs: one per `R × V` block of cells.
    pub(crate) fn threads(&self, site: &TileSite) -> u64 {
        (site.rows / self.r) * (site.c / self.v)
    }

    /// The launch's blocks of [`NAIVE_THREADS`].
    pub(crate) fn blocks(&self, site: &TileSite) -> u64 {
        self.threads(site).div_ceil(NAIVE_THREADS)
    }
}

/// One load of the schedule: `width` elements (1, or a 16-byte vector) of
/// operand `op` from the thread's aligned base plus `at`; `lanes` its
/// elements the steps read (offsets within the load).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct WinLoad {
    pub op: TileOperand,
    pub at: u64,
    pub width: u64,
    pub lanes: Vec<u64>,
}

/// One `acc ⊕ a·b` of a cell: the loads (and lanes) its operands come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WinStep {
    pub cell: usize,
    pub a: (usize, u64),
    pub b: (usize, u64),
}

/// A thread's straight-line schedule: its loads in the order their first
/// step needs them, its steps (every cell's `k` in order: the oracle's chain
/// per cell), the peak of loaded values live at once, and each operand's
/// vector width and base residue (`[a, b]`: the thread's aligned base is its
/// first element less the residue).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct WinSched {
    pub loads: Vec<WinLoad>,
    pub steps: Vec<WinStep>,
    pub live: u64,
    pub vec: [u64; 2],
    pub residue: [u64; 2],
}

/// The vector width operand `op` loads at (`16 / e`), where the layout
/// proves every thread's base a whole vector past its residue (`base mod w`):
/// the row step of a thread's `R` rows and the lane step of its `V` lanes
/// whole vectors; 1 otherwise. The pointer is an allocation's (16-byte
/// aligned, as every vector kernel takes it).
fn vec_width(site: &TileSite, op: TileOperand, r: u64, v: u64) -> u64 {
    let rd = site.read(op);
    let e = elem_bytes_of(&site.elem);
    let w = GPU_VEC_BYTES / e;
    let whole = |x: u64| (x * e).is_multiple_of(GPU_VEC_BYTES);
    match w > 1 && rd.narrow.is_none() && whole(rd.ci * r) && whole(rd.clane * v) {
        true => w,
        false => 1,
    }
}

/// **The thread's schedule over a `r × v` block** — its cells' steps merged
/// by the address of the operand with more distinct elements over the block
/// (the window's: each element's readers adjacent, so it dies soon after it
/// loads), each cell's `k` in order; each distinct element loaded once, in a
/// 16-byte vector where at least two of its elements are read and the vector
/// lies inside the operand for every thread (its last element at most the
/// site's largest address of that operand, `bounds_proof`'s range).
pub(crate) fn win_sched(site: &TileSite, r: u64, v: u64) -> WinSched {
    use std::collections::{BTreeMap, BinaryHeap};
    let ops = [TileOperand::A, TileOperand::B];
    let blk = [r, v, site.k];
    let lead =
        match site.distinct(TileOperand::A, blk).elems > site.distinct(TileOperand::B, blk).elems {
            true => 0,
            false => 1,
        };
    let vec = ops.map(|op| vec_width(site, op, r, v));
    let residue = [0, 1].map(|o| site.read(ops[o]).base % vec[o]);
    // The largest element of each operand the site reads, and the largest
    // aligned base a thread has: a vector past it would leave the operand.
    let top = ops.map(|op| site.read(op).at(site.rows - 1, site.c - 1, site.k - 1));
    let last = [0, 1].map(|o| {
        let rd = site.read(ops[o]);
        rd.base + rd.ci * (site.rows - r) + rd.clane * (site.c - v) - residue[o]
    });
    let off = |o: usize, cell: u64, k: u64| {
        let rd = site.read(ops[o]);
        rd.at(cell / v, cell % v, k) - rd.base + residue[o]
    };
    // The elements each operand's steps read, and which loads hold them.
    let mut used: [BTreeMap<u64, u64>; 2] = [BTreeMap::new(), BTreeMap::new()];
    for cell in 0..r * v {
        for k in 0..site.k {
            for (o, u) in used.iter_mut().enumerate() {
                let x = off(o, cell, k);
                let chunk = x / vec[o];
                *u.entry(chunk).or_default() |= 1 << (x % vec[o]);
            }
        }
    }
    // The steps, merged: the cell whose next step reads the lowest address
    // of the leading operand goes first (ties: the lower cell).
    let mut heap: BinaryHeap<std::cmp::Reverse<(u64, u64, u64)>> = (0..r * v)
        .map(|cell| std::cmp::Reverse((off(lead, cell, 0), cell, 0)))
        .collect();
    let mut loads: Vec<WinLoad> = Vec::new();
    let mut at: [BTreeMap<u64, usize>; 2] = [BTreeMap::new(), BTreeMap::new()];
    let mut steps = Vec::new();
    while let Some(std::cmp::Reverse((_, cell, k))) = heap.pop() {
        let mut src = [(0usize, 0u64); 2];
        for o in 0..2 {
            let x = off(o, cell, k);
            let (w, chunk) = (vec[o], x / vec[o]);
            let mask = used[o][&chunk];
            let fits = last[o] + chunk * w + w - 1 <= top[o];
            let whole = w > 1 && mask.count_ones() >= 2 && fits;
            let key = match whole {
                true => chunk * w,
                false => x,
            };
            let i = *at[o].entry(key).or_insert_with(|| {
                loads.push(WinLoad {
                    op: ops[o],
                    at: key,
                    width: if whole { w } else { 1 },
                    lanes: match whole {
                        true => (0..w).filter(|l| mask & (1 << l) != 0).collect(),
                        false => vec![0],
                    },
                });
                loads.len() - 1
            });
            src[o] = (i, x - key);
        }
        steps.push(WinStep {
            cell: cell as usize,
            a: src[0],
            b: src[1],
        });
        if k + 1 < site.k {
            heap.push(std::cmp::Reverse((off(lead, cell, k + 1), cell, k + 1)));
        }
    }
    // Live values: a load's lanes from its first step to each lane's last.
    let mut span: BTreeMap<(usize, u64), (usize, usize)> = BTreeMap::new();
    for (t, s) in steps.iter().enumerate() {
        for x in [s.a, s.b] {
            span.entry(x).and_modify(|e| e.1 = t).or_insert((t, t));
        }
    }
    let mut first = vec![usize::MAX; loads.len()];
    for (&(i, _), &(f, _)) in &span {
        first[i] = first[i].min(f);
    }
    let mut delta = vec![0i64; steps.len() + 1];
    for (&(i, _), &(_, l)) in &span {
        delta[first[i]] += 1;
        delta[l + 1] -= 1;
    }
    let (mut cur, mut live) = (0i64, 0i64);
    for d in delta {
        cur += d;
        live = live.max(cur);
    }
    WinSched {
        loads,
        steps,
        live: live as u64,
        vec,
        residue,
    }
}

/// The stores a thread issues for its `r × v` cells: each row's lanes in
/// 16-byte vectors where the row's cells start whole vectors.
fn win_stores(site: &TileSite, r: u64, v: u64) -> u64 {
    let e = elem_bytes_of(&site.elem);
    let mut chunk = (GPU_VEC_BYTES / e).min(v);
    while chunk > 1 && !(site.c.is_multiple_of(chunk) && v.is_multiple_of(chunk)) {
        chunk /= 2;
    }
    r * v / chunk.max(1)
}

/// The 128-byte wavefronts a warp's access of `bytes` a thread at a thread
/// stride of `stride` bytes touches: one where the threads share an address
/// (a broadcast), else the lines the warp's span covers, at most one per
/// thread's piece.
fn warp_lines(stride: u64, bytes: u64, warp: u64) -> u64 {
    if stride == 0 {
        return 1;
    }
    let span = (warp - 1) * stride + bytes;
    span.div_ceil(GPU_WAVEFRONT_BYTES)
        .min(warp * bytes.div_ceil(GPU_WAVEFRONT_BYTES).max(1))
        .max(1)
}

/// **The LSU wavefronts one thread's warp issues for its schedule**: each
/// load (and each store of a row's cells) as the 128-byte lines the warp's
/// threads ([`Gpu::warp`]) touch — adjacent threads `clane · V` elements
/// apart along the lanes, so a block wider than one vector a thread spreads
/// each vector load over that many more lines. The one-cell kernel's scalar loads are one line
/// a warp (the calibrated `lsu_ipc_pm`'s access); a 16-byte vector of
/// adjacent threads four.
fn win_wavefronts(site: &TileSite, s: &WinSched, r: u64, v: u64, warp: u64) -> u64 {
    let e = elem_bytes_of(&site.elem);
    let loads: u64 = s
        .loads
        .iter()
        .map(|l| warp_lines(site.read(l.op).clane * v * e, l.width * e, warp))
        .sum();
    let stores = win_stores(site, r, v);
    let per_store = (v * e).div_ceil(stores.max(1) / r.max(1)).max(e);
    loads + stores * warp_lines(v * e, per_store, warp)
}

/// The cost model's reading of a one-thread kernel folding `r × v` cells a
/// thread (`r = v = 1`: the one-cell kernel, its two loads a `k` step priced —
/// the load-issue term `plan_shape` leaves out): its loads and stores per
/// trip (the whole `k` one trip, or [`NAIVE_UNROLL`] steps of the one-cell
/// loop), its blocks at `per_sm`, its operands' distinct elements over the
/// site and over a block.
fn win_shape(site: &TileSite, r: u64, v: u64, lsu: u64, per_sm: u64, bk: u64) -> PlanShape {
    use mapal_ir::TileOperand::{A, B};
    let threads = (site.rows / r) * (site.c / v);
    let blocks = threads.div_ceil(NAIVE_THREADS);
    let bn = (NAIVE_THREADS * v).min(site.c);
    let bm = (r * (NAIVE_THREADS * v).div_ceil(site.c)).clamp(1, site.rows);
    let (ea, eb) = (site.a.elem_bytes(&site.elem), site.b.elem_bytes(&site.elem));
    let blk = [bm, bn, site.k];
    let l2 = site.distinct(A, blk).elems * ea + site.distinct(B, blk).elems * eb;
    PlanShape {
        rows: site.rows,
        c: site.c,
        k: site.k,
        e: elem_bytes_of(&site.elem),
        ea,
        eb,
        bm,
        bn,
        threads: NAIVE_THREADS,
        per_sm,
        acc: r * v,
        tiles: blocks,
        blocks,
        kb: site.k,
        s: 1,
        comb: PlanComb::None,
        bk,
        fly: 1,
        lsu,
        da: site.distinct_whole(A).elems,
        db: site.distinct_whole(B).elems,
        l2,
        sm: 0,
        kg: 0,
    }
}

/// A price's rank: the predicted time, then the time its compute, L2 and
/// load-issue terms take beside the DRAM floor (candidates at the floor
/// differ there).
fn rank(c: &crate::profile::PlanCost) -> (f64, f64) {
    (c.ns, c.f_ns.max(c.l_ns).max(c.u_ns))
}

/// **The window rule**: the register-blocked geometry `window-tile` takes for
/// `site`, `None` where one cell a thread stays — the rung off, a mixed-radix
/// or narrow operand, no operand whose axes overlap
/// ([`mapal_ir::TileSite::overlaps`]: blocking a dense read shares nothing a
/// thread could keep), or no geometry the cost model prices below one cell a
/// thread. Candidates: `R | rows` of 1, 2, 4, 8 by `V | c` of 1 … 16, at most
/// [`WIN_ACC`] accumulators and [`WIN_STEPS`] unrolled steps; each thread's
/// registers its accumulators, its schedule's peak live operands
/// ([`win_sched`]) and addressing, its blocks an SM what the register file
/// holds at that ([`Gpu::regs_per_sm`]); each priced by
/// [`TargetProfile::site_ns`] with its loads and stores a trip — against the
/// one-cell kernel's two loads a step. A part without plan rates takes the
/// candidate with the fewest loads a cell, where below the one-cell kernel's.
pub(crate) fn window_fit(
    site: &TileSite,
    profile: &TargetProfile,
    rungs: &crate::GpuRungs,
) -> Option<WinTile> {
    use mapal_ir::TileOperand::{A, B};
    let gpu = profile.gpu()?;
    let admit = rungs.window_tile
        && site.radix.is_none()
        && site.a.narrow.is_none()
        && site.b.narrow.is_none()
        && site.k > 0
        && site.rows * site.c > 1
        && (site.overlaps(A) || site.overlaps(B));
    if !admit {
        return None;
    }
    let priced = profile.priced();
    let one_per_sm = (gpu.max_threads_per_sm / NAIVE_THREADS).min(gpu.max_blocks_per_sm);
    let naive = priced
        .site_ns(&win_shape(
            site,
            1,
            1,
            2 * NAIVE_UNROLL,
            one_per_sm,
            NAIVE_UNROLL,
        ))
        .map(|c| rank(&c));
    let mut best: Option<((f64, f64), WinTile)> = None;
    // A forced geometry (`--geom=win_r=`, `win_v=`) is the only candidate,
    // taken unpriced where it divides the site.
    let (fr, fv) = (gpu.geom.win_r, gpu.geom.win_v);
    let forced = fr > 0 || fv > 0;
    let rs: Vec<u64> = match fr {
        0 => vec![1, 2, 4, 8],
        r => vec![r],
    };
    let vs: Vec<u64> = match fv {
        0 => vec![1, 2, 4, 8, 16],
        v => vec![v],
    };
    for r in rs.into_iter().filter(|r| site.rows.is_multiple_of(*r)) {
        for v in vs.iter().copied().filter(|v| site.c.is_multiple_of(*v)) {
            if r * v < 2 || r * v > WIN_ACC || r * v * site.k > WIN_STEPS {
                continue;
            }
            let s = win_sched(site, r, v);
            let regs = (r * v + s.live + WIN_ADDR_REGS).next_multiple_of(8);
            let per_sm = (gpu.regs_per_sm / (regs * NAIVE_THREADS))
                .min(gpu.max_threads_per_sm / NAIVE_THREADS)
                .min(gpu.max_blocks_per_sm);
            if regs > gpu.regs_per_thread || per_sm == 0 {
                continue;
            }
            let w = WinTile {
                r,
                v,
                loads: s.loads.len() as u64,
                regs,
                blocks_per_sm: per_sm,
            };
            let lsu = win_wavefronts(site, &s, r, v, gpu.warp);
            let key = match priced.site_ns(&win_shape(site, r, v, lsu, per_sm, site.k)) {
                Some(c) => rank(&c),
                None => (w.loads as f64 / (r * v) as f64, 0.0),
            };
            if best.is_none_or(|(b, _)| key < b) {
                best = Some((key, w));
            }
        }
    }
    let (key, w) = best?;
    let pays = forced
        || match naive {
            Some(n) => key < n,
            None => key.0 < 2.0 * site.k as f64,
        };
    pays.then_some(w)
}
