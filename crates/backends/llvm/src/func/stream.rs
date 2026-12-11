//! **flash-attention `stream`: a unit as one pass over windows of its axis**
//! ([`mapal_ir::CategoryIr::stream_plan`]).
//!
//! A row-block group whose tile folds over an in-group row (attention's
//! `P·V` over the scores' row) runs as one kernel of `b` rows a block that
//! walks the axis in windows of `kb`: each window's producer tile (`q·Kᵀ`)
//! into registers, the cells and folds of the axis over it — each fold's
//! state carried window to window by its law (a rescale's shift the running
//! extreme, its state rescaled by `exp(a(m_old, m_new))` when the extreme
//! moves; a factor or shift applied once after the last window) — and the
//! consumer tile's accumulators folding the window (`P · V_window`). Nothing
//! axis-wide is stored; each operand window is read once a block
//! (`cp.async` into shared memory, the next window landing while this one
//! computes).
//!
//! Thread layout: `threads = (b ÷ rt) · g` — a row group of `g` lanes (one
//! warp's aligned `g`, a power of two) holds `rt` rows; lane `x` the window
//! columns `x + g·z` (`z < kb ÷ g`) of its rows and the consumer columns
//! `4x + 4g·⌊q÷4⌋ + q%4` (16-byte chunks interleaved across the group: one
//! load's `g` lanes read consecutive bytes) or `x + g·q`. A window's row
//! extreme is a butterfly over the group's lanes; every other fold keeps a
//! lane's partial, combined once after the last window.
//!
//! sweep-attention-2 `stream-mma`: where every product of the pass admits a
//! 16-bit member the part folds on a warp matrix product (`m16n8k16`), the
//! threads take that instruction's accumulator layout instead — `rt = 2`,
//! `g = 4`, `b ÷ 16` warps: lane `l` of warp `w` holds rows `16w + l%32÷4`
//! and `+ 8`, the window columns `8·(z÷2) + 2·(l%4) + z%2` and the consumer
//! columns likewise. The producer's row operand is loaded once into its `a`
//! fragments (registers, no panel), each window's `b` fragments from the
//! window (two values rounded once into a register); the producer's cells,
//! in that layout, are the consumer's `a` fragments as they stand — no
//! window of the row operand in shared memory.

#[path = "stream/body.rs"]
mod body;
#[path = "stream/choice.rs"]
mod choice;
#[path = "stream/guard.rs"]
mod guard;
#[path = "stream/lanes.rs"]
mod lanes;
// The replay test re-prices the admission (`rules::tests`, `lanes=`).
#[cfg(test)]
pub(crate) use choice::lane_form;
#[path = "stream/mma.rs"]
mod mma;
#[path = "stream/stage.rs"]
mod stage;

use super::*;
use mapal_ir::{DepLaw, StreamGroup, StreamRole};

/// A unit's streamed realization: the fact's group and the geometry the
/// rule chose ([`FnEmit::stream_choice`]).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Stream {
    pub group: StreamGroup,
    /// Rows a block, keys a window, rows a thread, lanes a row group, and
    /// the block's threads.
    pub b: u64,
    pub kb: u64,
    pub rt: u64,
    pub g: u64,
    pub threads: u64,
    /// Windows land by `cp.async` (producer K and consumer V independently, so
    /// a `bf16` K pipelines asynchronously even when V is `f32`).
    pub cp_k: bool,
    pub cp_v: bool,
    /// The model's `(streamed, split)` ns; `(0, 0)` when forced.
    pub ns: (u64, u64),
    /// endcheck-regressions `sm-share`: the busiest SMs' tail the price
    /// added past the grid's other terms (ns; 0: none, or forced) — a DRAM-
    /// bound grid whose blocks do not divide over the SMs (intent.py
    /// `sm-share`: such a tail is the launched grid's).
    pub tail: u64,
    /// R3 split-KV: each row block's windows over `s` blocks, each a
    /// contiguous `nb ÷ s` of them; the row block's last block to finish
    /// combines the partial states by their laws (a ticket). `1`: one block.
    pub s: u64,
    /// flash-attention F1: per member, its rows as a digit permutation of
    /// the group's (`unit_plan`'s [`mapal_ir::RowMap`]).
    pub rows_of: Vec<Option<mapal_ir::RowMap>>,
    /// mask-frontend: the walk order of the group's rows
    /// ([`mapal_ir::UnitGroup::order`]): a block's row `r` is group row
    /// `order(i + r)`. `None`: `i + r`.
    pub order: Option<mapal_ir::RowMap>,
    /// sweep-attention-2 `stream-mma`: the products on this warp matrix
    /// product's format (`m16n8k16`, the accumulator's fragment layout);
    /// `None`: FFMA.
    pub mma: Option<crate::profile::MmaFmt>,
    /// Hopper warpgroup matrix product (`wgmma.mma_async.m64nNk16.f32.bf16.bf16`,
    /// RS mode with 128-byte swizzled SMEM `K`/`V`, zero `ldmatrix`).
    pub wgmma: bool,
    /// stream-regs: the planned unroll of the FFMA loops — the producer's
    /// `d` steps (`v` of `d` each) and the consumer's window steps (4 keys
    /// each) a trip issues together, emitted as `llvm.loop.unroll.count`
    /// ([`Self::plan_regs`]): the operands they keep in flight are what
    /// [`Self::regs`] counts. `(0, 0)`: LLVM's own choice (the rung off, a
    /// matrix-product stream).
    pub unroll: (u64, u64),
    /// mojo-gaps `lane-stream`: a block of few rows whose threads outnumber
    /// its row groups' — the producer's products run `lanes` threads a key
    /// along its own `k` (a butterfly of `lanes` partials, the scores
    /// through shared memory), the cells and folds in the row-group layout
    /// (`rt = 1`, `g = kb`: a lane a key) [`Self::rep`] times over (each
    /// copy the same values), each copy's consumer folding its own
    /// `kb ÷ rep` keys of the window, the copies' accumulators summed after
    /// the last window. `0`: the row-group layout.
    pub lanes: u64,
}

/// stream-regs: the producer's `d` steps a trip where its count is not
/// planned — LLVM's partial unroll of that loop, read off the PTX (the
/// decode stream `b4xkb16:rt1g16t64`: 8 `ld.shared.v4` a trip, the `q` and
/// `K` rows of 4 steps).
const STREAM_P_UNROLL: u64 = 4;

/// stream-regs: the registers a planned stream's realization holds past
/// [`Stream::regs`]'s count — the most `ptxas` used above it over 144
/// forced geometries of four programs (decode and attention, `d` 64 and
/// 128, the sweep in `benches/results/evidence/local-rtx-5080/stream-regs`:
/// 25, the decode stream `b4xkb32:rt1g32t128` with its whole window in
/// flight) and over the generated streams of the test
/// `stream_regs_fit_their_residency` (33: a 4-row block of 128 threads
/// unrolled once, its window copies' addresses and the `exp` path live
/// beside the products — what the count leaves out), so the planned count
/// bounds the realized one. An estimate's margin (LLVM's and `ptxas`'s
/// scheduling, not a part's property); the test asserts it holds.
const STREAM_REG_SLACK: u64 = 40;

/// `m16n8k16` (`bf16`/`f16`) or `m16n8k8` (`tf32`): the fragment geometry
/// `stream-mma` lays the threads out by.
const MMA_M: u64 = 16;
const MMA_N: u64 = 8;
const MMA_K: u64 = 16;

/// `k`-step width of a `stream-mma` format (`8` for TF32, `16` for 16-bit).
pub(crate) const fn mma_k(fmt: crate::profile::MmaFmt) -> u64 {
    match fmt {
        crate::profile::MmaFmt::Tf32 => 8,
        _ => MMA_K,
    }
}

/// Shared-memory element size in bytes for a `stream-mma` format.
pub(crate) const fn mma_smem_bytes(fmt: crate::profile::MmaFmt) -> u64 {
    match fmt {
        crate::profile::MmaFmt::Tf32 => 4,
        _ => 2,
    }
}

/// **sweep-attention-2 `stream-mma`: the warp matrix product a stream pass's
/// products fold on** — `bf16` (`m16n8k16`) first, then `tf32` (`m16n8k8`) —
/// where the part lists a warp product of it whose accumulator meets the
/// member's `u_a = 2⁻²³` ([`profile::MatrixOp::acc_meets`]), at a rate the
/// part states. The operands are f32 rounded once to the format when staged
/// into shared memory (`bf16` or `tf32`; an `f16` member rounds no f32
/// operand without a range fact, `half_operands`' rule). A producer's `d`
/// whole `k`-steps, a consumer's `c` whole `n` tiles. `None`: FFMA.
pub(crate) fn mma_fmt(
    members: &[UMember],
    roles: &[StreamRole],
    gpu: &crate::profile::Gpu,
) -> Option<crate::profile::MmaFmt> {
    use crate::profile::{Home, MMA_SYNC_16, MMA_SYNC_TF32, MmaFmt};
    let f32t = mapal_ir::Ty::f32();
    if !gpu.caps.ldmatrix {
        return None;
    }
    let mut fmt: Option<MmaFmt> = None;
    for (k, mb) in members.iter().enumerate() {
        let UKind::Tile { site } = &mb.kind else {
            continue;
        };
        if !matches!(roles[k], StreamRole::Produce | StreamRole::Consume { .. }) {
            continue;
        }
        let f = match site.half.map(MmaFmt::of_narrow) {
            Some(MmaFmt::Bf16) => MmaFmt::Bf16,
            None if site.tf32 && site.a.narrow.is_none() && site.b.narrow.is_none() => MmaFmt::Tf32,
            _ => return None,
        };
        let mk = mma_k(f);
        let shape = match f {
            MmaFmt::Tf32 => MMA_SYNC_TF32,
            _ => MMA_SYNC_16,
        };
        let whole = match roles[k] {
            StreamRole::Produce => site.k.is_multiple_of(mk),
            StreamRole::Consume { .. } => site.c.is_multiple_of(MMA_N),
            _ => continue,
        };
        let op = gpu.caps.matrix_op(f, Home::Regs)?;
        if !whole
            || site.elem != f32t
            || site.a.narrow.is_some_and(|n| MmaFmt::of_narrow(n) != f)
            || site.b.narrow.is_some_and(|n| MmaFmt::of_narrow(n) != f)
            || op.shape != shape
            || !op.acc_meets(-23)
            || gpu.matrix_flops_per_clk(&op) == 0
            || fmt.is_some_and(|x| x != f)
        {
            return None;
        }
        fmt = Some(f);
    }
    fmt
}

/// Whether a `bf16` stream geometry can use Hopper warpgroup matrix products
/// (`wgmma.mma_async.m64nNk16.f32.bf16.bf16`, RS mode over 128-byte swizzled
/// SMEM `K`/`V` with zero `ldmatrix`): gated purely by the part's `Home::Smem`
/// `MatrixOp` capability and 64-element (128-byte) slice alignment.
pub(crate) fn wgmma_ok(
    members: &[UMember],
    roles: &[StreamRole],
    gpu: &crate::profile::Gpu,
    fmt: crate::profile::MmaFmt,
    b: u64,
    kb: u64,
) -> bool {
    use crate::profile::{Home, MmaFmt};
    if fmt != MmaFmt::Bf16 || !b.is_multiple_of(64) || !kb.is_multiple_of(16) || kb > 256 {
        return false;
    }
    let Some(op) = gpu.caps.matrix_op(fmt, Home::Smem) else {
        return false;
    };
    if !op.acc_meets(-23) || gpu.matrix_flops_per_clk(&op) == 0 {
        return false;
    }
    members
        .iter()
        .zip(roles)
        .all(|(mb, r)| match (r, &mb.kind) {
            (StreamRole::Produce, UKind::Tile { site }) => site.k.is_multiple_of(64),
            (StreamRole::Consume { .. }, UKind::Tile { site }) => {
                site.c.is_multiple_of(64) && (8..=256).contains(&site.c)
            }
            _ => true,
        })
}

/// bf16-class `narrow-window`: a tile member's column operand bytes an
/// element — its storage format's (a bf16 KV cache: 2), else f32's.
pub(crate) fn win_bytes(site: &mapal_ir::TileSite) -> u64 {
    match site.b.narrow {
        Some(_) => 2,
        None => 4,
    }
}

/// A streamed unit's shared memory: per member `(offset, row stride)` in
/// elements — a producer's row panel and window, a consumer's window and
/// the window of its row operand.
#[derive(Clone, Debug, Default)]
pub(crate) struct Layout {
    pub q: Vec<Option<(u64, u64)>>,
    pub k: Vec<Option<(u64, u64)>>,
    pub v: Vec<Option<(u64, u64)>>,
    pub a: Vec<Option<(u64, u64)>>,
    /// `lane-stream`: a producer's window of scores (`b` rows of `kb`) and
    /// a consumer's copies' accumulators (`rep` copies of `b` rows of the
    /// thread columns, `g · oc` a row) summed after the last window.
    pub s: Vec<Option<(u64, u64)>>,
    pub red: Vec<Option<(u64, u64)>>,
    /// A 16-byte slot copies of rows past the axis land in (then zeroed in
    /// place): every copy is issued, none branches.
    pub dump: u64,
    /// F6: the block's vote on skipping its masked windows.
    pub flag: u64,
    pub total: u64,
}

impl Stream {
    /// Window columns a lane holds.
    pub fn ct(&self) -> u64 {
        self.kb / self.g
    }

    /// `lane-stream`: the copies of the row-group layout the block's
    /// threads hold (`1`: the row-group layout itself).
    pub fn rep(&self) -> u64 {
        match self.lanes {
            0 => 1,
            _ => self.threads / (self.b / self.rt * self.g),
        }
    }

    /// F5/F6: the mask whose wholly masked windows the block skips.
    pub fn skip(&self) -> Option<mapal_ir::StreamGuard> {
        self.group.guard.clone().filter(|g| g.skip)
    }

    /// F5: the fraction of the `rows ÷ b` blocks' windows they visit (the
    /// band from the first window their rows see through the last); `1`
    /// without a skipped mask.
    pub fn visited(&self, rows: u64) -> f64 {
        let Some(gd) = self.skip() else {
            return 1.0;
        };
        let (nb, w, kb) = (self.nb(), self.group.axis, self.kb);
        let blocks = rows / self.b;
        if blocks == 0 || blocks * nb > 1 << 24 {
            return 1.0;
        }
        let mut seen = 0u64;
        for blk in 0..blocks {
            let r = (blk * self.b, blk * self.b + self.b - 1);
            // mask-frontend: a block walked in the group's order — its rows'
            // sides as a set (an open side: every window).
            let set = self.order.as_ref().map(|o| {
                let rows: Vec<u64> = (r.0..=r.1).map(|p| o.group_row(p)).collect();
                (
                    gd.form.lhs.rows_range(&rows, &mapal_ir::NoValues),
                    gd.form.rhs.rows_range(&rows, &mapal_ir::NoValues),
                )
            });
            let vis: Vec<u64> = (0..nb)
                .filter(|&t| {
                    let l = (t * kb, (t * kb + kb).min(w) - 1);
                    let class = match &set {
                        None => gd.form.classify(r, l),
                        Some((Some(a), Some(b))) => {
                            let (la, lb) = (gd.form.lhs.lanes_range(l), gd.form.rhs.lanes_range(l));
                            gd.form
                                .class_of((a.0 + la.0, a.1 + la.1), (b.0 + lb.0, b.1 + lb.1))
                        }
                        Some(_) => mapal_ir::BoxClass::Mixed,
                    };
                    class != mapal_ir::BoxClass::Masked
                })
                .collect();
            let band = match (vis.first(), vis.last()) {
                (Some(a), Some(z)) => z + 1 - a,
                _ => nb,
            };
            // `split-skip`: each slice walks its share of the band — and a
            // slice past it all of its windows (its own states vote on none
            // of them absorbed: a causal prefill's early row blocks).
            seen += match self.s {
                1 => band,
                s => {
                    let per = nb / s;
                    (0..s)
                        .map(|z| match band.saturating_sub(z * per).min(per) {
                            0 => per,
                            v => v,
                        })
                        .sum()
                }
            };
        }
        seen as f64 / (blocks * nb) as f64
    }

    /// Windows a row walks.
    pub fn nb(&self) -> u64 {
        self.group.axis.div_ceil(self.kb)
    }

    /// A consumer of `c` columns: columns a lane holds, contiguous.
    pub fn oc(&self, c: u64) -> (u64, bool) {
        (c.div_ceil(self.g), c.is_multiple_of(self.g * 4))
    }

    pub fn layout(&self, members: &[UMember]) -> Layout {
        let n = members.len();
        let mut lay = Layout {
            q: vec![None; n],
            k: vec![None; n],
            v: vec![None; n],
            a: vec![None; n],
            s: vec![None; n],
            red: vec![None; n],
            ..Layout::default()
        };
        let mut off = 0u64;
        let take_at = |off: &mut u64, bytes: u64, align: u64| {
            let o = off.next_multiple_of(align);
            *off = o + bytes;
            o
        };
        for (k, mb) in members.iter().enumerate() {
            let UKind::Tile { site } = &mb.kind else {
                continue;
            };
            match (&self.group.roles[k], self.mma.is_some()) {
                (StreamRole::Produce, false) => {
                    let dp = site.k.next_multiple_of(4) + 4;
                    lay.q[k] = Some((take_at(&mut off, self.b * dp * 4, 16), dp));
                    lay.k[k] = Some((take_at(&mut off, self.kb * dp * 4, 16), dp));
                }
                (StreamRole::Consume { .. }, false) => {
                    let cp = site.c.next_multiple_of(4);
                    lay.v[k] = Some((take_at(&mut off, self.kb * cp * 4, 16), cp));
                    let ap = self.kb + 4;
                    lay.a[k] = Some((take_at(&mut off, self.b * ap * 4, 16), ap));
                }
                _ => {}
            }
            // `lane-stream`: the scores' window, the copies' sums.
            match (&self.group.roles[k], self.lanes > 0) {
                (StreamRole::Produce, true) => {
                    lay.s[k] = Some((take_at(&mut off, self.b * self.kb * 4, 16), self.kb));
                }
                (StreamRole::Consume { .. }, true) if self.rep() > 1 => {
                    let row = self.g * self.oc(site.c).0;
                    lay.red[k] = Some((take_at(&mut off, self.rep() * self.b * row * 4, 16), row));
                }
                _ => {}
            }
            match (&self.group.roles[k], self.mma) {
                // `stream-mma`: the row operand's fragments live in registers
                // (no panel, no row window).
                // - `bf16`/`f16`: 2-byte elements, stride `next_multiple_of(16) + 8`
                //   (16-byte aligned and conflict-free for `ldmatrix.m8n8.x4(.trans)`).
                // - `tf32`: 4-byte elements; K stride `next_multiple_of(8) + 4`
                //   (conflict-free `ldmatrix.x4` and `STS.128`), V stride
                //   `next_multiple_of(8) + 8` (`(8*t + g) mod 32` bijective:
                //   conflict-free `LDS.32` and `STS.128`).
                (StreamRole::Produce, Some(fmt)) if self.wgmma => {
                    let _ = fmt;
                    // 128-byte swizzled WGMMA boxes: exact `kb * d * 2` bytes, 1024B aligned.
                    lay.k[k] = Some((take_at(&mut off, self.kb * site.k * 2, 1024), site.k));
                }
                (StreamRole::Consume { .. }, Some(fmt)) if self.wgmma => {
                    let _ = fmt;
                    lay.v[k] = Some((take_at(&mut off, self.kb * site.c * 2, 1024), site.c));
                }
                (StreamRole::Produce, Some(fmt)) => {
                    let eb = mma_smem_bytes(fmt);
                    let dp = match fmt {
                        crate::profile::MmaFmt::Tf32 => site.k.next_multiple_of(8) + 4,
                        _ => site.k.next_multiple_of(16) + 8,
                    };
                    lay.k[k] = Some((take_at(&mut off, self.kb * dp * eb, 16), dp));
                }
                (StreamRole::Consume { .. }, Some(fmt)) => {
                    let eb = mma_smem_bytes(fmt);
                    let cp = match fmt {
                        crate::profile::MmaFmt::Tf32 => site.c.next_multiple_of(8) + 8,
                        _ => site.c.next_multiple_of(16) + 8,
                    };
                    lay.v[k] = Some((take_at(&mut off, self.kb * cp * eb, 16), cp));
                }
                _ => {}
            }
        }
        lay.dump = take_at(&mut off, 16, 16);
        lay.flag = take_at(&mut off, 16, 16);
        // 128B swizzled WGMMA boxes require a 1024-byte-aligned dynamic SMEM
        // partition for every resident CTA on an SM.
        lay.total = if self.wgmma {
            off.next_multiple_of(1024)
        } else {
            off
        };
        lay
    }

    /// Registers a thread's state and operands take, estimated: each
    /// producer's `rt × ct` window, each consumer's `rt × oc` accumulators,
    /// the row's fold states, the 16-byte operand vectors, the addresses.
    /// stream-regs ([`Self::unroll`] planned): and the operands the FFMA
    /// loops keep in flight — the producer's `up` steps of its `rt` row and
    /// `ct` window vectors (`v` elements each), or the consumer's `uc` steps
    /// of `rt` row vectors and four window rows of `oc` (one loop at a time:
    /// the larger); LLVM issues a trip's loads ahead of its products (the
    /// decode stream's 40 `ld.shared.v4` before 131 FFMA).
    pub fn regs(&self, members: &[UMember]) -> u64 {
        let ct = self.ct();
        let (up, uc) = self.unroll;
        let planned = up > 0 && self.mma.is_none();
        let mut r = crate::profile::FMA_ADDR_REGS;
        let mut fly = if self.wgmma {
            // `wgmma` reads K/V directly from SMEM (no `ldmatrix` b-fragment regs).
            20
        } else if self.mma.is_some() {
            // `stream-mma` uses `ldmatrix.x4` (4 b-fragment regs in flight) +
            // `exp` / staging address temps (~24 regs; matches `ptxas` 205 on
            // d=128 kb=64 and avoids 8B stack spills on d=128 kb=128).
            24
        } else {
            4 * (self.rt + ct)
        };
        for (k, mb) in members.iter().enumerate() {
            r += match (&self.group.roles[k], &mb.kind) {
                // `stream-mma`: and the row operand's `a` fragments, four
                // registers a `k`-step.
                (StreamRole::Produce, UKind::Tile { site }) if self.mma.is_some() => {
                    let mk = mma_k(self.mma.unwrap());
                    self.rt * ct + 4 * site.k / mk
                }
                // `lane-stream`: a thread's `b` rows' partials, each step's
                // `b` row vectors and its key's.
                (StreamRole::Produce, UKind::Tile { site }) if self.lanes > 0 => {
                    let v = if site.k.is_multiple_of(4) { 4 } else { 1 };
                    fly = fly.max(up.max(1) * v * (self.b + 1));
                    self.rt * ct + self.b
                }
                (StreamRole::Produce, UKind::Tile { site }) if planned => {
                    let v = if site.k.is_multiple_of(4) { 4 } else { 1 };
                    fly = fly.max(up * v * (self.rt + ct));
                    self.rt * ct
                }
                (StreamRole::Produce, _) => self.rt * ct,
                (StreamRole::Cell { .. }, _) => self.rt * ct / 2,
                (StreamRole::Consume { .. }, UKind::Tile { site }) => {
                    let oc = self.oc(site.c).0;
                    if planned {
                        fly = fly.max(uc * 4 * (self.rt + oc));
                    }
                    self.rt * oc
                }
                (StreamRole::Fold { .. }, _) => 2 * self.rt,
                _ => 0,
            };
        }
        // R3: the row block's last block reads every slice's partial states
        // back (each consumer's columns, each fold's row value) — `s` of
        // each in flight, after the window loop's operands.
        if self.s > 1 && planned {
            let state: u64 = members
                .iter()
                .enumerate()
                .map(|(k, mb)| match (&self.group.roles[k], &mb.kind) {
                    (StreamRole::Consume { .. }, UKind::Tile { site }) => {
                        self.rt * self.oc(site.c).0
                    }
                    (StreamRole::Fold { .. }, _) => self.rt,
                    _ => 0,
                })
                .sum();
            fly = fly.max(self.s * state);
        }
        r + fly + if planned { STREAM_REG_SLACK } else { 0 }
    }

    /// The blocks an SM holds at this geometry — its threads, shared memory
    /// and the registers the model counts ([`Self::regs`]): the residency
    /// [`FnEmit::stream_ns`] prices, and the kernel's `.minnctapersm`
    /// (sweep-attention: without it ptxas, not knowing the launch's dynamic
    /// shared memory, capped a 76 KB block at 128 registers for a second
    /// block that never fits — 8 bytes spilled; declared, 168 and none).
    /// stream-regs (planned): the registers as `ptxas` caps them at a
    /// residency ([`crate::profile::Gpu::reg_cap`], the register file per
    /// scheduler), not the whole file over the block's threads.
    pub fn per_sm(&self, gpu: &crate::profile::Gpu, members: &[UMember], smem: u64) -> u64 {
        let regs = self.regs(members).max(32);
        let by_regs = match self.unroll.0 > 0 && self.mma.is_none() {
            true => gpu.blocks_for_regs(self.threads, regs),
            false => gpu.regs_per_sm / (self.threads * regs),
        };
        self.fit_sm(gpu, smem).min(by_regs).max(1)
    }

    /// The blocks an SM holds by its threads, shared memory and block slots
    /// alone.
    fn fit_sm(&self, gpu: &crate::profile::Gpu, smem: u64) -> u64 {
        (gpu.max_threads_per_sm / self.threads)
            .min(gpu.smem_per_sm / smem.max(1))
            .min(gpu.max_blocks_per_sm)
            .max(1)
    }

    /// **stream-regs: the FFMA loops' unroll, planned against the register
    /// file** — the residency the block's threads and shared memory allow
    /// first (the latency the window loop's barriers need hidden), then each
    /// loop's steps a trip: the most (a power of two dividing its trips, the
    /// producer's at most [`STREAM_P_UNROLL`], the consumer's its whole
    /// window) whose operands in flight [`Self::regs`] fits the cap that
    /// residency leaves a thread ([`crate::profile::Gpu::reg_cap`]); where
    /// one step each does not fit, the residency [`Self::per_sm`] derives
    /// from them. `false`: no residency holds even one step (more than a
    /// thread's registers) — not admitted. A matrix-product stream keeps
    /// LLVM's unroll (its count unplanned).
    pub fn plan_regs(&mut self, gpu: &crate::profile::Gpu, members: &[UMember], smem: u64) -> bool {
        if self.mma.is_some() {
            self.unroll = (0, 0);
            return self.regs(members) <= gpu.regs_per_thread;
        }
        let cap = gpu.reg_cap(self.threads, self.fit_sm(gpu, smem));
        let d = members
            .iter()
            .zip(&self.group.roles)
            .find_map(|(mb, r)| match (r, &mb.kind) {
                (StreamRole::Produce, UKind::Tile { site }) => Some(site.k),
                _ => None,
            })
            .unwrap_or(4);
        // `lane-stream`: a lane's steps are its `1 ÷ lanes` of them; its
        // consumer copy's window `kb ÷ rep` keys.
        let ptrips = d / if d.is_multiple_of(4) { 4 } else { 1 } / self.lanes.max(1);
        let steps = |n: u64, most: u64| {
            let mut u = 1u64;
            while u * 2 <= most.min(n) && n.is_multiple_of(u * 2) {
                u *= 2;
            }
            u
        };
        let ckeys = self.kb / self.rep() / 4;
        let (mut up, mut uc) = (steps(ptrips, STREAM_P_UNROLL), steps(ckeys, ckeys));
        loop {
            self.unroll = (up, uc);
            if self.regs(members) <= cap || (up == 1 && uc == 1) {
                break;
            }
            // Halve the loop whose operands in flight bind.
            let ct = self.ct();
            let oc = members
                .iter()
                .zip(&self.group.roles)
                .find_map(|(mb, r)| match (r, &mb.kind) {
                    (StreamRole::Consume { .. }, UKind::Tile { site }) => Some(self.oc(site.c).0),
                    _ => None,
                })
                .unwrap_or(0);
            if uc > 1 && (up == 1 || uc * (self.rt + oc) >= up * (self.rt + ct)) {
                uc /= 2;
            } else {
                up /= 2;
            }
        }
        gpu.blocks_for_regs(self.threads, self.regs(members)) > 0
    }

    /// Whether either window operand streams via `cp.async`.
    pub fn cp_any(&self) -> bool {
        self.cp_k || self.cp_v
    }

    /// The intent fields:
    /// `stream=b<b>xkb<kb>:rt<rt>g<g>t<threads>[:mma][:cp][:s<s>]`.
    pub fn label(&self) -> String {
        format!(
            "b{}xkb{}:rt{}g{}t{}{}{}{}{}",
            self.b,
            self.kb,
            self.rt,
            self.g,
            self.threads,
            match self.lanes {
                0 => String::new(),
                l => format!(":ln{l}"),
            },
            if self.wgmma {
                ":wgmma"
            } else if self.mma.is_some() {
                ":mma"
            } else {
                ""
            },
            if self.cp_any() { ":cp" } else { "" },
            match self.s {
                1 => String::new(),
                s => format!(":s{s}"),
            }
        )
    }
}

/// Which address of a tile site.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Operand {
    A,
    B,
    Out,
}

/// An axis of a tile site's address.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Ax {
    Lane,
    K,
}

/// A tile site's address over `(i, lane, k)`: its plain read, its
/// mixed-radix form, or the plain output `i·c + lane`.
#[derive(Clone, Debug)]
pub(crate) enum Addr {
    Plain(mapal_ir::TileRead),
    Radix(mapal_ir::RadixAddr),
    Out(u64),
}

impl Addr {
    pub fn of(site: &mapal_ir::TileSite, op: Operand) -> Addr {
        let r = site.radix.as_deref();
        match op {
            Operand::A => match r.and_then(|r| r.a.clone()) {
                Some(x) => Addr::Radix(x),
                None => Addr::Plain(site.a.clone()),
            },
            Operand::B => match r.and_then(|r| r.b.clone()) {
                Some(x) => Addr::Radix(x),
                None => Addr::Plain(site.b.clone()),
            },
            Operand::Out => match r.and_then(|r| r.out.clone()) {
                Some(x) => Addr::Radix(x),
                None => Addr::Out(site.c),
            },
        }
    }

    /// Consecutive elements along `ax` over `n` of it, and every other term
    /// a multiple of 4: 16-byte chunks at every row.
    pub fn vec(&self, ax: Ax, n: u64) -> bool {
        self.vec_by(ax, n, 4)
    }

    /// [`Self::vec`] for elements `per` a 16-byte chunk (8 of a 2-byte
    /// format): every term a multiple of `per`.
    pub fn vec_by(&self, ax: Ax, n: u64, per: u64) -> bool {
        if !n.is_multiple_of(per) {
            return false;
        }
        match self {
            Addr::Plain(r) => {
                let (unit, other) = match ax {
                    Ax::Lane => (r.clane, r.ck),
                    Ax::K => (r.ck, r.clane),
                };
                unit == 1
                    && other.is_multiple_of(per)
                    && r.ci.is_multiple_of(per)
                    && r.base.is_multiple_of(per)
                    && r.ksplit.is_none()
            }
            Addr::Radix(r) => {
                let (along, other) = match ax {
                    Ax::Lane => (&r.lane, &r.k),
                    Ax::K => (&r.k, &r.lane),
                };
                let unit = matches!(along[..], [d] if d.stride == 1 && d.coef == 1 && d.radix >= n);
                unit && r.base.is_multiple_of(per)
                    && other.iter().chain(&r.i).all(|d| d.coef.is_multiple_of(per))
            }
            Addr::Out(c) => ax == Ax::Lane && c.is_multiple_of(per),
        }
    }
}

/// A streamed unit's launch geometry.
pub(crate) fn stream_geo(u: &Unit, st: &Stream) -> Geo {
    let n = u.members.len();
    Geo {
        lanes: st.threads,
        gx: u.rows / st.b * st.s,
        block: st.threads,
        smem: st.layout(&u.members).total,
        tree: vec![None; n],
        kept: vec![None; n],
        xrow: Vec::new(),
        part: None,
        panel: None,
    }
}

/// A member's window values, per thread cell `y·ct + z`.
type Vals = Vec<String>;
