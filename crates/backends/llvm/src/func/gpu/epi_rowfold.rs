//! The epilogue kernel records, generated-kernel ids and the row-fold kernel text.

use super::*;

/// **S54 R1, the device half: the per-cell consumers a site's store
/// evaluates** (`resident.rs:Epi`), in the terms the kernel needs. Group value
/// 0 is the site's accumulator, `k + 1` call `k`'s result.
#[derive(Clone, PartialEq, Eq)]
pub(crate) struct EpiKernel {
    /// The site's own output is stored (a reader outside the group).
    pub store_out: bool,
    /// Device pointers to complete operands, after `a, b, out` (`%x<i>`).
    pub caps: usize,
    pub calls: Vec<EpiCall>,
    /// device-geometry `tile-post`: the site's own body after its fold,
    /// `ret @callee(arg, acc)` — its result is group value 0.
    pub post: Option<EpiCall>,
    /// `tile-post`: the LLVM types of the numbers the epilogue reads by
    /// value (`%u<j>`, 8-byte arguments after the stored pointers).
    pub uniforms: Vec<String>,
}

// The kernel id hashes this text: a group without a post keeps the id it
// had before `tile-post` existed.
impl std::fmt::Debug for EpiKernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut d = f.debug_struct("EpiKernel");
        d.field("store_out", &self.store_out)
            .field("caps", &self.caps)
            .field("calls", &self.calls);
        if let Some(p) = &self.post {
            d.field("post", p);
        }
        if !self.uniforms.is_empty() {
            d.field("uniforms", &self.uniforms);
        }
        d.finish()
    }
}

/// One member: `ret @callee(arg)`, its input assembled field by field.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct EpiCall {
    pub callee: String,
    /// The body's input type: a scalar element, or a `{ … }` struct.
    pub arg: String,
    pub ret: String,
    pub fields: Vec<EpiArg>,
    /// Stored (`%y<j>`, in call order among the stored).
    pub store: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EpiArg {
    /// Group value `k`, by value (a mapped element).
    Value(usize),
    /// Group value `k` through a one-cell buffer: a captured array the body
    /// reads at `t`, which its device variant reads at 0.
    Cell(usize),
    /// Operand pointer `%x<i>`.
    Cap(usize),
    /// The cell index `t`, `i32`.
    Index,
    /// `tile-post`: an array only the site's fold reads — the epilogue
    /// variant never touches it (`ptr null`).
    Null,
    /// `tile-post`: uniform `j` (`%uv<j>`), by value.
    Uniform(usize),
}

/// A grouped site for the device unit: its function and morphism (its plain
/// kernel is not emitted), geometry and epilogue.
pub(crate) struct EpiSite {
    pub f: mapal_ir::FuncId,
    pub m: mapal_ir::MorphismId,
    pub site: TileSite,
    pub k: EpiKernel,
    /// plan-cost `linear` (§4a concat): the site table's terms and each
    /// term's partitions (`z = term·S + part`); 0 on an epilogue group.
    pub terms: u64,
    pub s: u64,
}

pub(crate) fn kernel_name(id: u64) -> String {
    format!("mapal_tile_{id:016x}")
}

/// A `devgen` kernel's id: FNV-1a over its body's name, length and profile —
/// the host passes it, the device unit names the kernel `mapal_gen_<id>`.
pub(crate) fn gen_id(body: &str, n: u64, profile: &TargetProfile) -> u64 {
    format!("gen|{body}|{n}|{}", profile.name)
        .bytes()
        .fold(0xcbf2_9ce4_8422_2325, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
        })
}

/// A `devgen` producer for the device unit: `(id, body fn name, element
/// type, the body's own emitted text)`.
pub(crate) type GenKernel = (u64, String, String, String);

/// `out[i] = body(i)`, one thread per element: the host's own body text runs
/// on the device (a clean leaf fn is scalar IR with no host symbol), so the
/// element is the host's bit for bit.
pub(super) fn gen_kernel_text(id: u64, callee: &str, elem: &str) -> String {
    format!(
        "define ptx_kernel void @mapal_gen_{id:016x}(ptr addrspace(1) %o, i64 %n) \
         \"nvvm.maxntid\"=\"{GEN_THREADS}\" {{\n\
         entry:\n\
         \x20 %t = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()\n\
         \x20 %b = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()\n\
         \x20 %t64 = zext i32 %t to i64\n\
         \x20 %b64 = zext i32 %b to i64\n\
         \x20 %base = mul i64 %b64, {GEN_THREADS}\n\
         \x20 %i = add i64 %base, %t64\n\
         \x20 %in = icmp ult i64 %i, %n\n\
         \x20 br i1 %in, label %body, label %done\n\
         body:\n\
         \x20 %x = trunc i64 %i to i32\n\
         \x20 %v = call {elem} @{callee}(i32 %x)\n\
         \x20 %p = getelementptr inbounds {elem}, ptr addrspace(1) %o, i64 %i\n\
         \x20 store {elem} %v, ptr addrspace(1) %p\n\
         \x20 br label %done\n\
         done:\n\
         \x20 ret void\n\
         }}\n"
    )
}

/// A device row fold's kernel id (S54 `rowfold`): FNV-1a over the site (its
/// read already re-addressed for a column-major producer) and the profile.
/// Named `mapal_tile_<id>` like a site's, so the runtime's `launch` finds it.
pub(crate) fn rowfold_id(site: &RowFoldSite, profile: &TargetProfile, lanes: u64) -> u64 {
    let l = if lanes > 1 {
        format!("|lanes={lanes}")
    } else {
        String::new()
    };
    format!("rowfold|{site:?}|{}{l}", profile.name)
        .bytes()
        .fold(0xcbf2_9ce4_8422_2325, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
        })
}

/// A cell kernel's id (`devmap`): FNV-1a over its body's name, extent and
/// profile. The kernel is named like a site's (`mapal_tile_<id>`), which is
/// how `mapal_gpu_launchv` finds it; the `cell` key keeps the two apart.
pub(crate) fn cell_id(body: &str, n: u64, profile: &TargetProfile) -> u64 {
    format!("cell|{body}|{n}|{}", profile.name)
        .bytes()
        .fold(0xcbf2_9ce4_8422_2325, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
        })
}

/// A row fold's launch `(blocks, threads)`: one thread per row, and the rows
/// spread over every SM — a block of `rows / sms` threads rounded up to a
/// warp, at most [`NAIVE_THREADS`]. A fold has one thread per row and no more
/// (ADR-0028 D4), so few threads that the SMs they land on, not the block
/// size, bound how many loads are in flight.
pub(crate) fn rowfold_grid(site: &RowFoldSite, profile: &TargetProfile, lanes: u64) -> (u64, u64) {
    let g = profile.gpu().expect("a device fold has a GPU profile");
    if lanes > 1 {
        // `fold-lanes`: a warp a row, whole warps per block.
        return (
            site.rows.saturating_mul(lanes).div_ceil(NAIVE_THREADS),
            NAIVE_THREADS,
        );
    }
    let threads = site
        .rows
        .div_ceil(g.sms)
        .next_multiple_of(g.warp)
        .min(NAIVE_THREADS);
    (site.rows.div_ceil(threads), threads)
}

/// `o[i] = fold_k (seed, ⊕) a[base + ci·i + ck·k]`, one thread per row, `k`
/// in order: the host fold's chain, so its bits. The step is the host's own
/// instruction (`fadd`/`fsub`/`fmul`, or `fcmp` + `select` for a running
/// max/min) in the source's operand order, never `contract`ed. The kernel
/// takes the site ABI's three pointers; `%b` is unused.
/// recurrence-precision item 2 `fold-lanes`: threads a row of a device row
/// fold folds over — a warp where the order is free (the default face,
/// ADR-0040), the step regroups (`+`, `×`, running max/min) over `f32`, the
/// fold is at least a warp long, plain (no window, no tap split) and its
/// rows leave the part's resident threads idle. 1 otherwise — and 1 over a
/// column-major operand (`colmajor`: its producing tile stores in the fold's
/// order, `rowfold-layout`): one thread a row already reads consecutive
/// addresses across a warp, where lanes along `k` would read `rows` apart
/// (the rtx-4090 measurement that once kept `fold-lanes` off there).
pub(crate) fn rowfold_lanes(
    site: &RowFoldSite,
    colmajor: bool,
    profile: &TargetProfile,
    contract: bool,
    arms: crate::GpuArms,
    order: Order,
) -> u64 {
    let regroups = matches!(
        site.op,
        RowFoldOp::Arith {
            op: Operation::Add | Operation::Mul,
            ..
        } | RowFoldOp::Select { .. }
    );
    match host_rungs(profile, contract, arms).fold_lanes
        && !colmajor
        && regroups
        && site.w == 1
        && site.a.ksplit.is_none()
    {
        true => warp_lanes(profile, order, &site.elem, site.k, site.rows),
        false => 1,
    }
}

/// The lane gate `fold-lanes` and `cell-lanes` share: a warp per unit (a row,
/// a cell) where the order is free (ADR-0040), the fold is f32 and at least a
/// warp long, and `units` warps fit the part's resident threads. 1 otherwise.
pub(crate) fn warp_lanes(
    profile: &TargetProfile,
    order: Order,
    elem: &Ty,
    k: u64,
    units: u64,
) -> u64 {
    let Some(g) = profile.gpu() else { return 1 };
    let fits = units.saturating_mul(g.warp) <= g.sms.saturating_mul(g.max_threads_per_sm);
    match order == Order::Free && g.warp == 32 && *elem == Ty::f32() && k >= g.warp && fits {
        true => g.warp,
        false => 1,
    }
}

/// A device row fold's kernel: its name, and its `; mapal.plan` line + text.
pub(super) fn rowfold_entry(
    s: &RowFoldSite,
    colmajor: bool,
    profile: &TargetProfile,
    contract: bool,
    arms: crate::GpuArms,
    order: Order,
) -> (String, String) {
    let lanes = rowfold_lanes(s, colmajor, profile, contract, arms, order);
    let name = kernel_name(rowfold_id(s, profile, lanes));
    let (gx, block) = rowfold_grid(s, profile, lanes);
    let l = if lanes > 1 {
        format!(" lanes={lanes}")
    } else {
        String::new()
    };
    let text = format!(
        "; mapal.plan kernel={name} kind=rowfold rows={} k={} gx={gx} block={block}{l}\n",
        s.rows, s.k
    ) + &rowfold_kernel_text(&name, s, profile, lanes);
    (name, text)
}

/// `fold-lanes` (`lanes > 1`): a warp a row — lane `l` folds `k = l, l +
/// lanes, …` from the step's identity (a running max/min's from the seed),
/// a butterfly of shuffles combines the partials, `⊕` the seed once, lane 0
/// stores.
pub(super) fn rowfold_kernel_text(
    name: &str,
    s: &RowFoldSite,
    profile: &TargetProfile,
    lanes: u64,
) -> String {
    let (_, threads) = rowfold_grid(s, profile, lanes);
    let t = lower_ty(&s.elem).expect("float elem lowers");
    let e = elem_bytes_of(&s.elem);
    let seed = const_literal(&s.seed);
    let step = match s.op {
        RowFoldOp::Arith { op, acc_first } => {
            let code = match op {
                Operation::Add => "fadd",
                Operation::Sub => "fsub",
                _ => "fmul",
            };
            let (x, y) = if acc_first {
                ("%acc", "%v")
            } else {
                ("%v", "%acc")
            };
            format!("  %accn = {code} {t} {x}, {y}\n")
        }
        RowFoldOp::Select {
            cmp,
            acc_lhs,
            acc_if_true,
        } => {
            let pred = match cmp {
                Operation::Lt => "olt",
                Operation::Gt => "ogt",
                Operation::Le => "ole",
                _ => "oge",
            };
            let (x, y) = if acc_lhs {
                ("%acc", "%v")
            } else {
                ("%v", "%acc")
            };
            let (p, q) = if acc_if_true {
                ("%acc", "%v")
            } else {
                ("%v", "%acc")
            };
            format!("  %c = fcmp {pred} {t} {x}, {y}\n  %accn = select i1 %c, {t} {p}, {t} {q}\n")
        }
    };
    let (rows, k, ci, base) = (s.rows, s.k, s.a.ci, s.a.base);
    // generic-fusion `window`: the cell's row and lane `(t÷w, t%w)`, and the
    // fold's taps `(k÷div, k%div)`; the plain row fold's text otherwise.
    let row = if s.w > 1 {
        format!(
            "  %iq = udiv i64 %i, {w}\n  %il = urem i64 %i, {w}\n  %rq = mul i64 %iq, {ci}\n  \
             %rl = mul i64 %il, {cl}\n  %ri = add i64 %rq, %rl\n",
            w = s.w,
            cl = s.a.clane
        )
    } else {
        format!("  %ri = mul i64 %i, {ci}\n")
    };
    let taps = match s.a.ksplit {
        Some(ks) => format!(
            "  %kq = udiv i64 %k, {d}\n  %kr = urem i64 %k, {d}\n  %kq1 = mul i64 %kq, {cq}\n  \
             %kr1 = mul i64 %kr, {cr}\n  %kk = add i64 %kq1, %kr1\n",
            d = ks.div,
            cq = ks.cq,
            cr = ks.cr
        ),
        None => format!("  %kk = mul i64 %k, {}\n", s.a.ck),
    };
    // `fold-lanes`: the row is `g ÷ lanes`, the lane `g % lanes`; each lane
    // walks `k ≡ lane` from the identity, then the warp combines.
    let (gid, k0, acc0, kstep, fin, store) = if lanes > 1 {
        let comb = |a: &str, b: &str, r: &str| match s.op {
            RowFoldOp::Arith { op, .. } => {
                format!(
                    "  {r} = {} {t} {a}, {b}\n",
                    if op == Operation::Mul { "fmul" } else { "fadd" }
                )
            }
            RowFoldOp::Select {
                cmp,
                acc_lhs,
                acc_if_true,
            } => {
                let pred = match cmp {
                    Operation::Lt => "olt",
                    Operation::Gt => "ogt",
                    Operation::Le => "ole",
                    _ => "oge",
                };
                let (x, y) = if acc_lhs { (a, b) } else { (b, a) };
                let (p, q) = if acc_if_true { (a, b) } else { (b, a) };
                format!(
                    "  {r}c = fcmp {pred} {t} {x}, {y}\n  {r} = select i1 {r}c, {t} {p}, {t} {q}\n"
                )
            }
        };
        let (identity, seeded) = match s.op {
            RowFoldOp::Arith {
                op: Operation::Mul, ..
            } => ("1.0".to_string(), true),
            RowFoldOp::Arith { .. } => ("-0.0".to_string(), true),
            RowFoldOp::Select { .. } => (seed.clone(), false),
        };
        let mut tree = String::new();
        let mut cur = "%accn".to_string();
        let mut off = lanes / 2;
        while off >= 1 {
            tree.push_str(&format!(
                "  %sh{off} = call float @llvm.nvvm.shfl.sync.bfly.f32(i32 -1, float {cur}, i32 {off}, i32 31)\n"
            ));
            let r = format!("%cb{off}");
            tree.push_str(&comb(&cur, &format!("%sh{off}"), &r));
            cur = r;
            off /= 2;
        }
        if seeded {
            let first = matches!(
                s.op,
                RowFoldOp::Arith {
                    acc_first: true,
                    ..
                }
            );
            let (a, b) = if first {
                (seed.as_str(), cur.as_str())
            } else {
                (cur.as_str(), seed.as_str())
            };
            tree.push_str(&comb(a, b, "%tot"));
            cur = "%tot".into();
        }
        (
            format!(
                "  %g = add i64 %row0, %t64\n  %i = udiv i64 %g, {lanes}\n  %ln = urem i64 %g, {lanes}\n"
            ),
            "%ln".to_string(),
            identity,
            lanes,
            "uge",
            format!(
                "{tree}  %l0 = icmp eq i64 %ln, 0\n  br i1 %l0, label %st, label %done\nst:\n  \
                 %q = getelementptr inbounds {t}, ptr addrspace(1) %o, i64 %i\n  \
                 store {t} {cur}, ptr addrspace(1) %q, align {e}\n"
            ),
        )
    } else {
        (
            "  %i = add i64 %row0, %t64\n".to_string(),
            "0".to_string(),
            seed.clone(),
            1,
            "eq",
            format!(
                "  %q = getelementptr inbounds {t}, ptr addrspace(1) %o, i64 %i\n  \
                 store {t} %accn, ptr addrspace(1) %q, align {e}\n"
            ),
        )
    };
    format!(
        "define ptx_kernel void @{name}(\
         ptr addrspace(1) noalias readonly align {e} %a, \
         ptr addrspace(1) noalias readonly align {e} %b, \
         ptr addrspace(1) noalias align {e} %o) \"nvvm.maxntid\"=\"{threads}\" {{\n\
         entry:\n\
         \x20 %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()\n\
         \x20 %bid = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()\n\
         \x20 %t64 = zext i32 %tid to i64\n\
         \x20 %b64 = zext i32 %bid to i64\n\
         \x20 %row0 = mul i64 %b64, {threads}\n\
         {gid}\
         \x20 %in = icmp ult i64 %i, {rows}\n\
         \x20 br i1 %in, label %body, label %done\n\
         body:\n\
         {row}\
         \x20 %r0 = add i64 %ri, {base}\n\
         \x20 br label %kloop\n\
         kloop:\n\
         \x20 %k = phi i64 [{k0}, %body], [%kn, %kloop]\n\
         \x20 %acc = phi {t} [{acc0}, %body], [%accn, %kloop]\n\
         {taps}\
         \x20 %x = add i64 %r0, %kk\n\
         \x20 %p = getelementptr inbounds {t}, ptr addrspace(1) %a, i64 %x\n\
         \x20 %v = load {t}, ptr addrspace(1) %p, align {e}\n\
         {step}\
         \x20 %kn = add i64 %k, {kstep}\n\
         \x20 %fin = icmp {fin} i64 %kn, {k}\n\
         \x20 br i1 %fin, label %store, label %kloop\n\
         store:\n\
         {store}\
         \x20 br label %done\n\
         done:\n\
         \x20 ret void\n\
         }}\n"
    )
}

/// A device keyed-extremum (`argmax` / `argmin`) kernel's id: FNV-1a over the
/// site and profile. Named `mapal_tile_<id>` so `mapal_gpu_launch` finds it.
pub(crate) fn argfold_id(site: &mapal_ir::ArgFoldSite, profile: &TargetProfile) -> u64 {
    format!(
        "argfold|k={}|base={}|ck={}|vt={:?}|it={:?}|vs={}|cmp={:?}|sf={}|sv={:?}|si={}|{}",
        site.k,
        site.a.base,
        site.a.ck,
        site.val_ty,
        site.idx_ty,
        site.val_slot,
        site.cmp,
        site.seed_first,
        site.seed_val,
        site.seed_idx,
        profile.name
    )
    .bytes()
    .fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// Single-CTA block size for a keyed-extremum reduction: power-of-two warps up
/// to 1024 threads, avoiding workspace allocations and extra kernel launches
/// while hiding L2 latency across warps.
pub(crate) fn argfold_grid(site: &mapal_ir::ArgFoldSite, profile: &TargetProfile) -> (u64, u64) {
    let g = profile.gpu().expect("a device argfold has a GPU profile");
    let max_t = g.max_threads_per_sm.min(1024);
    let want = if site.val_ty == Ty::f32()
        && site.a.ck == 1
        && site.a.base.is_multiple_of(4)
        && site.k >= 1024
    {
        (site.k / 4).next_power_of_two()
    } else {
        site.k.next_power_of_two()
    };
    let threads = want.clamp(g.warp.max(32), max_t);
    (1, threads)
}

pub(super) fn argfold_entry(
    s: &mapal_ir::ArgFoldSite,
    profile: &TargetProfile,
) -> (String, String) {
    let name = kernel_name(argfold_id(s, profile));
    let (gx, block) = argfold_grid(s, profile);
    let text = format!(
        "; mapal.plan kernel={name} kind=argfold k={} gx={gx} block={block}\n",
        s.k
    ) + &argfold_kernel_text(&name, s, profile);
    (name, text)
}

/// Single-CTA vectorized warp-shuffle + SMEM-tree keyed-extremum kernel.
/// Preserves exact tie-breaking (`Gt`/`Lt` keep lowest index, `Ge`/`Le` keep
/// highest index) and writes `{ val, idx }` (or `{ idx, val }` per `val_slot`)
/// to `%o`.
pub(super) fn argfold_kernel_text(
    name: &str,
    s: &mapal_ir::ArgFoldSite,
    profile: &TargetProfile,
) -> String {
    let (_, threads) = argfold_grid(s, profile);
    let warps = threads / 32;
    let vt = lower_ty(&s.val_ty).expect("argfold val_ty lowers");
    let it = lower_ty(&s.idx_ty).expect("argfold idx_ty lowers");
    let ve = elem_bytes_of(&s.val_ty);
    let ie = elem_bytes_of(&s.idx_ty);
    let is_flt = is_float(&s.val_ty);
    let is_unsigned = matches!(s.val_ty, Ty::Int { signed: false, .. });
    let out_align = ve.max(ie);
    let (t0, t1, a0, a1) = if s.val_slot == 0 {
        (&vt, &it, ve, ie)
    } else {
        (&it, &vt, ie, ve)
    };
    let out_ty = format!("{{ {t0}, {t1} }}");

    let better = |cv: &str, ci: &str, bv: &str, bi: &str, tag: &str| -> String {
        let tie_pred = match s.cmp {
            Operation::Gt | Operation::Lt => "slt",
            _ => "sgt",
        };
        if is_flt {
            let vpred = match s.cmp {
                Operation::Gt | Operation::Ge => "ogt",
                _ => "olt",
            };
            format!(
                "  %gt_{tag} = fcmp {vpred} {vt} {cv}, {bv}\n\
                 \x20 %eq_{tag} = fcmp oeq {vt} {cv}, {bv}\n\
                 \x20 %ti_{tag} = icmp {tie_pred} {it} {ci}, {bi}\n\
                 \x20 %te_{tag} = and i1 %eq_{tag}, %ti_{tag}\n\
                 \x20 %b_{tag} = or i1 %gt_{tag}, %te_{tag}\n"
            )
        } else {
            let vpred = match (s.cmp, is_unsigned) {
                (Operation::Gt | Operation::Ge, false) => "sgt",
                (Operation::Gt | Operation::Ge, true) => "ugt",
                (_, false) => "slt",
                (_, true) => "ult",
            };
            format!(
                "  %gt_{tag} = icmp {vpred} {vt} {cv}, {bv}\n\
                 \x20 %eq_{tag} = icmp eq {vt} {cv}, {bv}\n\
                 \x20 %ti_{tag} = icmp {tie_pred} {it} {ci}, {bi}\n\
                 \x20 %te_{tag} = and i1 %eq_{tag}, %ti_{tag}\n\
                 \x20 %b_{tag} = or i1 %gt_{tag}, %te_{tag}\n"
            )
        }
    };

    let shfl = |ty: &str, val: &str, off: u64, dst: &str| -> String {
        match ty {
            "float" => format!(
                "  {dst} = call float @llvm.nvvm.shfl.sync.bfly.f32(i32 -1, float {val}, i32 {off}, i32 31)\n"
            ),
            "i32" => format!(
                "  {dst} = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 {val}, i32 {off}, i32 31)\n"
            ),
            "i64" => format!(
                "  {dst}_lo = trunc i64 {val} to i32\n\
                 \x20 {dst}_sh = lshr i64 {val}, 32\n\
                 \x20 {dst}_hi = trunc i64 {dst}_sh to i32\n\
                 \x20 {dst}_slo = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 {dst}_lo, i32 {off}, i32 31)\n\
                 \x20 {dst}_shi = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 {dst}_hi, i32 {off}, i32 31)\n\
                 \x20 {dst}_zlo = zext i32 {dst}_slo to i64\n\
                 \x20 {dst}_zhi = zext i32 {dst}_shi to i64\n\
                 \x20 {dst}_s64 = shl i64 {dst}_zhi, 32\n\
                 \x20 {dst} = or i64 {dst}_zlo, {dst}_s64\n"
            ),
            "double" => format!(
                "  {dst}_bits = bitcast double {val} to i64\n\
                 \x20 {dst}_lo = trunc i64 {dst}_bits to i32\n\
                 \x20 {dst}_sh = lshr i64 {dst}_bits, 32\n\
                 \x20 {dst}_hi = trunc i64 {dst}_sh to i32\n\
                 \x20 {dst}_slo = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 {dst}_lo, i32 {off}, i32 31)\n\
                 \x20 {dst}_shi = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 {dst}_hi, i32 {off}, i32 31)\n\
                 \x20 {dst}_zlo = zext i32 {dst}_slo to i64\n\
                 \x20 {dst}_zhi = zext i32 {dst}_shi to i64\n\
                 \x20 {dst}_s64 = shl i64 {dst}_zhi, 32\n\
                 \x20 {dst}_u64 = or i64 {dst}_zlo, {dst}_s64\n\
                 \x20 {dst} = bitcast i64 {dst}_u64 to double\n"
            ),
            _ => unreachable!("unsupported argfold shuffle type {ty}"),
        }
    };

    let mut out = String::new();
    if warps > 1 {
        out.push_str(&format!(
            "@{name}.sv = internal addrspace(3) global [{warps} x {vt}] undef, align {ve}\n\
             @{name}.si = internal addrspace(3) global [{warps} x {it}] undef, align {ie}\n"
        ));
    }

    let seed_init = if s.seed_first {
        format!(
            "  %sp0 = getelementptr inbounds {vt}, ptr addrspace(1) %a, i64 {}\n\
             \x20 %bv0 = load {vt}, ptr addrspace(1) %sp0, align {ve}\n",
            s.a.base
        )
    } else {
        let lit = const_literal(s.seed_val.as_ref().expect("constant argfold seed"));
        format!("  %bv0 = select i1 true, {vt} {lit}, {vt} {lit}\n")
    };
    let bi0 = s.seed_idx;

    let use_vec4 =
        s.val_ty == Ty::f32() && s.a.ck == 1 && s.a.base.is_multiple_of(4) && s.k >= 1024;

    let mut scan = String::new();
    let (after_v, after_i) = if use_vec4 {
        let n_vec = s.k / 4;
        let v_end = n_vec * 4;
        scan.push_str(&format!(
            "  %v_in = icmp ult i64 %t64, {n_vec}\n\
             \x20 br i1 %v_in, label %vloop, label %vdone\n\
             vloop:\n\
             \x20 %vi = phi i64 [%t64, %entry], [%vin, %vloop]\n\
             \x20 %vbv = phi {vt} [%bv0, %entry], [%vbv3, %vloop]\n\
             \x20 %vbi = phi {it} [{bi0}, %entry], [%vbi3, %vloop]\n\
             \x20 %vi4 = shl i64 %vi, 2\n\
             \x20 %voff = add i64 %vi4, {base}\n\
             \x20 %vp = getelementptr inbounds float, ptr addrspace(1) %a, i64 %voff\n\
             \x20 %vec = load <4 x float>, ptr addrspace(1) %vp, align 16\n",
            base = s.a.base
        ));
        let mut prev_v = "%vbv".to_string();
        let mut prev_i = "%vbi".to_string();
        for lane in 0..4u64 {
            let e_v = format!("%ve{lane}");
            let i64_l = format!("%vi64_{lane}");
            let i_l = format!("%vii_{lane}");
            let next_v = format!("%vbv{lane}");
            let next_i = format!("%vbi{lane}");
            scan.push_str(&format!(
                "  {e_v} = extractelement <4 x float> %vec, i32 {lane}\n"
            ));
            if lane == 0 {
                scan.push_str(&format!("  {i64_l} = add i64 %vi4, 0\n"));
            } else {
                scan.push_str(&format!("  {i64_l} = add i64 %vi4, {lane}\n"));
            }
            if it == "i32" {
                scan.push_str(&format!("  {i_l} = trunc i64 {i64_l} to i32\n"));
            } else {
                scan.push_str(&format!("  {i_l} = add i64 {i64_l}, 0\n"));
            }
            scan.push_str(&better(&e_v, &i_l, &prev_v, &prev_i, &format!("v{lane}")));
            scan.push_str(&format!(
                "  {next_v} = select i1 %b_v{lane}, {vt} {e_v}, {vt} {prev_v}\n\
                 \x20 {next_i} = select i1 %b_v{lane}, {it} {i_l}, {it} {prev_i}\n"
            ));
            prev_v = next_v;
            prev_i = next_i;
        }
        scan.push_str(&format!(
            "  %vin = add i64 %vi, {threads}\n\
             \x20 %vfin = icmp uge i64 %vin, {n_vec}\n\
             \x20 br i1 %vfin, label %vdone, label %vloop\n\
             vdone:\n\
             \x20 %bv_v = phi {vt} [%bv0, %entry], [%vbv3, %vloop]\n\
             \x20 %bi_v = phi {it} [{bi0}, %entry], [%vbi3, %vloop]\n"
        ));
        if v_end < s.k {
            scan.push_str(&format!(
                "  %ti0 = add i64 %t64, {v_end}\n\
                 \x20 %t_in = icmp ult i64 %ti0, {k}\n\
                 \x20 br i1 %t_in, label %tloop, label %tdone\n\
                 tloop:\n\
                 \x20 %tk = phi i64 [%ti0, %vdone], [%tkn, %tloop]\n\
                 \x20 %tbv = phi {vt} [%bv_v, %vdone], [%tbvn, %tloop]\n\
                 \x20 %tbi = phi {it} [%bi_v, %vdone], [%tbin, %tloop]\n\
                 \x20 %toff = add i64 %tk, {base}\n\
                 \x20 %tp = getelementptr inbounds {vt}, ptr addrspace(1) %a, i64 %toff\n\
                 \x20 %tv = load {vt}, ptr addrspace(1) %tp, align {ve}\n",
                k = s.k,
                base = s.a.base
            ));
            if it == "i32" {
                scan.push_str("  %tki = trunc i64 %tk to i32\n");
            } else {
                scan.push_str("  %tki = add i64 %tk, 0\n");
            }
            scan.push_str(&better("%tv", "%tki", "%tbv", "%tbi", "tail"));
            scan.push_str(&format!(
                "  %tbvn = select i1 %b_tail, {vt} %tv, {vt} %tbv\n\
                 \x20 %tbin = select i1 %b_tail, {it} %tki, {it} %tbi\n\
                 \x20 %tkn = add i64 %tk, {threads}\n\
                 \x20 %tfin = icmp uge i64 %tkn, {k}\n\
                 \x20 br i1 %tfin, label %tdone, label %tloop\n\
                 tdone:\n\
                 \x20 %rv0 = phi {vt} [%bv_v, %vdone], [%tbvn, %tloop]\n\
                 \x20 %ri0 = phi {it} [%bi_v, %vdone], [%tbin, %tloop]\n",
                k = s.k
            ));
            ("%rv0".to_string(), "%ri0".to_string())
        } else {
            ("%bv_v".to_string(), "%bi_v".to_string())
        }
    } else {
        scan.push_str(&format!(
            "  %s_in = icmp ult i64 %t64, {k}\n\
             \x20 br i1 %s_in, label %sloop, label %sdone\n\
             sloop:\n\
             \x20 %sk = phi i64 [%t64, %entry], [%skn, %sloop]\n\
             \x20 %sbv = phi {vt} [%bv0, %entry], [%sbvn, %sloop]\n\
             \x20 %sbi = phi {it} [{bi0}, %entry], [%sbin, %sloop]\n\
             \x20 %skm = mul i64 %sk, {ck}\n\
             \x20 %soff = add i64 %skm, {base}\n\
             \x20 %sp = getelementptr inbounds {vt}, ptr addrspace(1) %a, i64 %soff\n\
             \x20 %sv = load {vt}, ptr addrspace(1) %sp, align {ve}\n",
            k = s.k,
            ck = s.a.ck,
            base = s.a.base
        ));
        if it == "i32" {
            scan.push_str("  %ski = trunc i64 %sk to i32\n");
        } else {
            scan.push_str("  %ski = add i64 %sk, 0\n");
        }
        scan.push_str(&better("%sv", "%ski", "%sbv", "%sbi", "sc"));
        scan.push_str(&format!(
            "  %sbvn = select i1 %b_sc, {vt} %sv, {vt} %sbv\n\
             \x20 %sbin = select i1 %b_sc, {it} %ski, {it} %sbi\n\
             \x20 %skn = add i64 %sk, {threads}\n\
             \x20 %sfin = icmp uge i64 %skn, {k}\n\
             \x20 br i1 %sfin, label %sdone, label %sloop\n\
             sdone:\n\
             \x20 %rv0 = phi {vt} [%bv0, %entry], [%sbvn, %sloop]\n\
             \x20 %ri0 = phi {it} [{bi0}, %entry], [%sbin, %sloop]\n",
            k = s.k
        ));
        ("%rv0".to_string(), "%ri0".to_string())
    };

    let mut reduce = String::new();
    let mut cur_v = after_v;
    let mut cur_i = after_i;
    for off in [16u64, 8, 4, 2, 1] {
        let sh_v = format!("%wv{off}");
        let sh_i = format!("%wi{off}");
        let nv = format!("%wcv{off}");
        let ni = format!("%wci{off}");
        reduce.push_str(&shfl(&vt, &cur_v, off, &sh_v));
        reduce.push_str(&shfl(&it, &cur_i, off, &sh_i));
        reduce.push_str(&better(&sh_v, &sh_i, &cur_v, &cur_i, &format!("w{off}")));
        reduce.push_str(&format!(
            "  {nv} = select i1 %b_w{off}, {vt} {sh_v}, {vt} {cur_v}\n\
             \x20 {ni} = select i1 %b_w{off}, {it} {sh_i}, {it} {cur_i}\n"
        ));
        cur_v = nv;
        cur_i = ni;
    }

    let (fin_v, fin_i) = if warps > 1 {
        reduce.push_str(&format!(
            "  %lane = and i32 %tid, 31\n\
             \x20 %wid = lshr i32 %tid, 5\n\
             \x20 %is_l0 = icmp eq i32 %lane, 0\n\
             \x20 br i1 %is_l0, label %wstore, label %wsync\n\
             wstore:\n\
             \x20 %wid64 = zext i32 %wid to i64\n\
             \x20 %svp = getelementptr inbounds [{warps} x {vt}], ptr addrspace(3) @{name}.sv, i64 0, i64 %wid64\n\
             \x20 store {vt} {cur_v}, ptr addrspace(3) %svp, align {ve}\n\
             \x20 %sip = getelementptr inbounds [{warps} x {it}], ptr addrspace(3) @{name}.si, i64 0, i64 %wid64\n\
             \x20 store {it} {cur_i}, ptr addrspace(3) %sip, align {ie}\n\
             \x20 br label %wsync\n\
             wsync:\n\
             \x20 call void @llvm.nvvm.barrier0()\n\
             \x20 %is_w0 = icmp eq i32 %wid, 0\n\
             \x20 br i1 %is_w0, label %w0red, label %done\n\
             w0red:\n\
             \x20 %in_w = icmp ult i32 %lane, {warps}\n\
             \x20 %lidx = select i1 %in_w, i32 %lane, i32 0\n\
             \x20 %lidx64 = zext i32 %lidx to i64\n\
             \x20 %fvp = getelementptr inbounds [{warps} x {vt}], ptr addrspace(3) @{name}.sv, i64 0, i64 %lidx64\n\
             \x20 %fv0 = load {vt}, ptr addrspace(3) %fvp, align {ve}\n\
             \x20 %fip = getelementptr inbounds [{warps} x {it}], ptr addrspace(3) @{name}.si, i64 0, i64 %lidx64\n\
             \x20 %fi0 = load {it}, ptr addrspace(3) %fip, align {ie}\n"
        ));
        let mut fv = "%fv0".to_string();
        let mut fi = "%fi0".to_string();
        let mut off = warps / 2;
        while off >= 1 {
            let sh_v = format!("%fv_s{off}");
            let sh_i = format!("%fi_s{off}");
            let nv = format!("%fv_c{off}");
            let ni = format!("%fi_c{off}");
            reduce.push_str(&shfl(&vt, &fv, off, &sh_v));
            reduce.push_str(&shfl(&it, &fi, off, &sh_i));
            reduce.push_str(&better(&sh_v, &sh_i, &fv, &fi, &format!("f{off}")));
            reduce.push_str(&format!(
                "  {nv} = select i1 %b_f{off}, {vt} {sh_v}, {vt} {fv}\n\
                 \x20 {ni} = select i1 %b_f{off}, {it} {sh_i}, {it} {fi}\n"
            ));
            fv = nv;
            fi = ni;
            off /= 2;
        }
        (fv, fi)
    } else {
        (cur_v, cur_i)
    };

    let (f0, f1) = if s.val_slot == 0 {
        (&fin_v, &fin_i)
    } else {
        (&fin_i, &fin_v)
    };

    out.push_str(&format!(
        "define ptx_kernel void @{name}(\
         ptr addrspace(1) noalias readonly align {ve} %a, \
         ptr addrspace(1) noalias readonly align {ve} %b, \
         ptr addrspace(1) noalias align {out_align} %o) \"nvvm.maxntid\"=\"{threads}\" {{\n\
         entry:\n\
         \x20 %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()\n\
         \x20 %t64 = zext i32 %tid to i64\n\
         {seed_init}\
         {scan}\
         {reduce}\
         \x20 %is_t0 = icmp eq i32 %tid, 0\n\
         \x20 br i1 %is_t0, label %st, label %done\n\
         st:\n\
         \x20 %p0 = getelementptr inbounds {out_ty}, ptr addrspace(1) %o, i32 0, i32 0\n\
         \x20 store {t0} {f0}, ptr addrspace(1) %p0, align {a0}\n\
         \x20 %p1 = getelementptr inbounds {out_ty}, ptr addrspace(1) %o, i32 0, i32 1\n\
         \x20 store {t1} {f1}, ptr addrspace(1) %p1, align {a1}\n\
         \x20 br label %done\n\
         done:\n\
         \x20 ret void\n\
         }}\n"
    ));
    out
}
