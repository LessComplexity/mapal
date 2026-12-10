//! Warp-cooperative k-major 1-row GEMV geometry (`warp_admits`, `warp_fit`),
//! split out of `launch_rules.rs` to stay under the file-size cap.

use super::*;

/// Whether `site` is eligible for warp-cooperative k-major 1-row GEMV
/// (`naive_warp`): free fold order (warp-shuffle tree), `stride-lanes` on,
/// single row over plain affine k-major `b` and lane-invariant contiguous `a`,
/// f32 accumulator (`shfl.sync.bfly.f32`), and at least one full warp along `k`.
pub(crate) fn warp_admits(
    site: &TileSite,
    profile: &TargetProfile,
    rungs: &crate::GpuRungs,
    free: bool,
) -> bool {
    let Some(gpu) = profile.gpu() else {
        return false;
    };
    warp_fit(site, gpu, rungs, free, 1).is_some()
}

/// Derived `(WarpGemv, block_threads)` geometry for a k-major 1-row GEMV from
/// IR layout facts and machine facts (`gpu.warp`, `gpu.fill_warps`,
/// `gpu.stream_fly_per_sm`).
pub(super) fn warp_fit(
    site: &TileSite,
    gpu: &Gpu,
    rungs: &crate::GpuRungs,
    free: bool,
    split: u64,
) -> Option<(WarpGemv, u64)> {
    let s = split.max(1);
    if !free
        || !rungs.stride_lanes
        || gpu.warp != 32
        || site.rows != 1
        || site.elem != Ty::f32()
        || site.radix.is_some()
        || site.a.ksplit.is_some()
        || site.b.ksplit.is_some()
        || site.a.clane != 0
        || site.a.ck != 1
        || site.b.ck != 1
        || site.b.clane == 1
        || !site.k.is_multiple_of(s)
    {
        return None;
    }
    let kc = site.k / s;
    if !kc.is_multiple_of(gpu.warp) || kc < gpu.warp {
        return None;
    }
    let ea = site.a.elem_bytes(&site.elem);
    let eb = site.b.elem_bytes(&site.elem);
    // Widest power-of-two vector along `k` up to 16B of `b` whose stride and
    // base offsets align cleanly on both `b` and `a` (chunked into <=16B loads).
    let mut vec = (GPU_VEC_BYTES / eb.max(1)).max(1);
    while vec > 1 {
        let b_bytes = vec * eb;
        let a_bytes = vec * ea;
        let a_chunk = a_bytes.min(GPU_VEC_BYTES);
        let ok = kc.is_multiple_of(gpu.warp * vec)
            && (site.b.base * eb).is_multiple_of(b_bytes)
            && (site.b.clane * eb).is_multiple_of(b_bytes)
            && (site.a.base * ea).is_multiple_of(a_chunk)
            && (a_bytes <= GPU_VEC_BYTES || a_bytes.is_multiple_of(GPU_VEC_BYTES));
        if ok {
            break;
        }
        vec /= 2;
    }
    // Reuse `a` across `rows` consecutive output rows per warp whenever the
    // remaining warps still provide at least 2x the part's fill target.
    let fill = gpu.fill_warps().max(gpu.sms * 4);
    let rows = [4u64, 2, 1]
        .into_iter()
        .find(|&r| r == 1 || (site.c.is_multiple_of(r) && site.c / r >= fill * 2))
        .unwrap_or(1);
    // 4 warps/block (128 threads = 1 warp per SM warp scheduler): reaches
    // 100% occupancy on every GPU (`max_blocks_per_sm >= 16`) while keeping
    // finer SM tail-wave granularity than 256-thread blocks.
    let warps = site.c / rows;
    let block = 4 * gpu.warp;
    // Little's law unroll: keep `stream_fly_per_sm` bytes of `b` in flight per
    // SM while capping `rows * unroll <= 8` (<=44 regs, 0 spills, 100% occ).
    let trips = kc / (gpu.warp * vec);
    let warps_per_sm = (warps * s)
        .div_ceil(gpu.sms.max(1))
        .min(gpu.max_threads_per_sm / gpu.warp)
        .max(1);
    let bytes_per_warp_trip = (rows * gpu.warp * vec * eb).max(1);
    let max_u = (8 / rows).clamp(1, 4);
    let min_u = if rows <= 2 && trips >= 2 { 2 } else { 1 };
    let mut unroll = gpu
        .stream_fly_per_sm()
        .div_ceil(warps_per_sm * bytes_per_warp_trip)
        .next_power_of_two()
        .clamp(min_u, max_u);
    while unroll > 1 && !trips.is_multiple_of(unroll) {
        unroll /= 2;
    }
    Some((WarpGemv { rows, vec, unroll }, block))
}
