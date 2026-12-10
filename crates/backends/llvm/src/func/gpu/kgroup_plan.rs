//! fill-along-k `k-groups`: an under-filled one-cell kernel cut along its
//! fold inside the block ([`kgroup_fit`]). A block of [`NAIVE_THREADS`]
//! threads runs `block / kg` cells as `kg` groups: group `q` folds the `q`-th
//! `k / kg` run of every one of its cells in order (the split kernel's
//! partition `z`, taken from the thread instead of `ctaid.y`), the groups'
//! partials meet in shared memory and a tree of `log₂ kg` barriers combines
//! them — the fold's own `⊕` (ADR-0040 D4 on the free face: the order is the
//! emitter's, the a-priori bound any order's) — before one plain store. No
//! zero pass, no atomics, no second launch: the grid spreads a skinny site's
//! bytes over `kg` times the SMs and stays one unsplit launch (it merges with
//! its neighbours, kernel-merging `horizontal`).
//!
//! The decode step's retained K / V row (`1 × 256 × 256`, 256 KiB of
//! weights): one 256-thread block a matrix streamed it on one SM, 4.29 µs a
//! step; hand Mojo's `steps_kv` runs the same bytes as 8 k-groups × 32
//! columns a block over 16 SMs (mojo-gaps "GPU step loops", root cause 1).

use super::*;

/// The most groups a block takes: a group's cells stay a whole 32-byte
/// sector of an `f32` lane run (`NAIVE_THREADS / 32 = 8` cells), the
/// coalescing unit of the one-cell kernel's `b` loads.
pub(crate) const KG_MAX: u64 = 32;

/// The one-cell kernel's launch with `kg` groups a block: `block / kg`
/// cells a block, the groups' partials in `block · e` bytes of shared memory.
pub(crate) fn kgroup_launch(site: &TileSite, l: &Launch, kg: u64) -> Launch {
    let e = elem_bytes_of(&site.elem);
    Launch {
        gx: (site.rows * site.c) / (NAIVE_THREADS / kg),
        gy: 1,
        block: NAIVE_THREADS,
        smem: NAIVE_THREADS * e,
        cells: 1,
        kg,
        ..*l
    }
}

/// **The k-groups rule**: the groups a block of the one-cell kernel cuts
/// `site`'s fold into, 1 where one chain a cell stays — the rung off, an
/// ordered face (the fold walks `k` in order: `free` false), a window or a
/// whole radix fold (`k` never cut, [`combine`]), a grid that already gives
/// the part its warps ([`Gpu::fill_warps`]: nothing to fill), or no count the
/// cost model prices below the one-cell kernel. Candidates: `kg` a power of
/// two up to [`KG_MAX`] dividing `k`, whose cells a block (`NAIVE_THREADS /
/// kg`) divide the site's cells; each priced by [`TargetProfile::site_ns`]
/// over [`plan_shape`] — its blocks' distinct bytes at the rate one SM
/// streams alone after the loaded latency, plus its tree — on the profile's
/// plan rates, or the ones its properties derive ([`TargetProfile::priced`]).
/// `l` is the one-cell launch the rules gave the site; a forced count
/// (`--geom=kg=`) is the only candidate, taken unpriced where it divides.
pub(crate) fn kgroup_fit(site: &TileSite, profile: &TargetProfile, l: &Launch, free: bool) -> u64 {
    let Some(gpu) = profile.gpu() else {
        return 1;
    };
    let cells = site.rows * site.c;
    let window = site.a.ksplit.is_some() || site.b.ksplit.is_some() || radix_whole(site);
    let one_cell = l.tiled.is_none()
        && l.mma.is_none()
        && l.wgmma.is_none()
        && l.win.is_none()
        && l.warp.is_none();
    let warps = cell_blocks(site, 1) * NAIVE_THREADS.div_ceil(gpu.warp);
    let forced = gpu.geom.kg;
    let admit = l.rungs.k_groups
        && free
        && one_cell
        && l.cells == 1
        && !window
        && cells > 0
        && site.k > 1
        && (forced > 0 || warps < gpu.fill_warps());
    if !admit {
        return 1;
    }
    let divides = |kg: u64| {
        kg > 1
            && kg <= KG_MAX
            && site.k.is_multiple_of(kg)
            && NAIVE_THREADS.is_multiple_of(kg)
            && cells.is_multiple_of(NAIVE_THREADS / kg)
    };
    if forced > 0 {
        return if divides(forced) { forced } else { 1 };
    }
    let priced = profile.priced();
    let Some(gpu) = priced.gpu() else {
        return 1;
    };
    let ns = |x: &Launch| {
        priced
            .site_ns(&plan_shape(site, x, Combine::None, gpu))
            .map(|c| c.ns)
    };
    let Some(base) = ns(l) else {
        return 1;
    };
    let mut best = (base, 1);
    for kg in (1..=KG_MAX.ilog2())
        .map(|j| 1u64 << j)
        .filter(|&g| divides(g))
    {
        if let Some(t) = ns(&kgroup_launch(site, l, kg))
            && t < best.0
        {
            best = (t, kg);
        }
    }
    best.1
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::RTX_5080;
    use mapal_ir::Ty;

    /// `o[j] = Σ_k a[k] · b[k·c + j]`: a one-row GEMV (`a` the row,
    /// `b` row-major `k × c`).
    fn gemv(rows: u64, c: u64, k: u64) -> TileSite {
        super::super::tests::site(rows, c, k, true, true, Ty::f32())
    }

    fn rules_launch(site: &TileSite, arms: crate::GpuArms) -> Launch {
        launch(site, &RTX_5080, true, arms)
    }

    #[test]
    fn retained_row_takes_groups_and_fills() {
        // The decode step's K / V row: one block a matrix alone; grouped,
        // its weights spread over every group's block (Mojo: 8 × 32).
        let site = gemv(1, 256, 256);
        let arms = crate::GpuArms {
            free: true,
            ..crate::GpuArms::default()
        };
        let l = rules_launch(&site, arms);
        assert!(l.kg > 1, "an under-filled GEMV row takes k-groups: {l:?}");
        assert_eq!(l.gx * (NAIVE_THREADS / l.kg), 256, "every cell, once");
        assert_eq!(l.smem, NAIVE_THREADS * 4);
        assert_eq!(l.combine, Combine::None, "one unsplit launch");
        // Priced below the one-cell kernel, and the one-cell price is the
        // stream of one SM (≈ 2.8 µs + the latency), not 18 µs.
        let g = RTX_5080.gpu().unwrap();
        let one = Launch {
            kg: 1,
            gx: 1,
            smem: 0,
            ..l
        };
        let p1 = RTX_5080
            .site_ns(&plan_shape(&site, &one, Combine::None, g))
            .unwrap();
        let pk = RTX_5080
            .site_ns(&plan_shape(&site, &l, Combine::None, g))
            .unwrap();
        assert!(p1.kernel_ns > 2_500.0 && p1.kernel_ns < 5_000.0, "{p1:?}");
        assert!(pk.ns < p1.ns, "{pk:?} vs {p1:?}");
    }

    #[test]
    fn ordered_face_filled_grid_and_off_arm_keep_one_cell() {
        let site = gemv(1, 256, 256);
        // Sequential order: the fold walks `k` in order.
        let seq = rules_launch(&site, crate::GpuArms::default());
        assert_eq!(seq.kg, 1);
        // The rung's OFF arm.
        let mut off = crate::GpuArms {
            free: true,
            ..crate::GpuArms::default()
        };
        *off.off.rung("k-groups").unwrap() = true;
        assert_eq!(rules_launch(&site, off).kg, 1);
        // A grid that already fills the part: no groups.
        let on = crate::GpuArms {
            free: true,
            ..crate::GpuArms::default()
        };
        let wide = gemv(1, 1 << 20, 64);
        assert_eq!(rules_launch(&wide, on).kg, 1);
    }

    #[test]
    fn groups_divide_k_and_cells() {
        let on = crate::GpuArms {
            free: true,
            ..crate::GpuArms::default()
        };
        // Every generated extent: a count, when taken, divides `k` and the
        // cells a block, and never exceeds the bound.
        for (rows, c, k) in [
            (1, 96, 24),
            (3, 64, 40),
            (1, 8, 4096),
            (2, 128, 6),
            (1, 24, 3),
        ] {
            let site = gemv(rows, c, k);
            let l = rules_launch(&site, on);
            if l.kg > 1 {
                assert!(k % l.kg == 0 && l.kg <= KG_MAX, "{rows}x{c}x{k}: {l:?}");
                assert_eq!((rows * c) % (NAIVE_THREADS / l.kg), 0);
            }
        }
    }
}
