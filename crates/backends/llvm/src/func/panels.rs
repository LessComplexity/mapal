//! cpu-track `panel-split`: a packed tile site's parallel slices cut along the
//! axis its row-invariant operand varies on.
//!
//! The facts: `b` is the same for every row (`TileSite::row_reuse(B)` =
//! `Invariant`, the `packing_site` gate), so a lane that owns a column panel
//! reads exactly one `k × TJ` slab of `b` however many rows it walks. Cutting
//! the site into row-major cell ranges instead hands every slice every panel:
//! at 2048² on 32 lanes each 512 KB panel is reused 4 times and the 16 MB
//! packed `b` crosses L3 → L2 128 times (2 GB), and a pack wave on other
//! cores writes it first (mojo-gaps CPU matrix multiply: 0.44 ms of pack wave,
//! 0.62 ms of cold first slices, 0.26 ms of L3 re-streaming at 2048²).
//!
//! So the slice space is panel-major: unit `u = jt · rows + i` is row `i` of
//! panel `jt`, the quantum one register block of rows (`tile_i`). A slice
//! `[lo, hi)` walks its panels in order; for each it packs the panel into its
//! own lane's buffer (`mapal_rt_lane_buf`: the panel is written into and read
//! from one core's L2, by the thread that consumes it) and runs the unchanged
//! i-regions over its rows of that panel. Each cell keeps its k-ascending
//! chain: the values are the row-major slices' values.

use super::*;

/// Whether `site`'s parallel slices are panel-major with a per-lane pack (the
/// registration in `drive/parallel.rs`, the frame's pack field, `emit_task`
/// and the slice body in `bulk.rs` / `tile.rs` all ask this one question).
/// The SME rung walks its own panels and keeps its own slicing.
pub(super) fn panel_split(
    site: &TileSite,
    profile: &TargetProfile,
    contract: bool,
    tiling: bool,
    packing: bool,
    arms: crate::GpuArms,
) -> bool {
    let sme = profile.sme_tile_side(&site.elem).is_some_and(|t| {
        sme::sme_shape(site, profile, contract) && profile.tile_j(&site.elem) == t
    });
    // Each core's lanes own whole panels: at most `2 · cores` slices (two
    // pieces a lane) over `panels`, so a panel is packed by at most two of them
    // — the redundant packs and the cold reads of a panel more slices share
    // cost more than the shared pack wave they replace (measured, 9970X, 32
    // lanes, first call: 2048² 2.80 vs 3.26 ms and 4096² 20.8 vs 30.5 ON / OFF
    // at 32 / 64 panels; 1024² 0.86 vs 0.62, 2-layer 512 0.62 vs 0.30 at 16 /
    // 8 panels).
    let panels = site.c.div_ceil(profile.tile_j(&site.elem));
    let owned = profile.cores().is_some_and(|cores| panels >= cores);
    !arms.off.panel_split
        && owned
        && tiling
        && packing
        && packing_site(site, profile, contract)
        && site.row_reuse(mapal_ir::TileOperand::B) == mapal_ir::RowReuse::Invariant
        && site.a.ksplit.is_none()
        && site.b.ksplit.is_none()
        && !sme
}

impl<'a> FnEmit<'a> {
    pub(super) fn panel_split_site(&self, site: &TileSite) -> bool {
        panel_split(
            site,
            self.profile,
            self.contract,
            self.tile_plan.is_some(),
            self.packing,
            self.gpu_arms,
        )
    }

    /// The panel-major slice space's extent: one unit a row of a column panel.
    pub(super) fn panel_units(&self, site: &TileSite) -> u64 {
        site.c
            .div_ceil(self.profile.tile_j(&site.elem))
            .saturating_mul(site.rows)
    }

    /// Zero-copy `panel-kc` depth when a single `k × TJ` panel exceeds half a
    /// core's L2 (`TargetProfile::panel_kc`): pack `[k_lo, k_hi)` straight into
    /// the L2-resident lane buffer and sweep `[r0, r1)` reading `a` directly
    /// (no `apack` stack copy, parking partial sums in `out` between slabs).
    pub(super) fn panel_kc_direct(&self, site: &TileSite) -> Option<u64> {
        let kc = self.profile.panel_kc(&site.elem);
        (!self.gpu_arms.off.panel_kc && site.k > kc && site.c >= self.profile.tile_j(&site.elem))
            .then_some(kc)
    }

    /// The lane buffer one panel (or one `panel-kc` slab when every panel is
    /// full-width) is packed into.
    pub(super) fn lane_panel_buffer(&mut self, site: &TileSite) -> PackedBuffer {
        let tj = self.profile.tile_j(&site.elem);
        let buf_k = match self.panel_kc_direct(site) {
            Some(kc) if site.c % tj == 0 => kc,
            _ => site.k,
        };
        let elems = buf_k * tj;
        let bytes = elems.saturating_mul(crate::profile::elem_bytes(&site.elem));
        let ptr = format!("%lanebuf{}", self.fresh());
        self.line(format!("{ptr} = call ptr @mapal_rt_lane_buf(i64 {bytes})"));
        let llt = format!(
            "[{elems} x {}]",
            lower_ty(&site.elem).expect("tile element lowers")
        );
        PackedBuffer { ptr, llt }
    }

    /// The slice body: for each panel `jt` the slice `[lo, hi)` touches, pack
    /// it into the lane buffer (`ctx.packed`), then the i-regions over the
    /// slice's rows `[r0, r1)` of it — full-window rows, so no head boundary
    /// row, the register-blocked body and the `TI = 1` tail rows.
    pub(super) fn emit_tile_panels(
        &mut self,
        source: ObjectId,
        site: &TileSite,
        ctx: &TileCtx,
        i_ctr: &str,
        j_ctr: &str,
    ) {
        let packed = ctx
            .packed
            .clone()
            .expect("panel-split slices pack into their lane buffer");
        let rows = site.rows;
        let tj = ctx.tile_j;
        let kc_direct = self.panel_kc_direct(site);
        let kc_ctr = kc_direct.map(|_| self.scratch("i64"));
        let full = site.c / tj;
        let ragged = site.c % tj != 0;
        let (lo, hi) = self.bulk_bounds(self.panel_units(site));
        let jt_ctr = self.scratch("i64");
        let jt_lo = self.tmp();
        self.line(format!("{jt_lo} = udiv i64 {lo}, {rows}"));
        let hi_biased = self.tmp();
        self.line(format!("{hi_biased} = add i64 {hi}, {}", rows - 1));
        let jt_hi = self.tmp();
        self.line(format!("{jt_hi} = udiv i64 {hi_biased}, {rows}"));
        let (head, body, main, rem, next, done) = (
            self.label(),
            self.label(),
            self.label(),
            self.label(),
            self.label(),
            self.label(),
        );
        self.line(format!("store i64 {jt_lo}, ptr {jt_ctr}"));
        self.line(format!("br label %{head}"));
        self.label_line(&head);
        let jt = self.tmp();
        self.line(format!("{jt} = load i64, ptr {jt_ctr}"));
        let finished = self.tmp();
        self.line(format!("{finished} = icmp uge i64 {jt}, {jt_hi}"));
        self.line(format!("br i1 {finished}, label %{done}, label %{body}"));

        self.label_line(&body);
        // The slice's rows of panel `jt`: [max(lo − jt·rows, 0), min(hi − jt·rows, rows)).
        let base = self.tmp();
        self.line(format!("{base} = mul i64 {jt}, {rows}"));
        let lo_past = self.tmp();
        self.line(format!("{lo_past} = icmp ugt i64 {lo}, {base}"));
        let lo_off = self.tmp();
        self.line(format!("{lo_off} = sub i64 {lo}, {base}"));
        let r0 = self.tmp();
        self.line(format!("{r0} = select i1 {lo_past}, i64 {lo_off}, i64 0"));
        let hi_off = self.tmp();
        self.line(format!("{hi_off} = sub i64 {hi}, {base}"));
        let hi_cut = self.tmp();
        self.line(format!("{hi_cut} = icmp ult i64 {hi_off}, {rows}"));
        let r1 = self.tmp();
        self.line(format!(
            "{r1} = select i1 {hi_cut}, i64 {hi_off}, i64 {rows}"
        ));
        let jt_next = self.tmp();
        self.line(format!("{jt_next} = add i64 {jt}, 1"));
        if kc_direct.is_none() {
            // The consumer packs its own whole panel at the buffer's start.
            self.emit_pack_panels(source, site, &packed, &jt, &jt_next, Some(&jt));
        }
        let lo_c = self.tmp();
        self.line(format!("{lo_c} = mul i64 {r0}, {}", site.c));
        let hi_c = self.tmp();
        self.line(format!("{hi_c} = mul i64 {r1}, {}", site.c));
        let j0 = self.tmp();
        self.line(format!("{j0} = mul i64 {jt}, {tj}"));
        if ragged {
            let is_full = self.tmp();
            self.line(format!("{is_full} = icmp ult i64 {jt}, {full}"));
            self.line(format!("br i1 {is_full}, label %{main}, label %{rem}"));
        } else {
            self.line(format!("br label %{main}"));
        }

        self.label_line(&main);
        if let (Some(kc), Some(kc_ctr)) = (kc_direct, &kc_ctr) {
            self.emit_panel_kc_direct(
                source, site, ctx, &packed, i_ctr, &jt, &jt_next, &j0, &r0, &r1, kc, kc_ctr,
            );
        } else {
            let lane_full = tj.to_string();
            self.emit_tile_i_regions(
                site,
                ctx,
                i_ctr,
                j_ctr,
                &lo_c,
                &hi_c,
                &r0,
                &r1,
                &r0,
                &r1,
                Some((&j0, &lane_full, true, "0")),
            );
        }
        self.line(format!("br label %{next}"));

        self.label_line(&rem);
        if ragged {
            if kc_direct.is_some() {
                self.emit_pack_panels(source, site, &packed, &jt, &jt_next, Some(&jt));
            }
            let lanes = self.tmp();
            self.line(format!("{lanes} = sub i64 {}, {j0}", site.c));
            self.emit_tile_i_regions(
                site,
                ctx,
                i_ctr,
                j_ctr,
                &lo_c,
                &hi_c,
                &r0,
                &r1,
                &r0,
                &r1,
                Some((&j0, &lanes, false, "0")),
            );
        }
        self.line(format!("br label %{next}"));

        self.label_line(&next);
        self.line(format!("store i64 {jt_next}, ptr {jt_ctr}"));
        self.line(format!("br label %{head}"));
        self.label_line(&done);
    }

    /// Zero-copy `panel-kc`: for one full `TJ`-wide panel `jt`, pack each
    /// `[k_lo, k_hi)` slab of `b` (`kc * TJ` elements, ≤ half of one core's L2)
    /// into offset 0 of the lane buffer, then sweep `[r0, r1)` directly over `a`
    /// (peeling `k_lo == 0` to seed `out` and reloading `out` on later slabs).
    #[allow(clippy::too_many_arguments)]
    fn emit_panel_kc_direct(
        &mut self,
        source: ObjectId,
        site: &TileSite,
        ctx: &TileCtx,
        packed: &PackedBuffer,
        i_ctr: &str,
        jt: &str,
        jt_next: &str,
        j0: &str,
        r0: &str,
        r1: &str,
        kc: u64,
        kc_ctr: &str,
    ) {
        let kc_s = kc.to_string();
        self.emit_pack_panels_k(
            source,
            site,
            packed,
            jt,
            jt_next,
            Some(jt),
            "0",
            &kc_s,
            Some("0"),
        );
        self.emit_panel_kc_sweep(site, ctx, i_ctr, j0, r0, r1, "0", &kc_s, true);

        let (head, body, done) = (self.label(), self.label(), self.label());
        self.line(format!("store i64 {kc}, ptr {kc_ctr}"));
        self.line(format!("br label %{head}"));
        self.label_line(&head);
        let k_lo = self.tmp();
        self.line(format!("{k_lo} = load i64, ptr {kc_ctr}"));
        let all = self.tmp();
        self.line(format!("{all} = icmp uge i64 {k_lo}, {}", site.k));
        self.line(format!("br i1 {all}, label %{done}, label %{body}"));
        self.label_line(&body);
        let plus = self.tmp();
        self.line(format!("{plus} = add i64 {k_lo}, {kc}"));
        let over = self.tmp();
        self.line(format!("{over} = icmp ugt i64 {plus}, {}", site.k));
        let k_hi = self.tmp();
        self.line(format!(
            "{k_hi} = select i1 {over}, i64 {}, i64 {plus}",
            site.k
        ));
        self.emit_pack_panels_k(
            source,
            site,
            packed,
            jt,
            jt_next,
            Some(jt),
            &k_lo,
            &k_hi,
            Some(&k_lo),
        );
        self.emit_panel_kc_sweep(site, ctx, i_ctr, j0, r0, r1, &k_lo, &k_hi, false);
        self.line(format!("store i64 {plus}, ptr {kc_ctr}"));
        self.line(format!("br label %{head}"));
        self.label_line(&done);
    }

    /// Sweep rows `[r0, r1)` for one `panel-kc` slab `[k_lo, k_hi)` of a full
    /// `TJ`-wide panel: `tile_i` vector blocks followed by vectorized `TI=1`
    /// tail rows.
    #[allow(clippy::too_many_arguments)]
    fn emit_panel_kc_sweep(
        &mut self,
        site: &TileSite,
        ctx: &TileCtx,
        i_ctr: &str,
        j0: &str,
        r0: &str,
        r1: &str,
        k_lo: &str,
        k_hi: &str,
        first: bool,
    ) {
        let (blk_head, blk_body, blk_done) = (self.label(), self.label(), self.label());
        self.line(format!("store i64 {r0}, ptr {i_ctr}"));
        self.line(format!("br label %{blk_head}"));
        self.label_line(&blk_head);
        let i_blk = self.tmp();
        self.line(format!("{i_blk} = load i64, ptr {i_ctr}"));
        let i_blk_end = self.tmp();
        self.line(format!("{i_blk_end} = add i64 {i_blk}, {}", ctx.tile_i));
        let fits = self.tmp();
        self.line(format!("{fits} = icmp ule i64 {i_blk_end}, {r1}"));
        self.line(format!(
            "br i1 {fits}, label %{blk_body}, label %{blk_done}"
        ));
        self.label_line(&blk_body);
        let row0 = self.tmp();
        self.line(format!("{row0} = mul i64 {i_blk}, {}", site.c));
        let mut a_rows = Vec::with_capacity(ctx.tile_i as usize);
        for r in 0..ctx.tile_i {
            let base_r = site.a.base + site.a.ci * r;
            a_rows.push(self.emit_tile_index(
                (base_r != 0).then(|| base_r.to_string()),
                &[(site.a.ci, i_blk.as_str())],
            ));
        }
        self.emit_tile_kc_trio_vec_direct(site, ctx, j0, &row0, &a_rows, "0", k_lo, k_hi, first);
        self.line(format!("store i64 {i_blk_end}, ptr {i_ctr}"));
        self.line(format!("br label %{blk_head}"));
        self.label_line(&blk_done);

        for tail_rows in [2_u64, 1_u64] {
            if tail_rows >= ctx.tile_i {
                continue;
            }
            let (tail_head, tail_body, tail_done) = (self.label(), self.label(), self.label());
            self.line(format!("br label %{tail_head}"));
            self.label_line(&tail_head);
            let i = self.tmp();
            self.line(format!("{i} = load i64, ptr {i_ctr}"));
            let i_end = self.tmp();
            self.line(format!("{i_end} = add i64 {i}, {tail_rows}"));
            let fits = self.tmp();
            self.line(format!("{fits} = icmp ule i64 {i_end}, {r1}"));
            self.line(format!(
                "br i1 {fits}, label %{tail_body}, label %{tail_done}"
            ));
            self.label_line(&tail_body);
            let row0 = self.tmp();
            self.line(format!("{row0} = mul i64 {i}, {}", site.c));
            let mut a_rows = Vec::with_capacity(tail_rows as usize);
            for r in 0..tail_rows {
                let base_r = site.a.base + site.a.ci * r;
                a_rows.push(self.emit_tile_index(
                    (base_r != 0).then(|| base_r.to_string()),
                    &[(site.a.ci, i.as_str())],
                ));
            }
            self.emit_tile_kc_trio_vec_direct(
                site, ctx, j0, &row0, &a_rows, "0", k_lo, k_hi, first,
            );
            self.line(format!("store i64 {i_end}, ptr {i_ctr}"));
            self.line(format!("br label %{tail_head}"));
            self.label_line(&tail_done);
        }
    }
}
