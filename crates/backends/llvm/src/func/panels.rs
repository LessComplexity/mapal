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

    /// The lane buffer one panel is packed into: `k × TJ` elements.
    pub(super) fn lane_panel_buffer(&mut self, site: &TileSite) -> PackedBuffer {
        let elems = site.k * self.profile.tile_j(&site.elem);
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
        // cpu-track `panel-kc`: a panel deeper than half a core's L2 is swept
        // in k-blocks of `panel_kc` (each row block's partial sums parked in
        // `out` between blocks — the KC nest's machinery, its a panel packed
        // per (row block, k-block)), so the block's slab of the panel stays in
        // L2 across the slice's rows instead of streaming from L3.
        let kc = self.profile.panel_kc(&site.elem);
        // Measured slower than the whole-K panel where it fires (4096², 32
        // lanes: 26.8 vs 20.8 ms), so it runs only on its ON arm
        // (`--gpu-on=panel-kc`) until the KC trio's cost is explained (open).
        let apack = (self.gpu_arms.on.panel_kc && site.k > kc).then(|| {
            let elem = lower_ty(&site.elem).expect("tile element lowers");
            let llt = format!("[{} x {elem}]", ctx.tile_i * kc);
            let ptr = format!("%s{}", self.fresh());
            self.allocas
                .push_str(&format!("  {ptr} = alloca {llt}, align 64\n"));
            PackedBuffer { ptr, llt }
        });
        let kc_ctr = apack.as_ref().map(|_| self.scratch("i64"));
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
        // The consumer packs its own panel: panel `jt` at the buffer's start.
        self.emit_pack_panels(source, site, &packed, &jt, &jt_next, Some(&jt));
        let lo_c = self.tmp();
        self.line(format!("{lo_c} = mul i64 {r0}, {}", site.c));
        let hi_c = self.tmp();
        self.line(format!("{hi_c} = mul i64 {r1}, {}", site.c));
        let j0 = self.tmp();
        self.line(format!("{j0} = mul i64 {jt}, {tj}"));
        if let (Some(apack), Some(kc_ctr)) = (&apack, &kc_ctr) {
            let mut kctx = ctx.clone();
            kctx.tile_kc = kc;
            kctx.panel_jt0 = Some(jt.clone());
            let jb_end = self.tmp();
            if ragged {
                let plus = self.tmp();
                self.line(format!("{plus} = add i64 {j0}, {tj}"));
                let over = self.tmp();
                self.line(format!("{over} = icmp ugt i64 {plus}, {}", site.c));
                self.line(format!(
                    "{jb_end} = select i1 {over}, i64 {}, i64 {plus}",
                    site.c
                ));
            } else {
                self.line(format!("{jb_end} = add i64 {j0}, {tj}"));
            }
            self.emit_panel_kc(
                site, &kctx, i_ctr, j_ctr, &lo_c, &hi_c, &r0, &r1, apack, &j0, &jb_end, kc_ctr,
            );
            self.line(format!("br label %{next}"));
            self.label_line(&main);
            self.line(format!("br label %{next}"));
            self.label_line(&rem);
            self.line(format!("br label %{next}"));
            self.label_line(&next);
            self.line(format!("store i64 {jt_next}, ptr {jt_ctr}"));
            self.line(format!("br label %{head}"));
            self.label_line(&done);
            return;
        }
        if ragged {
            let is_full = self.tmp();
            self.line(format!("{is_full} = icmp ult i64 {jt}, {full}"));
            self.line(format!("br i1 {is_full}, label %{main}, label %{rem}"));
        } else {
            self.line(format!("br label %{main}"));
        }

        self.label_line(&main);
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
        self.line(format!("br label %{next}"));

        self.label_line(&rem);
        if ragged {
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

    /// One panel's rows in k-blocks of `ctx.tile_kc`: the peeled first block
    /// seeds, every later one reloads the parked partial sums (the KC nest's
    /// `emit_tile_kc_i_regions`, over the one j-tile `[j0, jb_end)` in the
    /// lane buffer).
    #[allow(clippy::too_many_arguments)]
    fn emit_panel_kc(
        &mut self,
        site: &TileSite,
        ctx: &TileCtx,
        i_ctr: &str,
        j_ctr: &str,
        lo: &str,
        hi: &str,
        r0: &str,
        r1: &str,
        apack: &PackedBuffer,
        j0: &str,
        jb_end: &str,
        kc_ctr: &str,
    ) {
        let kc = ctx.tile_kc;
        self.emit_tile_kc_i_regions(
            site,
            ctx,
            i_ctr,
            j_ctr,
            lo,
            hi,
            r0,
            r1,
            r0,
            r1,
            apack,
            j0,
            jb_end,
            "0",
            &kc.to_string(),
            true,
        );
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
        self.emit_tile_kc_i_regions(
            site, ctx, i_ctr, j_ctr, lo, hi, r0, r1, r0, r1, apack, j0, jb_end, &k_lo, &k_hi, false,
        );
        self.line(format!("store i64 {plus}, ptr {kc_ctr}"));
        self.line(format!("br label %{head}"));
        self.label_line(&done);
    }
}
