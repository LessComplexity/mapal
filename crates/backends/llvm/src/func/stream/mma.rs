//! The streamed kernel's products: the warp matrix product (`stream-mma`) and the FMA producer and consumer.
use super::*;

impl UnitGen<'_> {
    /// `stream-mma`: round one f32 value to TF32 (`cvt.rna.tf32.f32`).
    pub(super) fn mma_tf32(&mut self, x: &str) -> String {
        let r = self.tmp();
        self.line(format!(
            "{r} = call i32 asm \"cvt.rna.tf32.f32 $0, $1;\", \"=r,f\"(float {x})"
        ));
        r
    }

    /// `stream-mma`: two f32 values rounded once into one register of the
    /// format, the lower `k` in the low half (the tile kernel's `pack`).
    /// `pinned` adds `sideeffect` so LLVM cannot sink register-A packs past
    /// Hopper's `wgmma.fence.sync.aligned`.
    pub(super) fn mma_pack(&mut self, fmt: crate::profile::MmaFmt, lo: &str, hi: &str) -> String {
        self.mma_pack_impl(fmt, lo, hi, false)
    }

    fn mma_pack_impl(
        &mut self,
        fmt: crate::profile::MmaFmt,
        lo: &str,
        hi: &str,
        pinned: bool,
    ) -> String {
        let r = self.tmp();
        let se = if pinned { " sideeffect" } else { "" };
        self.line(format!(
            "{r} = call i32 asm{se} \"cvt.rn.{f}x2.f32 $0, $1, $2;\", \"=r,f,f\"(float {hi}, float {lo})",
            f = fmt.ptx()
        ));
        r
    }

    /// `stream-mma`: one `m16n8k16` (`bf16`/`f16`) or `m16n8k8` (`tf32`) product
    /// into the accumulators `c` (same C layout for both: `(g, 2t..2t+1)`, `(g+8, 2t..2t+1)`).
    pub(super) fn mma_step(
        &mut self,
        fmt: crate::profile::MmaFmt,
        a: &[String; 4],
        b: &[String; 2],
        c: &[String; 4],
    ) -> [String; 4] {
        let r = self.tmp();
        let f = fmt.ptx();
        let shape = match fmt {
            crate::profile::MmaFmt::Tf32 => "m16n8k8",
            _ => "m16n8k16",
        };
        self.line(format!(
            "{r} = call {{ float, float, float, float }} asm \"mma.sync.aligned.{shape}.row.col.f32.{f}.{f}.f32 {{$0,$1,$2,$3}}, {{$4,$5,$6,$7}}, {{$8,$9}}, {{$10,$11,$12,$13}};\", \"=f,=f,=f,=f,r,r,r,r,r,r,0,1,2,3\"(i32 {}, i32 {}, i32 {}, i32 {}, i32 {}, i32 {}, float {}, float {}, float {}, float {})",
            a[0], a[1], a[2], a[3], b[0], b[1], c[0], c[1], c[2], c[3]
        ));
        std::array::from_fn(|q| {
            let v = self.tmp();
            self.line(format!(
                "{v} = extractvalue {{ float, float, float, float }} {r}, {q}"
            ));
            v
        })
    }

    /// `stream-mma`: load `n` (`2` or `4`) 8×8 `b16` matrices from shared memory
    /// at element offset `elem_idx` (from `smem_off`, in `elem_ty` elements) using
    /// `ldmatrix.sync.aligned.m8n8.x{n}{.trans}.shared.b16`.
    pub(super) fn mma_ldsm(
        &mut self,
        smem_off: u64,
        elem_ty: &str,
        elem_idx: &str,
        n: usize,
        trans: bool,
    ) -> Vec<String> {
        let p = self.smem(smem_off, elem_ty, elem_idx);
        let a32 = self.tmp();
        self.line(format!("{a32} = ptrtoint ptr addrspace(3) {p} to i32"));
        let ty = vec!["i32"; n].join(", ");
        let outs = (0..n)
            .map(|j| format!("${j}"))
            .collect::<Vec<_>>()
            .join(",");
        let cons = vec!["=r"; n].join(",");
        let m = self.tmp();
        self.line(format!(
            "{m} = call {{ {ty} }} asm sideeffect \"ldmatrix.sync.aligned.m8n8.x{n}{}.shared.b16 {{{outs}}}, [${n}];\", \"{cons},r\"(i32 {a32})",
            if trans { ".trans" } else { "" }
        ));
        (0..n)
            .map(|j| {
                let x = self.tmp();
                self.line(format!("{x} = extractvalue {{ {ty} }} {m}, {j}"));
                x
            })
            .collect()
    }

    /// `stream-mma`: producer `k`'s row operand as `a` fragments, each
    /// `k`-step's four registers, from memory once a block.
    pub(super) fn mma_rows(
        &mut self,
        st: &Stream,
        k: usize,
        grow: &[String],
        x: &str,
    ) -> Vec<[String; 4]> {
        let mb = &self.u.members[k];
        let UKind::Tile { site } = &mb.kind else {
            unreachable!("a producer is a tile")
        };
        let USrc::Gmem(gi) = mb.srcs[0] else {
            unreachable!("a producer's row operand is memory")
        };
        let site = site.clone();
        let fmt = st.mma.expect("stream-mma");
        let a = Addr::of(&site, Operand::A);
        let narrow = site.a.narrow.is_some();
        let rows: Vec<String> = grow.iter().map(|r| self.member_row(st, k, r)).collect();
        if fmt == crate::profile::MmaFmt::Tf32 {
            // m16n8k8 TF32 A layout: (g, t), (g+8, t), (g, t+4), (g+8, t+4).
            let mut out = Vec::new();
            for s in 0..site.k / 8 {
                let mut q: Vec<String> = Vec::new();
                for (yy, kc) in [(0usize, 0u64), (1, 0), (0, 4), (1, 4)] {
                    let kk = self.op("add", x, s * 8 + kc);
                    let i = self.addr_at(&a, &rows[yy], "0", &kk);
                    let ptr = self.tmp();
                    self.line(format!(
                        "{ptr} = getelementptr inbounds float, ptr addrspace(1) %x{gi}, i64 {i}"
                    ));
                    let f = self.tmp();
                    self.line(format!("{f} = load float, ptr addrspace(1) {ptr}, align 4"));
                    q.push(self.mma_tf32(&f));
                }
                out.push([q[0].clone(), q[1].clone(), q[2].clone(), q[3].clone()]);
            }
            return out;
        }
        let unit_k = a.vec_by(Ax::K, site.k, 2);
        let x2 = self.op("mul", x, 2);
        let mut out = Vec::new();
        for s in 0..site.k / MMA_K {
            let mut q: Vec<String> = Vec::new();
            for (yy, kc) in [(0usize, 0u64), (1, 0), (0, 8), (1, 8)] {
                if unit_k {
                    let kk = self.op("add", &x2, s * MMA_K + kc);
                    let i = self.addr_at(&a, &rows[yy], "0", &kk);
                    if narrow {
                        let ptr = self.tmp();
                        self.line(format!(
                            "{ptr} = getelementptr inbounds i16, ptr addrspace(1) %x{gi}, i64 {i}"
                        ));
                        let r = self.tmp();
                        self.line(format!("{r} = load i32, ptr addrspace(1) {ptr}, align 4"));
                        q.push(r);
                    } else {
                        let ptr = self.tmp();
                        self.line(format!(
                            "{ptr} = getelementptr inbounds float, ptr addrspace(1) %x{gi}, i64 {i}"
                        ));
                        let v2 = self.tmp();
                        self.line(format!(
                            "{v2} = load <2 x float>, ptr addrspace(1) {ptr}, align 8"
                        ));
                        let (e0, e1) = (self.tmp(), self.tmp());
                        self.line(format!("{e0} = extractelement <2 x float> {v2}, i32 0"));
                        self.line(format!("{e1} = extractelement <2 x float> {v2}, i32 1"));
                        q.push(self.mma_pack(fmt, &e0, &e1));
                    }
                    continue;
                }
                let mut v: Vec<String> = Vec::new();
                let ety = if narrow { "i16" } else { "float" };
                for e in 0..2 {
                    let kk = self.op("add", &x2, s * MMA_K + kc + e);
                    let i = self.addr_at(&a, &rows[yy], "0", &kk);
                    let ptr = self.tmp();
                    self.line(format!(
                        "{ptr} = getelementptr inbounds {ety}, ptr addrspace(1) %x{gi}, i64 {i}"
                    ));
                    let l = self.tmp();
                    let al = if narrow { 2 } else { 4 };
                    self.line(format!(
                        "{l} = load {ety}, ptr addrspace(1) {ptr}, align {al}"
                    ));
                    v.push(l);
                }
                if narrow {
                    let (lo, hi) = (self.tmp(), self.tmp());
                    self.line(format!("{lo} = zext i16 {} to i32", v[0]));
                    self.line(format!("{hi} = zext i16 {} to i32", v[1]));
                    let sh = self.tmp();
                    self.line(format!("{sh} = shl i32 {hi}, 16"));
                    let r = self.tmp();
                    self.line(format!("{r} = or i32 {sh}, {lo}"));
                    q.push(r);
                    continue;
                }
                q.push(self.mma_pack(fmt, &v[0], &v[1]));
            }
            out.push([q[0].clone(), q[1].clone(), q[2].clone(), q[3].clone()]);
        }
        out
    }

    /// `stream-mma`: producer `k`'s window — its `kb ÷ 8` accumulator tiles
    /// from the site's seed, folded over `d` by `k`-steps against the
    /// window's `b` fragments loaded two `n`-tiles at a time via
    /// `ldmatrix.sync.aligned.m8n8.x4.shared.b16` (works for both 16-bit
    /// `k=16` and TF32 `k=8`, since 4×`b32` = 8×`b16` = 16 bytes per row).
    pub(super) fn produce_mma(
        &mut self,
        st: &Stream,
        lay: &Layout,
        k: usize,
        af: &[[String; 4]],
        _x: &str,
        _gq: &str,
    ) -> Vals {
        let UKind::Tile { site } = &self.u.members[k].kind else {
            unreachable!("a producer is a tile")
        };
        let site = site.clone();
        let fmt = st.mma.expect("stream-mma");
        let mk = mma_k(fmt);
        let elem_ty = if fmt == crate::profile::MmaFmt::Tf32 {
            "i32"
        } else {
            "i16"
        };
        let c_half = mk / 2;
        let (koff, dp) = lay.k[k].expect("window");
        let seed = const_literal(&site.seed);
        let nt = (st.kb / MMA_N) as usize;
        // Lane address for `ldmatrix.m8n8.x4`:
        //   matrix 0 (lanes  0..7 ): keys  0..7,  k  0..mk/2-1 -> tile 2t   b[0]
        //   matrix 1 (lanes  8..15): keys  0..7,  k  mk/2..mk-1 -> tile 2t   b[1]
        //   matrix 2 (lanes 16..23): keys  8..15, k  0..mk/2-1 -> tile 2t+1 b[0]
        //   matrix 3 (lanes 24..31): keys  8..15, k  mk/2..mk-1 -> tile 2t+1 b[1]
        let lw = self.op("urem", "%l", 32);
        let i8 = self.op("urem", &lw, 8);
        let q = self.op("udiv", &lw, 8);
        let qr = self.op("urem", &q, 2);
        let qk = self.op("udiv", &q, 2);
        let r_off = self.op("mul", &qk, 8);
        let r_off = self.op("add", &r_off, &i8);
        let r_mul = self.op("mul", &r_off, dp);
        let c_off = self.op("mul", &qr, c_half);
        let base = self.op("add", &r_mul, &c_off);
        let base2 = if nt % 2 == 1 {
            let r2 = self.op("mul", &i8, dp);
            Some(self.op("add", &r2, &c_off))
        } else {
            None
        };

        let mut c: Vec<[String; 4]> = vec![std::array::from_fn(|_| seed.clone()); nt];
        for (s, a) in af.iter().enumerate() {
            let ks = s as u64 * mk;
            let mut t = 0usize;
            while t + 1 < nt {
                let off = t as u64 * MMA_N * dp + ks;
                let idx = self.op("add", &base, off);
                let b = self.mma_ldsm(koff, elem_ty, &idx, 4, false);
                c[t] = self.mma_step(fmt, a, &[b[0].clone(), b[1].clone()], &c[t]);
                c[t + 1] = self.mma_step(fmt, a, &[b[2].clone(), b[3].clone()], &c[t + 1]);
                t += 2;
            }
            if t < nt {
                let off = t as u64 * MMA_N * dp + ks;
                let idx = self.op("add", base2.as_ref().unwrap(), off);
                let b = self.mma_ldsm(koff, elem_ty, &idx, 2, false);
                c[t] = self.mma_step(fmt, a, &[b[0].clone(), b[1].clone()], &c[t]);
            }
        }
        let ctn = st.ct() as usize;
        let mut out = vec![String::new(); 2 * ctn];
        for (t, ct) in c.iter().enumerate() {
            out[2 * t] = ct[0].clone();
            out[2 * t + 1] = ct[1].clone();
            out[ctn + 2 * t] = ct[2].clone();
            out[ctn + 2 * t + 1] = ct[3].clone();
        }
        out
    }

    /// `stream-mma`: consumer `k`'s window — for 16-bit formats, `pv` packed in
    /// registers against `V` loaded two `n`-tiles at a time via
    /// `ldmatrix.m8n8.x4.trans`; for TF32, `pv` quad-shuffled to `m16n8k8` `a`
    /// fragments against bank-conflict-free `LDS.32` `V` loads.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn consume_mma(
        &mut self,
        st: &Stream,
        lay: &Layout,
        k: usize,
        site: &mapal_ir::TileSite,
        pv: &[String],
        x: &str,
        gq: &str,
    ) {
        let fmt = st.mma.expect("stream-mma");
        let (voff, cpd) = lay.v[k].expect("window");
        let (oc, _) = st.oc(site.c);
        let ct = st.ct() as usize;
        let nt = (site.c / MMA_N) as usize;

        if fmt == crate::profile::MmaFmt::Tf32 {
            // `pv[2*s + e]` holds P[row0, 8*s + 2*x + e] (`e in 0..2`).
            // m16n8k8 A wants lane (gq, x) to hold k = x (a0/a1) and k = x + 4 (a2/a3),
            // assembled within the 4-lane quad via `shfl.sync.idx.b32`.
            let lw = self.op("urem", "%l", 32);
            let qbase = self.tmp();
            self.line(format!("{qbase} = and i64 {lw}, -4"));
            let xhalf = self.op("udiv", x, 2);
            let slo64 = self.op("add", &qbase, &xhalf);
            let shi64 = self.op("add", &slo64, 2);
            let (slo, shi) = (self.tmp(), self.tmp());
            self.line(format!("{slo} = trunc i64 {slo64} to i32"));
            self.line(format!("{shi} = trunc i64 {shi64} to i32"));
            let xbit = self.op("urem", x, 2);
            let xodd = self.tmp();
            self.line(format!("{xodd} = icmp ne i64 {xbit}, 0"));
            let b0_row = self.op("mul", x, cpd);
            let b0_base = self.op("add", &b0_row, gq);
            let b1_base = self.op("add", &b0_base, 4 * cpd);

            let shfl_pick = |g: &mut Self, ev: &str, od: &str, src: &str| -> String {
                let (se, so, r) = (g.tmp(), g.tmp(), g.tmp());
                g.line(format!(
                    "{se} = call i32 asm \"shfl.sync.idx.b32 $0, $1, $2, 31, 0xffffffff;\", \"=r,r,r\"(i32 {ev}, i32 {src})"
                ));
                g.line(format!(
                    "{so} = call i32 asm \"shfl.sync.idx.b32 $0, $1, $2, 31, 0xffffffff;\", \"=r,r,r\"(i32 {od}, i32 {src})"
                ));
                g.line(format!("{r} = select i1 {xodd}, i32 {so}, i32 {se}"));
                r
            };

            for s in 0..(st.kb / 8) as usize {
                let z = 2 * s;
                let e0 = self.mma_tf32(&pv[z]);
                let o0 = self.mma_tf32(&pv[z + 1]);
                let e1 = self.mma_tf32(&pv[ct + z]);
                let o1 = self.mma_tf32(&pv[ct + z + 1]);
                let a = [
                    shfl_pick(self, &e0, &o0, &slo),
                    shfl_pick(self, &e1, &o1, &slo),
                    shfl_pick(self, &e0, &o0, &shi),
                    shfl_pick(self, &e1, &o1, &shi),
                ];
                let ks = s as u64 * 8 * cpd;
                for t in 0..nt as u64 {
                    let off = ks + t * MMA_N;
                    let i0 = self.op("add", &b0_base, off);
                    let p0 = self.smem(voff, "i32", &i0);
                    let b0 = self.tmp();
                    self.line(format!("{b0} = load i32, ptr addrspace(3) {p0}, align 4"));
                    let i1 = self.op("add", &b1_base, off);
                    let p1 = self.smem(voff, "i32", &i1);
                    let b1 = self.tmp();
                    self.line(format!("{b1} = load i32, ptr addrspace(3) {p1}, align 4"));
                    let slots = [2 * t, 2 * t + 1, oc + 2 * t, oc + 2 * t + 1];
                    let cur: [String; 4] = std::array::from_fn(|q| {
                        let v = self.tmp();
                        self.line(format!("{v} = load float, ptr %O{k}_{}", slots[q]));
                        v
                    });
                    let r = self.mma_step(fmt, &a, &[b0, b1], &cur);
                    for (q, v) in r.iter().enumerate() {
                        self.line(format!("store float {v}, ptr %O{k}_{}", slots[q]));
                    }
                }
            }
            return;
        }

        // Lane address for `ldmatrix.m8n8.x4.trans`:
        //   matrix 0 (lanes  0..7 ): k rows 0..7,  n cols 0..7  -> tile 2t   b[0]
        //   matrix 1 (lanes  8..15): k rows 8..15, n cols 0..7  -> tile 2t   b[1]
        //   matrix 2 (lanes 16..23): k rows 0..7,  n cols 8..15 -> tile 2t+1 b[0]
        //   matrix 3 (lanes 24..31): k rows 8..15, n cols 8..15 -> tile 2t+1 b[1]
        let lw = self.op("urem", "%l", 32);
        let k_row = self.op("urem", &lw, 16);
        let n_hi = self.op("udiv", &lw, 16);
        let k_mul = self.op("mul", &k_row, cpd);
        let n_off = self.op("mul", &n_hi, MMA_N);
        let base = self.op("add", &k_mul, &n_off);
        let base2 = if nt % 2 == 1 {
            Some(k_mul.clone())
        } else {
            None
        };

        for s in 0..(st.kb / MMA_K) as usize {
            let z = 4 * s;
            let a = [
                self.mma_pack(fmt, &pv[z], &pv[z + 1]),
                self.mma_pack(fmt, &pv[ct + z], &pv[ct + z + 1]),
                self.mma_pack(fmt, &pv[z + 2], &pv[z + 3]),
                self.mma_pack(fmt, &pv[ct + z + 2], &pv[ct + z + 3]),
            ];
            let ks = s as u64 * MMA_K * cpd;
            let mut t = 0usize;
            while t + 1 < nt {
                let off = ks + t as u64 * MMA_N;
                let idx = self.op("add", &base, off);
                let b = self.mma_ldsm(voff, "i16", &idx, 4, true);
                for (dt, pair) in [
                    (t as u64, [b[0].clone(), b[1].clone()]),
                    ((t + 1) as u64, [b[2].clone(), b[3].clone()]),
                ] {
                    let slots = [2 * dt, 2 * dt + 1, oc + 2 * dt, oc + 2 * dt + 1];
                    let cur: [String; 4] = std::array::from_fn(|q| {
                        let v = self.tmp();
                        self.line(format!("{v} = load float, ptr %O{k}_{}", slots[q]));
                        v
                    });
                    let r = self.mma_step(fmt, &a, &pair, &cur);
                    for (q, v) in r.iter().enumerate() {
                        self.line(format!("store float {v}, ptr %O{k}_{}", slots[q]));
                    }
                }
                t += 2;
            }
            if t < nt {
                let off = ks + t as u64 * MMA_N;
                let idx = self.op("add", base2.as_ref().unwrap(), off);
                let b = self.mma_ldsm(voff, "i16", &idx, 2, true);
                let dt = t as u64;
                let slots = [2 * dt, 2 * dt + 1, oc + 2 * dt, oc + 2 * dt + 1];
                let cur: [String; 4] = std::array::from_fn(|q| {
                    let v = self.tmp();
                    self.line(format!("{v} = load float, ptr %O{k}_{}", slots[q]));
                    v
                });
                let r = self.mma_step(fmt, &a, &[b[0].clone(), b[1].clone()], &cur);
                for (q, v) in r.iter().enumerate() {
                    self.line(format!("store float {v}, ptr %O{k}_{}", slots[q]));
                }
            }
        }
    }

    /// Encode a Hopper `wgmma` shared-memory matrix descriptor at byte offset
    /// `smem_off` from `@mapal_smem` with pre-shifted `fields` (swizzle mode,
    /// SBO, LBO).
    fn wgmma_desc(&mut self, smem_off: u64, fields: u64) -> String {
        let p = self.smem(smem_off, "i8", "0");
        let a32 = self.tmp();
        self.line(format!("{a32} = ptrtoint ptr addrspace(3) {p} to i32"));
        let a64 = self.tmp();
        self.line(format!("{a64} = zext i32 {a32} to i64"));
        let enc = self.op("lshr", &a64, 4);
        let enc = self.op("and", &enc, 0x3fff);
        self.op("or", &enc, fields)
    }

    /// One Hopper `wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16` step
    /// in RS mode (`a` in registers, `b` from 128-byte swizzled SMEM descriptor
    /// `bdesc`, `tb` = 0 K-major or 1 MN-major). When `c` is `None`, emits
    /// `scale-d = 0` so no register zeroing runs after `wgmma.fence.sync.aligned`.
    fn wgmma_step(
        &mut self,
        fmt: crate::profile::MmaFmt,
        n: u64,
        a: &[String; 4],
        bdesc: &str,
        c: Option<&[String]>,
        tb: u8,
    ) -> Vec<String> {
        let accs = (n / 2) as usize;
        let sty = format!("{{ {} }}", vec!["float"; accs].join(", "));
        let acc_list = (0..accs)
            .map(|i| format!("${i}"))
            .collect::<Vec<_>>()
            .join(",");
        let p = fmt.ptx();
        let scale_d = u8::from(c.is_some());
        let text = format!(
            "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.{p}.{p} {{{acc_list}}}, {{${},${},${},${}}}, ${}, {scale_d}, 1, 1, {tb};",
            accs,
            accs + 1,
            accs + 2,
            accs + 3,
            accs + 4
        );
        let mut cons = vec!["=f".to_string(); accs];
        cons.extend(["r", "r", "r", "r", "l"].into_iter().map(String::from));
        if c.is_some() {
            cons.extend((0..accs).map(|i| i.to_string()));
        }
        let cons = cons.join(",");
        let mut args = format!(
            "i32 {}, i32 {}, i32 {}, i32 {}, i64 {bdesc}",
            a[0], a[1], a[2], a[3]
        );
        if let Some(c) = c {
            for v in c {
                args.push_str(&format!(", float {v}"));
            }
        }
        let r = self.tmp();
        self.line(format!(
            "{r} = call {sty} asm sideeffect \"{text}\", \"{cons}\"({args})"
        ));
        (0..accs)
            .map(|q| {
                let v = self.tmp();
                self.line(format!("{v} = extractvalue {sty} {r}, {q}"));
                v
            })
            .collect()
    }

    /// Hopper `wgmma` producer: `Q (regs) · Kᵀ (128B swizzled SMEM, K-major)`.
    pub(super) fn produce_wgmma(
        &mut self,
        st: &Stream,
        lay: &Layout,
        k: usize,
        af: &[[String; 4]],
    ) -> Vals {
        let UKind::Tile { site } = &self.u.members[k].kind else {
            unreachable!("a producer is a tile")
        };
        let zero_seed = matches!(site.seed, mapal_ir::Value::F32(v) if v.to_bits() == 0);
        let seed = const_literal(&site.seed);
        let fmt = st.mma.expect("stream-mma");
        let (koff, _) = lay.k[k].expect("window");
        // Mode 1 (128B swizzle), SBO = 1024B (`64 << 32`), LBO = 16B (`1 << 16`,
        // matching `tiles.rs::desc_fields`), K-major (`tb = 0`).
        let bdesc0 = self.wgmma_desc(koff, (1u64 << 62) | (64u64 << 32) | (1u64 << 16));
        let accs = (st.kb / 2) as usize;
        let mut c = vec![seed; accs];
        self.line("call void asm sideeffect \"wgmma.fence.sync.aligned;\", \"~{memory}\"()");
        for (s, a) in af.iter().enumerate() {
            let kb = s as u64 * 32;
            let boff = (kb / 128) * (st.kb * 128) + (kb % 128);
            let bdesc = self.op("add", &bdesc0, boff >> 4);
            let acc_in = if s == 0 && zero_seed {
                None
            } else {
                Some(c.as_slice())
            };
            c = self.wgmma_step(fmt, st.kb, a, &bdesc, acc_in, 0);
        }
        self.line("call void asm sideeffect \"wgmma.commit_group.sync.aligned;\", \"~{memory}\"()");
        self.line("call void asm sideeffect \"wgmma.wait_group.sync.aligned 0;\", \"~{memory}\"()");
        let nt = (st.kb / MMA_N) as usize;
        let mut out = Vec::with_capacity(2 * nt * 2);
        for y in 0..2 {
            for t in 0..nt {
                out.push(c[4 * t + 2 * y].clone());
                out.push(c[4 * t + 2 * y + 1].clone());
            }
        }
        out
    }

    /// Hopper `wgmma` consumer: `P (regs) · V (128B swizzled SMEM, MN-major)`.
    pub(super) fn consume_wgmma(
        &mut self,
        st: &Stream,
        lay: &Layout,
        k: usize,
        site: &mapal_ir::TileSite,
        pv: &[String],
    ) {
        let fmt = st.mma.expect("stream-mma");
        let (voff, _) = lay.v[k].expect("window");
        let (oc, _) = st.oc(site.c);
        let ct = st.ct() as usize;
        let nt = (site.c / MMA_N) as usize;
        // Mode 1 (128B swizzle), SBO = 1024B (`64 << 32`), LBO = `kb * 128` (`(kb * 8) << 16`), MN-major (`tb = 1`).
        let fields = (1u64 << 62) | (64u64 << 32) | ((st.kb * 8) << 16);
        let bdesc0 = self.wgmma_desc(voff, fields);
        let afrags: Vec<[String; 4]> = (0..(st.kb / MMA_K) as usize)
            .map(|s| {
                let z = 4 * s;
                [
                    self.mma_pack_impl(fmt, &pv[z], &pv[z + 1], true),
                    self.mma_pack_impl(fmt, &pv[ct + z], &pv[ct + z + 1], true),
                    self.mma_pack_impl(fmt, &pv[z + 2], &pv[z + 3], true),
                    self.mma_pack_impl(fmt, &pv[ct + z + 2], &pv[ct + z + 3], true),
                ]
            })
            .collect();
        let mut c = Vec::with_capacity(nt * 4);
        for t in 0..nt as u64 {
            for slot in [2 * t, 2 * t + 1, oc + 2 * t, oc + 2 * t + 1] {
                let v = self.tmp();
                self.line(format!("{v} = load float, ptr %O{k}_{slot}"));
                c.push(v);
            }
        }
        self.line("call void asm sideeffect \"wgmma.fence.sync.aligned;\", \"~{memory}\"()");
        for (s, a) in afrags.iter().enumerate() {
            let boff = s as u64 * 16 * 128;
            let bdesc = self.op("add", &bdesc0, boff >> 4);
            c = self.wgmma_step(fmt, site.c, a, &bdesc, Some(&c), 1);
        }
        self.line("call void asm sideeffect \"wgmma.commit_group.sync.aligned;\", \"~{memory}\"()");
        self.line("call void asm sideeffect \"wgmma.wait_group.sync.aligned 0;\", \"~{memory}\"()");
        for t in 0..nt as u64 {
            for (q, slot) in [2 * t, 2 * t + 1, oc + 2 * t, oc + 2 * t + 1]
                .into_iter()
                .enumerate()
            {
                self.line(format!(
                    "store float {}, ptr %O{k}_{slot}",
                    c[4 * t as usize + q]
                ));
            }
        }
    }

    /// Producer `k`'s window: each of the thread's `rt × ct` cells — rows
    /// `rloc`, window columns `jl` — folded over `d` from the panels, from the
    /// site's seed in its own order.
    pub(super) fn produce(
        &mut self,
        st: &Stream,
        lay: &Layout,
        k: usize,
        rloc: &[String],
        jl: &[String],
    ) -> Vals {
        let UKind::Tile { site } = &self.u.members[k].kind else {
            unreachable!("a producer is a tile")
        };
        let site = site.clone();
        let (rt, ct) = (st.rt as usize, st.ct() as usize);
        let (qoff, dp) = lay.q[k].expect("panel");
        let (koff, _) = lay.k[k].expect("window");
        let seed = const_literal(&site.seed);
        for c in 0..rt * ct {
            self.line(format!("store float {seed}, ptr %S{k}_{c}"));
        }
        let d = site.k;
        let v = if d.is_multiple_of(4) { 4 } else { 1 };
        let qrow: Vec<String> = rloc.iter().map(|r| self.op("mul", r, dp)).collect();
        let krow: Vec<String> = jl.iter().map(|j| self.op("mul", j, dp)).collect();
        let up = st.unroll.0;
        self.counted_unrolled(&format!("P{k}"), ("0", v, d), None, up, &mut |g, kk, _| {
            let load = |g: &mut Self, off: u64, base: &str| -> Vec<String> {
                let i = g.op("add", base, kk);
                let p = g.smem(off, "float", &i);
                if v == 4 {
                    let x = g.tmp();
                    g.line(format!(
                        "{x} = load <4 x float>, ptr addrspace(3) {p}, align 16"
                    ));
                    (0..4)
                        .map(|e| {
                            let s = g.tmp();
                            g.line(format!("{s} = extractelement <4 x float> {x}, i32 {e}"));
                            s
                        })
                        .collect()
                } else {
                    let x = g.tmp();
                    g.line(format!("{x} = load float, ptr addrspace(3) {p}"));
                    vec![x]
                }
            };
            let qs: Vec<Vec<String>> = qrow.iter().map(|b| load(g, qoff, b)).collect();
            let ks: Vec<Vec<String>> = krow.iter().map(|b| load(g, koff, b)).collect();
            for y in 0..rt {
                for z in 0..ct {
                    let a = format!("%S{k}_{}", y * ct + z);
                    let mut acc = g.tmp();
                    g.line(format!("{acc} = load float, ptr {a}"));
                    for e in 0..v as usize {
                        let o = g.tmp();
                        g.tile_step(&site, "float", &acc, &qs[y][e], &ks[z][e], &o);
                        acc = o;
                    }
                    g.line(format!("store float {acc}, ptr {a}"));
                }
            }
        });
        let mut out = Vec::with_capacity(rt * ct);
        for c in 0..rt * ct {
            let s = self.tmp();
            self.line(format!("{s} = load float, ptr %S{k}_{c}"));
            out.push(s);
        }
        out
    }

    /// Consumer `k`'s window: its accumulators `rt × oc` fold the window's
    /// row operand (shared memory, 16-byte rows) against its window.
    /// `lane-stream`: a copy's `kb ÷ rep` keys of it, from its copy's first.
    pub(super) fn consume(
        &mut self,
        st: &Stream,
        lay: &Layout,
        k: usize,
        site: &mapal_ir::TileSite,
        rloc: &[String],
        x: &str,
    ) {
        let (rt, g) = (st.rt as usize, st.g);
        let kb = st.kb / st.rep();
        let koff = match st.rep() {
            1 => "0".to_string(),
            _ => {
                let c = self.op("udiv", "%l", st.b / st.rt * g);
                self.op("mul", &c, kb)
            }
        };
        let (aoff, ap) = lay.a[k].expect("row window");
        let (voff, cpd) = lay.v[k].expect("window");
        let (oc, contig) = st.oc(site.c);
        let c = site.c;
        let arow: Vec<String> = rloc.iter().map(|r| self.op("mul", r, ap)).collect();
        // The thread's columns (clamped inside the row; a column past it is
        // never stored).
        let cols: Vec<String> = (0..oc)
            .map(|q| match contig {
                true => self.chunk_col(x, q, g),
                false => {
                    let col = self.op("add", x, g * q);
                    let ok = self.tmp();
                    self.line(format!("{ok} = icmp ult i64 {col}, {c}"));
                    let s = self.tmp();
                    self.line(format!("{s} = select i1 {ok}, i64 {col}, i64 {}", c - 1));
                    s
                }
            })
            .collect();
        let site = site.clone();
        let x = x.to_string();
        let uc = st.unroll.1;
        self.counted_unrolled(
            &format!("C{k}"),
            ("0", 4, kb),
            None,
            uc,
            &mut |gg, jj, _| {
                let jj = &gg.op("add", jj, &koff);
                let mut av: Vec<Vec<String>> = Vec::new();
                for r in &arow {
                    let i = gg.op("add", r, jj);
                    let p = gg.smem(aoff, "float", &i);
                    let v = gg.tmp();
                    gg.line(format!(
                        "{v} = load <4 x float>, ptr addrspace(3) {p}, align 16"
                    ));
                    av.push(
                        (0..4)
                            .map(|e| {
                                let s = gg.tmp();
                                gg.line(format!("{s} = extractelement <4 x float> {v}, i32 {e}"));
                                s
                            })
                            .collect(),
                    );
                }
                let mut accs: Vec<String> = Vec::with_capacity(rt * oc as usize);
                for idx in 0..rt as u64 * oc {
                    let a = gg.tmp();
                    gg.line(format!("{a} = load float, ptr %O{k}_{idx}"));
                    accs.push(a);
                }
                for e in 0..4u64 {
                    let jr = gg.op("add", jj, e);
                    let vrow = gg.op("mul", &jr, cpd);
                    let vs: Vec<String> = match contig {
                        true => {
                            let c0 = gg.op("mul", &x, 4);
                            let base = gg.op("add", &vrow, &c0);
                            let mut out = Vec::new();
                            for q4 in 0..oc / 4 {
                                let i = gg.op("add", &base, q4 * 4 * g);
                                let p = gg.smem(voff, "float", &i);
                                let v = gg.tmp();
                                gg.line(format!(
                                    "{v} = load <4 x float>, ptr addrspace(3) {p}, align 16"
                                ));
                                for l in 0..4 {
                                    let s = gg.tmp();
                                    gg.line(format!(
                                        "{s} = extractelement <4 x float> {v}, i32 {l}"
                                    ));
                                    out.push(s);
                                }
                            }
                            out
                        }
                        false => cols
                            .iter()
                            .map(|col| {
                                let i = gg.op("add", &vrow, col);
                                let p = gg.smem(voff, "float", &i);
                                let v = gg.tmp();
                                gg.line(format!("{v} = load float, ptr addrspace(3) {p}"));
                                v
                            })
                            .collect(),
                    };
                    for y in 0..rt {
                        for q in 0..oc as usize {
                            let o = gg.tmp();
                            let idx = y * oc as usize + q;
                            gg.tile_step(
                                &site,
                                "float",
                                &accs[idx],
                                &av[y][e as usize],
                                &vs[q],
                                &o,
                            );
                            accs[idx] = o;
                        }
                    }
                }
                for (idx, a) in accs.iter().enumerate() {
                    gg.line(format!("store float {a}, ptr %O{k}_{idx}"));
                }
            },
        );
    }
}
