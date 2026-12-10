//! **CPU `Lowering` for `mapal-place`** (ADR-0055 D5.3 / Tier 3 Item 13):
//! declares the cache-blocked CPU micro-kernel (`mr × nr × kc`, panel
//! `mc × nc` over `cpu_machine(p)`) as a [`mapal_place::Lowering`], so the
//! unified machine-model search evaluates and picks CPU tile geometries from
//! the host's vector register file, cache hierarchy (`L1D`/`L2`/`L3`), and
//! core count without a GPU-only special case.

use super::*;

pub const CPU_TILE: &str = "cpu-tile";

/// The CPU tiled micro-kernel emitter as a [`Lowering`] over one site and one
/// host profile.
pub struct CpuEmitter<'a> {
    pub site: &'a TileSite,
    pub profile: &'a TargetProfile,
}

impl CpuEmitter<'_> {
    fn coords(&self) -> &'static [&'static str] {
        &["op", "mr", "nr", "kc", "mc", "nc"]
    }

    fn lanes(&self) -> u64 {
        let e = elem_bytes_of(&self.site.elem).max(1);
        (self.profile.vec_bytes / e).max(1)
    }

    fn domain(&self, i: usize, pre: &[u64]) -> Vec<u64> {
        let p = self.profile;
        let s = self.site;
        let lanes = self.lanes();
        let e = elem_bytes_of(&s.elem).max(1);
        let max_vregs = p.vec_regs.max(8);
        match self.coords()[i] {
            "op" => vec![0],
            "mr" => [1u64, 2, 4, 6, 8, 12, 16]
                .into_iter()
                .filter(|&mr| mr <= s.rows && s.rows.is_multiple_of(mr) && mr + 2 <= max_vregs)
                .collect(),
            "nr" => {
                let mr = pre[1].max(1);
                [1u64, 2, 3, 4]
                    .into_iter()
                    .map(|v| v * lanes)
                    .filter(|&nr| {
                        nr <= s.c
                            && s.c.is_multiple_of(nr)
                            && mr * (nr / lanes) + (nr / lanes) + 1 <= max_vregs
                    })
                    .collect()
            }
            "kc" => {
                let l1 = p.l1d.map_or(32 * 1024, |l| l.bytes);
                let l2 = p.l2_bytes.max(256 * 1024);
                let max_kc = (l2 / (e * 64).max(1)).max(l1 / (e * 16).max(1)).min(s.k);
                let mut v: Vec<u64> = [16u64, 32, 64, 128, 256, 384, 512, 768, 1024]
                    .into_iter()
                    .filter(|&k| k <= max_kc.max(s.k) && s.k.is_multiple_of(k))
                    .collect();
                if v.is_empty() || !v.contains(&s.k) && s.k <= 256 {
                    v.push(s.k);
                }
                v.sort_unstable();
                v.dedup();
                v
            }
            "mc" => {
                let mr = pre[1].max(1);
                let mut v: Vec<u64> = [1u64, 2, 4, 8, 16, 32, 64]
                    .into_iter()
                    .map(|k| k * mr)
                    .filter(|&mc| mc <= s.rows && s.rows.is_multiple_of(mc))
                    .collect();
                if !v.contains(&s.rows) && s.rows.is_multiple_of(mr) {
                    v.push(s.rows);
                }
                v.reverse();
                v
            }
            "nc" => {
                let nr = pre[2].max(1);
                let mut v: Vec<u64> = [1u64, 2, 4, 8, 16, 32]
                    .into_iter()
                    .map(|k| k * nr)
                    .filter(|&nc| nc <= s.c && s.c.is_multiple_of(nc))
                    .collect();
                if !v.contains(&s.c) && s.c.is_multiple_of(nr) {
                    v.push(s.c);
                }
                v.reverse();
                v
            }
            _ => Vec::new(),
        }
    }

    fn build(&self, c: &[u64]) -> Option<Schedule> {
        if c.len() < 6 {
            return None;
        }
        let s = self.site;
        let (mr, nr, kc, mc, nc) = (c[1], c[2], c[3], c[4], c[5]);
        if mr == 0 || nr == 0 || kc == 0 || mc == 0 || nc == 0 {
            return None;
        }
        Some(Schedule {
            lowering: CPU_TILE,
            op: c[0] as usize,
            swap: false,
            levels: vec![
                Level {
                    ext: [mr, nr, 1],
                    bind: Bind::Exec(E_LANE),
                    homes: [None, None],
                },
                Level {
                    ext: [mc, nc, kc],
                    bind: Bind::Slot,
                    homes: [None, None],
                },
                Level {
                    ext: [s.rows, s.c, s.k],
                    bind: Bind::Exec(E_DEVICE),
                    homes: [None, None],
                },
            ],
            groups: [1, 1],
            producers: 0,
            regs: [0, 0],
            cluster: [1, 1],
            multicast: [false, false],
            trav: Traversal::Ordered { h: 1 },
            launch: LaunchMode::Plain,
            policy: [Policy::Default; 2],
            per_unit: 1,
            params: vec![("mr", mr), ("nr", nr), ("kc", kc), ("mc", mc), ("nc", nc)],
        })
    }
}

impl Lowering for CpuEmitter<'_> {
    fn id(&self) -> &'static str {
        CPU_TILE
    }

    fn traversals(&self) -> &'static [TravKind] {
        const ORDERED: [TravKind; 1] = [TravKind::Ordered];
        &ORDERED
    }

    fn ops(&self, _m: &Machine, _s: &Site) -> Vec<(usize, bool)> {
        vec![(0, false)]
    }

    fn dims(&self) -> usize {
        self.coords().len()
    }

    fn search_domain(&self, _m: &Machine, _s: &Site, i: usize, pre: &[u64]) -> Vec<u64> {
        self.domain(i, pre)
    }

    fn point(&self, _m: &Machine, _s: &Site, pre: &[u64], _swap: bool) -> Option<Schedule> {
        self.build(pre)
    }

    fn tile_of(&self, pre: &[u64], _swap: bool) -> Option<(u64, u64)> {
        (pre.len() >= 6).then(|| (pre[4], pre[5]))
    }

    fn slots(&self, m: &Machine, s: &Site, op: usize, _swap: bool) -> Vec<Schedule> {
        let mut out = Vec::new();
        let n = self.coords().len();
        let mut stack: Vec<Vec<u64>> = vec![vec![op as u64]];
        while let Some(pre) = stack.pop() {
            if out.len() >= 512 {
                break;
            }
            if pre.len() == n {
                if let Some(x) = self.build(&pre)
                    && self.declare(m, s, &x).is_ok()
                {
                    out.push(x);
                }
                continue;
            }
            for v in self.domain(pre.len(), &pre) {
                let mut p = pre.clone();
                p.push(v);
                stack.push(p);
            }
        }
        out
    }

    fn declare(&self, _m: &Machine, s: &Site, x: &Schedule) -> Result<Declared, Refusal> {
        let p = self.profile;
        let lanes = self.lanes();
        let (mr, nr) = (x.levels[0].ext[0], x.levels[0].ext[1]);
        let (mc, nc, kc) = (x.bm(), x.bn(), x.bk());
        if mr == 0 || nr == 0 || mc == 0 || nc == 0 || kc == 0 {
            return Err(Refusal::new("zero CPU tile dimension"));
        }
        if !s.m.is_multiple_of(mc) || !s.n.is_multiple_of(nc) || !s.k.is_multiple_of(kc) {
            return Err(Refusal::new("CPU tile does not divide site"));
        }
        if !mc.is_multiple_of(mr) || !nc.is_multiple_of(nr) || !nr.is_multiple_of(lanes) {
            return Err(Refusal::new("CPU micro-kernel does not divide tile"));
        }
        let nr_vecs = nr / lanes;
        let vregs = mr * nr_vecs + nr_vecs + 1;
        if vregs > p.vec_regs.max(8) {
            return Err(Refusal::new(
                "CPU micro-kernel exceeds vector register file",
            ));
        }
        let fmas = (mc * (nc / lanes) * kc) as f64;
        let loads = ((mc * kc) + (kc * nc / lanes)) as f64;
        Ok(Declared {
            threads: lanes,
            regs: vregs,
            smem: 0,
            issue: vec![(Class::Math, fmas), (Class::Global, loads)],
            in_flight: (mc * kc * s.ea + nc * kc * s.eb).max(p.vec_bytes),
            fill: 1,
            chains: mr * nr_vecs,
            groups: 1,
            work: (2 * mc * nc * kc) as f64,
            whole_stores: true,
            mover: mapal_place::Move::Load(p.vec_bytes.max(4)),
            scratch: 0,
            scratch_fly: 0,
            scratch_matrix: false,
            barriers: 0.0,
            store: p.vec_bytes.max(s.eo),
            add_sectors: 1,
            ..Declared::default()
        })
    }
}
