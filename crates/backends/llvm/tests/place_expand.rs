//! Integration test for ADR-0055 D5.3 `schedule_to_map` across real GPU
//! registry profiles (`rtx-5080`, `h100`, `a100`, `rtx-4090`, `rtx-3090`),
//! verifying that concrete ADR-0050 schedules expand into Law-1 + Law-4 valid
//! ADR-0055 `Map`s under `CheckMode::CacheSoft` (strict `(C1)` on `smem`,
//! disjoint `Sub`/`Group` slices for `per_unit` SM concurrency under `(C2)`).

use mapal_backend_llvm::{machine_of, resolve_profile};
use mapal_place::map::Law;
use mapal_place::{
    Bind, Bound, CheckMode, Declared, Fmt, Fold, Home, LaunchMode, Layout, Level, Move, Policy,
    Schedule, Site, Traversal, check_ends, check_with, eval_map, schedule_to_map,
};

#[test]
fn schedule_to_map_valid_on_real_gpu_profiles() {
    let profiles = ["rtx-5080", "h100", "a100", "rtx-4090", "rtx-3090"];
    let site = Site {
        m: 1024,
        n: 1024,
        k: 512,
        batch: 1,
        ea: 2,
        eb: 2,
        eo: 4,
        epi: 0,
        fold: Fold::Free,
        kcut: true,
        fmts: vec![Fmt::F32, Fmt::Bf16],
        warm: [false, false],
        alias_ab: false,
    };
    for name in profiles {
        let p = resolve_profile(name).unwrap_or_else(|| panic!("profile {name}"));
        let m = machine_of(p).unwrap_or_else(|| panic!("machine_of {name}"));
        assert_eq!(m.check(), vec![], "{name}");
        let smem = m.unit_scratch().expect("GPU has unit scratchpad");
        // Realistic GEMM tile: bm=128, bn=128, bk=32, depth=2, 256 threads, 64 regs, 32 KiB smem.
        let home = Some(Home {
            place: smem,
            layout: Layout::K,
            depth: 2,
        });
        let sched = Schedule {
            lowering: "gpu-gemm",
            op: 0,
            swap: false,
            levels: vec![
                Level {
                    ext: [8, 8, 1],
                    bind: Bind::Exec(m.exec.len() - 1),
                    homes: [None, None],
                },
                Level {
                    ext: [128, 128, 32],
                    bind: Bind::Slot,
                    homes: [home, home],
                },
            ],
            groups: [4, 2],
            producers: 0,
            regs: [0, 0],
            cluster: [1, 1],
            multicast: [false, false],
            trav: Traversal::Ordered { h: 1 },
            launch: LaunchMode::Plain,
            policy: [Policy::Default; 2],
            per_unit: 2,
            params: vec![],
        };
        let decl = Declared {
            threads: 256,
            regs: 64,
            smem: 32 << 10,
            groups: 8,
            chains: 4,
            scratch: (128 + 128) * 32 * 2,
            barriers: 1.0,
            mover: Move::Copy(16),
            whole_stores: true,
            ..Declared::default()
        };
        let exp = schedule_to_map(&m, &site, &sched, &decl, Bound::Value)
            .unwrap_or_else(|| panic!("{name}: schedule_to_map returned None"));
        assert_eq!(exp.flow.check(), Ok(()), "{name}");
        let vs: Vec<_> = check_with(&exp.flow, &m, &exp.map, CheckMode::CacheSoft)
            .into_iter()
            .filter(|v| v.law() != Some(Law::Independence))
            .collect();
        assert_eq!(vs, vec![], "{name}: unexpected Law 1/4 violations: {vs:?}");
        assert_eq!(
            check_ends(&exp.flow, &m, &exp.map, &exp.ends),
            vec![],
            "{name}: check_ends failed"
        );
        // Verify multi-slot SM concurrency mapped to sub-executors strictly under SM.
        assert!(
            exp.per_unit >= 2,
            "{name}: expected per_unit >= 2, got {}",
            exp.per_unit
        );
        assert!(
            exp.slot_level > m.dispatch.unit,
            "{name}: multi-slot SM concurrency must use sub-executor level > unit"
        );
        let cost = eval_map(&exp.flow, &m, &exp.map, Bound::Value);
        assert!(cost.total_ns > 0.0 && cost.total_ns.is_finite(), "{name}");
        if let Some(k_loop) = &exp.k_loop {
            let kvs = k_loop.check(&m, CheckMode::CacheSoft);
            assert_eq!(kvs, vec![], "{name}: k_loop violations: {kvs:?}");
            let (_, um) = k_loop.unfold(6).unwrap();
            assert!(
                um.span() < 6 * k_loop.body_map.span(),
                "{name}: pipelined k_loop span {} should beat sequential {}",
                um.span(),
                6 * k_loop.body_map.span()
            );
        }
    }
}
