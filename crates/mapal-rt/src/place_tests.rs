//! ADR-0054: the placement policy on synthetic topologies — this box (four
//! L3 domains of eight SMT-2 cores, preferred-core ranks), a hybrid
//! performance / efficiency part, one uniform domain — and the load view.

use super::*;
use crate::topo::{Cpu, order_of, ranked};

const MIB: u64 = 1 << 20;

fn cpu(id: usize, core: usize, domain: usize, rank: u32, l3: u64) -> Cpu {
    Cpu {
        id,
        core,
        domain,
        rank,
        l3,
        node: 0,
    }
}

/// The 9970X as sysfs reads it: CPU `c` and `c + 32` siblings, domains of
/// eight cores (keys 0, 8, 16, 24), 32 MiB each; domain 0 holds the
/// highest-ranked cores (1 and 3 at 241), domain 2 201, domains 1 and 3 166.
fn threadripper() -> Vec<Cpu> {
    let rank = |core: usize| match core {
        1 | 3 => 241,
        2 => 236,
        4 => 231,
        0 => 226,
        5 => 221,
        7 => 216,
        6 => 211,
        16..=23 => 201,
        _ => 166,
    };
    (0..64)
        .map(|id| {
            let core = id % 32;
            cpu(id, core, core / 8 * 8, rank(core), 32 * MIB)
        })
        .collect()
}

/// A hybrid part: six performance cores with SMT (CPUs 0–11, siblings
/// adjacent), eight efficiency cores (12–19), one 24 MiB L3.
fn hybrid() -> Vec<Cpu> {
    (0..20)
        .map(|id| {
            if id < 12 {
                cpu(id, id / 2 * 2, 0, 1024, 24 * MIB)
            } else {
                cpu(id, id, 0, 600, 24 * MIB)
            }
        })
        .collect()
}

#[test]
fn the_ranked_domain_comes_first_on_this_box() {
    let order = order_of(&ranked(&threadripper()));
    // Domain 0's cores by rank (ties by key), then domain 2 (201), then
    // domains 1 and 3 (166) — first CPUs, then the siblings in that order.
    assert_eq!(&order.cpus[..8], &[1, 3, 2, 4, 0, 5, 7, 6]);
    assert_eq!(&order.cpus[8..16], &[16, 17, 18, 19, 20, 21, 22, 23]);
    assert_eq!(&order.cpus[16..24], &[8, 9, 10, 11, 12, 13, 14, 15]);
    assert_eq!(&order.cpus[32..34], &[33, 35]);
    assert_eq!(order.cores, 32);
    assert_eq!(order.l3, vec![32 * MIB; 4]);
    assert_eq!(order.domain_of(1), Some(0));
    assert_eq!(order.domain_of(16), Some(1));
    assert_eq!(order.domain_of(40), Some(2));
    // Entry 0 is the host's: the 63 workers take the rest, the narrow
    // tasks' first seven lanes the anchor domain's other cores.
    let homes = assign(&order, 63, &mut |_| true, &|_| false);
    assert_eq!(homes[..7], [3, 2, 4, 0, 5, 7, 6].map(Some));
    assert!(homes.iter().all(Option::is_some));
    let mut all: Vec<usize> = homes.iter().flatten().copied().collect();
    all.sort_unstable();
    all.dedup();
    assert_eq!(all.len(), 63, "one home a CPU");
    assert!(!all.contains(&1), "the host's CPU is no worker's home");
}

#[test]
fn unranked_parts_keep_the_cpu_order() {
    // One uniform domain, SMT siblings `c` and `c + 4`.
    let cpus: Vec<Cpu> = (0..8).map(|id| cpu(id, id % 4, 0, 0, 8 * MIB)).collect();
    let order = order_of(&ranked(&cpus));
    assert_eq!(order.cpus, vec![0, 1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(order.l3, vec![8 * MIB]);
    let homes = assign(&order, 3, &mut |_| true, &|_| false);
    assert_eq!(homes, vec![Some(1), Some(2), Some(3)]);
    // One domain: nothing spreads.
    let big = Desc {
        ns: 1 << 30,
        bytes: 1 << 30,
        flags: 0,
    };
    assert!(!spreads(big, 3, 8, &order));
}

#[test]
fn performance_cores_come_before_efficiency_cores() {
    let order = order_of(&ranked(&hybrid()));
    // The six P cores' first CPUs, the eight E cores, the P siblings.
    assert_eq!(&order.cpus[..6], &[0, 2, 4, 6, 8, 10]);
    assert_eq!(&order.cpus[6..14], &[12, 13, 14, 15, 16, 17, 18, 19]);
    assert_eq!(&order.cpus[14..], &[1, 3, 5, 7, 9, 11]);
    let homes = assign(&order, 5, &mut |_| true, &|_| false);
    assert_eq!(homes, [2, 4, 6, 8, 10].map(Some).to_vec());
}

#[test]
fn homes_skip_held_cores_and_busy_cpus() {
    let order = order_of(&ranked(&threadripper()));
    // Another process holds cores 3 and 2 (their order indices 1, 2); CPU 4
    // is busy. A held core's sibling is skipped too; the busy CPU's sibling
    // (36) is a home in its round.
    let held = [order.core[3] as usize, order.core[2] as usize];
    let mut asked = Vec::new();
    let homes = assign(
        &order,
        40,
        &mut |k| {
            asked.push(k);
            !held.contains(&k)
        },
        &|cpu| cpu == 4,
    );
    assert_eq!(homes[..4], [0, 5, 7, 6].map(Some));
    let all: Vec<usize> = homes.iter().flatten().copied().collect();
    for gone in [3, 2, 4, 35, 34] {
        assert!(!all.contains(&gone), "{gone} is no home: {all:?}");
    }
    assert!(all.contains(&36), "the busy CPU's sibling: {all:?}");
    // A refused core is asked once.
    assert_eq!(asked.iter().filter(|&&k| k == held[0]).count(), 1);
    // Every core held: no homes (the lanes run on the process's mask).
    let none = assign(&order, 4, &mut |_| false, &|_| false);
    assert_eq!(none, vec![None; 4]);
}

#[test]
fn spread_lanes_interleave_the_domains() {
    let order = order_of(&ranked(&threadripper()));
    let homes = assign(&order, 63, &mut |_| true, &|_| false);
    let perm = spread_perm(&order, &homes);
    assert_eq!(perm.len(), 64);
    assert_eq!(*perm.last().unwrap(), 63, "the host last");
    let dom = |lane: usize| order.domain_of(homes[lane].unwrap()).unwrap();
    // The first four lanes of the spread order: one in each domain.
    let mut first: Vec<usize> = perm[..4].iter().map(|&l| dom(l)).collect();
    first.sort_unstable();
    assert_eq!(first, vec![0, 1, 2, 3]);
    // A width-15 spread task's lanes: at most four a domain.
    let mut per = [0; 4];
    for &l in &perm[..15] {
        per[dom(l)] += 1;
    }
    assert!(per.iter().all(|&n| n <= 4), "{per:?}");
}

#[test]
fn bandwidth_bound_tasks_past_the_anchor_l3_spread() {
    let order = order_of(&ranked(&threadripper()));
    let stream = |bytes| Desc {
        ns: 400_000,
        bytes,
        flags: 0,
    };
    // 48 MB at 15 lanes (the measured saxpy 4 M): spreads; 12 MB (1 M) does
    // not; nor a compute-bound task, nor the whole pool, nor one lane.
    assert!(spreads(stream(48 * MIB), 15, 64, &order));
    assert!(!spreads(stream(12 * MIB), 7, 64, &order));
    let compute = Desc {
        flags: COMPUTE,
        ..stream(48 * MIB)
    };
    assert!(!spreads(compute, 15, 64, &order));
    assert!(!spreads(stream(48 * MIB), 0, 64, &order));
    assert!(!spreads(stream(48 * MIB), 64, 64, &order));
    assert!(!spreads(stream(48 * MIB), 1, 64, &order));
    assert!(!spreads(stream(0), 15, 64, &order), "unknown bytes");
}

#[test]
fn only_a_task_whose_share_pays_two_moves_moves_a_lane() {
    let at = |ns| Desc {
        ns,
        bytes: 0,
        flags: 0,
    };
    let m = MIGRATE_NS;
    assert!(!pays_move(at(0), 1, m), "unknown time never moves");
    assert!(!pays_move(at(89_999), 1, m));
    assert!(pays_move(at(90_000), 1, m));
    // saxpy's timed task: ~100 µs over 7 lanes — never moves a lane.
    assert!(!pays_move(at(100_000), 7, m));
    // mm2048's panel task: tens of ms over 31 lanes — moves.
    assert!(pays_move(at(30_000_000), 31, m));
    // A cheaper migration moves a shorter task.
    assert!(pays_move(at(100_000), 7, 5_000));
}

/// The migration cost is the pool's own: the 90th percentile of its
/// workers' start moves (the workers that did not move say nothing), the
/// probe's 45 µs only where none moved.
#[test]
fn the_migration_cost_is_measured_by_the_pool() {
    assert_eq!(migrate_ns(&[]), MIGRATE_NS);
    assert_eq!(migrate_ns(&[0, 0, 0]), MIGRATE_NS);
    assert_eq!(migrate_ns(&[0, 7_000, 0]), 7_000);
    let ten: Vec<u64> = (1..=10).map(|k| k * 1_000).collect();
    assert_eq!(migrate_ns(&ten), 9_000);
    // One slow outlier in twenty does not set it.
    let mut twenty: Vec<u64> = vec![20_000; 19];
    twenty.push(900_000);
    assert_eq!(migrate_ns(&twenty), 20_000);
}

/// Replay (hardware-properties): each cited migration measurement against the
/// move rule — the samples taken on a part, the cost the rule reads from
/// them, and its decision for a lost home's lane in the tasks the evidence
/// timed there: saxpy's width-7 task (`ns` 71 089 at one lane) and FIR's
/// width-42 task (2 310 423) (`per-task-placement.md` §3, §7).
/// - `pin-task` probe, 9970X: 32 holds at once, 17–45 µs (`topo.rs` module
///   doc): neither task moves a lane.
/// - this rule's own measurement, 9970X, 2026-12-04: 30 pools of 61–62 start
///   moves each, the pool's 90th percentile 13.1–28.5 µs, median 15.0 µs
///   (`.claude/raw-evidence/local-rtx-5080/review-fixes/migration/`): saxpy's
///   10 µs share never moves; FIR's 55 µs share moves at the median and the
///   fastest pool, not at the slowest.
#[test]
fn the_cited_migration_measurements_replay() {
    let task = |ns| Desc {
        ns,
        bytes: 0,
        flags: 0,
    };
    let (saxpy, fir) = (task(71_089), task(2_310_423));
    let probe: Vec<u64> = (0..32).map(|i| 17_000 + i * 28_000 / 31).collect();
    let cost = migrate_ns(&probe);
    assert!((42_000..=45_000).contains(&cost), "{cost}");
    assert!(!pays_move(saxpy, 7, cost), "saxpy, probe");
    assert!(!pays_move(fir, 42, cost), "FIR, probe");
    for (cost, fir_moves) in [(13_100, true), (15_000, true), (28_500, false)] {
        assert!(!pays_move(saxpy, 7, cost), "saxpy at {cost}");
        assert_eq!(pays_move(fir, 42, cost), fir_moves, "FIR at {cost}");
    }
}

/// The frame's first write runs in the anchor domain only where the process
/// spans one memory node: on two nodes it stays where it is called (the
/// page's node is the writer's; D4's spread would read it all from one).
#[test]
fn the_first_touch_is_anchored_on_one_node_only() {
    let order = order_of(&ranked(&threadripper()));
    assert_eq!(order.nodes, 1);
    // From CPU 12 (domain 1): domain 0's sixteen CPUs; from CPU 1: in place.
    let anchor = touch_cpus(&order, Some(12)).expect("anchored");
    assert_eq!(anchor.len(), 16);
    assert!(anchor.iter().all(|&c| order.domain_of(c) == Some(0)));
    assert_eq!(touch_cpus(&order, Some(1)), None);
    // Domains 16 and 24 on a second node: never anchored.
    let two: Vec<Cpu> = threadripper()
        .into_iter()
        .map(|c| Cpu {
            node: usize::from(c.domain >= 16),
            ..c
        })
        .collect();
    let order = order_of(&ranked(&two));
    assert_eq!(order.nodes, 2);
    assert_eq!(touch_cpus(&order, Some(12)), None);
}

#[test]
fn the_load_view_counts_other_work_only() {
    let before = crate::load::parse_stat(
        "cpu  10 0 10 100 0 0 0 0 0 0\n\
         cpu0 100 0 0 900 0 0 0 0 0 0\n\
         cpu1 0 0 0 1000 0 0 0 0 0 0\n\
         cpu2 50 0 0 950 0 0 0 0 0 0\n",
    );
    assert_eq!(before, vec![(0, 100, 1000), (1, 0, 1000), (2, 50, 1000)]);
    // 100 ticks later: CPU 0 busy 80 (60 of them this process's lanes), CPU 1
    // busy 70 (iowait 10 not busy), CPU 2 busy 30.
    let after = crate::load::parse_stat(
        "cpu0 180 0 0 920 0 0 0 0 0 0\n\
         cpu1 60 0 10 1020 10 0 0 0 0 0\n\
         cpu2 80 0 0 1020 0 0 0 0 0 0\n",
    );
    let own = |id: usize| if id == 0 { 60 } else { 0 };
    let got = crate::load::shares(&before, &after, &own);
    let share = |id: usize| got.iter().find(|s| s.0 == id).unwrap().1;
    assert!((share(0) - 0.20).abs() < 1e-9, "{got:?}");
    assert!((share(1) - 0.70).abs() < 1e-9, "{got:?}");
    assert!((share(2) - 0.30).abs() < 1e-9, "{got:?}");
    // At half the window or more a CPU is no home.
    crate::load::set_busy_for_test(1000, 70);
    assert!(crate::load::busy(1000));
    crate::load::set_busy_for_test(1000, 49);
    assert!(!crate::load::busy(1000));
}

#[test]
fn cache_sizes_parse() {
    assert_eq!(crate::topo::size_bytes("32768K\n"), Some(32 * MIB));
    assert_eq!(crate::topo::size_bytes("1M"), Some(MIB));
    assert_eq!(crate::topo::size_bytes("512"), Some(512));
    assert_eq!(crate::topo::size_bytes(""), None);
}
