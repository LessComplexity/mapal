//! `topo.rs`'s unit tests (the lane order, the core claims, the modes).

use super::*;

fn cpu(id: usize, core: usize, domain: usize) -> Cpu {
    Cpu {
        id,
        core,
        domain,
        rank: 0,
        l3: 0,
        node: 0,
    }
}

/// 2 domains × 2 cores × 2 threads, numbered like Linux on SMT x86
/// (siblings `n` and `n + 4`): every core's first CPU, domain by domain,
/// then the siblings.
#[test]
fn cores_first_domain_major() {
    let cpus = [
        cpu(0, 0, 0),
        cpu(1, 1, 0),
        cpu(2, 2, 2),
        cpu(3, 3, 2),
        cpu(4, 0, 0),
        cpu(5, 1, 0),
        cpu(6, 2, 2),
        cpu(7, 3, 2),
    ];
    assert_eq!(lane_order(&cpus), vec![0, 1, 2, 3, 4, 5, 6, 7]);
    // A taskset subset keeps its cores first.
    let subset = [cpu(4, 0, 0), cpu(1, 1, 0), cpu(5, 1, 0), cpu(6, 2, 2)];
    assert_eq!(lane_order(&subset), vec![4, 1, 6, 5]);
}

#[test]
fn host_takes_the_first_cpu() {
    let order = Order {
        cpus: vec![10, 11, 12, 13],
        cores: 4,
        ..Order::default()
    };
    assert_eq!(cpu_of(&order, 3, 4), Some(10));
    assert_eq!(cpu_of(&order, 0, 4), Some(11));
    assert_eq!(cpu_of(&order, 2, 4), Some(13));
    // More lanes than CPUs wrap: lane 3 of 8 is entry 4 = entry 0.
    assert_eq!(cpu_of(&order, 3, 8), Some(10));
    assert_eq!(cpu_of(&order, 7, 8), Some(10));
    assert_eq!(cpu_of(&Order::default(), 0, 4), None);
}

/// A hold takes its slot's CPU while that core is free; a second lane on
/// that core (or its sibling: another pool's slot) takes the first free
/// core's first CPU; with every core claimed none; released cores are
/// free again.
#[test]
fn holds_claim_distinct_cores() {
    let cpus = [
        cpu(0, 0, 0),
        cpu(1, 1, 0),
        cpu(2, 2, 2),
        cpu(3, 3, 2),
        cpu(4, 0, 0),
        cpu(5, 1, 0),
        cpu(6, 2, 2),
        cpu(7, 3, 2),
    ];
    let order = order_of(&cpus);
    assert_eq!(order.cores, 4);
    assert_eq!(order.core, vec![0, 1, 2, 3, 0, 1, 2, 3]);
    assert_eq!(order.keys, vec![0, 1, 2, 3]);
    let any = |_: usize| true;
    let claims: Claims = [const { AtomicU64::new(0) }; 16];
    assert_eq!(choose(&order, 6, &claims, &any), Some((6, 2)));
    // CPU 2 is core 2's sibling: taken, so the first free core (0).
    assert_eq!(choose(&order, 2, &claims, &any), Some((0, 0)));
    assert_eq!(choose(&order, 5, &claims, &any), Some((5, 1)));
    assert_eq!(choose(&order, 1, &claims, &any), Some((3, 3)));
    assert_eq!(choose(&order, 7, &claims, &any), None);
    unclaim(&claims, 2);
    assert_eq!(choose(&order, 4, &claims, &any), Some((2, 2)));
    // A CPU off the mask (a taskset subset): the first free core.
    let subset = order_of(&[cpu(4, 0, 0), cpu(5, 1, 0)]);
    let claims: Claims = [const { AtomicU64::new(0) }; 16];
    assert_eq!(choose(&subset, 0, &claims, &any), Some((4, 0)));
    assert_eq!(choose(&subset, 9, &claims, &any), Some((5, 1)));
    assert_eq!(choose(&subset, 5, &claims, &any), None);
}

/// A core another process holds (`free` false) is skipped and left
/// unclaimed here; the lane takes the next free core of the order.
#[test]
fn holds_skip_cores_other_processes_hold() {
    let cpus = [cpu(0, 0, 0), cpu(1, 1, 0), cpu(2, 2, 2), cpu(3, 3, 2)];
    let order = order_of(&cpus);
    let claims: Claims = [const { AtomicU64::new(0) }; 16];
    let elsewhere = |k: usize| k != 0 && k != 2;
    assert_eq!(choose(&order, 0, &claims, &elsewhere), Some((1, 1)));
    assert_eq!(choose(&order, 2, &claims, &elsewhere), Some((3, 3)));
    assert_eq!(choose(&order, 1, &claims, &elsewhere), None);
    // The refused cores were not left claimed in this process.
    assert_eq!(claims[0].load(Ordering::Relaxed), 0b1010);
}

#[test]
fn pin_modes_parse() {
    assert_eq!(mode_of(None), PinMode::Place);
    assert_eq!(mode_of(Some("task")), PinMode::Task);
    assert_eq!(mode_of(Some("0")), PinMode::Off);
    assert_eq!(mode_of(Some("off")), PinMode::Off);
    assert_eq!(mode_of(Some("static")), PinMode::Static);
    assert_eq!(mode_of(Some("claim")), PinMode::Claim);
    assert_eq!(mode_of(Some("local")), PinMode::Local);
    assert!(PinMode::Task.per_task() && PinMode::Local.per_task());
    assert!(!PinMode::Static.per_task() && !PinMode::Off.per_task());
    assert_eq!(mode_of(Some("1")), PinMode::Place);
}

/// A hold pins the thread to one CPU — its slot's, when that core is
/// free; a second hold is free; release gives back the exact mask the
/// thread had before.
#[cfg(target_os = "linux")]
#[test]
fn hold_and_release_restore_the_thread_mask() {
    std::thread::spawn(|| {
        let Some(cpus) = read_cpus().filter(|c| c.len() > 1) else {
            return;
        };
        let order = order_of(&cpus);
        let before = get_mask().expect("mask");
        hold(&order, 1);
        let Some(cpu) = held() else {
            return; // every core claimed by a concurrent test's hold
        };
        let mut one = [0u64; sys::WORDS];
        one[cpu / 64] |= 1 << (cpu % 64);
        assert_eq!(get_mask(), Some(one));
        hold(&order, 2);
        assert_eq!(held(), Some(cpu));
        release();
        assert_eq!(held(), None);
        assert_eq!(get_mask(), Some(before));
        release();
        assert_eq!(get_mask(), Some(before));
    })
    .join()
    .unwrap();
}

#[test]
fn first_cpu_parses_lists() {
    assert_eq!(first_cpu("0-1\n"), Some(0));
    assert_eq!(first_cpu("4,36"), Some(4));
    assert_eq!(first_cpu("7"), Some(7));
    assert_eq!(first_cpu(""), None);
}
