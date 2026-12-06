//! `host.rs`'s unit tests: the arithmetic over hand-written CPU lists.

use super::*;

fn cpu(id: usize, core: usize, domain: usize, rank: u32, l3: u64, node: usize) -> Cpu {
    Cpu {
        id,
        core,
        domain,
        rank,
        l3,
        node,
    }
}

/// 4 domains of 2, 2, 4 and 4 cores, one thread a core, ranks differing by
/// domain, a 32 MiB L3 each, one node.
#[test]
fn four_domains_with_unequal_ranks() {
    let mut cpus = Vec::new();
    let sizes = [2usize, 2, 4, 4];
    let ranks = [241u32, 166, 211, 166];
    let mut id = 0;
    for (d, (&n, &r)) in sizes.iter().zip(&ranks).enumerate() {
        for _ in 0..n {
            cpus.push(cpu(id, id, d * 100, r, 32 << 20, 0));
            id += 1;
        }
    }
    let t = topology_of(&cpus).unwrap();
    assert_eq!(
        t,
        HostTopology {
            cpus: 12,
            cores: 12,
            smt: 1,
            domains: 4,
            domain_cores: (2, 4),
            l3_bytes: 32 << 20,
            nodes: 1,
            rank: (166, 241),
        }
    );
}

/// 2 cores of 2 threads (siblings `n` and `n + 2`): SMT 2.
#[test]
fn smt_part() {
    let cpus = [
        cpu(0, 0, 0, 0, 0, 0),
        cpu(1, 1, 0, 0, 0, 0),
        cpu(2, 0, 0, 0, 0, 0),
        cpu(3, 1, 0, 0, 0, 0),
    ];
    let t = topology_of(&cpus).unwrap();
    assert_eq!((t.cpus, t.cores, t.smt), (4, 2, 2));
    assert_eq!((t.domains, t.domain_cores), (1, (2, 2)));
}

/// One domain, L3 unread (0), no rank, two nodes.
#[test]
fn one_domain_unread_l3() {
    let cpus = [cpu(0, 0, 0, 0, 0, 0), cpu(1, 1, 0, 0, 0, 1)];
    let t = topology_of(&cpus).unwrap();
    assert_eq!(t.l3_bytes, 0);
    assert_eq!(t.rank, (0, 0));
    assert_eq!((t.domains, t.nodes), (1, 2));
}

/// A `taskset` subset counts only the cores it keeps; an empty list is none.
#[test]
fn subset_and_empty() {
    let cpus = [cpu(4, 0, 0, 0, 0, 0), cpu(5, 1, 0, 0, 0, 0)];
    assert_eq!(topology_of(&cpus).unwrap().cores, 2);
    assert_eq!(topology_of(&[]), None);
}

/// The reader on this host agrees with the arithmetic over its own list.
#[test]
fn reader_matches_the_arithmetic() {
    assert_eq!(host_topology(), read_cpus().and_then(|c| topology_of(&c)));
}
