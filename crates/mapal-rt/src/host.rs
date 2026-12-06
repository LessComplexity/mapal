//! **ADR-0055 D5.1: the host topology, one reader.** The topology the runtime
//! reads for placement (ADR-0054, `topo.rs`) as the numbers a machine
//! translation takes: the compiler's CPU machine and the runtime's placement
//! see one description of the part, read once, never twice by two readers.

use crate::topo::{Cpu, read_cpus};

/// The topology of the CPUs this process may run on. A count is of what the
/// process can use (`sched_getaffinity`), not of what the part has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostTopology {
    /// Logical CPUs the process may run on.
    pub cpus: u64,
    /// The physical cores they sit on.
    pub cores: u64,
    /// The most logical CPUs one core holds.
    pub smt: u64,
    /// L3 domains (CPUs with no L3 domain of their own form one).
    pub domains: u64,
    /// The fewest and the most cores one domain holds.
    pub domain_cores: (u64, u64),
    /// One domain's L3 in bytes (the largest read; 0: unread).
    pub l3_bytes: u64,
    /// Memory nodes.
    pub nodes: u64,
    /// The lowest and the highest core rank (`topo::Cpu::rank`; 0: unread).
    pub rank: (u32, u32),
}

/// The distinct values of `key` over `cpus`, in first-seen order.
fn distinct<K: PartialEq + Copy>(cpus: &[Cpu], key: impl Fn(&Cpu) -> K) -> Vec<K> {
    let mut seen: Vec<K> = Vec::new();
    for c in cpus {
        let k = key(c);
        if !seen.contains(&k) {
            seen.push(k);
        }
    }
    seen
}

/// The topology of a CPU list: pure arithmetic over what `topo` read. `None`
/// for an empty list.
pub(crate) fn topology_of(cpus: &[Cpu]) -> Option<HostTopology> {
    if cpus.is_empty() {
        return None;
    }
    // A core is named by its key within its domain's namespace: sysfs keys a
    // core by its first sibling, so one key is one core.
    let cores = distinct(cpus, |c| c.core);
    let domains = distinct(cpus, |c| c.domain);
    let in_domain: Vec<u64> = domains
        .iter()
        .map(|&d| {
            let of: Vec<&Cpu> = cpus.iter().filter(|c| c.domain == d).collect();
            let mut keys: Vec<usize> = Vec::new();
            for c in of {
                if !keys.contains(&c.core) {
                    keys.push(c.core);
                }
            }
            keys.len() as u64
        })
        .collect();
    let smt = cores
        .iter()
        .map(|&k| cpus.iter().filter(|c| c.core == k).count() as u64)
        .max()
        .unwrap_or(1);
    Some(HostTopology {
        cpus: cpus.len() as u64,
        cores: cores.len() as u64,
        smt,
        domains: domains.len() as u64,
        domain_cores: (
            in_domain.iter().copied().min().unwrap_or(0),
            in_domain.iter().copied().max().unwrap_or(0),
        ),
        l3_bytes: cpus.iter().map(|c| c.l3).max().unwrap_or(0),
        nodes: distinct(cpus, |c| c.node).len() as u64,
        rank: (
            cpus.iter().map(|c| c.rank).min().unwrap_or(0),
            cpus.iter().map(|c| c.rank).max().unwrap_or(0),
        ),
    })
}

/// The host's topology, read from `topo::read_cpus()`; `None` where that is
/// `None` (no sysfs, a non-Linux host).
pub fn host_topology() -> Option<HostTopology> {
    topology_of(&read_cpus()?)
}

#[cfg(test)]
#[path = "host_tests.rs"]
mod tests;
