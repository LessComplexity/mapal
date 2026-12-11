//! cpu-track `pin-cores`: the machine's CPU topology (read from sysfs once) and
//! the CPU a pool lane runs a core-lanes task on.
//!
//! **The default is ADR-0054's placement (`place.rs`):** each worker a home
//! core on the *ranked* order ([`ranked`]: the domain of the highest-ranked
//! cores first — `cpu_capacity`, then `acpi_cppc/highest_perf`, where a
//! preferred-core scheduler runs the host's spine), kept across tasks while
//! the pool is in use, claimed across processes with the per-core locks
//! below ([`lock_key`]). What follows describes the orders, the locks and the
//! `hold` they share, and the arms `MAPAL_PIN=task` (the per-task default
//! before ADR-0054), `local`, `static`, `claim` and `0`.
//!
//! A lane is an executor; which CPU it runs on is a placement decision the
//! runtime makes from physical properties it reads, never from a part name:
//! the CPUs the process may run on (`sched_getaffinity`, so `taskset` is
//! honoured), each CPU's physical core (`topology/thread_siblings_list`) and
//! its last-level cache domain (`cache/index3/shared_cpu_list`).
//!
//! **The order is cores first, domain by domain.** Lane `k`'s CPU is the
//! `k`-th entry of: the first logical CPU of every core of the first L3
//! domain, then of the next domain, …, then every core's second logical CPU in
//! the same order. So any `T ≤ cores` executors sit on `T` distinct cores — an
//! SMT sibling adds no FMA throughput to a tile that already reaches one
//! core's peak and halves the L2 each lane gets (mojo-gaps CPU matrix
//! multiply: 8–23 cores held two lanes unpinned; pinned one a core was 5–16 %
//! faster). The host is the pool's last lane (`threads - 1`) and takes the
//! order's first CPU; worker lane `ℓ` takes entry `ℓ + 1`.
//!
//! **Pinning is the task's placement, not the process's** (`pin-task`, the
//! `task` arm now; under the default only the host's hold remains). A
//! lane is pinned only while it runs a task the compiler registered as
//! compute-bound at one lane a physical core (`mapal_par_core_lanes`: the
//! backend's `core-lanes` width, `cores − 1` lanes and the host), and it gets
//! its own previous mask back when it leaves that task — runs other work,
//! parks, or (the host) returns from its wait. No other task, and never the
//! host outside such a task, is pinned: two Mapal processes on one machine (a
//! parallel test runner's binaries, two programs) otherwise pile onto the same
//! first CPUs of the order for their whole lives (the placement test's
//! emulated runs at `MAPAL_PAR=2`: every process's two lanes on CPUs 0–1, four
//! runs past 600 s; unpinned 255 s), and a library embedding `mapal-rt` would
//! have its calling thread pinned for life.
//!
//! **A hold takes the lane's slot of the order** (the host entry 0, worker `ℓ`
//! entry `ℓ + 1`), claimed in a process-wide map of cores (one bit a core: a
//! second pool's lane on a claimed slot takes the first free core; a slot past
//! the cores holds nothing). The slot, not the CPU the OS woke the lane on:
//! a panel task's adjacent slices (one panel's row blocks) go to adjacent
//! lanes, and the domain-major order keeps those in one L3 domain — nn4_2048
//! (32 lanes) read each layer's 32 panels into 37–38 (domain, panel) pairs on
//! the slots against 54 holding where the OS woke each lane, its four layers
//! 9.9 against 10.3 ms (`MAPAL_TRACE_SLICES`). The move to the slot costs a
//! migration (17–45 µs a thread, 32 at once: a probe; `place` in the trace).
//! The topology is read when the pool is made: read by the first hold, every
//! lane of that task waited on the sysfs read (~0.8 ms at 64 CPUs).
//!
//! **Across processes a hold takes a core no other process holds** (review
//! of `pin-task`): two programs whose core-lanes tasks run at once would
//! otherwise both hold the order's first cores for those tasks — the pile-up
//! this rung removes, narrowed to the tile tasks (a parallel test runner's
//! matmul programs). Each core has a lock file (`/dev/shm/mapal-core-<key>`,
//! `key` the core's first sibling, the same in every process); a hold takes
//! a non-blocking `flock` on it for its length, the slot's core first, else
//! the next free core of the order, else none (the lane runs unpinned). The
//! kernel drops a process's locks when it ends, a crash included.
//!
//! Keeping a worker's hold while it sleeps, so a network's next core-lanes
//! layer wakes it straight onto its CPU, measured null against giving it
//! back at the park (dev timing, 9 runs: mm2048 / nn2_2048 / nn4_2048 at 32
//! and 64 lanes, both signs within 2 %), so a hold ends with the lane's task.
//!
//! Arms (measurement): `MAPAL_PIN=0` (or `off`) pins nothing;
//! `MAPAL_PIN=local` holds as `task` does with this process's claims only
//! (no cross-process lock: the OFF arm of the paragraph above);
//! `MAPAL_PIN=static` is the step-4 behaviour — every worker pinned at spawn,
//! the global pool's creator (the host) pinned at pool creation, for life —
//! for an A/B only. `MAPAL_PIN=claim` (a candidate, not the default): the
//! static pins, each on a CPU this process claimed across processes — a
//! non-blocking `flock` on one lock file a CPU (`/dev/shm`, released by the
//! kernel when the process ends, a crash included), the lane's slot first,
//! else the next free CPU of the order, else none (the lane unpinned) — so
//! concurrent programs partition the CPUs instead of sharing the first ones.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// One logical CPU: its id, its physical core's key and its L3 domain's key
/// (the first CPU each sysfs list names), its performance rank and its
/// domain's L3 bytes (ADR-0054).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Cpu {
    pub(crate) id: usize,
    pub(crate) core: usize,
    pub(crate) domain: usize,
    /// ADR-0054: the core's performance rank — `cpu_capacity` (a hybrid
    /// part's performance / efficiency cores) in the high half, then
    /// `acpi_cppc/highest_perf` (the ranking a preferred-core scheduler moves
    /// a lone busy thread by: the 9970X's domain-0 cores 211–241, domains 1
    /// and 3 166); 0 where unread. Equal ranks: no preference.
    pub(crate) rank: u32,
    /// The bytes of its L3 domain's cache (`cache/index3/size`), 0 unread.
    pub(crate) l3: u64,
    /// Its memory node (`/sys/devices/system/node/node<N>/cpulist`; 0 on a
    /// part without node directories: one node).
    pub(crate) node: usize,
}

/// The CPUs in lane order (see the module doc), `cpus` as read.
pub(crate) fn lane_order(cpus: &[Cpu]) -> Vec<usize> {
    // Domains in order of their first CPU, cores in order of their first CPU
    // within a domain; a core's logical CPUs in id order.
    let mut domains: Vec<usize> = Vec::new();
    for cpu in cpus {
        if !domains.contains(&cpu.domain) {
            domains.push(cpu.domain);
        }
    }
    let mut cores: Vec<(usize, Vec<usize>)> = Vec::new();
    for &domain in &domains {
        // Cores in order of first appearance: the input's order (sysfs reads
        // CPUs by id, so by key; `ranked` puts them by rank).
        let mut keys: Vec<usize> = Vec::new();
        for c in cpus.iter().filter(|c| c.domain == domain) {
            if !keys.contains(&c.core) {
                keys.push(c.core);
            }
        }
        for core in keys {
            let mut ids: Vec<usize> = cpus
                .iter()
                .filter(|c| c.core == core && c.domain == domain)
                .map(|c| c.id)
                .collect();
            ids.sort_unstable();
            cores.push((core, ids));
        }
    }
    let depth = cores.iter().map(|(_, ids)| ids.len()).max().unwrap_or(0);
    let mut order = Vec::with_capacity(cpus.len());
    for round in 0..depth {
        for (_, ids) in &cores {
            if let Some(&id) = ids.get(round) {
                order.push(id);
            }
        }
    }
    order
}

/// A sysfs cache size ("32768K" → 33554432, "1M", "512").
pub(crate) fn size_bytes(text: &str) -> Option<u64> {
    let t = text.trim();
    let (num, mul) = match t.chars().last()? {
        'K' => (&t[..t.len() - 1], 1u64 << 10),
        'M' => (&t[..t.len() - 1], 1 << 20),
        'G' => (&t[..t.len() - 1], 1 << 30),
        _ => (t, 1),
    };
    num.trim().parse::<u64>().ok().map(|n| n * mul)
}

/// Every CPU a sysfs CPU list names ("0-3,32-35" → 0, 1, 2, 3, 32, …).
pub(crate) fn cpu_list(list: &str) -> Vec<usize> {
    let mut out = Vec::new();
    for part in list.trim().split(',').filter(|p| !p.trim().is_empty()) {
        let mut ends = part
            .trim()
            .splitn(2, '-')
            .map(|x| x.trim().parse::<usize>());
        match (ends.next(), ends.next()) {
            (Some(Ok(a)), None) => out.push(a),
            (Some(Ok(a)), Some(Ok(b))) if a <= b => out.extend(a..=b),
            _ => {}
        }
    }
    out
}

/// The first CPU a sysfs CPU list names ("0-1" → 0, "4,36" → 4).
pub(crate) fn first_cpu(list: &str) -> Option<usize> {
    list.trim()
        .split([',', '-'])
        .next()
        .and_then(|s| s.trim().parse().ok())
}

#[cfg(target_os = "linux")]
mod sys {
    unsafe extern "C" {
        pub(super) fn sched_getaffinity(pid: i32, size: usize, mask: *mut u64) -> i32;
        pub(super) fn sched_setaffinity(pid: i32, size: usize, mask: *const u64) -> i32;
        pub(super) fn flock(fd: i32, op: i32) -> i32;
    }
    pub(super) const WORDS: usize = 16; // 1024 CPUs
    pub(super) const LOCK_EX: i32 = 2;
    pub(super) const LOCK_NB: i32 = 4;
    pub(super) const LOCK_UN: i32 = 8;

    /// Where the cross-process lock files live: `/dev/shm` (memory, gone at
    /// reboot), else the temp directory.
    pub(super) fn lock_dir() -> std::path::PathBuf {
        let shm = std::path::Path::new("/dev/shm");
        if shm.is_dir() {
            shm.to_path_buf()
        } else {
            std::env::temp_dir()
        }
    }
}

/// The CPUs this process may run on, with their core and domain; `None` when
/// the topology is unreadable (then nothing is pinned).
#[cfg(target_os = "linux")]
pub(crate) fn read_cpus() -> Option<Vec<Cpu>> {
    let mut mask = [0u64; sys::WORDS];
    // SAFETY: `mask` is `WORDS` words, the size passed.
    let rc = unsafe { sys::sched_getaffinity(0, std::mem::size_of_val(&mask), mask.as_mut_ptr()) };
    if rc != 0 {
        return None;
    }
    // Each CPU's memory node, from the nodes' CPU lists (none listed: one
    // node).
    let mut nodes: Vec<(usize, usize)> = Vec::new();
    if let Ok(dir) = std::fs::read_dir("/sys/devices/system/node") {
        for entry in dir.flatten() {
            let name = entry.file_name();
            let Some(n) = name
                .to_str()
                .and_then(|s| s.strip_prefix("node"))
                .and_then(|s| s.parse::<usize>().ok())
            else {
                continue;
            };
            if let Ok(list) = std::fs::read_to_string(entry.path().join("cpulist")) {
                nodes.extend(cpu_list(&list).into_iter().map(|c| (c, n)));
            }
        }
    }
    let mut cpus: Vec<Cpu> = Vec::new();
    // On server platforms whose ACPI CPPC `highest_perf` goes through a PCC
    // firmware mailbox (1–6 ms per CPU across 64–384 CPUs), polling every CPU
    // stalls pool startup by 100–800 ms. Try RAM-backed `amd_pstate_highest_perf`
    // first, and stop polling `acpi_cppc/highest_perf` if a single read takes
    // longer than 250 µs (clearing any partial CPPC ranks so ordering stays
    // uniform).
    let mut probe_acpi_cppc = true;
    for id in 0..sys::WORDS * 64 {
        if mask[id / 64] & (1u64 << (id % 64)) == 0 {
            continue;
        }
        let base = format!("/sys/devices/system/cpu/cpu{id}");
        let read = |rel: &str| std::fs::read_to_string(format!("{base}/{rel}")).ok();
        let core = read("topology/thread_siblings_list")
            .as_deref()
            .and_then(first_cpu)?;
        // A part without an L3 (or a hidden one) is one domain.
        let domain = read("cache/index3/shared_cpu_list")
            .as_deref()
            .and_then(first_cpu)
            .unwrap_or(0);
        let num = |rel: &str| read(rel).and_then(|v| v.trim().parse::<u64>().ok());
        // Capacity first (a hybrid part's core types), then the CPPC
        // ranking within a capacity (x86 reports `cpu_capacity` 1024 on every
        // core of a uniform part; the ranking is `highest_perf`).
        let cap = num("cpu_capacity").unwrap_or(0).min(0xffff) as u32;
        let perf = if let Some(v) = num("cpufreq/amd_pstate_highest_perf") {
            v.min(0xffff) as u32
        } else if probe_acpi_cppc {
            let t0 = std::time::Instant::now();
            let v = num("acpi_cppc/highest_perf");
            if t0.elapsed() > std::time::Duration::from_micros(250) {
                probe_acpi_cppc = false;
                for prev in &mut cpus {
                    prev.rank &= 0xffff_0000;
                }
                0
            } else {
                v.unwrap_or(0).min(0xffff) as u32
            }
        } else {
            0
        };
        let rank = (cap << 16) | perf;
        let l3 = read("cache/index3/size")
            .as_deref()
            .and_then(size_bytes)
            .unwrap_or(0);
        let node = nodes.iter().find(|&&(c, _)| c == id).map_or(0, |&(_, n)| n);
        cpus.push(Cpu {
            id,
            core,
            domain,
            rank,
            l3,
            node,
        });
    }
    (!cpus.is_empty()).then_some(cpus)
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn read_cpus() -> Option<Vec<Cpu>> {
    None
}

/// How lanes are placed (`MAPAL_PIN`, read once).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PinMode {
    /// `MAPAL_PIN=0` / `off`: the OS places every thread.
    Off,
    /// `MAPAL_PIN=task` (the default before ADR-0054, an A/B arm now): a
    /// lane pinned while it runs a core-lanes task, on a core no other
    /// process's core-lanes task holds.
    Task,
    /// `MAPAL_PIN=local`: `Task` with this process's claims only (the OFF arm
    /// of the cross-process core locks: concurrent processes' core-lanes
    /// tasks share the order's first cores).
    Local,
    /// `MAPAL_PIN=static`: the step-4 arm, every lane pinned for life.
    Static,
    /// `MAPAL_PIN=claim`: pinned for life to CPUs claimed across processes.
    Claim,
    /// The default (ADR-0054, `place.rs`): each worker a home CPU on the
    /// ranked order, kept across tasks while the pool is active, claimed
    /// across processes; each task's lanes chosen from its descriptor.
    Place,
}

impl PinMode {
    /// Lanes pinned for life at pool creation (`static`, `claim`).
    pub(crate) fn for_life(self) -> bool {
        matches!(self, PinMode::Static | PinMode::Claim)
    }

    /// Lanes pinned only while they run a core-lanes task (`pin-task`).
    pub(crate) fn per_task(self) -> bool {
        matches!(self, PinMode::Task | PinMode::Local)
    }
}

pub(crate) fn mode_of(value: Option<&str>) -> PinMode {
    match value {
        Some("0" | "off") => PinMode::Off,
        Some("static") => PinMode::Static,
        Some("claim") => PinMode::Claim,
        Some("local") => PinMode::Local,
        Some("task") => PinMode::Task,
        _ => PinMode::Place,
    }
}

pub(crate) fn pin_mode() -> PinMode {
    static MODE: OnceLock<PinMode> = OnceLock::new();
    *MODE.get_or_init(|| mode_of(std::env::var("MAPAL_PIN").ok().as_deref()))
}

/// The lane order, how many of its entries are distinct cores (the first
/// round: entry `k < cores` is core `k`'s first CPU), each CPU's core
/// index (`core[cpu]`, `u32::MAX` off the mask) and each core's machine-wide
/// key (`keys[k]`: the first CPU its sysfs sibling list names — the same in
/// every process, whatever its mask); ADR-0054: each core's domain index
/// (`domain[k]`, domains numbered in order of first appearance), each
/// domain's L3 bytes (`l3[d]`) and how many memory nodes the CPUs span.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Order {
    pub(crate) cpus: Vec<usize>,
    pub(crate) cores: usize,
    pub(crate) core: Vec<u32>,
    pub(crate) keys: Vec<usize>,
    pub(crate) domain: Vec<u32>,
    pub(crate) l3: Vec<u64>,
    /// The memory nodes the process's CPUs span (0 in an empty order).
    pub(crate) nodes: usize,
}

impl Order {
    /// The domain index of CPU `cpu` (`None` off the mask).
    pub(crate) fn domain_of(&self, cpu: usize) -> Option<usize> {
        let k = *self.core.get(cpu)?;
        (k != u32::MAX).then(|| self.domain[k as usize] as usize)
    }
}

/// ADR-0054: the CPUs ranked — domains by their best core's rank (the domain
/// a preferred-core scheduler runs a lone busy thread in: the host's spine),
/// then by first CPU; within a domain, cores by rank, then by key (a hybrid
/// part's performance cores ahead of its efficiency cores). Equal ranks: the
/// input order, so [`lane_order`] of the result is today's order.
pub(crate) fn ranked(cpus: &[Cpu]) -> Vec<Cpu> {
    let best = |d: usize| {
        cpus.iter()
            .filter(|c| c.domain == d)
            .map(|c| c.rank)
            .max()
            .unwrap_or(0)
    };
    let first = |d: usize| cpus.iter().position(|c| c.domain == d).unwrap_or(0);
    let core_rank = |c: &Cpu| {
        cpus.iter()
            .filter(|o| o.core == c.core && o.domain == c.domain)
            .map(|o| o.rank)
            .max()
            .unwrap_or(0)
    };
    let mut v = cpus.to_vec();
    v.sort_by(|a, b| {
        best(b.domain)
            .cmp(&best(a.domain))
            .then(first(a.domain).cmp(&first(b.domain)))
            .then(core_rank(b).cmp(&core_rank(a)))
            .then(a.core.cmp(&b.core))
            .then(a.id.cmp(&b.id))
    });
    v
}

pub(crate) fn order_of(cpus: &[Cpu]) -> Order {
    let order = lane_order(cpus);
    let key = |id: usize| cpus.iter().find(|c| c.id == id).map(|c| (c.domain, c.core));
    let mut firsts: Vec<(usize, usize)> = Vec::new();
    for &id in &order {
        let k = key(id).expect("an order entry is a read CPU");
        if !firsts.contains(&k) {
            firsts.push(k);
        }
    }
    let mut core = vec![u32::MAX; cpus.iter().map(|c| c.id + 1).max().unwrap_or(0)];
    for c in cpus {
        let k = firsts.iter().position(|&f| f == (c.domain, c.core));
        core[c.id] = k.map_or(u32::MAX, |k| k as u32);
    }
    let mut domains: Vec<usize> = Vec::new();
    let domain = firsts
        .iter()
        .map(|&(d, _)| {
            if !domains.contains(&d) {
                domains.push(d);
            }
            domains.iter().position(|&x| x == d).unwrap_or(0) as u32
        })
        .collect();
    let l3 = domains
        .iter()
        .map(|&d| cpus.iter().find(|c| c.domain == d).map_or(0, |c| c.l3))
        .collect();
    let mut nodes: Vec<usize> = cpus.iter().map(|c| c.node).collect();
    nodes.sort_unstable();
    nodes.dedup();
    Order {
        cpus: order,
        cores: firsts.len(),
        core,
        keys: firsts.iter().map(|&(_, core)| core).collect(),
        domain,
        l3,
        nodes: nodes.len(),
    }
}

/// Cached `read_cpus()` so `machine_order()` and `place_order()` share one
/// sysfs scan instead of scanning every CPU twice during pool initialization.
fn cached_cpus() -> Option<&'static [Cpu]> {
    static CPUS: OnceLock<Option<Vec<Cpu>>> = OnceLock::new();
    CPUS.get_or_init(read_cpus).as_deref()
}

/// The lane order of this machine, read once; empty = do not pin (unreadable
/// topology, a single CPU, or the `MAPAL_PIN=0` arm).
pub(crate) fn machine_order() -> &'static Order {
    static ORDER: OnceLock<Order> = OnceLock::new();
    ORDER.get_or_init(|| {
        if pin_mode() == PinMode::Off {
            return Order::default();
        }
        match cached_cpus() {
            Some(cpus) if cpus.len() > 1 => order_of(cpus),
            _ => Order::default(),
        }
    })
}

/// ADR-0054: the ranked lane order of this machine ([`ranked`]), read once;
/// empty = do not place (unreadable topology, a single CPU, `MAPAL_PIN=0`).
pub(crate) fn place_order() -> &'static Order {
    static ORDER: OnceLock<Order> = OnceLock::new();
    ORDER.get_or_init(|| {
        if pin_mode() == PinMode::Off {
            return Order::default();
        }
        // `MAPAL_PLACE_ANCHOR=first` (an arm): unranked, CPU 0's domain first.
        let unranked = std::env::var("MAPAL_PLACE_ANCHOR").is_ok_and(|v| v == "first");
        match cached_cpus() {
            Some(cpus) if cpus.len() > 1 && unranked => order_of(cpus),
            Some(cpus) if cpus.len() > 1 => order_of(&ranked(cpus)),
            _ => Order::default(),
        }
    })
}

/// The order a hold reads: the ranked one under the default (the host's
/// slot 0 is the ranked order's first core), the CPU-0-first one on the arms.
pub(crate) fn hold_order() -> &'static Order {
    match pin_mode() {
        PinMode::Place => place_order(),
        _ => machine_order(),
    }
}

/// The order's slot of lane `lane` of a `threads`-lane pool: the host
/// (`threads - 1`) is slot 0, worker `ℓ` slot `ℓ + 1`.
fn slot_of(lane: usize, threads: usize) -> usize {
    if lane + 1 == threads { 0 } else { lane + 1 }
}

/// The CPU lane `lane` of a `threads`-lane pool runs on for life
/// (`MAPAL_PIN=static`); more lanes than CPUs wrap.
pub(crate) fn cpu_of(order: &Order, lane: usize, threads: usize) -> Option<usize> {
    if order.cpus.is_empty() {
        return None;
    }
    Some(order.cpus[slot_of(lane, threads) % order.cpus.len()])
}

/// `MAPAL_PIN=claim`: the CPU slot `slot` of the order pins to for life — the
/// first entry from `slot` on (wrapping) whose lock file this process could
/// lock (`flock(LOCK_EX | LOCK_NB)` on `/dev/shm/mapal-cpu-<id>.lock`); its
/// file stays open, so its lock is held, until the process ends.
#[cfg(target_os = "linux")]
pub(crate) fn claim_cpu(order: &Order, slot: usize) -> Option<usize> {
    use std::os::fd::AsRawFd;
    static HELD_FILES: std::sync::Mutex<Vec<std::fs::File>> = std::sync::Mutex::new(Vec::new());
    let n = order.cpus.len();
    let dir = sys::lock_dir();
    (0..n).map(|i| order.cpus[(slot + i) % n]).find(|&cpu| {
        let Ok(file) = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(dir.join(format!("mapal-cpu-{cpu}.lock")))
        else {
            return false;
        };
        // SAFETY: a live file descriptor; `flock` takes it and an op.
        let ok = unsafe { sys::flock(file.as_raw_fd(), sys::LOCK_EX | sys::LOCK_NB) } == 0;
        if ok {
            HELD_FILES
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(file);
        }
        ok
    })
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn claim_cpu(_order: &Order, _slot: usize) -> Option<usize> {
    None
}

/// The CPU lane `lane` of a `threads`-lane pool is pinned to for life on a
/// `for_life` mode: its order slot (`static`) or its claimed CPU (`claim`).
pub(crate) fn life_cpu(order: &Order, lane: usize, threads: usize) -> Option<usize> {
    match pin_mode() {
        PinMode::Static => cpu_of(order, lane, threads),
        PinMode::Claim if !order.cpus.is_empty() => claim_cpu(order, slot_of(lane, threads)),
        _ => None,
    }
}

/// The cores a core-lanes hold has claimed in this process, one bit a core
/// index of the order (`claim`).
pub(crate) type Claims = [AtomicU64; 16];

static CLAIMS: Claims = [const { AtomicU64::new(0) }; 16];

fn claim(claims: &Claims, k: usize) -> bool {
    let bit = 1u64 << (k % 64);
    claims
        .get(k / 64)
        .is_some_and(|w| w.fetch_or(bit, Ordering::AcqRel) & bit == 0)
}

fn unclaim(claims: &Claims, k: usize) {
    if let Some(w) = claims.get(k / 64) {
        w.fetch_and(!(1u64 << (k % 64)), Ordering::AcqRel);
    }
}

/// The CPU (and its core index) a lane whose slot is `cpu` holds for a
/// core-lanes task: `cpu` itself when its core is free, else the first free
/// core's first CPU in the order; none when every core is taken (that lane
/// runs where the OS puts it). Free: unclaimed in this process and `free(k)`
/// — no other process holds it (`lock_core`, taken while this process's
/// claim is held, so one thread at a time touches a core's lock). The
/// returned core is claimed (and `free` has taken it).
pub(crate) fn choose(
    order: &Order,
    cpu: usize,
    claims: &Claims,
    free: &dyn Fn(usize) -> bool,
) -> Option<(usize, usize)> {
    let take = |k: usize| {
        if !claim(claims, k) {
            return false;
        }
        let ok = free(k);
        if !ok {
            unclaim(claims, k);
        }
        ok
    };
    if let Some(&k) = order.core.get(cpu)
        && k != u32::MAX
        && take(k as usize)
    {
        return Some((cpu, k as usize));
    }
    (0..order.cores)
        .find(|&k| take(k))
        .map(|k| (order.cpus[k], k))
}

/// The open lock file of each core key (`-2` not opened yet, `-1` none: the
/// file cannot be opened, so the core is taken unlocked), and how many of
/// this process's holds take it (a core's two siblings, the host's hold and
/// a home: one `flock`).
#[cfg(target_os = "linux")]
struct CoreLocks {
    fds: Box<[std::sync::atomic::AtomicI32]>,
    refs: std::sync::Mutex<Vec<u32>>,
}

#[cfg(target_os = "linux")]
fn core_locks() -> &'static CoreLocks {
    use std::sync::atomic::AtomicI32;
    static LOCKS: OnceLock<CoreLocks> = OnceLock::new();
    LOCKS.get_or_init(|| CoreLocks {
        fds: (0..sys::WORDS * 64).map(|_| AtomicI32::new(-2)).collect(),
        refs: std::sync::Mutex::new(vec![0; sys::WORDS * 64]),
    })
}

/// `pin-task` / ADR-0054: take the core whose machine-wide key is `key`
/// across processes — a non-blocking `flock` on its lock file
/// (`mapal-core-<key>.lock` in `/dev/shm`, opened once a process and kept
/// open; the kernel drops the lock with the process, a crash included); a
/// core this process holds already is taken again (one more reference).
/// False only when another process holds it: a file that cannot be opened or
/// locked for another reason leaves the core to this process.
#[cfg(target_os = "linux")]
pub(crate) fn lock_key(key: usize) -> bool {
    use std::os::fd::IntoRawFd;
    let locks = core_locks();
    let Some(slot) = locks.fds.get(key) else {
        return true;
    };
    let mut refs = locks.refs.lock().unwrap_or_else(|e| e.into_inner());
    if refs[key] > 0 {
        refs[key] += 1;
        return true;
    }
    let mut fd = slot.load(Ordering::Acquire);
    if fd == -2 {
        let path = sys::lock_dir().join(format!("mapal-core-{key}.lock"));
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            // Another user's file: a read-only descriptor locks as well.
            .or_else(|_| std::fs::File::open(&path));
        fd = file.map_or(-1, IntoRawFd::into_raw_fd);
        slot.store(fd, Ordering::Release);
    }
    let ok = fd < 0 || {
        // SAFETY: a descriptor this process opened and never closes.
        let rc = unsafe { sys::flock(fd, sys::LOCK_EX | sys::LOCK_NB) };
        rc == 0 || std::io::Error::last_os_error().kind() != std::io::ErrorKind::WouldBlock
    };
    if ok {
        refs[key] = 1;
    }
    ok
}

/// Give one reference to core `key` back; the last one unlocks it for other
/// processes.
#[cfg(target_os = "linux")]
pub(crate) fn unlock_key(key: usize) {
    let locks = core_locks();
    let mut refs = locks.refs.lock().unwrap_or_else(|e| e.into_inner());
    let Some(r) = refs.get_mut(key).filter(|r| **r > 0) else {
        return;
    };
    *r -= 1;
    if *r == 0 {
        let fd = locks.fds[key].load(Ordering::Acquire);
        if fd >= 0 {
            // SAFETY: a descriptor this process opened and never closes.
            let _ = unsafe { sys::flock(fd, sys::LOCK_UN) };
        }
    }
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn lock_key(_key: usize) -> bool {
    true
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn unlock_key(_key: usize) {}

/// `pin-task`: take core `k` of `order` across processes ([`lock_key`]).
#[cfg(target_os = "linux")]
fn lock_core(order: &Order, k: usize) -> bool {
    order.keys.get(k).is_none_or(|&key| lock_key(key))
}

/// Give core `k` of `order` back ([`unlock_key`]).
#[cfg(target_os = "linux")]
fn unlock_core(order: &Order, k: usize) {
    if let Some(&key) = order.keys.get(k) {
        unlock_key(key);
    }
}

#[cfg(target_os = "linux")]
fn get_mask() -> Option<[u64; sys::WORDS]> {
    let mut mask = [0u64; sys::WORDS];
    // SAFETY: `mask` is `WORDS` words, the size passed; pid 0 = this thread.
    let rc = unsafe { sys::sched_getaffinity(0, std::mem::size_of_val(&mask), mask.as_mut_ptr()) };
    (rc == 0).then_some(mask)
}

#[cfg(target_os = "linux")]
fn set_mask(mask: &[u64; sys::WORDS]) -> bool {
    // SAFETY: `mask` is `WORDS` words, the size passed; pid 0 = this thread.
    unsafe { sys::sched_setaffinity(0, std::mem::size_of_val(mask), mask.as_ptr()) == 0 }
}

/// Pin the calling thread to `cpu` for life (`MAPAL_PIN=static`). A refusal (a
/// CPU taken away since the read) leaves the thread where the OS put it.
#[cfg(target_os = "linux")]
pub(crate) fn pin_current(cpu: usize) {
    if cpu >= sys::WORDS * 64 {
        return;
    }
    let mut mask = [0u64; sys::WORDS];
    mask[cpu / 64] |= 1u64 << (cpu % 64);
    let _ = set_mask(&mask);
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn pin_current(_cpu: usize) {}

/// The CPU a core-lanes task holds a thread on, its claimed core and the
/// mask the thread had before (restored on release).
#[cfg(target_os = "linux")]
struct Held(std::cell::Cell<Option<(usize, usize, [u64; sys::WORDS])>>);

#[cfg(target_os = "linux")]
impl Drop for Held {
    /// A thread that ends holding (a host thread unwound out of its wait)
    /// gives its core back to the process's other lanes.
    fn drop(&mut self) {
        if let Some((_, k, _)) = self.0.take() {
            unlock_core(hold_order(), k);
            unclaim(&CLAIMS, k);
        }
    }
}

#[cfg(target_os = "linux")]
thread_local! {
    static HELD: Held = const { Held(std::cell::Cell::new(None)) };
}

/// Hold the calling thread — slot `slot` of the order — on a core while it
/// runs a core-lanes task: the slot's CPU when its core is free (`choose`:
/// unclaimed in this process and, unless `MAPAL_PIN=local`, held by no other
/// process's core-lanes task — two programs' tile tasks running at once take
/// disjoint cores instead of both the order's first), none past the cores.
/// Already held: nothing (a pinned lane cannot have moved; it takes the
/// task's next piece with no syscall).
#[cfg(target_os = "linux")]
pub(crate) fn hold(order: &Order, slot: usize) {
    if held().is_some() {
        return;
    }
    let shared = pin_mode() != PinMode::Local;
    let free = |k: usize| !shared || lock_core(order, k);
    let Some((at, k)) = (slot < order.cores)
        .then(|| order.cpus.get(slot).copied())
        .flatten()
        .and_then(|cpu| choose(order, cpu, &CLAIMS, &free))
    else {
        return;
    };
    let give_back = || {
        unlock_core(order, k);
        unclaim(&CLAIMS, k);
    };
    let Some(saved) = get_mask().filter(|_| at < sys::WORDS * 64) else {
        give_back();
        return;
    };
    let mut mask = [0u64; sys::WORDS];
    mask[at / 64] |= 1u64 << (at % 64);
    if set_mask(&mask) {
        HELD.with(|h| h.0.set(Some((at, k, saved))));
    } else {
        give_back();
    }
}

/// Give the calling thread its own mask back, and its core to the process's
/// other lanes, if a core-lanes task holds it.
#[cfg(target_os = "linux")]
pub(crate) fn release() {
    if let Some((_, k, saved)) = HELD.with(|h| h.0.take()) {
        // A mask the kernel refuses now (its CPUs all gone from the cpuset
        // since the hold): every CPU, which it narrows to the thread's
        // allowed set — never left on the held CPU.
        if !set_mask(&saved) {
            let _ = set_mask(&[u64::MAX; sys::WORDS]);
        }
        unlock_core(hold_order(), k);
        unclaim(&CLAIMS, k);
    }
}

/// The CPU a core-lanes task holds the calling thread on (the slice tracer).
#[cfg(target_os = "linux")]
pub(crate) fn held() -> Option<usize> {
    HELD.with(|h| h.0.get()).map(|(cpu, ..)| cpu)
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn hold(_order: &Order, _slot: usize) {}

#[cfg(not(target_os = "linux"))]
pub(crate) fn release() {}

#[cfg(not(target_os = "linux"))]
pub(crate) fn held() -> Option<usize> {
    None
}

/// `pin-task`: place the calling thread — a lane of a `threads`-lane pool —
/// for the task it is about to run at top level: held on its core when the
/// task is registered core-lanes (a one-lane pool pins nothing), else given
/// its own mask back. Inside another task (a nested run) the outer task's
/// placement stands. ADR-0054 (the default): the host only — held on the
/// ranked order's first core for a core-lanes task, never otherwise; a
/// worker runs on its home (`place.rs`).
pub(crate) fn place(threads: usize, core_lanes: bool, nested: bool) {
    let mode = pin_mode();
    if nested || !(mode.per_task() || mode == PinMode::Place) {
        return;
    }
    let worker = crate::sched::WORKER_LANE.with(|l| l.get());
    if mode == PinMode::Place && worker.is_some() {
        return;
    }
    if core_lanes && threads > 1 {
        // The calling thread's slot: a worker's lane + 1, the host 0.
        let slot = worker.map_or(0, |l| l + 1);
        hold(hold_order(), slot);
    } else {
        release();
    }
}

/// `pin-task`: the lane leaves its task — a worker parks, or the host's wait
/// returns: its hold (if a core-lanes slice took one) is given back. Under
/// the default only the host holds (a worker keeps its home, `place.rs`).
pub(crate) fn leave(nested: bool) {
    if !nested && (pin_mode().per_task() || pin_mode() == PinMode::Place) {
        release();
    }
}

/// ADR-0054: the calling thread's affinity mask, as CPU ids.
#[cfg(target_os = "linux")]
pub(crate) fn mask_cpus() -> Vec<usize> {
    get_mask().map_or_else(Vec::new, |m| {
        (0..sys::WORDS * 64)
            .filter(|&c| m[c / 64] & (1u64 << (c % 64)) != 0)
            .collect()
    })
}

/// ADR-0054: mask the calling thread to `cpus` (false: refused).
#[cfg(target_os = "linux")]
pub(crate) fn set_cpus(cpus: &[usize]) -> bool {
    let mut mask = [0u64; sys::WORDS];
    for &c in cpus.iter().filter(|&&c| c < sys::WORDS * 64) {
        mask[c / 64] |= 1u64 << (c % 64);
    }
    mask != [0u64; sys::WORDS] && set_mask(&mask)
}

/// The CPU the calling thread runs on.
#[cfg(target_os = "linux")]
pub(crate) fn current_cpu() -> Option<usize> {
    unsafe extern "C" {
        fn sched_getcpu() -> i32;
    }
    // SAFETY: glibc's `sched_getcpu` takes nothing (vDSO / `rdpid`).
    usize::try_from(unsafe { sched_getcpu() }).ok()
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn mask_cpus() -> Vec<usize> {
    Vec::new()
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn set_cpus(_cpus: &[usize]) -> bool {
    false
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn current_cpu() -> Option<usize> {
    None
}

#[cfg(test)]
#[path = "topo_tests.rs"]
mod tests;
