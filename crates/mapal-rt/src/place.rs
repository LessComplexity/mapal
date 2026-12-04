//! ADR-0054 — per-task CPU placement, the default (`MAPAL_PIN` unset).
//!
//! The fact it rests on (`benches/results/evidence/local-rtx-5080/per-task-placement.md`
//! §1): a task's time is set by whether its lanes run in the L3 domain that
//! holds its bytes, by whether each lane of a task wider than a domain has a
//! CPU of its own when it is woken, and — for a bandwidth-bound task larger
//! than one domain's L3 — by how many domains' fabric links it reads through.
//!
//! **Homes.** When the pool is made, each worker lane gets a home CPU: lane
//! `ℓ` the next accepted entry of the *ranked* order ([`topo::ranked`]: the
//! domain holding the highest-ranked cores first — where a preferred-core
//! scheduler runs the host's spine — cores first, domain by domain), entry 0
//! left to the host. A CPU is skipped when another process holds its core
//! (the per-core `flock` of `pin-task`) or other work keeps it busy (the load
//! view, `load.rs`). The worker masks itself to its home as it starts — before
//! any task, so no task pays the move — and keeps it across parks while the
//! pool is in use: a woken lane is already on its own CPU (no stacking), and a
//! narrow task's lanes, the lanes 0.. of the order, are the anchor domain's
//! cores (its producers' too: the same lanes). A lane parked [`GRACE`] gives
//! its core's lock back (other processes may take it; its mask stays, which
//! costs nothing asleep) and takes it again at its next task.
//!
//! **Per task** (`mapal_par_place`: the task's serial ns at one lane, its
//! bytes, whether it is compute-bound): its lanes are the prefix of the order
//! (the anchor domain first) unless it is bandwidth-bound and its bytes exceed
//! the anchor domain's L3 — then lanes interleaved over the domains (every
//! domain's link). A lane whose home is lost (another process took the core
//! while it slept, or the core turned busy) moves to a new one only for a task
//! whose share pays two moves ([`pays_move`]: a migration as this pool
//! measured it — its workers' own moves onto their homes, [`migrate_ns`]; the
//! `pin-task` probe's 45 µs where none moved); for a shorter task it runs on
//! the process's mask.
//!
//! **The host** is never pinned outside a task: it runs where the scheduler
//! puts it (the ranked domain), held only for a core-lanes task (`topo::hold`,
//! as before). The frame's first touch ([`first_touch`]) runs in the anchor
//! domain — the runtime's own task, its mask restored after — on a part whose
//! process spans one memory node ([`touch_cpus`]).
//!
//! Arms (measurement): `MAPAL_PIN=task` the per-task default before this,
//! `0` / `local` / `static` / `claim` as before; `MAPAL_PLACE_SPREAD=0` no
//! spread, `MAPAL_PLACE_TOUCH=0` the first touch where it is called,
//! `MAPAL_PLACE_LOAD=0` no load view, `MAPAL_PLACE_ANCHOR=first` the order
//! unranked (CPU 0's domain first).

use super::*;
use crate::topo::{self, Order};

/// A task's descriptor (`mapal_par_place`, `mapal_par_core_lanes`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Desc {
    /// Serial nanoseconds at one lane's rates (the backend's roofline); 0
    /// unknown.
    pub(crate) ns: u64,
    /// The bytes it reads and writes (the roofline's bytes); 0 unknown.
    pub(crate) bytes: u64,
    /// [`COMPUTE`] | [`CORE`].
    pub(crate) flags: u32,
}

/// Compute-bound at one lane (its flops at the lane's FMA rate past its bytes
/// at the lane's stream rate).
pub(crate) const COMPUTE: u32 = 1;
/// One lane a physical core (`core-lanes`).
pub(crate) const CORE: u32 = 2;

/// A thread migration where this machine measured none (no worker moved
/// onto its home): the upper end of the `pin-task` probe's 17–45 µs (32
/// threads at once, 9970X). The rule reads [`migrate_ns`]: the pool's own.
pub(crate) const MIGRATE_NS: u64 = 45_000;

/// The migration cost a pool measured: the 90th percentile of its workers'
/// moves onto their homes as they started (`samples`, ns, 0 = that worker
/// did not move) — each the `sched_setaffinity` that took the thread off
/// its CPU, which returns once it runs inside the new mask, all at once as
/// a lost home's lanes move. [`MIGRATE_NS`] when none moved.
pub(crate) fn migrate_ns(samples: &[u64]) -> u64 {
    let mut v: Vec<u64> = samples.iter().copied().filter(|&s| s > 0).collect();
    if v.is_empty() {
        return MIGRATE_NS;
    }
    v.sort_unstable();
    v[(v.len() * 9).div_ceil(10) - 1]
}

/// How long a parked lane keeps its core's lock: a re-take after it costs one
/// `flock` (no move: the mask stayed), so 20 ms bounds the lock traffic of a
/// pool woken now and then at well under 0.1 %, and frees an idle process's
/// cores for others within a frame.
pub(crate) const GRACE: std::time::Duration = std::time::Duration::from_millis(20);

/// Whether a task of `desc` on `lanes` lanes pays a lane's move: its share
/// is at least two migrations of `migrate` ns each (unknown time: no).
pub(crate) fn pays_move(desc: Desc, lanes: usize, migrate: u64) -> bool {
    desc.ns / lanes.max(1) as u64 >= 2 * migrate
}

/// The home CPU of each of `workers` worker lanes: the order's entries from
/// 1 on (entry 0 is the host's), skipping a CPU `busy` names and a core
/// `free` refuses (another process holds it; asked once a core, a sibling of
/// an accepted core accepted with it — `free` is called again, a reference).
/// `None` past the accepted entries (the lane runs on the process's mask).
pub(crate) fn assign(
    order: &Order,
    workers: usize,
    free: &mut dyn FnMut(usize) -> bool,
    busy: &dyn Fn(usize) -> bool,
) -> Vec<Option<usize>> {
    let mut refused = vec![false; order.cores];
    let mut homes = Vec::with_capacity(workers);
    for &cpu in order.cpus.iter().skip(1) {
        if homes.len() == workers {
            break;
        }
        let Some(&k) = order.core.get(cpu) else {
            continue;
        };
        let k = k as usize;
        if k >= order.cores || refused[k] || busy(cpu) {
            continue;
        }
        if free(k) {
            homes.push(Some(cpu));
        } else {
            refused[k] = true;
        }
    }
    homes.resize(workers, None);
    homes
}

/// The worker lanes interleaved over their homes' domains — every domain's
/// first lane, then every domain's second, … (lanes without a home last) —
/// and the host lane (`workers`) after them.
pub(crate) fn spread_perm(order: &Order, homes: &[Option<usize>]) -> Vec<usize> {
    let domains = order.l3.len().max(1);
    let mut by: Vec<Vec<usize>> = vec![Vec::new(); domains];
    let mut none = Vec::new();
    for (lane, home) in homes.iter().enumerate() {
        match home.and_then(|c| order.domain_of(c)) {
            Some(d) => by[d.min(domains - 1)].push(lane),
            None => none.push(lane),
        }
    }
    let depth = by.iter().map(Vec::len).max().unwrap_or(0);
    let mut perm = Vec::with_capacity(homes.len() + 1);
    for r in 0..depth {
        perm.extend(by.iter().filter_map(|v| v.get(r).copied()));
    }
    perm.extend(none);
    perm.push(homes.len());
    perm
}

/// Whether a task of `desc` at `width` lanes (0 = the whole pool) of a
/// `threads`-lane pool spreads over the domains: bandwidth-bound, its bytes
/// past the anchor domain's L3, narrower than the pool, on a part with more
/// than one domain (`MAPAL_PLACE_SPREAD=0`: never; `=force`: whatever its
/// bytes, a test's arm).
pub(crate) fn spreads(desc: Desc, width: usize, threads: usize, order: &Order) -> bool {
    let anchor_l3 = order.l3.first().copied().unwrap_or(0);
    // `MAPAL_PLACE_SPREAD=force` (tests): every other condition, not the bytes.
    let bytes = match arm_value("MAPAL_PLACE_SPREAD") {
        Some("0") => return false,
        Some("force") => true,
        _ => desc.bytes > 0 && anchor_l3 > 0 && desc.bytes > anchor_l3,
    };
    desc.flags & COMPUTE == 0 && bytes && width >= 2 && width < threads && order.l3.len() > 1
}

/// An arm's switch: on unless its variable is `0`.
pub(crate) fn arm(name: &str) -> bool {
    std::env::var(name).map_or(true, |v| v != "0")
}

/// One pool's placement: each worker's home and lock, the spread order.
pub(crate) struct PlaceState {
    /// Each worker's home CPU + 1 (0: none).
    homes: Box<[AtomicUsize]>,
    /// Whether the worker holds its home core's lock now.
    locked: Box<[std::sync::atomic::AtomicBool]>,
    /// Whether the worker runs on the process's mask (no home, or a task too
    /// short to move it back).
    floating: Box<[std::sync::atomic::AtomicBool]>,
    /// The worker's thread CPU ns at its last park (the load view's own time).
    cputime: Box<[AtomicU64]>,
    /// The ns the worker's move onto its home took as it started (0: it did
    /// not move) — the samples of [`migrate_ns`].
    moved: Box<[AtomicU64]>,
    /// [`spread_perm`] and each lane's position in it.
    pub(crate) perm: Box<[usize]>,
    pub(crate) rank: Box<[u32]>,
    /// The process's mask (a floating lane's).
    process: Vec<usize>,
}

impl PlaceState {
    /// The placement of a pool of `workers` workers: homes claimed now (by
    /// the calling thread; the locks are the process's). `None`: nothing to
    /// place (not the default mode, one lane, or no topology).
    pub(crate) fn new(workers: usize) -> Option<Self> {
        if topo::pin_mode() != topo::PinMode::Place || workers == 0 {
            return None;
        }
        let order = topo::place_order();
        if order.cpus.is_empty() {
            return None;
        }
        crate::load::start();
        let homes = assign(
            order,
            workers,
            &mut |k| order.keys.get(k).is_none_or(|&key| topo::lock_key(key)),
            &|cpu| crate::load::busy(cpu),
        );
        let perm = spread_perm(order, &homes);
        let mut rank = vec![0u32; perm.len()];
        for (i, &lane) in perm.iter().enumerate() {
            rank[lane] = i as u32;
        }
        let flag = |v: bool| std::sync::atomic::AtomicBool::new(v);
        Some(Self {
            homes: homes
                .iter()
                .map(|h| AtomicUsize::new(h.map_or(0, |c| c + 1)))
                .collect(),
            locked: homes.iter().map(|h| flag(h.is_some())).collect(),
            floating: homes.iter().map(|h| flag(h.is_none())).collect(),
            cputime: homes.iter().map(|_| AtomicU64::new(0)).collect(),
            moved: homes.iter().map(|_| AtomicU64::new(0)).collect(),
            perm: perm.into(),
            rank: rank.into(),
            process: topo::mask_cpus(),
        })
    }

    fn home(&self, lane: usize) -> Option<usize> {
        self.homes.get(lane)?.load(Ordering::Relaxed).checked_sub(1)
    }

    /// The worker starts: onto its home, before any task. A move off the
    /// CPU it started on is timed: this machine's migration cost
    /// ([`Self::migrate`]; `MAPAL_TRACE_SLICES`: `trace move`).
    pub(crate) fn start(&self, lane: usize) {
        if let Some(cpu) = self.home(lane) {
            let mask = core_cpus(cpu);
            let off = topo::current_cpu().is_some_and(|c| !mask.contains(&c));
            let t = std::time::Instant::now();
            if !topo::set_cpus(&mask) {
                self.give_up(lane, cpu);
                self.floating[lane].store(true, Ordering::Relaxed);
            } else if off {
                let ns = t.elapsed().as_nanos().clamp(1, u128::from(u64::MAX)) as u64;
                self.moved[lane].store(ns, Ordering::Relaxed);
                if crate::trace::on() {
                    crate::trace::moved(lane, ns);
                }
            }
        }
        self.cputime[lane].store(thread_cpu_ns(), Ordering::Relaxed);
    }

    /// This pool's migration cost ([`migrate_ns`] of its workers' start
    /// moves).
    pub(crate) fn migrate(&self) -> u64 {
        let samples: Vec<u64> = self
            .moved
            .iter()
            .map(|m| m.load(Ordering::Relaxed))
            .collect();
        migrate_ns(&samples)
    }

    fn key(cpu: usize) -> Option<usize> {
        let order = topo::place_order();
        let k = *order.core.get(cpu)?;
        order.keys.get(k as usize).copied()
    }

    /// Let `lane`'s home `cpu` go (its lock, if held): another process holds
    /// the core, or other work keeps the CPU busy.
    fn give_up(&self, lane: usize, cpu: usize) {
        if self.locked[lane].swap(false, Ordering::AcqRel)
            && let Some(key) = Self::key(cpu)
        {
            topo::unlock_key(key);
        }
        self.homes[lane].store(0, Ordering::Relaxed);
    }

    /// Worker `lane` is about to run a slice of a task of `desc` at `lanes`
    /// lanes: on its home when it holds it (one load), else it re-takes its
    /// home's lock (its mask stayed), moves to a new home when the task pays
    /// the move, or runs on the process's mask.
    pub(crate) fn enter(&self, lane: usize, desc: Desc, lanes: usize) {
        let home = self.home(lane);
        if self.locked[lane].load(Ordering::Relaxed) && home.is_some_and(|h| !crate::load::busy(h))
        {
            return;
        }
        self.slow_enter(lane, home, desc, lanes);
    }

    #[cold]
    fn slow_enter(&self, lane: usize, home: Option<usize>, desc: Desc, lanes: usize) {
        let pays = pays_move(desc, lanes, self.migrate());
        let floating = self.floating[lane].load(Ordering::Relaxed);
        if let Some(h) = home {
            let usable = !crate::load::busy(h)
                && (self.locked[lane].load(Ordering::Relaxed)
                    || Self::key(h).is_none_or(topo::lock_key));
            if usable {
                self.locked[lane].store(true, Ordering::Relaxed);
                if !floating || (pays && topo::set_cpus(&core_cpus(h))) {
                    self.floating[lane].store(false, Ordering::Relaxed);
                }
                return;
            }
            self.give_up(lane, h);
        }
        if pays && let Some(cpu) = self.rehome(lane) {
            if topo::set_cpus(&core_cpus(cpu)) {
                self.floating[lane].store(false, Ordering::Relaxed);
                return;
            }
            self.give_up(lane, cpu);
        }
        if !self.floating[lane].swap(true, Ordering::Relaxed) {
            let _ = topo::set_cpus(&self.process);
        }
    }

    /// A new home for `lane`: the first entry of the order (past the host's)
    /// that no lane of this pool has, not busy, whose core is free.
    fn rehome(&self, lane: usize) -> Option<usize> {
        let order = topo::place_order();
        let taken: Vec<usize> = (0..self.homes.len()).filter_map(|l| self.home(l)).collect();
        let cpu = order.cpus.iter().skip(1).copied().find(|&cpu| {
            !taken.contains(&cpu)
                && !crate::load::busy(cpu)
                && Self::key(cpu).is_none_or(topo::lock_key)
        })?;
        self.homes[lane].store(cpu + 1, Ordering::Relaxed);
        self.locked[lane].store(true, Ordering::Relaxed);
        Some(cpu)
    }

    /// Worker `lane` is about to sleep: its CPU time since the last park is
    /// its home's (the load view's own share), and the view is read if its
    /// window is due. Whether it should wake after [`GRACE`] to give its lock
    /// back.
    pub(crate) fn parking(&self, lane: usize) -> bool {
        let now = thread_cpu_ns();
        let before = self.cputime[lane].swap(now, Ordering::Relaxed);
        if let Some(h) = self.home(lane) {
            crate::load::add_own(h, now.saturating_sub(before));
        }
        // The load view's window, if due (one lock attempt; the read is a
        // parking lane's, off every task's path).
        crate::load::refresh();
        self.locked[lane].load(Ordering::Relaxed)
    }

    /// Worker `lane` slept [`GRACE`] with nothing to run: its core's lock
    /// back (the mask stays), and the load view read if its window is due.
    pub(crate) fn idle(&self, lane: usize) {
        if self.locked[lane].swap(false, Ordering::AcqRel)
            && let Some(key) = self.home(lane).and_then(Self::key)
        {
            topo::unlock_key(key);
        }
        crate::load::refresh();
    }
}

/// A home's mask: its core's logical CPUs (`MAPAL_PLACE_MASK=cpu`: the home
/// CPU alone). The core, not the CPU: a lane whose CPU the host's spine or
/// other work takes runs on the sibling instead of waiting for it; two lanes
/// homed on one core's two CPUs share the two (per-task-placement §3).
pub(crate) fn core_cpus(cpu: usize) -> Vec<usize> {
    let order = topo::place_order();
    match order.core.get(cpu) {
        Some(&k) if k != u32::MAX && arm_value("MAPAL_PLACE_MASK") != Some("cpu") => order
            .core
            .iter()
            .enumerate()
            .filter(|&(_, &c)| c == k)
            .map(|(id, _)| id)
            .collect(),
        _ => vec![cpu],
    }
}

/// An arm variable's value, read once a name.
fn arm_value(name: &'static str) -> Option<&'static str> {
    static VALUES: Mutex<Vec<(&'static str, Option<&'static str>)>> = Mutex::new(Vec::new());
    let mut v = lock(&VALUES);
    if let Some(&(_, val)) = v.iter().find(|(n, _)| *n == name) {
        return val;
    }
    let val = std::env::var(name)
        .ok()
        .map(|s| &*Box::leak(s.into_boxed_str()));
    v.push((name, val));
    val
}

/// The calling thread's CPU time in ns (`CLOCK_THREAD_CPUTIME_ID`).
#[cfg(target_os = "linux")]
fn thread_cpu_ns() -> u64 {
    unsafe extern "C" {
        fn clock_gettime(clock: i32, ts: *mut [i64; 2]) -> i32;
    }
    let mut ts = [0i64; 2];
    // SAFETY: a `timespec`; 3 = CLOCK_THREAD_CPUTIME_ID.
    if unsafe { clock_gettime(3, &mut ts) } != 0 {
        return 0;
    }
    (ts[0] as u64).saturating_mul(1_000_000_000) + ts[1] as u64
}

#[cfg(not(target_os = "linux"))]
fn thread_cpu_ns() -> u64 {
    0
}

/// ADR-0054: run `touch` — the first write of a block of `bytes` the
/// program's tasks will use — in the anchor domain, so its lines start where
/// the narrow tasks and the host's spine read them: the calling thread is
/// masked to the anchor domain's CPUs for it (when it is elsewhere, the
/// process's CPUs one memory node — [`touch_cpus`] — and the block at least
/// 1 MiB in a pooled process), its own mask back after.
pub(crate) fn first_touch(bytes: usize, touch: impl FnOnce()) {
    if bytes < 1 << 20
        || topo::pin_mode() != topo::PinMode::Place
        || crate::sched::configured_threads() < 2
        || !arm("MAPAL_PLACE_TOUCH")
    {
        return touch();
    }
    let Some(anchor) = touch_cpus(topo::place_order(), topo::current_cpu()) else {
        return touch();
    };
    let saved = topo::mask_cpus();
    let moved = topo::set_cpus(&anchor);
    touch();
    if moved {
        let _ = topo::set_cpus(&saved);
    }
}

/// The CPUs a frame's first write runs on ([`first_touch`]): the anchor
/// domain's, when the calling thread (on `here`) is outside it and the
/// process's CPUs share one memory node. `None` — the write runs where it is
/// called — inside the anchor already, with no anchor, or when the CPUs span
/// several nodes: there the first write also places the page on the
/// writer's node, and anchoring every frame would put all of a spread task's
/// bytes (D4) on one node's memory — never measured (the 9970X is one
/// node), so such a part keeps the OS's first touch.
pub(crate) fn touch_cpus(order: &Order, here: Option<usize>) -> Option<Vec<usize>> {
    if order.nodes > 1 {
        return None;
    }
    let anchor: Vec<usize> = order
        .cpus
        .iter()
        .copied()
        .filter(|&c| order.domain_of(c) == Some(0))
        .collect();
    if anchor.is_empty() || here.is_some_and(|c| anchor.contains(&c)) {
        return None;
    }
    Some(anchor)
}

#[cfg(test)]
#[path = "place_tests.rs"]
mod tests;
