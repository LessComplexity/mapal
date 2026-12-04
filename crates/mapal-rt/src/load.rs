//! ADR-0054: the load view — the share of each CPU's time other work held
//! over the last window, so a home is not given a CPU something else keeps
//! busy (a pinned lane cannot leave it; an idle CPU elsewhere cannot pull it).
//!
//! One `/proc/stat` read when the pool is made (the window's start) and one
//! by a lane about to park once the window is [`WINDOW`] old: never a read on
//! a task's path. This process's own lanes are subtracted (each worker's
//! thread CPU time, all of it on its home CPU while it holds one), so the
//! view sees other processes and the kernel's interrupt work, not the
//! program's own load. A CPU is unavailable for a home when other work held
//! it at least [`BUSY`] of the window.

use super::*;

/// The shortest window a share is read over: 25 ticks of `/proc/stat`'s 100 Hz
/// clock — a 4 % resolution.
pub(crate) const WINDOW: std::time::Duration = std::time::Duration::from_millis(250);

/// A CPU other work held at least half the window is not a home: a lane moved
/// to another domain reads its bytes over the fabric at 0.35–0.5 of the local
/// rate (per-task-placement Finding 1: one domain 2.0–4.4× the spread default),
/// so a CPU is worth leaving only when less than half of it is left.
pub(crate) const BUSY: f64 = 0.5;

/// `USER_HZ`, the unit of `/proc/stat` (100 on every Linux ABI Mapal targets).
const HZ: u64 = 100;

/// Per CPU id: (busy ticks, all ticks) as `/proc/stat` counts them since boot;
/// busy = all but idle and iowait.
pub(crate) fn parse_stat(text: &str) -> Vec<(usize, u64, u64)> {
    text.lines()
        .filter_map(|line| {
            // `cpuN …`, not the `cpu  …` total.
            let rest = line
                .strip_prefix("cpu")
                .filter(|r| r.starts_with(|c: char| c.is_ascii_digit()))?;
            let mut f = rest.split_whitespace();
            let id: usize = f.next()?.parse().ok()?;
            let v: Vec<u64> = f.filter_map(|x| x.parse().ok()).collect();
            (v.len() >= 5).then(|| {
                let all: u64 = v.iter().sum();
                (id, all - v[3] - v[4], all)
            })
        })
        .collect()
}

/// Other work's share of each CPU between two samples: `(busy − own) / all`
/// over the window, `own[cpu]` this process's ticks there; CPUs absent from
/// either sample read 0.
pub(crate) fn shares(
    before: &[(usize, u64, u64)],
    after: &[(usize, u64, u64)],
    own: &dyn Fn(usize) -> u64,
) -> Vec<(usize, f64)> {
    after
        .iter()
        .filter_map(|&(id, busy, all)| {
            let &(_, b0, a0) = before.iter().find(|b| b.0 == id)?;
            let span = all.saturating_sub(a0);
            (span > 0).then(|| {
                let foreign = busy.saturating_sub(b0).saturating_sub(own(id));
                (id, (foreign as f64 / span as f64).min(1.0))
            })
        })
        .collect()
}

/// One `/proc/stat` read: per CPU id, (busy ticks, all ticks).
type Stat = Vec<(usize, u64, u64)>;

/// The window's start: when, and `/proc/stat` then.
struct View {
    at: Option<(std::time::Instant, Stat)>,
}

static VIEW: Mutex<View> = Mutex::new(View { at: None });
static BUSY_PCT: [AtomicU8; 1024] = [const { AtomicU8::new(0) }; 1024];
/// This process's lanes' CPU nanoseconds on each CPU since the pool was made
/// (`place.rs` adds a worker's at each park).
static OWN_NS: [AtomicU64; 1024] = [const { AtomicU64::new(0) }; 1024];

fn read_stat() -> Option<Stat> {
    std::fs::read_to_string("/proc/stat")
        .ok()
        .map(|t| parse_stat(&t))
}

fn own_ticks(id: usize) -> u64 {
    OWN_NS
        .get(id)
        .map_or(0, |n| n.load(Ordering::Relaxed) * HZ / 1_000_000_000)
}

/// Start the window (the pool is being made). `MAPAL_PLACE_LOAD=0`: no view.
pub(crate) fn start() {
    if !enabled() {
        return;
    }
    if let Some(sample) = read_stat() {
        for n in &OWN_NS {
            n.store(0, Ordering::Relaxed);
        }
        lock(&VIEW).at = Some((std::time::Instant::now(), sample));
    }
}

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("MAPAL_PLACE_LOAD").map_or(true, |v| v != "0"))
}

/// Account `ns` of this process's CPU time to CPU `cpu`.
pub(crate) fn add_own(cpu: usize, ns: u64) {
    if let Some(n) = OWN_NS.get(cpu) {
        n.fetch_add(ns, Ordering::Relaxed);
    }
}

/// Read the shares if the window is [`WINDOW`] old, and start the next one.
/// True when it read (the caller re-checks its home).
pub(crate) fn refresh() -> bool {
    if !enabled() {
        return false;
    }
    let Ok(mut view) = VIEW.try_lock() else {
        return false; // another lane is reading
    };
    let Some((t0, before)) = view.at.as_ref() else {
        return false;
    };
    if t0.elapsed() < WINDOW {
        return false;
    }
    let Some(after) = read_stat() else {
        return false;
    };
    // `OWN_NS` holds this process's time since the window started (reset
    // with it).
    let got = shares(before, &after, &own_ticks);
    for (id, share) in got {
        if let Some(b) = BUSY_PCT.get(id) {
            b.store((share * 100.0).round() as u8, Ordering::Relaxed);
        }
    }
    for n in &OWN_NS {
        n.store(0, Ordering::Relaxed);
    }
    view.at = Some((std::time::Instant::now(), after));
    true
}

/// Whether other work held `cpu` at least [`BUSY`] of the last window read.
pub(crate) fn busy(cpu: usize) -> bool {
    BUSY_PCT
        .get(cpu)
        .is_some_and(|b| f64::from(b.load(Ordering::Relaxed)) >= BUSY * 100.0)
}

#[cfg(test)]
pub(crate) fn set_busy_for_test(cpu: usize, pct: u8) {
    BUSY_PCT[cpu].store(pct, Ordering::Relaxed);
}
