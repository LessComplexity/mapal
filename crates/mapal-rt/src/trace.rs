//! Measurement only: `MAPAL_TRACE_SLICES=1` records every executed slice —
//! the executing CPU, the task, its range and its start / end in µs since the
//! first record — and prints them to stderr when a top-level run finishes
//! (`trace slice cpu=.. task=.. lo=.. hi=.. t0=.. t1=.. pin=.. place=..`; `pin`:
//! the CPU a core-lanes task holds the lane on, -1 none; `place`: µs its
//! placement took before `t0`; `trace move lane=.. ns=..`: a worker's move
//! onto its home as it started, ADR-0054). Off: one relaxed load
//! a slice.

use super::*;

static ON: OnceLock<bool> = OnceLock::new();
static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
type Slice = (i32, usize, i64, i64, f64, f64, i64, f64, i64);
static LOG: Mutex<Vec<Slice>> = Mutex::new(Vec::new());

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn sched_getcpu() -> i32;
}

/// The CPU the calling thread runs on.
#[cfg(target_os = "linux")]
fn current_cpu() -> i32 {
    // SAFETY: glibc's `sched_getcpu` takes nothing and returns the CPU.
    unsafe { sched_getcpu() }
}

/// -1: the OS does not say.
#[cfg(not(target_os = "linux"))]
fn current_cpu() -> i32 {
    -1
}

pub(crate) fn on() -> bool {
    *ON.get_or_init(|| std::env::var("MAPAL_TRACE_SLICES").is_ok_and(|v| v == "1"))
}

pub(crate) fn now_us() -> f64 {
    EPOCH
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_secs_f64()
        * 1e6
}

thread_local! {
    /// µs the calling thread's last placement took (`pin-task`: a hold's
    /// migration), reported with the slice it placed.
    static PLACED: std::cell::Cell<f64> = const { std::cell::Cell::new(0.0) };
}

pub(crate) fn placed(us: f64) {
    PLACED.set(us);
}

/// ADR-0054: each worker's move onto its home as it started, `(lane, ns)` —
/// the samples of the pool's migration cost (`place.rs` `migrate_ns`).
static MOVES: Mutex<Vec<(usize, u64)>> = Mutex::new(Vec::new());

pub(crate) fn moved(lane: usize, ns: u64) {
    lock(&MOVES).push((lane, ns));
}

pub(crate) fn record(task: usize, lo: i64, hi: i64, t0: f64) {
    let t1 = now_us();
    let cpu = current_cpu();
    // `pin-task`: the CPU a core-lanes hold has the thread on (-1: none).
    let pin = crate::topo::held().map_or(-1, |c| c as i64);
    let place = PLACED.replace(0.0);
    // The executing lane: a worker's index, -1 the host.
    let lane = crate::sched::WORKER_LANE.with(|l| l.get().map_or(-1, |l| l as i64));
    lock(&LOG).push((cpu, task, lo, hi, t0, t1, pin, place, lane));
}

/// The CPU the pool's creator (the host) ran on when the pool was made (-1:
/// not recorded).
static POOL_CPU: AtomicI64 = AtomicI64::new(-1);

pub(crate) fn pool_made() {
    POOL_CPU.store(i64::from(current_cpu()), Ordering::Relaxed);
}

pub(crate) fn dump() {
    let mut log = lock(&LOG);
    let mut err = io::stderr();
    let _ = writeln!(
        err,
        "trace pool host_cpu={}",
        POOL_CPU.load(Ordering::Relaxed)
    );
    for (lane, ns) in lock(&MOVES).drain(..) {
        let _ = writeln!(err, "trace move lane={lane} ns={ns}");
    }
    for (cpu, task, lo, hi, t0, t1, pin, place, lane) in log.drain(..) {
        let _ = writeln!(
            err,
            "trace slice cpu={cpu} task={task} lo={lo} hi={hi} t0={t0:.1} t1={t1:.1} pin={pin} place={place:.1} lane={lane}"
        );
    }
}
