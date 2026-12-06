//! `pin-task` (now the `MAPAL_PIN=task` arm) and ADR-0054's default.
//!
//! The default (`default_homes_partition_cores_across_programs`): each
//! worker runs every slice on its home — one physical core's CPUs — the two
//! programs' homes in use at the same time on distinct cores (the
//! cross-process core locks), the host never left narrowed past a wait or a
//! host task, and once the pool has slept past the grace every home core's
//! lock is free for other processes (the masks stay).
//!
//! `MAPAL_PIN=task`: pinning is the placement of a core-lanes task, not of
//! the process. Two pooled programs running at once (two children of this test
//! binary, each its own `mapal-rt` global pool) record the affinity mask of
//! every thread that runs a slice: outside the core-lanes task every mask is
//! the process's own (no pinned CPU, so none the two share), the core-lanes
//! task's lanes each hold one CPU (distinct physical cores within a run), and
//! after each run the host, and once the pool sleeps every thread, has its
//! mask back; the two programs' core-lanes slices that run at the same time
//! sit on distinct physical cores (the cross-process core locks). Negative
//! controls: under `MAPAL_PIN=local` (no cross-process lock) the two
//! programs' core-lanes slices share cores at the same time; under
//! `MAPAL_PIN=static` (the step-4 arm) their plain tasks run pinned, on CPUs
//! both programs pin; under `MAPAL_PIN=claim` (the cross-process claim, a
//! candidate arm) on CPUs neither shares.
#![cfg(target_os = "linux")]

use std::collections::{BTreeMap, BTreeSet};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use mapal_rt::{
    FlowParRun, mapal_par_begin, mapal_par_core_lanes, mapal_par_dep, mapal_par_finish,
    mapal_par_launch, mapal_par_pin, mapal_par_run_pinned, mapal_par_task, mapal_par_wait,
};

const WORDS: usize = 16;
const LANES: usize = 4;

unsafe extern "C" {
    fn sched_getaffinity(pid: i32, size: usize, mask: *mut u64) -> i32;
    fn gettid() -> i32;
    fn clock_gettime(clock: i32, ts: *mut [i64; 2]) -> i32;
}

/// `CLOCK_MONOTONIC` in ns: one clock for both children.
fn now_ns() -> u64 {
    let mut ts = [0i64; 2];
    // SAFETY: a `timespec` (two 64-bit words on 64-bit Linux).
    assert_eq!(unsafe { clock_gettime(1, &mut ts) }, 0);
    ts[0] as u64 * 1_000_000_000 + ts[1] as u64
}

fn mask_of(tid: i32) -> Vec<usize> {
    let mut mask = [0u64; WORDS];
    // SAFETY: `mask` is `WORDS` words, the size passed.
    let rc = unsafe { sched_getaffinity(tid, std::mem::size_of_val(&mask), mask.as_mut_ptr()) };
    assert_eq!(rc, 0, "sched_getaffinity({tid})");
    (0..WORDS * 64)
        .filter(|&c| mask[c / 64] & (1 << (c % 64)) != 0)
        .collect()
}

/// `(run, task, thread, mask, start, end)` of a slice (ns, `now_ns`).
type Seen = (u32, u32, i32, Vec<usize>, u64, u64);

/// Every slice's record; the run being executed.
struct Frame {
    seen: Mutex<Vec<Seen>>,
    run: std::sync::atomic::AtomicU32,
}

fn record(task: u32, frame: *mut u8) {
    // SAFETY: the frame is the child's `Frame`, live through `finish`.
    let frame = unsafe { &*frame.cast::<Frame>() };
    // SAFETY: `gettid` takes nothing.
    let tid = unsafe { gettid() };
    let mask = mask_of(0);
    let t0 = now_ns();
    // Long enough that every lane takes a piece.
    let until = Instant::now() + Duration::from_micros(300);
    while Instant::now() < until {
        std::hint::spin_loop();
    }
    let run = frame.run.load(std::sync::atomic::Ordering::Acquire);
    let t1 = now_ns();
    frame
        .seen
        .lock()
        .unwrap()
        .push((run, task, tid, mask, t0, t1));
}

extern "C" fn plain(_lo: i64, _hi: i64, frame: *mut u8) {
    record(0, frame);
}

extern "C" fn core(_lo: i64, _hi: i64, frame: *mut u8) {
    record(1, frame);
}

extern "C" fn after(_lo: i64, _hi: i64, frame: *mut u8) {
    record(2, frame);
}

extern "C" fn spine(_lo: i64, _hi: i64, frame: *mut u8) {
    record(3, frame);
}

/// One run: a plain split task → a core-lanes split task (width `LANES - 1`:
/// the backend's `cores − 1` lanes and the host) → a plain split task → a
/// host-pinned core-lanes task the host runs itself (`mapal_par_run_pinned`).
/// Returns whether the host's mask was still narrowed right after that task
/// (before the run's final wait).
fn one_run(frame: &Frame, process: &[usize]) -> bool {
    let h: *mut FlowParRun = mapal_par_begin(4);
    let n = 64 * LANES as i64;
    // SAFETY: a fresh handle; every task registered once before launch; the
    // frame outlives `finish`.
    unsafe {
        mapal_par_task(h, 0, 1, plain, n, 0, 1, 16, 0);
        mapal_par_task(h, 1, 1, core, n, 0, 1, 16, (LANES - 1) as u32);
        mapal_par_core_lanes(h, 1);
        mapal_par_task(h, 2, 1, after, n, 0, 1, 16, 0);
        mapal_par_task(h, 3, 1, spine, 1, 0, 1, 1, 0);
        mapal_par_core_lanes(h, 3);
        mapal_par_pin(h, 3);
        mapal_par_dep(h, 0, 1);
        mapal_par_dep(h, 1, 2);
        mapal_par_dep(h, 2, 3);
        mapal_par_launch(h, std::ptr::from_ref(frame).cast_mut().cast());
        let wait = [(2u64 << 32) | u64::from(u32::MAX)];
        mapal_par_wait(h, wait.as_ptr(), 1);
        mapal_par_run_pinned(h, 3);
        let narrowed = mask_of(0) != process;
        mapal_par_finish(h);
        narrowed
    }
}

/// The child: runs for `MAPAL_PIN_CHILD_MS`, then prints its process mask,
/// every slice's record and every thread's mask after the last run.
#[test]
fn pin_task_child() {
    let Some(ms) = std::env::var("MAPAL_PIN_CHILD_MS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
    else {
        return;
    };
    let process = mask_of(0);
    let frame = Frame {
        seen: Mutex::new(Vec::new()),
        run: std::sync::atomic::AtomicU32::new(0),
    };
    let end = Instant::now() + Duration::from_millis(ms);
    let mut host_pinned = 0;
    let mut spine_pinned = 0;
    while Instant::now() < end {
        spine_pinned += u32::from(one_run(&frame, &process));
        // The host's wait returned: its hold (if it helped the core-lanes
        // task) is given back.
        host_pinned += u32::from(mask_of(0) != process);
        frame.run.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    }
    let list = |m: &[usize]| m.iter().map(usize::to_string).collect::<Vec<_>>().join(",");
    // A line of its own (the harness prints `test pin_task_child ... ` first).
    println!("\nPROCESS {}", list(&process));
    println!("HOST_PINNED {host_pinned}");
    println!("SPINE_PINNED {spine_pinned}");
    for (run, task, tid, mask, t0, t1) in frame.seen.lock().unwrap().iter() {
        println!("SLICE {run} {task} {tid} {} {t0} {t1}", list(mask));
    }
    // The pool's workers are parked (or parking) after the last run: each
    // gives its hold back before it sleeps. Poll until every home core's lock
    // is free or a 5 s deadline passes (a loaded machine parks late).
    let scan = || {
        let mut busy_locks = 0;
        let mut idle = Vec::new();
        for entry in std::fs::read_dir("/proc/self/task").unwrap() {
            let Ok(entry) = entry else { continue };
            let tid: i32 = entry.file_name().to_str().unwrap().parse().unwrap();
            let mask = mask_of(tid);
            // ADR-0054: past the grace a home core's lock is free - a fresh
            // descriptor of this process can take it.
            if mask != process && !lockable(&core_of(mask[0])) {
                busy_locks += 1;
            }
            idle.push(format!("IDLE {tid} {}", list(&mask)));
        }
        (busy_locks, idle)
    };
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    let (mut busy_locks, mut idle) = scan();
    while busy_locks > 0 && std::time::Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
        (busy_locks, idle) = scan();
    }
    for line in idle {
        println!("{line}");
    }
    println!("BUSY_LOCKS {busy_locks}");
}

/// Whether core `key`'s lock file can be locked now (and is left unlocked).
fn lockable(key: &str) -> bool {
    use std::os::fd::AsRawFd;
    unsafe extern "C" {
        fn flock(fd: i32, op: i32) -> i32;
    }
    let path = std::path::Path::new("/dev/shm").join(format!("mapal-core-{key}.lock"));
    let Ok(file) = std::fs::File::open(&path) else {
        return true;
    };
    // SAFETY: a live descriptor; LOCK_EX | LOCK_NB, then LOCK_UN.
    let ok = unsafe { flock(file.as_raw_fd(), 2 | 4) } == 0;
    if ok {
        // SAFETY: as above.
        unsafe { flock(file.as_raw_fd(), 8) };
    }
    ok
}

struct Child {
    process: Vec<usize>,
    /// task → `(run, thread, mask)` of each slice.
    slices: BTreeMap<u32, Vec<(u32, i32, Vec<usize>)>>,
    /// `(start, end, cpu)` of each core-lanes slice (task 1) that ran held.
    held: Vec<(u64, u64, usize)>,
    /// `(start, end, mask)` of every slice.
    slice_times: Vec<(u64, u64, Vec<usize>)>,
    idle: Vec<(i32, Vec<usize>)>,
    busy_locks: u32,
    host_pinned: u32,
    /// Runs whose host was still held right after its host-pinned
    /// core-lanes task returned.
    spine_pinned: u32,
}

fn parse(out: &str) -> Child {
    let cpus = |s: &str| -> Vec<usize> {
        s.split(',')
            .filter(|x| !x.is_empty())
            .map(|x| x.parse().unwrap())
            .collect()
    };
    let mut child = Child {
        process: Vec::new(),
        slices: BTreeMap::new(),
        held: Vec::new(),
        slice_times: Vec::new(),
        idle: Vec::new(),
        busy_locks: u32::MAX,
        host_pinned: u32::MAX,
        spine_pinned: u32::MAX,
    };
    for line in out.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        match f.as_slice() {
            ["PROCESS", m] => child.process = cpus(m),
            ["HOST_PINNED", n] => child.host_pinned = n.parse().unwrap(),
            ["BUSY_LOCKS", n] => child.busy_locks = n.parse().unwrap(),
            ["SPINE_PINNED", n] => child.spine_pinned = n.parse().unwrap(),
            ["SLICE", r, t, tid, m, t0, t1] => {
                let (task, mask) = (t.parse().unwrap(), cpus(m));
                child
                    .slice_times
                    .push((t0.parse().unwrap(), t1.parse().unwrap(), mask.clone()));
                if task == 1 && mask.len() == 1 {
                    child
                        .held
                        .push((t0.parse().unwrap(), t1.parse().unwrap(), mask[0]));
                }
                child.slices.entry(task).or_default().push((
                    r.parse().unwrap(),
                    tid.parse().unwrap(),
                    mask,
                ));
            }
            ["IDLE", tid, m] => child.idle.push((tid.parse().unwrap(), cpus(m))),
            _ => {}
        }
    }
    assert!(!child.process.is_empty(), "child printed no mask:\n{out}");
    child
}

/// Two children at once under `pin` (`None`: the default).
fn two_programs(pin: Option<&str>) -> [Child; 2] {
    let exe = std::env::current_exe().unwrap();
    let spawn = || {
        let mut cmd = Command::new(&exe);
        cmd.args([
            "--exact",
            "pin_task_child",
            "--nocapture",
            "--test-threads=1",
        ])
        .env("MAPAL_PIN_CHILD_MS", "400")
        .env("MAPAL_PAR", LANES.to_string())
        .env("MAPAL_SPIN", "0")
        .env_remove("MAPAL_PIN")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
        if let Some(pin) = pin {
            cmd.env("MAPAL_PIN", pin);
        }
        cmd.spawn().unwrap()
    };
    let (a, b) = (spawn(), spawn());
    [a, b].map(|c| {
        let out = c.wait_with_output().unwrap();
        assert!(
            out.status.success(),
            "child: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        parse(&String::from_utf8_lossy(&out.stdout))
    })
}

/// The CPUs a program's slices ran pinned to outside its core-lanes task (a
/// mask narrower than the process's).
fn pinned_outside_core_lanes(c: &Child) -> BTreeSet<usize> {
    [0, 2]
        .iter()
        .flat_map(|t| c.slices.get(t).into_iter().flatten())
        .filter(|(.., m)| *m != c.process)
        .flat_map(|(.., m)| m.iter().copied())
        .collect()
}

/// A CPU's physical core: the first CPU its sibling list names.
fn core_of(cpu: usize) -> String {
    std::fs::read_to_string(format!(
        "/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
    ))
    .map_or_else(
        |_| cpu.to_string(),
        |s| s.split([',', '-']).next().unwrap_or("").trim().to_string(),
    )
}

/// Pairs of the two programs' held core-lanes slices that ran at the same
/// time on one physical core.
fn shared_cores_at_once(a: &Child, b: &Child) -> usize {
    let mut core: BTreeMap<usize, String> = BTreeMap::new();
    let mut core_of = |cpu: usize| core.entry(cpu).or_insert_with(|| core_of(cpu)).clone();
    let mut n = 0;
    for &(a0, a1, ca) in &a.held {
        for &(b0, b1, cb) in &b.held {
            if a0 < b1 && b0 < a1 && core_of(ca) == core_of(cb) {
                n += 1;
            }
        }
    }
    n
}

#[test]
fn concurrent_programs_share_no_pinned_cpu_outside_core_lanes() {
    let cpus = mask_of(0).len();
    let cores = mask_of(0)
        .into_iter()
        .map(core_of)
        .collect::<BTreeSet<_>>()
        .len();
    // The per-task default before ADR-0054, an arm now.
    let [a, b] = two_programs(Some("task"));
    for (name, c) in [("a", &a), ("b", &b)] {
        assert!(
            pinned_outside_core_lanes(c).is_empty(),
            "{name}: a slice ran pinned outside the core-lanes task"
        );
        assert_eq!(
            c.host_pinned, 0,
            "{name}: the host kept a hold past its wait"
        );
        assert_eq!(
            c.spine_pinned, 0,
            "{name}: the host kept a hold past its host-pinned task"
        );
        for t in [0, 1, 2, 3] {
            assert!(
                c.slices.get(&t).is_some_and(|s| !s.is_empty()),
                "{name}: task {t} never ran"
            );
        }
        // Asleep, every thread has its mask back.
        for (tid, m) in &c.idle {
            assert_eq!(*m, c.process, "{name}: idle thread {tid} still held");
        }
        // The core-lanes tasks: each slice's thread held on one CPU, or —
        // every core held by other processes (a parallel test run's) — on its
        // own mask; in one run a thread on one CPU and no two threads on one
        // core.
        if cores >= 2 * LANES {
            let mut at: BTreeMap<(u32, i32), BTreeSet<usize>> = BTreeMap::new();
            // Task 3 (the host-pinned one) is a hold of its own, after task 1's.
            for (run, tid, m) in &c.slices[&3] {
                assert!(
                    m.len() == 1 || *m == c.process,
                    "{name}: run {run}: host task {tid} on a partial mask: {m:?}"
                );
            }
            for (run, tid, m) in &c.slices[&1] {
                assert!(
                    m.len() == 1 || *m == c.process,
                    "{name}: core-lanes slice on a partial mask: {m:?}"
                );
                if m.len() == 1 {
                    at.entry((*run, *tid)).or_default().insert(m[0]);
                }
            }
            assert!(
                at.values().all(|s| s.len() == 1),
                "{name}: a lane moved: {at:?}"
            );
            let mut cores: BTreeMap<u32, Vec<String>> = BTreeMap::new();
            for ((run, _), s) in &at {
                cores
                    .entry(*run)
                    .or_default()
                    .extend(s.iter().map(|&c| core_of(c)));
            }
            for (run, mut v) in cores {
                let n = v.len();
                v.sort();
                v.dedup();
                assert_eq!(v.len(), n, "{name}: run {run}: two lanes on one core");
            }
        }
    }
    if cores >= 2 * LANES {
        assert!(
            !a.held.is_empty() || !b.held.is_empty(),
            "the core-lanes task never ran held"
        );
        assert_eq!(
            shared_cores_at_once(&a, &b),
            0,
            "two programs' core-lanes slices on one core at once"
        );
        // Negative control: with this process's claims only, both hold the
        // order's first cores, at the same time.
        let [a, b] = two_programs(Some("local"));
        assert!(
            shared_cores_at_once(&a, &b) > 0,
            "local arm: expected core-lanes slices sharing a core at once"
        );
    }
    // `MAPAL_PIN=claim` (a candidate arm): both programs pinned for life, on
    // CPUs each claimed across processes — disjoint.
    if cpus >= 2 * LANES {
        let [a, b] = two_programs(Some("claim"));
        let (pa, pb) = (pinned_outside_core_lanes(&a), pinned_outside_core_lanes(&b));
        assert!(
            !pa.is_empty() && !pb.is_empty() && pa.is_disjoint(&pb),
            "claim arm: expected disjoint pinned CPUs, got {pa:?} / {pb:?}"
        );
    }
    // Negative control: the old behaviour pins the plain tasks too, onto the
    // same first CPUs of the order in both programs.
    if cpus >= 2 * LANES {
        let [a, b] = two_programs(Some("static"));
        let (pa, pb) = (pinned_outside_core_lanes(&a), pinned_outside_core_lanes(&b));
        assert!(
            !pa.is_empty() && pa.intersection(&pb).next().is_some(),
            "static arm: expected shared pinned CPUs, got {pa:?} / {pb:?}"
        );
    }
}

/// The physical cores of a mask (each CPU's first sibling).
fn cores_of(mask: &[usize]) -> BTreeSet<String> {
    mask.iter().map(|&c| core_of(c)).collect()
}

/// ADR-0054, the default: each worker's slices on its home (one core's
/// CPUs, the same mask every slice); the two programs' homes in use at the
/// same time on distinct cores; the host never left narrowed; past the grace
/// every home core's lock free.
#[test]
fn default_homes_partition_cores_across_programs() {
    let cores = mask_of(0)
        .into_iter()
        .map(core_of)
        .collect::<BTreeSet<_>>()
        .len();
    if cores < 2 * LANES {
        return; // too few cores to give two programs homes each
    }
    let [a, b] = two_programs(None);
    // (start, end, cores) of each slice a worker ran on a home.
    let mut homes_at: [Vec<(u64, u64, BTreeSet<String>)>; 2] = [Vec::new(), Vec::new()];
    for (i, (name, c)) in [("a", &a), ("b", &b)].into_iter().enumerate() {
        assert_eq!(c.host_pinned, 0, "{name}: the host stayed held past a wait");
        assert_eq!(
            c.spine_pinned, 0,
            "{name}: the host stayed held past its task"
        );
        assert_eq!(
            c.busy_locks, 0,
            "{name}: a home core still locked past the grace"
        );
        for t in [0, 1, 2, 3] {
            assert!(
                c.slices.get(&t).is_some_and(|s| !s.is_empty()),
                "{name}: task {t} never ran"
            );
        }
        let mut by_thread: BTreeMap<i32, BTreeSet<Vec<usize>>> = BTreeMap::new();
        for (t, slices) in &c.slices {
            for (run, tid, m) in slices {
                if *m == c.process {
                    continue;
                }
                // A narrowed mask is one core's CPUs.
                assert_eq!(
                    cores_of(m).len(),
                    1,
                    "{name}: run {run} task {t}: a mask over several cores: {m:?}"
                );
                // The plain tasks: only workers run narrowed (the host is
                // held for the core-lanes tasks 1 and 3 alone).
                if *t == 0 || *t == 2 {
                    by_thread.entry(*tid).or_default().insert(m.clone());
                }
            }
        }
        assert!(!by_thread.is_empty(), "{name}: no slice ran on a home");
        for (tid, masks) in &by_thread {
            assert_eq!(
                masks.len(),
                1,
                "{name}: thread {tid} ran on several homes: {masks:?}"
            );
        }
        // Workers' distinct homes are distinct cores.
        let homes: Vec<BTreeSet<String>> = by_thread
            .values()
            .map(|m| cores_of(m.iter().next().unwrap()))
            .collect();
        let mut all: Vec<&String> = homes.iter().flatten().collect();
        let n = all.len();
        all.sort();
        all.dedup();
        assert_eq!(all.len(), n, "{name}: two workers homed on one core");
        homes_at[i] = c
            .slice_times
            .iter()
            .filter(|(.., m)| *m != c.process && cores_of(m).len() == 1)
            .map(|(t0, t1, m)| (*t0, *t1, cores_of(m)))
            .collect();
    }
    let mut shared = 0;
    for (a0, a1, ca) in &homes_at[0] {
        for (b0, b1, cb) in &homes_at[1] {
            if a0 < b1 && b0 < a1 && !ca.is_disjoint(cb) {
                shared += 1;
            }
        }
    }
    assert_eq!(shared, 0, "two programs' homes on one core at once");
}
