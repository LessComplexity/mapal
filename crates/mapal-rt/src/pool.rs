//! `impl Pool`: the worker threads and the queue.
use super::*;

impl Pool {
    pub(crate) fn new(threads: usize) -> Arc<Self> {
        // plan-s50 P1: ONE EXECUTOR PER LANE, counting the host.
        //
        // This used to spawn `threads` workers while the host stayed an
        // additional help-first executor, so `MAPAL_PAR=14` on a 14-core part ran
        // 15 runnable threads. `help_until` already gives the host lane
        // `threads - 1`, so that lane always had two claimants. Oversubscription
        // is what makes spinning catastrophic (1.083 us -> 1640.9 us per wave at
        // the boundary), and it was measurably costing time before spinning
        // existed: `nn4_128` ran 0.2483 ms at `MAPAL_PAR=8` against 0.3675 at 14.
        //
        // `MAPAL_PAR` now means total executors, which is what a user asking for
        // "14 threads" on a 14-core machine means.
        Self::with_workers(threads, threads.saturating_sub(1))
    }

    pub(crate) fn with_workers(threads: usize, workers: usize) -> Arc<Self> {
        assert!(threads >= 1);
        assert!(workers <= threads);
        if crate::trace::on() {
            crate::trace::pool_made();
        }
        // ADR-0054: the workers' homes, claimed by this thread before they
        // start (each masks itself onto its own as it starts).
        let place = (threads > 1)
            .then(|| crate::place::PlaceState::new(workers))
            .flatten();
        let pool = Arc::new(Self {
            threads,
            queues: (0..threads).map(|_| Mutex::new(VecDeque::new())).collect(),
            parks: (0..threads)
                .map(|_| LanePark {
                    epoch: Mutex::new(0),
                    wake: Condvar::new(),
                })
                .collect(),
            pending: AtomicUsize::new(0),
            spin: spin_iters(threads),
            place,
        });

        // MAPAL_PAR=1 is the thread-free sequential lever. With a real pool the
        // host remains an additional help-first executor at joins.
        // `MAPAL_PIN=static` (the step-4 arm) / `claim`: each worker on its own
        // CPU for life, cores first (`topo.rs`). By default a worker is pinned
        // only while it runs a core-lanes task (`pin-task`, `execute`).
        let order =
            (threads > 1 && crate::topo::pin_mode().for_life()).then(crate::topo::machine_order);
        // `pin-task`: the topology is read here, with the pool — not by the
        // first hold, where every lane of the task waited on the sysfs read
        // (64 CPUs: ~0.8 ms; mm2048's panel task started that late on every
        // lane, `MAPAL_TRACE_SLICES`'s `place`).
        if threads > 1 {
            crate::topo::machine_order();
        }
        for lane in 0..workers {
            let worker_pool = Arc::clone(&pool);
            thread::Builder::new()
                .name(format!("flow-par-{lane}"))
                .spawn(move || {
                    // In the worker's own thread: `claim`'s lock files are
                    // taken by the workers at once, not one by one here.
                    if let Some(cpu) =
                        order.and_then(|order| crate::topo::life_cpu(order, lane, threads))
                    {
                        crate::topo::pin_current(cpu);
                    }
                    if let Some(place) = &worker_pool.place {
                        place.start(lane);
                    }
                    WORKER_LANE.set(Some(lane));
                    worker_pool.worker_loop(lane);
                })
                .expect("failed to create flow parallel worker");
        }
        pool
    }

    pub(crate) fn enqueue(&self, work: Vec<(usize, Work)>) {
        if work.is_empty() {
            return;
        }
        // plan-s50 P0b: remember which lanes actually received work, and wake
        // only those. The set is exact — `Run::schedule` just chose it.
        let mut filled = vec![false; self.threads];
        let count = work.len();
        for (lane, item) in work {
            lock(&self.queues[lane]).push_back(item);
            filled[lane] = true;
        }
        self.pending.fetch_add(count, Ordering::AcqRel);
        for (lane, got) in filled.into_iter().enumerate() {
            if got {
                self.notify_lane(lane);
            }
        }
    }

    pub(crate) fn notify_lane(&self, lane: usize) {
        let park = &self.parks[lane];
        let mut epoch = lock(&park.epoch);
        *epoch = epoch.wrapping_add(1);
        drop(epoch);
        park.wake.notify_all();
    }

    /// Record that one queued item left the pool. `pending` is only a hint for
    /// the spin loops, so it is decremented on the way out of every taker.
    pub(crate) fn claimed(&self, work: Option<Work>) -> Option<Work> {
        if work.is_some() {
            self.pending.fetch_sub(1, Ordering::AcqRel);
        }
        work
    }

    /// cpu-track `width-fence`: may `lane` take (steal) `work`? A task the
    /// compiler registered at `width` lanes runs on the lanes it was seeded on
    /// (`0..width`) and the host, never on a lane that woke for something
    /// else — the width is the compiler's decision (dispatch cost, and with
    /// the cores-first, domain-major lane order the L3 domain its consumer
    /// reads from: a sum's 4 MB generated on lanes of the host's CCD and
    /// folded by the host ran 38 µs, 72–76 µs when late-starting lanes on
    /// another CCD stole a third of its slices). `MAPAL_WIDTH_FENCE=0`: any
    /// lane steals anything (the OFF arm).
    pub(crate) fn may_take(&self, work: &Work, lane: usize) -> bool {
        static OFF: OnceLock<bool> = OnceLock::new();
        if *OFF.get_or_init(|| std::env::var("MAPAL_WIDTH_FENCE").is_ok_and(|v| v == "0")) {
            return true;
        }
        let task = &work.run.tasks()[work.task];
        let width = task.def.width as usize;
        // ADR-0054: a spread task's lanes are the first `width` of the
        // interleaved order.
        let at = match (&self.place, task.spread) {
            (Some(place), true) => place.rank.get(lane).map_or(lane, |&r| r as usize),
            _ => lane,
        };
        width == 0 || at < width || lane + 1 == self.threads
    }

    pub(crate) fn take_any(&self, lane: usize) -> Option<Work> {
        if let Some(work) = lock(&self.queues[lane]).pop_front() {
            return self.claimed(Some(work));
        }
        for offset in 1..self.threads {
            let victim = (lane + offset) % self.threads;
            let mut queue = lock(&self.queues[victim]);
            if let Some(position) = queue.iter().rposition(|work| self.may_take(work, lane)) {
                let work = queue.remove(position);
                drop(queue);
                return self.claimed(work);
            }
        }
        None
    }

    pub(crate) fn take_for(&self, run: &Arc<Run>, lane: usize) -> Option<Work> {
        if self.threads == 1 {
            let mut queue = lock(&self.queues[0]);
            let position = queue
                .iter()
                .enumerate()
                .filter(|(_, work)| Arc::ptr_eq(&work.run, run))
                .min_by_key(|(_, work)| (work.task, work.lo))
                .map(|(position, _)| position)?;
            let work = queue.remove(position);
            drop(queue);
            return self.claimed(work);
        }

        let mut own = lock(&self.queues[lane]);
        if let Some(position) = own.iter().position(|work| Arc::ptr_eq(&work.run, run)) {
            let work = own.remove(position);
            drop(own);
            return self.claimed(work);
        }
        drop(own);

        for offset in 1..self.threads {
            let victim = (lane + offset) % self.threads;
            let mut queue = lock(&self.queues[victim]);
            if let Some(position) = queue
                .iter()
                .rposition(|work| Arc::ptr_eq(&work.run, run) && self.may_take(work, lane))
            {
                let work = queue.remove(position);
                drop(queue);
                return self.claimed(work);
            }
        }
        None
    }

    pub(crate) fn worker_loop(&self, lane: usize) {
        loop {
            if let Some(work) = self.take_any(lane) {
                execute(work);
                continue;
            }

            let park = &self.parks[lane];
            let mut epoch = lock(&park.epoch);
            if let Some(work) = self.take_any(lane) {
                drop(epoch);
                execute(work);
                continue;
            }
            // `pin-task`: nothing left to run — the core-lanes task this lane
            // held a core for is over for it; its own mask back before it
            // sleeps.
            crate::topo::leave(false);
            let seen = *epoch;
            // ADR-0054: a lane holding its home's lock sleeps at most `GRACE`
            // before giving it back to other processes (its mask stays).
            if let Some(place) = &self.place
                && place.parking(lane)
            {
                let (guard, timeout) = park
                    .wake
                    .wait_timeout_while(epoch, crate::place::GRACE, |e| *e == seen)
                    .unwrap();
                epoch = guard;
                if timeout.timed_out() && *epoch == seen {
                    drop(epoch);
                    place.idle(lane);
                    epoch = lock(&park.epoch);
                    if *epoch != seen {
                        continue;
                    }
                } else {
                    continue;
                }
            }
            while *epoch == seen {
                epoch = park.wake.wait(epoch).unwrap();
            }
        }
    }
}
