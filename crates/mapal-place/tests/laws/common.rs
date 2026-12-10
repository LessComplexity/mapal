//! Shared by the laws' tests: the case runner, hit counters with floors, the
//! kinds of violation.
#![allow(dead_code)]

use std::sync::atomic::{AtomicUsize, Ordering};

use mapal_place::map::Flow;
use mapal_place::*;
use proptest::prelude::*;
use proptest::test_runner::{Config, TestRunner};

pub const CASES: u32 = 256;

/// Run `test` over `CASES` draws of `strat`; panic with the shrunk case.
pub fn run<S: Strategy>(strat: S, test: impl Fn(S::Value) -> Result<(), TestCaseError>) {
    let mut runner = TestRunner::new(Config {
        cases: CASES,
        failure_persistence: None,
        ..Config::default()
    });
    if let Err(e) = runner.run(&strat, test) {
        panic!("{e}");
    }
}

/// A counter of the cases that exercised something.
pub struct Hits(AtomicUsize, &'static str);

impl Hits {
    pub const fn new(what: &'static str) -> Hits {
        Hits(AtomicUsize::new(0), what)
    }
    pub fn hit(&self) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
    pub fn get(&self) -> usize {
        self.0.load(Ordering::Relaxed)
    }
    /// The property was not vacuous: at least `min` cases reached `what`.
    pub fn floor(&self, min: usize) {
        eprintln!("hits {:>4} (floor {min}): {}", self.get(), self.1);
        assert!(
            self.get() >= min,
            "vacuous: only {} of {} cases reached `{}`, expected at least {min}",
            self.get(),
            CASES,
            self.1
        );
    }
}

/// The violations of laws 1 and 4 (everything but law 5 and the shape).
pub fn law14(v: &[Violation]) -> Vec<&Violation> {
    v.iter()
        .filter(|x| matches!(x.law(), Some(Law::Paths) | Some(Law::Capacity)) || x.law().is_none())
        .collect()
}

/// Generated machines for the laws: the default ones, and ones with a worker
/// that does not reach the root memory (so bytes must move).
pub fn mixed() -> impl Strategy<Value = Machine> {
    use crate::r#gen::{Knobs, machines, machines_with};
    prop_oneof![
        machines(),
        machines_with(Knobs {
            levels: 3..=5,
            isolated: true,
            ..Knobs::default()
        }),
    ]
}

/// The root memory's one instance: where the laws' flows begin and end.
pub fn root() -> PlaceAt {
    PlaceAt {
        place: crate::r#gen::ROOT,
        index: 0,
    }
}

/// How the crate's `place` is driven by the laws' tests.
#[derive(Clone, Copy, Debug)]
pub struct Opts {
    pub seed: u64,
    /// Every operation on one worker instance.
    pub one_worker: bool,
    /// Results end in the root memory (false: where the first placement
    /// wrote them, so a following map has moves to glue).
    pub export_outputs: bool,
}

/// The crate's `place` with the unit clock, inputs at the root memory, and
/// results at the root memory or where they were first written. A generated
/// machine always has a map (the root memory is reached by a worker).
pub fn place_with(flow: &Flow, m: &Machine, o: Opts) -> Map {
    let ends = Ends::at(flow, root());
    let opts = PlaceOpts {
        seed: o.seed,
        one_worker: o.one_worker,
        keep_stays: false,
    };
    let first = mapal_place::place_with(flow, m, &ends, &UnitClock, opts)
        .expect("a generated machine always has a map");
    if o.export_outputs {
        return first;
    }
    let mut kept = ends;
    for (i, v) in flow.outputs().into_iter().enumerate() {
        if flow.producer(v).is_some() && flow.values[v].bytes > 0 {
            kept.results[i] = first.stays[v][0].at;
        }
    }
    mapal_place::place_with(flow, m, &kept, &UnitClock, opts).unwrap_or(first)
}

pub fn place(flow: &Flow, m: &Machine, seed: u64) -> Map {
    place_with(
        flow,
        m,
        Opts {
            seed,
            one_worker: false,
            export_outputs: true,
        },
    )
}

/// The ticks a move of `bytes` takes (`UnitClock`, for `Map::then`'s glue).
pub fn move_ticks(_e: MoveEdge, bytes: u64) -> Time {
    bytes + 1
}
