//! **The machine generator** (test support, shared by the graph property
//! tests and the laws' tests): proptest strategies over [`Machine`]s that are
//! well-formed graphs — every one passes [`Machine::check`] — and have at least
//! one way to place a flow.
//!
//! What every generated machine has, whatever the [`Knobs`]:
//!
//! - a level tree, a chain or with a second branch under the root; level 0 is
//!   the root and has one instance;
//! - [`ROOT`] (place 0): the one large explicit root memory, owned by the root
//!   level, with a reach edge from at least one **worker** level (a level
//!   that issues an operation row, see [`workers`]) — so every flow has a map
//!   (all of it in the root memory);
//! - one operation row for each worker level, `Dispatch::unit` a level every
//!   `Executor`-mapped cache is at or above;
//! - `ExecKind`s, names and the label assigned arbitrarily: no part of the
//!   machine's meaning is in them (see [`scrambled`]).
//!
//! This is a test instrument, not a model of any real part.
#![allow(dead_code)]

use std::ops::RangeInclusive;

use mapal_place::*;
use proptest::prelude::*;

/// The root memory's place id: explicit, owned by level 0, large.
pub const ROOT: PlaceId = 0;

/// The shape of the level tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    /// Every level's parent is the one before it.
    Chain,
    /// A chain, except the last level (when there are at least 3) hangs
    /// from the root as a second branch.
    Branched,
    /// Either of the two, by the draw.
    Either,
}

/// The knobs of the generator. [`Knobs::default`] is the design's: 1–5
/// levels, 2–7 places, 1–2 workers.
#[derive(Clone, Debug)]
pub struct Knobs {
    /// Executor levels, the root included.
    pub levels: RangeInclusive<usize>,
    /// The tree's shape.
    pub shape: Shape,
    /// `per_parent` of each non-root level.
    pub per_parent: RangeInclusive<u64>,
    /// Places, the root memory included.
    pub places: RangeInclusive<usize>,
    /// Instances a cache has per owner.
    pub cache_instances: RangeInclusive<u64>,
    /// Chance (per mille) that a far memory — a place no executor reaches,
    /// joined to the root memory by a mover the root level issues — is added
    /// in place of one of the other places.
    pub far_memory_pm: u32,
    /// Movers between the generated places, beyond the far memory's.
    pub movers: RangeInclusive<usize>,
    /// Worker levels: levels that issue an operation row.
    pub workers: RangeInclusive<usize>,
    /// A machine with a worker that does not reach [`ROOT`]: needs at least
    /// 3 levels (forced to a branched tree); worker 0 is on the main chain
    /// and reaches the root memory, worker 1 is the branch's level and
    /// reaches only a scratchpad of its own, joined to the root memory by
    /// movers the root level issues. For the laws, where bytes must move.
    pub isolated: bool,
}

impl Default for Knobs {
    fn default() -> Self {
        Knobs {
            levels: 1..=5,
            shape: Shape::Either,
            per_parent: 1..=6,
            places: 2..=7,
            cache_instances: 1..=3,
            far_memory_pm: 400,
            movers: 0..=3,
            workers: 1..=2,
            isolated: false,
        }
    }
}

/// A source of numbers over a fixed draw: wraps round, so any draw builds.
struct Draw<'a> {
    d: &'a [u32],
    at: usize,
}

impl Draw<'_> {
    fn next(&mut self) -> u64 {
        let v = self.d[self.at % self.d.len()] as u64;
        self.at += 1;
        v
    }
    fn range(&mut self, r: &RangeInclusive<u64>) -> u64 {
        r.start() + self.next() % (r.end() - r.start() + 1)
    }
    fn idx(&mut self, r: &RangeInclusive<usize>) -> usize {
        *r.start() + (self.next() as usize) % (r.end() - r.start() + 1)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() as usize) % n.max(1)
    }
    fn chance(&mut self, pm: u32) -> bool {
        (self.next() % 1000) < pm as u64
    }
}

const KINDS: [ExecKind; 6] = [
    ExecKind::System,
    ExecKind::Device,
    ExecKind::Unit,
    ExecKind::Sub,
    ExecKind::Group,
    ExecKind::Lane,
];
const NAMES: [&str; 8] = ["a", "b", "c", "d", "e", "f", "g", "h"];
static IDS: [[PlaceId; 1]; 8] = [[0], [1], [2], [3], [4], [5], [6], [7]];

fn point<T: Copy + PartialOrd>(v: T) -> Fact<T> {
    Fact::declared(v, "generated")
}

fn reach(from: ExecId, bw: u64) -> Reach {
    Reach {
        from,
        bytes_per_ns: Fact::declared(bw as f64, "generated"),
        total_bytes_per_ns: Fact::declared((bw * 4) as f64, "generated"),
        latency_ns: Fact::declared(100.0, "generated"),
        granule: 32,
    }
}

/// A machine with the levels `exec`, no place and no row: the frame every
/// generated and hand-written machine starts from.
fn blank(exec: Vec<Exec>) -> Machine {
    Machine {
        label: "generated".into(),
        exec,
        places: vec![],
        groups: vec![],
        res: vec![],
        pipes: vec![],
        ops: vec![],
        movers: vec![],
        dispatch: Dispatch {
            unit: 0,
            start: Start::Lockstep,
            start_src: Src::Declared("generated"),
            round_robin: true,
            launches: vec![],
            issue_ns: point(100.0),
            gap_ns: point(10.0),
            atomics: vec![],
            zero_ns: point(0.0),
            zero_bytes_per_ns: point(1.0),
            clock_khz: point(1_000_000.0),
            barrier_clk: point(1.0),
            grid_sync_ns: None,
            rr_jitter: None,
        },
        prims: vec![],
    }
}

/// A hand-written machine for the laws' worked cases: a root level of one
/// instance over a `core` level of `cores` instances (every core issues an
/// operation row); [`ROOT`] with `root` bytes, reached by every core; place 1,
/// a scratchpad every core addresses directly (`scratch` bytes), joined to
/// [`ROOT`] by a mover each way issued by a core.
pub fn hand(cores: u64, root: u64, scratch: u64) -> Machine {
    let exec = vec![
        Exec {
            name: "m",
            kind: ExecKind::System,
            parent: None,
            per_parent: point(1),
        },
        Exec {
            name: "c",
            kind: ExecKind::Unit,
            parent: Some(0),
            per_parent: point(cores),
        },
    ];
    let mut m = blank(exec);
    m.dispatch.unit = 1;
    m.places
        .push(explicit("r", 0, root, vec![reach(1, 8)], false));
    m.places.push(explicit("s", 1, scratch, vec![], true));
    m.movers.push(mover(0, 1, 1, "in"));
    m.movers.push(mover(1, 0, 1, "out"));
    let h: &'static [PlaceId] = &IDS[0];
    m.ops.push(Op {
        name: "a",
        exec: 1,
        lanes: 1,
        m: 1,
        n: NSet::One(1),
        k: 1,
        fa: Fmt::F32,
        fb: Fmt::F32,
        facc: Fmt::F32,
        aux: None,
        homes: [h, h, h],
        majors: [&[Major::K], &[Major::K]],
        frag: [1, 1, 1],
        latency: point(4.0),
        async_depth: 0,
        rate: point(2.0),
        eff: vec![],
        widths: &[1],
        acc_u: Fact::declared(-24, "generated"),
        acc_g: Fact::declared(0, "generated"),
    });
    m
}

/// One machine from a draw of numbers.
fn build(k: &Knobs, d: &[u32]) -> Machine {
    let mut r = Draw { d, at: 0 };
    // The level tree.
    let nlev = r.idx(&k.levels);
    let branched = k.isolated
        || match k.shape {
            Shape::Chain => false,
            Shape::Branched => true,
            Shape::Either => r.chance(500),
        } && nlev >= 3;
    let exec: Vec<Exec> = (0..nlev)
        .map(|i| Exec {
            name: NAMES[i],
            kind: KINDS[r.below(KINDS.len())],
            parent: match i {
                0 => None,
                i if branched && i == nlev - 1 => Some(0),
                i => Some(i - 1),
            },
            per_parent: point(if i == 0 { 1 } else { r.range(&k.per_parent) }),
        })
        .collect();
    let mut m = blank(exec);
    m.dispatch.unit = r.below(nlev);
    // Workers: distinct levels, each with one operation row.
    let nw = r.idx(&k.workers).min(nlev);
    let mut workers: Vec<ExecId> = Vec::new();
    if k.isolated {
        assert!(nlev >= 3, "an isolated machine needs 3 levels");
        workers = vec![1 + r.below(nlev - 2), nlev - 1];
    }
    while workers.len() < nw {
        let w = r.below(nlev);
        if !workers.contains(&w) {
            workers.push(w);
        }
    }
    // The root memory, reached by the first worker.
    let mut edges = vec![reach(workers[0], 8)];
    if r.chance(500) && !k.isolated {
        edges.push(reach(r.below(nlev), 4));
    }
    m.places.push(Place {
        name: NAMES[0],
        exec: 0,
        capacity: point(1 << 40),
        mgmt: Mgmt::Explicit,
        banking: None,
        granule: 64,
        reserve: 0,
        per_slot: 0,
        backing: None,
        reach: dedup(edges),
        direct: false,
    });
    // The other places.
    let np = r.idx(&k.places).max(2);
    let mut backable = vec![ROOT];
    let mut far = None;
    for i in 1..np {
        let name = NAMES[i % NAMES.len()];
        if far.is_none() && r.chance(k.far_memory_pm) {
            far = Some(i);
            m.places.push(explicit(name, 0, 1 << 36, vec![], false));
            continue;
        }
        let level = r.below(nlev);
        if r.chance(450) {
            // A direct scratchpad.
            let cap = 64 << r.below(8);
            m.places.push(explicit(name, level, cap, vec![], true));
            continue;
        }
        // A cache with an instance map, a backing and an edge.
        let instances = r.range(&k.cache_instances);
        let map = match r.below(3) {
            0 => InstanceMap::One,
            1 => InstanceMap::Address {
                interleave: 64 << r.below(3),
            },
            _ => InstanceMap::Executor { per: 1 },
        };
        let (level, map) = match map {
            InstanceMap::Executor { .. } => {
                // At or above the dispatch unit; `per` covers the units an
                // owner holds.
                let mut l = m.dispatch.unit;
                for _ in 0..r.below(nlev) {
                    l = m.exec[l].parent.unwrap_or(l);
                }
                let units = m.count(m.dispatch.unit, l);
                let per = units.div_ceil(instances) + r.below(2) as u64;
                (l, InstanceMap::Executor { per })
            }
            map => (level, map),
        };
        let cap = 1024 << r.below(10);
        let mut p = explicit(name, level, cap, vec![reach(level, 16)], false);
        p.mgmt = Mgmt::Cache(Box::new(Cache {
            instances: point(instances),
            map,
            replicate: false,
            line: 64,
            keep: Keep {
                cyclic: point(cap / 2 + 1),
                rotated: None,
                strided: None,
                curve: vec![],
            },
            policies: vec![],
        }));
        p.backing = Some(backable[r.below(backable.len())]);
        backable.push(m.places.len());
        m.places.push(p);
    }
    if k.isolated {
        let at = m.places.len();
        m.places
            .push(explicit("i", nlev - 1, 1 << 12, vec![], true));
        m.movers.push(mover(ROOT, at, 0, "iso-in"));
        m.movers.push(mover(at, ROOT, 0, "iso-out"));
    }
    // The far memory is joined to the root memory by a mover the root issues.
    if let Some(f) = far {
        m.movers.push(mover(ROOT, f, 0, "far-in"));
        if r.chance(500) {
            m.movers.push(mover(f, ROOT, 0, "far-out"));
        }
    }
    // Movers between places, issued by random levels.
    for j in 0..r.idx(&k.movers) {
        let (a, b) = (r.below(m.places.len()), r.below(m.places.len()));
        if a != b {
            let issuer = r.below(nlev);
            m.movers.push(mover(a, b, issuer, NAMES[j % NAMES.len()]));
        }
    }
    // One operation row for each worker: its operands in a place the worker
    // reaches directly, else in the root memory.
    for (i, &w) in workers.iter().enumerate() {
        let home = m
            .places
            .iter()
            .position(|p| p.direct && p.exec == w)
            .unwrap_or(ROOT);
        let h: &'static [PlaceId] = &IDS[home % IDS.len()];
        m.ops.push(Op {
            name: NAMES[i],
            exec: w,
            lanes: 1,
            m: 1,
            n: NSet::One(1),
            k: 1,
            fa: Fmt::F32,
            fb: Fmt::F32,
            facc: Fmt::F32,
            aux: None,
            homes: [h, h, h],
            majors: [&[Major::K], &[Major::K]],
            frag: [1, 1, 1],
            latency: point(4.0),
            async_depth: 0,
            rate: point(2.0 + i as f64),
            eff: vec![],
            widths: &[1],
            acc_u: Fact::declared(-24, "generated"),
            acc_g: Fact::declared(0, "generated"),
        });
    }
    m
}

fn dedup(mut v: Vec<Reach>) -> Vec<Reach> {
    v.dedup_by_key(|r| r.from);
    v
}

fn explicit(name: &'static str, exec: ExecId, cap: u64, reach: Vec<Reach>, direct: bool) -> Place {
    Place {
        name,
        exec,
        capacity: point(cap),
        mgmt: Mgmt::Explicit,
        banking: None,
        granule: 4,
        reserve: 0,
        per_slot: 0,
        backing: None,
        reach,
        direct,
    }
}

fn mover(from: PlaceId, to: PlaceId, issuer: ExecId, name: &'static str) -> Mover {
    Mover {
        name,
        from,
        to,
        issuer,
        kind: MoverKind::Lane {
            bytes: 16,
            asynchronous: false,
        },
        converts: false,
        policies: vec![],
    }
}

/// The strategy of generated machines under `k`.
pub fn machines_with(k: Knobs) -> impl Strategy<Value = Machine> {
    prop::collection::vec(any::<u32>(), 256).prop_map(move |d| build(&k, &d))
}

/// The strategy of generated machines under the default [`Knobs`].
pub fn machines() -> impl Strategy<Value = Machine> {
    machines_with(Knobs::default())
}

/// The levels that issue an operation row.
pub fn workers(m: &Machine) -> Vec<ExecId> {
    let mut w: Vec<ExecId> = m.ops.iter().map(|o| o.exec).collect();
    w.sort_unstable();
    w.dedup();
    w
}

/// A level of [`workers`] that reaches [`ROOT`] directly (every generated
/// machine has one).
pub fn root_worker(m: &Machine) -> ExecId {
    let edges = m.reach_edges(ROOT);
    *workers(m)
        .iter()
        .find(|&&w| edges.iter().any(|e| e.from == w))
        .expect("every generated machine has a worker reaching the root memory")
}

/// The same machine with every `ExecKind`, level and place name and the
/// label replaced (by `seed`): nothing the graph answers may change.
pub fn scrambled(m: &Machine, seed: usize) -> Machine {
    let mut s = m.clone();
    for (i, e) in s.exec.iter_mut().enumerate() {
        e.kind = KINDS[(i + seed + 1) % KINDS.len()];
        e.name = NAMES[(i + seed + 3) % NAMES.len()];
    }
    for (i, p) in s.places.iter_mut().enumerate() {
        p.name = NAMES[(i + seed + 5) % NAMES.len()];
    }
    s.label = format!("scrambled {seed}");
    s
}
