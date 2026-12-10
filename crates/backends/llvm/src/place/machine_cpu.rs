//! **The CPU's translation** (ADR-0055 D5.3): a CPU [`TargetProfile`] as a
//! [`Machine`] — a graph of executors and places built from the profile's
//! facts only.
//!
//! Honesty is the rule of this file. A number the profile carries keeps its
//! source: the dispatch probe's rates are `Measured` (a dispatch fact that
//! states the pool width it was measured at), the geometry the host read is
//! `Queried` (`TargetProfile::host`), a hand profile's geometry and dispatch
//! fact are `Declared`. A number it does not carry is a `Nominal` fact with a wide
//! interval and its reason; a fact with no honest nominal is left out
//! (`pipes`, `prims` and `atomics` are empty). Nothing here names a part.
//!
//! **Open:** no matrix-unit (SME) row yet — the profile's `sme` facts are not
//! translated; `Cache::line` has no provenance field, so a cache's line is
//! the L1D's where the profile carries one, else 64 (a placeholder);
//! and no lowering is declared for these rows (ADR-0055 D5.3), so nothing
//! searches on this machine.

use super::*;
use mapal_place::PlaceId;

/// The citation of the dispatch probe's numbers.
const PROBE: &str = "host dispatch probe";

/// The CPU machine's memory: place id 0 (the first place it lists), where a
/// program's data begins and its results go ([`super::flow::home_of`]).
pub const RAM: PlaceId = 0;

/// The CPU machine's clock: declared, so every rate is "per ns" (a CPU's
/// clock varies with load and part; the model does not read one).
const CLOCK_KHZ: f64 = 1.0e6;

/// Place ids as the `'static` slices an operation row's homes are: `ram`,
/// up to three caches, then `vregs` (id 2 to 4).
static IDS: [PlaceId; 5] = [0, 1, 2, 3, 4];
/// `[vregs, innermost cache]` by the innermost cache's id (`vregs` follows it).
static VREGS_AND_INNER: [[PlaceId; 2]; 4] = [[1, 0], [2, 1], [3, 2], [4, 3]];

/// A cache's level: its size, where it sits, and the facts placement reads.
struct Level {
    name: &'static str,
    exec: usize,
    capacity: Fact<u64>,
    cache: Cache,
    reach: Reach,
}

/// `per`'s aggregate over `cores` instances, unmeasured: between one
/// instance's rate and every instance's.
fn aggregate(per: Fact<f64>, cores: u64) -> Fact<f64> {
    Fact::nominal(
        per.v * cores as f64,
        per.lo,
        per.hi * cores as f64,
        "the aggregate over the cores is unmeasured: one core's rate up to every core's",
    )
}

/// **The machine of a CPU profile.** Levels `machine → core → thread →
/// vector → lane`; places `vregs`, the L1D (when the profile carries it), the
/// L2, the L3 (when the host's topology gives it) and `ram`; one operation row
/// (the FMA lane); the vector load and store; the pool's dispatch.
pub(super) fn cpu_machine(p: &TargetProfile) -> Machine {
    let queried = p.host.is_some_and(|h| h.queried);
    // A geometry fact: queried where the host read it, else the profile's
    // own statement.
    let geo = |v: u64| -> Fact<u64> {
        match queried {
            true => Fact::queried(v),
            false => Fact::declared(v, "the profile"),
        }
    };
    // A dispatch fact's numbers: the probe's (`Measured`) where the probe
    // stated the pool width it measured at (`DispatchCost::lanes > 0`, the
    // host's own calibration); else the hand profile's statement (`lanes:
    // 0` — measured elsewhere, or a placeholder or a lever, it does not say).
    let probe = |v: f64| match p.dispatch.is_some_and(|d| d.lanes > 0) {
        true => Fact::measured(v, PROBE),
        false => Fact::declared(v, "the profile's dispatch fact"),
    };
    // A rate of the dispatch fact is one pool lane's (one logical CPU), the
    // machine states it per core: with `smt` lanes a core, it is marked, from
    // one lane's rate to all of a core's lanes.
    let smt = p.smt.max(1);
    let per_core = |v: f64| -> Fact<f64> {
        let one = probe(v);
        if smt == 1 {
            return one;
        }
        let whose = match one.src {
            Src::Measured(_) => "the probe's",
            _ => "the profile's",
        };
        let how = Box::leak(
            format!("{whose} rate of one pool lane; a core holds {smt} lanes").into_boxed_str(),
        );
        Fact::derived(v, v, v * smt as f64, how)
    };

    // ---- executors ---------------------------------------------------------
    // The host's topology first, then the pool the probe measured over its
    // lanes per core, then a nominal.
    let cores: Fact<u64> = match (p.host, p.cores()) {
        (Some(h), _) => geo(h.cores.max(1)),
        (None, Some(c)) => Fact::derived(c, c, c, "pool lanes / smt"),
        (None, None) => Fact::nominal(1, 1, 1024, "bound at load, ADR-0055 D4"),
    };
    let (e_machine, e_core, e_thread, e_vector, e_lane) = (0, 1, 2, 3, 4);
    let exec = vec![
        Exec {
            name: "machine",
            kind: ExecKind::Device,
            parent: None,
            per_parent: Fact::declared(1, "one machine"),
        },
        Exec {
            name: "core",
            kind: ExecKind::Unit,
            parent: Some(e_machine),
            per_parent: cores,
        },
        Exec {
            name: "thread",
            kind: ExecKind::Sub,
            parent: Some(e_core),
            per_parent: geo(p.smt.max(1)),
        },
        Exec {
            name: "vector",
            kind: ExecKind::Group,
            parent: Some(e_thread),
            per_parent: Fact::declared(1, "one vector unit a thread"),
        },
        Exec {
            name: "lane",
            kind: ExecKind::Lane,
            parent: Some(e_vector),
            per_parent: geo((p.vec_bytes / 4).max(1)),
        },
    ];
    let n_cores = cores.v.max(1);

    // ---- places, outermost first -------------------------------------------
    let ns = |v: f64, lo: f64, hi: f64| {
        Fact::nominal(v, lo, hi, "latency unmeasured: an order of magnitude")
    };
    let vb = p.vec_bytes.max(1) as f64;
    let line = p.l1d.map_or(64, |l| l.line_bytes.max(1));
    let nominal_bw = |v: f64, lo: f64, hi: f64| {
        Fact::nominal(v, lo, hi, "bandwidth unmeasured: vector loads a core a ns")
    };
    // The keep is nominal at the size: no keep sweep on a CPU yet.
    let keep = |size: u64| Keep {
        cyclic: Fact::nominal(size, size / 2, size, "no keep sweep on a CPU yet: the size"),
        rotated: None,
        strided: None,
        curve: Vec::new(),
    };
    let cache_of = |instances: Fact<u64>, map: InstanceMap, size: u64| Cache {
        instances,
        map,
        replicate: false,
        line,
        keep: keep(size),
        policies: vec![Policy::Default],
    };
    let mut places: Vec<Place> = Vec::new();
    let place = |name: &'static str,
                 exec: usize,
                 capacity: Fact<u64>,
                 mgmt: Mgmt,
                 backing: Option<PlaceId>,
                 reach: Vec<Reach>,
                 direct: bool| Place {
        name,
        exec,
        capacity,
        mgmt,
        banking: None,
        granule: line,
        reserve: 0,
        per_slot: 0,
        backing,
        reach,
        direct,
    };

    // ram: one explicit memory, reached from a core at the probe's rate.
    let ram_bw = match p.dispatch {
        Some(d) => per_core(d.bytes_per_ns as f64),
        None => Fact::nominal(
            10.0,
            1.0,
            100.0,
            "one lane's memory rate unmeasured: an order of magnitude",
        ),
    };
    let ram = places.len();
    debug_assert_eq!(ram, RAM);
    places.push(place(
        "ram",
        e_machine,
        Fact::nominal(1 << 36, 1 << 33, 1 << 42, "memory size not read"),
        Mgmt::Explicit,
        None,
        vec![Reach {
            from: e_core,
            bytes_per_ns: ram_bw,
            total_bytes_per_ns: aggregate(ram_bw, n_cores),
            latency_ns: ns(90.0, 50.0, 200.0),
            granule: line,
        }],
        false,
    ));

    // The caches, outer to inner: each backed by the one before.
    let mut chain: Vec<Level> = Vec::new();
    if let Some(h) = p.host.filter(|h| h.l3_bytes > 0) {
        let per = h.l3_cores.max(1);
        let instances = geo(h.domains.max(1));
        let bw = nominal_bw(vb / 2.0, vb / 8.0, 2.0 * vb);
        chain.push(Level {
            name: "l3",
            exec: e_machine,
            capacity: geo(h.l3_bytes * instances.v),
            cache: cache_of(
                instances,
                InstanceMap::Executor { per },
                h.l3_bytes * instances.v,
            ),
            reach: Reach {
                from: e_core,
                bytes_per_ns: bw,
                total_bytes_per_ns: aggregate(bw, n_cores),
                latency_ns: ns(15.0, 8.0, 40.0),
                granule: line,
            },
        });
    }
    let l2_bw = nominal_bw(2.0 * vb, vb / 2.0, 8.0 * vb);
    let l2_reach = Reach {
        from: e_core,
        bytes_per_ns: l2_bw,
        total_bytes_per_ns: aggregate(l2_bw, n_cores),
        latency_ns: ns(4.0, 2.0, 8.0),
        granule: line,
    };
    let l2_cores = p.l2_cores.max(1);
    let l2_level = match l2_cores {
        1 => Level {
            name: "l2",
            exec: e_core,
            capacity: geo(p.l2_bytes),
            cache: cache_of(
                Fact::declared(1, "one L2 a core"),
                InstanceMap::One,
                p.l2_bytes,
            ),
            reach: l2_reach,
        },
        per => {
            let instances = Fact::derived(
                n_cores.div_ceil(per),
                1,
                n_cores,
                "the cores over the cores one L2 serves",
            );
            Level {
                name: "l2",
                exec: e_machine,
                capacity: geo(p.l2_bytes * instances.v),
                cache: cache_of(
                    instances,
                    InstanceMap::Executor { per },
                    p.l2_bytes * instances.v,
                ),
                reach: l2_reach,
            }
        }
    };
    chain.push(l2_level);
    if let Some(l) = p.l1d {
        let l1_bw = nominal_bw(4.0 * vb, vb, 16.0 * vb);
        chain.push(Level {
            name: "l1d",
            exec: e_core,
            capacity: geo(l.bytes),
            cache: cache_of(
                Fact::declared(1, "one L1D a core"),
                InstanceMap::One,
                l.bytes,
            ),
            reach: Reach {
                from: e_core,
                bytes_per_ns: l1_bw,
                total_bytes_per_ns: aggregate(l1_bw, n_cores),
                latency_ns: ns(1.5, 1.0, 3.0),
                granule: line,
            },
        });
    }
    // Each cache is backed by the one outside it, the outermost by `ram`.
    let first = places.len();
    for (i, l) in chain.into_iter().enumerate() {
        places.push(place(
            l.name,
            l.exec,
            l.capacity,
            Mgmt::Cache(Box::new(l.cache)),
            Some(if i == 0 { ram } else { first + i - 1 }),
            vec![l.reach],
            false,
        ));
    }
    let innermost = places.len() - 1;
    let vregs = places.len();
    places.push(place(
        "vregs",
        e_thread,
        geo(p.vec_regs * p.vec_bytes),
        Mgmt::Explicit,
        None,
        vec![],
        true,
    ));

    // ---- the operation row: the FMA lane -----------------------------------
    let lanes = (p.vec_bytes / 4).max(1) as f64;
    let rate = match p.dispatch {
        Some(d) => per_core(d.flops_per_ns as f64),
        None => Fact::nominal(
            2.0 * lanes,
            lanes,
            32.0 * lanes,
            "a core's FMA rate unmeasured: one vector FMA a clock up to a wide pair of pipes",
        ),
    };
    let homes: [&'static [PlaceId]; 3] = [
        &IDS[vregs..=vregs],
        &VREGS_AND_INNER[innermost],
        &IDS[vregs..=vregs],
    ];
    let ops = vec![Op {
        name: "fma",
        exec: e_lane,
        lanes: 1,
        m: 1,
        n: NSet::One(1),
        k: 1,
        fa: Fmt::F32,
        fb: Fmt::F32,
        facc: Fmt::F32,
        aux: None,
        homes,
        majors: [&[Major::K, Major::Mn], &[Major::K, Major::Mn]],
        frag: [1, 1, 1],
        latency: Fact::nominal(4.0, 3.0, 6.0, "an FMA's latency unmeasured"),
        async_depth: 0,
        rate,
        eff: Vec::new(),
        widths: &[1],
        acc_u: Fact::declared(-24, "IEEE f32 rounding"),
        acc_g: Fact::declared(u32::MAX, "exact alignment"),
    }];

    // ---- movers: the vector load and store ----------------------------------
    let mover = |name, from, to| Mover {
        name,
        from,
        to,
        issuer: e_thread,
        kind: MoverKind::Lane {
            bytes: p.vec_bytes,
            asynchronous: false,
        },
        converts: false,
        policies: vec![Policy::Default],
    };
    let movers = vec![
        mover("vload", innermost, vregs),
        mover("vstore", vregs, innermost),
    ];

    // ---- dispatch: the pool -------------------------------------------------
    let launches = match p.dispatch {
        Some(d) => vec![LaunchCost {
            mode: LaunchMode::Plain,
            ns: probe(d.dispatch_ns as f64),
            per_slot_ps: Fact::nominal(0.0, 0.0, 2.0, "per-slot dispatch unmeasured"),
        }],
        None => Vec::new(),
    };
    let dispatch = Dispatch {
        unit: e_core,
        start: Start::Stagger,
        start_src: Src::Declared("the pool: the host wakes lanes in turn"),
        round_robin: false,
        launches,
        issue_ns: Fact::declared(0.0, "the host issues nothing to itself"),
        gap_ns: Fact::declared(0.0, "no device between two launches"),
        atomics: Vec::new(),
        zero_ns: Fact::nominal(200.0, 50.0, 2000.0, "zero pass fixed time unmeasured"),
        zero_bytes_per_ns: Fact::nominal(
            ram_bw.v,
            ram_bw.lo / 2.0,
            ram_bw.hi * 4.0,
            "zero pass rate unmeasured: a store stream near one lane's memory rate",
        ),
        clock_khz: Fact::declared(CLOCK_KHZ, "declared 1 GHz: rates are per ns"),
        barrier_clk: Fact::nominal(200.0, 50.0, 2000.0, "a pool barrier unmeasured"),
        grid_sync_ns: None,
        rr_jitter: None,
    };
    let vlanes = (p.vec_bytes / 4).max(1);
    let smt_slots = p.smt.max(1);
    let res = vec![
        Resource {
            what: Res::Slots,
            cap: geo(smt_slots),
            granule: 1,
            reserve: 0,
            per_slot: 1,
            per_lane: 0,
        },
        Resource {
            what: Res::Regs,
            cap: geo(p.vec_regs.max(8) * vlanes * smt_slots),
            granule: vlanes,
            reserve: 0,
            per_slot: 0,
            per_lane: p.vec_regs.max(8),
        },
    ];
    Machine {
        label: p.name.to_string(),
        exec,
        places,
        groups: Vec::new(),
        res,
        pipes: Vec::new(),
        ops,
        movers,
        dispatch,
        prims: Vec::new(),
    }
}
