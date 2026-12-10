//! ADR-0055 D1: the machine as a graph — unit tests on the toy machine (16
//! units × 4 subs × 8 groups × 32 lanes; registers a lane, shared memory a
//! unit, an L2 and a memory at the device), and one test for each way a
//! machine fails [`Machine::check`] (on a machine with exactly that defect).

mod toy;

use mapal_place::*;
use toy::{L2, MEM, REGS, SMEM};

const DEVICE: ExecId = 0;
const UNIT: ExecId = 1;
const SUB: ExecId = 2;
const GROUP: ExecId = 3;
const LANE: ExecId = 4;

fn toy() -> Machine {
    toy::machine(&[1.0; 9])
}

fn at(level: ExecId, index: u64) -> ExecAt {
    ExecAt { level, index }
}

fn pa(place: PlaceId, index: u64) -> PlaceAt {
    PlaceAt { place, index }
}

/// The toy with a backing under the L2 and two movers.
fn linked() -> Machine {
    let mut m = toy();
    m.places[L2].backing = Some(MEM);
    for (name, from, to, issuer) in [("fill", L2, SMEM, UNIT), ("load", SMEM, REGS, SUB)] {
        m.movers.push(Mover {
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
        });
    }
    m
}

/// The toy's L2 as an executor-mapped cache of `instances`, `per` units each,
/// owned by `owner`.
fn mapped(owner: ExecId, instances: u64, map: InstanceMap) -> Machine {
    let mut m = toy();
    m.places[L2].exec = owner;
    m.places[L2].reach[0].from = owner;
    m.places[L2].reach.truncate(1);
    let Mgmt::Cache(c) = &mut m.places[L2].mgmt else {
        unreachable!()
    };
    c.instances = Fact::queried(instances);
    c.map = map;
    m
}

#[test]
fn the_toy_is_a_graph() {
    assert_eq!(toy().check(), vec![]);
    assert_eq!(linked().check(), vec![]);
}

#[test]
fn instance_counts_multiply_per_parent_to_the_root() {
    let m = toy();
    let n: Vec<u64> = (0..5).map(|e| m.instances(e)).collect();
    assert_eq!(n, [1, 16, 64, 512, 16384]);
    assert_eq!(m.place_instances(REGS), 16384);
    assert_eq!(m.place_instances(SMEM), 16);
    assert_eq!(m.place_instances(L2), 1);
    assert_eq!(mapped(UNIT, 3, InstanceMap::One).place_instances(L2), 48);
}

#[test]
fn is_above_up_and_covers() {
    let m = toy();
    assert!(m.is_above(DEVICE, LANE) && m.is_above(UNIT, UNIT) && !m.is_above(LANE, UNIT));
    let lane = at(LANE, 16383);
    assert_eq!(m.up(lane, LANE), Some(lane));
    assert_eq!(m.up(lane, GROUP), Some(at(GROUP, 511)));
    assert_eq!(m.up(lane, UNIT), Some(at(UNIT, 15)));
    assert_eq!(m.up(at(LANE, 33), UNIT), Some(at(UNIT, 0)));
    assert_eq!(m.up(at(LANE, 32 * 8 * 4), UNIT), Some(at(UNIT, 1)));
    assert_eq!(m.up(at(UNIT, 3), LANE), None);
    // Up composes.
    let via = m.up(lane, SUB).and_then(|s| m.up(s, UNIT));
    assert_eq!(via, m.up(lane, UNIT));
    // Covers: one root path, in either order; two units never.
    assert!(m.covers(at(UNIT, 15), lane) && m.covers(lane, at(UNIT, 15)));
    assert!(!m.covers(at(UNIT, 14), lane));
    assert!(!m.covers(at(UNIT, 1), at(UNIT, 2)));
    assert!(m.covers(at(DEVICE, 0), at(UNIT, 7)));
}

#[test]
fn owner_and_room() {
    let m = toy();
    assert_eq!(m.owner(pa(REGS, 77)), at(LANE, 77));
    assert_eq!(m.owner(pa(SMEM, 9)), at(UNIT, 9));
    assert_eq!(m.room(SMEM), 100 << 10);
    // A cache holds its measured keep, never its size, shared by its instances.
    assert_eq!(m.room(L2), 6 << 20);
    let c = mapped(UNIT, 2, InstanceMap::One);
    assert_eq!(c.room(L2), 3 << 20);
    assert_eq!(c.owner(pa(L2, 5)), at(UNIT, 2));
    assert_eq!(c.owner(pa(L2, 6)), at(UNIT, 3));
}

#[test]
fn reach_edges_are_explicit_ones_and_the_owner_edge() {
    let m = toy();
    let regs = m.reach_edges(REGS);
    assert_eq!(
        regs,
        vec![ReachEdge {
            from: LANE,
            to: REGS,
            facts: None
        }]
    );
    let l2: Vec<_> = m
        .reach_edges(L2)
        .iter()
        .map(|e| (e.from, e.facts.is_some()))
        .collect();
    assert_eq!(l2, [(DEVICE, true), (UNIT, true)]);
    assert_eq!(m.reach_edges(MEM).len(), 1);
}

#[test]
fn a_lane_reaches_its_registers_and_its_units_scratchpad_only() {
    let m = toy();
    let lane = at(LANE, 100);
    assert!(m.reaches(lane, pa(REGS, 100)));
    assert!(!m.reaches(lane, pa(REGS, 101)));
    let unit = m.up(lane, UNIT).unwrap();
    assert_eq!(unit, at(UNIT, 0));
    assert!(m.reaches(lane, pa(SMEM, 0)));
    assert!(!m.reaches(lane, pa(SMEM, 1)));
    // A lane in another unit.
    assert!(m.reaches(at(LANE, 32 * 8 * 4 + 5), pa(SMEM, 1)));
    // Everything reaches the device-level places; the unit reaches its own
    // scratchpad but not a lane's registers below another unit.
    assert!(m.reaches(lane, pa(L2, 0)) && m.reaches(lane, pa(MEM, 0)));
    assert!(m.reaches(at(UNIT, 3), pa(SMEM, 3)) && !m.reaches(at(UNIT, 3), pa(SMEM, 2)));
    // The unit's level is on the root path of the registers' edge (a lane):
    // it reaches the registers of the lanes it covers.
    assert!(m.reaches(at(UNIT, 0), pa(REGS, 100)));
    assert!(!m.reaches(at(UNIT, 1), pa(REGS, 100)));
}

#[test]
fn a_place_with_no_edge_is_reached_by_nobody() {
    let mut m = toy();
    m.places.push(Place {
        name: "orphan",
        exec: DEVICE,
        capacity: Fact::queried(1 << 20),
        mgmt: Mgmt::Explicit,
        banking: None,
        granule: 4,
        reserve: 0,
        per_slot: 0,
        backing: None,
        reach: vec![],
        direct: false,
    });
    let p = m.places.len() - 1;
    assert!(m.reach_edges(p).is_empty());
    for x in [at(DEVICE, 0), at(UNIT, 2), at(LANE, 5)] {
        assert!(!m.reaches(x, pa(p, 0)), "{x:?}");
        assert_eq!(m.near(x, p), None);
    }
    assert_eq!(m.check(), vec![GraphError::Unused { place: p }]);
}

#[test]
fn the_instance_maps() {
    // One: the single instance of each owner.
    let m = mapped(UNIT, 1, InstanceMap::One);
    assert!(m.reaches(at(LANE, 1064), pa(L2, 1)) && !m.reaches(at(LANE, 1064), pa(L2, 0)));
    assert_eq!(m.near(at(LANE, 1064), L2), Some(pa(L2, 1)));
    // A level above the owner has no one instance.
    assert_eq!(m.near(at(DEVICE, 0), L2), None);

    // Address: every instance is reached; the first is taken.
    let m = mapped(UNIT, 3, InstanceMap::Address { interleave: 256 });
    for k in 0..3 {
        assert!(m.reaches(at(LANE, 1064), pa(L2, 3 + k)));
    }
    assert!(!m.reaches(at(LANE, 1064), pa(L2, 0)));
    assert_eq!(m.near(at(LANE, 1064), L2), Some(pa(L2, 3)));

    // Executor: 16 units, four a cache instance.
    let m = mapped(DEVICE, 4, InstanceMap::Executor { per: 4 });
    let lane_in = |u: u64| at(LANE, u * 32 * 8 * 4 + 7);
    for u in 0..16 {
        for l in 0..4 {
            assert_eq!(
                m.reaches(lane_in(u), pa(L2, l)),
                l == u / 4,
                "unit {u} local {l}"
            );
            assert_eq!(m.reaches(at(UNIT, u), pa(L2, l)), l == u / 4);
        }
        assert_eq!(m.near(lane_in(u), L2), Some(pa(L2, u / 4)));
        assert_eq!(m.near(at(SUB, u * 4 + 3), L2), Some(pa(L2, u / 4)));
    }
    // Above the units: every instance some unit under it maps to.
    for l in 0..4 {
        assert!(m.reaches(at(DEVICE, 0), pa(L2, l)));
    }
    assert_eq!(m.near(at(DEVICE, 0), L2), None);

    // Executor under an owner that holds some units only (counted within it).
    let mut m = mapped(SUB, 2, InstanceMap::Executor { per: 1 });
    m.dispatch.unit = SUB;
    assert_eq!(m.check(), vec![]);
    // Owner sub 5 holds unit 5 alone (the unit level is the owner's): local 0.
    assert!(m.reaches(at(LANE, 5 * 256), pa(L2, 10)));
    assert!(!m.reaches(at(LANE, 5 * 256), pa(L2, 11)));
    // The unit above reaches its four subs' instances.
    assert!(m.reaches(at(UNIT, 1), pa(L2, 8)) && m.reaches(at(UNIT, 1), pa(L2, 14)));
    assert!(!m.reaches(at(UNIT, 1), pa(L2, 16)));
}

#[test]
fn executor_maps_count_units_within_the_owner() {
    // Owner = unit level, dispatch units = subs: 4 a unit, `per` 2, 2 instances.
    let mut m = mapped(UNIT, 2, InstanceMap::Executor { per: 2 });
    m.dispatch.unit = SUB;
    assert_eq!(m.check(), vec![]);
    for s in 0..8u64 {
        let local = (s % 4) / 2;
        let x = at(SUB, s);
        let u = s / 4;
        for l in 0..2 {
            assert_eq!(m.reaches(x, pa(L2, u * 2 + l)), l == local, "sub {s}");
        }
        assert_eq!(m.near(x, L2), Some(pa(L2, u * 2 + local)));
    }
    // The unit sees both of its instances.
    assert!(m.reaches(at(UNIT, 1), pa(L2, 2)) && m.reaches(at(UNIT, 1), pa(L2, 3)));
}

#[test]
fn an_executor_on_a_second_branch_reaches_no_instance_of_an_executor_map() {
    // A second branch under the device (two instances), beside the units: no
    // dispatch unit is at, above or under its instances, so the device-owned,
    // executor-mapped L2 gives them no instance — whatever their index.
    let mut m = mapped(DEVICE, 4, InstanceMap::Executor { per: 4 });
    m.exec.push(Exec {
        name: "side",
        kind: ExecKind::Unit,
        parent: Some(DEVICE),
        per_parent: Fact::queried(2),
    });
    let side = m.exec.len() - 1;
    assert_eq!(m.check(), vec![]);
    for i in 0..2 {
        let x = at(side, i);
        // The L2's edge leaves the device, on the branch's root path.
        assert!(m.covers(x, at(DEVICE, 0)));
        for l in 0..4 {
            assert!(!m.reaches(x, pa(L2, l)), "side {i} reaches local {l}");
        }
        assert_eq!(m.near(x, L2), None);
        // The device memory, explicit and owned by the device, it reaches.
        assert!(m.reaches(x, pa(MEM, 0)));
    }
    // The units' own instances are unchanged.
    assert!(m.reaches(at(UNIT, 5), pa(L2, 1)) && !m.reaches(at(UNIT, 5), pa(L2, 0)));
}

#[test]
fn moves_come_from_backing_and_movers() {
    assert_eq!(toy().moves(), vec![]);
    let m = linked();
    assert_eq!(
        m.moves(),
        vec![
            MoveEdge {
                from: MEM,
                to: L2,
                by: Issuer::Hardware
            },
            MoveEdge {
                from: L2,
                to: MEM,
                by: Issuer::Hardware
            },
            MoveEdge {
                from: L2,
                to: SMEM,
                by: Issuer::Mover(0)
            },
            MoveEdge {
                from: SMEM,
                to: REGS,
                by: Issuer::Mover(1)
            },
        ]
    );
}

#[test]
fn joins_by_hardware_and_by_issuer() {
    let m = linked();
    let es = m.moves();
    // Hardware: the owners are on one root path.
    assert!(m.joins(es[0], pa(MEM, 0), pa(L2, 0)));
    // A mover issued by a unit: its scratchpad and the L2 above it.
    assert!(m.joins(es[2], pa(L2, 0), pa(SMEM, 9)));
    // Issued by a sub: the unit's scratchpad with registers of a lane in
    // that unit, not another.
    assert!(m.joins(es[3], pa(SMEM, 0), pa(REGS, 5)));
    assert!(m.joins(es[3], pa(SMEM, 1), pa(REGS, 32 * 8 * 4 + 5)));
    assert!(!m.joins(es[3], pa(SMEM, 0), pa(REGS, 32 * 8 * 4 + 5)));
    // The edge's own places only.
    assert!(!m.joins(es[3], pa(REGS, 5), pa(SMEM, 0)));
}

#[test]
fn path_is_a_shortest_chain_of_edges() {
    let m = linked();
    assert_eq!(m.path(L2, L2), Some(vec![]));
    assert_eq!(m.path(MEM, L2).unwrap().len(), 1);
    let p = m.path(MEM, REGS).unwrap();
    assert_eq!(
        p.iter().map(|e| (e.from, e.to)).collect::<Vec<_>>(),
        [(MEM, L2), (L2, SMEM), (SMEM, REGS)]
    );
    assert_eq!(m.path(REGS, MEM), None);
    assert_eq!(toy().path(L2, MEM), None);
}

// ---- check: one test a variant (and one a kind) ----

fn defect(f: impl FnOnce(&mut Machine)) -> Vec<GraphError> {
    let mut m = toy();
    f(&mut m);
    m.check()
}

#[test]
fn check_reports_an_id_out_of_range_for_each_kind() {
    use IdKind::*;
    let id = |what, at| GraphError::Id { what, at, id: 99 };
    let cases: Vec<(IdKind, usize, Box<dyn FnOnce(&mut Machine)>)> = vec![
        (ExecParent, 1, Box::new(|m| m.exec[1].parent = Some(99))),
        (PlaceExec, 1, Box::new(|m| m.places[1].exec = 99)),
        (
            PlaceBacking,
            L2,
            Box::new(|m| m.places[L2].backing = Some(99)),
        ),
        (ReachFrom, L2, Box::new(|m| m.places[L2].reach[0].from = 99)),
        (MoverFrom, 0, Box::new(|m| m.movers[0].from = 99)),
        (MoverTo, 0, Box::new(|m| m.movers[0].to = 99)),
        (MoverIssuer, 0, Box::new(|m| m.movers[0].issuer = 99)),
        (OpExec, 0, Box::new(|m| m.ops[0].exec = 99)),
        (
            OpHome,
            0,
            Box::new(|m| m.ops[0].homes = [&[99], &[REGS], &[REGS]]),
        ),
        (DispatchUnit, 0, Box::new(|m| m.dispatch.unit = 99)),
        (
            GroupPlace,
            0,
            Box::new(|m| {
                m.groups.push(CapacityGroup {
                    places: vec![99],
                    total: Fact::queried(1),
                    shares: vec![],
                })
            }),
        ),
        (
            ResourcePlace,
            3,
            Box::new(|m| m.res[3].what = Res::Bytes(99)),
        ),
    ];
    for (what, at, f) in cases {
        let mut m = linked();
        f(&mut m);
        assert_eq!(m.check(), vec![id(what, at)], "{what:?}");
    }
}

#[test]
fn check_reports_a_parent_listed_after_its_child() {
    assert_eq!(
        defect(|m| m.exec[1].parent = Some(2)),
        vec![GraphError::ParentOrder { level: 1 }]
    );
    assert_eq!(
        defect(|m| m.exec[1].parent = Some(1)),
        vec![GraphError::ParentOrder { level: 1 }]
    );
}

#[test]
fn check_reports_a_zero_for_each_kind() {
    use ZeroKind::*;
    let z = |what, at| vec![GraphError::Zero { what, at }];
    assert_eq!(
        defect(|m| m.exec[UNIT].per_parent = Fact::queried(0)),
        z(PerParent, UNIT)
    );
    assert_eq!(
        defect(|m| m.places[SMEM].capacity = Fact::queried(0)),
        z(Capacity, SMEM)
    );
    let edit = |f: fn(&mut Cache)| {
        defect(|m| {
            let Mgmt::Cache(c) = &mut m.places[L2].mgmt else {
                unreachable!()
            };
            f(c)
        })
    };
    assert_eq!(
        edit(|c| c.instances = Fact::queried(0)),
        z(CacheInstances, L2)
    );
    assert_eq!(edit(|c| c.line = 0), z(CacheLine, L2));
    assert_eq!(
        edit(|c| c.keep.cyclic = Fact::queried(0)),
        z(KeepCyclic, L2)
    );
    assert_eq!(
        edit(|c| c.map = InstanceMap::Executor { per: 0 }),
        z(ExecutorPer, L2)
    );
}

#[test]
fn check_reports_a_fact_outside_its_interval() {
    let e = defect(|m| m.exec[UNIT].per_parent.v = 99);
    assert_eq!(
        e,
        vec![GraphError::Interval {
            name: "exec.unit.per_parent".into()
        }]
    );
    let e = defect(|m| m.places[L2].reach[0].latency_ns.v = f64::NAN);
    assert_eq!(e.len(), 1);
    assert!(matches!(&e[0], GraphError::Interval { name } if name.ends_with("lat_ns")));
}

#[test]
fn check_reports_a_backing_chain_that_returns() {
    assert_eq!(
        defect(|m| m.places[L2].backing = Some(L2)),
        vec![GraphError::BackingCycle { place: L2 }]
    );
    let two = defect(|m| {
        m.places[L2].backing = Some(MEM);
        m.places[MEM].backing = Some(L2);
    });
    assert_eq!(
        two,
        vec![
            GraphError::BackingCycle { place: L2 },
            GraphError::BackingCycle { place: MEM }
        ]
    );
    // A chain that ends is fine.
    assert_eq!(defect(|m| m.places[L2].backing = Some(MEM)), vec![]);
}

#[test]
fn check_reports_a_mover_to_itself() {
    let mut m = linked();
    m.movers[0].to = m.movers[0].from;
    assert_eq!(m.check(), vec![GraphError::SelfMove { mover: 0 }]);
}

#[test]
fn check_reports_a_reach_without_bandwidth_or_with_negative_latency() {
    let e = defect(|m| {
        m.places[MEM].reach[0].bytes_per_ns = Fact::queried(0.0);
        m.places[MEM].reach[0].total_bytes_per_ns = Fact::queried(0.0);
    });
    assert_eq!(
        e,
        vec![GraphError::Bandwidth {
            place: MEM,
            from: DEVICE
        }]
    );
    let e = defect(|m| m.places[MEM].reach[0].latency_ns = Fact::queried(-1.0));
    assert_eq!(
        e,
        vec![GraphError::Latency {
            place: MEM,
            from: DEVICE
        }]
    );
}

#[test]
fn check_reports_a_place_nobody_can_use() {
    // Its edge removed, MEM is unreached and joined to nothing.
    let e = defect(|m| m.places[MEM].reach.clear());
    assert_eq!(e, vec![GraphError::Unused { place: MEM }]);
    // A mover from a reached place joins it back.
    let mut m = linked();
    m.places[MEM].reach.clear();
    assert_eq!(m.check(), vec![]);
    // Direct is an edge.
    assert_eq!(
        defect(|m| {
            m.places[MEM].reach.clear();
            m.places[MEM].direct = true
        }),
        vec![]
    );
}

#[test]
fn check_reports_a_reach_from_a_level_on_no_root_path_with_the_owner() {
    // Root, UNIT (the toy's) and a sibling branch `side` under the device: a
    // scratchpad owned by the units with an edge from `side` is reached by no
    // pair of instances, and that edge does not make a place used.
    let e = defect(|m| {
        m.exec.push(Exec {
            name: "side",
            kind: ExecKind::Unit,
            parent: Some(DEVICE),
            per_parent: Fact::queried(2),
        });
        let side = m.exec.len() - 1;
        let r = m.places[MEM].reach[0];
        m.places[SMEM].reach.push(Reach { from: side, ..r });
    });
    assert_eq!(
        e,
        vec![GraphError::OffPath {
            place: SMEM,
            level: 5
        }]
    );
    // Alone, it is also not a use: the place stays unused.
    let e = defect(|m| {
        m.exec.push(Exec {
            name: "side",
            kind: ExecKind::Unit,
            parent: Some(DEVICE),
            per_parent: Fact::queried(2),
        });
        let r = m.places[MEM].reach[0];
        m.places[SMEM].direct = false;
        m.places[SMEM].reach = vec![Reach { from: 5, ..r }];
    });
    assert_eq!(
        e,
        vec![
            GraphError::OffPath {
                place: SMEM,
                level: 5
            },
            GraphError::Unused { place: SMEM }
        ]
    );
    assert!(e[0].to_string().contains("root path"));
}

#[test]
fn check_reports_an_executor_map_with_no_unit_or_too_few_instances() {
    let e = mapped(LANE, 1, InstanceMap::Executor { per: 1 }).check();
    assert_eq!(e, vec![GraphError::NoUnit { place: L2 }]);
    let e = mapped(DEVICE, 1, InstanceMap::Executor { per: 1 }).check();
    assert_eq!(
        e,
        vec![GraphError::ShortMap {
            place: L2,
            units: 16
        }]
    );
    // Instances times per cover the units.
    assert_eq!(
        mapped(DEVICE, 4, InstanceMap::Executor { per: 4 }).check(),
        vec![]
    );
    assert_eq!(
        mapped(DEVICE, 2, InstanceMap::Executor { per: 8 }).check(),
        vec![]
    );
    assert_eq!(
        mapped(DEVICE, 3, InstanceMap::Executor { per: 6 }).check(),
        vec![]
    );
}

#[test]
fn graph_errors_print() {
    let e = GraphError::ShortMap {
        place: 2,
        units: 16,
    };
    assert!(e.to_string().contains("16"));
    assert!(
        GraphError::Id {
            what: IdKind::MoverTo,
            at: 1,
            id: 9
        }
        .to_string()
        .contains("MoverTo")
    );
}

#[test]
fn check_rejects_cache_whose_keep_per_instance_rounds_to_zero() {
    // 4 cache instances sharing a cyclic keep of 3 bytes gives room(L2) == 0,
    // breaking `room > 0` (Lean `Machine.room_pos`).
    let mut m = mapped(DEVICE, 4, InstanceMap::Address { interleave: 64 });
    let Mgmt::Cache(c) = &mut m.places[L2].mgmt else {
        unreachable!()
    };
    c.keep.cyclic = Fact::measured(3, "tiny");
    assert_eq!(m.room(L2), 0);
    assert_eq!(
        m.check(),
        vec![GraphError::Zero {
            what: ZeroKind::KeepPerInstance,
            at: L2
        }]
    );
}
