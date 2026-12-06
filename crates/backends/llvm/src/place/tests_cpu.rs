//! The CPU machine (ADR-0055 D5.3): a graph for every profile, honest facts.

use super::*;
use mapal_place::Src;

/// Every profile the registry lists, `native` (the detected host, or
/// `generic` where unreadable) and this box's GPU where there is one.
fn registry() -> Vec<&'static TargetProfile> {
    crate::profile::names()
        .split(", ")
        .filter_map(crate::profile::resolve)
        .collect()
}

/// The machine of every host profile in the registry is a graph
/// (`Machine::check` empty), the detected host's included.
#[test]
fn every_cpu_machine_is_a_graph() {
    let mut bad = Vec::new();
    for p in registry().into_iter().filter(|p| p.gpu().is_none()) {
        let m = machine_of(p).expect("every profile translates");
        for e in m.check() {
            bad.push(format!("{}: {e}", p.name));
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// The machine of every GPU profile is a graph: a part with no tensor memory
/// has no `tmem` place (a place with no bytes is absent), and none of its
/// operation rows has a `tmem` home.
#[test]
fn every_gpu_machine_is_a_graph() {
    let mut bad = Vec::new();
    for p in registry().into_iter().filter(|p| p.gpu().is_some()) {
        let m = machine_of(p).expect("every profile translates");
        if m.places.len() <= TMEM {
            let homed = m
                .ops
                .iter()
                .any(|o| o.homes.iter().any(|h| h.contains(&TMEM)));
            if homed {
                bad.push(format!("{}: a tmem home on a part without it", p.name));
            }
        }
        for e in m.check() {
            bad.push(format!("{}: {e}", p.name));
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// The detected host's machine: an `l3` place whose instances times `per`
/// cover its cores, when the host read an L3.
#[test]
fn the_detected_host_has_an_l3_covering_its_cores() {
    let p = crate::profile::resolve("native").unwrap();
    let Some(h) = p.host.filter(|h| h.l3_bytes > 0) else {
        eprintln!("no L3 read on this host: nothing to cover");
        return;
    };
    let m = machine_of(p).unwrap();
    let l3 = m.places.iter().position(|q| q.name == "l3").expect("an l3");
    let c = m.places[l3].cache().unwrap();
    let InstanceMap::Executor { per } = c.map else {
        panic!("the L3 is mapped by executor");
    };
    let cores = m.count(m.dispatch.unit, 0);
    assert!(
        per * c.instances.v >= cores,
        "{per} x {} < {cores}",
        c.instances.v
    );
    assert_eq!(c.instances.v, h.domains);
    assert!(m.check().is_empty(), "{:?}", m.check());
}

/// A hand-written host profile's machine states no `Queried` fact and a
/// `Measured` one only where the profile carries the probe's numbers.
#[test]
fn hand_profiles_claim_nothing_they_do_not_carry() {
    for p in registry()
        .into_iter()
        .filter(|p| p.gpu().is_none() && p.host.is_none())
    {
        let m = machine_of(p).unwrap();
        for r in m.rows() {
            assert!(
                !matches!(r.src, Src::Queried),
                "{}: {} is queried on a hand profile",
                p.name,
                r.name
            );
            if matches!(r.src, Src::Measured(_)) {
                assert!(p.dispatch.is_some(), "{}: {} measured", p.name, r.name);
                assert!(
                    [
                        "op.fma.rate",
                        "place.ram.reach.core.bw",
                        "dispatch.launch.Plain.ns"
                    ]
                    .contains(&r.name.as_str()),
                    "{}: {} is measured but the probe gives no such number",
                    p.name,
                    r.name
                );
            }
        }
        assert_eq!(
            m.places.iter().any(|q| q.name == "l3"),
            false,
            "{}: an L3 without a read",
            p.name
        );
    }
}

/// A dispatch fact's numbers are the machine's where the profile has them
/// (their source: [`a_hand_dispatch_fact_is_the_profiles_not_the_probes`]).
#[test]
fn the_probe_numbers_reach_the_machine() {
    let p = registry()
        .into_iter()
        .find(|p| p.gpu().is_none() && p.host.is_none() && p.dispatch.is_some())
        .expect("a hand profile carries a dispatch fact");
    let d = p.dispatch.unwrap();
    let m = machine_of(p).unwrap();
    assert_eq!(m.ops[0].rate.v, d.flops_per_ns as f64);
    assert!(!m.ops[0].rate.marked());
    let ram = m.places.iter().find(|q| q.name == "ram").unwrap();
    assert_eq!(ram.reach[0].bytes_per_ns.v, d.bytes_per_ns as f64);
    assert_eq!(
        m.launch(LaunchMode::Plain).unwrap().ns.v,
        d.dispatch_ns as f64
    );
    // Without it, the same rows are nominal and wide.
    let g = crate::profile::resolve("generic").unwrap();
    let n = machine_of(g).unwrap();
    assert!(n.ops[0].rate.marked() && n.ops[0].rate.lo < n.ops[0].rate.hi);
    assert!(n.launch(LaunchMode::Plain).is_none());
}

/// Only the host dispatch probe's numbers are `Measured`: the probe states
/// the pool width it measured at (`DispatchCost::lanes > 0`); a hand
/// profile's dispatch fact (`lanes: 0`) is the profile's statement — on
/// `raptorlake-inline` a placeholder rate and a measurement lever.
#[test]
fn a_hand_dispatch_fact_is_the_profiles_not_the_probes() {
    let hand: Vec<&TargetProfile> = registry()
        .into_iter()
        .filter(|p| p.gpu().is_none() && p.dispatch.is_some_and(|d| d.lanes == 0))
        .collect();
    assert!(hand.iter().any(|p| p.name == "raptorlake-inline"));
    for p in hand {
        let m = machine_of(p).unwrap();
        for r in m.rows() {
            assert!(
                !matches!(r.src, Src::Measured(_)),
                "{}: {} is not the probe's",
                p.name,
                r.name
            );
        }
        let d = p.dispatch.unwrap();
        assert_eq!(m.ops[0].rate.v, d.flops_per_ns as f64);
        assert!(matches!(m.ops[0].rate.src, Src::Declared(_)));
        // The same numbers from the probe are measured.
        let probed = TargetProfile {
            dispatch: Some(crate::profile::DispatchCost { lanes: 8, ..d }),
            ..*p
        };
        let m = machine_of(&probed).unwrap();
        let measured: Vec<String> = m
            .rows()
            .into_iter()
            .filter(|r| matches!(r.src, Src::Measured(_)))
            .map(|r| r.name)
            .collect();
        assert_eq!(
            measured,
            [
                "place.ram.reach.core.bw",
                "op.fma.rate",
                "dispatch.launch.Plain.ns"
            ],
            "{}",
            p.name
        );
    }
}

/// An SMT profile (`smt > 1`): the dispatch fact's rates are one pool lane's,
/// the machine states them per core, marked, from one lane's rate to a core's
/// lanes; the cores are the pool's lanes over `smt`, derived. With `smt == 1`
/// they stay the probe's.
#[test]
fn an_smt_profile_states_the_lane_rates_per_core() {
    let base = registry()
        .into_iter()
        .find(|p| p.gpu().is_none() && p.host.is_none() && p.dispatch.is_some())
        .expect("a hand profile carries a dispatch fact");
    let d = crate::profile::DispatchCost {
        lanes: 8,
        ..base.dispatch.unwrap()
    };
    let one = TargetProfile {
        smt: 1,
        dispatch: Some(d),
        ..*base
    };
    let m = machine_of(&one).unwrap();
    assert!(matches!(m.ops[0].rate.src, Src::Measured(_)));
    assert_eq!(m.exec[1].per_parent.v, 8);
    let two = TargetProfile { smt: 2, ..one };
    let m = machine_of(&two).unwrap();
    let (rate, ram) = (
        m.ops[0].rate,
        m.places.iter().find(|q| q.name == "ram").unwrap().reach[0].bytes_per_ns,
    );
    for (f, v) in [(rate, d.flops_per_ns as f64), (ram, d.bytes_per_ns as f64)] {
        assert!(f.marked(), "{:?}", f.src);
        assert_eq!((f.v, f.lo, f.hi), (v, v, v * 2.0));
        assert!(f.src.note().contains("probe") && f.src.note().contains("2 lanes"));
    }
    assert_eq!(m.exec[1].per_parent.v, 4);
    assert!(matches!(
        m.exec[1].per_parent.src,
        Src::Derived("pool lanes / smt")
    ));
    assert!(m.check().is_empty(), "{:?}", m.check());
}

/// The detected host's rows print; the marked ones are the CPU calibration
/// work list (`--nocapture`).
#[test]
fn the_detected_hosts_rows_print() {
    let p = crate::profile::resolve("native").unwrap();
    let m = machine_of(p).unwrap();
    let rows = m.rows();
    assert!(!rows.is_empty());
    for r in &rows {
        if r.src.marked() {
            eprintln!("MARKED {r}");
        }
    }
}

/// A CPU profile stops the search where it always did.
#[test]
fn the_search_declines_a_cpu_machine() {
    let g = crate::profile::resolve("generic").unwrap();
    assert!(search::machine(g).is_some());
}
