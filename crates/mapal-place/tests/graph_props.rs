//! ADR-0055 D1's property tests, over generated machines
//! (`tests/gen/mod.rs`): the graph's answers are consistent, and none of them
//! reads a level's or place's kind, name or the label.

mod r#gen;

use r#gen::*;
use mapal_place::*;
use proptest::prelude::*;

const CASES: u32 = 384;

fn cfg() -> ProptestConfig {
    ProptestConfig {
        cases: CASES,
        failure_persistence: None,
        ..ProptestConfig::default()
    }
}

/// A sample of executor instances: for each level, a few of its instances.
fn sample_execs(m: &Machine, salt: u64) -> Vec<ExecAt> {
    let mut out = Vec::new();
    for level in 0..m.exec.len() {
        let n = m.instances(level);
        for k in 0..4u64 {
            out.push(ExecAt {
                level,
                index: (k.wrapping_mul(2654435761).wrapping_add(salt)) % n,
            });
        }
        out.push(ExecAt {
            level,
            index: n - 1,
        });
    }
    out
}

fn all_places(m: &Machine) -> Vec<PlaceAt> {
    let mut out = Vec::new();
    for place in 0..m.places.len() {
        for index in 0..m.place_instances(place) {
            out.push(PlaceAt { place, index });
        }
    }
    out
}

proptest! {
    #![proptest_config(cfg())]

    #[test]
    fn every_generated_machine_is_a_graph(m in machines()) {
        prop_assert_eq!(m.check(), vec![]);
        // The root memory is explicit, large, and reached by a worker level.
        prop_assert!(matches!(m.places[ROOT].mgmt, Mgmt::Explicit));
        let w = root_worker(&m);
        prop_assert!(m.ops.iter().any(|o| o.exec == w));
        for x in sample_execs(&m, 3) {
            if m.is_above(w, x.level) {
                let root = PlaceAt { place: ROOT, index: 0 };
                prop_assert!(m.reaches(x, root));
            }
        }
    }

    #[test]
    fn near_is_reached(m in machines(), salt in 0u64..1000) {
        let mut some = 0;
        for x in sample_execs(&m, salt) {
            for p in 0..m.places.len() {
                if let Some(q) = m.near(x, p) {
                    some += 1;
                    prop_assert_eq!(q.place, p);
                    prop_assert!(q.index < m.place_instances(p));
                    prop_assert!(m.reaches(x, q), "{:?} {:?}", x, q);
                    // The instance belongs to an owner on x's root path.
                    prop_assert!(m.covers(x, m.owner(q)));
                }
            }
        }
        // The root memory is near its worker's instances.
        let w = root_worker(&m);
        let first = ExecAt { level: w, index: 0 };
        prop_assert!(m.near(first, ROOT).is_some());
        prop_assert!(some > 0);
    }

    #[test]
    fn covers_is_symmetric_and_up_composes(m in machines(), salt in 0u64..1000) {
        let xs = sample_execs(&m, salt);
        for &a in &xs {
            prop_assert!(m.covers(a, a));
            for &b in &xs {
                prop_assert_eq!(m.covers(a, b), m.covers(b, a));
            }
            for to in 0..m.exec.len() {
                match m.up(a, to) {
                    Some(u) => {
                        prop_assert!(m.is_above(to, a.level));
                        prop_assert_eq!(u.level, to);
                        prop_assert!(u.index < m.instances(to));
                        prop_assert!(m.covers(u, a));
                        // Composes through any level between.
                        for mid in 0..m.exec.len() {
                            if let Some(v) = m.up(a, mid) {
                                if m.is_above(to, mid) {
                                    prop_assert_eq!(m.up(v, to), Some(u));
                                }
                            }
                        }
                    }
                    None => prop_assert!(!m.is_above(to, a.level)),
                }
            }
        }
    }

    #[test]
    fn path_edges_are_moves_and_chain(m in machines()) {
        let moves = m.moves();
        let mut found = 0;
        for from in 0..m.places.len() {
            for to in 0..m.places.len() {
                let Some(p) = m.path(from, to) else { continue };
                found += 1;
                prop_assert_eq!(p.is_empty(), from == to);
                let mut at = from;
                for e in &p {
                    prop_assert!(moves.contains(e));
                    prop_assert_eq!(e.from, at);
                    at = e.to;
                }
                prop_assert_eq!(at, to);
                // Shortest: no shorter chain exists through any single edge.
                if p.len() > 1 {
                    for e in moves.iter().filter(|e| e.from == from) {
                        let rest = m.path(e.to, to).map(|r| r.len() + 1);
                        prop_assert!(rest.is_none_or(|n| n >= p.len()));
                    }
                }
            }
        }
        prop_assert!(found >= m.places.len());
    }

    /// No kind, name or label is read: replacing all of them changes no
    /// answer the graph gives.
    #[test]
    fn the_graph_reads_no_kind_name_or_label(m in machines(), seed in 0usize..6, salt in 0u64..1000) {
        let s = scrambled(&m, seed);
        prop_assert_eq!(m.check(), s.check());
        prop_assert_eq!(m.moves(), s.moves());
        for e in 0..m.exec.len() {
            prop_assert_eq!(m.instances(e), s.instances(e));
        }
        for p in 0..m.places.len() {
            prop_assert_eq!(m.room(p), s.room(p));
            prop_assert_eq!(m.place_instances(p), s.place_instances(p));
            let (a, b) = (m.reach_edges(p), s.reach_edges(p));
            prop_assert_eq!(a, b);
        }
        let xs = sample_execs(&m, salt);
        for &x in &xs {
            for p in 0..m.places.len() {
                prop_assert_eq!(m.near(x, p), s.near(x, p));
            }
            for to in 0..m.exec.len() {
                prop_assert_eq!(m.up(x, to), s.up(x, to));
            }
            for q in all_places(&m).into_iter().take(40) {
                prop_assert_eq!(m.reaches(x, q), s.reaches(x, q));
                prop_assert_eq!(m.owner(q), s.owner(q));
            }
        }
        let places = all_places(&m);
        for e in m.moves() {
            for &a in places.iter().filter(|q| q.place == e.from).take(4) {
                for &b in places.iter().filter(|q| q.place == e.to).take(4) {
                    prop_assert_eq!(m.joins(e, a, b), s.joins(e, a, b));
                }
            }
        }
        for from in 0..m.places.len() {
            for to in 0..m.places.len() {
                prop_assert_eq!(m.path(from, to), s.path(from, to));
            }
        }
    }
}

/// Hardware edges join exactly the covering owners; a joined mover's issuer
/// level lies on a root path with both owners. Counted: the joins seen over
/// the cases must reach a floor (not vacuous).
#[test]
fn joins_agree_with_covering() {
    use proptest::test_runner::TestRunner;
    use std::sync::atomic::{AtomicUsize, Ordering};
    static HW: AtomicUsize = AtomicUsize::new(0);
    static MV: AtomicUsize = AtomicUsize::new(0);
    let mut runner = TestRunner::new(cfg());
    let run = runner.run(&machines(), |m| {
        let moves = m.moves();
        let places = all_places(&m);
        let (mut hw, mut mv) = (false, false);
        for e in moves.iter().filter(|e| e.by == Issuer::Hardware).take(4) {
            for &a in places.iter().filter(|q| q.place == e.from).take(6) {
                for &b in places.iter().filter(|q| q.place == e.to).take(6) {
                    let j = m.joins(*e, a, b);
                    hw |= j;
                    prop_assert_eq!(j, m.covers(m.owner(a), m.owner(b)));
                }
            }
        }
        for e in moves
            .iter()
            .filter(|e| matches!(e.by, Issuer::Mover(_)))
            .take(4)
        {
            for &a in places.iter().filter(|q| q.place == e.from).take(6) {
                for &b in places.iter().filter(|q| q.place == e.to).take(6) {
                    if m.joins(*e, a, b) {
                        mv = true;
                        let (oa, ob) = (m.owner(a), m.owner(b));
                        let Issuer::Mover(i) = e.by else {
                            unreachable!()
                        };
                        let issuer = m.movers[i].issuer;
                        // Some issuer-level instance lies on a root path with
                        // both owners (its descendants or ancestors).
                        let touches =
                            |o: ExecAt| m.is_above(issuer, o.level) || m.is_above(o.level, issuer);
                        prop_assert!(touches(oa) && touches(ob));
                    }
                }
            }
        }
        HW.fetch_add(hw as usize, Ordering::Relaxed);
        MV.fetch_add(mv as usize, Ordering::Relaxed);
        Ok(())
    });
    if let Err(e) = run {
        panic!("{e}");
    }
    let (hw, mv) = (HW.load(Ordering::Relaxed), MV.load(Ordering::Relaxed));
    eprintln!("joins: {hw} cases with a hardware join, {mv} with a mover join");
    assert!(hw >= 100 && mv >= 50, "vacuous: {hw} {mv} of {CASES}");
}

#[test]
fn the_generator_covers_its_shapes() {
    // Not vacuous: over a fixed sample the knobs' extremes all occur.
    use proptest::strategy::{Strategy, ValueTree};
    use proptest::test_runner::{Config, TestRunner};
    let mut runner = TestRunner::new(Config {
        failure_persistence: None,
        ..Config::default()
    });
    let s = machines();
    let (mut branched, mut chain, mut caches, mut far, mut movers, mut two_workers) =
        (0, 0, [0; 3], 0, 0, 0);
    let (mut lev, mut pl) = ([false; 6], [false; 8]);
    for _ in 0..400 {
        let m = s.new_tree(&mut runner).unwrap().current();
        lev[m.exec.len()] = true;
        pl[m.places.len()] = true;
        let root_children = m.exec.iter().filter(|e| e.parent == Some(0)).count();
        if root_children > 1 {
            branched += 1
        } else {
            chain += 1
        }
        for p in &m.places {
            if let Some(c) = p.cache() {
                match c.map {
                    InstanceMap::One => caches[0] += 1,
                    InstanceMap::Address { .. } => caches[1] += 1,
                    InstanceMap::Executor { .. } => caches[2] += 1,
                }
            }
        }
        far += m
            .places
            .iter()
            .enumerate()
            .any(|(i, _)| i > 0 && m.reach_edges(i).is_empty()) as u32;
        movers += !m.movers.is_empty() as u32;
        two_workers += (workers(&m).len() == 2) as u32;
    }
    assert!(branched > 10 && chain > 10, "{branched} {chain}");
    assert!(caches.iter().all(|&c| c > 20), "{caches:?}");
    assert!(
        far > 10 && movers > 50 && two_workers > 50,
        "{far} {movers} {two_workers}"
    );
    assert!(lev[1..=5].iter().all(|&b| b) && pl[2..=7].iter().all(|&b| b));
}
