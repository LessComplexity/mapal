//! Law 4, capacity: shrinking a used place's room gives `Over` there; two
//! operations forced onto covering instances at one time give `Busy`.

use mapal_place::map::check;
use mapal_place::*;
use proptest::prelude::*;

use crate::common::place;
use crate::common::{Hits, mixed, run};
use crate::exec::Prog;
use crate::flows::progs;

const FLOOR: usize = 60;

/// The most bytes that stay at `q` at once, counted by sweeping stay starts
/// (written here, not taken from the checker).
fn peak(p: &Prog, map: &Map, q: PlaceAt) -> u64 {
    let starts: Vec<Time> = map
        .stays
        .iter()
        .flatten()
        .filter(|s| s.at == q)
        .map(|s| s.from)
        .collect();
    starts
        .into_iter()
        .map(|t| {
            (0..p.flow.values.len())
                .filter(|&v| {
                    map.stays[v]
                        .iter()
                        .any(|s| s.at == q && s.from <= t && t < s.to)
                })
                .map(|v| p.flow.values[v].bytes)
                .sum::<u64>()
        })
        .max()
        .unwrap_or(0)
}

static SHRUNK: Hits = Hits::new("a place whose room was shrunk below its peak");

#[test]
fn a_room_below_the_peak_is_over() {
    run((mixed(), progs(), any::<u64>()), |(m, p, seed)| {
        let map = place(&p.flow, &m, seed);
        let mut used: Vec<PlaceAt> = map.stays.iter().flatten().map(|s| s.at).collect();
        used.sort();
        used.dedup();
        let (q, top) = used
            .iter()
            .map(|&q| (q, peak(&p, &map, q)))
            .max_by_key(|&(_, t)| t)
            .unwrap();
        prop_assume!(top >= 1);
        let mut small = m.clone();
        let want = top - 1;
        match &mut small.places[q.place].mgmt {
            Mgmt::Explicit => small.places[q.place].capacity.v = want,
            Mgmt::Cache(c) => c.keep.cyclic.v = want * c.instances.v,
        }
        prop_assert_eq!(small.room(q.place), want);
        SHRUNK.hit();
        let vs = check(&p.flow, &small, &map);
        prop_assert!(
            vs.iter()
                .any(|v| matches!(v, Violation::Over { place, room, bytes, .. }
                if *place == q && *room == want && *bytes > want)),
            "{vs:?}"
        );
        // And with its own room it is fine.
        prop_assert!(check(&p.flow, &m, &map).is_empty());
        Ok(())
    });
    SHRUNK.floor(200);
}

static FORCED: Hits = Hits::new("two operations forced onto covering instances");
static NESTED: Hits = Hits::new("two operations forced onto different covering instances");

#[test]
fn operations_on_covering_instances_at_one_time_are_busy() {
    run((mixed(), progs(), any::<u64>()), |(m, p, seed)| {
        prop_assume!(p.flow.ops.len() >= 2);
        let mut map = place(&p.flow, &m, seed);
        let n = p.flow.ops.len();
        let a = (seed as usize) % n;
        let b = (a + 1 + (seed as usize / 3) % (n - 1)) % n;
        let (lo, hi) = (a.min(b), a.max(b));
        // `b` runs when `a` does, on `a`'s instance or an ancestor of it.
        let x = map.ops[a].exec;
        let up = m.exec[x.level].parent.and_then(|l| m.up(x, l));
        let nested = seed % 2 == 0 && up.is_some();
        map.ops[b] = OpAt {
            exec: if nested { up.unwrap() } else { x },
            start: map.ops[a].start,
            end: map.ops[a].end,
        };
        FORCED.hit();
        if nested {
            NESTED.hit();
        }
        let vs = check(&p.flow, &m, &map);
        prop_assert!(vs.contains(&Violation::Busy { a: lo, b: hi }), "{vs:?}");
        Ok(())
    });
    FORCED.floor(200);
    NESTED.floor(FLOOR);
}
