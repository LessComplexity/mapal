//! **Cost-guided map search** (`place_best`, ADR-0055 D5.3).
//!
//! Generates valid candidate maps (parallel greedy, single-worker, and seeded
//! worker layouts), tightens each via [`Map::tighten`] (Proposition 8.1),
//! scores each with [`super::eval_map`], and returns the lowest-cost map.

use super::{
    CheckMode, Clock, Ends, FactClock, Flow, Map, MapCost, PlaceOpts, ValueId, eval_map,
    place_keeping,
};
use crate::fact::Bound;
use crate::graph::PlaceAt;
use crate::machine::Machine;

/// Default number of candidate seeds explored by [`place_best`].
const DEFAULT_SEEDS: u64 = 8;

/// Place `flow` on `m` with ends `ends` using [`FactClock`] at `bound`,
/// tightening and scoring multiple valid candidate maps to return the cheapest.
pub fn place_best(flow: &Flow, m: &Machine, ends: &Ends, bound: Bound) -> Option<(Map, MapCost)> {
    let clock = FactClock { bound };
    place_best_with(flow, m, ends, &clock, bound, DEFAULT_SEEDS)
}

/// [`place_best`] keeping extra escaping values `keep` (e.g. loop-carried next
/// states that also have readers inside the loop body) live at their target
/// place instance through the map's span.
pub fn place_best_keeping(
    flow: &Flow,
    m: &Machine,
    ends: &Ends,
    keep: &[(ValueId, PlaceAt)],
    bound: Bound,
) -> Option<(Map, MapCost)> {
    let clock = FactClock { bound };
    place_best_inner(flow, m, ends, keep, &clock, bound, DEFAULT_SEEDS)
}

/// [`place_best`] with an explicit [`Clock`] and candidate seed budget.
pub fn place_best_with(
    flow: &Flow,
    m: &Machine,
    ends: &Ends,
    clock: &dyn Clock,
    bound: Bound,
    seeds: u64,
) -> Option<(Map, MapCost)> {
    place_best_inner(flow, m, ends, &[], clock, bound, seeds)
}

fn place_best_inner(
    flow: &Flow,
    m: &Machine,
    ends: &Ends,
    keep: &[(ValueId, PlaceAt)],
    clock: &dyn Clock,
    bound: Bound,
    seeds: u64,
) -> Option<(Map, MapCost)> {
    let mut opts_list: Vec<PlaceOpts> = vec![
        PlaceOpts {
            seed: 0,
            one_worker: false,
            keep_stays: false,
        },
        PlaceOpts {
            seed: 0,
            one_worker: true,
            keep_stays: false,
        },
    ];
    for s in 1..seeds {
        opts_list.push(PlaceOpts {
            seed: s,
            one_worker: false,
            keep_stays: false,
        });
    }
    let mut best: Option<(Map, MapCost)> = None;
    for opts in opts_list {
        let Some(raw) = place_keeping(flow, m, ends, keep, clock, opts) else {
            continue;
        };
        let mut map = raw.tighten(flow, m, CheckMode::Strict);
        let old_span = raw.span();
        let new_span = map.span();
        if new_span < old_span {
            for ss in &mut map.stays {
                for s in ss {
                    if s.to == old_span {
                        s.to = new_span.max(s.from);
                    }
                }
            }
        }
        let cost = eval_map(flow, m, &map, bound);
        let better = match &best {
            None => true,
            Some((bm, bc)) => {
                cost.total_ns < bc.total_ns - 1e-9
                    || ((cost.total_ns - bc.total_ns).abs() <= 1e-9
                        && (map.span(), map.moves.len()) < (bm.span(), bm.moves.len()))
            }
        };
        if better {
            best = Some((map, cost));
        }
    }
    best
}
