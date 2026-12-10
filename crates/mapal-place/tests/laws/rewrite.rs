//! The meaning-keeping rewrites of a flow with its functions (law 3) and each
//! one's action on a map, partial where the map does not allow it. A test
//! instrument.

use mapal_place::map::{Flow, FlowOp};
use mapal_place::*;

use super::exec::{Fun, Prog};

#[derive(Clone, Debug)]
pub enum Kind {
    /// New operation `po[i]` and value `pv[v]` for the old ones.
    Rename { po: Vec<usize>, pv: Vec<usize> },
    /// Operation `p` (one write, `v`) into `c`, which read it.
    Fuse { p: usize, c: usize, v: usize },
    /// Operation `b` dropped for the equal `a`.
    Merge { a: usize, b: usize },
}

/// A rewritten program and where each old value went (none: gone; a dropped
/// value's `val` entry is the value that stands for it, if any).
pub struct Rw {
    pub kind: Kind,
    pub prog: Prog,
    pub val: Vec<Option<usize>>,
}

/// A seeded permutation of `0..n`.
fn perm(n: usize, mut s: u64) -> Vec<usize> {
    let mut p: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        s = super::exec::mix(s, i as u64);
        p.swap(i, (s % (i as u64 + 1)) as usize);
    }
    p
}

pub fn rename(p: &Prog, seed: u64) -> Rw {
    let (no, nv) = (p.flow.ops.len(), p.flow.values.len());
    let (po, pv) = (perm(no, seed), perm(nv, seed ^ 0x55));
    let mut values = vec![p.flow.values[0]; nv];
    let mut names = vec![0; nv];
    for v in 0..nv {
        values[pv[v]] = p.flow.values[v];
        names[pv[v]] = p.names[v];
    }
    let blank = FlowOp {
        reads: vec![],
        writes: vec![],
        work: 0,
    };
    let mut ops = vec![blank; no];
    let mut funs = vec![Fun::Atom(0); no];
    for (i, o) in p.flow.ops.iter().enumerate() {
        ops[po[i]] = FlowOp {
            reads: o.reads.iter().map(|&v| pv[v]).collect(),
            writes: o.writes.iter().map(|&v| pv[v]).collect(),
            work: o.work,
        };
        funs[po[i]] = p.funs[i].clone();
    }
    Rw {
        val: pv.iter().map(|&v| Some(v)).collect(),
        kind: Kind::Rename { po, pv },
        prog: Prog {
            flow: Flow { values, ops },
            funs,
            names,
        },
    }
}

fn drop_at<T: Clone>(v: &[T], at: &[usize]) -> Vec<T> {
    v.iter()
        .enumerate()
        .filter(|(i, _)| !at.contains(i))
        .map(|(_, x)| x.clone())
        .collect()
}

/// The renumbering that removes the entries `gone` of `0..n`.
fn shift_map(n: usize, gone: &[usize]) -> Vec<Option<usize>> {
    let mut next = 0;
    (0..n)
        .map(|i| {
            if gone.contains(&i) {
                None
            } else {
                next += 1;
                Some(next - 1)
            }
        })
        .collect()
}

/// Fuse operation `p` into the only reader of its one result.
pub fn fuse(pr: &Prog, p: usize) -> Option<Rw> {
    let f = &pr.flow;
    let [v] = f.ops[p].writes[..] else {
        return None;
    };
    let readers: Vec<usize> = (0..f.ops.len())
        .filter(|&i| f.ops[i].reads.contains(&v))
        .collect();
    let [c] = readers[..] else { return None };
    let slot = f.ops[c].reads.iter().position(|&x| x == v)?;
    if f.ops[c].reads.iter().filter(|&&x| x == v).count() != 1 || c == p {
        return None;
    }
    let vmap = shift_map(f.values.len(), &[v]);
    let nv = |x: usize| vmap[x].unwrap();
    let mut ops: Vec<FlowOp> = Vec::new();
    let mut funs: Vec<Fun> = Vec::new();
    for (i, o) in f.ops.iter().enumerate() {
        if i == p {
            continue;
        }
        let mut reads = o.reads.clone();
        let mut fun = pr.funs[i].clone();
        if i == c {
            reads.splice(slot..slot + 1, f.ops[p].reads.iter().copied());
            fun = Fun::Fused {
                outer: Box::new(fun),
                slot,
                inner: Box::new(pr.funs[p].clone()),
                arity: f.ops[p].reads.len(),
            };
        }
        ops.push(FlowOp {
            reads: reads.into_iter().map(nv).collect(),
            writes: o.writes.iter().map(|&w| nv(w)).collect(),
            work: o.work + if i == c { f.ops[p].work } else { 0 },
        });
        funs.push(fun);
    }
    Some(Rw {
        kind: Kind::Fuse { p, c, v },
        prog: Prog {
            flow: Flow {
                values: drop_at(&f.values, &[v]),
                ops,
            },
            funs,
            names: drop_at(&pr.names, &[v]),
        },
        val: vmap,
    })
}

/// Merge operation `b` into the equal `a` (same function, same reads).
pub fn merge(pr: &Prog, a: usize, b: usize) -> Option<Rw> {
    let f = &pr.flow;
    if a >= b
        || pr.funs[a] != pr.funs[b]
        || f.ops[a].reads != f.ops[b].reads
        || f.ops[a].writes.len() != f.ops[b].writes.len()
    {
        return None;
    }
    let gone: Vec<usize> = f.ops[b].writes.clone();
    let vshift = shift_map(f.values.len(), &gone);
    let mut val = vshift.clone();
    for (k, &w) in f.ops[b].writes.iter().enumerate() {
        val[w] = vshift[f.ops[a].writes[k]];
    }
    let redirect = |x: usize| -> usize {
        match gone.iter().position(|&g| g == x) {
            Some(k) => f.ops[a].writes[k],
            None => x,
        }
    };
    let nv = |x: usize| vshift[redirect(x)].unwrap();
    let mut ops = Vec::new();
    let mut funs = Vec::new();
    for (i, o) in f.ops.iter().enumerate() {
        if i == b {
            continue;
        }
        ops.push(FlowOp {
            reads: o.reads.iter().map(|&v| nv(v)).collect(),
            writes: o.writes.iter().map(|&v| nv(v)).collect(),
            work: o.work,
        });
        funs.push(pr.funs[i].clone());
    }
    Some(Rw {
        kind: Kind::Merge { a, b },
        prog: Prog {
            flow: Flow {
                values: drop_at(&f.values, &gone),
                ops,
            },
            funs,
            names: drop_at(&pr.names, &gone),
        },
        val,
    })
}

/// The stay of `v` that holds `[a, b)` at a place `x` reaches.
/// A zero-byte value has no stay and only orders (checked by producer end).
fn reads_ok(f: &Flow, m: &Machine, map: &Map, v: usize, x: ExecAt, a: Time, b: Time) -> bool {
    if f.values[v].bytes == 0 {
        return true;
    }
    map.stays[v]
        .iter()
        .any(|s| s.from <= a && if a == b { a < s.to } else { b <= s.to } && m.reaches(x, s.at))
}

impl Rw {
    /// The rewrite's action on a map of `old`, none where the map does not
    /// allow it: a fuse needs both operations on one executor instance with
    /// nothing on a covering instance between them, and every read of the
    /// fused operation to stay through its whole interval; a merge needs every
    /// reader of the dropped results to reach a stay of the kept ones, made
    /// in time.
    pub fn act(&self, m: &Machine, old: &Prog, map: &Map) -> Option<Map> {
        let f = &old.flow;
        match &self.kind {
            Kind::Rename { po, pv } => {
                let mut ops = map.ops.clone();
                for (i, o) in map.ops.iter().enumerate() {
                    ops[po[i]] = *o;
                }
                let mut stays = map.stays.clone();
                for (v, s) in map.stays.iter().enumerate() {
                    stays[pv[v]] = s.clone();
                }
                let moves = map
                    .moves
                    .iter()
                    .map(|mv| MoveAt {
                        value: pv[mv.value],
                        ..*mv
                    })
                    .collect();
                Some(Map { ops, stays, moves })
            }
            Kind::Fuse { p, c, v } => {
                let (op, oc) = (map.ops[*p], map.ops[*c]);
                if op.exec != oc.exec || op.end > oc.start {
                    return None;
                }
                let span = (op.start, oc.end);
                let between = map.ops.iter().enumerate().any(|(i, o)| {
                    i != *p
                        && i != *c
                        && o.start < o.end
                        && m.covers(o.exec, op.exec)
                        && o.start < span.1
                        && span.0 < o.end
                });
                if between {
                    return None;
                }
                let others = f.ops[*p].reads.iter().chain(&f.ops[*c].reads);
                for &r in others.filter(|&&r| r != *v) {
                    let early = flow_producer_end(f, map, r).is_none_or(|e| e <= span.0);
                    if !early || !reads_ok(f, m, map, r, op.exec, span.0, span.1) {
                        return None;
                    }
                }
                let mut ops = map.ops.clone();
                ops[*c].start = op.start;
                Some(self.drop_parts(&Map { ops, ..map.clone() }, &[*p], &[*v]))
            }
            Kind::Merge { a, b } => {
                for (k, &w) in f.ops[*b].writes.iter().enumerate() {
                    let keep = f.ops[*a].writes[k];
                    for (i, o) in f.ops.iter().enumerate() {
                        if !o.reads.contains(&w) {
                            continue;
                        }
                        let at = map.ops[i];
                        let late = map.ops[*a].end > at.start;
                        if late || !reads_ok(f, m, map, keep, at.exec, at.start, at.end) {
                            return None;
                        }
                    }
                }
                Some(self.drop_parts(map, &[*b], &f.ops[*b].writes))
            }
        }
    }

    /// `map` without the operations and values `ops` / `vals` (their stays and
    /// moves), the rest renumbered as the rewrite did.
    fn drop_parts(&self, map: &Map, ops: &[usize], vals: &[usize]) -> Map {
        Map {
            ops: drop_at(&map.ops, ops),
            stays: drop_at(&map.stays, vals),
            moves: map
                .moves
                .iter()
                .filter(|mv| !vals.contains(&mv.value))
                .map(|mv| MoveAt {
                    value: shift_map(map.stays.len(), vals)[mv.value].unwrap(),
                    ..*mv
                })
                .collect(),
        }
    }
}

fn flow_producer_end(f: &Flow, map: &Map, v: usize) -> Option<Time> {
    f.producer(v).map(|p| map.ops[p].end)
}
