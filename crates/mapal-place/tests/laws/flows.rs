//! Generated flows (a test instrument): 1-12 operations built in layers, each
//! reading 1-3 distinct values (inputs or earlier results) and writing 1-2,
//! bytes 1-4096 (some zero: tokens), work 0-1000; chains, fan-out, fan-in and independent paths
//! all occur. Every flow passes `Flow::check`.
#![allow(dead_code)]

use mapal_place::map::{Flow, FlowOp, Value};
use proptest::prelude::*;

use super::exec::{Fun, Prog};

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
    fn below(&mut self, n: usize) -> usize {
        (self.next() as usize) % n.max(1)
    }
    fn between(&mut self, lo: u64, hi: u64) -> u64 {
        lo + self.next() % (hi - lo + 1)
    }
}

/// How operations pick what they read.
#[derive(Clone, Copy, Debug)]
pub enum Wiring {
    /// By the draw: any earlier value.
    Any,
    /// Each operation reads the last result: a chain.
    Chain,
}

/// The knobs.
#[derive(Clone, Debug)]
pub struct FlowKnobs {
    pub ops: std::ops::RangeInclusive<usize>,
    /// Chance (per mille) that an operation is then duplicated (same
    /// function, same reads, new results): a `merge` is possible.
    pub twin_pm: u64,
    pub wiring: Option<Wiring>,
    /// Chance (per mille) that a value has zero bytes (a token): it holds
    /// nothing and only orders. Drawn from the bytes draw itself, so no other
    /// draw moves.
    pub zero_pm: u64,
}

impl Default for FlowKnobs {
    fn default() -> Self {
        FlowKnobs {
            ops: 1..=12,
            twin_pm: 150,
            wiring: None,
            zero_pm: 80,
        }
    }
}

/// A drawn size, or zero for a share of them (`zero_pm`).
fn sized(b: u64, k: &FlowKnobs) -> u64 {
    if b % 1000 < k.zero_pm { 0 } else { b }
}

fn build(k: &FlowKnobs, d: &[u32], id0: u64) -> Prog {
    let mut r = Draw { d, at: 0 };
    let n = k.ops.start() + r.below(k.ops.end() - k.ops.start() + 1);
    let ninputs = 1 + r.below(3);
    let mut values: Vec<Value> = (0..ninputs)
        .map(|_| Value {
            bytes: sized(r.between(1, 4096), k),
        })
        .collect();
    let mut ops: Vec<FlowOp> = Vec::new();
    let mut funs: Vec<Fun> = Vec::new();
    let mode = k.wiring.unwrap_or(match r.below(3) {
        0 => Wiring::Any,
        1 => Wiring::Chain,
        _ => Wiring::Any,
    });
    for i in 0..n {
        let nread = 1 + r.below(3);
        let mut reads: Vec<usize> = Vec::new();
        for j in 0..nread {
            let v = match mode {
                Wiring::Chain if j == 0 && !ops.is_empty() => {
                    *ops.last().unwrap().writes.first().unwrap()
                }
                _ => r.below(values.len()),
            };
            if !reads.contains(&v) {
                reads.push(v);
            }
        }
        let nwrite = 1 + r.below(2);
        let writes: Vec<usize> = (0..nwrite)
            .map(|_| {
                values.push(Value {
                    bytes: sized(r.between(1, 4096), k),
                });
                values.len() - 1
            })
            .collect();
        funs.push(Fun::Atom(id0 + i as u64));
        ops.push(FlowOp {
            reads,
            writes,
            work: r.between(0, 1000),
        });
        // A twin: the same function over the same reads.
        if r.next() % 1000 < k.twin_pm {
            let o = ops.last().unwrap().clone();
            let writes: Vec<usize> = o
                .writes
                .iter()
                .map(|&w| {
                    values.push(values[w]);
                    values.len() - 1
                })
                .collect();
            funs.push(funs.last().unwrap().clone());
            ops.push(FlowOp {
                reads: o.reads,
                writes,
                work: o.work,
            });
        }
    }
    let nv = values.len();
    Prog {
        flow: Flow { values, ops },
        funs,
        names: (0..nv as u64).map(|v| id0 + v).collect(),
    }
}

/// The strategy of generated programs.
pub fn progs_with(k: FlowKnobs) -> impl Strategy<Value = Prog> {
    prop::collection::vec(any::<u32>(), 128).prop_map(move |d| {
        let p = build(&k, &d, 1);
        debug_assert!(p.flow.check().is_ok());
        p
    })
}

pub fn progs() -> impl Strategy<Value = Prog> {
    progs_with(FlowKnobs::default())
}

/// Two programs and links from the first's outputs to the second's inputs
/// (each side used once, up to `links` of them; the second's function ids
/// differ from the first's).
pub fn pairs(links: usize) -> impl Strategy<Value = (Prog, Prog, Vec<(usize, usize)>)> {
    (
        progs(),
        prop::collection::vec(any::<u32>(), 128),
        prop::collection::vec(any::<u32>(), 8),
    )
        .prop_map(move |(f, d, pick)| {
            let g = build(&FlowKnobs::default(), &d, 1000);
            let link = link_of(&f.flow, &g.flow, links, &pick);
            (f, g, link)
        })
}

/// Up to `links` pairs (an output of `f`, an input of `g`), each used once.
pub fn link_of(f: &Flow, g: &Flow, links: usize, pick: &[u32]) -> Vec<(usize, usize)> {
    let mut outs = f.outputs();
    let mut ins = g.inputs();
    let mut link = Vec::new();
    for i in 0..links.min(outs.len()).min(ins.len()) {
        let a = outs.remove(pick[2 * i % pick.len()] as usize % outs.len());
        let b = ins.remove(pick[(2 * i + 1) % pick.len()] as usize % ins.len());
        // A value of zero bytes is linked only to one (a token is not data).
        if (f.values[a].bytes == 0) == (g.values[b].bytes == 0) {
            link.push((a, b));
        }
    }
    link
}

/// `g ∘ f` with its functions and names.
pub fn compose(f: &Prog, g: &Prog, link: &[(usize, usize)]) -> Prog {
    let at = f.flow.then_ids(&g.flow, link);
    let nf = f.flow.values.len();
    let mut names = f.names.clone();
    for (vg, &nm) in g.names.iter().enumerate() {
        if at[vg] >= nf {
            names.push(nm);
        }
    }
    let mut funs = f.funs.clone();
    funs.extend(g.funs.iter().cloned());
    Prog {
        flow: f.flow.then(&g.flow, link),
        funs,
        names,
    }
}
