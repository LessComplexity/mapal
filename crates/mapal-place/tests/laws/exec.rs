//! The literal run of a map (law 3's witness) and the meaning of a flow with
//! no machine. A test instrument.
//!
//! A value's hash is a function of its operation's function, the write's
//! position and the hashes of the values read; an input's hash is its name's.
//! [`execute`] runs a map as the machine would: bytes exist only where a stay
//! with a source holds them, a move copies what is at its `from` when it
//! starts (nothing, when nothing is there), an operation reads each value
//! from a place instance its executor reaches that holds it at its start and
//! fails when there is none; a computed value that ends up nowhere fails the
//! run, an input nobody reads is the input wherever it is. It does not call
//! `check`.
#![allow(dead_code)]

use mapal_place::map::Flow;
use mapal_place::*;

/// What an operation computes: an atom, or an operation fused into the one
/// reader of its result.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Fun {
    Atom(u64),
    /// `outer` with its read number `slot` replaced by `inner` applied to the
    /// next `arity` reads.
    Fused {
        outer: Box<Fun>,
        slot: usize,
        inner: Box<Fun>,
        arity: usize,
    },
}

/// A flow with what each operation computes and each value's name (an
/// input's hash is its name's).
#[derive(Clone, Debug)]
pub struct Prog {
    pub flow: Flow,
    pub funs: Vec<Fun>,
    pub names: Vec<u64>,
}

pub fn mix(a: u64, b: u64) -> u64 {
    let mut x = a ^ b.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(23);
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn apply(f: &Fun, pos: usize, args: &[u64]) -> u64 {
    match f {
        Fun::Atom(id) => args
            .iter()
            .fold(mix(*id, pos as u64 + 1), |h, &a| mix(h, a)),
        Fun::Fused {
            outer,
            slot,
            inner,
            arity,
        } => {
            let iv = apply(inner, 0, &args[*slot..*slot + *arity]);
            let mut a = args[..*slot].to_vec();
            a.push(iv);
            a.extend_from_slice(&args[*slot + *arity..]);
            apply(outer, pos, &a)
        }
    }
}

fn input_hash(name: u64) -> u64 {
    mix(name, 0x1417)
}

/// The meaning of a flow with no machine: every value's hash.
pub fn eval(p: &Prog) -> Vec<u64> {
    let mut h: Vec<Option<u64>> = vec![None; p.flow.values.len()];
    for v in p.flow.inputs() {
        h[v] = Some(input_hash(p.names[v]));
    }
    let mut done = vec![false; p.flow.ops.len()];
    loop {
        let mut grew = false;
        for (i, o) in p.flow.ops.iter().enumerate() {
            if done[i] {
                continue;
            }
            let args: Option<Vec<u64>> = o.reads.iter().map(|&v| h[v]).collect();
            if let Some(args) = args {
                for (pos, &w) in o.writes.iter().enumerate() {
                    h[w] = Some(apply(&p.funs[i], pos, &args));
                }
                done[i] = true;
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    h.into_iter()
        .map(|x| x.expect("a flow's values are all computed"))
        .collect()
}

/// The literal run. Every value's hash, or what was missing.
pub fn execute(p: &Prog, m: &Machine, map: &Map) -> Result<Vec<u64>, String> {
    let flow = &p.flow;
    let mut got: Vec<Vec<Option<u64>>> = map.stays.iter().map(|s| vec![None; s.len()]).collect();
    for v in flow.inputs() {
        for (k, s) in map.stays[v].iter().enumerate() {
            if s.from == 0 {
                got[v][k] = Some(input_hash(p.names[v]));
            }
        }
    }
    let visible = |s: &Stay, t: Time| s.from <= t && t < s.to;
    // A value of zero bytes has no stay: it is there once its producer has
    // run and ended (an input: always), and holds nothing else.
    let mut zero: Vec<Option<(u64, Time)>> = vec![None; flow.values.len()];
    for v in flow.inputs() {
        if flow.values[v].bytes == 0 {
            zero[v] = Some((input_hash(p.names[v]), 0));
        }
    }
    let mut done = vec![false; flow.ops.len()];
    let mut moved = vec![false; map.moves.len()];
    loop {
        let mut grew = false;
        for (i, o) in flow.ops.iter().enumerate() {
            if done[i] {
                continue;
            }
            let at = map.ops[i];
            let mut args = Vec::new();
            for &v in &o.reads {
                let found = if flow.values[v].bytes == 0 {
                    zero[v].filter(|&(_, t)| t <= at.start).map(|(h, _)| h)
                } else {
                    map.stays[v].iter().enumerate().find_map(|(k, s)| {
                        (m.reaches(at.exec, s.at) && visible(s, at.start))
                            .then(|| got[v][k])
                            .flatten()
                    })
                };
                match found {
                    Some(h) => args.push(h),
                    None => break,
                }
            }
            if args.len() < o.reads.len() {
                continue;
            }
            done[i] = true;
            grew = true;
            for (pos, &w) in o.writes.iter().enumerate() {
                let h = apply(&p.funs[i], pos, &args);
                if flow.values[w].bytes == 0 {
                    zero[w] = Some((h, at.end));
                }
                for (k, s) in map.stays[w].iter().enumerate() {
                    if s.from == at.end && m.reaches(at.exec, s.at) {
                        if got[w][k].is_some_and(|g| g != h) {
                            return Err(format!("value {w}: two different bytes in one stay"));
                        }
                        got[w][k] = Some(h);
                    }
                }
            }
        }
        for (j, mv) in map.moves.iter().enumerate() {
            if moved[j] {
                continue;
            }
            let v = mv.value;
            let src = map.stays[v].iter().enumerate().find_map(|(k, s)| {
                (s.at == mv.from && visible(s, mv.start))
                    .then(|| got[v][k])
                    .flatten()
            });
            let Some(h) = src else { continue };
            moved[j] = true;
            grew = true;
            for (k, s) in map.stays[v].iter().enumerate() {
                if s.at == mv.to && s.from == mv.end {
                    got[v][k] = Some(h);
                }
            }
        }
        if !grew {
            break;
        }
    }
    if let Some(i) = done.iter().position(|d| !d) {
        let o = &flow.ops[i];
        let miss = o.reads.iter().find(|&&v| {
            flow.values[v].bytes > 0
                && !map.stays[v].iter().enumerate().any(|(k, s)| {
                    m.reaches(map.ops[i].exec, s.at)
                        && visible(s, map.ops[i].start)
                        && got[v][k].is_some()
                })
        });
        return Err(format!(
            "operation {i} at {}: value {:?} is not at a place its executor reaches",
            map.ops[i].start, miss
        ));
    }
    // A move with no bytes at its source copied nothing: only what read its
    // destination can fail, and that is reported above.
    let inputs = flow.inputs();
    (0..flow.values.len())
        .map(|v| match got[v].iter().flatten().next() {
            _ if flow.values[v].bytes == 0 => zero[v]
                .map(|(h, _)| h)
                .ok_or_else(|| format!("value {v}: never produced")),
            Some(&h) => Ok(h),
            None if inputs.contains(&v) => Ok(input_hash(p.names[v])),
            None => Err(format!("value {v}: no bytes anywhere")),
        })
        .collect()
}
