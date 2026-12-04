//! The second review of ADR-0053 step 2b: twin lines in the two arms of
//! one guard — the same unused lines, read from the parameters, and the same
//! binding `d / p` — which CSE must keep each in its own arm.

use super::*;

/// Whether a guard's arms get twin unused lines ([`twins`]).
pub(super) fn twin() -> impl Strategy<Value = bool> {
    prop::bool::weighted(0.3)
}

/// `v` read the same in every arm: a binding or a trip's state becomes a
/// parameter (a literal or a parameter already is).
fn shared(v: &NestVal) -> NestVal {
    match v {
        NestVal::Bound(k) => NestVal::Param(k % 2 == 1),
        NestVal::Trip(b) => NestVal::Param(*b),
        v => v.clone(),
    }
}

/// `yes`: both arms of a guard that are blocks hold `a`'s unused lines,
/// read from the parameters — the same text in each arm (a nested dead
/// guard's arms are copied as they are) — and the same binding `d / p`
/// on a parameter (live twins that may trap).
pub(super) fn twins(yes: bool, mut a: NestArm, mut b: NestArm) -> (NestArm, NestArm) {
    if let (
        true,
        NestArm::Block {
            dead: da,
            num_d: na,
            div: va,
            safe: sa,
            ..
        },
        NestArm::Block {
            dead: db,
            num_d: nb,
            div: vb,
            safe: sb,
            ..
        },
    ) = (yes, &mut a, &mut b)
    {
        *va = shared(va);
        *vb = va.clone();
        (*na, *nb, *sa, *sb) = (true, true, false, false);
        let lines: Vec<NestDead> = da
            .iter()
            .map(|l| match l {
                NestDead::Div(n, v) => NestDead::Div(*n, shared(v)),
                NestDead::Total(v, k) => NestDead::Total(shared(v), *k),
                NestDead::Call(x, y) => NestDead::Call(shared(x), shared(y)),
                NestDead::Pack(x, y) => NestDead::Pack(shared(x), shared(y)),
                NestDead::Guard {
                    lhs,
                    k,
                    on_true,
                    on_false,
                } => NestDead::Guard {
                    lhs: shared(lhs),
                    k: *k,
                    on_true: on_true.clone(),
                    on_false: on_false.clone(),
                },
            })
            .collect();
        *da = lines.clone();
        *db = lines;
    }
    (a, b)
}

/// 1 when `a` and `b` are blocks holding the same non-empty unused lines
/// (`live`: binding the same `d / p` on a parameter `p` — live twins that
/// may trap).
pub(super) fn twin_pair(a: &NestArm, b: &NestArm, live: bool) -> usize {
    let (
        NestArm::Block {
            dead: da,
            num_d: na,
            div: va,
            safe: sa,
            ..
        },
        NestArm::Block {
            dead: db,
            num_d: nb,
            div: vb,
            safe: sb,
            ..
        },
    ) = (a, b)
    else {
        return 0;
    };
    usize::from(match live {
        true => *na && *nb && !sa && !sb && va == vb && matches!(va, NestVal::Param(_)),
        false => !da.is_empty() && da == db,
    })
}

/// The guards of `arm` holding twins ([`twin_pair`]), at every depth.
pub(super) fn arm_twins(arm: &NestArm, live: bool) -> usize {
    let NestArm::Block {
        dead, sibs, tail, ..
    } = arm
    else {
        return 0;
    };
    let pair =
        |a: &NestArm, b: &NestArm| twin_pair(a, b, live) + arm_twins(a, live) + arm_twins(b, live);
    let lines: usize = dead
        .iter()
        .map(|l| match l {
            NestDead::Guard {
                on_true, on_false, ..
            } => pair(on_true, on_false),
            _ => 0,
        })
        .sum();
    let inner = match &**tail {
        NestTail::Value(..) => 0,
        NestTail::Guard {
            on_true, on_false, ..
        }
        | NestTail::Loop {
            on_true, on_false, ..
        } => pair(on_true, on_false),
    };
    lines
        + inner
        + sibs
            .iter()
            .map(|g| pair(&g.on_true, &g.on_false))
            .sum::<usize>()
}
