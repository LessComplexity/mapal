//! ADR-0053 step 1: generated programs whose guards nest and whose arms hold
//! trap-capable work — none of them a suite program, none designed on the
//! probes. `pick(c, d, e)` is a guard on `c` whose arms are drawn trees:
//! a value, or a block that binds a division by a parameter (`q = N / d`,
//! the arm's own work, read by what follows: the shape whose producer the
//! old re-close dropped) and ends in a nested guard whose
//! condition and arms read the arm's values (G1: the nested site and the
//! enclosing arm share `q`), or in a counted loop (one to three trips)
//! whose body is a guard on the counter with drawn arms — loop-invariant
//! work a gated in-body arm owns, the shape `LiftLoops` must not capture
//! (step 1 review: `10 / d` ran before the first trip) — nesting up to
//! three deep. Between its binding and its value a block may hold sibling
//! guards whose values it binds (`-> x`) and adds to its value, each read by
//! later siblings' conditions and arms and by the tail; their conditions may
//! read only parameters, and their arms the block's division (G1's limit:
//! a sibling site that reads work the arm keeps stays in the arm — review of
//! step 1: hoisted, it ran in the flat walk and read `q` before the arm wrote
//! it). `main` makes the
//! arguments at run time from a clock read (no compile-time evaluation
//! folds them) and prints `pick`'s value.
//!
//! A block may also hold unused lines after its binding (ADR-0053 step 2b,
//! the arm stamp): a division, a total line reading the binding (the shape
//! that kept a trap-capable producer out of its arm before the stamp), a
//! call of a helper that ignores its first argument (inlined, the line's
//! link to the arm is cut), a dead nested guard — in arms at every depth,
//! loop bodies' sites included.
//!
//! A loop's in-body guard may also be on a value the loop does not move
//! (`NestTail::Loop::on`), and every arm in a loop body may read the trip's
//! counter and running sum (`NestVal::Trip`) — in its value, its binding, its
//! unused lines and its nested guards: the step-2b review's shape, a guard
//! whose `Phi` dataflow makes loop-invariant holding a line that reads the
//! trip's state (it must run each trip its arm is taken). The loop may be
//! written `loop { … -> loop; }` or as a labeled block (`:lN { … -> :lN; }`).
//!
//! The two arms of a guard may hold twins (`twins`): the same unused lines,
//! read from the parameters — equal divisions, packs `(a, b) -> p; 10 /
//! p.1`, helper calls — and the same binding `d / p`: the second review of
//! step 2b, where CSE merged one arm's pack into the other's and the arm
//! read a value only the other fires; a binding that may trap stays in its
//! arm too (`arm_traps`), never run before the `Phi`.
//!
//! A block's tail guard may be bare (`NestTail::Guard::bare`): its
//! condition does not read the block's binding, so one of its arms alone may
//! — the binding is still written before the guard and runs where written,
//! trapping there (ADR-0053 G5, the user's decision of 2026-12-04).
//!
//! The model is the ADR's meaning: exactly one arm runs, every line written
//! in it included (used or not), and work written before a guard runs where
//! written; a division by zero traps only on the path taken, and an untaken
//! arm never traps. [`GuardNest::expect`] is that outcome.

use proptest::prelude::*;

mod twins;
use twins::{arm_twins, twin, twin_pair, twins};

/// An integer expression of a block: a parameter, an arm binding, a literal.
#[derive(Clone, Debug, PartialEq)]
pub enum NestVal {
    /// `d` or `e` (`false`: `d`).
    Param(bool),
    /// The `k`-th binding of the enclosing blocks, innermost last
    /// (resolved modulo the bindings in scope; a parameter when none).
    Bound(u8),
    Lit(i32),
    /// The enclosing loop's trip state at the trip's start: its counter
    /// (`false`) or its running sum (`true`); outside every loop body, `d`
    /// or `e`.
    Trip(bool),
}

/// A guard arm.
#[derive(Clone, Debug, PartialEq)]
pub enum NestArm {
    /// `v + k`
    Value(NestVal, i32),
    /// `{ n / div -> q; sibs; inner }`: a trap-capable binding, sibling
    /// guards bound in turn, then the block's value — a nested guard or a
    /// value — plus every sibling's. `safe`: the divisor is `(div % 3 + 4)`,
    /// in `[2, 6]` — total by the alone proof's divisor range
    /// (`BoundsProof::divisor_total`), so shared it runs where written.
    Block {
        n: i32,
        /// The numerator is the parameter `d`, not `n` (`d / div`: twin
        /// bindings in two arms are one value to CSE — a literal is an
        /// object of its own).
        num_d: bool,
        div: NestVal,
        safe: bool,
        /// Unused lines after the binding (step 2b).
        dead: Vec<NestDead>,
        sibs: Vec<NestSib>,
        tail: Box<NestTail>,
    },
}

/// An unused line of a block (`-> uN`, never read): it runs when, and only
/// when, its arm is taken.
#[derive(Clone, Debug, PartialEq)]
pub enum NestDead {
    /// `n / v -> u;`: traps when `v` is 0.
    Div(i32, NestVal),
    /// `v + k -> u;`: total; reading the block's binding, it keeps that
    /// trap-capable producer in the arm.
    Total(NestVal, i32),
    /// `(a, b) -> hdiv -> u;`: the helper ignores `a` and divides 10 by `b`.
    Call(NestVal, NestVal),
    /// `(a, b) -> p; 10 / p.1 -> u;`: a pack and a division by its `b`.
    Pack(NestVal, NestVal),
    /// `(lhs > k) -> { on_true; on_false } -> u;`: a dead nested guard.
    Guard {
        lhs: NestVal,
        k: i32,
        on_true: NestArm,
        on_false: NestArm,
    },
}

/// A sibling guard of a block: `(lhs > k) -> { on_true; on_false } -> x;`.
#[derive(Clone, Debug, PartialEq)]
pub struct NestSib {
    pub lhs: NestVal,
    pub k: i32,
    pub on_true: NestArm,
    pub on_false: NestArm,
}

/// A block's value: a value or a guard on a comparison of a value.
#[derive(Clone, Debug, PartialEq)]
pub enum NestTail {
    Value(NestVal, i32),
    /// `(q + lhs > k)`, or `(lhs > k)` when `bare`: then only the true arm
    /// reads the block's binding `q` — its scope is `q` alone (a value arm
    /// reads it), the false arm's the block's scope without `q`, and the
    /// block holds no unused line or sibling guard — and `q`,
    /// written before the guard, still runs where written (ADR-0053 G5, the
    /// user's decision of 2026-12-04): it traps there, whichever arm is
    /// taken.
    Guard {
        lhs: NestVal,
        k: i32,
        bare: bool,
        on_true: NestArm,
        on_false: NestArm,
    },
    /// `trips` trips (≥ 1) of `w = cond ? on_true : on_false; s += w`, then
    /// `s + q`: `cond` is `k == at` (`on` absent; `on_true` is never taken
    /// when `at >= trips`) or `v > k0` on the block's scope (`on`: a guard
    /// the loop does not move). The arms may read the trip's state
    /// ([`NestVal::Trip`]). `labeled`: written as a labeled block.
    Loop {
        trips: u8,
        at: u8,
        on: Option<(NestVal, i32)>,
        labeled: bool,
        on_true: NestArm,
        on_false: NestArm,
    },
}

/// One generated program.
#[derive(Clone, Debug)]
pub struct GuardNest {
    pub on_true: NestArm,
    pub on_false: NestArm,
    /// `c`, `d`, `e`.
    pub c: bool,
    pub d: i32,
    pub e: i32,
}

/// What a run gives: the printed value, or a division by zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NestOutcome {
    Value(i32),
    Trap,
}

fn val() -> impl Strategy<Value = NestVal> {
    prop_oneof![
        2 => any::<bool>().prop_map(NestVal::Param),
        2 => (0u8..4).prop_map(NestVal::Bound),
        2 => (-3i32..4).prop_map(NestVal::Lit),
        1 => any::<bool>().prop_map(NestVal::Trip),
    ]
}

/// An arm `depth` guards deep at most; `loops`: it may hold a loop (never
/// inside another loop's body: an inner loop's exit must `-> ret`, L1504).
fn arm(depth: u32, loops: bool) -> BoxedStrategy<NestArm> {
    let value = (val(), -2i32..3).prop_map(|(v, k)| NestArm::Value(v, k));
    if depth == 0 {
        return value.boxed();
    }
    let guard = (
        val(),
        -2i32..3,
        prop::bool::weighted(0.4),
        arm(depth - 1, loops),
        arm(depth - 1, loops),
        twin(),
    )
        .prop_map(|(lhs, k, bare, on_true, on_false, yes)| {
            let (on_true, on_false) = twins(yes, on_true, on_false);
            // A bare guard's true arm reads the block's binding (its scope).
            let on_true = match on_true {
                NestArm::Value(_, k) if bare => NestArm::Value(NestVal::Bound(0), k),
                arm => arm,
            };
            NestTail::Guard {
                lhs,
                k,
                bare,
                on_true,
                on_false,
            }
        });
    let simple = (val(), -2i32..3).prop_map(|(v, k)| NestTail::Value(v, k));
    let tail = if loops {
        let on = prop_oneof![
            1 => Just(None),
            1 => (val(), -2i32..3).prop_map(Some),
        ];
        let looped = (
            1u8..4,
            0u8..5,
            on,
            prop::bool::weighted(0.3),
            arm(depth - 1, false),
            arm(depth - 1, false),
        )
            .prop_map(
                |(trips, at, on, labeled, on_true, on_false)| NestTail::Loop {
                    trips,
                    at,
                    on,
                    labeled,
                    on_true,
                    on_false,
                },
            );
        prop_oneof![simple, guard, looped].boxed()
    } else {
        prop_oneof![simple, guard].boxed()
    };
    let sib = (
        val(),
        -2i32..3,
        arm(depth - 1, false),
        arm(depth - 1, false),
        twin(),
    )
        .prop_map(|(lhs, k, on_true, on_false, yes)| {
            let (on_true, on_false) = twins(yes, on_true, on_false);
            NestSib {
                lhs,
                k,
                on_true,
                on_false,
            }
        })
        .boxed();
    let sibs = prop_oneof![
        2 => Just(Vec::new()),
        2 => prop::collection::vec(sib.clone(), 1),
        1 => prop::collection::vec(sib, 2),
    ];
    let line = prop_oneof![
        3 => (prop_oneof![Just(10i32), Just(-6)], val()).prop_map(|(n, v)| NestDead::Div(n, v)),
        2 => (val(), -2i32..3).prop_map(|(v, k)| NestDead::Total(v, k)),
        1 => (val(), val()).prop_map(|(a, b)| NestDead::Call(a, b)),
        1 => (val(), val()).prop_map(|(a, b)| NestDead::Pack(a, b)),
        1 => (
            val(),
            -2i32..3,
            arm(depth - 1, false),
            arm(depth - 1, false),
            twin()
        )
            .prop_map(|(lhs, k, on_true, on_false, yes)| {
                let (on_true, on_false) = twins(yes, on_true, on_false);
                NestDead::Guard {
                    lhs,
                    k,
                    on_true,
                    on_false,
                }
            }),
    ];
    let dead = prop_oneof![
        3 => Just(Vec::new()),
        2 => prop::collection::vec(line.clone(), 1),
        1 => prop::collection::vec(line, 2),
    ];
    let block = (
        prop_oneof![Just(10i32), Just(100), Just(-7)],
        prop::bool::weighted(0.15),
        val(),
        prop::bool::weighted(0.25),
        dead,
        sibs,
        tail,
    )
        .prop_map(|(n, num_d, div, safe, mut dead, mut sibs, tail)| {
            // Before a bare tail guard the binding has no other reader: only
            // the guard's true arm reads it (ADR-0053 G5's shape).
            if matches!(tail, NestTail::Guard { bare: true, .. }) {
                dead.clear();
                sibs.clear();
            }
            NestArm::Block {
                n,
                num_d,
                div,
                safe,
                dead,
                sibs,
                tail: Box::new(tail),
            }
        });
    prop_oneof![1 => value, 3 => block].boxed()
}

/// Programs with guards nested up to three deep.
pub fn guard_nest_strategy() -> impl Strategy<Value = GuardNest> {
    (
        arm(3, true),
        arm(3, true),
        any::<bool>(),
        -1i32..3,
        -1i32..3,
        twin(),
    )
        .prop_map(|(on_true, on_false, c, d, e, yes)| {
            let (on_true, on_false) = twins(yes, on_true, on_false);
            GuardNest {
                on_true,
                on_false,
                c,
                d,
                e,
            }
        })
}

/// What a block's expressions may read: the names bound in scope,
/// outermost first, and the enclosing loop's counter and sum (in its body).
#[derive(Clone, Default)]
struct Scope {
    names: Vec<String>,
    trip: Option<[String; 2]>,
}

fn name_of(v: &NestVal, scope: &Scope) -> String {
    let names = &scope.names;
    match v {
        NestVal::Param(false) => "d".into(),
        NestVal::Param(true) => "e".into(),
        NestVal::Bound(k) if !names.is_empty() => names[*k as usize % names.len()].clone(),
        NestVal::Bound(k) => if k % 2 == 0 { "d" } else { "e" }.into(),
        NestVal::Lit(n) => format!("{n}"),
        NestVal::Trip(b) => match &scope.trip {
            Some(t) => t[usize::from(*b)].clone(),
            None => if *b { "e" } else { "d" }.into(),
        },
    }
}

fn plus(v: String, k: i32) -> String {
    match k {
        0 => v,
        k if k > 0 => format!("{v} + {k}"),
        k => format!("{v} - {}", -k),
    }
}

impl GuardNest {
    /// The program's source (formatted by the caller's `format_source`).
    pub fn src(&self) -> String {
        let mut next = 0u32;
        let mut s = String::from("fn pick(c: bool, d: i32, e: i32) -> i32 {\n    c -> {\n");
        s.push_str(&arm_src(
            &self.on_true,
            "true",
            &Scope::default(),
            &mut next,
        ));
        s.push_str(&arm_src(
            &self.on_false,
            "false",
            &Scope::default(),
            &mut next,
        ));
        s.push_str("    } -> ret;\n}\n\n");
        s.push_str("fn hdiv(x: i32, y: i32) -> i32 {\n    10 / y\n}\n\n");
        s.push_str("fn main() {\n    () -> time -> t;\n");
        s.push_str("    (t >= 0.0) -> {\n        -true-> 1;\n        -false-> 0;\n    } -> one;\n");
        let c = if self.c { "one > 0" } else { "one < 0" };
        s.push_str(&format!(
            "    ({c}, {} * one, {} * one) -> pick -> println;\n}}\n",
            self.d, self.e
        ));
        s
    }

    /// The ADR's meaning of the program on its arguments.
    pub fn expect(&self) -> NestOutcome {
        self.expect_lines(true)
    }

    /// The meaning with the unused lines run (`lines`) or not: the census
    /// of programs whose taken path traps only in an unused line.
    pub fn expect_lines(&self, lines: bool) -> NestOutcome {
        let arm = if self.c {
            &self.on_true
        } else {
            &self.on_false
        };
        match eval_arm(arm, &Env::default(), self.d, self.e, lines) {
            Some(v) => NestOutcome::Value(v),
            None => NestOutcome::Trap,
        }
    }

    /// How many guards nest in the program (both arms, all depths).
    pub fn nested(&self) -> usize {
        arm_nested(&self.on_true, false) + arm_nested(&self.on_false, false)
    }

    /// How many loops (with a guard in their body) the program holds.
    pub fn loops(&self) -> usize {
        arm_nested(&self.on_true, true) + arm_nested(&self.on_false, true)
    }

    /// How many sibling guards (bound, read by later guards) it holds.
    pub fn siblings(&self) -> usize {
        arm_sibs(&self.on_true) + arm_sibs(&self.on_false)
    }

    /// How many unused lines (step 2b) its arms hold, at every depth.
    pub fn deads(&self) -> usize {
        arm_deads(&self.on_true) + arm_deads(&self.on_false)
    }

    /// The step-2b review's shape: how many unused lines read a trip's
    /// state ([`NestVal::Trip`]) under an in-body guard the loop does not
    /// move (`NestTail::Loop::on`), at every depth of its arms.
    pub fn trip_lines(&self) -> usize {
        arm_trip_lines(&self.on_true, false) + arm_trip_lines(&self.on_false, false)
    }

    /// How many loops are written as labeled blocks.
    pub fn labeled(&self) -> usize {
        arm_labeled(&self.on_true) + arm_labeled(&self.on_false)
    }

    /// How many bare tail guards (`NestTail::Guard::bare`) follow a binding
    /// that may trap: the binding written before a guard whose condition
    /// does not read it (ADR-0053 G5's shape).
    pub fn bare(&self) -> usize {
        arm_bare(&self.on_true) + arm_bare(&self.on_false)
    }

    /// How many guards hold twin unused lines in their two arms (`live`:
    /// the same binding `d / p`) — the second review of step 2b — at every
    /// depth.
    pub fn twins(&self, live: bool) -> usize {
        twin_pair(&self.on_true, &self.on_false, live)
            + arm_twins(&self.on_true, live)
            + arm_twins(&self.on_false, live)
    }
}

/// A tail guard's arms' scopes (the source's names, the model's values:
/// `items`): the block's `inner` for both, or — `bare` — the binding at `qi`
/// alone for the true arm and `inner` without it for the false arm.
fn bare_scopes<S: Clone, T: Clone>(
    inner: &S,
    qi: usize,
    bare: bool,
    items: impl Fn(&mut S) -> &mut Vec<T>,
) -> (S, S) {
    let (mut t, mut f) = (inner.clone(), inner.clone());
    if bare {
        let q = items(&mut t)[qi].clone();
        *items(&mut t) = vec![q];
        items(&mut f).remove(qi);
    }
    (t, f)
}

/// [`GuardNest::bare`] of one arm, at every depth.
fn arm_bare(arm: &NestArm) -> usize {
    let NestArm::Block {
        safe, sibs, tail, ..
    } = arm
    else {
        return 0;
    };
    let inner = match &**tail {
        NestTail::Value(..) => 0,
        NestTail::Guard {
            bare,
            on_true,
            on_false,
            ..
        } => usize::from(*bare && !safe) + arm_bare(on_true) + arm_bare(on_false),
        NestTail::Loop {
            on_true, on_false, ..
        } => arm_bare(on_true) + arm_bare(on_false),
    };
    inner
        + sibs
            .iter()
            .map(|g| arm_bare(&g.on_true) + arm_bare(&g.on_false))
            .sum::<usize>()
}

/// The unused lines of `arm` reading a trip's state (`moved`: `arm` is in
/// the body of a loop whose in-body guard it does not move).
fn arm_trip_lines(arm: &NestArm, moved: bool) -> usize {
    let NestArm::Block {
        dead, sibs, tail, ..
    } = arm
    else {
        return 0;
    };
    let trip = |v: &NestVal| matches!(v, NestVal::Trip(_));
    let lines: usize = dead
        .iter()
        .map(|l| match l {
            NestDead::Div(_, v) | NestDead::Total(v, _) => usize::from(moved && trip(v)),
            NestDead::Call(a, b) | NestDead::Pack(a, b) => {
                usize::from(moved && (trip(a) || trip(b)))
            }
            NestDead::Guard {
                lhs,
                on_true,
                on_false,
                ..
            } => {
                usize::from(moved && trip(lhs))
                    + arm_trip_lines(on_true, moved)
                    + arm_trip_lines(on_false, moved)
            }
        })
        .sum();
    let inner = match &**tail {
        NestTail::Value(..) => 0,
        NestTail::Guard {
            on_true, on_false, ..
        } => arm_trip_lines(on_true, moved) + arm_trip_lines(on_false, moved),
        NestTail::Loop {
            on,
            on_true,
            on_false,
            ..
        } => arm_trip_lines(on_true, on.is_some()) + arm_trip_lines(on_false, on.is_some()),
    };
    lines
        + inner
        + sibs
            .iter()
            .map(|g| arm_trip_lines(&g.on_true, moved) + arm_trip_lines(&g.on_false, moved))
            .sum::<usize>()
}

/// The labeled loops of `arm`, at every depth.
fn arm_labeled(arm: &NestArm) -> usize {
    let NestArm::Block { sibs, tail, .. } = arm else {
        return 0;
    };
    let inner = match &**tail {
        NestTail::Value(..) => 0,
        NestTail::Guard {
            on_true, on_false, ..
        } => arm_labeled(on_true) + arm_labeled(on_false),
        NestTail::Loop {
            labeled,
            on_true,
            on_false,
            ..
        } => usize::from(*labeled) + arm_labeled(on_true) + arm_labeled(on_false),
    };
    inner
        + sibs
            .iter()
            .map(|g| arm_labeled(&g.on_true) + arm_labeled(&g.on_false))
            .sum::<usize>()
}

/// The unused lines of `arm`, at every depth.
fn arm_deads(arm: &NestArm) -> usize {
    let NestArm::Block {
        dead, sibs, tail, ..
    } = arm
    else {
        return 0;
    };
    let lines: usize = dead
        .iter()
        .map(|l| match l {
            NestDead::Guard {
                on_true, on_false, ..
            } => 1 + arm_deads(on_true) + arm_deads(on_false),
            _ => 1,
        })
        .sum();
    let inner = match &**tail {
        NestTail::Value(..) => 0,
        NestTail::Guard {
            on_true, on_false, ..
        }
        | NestTail::Loop {
            on_true, on_false, ..
        } => arm_deads(on_true) + arm_deads(on_false),
    };
    lines
        + inner
        + sibs
            .iter()
            .map(|g| arm_deads(&g.on_true) + arm_deads(&g.on_false))
            .sum::<usize>()
}

/// The sibling guards of `arm`, at every depth.
fn arm_sibs(arm: &NestArm) -> usize {
    let NestArm::Block { sibs, tail, .. } = arm else {
        return 0;
    };
    let inner = match &**tail {
        NestTail::Value(..) => 0,
        NestTail::Guard {
            on_true, on_false, ..
        }
        | NestTail::Loop {
            on_true, on_false, ..
        } => arm_sibs(on_true) + arm_sibs(on_false),
    };
    sibs.len()
        + inner
        + sibs
            .iter()
            .map(|g| arm_sibs(&g.on_true) + arm_sibs(&g.on_false))
            .sum::<usize>()
}

/// The nested guards (`loops`: the loops) of `arm`.
fn arm_nested(arm: &NestArm, loops: bool) -> usize {
    match arm {
        NestArm::Value(..) => 0,
        NestArm::Block { sibs, tail, .. } => {
            let sibs: usize = sibs
                .iter()
                .map(|g| {
                    usize::from(!loops)
                        + arm_nested(&g.on_true, loops)
                        + arm_nested(&g.on_false, loops)
                })
                .sum();
            sibs + match &**tail {
                NestTail::Value(..) => 0,
                NestTail::Guard {
                    on_true, on_false, ..
                } => usize::from(!loops) + arm_nested(on_true, loops) + arm_nested(on_false, loops),
                NestTail::Loop {
                    on_true, on_false, ..
                } => 1 + arm_nested(on_true, loops) + arm_nested(on_false, loops),
            }
        }
    }
}

fn arm_src(arm: &NestArm, pole: &str, scope: &Scope, next: &mut u32) -> String {
    match arm {
        NestArm::Value(v, k) => format!("-{pole}-> {};\n", plus(name_of(v, scope), *k)),
        NestArm::Block {
            n,
            num_d,
            div,
            safe,
            dead,
            sibs,
            tail,
        } => {
            let q = format!("q{next}");
            *next += 1;
            let by = match safe {
                true => format!("({} % 3 + 4)", name_of(div, scope)),
                false => name_of(div, scope),
            };
            let num = match num_d {
                true => "d".to_string(),
                false => format!("{n}"),
            };
            let mut s = format!("-{pole}-> {{\n{num} / {by} -> {q};\n");
            let mut inner = scope.clone();
            let qi = inner.names.len();
            inner.names.push(q.clone());
            for line in dead {
                let u = format!("u{next}");
                *next += 1;
                match line {
                    NestDead::Div(n, v) => {
                        s.push_str(&format!("{n} / {} -> {u};\n", name_of(v, &inner)))
                    }
                    NestDead::Total(v, k) => {
                        s.push_str(&format!("{} -> {u};\n", plus(name_of(v, &inner), *k)))
                    }
                    NestDead::Call(a, b) => s.push_str(&format!(
                        "({}, {}) -> hdiv -> {u};\n",
                        name_of(a, &inner),
                        name_of(b, &inner)
                    )),
                    NestDead::Pack(a, b) => {
                        let p = format!("p{}", &u[1..]);
                        s.push_str(&format!(
                            "({}, {}) -> {p};\n10 / {p}.1 -> {u};\n",
                            name_of(a, &inner),
                            name_of(b, &inner)
                        ))
                    }
                    NestDead::Guard {
                        lhs,
                        k,
                        on_true,
                        on_false,
                    } => {
                        s.push_str(&format!("({} > {k}) -> {{\n", name_of(lhs, &inner)));
                        s.push_str(&arm_src(on_true, "true", &inner, next));
                        s.push_str(&arm_src(on_false, "false", &inner, next));
                        s.push_str(&format!("}} -> {u};\n"));
                    }
                }
            }
            // Each sibling's value joins the scope of what follows, and the
            // block's value adds every one (no sibling is dead).
            let mut xs = String::new();
            for g in sibs {
                let x = format!("x{next}");
                *next += 1;
                s.push_str(&format!("({} > {}) -> {{\n", name_of(&g.lhs, &inner), g.k));
                s.push_str(&arm_src(&g.on_true, "true", &inner, next));
                s.push_str(&arm_src(&g.on_false, "false", &inner, next));
                s.push_str(&format!("}} -> {x};\n"));
                xs.push_str(&format!(" + {x}"));
                inner.names.push(x);
            }
            // The binding is written in the block's arm, before its tail:
            // it runs whenever that arm does, whatever reads it — the tail,
            // the nested condition, or (a bare guard) one of its arms alone
            // (ADR-0053 G5: work written before a guard runs where written)
            // — so the eager model below is exact.
            match &**tail {
                NestTail::Value(v, k) => s.push_str(&format!(
                    "{}{xs}\n",
                    plus(format!("{q} + {}", name_of(v, &inner)), *k)
                )),
                NestTail::Guard {
                    lhs,
                    k,
                    bare,
                    on_true,
                    on_false,
                } => {
                    let lhs = name_of(lhs, &inner);
                    let (t, f) = bare_scopes(&inner, qi, *bare, |sc| &mut sc.names);
                    match bare {
                        true => s.push_str(&format!("({lhs} > {k}) -> {{\n")),
                        false => s.push_str(&format!("({q} + {lhs} > {k}) -> {{\n")),
                    }
                    s.push_str(&arm_src(on_true, "true", &t, next));
                    s.push_str(&arm_src(on_false, "false", &f, next));
                    if xs.is_empty() {
                        s.push_str("}\n");
                    } else {
                        let r = format!("r{next}");
                        *next += 1;
                        s.push_str(&format!("}} -> {r};\n{r}{xs}\n"));
                    }
                }
                NestTail::Loop {
                    trips,
                    at,
                    on,
                    labeled,
                    on_true,
                    on_false,
                } => {
                    let n = *next;
                    *next += 1;
                    let cond = match on {
                        None => format!("k{n} == {at}"),
                        Some((v, k0)) => format!("{} > {k0}", name_of(v, &inner)),
                    };
                    let (open, back) = match labeled {
                        true => (format!(":l{n} {{"), format!("-> :l{n};")),
                        false => ("loop {".to_string(), "-> loop;".to_string()),
                    };
                    s.push_str(&format!(
                        "mut k{n}: i32 <- 0;\nmut s{n}: i32 <- 0;\n{open}\n(k{n} < {trips}) -> {{\n\
                         -true-> {{\n({cond}) -> {{\n"
                    ));
                    let mut body = inner.clone();
                    body.trip = Some([format!("k{n}"), format!("s{n}")]);
                    s.push_str(&arm_src(on_true, "true", &body, next));
                    s.push_str(&arm_src(on_false, "false", &body, next));
                    s.push_str(&format!(
                        "}} -> w{n};\ns{n} + w{n} -> s{n};\nk{n} + 1 -> k{n};\n{back}\n}}\n\
                         -false-> s{n} -> t{n};\n}}\n}}\nt{n} + {q}{xs}\n"
                    ));
                }
            }
            s.push_str("}\n");
            s
        }
    }
}

/// The model's [`Scope`]: the bound values and the trip's counter and sum.
#[derive(Clone, Default)]
struct Env {
    vals: Vec<i32>,
    trip: Option<[i32; 2]>,
}

fn value_of(v: &NestVal, env: &Env, d: i32, e: i32) -> i32 {
    let scope = &env.vals;
    match v {
        NestVal::Param(false) => d,
        NestVal::Param(true) => e,
        NestVal::Bound(k) if !scope.is_empty() => scope[*k as usize % scope.len()],
        NestVal::Bound(k) => {
            if k % 2 == 0 {
                d
            } else {
                e
            }
        }
        NestVal::Lit(n) => *n,
        NestVal::Trip(b) => match env.trip {
            Some(t) => t[usize::from(*b)],
            None if *b => e,
            None => d,
        },
    }
}

/// `None`: the taken path divides by zero (`lines`: its unused lines run).
fn eval_arm(arm: &NestArm, scope: &Env, d: i32, e: i32, lines: bool) -> Option<i32> {
    match arm {
        NestArm::Value(v, k) => Some(value_of(v, scope, d, e).wrapping_add(*k)),
        NestArm::Block {
            n,
            num_d,
            div,
            safe,
            dead,
            sibs,
            tail,
        } => {
            let by = match safe {
                true => value_of(div, scope, d, e).wrapping_rem(3) + 4,
                false => value_of(div, scope, d, e),
            };
            if by == 0 {
                return None;
            }
            let q = if *num_d { d } else { *n }.wrapping_div(by);
            let mut inner = scope.clone();
            let qi = inner.vals.len();
            inner.vals.push(q);
            // The unused lines run with their arm (step 2b): a trap in one
            // is the arm's.
            for line in dead.iter().filter(|_| lines) {
                match line {
                    NestDead::Div(_, v) | NestDead::Call(_, v) | NestDead::Pack(_, v) => {
                        if value_of(v, &inner, d, e) == 0 {
                            return None;
                        }
                    }
                    NestDead::Total(..) => {}
                    NestDead::Guard {
                        lhs,
                        k,
                        on_true,
                        on_false,
                    } => {
                        let taken = if value_of(lhs, &inner, d, e) > *k {
                            on_true
                        } else {
                            on_false
                        };
                        eval_arm(taken, &inner, d, e, lines)?;
                    }
                }
            }
            let mut xs = 0i32;
            for g in sibs {
                let taken = if value_of(&g.lhs, &inner, d, e) > g.k {
                    &g.on_true
                } else {
                    &g.on_false
                };
                let x = eval_arm(taken, &inner, d, e, lines)?;
                xs = xs.wrapping_add(x);
                inner.vals.push(x);
            }
            let tail = match &**tail {
                NestTail::Value(v, k) => {
                    Some(q.wrapping_add(value_of(v, &inner, d, e)).wrapping_add(*k))
                }
                NestTail::Guard {
                    lhs,
                    k,
                    bare,
                    on_true,
                    on_false,
                } => {
                    let by = value_of(lhs, &inner, d, e);
                    let lhs = if *bare { by } else { q.wrapping_add(by) };
                    let (t, f) = bare_scopes(&inner, qi, *bare, |sc| &mut sc.vals);
                    match lhs > *k {
                        true => eval_arm(on_true, &t, d, e, lines),
                        false => eval_arm(on_false, &f, d, e, lines),
                    }
                }
                NestTail::Loop {
                    trips,
                    at,
                    on,
                    on_true,
                    on_false,
                    ..
                } => {
                    let mut sum = 0i32;
                    for k in 0..*trips {
                        let pick = match on {
                            None => k == *at,
                            Some((v, k0)) => value_of(v, &inner, d, e) > *k0,
                        };
                        let taken = if pick { on_true } else { on_false };
                        let mut body = inner.clone();
                        body.trip = Some([i32::from(k), sum]);
                        sum = sum.wrapping_add(eval_arm(taken, &body, d, e, lines)?);
                    }
                    Some(sum.wrapping_add(q))
                }
            };
            tail.map(|v| v.wrapping_add(xs))
        }
    }
}
