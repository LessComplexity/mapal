//! ADR-0053 step 6: [`Step::EffectGuard`] — statement guards whose arms act,
//! in the core generator's closed effectful `main`, over its whole pool (the
//! DAG of scalar, tuple and array ops, helper calls, maps, folds and loops the
//! other steps build). Each is built at `main`'s print points, after the
//! prints of intermediates: on a pool `Bool`, each arm prints up to two pool
//! scalars, one arm may own a division (its value printed; with
//! `trap_free` its divisor a non-zero constant), and the false arm may be
//! missing (it passes the token). A guard neither arm of which acts is not
//! built (lowering's L1413).
//!
//! Each guard is stamped as the lowering stamps a statement guard
//! (`FnBuilder::new_guard_site`, `enter_arm`, `closing_site`; ADR-0053 step
//! 2b): its arms' prints and division are written in their arm, the pool
//! before the guard. The law ([`GuardBuild`]): the program means its
//! straight-line twin that runs only each guard's chosen arm — untaken arms
//! never print or trap, and work written before a guard runs where written
//! whichever arm is taken (ADR-0053 D7 G5, the user's decision of
//! 2026-12-04): a pool value that may trap traps there, read by an untaken
//! arm or not. The chosen arms come from a third build that prints each
//! condition instead.
//!
//! An arm reads any pool scalar, as a print or a division operand, whether
//! or not the pool may trap. Before the G5 decision, where the pool may trap
//! an arm read only values `main` printed before the guard: work written
//! before a guard that only an arm and dead code read ran by the consumer
//! closure — the dead reader kept it out of the arm and DCE, removing the
//! reader, moved it in, so a trap the raw graph met the rewritten one
//! skipped (`work_before_a_guard_a_dead_line_reads_runs_where_written`).

use std::cell::RefCell;

use mapal_ir::{FnBuilder, ObjectId};

use super::*;

/// How [`build_guards`] builds the [`Step::EffectGuard`]s.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum GuardBuild {
    /// The guards: a token `Phi` each.
    #[default]
    Guards,
    /// Each guard's condition printed (`true` / `false`), no arm.
    Conds,
    /// Each guard replaced by the arm its condition picked, straight-line.
    Chosen(Vec<bool>),
}

thread_local! {
    static MODE: RefCell<GuardBuild> = const { RefCell::new(GuardBuild::Guards) };
}

/// [`build`] with the effect guards built as `mode` says.
pub fn build_guards(prog: &Prog, mode: GuardBuild) -> Built {
    MODE.with(|m| *m.borrow_mut() = mode);
    let built = build(prog);
    MODE.with(|m| *m.borrow_mut() = GuardBuild::Guards);
    built
}

/// The conditions a [`GuardBuild::Conds`] run printed, in order: its output's
/// `true` / `false` lines (the prints of intermediates are numbers).
pub fn printed_conds(out: &str) -> Vec<bool> {
    out.lines()
        .filter_map(|l| match l {
            "true" => Some(true),
            "false" => Some(false),
            _ => None,
        })
        .collect()
}

pub(super) fn effect_guard_step() -> impl Strategy<Value = Step> {
    let prints = || prop::collection::vec(any::<u8>(), 0..=2);
    (
        any::<u8>(),
        prints(),
        prop::option::weighted(0.7, prints()),
        prop::option::weighted(0.6, (any::<u8>(), any::<u8>(), any::<bool>())),
    )
        .prop_map(|(c, on_true, on_false, div)| Step::EffectGuard {
            c,
            on_true,
            on_false,
            div,
        })
}

/// Closed effectful programs whose `main` ends in one to three
/// [`Step::EffectGuard`]s among the ordinary steps.
pub fn effect_guard_prog_strategy(trap_free: bool) -> impl Strategy<Value = Prog> {
    let main = (
        prop::collection::vec(main_step(), 0..10),
        prop::collection::vec(effect_guard_step(), 1..=3),
    )
        .prop_map(|(mut a, g)| {
            a.extend(g);
            a
        });
    prog_strategy_with(trap_free, false, main).prop_map(|mut p| {
        p.effectful = true;
        p
    })
}

/// One arm's effects on `tok`: its prints, then its division's (when it owns
/// one). The token after them.
fn arm(
    fb: &mut FnBuilder,
    ints: &[ObjectId],
    scalars: &[ObjectId],
    trap_free: bool,
    mut tok: ObjectId,
    prints: &[u8],
    div: Option<(u8, u8)>,
) -> ObjectId {
    for &s in prints {
        if let Some(v) = pick(scalars, s) {
            tok = fb.println(tok, v, L()).unwrap();
        }
    }
    if let Some((a, b)) = div
        && let (Some(x), Some(y)) = (pick(ints, a), pick(ints, b))
    {
        let y = if trap_free {
            fb.constant(Value::I32((b as i32 % 7) + 1), L()).unwrap()
        } else {
            y
        };
        let q = fb
            .binop(Operation::Div, x, y, Dest::Fresh(None), L())
            .unwrap();
        tok = fb.println(tok, q, L()).unwrap();
    }
    tok
}

/// Whether an arm of `prints` and `div` acts: some print or the division
/// finds its values ([`arm`] builds exactly these).
fn acts(ints: &[ObjectId], scalars: &[ObjectId], prints: &[u8], div: Option<(u8, u8)>) -> bool {
    prints.iter().any(|&s| pick(scalars, s).is_some())
        || div.is_some_and(|(a, b)| pick(ints, a).is_some() && pick(ints, b).is_some())
}

/// Build `main`'s [`Step::EffectGuard`]s on `tok` (as [`build_guards`]'s mode
/// says); the token after them, and whether any acted.
pub(super) fn effect_guards(
    fb: &mut FnBuilder,
    pool: &Pool,
    scalars: &[ObjectId],
    trap_free: bool,
    steps: &[Step],
    mut tok: ObjectId,
) -> (ObjectId, bool) {
    let mode = MODE.with(|m| m.borrow().clone());
    // The division's operands: the pool's `i32`s.
    let ints = &pool.i32s[..];
    let mut k = 0;
    let mut acted = false;
    for step in steps {
        let Step::EffectGuard {
            c,
            on_true,
            on_false,
            div,
        } = step
        else {
            continue;
        };
        let Some(cond) = pick(&pool.bools, *c) else {
            continue;
        };
        let owns = |t: bool| div.filter(|d| d.2 == t).map(|d| (d.0, d.1));
        let none: &[u8] = &[];
        let fp = on_false.as_deref();
        if !acts(ints, scalars, on_true, owns(true))
            && !fp.is_some_and(|p| acts(ints, scalars, p, owns(false)))
        {
            continue;
        }
        acted = true;
        // Only the arms the mode runs are built: a token has one consumer.
        let build_arm = |fb: &mut FnBuilder, tok: ObjectId, t: bool| match (t, fp) {
            (true, _) => arm(fb, ints, scalars, trap_free, tok, on_true, owns(true)),
            (false, Some(p)) => arm(fb, ints, scalars, trap_free, tok, p, owns(false)),
            (false, None) => arm(fb, ints, scalars, trap_free, tok, none, None),
        };
        tok = match &mode {
            GuardBuild::Guards => {
                // Stamped as the lowering stamps a statement guard: each
                // arm's work written in it, the `Phi` closing the site.
                let site = fb.new_guard_site();
                fb.enter_arm(site, 0);
                let t = build_arm(fb, tok, true);
                fb.leave_arm();
                fb.enter_arm(site, 1);
                let e = build_arm(fb, tok, false);
                fb.leave_arm();
                fb.closing_site(site);
                fb.phi(t, e, cond, Dest::Fresh(None), L()).unwrap()
            }
            GuardBuild::Conds => fb.println(tok, cond, L()).unwrap(),
            GuardBuild::Chosen(bits) => {
                let t = bits.get(k).copied().unwrap_or(true);
                build_arm(fb, tok, t)
            }
        };
        k += 1;
    }
    (tok, acted)
}
