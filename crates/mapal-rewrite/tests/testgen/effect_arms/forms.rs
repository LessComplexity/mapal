//! ADR-0053 step 6: the same generated program written in the forms the ADR
//! says mean the block form, and the laws relating them — each checked against
//! the one model ([`EffectArms::expect`]):
//!
//! - **one-line ≡ block** (D3): every statement guard whose first arm names a
//!   case is written `scrut -D-> { … }`, its other arms chained on each `}`'s
//!   line (`c -true-> { … } -false-> { … }`, Q3 (b)) — so a one-arm guard is a
//!   one-line guard and a guard of several arms its chained form;
//! - **a guard of prints ≡ a value guard, then a print**: a guard every case
//!   of which is named and each of whose arms is one print is written
//!   `scrut -> { -D-> v; … } -> println;`;
//! - **a constant condition ≡ the chosen arm**: every scrutinee made a literal
//!   ([`EffectArms::constant`]); the model runs the arm it picks and nothing
//!   else.

use super::*;

/// How [`EffectArms::src_in`] writes statement guards.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Form {
    /// `scrut -> { -D-> { … } … }`.
    #[default]
    Block,
    /// One-line guards and their chained arrows, where the first arm names a
    /// case (`-_->` first stays a block: alone it is L1412).
    OneLine,
    /// A guard of prints as a value guard, then a print; the rest as blocks.
    ValuePrint,
}

/// Whether `g`'s every arm is one print and every case is named — the
/// value guard's form needs a value from each case.
pub(super) fn prints_only(g: &EaGuard) -> bool {
    let has = |d: EaDiscr| g.arms.iter().any(|(x, _)| *x == d);
    let total = has(EaDiscr::Default)
        || (matches!(g.scrut, EaScrut::Gt(..)) && has(EaDiscr::True) && has(EaDiscr::False));
    total
        && g.arms
            .iter()
            .all(|(_, b)| matches!(b.as_slice(), [EaStmt::Print(..)]))
}

/// Whether `form` writes `g` as a one-line guard.
pub(super) fn one_line(form: Form, g: &EaGuard) -> bool {
    form == Form::OneLine && g.arms[0].0 != EaDiscr::Default
}

/// A guard whose every arm prints one value, every case named: the value
/// guard of the prints (drawn beside the others, so the value form has
/// programs to write).
pub(super) fn print_guard() -> impl Strategy<Value = EaGuard> {
    let p = || (val(), -2i32..=2).prop_map(|(v, k)| vec![EaStmt::Print(v, k)]);
    let boolg = (val(), -2i32..=2, p(), p()).prop_map(|(v, k, x, y)| EaGuard {
        scrut: EaScrut::Gt(v, k),
        arms: vec![(EaDiscr::True, x), (EaDiscr::False, y)],
    });
    let intg = (val(), 2i32..=3, p(), p()).prop_map(|(v, m, x, y)| EaGuard {
        scrut: EaScrut::Mod(v, m),
        arms: vec![(EaDiscr::Int(1), x), (EaDiscr::Default, y)],
    });
    prop_oneof![boolg, intg]
}

fn constant_stmts(stmts: &mut [EaStmt], salt: &mut i32) {
    for st in stmts {
        match st {
            EaStmt::Guard(g) => {
                *salt += 1;
                match &mut g.scrut {
                    // `k + 1 > k` or `k > k`: true and false in turn.
                    EaScrut::Gt(v, k) => *v = EaVal::Lit(*k + (*salt & 1)),
                    EaScrut::Mod(v, m) => *v = EaVal::Lit(*salt % (*m + 1)),
                    EaScrut::Str(_) => {}
                }
                for (_, b) in &mut g.arms {
                    constant_stmts(b, salt);
                }
            }
            EaStmt::Loop(l) => constant_loop(l, salt),
            EaStmt::Loops(p) => {
                constant_loop(&mut p.0, salt);
                constant_loop(&mut p.1, salt);
            }
            EaStmt::Once(b, _) => constant_stmts(b, salt),
            _ => {}
        }
    }
}

fn constant_loop(l: &mut EaLoop, salt: &mut i32) {
    constant_stmts(&mut l.pre, salt);
    constant_stmts(&mut l.jump, salt);
    if let Some(e) = &mut l.exit {
        constant_stmts(std::slice::from_mut(e.as_mut()), salt);
    }
}

fn form_shapes(stmts: &[EaStmt], k: &mut [usize; 4]) {
    for st in stmts {
        match st {
            EaStmt::Guard(g) => {
                if one_line(Form::OneLine, g) {
                    k[0] += 1;
                    k[1] += usize::from(g.arms.len() > 1);
                }
                k[2] += usize::from(prints_only(g));
                k[3] += usize::from(match &g.scrut {
                    EaScrut::Gt(v, _) | EaScrut::Mod(v, _) => matches!(v, EaVal::Lit(_)),
                    EaScrut::Str(_) => true,
                });
                for (_, b) in &g.arms {
                    form_shapes(b, k);
                }
            }
            EaStmt::Loop(l) => {
                for b in loop_stmts(l) {
                    form_shapes(b, k);
                }
            }
            EaStmt::Loops(p) => {
                for b in loop_stmts(&p.0).chain(loop_stmts(&p.1)) {
                    form_shapes(b, k);
                }
            }
            EaStmt::Once(b, _) => form_shapes(b, k),
            _ => {}
        }
    }
}

impl EffectArms {
    /// The source with its statement guards written in `form`.
    pub fn src_in(&self, form: Form) -> String {
        self.rendered_in(form).0
    }

    /// The program with every guard's scrutinee a literal (a string
    /// scrutinee already is one): the model's chosen arm is the constant's.
    pub fn constant(&self) -> EffectArms {
        let mut p = self.clone();
        constant_stmts(&mut p.body, &mut 0);
        p
    }

    /// `[guards written one-line, of them chained (two arrows or more),
    /// guards of prints (the value form), constant scrutinees]`.
    pub fn form_census(&self) -> [usize; 4] {
        let mut k = [0; 4];
        form_shapes(&self.body, &mut k);
        k
    }
}
