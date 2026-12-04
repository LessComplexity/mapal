//! The composed bound of the default face (ADR-0041 D5 `bound(o)`, the
//! output's bound; ADR-0049 D1): how far the default face may print from the
//! exact face, per printed value, composed through the program.
//!
//! Each operation's own deviation is the one its ADR admits, read from the IR
//! facts:
//!
//! - **member** — a product admitting a reduced member (`precision`, ADR-0041
//!   D3 / ADR-0043 D4) may round each multiplicand to the member's grid. The
//!   rounding is round-to-nearest of the operand's value, so its error
//!   `δ = member(x) − x` is known, with its sign; a realization rounds an
//!   operand slot of a product at every execution or at none (a stored
//!   array, a tensor tile's fragments, the weakest oracle). Each
//!   `(product, slot)` changes the output by `Σ_exec ∂out/∂y · δ·other`. The
//!   two roundings' cross term `|δ_a·δ_b|` counts per execution.
//! - **step** — a rounding (a member's, or a narrow one: ADR-0043 D3) of an
//!   operand that carries a deviation gives the grid value of the exact
//!   operand unless the deviation reaches a tie: short of the near tie it
//!   does (a narrow rounding absorbs the deviation), short of the far tie it
//!   may step once to the near tie's side (a known sign), past it a step of
//!   either side with the deviation passing (ADR-0043 D3's `e + ulp`). One
//!   value steps once at all its reads: per `(value, product, slot)`. The
//!   operand's deviation bound is its own sweep, every rounding before it
//!   decided first.
//! - **order** — a fold whose step may regroup (`step_algebra.regroup`) sums
//!   in any order: `2·γ_{K+1}(u_acc)·M` (ADR-0040 D2 on both faces; `M` the
//!   chain's magnitudes, `u_acc = 2⁻²³` where its products admit a member — a
//!   tensor-core accumulator, D3).
//! - **fma** — an fma pair may fuse: `2·u·(|a·b| + |y|)`.
//! - **math** — a builtin meets its contract on each face (ADR-0042 /
//!   ADR-0046): `2·(rel·|y| + abs)`.
//!
//! Every other operation is one IEEE rounding the realization performs as the
//! oracle does: equal operands, equal bits. The run records every float
//! operation of the exact face on a tape — operands, partial derivatives, its
//! own deviation — and each printed value's bound is the first-order
//! composition through the program's derivatives (one reverse sweep per
//! printed value): the signed changes a realization takes or not (members,
//! known-side steps) at the larger of their positive and negative sums, every
//! other deviation by magnitude. The derivatives keep their signs until a
//! deviation's magnitude is taken, so a contraction (a Newton step, a
//! cancellation) is the program's own rather than a worst case per operation
//! (per-operation running error analysis counts 16 Newton steps 16 times).
//! First order: a float comparison whose operands lie within their bound of
//! each other may flip its arm; the bound assumes it does not.
//!
//! **Past the range** (ADR-0040 D2 assumes no overflow): a special value (an
//! infinity, `NaN`) absorbs every finite deviation of its operands and has
//! none of its own — the same on every face (an operand read as is, an
//! overflow no deviation reaches, an infinity passing through exact steps).
//! A value is `past` where a deviation may decide an overflow: an operation
//! with a realization choice (an fma pair, a regrouped fold, a member
//! rounding, a builtin's contract) or a deviating operand whose magnitudes —
//! D2's `M` of the finite terms, an overflowed product's exact `|a·b|` where
//! a fused step skips its rounding — reach the format's overflow threshold
//! within their deviation (a single rounding: on both sides of it), a narrow
//! rounding whose operand may round either side of its format's threshold,
//! or an infinity meeting an operand a deviation may take to zero; and every
//! value computed from a `past` one. There a value's realizations may take
//! the values its [`FaceValues`] encloses (`values.rs`: each operation's
//! transfer on its operands' values — a finite interval and the special
//! values —, a regrouped fold's in any order; a value no realization takes
//! below zero — a square, a sum of such, `exp`, `sqrt` — none there). Those
//! whose path stayed inside the range and off every singular step are within
//! `total` of the exact value; `Bound::past` holds the rest (`past.rs`, by
//! the node whose leaving the range they follow: two reads of one value
//! stay one value): which infinity, or `NaN`, or a finite value a fused
//! step keeps inside the range where the exact face overflows.
//! A comparison reading a `past` value decides its bool on the exact face
//! only where its operands' values compare either way (`guard.rs`); a guard
//! on such a bool may pick either arm, so the value it selects may be either
//! arm's — the join of both arms' values: the arm the condition did not pick
//! runs aside for the bound (a gated arm's work too — an arm has no effect,
//! no token crosses a `Phi`; any value where it traps or runs long). Beyond
//! that the flip assumption above stands: an integer or a bool a decided
//! guard selects is the exact face's (a realization taking the other arm
//! prints the other arm's: a known false reject), as is a loop's trip
//! count.

use std::cell::RefCell;

use mapal_ir::{CategoryIr, FaceValues, FuncId, MorphismId, Operation, RowFoldOp, Value};
use slotmap::SecondaryMap;

use crate::value::RValue;

mod fold;
mod grid;
mod guard;
mod past;
mod range;
mod unary;
mod values;

pub(crate) use fold::fold_end;
use fold::{regroup_prod, regroup_step};
use grid::{Tie, member_delta, member_tie, unit_of};
pub(crate) use guard::{DECIDED, compared, selected};
use past::Vals;
use range::{may_zero, scale, straddles, top_of};
pub(crate) use unary::{math, narrow, neg, printed, widen};
use values::{Fmt, FoldProd, FoldSum};

/// No operand.
const NONE: u32 = u32::MAX;

/// A printed value's composed bound and its parts by source.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Bound {
    /// A print that is not a float: its own text (a string, exact on every
    /// face), or `0e0` (an integer or a boolean: no deviation); `None` for
    /// a float, whose bound is `total`.
    pub text: Option<String>,
    /// The print ends its line.
    pub newline: bool,
    /// `|default − exact| ≤ total` to first order.
    pub total: f64,
    /// Multiplicands rounded to an admitted member (magnitudes).
    pub member: f64,
    /// Regrouped folds.
    pub order: f64,
    /// Fused product–add pairs.
    pub fma: f64,
    /// Grid steps of roundings of an operand carrying a deviation
    /// (magnitudes).
    pub flip: f64,
    /// Math builtins' contracts.
    pub math: f64,
    /// A deviation reaching the value may decide an overflow it depends on
    /// (the module's "past the range"): the values its realizations may
    /// take beyond `total` — whether it is finite, which infinity, or `NaN`,
    /// is the realization's (`mapal_ir::face_admits`) —, each finite end
    /// widened by the print's own rounding (a print read back); where no
    /// realization is within a first-order bound (an exact value past the
    /// range, a singular step, a guard's selection, or a value read from
    /// one) every value, and `total` 0. `None`: a non-finite value is the
    /// same special value on every face.
    pub past: Option<FaceValues>,
}

/// Where a node's own deviation comes from.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Src {
    None,
    Member,
    Order,
    Fma,
    Math,
}

/// One float operation of the exact face.
#[derive(Clone, Copy)]
struct Node {
    a: u32,
    da: f64,
    b: u32,
    db: f64,
    /// Its own deviation's magnitude.
    nu: f64,
    src: Src,
    /// `M` (ADR-0040 D2) over finite terms, in `f64`: a chain of additions
    /// adds its operands', a product / quotient of finite operands is their
    /// exact `|a·b|` / `|a/b|`, `|value|` past any other operation; a
    /// special value counts 0 (no realization rounds it), except an
    /// overflowed product a fused step may keep (its exact magnitude).
    m: f64,
    /// The deviations reaching it, operation by operation (first order, no
    /// cancellation: at least the sweep's) — the range test's margin only.
    e: f64,
    /// [`NOISY`], [`PAST`], [`CHAIN`], [`NONNEG`].
    flags: u8,
    /// Its [`Ext`] in `Tape::exts` (`NONE`: none): its values past the
    /// range, or its regrouped fold's terms.
    ext: u32,
}

/// Some deviation reaches it (its own or an operand's).
const NOISY: u8 = 1;
/// Past the range (the module's doc): its own range test, or an operand's.
const PAST: u8 = 2;
/// A regrouped fold's accumulator over exact operands: a leaf carrying the
/// chain's `m`, grown in place step by step (the step is the accumulator's
/// only reader, `fold_tree_step`).
const CHAIN: u8 = 4;
/// No realization is below zero (`−∞` included; `NaN` aside): a square, a
/// sum, product or quotient of such, `exp`, `sqrt` — a margin past zero is
/// no value it takes (`past::clamp`).
const NONNEG: u8 = 8;

/// A node without operands, deviation or flags.
const BLANK: Node = Node {
    a: NONE,
    da: 0.0,
    b: NONE,
    db: 0.0,
    nu: 0.0,
    src: Src::None,
    m: 0.0,
    e: 0.0,
    flags: 0,
    ext: NONE,
};

impl Node {
    fn is(&self, f: u8) -> bool {
        self.flags & f != 0
    }
}

/// `f` where `on`.
fn flag(on: bool, f: u8) -> u8 {
    if on { f } else { 0 }
}

/// What a node keeps beyond its first-order parts.
#[derive(Clone, Copy)]
enum Ext {
    /// The values a node past the range may take (a product a fused step
    /// may keep: its real value too), and those beyond its bound.
    Values(Vals),
    /// A regrouped fold step's terms so far, one per fold (its steps share
    /// it, grown in place).
    Sum(FoldSum),
    /// A regrouped product fold step's factors so far, the same way.
    Prod(FoldProd),
}

/// A multiplicand rounded at one execution: the product's node, its
/// `(product, slot)` and the product's first-order change `δ·other`.
#[derive(Clone, Copy)]
struct Event {
    node: u32,
    key: u32,
    d: f64,
}

/// A rounding of a tracked operand that carries a deviation: where the
/// operand's bound reaches `dist` (its distance to the nearest tie), the
/// rounding may land `ulp` away from the exact face's.
#[derive(Clone, Copy)]
struct Read {
    /// The operand's node.
    x: u32,
    /// The rounding's node (a `Narrow`, or a product rounding a multiplicand).
    at: u32,
    tie: Tie,
    /// A product's multiplicand: its `(product, slot)` key and the other
    /// multiplicand; `None` for a `Narrow`.
    other: Option<(u32, f64)>,
}

/// What a function's operations need from its facts, read once.
#[derive(Clone, Default)]
struct FnInfo {
    /// The regroupable float step of a fold body (`step_algebra.regroup`).
    regroup: Option<(MorphismId, RowFoldOp)>,
    /// Each fma pair's add / sub: the slot of its product.
    fma: SecondaryMap<MorphismId, u32>,
    /// Each fma pair's product: a fused step skips its rounding.
    fused: SecondaryMap<MorphismId, ()>,
    /// A product of the body admits a reduced member (a tensor core's
    /// accumulator may sum it, `u_a = 2⁻²³`).
    member: bool,
}

/// A print: its float's node (`None`: exact on every face), its text where
/// it is not a float, whether it ends a line, and its own rounding read back
/// `(u, abs)` (`unary::printed`).
type Print = (Option<u32>, Option<String>, bool, (f64, f64));

#[derive(Default)]
struct Tape {
    nodes: Vec<Node>,
    events: Vec<Event>,
    reads: Vec<Read>,
    /// A possible grid step at a deviating operand's rounding, keyed per
    /// `(operand, product, slot)` (`resolve`; any node order); `far`: its
    /// side unknown (the deviation may reach the far tie).
    steps: Vec<Event>,
    far: Vec<bool>,
    /// `(product, slot)` → its event key.
    keys: SecondaryMap<MorphismId, [u32; 2]>,
    nkeys: u32,
    printed: Vec<Print>,
    info: SecondaryMap<FuncId, FnInfo>,
    exts: Vec<Ext>,
}

thread_local! {
    static TAPE: RefCell<Option<Tape>> = const { RefCell::new(None) };
}

/// Records while `f` runs; returns its result and each printed scalar's
/// composed bound, in print order.
pub(crate) fn record<R>(f: impl FnOnce() -> R) -> (R, Vec<Bound>) {
    TAPE.with(|t| *t.borrow_mut() = Some(Tape::default()));
    let r = f();
    let mut tape = TAPE
        .with(|t| t.borrow_mut().take())
        .expect("the tape this run started");
    resolve(&mut tape);
    let mut buf = Buf::default();
    let bounds = tape
        .printed
        .iter()
        .map(|(p, text, newline, (u, abs))| {
            let mut b = p.map_or_else(Bound::default, |r| sweep(&tape, r, &mut buf));
            // A print read back: within its own rounding of the value.
            b.past = b.past.map(|v| v.printed(*u, *abs));
            Bound {
                text: text.clone(),
                newline: *newline,
                ..b
            }
        })
        .collect();
    (r, bounds)
}

/// Decides each recorded rounding of a deviating operand `x`, in `x`'s tape
/// order (its sweep sees every earlier decision), against `e`, `x`'s bound:
/// short of the near tie the rounding gives the exact face's grid value — a
/// `Narrow` absorbs the deviation (`∂ = 0`); short of the far tie it may
/// step once to the near tie's side (a signed step); past it, a step of
/// either side with the deviation passing (ADR-0043 D3's `e + ulp`). Steps
/// at one value are one step: keyed per `(x, product, slot)`.
fn resolve(tape: &mut Tape) {
    let mut reads = std::mem::take(&mut tape.reads);
    reads.sort_by_key(|r| r.x);
    let mut buf = Buf::default();
    let mut i = 0;
    let mut slots: Vec<(u32, u32)> = Vec::new();
    while i < reads.len() {
        let x = reads[i].x;
        let e = sweep(tape, x, &mut buf).total;
        slots.clear();
        while i < reads.len() && reads[i].x == x {
            let r = reads[i];
            i += 1;
            let t = r.tie;
            // Past the far tie the step's side is unknown and the operand's
            // deviation passes (ADR-0043 D3's `e + ulp`); short of it, one
            // known step or none.
            let far = e >= t.far;
            if r.other.is_none() && !far {
                // A narrow rounding gives the exact face's bits or one step.
                tape.nodes[r.at as usize].da = 0.0;
            }
            if e < t.near {
                continue;
            }
            let (k, o) = r.other.unwrap_or((u32::MAX - r.at, 1.0));
            let key = match slots.iter().find(|s| s.0 == k) {
                Some(s) => s.1,
                None => {
                    slots.push((k, tape.far.len() as u32));
                    tape.far.push(far);
                    tape.far.len() as u32 - 1
                }
            };
            tape.steps.push(Event {
                node: r.at,
                key,
                d: if far { t.ulp } else { t.step } * o,
            });
        }
    }
}

/// A sweep's reusable buffers.
#[derive(Default)]
struct Buf {
    adj: Vec<f64>,
    per: Vec<f64>,
}

/// Node `r`'s bound: one reverse sweep for `∂r/∂x_i`, then each node's own
/// deviation and each `(product, slot)`'s signed sum.
fn sweep(tape: &Tape, r: u32, buf: &mut Buf) -> Bound {
    let adj = &mut buf.adj;
    adj.clear();
    adj.resize(r as usize + 1, 0.0);
    adj[r as usize] = 1.0;
    let mut b = Bound::default();
    for i in (0..=r as usize).rev() {
        let g = adj[i];
        if g == 0.0 {
            continue;
        }
        let n = tape.nodes[i];
        // A zero deviation or derivative stays zero under an infinite
        // adjoint (`sqrt` at 0), never `0·inf`.
        if n.nu > 0.0 {
            let own = g.abs() * n.nu;
            match n.src {
                Src::None => {}
                Src::Member => b.member += own,
                Src::Order => b.order += own,
                Src::Fma => b.fma += own,
                Src::Math => b.math += own,
            }
        }
        if n.a != NONE && n.da != 0.0 {
            adj[n.a as usize] += g * n.da;
        }
        if n.b != NONE && n.db != 0.0 {
            adj[n.b as usize] += g * n.db;
        }
    }
    // The events are recorded in node order: those at or before `r`.
    // Each key's signed sum: a realization takes it or not, so the signed
    // parts' worst subset is the larger of their positive and negative sums.
    let unsigned = b.member + b.order + b.fma + b.flip + b.math;
    let (mut pos, mut neg) = (0.0, 0.0);
    let upto = tape.events.partition_point(|e| e.node <= r);
    let per = &mut buf.per;
    per.clear();
    per.resize(tape.nkeys as usize, 0.0);
    for e in &tape.events[..upto] {
        per[e.key as usize] += adj[e.node as usize] * e.d;
    }
    for &x in per.iter() {
        b.member += x.abs();
        if x > 0.0 { pos += x } else { neg -= x }
    }
    per.clear();
    per.resize(tape.far.len(), 0.0);
    for e in tape.steps.iter().filter(|e| e.node <= r) {
        per[e.key as usize] += adj[e.node as usize] * e.d;
    }
    let mut far = 0.0;
    for (&x, &f) in per.iter().zip(&tape.far) {
        b.flip += x.abs();
        if f {
            far += x.abs();
        } else if x > 0.0 {
            pos += x
        } else {
            neg -= x
        }
    }
    // A `NaN` part (adjoints of both infinite signs meeting) leaves the
    // total `NaN` — a defect the gates see — never dropped by the max.
    let signed = if pos.is_nan() || neg.is_nan() {
        f64::NAN
    } else {
        f64::max(pos, neg)
    };
    b.total = unsigned + far + signed;
    // Past the range: the values beyond the bound (`past.rs`); where no
    // realization is within it (`Vals::whole`: first order says nothing
    // there), those values alone — the bound 0.
    let n = tape.nodes[r as usize];
    if n.is(PAST) {
        let (v, whole) = match tape.exts.get(n.ext as usize) {
            Some(Ext::Values(v)) => (v.out, v.whole),
            Some(Ext::Sum(s)) => (s.values(n.e), true),
            Some(Ext::Prod(p)) => (p.values(), true),
            None => (FaceValues::ANY, true),
        };
        b.past = Some(past::clamp(v, n.is(NONNEG)));
        if whole {
            b.total = 0.0;
        }
    }
    b
}

/// An operand's values: every value its realizations may take
/// ([`past::part`]).
fn values_of(tape: &Tape, x: &RValue) -> FaceValues {
    past::part(tape, x).all
}

pub(crate) fn on() -> bool {
    TAPE.with(|t| t.borrow().is_some())
}

/// A float scalar's value as `f64`.
fn num(v: &Value) -> Option<f64> {
    match v {
        Value::F32(x) => Some(f64::from(*x)),
        Value::F64(x) => Some(*x),
        Value::Narrow(n, b) => Some(f64::from(mapal_ir::narrow::widen(*n, *b))),
        _ => None,
    }
}

/// An operand as the tape sees it: its node (`NONE`: a plain value), `M`,
/// deviation margin, and whether a deviation reaches it or it is past the
/// range.
#[derive(Clone, Copy)]
struct Leaf {
    i: u32,
    m: f64,
    e: f64,
    noisy: bool,
    past: bool,
    /// No realization below zero ([`NONNEG`]; a plain value `≥ 0`).
    nonneg: bool,
}

fn leaf(tape: &Tape, x: &RValue) -> Leaf {
    match x {
        RValue::Tracked(_, i) => {
            let n = tape.nodes[*i as usize];
            Leaf {
                i: *i,
                m: n.m,
                e: n.e,
                noisy: n.is(NOISY),
                past: n.is(PAST),
                nonneg: n.is(NONNEG),
            }
        }
        RValue::Scalar(v) => Leaf {
            i: NONE,
            m: num(v).filter(|x| x.is_finite()).map_or(0.0, f64::abs),
            e: 0.0,
            noisy: false,
            past: false,
            nonneg: num(v).is_some_and(|x| x >= 0.0),
        },
        _ => Leaf {
            i: NONE,
            m: 0.0,
            e: 0.0,
            noisy: false,
            past: false,
            nonneg: false,
        },
    }
}

const UNIT: RValue = RValue::Unit;

/// A node's own deviation.
struct Own {
    nu: f64,
    src: Src,
    /// Its multiplicands' roundings deviate it (events follow).
    rounds: bool,
    /// Its own range test: a realization may round it past the format's
    /// range where another does not (the module's "past the range").
    past: bool,
    /// A node even where exact over plain operands: an overflowed product a
    /// fused step may keep (its `M`), a regrouped step's chain.
    keep: bool,
    /// Deviations beyond `nu` and the operands' (a member's roundings, a
    /// grid step): the range test's margin.
    extra: f64,
    /// Its range test is a singular step's (a divisor, a `sqrt` operand, an
    /// infinity's other multiplicand a deviation may take to zero): first
    /// order says nothing there, so none of its values is within the bound
    /// (`past.rs`).
    singular: bool,
    /// No realization below zero ([`NONNEG`]).
    nonneg: bool,
}

const EXACT: Own = Own {
    nu: 0.0,
    src: Src::None,
    rounds: false,
    past: false,
    keep: false,
    extra: 0.0,
    singular: false,
    nonneg: false,
};

/// Appends a node (operands `(x, ∂)`), or the plain value where the
/// operation is exact on every face and its operands are. A special value
/// (an infinity, `NaN`) absorbs its operands' finite deviations and has none
/// of its own: a plain value unless it is past the range or kept. A node
/// past the range or kept keeps its values: `vals` of its operands' (the
/// operation's transfer, `values.rs`; `None`: the caller keeps its own),
/// and those beyond its bound ([`past::derive`]).
fn push(
    tape: &mut Tape,
    y: Value,
    ops: [(&RValue, f64); 2],
    own: Own,
    m: f64,
    vals: impl Fn(FaceValues, FaceValues) -> Option<FaceValues>,
) -> RValue {
    let (x, z) = (leaf(tape, ops[0].0), leaf(tape, ops[1].0));
    let special = num(&y).is_some_and(|v| !v.is_finite());
    let past = own.past || x.past || z.past;
    let plain = x.i == NONE && z.i == NONE && own.nu == 0.0 && !own.rounds;
    if !past && !own.keep && (special || plain) {
        return RValue::Scalar(y);
    }
    let (da, db, nu) = if special {
        (0.0, 0.0, 0.0)
    } else {
        (ops[0].1, ops[1].1, own.nu)
    };
    let i = tape.nodes.len() as u32;
    let ext = if past || own.keep {
        let (pa, pb) = (past::part(tape, ops[0].0), past::part(tape, ops[1].0));
        let yv = num(&y).unwrap_or(f64::NAN);
        past::derive(i, yv, special || own.singular, &pa, &pb, vals).map_or(NONE, |v| {
            tape.exts.push(Ext::Values(v));
            tape.exts.len() as u32 - 1
        })
    } else {
        NONE
    };
    let noisy = !special && (nu > 0.0 || own.rounds || x.noisy || z.noisy);
    tape.nodes.push(Node {
        a: x.i,
        da,
        b: z.i,
        db,
        nu,
        src: own.src,
        m: if special && !own.keep { 0.0 } else { m },
        e: if special {
            0.0
        } else {
            scale(da, x.e) + scale(db, z.e) + nu + own.extra
        },
        flags: flag(noisy, NOISY) | flag(past, PAST) | flag(own.nonneg, NONNEG),
        ext,
    });
    RValue::Tracked(y, i)
}

/// `f`'s [`FnInfo`], read from its facts the first time.
fn info<'t>(tape: &'t mut Tape, ir: &CategoryIr, f: FuncId) -> &'t FnInfo {
    if !tape.info.contains_key(f) {
        let alg = ir.step_algebra(f);
        let mut i = FnInfo {
            regroup: alg.regroup.filter(|r| !r.exact).map(|r| (r.step, r.op)),
            member: ir.func(f).is_some_and(|fd| {
                fd.morphisms.iter().any(|&m| {
                    ir.morphism(m).is_some_and(|x| x.op == Operation::Mul)
                        && ir.precision(m).reduced()
                })
            }),
            ..FnInfo::default()
        };
        for (add, pair) in &alg.fma {
            i.fma.insert(add, pair.slot);
        }
        for (mul, _) in &alg.fused_mul {
            i.fused.insert(mul, ());
        }
        tape.info.insert(f, i);
    }
    &tape.info[f]
}

/// `a op b = y` of morphism `m` in `f` (`Add` / `Sub` / `Mul` / `Div` /
/// `Mod` on floats).
pub(crate) fn arith(
    ir: &CategoryIr,
    f: FuncId,
    m: MorphismId,
    op: Operation,
    a: &RValue,
    b: &RValue,
    y: Value,
) -> RValue {
    let (Some(x0), Some(x1), Some(yv)) = (
        num(crate::eval::scalar(a)),
        num(crate::eval::scalar(b)),
        num(&y),
    ) else {
        return RValue::Scalar(y);
    };
    let u = unit_of(&y);
    let top = top_of(&y);
    let fmt = Fmt::of(&y);
    TAPE.with(|t| {
        let mut t = t.borrow_mut();
        let tape = t.as_mut().expect("recording");
        let fi = info(tape, ir, f);
        let step = fi.regroup.filter(|&(st, _)| st == m).map(|(_, op)| op);
        let fma = fi.fma.get(m).copied();
        let fused = fi.fused.contains_key(m);
        let (la, lb) = (leaf(tape, a), leaf(tape, b));
        let finite = x0.is_finite() && x1.is_finite();
        match op {
            Operation::Add | Operation::Sub => {
                let s = if op == Operation::Sub { -1.0 } else { 1.0 };
                // A regroup step's roundings are its fold's (`fold_end`).
                if let Some(op) = step {
                    return regroup_step(tape, y, [(a, la), (b, lb)], s, op);
                }
                // An fma pair's add may skip its product's rounding:
                // `2u·(|a·b| + |y|)`. Where the exact sum overflows, its own
                // rounding is the infinity's, but the product's still decides
                // the side of the threshold (`fl(a·b) + c` at it, `a·b + c`
                // short of it): `2u·|a·b|`, the values' margin (a node's own
                // deviation is 0 at a special value, `push`).
                let nu = match fma {
                    Some(slot) => {
                        let p = (if slot == 0 { x0 } else { x1 }).abs();
                        if yv.is_finite() {
                            2.0 * u * (p + yv.abs())
                        } else if p.is_finite() {
                            2.0 * u * p
                        } else {
                            // An overflowed product: a fused step keeps it
                            // (its node's values, the product's `keep`).
                            0.0
                        }
                    }
                    None => 0.0,
                };
                // Past the range: a sum's magnitudes (a fused product's
                // exact one among them) reach the threshold where a fused
                // step or a deviating operand decides the overflow.
                let m = la.m + lb.m;
                let choice = fma.is_some() || la.noisy || lb.noisy;
                let own = Own {
                    nu,
                    src: if fma.is_some() { Src::Fma } else { Src::None },
                    past: choice && m + la.e + lb.e + nu >= top,
                    // A sum of values never below zero (a fused product's
                    // exact value has the rounded one's sign).
                    nonneg: s > 0.0 && la.nonneg && lb.nonneg,
                    ..EXACT
                };
                push(tape, y, [(a, 1.0), (b, s)], own, m, |va, vb| {
                    let vb = if s < 0.0 { values::neg(vb) } else { vb };
                    Some(values::add(va, vb, nu, fmt))
                })
            }
            Operation::Mul => {
                let p = ir.precision(m);
                let v = (x0 * x1).abs();
                // A regrouped product fold's step: its roundings are its
                // fold's (`fold_end`), its partials its factors' (any order).
                if let Some(op) = step
                    && !p.reduced()
                {
                    let m = if finite { v } else { 0.0 };
                    return regroup_prod(tape, y, [(a, la), (b, lb)], [x1, x0], m, op);
                }
                let (d0, d1) = (member_delta(p, x0), member_delta(p, x1));
                // The margin: the members' roundings, a grid step of a
                // deviating multiplicand's.
                let steps: f64 = [(la, x0, x1), (lb, x1, x0)]
                    .iter()
                    .filter(|(l, ..)| l.noisy && p.reduced())
                    .filter_map(|&(_, x, o)| member_tie(p, x).map(|t| t.ulp * o.abs()))
                    .sum();
                let extra = if yv.is_finite() {
                    (d0 * x1).abs() + (d1 * x0).abs() + steps
                } else {
                    0.0
                };
                let e = scale(x1, la.e) + scale(x0, lb.e) + (d0 * d1).abs() + extra;
                let choice = la.noisy || lb.noisy || d0 != 0.0 || d1 != 0.0;
                // Past the range: finite multiplicands whose product a
                // deviation rounds either side of the threshold; an infinity
                // whose other multiplicand a deviation may take to zero.
                let past = if finite {
                    choice && straddles(v, e, top)
                } else {
                    (!x0.is_finite() && may_zero(x1, &lb, d1))
                        || (!x1.is_finite() && may_zero(x0, &la, d0))
                };
                // A square (one value read twice: a member's rounding keeps
                // each slot's sign) or a product of values never below zero.
                let square = la.i != NONE && la.i == lb.i;
                let own = Own {
                    nu: (d0 * d1).abs(),
                    src: Src::Member,
                    rounds: d0 != 0.0 || d1 != 0.0,
                    past,
                    // An overflow a fused step skips: its exact magnitude is
                    // the step's term.
                    keep: fused && finite && !yv.is_finite(),
                    extra,
                    singular: past && !finite,
                    nonneg: square || (la.nonneg && lb.nonneg),
                };
                let w = own.nu + own.extra;
                let r = push(
                    tape,
                    y,
                    [(a, x1), (b, x0)],
                    own,
                    if finite { v } else { 0.0 },
                    |va, vb| Some(values::mul(va, vb, w, fused, fmt)),
                );
                if let RValue::Tracked(_, i) = r
                    && p.reduced()
                    && yv.is_finite()
                {
                    let keys = match tape.keys.get(m) {
                        Some(k) => *k,
                        None => {
                            let k = [tape.nkeys, tape.nkeys + 1];
                            tape.nkeys += 2;
                            tape.keys.insert(m, k);
                            k
                        }
                    };
                    for (slot, l, xv, other, d) in [(0, la, x0, x1, d0), (1, lb, x1, x0, d1)] {
                        if d != 0.0 {
                            tape.events.push(Event {
                                node: i,
                                key: keys[slot],
                                d: d * other,
                            });
                        }
                        if l.noisy
                            && let Some(tie) = member_tie(p, xv)
                        {
                            tape.reads.push(Read {
                                x: l.i,
                                at: i,
                                tie,
                                other: Some((keys[slot], other)),
                            });
                        }
                    }
                }
                r
            }
            Operation::Div => {
                // Past the range: a divisor a deviation may take to zero (or
                // across it); a zero dividend of a zero divisor a deviation
                // may move (`NaN` against an infinity); a finite quotient a
                // deviation rounds either side of the threshold.
                let singular =
                    may_zero(x1, &lb, 0.0) || (finite && x1 == 0.0 && may_zero(x0, &la, 0.0));
                let past = singular
                    || (finite && x1 != 0.0 && {
                        let e = scale(1.0 / x1, la.e) + scale(yv / x1, lb.e);
                        straddles((x0 / x1).abs(), e, top)
                    });
                let m = if finite { (x0 / x1).abs() } else { 0.0 };
                let own = Own {
                    past,
                    singular,
                    nonneg: la.nonneg && lb.nonneg,
                    ..EXACT
                };
                push(tape, y, [(a, 1.0 / x1), (b, -yv / x1)], own, m, |va, vb| {
                    Some(values::div(va, vb, fmt))
                })
            }
            _ => {
                // A divisor a deviation may take to zero: `NaN` in one
                // realization only.
                let own = Own {
                    past: may_zero(x1, &lb, 0.0),
                    singular: may_zero(x1, &lb, 0.0),
                    ..EXACT
                };
                let m = if yv.is_finite() { yv.abs() } else { 0.0 };
                push(
                    tape,
                    y,
                    [(a, 1.0), (b, -(x0 / x1).trunc())],
                    own,
                    m,
                    |va, vb| Some(values::rem(va, vb)),
                )
            }
        }
    })
}

#[cfg(test)]
mod tests;
