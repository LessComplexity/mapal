/-
  Mapal: compilation as a map of the category IR onto a machine graph.
  Definitions of Sections 2-4 of the technical note of 5 December 2026.
  Lean 4 core only, no Mathlib.

  Differences from the note, all generalizations:
  * values live in a shared signature `Sig`, so that two flows can be composed
    without gluing types;
  * (F3) is well-foundedness of precedence; (F2) is derived from it;
  * the stays and moves of a map are relations, not finite lists;
  * (C1) counts bytes once per value present, not once per stay.
-/

namespace Mapal

/-! ## Time: half-open intervals of ticks -/

structure Interval where
  lo : Nat
  hi : Nat

namespace Interval

def WF (I : Interval) : Prop := I.lo ≤ I.hi

def length (I : Interval) : Nat := I.hi - I.lo

/-- `I` covers the instant `t`. -/
def CoversInstant (I : Interval) (t : Nat) : Prop := I.lo ≤ t ∧ t < I.hi

/-- `I` covers `J`. An empty `J = [a, a)` counts as the instant `a`. -/
def Covers (I J : Interval) : Prop :=
  (J.lo < J.hi → I.lo ≤ J.lo ∧ J.hi ≤ I.hi) ∧
  (J.lo = J.hi → I.lo ≤ J.lo ∧ J.lo < I.hi)

/-- The two intervals share an instant, i.e. overlap in positive length. -/
def Overlaps (I J : Interval) : Prop :=
  ∃ t : Nat, I.CoversInstant t ∧ J.CoversInstant t

def shift (I : Interval) (d : Nat) : Interval := ⟨I.lo + d, I.hi + d⟩

end Interval

/-- Unfold the interval predicates and close the goal by linear arithmetic. -/
macro "iv_omega" : tactic =>
  `(tactic| first
      | omega
      | (simp only [Interval.Covers, Interval.CoversInstant, Interval.WF,
          Interval.length, Interval.shift] at *
         omega))

namespace Interval

theorem Covers.mono {I I' J : Interval} (h : I.Covers J)
    (hlo : I'.lo ≤ I.lo) (hhi : I.hi ≤ I'.hi) : I'.Covers J := by
  iv_omega

end Interval

/-! ## The source: flows (Definition 2.1) -/

/-- The values programs talk about: their sizes and their possible data. -/
structure Sig where
  V : Type
  bytes : V → Nat
  Val : V → Type

/-- A flow over a signature. -/
structure Flow (S : Sig) where
  O : Type
  reads : O → S.V → Prop
  writes : O → S.V → Prop
  work : O → Nat
  phi : (o : O) → ((v : S.V) → reads o v → S.Val v) → (v : S.V) → writes o v → S.Val v
  /-- (F1) -/
  single_writer : ∀ {o o' : O} {v : S.V}, writes o v → writes o' v → o = o'
  /-- (F3) -/
  acyclic : WellFounded (fun (o' o : O) => ∃ v : S.V, writes o' v ∧ reads o v)

namespace Flow

variable {S : Sig}

/-- `o'` writes something `o` reads. -/
def Prec (F : Flow S) (o' o : F.O) : Prop := ∃ v : S.V, F.writes o' v ∧ F.reads o v

def IsInput (F : Flow S) (v : S.V) : Prop := ∀ o : F.O, ¬ F.writes o v

/-- (F2) follows from (F3). -/
theorem reads_not_writes (F : Flow S) {o : F.O} {v : S.V}
    (hr : F.reads o v) : ¬ F.writes o v := by
  intro hw
  have irrefl : ∀ a : F.O, ¬ (∃ u : S.V, F.writes a u ∧ F.reads a u) :=
    fun a => F.acyclic.induction
      (C := fun a => ¬ (∃ u : S.V, F.writes a u ∧ F.reads a u)) a
      (fun x ih h => ih x h h)
  exact irrefl o ⟨v, hw, hr⟩

/-- The dependence order: reflexive transitive closure of `Prec`. -/
inductive DepLE (F : Flow S) : F.O → F.O → Prop
  | refl (o : F.O) : DepLE F o o
  | step {a b c : F.O} : DepLE F a b → F.Prec b c → DepLE F a c

def Independent (F : Flow S) (a b : F.O) : Prop := ¬ F.DepLE a b ∧ ¬ F.DepLE b a

def DepClosed (F : Flow S) (D : F.O → Prop) : Prop :=
  ∀ (o o' : F.O), D o → F.DepLE o' o → D o'

/-- Data for the inputs. -/
def InputEnv (F : Flow S) : Type := (v : S.V) → F.IsInput v → S.Val v

/-- `env` is an evaluation of `F` at the input `x` (Lemma 2.2). -/
def IsEval (F : Flow S) (x : F.InputEnv) (env : (v : S.V) → S.Val v) : Prop :=
  (∀ (v : S.V) (h : F.IsInput v), env v = x v h) ∧
  (∀ (o : F.O) (v : S.V) (h : F.writes o v),
      env v = F.phi o (fun u _ => env u) v h)

end Flow

/-! ## The target: machine graphs (Definition 3.1) -/

/--
A machine graph. The instance count `N_l` is stored (`count`) with its defining
equations. The latency, bandwidth and granule that edges carry appear in no law
of the note, so they are not fields here.
-/
structure Machine where
  Level : Type
  parent : Level → Option Level
  /-- `n_l`: instances of `l` under each instance of its parent. -/
  mult : Level → Nat
  /-- `N_l`: instances of `l` in all. -/
  count : Level → Nat
  mult_pos : ∀ l : Level, 0 < mult l
  count_root : ∀ l : Level, parent l = none → count l = mult l
  count_child : ∀ l p : Level, parent l = some p → count l = mult l * count p
  forest : WellFounded (fun (p l : Level) => parent l = some p)
  Place : Type
  owner : Place → Level
  /-- `c_p`: instances of the place per owner instance. -/
  copies : Place → Nat
  copies_pos : ∀ p : Place, 0 < copies p
  room : Place → Nat
  room_pos : ∀ p : Place, 0 < room p
  /-- `kappa p l i k`: the executor instance `(l, i)` may use local instance `k` of `p`. -/
  kappa : Place → Level → Nat → Nat → Prop
  kappa_single : ∀ (p : Place) (l : Level) (i : Nat), copies p = 1 → kappa p l i 0
  reachEdge : Level → Place → Prop
  MoveEdge : Type
  src : MoveEdge → Place
  dst : MoveEdge → Place
  /-- `none`: the hardware issues the move. -/
  issuer : MoveEdge → Option Level

/-- An executor instance `(l, i)`. -/
structure ExecInst (M : Machine) where
  level : M.Level
  idx : Nat

/-- A place instance `(p, j, k)`. -/
structure PlaceInst (M : Machine) where
  place : M.Place
  j : Nat
  k : Nat

def ExecInst.WF {M : Machine} (x : ExecInst M) : Prop := x.idx < M.count x.level

def PlaceInst.WF {M : Machine} (q : PlaceInst M) : Prop :=
  q.j < M.count (M.owner q.place) ∧ q.k < M.copies q.place

def PlaceInst.ownerInst {M : Machine} (q : PlaceInst M) : ExecInst M :=
  ⟨M.owner q.place, q.j⟩

namespace Machine

/-- `Anc M x y`: `x` is `y` or an ancestor of `y` (the note's `x ⊒ y`). -/
inductive Anc (M : Machine) : ExecInst M → ExecInst M → Prop
  | refl (x : ExecInst M) : Anc M x x
  | step {x y : ExecInst M} {p : M.Level} :
      M.parent y.level = some p →
      Anc M x ⟨p, y.idx / M.mult y.level⟩ →
      Anc M x y

/-- Two executor instances cover one another. -/
def Covers (M : Machine) (x y : ExecInst M) : Prop := M.Anc x y ∨ M.Anc y x

theorem Covers.symm {M : Machine} {x y : ExecInst M} (h : M.Covers x y) : M.Covers y x :=
  Or.symm h

inductive LevelAnc (M : Machine) : M.Level → M.Level → Prop
  | refl (l : M.Level) : LevelAnc M l l
  | step {a b p : M.Level} : M.parent b = some p → LevelAnc M a p → LevelAnc M a b

def LevelComparable (M : Machine) (a b : M.Level) : Prop :=
  M.LevelAnc a b ∨ M.LevelAnc b a

/-- Definition 3.2, first half: the executor instance `x` reaches the place instance `q`. -/
structure Reaches (M : Machine) (x : ExecInst M) (q : PlaceInst M) : Prop where
  /-- (i) -/
  edge : ∃ l : M.Level, M.reachEdge l q.place ∧ M.LevelComparable l x.level
  /-- (ii) -/
  covers : M.Covers x q.ownerInst
  /-- (iii) -/
  local_ok : M.kappa q.place x.level x.idx q.k

/-- Definition 3.2, second half: the move edge `e` joins `q` and `q'`. -/
def Joins (M : Machine) (e : M.MoveEdge) (q q' : PlaceInst M) : Prop :=
  q.place = M.src e ∧ q'.place = M.dst e ∧
    (match M.issuer e with
     | none => M.Covers q.ownerInst q'.ownerInst
     | some l => ∃ z : ExecInst M, z.level = l ∧ z.WF ∧
         M.Covers z q.ownerInst ∧ M.Covers z q'.ownerInst)

/-- Lemma 3.3. -/
theorem not_reaches_of_not_covers {M : Machine} {x : ExecInst M} {q : PlaceInst M}
    (h : ¬ M.Covers x q.ownerInst) : ¬ M.Reaches x q :=
  fun hr => h hr.covers

end Machine

/-! ## Maps (Definition 4.1) -/

/--
A map of the flow `F` on the machine graph `M`.
`stays v q iv`: the bytes of `v` stay at the place instance `q` over `iv`.
`moves v q q' iv`: the bytes of `v` move from `q` to `q'` over `iv`.
-/
structure PMap {S : Sig} (F : Flow S) (M : Machine) where
  executor : F.O → ExecInst M
  time : F.O → Interval
  stays : S.V → PlaceInst M → Interval → Prop
  moves : S.V → PlaceInst M → PlaceInst M → Interval → Prop
  dur : Nat

/-- (C1) for an arbitrary presence relation. Bytes are counted once per value. -/
def RoomOK (S : Sig) (M : Machine) (present : S.V → PlaceInst M → Nat → Prop) : Prop :=
  ∀ (t : Nat) (q : PlaceInst M) (vs : List S.V),
    vs.Nodup → (∀ v : S.V, v ∈ vs → present v q t) →
    (vs.map S.bytes).sum ≤ M.room q.place

namespace PMap

variable {S : Sig} {F : Flow S} {M : Machine}

/-- What the note leaves implicit: intervals are well formed, instances exist,
and nothing ends after the duration. -/
structure WF (μ : PMap F M) : Prop where
  op : ∀ o : F.O, (μ.time o).WF ∧ (μ.time o).hi ≤ μ.dur ∧ (μ.executor o).WF
  stay : ∀ (v : S.V) (q : PlaceInst M) (iv : Interval),
    μ.stays v q iv → iv.WF ∧ iv.hi ≤ μ.dur ∧ q.WF
  move : ∀ (v : S.V) (q q' : PlaceInst M) (iv : Interval),
    μ.moves v q q' iv → iv.WF ∧ iv.hi ≤ μ.dur ∧ q.WF ∧ q'.WF

/-- Definition 4.3: sourced stays. "Least" is what an inductive predicate gives. -/
inductive Sourced (μ : PMap F M) : S.V → PlaceInst M → Interval → Prop
  /-- (S1) -/
  | input {v : S.V} {q : PlaceInst M} {iv : Interval} :
      μ.stays v q iv → F.IsInput v → iv.lo = 0 → Sourced μ v q iv
  /-- (S2) -/
  | produced {v : S.V} {q : PlaceInst M} {iv : Interval} {o : F.O} :
      μ.stays v q iv → F.writes o v → iv.lo = (μ.time o).hi →
      M.Reaches (μ.executor o) q → Sourced μ v q iv
  /-- (S3) -/
  | moved {v : S.V} {q : PlaceInst M} {iv : Interval}
      {q' : PlaceInst M} {iv' miv : Interval} :
      μ.stays v q iv → μ.moves v q' q miv → miv.hi = iv.lo →
      Sourced μ v q' iv' → iv'.Covers miv → Sourced μ v q iv

theorem Sourced.stay {μ : PMap F M} {v : S.V} {q : PlaceInst M} {iv : Interval}
    (h : μ.Sourced v q iv) : μ.stays v q iv := by
  cases h with
  | input h _ _ => exact h
  | produced h _ _ _ => exact h
  | moved h _ _ _ _ => exact h

/-! ### Law 1: edges go to paths -/

def P1 (μ : PMap F M) : Prop :=
  ∀ (o : F.O) (v : S.V), F.reads o v →
    ∃ (q : PlaceInst M) (iv : Interval), μ.stays v q iv ∧
      M.Reaches (μ.executor o) q ∧ iv.Covers (μ.time o)

def P2 (μ : PMap F M) : Prop :=
  ∀ (o : F.O) (v : S.V), F.writes o v →
    ∃ (q : PlaceInst M) (iv : Interval), μ.stays v q iv ∧
      M.Reaches (μ.executor o) q ∧ iv.lo = (μ.time o).hi

def P3 (μ : PMap F M) : Prop :=
  ∀ (v : S.V) (q : PlaceInst M) (iv : Interval), μ.stays v q iv → μ.Sourced v q iv

def P4 (μ : PMap F M) : Prop :=
  ∀ (v : S.V) (q q' : PlaceInst M) (iv : Interval), μ.moves v q q' iv →
    ∃ e : M.MoveEdge, M.Joins e q q'

structure Law1 (μ : PMap F M) : Prop where
  p1 : μ.P1
  p2 : μ.P2
  p3 : μ.P3
  p4 : μ.P4

/-! ### Law 4: capacity -/

/-- The value `v` has a stay at `q` covering the instant `t`. -/
def Present (μ : PMap F M) (v : S.V) (q : PlaceInst M) (t : Nat) : Prop :=
  ∃ iv : Interval, μ.stays v q iv ∧ iv.CoversInstant t

def C1 (μ : PMap F M) : Prop := RoomOK S M μ.Present

def C2 (μ : PMap F M) : Prop :=
  ∀ (o o' : F.O), o ≠ o' → M.Covers (μ.executor o) (μ.executor o') →
    ¬ (μ.time o).Overlaps (μ.time o')

structure Law4 (μ : PMap F M) : Prop where
  c1 : μ.C1
  c2 : μ.C2

structure Valid (μ : PMap F M) : Prop where
  wf : μ.WF
  law1 : μ.Law1
  law4 : μ.Law4

end PMap

end Mapal
