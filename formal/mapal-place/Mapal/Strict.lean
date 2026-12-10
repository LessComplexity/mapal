import Mapal.Compose

/-!
  Proposition 6.6: cost is subadditive, and the inequality can be strict.

  The inequality is `PMap.seq_goes` with `PMap.seq_dur`, and the composite of
  two maps that respect the clock respects it (`PMap.seq_respectsClock`). The
  strictness example of the note is built here: two independent operations of
  work 1 on two executor instances that reach one place. Placed as a whole they
  take 1 tick; placed one after the other they take 2.
-/

namespace Mapal

namespace PMap

variable {S : Sig} {F G : Flow S} {M : Machine}

/-- The clock of the example of Proposition 6.6: an operation of work `w` takes `w` ticks. -/
def RespectsClock (μ : PMap F M) : Prop := ∀ o : F.O, (μ.time o).length = F.work o

/-- The composite of two maps that respect the clock respects it. -/
theorem seq_respectsClock {μ : PMap F M} {ν : PMap G M} (κ' : S.V → PlaceInst M → Prop)
    (h : F.Seq G) (hμ : μ.RespectsClock) (hν : ν.RespectsClock) :
    (μ.seq ν κ' h).RespectsClock := by
  intro (o : F.O ⊕ G.O)
  cases o with
  | inl a => exact hμ a
  | inr b =>
    have h1 := hν b
    show ((ν.time b).shift μ.dur).length = G.work b
    iv_omega

end PMap

namespace Strict

/-- Three values: the shared input and the two results. -/
inductive Val3 where
  | x
  | ya
  | yb

abbrev S : Sig := ⟨Val3, fun _ => 1, fun _ => Nat⟩

/-- One operation of work 1 that reads `x` and writes `y`. -/
def flowOf (y : Val3) (hy : y ≠ Val3.x) : Flow S where
  O := Unit
  reads := fun _ v => v = Val3.x
  writes := fun _ v => v = y
  work := fun _ => 1
  phi := fun _ env _ _ => env Val3.x rfl + 1
  single_writer := fun _ _ => rfl
  acyclic := by
    constructor
    intro a
    constructor
    intro b hb
    obtain ⟨v, hw, hr⟩ := hb
    rw [hw] at hr
    exact absurd hr hy

def parentOf : Bool → Option Bool
  | true => some false
  | false => none

def countOf : Bool → Nat
  | true => 2
  | false => 1

/-- A node (`false`) with two cores (`true`), and one place of three bytes owned by the node. -/
def M : Machine where
  Level := Bool
  parent := parentOf
  mult := countOf
  count := countOf
  mult_pos := by intro l; cases l <;> decide
  count_root := by
    intro l h
    cases l with
    | false => rfl
    | true => cases h
  count_child := by
    intro l p h
    cases l with
    | false => cases h
    | true =>
      cases h
      rfl
  forest := by
    have hf : Acc (fun (p l : Bool) => parentOf l = some p) false :=
      ⟨false, fun y h => by cases h⟩
    constructor
    intro a
    cases a with
    | false => exact hf
    | true =>
      constructor
      intro y h
      cases h
      exact hf
  Place := Unit
  owner := fun _ => false
  copies := fun _ => 1
  copies_pos := fun _ => by decide
  room := fun _ => 3
  room_pos := fun _ => by decide
  kappa := fun _ _ _ _ => True
  kappa_single := fun _ _ _ _ => trivial
  reachEdge := fun _ _ => True
  MoveEdge := Empty
  src := fun e => nomatch e
  dst := fun e => nomatch e
  issuer := fun e => nomatch e

def c0 : ExecInst M := ⟨true, 0⟩
def c1 : ExecInst M := ⟨true, 1⟩
def q0 : PlaceInst M := ⟨(), 0, 0⟩

theorem c0_wf : c0.WF := by show 0 < 2; omega
theorem c1_wf : c1.WF := by show 1 < 2; omega
theorem q0_wf : q0.WF := ⟨by show 0 < 1; omega, by show 0 < 1; omega⟩

theorem reach0 : M.Reaches c0 q0 :=
  ⟨⟨false, trivial, Or.inl (.step (p := false) rfl (.refl _))⟩,
   Or.inr (.step (p := false) rfl (.refl _)), trivial⟩

theorem reach1 : M.Reaches c1 q0 :=
  ⟨⟨false, trivial, Or.inl (.step (p := false) rfl (.refl _))⟩,
   Or.inr (.step (p := false) rfl (.refl _)), trivial⟩

/-- A core is an ancestor of nothing but itself. -/
theorem anc_core {x y : ExecInst M} (h : M.Anc x y) : x.level = true → x = y := by
  induction h with
  | refl => intro _; rfl
  | step hp h' ih =>
    rename_i y p
    intro hx
    have e := ih hx
    have hp' : p = true := by
      rw [e] at hx
      exact hx
    exfalso
    rw [hp'] at hp
    have hp2 : parentOf y.level = some true := hp
    cases hl : y.level with
    | false => rw [hl] at hp2; cases hp2
    | true => rw [hl] at hp2; cases hp2

/-- The two cores do not cover one another. -/
theorem not_cov : ¬ M.Covers c0 c1 := by
  intro h
  have e : c0 = c1 := by
    rcases h with h | h
    · exact anc_core h rfl
    · exact (anc_core h rfl).symm
  have e' : (0 : Nat) = 1 := congrArg ExecInst.idx e
  omega

/-- A presence relation in which only `x` is ever present fits the room. -/
theorem room_ok {present : Val3 → PlaceInst M → Nat → Prop}
    (h : ∀ (v : Val3) (q : PlaceInst M) (t : Nat), present v q t → v = Val3.x) :
    RoomOK S M present := by
  intro t q vs hnd hp
  match vs, hnd, hp with
  | [], _, _ => show 0 ≤ 3; omega
  | [a], _, _ => show 1 + 0 ≤ 3; omega
  | a :: b :: l, hnd, hp =>
    exfalso
    have ha := h a q t (hp a (by simp))
    have hb := h b q t (hp b (by simp))
    have hne := (List.pairwise_cons.mp hnd).1 b (by simp)
    exact hne (ha.trans hb.symm)

/-- "The input is at `q0`". -/
def κx : Val3 → PlaceInst M → Prop := fun v q => v = Val3.x ∧ q = q0

/-- "The value `y` is at `q0`". -/
def κof (y : Val3) : Val3 → PlaceInst M → Prop := fun v q => v = y ∧ q = q0

/-! ### One operation alone, on the executor instance `c` -/

def mapOf (y : Val3) (hy : y ≠ Val3.x) (c : ExecInst M) : PMap (flowOf y hy) M where
  executor := fun _ => c
  time := fun _ => ⟨0, 1⟩
  stays := fun v q iv => q = q0 ∧ ((v = Val3.x ∧ iv = ⟨0, 1⟩) ∨ (v = y ∧ iv = ⟨1, 1⟩))
  moves := fun _ _ _ _ => False
  dur := 1

theorem mapOf_valid (y : Val3) (hy : y ≠ Val3.x) (c : ExecInst M)
    (hc : M.Reaches c q0) (hcwf : c.WF) : (mapOf y hy c).Valid where
  wf :=
    ⟨fun _ => ⟨by show 0 ≤ 1; omega, by show 1 ≤ 1; omega, hcwf⟩,
     by
      intro v q iv hst
      obtain ⟨hq, hcase⟩ := hst
      subst hq
      rcases hcase with ⟨_, rfl⟩ | ⟨_, rfl⟩
      · exact ⟨by show 0 ≤ 1; omega, by show 1 ≤ 1; omega, q0_wf⟩
      · exact ⟨by show 1 ≤ 1; omega, by show 1 ≤ 1; omega, q0_wf⟩,
     fun _ _ _ _ hm => hm.elim⟩
  law1 :=
    ⟨by
      intro o v hr
      refine ⟨q0, ⟨0, 1⟩, ⟨rfl, Or.inl ⟨hr, rfl⟩⟩, hc, ?_⟩
      show Interval.Covers ⟨0, 1⟩ ⟨0, 1⟩
      simp [Interval.Covers],
     by
      intro o v hw
      exact ⟨q0, ⟨1, 1⟩, ⟨rfl, Or.inr ⟨hw, rfl⟩⟩, hc, rfl⟩,
     by
      intro v q iv hst
      obtain ⟨hq, hcase⟩ := hst
      subst hq
      rcases hcase with ⟨hv, hi⟩ | ⟨hv, hi⟩
      · subst hv
        subst hi
        exact .input ⟨rfl, Or.inl ⟨rfl, rfl⟩⟩ (fun _ hw => hy hw.symm) rfl
      · subst hi
        exact .produced (o := ()) ⟨rfl, Or.inr ⟨hv, rfl⟩⟩ hv rfl hc,
     fun _ _ _ _ hm => hm.elim⟩
  law4 :=
    ⟨by
      apply room_ok
      intro v q t hp
      obtain ⟨iv, ⟨_, hcase⟩, hcv⟩ := hp
      rcases hcase with ⟨hv, _⟩ | ⟨_, rfl⟩
      · exact hv
      · exfalso
        simp only [Interval.CoversInstant] at hcv
        omega,
     fun _ _ hne _ _ => hne rfl⟩

theorem mapOf_goes (y : Val3) (hy : y ≠ Val3.x) (c : ExecInst M)
    (hc : M.Reaches c q0) (hcwf : c.WF) (κ' : Val3 → PlaceInst M → Prop)
    (hκ' : ∀ (v : Val3) (q : PlaceInst M), κ' v q → (v = Val3.x ∨ v = y) ∧ q = q0) :
    (mapOf y hy c).Goes κx κ' where
  valid := mapOf_valid y hy c hc hcwf
  cfg_in := by
    intro v q hk _ hw
    have h1 : v = Val3.x := hk.1
    have h2 : v = y := hw
    exact hy (h2.symm.trans h1)
  b1_sub := by
    intro v q iv hst _ hlo
    obtain ⟨hq, hcase⟩ := hst
    rcases hcase with ⟨hv, _⟩ | ⟨_, rfl⟩
    · exact ⟨hv, hq⟩
    · cases hlo
  b1_sup := fun v q hk => ⟨⟨0, 1⟩, ⟨hk.2, Or.inl ⟨hk.1, rfl⟩⟩, rfl⟩
  b2 := by
    intro v q hk
    obtain ⟨hv, hq⟩ := hκ' v q hk
    rcases hv with hv | hv
    · exact ⟨⟨0, 1⟩, ⟨hq, Or.inl ⟨hv, rfl⟩⟩, rfl⟩
    · exact ⟨⟨1, 1⟩, ⟨hq, Or.inr ⟨hv, rfl⟩⟩, rfl⟩

theorem mapOf_clock (y : Val3) (hy : y ≠ Val3.x) (c : ExecInst M) :
    (mapOf y hy c).RespectsClock := fun _ => rfl

/-! ### The two flows of the example and their composite -/

theorem ya_ne : Val3.ya ≠ Val3.x := fun h => by cases h
theorem yb_ne : Val3.yb ≠ Val3.x := fun h => by cases h

/-- `F`: the operation `a`, which writes `ya`. -/
abbrev F : Flow S := flowOf Val3.ya ya_ne

/-- `G`: the operation `b`, which writes `yb`. It is independent of `a`. -/
abbrev G : Flow S := flowOf Val3.yb yb_ne

theorem hFG : F.Seq G where
  fresh := by
    intro a b v hw hb
    have h1 : v = Val3.ya := hw
    have h2 : v = Val3.yb := hb
    rw [h1] at h2
    cases h2
  forward := by
    intro a b v hb hr
    have h1 : v = Val3.yb := hb
    have h2 : v = Val3.x := hr
    rw [h1] at h2
    cases h2

/-- The whole, placed at once: `a` on one core and `b` on the other, over the same tick. -/
def whole : PMap (F.seq G hFG) M where
  executor := Sum.elim (fun _ => c0) (fun _ => c1)
  time := fun _ => ⟨0, 1⟩
  stays := fun v q iv => q = q0 ∧
    ((v = Val3.x ∧ iv = ⟨0, 1⟩) ∨ ((v = Val3.ya ∨ v = Val3.yb) ∧ iv = ⟨1, 1⟩))
  moves := fun _ _ _ _ => False
  dur := 1

theorem whole_valid : whole.Valid where
  wf :=
    ⟨by
      intro (o : Unit ⊕ Unit)
      cases o with
      | inl _ => exact ⟨by show 0 ≤ 1; omega, by show 1 ≤ 1; omega, c0_wf⟩
      | inr _ => exact ⟨by show 0 ≤ 1; omega, by show 1 ≤ 1; omega, c1_wf⟩,
     by
      intro v q iv hst
      obtain ⟨hq, hcase⟩ := hst
      subst hq
      rcases hcase with ⟨_, rfl⟩ | ⟨_, rfl⟩
      · exact ⟨by show 0 ≤ 1; omega, by show 1 ≤ 1; omega, q0_wf⟩
      · exact ⟨by show 1 ≤ 1; omega, by show 1 ≤ 1; omega, q0_wf⟩,
     fun _ _ _ _ hm => hm.elim⟩
  law1 :=
    ⟨by
      intro (o : Unit ⊕ Unit) v hr
      have hcov : Interval.Covers ⟨0, 1⟩ ⟨0, 1⟩ := by simp [Interval.Covers]
      cases o with
      | inl _ => exact ⟨q0, ⟨0, 1⟩, ⟨rfl, Or.inl ⟨hr, rfl⟩⟩, reach0, hcov⟩
      | inr _ => exact ⟨q0, ⟨0, 1⟩, ⟨rfl, Or.inl ⟨hr, rfl⟩⟩, reach1, hcov⟩,
     by
      intro (o : Unit ⊕ Unit) v hw
      cases o with
      | inl _ => exact ⟨q0, ⟨1, 1⟩, ⟨rfl, Or.inr ⟨Or.inl hw, rfl⟩⟩, reach0, rfl⟩
      | inr _ => exact ⟨q0, ⟨1, 1⟩, ⟨rfl, Or.inr ⟨Or.inr hw, rfl⟩⟩, reach1, rfl⟩,
     by
      intro v q iv hst
      obtain ⟨hq, hcase⟩ := hst
      subst hq
      rcases hcase with ⟨hv, hi⟩ | ⟨hv, hi⟩
      · subst hv
        subst hi
        refine .input ⟨rfl, Or.inl ⟨rfl, rfl⟩⟩ ?_ rfl
        intro (o : Unit ⊕ Unit) hw
        cases o with
        | inl _ => exact ya_ne (Eq.symm hw)
        | inr _ => exact yb_ne (Eq.symm hw)
      · subst hi
        rcases hv with hv | hv
        · exact .produced (o := Sum.inl ()) ⟨rfl, Or.inr ⟨Or.inl hv, rfl⟩⟩ hv rfl reach0
        · exact .produced (o := Sum.inr ()) ⟨rfl, Or.inr ⟨Or.inr hv, rfl⟩⟩ hv rfl reach1,
     fun _ _ _ _ hm => hm.elim⟩
  law4 :=
    ⟨by
      apply room_ok
      intro v q t hp
      obtain ⟨iv, ⟨_, hcase⟩, hcv⟩ := hp
      rcases hcase with ⟨hv, _⟩ | ⟨_, rfl⟩
      · exact hv
      · exfalso
        simp only [Interval.CoversInstant] at hcv
        omega,
     by
      intro (o : Unit ⊕ Unit) (o' : Unit ⊕ Unit) hne hcov _
      cases o with
      | inl _ =>
        cases o' with
        | inl _ => exact hne rfl
        | inr _ => exact not_cov hcov
      | inr _ =>
        cases o' with
        | inl _ => exact not_cov hcov.symm
        | inr _ => exact hne rfl⟩

theorem whole_goes : whole.Goes κx (κof Val3.yb) where
  valid := whole_valid
  cfg_in := by
    intro v q hk (o : Unit ⊕ Unit) hw
    have h1 : v = Val3.x := hk.1
    cases o with
    | inl _ =>
      have h2 : v = Val3.ya := hw
      exact ya_ne (h2.symm.trans h1)
    | inr _ =>
      have h2 : v = Val3.yb := hw
      exact yb_ne (h2.symm.trans h1)
  b1_sub := by
    intro v q iv hst _ hlo
    obtain ⟨hq, hcase⟩ := hst
    rcases hcase with ⟨hv, _⟩ | ⟨_, rfl⟩
    · exact ⟨hv, hq⟩
    · cases hlo
  b1_sup := fun v q hk => ⟨⟨0, 1⟩, ⟨hk.2, Or.inl ⟨hk.1, rfl⟩⟩, rfl⟩
  b2 := fun v q hk => ⟨⟨1, 1⟩, ⟨hk.2, Or.inr ⟨Or.inr hk.1, rfl⟩⟩, rfl⟩

theorem whole_clock : whole.RespectsClock := by
  intro (o : Unit ⊕ Unit)
  cases o <;> rfl

/--
Proposition 6.6, strictness. For `H = G ∘ F` with the clock "work `w` takes `w`
ticks":

1. the whole has a valid map from `κx` to `κof yb` of duration 1;
2. the parts have valid maps `κx → κx` and `κx → κof yb` of total duration 2;
3. no two valid maps of the parts that respect the clock total less than 2.

So `opt(G ∘ F) ≤ 1 < 2 = opt(F) + opt(G)`.
-/
theorem strict :
    (∃ W : PMap (F.seq G hFG) M,
      W.Goes κx (κof Val3.yb) ∧ W.RespectsClock ∧ W.dur = 1) ∧
    (∃ (μ : PMap F M) (ν : PMap G M),
      μ.Goes κx κx ∧ ν.Goes κx (κof Val3.yb) ∧ μ.RespectsClock ∧ ν.RespectsClock ∧
      μ.dur + ν.dur = 2) ∧
    (∀ (μ : PMap F M) (ν : PMap G M), μ.Valid → ν.Valid →
      μ.RespectsClock → ν.RespectsClock → 2 ≤ μ.dur + ν.dur) := by
  refine ⟨⟨whole, whole_goes, whole_clock, rfl⟩, ?_, ?_⟩
  · refine ⟨mapOf Val3.ya ya_ne c0, mapOf Val3.yb yb_ne c1, ?_, ?_, ?_, ?_, rfl⟩
    · exact mapOf_goes _ _ _ reach0 c0_wf κx (fun v q hk => ⟨Or.inl hk.1, hk.2⟩)
    · exact mapOf_goes _ _ _ reach1 c1_wf (κof Val3.yb) (fun v q hk => ⟨Or.inr hk.1, hk.2⟩)
    · exact mapOf_clock _ _ _
    · exact mapOf_clock _ _ _
  · intro μ ν hμ hν cμ cν
    have a := hμ.wf.op ()
    have b := hν.wf.op ()
    have ca : (μ.time ()).length = 1 := cμ ()
    have cb : (ν.time ()).length = 1 := cν ()
    iv_omega

end Strict

end Mapal
