import Mapal.Compose
import Mapal.Tight

/-!
  A sanity check that the definitions are satisfiable: one operation, on one
  executor with one place, that reads a value and writes its successor. The map
  is valid, tight, goes between two configurations, and the stay of the result
  holds the successor of the input.
-/

namespace Mapal.Example

/-- Two values, `false` (the input) and `true` (the result), one byte each, holding naturals. -/
abbrev S : Sig := ⟨Bool, fun _ => 1, fun _ => Nat⟩

/-- One operation: read `false`, write `true := false + 1`. -/
def F : Flow S where
  O := Unit
  reads := fun _ v => v = false
  writes := fun _ v => v = true
  work := fun _ => 1
  phi := fun _ env _ _ => env false rfl + 1
  single_writer := fun _ _ => rfl
  acyclic := by
    constructor
    intro a
    constructor
    intro y hy
    obtain ⟨v, hw, hr⟩ := hy
    rw [hw] at hr
    exact absurd hr (by decide)

/-- One executor level with one instance, one place of two bytes, no move edge. -/
def M : Machine where
  Level := Unit
  parent := fun _ => none
  mult := fun _ => 1
  count := fun _ => 1
  mult_pos := fun _ => by decide
  count_root := fun _ _ => rfl
  count_child := fun _ _ h => by cases h
  forest := ⟨fun a => ⟨a, fun _ h => by cases h⟩⟩
  Place := Unit
  owner := fun _ => ()
  copies := fun _ => 1
  copies_pos := fun _ => by decide
  room := fun _ => 2
  room_pos := fun _ => by decide
  kappa := fun _ _ _ _ => True
  kappa_single := fun _ _ _ _ => trivial
  reachEdge := fun _ _ => True
  MoveEdge := Empty
  src := fun e => nomatch e
  dst := fun e => nomatch e
  issuer := fun e => nomatch e

def x0 : ExecInst M := ⟨(), 0⟩
def q0 : PlaceInst M := ⟨(), 0, 0⟩

/-- The operation runs over `[0, 1)`; the input stays over `[0, 1)`, the result from `1`. -/
def μ : PMap F M where
  executor := fun _ => x0
  time := fun _ => ⟨0, 1⟩
  stays := fun v q iv => q = q0 ∧ ((v = false ∧ iv = ⟨0, 1⟩) ∨ (v = true ∧ iv = ⟨1, 1⟩))
  moves := fun _ _ _ _ => False
  dur := 1

theorem reach : M.Reaches x0 q0 :=
  ⟨⟨(), trivial, Or.inl (.refl _)⟩, Or.inl (.refl _), trivial⟩

theorem present_false {v : Bool} {q : PlaceInst M} {t : Nat}
    (hp : μ.Present v q t) : v = false := by
  obtain ⟨iv, ⟨_, hcase⟩, hc⟩ := hp
  rcases hcase with ⟨hv, _⟩ | ⟨_, rfl⟩
  · exact hv
  · exfalso
    simp only [Interval.CoversInstant] at hc
    omega

theorem valid : μ.Valid where
  wf :=
    ⟨fun _ => ⟨by show 0 ≤ 1; omega, by show 1 ≤ 1; omega, by show 0 < 1; omega⟩,
     by
      intro v q iv hst
      obtain ⟨hq, hcase⟩ := hst
      subst hq
      have hq0 : q0.WF := ⟨by show 0 < 1; omega, by show 0 < 1; omega⟩
      rcases hcase with ⟨_, rfl⟩ | ⟨_, rfl⟩
      · exact ⟨by show 0 ≤ 1; omega, by show 1 ≤ 1; omega, hq0⟩
      · exact ⟨by show 1 ≤ 1; omega, by show 1 ≤ 1; omega, hq0⟩,
     fun _ _ _ _ hm => hm.elim⟩
  law1 :=
    ⟨by
      intro o v hr
      refine ⟨q0, ⟨0, 1⟩, ⟨rfl, Or.inl ⟨hr, rfl⟩⟩, reach, ?_⟩
      show Interval.Covers ⟨0, 1⟩ ⟨0, 1⟩
      simp [Interval.Covers],
     by
      intro o v hw
      exact ⟨q0, ⟨1, 1⟩, ⟨rfl, Or.inr ⟨hw, rfl⟩⟩, reach, rfl⟩,
     by
      intro v q iv hst
      obtain ⟨hq, hcase⟩ := hst
      subst hq
      rcases hcase with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · exact .input ⟨rfl, Or.inl ⟨rfl, rfl⟩⟩ (fun _ hw => by cases hw) rfl
      · exact .produced (o := ()) ⟨rfl, Or.inr ⟨rfl, rfl⟩⟩ rfl rfl reach,
     fun _ _ _ _ hm => hm.elim⟩
  law4 :=
    ⟨by
      intro t q vs hnd hp
      match vs, hnd, hp with
      | [], _, _ => show 0 ≤ 2; omega
      | [a], _, _ => show 1 + 0 ≤ 2; omega
      | a :: b :: l, hnd, hp =>
        exfalso
        have ha : a = false := present_false (hp a (by simp))
        have hb : b = false := present_false (hp b (by simp))
        have hne := (List.pairwise_cons.mp hnd).1 b (by simp)
        exact hne (ha.trans hb.symm),
     fun _ _ hne _ _ => hne rfl⟩

/-- Nothing can start before time `0`. -/
theorem tight : μ.Tight :=
  ⟨valid, fun o t hc => by
    have h := hc.1
    have h0 : (μ.time o).lo = 0 := rfl
    omega⟩

/-- `μ` goes from "the input is at `q0`" to "the result is at `q0`". -/
theorem goes : μ.Goes (fun v q => v = false ∧ q = q0) (fun v q => v = true ∧ q = q0) where
  valid := valid
  cfg_in := fun v q hk _ hw => by
    have h1 := hk.1
    rw [h1] at hw
    cases hw
  b1_sub := by
    intro v q iv hst _ hlo
    obtain ⟨hq, hcase⟩ := hst
    rcases hcase with ⟨hv, _⟩ | ⟨_, rfl⟩
    · exact ⟨hv, hq⟩
    · cases hlo
  b1_sup := fun v q hk => ⟨⟨0, 1⟩, ⟨hk.2, Or.inl ⟨hk.1, rfl⟩⟩, rfl⟩
  b2 := fun v q hk => ⟨⟨1, 1⟩, ⟨hk.2, Or.inr ⟨hk.1, rfl⟩⟩, rfl⟩

/-- Faithfulness on the example: the stay of the result holds what the flow computes. -/
theorem result_held (x : F.InputEnv) : μ.Holds x true q0 ⟨1, 1⟩ (F.eval x true) :=
  (PMap.faithful valid.law1.p1 valid.law1.p3 x
    (valid.law1.p3 true q0 ⟨1, 1⟩ ⟨rfl, Or.inr ⟨rfl, rfl⟩⟩)).1

/-- And what the flow computes there is the input plus one. -/
theorem result_value (x : F.InputEnv) :
    F.eval x true = x false (fun _ hw => by cases hw) + 1 := by
  have h := (F.eval_isEval x).2 () true rfl
  have hin := (F.eval_isEval x).1 false (fun _ hw => by cases hw)
  rw [h]
  show F.eval x false + 1 = _
  rw [hin]

end Mapal.Example
