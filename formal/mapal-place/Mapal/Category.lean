import Mapal.Compose

/-!
  What makes valid maps a category over flows (Theorem 6.3 and Corollary 6.4):
  evaluation is functorial, there is an identity map, and composition of maps
  is unital and associative. Composites of flows have their operations in a
  sum type, so "equal" for maps means `PMap.Same` along the evident bijection
  of operations: same executors, times, stays, moves and duration.
-/

namespace Mapal

namespace Interval

theorem eq_of {I J : Interval} (hlo : I.lo = J.lo) (hhi : I.hi = J.hi) : I = J := by
  cases I
  cases J
  simp only at hlo hhi
  subst hlo
  subst hhi
  rfl

end Interval

namespace Flow

variable {S : Sig} {F G H : Flow S}

/-! ## Evaluation is functorial: `⟦G ∘ F⟧ = ⟦G⟧ ∘ ⟦F⟧` -/

/-- The inputs of `G` are fed from the evaluation of `F`. -/
noncomputable def chain (F G : Flow S) (xF : F.InputEnv) : G.InputEnv :=
  fun v _ => F.eval xF v

theorem seq_isInput_left (h : F.Seq G) {v : S.V} (hC : (F.seq G h).IsInput v) :
    F.IsInput v := fun a ha => hC (Sum.inl a) ha

theorem seq_isInput_right (h : F.Seq G) {v : S.V} (hC : (F.seq G h).IsInput v) :
    G.IsInput v := fun b hb => hC (Sum.inr b) hb

/--
Functoriality of evaluation (Section 2.2). Evaluating the composite is
evaluating `F` and then `G` on what `F` computed. `xF` is any input of `F` that
agrees with the input `x` of the composite.
-/
theorem eval_seq (h : F.Seq G) (x : (F.seq G h).InputEnv) (xF : F.InputEnv)
    (hx : ∀ (v : S.V) (hC : (F.seq G h).IsInput v) (hF : F.IsInput v), xF v hF = x v hC) :
    (F.seq G h).eval x = G.eval (chain F G xF) := by
  refine (F.seq G h).eval_unique x ((F.seq G h).eval_isEval x) ⟨?_, ?_⟩
  · intro v hC
    have hG : G.IsInput v := seq_isInput_right h hC
    have hF : F.IsInput v := seq_isInput_left h hC
    calc G.eval (chain F G xF) v = F.eval xF v := (G.eval_isEval (chain F G xF)).1 v hG
      _ = xF v hF := (F.eval_isEval xF).1 v hF
      _ = x v hC := hx v hC hF
  · intro (o : F.O ⊕ G.O) v hw
    cases o with
    | inl a =>
      have hG : G.IsInput v := fun b hb => h.fresh hw hb
      have e1 : G.eval (chain F G xF) v = F.eval xF v :=
        (G.eval_isEval (chain F G xF)).1 v hG
      have hfun : (fun (u : S.V) (_ : F.reads a u) => G.eval (chain F G xF) u)
          = (fun u _ => F.eval xF u) := by
        funext u hu
        exact (G.eval_isEval (chain F G xF)).1 u (fun b hb => h.forward hb hu)
      show G.eval (chain F G xF) v = F.phi a (fun u _ => G.eval (chain F G xF) u) v hw
      rw [e1, hfun]
      exact (F.eval_isEval xF).2 a v hw
    | inr b =>
      exact (G.eval_isEval (chain F G xF)).2 b v hw

/-! ## The identity flow -/

/-- The flow with no operation. -/
def empty (S : Sig) : Flow S where
  O := Empty
  reads := fun _ _ => False
  writes := fun _ _ => False
  work := fun _ => 0
  phi := fun _ _ _ hw => hw.elim
  single_writer := fun hw _ => hw.elim
  acyclic := ⟨fun a => nomatch a⟩

theorem empty_seq (F : Flow S) : (empty S).Seq F :=
  ⟨fun hw => hw.elim, fun _ hr => hr⟩

theorem seq_empty (F : Flow S) : F.Seq (empty S) :=
  ⟨fun _ hb => hb, fun hb => hb.elim⟩

/-! ## Re-bracketing three flows -/

theorem Seq.assocL (h₁ : F.Seq G) (h₂ : G.Seq H) (h₃ : F.Seq H) : (F.seq G h₁).Seq H where
  fresh := by
    intro (a : F.O ⊕ G.O) c v hw hc
    cases a with
    | inl a => exact h₃.fresh hw hc
    | inr b => exact h₂.fresh hw hc
  forward := by
    intro (a : F.O ⊕ G.O) c v hc hr
    cases a with
    | inl a => exact h₃.forward hc hr
    | inr b => exact h₂.forward hc hr

theorem Seq.assocR (h₁ : F.Seq G) (h₂ : G.Seq H) (h₃ : F.Seq H) : F.Seq (G.seq H h₂) where
  fresh := by
    intro a (bc : G.O ⊕ H.O) v hw hbc
    cases bc with
    | inl b => exact h₁.fresh hw hbc
    | inr c => exact h₃.fresh hw hbc
  forward := by
    intro a (bc : G.O ⊕ H.O) v hbc hr
    cases bc with
    | inl b => exact h₁.forward hbc hr
    | inr c => exact h₃.forward hbc hr

end Flow

/-- The evident bijection `(A ⊕ B) ⊕ C → A ⊕ (B ⊕ C)`. -/
def assocFun {A B C : Type} : (A ⊕ B) ⊕ C → A ⊕ (B ⊕ C)
  | .inl (.inl a) => .inl a
  | .inl (.inr b) => .inr (.inl b)
  | .inr c => .inr (.inr c)

def assocInv {A B C : Type} : A ⊕ (B ⊕ C) → (A ⊕ B) ⊕ C
  | .inl a => .inl (.inl a)
  | .inr (.inl b) => .inl (.inr b)
  | .inr (.inr c) => .inr c

theorem assocInv_assocFun {A B C : Type} (x : (A ⊕ B) ⊕ C) : assocInv (assocFun x) = x := by
  cases x with
  | inl ab => cases ab <;> rfl
  | inr c => rfl

theorem assocFun_assocInv {A B C : Type} (x : A ⊕ (B ⊕ C)) : assocFun (assocInv x) = x := by
  cases x with
  | inl a => rfl
  | inr bc => cases bc <;> rfl

namespace PMap

variable {S : Sig} {F G H : Flow S} {M : Machine}

/--
`Same μ μ' e`: the map `μ'` is the map `μ` with its operations renamed by `e`.
-/
structure Same {F F' : Flow S} (μ : PMap F M) (μ' : PMap F' M) (e : F.O → F'.O) : Prop where
  executor : ∀ o : F.O, μ'.executor (e o) = μ.executor o
  time : ∀ o : F.O, μ'.time (e o) = μ.time o
  stays : ∀ (v : S.V) (q : PlaceInst M) (iv : Interval), μ'.stays v q iv ↔ μ.stays v q iv
  moves : ∀ (v : S.V) (q q' : PlaceInst M) (iv : Interval),
    μ'.moves v q q' iv ↔ μ.moves v q q' iv
  dur : μ'.dur = μ.dur

/-! ## The identity map -/

/-- The identity map on a configuration: no operation, a stay `[0, 0)` at every pair. -/
def idMap (M : Machine) (κ : S.V → PlaceInst M → Prop) : PMap (Flow.empty S) M where
  executor := fun (o : Empty) => o.elim
  time := fun (o : Empty) => o.elim
  stays := fun v q iv => κ v q ∧ iv = ⟨0, 0⟩
  moves := fun _ _ _ _ => False
  dur := 0

/-- The identity map goes from a configuration to itself. -/
theorem idMap_goes {κ : S.V → PlaceInst M → Prop}
    (hκ : ∀ (v : S.V) (q : PlaceInst M), κ v q → q.WF) : (idMap M κ).Goes κ κ where
  valid :=
    ⟨⟨fun (o : Empty) => o.elim,
      by
        intro v q iv hst
        obtain ⟨hk, rfl⟩ := hst
        exact ⟨Nat.le_refl 0, Nat.le_refl 0, hκ v q hk⟩,
      fun _ _ _ _ hm => hm.elim⟩,
     ⟨fun (o : Empty) => o.elim,
      fun (o : Empty) => o.elim,
      by
        intro v q iv hst
        refine .input hst (fun _ hw => hw) ?_
        rw [hst.2],
      fun _ _ _ _ hm => hm.elim⟩,
     ⟨by
        intro t q vs hnd hp
        match vs, hp with
        | [], _ => exact Nat.zero_le _
        | a :: l, hp =>
          exfalso
          obtain ⟨iv, ⟨_, rfl⟩, hc⟩ := hp a (by simp)
          simp only [Interval.CoversInstant] at hc
          omega,
      fun (o : Empty) => o.elim⟩⟩
  cfg_in := fun _ _ _ _ hw => hw
  b1_sub := fun _ _ _ hst _ _ => hst.1
  b1_sup := fun _ _ hk => ⟨⟨0, 0⟩, ⟨hk, rfl⟩, rfl⟩
  b2 := fun _ _ hk => ⟨⟨0, 0⟩, ⟨hk, rfl⟩, rfl⟩

/-- Theorem 6.3, left identity: composing with the identity map first changes nothing. -/
theorem id_seq_same (μ : PMap F M) (κ : S.V → PlaceInst M → Prop) :
    Same μ ((idMap M κ).seq μ κ (Flow.empty_seq F)) Sum.inr where
  executor := fun _ => rfl
  time := fun _ => rfl
  dur := Nat.zero_add _
  moves := by
    intro v q q' iv
    constructor
    · intro hm
      rcases hm with hm | ⟨iv₂, hm, rfl⟩
      · exact hm.elim
      · exact hm
    · intro hm
      exact Or.inr ⟨iv, hm, rfl⟩
  stays := by
    intro v q iv
    constructor
    · intro hC
      rcases hC with ⟨⟨hk, rfl⟩, hnb⟩ | ⟨iv₁, iv₂, ⟨_, rfl⟩, _, hst₂, hlo₂, _, rfl⟩ |
        ⟨iv₂, hst₂, _, rfl⟩
      · exact absurd ⟨rfl, hk⟩ hnb
      · obtain ⟨lo, hi⟩ := iv₂
        have h0 : lo = 0 := hlo₂
        subst h0
        exact hst₂
      · exact hst₂
    · intro hst
      by_cases hb : iv.lo = 0 ∧ κ v q
      · obtain ⟨lo, hi⟩ := iv
        have h0 : lo = 0 := hb.1
        subst h0
        exact Or.inr (Or.inl ⟨⟨0, 0⟩, ⟨0, hi⟩, ⟨hb.2, rfl⟩, rfl, hst, rfl, hb.2, rfl⟩)
      · exact Or.inr (Or.inr ⟨iv, hst, hb, rfl⟩)

/-- Theorem 6.3, right identity: composing with the identity map last changes nothing. -/
theorem seq_id_same (μ : PMap F M) (κ' : S.V → PlaceInst M → Prop) :
    Same μ (μ.seq (idMap M κ') κ' (Flow.seq_empty F)) Sum.inl where
  executor := fun _ => rfl
  time := fun _ => rfl
  dur := rfl
  moves := by
    intro v q q' iv
    constructor
    · intro hm
      rcases hm with hm | ⟨iv₂, hm, _⟩
      · exact hm
      · exact hm.elim
    · intro hm
      exact Or.inl hm
  stays := by
    intro v q iv
    constructor
    · intro hC
      rcases hC with ⟨hst, _⟩ | ⟨iv₁, iv₂, hst₁, hhi₁, ⟨_, rfl⟩, _, _, rfl⟩ |
        ⟨iv₂, ⟨hk, rfl⟩, hnb, rfl⟩
      · exact hst
      · have e : (⟨iv₁.lo, 0 + μ.dur⟩ : Interval) = iv₁ :=
          Interval.eq_of rfl (by show 0 + μ.dur = iv₁.hi; omega)
        show μ.stays v q ⟨iv₁.lo, 0 + μ.dur⟩
        rw [e]
        exact hst₁
      · exact absurd ⟨rfl, hk⟩ hnb
    · intro hst
      by_cases hb : iv.hi = μ.dur ∧ κ' v q
      · refine Or.inr (Or.inl ⟨iv, ⟨0, 0⟩, hst, hb.1, ⟨hb.2, rfl⟩, rfl, hb.2, ?_⟩)
        have h1 := hb.1
        exact Interval.eq_of rfl (by show iv.hi = 0 + μ.dur; omega)
      · exact Or.inl ⟨hst, hb⟩

/-! ## Associativity -/

section Assoc

variable {μ : PMap F M} {ν : PMap G M} {ξ : PMap H M}
variable {κ₀ κ₁ κ₂ κ₃ : S.V → PlaceInst M → Prop}

/--
Theorem 6.3, associativity. The two bracketings of three composable maps are
the same map, up to re-bracketing the operations. Unlike the identity laws
this needs the maps to be valid and to go between the configurations: for raw
maps the two bracketings can merge different stays when the middle map has
duration zero.
-/
theorem seq_assoc_same (h₁ : F.Seq G) (h₂ : G.Seq H) (h₃ : F.Seq H)
    (hμ : μ.Goes κ₀ κ₁) (hν : ν.Goes κ₁ κ₂) (hξ : ξ.Goes κ₂ κ₃)
    (hκG : ∀ (v : S.V) (q : PlaceInst M), κ₀ v q → G.IsInput v)
    (hκH : ∀ (v : S.V) (q : PlaceInst M), κ₀ v q → H.IsInput v) :
    Same ((μ.seq ν κ₁ h₁).seq ξ κ₂ (h₁.assocL h₂ h₃))
      (μ.seq (ν.seq ξ κ₂ h₂) κ₁ (h₁.assocR h₂ h₃)) assocFun where
  executor := by
    intro (o : (F.O ⊕ G.O) ⊕ H.O)
    cases o with
    | inl ab => cases ab <;> rfl
    | inr c => rfl
  time := by
    intro (o : (F.O ⊕ G.O) ⊕ H.O)
    cases o with
    | inl ab => cases ab <;> rfl
    | inr c =>
      apply Interval.eq_of
      · show (ξ.time c).lo + ν.dur + μ.dur = (ξ.time c).lo + (μ.dur + ν.dur)
        omega
      · show (ξ.time c).hi + ν.dur + μ.dur = (ξ.time c).hi + (μ.dur + ν.dur)
        omega
  dur := (Nat.add_assoc _ _ _).symm
  moves := by
    intro v q q' iv
    constructor
    · intro hR
      rcases hR with hm | ⟨iv₂, hB, rfl⟩
      · exact Or.inl (Or.inl hm)
      · rcases hB with hm | ⟨j, hm, rfl⟩
        · exact Or.inl (Or.inr ⟨iv₂, hm, rfl⟩)
        · refine Or.inr ⟨j, hm, ?_⟩
          apply Interval.eq_of
          · show j.lo + ν.dur + μ.dur = j.lo + (μ.dur + ν.dur)
            omega
          · show j.hi + ν.dur + μ.dur = j.hi + (μ.dur + ν.dur)
            omega
    · intro hL
      rcases hL with hA | ⟨j, hm, rfl⟩
      · rcases hA with hm | ⟨i, hm, rfl⟩
        · exact Or.inl hm
        · exact Or.inr ⟨i, Or.inl hm, rfl⟩
      · refine Or.inr ⟨j.shift ν.dur, Or.inr ⟨j, hm, rfl⟩, ?_⟩
        apply Interval.eq_of
        · show j.lo + (μ.dur + ν.dur) = j.lo + ν.dur + μ.dur
          omega
        · show j.hi + (μ.dur + ν.dur) = j.hi + ν.dur + μ.dur
          omega
  stays := by
    intro v q iv
    have fG : ∀ {v : S.V} {q : PlaceInst M} {iv : Interval}, μ.stays v q iv → G.IsInput v :=
      fun hst => sourced_fresh h₁ hμ hκG (hμ.valid.law1.p3 _ _ _ hst)
    have fH : ∀ {v : S.V} {q : PlaceInst M} {iv : Interval}, μ.stays v q iv → H.IsInput v :=
      fun hst => sourced_fresh h₃ hμ hκH (hμ.valid.law1.p3 _ _ _ hst)
    have bad1 : ∀ {v : S.V} {q : PlaceInst M} {iv : Interval}, μ.stays v q iv →
        iv.hi = μ.dur + ν.dur → κ₂ v q → (iv.hi = μ.dur ∧ κ₁ v q) := by
      intro v q iv hst hhi hk
      have hle := (hμ.valid.wf.stay v q iv hst).2.1
      obtain ⟨j, hj, hjh⟩ := hν.b2 v q hk
      have hjw := (hν.valid.wf.stay v q j hj).1
      have hjl : j.lo = 0 := by iv_omega
      exact ⟨by omega, hν.b1_sub v q j hj (fG hst) hjl⟩
    have bad2 : ∀ {v : S.V} {q : PlaceInst M} {j : Interval}, ξ.stays v q j →
        j.lo = 0 → κ₁ v q → κ₂ v q := by
      intro v q j hj hl hk
      obtain ⟨i, hi, _⟩ := hμ.b2 v q hk
      exact hξ.b1_sub v q j hj (fH hi) hl
    constructor
    · intro hR
      rcases hR with ⟨hst, hn₁⟩ | ⟨iv₁, iv₂, hs₁, hh₁, hB, hlo, hk₁, rfl⟩ | ⟨iv₂, hB, hn₁, rfl⟩
      · refine Or.inl ⟨Or.inl ⟨hst, hn₁⟩, ?_⟩
        intro hb
        exact hn₁ (bad1 hst hb.1 hb.2)
      · rcases hB with ⟨hs₂, hn₂⟩ | ⟨j₁, j₂, hj₁, hjh, hj₂, hjl, hk₂, rfl⟩ | ⟨j₂, hj₂, hn₂, rfl⟩
        · refine Or.inl ⟨Or.inr (Or.inl ⟨iv₁, iv₂, hs₁, hh₁, hs₂, hlo, hk₁, rfl⟩), ?_⟩
          intro hb
          apply hn₂
          refine ⟨?_, hb.2⟩
          have h0 : iv₂.hi + μ.dur = μ.dur + ν.dur := hb.1
          omega
        · refine Or.inr (Or.inl ⟨⟨iv₁.lo, j₁.hi + μ.dur⟩, j₂,
            Or.inr (Or.inl ⟨iv₁, j₁, hs₁, hh₁, hj₁, hlo, hk₁, rfl⟩), ?_, hj₂, hjl, hk₂, ?_⟩)
          · show j₁.hi + μ.dur = μ.dur + ν.dur
            omega
          · apply Interval.eq_of
            · rfl
            · show j₂.hi + ν.dur + μ.dur = j₂.hi + (μ.dur + ν.dur)
              omega
        · exfalso
          have h0 : j₂.lo + ν.dur = 0 := hlo
          have hl : j₂.lo = 0 := by omega
          exact hn₂ ⟨hl, bad2 hj₂ hl hk₁⟩
      · rcases hB with ⟨hs₂, hn₂⟩ | ⟨j₁, j₂, hj₁, hjh, hj₂, hjl, hk₂, rfl⟩ | ⟨j₂, hj₂, hn₂, rfl⟩
        · refine Or.inl ⟨Or.inr (Or.inr ⟨iv₂, hs₂, hn₁, rfl⟩), ?_⟩
          intro hb
          apply hn₂
          refine ⟨?_, hb.2⟩
          have h0 : iv₂.hi + μ.dur = μ.dur + ν.dur := hb.1
          omega
        · refine Or.inr (Or.inl ⟨j₁.shift μ.dur, j₂,
            Or.inr (Or.inr ⟨j₁, hj₁, hn₁, rfl⟩), ?_, hj₂, hjl, hk₂, ?_⟩)
          · show j₁.hi + μ.dur = μ.dur + ν.dur
            omega
          · apply Interval.eq_of
            · rfl
            · show j₂.hi + ν.dur + μ.dur = j₂.hi + (μ.dur + ν.dur)
              omega
        · refine Or.inr (Or.inr ⟨j₂, hj₂, hn₂, ?_⟩)
          apply Interval.eq_of
          · show j₂.lo + ν.dur + μ.dur = j₂.lo + (μ.dur + ν.dur)
            omega
          · show j₂.hi + ν.dur + μ.dur = j₂.hi + (μ.dur + ν.dur)
            omega
    · intro hL
      rcases hL with ⟨hA, hn⟩ | ⟨iv₁, iv₂, hA, hhi, hx, hlo, hk₂, rfl⟩ | ⟨iv₂, hx, hn, rfl⟩
      · rcases hA with ⟨hst, hn₁⟩ | ⟨i₁, i₂, hs₁, hh₁, hs₂, hl₂, hk₁, rfl⟩ | ⟨i₂, hs₂, hn₁, rfl⟩
        · exact Or.inl ⟨hst, hn₁⟩
        · refine Or.inr (Or.inl ⟨i₁, i₂, hs₁, hh₁, Or.inl ⟨hs₂, ?_⟩, hl₂, hk₁, rfl⟩)
          intro hb
          apply hn
          refine ⟨?_, hb.2⟩
          have h0 := hb.1
          show i₂.hi + μ.dur = μ.dur + ν.dur
          omega
        · refine Or.inr (Or.inr ⟨i₂, Or.inl ⟨hs₂, ?_⟩, hn₁, rfl⟩)
          intro hb
          apply hn
          refine ⟨?_, hb.2⟩
          have h0 := hb.1
          show i₂.hi + μ.dur = μ.dur + ν.dur
          omega
      · have hhi' : iv₁.hi = μ.dur + ν.dur := hhi
        rcases hA with ⟨hst, hn₁⟩ | ⟨i₁, i₂, hs₁, hh₁, hs₂, hl₂, hk₁, rfl⟩ | ⟨i₂, hs₂, hn₁, rfl⟩
        · exact absurd (bad1 hst hhi' hk₂) hn₁
        · have e2 : i₂.hi = ν.dur := by
            have h0 : i₂.hi + μ.dur = μ.dur + ν.dur := hhi'
            omega
          refine Or.inr (Or.inl ⟨i₁, ⟨i₂.lo, iv₂.hi + ν.dur⟩, hs₁, hh₁,
            Or.inr (Or.inl ⟨i₂, iv₂, hs₂, e2, hx, hlo, hk₂, rfl⟩), hl₂, hk₁, ?_⟩)
          apply Interval.eq_of
          · rfl
          · show iv₂.hi + (μ.dur + ν.dur) = iv₂.hi + ν.dur + μ.dur
            omega
        · have e2 : i₂.hi = ν.dur := by
            have h0 : i₂.hi + μ.dur = μ.dur + ν.dur := hhi'
            omega
          refine Or.inr (Or.inr ⟨⟨i₂.lo, iv₂.hi + ν.dur⟩,
            Or.inr (Or.inl ⟨i₂, iv₂, hs₂, e2, hx, hlo, hk₂, rfl⟩), hn₁, ?_⟩)
          apply Interval.eq_of
          · rfl
          · show iv₂.hi + (μ.dur + ν.dur) = iv₂.hi + ν.dur + μ.dur
            omega
      · refine Or.inr (Or.inr ⟨iv₂.shift ν.dur, Or.inr (Or.inr ⟨iv₂, hx, hn, rfl⟩), ?_, ?_⟩)
        · intro hb
          have h0 : iv₂.lo + ν.dur = 0 := hb.1
          have hl : iv₂.lo = 0 := by omega
          exact hn ⟨hl, bad2 hx hl hb.2⟩
        · apply Interval.eq_of
          · show iv₂.lo + (μ.dur + ν.dur) = iv₂.lo + ν.dur + μ.dur
            omega
          · show iv₂.hi + (μ.dur + ν.dur) = iv₂.hi + ν.dur + μ.dur
            omega

end Assoc

end PMap

end Mapal
