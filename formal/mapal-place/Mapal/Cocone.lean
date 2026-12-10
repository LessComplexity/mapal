import Mapal.Compose
import Mapal.Fusion

/-!
  Remark 7.3 (the cocone form), made a theorem.

  The note sketches it and says a general statement needs a definition of
  rewrite on open sub-flows. The definition this file uses: a rewrite from `F`
  to `F'` on sub-flows is a pair of dependence-closed parts `D`, `D'` and a
  value `v` kept by both on which the two flows mean the same. Then any stay of
  `v` in the restriction of any map of `F` to `D` and any stay of `v` in the
  restriction of any map of `F'` to `D'` hold the same data (`PMap.cocone`).

  A monotone map of operations gives such pairs by inverse image
  (`Flow.preimage_depClosed`), and fusion is one (`Flow.fuse_monotone`,
  `PMap.fuse_cocone`).
-/

namespace Mapal

namespace Flow

variable {S : Sig} {F : Flow S}

theorem DepLE.trans {a b c : F.O} (h₁ : F.DepLE a b) (h₂ : F.DepLE b c) : F.DepLE a c := by
  induction h₂ with
  | refl => exact h₁
  | step _ hp ih => exact .step ih hp

/--
Restriction to a dependence-closed part does not change what is computed: every
value an operation of the part writes evaluates the same in the part and in the
whole. `xD` is any input of the part that agrees with the input `x` of the whole.
-/
theorem restrict_eval_writes {D : F.O → Prop} (hD : F.DepClosed D) (x : F.InputEnv)
    (xD : (F.restrict D).InputEnv)
    (hx : ∀ (v : S.V) (hin : F.IsInput v) (hin' : (F.restrict D).IsInput v),
      xD v hin' = x v hin) :
    ∀ o : F.O, D o → ∀ v : S.V, F.writes o v → (F.restrict D).eval xD v = F.eval x v := by
  intro o
  refine F.acyclic.induction
    (C := fun o => D o → ∀ v : S.V, F.writes o v → (F.restrict D).eval xD v = F.eval x v) o ?_
  intro o ih hDo v hw
  have e1 : (F.restrict D).eval xD v = F.phi o (fun u _ => (F.restrict D).eval xD u) v hw :=
    ((F.restrict D).eval_isEval xD).2 ⟨o, hDo⟩ v hw
  have e2 := (F.eval_isEval x).2 o v hw
  have hfun : (fun (u : S.V) (_ : F.reads o u) => (F.restrict D).eval xD u)
      = (fun u _ => F.eval x u) := by
    funext u hu
    by_cases hin : ∃ o' : F.O, F.writes o' u
    · obtain ⟨o', ho'⟩ := hin
      exact ih o' ⟨u, ho', hu⟩ (hD o o' hDo (.step (.refl o') ⟨u, ho', hu⟩)) u ho'
    · have hinF : F.IsInput u := fun o' h => hin ⟨o', h⟩
      have hinR : (F.restrict D).IsInput u :=
        fun (o' : { o : F.O // D o }) h => hin ⟨o'.1, h⟩
      calc (F.restrict D).eval xD u = xD u hinR := ((F.restrict D).eval_isEval xD).1 u hinR
        _ = x u hinF := hx u hinF hinR
        _ = F.eval x u := ((F.eval_isEval x).1 u hinF).symm
  calc (F.restrict D).eval xD v = F.phi o (fun u _ => (F.restrict D).eval xD u) v hw := e1
    _ = F.phi o (fun u _ => F.eval x u) v hw := by rw [hfun]
    _ = F.eval x v := e2.symm

/-- The same for every value the part keeps, read or written. -/
theorem restrict_eval {D : F.O → Prop} (hD : F.DepClosed D) (x : F.InputEnv)
    (xD : (F.restrict D).InputEnv)
    (hx : ∀ (v : S.V) (hin : F.IsInput v) (hin' : (F.restrict D).IsInput v),
      xD v hin' = x v hin)
    {v : S.V} (hk : F.Kept D v) : (F.restrict D).eval xD v = F.eval x v := by
  obtain ⟨o, hDo, hrw⟩ := hk
  rcases hrw with hr | hw
  · by_cases hin : ∃ o' : F.O, F.writes o' v
    · obtain ⟨o', ho'⟩ := hin
      exact restrict_eval_writes hD x xD hx o'
        (hD o o' hDo (.step (.refl o') ⟨v, ho', hr⟩)) v ho'
    · have hinF : F.IsInput v := fun o' h => hin ⟨o', h⟩
      have hinR : (F.restrict D).IsInput v :=
        fun (o' : { o : F.O // D o }) h => hin ⟨o'.1, h⟩
      calc (F.restrict D).eval xD v = xD v hinR := ((F.restrict D).eval_isEval xD).1 v hinR
        _ = x v hinF := hx v hinF hinR
        _ = F.eval x v := ((F.eval_isEval x).1 v hinF).symm
  · exact restrict_eval_writes hD x xD hx o hDo v hw

/--
A map of operations that is monotone for dependence pulls dependence-closed
parts back to dependence-closed parts: the functor `h⁻¹` of Remark 7.3.
-/
theorem preimage_depClosed {F' : Flow S} (h : F.O → F'.O)
    (hmono : ∀ o₁ o₂ : F.O, F.Prec o₁ o₂ → F'.DepLE (h o₁) (h o₂))
    {D' : F'.O → Prop} (hD' : F'.DepClosed D') : F.DepClosed (fun o => D' (h o)) := by
  have hle : ∀ {o' o : F.O}, F.DepLE o' o → F'.DepLE (h o') (h o) := by
    intro o' o hd
    induction hd with
    | refl => exact .refl _
    | step _ hp ih => exact ih.trans (hmono _ _ hp)
  intro o o' hDo hd
  exact hD' (h o) (h o') hDo (hle hd)

/-! ## Fusion as a map of operations -/

open Classical in
/-- Fusion sends both `a` and `b` to the fused operation and every other operation to itself. -/
noncomputable def fuseMap (F : Flow S) {a b : F.O} {u : S.V} (hf : F.Fusable a b u) :
    F.O → { o : F.O // o ≠ a } :=
  fun o => if h : o = a then ⟨b, hf.ne⟩ else ⟨o, h⟩

theorem fuseMap_a {a b : F.O} {u : S.V} (hf : F.Fusable a b u) :
    fuseMap F hf a = (⟨b, hf.ne⟩ : { o : F.O // o ≠ a }) := by
  unfold fuseMap
  rw [dite_eq_left rfl]

theorem fuseMap_ne {a b : F.O} {u : S.V} (hf : F.Fusable a b u) {o : F.O} (h : o ≠ a) :
    fuseMap F hf o = (⟨o, h⟩ : { o : F.O // o ≠ a }) := by
  unfold fuseMap
  rw [dite_eq_right h]

/-- The fusion map is monotone for dependence. -/
theorem fuse_monotone {a b : F.O} {u : S.V} (hf : F.Fusable a b u) :
    ∀ o₁ o₂ : F.O, F.Prec o₁ o₂ → (F.fuse a b u hf).DepLE (fuseMap F hf o₁) (fuseMap F hf o₂) := by
  intro o₁ o₂ hp
  obtain ⟨v, hw, hr⟩ := hp
  by_cases h1 : o₁ = a
  · rw [h1] at hw
    have hv := hf.only_write v hw
    rw [hv] at hr
    have h2 := hf.only_reader o₂ hr
    rw [h1, h2, fuseMap_a hf, fuseMap_ne hf hf.ne]
    exact .refl _
  · rw [fuseMap_ne hf h1]
    have hvu : v ≠ u := by
      intro e
      rw [e] at hw
      exact h1 (F.single_writer hw hf.writes_u)
    by_cases h2 : o₂ = a
    · rw [h2] at hr
      rw [h2, fuseMap_a hf]
      exact .step (.refl _) ⟨v, hw, ⟨fun _ => Or.inl hr, fun hne => absurd rfl hne⟩⟩
    · rw [fuseMap_ne hf h2]
      by_cases h3 : o₂ = b
      · exact .step (.refl _) ⟨v, hw, ⟨fun _ => Or.inr ⟨hr, hvu⟩, fun hne => absurd h3 hne⟩⟩
      · exact .step (.refl _) ⟨v, hw, ⟨fun e => absurd e h3, fun _ => hr⟩⟩

end Flow

namespace PMap

variable {S : Sig}

/--
Remark 7.3, the cocone form. Let `D` and `D'` be dependence-closed parts of two
flows, on any two machine graphs, and `v` a value both parts keep on which the
flows mean the same. Then whatever a stay of `v` holds in the restriction of a
map of `F` to `D` equals whatever a stay of `v` holds in the restriction of a
map of `F'` to `D'`. No law of either map is used.
-/
theorem cocone {F F' : Flow S} {M M' : Machine} {μ : PMap F M} {μ' : PMap F' M'}
    {D : F.O → Prop} {D' : F'.O → Prop} (hD : F.DepClosed D) (hD' : F'.DepClosed D')
    (x : F.InputEnv) (xD : (F.restrict D).InputEnv)
    (hx : ∀ (v : S.V) (hin : F.IsInput v) (hin' : (F.restrict D).IsInput v),
      xD v hin' = x v hin)
    (x' : F'.InputEnv) (xD' : (F'.restrict D').InputEnv)
    (hx' : ∀ (v : S.V) (hin : F'.IsInput v) (hin' : (F'.restrict D').IsInput v),
      xD' v hin' = x' v hin)
    {v : S.V} (hk : F.Kept D v) (hk' : F'.Kept D' v) (hsem : F.eval x v = F'.eval x' v)
    {q : PlaceInst M} {iv : Interval} {d : S.Val v}
    (hd : (μ.restrict D).Holds xD v q iv d)
    {q' : PlaceInst M'} {iv' : Interval} {d' : S.Val v}
    (hd' : (μ'.restrict D').Holds xD' v q' iv' d') : d = d' := by
  rw [hd.eq_eval ((F.restrict D).eval_isEval xD),
    hd'.eq_eval ((F'.restrict D').eval_isEval xD'),
    Flow.restrict_eval hD x xD hx hk, Flow.restrict_eval hD' x' xD' hx' hk', hsem]

/--
Remark 7.3 for fusion. For a dependence-closed part `D'` of the fused flow, the
restriction of the fused map to `D'` and the restriction of the original map to
the inverse image of `D'` hold the same data on every value both keep.
-/
theorem fuse_cocone {F : Flow S} {M : Machine} {μ : PMap F M} {a b : F.O} {u : S.V}
    (hf : F.Fusable a b u) {D' : (F.fuse a b u hf).O → Prop}
    (hD' : (F.fuse a b u hf).DepClosed D')
    (x : F.InputEnv)
    (xD : (F.restrict (fun o => D' (Flow.fuseMap F hf o))).InputEnv)
    (hx : ∀ (v : S.V) (hin : F.IsInput v)
      (hin' : (F.restrict (fun o => D' (Flow.fuseMap F hf o))).IsInput v), xD v hin' = x v hin)
    (xD' : ((F.fuse a b u hf).restrict D').InputEnv)
    (hx' : ∀ (v : S.V) (_ : (F.fuse a b u hf).IsInput v)
      (hin' : ((F.fuse a b u hf).restrict D').IsInput v), xD' v hin' = F.eval x v)
    {v : S.V} (hk : F.Kept (fun o => D' (Flow.fuseMap F hf o)) v)
    (hk' : (F.fuse a b u hf).Kept D' v)
    {q : PlaceInst M} {iv : Interval} {d : S.Val v}
    (hd : (μ.restrict (fun o => D' (Flow.fuseMap F hf o))).Holds xD v q iv d)
    {q' : PlaceInst M} {iv' : Interval} {d' : S.Val v}
    (hd' : ((μ.fuse a b u hf).restrict D').Holds xD' v q' iv' d') : d = d' :=
  cocone (Flow.preimage_depClosed (Flow.fuseMap F hf) (Flow.fuse_monotone hf) hD') hD'
    x xD hx (fun v _ => F.eval x v) xD' hx' hk hk'
    (congrFun (Flow.fuse_eval hf x) v).symm hd hd'

end PMap

end Mapal
