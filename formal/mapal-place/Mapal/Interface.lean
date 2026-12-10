import Mapal.Faithful

/-!
  The claim of Section 2.2 that `Fl` is the free gs-monoidal category on the
  operations, worked through.

  As the note defines flows the claim fails: an operation reads a *set* of
  values, so it cannot read one value at two argument positions, and results
  are named values, so one value cannot be passed to two parameters. This file
  proves what is true instead and what it costs:

  * `OFlow`: operations with ordered operands, repetition allowed. This is the
    shape the free gs-monoidal category needs (Corradini and Gadducci 1999;
    Fritz and Liang 2023). Erasing the order gives a `Flow` with the same
    evaluation, so every placement theorem applies unchanged.
  * `Collapse`: the erasure identifies `mul(x, x)` with `sq(x)`. The flows of
    the note cannot tell them apart, which is exactly why they are not free.
  * `Flow.rename`, `PMap.rename_valid`: copying at an interface is renaming
    that merges inputs. Evaluation commutes with it, a valid map stays valid
    under it, and the merged value takes its room once.
-/

namespace Mapal

/-! ## Ordered operands -/

/-- A flow whose operations read an ordered family of operands, with repetition allowed. -/
structure OFlow (S : Sig) where
  O : Type
  /-- The argument positions of an operation. -/
  Arg : O → Type
  /-- The value at each argument position. Not required to be injective. -/
  arg : (o : O) → Arg o → S.V
  writes : O → S.V → Prop
  work : O → Nat
  ophi : (o : O) → ((i : Arg o) → S.Val (arg o i)) → (v : S.V) → writes o v → S.Val v
  single_writer : ∀ {o o' : O} {v : S.V}, writes o v → writes o' v → o = o'
  acyclic : WellFounded (fun (o' o : O) => ∃ v : S.V, writes o' v ∧ ∃ i : Arg o, arg o i = v)

namespace OFlow

variable {S : Sig}

/-- Forget the order and the multiplicity of the operands. -/
def toFlow (P : OFlow S) : Flow S where
  O := P.O
  reads := fun o v => ∃ i : P.Arg o, P.arg o i = v
  writes := P.writes
  work := P.work
  phi := fun o env v hw => P.ophi o (fun i => env (P.arg o i) ⟨i, rfl⟩) v hw
  single_writer := P.single_writer
  acyclic := P.acyclic

/-- The evaluation of the erased flow satisfies the ordered equations. -/
theorem eval_ordered (P : OFlow S) (x : P.toFlow.InputEnv) (o : P.O) (v : S.V)
    (hw : P.writes o v) :
    P.toFlow.eval x v = P.ophi o (fun i => P.toFlow.eval x (P.arg o i)) v hw :=
  (P.toFlow.eval_isEval x).2 o v hw

end OFlow

/-! ## The collapse: `mul(x, x)` and `sq(x)` are one flow -/

namespace Collapse

/-- `false` is the input `x`, `true` the result `y`. -/
abbrev S : Sig := ⟨Bool, fun _ => 1, fun _ => Nat⟩

/-- One operation with two argument positions, both reading `x`: `y := mul(x, x)`. -/
def mulxx : OFlow S where
  O := Unit
  Arg := fun _ => Bool
  arg := fun _ _ => false
  writes := fun _ v => v = true
  work := fun _ => 1
  ophi := fun _ env _ _ => env false * env true
  single_writer := fun _ _ => rfl
  acyclic := by
    constructor
    intro a
    constructor
    intro b hb
    obtain ⟨v, hw, _, hr⟩ := hb
    rw [hw] at hr
    cases hr

/-- One operation with one argument position: `y := sq(x)`. -/
def sqx : OFlow S where
  O := Unit
  Arg := fun _ => Unit
  arg := fun _ _ => false
  writes := fun _ v => v = true
  work := fun _ => 1
  ophi := fun _ env _ _ => env () * env ()
  single_writer := fun _ _ => rfl
  acyclic := by
    constructor
    intro a
    constructor
    intro b hb
    obtain ⟨v, hw, _, hr⟩ := hb
    rw [hw] at hr
    cases hr

/-- Erased, they read the same values. -/
theorem same_reads (o : Unit) (v : Bool) :
    mulxx.toFlow.reads o v ↔ sqx.toFlow.reads o v :=
  ⟨fun ⟨_, h⟩ => ⟨(), h⟩, fun ⟨_, h⟩ => ⟨false, h⟩⟩

/--
Erased, they are the same flow: same operations, same values read and written,
same work, same evaluation. A free gs-monoidal category keeps `mul ∘ copy` and
`sq` apart; the flows of the note cannot.
-/
theorem same_eval (x : mulxx.toFlow.InputEnv) :
    mulxx.toFlow.eval x = sqx.toFlow.eval x :=
  mulxx.toFlow.eval_unique x (mulxx.toFlow.eval_isEval x)
    ⟨fun v h => (sqx.toFlow.eval_isEval x).1 v h,
     fun o v hw => (sqx.toFlow.eval_isEval x).2 o v hw⟩

end Collapse

/-! ## Copying at an interface is renaming -/

/--
A renaming of values that respects sizes and data. `tr` and `tr'` carry data
between a value and its image.
-/
structure Renaming (S : Sig) where
  σ : S.V → S.V
  bytes_eq : ∀ v : S.V, S.bytes (σ v) = S.bytes v
  tr : (v : S.V) → S.Val (σ v) → S.Val v
  tr' : (v : S.V) → S.Val v → S.Val (σ v)
  tr_tr' : ∀ (v : S.V) (d : S.Val v), tr v (tr' v d) = d

namespace Renaming

variable {S : Sig}

/--
`r` merges only inputs of `F`: if two values have one image and one of them is
written by an operation, they are the same value.
-/
def Merges (r : Renaming S) (F : Flow S) : Prop :=
  ∀ v₁ v₂ : S.V, r.σ v₁ = r.σ v₂ → (∃ o : F.O, F.writes o v₁) → v₁ = v₂

end Renaming

namespace Flow

variable {S : Sig}

/-- What an operation of the renamed flow computes. -/
noncomputable def renamePhi (F : Flow S) (r : Renaming S) (o : F.O)
    (env' : (v' : S.V) → (∃ v : S.V, r.σ v = v' ∧ F.reads o v) → S.Val v')
    (v' : S.V) (hw' : ∃ v : S.V, r.σ v = v' ∧ F.writes o v) : S.Val v' :=
  (Classical.choose_spec hw').1 ▸
    r.tr' (Classical.choose hw')
      (F.phi o (fun u hu => r.tr u (env' (r.σ u) ⟨u, rfl, hu⟩))
        (Classical.choose hw') (Classical.choose_spec hw').2)

/-- The flow `F` with its values renamed by `r`. Inputs with one image become one input. -/
noncomputable def rename (F : Flow S) (r : Renaming S) (hm : r.Merges F) : Flow S where
  O := F.O
  reads := fun o v' => ∃ v : S.V, r.σ v = v' ∧ F.reads o v
  writes := fun o v' => ∃ v : S.V, r.σ v = v' ∧ F.writes o v
  work := F.work
  phi := renamePhi F r
  single_writer := by
    intro o o' v' h1 h2
    obtain ⟨v₁, e₁, w₁⟩ := h1
    obtain ⟨v₂, e₂, w₂⟩ := h2
    have e := hm v₁ v₂ (e₁.trans e₂.symm) ⟨o, w₁⟩
    rw [e] at w₁
    exact F.single_writer w₁ w₂
  acyclic := by
    have hsub : Subrelation
        (fun (o' o : F.O) => ∃ v' : S.V, (∃ v : S.V, r.σ v = v' ∧ F.writes o' v) ∧
          (∃ v : S.V, r.σ v = v' ∧ F.reads o v))
        (fun (o' o : F.O) => ∃ v : S.V, F.writes o' v ∧ F.reads o v) := by
      intro o' o h
      obtain ⟨v', ⟨v₁, e₁, w₁⟩, ⟨v₂, e₂, r₂⟩⟩ := h
      have e := hm v₁ v₂ (e₁.trans e₂.symm) ⟨o', w₁⟩
      rw [← e] at r₂
      exact ⟨v₁, w₁, r₂⟩
    exact hsub.wf F.acyclic

theorem rename_isInput {F : Flow S} {r : Renaming S} (hm : r.Merges F) {v : S.V}
    (hin : F.IsInput v) : (F.rename r hm).IsInput (r.σ v) := by
  intro (o : F.O) hw
  obtain ⟨v₂, e, w⟩ := hw
  have e' := hm v₂ v e ⟨o, w⟩
  rw [e'] at w
  exact hin o w

/--
Evaluation commutes with renaming: the renamed flow, read back through `r`,
computes what `F` computes on the inputs read back through `r`. For a renaming
that merges two inputs this is `⟦F⟧ ∘ copy`.
-/
theorem rename_eval (F : Flow S) (r : Renaming S) (hm : r.Merges F)
    (x' : (F.rename r hm).InputEnv) (v : S.V) :
    r.tr v ((F.rename r hm).eval x' (r.σ v)) =
      F.eval (fun u hin => r.tr u (x' (r.σ u) (rename_isInput hm hin))) v := by
  have hg : F.IsEval (fun u hin => r.tr u (x' (r.σ u) (rename_isInput hm hin)))
      (fun u => r.tr u ((F.rename r hm).eval x' (r.σ u))) := by
    refine ⟨?_, ?_⟩
    · intro u hin
      show r.tr u ((F.rename r hm).eval x' (r.σ u)) = r.tr u (x' (r.σ u) (rename_isInput hm hin))
      rw [((F.rename r hm).eval_isEval x').1 (r.σ u) (rename_isInput hm hin)]
    · intro o u hw
      have h' : (F.rename r hm).writes o (r.σ u) := ⟨u, rfl, hw⟩
      have e1 := ((F.rename r hm).eval_isEval x').2 o (r.σ u) h'
      have aux : ∀ (v₀ : S.V) (e : r.σ v₀ = r.σ u) (hw₀ : F.writes o v₀)
          (G : (w : S.V) → F.reads o w → S.Val w), v₀ = u →
          r.tr u (e ▸ r.tr' v₀ (F.phi o G v₀ hw₀)) = F.phi o G u hw := by
        intro v₀ e hw₀ G hv
        subst hv
        exact r.tr_tr' _ _
      show r.tr u ((F.rename r hm).eval x' (r.σ u)) =
        F.phi o (fun w _ => r.tr w ((F.rename r hm).eval x' (r.σ w))) u hw
      rw [e1]
      exact aux (Classical.choose h') (Classical.choose_spec h').1 (Classical.choose_spec h').2 _
        (hm _ _ (Classical.choose_spec h').1 ⟨o, (Classical.choose_spec h').2⟩)
  exact congrFun (F.eval_unique _ hg (F.eval_isEval _)) v

end Flow

/-- From a duplicate-free list of images, a duplicate-free list of preimages of the same size in bytes. -/
theorem preimage_list {S : Sig} (r : Renaming S) (P : S.V → Prop) :
    ∀ vs' : List S.V, vs'.Nodup → (∀ v' : S.V, v' ∈ vs' → ∃ v : S.V, r.σ v = v' ∧ P v) →
      ∃ vs : List S.V, vs.Nodup ∧ (∀ v : S.V, v ∈ vs → P v ∧ r.σ v ∈ vs') ∧
        (vs.map S.bytes).sum = (vs'.map S.bytes).sum
  | [], _, _ => ⟨[], List.nodup_nil, (fun _ hv => by cases hv), rfl⟩
  | a' :: l', hnd, hp => by
    obtain ⟨hnotin, hnd'⟩ := List.nodup_cons.mp hnd
    obtain ⟨v, hv, hPv⟩ := hp a' (by simp)
    obtain ⟨vs, hvs, hall, hsum⟩ :=
      preimage_list r P l' hnd' (fun w hw => hp w (List.mem_cons_of_mem _ hw))
    refine ⟨v :: vs, List.nodup_cons.mpr ⟨?_, hvs⟩, ?_, ?_⟩
    · intro hmem
      have h2 := (hall v hmem).2
      rw [hv] at h2
      exact hnotin h2
    · intro w hw
      rcases List.mem_cons.mp hw with e | hw'
      · rw [e]
        refine ⟨hPv, ?_⟩
        rw [hv]
        simp
      · exact ⟨(hall w hw').1, List.mem_cons_of_mem _ (hall w hw').2⟩
    · have hb : S.bytes v = S.bytes a' := by rw [← hv, r.bytes_eq]
      simp only [List.map_cons, List.sum_cons]
      omega

namespace PMap

variable {S : Sig} {F : Flow S} {M : Machine}

/-- The map `μ` with its values renamed by `r`. -/
def rename (μ : PMap F M) (r : Renaming S) (hm : r.Merges F) : PMap (F.rename r hm) M where
  executor := fun (o : F.O) => μ.executor o
  time := fun (o : F.O) => μ.time o
  stays := fun v' q iv => ∃ v : S.V, r.σ v = v' ∧ μ.stays v q iv
  moves := fun v' q q' iv => ∃ v : S.V, r.σ v = v' ∧ μ.moves v q q' iv
  dur := μ.dur

theorem rename_sourced {μ : PMap F M} {r : Renaming S} (hm : r.Merges F)
    {v : S.V} {q : PlaceInst M} {iv : Interval} (hs : μ.Sourced v q iv) :
    (μ.rename r hm).Sourced (r.σ v) q iv := by
  induction hs with
  | input hst hin hlo => exact .input ⟨_, rfl, hst⟩ (Flow.rename_isInput hm hin) hlo
  | produced hst hw hlo hreach =>
    rename_i q iv o
    exact .produced (o := (o : F.O)) ⟨_, rfl, hst⟩ ⟨_, rfl, hw⟩ hlo hreach
  | moved hst hm' hend _ hcov ih => exact .moved ⟨_, rfl, hst⟩ ⟨_, rfl, hm'⟩ hend ih hcov

/--
Aliasing is free. A valid map stays valid when values are renamed, including
when several inputs are merged into one: the merged value then takes its room
once, where the separate inputs took it once each.
-/
theorem rename_valid {μ : PMap F M} (r : Renaming S) (hm : r.Merges F) (hμ : μ.Valid) :
    (μ.rename r hm).Valid where
  wf :=
    ⟨fun (o : F.O) => hμ.wf.op o,
     by
      intro v' q iv hst
      obtain ⟨v, _, hst⟩ := hst
      exact hμ.wf.stay v q iv hst,
     by
      intro v' q q' iv hmv
      obtain ⟨v, _, hmv⟩ := hmv
      exact hμ.wf.move v q q' iv hmv⟩
  law1 :=
    ⟨by
      intro (o : F.O) v' hr
      obtain ⟨v, e, hr⟩ := hr
      obtain ⟨q, iv, hst, hreach, hcov⟩ := hμ.law1.p1 o v hr
      exact ⟨q, iv, ⟨v, e, hst⟩, hreach, hcov⟩,
     by
      intro (o : F.O) v' hw
      obtain ⟨v, e, hw⟩ := hw
      obtain ⟨q, iv, hst, hreach, hlo⟩ := hμ.law1.p2 o v hw
      exact ⟨q, iv, ⟨v, e, hst⟩, hreach, hlo⟩,
     by
      intro v' q iv hst
      obtain ⟨v, e, hst⟩ := hst
      rw [← e]
      exact rename_sourced hm (hμ.law1.p3 v q iv hst),
     by
      intro v' q q' iv hmv
      obtain ⟨v, _, hmv⟩ := hmv
      exact hμ.law1.p4 v q q' iv hmv⟩
  law4 :=
    ⟨by
      intro t q vs' hnd hp
      obtain ⟨vs, hvs, hall, hsum⟩ :=
        preimage_list r (fun v => μ.Present v q t) vs' hnd (by
          intro v' hv'
          obtain ⟨iv, ⟨v, e, hst⟩, hc⟩ := hp v' hv'
          exact ⟨v, e, iv, hst, hc⟩)
      have h := hμ.law4.c1 t q vs hvs (fun v hv => (hall v hv).1)
      rw [← hsum]
      exact h,
     by
      intro (o : F.O) (o' : F.O) hne hcov hov
      exact hμ.law4.c2 o o' hne hcov hov⟩

end PMap

end Mapal
