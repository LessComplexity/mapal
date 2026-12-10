import Mapal.Basic

/-!
  Lemma 2.2 (evaluation), Lemma 4.5 (causality), Theorem 5.2 (faithfulness),
  Corollary 5.3 and Theorem 7.2 (naturality).
-/

namespace Mapal

namespace Flow

variable {S : Sig}

/-! ## Lemma 2.2: evaluation exists and is unique -/

open Classical in
/-- What the operation `o` writes, by recursion along the dependence order. -/
noncomputable def evalOp (F : Flow S) (x : F.InputEnv) :
    (o : F.O) → (v : S.V) → F.writes o v → S.Val v :=
  F.acyclic.fix (C := fun o => (v : S.V) → F.writes o v → S.Val v)
    (fun o rec v hw =>
      F.phi o (fun u hu =>
        if h : ∃ o' : F.O, F.writes o' u then
          rec (Classical.choose h) ⟨u, Classical.choose_spec h, hu⟩ u (Classical.choose_spec h)
        else x u (fun o' ho' => h ⟨o', ho'⟩)) v hw)

open Classical in
/-- The evaluation of `F` at the input `x`. -/
noncomputable def eval (F : Flow S) (x : F.InputEnv) : (v : S.V) → S.Val v :=
  fun u =>
    if h : ∃ o' : F.O, F.writes o' u then
      F.evalOp x (Classical.choose h) u (Classical.choose_spec h)
    else x u (fun o' ho' => h ⟨o', ho'⟩)

open Classical in
theorem evalOp_eq (F : Flow S) (x : F.InputEnv) (o : F.O) (v : S.V) (hw : F.writes o v) :
    F.evalOp x o v hw = F.phi o (fun u _ => F.eval x u) v hw := by
  have h := WellFounded.fix_eq (C := fun o => (v : S.V) → F.writes o v → S.Val v)
    F.acyclic
    (fun o rec v hw =>
      F.phi o (fun u hu =>
        if h : ∃ o' : F.O, F.writes o' u then
          rec (Classical.choose h) ⟨u, Classical.choose_spec h, hu⟩ u (Classical.choose_spec h)
        else x u (fun o' ho' => h ⟨o', ho'⟩)) v hw) o
  exact congrFun (congrFun h v) hw

theorem eval_of_writes (F : Flow S) (x : F.InputEnv) {o : F.O} {v : S.V} (hw : F.writes o v) :
    F.eval x v = F.evalOp x o v hw := by
  have hex : ∃ o' : F.O, F.writes o' v := ⟨o, hw⟩
  have aux : ∀ (o' : F.O) (h' : F.writes o' v), o' = o →
      F.evalOp x o' v h' = F.evalOp x o v hw := by
    intro o' h' e
    subst e
    rfl
  have h1 : F.eval x v = F.evalOp x (Classical.choose hex) v (Classical.choose_spec hex) := by
    unfold eval
    rw [dite_eq_left hex]
  rw [h1]
  exact aux _ _ (F.single_writer (Classical.choose_spec hex) hw)

/-- Lemma 2.2, existence: `eval` is an evaluation. -/
theorem eval_isEval (F : Flow S) (x : F.InputEnv) : F.IsEval x (F.eval x) := by
  refine ⟨?_, ?_⟩
  · intro v hin
    have hne : ¬ ∃ o' : F.O, F.writes o' v := fun ⟨o', ho'⟩ => hin o' ho'
    unfold eval
    rw [dite_eq_right hne]
  · intro o v hw
    rw [F.eval_of_writes x hw, F.evalOp_eq x o v hw]

/-- Lemma 2.2, uniqueness. -/
theorem eval_unique (F : Flow S) (x : F.InputEnv) {e₁ e₂ : (v : S.V) → S.Val v}
    (h₁ : F.IsEval x e₁) (h₂ : F.IsEval x e₂) : e₁ = e₂ := by
  have key : ∀ o : F.O, ∀ v : S.V, F.writes o v → e₁ v = e₂ v := by
    intro o
    refine F.acyclic.induction
      (C := fun o => ∀ v : S.V, F.writes o v → e₁ v = e₂ v) o ?_
    intro o ih v hw
    have hfg : (fun (u : S.V) (_ : F.reads o u) => e₁ u) = (fun u _ => e₂ u) := by
      funext u hu
      by_cases h : ∃ o' : F.O, F.writes o' u
      · obtain ⟨o', ho'⟩ := h
        exact ih o' ⟨u, ho', hu⟩ u ho'
      · have hin : F.IsInput u := fun o' ho' => h ⟨o', ho'⟩
        rw [h₁.1 u hin, h₂.1 u hin]
    calc e₁ v = F.phi o (fun u _ => e₁ u) v hw := h₁.2 o v hw
      _ = F.phi o (fun u _ => e₂ u) v hw := by rw [hfg]
      _ = e₂ v := (h₂.2 o v hw).symm
  funext v
  by_cases h : ∃ o : F.O, F.writes o v
  · obtain ⟨o, ho⟩ := h
    exact key o v ho
  · have hin : F.IsInput v := fun o ho => h ⟨o, ho⟩
    rw [h₁.1 v hin, h₂.1 v hin]

end Flow

namespace PMap

variable {S : Sig} {F : Flow S} {M : Machine}

/-! ## Lemma 4.5: causality -/

/-- Every sourced stay of a value begins at or after the end of its producer. -/
theorem stay_after_producer {μ : PMap F M} (hwf : μ.WF)
    {v : S.V} {q : PlaceInst M} {iv : Interval} (hs : μ.Sourced v q iv) :
    ∀ o : F.O, F.writes o v → (μ.time o).hi ≤ iv.lo := by
  induction hs with
  | input _ hin _ => intro o hw; exact absurd hw (hin o)
  | produced _ hw' hlo _ =>
    intro o hw
    have e := F.single_writer hw hw'
    subst e
    omega
  | moved _ hm hend _ hcov ih =>
    intro o hw
    have h1 := ih o hw
    have h2 := (hwf.move _ _ _ _ hm).1
    iv_omega

/-- Hence a reader starts at or after the end of the producer. -/
theorem reader_after_producer {μ : PMap F M} (hwf : μ.WF) (h1 : μ.P1) (h3 : μ.P3)
    {o r : F.O} {v : S.V} (hw : F.writes o v) (hr : F.reads r v) :
    (μ.time o).hi ≤ (μ.time r).lo := by
  obtain ⟨q, iv, hst, _, hcov⟩ := h1 r v hr
  have h := stay_after_producer hwf (h3 v q iv hst) o hw
  have h2 := (hwf.op r).1
  iv_omega

/-! ## Theorem 5.2: faithfulness -/

/--
Definition 5.1, literal execution, as a relation: `Holds μ x v q iv d` says the
stay of `v` at `q` over `iv` can hold the data `d` when the inputs hold `x`.
The choices the note mentions (which derivation, which covering stay) are the
different derivations of this relation.
-/
inductive Holds (μ : PMap F M) (x : F.InputEnv) :
    (v : S.V) → PlaceInst M → Interval → S.Val v → Prop
  | input {v : S.V} {q : PlaceInst M} {iv : Interval} (hin : F.IsInput v) :
      μ.stays v q iv → iv.lo = 0 → Holds μ x v q iv (x v hin)
  | moved {v : S.V} {q : PlaceInst M} {iv : Interval}
      {q' : PlaceInst M} {iv' miv : Interval} {d : S.Val v} :
      μ.stays v q iv → μ.moves v q' q miv → miv.hi = iv.lo →
      Holds μ x v q' iv' d → iv'.Covers miv → Holds μ x v q iv d
  | produced {v : S.V} {q : PlaceInst M} {iv : Interval} {o : F.O} (hw : F.writes o v)
      (d : (u : S.V) → F.reads o u → S.Val u)
      (pq : (u : S.V) → F.reads o u → PlaceInst M)
      (piv : (u : S.V) → F.reads o u → Interval) :
      μ.stays v q iv → iv.lo = (μ.time o).hi → M.Reaches (μ.executor o) q →
      (∀ (u : S.V) (hu : F.reads o u),
        M.Reaches (μ.executor o) (pq u hu) ∧ (piv u hu).Covers (μ.time o)) →
      (∀ (u : S.V) (hu : F.reads o u), Holds μ x u (pq u hu) (piv u hu) (d u hu)) →
      Holds μ x v q iv (F.phi o d v hw)

/-- A stay that holds data is sourced. -/
theorem Holds.sourced {μ : PMap F M} {x : F.InputEnv}
    {v : S.V} {q : PlaceInst M} {iv : Interval} {d : S.Val v}
    (h : μ.Holds x v q iv d) : μ.Sourced v q iv := by
  induction h with
  | input hin hst hlo => exact .input hst hin hlo
  | moved hst hm hend _ hcov ih => exact .moved hst hm hend ih hcov
  | produced hw d pq piv hst hlo hreach _ _ _ => exact .produced hst hw hlo hreach

/--
Theorem 5.2, first half. Whatever a stay holds is what the flow gives the value.
No law of the map is used, not even well-formedness.
-/
theorem Holds.eq_eval {μ : PMap F M} {x : F.InputEnv}
    {env : (v : S.V) → S.Val v} (henv : F.IsEval x env)
    {v : S.V} {q : PlaceInst M} {iv : Interval} {d : S.Val v}
    (h : μ.Holds x v q iv d) : d = env v := by
  induction h with
  | input hin _ _ => exact (henv.1 _ hin).symm
  | moved _ _ _ _ _ ih => exact ih
  | produced hw d pq piv _ _ _ _ _ ih =>
    have hd : d = fun u _ => env u := by
      funext u hu
      exact ih u hu
    subst hd
    exact (henv.2 _ _ hw).symm

/-- A sourced stay of an input holds something. -/
theorem holds_of_input {μ : PMap F M} (x : F.InputEnv)
    {v : S.V} {q : PlaceInst M} {iv : Interval} (hs : μ.Sourced v q iv) :
    F.IsInput v → ∃ d : S.Val v, μ.Holds x v q iv d := by
  induction hs with
  | input hst hin hlo => intro _; exact ⟨x _ hin, .input hin hst hlo⟩
  | produced _ hw _ _ => intro hin; exact absurd hw (hin _)
  | moved hst hm hend _ hcov ih =>
    intro hin
    obtain ⟨d, hd⟩ := ih hin
    exact ⟨d, .moved hst hm hend hd hcov⟩

/-- A sourced stay of a produced value holds something, under (P1) and (P3). -/
theorem holds_of_writes {μ : PMap F M} (h1 : μ.P1) (h3 : μ.P3) (x : F.InputEnv) :
    ∀ (o : F.O) (v : S.V) (q : PlaceInst M) (iv : Interval),
      μ.Sourced v q iv → F.writes o v → ∃ d : S.Val v, μ.Holds x v q iv d := by
  intro o
  refine F.acyclic.induction
    (C := fun o => ∀ (v : S.V) (q : PlaceInst M) (iv : Interval),
      μ.Sourced v q iv → F.writes o v → ∃ d : S.Val v, μ.Holds x v q iv d) o ?_
  intro o IH v q iv hs
  induction hs with
  | input _ hin _ => intro hw; exact absurd hw (hin o)
  | moved hst hm hend _ hcov ih =>
    intro hw
    obtain ⟨d, hd⟩ := ih hw
    exact ⟨d, .moved hst hm hend hd hcov⟩
  | produced hst hw' hlo hreach =>
    intro hw
    have e := F.single_writer hw' hw
    rw [e] at hlo hreach
    have H : ∀ (u : S.V) (hu : F.reads o u),
        ∃ (q' : PlaceInst M) (iv' : Interval) (d : S.Val u),
          (M.Reaches (μ.executor o) q' ∧ iv'.Covers (μ.time o)) ∧
          μ.Holds x u q' iv' d := by
      intro u hu
      obtain ⟨q', iv', hst', hr', hc'⟩ := h1 o u hu
      have hs' := h3 u q' iv' hst'
      by_cases hin : ∃ o'' : F.O, F.writes o'' u
      · obtain ⟨o'', ho''⟩ := hin
        obtain ⟨d, hd⟩ := IH o'' ⟨u, ho'', hu⟩ u q' iv' hs' ho''
        exact ⟨q', iv', d, ⟨hr', hc'⟩, hd⟩
      · have hin' : F.IsInput u := fun o'' ho'' => hin ⟨o'', ho''⟩
        obtain ⟨d, hd⟩ := holds_of_input x hs' hin'
        exact ⟨q', iv', d, ⟨hr', hc'⟩, hd⟩
    exact ⟨_, Holds.produced hw
      (fun u hu => Classical.choose (Classical.choose_spec (Classical.choose_spec (H u hu))))
      (fun u hu => Classical.choose (H u hu))
      (fun u hu => Classical.choose (Classical.choose_spec (H u hu)))
      hst hlo hreach
      (fun u hu =>
        (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (H u hu)))).1)
      (fun u hu =>
        (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (H u hu)))).2)⟩

/-- Theorem 5.2, second half: every sourced stay holds something, under (P1) and (P3). -/
theorem holds_of_sourced {μ : PMap F M} (h1 : μ.P1) (h3 : μ.P3) (x : F.InputEnv)
    {v : S.V} {q : PlaceInst M} {iv : Interval} (hs : μ.Sourced v q iv) :
    ∃ d : S.Val v, μ.Holds x v q iv d := by
  by_cases h : ∃ o : F.O, F.writes o v
  · obtain ⟨o, ho⟩ := h
    exact holds_of_writes h1 h3 x o v q iv hs ho
  · exact holds_of_input x hs (fun o ho => h ⟨o, ho⟩)

/--
Theorem 5.2 (faithfulness). Under (P1) and (P3), every sourced stay of every
value `v` holds `⟦F⟧(x) v`, and holds nothing else.
-/
theorem faithful {μ : PMap F M} (h1 : μ.P1) (h3 : μ.P3) (x : F.InputEnv)
    {v : S.V} {q : PlaceInst M} {iv : Interval} (hs : μ.Sourced v q iv) :
    μ.Holds x v q iv (F.eval x v) ∧
    ∀ d : S.Val v, μ.Holds x v q iv d → d = F.eval x v := by
  obtain ⟨d, hd⟩ := holds_of_sourced h1 h3 x hs
  have e := hd.eq_eval (F.eval_isEval x)
  subst e
  exact ⟨hd, fun d' hd' => hd'.eq_eval (F.eval_isEval x)⟩

/--
Theorem 5.2, last sentence. Every operation reads, at a place its executor
reaches and for the whole of its run, exactly the data the flow gives its
operands.
-/
theorem reads_faithful {μ : PMap F M} (h1 : μ.P1) (h3 : μ.P3) (x : F.InputEnv)
    {o : F.O} {u : S.V} (hu : F.reads o u) :
    ∃ (q : PlaceInst M) (iv : Interval),
      M.Reaches (μ.executor o) q ∧ iv.Covers (μ.time o) ∧
      μ.Holds x u q iv (F.eval x u) := by
  obtain ⟨q, iv, hst, hr, hc⟩ := h1 o u hu
  exact ⟨q, iv, hr, hc, (faithful h1 h3 x (h3 u q iv hst)).1⟩

/--
Corollary 5.3. Reading a value off any of its stays gives `⟦F⟧(x)`: the run of
the map is the meaning of the flow.
-/
theorem run_eq_eval {μ : PMap F M} (h1 : μ.P1) (h3 : μ.P3) (x : F.InputEnv)
    {v : S.V} {q : PlaceInst M} {iv : Interval} (hst : μ.stays v q iv)
    {d : S.Val v} (hd : μ.Holds x v q iv d) : d = F.eval x v :=
  (faithful h1 h3 x (h3 v q iv hst)).2 d hd

/--
Theorem 7.2 (naturality), in the only form it has: if two flows mean the same
at a value, any two maps of them, on any two machine graphs, hold the same data
there. It is Corollary 5.3 twice and uses no law of either map.
-/
theorem naturality {F' : Flow S} {M' : Machine} {μ : PMap F M} {μ' : PMap F' M'}
    {x : F.InputEnv} {x' : F'.InputEnv} {v : S.V}
    (hsem : F.eval x v = F'.eval x' v)
    {q : PlaceInst M} {iv : Interval} {d : S.Val v} (hd : μ.Holds x v q iv d)
    {q' : PlaceInst M'} {iv' : Interval} {d' : S.Val v} (hd' : μ'.Holds x' v q' iv' d') :
    d = d' := by
  rw [hd.eq_eval (F.eval_isEval x), hd'.eq_eval (F'.eval_isEval x'), hsem]

end PMap

end Mapal
