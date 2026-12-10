import Mapal.Faithful

/-!
  Proposition 7.5: fusion of two operations lifts to maps where the map allows
  it. The fused flow is defined here, shown to mean the same as the original,
  and the fused map is shown valid.
-/

namespace Mapal

namespace Flow

variable {S : Sig}

/-- `a` writes the single value `u`, and `b` is the only reader of `u`. -/
structure Fusable (F : Flow S) (a b : F.O) (u : S.V) : Prop where
  writes_u : F.writes a u
  only_write : ∀ v : S.V, F.writes a v → v = u
  reads_u : F.reads b u
  only_reader : ∀ o : F.O, F.reads o u → o = b

theorem Fusable.ne {F : Flow S} {a b : F.O} {u : S.V} (h : F.Fusable a b u) : b ≠ a := by
  intro e
  have hr := h.reads_u
  rw [e] at hr
  exact F.reads_not_writes hr h.writes_u

theorem Fusable.not_reads {F : Flow S} {a b : F.O} {u : S.V} (h : F.Fusable a b u) :
    ¬ F.reads a u := fun hr => F.reads_not_writes hr h.writes_u

/--
What an operation of the fused flow reads. The fused operation (the one that
was `b`) reads what `a` read and what `b` read except `u`.
-/
def fuseReads (F : Flow S) (a b : F.O) (u : S.V) (o : { o : F.O // o ≠ a }) (v : S.V) : Prop :=
  (o.1 = b → (F.reads a v ∨ (F.reads o.1 v ∧ v ≠ u))) ∧ (o.1 ≠ b → F.reads o.1 v)

open Classical in
/-- What an operation of the fused flow computes: the fused one runs `a`, then `b`. -/
noncomputable def fusePhi (F : Flow S) (a b : F.O) (u : S.V) (hau : F.writes a u)
    (o : { o : F.O // o ≠ a }) (env : (v : S.V) → fuseReads F a b u o v → S.Val v)
    (v : S.V) (hw : F.writes o.1 v) : S.Val v :=
  if hb : o.1 = b then
    F.phi o.1 (fun w hw' =>
      if hu : w = u then
        hu ▸ F.phi a (fun z hz => env z ⟨fun _ => Or.inl hz, fun hne => absurd hb hne⟩) u hau
      else env w ⟨fun _ => Or.inr ⟨hw', hu⟩, fun hne => absurd hb hne⟩) v hw
  else
    F.phi o.1 (fun w hw' => env w ⟨fun e => absurd e hb, fun _ => hw'⟩) v hw

theorem fuse_acyclic (F : Flow S) {a b : F.O} {u : S.V} (h : F.Fusable a b u) :
    WellFounded (fun (o' o : { o : F.O // o ≠ a }) =>
      ∃ v : S.V, F.writes o'.1 v ∧ fuseReads F a b u o v) := by
  have hsub : Subrelation
      (fun (o' o : { o : F.O // o ≠ a }) => ∃ v : S.V, F.writes o'.1 v ∧ fuseReads F a b u o v)
      (InvImage (Relation.TransGen (fun (o' o : F.O) => ∃ v : S.V, F.writes o' v ∧ F.reads o v))
        (fun o : { o : F.O // o ≠ a } => o.1)) := by
    intro o' o hr
    obtain ⟨v, hw, hrd⟩ := hr
    by_cases hb : o.1 = b
    · rcases hrd.1 hb with hra | ⟨hro, _⟩
      · have h2 : ∃ w : S.V, F.writes a w ∧ F.reads o.1 w :=
          ⟨u, h.writes_u, by rw [hb]; exact h.reads_u⟩
        exact Relation.TransGen.tail (Relation.TransGen.single ⟨v, hw, hra⟩) h2
      · exact Relation.TransGen.single ⟨v, hw, hro⟩
    · exact Relation.TransGen.single ⟨v, hw, hrd.2 hb⟩
  exact hsub.wf (InvImage.wf _ F.acyclic.transGen)

open Classical in
/--
The fused flow: `a` is removed, `b` becomes the fused operation, and nobody
writes or reads `u` any more.
-/
noncomputable def fuse (F : Flow S) (a b : F.O) (u : S.V) (h : F.Fusable a b u) : Flow S where
  O := { o : F.O // o ≠ a }
  reads := fuseReads F a b u
  writes := fun o v => F.writes o.1 v
  work := fun o => if o.1 = b then F.work a + F.work b else F.work o.1
  phi := fusePhi F a b u h.writes_u
  single_writer := fun h1 h2 => Subtype.ext (F.single_writer h1 h2)
  acyclic := fuse_acyclic F h

open Classical in
/-- An evaluation of `F` is an evaluation of the fused flow. -/
theorem fuse_isEval {F : Flow S} {a b : F.O} {u : S.V} (h : F.Fusable a b u)
    {x : F.InputEnv} {env : (v : S.V) → S.Val v} (henv : F.IsEval x env) :
    (F.fuse a b u h).IsEval (fun v _ => env v) env := by
  refine ⟨fun _ _ => rfl, ?_⟩
  intro (o : { o : F.O // o ≠ a }) v hw
  show env v = fusePhi F a b u h.writes_u o (fun w _ => env w) v hw
  by_cases hb : o.1 = b
  · have hfun : (fun (w : S.V) (_ : F.reads o.1 w) =>
        if hu : w = u then hu ▸ F.phi a (fun z _ => env z) u h.writes_u else env w)
        = (fun w _ => env w) := by
      funext w hw'
      by_cases hu : w = u
      · subst hu
        rw [dite_eq_left rfl]
        exact (henv.2 a w h.writes_u).symm
      · rw [dite_eq_right hu]
    have key : fusePhi F a b u h.writes_u o (fun w _ => env w) v hw
        = F.phi o.1 (fun (w : S.V) (_ : F.reads o.1 w) =>
            if hu : w = u then hu ▸ F.phi a (fun z _ => env z) u h.writes_u else env w) v hw := by
      unfold fusePhi
      rw [dite_eq_left hb]
    rw [key, hfun]
    exact henv.2 o.1 v hw
  · have key : fusePhi F a b u h.writes_u o (fun w _ => env w) v hw
        = F.phi o.1 (fun w _ => env w) v hw := by
      unfold fusePhi
      rw [dite_eq_right hb]
    rw [key]
    exact henv.2 o.1 v hw

/--
Fusion preserves meaning: fed the values `F` computes, the fused flow computes
the same value everywhere. (`u` is an input of the fused flow that nothing
reads.)
-/
theorem fuse_eval {F : Flow S} {a b : F.O} {u : S.V} (h : F.Fusable a b u) (x : F.InputEnv) :
    (F.fuse a b u h).eval (fun v _ => F.eval x v) = F.eval x :=
  (F.fuse a b u h).eval_unique _ ((F.fuse a b u h).eval_isEval _)
    (fuse_isEval h (F.eval_isEval x))

end Flow

namespace PMap

variable {S : Sig} {F : Flow S} {M : Machine}

open Classical in
/--
The fused map of Proposition 7.5: `u` with its stays and moves is deleted, and
`a`, `b` are replaced by one operation on the executor of `b` over
`[start of a, end of b)`.
-/
noncomputable def fuse (μ : PMap F M) (a b : F.O) (u : S.V) (h : F.Fusable a b u) :
    PMap (F.fuse a b u h) M where
  executor := fun (o : { o : F.O // o ≠ a }) => μ.executor o.1
  time := fun (o : { o : F.O // o ≠ a }) =>
    if o.1 = b then ⟨(μ.time a).lo, (μ.time b).hi⟩ else μ.time o.1
  stays := fun v q iv => μ.stays v q iv ∧ v ≠ u
  moves := fun v q q' iv => μ.moves v q q' iv ∧ v ≠ u
  dur := μ.dur

theorem fuse_time_b (μ : PMap F M) {a b : F.O} {u : S.V} (h : F.Fusable a b u)
    (o : { o : F.O // o ≠ a }) (hb : o.1 = b) :
    (μ.fuse a b u h).time o = ⟨(μ.time a).lo, (μ.time b).hi⟩ := by
  simp [fuse, hb]

theorem fuse_time_ne (μ : PMap F M) {a b : F.O} {u : S.V} (h : F.Fusable a b u)
    (o : { o : F.O // o ≠ a }) (hb : o.1 ≠ b) :
    (μ.fuse a b u h).time o = μ.time o.1 := by
  simp [fuse, hb]

/-- The hypotheses of Proposition 7.5 on the map. -/
structure FuseOK (μ : PMap F M) (a b : F.O) (u : S.V) : Prop where
  /-- `a` and `b` run on the same executor instance. -/
  same_exec : μ.executor a = μ.executor b
  /-- No other operation on a covering instance meets the gap between `a` and `b`. -/
  gap_free : ∀ o : F.O, o ≠ a → o ≠ b → M.Covers (μ.executor o) (μ.executor a) →
    ¬ (μ.time o).Overlaps ⟨(μ.time a).hi, (μ.time b).lo⟩
  /-- Every operand of `a` or `b` other than `u` is within reach for the whole fused run. -/
  operands : ∀ v : S.V, (F.reads a v ∨ F.reads b v) → v ≠ u →
    ∃ (q : PlaceInst M) (iv : Interval), μ.Sourced v q iv ∧
      M.Reaches (μ.executor a) q ∧ iv.Covers ⟨(μ.time a).lo, (μ.time b).hi⟩

theorem fuse_sourced {μ : PMap F M} {a b : F.O} {u : S.V} (h : F.Fusable a b u)
    {v : S.V} {q : PlaceInst M} {iv : Interval} (hs : μ.Sourced v q iv) :
    v ≠ u → (μ.fuse a b u h).Sourced v q iv := by
  induction hs with
  | input hst hin hlo =>
    intro hvu
    exact .input ⟨hst, hvu⟩ (fun (o : { o : F.O // o ≠ a }) hw => hin o.1 hw) hlo
  | produced hst hw hlo hreach =>
    rename_i q iv w
    intro hvu
    have hwa : w ≠ a := by
      intro e
      rw [e] at hw
      exact hvu (h.only_write v hw)
    refine .produced (o := (⟨w, hwa⟩ : { o : F.O // o ≠ a })) ⟨hst, hvu⟩ hw ?_ hreach
    by_cases hb : w = b
    · rw [fuse_time_b μ h ⟨w, hwa⟩ hb]
      show iv.lo = (μ.time b).hi
      rw [← hb]
      exact hlo
    · rw [fuse_time_ne μ h ⟨w, hwa⟩ hb]
      exact hlo
  | moved hst hm hend _ hcov ih =>
    intro hvu
    exact .moved ⟨hst, hvu⟩ ⟨hm, hvu⟩ hend (ih hvu) hcov

/--
Proposition 7.5 (fusion lifts where the map allows it). Under the hypotheses
`FuseOK`, the fused map is a valid map of the fused flow.
-/
theorem fuse_valid {μ : PMap F M} {a b : F.O} {u : S.V} (h : F.Fusable a b u)
    (hμ : μ.Valid) (hok : μ.FuseOK a b u) : (μ.fuse a b u h).Valid := by
  have hcaus : (μ.time a).hi ≤ (μ.time b).lo :=
    reader_after_producer hμ.wf hμ.law1.p1 hμ.law1.p3 h.writes_u h.reads_u
  have hwa := hμ.wf.op a
  have hwb := hμ.wf.op b
  -- an operation other than the fused one, on a covering instance, misses the fused run
  have key : ∀ o : { o : F.O // o ≠ a }, o.1 ≠ b →
      M.Covers (μ.executor o.1) (μ.executor a) →
      ¬ (μ.time o.1).Overlaps ⟨(μ.time a).lo, (μ.time b).hi⟩ := by
    intro o hb hc hov
    obtain ⟨t, h1, h2⟩ := hov
    have h2lo : (μ.time a).lo ≤ t := h2.1
    have h2hi : t < (μ.time b).hi := h2.2
    by_cases hta : t < (μ.time a).hi
    · exact hμ.law4.c2 o.1 a o.2 hc ⟨t, h1, ⟨h2lo, hta⟩⟩
    · by_cases htb : (μ.time b).lo ≤ t
      · have hc' : M.Covers (μ.executor o.1) (μ.executor b) := by
          rw [← hok.same_exec]
          exact hc
        exact hμ.law4.c2 o.1 b hb hc' ⟨t, h1, ⟨htb, h2hi⟩⟩
      · exact hok.gap_free o.1 o.2 hb hc
          ⟨t, h1, ⟨Nat.le_of_not_lt hta, Nat.lt_of_not_le htb⟩⟩
  refine ⟨⟨?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_⟩⟩
  · -- WF, operations
    intro (o : { o : F.O // o ≠ a })
    by_cases hb : o.1 = b
    · rw [fuse_time_b μ h o hb]
      refine ⟨?_, hwb.2.1, (hμ.wf.op o.1).2.2⟩
      have h1 := hwa.1
      have h2 := hwb.1
      iv_omega
    · rw [fuse_time_ne μ h o hb]
      exact hμ.wf.op o.1
  · exact fun v q iv hst => hμ.wf.stay v q iv hst.1
  · exact fun v q q' iv hm => hμ.wf.move v q q' iv hm.1
  · -- (P1)
    intro (o : { o : F.O // o ≠ a }) v hr
    by_cases hb : o.1 = b
    · rw [fuse_time_b μ h o hb]
      have hvu : v ≠ u ∧ (F.reads a v ∨ F.reads b v) := by
        rcases hr.1 hb with hra | ⟨hro, hne⟩
        · refine ⟨?_, Or.inl hra⟩
          intro e
          rw [e] at hra
          exact h.not_reads hra
        · refine ⟨hne, Or.inr ?_⟩
          rw [← hb]
          exact hro
      obtain ⟨q, iv, hs, hreach, hcov⟩ := hok.operands v hvu.2 hvu.1
      refine ⟨q, iv, ⟨hs.stay, hvu.1⟩, ?_, hcov⟩
      show M.Reaches (μ.executor o.1) q
      rw [hb, ← hok.same_exec]
      exact hreach
    · rw [fuse_time_ne μ h o hb]
      have hro := hr.2 hb
      obtain ⟨q, iv, hst, hreach, hcov⟩ := hμ.law1.p1 o.1 v hro
      have hvu : v ≠ u := by
        intro e
        rw [e] at hro
        exact hb (h.only_reader o.1 hro)
      exact ⟨q, iv, ⟨hst, hvu⟩, hreach, hcov⟩
  · -- (P2)
    intro (o : { o : F.O // o ≠ a }) v hw
    have hw' : F.writes o.1 v := hw
    obtain ⟨q, iv, hst, hreach, hlo⟩ := hμ.law1.p2 o.1 v hw'
    have hvu : v ≠ u := by
      intro e
      rw [e] at hw'
      exact o.2 (F.single_writer hw' h.writes_u)
    refine ⟨q, iv, ⟨hst, hvu⟩, hreach, ?_⟩
    by_cases hb : o.1 = b
    · rw [fuse_time_b μ h o hb]
      show iv.lo = (μ.time b).hi
      rw [← hb]
      exact hlo
    · rw [fuse_time_ne μ h o hb]
      exact hlo
  · -- (P3)
    exact fun v q iv hst => fuse_sourced h (hμ.law1.p3 v q iv hst.1) hst.2
  · -- (P4)
    exact fun v q q' iv hm => hμ.law1.p4 v q q' iv hm.1
  · -- (C1)
    intro t q vs hnd hp
    refine hμ.law4.c1 t q vs hnd (fun v hv => ?_)
    obtain ⟨iv, hst, hc⟩ := hp v hv
    exact ⟨iv, hst.1, hc⟩
  · -- (C2)
    intro (o : { o : F.O // o ≠ a }) (o' : { o : F.O // o ≠ a }) hne hcov hov
    have hcov' : M.Covers (μ.executor o.1) (μ.executor o'.1) := hcov
    by_cases hb : o.1 = b
    · by_cases hb' : o'.1 = b
      · exact hne (Subtype.ext (hb.trans hb'.symm))
      · rw [fuse_time_b μ h o hb, fuse_time_ne μ h o' hb'] at hov
        obtain ⟨t, h1, h2⟩ := hov
        refine key o' hb' ?_ ⟨t, h2, h1⟩
        rw [hok.same_exec, ← hb]
        exact hcov'.symm
    · by_cases hb' : o'.1 = b
      · rw [fuse_time_ne μ h o hb, fuse_time_b μ h o' hb'] at hov
        refine key o hb ?_ hov
        rw [hok.same_exec, ← hb']
        exact hcov'
      · rw [fuse_time_ne μ h o hb, fuse_time_ne μ h o' hb'] at hov
        exact hμ.law4.c2 o.1 o'.1 (fun e => hne (Subtype.ext e)) hcov' hov

/-- The fused map keeps the duration; the fused operation runs from the start of `a` to the end of `b`. -/
theorem fuse_dur (μ : PMap F M) {a b : F.O} {u : S.V} (h : F.Fusable a b u) :
    (μ.fuse a b u h).dur = μ.dur := rfl

end PMap

end Mapal
