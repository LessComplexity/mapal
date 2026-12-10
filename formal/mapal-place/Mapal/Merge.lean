import Mapal.Fusion
import Mapal.Strict

/-!
  Two theorems on rewrites and the clock:
  1. Common subexpression elimination (`Flow.merge`, `PMap.merge_valid`):
     merging two deterministic twin operations `a` and `b` preserves meaning
     (`Flow.merge_eval`), lifts to maps (`PMap.merge_valid`), keeps duration,
     and preserves `RespectsClock`.
  2. Exact clock characterization of `PMap.fuse` (`PMap.fuse_respectsClock_iff_no_gap`):
     fusing `a` into `b` preserves `RespectsClock` if and only if there is no
     idle gap between `a` and `b` (`(μ.time a).hi = (μ.time b).lo`), correcting
     the unqualified claim in Remark 4.2 of the original note.
-/

namespace Mapal

namespace Flow

variable {S : Sig}

/-! ## Common subexpression elimination (merging twin operations) -/

/--
`a` and `b` are deterministic twin operations: distinct, reading the exact same
values, `a` writes `u`, `b` writes only `w` (same type as `u`), and `a` and `b`
compute the same function (`same_phi` — determinism).
-/
structure Mergeable (F : Flow S) (a b : F.O) (u w : S.V) : Prop where
  ne : b ≠ a
  writes_a : F.writes a u
  writes_b : F.writes b w
  only_write_b : ∀ v : S.V, F.writes b v → v = w
  same_reads : ∀ v : S.V, F.reads a v ↔ F.reads b v
  same_val : S.Val u = S.Val w
  same_phi : ∀ (env : (v : S.V) → S.Val v),
    same_val ▸ F.phi a (fun v _ => env v) u writes_a =
      F.phi b (fun v _ => env v) w writes_b

theorem Mergeable.u_ne_w {F : Flow S} {a b : F.O} {u w : S.V} (h : F.Mergeable a b u w) :
    u ≠ w := by
  intro e
  subst e
  exact h.ne (F.single_writer h.writes_b h.writes_a)

theorem Mergeable.not_reads_w {F : Flow S} {a b : F.O} {u w : S.V} (h : F.Mergeable a b u w) :
    ¬ F.reads a w := fun hr => F.reads_not_writes ((h.same_reads w).mp hr) h.writes_b

/-- Reads after merging `b` into `a`: every read of `w` is redirected to `u`. -/
def mergeReads (F : Flow S) (b : F.O) (u w : S.V) (o : { o : F.O // o ≠ b }) (v : S.V) : Prop :=
  (F.reads o.1 v ∧ v ≠ w) ∨ (v = u ∧ F.reads o.1 w)

open Classical in
/-- Semantics after merging `b` into `a`: reads of `w` fetch `u` (cast along `same_val`). -/
noncomputable def mergePhi (F : Flow S) {a b : F.O} {u w : S.V} (h : F.Mergeable a b u w)
    (o : { o : F.O // o ≠ b }) (env : (v : S.V) → mergeReads F b u w o v → S.Val v)
    (v : S.V) (hw : F.writes o.1 v) : S.Val v :=
  F.phi o.1 (fun z hz =>
    if hzw : z = w then
      hzw ▸ (h.same_val ▸ env u (Or.inr ⟨rfl, hzw ▸ hz⟩))
    else env z (Or.inl ⟨hz, hzw⟩)) v hw

/-- Acyclicity of the merged flow by well-founded induction on `F.acyclic`. -/
theorem merge_acyclic (F : Flow S) {a b : F.O} {u w : S.V} (h : F.Mergeable a b u w) :
    WellFounded (fun (o' o : { o : F.O // o ≠ b }) =>
      ∃ v : S.V, F.writes o'.1 v ∧ mergeReads F b u w o v) := by
  let R : { o : F.O // o ≠ b } → { o : F.O // o ≠ b } → Prop :=
    fun o' o => ∃ v : S.V, F.writes o'.1 v ∧ mergeReads F b u w o v
  have key : ∀ x : F.O,
      (∀ hx : x ≠ b, Acc R ⟨x, hx⟩) ∧ (x = b → Acc R ⟨a, h.ne.symm⟩) := by
    intro x
    refine F.acyclic.induction
      (C := fun x => (∀ hx : x ≠ b, Acc R ⟨x, hx⟩) ∧ (x = b → Acc R ⟨a, h.ne.symm⟩)) x ?_
    intro x ih
    refine ⟨?_, ?_⟩
    · intro hx
      constructor
      intro o' ⟨v, hw, hmr⟩
      rcases hmr with ⟨hr, _⟩ | ⟨rfl, hrw⟩
      · exact (ih o'.1 ⟨v, hw, hr⟩).1 o'.2
      · have ea : o'.1 = a := F.single_writer hw h.writes_a
        have eo : o' = ⟨a, h.ne.symm⟩ := Subtype.ext ea
        rw [eo]
        exact (ih b ⟨w, h.writes_b, hrw⟩).2 rfl
    · intro hxb
      subst hxb
      constructor
      intro o' ⟨v, hw, hmr⟩
      rcases hmr with ⟨hr, _⟩ | ⟨_, hrw⟩
      · exact (ih o'.1 ⟨v, hw, (h.same_reads v).mp hr⟩).1 o'.2
      · exact absurd hrw h.not_reads_w
  constructor
  intro o
  exact (key o.1).1 o.2

open Classical in
/-- The merged flow (CSE): `b` is deleted and every read of `w` reads `u`. -/
noncomputable def merge (F : Flow S) (a b : F.O) (u w : S.V) (h : F.Mergeable a b u w) : Flow S where
  O := { o : F.O // o ≠ b }
  reads := mergeReads F b u w
  writes := fun o v => F.writes o.1 v
  work := fun o => F.work o.1
  phi := mergePhi F h
  single_writer := fun h1 h2 => Subtype.ext (F.single_writer h1 h2)
  acyclic := merge_acyclic F h

open Classical in
theorem merge_isEval {F : Flow S} {a b : F.O} {u w : S.V} (h : F.Mergeable a b u w)
    {x : F.InputEnv} {env : (v : S.V) → S.Val v} (henv : F.IsEval x env) :
    (F.merge a b u w h).IsEval (fun v _ => env v) env := by
  have heq_uw : h.same_val ▸ env u = env w := by
    rw [henv.2 a u h.writes_a, henv.2 b w h.writes_b]
    exact h.same_phi env
  refine ⟨fun _ _ => rfl, ?_⟩
  intro (o : { o : F.O // o ≠ b }) v hw
  show env v = mergePhi F h o (fun z _ => env z) v hw
  have hfun : (fun (z : S.V) (hz : F.reads o.1 z) =>
      if hzw : z = w then hzw ▸ (h.same_val ▸ env u) else env z)
      = (fun z _ => env z) := by
    funext z hz
    by_cases hzw : z = w
    · subst hzw
      rw [dite_eq_left rfl]
      exact heq_uw
    · rw [dite_eq_right hzw]
  unfold mergePhi
  rw [hfun]
  exact henv.2 o.1 v hw

/-- CSE preserves meaning: fed the values `F` computes, the merged flow agrees everywhere. -/
theorem merge_eval {F : Flow S} {a b : F.O} {u w : S.V} (h : F.Mergeable a b u w)
    (x : F.InputEnv) :
    (F.merge a b u w h).eval (fun v _ => F.eval x v) = F.eval x :=
  (F.merge a b u w h).eval_unique _ ((F.merge a b u w h).eval_isEval _)
    (merge_isEval h (F.eval_isEval x))

end Flow

namespace PMap

variable {S : Sig} {F : Flow S} {M : Machine}

/-- When a map `μ` allows CSE (`b` merged into `a`, `w` replaced by `u`):
    every remaining reader of `w` can already reach a sourced stay of `u`
    covering its run. -/
def MergeOK (μ : PMap F M) (b : F.O) (u w : S.V) : Prop :=
  ∀ o : F.O, o ≠ b → F.reads o w →
    ∃ (q : PlaceInst M) (iv : Interval), μ.stays u q iv ∧
      M.Reaches (μ.executor o) q ∧ iv.Covers (μ.time o)

/-- The merged map: `b` and all stays/moves of `w` are removed. -/
def merge (μ : PMap F M) (a b : F.O) (u w : S.V) (h : F.Mergeable a b u w) :
    PMap (F.merge a b u w h) M where
  executor := fun (o : { o : F.O // o ≠ b }) => μ.executor o.1
  time := fun (o : { o : F.O // o ≠ b }) => μ.time o.1
  stays := fun v q iv => μ.stays v q iv ∧ v ≠ w
  moves := fun v q q' iv => μ.moves v q q' iv ∧ v ≠ w
  dur := μ.dur

theorem merge_sourced {μ : PMap F M} {a b : F.O} {u w : S.V} (h : F.Mergeable a b u w)
    {v : S.V} {q : PlaceInst M} {iv : Interval} (hs : μ.Sourced v q iv) :
    v ≠ w → (μ.merge a b u w h).Sourced v q iv := by
  induction hs with
  | input hst hin hlo =>
    intro hvw
    exact .input ⟨hst, hvw⟩ (fun (o : { o : F.O // o ≠ b }) hw => hin o.1 hw) hlo
  | produced hst hw hlo hreach =>
    rename_i q iv o'
    intro hvw
    have hob : o' ≠ b := by
      intro e
      rw [e] at hw
      exact hvw (h.only_write_b v hw)
    exact .produced (o := (⟨o', hob⟩ : { o : F.O // o ≠ b })) ⟨hst, hvw⟩ hw hlo hreach
  | moved hst hm hend _ hcov ih =>
    intro hvw
    exact .moved ⟨hst, hvw⟩ ⟨hm, hvw⟩ hend (ih hvw) hcov

/-- CSE lifts to valid maps whenever `MergeOK` holds. -/
theorem merge_valid {μ : PMap F M} {a b : F.O} {u w : S.V} (h : F.Mergeable a b u w)
    (hμ : μ.Valid) (hok : μ.MergeOK b u w) : (μ.merge a b u w h).Valid where
  wf :=
    ⟨fun (o : { o : F.O // o ≠ b }) => hμ.wf.op o.1,
     fun v q iv hst => hμ.wf.stay v q iv hst.1,
     fun v q q' iv hm => hμ.wf.move v q q' iv hm.1⟩
  law1 :=
    ⟨by
      intro (o : { o : F.O // o ≠ b }) v hmr
      rcases hmr with ⟨hr, hvw⟩ | ⟨rfl, hrw⟩
      · obtain ⟨q, iv, hst, hreach, hcov⟩ := hμ.law1.p1 o.1 v hr
        exact ⟨q, iv, ⟨hst, hvw⟩, hreach, hcov⟩
      · obtain ⟨q, iv, hst, hreach, hcov⟩ := hok o.1 o.2 hrw
        exact ⟨q, iv, ⟨hst, h.u_ne_w⟩, hreach, hcov⟩,
     by
      intro (o : { o : F.O // o ≠ b }) v hw
      obtain ⟨q, iv, hst, hreach, hlo⟩ := hμ.law1.p2 o.1 v hw
      have hvw : v ≠ w := by
        intro e
        rw [e] at hw
        exact o.2 (F.single_writer hw h.writes_b)
      exact ⟨q, iv, ⟨hst, hvw⟩, hreach, hlo⟩,
     fun v q iv hst => merge_sourced h (hμ.law1.p3 v q iv hst.1) hst.2,
     fun v q q' iv hm => hμ.law1.p4 v q q' iv hm.1⟩
  law4 :=
    ⟨by
      intro t q vs hnd hp
      refine hμ.law4.c1 t q vs hnd (fun v hv => ?_)
      obtain ⟨iv, hst, hc⟩ := hp v hv
      exact ⟨iv, hst.1, hc⟩,
     fun (o : { o : F.O // o ≠ b }) (o' : { o : F.O // o ≠ b }) hne hcov hov =>
      hμ.law4.c2 o.1 o'.1 (fun e => hne (Subtype.ext e)) hcov hov⟩

/-- CSE keeps the clock (`RespectsClock`) and duration. -/
theorem merge_respectsClock {μ : PMap F M} {a b : F.O} {u w : S.V} (h : F.Mergeable a b u w)
    (hclk : μ.RespectsClock) : (μ.merge a b u w h).RespectsClock :=
  fun (o : { o : F.O // o ≠ b }) => hclk o.1

/-! ## Exact clock characterization of `PMap.fuse` -/

/--
In `PMap.fuse`, the fused operation runs over `[start(a), end(b))`, whose length
is `work(a) + work(b)` plus any idle gap `(start(b) - end(a))` between `a` and `b`.
-/
theorem fuse_fused_length {μ : PMap F M} {a b : F.O} {u : S.V} (h : F.Fusable a b u)
    (hμ : μ.Valid) (hclk : μ.RespectsClock) :
    ((μ.fuse a b u h).time ⟨b, h.ne⟩).length =
      F.work a + F.work b + ((μ.time b).lo - (μ.time a).hi) := by
  have hcaus : (μ.time a).hi ≤ (μ.time b).lo :=
    reader_after_producer hμ.wf hμ.law1.p1 hμ.law1.p3 h.writes_u h.reads_u
  have hwa := (hμ.wf.op a).1
  have hwb := (hμ.wf.op b).1
  have hca := hclk a
  have hcb := hclk b
  rw [fuse_time_b μ h ⟨b, h.ne⟩ rfl]
  iv_omega

/--
Exact characterization correcting Remark 4.2 of the original note:
`PMap.fuse` preserves `RespectsClock` **if and only if** `a` and `b` run
back-to-back with zero idle gap (`(μ.time a).hi = (μ.time b).lo`).
-/
theorem fuse_respectsClock_iff_no_gap {μ : PMap F M} {a b : F.O} {u : S.V}
    (h : F.Fusable a b u) (hμ : μ.Valid) (hclk : μ.RespectsClock) :
    (μ.fuse a b u h).RespectsClock ↔ (μ.time a).hi = (μ.time b).lo := by
  have hcaus : (μ.time a).hi ≤ (μ.time b).lo :=
    reader_after_producer hμ.wf hμ.law1.p1 hμ.law1.p3 h.writes_u h.reads_u
  have hlen := fuse_fused_length h hμ hclk
  constructor
  · intro hfc
    have hb := hfc ⟨b, h.ne⟩
    have hw : (F.fuse a b u h).work ⟨b, h.ne⟩ = F.work a + F.work b := by
      simp [Flow.fuse]
    rw [hw] at hb
    omega
  · intro hgap (o : { o : F.O // o ≠ a })
    by_cases hb : o.1 = b
    · have eo : o = ⟨b, h.ne⟩ := Subtype.ext hb
      subst eo
      have hw : (F.fuse a b u h).work ⟨b, h.ne⟩ = F.work a + F.work b := by
        simp [Flow.fuse]
      rw [hw, hlen, hgap]
      omega
    · rw [fuse_time_ne μ h o hb]
      have hw : (F.fuse a b u h).work o = F.work o.1 := by
        simp [Flow.fuse, hb]
      rw [hw]
      exact hclk o.1

end PMap

end Mapal
