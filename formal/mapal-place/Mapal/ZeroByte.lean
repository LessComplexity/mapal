import Mapal.Tight
import Mapal.Compose

/-!
  Zero-byte values (tokens and clock fences, `S.bytes v = 0`):
  a value of zero bytes occupies no place and has no stay or move (`ZeroFree`),
  only imposing precedence (`ZeroCausal`). We prove that causality,
  faithfulness, sequential composition, and Law 5 tightening all extend cleanly
  to flows containing zero-byte tokens alongside ordinary positive-byte values.
-/

namespace Mapal

namespace PMap

variable {S : Sig} {F G : Flow S} {M : Machine}

/-! ## Definitions with zero-byte tokens -/

/-- Zero-byte values have no stay and no move. -/
def ZeroFree (μ : PMap F M) : Prop :=
  (∀ (v : S.V) (q : PlaceInst M) (iv : Interval), μ.stays v q iv → 0 < S.bytes v) ∧
  (∀ (v : S.V) (q q' : PlaceInst M) (iv : Interval), μ.moves v q q' iv → 0 < S.bytes v)

/-- Explicit precedence for zero-byte values (which have no stays to carry it). -/
def ZeroCausal (μ : PMap F M) : Prop :=
  ∀ (o r : F.O) (v : S.V), F.writes o v → F.reads r v → S.bytes v = 0 →
    (μ.time o).hi ≤ (μ.time r).lo

/-- (P1) restricted to positive-byte reads. -/
def P1Z (μ : PMap F M) : Prop :=
  ∀ (o : F.O) (v : S.V), F.reads o v → 0 < S.bytes v →
    ∃ (q : PlaceInst M) (iv : Interval), μ.stays v q iv ∧
      M.Reaches (μ.executor o) q ∧ iv.Covers (μ.time o)

/-- (P2) restricted to positive-byte writes. -/
def P2Z (μ : PMap F M) : Prop :=
  ∀ (o : F.O) (v : S.V), F.writes o v → 0 < S.bytes v →
    ∃ (q : PlaceInst M) (iv : Interval), μ.stays v q iv ∧
      M.Reaches (μ.executor o) q ∧ iv.lo = (μ.time o).hi

/-- Law 1 extended with zero-byte tokens. -/
structure Law1Z (μ : PMap F M) : Prop where
  zfree : μ.ZeroFree
  zcausal : μ.ZeroCausal
  p1z : μ.P1Z
  p2z : μ.P2Z
  p3 : μ.P3
  p4 : μ.P4

/-- Validity of a map with zero-byte tokens: `WF`, `Law1Z`, and `Law4`. -/
structure ValidZ (μ : PMap F M) : Prop where
  wf : μ.WF
  law1z : μ.Law1Z
  law4 : μ.Law4

/-! ## Causality holds uniformly for both zero-byte and positive-byte values -/

theorem reader_after_producer_z {μ : PMap F M} (hμ : μ.ValidZ)
    {o r : F.O} {v : S.V} (hw : F.writes o v) (hr : F.reads r v) :
    (μ.time o).hi ≤ (μ.time r).lo := by
  by_cases hb : S.bytes v = 0
  · exact hμ.law1z.zcausal o r v hw hr hb
  · have hpos : 0 < S.bytes v := Nat.pos_of_ne_zero hb
    obtain ⟨q, iv, hst, _, hcov⟩ := hμ.law1z.p1z r v hr hpos
    have h := stay_after_producer hμ.wf (hμ.law1z.p3 v q iv hst) o hw
    have h2 := (hμ.wf.op r).1
    iv_omega

/-! ## Faithfulness with zero-byte tokens -/

/-
Literal execution extended to zero-byte tokens:
* `HoldsZ μ x v q iv d` tracks data at stays (positive-byte values),
* `TokenVal μ x v d` tracks data carried by zero-byte tokens (ordering only).
-/
mutual
  inductive HoldsZ (μ : PMap F M) (x : F.InputEnv) :
      (v : S.V) → PlaceInst M → Interval → S.Val v → Prop
    | input {v : S.V} {q : PlaceInst M} {iv : Interval} (hin : F.IsInput v) :
        μ.stays v q iv → iv.lo = 0 → HoldsZ μ x v q iv (x v hin)
    | moved {v : S.V} {q : PlaceInst M} {iv : Interval}
        {q' : PlaceInst M} {iv' miv : Interval} {d : S.Val v} :
        μ.stays v q iv → μ.moves v q' q miv → miv.hi = iv.lo →
        HoldsZ μ x v q' iv' d → iv'.Covers miv → HoldsZ μ x v q iv d
    | produced {v : S.V} {q : PlaceInst M} {iv : Interval} {o : F.O} (hw : F.writes o v)
        (d : (u : S.V) → F.reads o u → S.Val u)
        (pq : (u : S.V) → F.reads o u → 0 < S.bytes u → PlaceInst M)
        (piv : (u : S.V) → F.reads o u → 0 < S.bytes u → Interval) :
        μ.stays v q iv → iv.lo = (μ.time o).hi → M.Reaches (μ.executor o) q →
        (∀ (u : S.V) (hu : F.reads o u) (hp : 0 < S.bytes u),
          M.Reaches (μ.executor o) (pq u hu hp) ∧ (piv u hu hp).Covers (μ.time o)) →
        (∀ (u : S.V) (hu : F.reads o u) (hp : 0 < S.bytes u),
          HoldsZ μ x u (pq u hu hp) (piv u hu hp) (d u hu)) →
        (∀ (u : S.V) (hu : F.reads o u), S.bytes u = 0 →
          TokenVal μ x u (d u hu)) →
        HoldsZ μ x v q iv (F.phi o d v hw)

  inductive TokenVal (μ : PMap F M) (x : F.InputEnv) : (v : S.V) → S.Val v → Prop
    | input {v : S.V} (hin : F.IsInput v) (hb : S.bytes v = 0) :
        TokenVal μ x v (x v hin)
    | produced {v : S.V} {o : F.O} (hw : F.writes o v) (hb : S.bytes v = 0)
        (d : (u : S.V) → F.reads o u → S.Val u)
        (pq : (u : S.V) → F.reads o u → 0 < S.bytes u → PlaceInst M)
        (piv : (u : S.V) → F.reads o u → 0 < S.bytes u → Interval) :
        (∀ (u : S.V) (hu : F.reads o u) (hp : 0 < S.bytes u),
          M.Reaches (μ.executor o) (pq u hu hp) ∧ (piv u hu hp).Covers (μ.time o)) →
        (∀ (u : S.V) (hu : F.reads o u) (hp : 0 < S.bytes u),
          HoldsZ μ x u (pq u hu hp) (piv u hu hp) (d u hu)) →
        (∀ (u : S.V) (hu : F.reads o u), S.bytes u = 0 →
          TokenVal μ x u (d u hu)) →
        TokenVal μ x v (F.phi o d v hw)
end

/-- Soundness half of faithfulness: any data held at a stay or carried by a token equals `F.eval`. -/
theorem holdsZ_eq_eval {μ : PMap F M} {x : F.InputEnv}
    {env : (v : S.V) → S.Val v} (henv : F.IsEval x env) :
    (∀ {v : S.V} {q : PlaceInst M} {iv : Interval} {d : S.Val v},
      HoldsZ μ x v q iv d → d = env v) ∧
    (∀ {v : S.V} {d : S.Val v}, TokenVal μ x v d → d = env v) := by
  have mutual_ind :
      ∀ {v : S.V} {q : PlaceInst M} {iv : Interval} {d : S.Val v},
        HoldsZ μ x v q iv d → d = env v := by
    intro v q iv d h
    exact HoldsZ.rec
      (motive_1 := fun v _ _ d _ => d = env v)
      (motive_2 := fun v d _ => d = env v)
      (fun hin _ _ => (henv.1 _ hin).symm)
      (fun _ _ _ _ _ ih => ih)
      (fun hw d _ _ _ _ _ _ _ _ ih_pos ih_zero => by
        have hd : d = fun u _ => env u := by
          funext u hu
          by_cases hb : S.bytes u = 0
          · exact ih_zero u hu hb
          · exact ih_pos u hu (Nat.pos_of_ne_zero hb)
        subst hd
        exact (henv.2 _ _ hw).symm)
      (fun hin _ => (henv.1 _ hin).symm)
      (fun hw _ d _ _ _ _ _ ih_pos ih_zero => by
        have hd : d = fun u _ => env u := by
          funext u hu
          by_cases hb : S.bytes u = 0
          · exact ih_zero u hu hb
          · exact ih_pos u hu (Nat.pos_of_ne_zero hb)
        subst hd
        exact (henv.2 _ _ hw).symm)
      h
  refine ⟨mutual_ind, ?_⟩
  intro v d h
  exact TokenVal.rec
    (motive_1 := fun v _ _ d _ => d = env v)
    (motive_2 := fun v d _ => d = env v)
    (fun hin _ _ => (henv.1 _ hin).symm)
    (fun _ _ _ _ _ ih => ih)
    (fun hw d _ _ _ _ _ _ _ _ ih_pos ih_zero => by
      have hd : d = fun u _ => env u := by
        funext u hu
        by_cases hb : S.bytes u = 0
        · exact ih_zero u hu hb
        · exact ih_pos u hu (Nat.pos_of_ne_zero hb)
      subst hd
      exact (henv.2 _ _ hw).symm)
    (fun hin _ => (henv.1 _ hin).symm)
    (fun hw _ d _ _ _ _ _ ih_pos ih_zero => by
      have hd : d = fun u _ => env u := by
        funext u hu
        by_cases hb : S.bytes u = 0
        · exact ih_zero u hu hb
        · exact ih_pos u hu (Nat.pos_of_ne_zero hb)
      subst hd
      exact (henv.2 _ _ hw).symm)
    h

/-- Every sourced stay of an input holds its data under `HoldsZ`. -/
theorem holdsZ_of_input {μ : PMap F M} (x : F.InputEnv)
    {v : S.V} {q : PlaceInst M} {iv : Interval} (hs : μ.Sourced v q iv) :
    F.IsInput v → HoldsZ μ x v q iv (F.eval x v) := by
  induction hs with
  | input hst hin hlo =>
    intro _
    rw [(F.eval_isEval x).1 _ hin]
    exact .input hin hst hlo
  | produced _ hw _ _ => intro hin; exact absurd hw (hin _)
  | moved hst hm hend _ hcov ih =>
    intro hin
    exact .moved hst hm hend (ih hin) hcov

/-- Completeness half of faithfulness: under `Law1Z`, every sourced stay holds `F.eval x v`
    and every zero-byte value carries `F.eval x v` as a `TokenVal`. -/
theorem holdsZ_complete {μ : PMap F M} (h1 : μ.Law1Z) (x : F.InputEnv) :
    (∀ (o : F.O) (v : S.V), F.writes o v →
      (∀ (q : PlaceInst M) (iv : Interval), μ.Sourced v q iv → HoldsZ μ x v q iv (F.eval x v)) ∧
      (S.bytes v = 0 → TokenVal μ x v (F.eval x v))) := by
  intro o
  refine F.acyclic.induction
    (C := fun o => ∀ (v : S.V), F.writes o v →
      (∀ (q : PlaceInst M) (iv : Interval), μ.Sourced v q iv → HoldsZ μ x v q iv (F.eval x v)) ∧
      (S.bytes v = 0 → TokenVal μ x v (F.eval x v))) o ?_
  intro o IH v hw
  let pq : (u : S.V) → F.reads o u → 0 < S.bytes u → PlaceInst M :=
    fun u hu hp => Classical.choose (h1.p1z o u hu hp)
  let piv : (u : S.V) → F.reads o u → 0 < S.bytes u → Interval :=
    fun u hu hp => Classical.choose (Classical.choose_spec (h1.p1z o u hu hp))
  have hspec : ∀ (u : S.V) (hu : F.reads o u) (hp : 0 < S.bytes u),
      μ.stays u (pq u hu hp) (piv u hu hp) ∧
      M.Reaches (μ.executor o) (pq u hu hp) ∧
      (piv u hu hp).Covers (μ.time o) :=
    fun u hu hp => Classical.choose_spec (Classical.choose_spec (h1.p1z o u hu hp))
  have hrc : ∀ (u : S.V) (hu : F.reads o u) (hp : 0 < S.bytes u),
      M.Reaches (μ.executor o) (pq u hu hp) ∧ (piv u hu hp).Covers (μ.time o) :=
    fun u hu hp => (hspec u hu hp).2
  have hpos_holds : ∀ (u : S.V) (hu : F.reads o u) (hp : 0 < S.bytes u),
      HoldsZ μ x u (pq u hu hp) (piv u hu hp) (F.eval x u) := by
    intro u hu hp
    have hs := h1.p3 u (pq u hu hp) (piv u hu hp) (hspec u hu hp).1
    by_cases hprod : ∃ o' : F.O, F.writes o' u
    · obtain ⟨o', ho'⟩ := hprod
      exact (IH o' ⟨u, ho', hu⟩ u ho').1 (pq u hu hp) (piv u hu hp) hs
    · exact holdsZ_of_input x hs (fun o' ho' => hprod ⟨o', ho'⟩)
  have hzero_tok : ∀ (u : S.V) (hu : F.reads o u), S.bytes u = 0 →
      TokenVal μ x u (F.eval x u) := by
    intro u hu hb0
    by_cases hprod : ∃ o' : F.O, F.writes o' u
    · obtain ⟨o', ho'⟩ := hprod
      exact (IH o' ⟨u, ho', hu⟩ u ho').2 hb0
    · have hin : F.IsInput u := fun o' ho' => hprod ⟨o', ho'⟩
      rw [(F.eval_isEval x).1 u hin]
      exact .input hin hb0
  constructor
  · intro q iv hs
    induction hs with
    | input _ hin _ => exact absurd hw (hin o)
    | moved hst hm hend _ hcov ih => exact .moved hst hm hend ih hcov
    | produced hst hw' hlo hreach =>
      have e := F.single_writer hw' hw
      rw [e] at hlo hreach
      rw [(F.eval_isEval x).2 o v hw]
      exact .produced hw (fun u _ => F.eval x u) pq piv hst hlo hreach hrc hpos_holds hzero_tok
  · intro hb0
    rw [(F.eval_isEval x).2 o v hw]
    exact .produced hw hb0 (fun u _ => F.eval x u) pq piv hrc hpos_holds hzero_tok

/-- Full faithfulness with zero-byte tokens: every stay holds `F.eval x v` (and nothing else),
    and every zero-byte token carries `F.eval x v` (and nothing else). -/
theorem faithful_z {μ : PMap F M} (h1 : μ.Law1Z) (x : F.InputEnv) :
    (∀ {v : S.V} {q : PlaceInst M} {iv : Interval}, μ.stays v q iv →
      HoldsZ μ x v q iv (F.eval x v) ∧ ∀ d, HoldsZ μ x v q iv d → d = F.eval x v) ∧
    (∀ {v : S.V}, S.bytes v = 0 →
      TokenVal μ x v (F.eval x v) ∧ ∀ d, TokenVal μ x v d → d = F.eval x v) := by
  have heq := holdsZ_eq_eval (μ := μ) (F.eval_isEval x)
  constructor
  · intro v q iv hst
    have hs := h1.p3 v q iv hst
    refine ⟨?_, fun d hd => heq.1 hd⟩
    by_cases hprod : ∃ o : F.O, F.writes o v
    · obtain ⟨o, ho⟩ := hprod
      exact (holdsZ_complete h1 x o v ho).1 q iv hs
    · exact holdsZ_of_input x hs (fun o ho => hprod ⟨o, ho⟩)
  · intro v hb0
    refine ⟨?_, fun d hd => heq.2 hd⟩
    by_cases hprod : ∃ o : F.O, F.writes o v
    · obtain ⟨o, ho⟩ := hprod
      exact (holdsZ_complete h1 x o v ho).2 hb0
    · have hin : F.IsInput v := fun o ho => hprod ⟨o, ho⟩
      rw [(F.eval_isEval x).1 v hin]
      exact .input hin hb0

/-! ## Composition with zero-byte tokens -/

/-- `μ.GoesZ κ κ'`: `ValidZ` plus `(B1)`/`(B2)` on positive-byte configurations. -/
structure GoesZ (μ : PMap F M) (κ κ' : S.V → PlaceInst M → Prop) : Prop where
  valid : μ.ValidZ
  cfg_in : ∀ (v : S.V) (q : PlaceInst M), κ v q → F.IsInput v ∧ 0 < S.bytes v
  b1_sub : ∀ (v : S.V) (q : PlaceInst M) (iv : Interval),
    μ.stays v q iv → F.IsInput v → iv.lo = 0 → κ v q
  b1_sup : ∀ (v : S.V) (q : PlaceInst M), κ v q →
    ∃ iv : Interval, μ.stays v q iv ∧ iv.lo = 0
  b2 : ∀ (v : S.V) (q : PlaceInst M), κ' v q →
    ∃ iv : Interval, μ.stays v q iv ∧ iv.hi = μ.dur

theorem seq_zeroFree {μ : PMap F M} {ν : PMap G M} {κ' : S.V → PlaceInst M → Prop}
    (h : F.Seq G) (hμ : μ.ZeroFree) (hν : ν.ZeroFree) :
    (μ.seq ν κ' h).ZeroFree := by
  refine ⟨?_, ?_⟩
  · intro v q iv hst
    rcases hst with ⟨hs, _⟩ | ⟨iv₁, _, hs₁, _, _, _, _, rfl⟩ | ⟨iv₂, hs₂, _, rfl⟩
    · exact hμ.1 v q iv hs
    · exact hμ.1 v q iv₁ hs₁
    · exact hν.1 v q iv₂ hs₂
  · intro v q q' iv hm
    rcases hm with hm | ⟨iv₂, hm, rfl⟩
    · exact hμ.2 v q q' iv hm
    · exact hν.2 v q q' iv₂ hm

theorem seq_zeroCausal {μ : PMap F M} {ν : PMap G M} {κ' : S.V → PlaceInst M → Prop}
    (h : F.Seq G) (hμ : μ.ValidZ) (hν : ν.ValidZ) :
    (μ.seq ν κ' h).ZeroCausal := by
  intro (o : F.O ⊕ G.O) (r : F.O ⊕ G.O) v hw hr hb
  cases o with
  | inl a =>
    cases r with
    | inl a' => exact hμ.law1z.zcausal a a' v hw hr hb
    | inr b =>
      have ha := (hμ.wf.op a).2.1
      show (μ.time a).hi ≤ (ν.time b).lo + μ.dur
      omega
  | inr b =>
    cases r with
    | inl a => exact absurd hr (h.forward hw)
    | inr b' =>
      have hc := hν.law1z.zcausal b b' v hw hr hb
      show (ν.time b).hi + μ.dur ≤ (ν.time b').lo + μ.dur
      omega

private theorem sourced_fresh_z {μ : PMap F M} {κ κ' : S.V → PlaceInst M → Prop}
    (h : F.Seq G) (hμ : μ.GoesZ κ κ')
    (hκ : ∀ (v : S.V) (q : PlaceInst M), κ v q → G.IsInput v)
    {v : S.V} {q : PlaceInst M} {iv : Interval} (hs : μ.Sourced v q iv) : G.IsInput v := by
  induction hs with
  | input hst hin hlo => exact hκ _ _ (hμ.b1_sub _ _ _ hst hin hlo)
  | produced _ hw _ _ => intro b hb; exact h.fresh hw hb
  | moved _ _ _ _ _ ih => exact ih

private theorem seq_early_ext_z {μ : PMap F M} {ν : PMap G M} {κ' κ'' : S.V → PlaceInst M → Prop}
    (h : F.Seq G) (hν : ν.GoesZ κ' κ'')
    {v : S.V} {q : PlaceInst M} {iv : Interval} (hst : μ.stays v q iv) :
    ∃ iv' : Interval, (μ.seq ν κ' h).stays v q iv' ∧ iv'.lo = iv.lo ∧ iv.hi ≤ iv'.hi := by
  by_cases hb : iv.hi = μ.dur ∧ κ' v q
  · obtain ⟨iv₂, hst₂, hlo₂⟩ := hν.b1_sup v q hb.2
    refine ⟨⟨iv.lo, iv₂.hi + μ.dur⟩,
      Or.inr (Or.inl ⟨iv, iv₂, hst, hb.1, hst₂, hlo₂, hb.2, rfl⟩), rfl, ?_⟩
    have h1 := hb.1
    show iv.hi ≤ iv₂.hi + μ.dur
    omega
  · exact ⟨iv, Or.inl ⟨hst, hb⟩, rfl, Nat.le_refl _⟩

private theorem seq_early_sourced_z {μ : PMap F M} {ν : PMap G M}
    {κ κ' κ'' : S.V → PlaceInst M → Prop}
    (h : F.Seq G) (hμ : μ.GoesZ κ κ') (hν : ν.GoesZ κ' κ'')
    (hκ : ∀ (v : S.V) (q : PlaceInst M), κ v q → G.IsInput v)
    {v : S.V} {q : PlaceInst M} {iv : Interval} (hs : μ.Sourced v q iv) :
    ∀ iv' : Interval, (μ.seq ν κ' h).stays v q iv' → iv'.lo = iv.lo → iv.hi ≤ iv'.hi →
      (μ.seq ν κ' h).Sourced v q iv' := by
  induction hs with
  | input hst hin hlo =>
    intro iv' hC hlo' _
    exact .input hC
      (Flow.seq_isInput h hin (sourced_fresh_z h hμ hκ (.input hst hin hlo))) (by omega)
  | produced hst hw hlo hreach =>
    intro iv' hC hlo' _
    exact .produced (o := Sum.inl _) hC hw (by rw [hlo']; exact hlo) hreach
  | moved hst hm hend hs' hcov ih =>
    intro iv' hC hlo' _
    obtain ⟨iv₀', hC₀, hlo₀, hhi₀⟩ := seq_early_ext_z h hν hs'.stay
    exact .moved hC (Or.inl hm) (by omega) (ih iv₀' hC₀ hlo₀ hhi₀)
      (hcov.mono (by omega) hhi₀)

private theorem seq_late_boundary_z {μ : PMap F M} {ν : PMap G M}
    {κ κ' κ'' : S.V → PlaceInst M → Prop}
    (h : F.Seq G) (hμ : μ.GoesZ κ κ') (hν : ν.GoesZ κ' κ'')
    (hκ : ∀ (v : S.V) (q : PlaceInst M), κ v q → G.IsInput v)
    {v : S.V} {q : PlaceInst M} {iv₂ : Interval} (hst₂ : ν.stays v q iv₂)
    (hb : iv₂.lo = 0 ∧ κ' v q) :
    ∃ iv' : Interval, (μ.seq ν κ' h).Sourced v q iv' ∧
      iv'.lo ≤ μ.dur ∧ iv'.hi = iv₂.hi + μ.dur := by
  obtain ⟨iv₁, hst₁, hhi₁⟩ := hμ.b2 v q hb.2
  have hC : (μ.seq ν κ' h).stays v q ⟨iv₁.lo, iv₂.hi + μ.dur⟩ :=
    Or.inr (Or.inl ⟨iv₁, iv₂, hst₁, hhi₁, hst₂, hb.1, hb.2, rfl⟩)
  have hwf := (hμ.valid.wf.stay v q iv₁ hst₁).1
  refine ⟨_, seq_early_sourced_z h hμ hν hκ (hμ.valid.law1z.p3 v q iv₁ hst₁) _ hC rfl ?_, ?_, rfl⟩
  · show iv₁.hi ≤ iv₂.hi + μ.dur
    omega
  · show iv₁.lo ≤ μ.dur
    iv_omega

private theorem seq_late_sourced_z {μ : PMap F M} {ν : PMap G M}
    {κ κ' κ'' : S.V → PlaceInst M → Prop}
    (h : F.Seq G) (hμ : μ.GoesZ κ κ') (hν : ν.GoesZ κ' κ'')
    (hκ : ∀ (v : S.V) (q : PlaceInst M), κ v q → G.IsInput v)
    {v : S.V} {q : PlaceInst M} {iv₂ : Interval} (hs : ν.Sourced v q iv₂) :
    ¬ (iv₂.lo = 0 ∧ κ' v q) → (μ.seq ν κ' h).Sourced v q (iv₂.shift μ.dur) := by
  induction hs with
  | input hst hin hlo =>
    intro hnb
    exact absurd ⟨hlo, hν.b1_sub _ _ _ hst hin hlo⟩ hnb
  | produced hst hw hlo hreach =>
    intro hnb
    refine .produced (o := Sum.inr _) (Or.inr (Or.inr ⟨_, hst, hnb, rfl⟩)) hw ?_ hreach
    show _ + μ.dur = _ + μ.dur
    rw [hlo]
  | moved hst hm hend hs' hcov ih =>
    rename_i q0 iv0 q' iv' miv
    intro hnb
    have hC : (μ.seq ν κ' h).stays v q0 (iv0.shift μ.dur) :=
      Or.inr (Or.inr ⟨iv0, hst, hnb, rfl⟩)
    have hmv : (μ.seq ν κ' h).moves v q' q0 (miv.shift μ.dur) := Or.inr ⟨miv, hm, rfl⟩
    have hend' : (miv.shift μ.dur).hi = (iv0.shift μ.dur).lo := by
      show miv.hi + μ.dur = iv0.lo + μ.dur
      rw [hend]
    have hmwf := (hν.valid.wf.move _ _ _ _ hm).1
    by_cases hb₀ : iv'.lo = 0 ∧ κ' v q'
    · obtain ⟨iv₀, hs₀, hlo₀, hhi₀⟩ := seq_late_boundary_z h hμ hν hκ hs'.stay hb₀
      refine .moved hC hmv hend' hs₀ ?_
      iv_omega
    · refine .moved hC hmv hend' (ih hb₀) ?_
      iv_omega

private theorem seq_late_ext_z {μ : PMap F M} {ν : PMap G M}
    {κ κ' κ'' : S.V → PlaceInst M → Prop}
    (h : F.Seq G) (hμ : μ.GoesZ κ κ') (hν : ν.GoesZ κ' κ'')
    (hκ : ∀ (v : S.V) (q : PlaceInst M), κ v q → G.IsInput v)
    {v : S.V} {q : PlaceInst M} {iv₂ : Interval} (hst₂ : ν.stays v q iv₂) :
    ∃ iv' : Interval, (μ.seq ν κ' h).stays v q iv' ∧
      iv'.lo ≤ iv₂.lo + μ.dur ∧ iv'.hi = iv₂.hi + μ.dur := by
  by_cases hb : iv₂.lo = 0 ∧ κ' v q
  · obtain ⟨iv', hs', h1, h2⟩ := seq_late_boundary_z h hμ hν hκ hst₂ hb
    exact ⟨iv', hs'.stay, by omega, h2⟩
  · exact ⟨iv₂.shift μ.dur, Or.inr (Or.inr ⟨iv₂, hst₂, hb, rfl⟩), Nat.le_refl _, rfl⟩

/-- Sequential composition preserves `GoesZ` (including zero-byte tokens and clock fences). -/
theorem seq_goes_z {μ : PMap F M} {ν : PMap G M} {κ κ' κ'' : S.V → PlaceInst M → Prop}
    (h : F.Seq G) (hμ : μ.GoesZ κ κ') (hν : ν.GoesZ κ' κ'')
    (hκ : ∀ (v : S.V) (q : PlaceInst M), κ v q → G.IsInput v) :
    (μ.seq ν κ' h).GoesZ κ κ'' where
  valid :=
    ⟨seq_wf h hμ.valid.wf hν.valid.wf,
     ⟨seq_zeroFree h hμ.valid.law1z.zfree hν.valid.law1z.zfree,
      seq_zeroCausal h hμ.valid hν.valid,
      by
        intro (o : F.O ⊕ G.O) v hr hpos
        cases o with
        | inl a =>
          obtain ⟨q, iv, hst, hreach, hcov⟩ := hμ.valid.law1z.p1z a v hr hpos
          obtain ⟨iv', hC, hlo, hhi⟩ := seq_early_ext_z h hν hst
          exact ⟨q, iv', hC, hreach, hcov.mono (by omega) hhi⟩
        | inr b =>
          obtain ⟨q, iv, hst, hreach, hcov⟩ := hν.valid.law1z.p1z b v hr hpos
          obtain ⟨iv', hC, hlo, hhi⟩ := seq_late_ext_z h hμ hν hκ hst
          refine ⟨q, iv', hC, hreach, ?_⟩
          show iv'.Covers ((ν.time b).shift μ.dur)
          iv_omega,
      by
        intro (o : F.O ⊕ G.O) v hw hpos
        cases o with
        | inl a =>
          obtain ⟨q, iv, hst, hreach, hlo⟩ := hμ.valid.law1z.p2z a v hw hpos
          obtain ⟨iv', hC, hlo', _⟩ := seq_early_ext_z h hν hst
          refine ⟨q, iv', hC, hreach, ?_⟩
          show iv'.lo = (μ.time a).hi
          omega
        | inr b =>
          obtain ⟨q, iv, hst, hreach, hlo⟩ := hν.valid.law1z.p2z b v hw hpos
          have hnb : ¬ (iv.lo = 0 ∧ κ' v q) := fun hb => (hν.cfg_in v q hb.2).1 b hw
          refine ⟨q, iv.shift μ.dur, Or.inr (Or.inr ⟨iv, hst, hnb, rfl⟩), hreach, ?_⟩
          show iv.lo + μ.dur = (ν.time b).hi + μ.dur
          omega,
      by
        intro v q iv hC
        rcases hC with ⟨hst, hnb⟩ | ⟨iv₁, iv₂, hst₁, hhi₁, hst₂, hlo₂, hk, rfl⟩ | ⟨iv₂, hst₂, hnb, rfl⟩
        · exact seq_early_sourced_z h hμ hν hκ (hμ.valid.law1z.p3 v q iv hst) iv
            (Or.inl ⟨hst, hnb⟩) rfl (Nat.le_refl _)
        · refine seq_early_sourced_z h hμ hν hκ (hμ.valid.law1z.p3 v q iv₁ hst₁) _
            (Or.inr (Or.inl ⟨iv₁, iv₂, hst₁, hhi₁, hst₂, hlo₂, hk, rfl⟩)) rfl ?_
          show iv₁.hi ≤ iv₂.hi + μ.dur
          omega
        · exact seq_late_sourced_z h hμ hν hκ (hν.valid.law1z.p3 v q iv₂ hst₂) hnb,
      seq_p4 h hμ.valid.law1z.p4 hν.valid.law1z.p4⟩,
     ⟨by
        intro t q vs hnd hp
        by_cases hlt : t < μ.dur
        · exact hμ.valid.law4.c1 t q vs hnd (fun v hv => (seq_present h hμ.valid.wf (hp v hv)).1 hlt)
        · exact hν.valid.law4.c1 (t - μ.dur) q vs hnd
            (fun v hv => (seq_present h hμ.valid.wf (hp v hv)).2 (by omega)),
      by
        intro (o : F.O ⊕ G.O) (o' : F.O ⊕ G.O) hne hcov hov
        obtain ⟨t, h1, h2⟩ := hov
        cases o with
        | inl a =>
          cases o' with
          | inl a' =>
            exact hμ.valid.law4.c2 a a' (fun e => hne (congrArg Sum.inl e)) hcov ⟨t, h1, h2⟩
          | inr b =>
            have h3 := (hμ.valid.wf.op a).2.1
            have h1' : (μ.time a).CoversInstant t := h1
            have h2' : ((ν.time b).shift μ.dur).CoversInstant t := h2
            iv_omega
        | inr b =>
          cases o' with
          | inl a =>
            have h3 := (hμ.valid.wf.op a).2.1
            have h1' : ((ν.time b).shift μ.dur).CoversInstant t := h1
            have h2' : (μ.time a).CoversInstant t := h2
            iv_omega
          | inr b' =>
            have h1' : ((ν.time b).shift μ.dur).CoversInstant t := h1
            have h2' : ((ν.time b').shift μ.dur).CoversInstant t := h2
            refine hν.valid.law4.c2 b b' (fun e => hne (congrArg Sum.inr e)) hcov
              ⟨t - μ.dur, ?_, ?_⟩
            · iv_omega
            · iv_omega⟩⟩
  cfg_in := fun v q hk => ⟨Flow.seq_isInput h (hμ.cfg_in v q hk).1 (hκ v q hk), (hμ.cfg_in v q hk).2⟩
  b1_sub := by
    intro v q iv hC hin hlo
    have hinF : F.IsInput v := fun a ha => hin (Sum.inl a) ha
    have hinG : G.IsInput v := fun b hb => hin (Sum.inr b) hb
    rcases hC with ⟨hst, _⟩ | ⟨iv₁, iv₂, hst₁, hhi₁, hst₂, hlo₂, _, rfl⟩ | ⟨iv₂, hst₂, hnb, rfl⟩
    · exact hμ.b1_sub v q iv hst hinF hlo
    · exact hμ.b1_sub v q iv₁ hst₁ hinF hlo
    · have hlo' : iv₂.lo + μ.dur = 0 := hlo
      have hlo₂ : iv₂.lo = 0 := by omega
      exact absurd ⟨hlo₂, hν.b1_sub v q iv₂ hst₂ hinG hlo₂⟩ hnb
  b1_sup := by
    intro v q hk
    obtain ⟨iv, hst, hlo⟩ := hμ.b1_sup v q hk
    obtain ⟨iv', hC, hlo', _⟩ := seq_early_ext_z h hν hst
    exact ⟨iv', hC, by omega⟩
  b2 := by
    intro v q hk
    obtain ⟨iv₂, hst₂, hhi₂⟩ := hν.b2 v q hk
    obtain ⟨iv', hC, _, hhi⟩ := seq_late_ext_z h hμ hν hκ hst₂
    refine ⟨iv', hC, ?_⟩
    show iv'.hi = μ.dur + ν.dur
    omega

/-! ## Law 5 tightening with zero-byte tokens -/

/-- `CouldStartAt` extended to zero-byte reads (causality alone for `bytes v = 0`). -/
def CouldStartAtZ (μ : PMap F M) (o : F.O) (t : Nat) : Prop :=
  t < (μ.time o).lo ∧
  (∀ v : S.V, F.reads o v → 0 < S.bytes v →
    ∃ (q : PlaceInst M) (iv : Interval), μ.Sourced v q iv ∧
      M.Reaches (μ.executor o) q ∧ iv.Covers ⟨t, t + (μ.time o).length⟩) ∧
  (∀ (p : F.O) (v : S.V), F.writes p v → F.reads o v → S.bytes v = 0 →
    (μ.time p).hi ≤ t) ∧
  (∀ o' : F.O, o' ≠ o → (μ.time o').lo < (μ.time o').hi →
    M.Covers (μ.executor o') (μ.executor o) →
    ¬ (μ.time o').Overlaps ⟨t, t + (μ.time o).length⟩) ∧
  (μ.advance o t).C1

def Law5Z (μ : PMap F M) : Prop := ∀ (o : F.O) (t : Nat), ¬ μ.CouldStartAtZ o t

structure TightZ (μ : PMap F M) : Prop where
  valid : μ.ValidZ
  law5z : μ.Law5Z

private theorem advance_sourced_z {μ : PMap F M} {o : F.O} {t : Nat} (hμ : μ.ValidZ)
    (ht : t < (μ.time o).lo)
    {v : S.V} {q : PlaceInst M} {iv₀ : Interval} (hs : μ.Sourced v q iv₀) :
    (μ.Follows o v q iv₀ →
      (μ.advance o t).Sourced v q ⟨t + (μ.time o).length, iv₀.hi⟩) ∧
    (¬ μ.Follows o v q iv₀ → (μ.advance o t).Sourced v q iv₀) := by
  induction hs with
  | input hst hin hlo =>
    exact ⟨fun hf => absurd hf.1 (hin o),
      fun hnf => .input ⟨_, hst, Or.inr ⟨hnf, rfl⟩⟩ hin hlo⟩
  | produced hst hw hlo hreach =>
    rename_i q iv w
    refine ⟨fun hf => ?_, fun hnf => ?_⟩
    · refine .produced (o := o) ⟨_, hst, Or.inl ⟨hf, rfl⟩⟩ hf.1 ?_ hf.2.2
      rw [advance_time_self]
    · have hne : w ≠ o := by
        intro e
        rw [e] at hw hlo hreach
        exact hnf ⟨hw, hlo, hreach⟩
      refine .produced (o := w) ⟨_, hst, Or.inr ⟨hnf, rfl⟩⟩ hw ?_ hreach
      rw [advance_time_ne μ t hne]
      exact hlo
  | moved hst hm hend hs' hcov ih =>
    rename_i q iv q' iv' miv
    have hsrc : ∃ ivs : Interval, (μ.advance o t).Sourced v q' ivs ∧ ivs.Covers miv := by
      by_cases hf' : μ.Follows o v q' iv'
      · refine ⟨_, ih.1 hf', ?_⟩
        have h1 := hf'.2.1
        have h2 := (hμ.wf.op o).1
        iv_omega
      · exact ⟨_, ih.2 hf', hcov⟩
    obtain ⟨ivs, hss, hsc⟩ := hsrc
    refine ⟨fun hf => ?_, fun hnf => ?_⟩
    · refine .produced (o := o) ⟨_, hst, Or.inl ⟨hf, rfl⟩⟩ hf.1 ?_ hf.2.2
      rw [advance_time_self]
    · exact .moved ⟨_, hst, Or.inr ⟨hnf, rfl⟩⟩ hm hend hss hsc

theorem advance_valid_z {μ : PMap F M} {o : F.O} {t : Nat} (hμ : μ.ValidZ)
    (hc : μ.CouldStartAtZ o t) : (μ.advance o t).ValidZ := by
  have hwo := hμ.wf.op o
  refine ⟨?_, ⟨?_, ?_, ?_, ?_, ?_, hμ.law1z.p4⟩, ⟨hc.2.2.2.2, ?_⟩⟩
  · -- WF
    refine ⟨?_, ?_, hμ.wf.move⟩
    · intro o'
      by_cases h : o' = o
      · rw [h, advance_time_self]
        refine ⟨?_, ?_, hwo.2.2⟩
        · iv_omega
        · show t + (μ.time o).length ≤ μ.dur
          have h1 := hwo.1
          have h2 := hwo.2.1
          have hlt := hc.1
          iv_omega
      · rw [advance_time_ne μ t h]
        exact hμ.wf.op o'
    · intro v q iv hN
      obtain ⟨iv₀, hst, hcase⟩ := hN
      obtain ⟨h1, h2, h3⟩ := hμ.wf.stay v q iv₀ hst
      rcases hcase with ⟨hf, rfl⟩ | ⟨_, rfl⟩
      · refine ⟨?_, h2, h3⟩
        have h4 := hf.2.1
        have h5 := hwo.1
        have hlt := hc.1
        iv_omega
      · exact ⟨h1, h2, h3⟩
  · -- ZeroFree
    refine ⟨?_, hμ.law1z.zfree.2⟩
    intro v q iv ⟨iv₀, hst, _⟩
    exact hμ.law1z.zfree.1 v q iv₀ hst
  · -- ZeroCausal
    intro p r v hw hr hb
    by_cases hp : p = o
    · subst hp
      have hne : r ≠ p := fun e => by rw [e] at hr; exact F.reads_not_writes hr hw
      rw [advance_time_self, advance_time_ne μ t hne]
      have h1 := hμ.law1z.zcausal p r v hw hr hb
      have h2 := hwo.1
      have h3 := hc.1
      iv_omega
    · by_cases hr' : r = o
      · subst hr'
        rw [advance_time_ne μ t hp, advance_time_self]
        exact hc.2.2.1 p v hw hr hb
      · rw [advance_time_ne μ t hp, advance_time_ne μ t hr']
        exact hμ.law1z.zcausal p r v hw hr hb
  · -- P1Z
    intro r v hr hpos
    by_cases hro : r = o
    · rw [hro] at hr
      obtain ⟨q, iv, hs, hreach, hcov⟩ := hc.2.1 v hr hpos
      have hnf : ¬ μ.Follows o v q iv := fun hf => F.reads_not_writes hr hf.1
      refine ⟨q, iv, ⟨iv, hs.stay, Or.inr ⟨hnf, rfl⟩⟩, ?_, ?_⟩
      · rw [hro]; exact hreach
      · rw [hro, advance_time_self]; exact hcov
    · obtain ⟨q, iv, hst, hreach, hcov⟩ := hμ.law1z.p1z r v hr hpos
      rw [advance_time_ne μ t hro]
      by_cases hf : μ.Follows o v q iv
      · refine ⟨q, _, ⟨iv, hst, Or.inl ⟨hf, rfl⟩⟩, hreach, ?_⟩
        have h1 := hf.2.1
        have h2 := hwo.1
        have h3 := hc.1
        iv_omega
      · exact ⟨q, iv, ⟨iv, hst, Or.inr ⟨hf, rfl⟩⟩, hreach, hcov⟩
  · -- P2Z
    intro w v hw hpos
    obtain ⟨q, iv, hst, hreach, hlo⟩ := hμ.law1z.p2z w v hw hpos
    by_cases hwo' : w = o
    · rw [hwo'] at hw hlo hreach
      have hf : μ.Follows o v q iv := ⟨hw, hlo, hreach⟩
      refine ⟨q, _, ⟨iv, hst, Or.inl ⟨hf, rfl⟩⟩, ?_, ?_⟩
      · rw [hwo']; exact hreach
      · rw [hwo', advance_time_self]
    · have hnf : ¬ μ.Follows o v q iv := fun hf => hwo' (F.single_writer hw hf.1)
      refine ⟨q, iv, ⟨iv, hst, Or.inr ⟨hnf, rfl⟩⟩, hreach, ?_⟩
      rw [advance_time_ne μ t hwo']
      exact hlo
  · -- P3
    intro v q iv ⟨iv₀, hst, hcase⟩
    have h := advance_sourced_z hμ hc.1 (hμ.law1z.p3 v q iv₀ hst)
    rcases hcase with ⟨hf, rfl⟩ | ⟨hnf, rfl⟩
    · exact h.1 hf
    · exact h.2 hnf
  · -- C2
    intro a b hne hcov hov
    by_cases ha : a = o
    · have hb : b ≠ o := fun e => hne (ha.trans e.symm)
      rw [ha] at hcov hov
      rw [advance_time_self, advance_time_ne μ t hb] at hov
      obtain ⟨τ, h1, h2⟩ := hov
      have hpos : (μ.time b).lo < (μ.time b).hi := by iv_omega
      exact hc.2.2.2.1 b hb hpos hcov.symm ⟨τ, h2, h1⟩
    · by_cases hb : b = o
      · rw [hb] at hcov hov
        rw [advance_time_self, advance_time_ne μ t ha] at hov
        obtain ⟨τ, h1, h2⟩ := hov
        have hpos : (μ.time a).lo < (μ.time a).hi := by iv_omega
        exact hc.2.2.2.1 a ha hpos hcov ⟨τ, h1, h2⟩
      · rw [advance_time_ne μ t ha, advance_time_ne μ t hb] at hov
        exact hμ.law4.c2 a b hne hcov hov

private theorem tighten_z_aux (ops : List F.O) (hall : ∀ o : F.O, o ∈ ops) :
    ∀ (n : Nat) (μ : PMap F M), μ.startSum ops ≤ n → μ.ValidZ →
      ∃ μ' : PMap F M, μ'.TightZ ∧ μ'.Earlier μ := by
  intro n
  induction n with
  | zero =>
    intro μ hn hμ
    by_cases h5 : μ.Law5Z
    · exact ⟨μ, ⟨hμ, h5⟩, Earlier.refl μ⟩
    · exfalso
      obtain ⟨o, ho⟩ := Classical.not_forall.mp h5
      obtain ⟨t, ht⟩ := Classical.not_forall.mp ho
      have hc := Classical.not_not.mp ht
      have hlt := advance_startSum_lt (μ := μ) ops (hall o) hc.1
      omega
  | succ n ih =>
    intro μ hn hμ
    by_cases h5 : μ.Law5Z
    · exact ⟨μ, ⟨hμ, h5⟩, Earlier.refl μ⟩
    · obtain ⟨o, ho⟩ := Classical.not_forall.mp h5
      obtain ⟨t, ht⟩ := Classical.not_forall.mp ho
      have hc := Classical.not_not.mp ht
      have hlt := advance_startSum_lt (μ := μ) ops (hall o) hc.1
      obtain ⟨μ', htight, hear⟩ := ih (μ.advance o t) (by omega) (advance_valid_z hμ hc)
      exact ⟨μ', htight, hear.trans (advance_earlier hμ.wf hc.1)⟩

/-- Proposition 8.1 extended to zero-byte tokens and clock fences. -/
theorem tightening_z (ops : List F.O) (hall : ∀ o : F.O, o ∈ ops)
    (μ : PMap F M) (hμ : μ.ValidZ) :
    ∃ μ' : PMap F M, μ'.TightZ ∧ μ'.Earlier μ :=
  tighten_z_aux ops hall _ μ (Nat.le_refl _) hμ

end PMap

end Mapal
