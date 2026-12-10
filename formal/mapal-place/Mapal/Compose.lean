import Mapal.Faithful

/-!
  Theorem 6.3 (composition of valid maps) and Proposition 6.5 (restriction).
-/

namespace Mapal

namespace Flow

variable {S : Sig}

/-! ## Sequential composition of flows over one signature -/

/--
`F.Seq G`: `G` can be run after `F`. The values `G` writes are fresh for `F`
(the disjoint union of Definition 2.3) and `F` reads nothing `G` writes.
-/
structure Seq (F G : Flow S) : Prop where
  fresh : ∀ {a : F.O} {b : G.O} {v : S.V}, F.writes a v → ¬ G.writes b v
  forward : ∀ {a : F.O} {b : G.O} {v : S.V}, G.writes b v → ¬ F.reads a v

def seqReads (F G : Flow S) : F.O ⊕ G.O → S.V → Prop
  | .inl a, v => F.reads a v
  | .inr b, v => G.reads b v

def seqWrites (F G : Flow S) : F.O ⊕ G.O → S.V → Prop
  | .inl a, v => F.writes a v
  | .inr b, v => G.writes b v

def seqPrec (F G : Flow S) (o' o : F.O ⊕ G.O) : Prop :=
  ∃ v : S.V, seqWrites F G o' v ∧ seqReads F G o v

/-- "(F1)-(F3) are preserved by composition": the acyclicity half. -/
theorem seq_acyclic (F G : Flow S) (h : F.Seq G) : WellFounded (seqPrec F G) := by
  have hl : ∀ a : F.O, Acc (seqPrec F G) (Sum.inl a) := by
    intro a
    refine F.acyclic.induction (C := fun a => Acc (seqPrec F G) (Sum.inl a)) a ?_
    intro a ih
    constructor
    intro y hy
    cases y with
    | inl a' =>
      obtain ⟨v, hw, hr⟩ := hy
      exact ih a' ⟨v, hw, hr⟩
    | inr b =>
      obtain ⟨v, hw, hr⟩ := hy
      exact absurd hr (h.forward hw)
  constructor
  intro o
  cases o with
  | inl a => exact hl a
  | inr b =>
    refine G.acyclic.induction (C := fun b => Acc (seqPrec F G) (Sum.inr b)) b ?_
    intro b ih
    constructor
    intro y hy
    cases y with
    | inl a => exact hl a
    | inr b' =>
      obtain ⟨v, hw, hr⟩ := hy
      exact ih b' ⟨v, hw, hr⟩

/-- The composite `G ∘ F`: the operations of both. -/
def seq (F G : Flow S) (h : F.Seq G) : Flow S where
  O := F.O ⊕ G.O
  reads := seqReads F G
  writes := seqWrites F G
  work := Sum.elim F.work G.work
  phi := fun o =>
    match o with
    | .inl a => F.phi a
    | .inr b => G.phi b
  single_writer := by
    intro o o' v h1 h2
    cases o with
    | inl a =>
      cases o' with
      | inl a' => exact congrArg Sum.inl (F.single_writer h1 h2)
      | inr b => exact absurd h2 (h.fresh h1)
    | inr b =>
      cases o' with
      | inl a => exact absurd h1 (h.fresh h2)
      | inr b' => exact congrArg Sum.inr (G.single_writer h1 h2)
  acyclic := seq_acyclic F G h

theorem seq_isInput {F G : Flow S} (h : F.Seq G) {v : S.V}
    (hF : F.IsInput v) (hG : G.IsInput v) : (F.seq G h).IsInput v := by
  intro (o : F.O ⊕ G.O)
  cases o with
  | inl a => exact hF a
  | inr b => exact hG b

/-! ## Restriction of a flow to a set of operations -/

def restrict (F : Flow S) (D : F.O → Prop) : Flow S where
  O := { o : F.O // D o }
  reads := fun o v => F.reads o.1 v
  writes := fun o v => F.writes o.1 v
  work := fun o => F.work o.1
  phi := fun o => F.phi o.1
  single_writer := fun h1 h2 => Subtype.ext (F.single_writer h1 h2)
  acyclic := InvImage.wf (fun o : { o : F.O // D o } => o.1) F.acyclic

/-- The values the operations of `D` read or write. -/
def Kept (F : Flow S) (D : F.O → Prop) (v : S.V) : Prop :=
  ∃ o : F.O, D o ∧ (F.reads o v ∨ F.writes o v)

end Flow

namespace PMap

variable {S : Sig} {F G : Flow S} {M : Machine}

/-! ## Definition 6.1: maps between configurations -/

/--
`μ.Goes κ κ'`: the valid map `μ` goes from the configuration `κ` to `κ'`.

(B3) of the note is not a field: Definition 4.1 already makes the duration no
smaller than the end of every stay, which is `WF.stay`.
-/
structure Goes (μ : PMap F M) (κ κ' : S.V → PlaceInst M → Prop) : Prop where
  valid : μ.Valid
  /-- `κ` is a configuration of inputs. -/
  cfg_in : ∀ (v : S.V) (q : PlaceInst M), κ v q → F.IsInput v
  /-- (B1), one direction. -/
  b1_sub : ∀ (v : S.V) (q : PlaceInst M) (iv : Interval),
    μ.stays v q iv → F.IsInput v → iv.lo = 0 → κ v q
  /-- (B1), the other direction. -/
  b1_sup : ∀ (v : S.V) (q : PlaceInst M), κ v q →
    ∃ iv : Interval, μ.stays v q iv ∧ iv.lo = 0
  /-- (B2). The stay is sourced because `μ` is valid. -/
  b2 : ∀ (v : S.V) (q : PlaceInst M), κ' v q →
    ∃ iv : Interval, μ.stays v q iv ∧ iv.hi = μ.dur

/-! ## Definition 6.2: the composite map -/

/--
The composite of `μ` and `ν` across the configuration `κ'`. Every stay of `μ`
that ends at `μ.dur` at a pair of `κ'` is merged with every stay of `ν` that
begins at `0` at the same pair. (The note says "the stay"; nothing makes it
unique, so all pairs are merged.)
-/
def seq (μ : PMap F M) (ν : PMap G M) (κ' : S.V → PlaceInst M → Prop) (h : F.Seq G) :
    PMap (F.seq G h) M where
  executor := Sum.elim μ.executor ν.executor
  time := Sum.elim μ.time (fun b => (ν.time b).shift μ.dur)
  stays := fun v q iv =>
    (μ.stays v q iv ∧ ¬ (iv.hi = μ.dur ∧ κ' v q)) ∨
    (∃ iv₁ iv₂ : Interval, μ.stays v q iv₁ ∧ iv₁.hi = μ.dur ∧
        ν.stays v q iv₂ ∧ iv₂.lo = 0 ∧ κ' v q ∧ iv = ⟨iv₁.lo, iv₂.hi + μ.dur⟩) ∨
    (∃ iv₂ : Interval, ν.stays v q iv₂ ∧ ¬ (iv₂.lo = 0 ∧ κ' v q) ∧ iv = iv₂.shift μ.dur)
  moves := fun v q q' iv =>
    μ.moves v q q' iv ∨ ∃ iv₂ : Interval, ν.moves v q q' iv₂ ∧ iv = iv₂.shift μ.dur
  dur := μ.dur + ν.dur

section SeqProofs

variable {μ : PMap F M} {ν : PMap G M} {κ κ' κ'' : S.V → PlaceInst M → Prop}
variable (h : F.Seq G)

include h in
/-- No stay of `μ` is of a value `G` writes. -/
theorem sourced_fresh (hμ : μ.Goes κ κ')
    (hκ : ∀ (v : S.V) (q : PlaceInst M), κ v q → G.IsInput v)
    {v : S.V} {q : PlaceInst M} {iv : Interval} (hs : μ.Sourced v q iv) : G.IsInput v := by
  induction hs with
  | input hst hin hlo => exact hκ _ _ (hμ.b1_sub _ _ _ hst hin hlo)
  | produced _ hw _ _ => intro b hb; exact h.fresh hw hb
  | moved _ _ _ _ _ ih => exact ih

/-- Every stay of `μ` survives in the composite, possibly extended to the right. -/
theorem seq_early_ext (hν : ν.Goes κ' κ'')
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

/-- A stay of the composite that extends a sourced stay of `μ` is sourced. -/
theorem seq_early_sourced (hμ : μ.Goes κ κ') (hν : ν.Goes κ' κ'')
    (hκ : ∀ (v : S.V) (q : PlaceInst M), κ v q → G.IsInput v)
    {v : S.V} {q : PlaceInst M} {iv : Interval} (hs : μ.Sourced v q iv) :
    ∀ iv' : Interval, (μ.seq ν κ' h).stays v q iv' → iv'.lo = iv.lo → iv.hi ≤ iv'.hi →
      (μ.seq ν κ' h).Sourced v q iv' := by
  induction hs with
  | input hst hin hlo =>
    intro iv' hC hlo' _
    exact .input hC
      (Flow.seq_isInput h hin (sourced_fresh h hμ hκ (.input hst hin hlo))) (by omega)
  | produced hst hw hlo hreach =>
    intro iv' hC hlo' _
    exact .produced (o := Sum.inl _) hC hw (by rw [hlo']; exact hlo) hreach
  | moved hst hm hend hs' hcov ih =>
    intro iv' hC hlo' _
    obtain ⟨iv₀', hC₀, hlo₀, hhi₀⟩ := seq_early_ext h hν hs'.stay
    exact .moved hC (Or.inl hm) (by omega) (ih iv₀' hC₀ hlo₀ hhi₀)
      (hcov.mono (by omega) hhi₀)

/-- A stay of `ν` at the boundary has a sourced merged stay in the composite. -/
theorem seq_late_boundary (hμ : μ.Goes κ κ') (hν : ν.Goes κ' κ'')
    (hκ : ∀ (v : S.V) (q : PlaceInst M), κ v q → G.IsInput v)
    {v : S.V} {q : PlaceInst M} {iv₂ : Interval} (hst₂ : ν.stays v q iv₂)
    (hb : iv₂.lo = 0 ∧ κ' v q) :
    ∃ iv' : Interval, (μ.seq ν κ' h).Sourced v q iv' ∧
      iv'.lo ≤ μ.dur ∧ iv'.hi = iv₂.hi + μ.dur := by
  obtain ⟨iv₁, hst₁, hhi₁⟩ := hμ.b2 v q hb.2
  have hC : (μ.seq ν κ' h).stays v q ⟨iv₁.lo, iv₂.hi + μ.dur⟩ :=
    Or.inr (Or.inl ⟨iv₁, iv₂, hst₁, hhi₁, hst₂, hb.1, hb.2, rfl⟩)
  have hwf := (hμ.valid.wf.stay v q iv₁ hst₁).1
  refine ⟨_, seq_early_sourced h hμ hν hκ (hμ.valid.law1.p3 v q iv₁ hst₁) _ hC rfl ?_, ?_, rfl⟩
  · show iv₁.hi ≤ iv₂.hi + μ.dur
    omega
  · show iv₁.lo ≤ μ.dur
    iv_omega

/-- A sourced stay of `ν` away from the boundary is sourced, shifted, in the composite. -/
theorem seq_late_sourced (hμ : μ.Goes κ κ') (hν : ν.Goes κ' κ'')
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
    · obtain ⟨iv₀, hs₀, hlo₀, hhi₀⟩ := seq_late_boundary h hμ hν hκ hs'.stay hb₀
      refine .moved hC hmv hend' hs₀ ?_
      iv_omega
    · refine .moved hC hmv hend' (ih hb₀) ?_
      iv_omega

/-- Every stay of `ν` has a counterpart in the composite that covers its shift. -/
theorem seq_late_ext (hμ : μ.Goes κ κ') (hν : ν.Goes κ' κ'')
    (hκ : ∀ (v : S.V) (q : PlaceInst M), κ v q → G.IsInput v)
    {v : S.V} {q : PlaceInst M} {iv₂ : Interval} (hst₂ : ν.stays v q iv₂) :
    ∃ iv' : Interval, (μ.seq ν κ' h).stays v q iv' ∧
      iv'.lo ≤ iv₂.lo + μ.dur ∧ iv'.hi = iv₂.hi + μ.dur := by
  by_cases hb : iv₂.lo = 0 ∧ κ' v q
  · obtain ⟨iv', hs', h1, h2⟩ := seq_late_boundary h hμ hν hκ hst₂ hb
    exact ⟨iv', hs'.stay, by omega, h2⟩
  · exact ⟨iv₂.shift μ.dur, Or.inr (Or.inr ⟨iv₂, hst₂, hb, rfl⟩), Nat.le_refl _, rfl⟩

theorem seq_wf (hμ : μ.WF) (hν : ν.WF) : (μ.seq ν κ' h).WF := by
  refine ⟨?_, ?_, ?_⟩
  · intro (o : F.O ⊕ G.O)
    cases o with
    | inl a =>
      obtain ⟨h1, h2, h3⟩ := hμ.op a
      refine ⟨h1, ?_, h3⟩
      show (μ.time a).hi ≤ μ.dur + ν.dur
      omega
    | inr b =>
      obtain ⟨h1, h2, h3⟩ := hν.op b
      refine ⟨?_, ?_, h3⟩
      · show ((ν.time b).shift μ.dur).WF
        iv_omega
      · show (ν.time b).hi + μ.dur ≤ μ.dur + ν.dur
        omega
  · intro v q iv hC
    rcases hC with ⟨hst, _⟩ | ⟨iv₁, iv₂, hst₁, hhi₁, hst₂, hlo₂, _, rfl⟩ | ⟨iv₂, hst₂, _, rfl⟩
    · obtain ⟨h1, h2, h3⟩ := hμ.stay v q iv hst
      refine ⟨h1, ?_, h3⟩
      show iv.hi ≤ μ.dur + ν.dur
      omega
    · obtain ⟨a1, a2, a3⟩ := hμ.stay v q iv₁ hst₁
      obtain ⟨b1, b2, b3⟩ := hν.stay v q iv₂ hst₂
      refine ⟨?_, ?_, a3⟩
      · show iv₁.lo ≤ iv₂.hi + μ.dur
        iv_omega
      · show iv₂.hi + μ.dur ≤ μ.dur + ν.dur
        omega
    · obtain ⟨b1, b2, b3⟩ := hν.stay v q iv₂ hst₂
      refine ⟨?_, ?_, b3⟩
      · show (iv₂.shift μ.dur).WF
        iv_omega
      · show iv₂.hi + μ.dur ≤ μ.dur + ν.dur
        omega
  · intro v q q' iv hm
    rcases hm with hm | ⟨iv₂, hm, rfl⟩
    · obtain ⟨h1, h2, h3⟩ := hμ.move v q q' iv hm
      refine ⟨h1, ?_, h3⟩
      show iv.hi ≤ μ.dur + ν.dur
      omega
    · obtain ⟨b1, b2, b3⟩ := hν.move v q q' iv₂ hm
      refine ⟨?_, ?_, b3⟩
      · show (iv₂.shift μ.dur).WF
        iv_omega
      · show iv₂.hi + μ.dur ≤ μ.dur + ν.dur
        omega

theorem seq_p1 (hμ : μ.Goes κ κ') (hν : ν.Goes κ' κ'')
    (hκ : ∀ (v : S.V) (q : PlaceInst M), κ v q → G.IsInput v) : (μ.seq ν κ' h).P1 := by
  intro (o : F.O ⊕ G.O) v hr
  cases o with
  | inl a =>
    obtain ⟨q, iv, hst, hreach, hcov⟩ := hμ.valid.law1.p1 a v hr
    obtain ⟨iv', hC, hlo, hhi⟩ := seq_early_ext h hν hst
    exact ⟨q, iv', hC, hreach, hcov.mono (by omega) hhi⟩
  | inr b =>
    obtain ⟨q, iv, hst, hreach, hcov⟩ := hν.valid.law1.p1 b v hr
    obtain ⟨iv', hC, hlo, hhi⟩ := seq_late_ext h hμ hν hκ hst
    refine ⟨q, iv', hC, hreach, ?_⟩
    show iv'.Covers ((ν.time b).shift μ.dur)
    iv_omega

theorem seq_p2 (hμ : μ.Goes κ κ') (hν : ν.Goes κ' κ'') : (μ.seq ν κ' h).P2 := by
  intro (o : F.O ⊕ G.O) v hw
  cases o with
  | inl a =>
    obtain ⟨q, iv, hst, hreach, hlo⟩ := hμ.valid.law1.p2 a v hw
    obtain ⟨iv', hC, hlo', _⟩ := seq_early_ext h hν hst
    refine ⟨q, iv', hC, hreach, ?_⟩
    show iv'.lo = (μ.time a).hi
    omega
  | inr b =>
    obtain ⟨q, iv, hst, hreach, hlo⟩ := hν.valid.law1.p2 b v hw
    have hnb : ¬ (iv.lo = 0 ∧ κ' v q) := fun hb => hν.cfg_in v q hb.2 b hw
    refine ⟨q, iv.shift μ.dur, Or.inr (Or.inr ⟨iv, hst, hnb, rfl⟩), hreach, ?_⟩
    show iv.lo + μ.dur = (ν.time b).hi + μ.dur
    omega

theorem seq_p3 (hμ : μ.Goes κ κ') (hν : ν.Goes κ' κ'')
    (hκ : ∀ (v : S.V) (q : PlaceInst M), κ v q → G.IsInput v) : (μ.seq ν κ' h).P3 := by
  intro v q iv hC
  rcases hC with ⟨hst, hnb⟩ | ⟨iv₁, iv₂, hst₁, hhi₁, hst₂, hlo₂, hk, rfl⟩ | ⟨iv₂, hst₂, hnb, rfl⟩
  · exact seq_early_sourced h hμ hν hκ (hμ.valid.law1.p3 v q iv hst) iv
      (Or.inl ⟨hst, hnb⟩) rfl (Nat.le_refl _)
  · refine seq_early_sourced h hμ hν hκ (hμ.valid.law1.p3 v q iv₁ hst₁) _
      (Or.inr (Or.inl ⟨iv₁, iv₂, hst₁, hhi₁, hst₂, hlo₂, hk, rfl⟩)) rfl ?_
    show iv₁.hi ≤ iv₂.hi + μ.dur
    omega
  · exact seq_late_sourced h hμ hν hκ (hν.valid.law1.p3 v q iv₂ hst₂) hnb

theorem seq_p4 (hμ : μ.P4) (hν : ν.P4) : (μ.seq ν κ' h).P4 := by
  intro v q q' iv hm
  rcases hm with hm | ⟨iv₂, hm, _⟩
  · exact hμ v q q' iv hm
  · exact hν v q q' iv₂ hm

/-- What is present in the composite was present in `μ` before `μ.dur` and in `ν` after. -/
theorem seq_present (hμ : μ.WF) {v : S.V} {q : PlaceInst M} {t : Nat}
    (hp : (μ.seq ν κ' h).Present v q t) :
    (t < μ.dur → μ.Present v q t) ∧ (μ.dur ≤ t → ν.Present v q (t - μ.dur)) := by
  obtain ⟨iv, hC, hcov⟩ := hp
  rcases hC with ⟨hst, _⟩ | ⟨iv₁, iv₂, hst₁, hhi₁, hst₂, hlo₂, _, rfl⟩ | ⟨iv₂, hst₂, _, rfl⟩
  · have h2 := (hμ.stay v q iv hst).2.1
    refine ⟨fun _ => ⟨iv, hst, hcov⟩, fun hd => ?_⟩
    exfalso
    iv_omega
  · refine ⟨fun hlt => ⟨iv₁, hst₁, ?_⟩, fun hd => ⟨iv₂, hst₂, ?_⟩⟩
    · iv_omega
    · iv_omega
  · refine ⟨fun hlt => ?_, fun hd => ⟨iv₂, hst₂, ?_⟩⟩
    · exfalso
      iv_omega
    · iv_omega

theorem seq_c1 (hμ : μ.Valid) (hν : ν.Valid) : (μ.seq ν κ' h).C1 := by
  intro t q vs hnd hp
  by_cases hlt : t < μ.dur
  · exact hμ.law4.c1 t q vs hnd (fun v hv => (seq_present h hμ.wf (hp v hv)).1 hlt)
  · exact hν.law4.c1 (t - μ.dur) q vs hnd
      (fun v hv => (seq_present h hμ.wf (hp v hv)).2 (by omega))

theorem seq_c2 (hμ : μ.Valid) (hν : ν.Valid) : (μ.seq ν κ' h).C2 := by
  intro (o : F.O ⊕ G.O) (o' : F.O ⊕ G.O) hne hcov hov
  obtain ⟨t, h1, h2⟩ := hov
  cases o with
  | inl a =>
    cases o' with
    | inl a' =>
      exact hμ.law4.c2 a a' (fun e => hne (congrArg Sum.inl e)) hcov ⟨t, h1, h2⟩
    | inr b =>
      have h3 := (hμ.wf.op a).2.1
      have h1' : (μ.time a).CoversInstant t := h1
      have h2' : ((ν.time b).shift μ.dur).CoversInstant t := h2
      iv_omega
  | inr b =>
    cases o' with
    | inl a =>
      have h3 := (hμ.wf.op a).2.1
      have h1' : ((ν.time b).shift μ.dur).CoversInstant t := h1
      have h2' : (μ.time a).CoversInstant t := h2
      iv_omega
    | inr b' =>
      have h1' : ((ν.time b).shift μ.dur).CoversInstant t := h1
      have h2' : ((ν.time b').shift μ.dur).CoversInstant t := h2
      refine hν.law4.c2 b b' (fun e => hne (congrArg Sum.inr e)) hcov ⟨t - μ.dur, ?_, ?_⟩
      · iv_omega
      · iv_omega

end SeqProofs

/--
Theorem 6.3 (composition). If `μ : κ → κ'` is a map of `F` and `ν : κ' → κ''` a
map of `G`, the composite is a valid map of `G ∘ F` from `κ` to `κ''`.
The hypothesis `hκ` says `κ` holds no value `G` writes: in the note those
values are fresh by the disjoint union of Definition 2.3.
-/
theorem seq_goes {μ : PMap F M} {ν : PMap G M} {κ κ' κ'' : S.V → PlaceInst M → Prop}
    (h : F.Seq G) (hμ : μ.Goes κ κ') (hν : ν.Goes κ' κ'')
    (hκ : ∀ (v : S.V) (q : PlaceInst M), κ v q → G.IsInput v) :
    (μ.seq ν κ' h).Goes κ κ'' where
  valid :=
    ⟨seq_wf h hμ.valid.wf hν.valid.wf,
     ⟨seq_p1 h hμ hν hκ, seq_p2 h hμ hν, seq_p3 h hμ hν hκ,
      seq_p4 h hμ.valid.law1.p4 hν.valid.law1.p4⟩,
     ⟨seq_c1 h hμ.valid hν.valid, seq_c2 h hμ.valid hν.valid⟩⟩
  cfg_in := fun v q hk => Flow.seq_isInput h (hμ.cfg_in v q hk) (hκ v q hk)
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
    obtain ⟨iv', hC, hlo', _⟩ := seq_early_ext h hν hst
    exact ⟨iv', hC, by omega⟩
  b2 := by
    intro v q hk
    obtain ⟨iv₂, hst₂, hhi₂⟩ := hν.b2 v q hk
    obtain ⟨iv', hC, _, hhi⟩ := seq_late_ext h hμ hν hκ hst₂
    refine ⟨iv', hC, ?_⟩
    show iv'.hi = μ.dur + ν.dur
    omega

/-- Theorem 6.3, durations add. -/
theorem seq_dur (μ : PMap F M) (ν : PMap G M) (κ' : S.V → PlaceInst M → Prop) (h : F.Seq G) :
    (μ.seq ν κ' h).dur = μ.dur + ν.dur := rfl

/-! ## Proposition 6.5: restriction -/

def restrict (μ : PMap F M) (D : F.O → Prop) : PMap (F.restrict D) M where
  executor := fun (o : { o : F.O // D o }) => μ.executor o.1
  time := fun (o : { o : F.O // D o }) => μ.time o.1
  stays := fun v q iv => μ.stays v q iv ∧ F.Kept D v
  moves := fun v q q' iv => μ.moves v q q' iv ∧ F.Kept D v
  dur := μ.dur

theorem restrict_sourced {μ : PMap F M} {D : F.O → Prop} (hD : F.DepClosed D)
    {v : S.V} {q : PlaceInst M} {iv : Interval} (hs : μ.Sourced v q iv) :
    F.Kept D v → (μ.restrict D).Sourced v q iv := by
  induction hs with
  | input hst hin hlo =>
    intro hk
    exact .input ⟨hst, hk⟩ (fun (o : { o : F.O // D o }) ho => hin o.1 ho) hlo
  | produced hst hw hlo hreach =>
    rename_i w
    intro hk
    have hDw : D w := by
      obtain ⟨o, hDo, hrw⟩ := hk
      cases hrw with
      | inl hr => exact hD o w hDo (.step (.refl w) ⟨v, hw, hr⟩)
      | inr hw' =>
        have e := F.single_writer hw hw'
        rw [e]
        exact hDo
    exact .produced (o := (⟨w, hDw⟩ : { o : F.O // D o })) ⟨hst, hk⟩ hw hlo hreach
  | moved hst hm hend _ hcov ih =>
    intro hk
    exact .moved ⟨hst, hk⟩ ⟨hm, hk⟩ hend (ih hk) hcov

/-- Proposition 6.5. A valid map restricts to a valid map of a dependence-closed part. -/
theorem restrict_valid {μ : PMap F M} {D : F.O → Prop} (hD : F.DepClosed D)
    (hμ : μ.Valid) : (μ.restrict D).Valid where
  wf :=
    ⟨fun (o : { o : F.O // D o }) => hμ.wf.op o.1,
     fun v q iv hst => hμ.wf.stay v q iv hst.1,
     fun v q q' iv hm => hμ.wf.move v q q' iv hm.1⟩
  law1 :=
    ⟨by
      intro (o : { o : F.O // D o }) v hr
      obtain ⟨q, iv, hst, hreach, hcov⟩ := hμ.law1.p1 o.1 v hr
      exact ⟨q, iv, ⟨hst, o.1, o.2, Or.inl hr⟩, hreach, hcov⟩,
     by
      intro (o : { o : F.O // D o }) v hw
      obtain ⟨q, iv, hst, hreach, hlo⟩ := hμ.law1.p2 o.1 v hw
      exact ⟨q, iv, ⟨hst, o.1, o.2, Or.inr hw⟩, hreach, hlo⟩,
     fun v q iv hst => restrict_sourced hD (hμ.law1.p3 v q iv hst.1) hst.2,
     fun v q q' iv hm => hμ.law1.p4 v q q' iv hm.1⟩
  law4 :=
    ⟨by
      intro t q vs hnd hp
      refine hμ.law4.c1 t q vs hnd (fun v hv => ?_)
      obtain ⟨iv, hst, hc⟩ := hp v hv
      exact ⟨iv, hst.1, hc⟩,
     by
      intro (o : { o : F.O // D o }) (o' : { o : F.O // D o }) hne hcov hov
      exact hμ.law4.c2 o.1 o'.1 (fun e => hne (Subtype.ext e)) hcov hov⟩

end PMap

end Mapal
