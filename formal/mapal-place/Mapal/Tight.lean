import Mapal.Faithful

/-!
  Law 5 (independence is kept), Proposition 8.1 (tightening) and Corollary 8.2.
-/

namespace Mapal

/-! ## Two facts about sums over a list -/

theorem list_sum_le {α : Type} (f g : α → Nat) (hle : ∀ a, f a ≤ g a) :
    ∀ l : List α, (l.map f).sum ≤ (l.map g).sum
  | [] => Nat.le_refl _
  | b :: l => by
    have h1 := list_sum_le f g hle l
    have h2 := hle b
    simp only [List.map_cons, List.sum_cons]
    omega

theorem list_sum_lt {α : Type} (f g : α → Nat) (hle : ∀ a, f a ≤ g a)
    {a : α} (hlt : f a < g a) :
    ∀ l : List α, a ∈ l → (l.map f).sum < (l.map g).sum
  | [], ha => by cases ha
  | b :: l, ha => by
    have h1 := list_sum_le f g hle l
    have h2 := hle b
    simp only [List.map_cons, List.sum_cons]
    rcases List.mem_cons.mp ha with e | hm
    · subst e
      omega
    · have h3 := list_sum_lt f g hle hlt l hm
      omega

namespace PMap

variable {S : Sig} {F : Flow S} {M : Machine}

/-! ## Law 5 -/

/--
The stays that move with `o` when `o` is started earlier: a stay of a value `o`
writes, beginning at the end of `o`, at a place instance `o`'s executor reaches.
-/
def Follows (μ : PMap F M) (o : F.O) (v : S.V) (q : PlaceInst M) (iv : Interval) : Prop :=
  F.writes o v ∧ iv.lo = (μ.time o).hi ∧ M.Reaches (μ.executor o) q

open Classical in
/-- The map `μ` with `o` started at `t` and the stays that follow `o` begun at its new end. -/
noncomputable def advance (μ : PMap F M) (o : F.O) (t : Nat) : PMap F M where
  executor := μ.executor
  time := fun o' => if o' = o then ⟨t, t + (μ.time o).length⟩ else μ.time o'
  stays := fun v q iv => ∃ iv₀ : Interval, μ.stays v q iv₀ ∧
    ((μ.Follows o v q iv₀ ∧ iv = ⟨t + (μ.time o).length, iv₀.hi⟩) ∨
     (¬ μ.Follows o v q iv₀ ∧ iv = iv₀))
  moves := μ.moves
  dur := μ.dur

theorem advance_time_self (μ : PMap F M) (o : F.O) (t : Nat) :
    (μ.advance o t).time o = ⟨t, t + (μ.time o).length⟩ := by
  simp [advance]

theorem advance_time_ne (μ : PMap F M) {o o' : F.O} (t : Nat) (h : o' ≠ o) :
    (μ.advance o t).time o' = μ.time o' := by
  simp [advance, h]

/-- The operation `o` could have started at the earlier time `t` (Definition 4.4). -/
def CouldStartAt (μ : PMap F M) (o : F.O) (t : Nat) : Prop :=
  t < (μ.time o).lo ∧
  (∀ v : S.V, F.reads o v →
    ∃ (q : PlaceInst M) (iv : Interval), μ.Sourced v q iv ∧
      M.Reaches (μ.executor o) q ∧ iv.Covers ⟨t, t + (μ.time o).length⟩) ∧
  (∀ o' : F.O, o' ≠ o → (μ.time o').lo < (μ.time o').hi →
    M.Covers (μ.executor o') (μ.executor o) →
    ¬ (μ.time o').Overlaps ⟨t, t + (μ.time o).length⟩) ∧
  (μ.advance o t).C1

/-- Law 5: no operation could have started earlier. -/
def Law5 (μ : PMap F M) : Prop := ∀ (o : F.O) (t : Nat), ¬ μ.CouldStartAt o t

structure Tight (μ : PMap F M) : Prop where
  valid : μ.Valid
  law5 : μ.Law5

/-! ## One tightening step preserves validity -/

theorem advance_sourced {μ : PMap F M} {o : F.O} {t : Nat} (hμ : μ.Valid)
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

theorem advance_wf {μ : PMap F M} {o : F.O} {t : Nat} (hμ : μ.Valid)
    (ht : t < (μ.time o).lo) : (μ.advance o t).WF := by
  have hwo := hμ.wf.op o
  refine ⟨?_, ?_, hμ.wf.move⟩
  · intro o'
    by_cases h : o' = o
    · rw [h, advance_time_self]
      refine ⟨?_, ?_, hwo.2.2⟩
      · iv_omega
      · show t + (μ.time o).length ≤ μ.dur
        have h1 := hwo.1
        have h2 := hwo.2.1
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
      iv_omega
    · exact ⟨h1, h2, h3⟩

theorem advance_p1 {μ : PMap F M} {o : F.O} {t : Nat} (hμ : μ.Valid)
    (hc : μ.CouldStartAt o t) : (μ.advance o t).P1 := by
  intro r v hr
  by_cases hro : r = o
  · rw [hro] at hr
    obtain ⟨q, iv, hs, hreach, hcov⟩ := hc.2.1 v hr
    have hnf : ¬ μ.Follows o v q iv := fun hf => F.reads_not_writes hr hf.1
    refine ⟨q, iv, ⟨iv, hs.stay, Or.inr ⟨hnf, rfl⟩⟩, ?_, ?_⟩
    · rw [hro]
      exact hreach
    · rw [hro, advance_time_self]
      exact hcov
  · obtain ⟨q, iv, hst, hreach, hcov⟩ := hμ.law1.p1 r v hr
    rw [advance_time_ne μ t hro]
    by_cases hf : μ.Follows o v q iv
    · refine ⟨q, _, ⟨iv, hst, Or.inl ⟨hf, rfl⟩⟩, hreach, ?_⟩
      have h1 := hf.2.1
      have h2 := (hμ.wf.op o).1
      have h3 := hc.1
      iv_omega
    · exact ⟨q, iv, ⟨iv, hst, Or.inr ⟨hf, rfl⟩⟩, hreach, hcov⟩

theorem advance_p2 {μ : PMap F M} {o : F.O} {t : Nat} (hμ : μ.Valid) :
    (μ.advance o t).P2 := by
  intro w v hw
  obtain ⟨q, iv, hst, hreach, hlo⟩ := hμ.law1.p2 w v hw
  by_cases hwo : w = o
  · rw [hwo] at hw hlo hreach
    have hf : μ.Follows o v q iv := ⟨hw, hlo, hreach⟩
    refine ⟨q, _, ⟨iv, hst, Or.inl ⟨hf, rfl⟩⟩, ?_, ?_⟩
    · rw [hwo]
      exact hreach
    · rw [hwo, advance_time_self]
  · have hnf : ¬ μ.Follows o v q iv := fun hf => hwo (F.single_writer hw hf.1)
    refine ⟨q, iv, ⟨iv, hst, Or.inr ⟨hnf, rfl⟩⟩, hreach, ?_⟩
    rw [advance_time_ne μ t hwo]
    exact hlo

theorem advance_p3 {μ : PMap F M} {o : F.O} {t : Nat} (hμ : μ.Valid)
    (ht : t < (μ.time o).lo) : (μ.advance o t).P3 := by
  intro v q iv hN
  obtain ⟨iv₀, hst, hcase⟩ := hN
  have h := advance_sourced hμ ht (hμ.law1.p3 v q iv₀ hst)
  rcases hcase with ⟨hf, rfl⟩ | ⟨hnf, rfl⟩
  · exact h.1 hf
  · exact h.2 hnf

theorem advance_c2 {μ : PMap F M} {o : F.O} {t : Nat} (hμ : μ.Valid)
    (hc : μ.CouldStartAt o t) : (μ.advance o t).C2 := by
  intro a b hne hcov hov
  by_cases ha : a = o
  · have hb : b ≠ o := fun e => hne (ha.trans e.symm)
    rw [ha] at hcov hov
    rw [advance_time_self, advance_time_ne μ t hb] at hov
    obtain ⟨τ, h1, h2⟩ := hov
    have hpos : (μ.time b).lo < (μ.time b).hi := by iv_omega
    exact hc.2.2.1 b hb hpos hcov.symm ⟨τ, h2, h1⟩
  · by_cases hb : b = o
    · rw [hb] at hcov hov
      rw [advance_time_self, advance_time_ne μ t ha] at hov
      obtain ⟨τ, h1, h2⟩ := hov
      have hpos : (μ.time a).lo < (μ.time a).hi := by iv_omega
      exact hc.2.2.1 a ha hpos hcov ⟨τ, h1, h2⟩
    · rw [advance_time_ne μ t ha, advance_time_ne μ t hb] at hov
      exact hμ.law4.c2 a b hne hcov hov

/-- One step of Proposition 8.1 preserves validity. -/
theorem advance_valid {μ : PMap F M} {o : F.O} {t : Nat} (hμ : μ.Valid)
    (hc : μ.CouldStartAt o t) : (μ.advance o t).Valid :=
  ⟨advance_wf hμ hc.1,
   ⟨advance_p1 hμ hc, advance_p2 hμ, advance_p3 hμ hc.1, hμ.law1.p4⟩,
   ⟨hc.2.2.2, advance_c2 hμ hc⟩⟩

/-! ## What tightening keeps -/

/--
`μ'.Earlier μ`: `μ'` is `μ` with operations started earlier. Same executors,
same moves, same duration, same length of every operation; every stay keeps its
place and its end and begins no later.
-/
structure Earlier (μ' μ : PMap F M) : Prop where
  executor : μ'.executor = μ.executor
  moves : μ'.moves = μ.moves
  dur : μ'.dur = μ.dur
  op : ∀ o : F.O, (μ'.time o).lo ≤ (μ.time o).lo ∧ (μ'.time o).length = (μ.time o).length
  stay : ∀ (v : S.V) (q : PlaceInst M) (iv' : Interval), μ'.stays v q iv' →
    ∃ iv : Interval, μ.stays v q iv ∧ iv'.hi = iv.hi ∧ iv'.lo ≤ iv.lo
  stay_back : ∀ (v : S.V) (q : PlaceInst M) (iv : Interval), μ.stays v q iv →
    ∃ iv' : Interval, μ'.stays v q iv' ∧ iv'.hi = iv.hi ∧ iv'.lo ≤ iv.lo

theorem Earlier.refl (μ : PMap F M) : μ.Earlier μ :=
  ⟨rfl, rfl, rfl, fun _ => ⟨Nat.le_refl _, rfl⟩,
   fun _ _ iv h => ⟨iv, h, rfl, Nat.le_refl _⟩,
   fun _ _ iv h => ⟨iv, h, rfl, Nat.le_refl _⟩⟩

theorem Earlier.trans {μ₁ μ₂ μ₃ : PMap F M} (h₁ : μ₁.Earlier μ₂) (h₂ : μ₂.Earlier μ₃) :
    μ₁.Earlier μ₃ := by
  refine ⟨h₁.executor.trans h₂.executor, h₁.moves.trans h₂.moves, h₁.dur.trans h₂.dur,
    ?_, ?_, ?_⟩
  · intro o
    have a := h₁.op o
    have b := h₂.op o
    exact ⟨Nat.le_trans a.1 b.1, a.2.trans b.2⟩
  · intro v q iv' hst
    obtain ⟨iv₂, hst₂, e₂, l₂⟩ := h₁.stay v q iv' hst
    obtain ⟨iv₃, hst₃, e₃, l₃⟩ := h₂.stay v q iv₂ hst₂
    exact ⟨iv₃, hst₃, e₂.trans e₃, Nat.le_trans l₂ l₃⟩
  · intro v q iv hst
    obtain ⟨iv₂, hst₂, e₂, l₂⟩ := h₂.stay_back v q iv hst
    obtain ⟨iv₁, hst₁, e₁, l₁⟩ := h₁.stay_back v q iv₂ hst₂
    exact ⟨iv₁, hst₁, e₁.trans e₂, Nat.le_trans l₁ l₂⟩

/-- No operation ends later in an earlier map. -/
theorem Earlier.op_end {μ' μ : PMap F M} (h : μ'.Earlier μ) (hw : μ.WF) (hw' : μ'.WF)
    (o : F.O) : (μ'.time o).hi ≤ (μ.time o).hi := by
  have a := h.op o
  have b := (hw.op o).1
  have c := (hw'.op o).1
  iv_omega

theorem advance_earlier {μ : PMap F M} {o : F.O} {t : Nat} (hμ : μ.WF)
    (ht : t < (μ.time o).lo) : (μ.advance o t).Earlier μ := by
  have hwo := (hμ.op o).1
  refine ⟨rfl, rfl, rfl, ?_, ?_, ?_⟩
  · intro o'
    by_cases h : o' = o
    · rw [h, advance_time_self]
      refine ⟨?_, ?_⟩
      · show t ≤ (μ.time o).lo
        omega
      · show t + (μ.time o).length - t = (μ.time o).length
        omega
    · rw [advance_time_ne μ t h]
      exact ⟨Nat.le_refl _, rfl⟩
  · intro v q iv' hN
    obtain ⟨iv₀, hst, hcase⟩ := hN
    rcases hcase with ⟨hf, rfl⟩ | ⟨_, rfl⟩
    · refine ⟨iv₀, hst, rfl, ?_⟩
      have h1 := hf.2.1
      show t + (μ.time o).length ≤ iv₀.lo
      iv_omega
    · exact ⟨_, hst, rfl, Nat.le_refl _⟩
  · intro v q iv hst
    by_cases hf : μ.Follows o v q iv
    · refine ⟨_, ⟨iv, hst, Or.inl ⟨hf, rfl⟩⟩, rfl, ?_⟩
      have h1 := hf.2.1
      show t + (μ.time o).length ≤ iv.lo
      iv_omega
    · exact ⟨iv, ⟨iv, hst, Or.inr ⟨hf, rfl⟩⟩, rfl, Nat.le_refl _⟩

/-! ## Termination -/

/-- The sum of the starts of the operations of a list. -/
def startSum (μ : PMap F M) (ops : List F.O) : Nat :=
  (ops.map (fun o => (μ.time o).lo)).sum

theorem advance_startSum_lt {μ : PMap F M} {o : F.O} {t : Nat} (ops : List F.O)
    (ho : o ∈ ops) (ht : t < (μ.time o).lo) :
    (μ.advance o t).startSum ops < μ.startSum ops := by
  refine list_sum_lt (fun o' => ((μ.advance o t).time o').lo) (fun o' => (μ.time o').lo)
    ?_ ?_ ops ho
  · intro o'
    by_cases h : o' = o
    · rw [h, advance_time_self]
      show t ≤ (μ.time o).lo
      omega
    · rw [advance_time_ne μ t h]
      exact Nat.le_refl _
  · rw [advance_time_self]
    exact ht

theorem tighten_aux (ops : List F.O) (hall : ∀ o : F.O, o ∈ ops) :
    ∀ (n : Nat) (μ : PMap F M), μ.startSum ops ≤ n → μ.Valid →
      ∃ μ' : PMap F M, μ'.Tight ∧ μ'.Earlier μ := by
  intro n
  induction n with
  | zero =>
    intro μ hn hμ
    by_cases h5 : μ.Law5
    · exact ⟨μ, ⟨hμ, h5⟩, Earlier.refl μ⟩
    · exfalso
      obtain ⟨o, ho⟩ := Classical.not_forall.mp h5
      obtain ⟨t, ht⟩ := Classical.not_forall.mp ho
      have hc := Classical.not_not.mp ht
      have hlt := advance_startSum_lt (μ := μ) ops (hall o) hc.1
      omega
  | succ n ih =>
    intro μ hn hμ
    by_cases h5 : μ.Law5
    · exact ⟨μ, ⟨hμ, h5⟩, Earlier.refl μ⟩
    · obtain ⟨o, ho⟩ := Classical.not_forall.mp h5
      obtain ⟨t, ht⟩ := Classical.not_forall.mp ho
      have hc := Classical.not_not.mp ht
      have hlt := advance_startSum_lt (μ := μ) ops (hall o) hc.1
      obtain ⟨μ', htight, hear⟩ := ih (μ.advance o t) (by omega) (advance_valid hμ hc)
      exact ⟨μ', htight, hear.trans (advance_earlier hμ.wf hc.1)⟩

/--
Proposition 8.1 (tightening). A valid map of a flow with finitely many
operations can be tightened: there is a tight valid map of the same flow with
the same executors, places, moves and duration, in which no operation, stay or
move ends later. Finiteness of the operations is used here and nowhere else.
-/
theorem tightening (ops : List F.O) (hall : ∀ o : F.O, o ∈ ops)
    (μ : PMap F M) (hμ : μ.Valid) :
    ∃ μ' : PMap F M, μ'.Tight ∧ μ'.Earlier μ :=
  tighten_aux ops hall _ μ (Nat.le_refl _) hμ

/-- Hence a least duration, where one exists, is attained by a tight map. -/
theorem tight_same_dur (ops : List F.O) (hall : ∀ o : F.O, o ∈ ops)
    (μ : PMap F M) (hμ : μ.Valid) :
    ∃ μ' : PMap F M, μ'.Tight ∧ μ'.dur = μ.dur ∧
      ∀ o : F.O, (μ'.time o).length = (μ.time o).length := by
  obtain ⟨μ', ht, he⟩ := tightening ops hall μ hμ
  exact ⟨μ', ht, he.dur, fun o => (he.op o).2⟩

/-! ## Corollary 8.2 -/

/--
In a tight map, an operation whose operands are within reach from time `0`, on
whose covering instances no other operation of positive length runs, and for
which room never binds, starts at `0`.
-/
theorem tight_starts_at_zero {μ : PMap F M} (hμ : μ.Tight) (o : F.O)
    (hops : ∀ v : S.V, F.reads o v →
      ∃ (q : PlaceInst M) (iv : Interval), μ.Sourced v q iv ∧
        M.Reaches (μ.executor o) q ∧ iv.lo = 0 ∧ (μ.time o).hi ≤ iv.hi ∧ 0 < iv.hi)
    (hfree : ∀ o' : F.O, o' ≠ o → M.Covers (μ.executor o') (μ.executor o) →
      ¬ (μ.time o').lo < (μ.time o').hi)
    (hroom : ∀ t : Nat, (μ.advance o t).C1) :
    (μ.time o).lo = 0 := by
  by_cases h0 : (μ.time o).lo = 0
  · exact h0
  · exfalso
    apply hμ.law5 o 0
    refine ⟨by omega, ?_, ?_, hroom 0⟩
    · intro v hr
      obtain ⟨q, iv, hs, hreach, hlo, hhi, hpos⟩ := hops v hr
      refine ⟨q, iv, hs, hreach, ?_⟩
      have h1 := (hμ.valid.wf.op o).1
      iv_omega
    · intro o' hne hpos hcov
      exact absurd hpos (hfree o' hne hcov)

/--
Corollary 8.2. Two operations whose executor instances do not cover one
another, with operands within reach from time `0`, no third operation on a
covering instance and room that never binds, both start at `0`: they share
their time. The note also assumes them independent; that is not needed.
-/
theorem share_time {μ : PMap F M} (hμ : μ.Tight) {o o' : F.O}
    (hnc : ¬ M.Covers (μ.executor o) (μ.executor o'))
    (hops : ∀ r : F.O, r = o ∨ r = o' → ∀ v : S.V, F.reads r v →
      ∃ (q : PlaceInst M) (iv : Interval), μ.Sourced v q iv ∧
        M.Reaches (μ.executor r) q ∧ iv.lo = 0 ∧ (μ.time r).hi ≤ iv.hi ∧ 0 < iv.hi)
    (hfree : ∀ r : F.O, r ≠ o → r ≠ o' →
      M.Covers (μ.executor r) (μ.executor o) ∨ M.Covers (μ.executor r) (μ.executor o') →
      ¬ (μ.time r).lo < (μ.time r).hi)
    (hroom : ∀ t : Nat, (μ.advance o t).C1 ∧ (μ.advance o' t).C1) :
    (μ.time o).lo = 0 ∧ (μ.time o').lo = 0 := by
  refine ⟨?_, ?_⟩
  · refine tight_starts_at_zero hμ o (hops o (Or.inl rfl)) ?_ (fun t => (hroom t).1)
    intro r hne hcov
    by_cases hr : r = o'
    · rw [hr] at hcov
      exact absurd hcov.symm hnc
    · exact hfree r hne hr (Or.inl hcov)
  · refine tight_starts_at_zero hμ o' (hops o' (Or.inr rfl)) ?_ (fun t => (hroom t).2)
    intro r hne hcov
    by_cases hr : r = o
    · rw [hr] at hcov
      exact absurd hcov hnc
    · exact hfree r hr hne (Or.inr hcov)

end PMap

end Mapal
