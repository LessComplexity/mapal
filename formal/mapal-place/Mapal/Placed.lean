import Mapal.Category

/-!
  Corollary 6.4, packaged: the placed flows `Map(G)`.

  Objects are configurations. A morphism `κ → κ'` is a flow with a valid map
  that goes from `κ` to `κ'` (`Placed`). Two differences from a category on the
  nose, both forced by flows having named values and operations:

  * composition is defined for `Composable` pairs. The note composes on a
    disjoint union, which renames the second flow apart first; here the pair
    must already be apart (`Flow.Seq`).
  * the laws hold up to `Placed.Equiv`, a bijection of operations under which
    the two flows read and write the same values and the two maps coincide.
    `Equiv` is an equivalence and composition respects it.

  The functors of the corollary: `dur` is additive and `Equiv`-invariant, and
  the run of a placed flow is the meaning of its flow, which is functorial.
-/

namespace Mapal

namespace PMap

variable {S : Sig} {M : Machine}

theorem seq_stays_mono {F G F' G' : Flow S} {μ : PMap F M} {ν : PMap G M}
    {μ' : PMap F' M} {ν' : PMap G' M}
    (κ' : S.V → PlaceInst M → Prop) (h : F.Seq G) (h' : F'.Seq G')
    (hs : ∀ (v : S.V) (q : PlaceInst M) (iv : Interval), μ.stays v q iv → μ'.stays v q iv)
    (ht : ∀ (v : S.V) (q : PlaceInst M) (iv : Interval), ν.stays v q iv → ν'.stays v q iv)
    (hd : μ.dur = μ'.dur) {v : S.V} {q : PlaceInst M} {iv : Interval} :
    (μ.seq ν κ' h).stays v q iv → (μ'.seq ν' κ' h').stays v q iv := by
  intro hC
  rcases hC with ⟨hst, hn⟩ | ⟨iv₁, iv₂, s1, e1, s2, l2, k, rfl⟩ | ⟨iv₂, s2, hn, rfl⟩
  · refine Or.inl ⟨hs _ _ _ hst, ?_⟩
    rw [← hd]
    exact hn
  · refine Or.inr (Or.inl ⟨iv₁, iv₂, hs _ _ _ s1, ?_, ht _ _ _ s2, l2, k, ?_⟩)
    · rw [← hd]
      exact e1
    · rw [hd]
  · refine Or.inr (Or.inr ⟨iv₂, ht _ _ _ s2, hn, ?_⟩)
    rw [hd]

theorem seq_moves_mono {F G F' G' : Flow S} {μ : PMap F M} {ν : PMap G M}
    {μ' : PMap F' M} {ν' : PMap G' M}
    (κ' : S.V → PlaceInst M → Prop) (h : F.Seq G) (h' : F'.Seq G')
    (hs : ∀ (v : S.V) (q q' : PlaceInst M) (iv : Interval),
      μ.moves v q q' iv → μ'.moves v q q' iv)
    (ht : ∀ (v : S.V) (q q' : PlaceInst M) (iv : Interval),
      ν.moves v q q' iv → ν'.moves v q q' iv)
    (hd : μ.dur = μ'.dur) {v : S.V} {q q' : PlaceInst M} {iv : Interval} :
    (μ.seq ν κ' h).moves v q q' iv → (μ'.seq ν' κ' h').moves v q q' iv := by
  intro hC
  rcases hC with hm | ⟨iv₂, hm, rfl⟩
  · exact Or.inl (hs _ _ _ _ hm)
  · refine Or.inr ⟨iv₂, ht _ _ _ _ hm, ?_⟩
    rw [hd]

end PMap

/-- A morphism of `Map(G)`: a flow with a valid map from the configuration `κ` to `κ'`. -/
structure Placed (S : Sig) (M : Machine) (κ κ' : S.V → PlaceInst M → Prop) where
  F : Flow S
  μ : PMap F M
  goes : μ.Goes κ κ'

namespace Placed

variable {S : Sig} {M : Machine}
variable {κ κ' κ'' κ''' : S.V → PlaceInst M → Prop}

/-- The second flow is apart from the first, and from the first configuration. -/
def Composable (f : Placed S M κ κ') (g : Placed S M κ' κ'') : Prop :=
  f.F.Seq g.F ∧ ∀ (v : S.V) (q : PlaceInst M), κ v q → g.F.IsInput v

/-- Composition: Theorem 6.3. -/
def comp (f : Placed S M κ κ') (g : Placed S M κ' κ'') (h : f.Composable g) :
    Placed S M κ κ'' :=
  ⟨f.F.seq g.F h.1, f.μ.seq g.μ κ' h.1, PMap.seq_goes h.1 f.goes g.goes h.2⟩

/-- The identity on a configuration of existing place instances. -/
def id (κ : S.V → PlaceInst M → Prop) (hκ : ∀ (v : S.V) (q : PlaceInst M), κ v q → q.WF) :
    Placed S M κ κ :=
  ⟨Flow.empty S, PMap.idMap M κ, PMap.idMap_goes hκ⟩

/-- The duration functor `d`. -/
def dur (f : Placed S M κ κ') : Nat := f.μ.dur

theorem id_composable (f : Placed S M κ κ')
    (hκ : ∀ (v : S.V) (q : PlaceInst M), κ v q → q.WF) : (id κ hκ).Composable f :=
  ⟨Flow.empty_seq f.F, f.goes.cfg_in⟩

theorem composable_id (f : Placed S M κ κ')
    (hκ' : ∀ (v : S.V) (q : PlaceInst M), κ' v q → q.WF) : f.Composable (id κ' hκ') :=
  ⟨Flow.seq_empty f.F, fun _ _ _ _ hw => hw⟩

/--
`f` and `f'` are the same placed flow up to renaming operations: a bijection of
operations under which the flows read and write the same values and the maps
have the same executors, times, stays, moves and duration.
-/
def Equiv (f f' : Placed S M κ κ') : Prop :=
  ∃ (e : f.F.O → f'.F.O) (e' : f'.F.O → f.F.O),
    (∀ o : f.F.O, e' (e o) = o) ∧ (∀ o' : f'.F.O, e (e' o') = o') ∧
    (∀ (o : f.F.O) (v : S.V), f'.F.reads (e o) v ↔ f.F.reads o v) ∧
    (∀ (o : f.F.O) (v : S.V), f'.F.writes (e o) v ↔ f.F.writes o v) ∧
    PMap.Same f.μ f'.μ e

theorem Equiv.refl (f : Placed S M κ κ') : Equiv f f :=
  ⟨fun o => o, fun o => o, fun _ => rfl, fun _ => rfl, fun _ _ => Iff.rfl, fun _ _ => Iff.rfl,
   ⟨fun _ => rfl, fun _ => rfl, fun _ _ _ => Iff.rfl, fun _ _ _ _ => Iff.rfl, rfl⟩⟩

theorem Equiv.symm {f f' : Placed S M κ κ'} (h : Equiv f f') : Equiv f' f := by
  obtain ⟨e, e', hl, hr, hrd, hwr, hs⟩ := h
  refine ⟨e', e, hr, hl, ?_, ?_, ⟨?_, ?_, ?_, ?_, hs.dur.symm⟩⟩
  · intro o' v
    have h1 := hrd (e' o') v
    rw [hr o'] at h1
    exact h1.symm
  · intro o' v
    have h1 := hwr (e' o') v
    rw [hr o'] at h1
    exact h1.symm
  · intro o'
    have h1 := hs.executor (e' o')
    rw [hr o'] at h1
    exact h1.symm
  · intro o'
    have h1 := hs.time (e' o')
    rw [hr o'] at h1
    exact h1.symm
  · exact fun v q iv => (hs.stays v q iv).symm
  · exact fun v q q' iv => (hs.moves v q q' iv).symm

theorem Equiv.trans {f₁ f₂ f₃ : Placed S M κ κ'} (h₁ : Equiv f₁ f₂) (h₂ : Equiv f₂ f₃) :
    Equiv f₁ f₃ := by
  obtain ⟨e, e', hl, hr, hrd, hwr, hs⟩ := h₁
  obtain ⟨d, d', hl2, hr2, hrd2, hwr2, hs2⟩ := h₂
  refine ⟨fun o => d (e o), fun o => e' (d' o), ?_, ?_, ?_, ?_, ⟨?_, ?_, ?_, ?_, ?_⟩⟩
  · intro o
    show e' (d' (d (e o))) = o
    rw [hl2, hl]
  · intro o
    show d (e (e' (d' o))) = o
    rw [hr, hr2]
  · exact fun o v => (hrd2 (e o) v).trans (hrd o v)
  · exact fun o v => (hwr2 (e o) v).trans (hwr o v)
  · exact fun o => (hs2.executor (e o)).trans (hs.executor o)
  · exact fun o => (hs2.time (e o)).trans (hs.time o)
  · exact fun v q iv => (hs2.stays v q iv).trans (hs.stays v q iv)
  · exact fun v q q' iv => (hs2.moves v q q' iv).trans (hs.moves v q q' iv)
  · exact hs2.dur.trans hs.dur

/-- Left identity. -/
theorem id_comp (f : Placed S M κ κ') (hκ : ∀ (v : S.V) (q : PlaceInst M), κ v q → q.WF)
    (h : (id κ hκ).Composable f) : Equiv f ((id κ hκ).comp f h) := by
  refine ⟨Sum.inr,
    fun (o : Empty ⊕ f.F.O) => match o with
      | .inl x => x.elim
      | .inr o => o,
    fun _ => rfl, ?_, fun _ _ => Iff.rfl, fun _ _ => Iff.rfl, PMap.id_seq_same f.μ κ⟩
  intro (o' : Empty ⊕ f.F.O)
  cases o' with
  | inl x => exact x.elim
  | inr o => rfl

/-- Right identity. -/
theorem comp_id (f : Placed S M κ κ') (hκ' : ∀ (v : S.V) (q : PlaceInst M), κ' v q → q.WF)
    (h : f.Composable (id κ' hκ')) : Equiv f (f.comp (id κ' hκ') h) := by
  refine ⟨Sum.inl,
    fun (o : f.F.O ⊕ Empty) => match o with
      | .inl o => o
      | .inr x => x.elim,
    fun _ => rfl, ?_, fun _ _ => Iff.rfl, fun _ _ => Iff.rfl, PMap.seq_id_same f.μ κ'⟩
  intro (o' : f.F.O ⊕ Empty)
  cases o' with
  | inl o => rfl
  | inr x => exact x.elim

/-- Associativity. -/
theorem assoc (f : Placed S M κ κ') (g : Placed S M κ' κ'') (k : Placed S M κ'' κ''')
    (h₁ : f.Composable g) (h₂ : (f.comp g h₁).Composable k)
    (h₃ : g.Composable k) (h₄ : f.Composable (g.comp k h₃)) :
    Equiv ((f.comp g h₁).comp k h₂) (f.comp (g.comp k h₃) h₄) := by
  have hFH : f.F.Seq k.F :=
    ⟨by
      intro a c v hw hc
      exact h₂.1.fresh (a := (Sum.inl a : f.F.O ⊕ g.F.O)) hw hc,
     by
      intro a c v hc hr
      exact h₂.1.forward (a := (Sum.inl a : f.F.O ⊕ g.F.O)) hc hr⟩
  refine ⟨assocFun, assocInv, assocInv_assocFun, assocFun_assocInv, ?_, ?_,
    PMap.seq_assoc_same h₁.1 h₃.1 hFH f.goes g.goes k.goes h₁.2 h₂.2⟩
  · intro (o : (f.F.O ⊕ g.F.O) ⊕ k.F.O) v
    cases o with
    | inl ab => cases ab <;> exact Iff.rfl
    | inr c => exact Iff.rfl
  · intro (o : (f.F.O ⊕ g.F.O) ⊕ k.F.O) v
    cases o with
    | inl ab => cases ab <;> exact Iff.rfl
    | inr c => exact Iff.rfl

/-- Composition respects `Equiv`. -/
theorem comp_congr {f f' : Placed S M κ κ'} {g g' : Placed S M κ' κ''}
    (hf : Equiv f f') (hg : Equiv g g') (h : f.Composable g) (h' : f'.Composable g') :
    Equiv (f.comp g h) (f'.comp g' h') := by
  obtain ⟨e, e', hl, hr, hrd, hwr, hs⟩ := hf
  obtain ⟨d, d', hl2, hr2, hrd2, hwr2, hs2⟩ := hg
  refine ⟨Sum.map e d, Sum.map e' d', ?_, ?_, ?_, ?_, ⟨?_, ?_, ?_, ?_, ?_⟩⟩
  · intro (o : f.F.O ⊕ g.F.O)
    cases o with
    | inl a => exact congrArg Sum.inl (hl a)
    | inr b => exact congrArg Sum.inr (hl2 b)
  · intro (o : f'.F.O ⊕ g'.F.O)
    cases o with
    | inl a => exact congrArg Sum.inl (hr a)
    | inr b => exact congrArg Sum.inr (hr2 b)
  · intro (o : f.F.O ⊕ g.F.O) v
    cases o with
    | inl a => exact hrd a v
    | inr b => exact hrd2 b v
  · intro (o : f.F.O ⊕ g.F.O) v
    cases o with
    | inl a => exact hwr a v
    | inr b => exact hwr2 b v
  · intro (o : f.F.O ⊕ g.F.O)
    cases o with
    | inl a => exact hs.executor a
    | inr b => exact hs2.executor b
  · intro (o : f.F.O ⊕ g.F.O)
    cases o with
    | inl a => exact hs.time a
    | inr b =>
      show (g'.μ.time (d b)).shift f'.μ.dur = (g.μ.time b).shift f.μ.dur
      rw [hs2.time b, hs.dur]
  · intro v q iv
    exact ⟨PMap.seq_stays_mono κ' h'.1 h.1 (fun v q iv => (hs.stays v q iv).mp)
        (fun v q iv => (hs2.stays v q iv).mp) hs.dur,
      PMap.seq_stays_mono κ' h.1 h'.1 (fun v q iv => (hs.stays v q iv).mpr)
        (fun v q iv => (hs2.stays v q iv).mpr) hs.dur.symm⟩
  · intro v q q' iv
    exact ⟨PMap.seq_moves_mono κ' h'.1 h.1 (fun v q q' iv => (hs.moves v q q' iv).mp)
        (fun v q q' iv => (hs2.moves v q q' iv).mp) hs.dur,
      PMap.seq_moves_mono κ' h.1 h'.1 (fun v q q' iv => (hs.moves v q q' iv).mpr)
        (fun v q q' iv => (hs2.moves v q q' iv).mpr) hs.dur.symm⟩
  · show f'.μ.dur + g'.μ.dur = f.μ.dur + g.μ.dur
    rw [hs.dur, hs2.dur]

/-! ## The functors of Corollary 6.4 -/

/-- `d` sends composition to addition. -/
theorem dur_comp (f : Placed S M κ κ') (g : Placed S M κ' κ'') (h : f.Composable g) :
    (f.comp g h).dur = f.dur + g.dur := rfl

/-- `d` sends the identity to zero. -/
theorem dur_id (κ : S.V → PlaceInst M → Prop)
    (hκ : ∀ (v : S.V) (q : PlaceInst M), κ v q → q.WF) : (id κ hκ).dur = 0 := rfl

/-- `d` is well defined on `Equiv` classes. -/
theorem Equiv.dur_eq {f f' : Placed S M κ κ'} (h : Equiv f f') : f.dur = f'.dur := by
  obtain ⟨_, _, _, _, _, _, hs⟩ := h
  exact hs.dur.symm

/-- `run = ⟦-⟧ ∘ U` on morphisms: every stay of a placed flow holds the meaning of its flow. -/
theorem run_eq (f : Placed S M κ κ') (x : f.F.InputEnv)
    {v : S.V} {q : PlaceInst M} {iv : Interval} (hst : f.μ.stays v q iv) :
    f.μ.Holds x v q iv (f.F.eval x v) :=
  (PMap.faithful f.goes.valid.law1.p1 f.goes.valid.law1.p3 x
    (f.goes.valid.law1.p3 v q iv hst)).1

/-- `run` is a functor because `⟦-⟧ ∘ U` is one: the meaning of a composite is the composite of the meanings. -/
theorem run_comp (f : Placed S M κ κ') (g : Placed S M κ' κ'') (h : f.Composable g)
    (x : (f.comp g h).F.InputEnv) (xF : f.F.InputEnv)
    (hx : ∀ (v : S.V) (hC : (f.comp g h).F.IsInput v) (hF : f.F.IsInput v), xF v hF = x v hC) :
    (f.comp g h).F.eval x = g.F.eval (Flow.chain f.F g.F xF) :=
  Flow.eval_seq h.1 x xF hx

end Placed

end Mapal
