import Mapal.Strict

/-!
  Modulo-scheduled (pipelined) periodic loops:
  overcoming Proposition 6.6's sequential iteration barrier `dur(β^n) = n · dur(β)`.

  Given a loop body `B` over signature `S` with carried links `C : CarrySpec B`
  and a single-trip map `β` with initiation interval `II > 0`, we define the
  `n`-trip unfolded flow `unfoldFlow B C n` and pipelined map `unfoldMap β C II n`.
  Under local periodic hypotheses `PeriodicOK β C II`:
  * every `n`-trip unfolding is valid (`unfold_valid`: `WF`, `Law1`, `Law4`);
  * its duration is `(n - 1) * II + β.dur` (`unfold_dur`);
  * whenever `II < β.dur` and `n ≥ 2`, it is strictly faster than sequential
    `n`-fold composition `n * β.dur` (`unfold_dur_lt_seq`).
  A concrete 2-stage pipeline on `Strict.M` (`example_speedup`) witnesses strict
  2× steady-state speedup (`dur(n) = n + 1 < 2 * n` for all `n ≥ 2`).
-/

namespace Mapal

namespace Periodic

/-- Value signature of an unfolded loop: `(trip, bodyValue)`. -/
def tripSig (S : Sig) : Sig where
  V := Nat × S.V
  bytes := fun p => S.bytes p.2
  Val := fun p => S.Val p.2

/--
A valid loop-carried linkage on a body flow `B`:
`carry vin = some vout` feeds trip `k`'s produced value `vout` into
trip `k + 1`'s input `vin`.
-/
structure CarrySpec {S : Sig} (B : Flow S) where
  carry : S.V → Option S.V
  is_input : ∀ {vin vout : S.V}, carry vin = some vout → B.IsInput vin
  is_produced : ∀ {vin vout : S.V}, carry vin = some vout → ¬ B.IsInput vout
  same_val : ∀ {vin vout : S.V}, carry vin = some vout → S.Val vout = S.Val vin
  same_bytes : ∀ {vin vout : S.V}, carry vin = some vout → S.bytes vout = S.bytes vin

/-- Operations of the `n`-trip unfolding: `(k, a)` for trip `k < n` and body op `a`. -/
abbrev TripOp {S : Sig} (B : Flow S) (n : Nat) := Fin n × B.O

/-- Reads of `(k, a)` in the `n`-trip unfolded flow. -/
def unfoldReads {S : Sig} (B : Flow S) (C : CarrySpec B) (n : Nat)
    (o : TripOp B n) (tv : (tripSig S).V) : Prop :=
  (tv.1 = o.1.val ∧ B.reads o.2 tv.2 ∧ (o.1.val = 0 ∨ C.carry tv.2 = none)) ∨
  (∃ vin : S.V, o.1.val = tv.1 + 1 ∧ B.reads o.2 vin ∧ C.carry vin = some tv.2)

/-- Writes of `(k, a)` in the `n`-trip unfolded flow. -/
def unfoldWrites {S : Sig} (B : Flow S) (n : Nat)
    (o : TripOp B n) (tv : (tripSig S).V) : Prop :=
  tv.1 = o.1.val ∧ B.writes o.2 tv.2

/-- Acyclicity of `unfoldFlow`: lexicographic on `(trip, bodyOp)`. -/
theorem unfold_acyclic {S : Sig} (B : Flow S) (C : CarrySpec B) (n : Nat) :
    WellFounded (fun (o' o : TripOp B n) =>
      ∃ tv : (tripSig S).V, unfoldWrites B n o' tv ∧ unfoldReads B C n o tv) := by
  let R : TripOp B n → TripOp B n → Prop :=
    fun o' o => ∃ tv, unfoldWrites B n o' tv ∧ unfoldReads B C n o tv
  have byTrip : ∀ m : Nat, ∀ (k : Fin n), k.val = m → ∀ a : B.O, Acc R (k, a) := by
    intro m
    refine Nat.strongRecOn (motive := fun m => ∀ (k : Fin n), k.val = m → ∀ a : B.O, Acc R (k, a)) m ?_
    intro m ihM k hk a
    refine B.acyclic.induction (C := fun a => Acc R (k, a)) a ?_
    intro a ihA
    constructor
    intro ⟨k', a'⟩ ⟨⟨t, v⟩, ⟨htw, hw⟩, hr⟩
    simp only [unfoldReads] at htw hr
    rcases hr with ⟨htr, hr, _⟩ | ⟨vin, hstep, _, _⟩
    · have ek : k' = k := Fin.ext (by omega)
      subst ek
      exact ihA a' ⟨v, hw, hr⟩
    · have hlt : k'.val < m := by omega
      exact ihM k'.val hlt k' rfl a'
  constructor
  intro ⟨k, a⟩
  exact byTrip k.val k rfl a

open Classical in
/-- Semantics of `(k, a)` in the `n`-trip unfolded flow. -/
noncomputable def unfoldPhi {S : Sig} (B : Flow S) (C : CarrySpec B) (n : Nat)
    (o : TripOp B n) (env : (tv : (tripSig S).V) → unfoldReads B C n o tv → S.Val tv.2)
    (tv : (tripSig S).V) (hw : unfoldWrites B n o tv) : S.Val tv.2 :=
  B.phi o.2 (fun v hv =>
    if hk0 : o.1.val = 0 then
      env (o.1.val, v) (Or.inl ⟨rfl, hv, Or.inl hk0⟩)
    else
      match hc : C.carry v with
      | none => env (o.1.val, v) (Or.inl ⟨rfl, hv, Or.inr hc⟩)
      | some vout =>
        C.same_val hc ▸ env (o.1.val - 1, vout)
          (Or.inr ⟨v, by omega, hv, hc⟩)) tv.2 hw.2

open Classical in
/-- The `n`-trip unfolded flow. -/
noncomputable def unfoldFlow {S : Sig} (B : Flow S) (C : CarrySpec B) (n : Nat) :
    Flow (tripSig S) where
  O := TripOp B n
  reads := unfoldReads B C n
  writes := unfoldWrites B n
  work := fun o => B.work o.2
  phi := unfoldPhi B C n
  single_writer := by
    intro ⟨k₁, a₁⟩ ⟨k₂, a₂⟩ ⟨t, v⟩ ⟨h1t, h1w⟩ ⟨h2t, h2w⟩
    dsimp only at h1t h2t
    have ek : k₁ = k₂ := Fin.ext (by omega)
    have ea : a₁ = a₂ := B.single_writer h1w h2w
    subst ek
    subst ea
    rfl
  acyclic := unfold_acyclic B C n

/-- Duration of `n` pipelined trips with initiation interval `II`. -/
def pipeDur (dur II n : Nat) : Nat :=
  if n = 0 then 0 else (n - 1) * II + dur

/--
The `n`-trip pipelined map: trip `k` runs shifted by `k * II`.
* A non-input stay of `v` in trip `k` is shifted by `k * II`.
* An unlinked input stay (`k = 0 ∨ carry v = none`) beginning at `0` extends
  back to `0` (`⟨0, iv₀.hi + k * II⟩`) so `(S1)` holds.
* A carried stay of `vout` in trip `k` ending at `II` merges with trip `k + 1`'s
  input stay of `vin` beginning at `0` (`⟨iv₁.lo + k * II, iv₂.hi + (k + 1) * II⟩`).
-/
def unfoldMap {S : Sig} {B : Flow S} {M : Machine}
    (β : PMap B M) (C : CarrySpec B) (II n : Nat) :
    PMap (unfoldFlow B C n) M where
  executor := fun o => β.executor o.2
  time := fun o => (β.time o.2).shift (o.1.val * II)
  stays := fun tv q iv =>
    tv.1 < n ∧ (
      (∃ iv₀ : Interval, β.stays tv.2 q iv₀ ∧
        B.IsInput tv.2 ∧ iv₀.lo = 0 ∧ (tv.1 = 0 ∨ C.carry tv.2 = none) ∧
        iv = ⟨0, iv₀.hi + tv.1 * II⟩) ∨
      (∃ iv₀ : Interval, β.stays tv.2 q iv₀ ∧
        ¬ (B.IsInput tv.2 ∧ iv₀.lo = 0) ∧
        (tv.1 = 0 ∨ C.carry tv.2 = none) ∧
        iv = iv₀.shift (tv.1 * II)) ∨
      (∃ (vin : S.V) (iv₁ iv₂ : Interval),
        tv.1 + 1 < n ∧ C.carry vin = some tv.2 ∧
        β.stays tv.2 q iv₁ ∧ iv₁.hi = II ∧
        β.stays vin q iv₂ ∧ iv₂.lo = 0 ∧
        iv = ⟨iv₁.lo + tv.1 * II, iv₂.hi + (tv.1 + 1) * II⟩))
  moves := fun tv q q' iv =>
    tv.1 < n ∧ (tv.1 = 0 ∨ C.carry tv.2 = none) ∧
      ∃ iv₀ : Interval, β.moves tv.2 q q' iv₀ ∧ iv = iv₀.shift (tv.1 * II)
  dur := pipeDur β.dur II n

/--
Local periodic validity conditions (`PeriodicOK β C II`):
* `ii_pos`: positive initiation interval `II > 0`;
* `body_valid`: single-trip map `β` is valid;
* `carry_ready`: every carried `(vin, vout)` stay of `vin` at `0` in `β` is met
  at the same place `q` by a stay of `vout` ending at `II`;
* `carry_at_zero`: carried inputs of `B` only stay from `0` (no extra moved stays
  of `vin` inside `β`, so the merged stay covers every read of `vin` in trip `k + 1`);
* `mod_c2`: covering ops across any trip offset `d ≥ 0` do not overlap;
* `mod_c1`: across all overlapping trips, simultaneous presence fits `M.room`.
-/
structure PeriodicOK {S : Sig} {B : Flow S} {M : Machine}
    (β : PMap B M) (C : CarrySpec B) (II : Nat) : Prop where
  ii_pos : 0 < II
  body_valid : β.Valid
  carry_ready : ∀ {vin vout : S.V} {q : PlaceInst M} {iv₂ : Interval},
    C.carry vin = some vout → β.stays vin q iv₂ → iv₂.lo = 0 →
    ∃ iv₁ : Interval, β.stays vout q iv₁ ∧ iv₁.hi = II
  carry_at_zero : ∀ {vin vout : S.V} {q : PlaceInst M} {iv : Interval},
    C.carry vin = some vout → β.stays vin q iv → iv.lo = 0
  mod_c2 : ∀ (a b : B.O) (d : Nat), M.Covers (β.executor a) (β.executor b) →
    (d = 0 → a ≠ b) → ¬ (β.time a).Overlaps ((β.time b).shift (d * II))
  mod_c1 : ∀ n : Nat, (unfoldMap β C II n).C1

private theorem mul_le_pipeDur {dur II k n : Nat} (hk : k < n) (hle : x ≤ dur) :
    x + k * II ≤ pipeDur dur II n := by
  unfold pipeDur
  have hne : n ≠ 0 := by omega
  simp only [hne, ↓reduceIte]
  have hkm : k ≤ n - 1 := by omega
  have hmul : k * II ≤ (n - 1) * II := Nat.mul_le_mul_right II hkm
  omega

private theorem unfold_wf {S : Sig} {B : Flow S} {M : Machine}
    {β : PMap B M} {C : CarrySpec B} {II n : Nat} (hok : PeriodicOK β C II) :
    (unfoldMap β C II n).WF := by
  refine ⟨?_, ?_, ?_⟩
  · intro ⟨k, a⟩
    obtain ⟨h1, h2, h3⟩ := hok.body_valid.wf.op a
    refine ⟨?_, mul_le_pipeDur k.isLt h2, h3⟩
    show ((β.time a).shift (k.val * II)).WF
    iv_omega
  · intro ⟨k, v⟩ q iv ⟨hk, hstay⟩
    rcases hstay with ⟨iv₀, hst, _, _, _, rfl⟩ | ⟨iv₀, hst, _, _, rfl⟩ |
        ⟨vin, iv₁, iv₂, hk1, _, hs₁, hh₁, hs₂, _, rfl⟩
    · obtain ⟨_, h2, h3⟩ := hok.body_valid.wf.stay v q iv₀ hst
      exact ⟨Nat.zero_le _, mul_le_pipeDur hk h2, h3⟩
    · obtain ⟨h1, h2, h3⟩ := hok.body_valid.wf.stay v q iv₀ hst
      refine ⟨?_, mul_le_pipeDur hk h2, h3⟩
      show (iv₀.shift (k * II)).WF
      iv_omega
    · obtain ⟨a1, _, a3⟩ := hok.body_valid.wf.stay v q iv₁ hs₁
      obtain ⟨_, b2, _⟩ := hok.body_valid.wf.stay vin q iv₂ hs₂
      refine ⟨?_, mul_le_pipeDur hk1 b2, a3⟩
      show iv₁.lo + k * II ≤ iv₂.hi + (k + 1) * II
      have hmul : k * II + II = (k + 1) * II := by
        rw [Nat.add_mul, Nat.one_mul]
      iv_omega
  · intro ⟨k, v⟩ q q' iv ⟨hk, _, iv₀, hm, heq⟩
    dsimp only at heq
    subst heq
    obtain ⟨h1, h2, h3⟩ := hok.body_valid.wf.move v q q' iv₀ hm
    refine ⟨?_, mul_le_pipeDur hk h2, h3⟩
    show (iv₀.shift (k * II)).WF
    iv_omega

private theorem unfold_stay_of_body {S : Sig} {B : Flow S} {M : Machine}
    {β : PMap B M} {C : CarrySpec B} {II n : Nat}
    {k : Nat} (hk : k < n) {v : S.V} (hnc : k = 0 ∨ C.carry v = none)
    {q : PlaceInst M} {iv₀ : Interval} (hst : β.stays v q iv₀) :
    ∃ iv : Interval, (unfoldMap β C II n).stays (k, v) q iv ∧
      iv.lo ≤ iv₀.lo + k * II ∧ iv.hi = iv₀.hi + k * II := by
  by_cases h : B.IsInput v ∧ iv₀.lo = 0
  · exact ⟨⟨0, iv₀.hi + k * II⟩,
      ⟨hk, Or.inl ⟨iv₀, hst, h.1, h.2, hnc, rfl⟩⟩, Nat.zero_le _, rfl⟩
  · exact ⟨iv₀.shift (k * II),
      ⟨hk, Or.inr (Or.inl ⟨iv₀, hst, h, hnc, rfl⟩)⟩, Nat.le_refl _, rfl⟩

/-- Every sourced stay of the single-trip body lifts to a sourced stay of `unfoldMap`. -/
private theorem unfold_sourced_exact {S : Sig} {B : Flow S} {M : Machine}
    {β : PMap B M} {C : CarrySpec B} {II n : Nat} (hok : PeriodicOK β C II)
    {k : Nat} (hk : k < n) {v : S.V} (hnc : k = 0 ∨ C.carry v = none)
    {q : PlaceInst M} {iv₀ : Interval} (hs : β.Sourced v q iv₀) :
    ∀ iv : Interval, (unfoldMap β C II n).stays (k, v) q iv →
      ((B.IsInput v ∧ iv₀.lo = 0 ∧ iv.lo = 0) ∨ iv.lo = iv₀.lo + k * II) →
      (unfoldMap β C II n).Sourced (k, v) q iv := by
  induction hs with
  | input hst hin hlo =>
    intro iv hU hcase
    have hinU : (unfoldFlow B C n).IsInput (k, v) := fun ⟨_, a⟩ ⟨_, hw⟩ => hin a hw
    rcases hcase with ⟨_, _, h0⟩ | hshift
    · exact .input hU hinU h0
    · rcases hU.2 with ⟨_, _, _, _, _, rfl⟩ | ⟨iv', _, hneg, _, heq⟩ | ⟨vin, _, _, _, hc, _, _, _, _, _⟩
      · exact .input hU hinU rfl
      · dsimp only at heq
        subst heq
        have : iv'.lo = 0 := by
          have h1 : iv'.lo + k * II = 0 + k * II := by
            simpa [Interval.shift, hlo] using hshift
          omega
        exact absurd ⟨hin, this⟩ hneg
      · exact absurd hin (C.is_produced hc)
  | produced hst hw hlo hreach =>
    rename_i q iv w
    intro ivU hU hcase
    rcases hcase with ⟨hin, _, _⟩ | hshift
    · exact absurd hw (hin w)
    · refine .produced (o := (⟨k, hk⟩, w)) hU ⟨rfl, hw⟩ ?_ hreach
      show ivU.lo = (β.time w).hi + k * II
      rw [hshift, hlo]
  | moved hst hm hend hs' hcov ih =>
    rename_i q iv q' iv' miv
    intro ivU hU hcase
    have hsrc' : ∃ ivU' : Interval, (unfoldMap β C II n).Sourced (k, v) q' ivU' ∧
        ivU'.Covers (miv.shift (k * II)) := by
      have hmwf := (hok.body_valid.wf.move _ _ _ _ hm).1
      by_cases hb : B.IsInput v ∧ iv'.lo = 0
      · have hst' : (unfoldMap β C II n).stays (k, v) q' ⟨0, iv'.hi + k * II⟩ :=
          ⟨hk, Or.inl ⟨iv', hs'.stay, hb.1, hb.2, hnc, rfl⟩⟩
        refine ⟨⟨0, iv'.hi + k * II⟩, ih _ hst' (Or.inl ⟨hb.1, hb.2, rfl⟩), ?_⟩
        iv_omega
      · have hst' : (unfoldMap β C II n).stays (k, v) q' (iv'.shift (k * II)) :=
          ⟨hk, Or.inr (Or.inl ⟨iv', hs'.stay, hb, hnc, rfl⟩)⟩
        refine ⟨iv'.shift (k * II), ih _ hst' (Or.inr rfl), ?_⟩
        iv_omega
    obtain ⟨ivU', hsU', hcov'⟩ := hsrc'
    rcases hcase with ⟨hin, _, h0⟩ | hshift
    · exact .input hU (fun ⟨_, a⟩ ⟨_, hw⟩ => hin a hw) h0
    · refine .moved hU ⟨hk, hnc, miv, hm, rfl⟩ ?_ hsU' hcov'
      show miv.hi + k * II = ivU.lo
      rw [hshift, hend]

private theorem unfold_p1 {S : Sig} {B : Flow S} {M : Machine}
    {β : PMap B M} {C : CarrySpec B} {II n : Nat} (hok : PeriodicOK β C II) :
    (unfoldMap β C II n).P1 := by
  intro ⟨k, a⟩ ⟨t, v⟩ hr
  rcases hr with ⟨ht, hrb, hnc⟩ | ⟨vin, hstep, hrb, hc⟩
  · subst ht
    obtain ⟨q, iv₀, hst, hreach, hcov⟩ := hok.body_valid.law1.p1 a v hrb
    obtain ⟨iv, hU, hlo, hhi⟩ := unfold_stay_of_body (II := II) k.isLt hnc hst
    refine ⟨q, iv, hU, hreach, ?_⟩
    show iv.Covers ((β.time a).shift (k.val * II))
    have hwa := (hok.body_valid.wf.op a).1
    iv_omega
  · obtain ⟨q, iv₂, hst₂, hreach, hcov⟩ := hok.body_valid.law1.p1 a vin hrb
    have hlo₂ : iv₂.lo = 0 := hok.carry_at_zero hc hst₂
    obtain ⟨iv₁, hst₁, hhi₁⟩ := hok.carry_ready hc hst₂ hlo₂
    have htlt : t + 1 < n := by omega
    have hU : (unfoldMap β C II n).stays (t, v) q ⟨iv₁.lo + t * II, iv₂.hi + (t + 1) * II⟩ :=
      ⟨by omega, Or.inr (Or.inr ⟨vin, iv₁, iv₂, htlt, hc, hst₁, hhi₁, hst₂, hlo₂, rfl⟩)⟩
    refine ⟨q, _, hU, hreach, ?_⟩
    have hwa := (hok.body_valid.wf.op a).1
    have hw₁ := (hok.body_valid.wf.stay v q iv₁ hst₁).1
    have hk_eq : k.val * II = (t + 1) * II := by rw [hstep]
    have hmul : t * II + II = (t + 1) * II := by rw [Nat.add_mul, Nat.one_mul]
    show (⟨iv₁.lo + t * II, iv₂.hi + (t + 1) * II⟩ : Interval).Covers ((β.time a).shift (k.val * II))
    rw [hk_eq]
    iv_omega

private theorem unfold_p2 {S : Sig} {B : Flow S} {M : Machine}
    {β : PMap B M} {C : CarrySpec B} {II n : Nat} (hok : PeriodicOK β C II) :
    (unfoldMap β C II n).P2 := by
  intro ⟨k, a⟩ ⟨t, v⟩ ⟨ht, hw⟩
  subst ht
  obtain ⟨q, iv₀, hst, hreach, hlo⟩ := hok.body_valid.law1.p2 a v hw
  have hni : ¬ B.IsInput v := fun hin => hin a hw
  have hnc : C.carry v = none := by
    cases hc : C.carry v with
    | none => rfl
    | some vout => exact absurd (C.is_input hc) hni
  have hU : (unfoldMap β C II n).stays (k.val, v) q (iv₀.shift (k.val * II)) :=
    ⟨k.isLt, Or.inr (Or.inl ⟨iv₀, hst, fun h => hni h.1, Or.inr hnc, rfl⟩)⟩
  refine ⟨q, iv₀.shift (k.val * II), hU, hreach, ?_⟩
  show iv₀.lo + k.val * II = (β.time a).hi + k.val * II
  rw [hlo]

private theorem unfold_p3 {S : Sig} {B : Flow S} {M : Machine}
    {β : PMap B M} {C : CarrySpec B} {II n : Nat} (hok : PeriodicOK β C II) :
    (unfoldMap β C II n).P3 := by
  intro ⟨k, v⟩ q iv ⟨hk, hstay⟩
  rcases hstay with ⟨iv₀, hst, hin, hlo, hnc, rfl⟩ | ⟨iv₀, hst, hneg, hnc, rfl⟩ |
      ⟨vin, iv₁, iv₂, hk1, hc, hs₁, hhi₁, hs₂, hlo₂, rfl⟩
  · exact .input ⟨hk, Or.inl ⟨iv₀, hst, hin, hlo, hnc, rfl⟩⟩
      (fun ⟨_, a⟩ ⟨_, hw⟩ => hin a hw) rfl
  · exact unfold_sourced_exact hok hk hnc (hok.body_valid.law1.p3 v q iv₀ hst)
      (iv₀.shift (k * II)) ⟨hk, Or.inr (Or.inl ⟨iv₀, hst, hneg, hnc, rfl⟩)⟩ (Or.inr rfl)
  · have hni : ¬ B.IsInput v := C.is_produced hc
    have hnc : C.carry v = none := by
      cases hc' : C.carry v with
      | none => rfl
      | some vout' => exact absurd (C.is_input hc') hni
    exact unfold_sourced_exact hok hk (Or.inr hnc) (hok.body_valid.law1.p3 v q iv₁ hs₁)
      ⟨iv₁.lo + k * II, iv₂.hi + (k + 1) * II⟩
      ⟨hk, Or.inr (Or.inr ⟨vin, iv₁, iv₂, hk1, hc, hs₁, hhi₁, hs₂, hlo₂, rfl⟩)⟩
      (Or.inr rfl)

private theorem unfold_c2 {S : Sig} {B : Flow S} {M : Machine}
    {β : PMap B M} {C : CarrySpec B} {II n : Nat} (hok : PeriodicOK β C II) :
    (unfoldMap β C II n).C2 := by
  intro ⟨k₁, a₁⟩ ⟨k₂, a₂⟩ hne hcov hov
  obtain ⟨t, h1, h2⟩ := hov
  by_cases hle : k₁.val ≤ k₂.val
  · let d := k₂.val - k₁.val
    have hshift : k₂.val * II = k₁.val * II + d * II := by
      have : k₂.val = k₁.val + d := by omega
      rw [this, Nat.add_mul]
    have hne0 : d = 0 → a₁ ≠ a₂ := by
      intro hd ea
      have ek : k₁ = k₂ := Fin.ext (by omega)
      subst ek; subst ea; exact hne rfl
    refine hok.mod_c2 a₁ a₂ d hcov hne0 ⟨t - k₁.val * II, ?_, ?_⟩
    · have : (β.time a₁).lo + k₁.val * II ≤ t ∧ t < (β.time a₁).hi + k₁.val * II := h1
      iv_omega
    · have : (β.time a₂).lo + k₂.val * II ≤ t ∧ t < (β.time a₂).hi + k₂.val * II := h2
      have : (β.time a₁).lo + k₁.val * II ≤ t := h1.1
      rw [hshift] at *
      iv_omega
  · let d := k₁.val - k₂.val
    have hshift : k₁.val * II = k₂.val * II + d * II := by
      have : k₁.val = k₂.val + d := by omega
      rw [this, Nat.add_mul]
    have hne0 : d = 0 → a₂ ≠ a₁ := by intro hd; omega
    refine hok.mod_c2 a₂ a₁ d hcov.symm hne0 ⟨t - k₂.val * II, ?_, ?_⟩
    · have : (β.time a₂).lo + k₂.val * II ≤ t ∧ t < (β.time a₂).hi + k₂.val * II := h2
      iv_omega
    · have : (β.time a₁).lo + k₁.val * II ≤ t ∧ t < (β.time a₁).hi + k₁.val * II := h1
      have : (β.time a₂).lo + k₂.val * II ≤ t := h2.1
      rw [hshift] at *
      iv_omega

/--
**Main periodic loop theorem**: under `PeriodicOK β C II`, every finite `n`-trip
pipelined unfolding is a valid map (Laws 1 and 4) of the `n`-trip flow.
-/
theorem unfold_valid {S : Sig} {B : Flow S} {M : Machine}
    {β : PMap B M} {C : CarrySpec B} {II : Nat} (hok : PeriodicOK β C II) (n : Nat) :
    (unfoldMap β C II n).Valid where
  wf := unfold_wf hok
  law1 :=
    ⟨unfold_p1 hok, unfold_p2 hok, unfold_p3 hok,
     fun _ _ _ _ ⟨_, _, iv₀, hm, _⟩ => hok.body_valid.law1.p4 _ _ _ iv₀ hm⟩
  law4 := ⟨hok.mod_c1 n, unfold_c2 hok⟩

/-- Duration formula for `n ≥ 1` pipelined trips. -/
theorem unfold_dur {S : Sig} {B : Flow S} {M : Machine}
    (β : PMap B M) (C : CarrySpec B) (II n : Nat) (hn : 1 ≤ n) :
    (unfoldMap β C II n).dur = (n - 1) * II + β.dur := by
  show pipeDur β.dur II n = (n - 1) * II + β.dur
  unfold pipeDur
  have hne : n ≠ 0 := by omega
  simp only [hne, ↓reduceIte]

/--
**Strict speedup over sequential iteration `β^n`**:
whenever `II < β.dur` and `n ≥ 2`, pipelining beats `n * β.dur` strictly.
-/
theorem unfold_dur_lt_seq {S : Sig} {B : Flow S} {M : Machine}
    (β : PMap B M) (C : CarrySpec B) {II n : Nat} (hfast : II < β.dur) (hn : 2 ≤ n) :
    (unfoldMap β C II n).dur < n * β.dur := by
  rw [unfold_dur β C II n (by omega)]
  have h1 : 0 < n - 1 := by omega
  have hmul : (n - 1) * II < (n - 1) * β.dur := Nat.mul_lt_mul_of_pos_left hfast h1
  have hsplit : (n - 1) * β.dur + β.dur = n * β.dur := by
    calc (n - 1) * β.dur + β.dur
        = (n - 1) * β.dur + 1 * β.dur := by rw [Nat.one_mul]
      _ = (n - 1 + 1) * β.dur := (Nat.add_mul (n - 1) 1 β.dur).symm
      _ = n * β.dur := by rw [Nat.sub_add_cancel (by omega)]
  omega

/-! ## Concrete 2-stage pipeline witness on `Strict.M` (`dur(n) = n + 1 < 2n`) -/

section Witness

inductive PipeVal where
  | sIn | sOut | mid | yOut
  deriving DecidableEq

abbrev PipeSig : Sig := ⟨PipeVal, fun _ => 1, fun _ => Nat⟩

/-- 2-stage body: stage 0 (`false`) on core 0 reads `sIn`, writes `sOut` and `mid`;
    stage 1 (`true`) on core 1 reads `mid`, writes `yOut`. -/
def pipeBody : Flow PipeSig where
  O := Bool
  reads := fun o v => match o, v with
    | false, .sIn => True
    | true, .mid => True
    | _, _ => False
  writes := fun o v => match o, v with
    | false, .sOut => True
    | false, .mid => True
    | true, .yOut => True
    | _, _ => False
  work := fun _ => 1
  phi := fun _ _ _ _ => 0
  single_writer := by
    intro o o' v h1 h2
    cases o <;> cases o' <;> cases v <;> simp at h1 h2 <;> rfl
  acyclic := by
    constructor
    intro a
    cases a with
    | false =>
      constructor
      intro b ⟨v, hw, hr⟩
      cases b <;> cases v <;> simp at hw hr
    | true =>
      constructor
      intro b ⟨v, hw, hr⟩
      cases b with
      | true => cases v <;> simp at hw hr
      | false =>
        constructor
        intro c ⟨v', hw', hr'⟩
        cases c <;> cases v' <;> simp at hw' hr'

def pipeCarry : CarrySpec pipeBody where
  carry := fun v => match v with
    | .sIn => some .sOut
    | _ => none
  is_input := by
    intro vin vout hc o hw
    cases vin <;> simp at hc
    cases o <;> exact hw
  is_produced := by
    intro vin vout hc hin
    cases vin <;> simp at hc
    subst hc
    exact hin false trivial
  same_val := fun _ => rfl
  same_bytes := fun _ => rfl

/-- Single-trip map: stage 0 on `c0` over `[0, 1)`, stage 1 on `c1` over `[1, 2)`, `dur = 2`. -/
def pipeBeta : PMap pipeBody Strict.M where
  executor := fun o => match o with | true => Strict.c1 | false => Strict.c0
  time := fun o => match o with | true => ⟨1, 2⟩ | false => ⟨0, 1⟩
  stays := fun v q iv => q = Strict.q0 ∧ match v with
    | .sIn => iv = ⟨0, 1⟩
    | .sOut => iv = ⟨1, 1⟩
    | .mid => iv = ⟨1, 2⟩
    | .yOut => iv = ⟨2, 2⟩
  moves := fun _ _ _ _ => False
  dur := 2

theorem pipeBeta_valid : pipeBeta.Valid := by
  refine ⟨⟨?_, ?_, fun _ _ _ _ hm => hm.elim⟩, ⟨?_, ?_, ?_, fun _ _ _ _ hm => hm.elim⟩, ⟨?_, ?_⟩⟩
  · intro o
    cases o
    · exact ⟨by simp [pipeBeta]; iv_omega, by decide, Strict.c0_wf⟩
    · exact ⟨by simp [pipeBeta]; iv_omega, by decide, Strict.c1_wf⟩
  · intro v q iv ⟨hq, hv⟩
    subst hq
    cases v <;> subst hv <;> exact ⟨by iv_omega, by decide, Strict.q0_wf⟩
  · intro o v hr
    cases o <;> cases v <;> simp [pipeBody] at hr
    · exact ⟨Strict.q0, ⟨0, 1⟩, ⟨rfl, rfl⟩, Strict.reach0, by simp [pipeBeta]; iv_omega⟩
    · exact ⟨Strict.q0, ⟨1, 2⟩, ⟨rfl, rfl⟩, Strict.reach1, by simp [pipeBeta]; iv_omega⟩
  · intro o v hw
    cases o <;> cases v <;> simp [pipeBody] at hw
    · exact ⟨Strict.q0, ⟨1, 1⟩, ⟨rfl, rfl⟩, Strict.reach0, rfl⟩
    · exact ⟨Strict.q0, ⟨1, 2⟩, ⟨rfl, rfl⟩, Strict.reach0, rfl⟩
    · exact ⟨Strict.q0, ⟨2, 2⟩, ⟨rfl, rfl⟩, Strict.reach1, rfl⟩
  · intro v q iv ⟨hq, hv⟩
    subst hq
    cases v <;> subst hv
    · exact .input ⟨rfl, rfl⟩ (fun o hw => by cases o <;> exact hw) rfl
    · exact .produced (o := false) ⟨rfl, rfl⟩ trivial rfl Strict.reach0
    · exact .produced (o := false) ⟨rfl, rfl⟩ trivial rfl Strict.reach0
    · exact .produced (o := true) ⟨rfl, rfl⟩ trivial rfl Strict.reach1
  · intro t q vs hnd hp
    -- At any instant `t`, only `sIn` (`t = 0`) or `mid` (`t = 1`) is present (at most 1 byte ≤ 3).
    have hsub : ∀ v : PipeVal, v ∈ vs → (t = 0 ∧ v = .sIn) ∨ (t = 1 ∧ v = .mid) := by
      intro v hv
      obtain ⟨iv, ⟨_, hst⟩, hc⟩ := hp v hv
      cases v <;> subst hst <;> simp only [Interval.CoversInstant] at hc
      · exact Or.inl ⟨by omega, rfl⟩
      · omega
      · exact Or.inr ⟨by omega, rfl⟩
      · omega
    have hlen : vs.length ≤ 1 := by
      cases vs with
      | nil => exact Nat.zero_le _
      | cons a l =>
        cases l with
        | nil => exact Nat.le_refl 1
        | cons b tl =>
          exfalso
          have ha := hsub a (by simp)
          have hb := hsub b (by simp)
          have hne : a ≠ b := by
            intro e
            subst e
            exact (List.nodup_cons.mp hnd).1 (by simp)
          rcases ha with ⟨ht, rfl⟩ | ⟨ht, rfl⟩ <;> rcases hb with ⟨ht', rfl⟩ | ⟨ht', rfl⟩
          · exact hne rfl
          · omega
          · omega
          · exact hne rfl
    have hsum : ∀ l : List PipeSig.V, (l.map PipeSig.bytes).sum = l.length := by
      intro l
      induction l with
      | nil => rfl
      | cons _ tl ih =>
        show 1 + (tl.map PipeSig.bytes).sum = tl.length + 1
        omega
    rw [hsum vs]
    show vs.length ≤ 3
    omega
  · intro a b hne hcov hov
    cases a <;> cases b
    · exact hne rfl
    · exact Strict.not_cov hcov
    · exact Strict.not_cov hcov.symm
    · exact hne rfl

/-- At any tick `t` in the `n`-trip pipelined schedule (`II = 1`), at most 2 values
    are live at `q0` simultaneously (`(t, sIn)`/`(t-1, sOut)` and `(t-1, mid)`),
    well within `M.room q0 = 3`. -/
theorem pipeBeta_periodic_ok : PeriodicOK pipeBeta pipeCarry 1 where
  ii_pos := by decide
  body_valid := pipeBeta_valid
  carry_ready := by
    intro vin vout q iv₂ hc ⟨hq, hst⟩ _
    cases vin <;> simp [pipeCarry] at hc
    subst hc; subst hq
    exact ⟨⟨1, 1⟩, ⟨rfl, rfl⟩, rfl⟩
  carry_at_zero := by
    intro vin vout q iv hc ⟨_, hst⟩
    cases vin <;> simp [pipeCarry] at hc
    subst hst; rfl
  mod_c2 := by
    intro a b d hcov hne0 hov
    cases a <;> cases b
    · by_cases hd : d = 0
      · exact hne0 hd rfl
      · obtain ⟨t, h1, h2⟩ := hov
        simp only [pipeBeta, Interval.CoversInstant, Interval.shift] at h1 h2
        omega
    · exact Strict.not_cov hcov
    · exact Strict.not_cov hcov.symm
    · by_cases hd : d = 0
      · exact hne0 hd rfl
      · obtain ⟨t, h1, h2⟩ := hov
        simp only [pipeBeta, Interval.CoversInstant, Interval.shift] at h1 h2
        omega
  mod_c1 := by
    intro n t q vs hnd hp
    -- Every value present at tick `t` must be one of at most 2 concrete pairs:
    -- either `(0, sIn)` (if `t = 0`), `(t - 1, sOut)` (if `t ≥ 1`), or `(t - 1, mid)` (if `t ≥ 1`).
    have hmem : ∀ tv : (tripSig PipeSig).V, tv ∈ vs →
        tv = (0, PipeVal.sIn) ∨ tv = (t - 1, PipeVal.sOut) ∨ tv = (t - 1, PipeVal.mid) := by
      intro ⟨k, v⟩ hv
      obtain ⟨iv, ⟨_, hst⟩, hc⟩ := hp (k, v) hv
      rcases hst with ⟨iv₀, ⟨_, h0⟩, hin, _, hnc, rfl⟩ |
          ⟨iv₀, ⟨_, h0⟩, hneg, _, rfl⟩ |
          ⟨vin, iv₁, iv₂, _, hcar, ⟨_, h1⟩, _, ⟨_, h2⟩, _, rfl⟩
      · cases v <;> subst h0
        · rcases hnc with rfl | hc'
          · simp only [Interval.CoversInstant] at hc
            exact Or.inl rfl
          · simp [pipeCarry] at hc'
        · exact absurd trivial (hin false)
        · exact absurd trivial (hin false)
        · exact absurd trivial (hin true)
      · cases v <;> subst h0 <;> simp only [Interval.CoversInstant, Interval.shift] at hc
        · exact absurd ⟨fun o hw => by cases o <;> exact hw, rfl⟩ hneg
        · omega
        · have hk : k = t - 1 := by omega
          subst hk; exact Or.inr (Or.inr rfl)
        · omega
      · cases vin <;> simp [pipeCarry] at hcar
        subst hcar; subst h1; subst h2
        simp only [Interval.CoversInstant] at hc
        have hk : k = t - 1 := by omega
        subst hk; exact Or.inr (Or.inl rfl)
    -- Every element of a nodup list lying in a 3-element set has length ≤ 3!
    have hsub3 : ∀ (l : List (Nat × PipeVal)) (a b c : Nat × PipeVal),
        l.Nodup → (∀ x, x ∈ l → x = a ∨ x = b ∨ x = c) → l.length ≤ 3 := by
      intro l a b c
      have hcount : ∀ (xs : List (Nat × PipeVal)) (S : List (Nat × PipeVal)),
          xs.Nodup → (∀ x, x ∈ xs → x ∈ S) → xs.length ≤ S.length := by
        intro xs
        induction xs with
        | nil => intro _ _ _; exact Nat.zero_le _
        | cons x tl ih =>
          intro S hnd' hsub'
          have hmemx : x ∈ S := hsub' x (by simp)
          have ⟨hnot, hnd_tl⟩ := List.nodup_cons.mp hnd'
          let pred : Nat × PipeVal → Bool := fun y => decide (y ≠ x)
          let S' := S.filter pred
          have hsub_tl : ∀ z, z ∈ tl → z ∈ S' := by
            intro z hz
            have hzx : z ≠ x := fun e => hnot (e ▸ hz)
            exact List.mem_filter.mpr ⟨hsub' z (by simp [hz]), decide_eq_true hzx⟩
          have hltS : S'.length < S.length := by
            have hlen_lt : ∀ (ys : List (Nat × PipeVal)), x ∈ ys →
                (ys.filter pred).length < ys.length := by
              intro ys
              induction ys with
              | nil => intro h; cases h
              | cons y yr ihy =>
                intro h
                rcases List.mem_cons.mp h with rfl | hyr
                · have hfp : pred x = false := by simp [pred]
                  simp only [List.filter_cons, hfp, Bool.false_eq_true, ↓reduceIte, List.length_cons]
                  have hle := List.length_filter_le pred yr
                  omega
                · simp only [List.filter_cons, List.length_cons]
                  by_cases hyx : y = x
                  · subst hyx
                    have hfp : pred y = false := by simp [pred]
                    simp only [hfp, Bool.false_eq_true, ↓reduceIte]
                    have hle := List.length_filter_le pred yr
                    omega
                  · have hfp : pred y = true := decide_eq_true hyx
                    simp only [hfp, ↓reduceIte, List.length_cons]
                    have hrec := ihy hyr
                    omega
            exact hlen_lt S hmemx
          have hrec := ih S' hnd_tl hsub_tl
          simp only [List.length_cons]
          omega
      intro hnd' hmem'
      refine hcount l [a, b, c] hnd' (fun x hx => ?_)
      rcases hmem' x hx with rfl | rfl | rfl <;> simp
    have hlen : vs.length ≤ 3 := hsub3 vs (0, .sIn) (t - 1, .sOut) (t - 1, .mid) hnd hmem
    have hsum : ∀ l : List (tripSig PipeSig).V, (l.map (tripSig PipeSig).bytes).sum = l.length := by
      intro l
      induction l with
      | nil => rfl
      | cons _ tl ih =>
        show 1 + (tl.map (tripSig PipeSig).bytes).sum = tl.length + 1
        omega
    rw [hsum vs]
    show vs.length ≤ 3
    exact hlen

/-- Concrete witness: `n` pipelined trips are valid and strictly faster than `n * 2` for all `n ≥ 2`. -/
theorem example_speedup (n : Nat) (hn : 2 ≤ n) :
    (unfoldMap pipeBeta pipeCarry 1 n).Valid ∧
    (unfoldMap pipeBeta pipeCarry 1 n).dur = n + 1 ∧
    (unfoldMap pipeBeta pipeCarry 1 n).dur < n * pipeBeta.dur := by
  refine ⟨unfold_valid pipeBeta_periodic_ok n, ?_, unfold_dur_lt_seq pipeBeta pipeCarry (by decide) hn⟩
  rw [unfold_dur pipeBeta pipeCarry 1 n (by omega)]
  show (n - 1) * 1 + 2 = n + 1
  omega

end Witness

end Periodic

end Mapal
