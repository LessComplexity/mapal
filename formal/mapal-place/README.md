# Mapal placement: machine-checked proofs

Lean 4.36.0, core only (no Mathlib). Build with `lake build`;
`lake env lean Check.lean` prints the axioms each main theorem depends on.
Nothing uses `sorry`; the only axioms are Lean's standard `propext`,
`Classical.choice` and `Quot.sound`.

Source: "Compilation as a map of the category IR onto a machine graph",
technical note of 5 December 2026.

## What is proved

| Note | Lean name | File |
|---|---|---|
| (F2) follows from (F3) | `Flow.reads_not_writes` | Basic |
| Lemma 2.2, existence | `Flow.eval_isEval` | Faithful |
| Lemma 2.2, uniqueness | `Flow.eval_unique` | Faithful |
| Section 2.2, `⟦G ∘ F⟧ = ⟦G⟧ ∘ ⟦F⟧` | `Flow.eval_seq` | Category |
| Section 2.2, the free claim: what holds instead | `OFlow.toFlow`, `Collapse.same_eval`, `Flow.rename_eval`, `PMap.rename_valid` | Interface |
| Lemma 3.3 | `Machine.not_reaches_of_not_covers` | Basic |
| Lemma 4.5 | `PMap.stay_after_producer`, `PMap.reader_after_producer` | Faithful |
| Theorem 5.2 | `PMap.faithful`, `PMap.reads_faithful`, `PMap.Holds.eq_eval` | Faithful |
| Corollary 5.3 | `PMap.run_eq_eval` | Faithful |
| Definition 2.3, composite is a flow | `Flow.seq`, `Flow.seq_acyclic` | Compose |
| Theorem 6.3, validity and boundary | `PMap.seq_goes` | Compose |
| Theorem 6.3, durations add | `PMap.seq_dur` | Compose |
| Theorem 6.3, identity map | `PMap.idMap_goes`, `PMap.id_seq_same`, `PMap.seq_id_same` | Category |
| Theorem 6.3, associativity | `PMap.seq_assoc_same` | Category |
| Corollary 6.4 | `Placed`, `Placed.comp`, `Placed.id`, `Placed.id_comp`, `Placed.comp_id`, `Placed.assoc`, `Placed.comp_congr`, `Placed.dur_comp`, `Placed.run_eq`, `Placed.run_comp` | Placed |
| Proposition 6.5 | `PMap.restrict_valid` | Compose |
| Proposition 6.6, inequality | `PMap.seq_goes`, `PMap.seq_dur`, `PMap.seq_respectsClock` | Compose, Strict |
| Proposition 6.6, strictness | `Strict.strict` | Strict |
| Theorem 7.2 | `PMap.naturality` | Faithful |
| Remark 7.3 | `PMap.cocone`, `PMap.fuse_cocone`, `Flow.restrict_eval`, `Flow.preimage_depClosed`, `Flow.fuse_monotone` | Cocone |
| Proposition 7.5, fused flow means the same | `Flow.fuse_eval` | Fusion |
| Proposition 7.5 | `PMap.fuse_valid` | Fusion |
| Proposition 8.1, one step | `PMap.advance_valid` | Tight |
| Proposition 8.1 | `PMap.tightening`, `PMap.tight_same_dur` | Tight |
| Corollary 8.2 | `PMap.share_time`, `PMap.tight_starts_at_zero` | Tight |
| Definitions are satisfiable | `Example.valid`, `Example.tight`, `Example.goes`, `Example.result_held` | Example |

## The claim that `Fl` is the free gs-monoidal category (Section 2.2)

False as the note defines flows. True after three changes to the definitions,
none of which touches the placement theory.

**Why it is false.** A gs-monoidal category has a copy `X → X ⊗ X` on every
object, and in the free one a generator composed with a copy is a new
morphism, different from every generator. Take `mul : A ⊗ A → A`. Then
`mul ∘ copy : A → A` (squaring) must exist and must differ from a unary
generator `sq`. In the note:

1. An operation reads a *set* `R(o)`, so no operation reads one value at two
   argument positions. The flow for `mul ∘ copy` is one operation reading
   `{x}`, which is the flow for `sq`. `Collapse.same_eval` proves the two
   coincide after the order of operands is forgotten.
2. Results are a chosen family `Y ⊆ V_F` of named values, and morphisms are
   taken up to renaming of the values *outside* `X` and `Y`. Read as a subset,
   the copy `X → X ⊗ X` is not a morphism at all: its two results would be two
   names for one value.
3. For the same reason `X ⊗ X` is not defined on named interfaces without
   renaming one copy apart, so the product is partial.

**What is true.** With operands an ordered family (repetition allowed),
interfaces positional (inputs injective, results arbitrary) and morphisms
taken up to isomorphism of all values, flows are exactly acyclic, left
monogamous hypergraph cospans: (F1) and "inputs are the unwritten values" are
left monogamy, (F3) is acyclicity. Those are the morphisms of the free
gs-monoidal category on the signature of operation symbols (Corradini and
Gadducci 1999 for one result per operation; Fritz and Liang 2023 in general).
That theorem is cited, not formalized here.

**What is proved here instead.**

* `OFlow.toFlow`: ordered flows erase to the flows of the note with the same
  evaluation. A map only needs the set of values read, so every theorem in
  this development applies to ordered flows through the erasure.
* `Flow.rename_eval`: copying at an interface is renaming that merges inputs,
  and evaluation commutes with it.
* `PMap.rename_valid`: a valid map stays valid under such a renaming, and the
  merged value takes its room once. The converse fails: splitting one value
  into two named values doubles its room. So aliased parameters must be merged
  in the flow before it is placed, not modelled as two values.

**What it means in practice.**

* Nothing in Sections 3 to 8 uses the claim. No proof here does.
* Free gs-monoidal, and not cartesian, is the right target: copy and discard
  are not natural, so sharing a computation and repeating it are different
  flows, and so are computing a value and never computing it. Common
  subexpression elimination and dead code elimination are therefore rewrites
  that change cost, not identities of the IR. They are sound exactly for
  operations that are deterministic (commute with copy) and total (commute
  with discard). This is also why work is well defined on flows.
* The repaired claim gives an equality test for IR graphs (isomorphism of
  hypergraphs with ordered ports) and a unique extension of any assignment on
  operation symbols to all flows, in any gs-monoidal category. Partial,
  nondeterministic and probabilistic semantics are gs-monoidal and not
  cartesian, so they are covered without tokens. Ordered effects such as
  state are not: independent operations commute in every gs-monoidal
  category, so the tokens of Section 2.1 are still what orders them.

## What is not proved

* That the repaired `Fl` is the free gs-monoidal category. This is a theorem
  of the literature; formalizing it needs a library of monoidal categories.
* A category on the nose for Corollary 6.4. `Placed` composes only pairs that
  are already apart and satisfies the laws up to renaming of operations. A
  strict category needs flows up to renaming of values, with a supply of
  fresh values to rename apart.
* Section 9, which claims nothing beyond applying the earlier results
  pointwise.

## Where the Lean differs from the note

1. Values live in one shared signature (`Sig`). Composition of flows is then
   "the operations of both" under `Flow.Seq`, instead of a disjoint union with
   the interface identified. Interfaces are not objects here.
2. (F3) is well-foundedness of precedence. No finiteness of values or
   operations is assumed, except in `tightening`.
3. The stays and moves of a map are relations, not finite lists.
4. (C1) counts bytes once per value present, not once per stay.
5. In the composite map every stay of the first map ending at its duration at a
   pair of the middle configuration is merged with every stay of the second
   beginning at 0 there. The note says "the stay"; nothing makes it unique.
6. `PMap.WF` states what the note leaves implicit: intervals have `lo ≤ hi`,
   instances exist, nothing ends after the duration.
7. The fused operation keeps the identity of `b`; the fused flow removes `a`.
   The value `u` stays in the signature, unwritten and unread.
8. Remark 7.3 is stated for any two dependence-closed parts that keep a value
   on which the flows agree. The note asks for a definition of rewrite on
   open sub-flows; this is the one used.

## What the proofs showed about the note

* (B3) is implied by Definition 4.1 (the duration bounds every stay), so it is
  not a field of `PMap.Goes` and Theorem 6.3 does not use it separately.
* Theorem 5.2 splits. "Whatever a stay holds is `⟦F⟧(x)`" (`Holds.eq_eval`)
  uses no law at all. "Every sourced stay holds something" uses (P1) and (P3)
  only. (P2), (P4), Law 4 and Law 5 are unused.
* Theorem 7.2 and Remark 7.3 use no law of either map and hold across two
  different machine graphs: they say only that data depends on meaning.
* Lemma 4.5 needs move intervals with `lo ≤ hi`.
* Corollary 8.2 does not need the two operations to be independent.
* Theorem 6.3 needs the first configuration to hold no value the second flow
  writes, and the middle configuration to hold only inputs of the second flow.
  Both are implicit in the note's typing.
* The identity laws hold for arbitrary maps. Associativity does not: the proof
  needs the three maps to be valid and to go between the configurations. When
  the middle map has duration zero, the two bracketings of raw maps can merge
  different stays.
* Proposition 7.5 gives a valid map, but the fused operation runs from the
  start of `a` to the end of `b`, including any idle gap between them. Its
  length is therefore not `work a + work b` in general, so the fused map need
  not respect a clock even when the original does.
* The free claim, the missing strict category and aliasing are one gap: the
  note's values are named, and all three need flows up to renaming.
