# Mojo gap fixes 1–5

## Why

`benches/results/evidence/local-rtx-5080/mojo-gaps.md` traced every loss against Mojo / MAX to a stage of Mapal's
pipeline. The user asked for fixes 1–5, each measured on the way.

## What changes (one step after another, each measured before the next)

1. **Window tiles** — a mapal-ir fact for an operand's distinct footprint (overlapping axes, radix batches); pricing
   reads it; a register-blocked GPU window kernel (own rung, OFF arm); work placed before a clock read stays before it.
2. **Fill along k** — under-filled sites split along their fold axis with the fold's combine: GEMV k-groups + an smem
   tree, split-KV for one-query-row attention, row slices with a tile member; the row-split gate becomes a price.
3. **Host issue** — launch issue time priced wherever launches are decided (slices, row-split, horizontal, units).
4. **CPU matmul** — partition along the reused operand's axis, per-lane packs, pack dependencies from `access_plan`,
   topology properties + pinning, k-blocking from a bandwidth property, the register tile from the register file.
5. **CPU index / layout** — unsigned div / rem where bounds prove ≥ 0, move sites as panel-digit loop nests, slot
   alignment to cache lines, SSA tile accumulators, lane-split order-free whole folds.

## Evidence per step

Intents first; property test over generated programs; ON / OFF A/B on the changed programs (Mapal 30 runs, value gates,
95 % interval + Mann–Whitney); intent vs realized PTX / SASS / asm; the step's rows against their Mojo legs re-timed in the
same session; the suite safety net; the full workspace tests; an adversarial review. End check: the whole GPU + CPU Mojo
round again.
