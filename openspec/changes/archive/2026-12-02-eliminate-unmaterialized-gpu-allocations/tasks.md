## 1. Establish the evidence boundary

- [x] 1.1 Preserve frozen LLVM, source fixtures, interpreter oracles and unchanged-source receipts; distinguish missing emitted edges, refuted concerns and untested GPU consequences in the evidence report.
- [x] 1.2 Finish and preserve the five-profile frozen baseline and independent confirmations, including validation and instance cleanup, before changing source or binaries.
- [x] 1.3 Run the unmodified materialized-raw and cross-chain member fixtures and their controls on a GPU without tracing or inserted clocks; preserve outputs, exit statuses and binary/source hashes.
- [x] 1.4 Establish the producer-to-consumer ordering guarantee for each proposed correction using generated code and runtime/API semantics; record any observed GPU failures separately. Keep unresolved or refuted cases out of the fix.

Tasks 1.3–1.4 and 2.1–2.3 are integrated in S58. The S57 candidate evidence
preserves four old-code regression failures, two passing controls, 50 focused checks,
14 unchanged device LLVM units and runtime/API proof. S58 adds 200 ordinary frozen and
200 corrected GPU processes, independently checked after retrieval, and the shared
required-clang workspace (1,188 passed / 0 failed / 1 ignored). Both GPU revisions pass;
no observed race failure or speedup is claimed. Task 3.2 covers this ordering correction,
not future allocation elimination. See `docs/performance/gpu/memory/ordering-and-allocation-development.md`.

## 2. Preserve dependencies and eliminate proved dead storage

- [x] 2.1 Add focused regressions that fail the old emission for proved missing member dependencies, covering host readback, a different-chain tile consumer and unchanged same-stream/row-fold controls.
- [x] 2.2 Reuse the existing grouped-writer relation where the evidence requires it; check launch selection, feeder events and element readback, including canonical aliases and conservative unknown ownership.
- [x] 2.3 Resolve any proved unordered legacy-consumer case through an explicit existing completion mechanism or conservative eligibility fallback; retain the arena guard and existing loop/guard boundaries.
- [x] 2.4 After the completion obligations pass, omit raw chain-prologue allocations only when the selected group does not store the raw output; preserve live member allocation positions and runtime ownership.
- [x] 2.5 Verify generated pointer, allocation/free and ordering changes across independent, diamond, MLP2, twin and single-chain controls for Exact and Contract modes. Include stored raw fanout and host observation.

S58 prepares tasks 2.4–2.5 in an isolated snapshot of `3a0d435`: a three-line
`store_out` skip, old-code failing regression, 51 focused and 59 backend-library passes,
28 unchanged device LLVM units and surviving-host-body equivalence after removing only
proved unread allocations. Root independently rehashed the packet. At S58 these tasks
remained unchecked pending independent review and the candidate's own no-clock GPU gate
after incidental free-time waits disappear. The shared allocator is unchanged;
no speedup or runtime allocation count is inferred from static call/byte differences.

S61 independently verifies the candidate's own 640 ordinary processes and 28 separate
runtime allocation-counter processes, then integrates the unchanged reviewed patch.
Actual counts/bytes match predictions and live-storage controls remain unchanged.
Required-clang workspace: 1,187 passes, three native hardware-detection failures and one
ignored in the restricted environment; all 59 backend library tests pass with host access,
including those three. Thus 1,190 tests pass across the two runs. Task 3.3 remains open:
the no-clock correctness and synchronizing counter phases do not admit latency claims.

## 3. Validate correctness and measure the change

- [x] 3.1 Run focused regressions and the required-clang workspace suite; retain failure output and final results.
- [x] 3.2 Run ordinary GPU value/trap checks for affected stream placements and unchanged controls, including the adversarial no-clock fixtures; inspect emitted device code and dependency evidence for the actual launched binaries.
- [x] 3.3 Compare the same forced-stream realization before/after on affected hardware and representative sizes, with iteration and process-wall timing, allocation counts and static requested-live-byte accounting. Report losses and unchanged cases without attributing combined policy effects to this change.

S62 measures 3.3 on RTX 3090, RTX 4090, H100 (PCIe and SXM) and RTX 5090, two sessions each:
before/after the elimination under forced streams, identical PTX, iteration clock and a request
clock with allocation and free inside. Affected cells stable+ on 12/7/5/11 of 14 (iteration) and
9/3/9/11 of 14 (request), stable− on none; controls unchanged. Under shipped policy (streams OFF)
the emitted text is unchanged and the arena still reserves the omitted bytes. See
`docs/performance/gpu/memory/allocation-latency.md` and
`benches/results/gpu/s62/runtime-measurements/` (`digest.md`, `cells.md`).

## 4. Reconcile and hand off

- [ ] 4.1 Update the implementation map, architecture/status and performance evidence with concrete symbols and artifacts; close the applicable FRAMEWORK §4.5 proof duties or explicitly record any remaining open question.
- [ ] 4.2 Independently review the final diff and evidence, run strict OpenSpec validation and supercharge drift, and archive only completed work.
- [ ] 4.3 Preserve reproducible artifacts and GPU cleanup receipts, commit the completed changes locally, and write an immutable session handoff with exact continuation commands and remaining measured gaps.

## Archived as superseded (2026-12-02, the user's decision)

Closed without finishing tasks 4.1 4.2 4.3 . Later rounds took over this ground: the gapfix and tensor-core rounds, the
honest-results round (2026-11-28) and the Mojo comparison and gap fixes (2026-11-29/30, `docs/sessions/2026-11-30-mojo-gap-fixes.md`).
The open tasks above stay unticked, as the record of what this change left undone.
