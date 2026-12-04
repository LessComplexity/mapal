## 1. Preserve scope and establish realizations

- [x] 1.1 Inspect existing shape, reference, retention and composition paths; preserve readiness notes and the two official model configurations with revision/hash receipts.
- [x] 1.2 Generate separate 16K/rectangular temporary fixtures and use frozen tools to record exact source/LLVM/PTX/grid/entry bindings, actual arithmetic routes and requested buffer footprints; verify baseline source/tool hashes remain unchanged.
- [x] 1.3 Finish the frozen five-profile and independent-confirmation gates before changing repository benchmark source; retain their results and cleanup receipts separately.

## 2. Large primitive measurements

- [x] 2.1 Reuse the existing rectangular tile harness with a shape-keyed supplemental runner/report and capacity checks; verify a small rectangular control plus failure/status handling without changing numeric gates.
- [ ] 2.2 Run 16K square and verified projection dimensions on available representative GPU architectures, retaining sampled value gates, all library legs, resources, nulls, raw repetitions and physical-machine provenance; report every failure/loss.
- [x] 2.3 Publish independently checked shape/face tables and memory evidence, explicitly separating cold-L2 kernel timing from whole-program or production-LLM claims.

## 3. Composed programs and matched references

- [ ] 3.1 Implement one shared shape/seed/scaling/reset contract and generators for matrix residual MLP and bounded recurrent decode-plus-MLP; verify full small-state and intermediate checkpoints with Exact/Contract oracles.
- [ ] 3.2 Inspect selected and full-recompute Mapal emissions, disabling both retention paths for the latter; record actual retention/fusion/allocation/copy behavior and every fallback before attributing gains.
- [ ] 3.3 Implement matched naive and explicitly incremental handwritten CUDA/library references; verify all small outputs/checkpoints and declare the large-case numeric gate before timing.
- [ ] 3.4 Add PyTorch eager and compiled full-recompute/incremental references with pinned runtime precision and reported graph scope/mode; validate outputs and expose unsupported compilation or eager fallback explicitly.
- [ ] 3.5 Verify matched cold/warm/device timing and reset boundaries, process statuses, allocation/transfer counts and allocated/reserved-memory reporting; preserve meaningful negative controls for incomplete output and asynchronous timing.
- [x] 3.6 Compare competitive shape-appropriate CUTLASS configurations and supported cuBLASLt fused epilogues on the same workload, storage precision and declared numerical budget; keep ordered-bit guarantees distinct, account for tuning/compilation separately, and compare whole-program fusion as well as individual kernels.

S58 supplies partial matrix-only evidence for 3.1–3.4: Mapal, handwritten naive CUDA,
cuBLAS and PyTorch eager pass the prepared small case. A later PyTorch 2.13.0/cu130
Inductor fullgraph run also passes after explicit Python development headers are
installed; 1,024 checkpoint and 128 final values independently recheck against both
frozen numerical budgets. Recurrent/incremental and matched timing duties remain open,
so these tasks are not marked complete from the small matrix result.

S60 adds reviewed preparation for M128/d256/h512 and M128/d1024/h2048 residual MLPs:
matched synchronized resident-work clocks, separate checkpoint/final-only graphs,
componentwise full-width numerical oracles, raw PyTorch checker export, explicit
allocator scope and independent readers. All GPU executions remain pending budget
approval. This matrix-only preparation does not close the recurrent/incremental,
retention, allocation/transfer or graph-mode duties in 3.1–3.5.

S61's first hardware attempt independently passes all five tiny gates and1,536 M128/d256
Mapal checkpoint values, then fails the wrapper's stdout framing before any timing arm.
Real pipe replay reproduces that failure; immutable v4 adds only a flush before the request
and its manifest entry. All kernel/gate/clock files remain unchanged. No timing row is
admitted from that attempt. The repaired two-size comparison separately admits all ten matrix-only rows.
Mapal loses to cuBLAS at both sizes (1.35–1.47× time) and beats the restricted PyTorch
arms; input-reset cache state differs, CUDA graphs are disabled, and source arena requests
are distinct from allocator peaks. Four actual Mapal images are admitted separately.
Recurrence/incremental, causal retention/allocation, graph-enabled and competitive fused
library duties remain open; the ten rows do not close tasks3.1–3.5 or4.1.

## 4. Measure composition and reconcile

- [ ] 4.1 Run matrix and recurrent compositions at the admitted sizes with all matched implementations; retain ordinary timings, separate profiling, intermediate value evidence and rental cleanup receipts.
- [ ] 4.2 Independently check published ratios and mechanism claims against raw results and emitted/runtime artifacts; report losses, first-pass effects, precision limits and unmeasured behavior.
- [ ] 4.3 Reconcile implementation/architecture/status and the FRAMEWORK §4.5 review, run strict validation and drift, preserve artifacts and archive only completed work with an immutable session handoff.

The evidence-organization portion of4.3 now uses descriptive topic/experiment directories.
All2,802 relocated raw files retain their hashes,372 report links resolve, and the real
baseline generator is output-equivalent after resolving its helper relative to the script.
Historical session logs remain immutable; benches/results/path-map.json resolves old paths.
The remaining experiment/reconciliation duties keep4.3 open.

The competitive primitive portion of3.6 now admits eight held-out processes /24arm rows
on RTX5090. Twelve CUTLASS configurations were attempted; six compiled and passed all
gates. Selected16×64×16 improves the default2.32–2.34× and beats the frozen Mapal baseline;
cuBLAS remains ahead. Independent readers verify983payload/336ordinary/63outer artifacts,
254,976raw value words and1,044ordinary event samples. No selector or fused-program claim
is inferred. The supported fused/unfused matrix references now complete3.6 for the declared two-width
contract: all20 native confirmations plus10 same-device original controls pass. All148
native processes,770,816raw words,8selections and exact selected Lt configurations are
independently checked; fused Lt leads Mapal2.24×/2.16×. The finite tuning, arithmetic,
cache/reset, allocation and graph-mode limits are in the fused-library report. Broader
recurrence, causal retention, graph-enabled and cross-host duties remain in the other tasks.

S62 (6a0e3a0) measures, value-gated on RTX 5090/4090/H100 PCIe/3090, the M128 residual MLP
(d256/h512, d1024/h2048; Exact/Contract; 30 processes) and the composed `pt_pm_2048_32`
program against the 4e1102c base, plus projection cells up to 16x18432x7168 and 4096³ against
cuBLAS and CUTLASS (MLP kernels also against cuBLASLt). No 16K square cell, recurrent decode or incremental reference was run,
so 2.2, 3.1–3.5 and 4.1–4.3 stay open. Tables: `docs/performance/gpu/current-results.md`.


## Archived as superseded (2026-12-02, the user's decision)

Closed without finishing tasks 2.2 3.1 3.2 3.3 3.4 3.5 4.1 4.2 4.3 . Later rounds took over this ground: the gapfix and tensor-core rounds, the
honest-results round (2026-11-28) and the Mojo comparison and gap fixes (2026-11-29/30, `docs/sessions/2026-11-30-mojo-gap-fixes.md`).
The open tasks above stay unticked, as the record of what this change left undone.
