# Review — the machine graph, the CPU on it, the map's laws

2026-12-05. Checks the built change (`openspec/changes/archive/2026-12-06-machine-graph-map-laws`) against FRAMEWORK §4.5 and the
model in `../ARCHITECTURE.md`.

## Coherence laws

- [x] 1. Placement honesty — everything added runs in the compiler process (and its tests). The one new read of
  the outside is `mapal_rt::host_topology` (sysfs, through the reader ADR-0054 already has); no datum is read
  where it is not: the CPU translation takes the profile, which carries what the host read (`TargetProfile::host`).
- [x] 2. Transmission well-typing — no runtime transmission changed. The new inter-crate port is one plain `Copy`
  struct (`HostTopology` → `HostTopo`).
- [x] 3. Placement totality — `machine_of` is now total over profiles (a CPU profile has a machine); every caller
  that needs a device still stops for a CPU profile, and says why (no lowering for a CPU machine's rows).
- [x] 4. Dependency mediation — the checker's law 1 is this law for the *target*: a read needs a reach edge or a
  chain of move edges that brings the bytes. Tested both ways (mutations give the named violation; literal
  execution fails where bytes are missing).
- [x] 5. Composition soundness — `Map::then` is associative on adjacent links, has an identity, adds spans, and
  keeps law 1; what it does not keep (law 5 at the seam, law 4 when bytes do not fit) is stated and tested.
- [x] 6. runsAt is a relation — a `Map` relates operations to executor instances; nothing assumes one executor.

## Modeling checks

- **Deduce, do not store.** Move edges are deduced from `backing` and `movers`. One stored fact was added,
  `Place::direct` (the owner edge): it cannot be deduced — the GPU's host memory and its registers are both
  explicit places with no reach list, and only one is reachable.
- **One source of truth.** The reach rule is one function (`Machine::reaches`), used by the checker and by every
  placer. The reviewer noted the consequence: a bug in it is invisible to the property tests (it was: the
  second-branch case), so it has hand-written cases of its own.
- **No kind.** A property test replaces every `ExecKind`, name and label and requires the same answers.
- **No parallel model.** The reference placer and the literal executor are test instruments under `tests/`, not a
  second cost model. The ADR-0050 evaluator is untouched (`Machine::near(PrimOf)` renamed `prim_near`, body
  unchanged).
- **Hardware out of the IR.** `residence_plan` no longer names `Chip` / `L2` / `Dram`; the predicate at each of
  the six readers is unchanged case by case, and no emitted text moved (`suite_diff.py --base HEAD`: 45 of 45).

## Evidence and limits

- `cargo test -p mapal-place`: lib 4, borrow 1, graph 24, graph_props 7, laws 46, pipeline 4, props 7, search 5.
- Workspace quick suite on the final tree: see the session log of 2026-12-05 (`machine-graph-map-laws`).
- Not checked by a second reviewer: the four follow-ups after the review (the off-path reach edge, the absent
  `tmem` place, the CPU core count and per-core rates, the runtime test's polling); their own tests and the gate
  passed.
- The laws hold for generated flows; nothing here shows the shipped compiler's placements are maps. That bridge is
  the next step (ADR-0055 D5.3).
