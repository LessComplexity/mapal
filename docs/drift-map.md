# Drift map — the core idea against the implementation

**Date:** 2026-12-04 · **Tree:** `main` at `d671a479` plus the uncommitted work of 2026-11-30 → 12-04 ·
**Source:** a read-only audit of the code (no builds; 18 snippets run with `mapal run --interp`).

This is a work list. Each item says what drifted, where, why it matters and what to do. Rows fixed since the audit
say **Landed** with the date and what is left; every other row is as audited.

**Landed 2026-12-07** (`lean-soundness-and-d53-core`): Lean 4 mechanization of the machine-graph map (`formal/mapal-place/`,
59 checked theorems, 0 `sorry`, standard axioms only, incl. `ZeroByte`, `Merge`, `Periodic`); 8 soundness fixes in
`mapal-place`; ADR-0055 D5.3 core capabilities (`Renaming`/`Site::alias_ab`, time-aware stay freeing & earliest-hop
placement, constructive `Map::tighten`, `eval_map` + `place_best`, `PeriodicMap`, `schedule_to_map` verified across 5
real GPU profiles and 15 real programs on CPU + GPU); adaptive group-sequential ABBA benchmark (`benches/local/bench_ab.py`).
D3.3 (`rules.rs:machine_place: false`), D3.4 full site-class lowering switch-over, and D5.4 staged binding remain open.

**Landed 2026-12-05** (`openspec/changes/archive/2026-12-06-machine-graph-map-laws`): D1.6 (the CPU as a machine graph), D2.4 (no level
names in the IR), D2.7 (the catalog in two tables), D5.16 and D3.1's count (stale docs), D7.1 / D7.7 (wording), and
ADR-0055 D5.2: the map and its five laws as code and property tests (`docs/components/place/ARCHITECTURE.md`); and the
first step of D5.3: the bridge from a program's IR to a checked map on its machine graph (`flow_plan`, `map_of`;
`openspec/changes/archive/2026-12-06-ir-map-bridge`). No shipped decision reads a map yet (D3.3, D3.4 stay open).

## The core idea (the yardstick)

> Mapal is a general-purpose language. The compiler's IR can have multiple backends that translate its code to any
> device, including FPGA and ASIC. A backend provides physical facts; the compiler fits the best map from the
> dataflow onto the hardware the backend provided. Code may carry optional hints that a specific backend can
> address. The same code compiles everywhere: only a new backend, or a rewrite of a feature that did not work
> before, makes something start working. The source stays the same and clean.

Five requirements follow, used as the columns of the verdict:

| | requirement | verdict |
| --- | --- | --- |
| R1 | General-purpose language | **partial** — ordinary programs rejected; the unlock is parked behind a dead milestone (D5) |
| R2 | Many backends behind one boundary | **drift** — one backend crate, no interface, no registry (D1, D6) |
| R3 | A backend supplies physical facts | **partial** — properties not names (kept), but one closed CPU/GPU shape, and hardware constants inside the IR (D1, D2) |
| R4 | One fit of dataflow onto hardware | **drift** — a rule table decides; the cost model covers matrix products only and ships off (D3) |
| R5 | Same clean source; optional hints | **kept** for clean source; **missing** hints (D4) |

## How to read an item

- **Evidence** is `file:line` in this tree. **✔** = re-checked by the main session after the audit; **◦** = the
  audit's citation, not re-checked; **~** = a count or share from a heuristic (path, keyword or title match).
- **Severity:** *high* blocks a second backend or general-purpose code; *medium* ties a neutral layer to one
  hardware family; *low* is wording, staleness or tooling.
- **Do** is the generic direction (a fact, an interface or a boundary move), in the repo's own terms: a missing
  fact is added to `mapal-ir` or the machine model, never a per-target path.

---

## D1 — Backend boundary (R2, R3) · high

The idea needs: facts in, lowering out, one interface; a new device is a new crate.

| id | what drifted | evidence | do |
| --- | --- | --- | --- |
| D1.1 | No backend interface. ADR-0020 D1 chose "contract by convention, no shared trait yet … the CLI later binds the three `emit`s into a registry"; the registry was never built. ADR-0030 (external backend protocol) is still a candidate. The only trait in `mapal-place` is the matrix-product `Lowering`. | ◦ `docs/decisions/ADR-0020-*` line 11; ◦ `crates/mapal-place/src/lower.rs:125` | Define the backend contract: a machine description (D1.5), its lowerings, `emit(schedule)`. Build ADR-0020's registry or accept ADR-0030. Do it before any second backend starts. |
| D1.2 | The CLI is wired to one backend: it depends only on `mapal-backend-llvm`, and drives the NVPTX toolchain itself (`llc -mcpu`, `.ptx`). `--target` picks a property set *inside* the LLVM backend; there is no backend selector. | ✔ `crates/mapal-cli/Cargo.toml:17`; ◦ `crates/mapal-cli/src/main.rs:17`, `:383-423`; ◦ `crates/backends/llvm/src/profile/registry.rs:83-130` | The CLI asks the registry for a backend by target; each backend owns its toolchain steps. |
| D1.3 | The NVIDIA code generator lives inside the LLVM crate; the device triple is a constant. 72 non-test files write PTX / NVVM directly (`cp.async` ×381, `@llvm.nvvm.*` ×110, `ldmatrix` ×62, `mma.sync` ×50, `wgmma` ×40, `mbarrier` ×34, `griddepcontrol` ×33). | ✔ `crates/backends/llvm/src/func/gpu.rs:44-48` (`nvptx64-nvidia-cuda`); ~ the counts | Split NVPTX emission into its own backend crate behind D1.1's contract. (A structural move: the owner restructures by hand — record the target layout, do not start a broad refactor unasked.) |
| D1.4 | Target-independent placement logic sits in the LLVM crate: host vs device, device residency, kernel grouping, streamed units. About 46k of its 67k non-test lines are on GPU paths (`func/gpu` 13.9k, `func/resident` 4.7k, `func/flow` 4.6k, `func/stream` 3.4k, `place` 3.6k). An FPGA / ASIC crate could reuse the IR facts but would have to re-derive or copy all of this. | ~ path heuristic | Move the decisions that read only IR facts + machine facts into a target-independent placement crate (`mapal-place` is the home); the backend keeps encoding. |
| D1.5 | The hardware description is one closed shape. The machine kind is a two-variant enum, `Cpu` or `Gpu(Gpu)`; `Gpu` is CUDA's device-query shape (`warp`, `arch`, `mma_tf32_per_clk`, `wgmma_*`); `Caps` lists `cp_async`, `ldmatrix`, `griddepcontrol`, `ptx`. `TargetProfile` is defined in the LLVM crate. | ✔ `crates/backends/llvm/src/profile/facts.rs:87-95`; ◦ `:115`, `:120`, `:198`, `:205`, `:210`; ◦ `profile/caps.rs:15-72`; ◦ `profile/target.rs:8` | The open description already designed in ADR-0050 (places with capacities / bandwidths, executors, operations as rows, movers, dispatch) becomes the only one; `Cpu` / `Gpu` become two translations into it. |
| D1.6 | The machine model has no CPU: `machine_of` returns nothing for CPU profiles. | ◦ `crates/backends/llvm/src/place/machine.rs:6-8` | **Landed 2026-12-05.** `machine_of` returns a graph for a CPU profile (`place/machine_cpu.rs`: machine → core → thread → vector → lane; registers, L1d, L2, L3, RAM; one FMA row; the pool's dispatch), from the profile's facts and — for the detected host — the topology ADR-0054's runtime reads (`mapal_rt::host_topology`, one reader). `Machine::check` passes for every registry profile. Left: most CPU rates are nominal (no CPU calibration: the marked rows of `Machine::rows` are the work list); no SME row; no lowering is declared for a CPU machine, so the evaluator does not run on it (ADR-0055 D5.3); the runtime's placement still decides from its own order (D5.4). |
| D1.7 | `Lowering::Declared` speaks GPU terms (threads, registers, shared memory, `ldmatrix`). | ◦ `crates/mapal-place/src/lower.rs:27-87` | Phrase a lowering's declared footprint in the model's places and executors. |
| D1.8 | The GPU runtime is the CUDA driver API only. | ◦ `crates/mapal-rt/gpu/mapal_gpu.c:1-10` | Name its entry points (allocate, copy in, launch, copy out, free) as a device-runtime ABI with CUDA as one implementation. *(Whether they suffice for HIP or an FPGA host is unverified.)* |
| D1.9 | The no-hardware test path emulates NVIDIA only (warps, `wgmma`; 1,542 lines). | ~ | Keep; a second backend brings its own conformance leg against the interpreter (D7.1). |

**What a new backend costs today.** *AMD:* the `Gpu` and `Caps` structures, every `func/gpu/k_*.rs` emitter
(inline PTX), the triple, the CLI toolchain block, `mapal_gpu.c`, and a re-fit of the rule table (D3.1).
*FPGA / ASIC:* a new crate, plus re-deriving placement, residency and grouping, plus a backend selector the CLI
lacks.

## D2 — Hardware vocabulary inside the target-independent layer (R3) · medium

The idea needs: `mapal-ir` holds facts about the dataflow; anything measured on a part is a backend fact.
`mapal-rewrite` is clean, and about 90% of `mapal-ir` is genuine dataflow (~). The leaks:

| id | what drifted | evidence | do |
| --- | --- | --- | --- |
| D2.1 | The language's reduced-precision error bound hard-codes an accumulator error measured on one part: `u_a = 2⁻²³`, "the RTX 5080's `mma.sync`". The backend then admits only a matrix instruction whose measured `acc_u` meets that constant. | ✔ `crates/mapal-ir/src/algo/precision.rs:86-96`; ◦ `:189`; ◦ `crates/backends/llvm/src/profile/matrix.rs:85-91` | Decide by ADR whether the bound's accumulator term is a language constant (a contract any target must meet) or a parameter. Either way the measured value lives on the matrix-operation row (ADR-0050 D2 already lists accumulator numerics as a row property), not in the IR. |
| D2.2 | `mapal_ir::split` (486 lines) is "split realizations of an f32 product on a tensor core": `SplitKind::{Tf32x3, Bf16x6, …}`, "the RTX 5080 keeps g = 2", `cvt.rna.tf32`. | ◦ `crates/mapal-ir/src/split.rs:1-58` | Keep the algebra (a product as a sum of narrower products, its a-priori coefficient) in the IR, parameterized by part formats and an accumulator model; the instances and measured guard bits move to the machine's operation rows. |
| D2.3 | `Precision` is four fixed members (`f32`, `tf32`, `bf16`, `f16`) in the graph, the parser and lowering, while storage formats come from an open table. `tf32` names an NVIDIA format. | ◦ `crates/mapal-ir/src/graph.rs:206-211`; ◦ `crates/mapal-syntax/src/parser/items.rs:254`; ◦ `crates/mapal-lower/src/lib.rs:765`; ◦ `crates/mapal-ir/src/formats.rs:110-160` | Make the precision set draw from the format table, so a new target's format is a table row. |
| D2.4 | `residence_plan` computes a neutral working-set size, then maps it to three fixed levels, `Chip` / `L2` / `Dram`, against "the GPU's L2". | ◦ `crates/mapal-ir/src/residence.rs` | **Landed 2026-12-05.** The IR fact is `bytes`, `working_set`, `has_bytes`; `enum Residence` and `at` are gone; the backend reads the place from the machine graph (`place/residence.rs`: `lives_in`, `backing_reads`). No emitted text moved (`suite_diff.py --base HEAD`: 45 of 45 equal). **Found on the way, open:** the readers do not agree on the cache's size — `place/site.rs` and `func/resident/emit_site.rs` pass the measured keep, `func/flow/emit_unit.rs`, `func/flow/slices.rs` and `func/stream/choice.rs` the nominal L2 size. One of the two is wrong for a working set between them; unifying changes decisions and needs an A/B. |
| D2.5 | `unit_plan` (845 lines, "one kernel … on chip") and `stream_plan` (1,229 lines, "flash-attention"): the algebra is general, the grouping unit is one GPU kernel. | ~ | Restate the unit as "work whose values need not be stored between steps" against a place capacity; keep the facts, drop the kernel wording and any kernel-shaped assumption. |
| D2.6 | Hardware names in non-comment IR code: 20 `mma`, 37 `tf32`, 74 `bf16` identifiers (0 for warp, gpu, device, kernel). | ~ | Falls out of D2.1–D2.3. |
| D2.7 | The facts catalog in `CLAUDE.md` mixes the two layers: 7 of 31 rows are GPU-execution shaped and hold ~48% of its text; the "`Gpu` properties" row alone ~20%. | ~ | **Landed 2026-12-05:** two tables, "Dataflow facts (`mapal-ir`)" and "Machine facts (per backend and runtime)"; rows unchanged. `mapal_ir::split` stays in the first until D2.2 moves its instances. |

Size of the leak: ~2.7k lines, about 9% of the IR (~).

## D3 — One cost model against a rule table (R4) · high

The idea needs: the compiler fits the best map from the two fact sets. **Kept:** no decision reads a part name or
version (named profiles appear outside `profile/` only in test code; `arch` only feeds `llc -mcpu` / `ptxas
-arch`; CPU instruction-set detection becomes geometry before use; `native-gpu` is the device query plus
calibration). **Drifted:**

| id | what drifted | evidence | do |
| --- | --- | --- | --- |
| D3.1 | What ships decides by a hand-fitted table: `rules::rungs()` sets 187 flags (87 in `gpu_rungs/kernel_rounds.rs`, 100 in `device_rounds.rs`). `docs/target-specific.md` names "the whole rung table" as the target-specific residue (and says 167: stale). | ◦ `crates/backends/llvm/src/rules.rs:353`; ✔ `docs/target-specific.md` | Retire each flag as either a schedule coordinate the search chooses or a measured machine fact; report "flags retired" per round next to speed. Count updated 2026-12-05: 188 (87 + 101), in `docs/target-specific.md` too. |
| D3.2 | Thresholds are placed between measured NVIDIA parts ("between the rtx-4090 … and the rtx-5090"); comments name parts 94 times. Properties in form, fitted to six parts in substance. | ◦ `rules.rs:27-41`; ~ | Each threshold becomes a term of the cost model derived from properties, or a calibrated fact with its measurement; a threshold that only separates two known parts is a missing property (the standing "mixed result = missing fact" rule). |
| D3.3 | The single cost model ships off. | ✔ `rules.rs:461` (`machine_place: false`) | Turn it on site class by site class as it matches or beats the table (ADR-0050's own plan). |
| D3.4 | A placement site is only a matrix product (`m`, `n`, `k`, `batch`). | ✔ `crates/mapal-place/src/schedule.rs:22-30` | Widen the site: cells, folds, windows, streamed units, loops, the whole graph's co-schedule. |
| D3.5 | CPU decisions sit outside the model, as `TargetProfile` methods. | ◦ `crates/backends/llvm/src/profile/target.rs:96+` | Same as D1.6: CPU through the model. **2026-12-05:** the CPU has its machine graph (D1.6); every CPU decision still reads `TargetProfile` — open until the map covers a CPU site (ADR-0055 D5.3). |
| D3.6 | An earlier single-model attempt, `plan-cost`, also ships off. | ◦ | Fold into `mapal-place` or delete; two dormant models is one too many. |
| D3.7 | Rules are phrased in NVIDIA streaming-multiprocessor terms: `GPU_RESIDENT_BLOCKS = 2`, `FULL_FP32_LANES = 128`. | ◦ `profile/geom.rs:96`; ◦ `rules.rs:349` | Constants become machine facts (dispatch slots per executor, lanes per executor). |
| D3.8 | The replay files lock the table in: `rung_replay.tsv` 340 lines, `place_replay.tsv` 177. | ~ | Keep as regression evidence; a replay line should cite the fact it tests, so retiring a flag keeps its line. |

## D4 — Source cleanliness and hints (R5) · low

**Kept:** keywords are `fn type mut loop ret seq map fold true false` (reserved: `category executor pub use
void`) — no device words (◦ `crates/mapal-syntax/src/token.rs:44-61`); `examples/` including `llama.mapal` carry
no device comments or precision annotations; benchmarks are idiomatic; sites the GPU cannot run fall back to the
host (◦ `func/gpu/placement.rs:20-26`), so a program that compiles keeps compiling.

| id | what drifted | evidence | do |
| --- | --- | --- | --- |
| D4.1 | No hint mechanism. The designed `@executor(…)` and `executor` declarations are rejected (P0102, P0111); target knobs exist only as CLI flags. | ◦ `docs/spec/user-guide.md:635-660`; ◦ `docs/spec/mapal-as-implemented.md:171`; ◦ `crates/mapal-cli/src/main.rs:46-52` | An ADR for hints: `@` annotations that carry no meaning for the program's values, that a backend may read and every other backend ignores; never required; kept apart from precision permissions. |
| D4.2 | The only target-flavoured syntax is the precision permission (`fold: tf32 \| f32`). It is a permission a backend honours or falls back from (ADR-0032, ADR-0041) — the right shape — but its member list is closed and names an NVIDIA format. | as D2.3 | D2.3. |
| D4.3 | The benchmark README carries `_pv` "written provable" variants — labelled diagnostics, not benchmarks. | ◦ `benches/algorithms/README.md` | Keep the label; check none is ever cited as a result. |
| D4.4 | Integers never go to the device: device sites must be floating point. Clean source, but a silent limit of where code can run. | ◦ `crates/backends/llvm/src/func/gpu/placement.rs:22` | A capability fact of the backend, not a rule in placement; integer cells become candidates. |

## D5 — General-purpose-ness (R1) · high (for the gate), otherwise "not built yet"

Observed with `target/release/mapal run --interp`:

| id | ordinary program | result |
| --- | --- | --- |
| D5.1 | recursion | L1008 "recursion is out of Core" |
| D5.2 | a `str` parameter (strings as values) | L1102 unknown type |
| D5.3 | `"hello"[0]` | L1204 |
| D5.4 | `[i32]` (unsized array type) | P0104 |
| D5.5 | `n -> iota` with `n` from a loop or guard (run-time size) | L1612 "a runtime size is out of Core, ADR-0023 territory" |
| D5.6 | enum / sum type variants | P0105 for the designed spelling (`type Shape { -Circle { r: f64 } … }`, re-checked 2026-12-05); the audit's snippet used another spelling and got P0001 |
| D5.7 | `-Some(v)->` pattern arm | P0106 |
| D5.8 | `println` inside a guard arm | **Landed** (ADR-0053 slice 1, 2026-12-04; the one-arm form checked 2026-12-05, D8.3). L1404 is left for an arm that both acts and gives the guard's value. |
| D5.9 | `use` (modules) | P0112 "planned for post-M5" |
| D5.10 | `?` (error propagation) | P0101 |
| D5.11 | a function as a value | L1105 |
| D5.12 | `filter` | P0114 |
| — | string guard arms; a capture inside `map` | work |

Not exercised by the audit, absent as far as the docs say: I/O beyond `print` / `read` / the clock, channels /
streaming, a standard library.

| id | what drifted (design, not just "not built") | evidence | do |
| --- | --- | --- | --- |
| D5.13 | **The gate is dead.** These features are parked "after M5 — do not wander here"; M5 is the CPU + CUDA + Verilog demo; Verilog never started and the roadmap has no FPGA item. Nothing can unlock them. | ✔ `HANDOFF.md:336-338`; ✔ `docs/roadmap.md` | An ADR that decouples the general-purpose features (the spec's "Core+1") from M5 and orders them; put them on the roadmap. |
| D5.14 | The roadmap has no language-feature item at all (machine model → AMD → PyTorch importer → ecosystem / ASIC). | ✔ `docs/roadmap.md` | Add them (D5.13). |
| D5.15 | Sizes are literal throughout: array sizes are fixed numbers in the type and every site fact reads them. Run-time sizes (ADR-0023, accepted, "post-M5") will touch every fact that reads a size, and that cost grows with the fact layer. *(inference)* | ◦ `crates/mapal-ir/src/ty.rs:54-56`; ◦ `func/gpu/placement.rs:23-24` | Let facts accept an unknown size now: an unknown size makes the optimization not apply, instead of being unrepresentable. |
| D5.16 | The spec index is stale: it still says "exactly one backend … CUDA and Verilog zero tested pairs", lists capture (L1108) as rejected though it works, and gives P0105 where the parser gives P0001. | ◦ `docs/spec/mapal-as-implemented.md:214`, §3.2 | **Landed 2026-12-05** for the three points and one more: §4.3 rewritten (one backend crate, two hardware families, `-O0` and `-O2`); a read capture is legal and L1108 is a *write* to an enclosing name from a body; nested loops compile; P0105 was right (D5.6). The rest of that file (dated 2026-07-18) was not re-audited. |
| D5.17 | The strategic frame in `HANDOFF.md` still says "validate in one domain — real-time image/signal processing"; the work went to LLM inference on NVIDIA instead. Neither is "general-purpose first". | ✔ `HANDOFF.md` §1 | State the current frame once, in one place (roadmap or a superseding ADR). |

## D6 — Backends the design promised (R2) · high

`HANDOFF.md` §1 names LLVM/CPU, CUDA/GPU, Verilog/FPGA and WASM, "each backend a functor out of Mapal-Cat".

| id | backend | state | evidence | do |
| --- | --- | --- | --- | --- |
| D6.1 | LLVM / CPU | the only backend in the CLI | ✔ `crates/mapal-cli/Cargo.toml:17` | — |
| D6.2 | NVIDIA GPU | NVPTX inside the LLVM crate, not its own backend | ✔ `func/gpu.rs:44-48` | D1.3 |
| D6.3 | CUDA C++ crate | 9.4k lines, standalone, not a CLI dependency, rejects `time` and `read`, status last updated 2026-10-21 | ✔ `crates/mapal-cli/Cargo.toml`; ◦ `crates/backends/cuda/src/func/walk.rs:326,335` | Decide: wire it in as a second conformance backend (the cheapest test of D1.1's contract), or remove it. |
| D6.4 | Verilog / FPGA | a one-line stub; "not-started" since 2026-06-11; no design | ✔ `crates/backends/verilog/src/lib.rs`; ◦ `docs/components/backend-verilog/STATUS.md:3-4` | Do not start before D1.1. Then feed-forward pipelines + a single-loop FSM, simulated against the interpreter (the original M4). |
| D6.5 | WASM | no code; named only in ADR-0030's text | ◦ | Decide keep / drop; say so in the roadmap. |
| D6.6 | Tenstorrent | ADR-0025 accepted ("P8, post-M5"), no code | ◦ | Same gate problem as D5.13. |
| D6.7 | AMD GPU | roadmap item 1, no code | ✔ `docs/roadmap.md` | Sequence after D1.1 / D1.5, or it becomes a copy of the NVIDIA paths. |
| D6.8 | Shared backend model | convention only; no trait, no registry; the Verilog component's own suggestion "a shared `Backend` trait before the first backend" was never done | ◦ ADR-0020 D1 | D1.1 |
| D6.9 | Status wording | `docs/STATUS.md:15` still says "GPU backend (CUDA)" for what is NVPTX in the LLVM crate | ◦ | Fix with D5.16. |

Nothing in the IR is hostile to FPGA (fixed-size arrays and the loop protocol suit it); the interpreter-as-oracle
strategy is backend-neutral and ADR-0030 D4 makes it the backend SDK. What blocks other backends is D1, not the IR.

## D7 — Project gravity (all of R1–R4) · high

The rules, tools and suites define "done" as NVIDIA evidence, so work flows there.

| id | what pulls | evidence | do |
| --- | --- | --- | --- |
| D7.1 | The mandatory evidence pass is PTX / SASS / `ptxas` against cuBLAS and CUTLASS; `benches/gpu/intent.py` mentions PTX / SASS / ptxas 239 times, the CPU about 10. | ✔ `CLAUDE.md`; ~ | State the pass per backend: intent → realized → explain is generic; PTX / SASS is the NVIDIA instance. Add a non-NVIDIA acceptance leg (CPU-only now, FPGA simulation later). **2026-12-05:** `CLAUDE.md` says so in one sentence; the tooling (`intent.py`, `evidence.py`) and a CPU-only leg are open. |
| D7.2 | Benchmarks: 217 of 308 are matrix, attention or LLM shaped; none is non-numeric (strings, trees, sorting, parsing). | ~ | Add general-program families once D5 items land; until then say the suite measures numeric dataflow only. |
| D7.3 | The random program generator: about 45% of its lines are GPU / ML families. | ~ (by module header) | Generator families for the general forms (guards, loops, records, strings) with the same value checks. |
| D7.4 | Code mass: `backends/llvm` 74.6k lines, `mapal-ir` 34.1k, `mapal-lower` 14.8k, `backends/cuda` 9.4k, `mapal-syntax` 8.5k, `mapal-rewrite` 5.3k, `mapal-place` 5.2k, `mapal-interp` 4.2k, `mapal-rt` 3.7k + 3.8k GPU C, `mapal-lsp` 2.8k, `mapal-cli` 2.3k, `mapal-check` 0.4k, `backends/verilog` 1 line. | ~ `wc -l` | — (a consequence; D1.3 / D1.4 change it) |
| D7.5 | Session logs: about 30 of the 35 since 2026-10-20 are GPU performance work; none is about a non-NVIDIA backend. Performance docs 12.1k lines against 3.8k of language spec. | ~ (by title) | — |
| D7.6 | Commits: 289 of the last 400 subjects carry GPU / performance terms; 0 of 989 mention Verilog, FPGA, AMD, WASM or Tenstorrent. | ~ (keyword) | — |
| D7.7 | The standing rules list four NVIDIA parts as "the GPU archs" and name PTX / SASS features as what an optimization intent must declare. | ✔ `CLAUDE.md` | **Landed 2026-12-05:** "Targets measured today (NVIDIA GPUs; another backend adds its own)"; intents in the backend's own terms (D7.1's sentence). |
| D7.8 | Success is reported as speed against NVIDIA libraries only. | ✔ `README.md`, `docs/performance/` | Report, per round: flags retired (D3.1), targets with a machine description (D1.5), language forms unlocked (D5). |

Counterweight (kept): language work continues — size generics, top-level values, format generics, string guards
and labels, effectful arms in progress, the REPL and the language server all landed in November – December.

## D8 — Language semantics the designer stated on 2026-12-04 (R1) · high — D8.1 – D8.3, D8.5 landed 2026-12-05; D8.4 landed with one part open

Stated by the designer while the guide was written; the guide (`docs/guide/`) taught them ahead of the compiler.
2026-12-05: D8.1 – D8.5 and D8.10 landed (ADR-0053 "The guide's forms"; D8.4 with `trip_split` on the flag form
open, see its row); the three guide programs that were held in
`PENDING` in `docs/tools/guide.py` run and print their recorded outputs, and `PENDING` is empty. D8.6, D8.8, D8.9
and D8.11 – D8.14 are open as written.

| id | intended language | today | evidence | do |
| --- | --- | --- | --- | --- |
| D8.1 | **One-arm guard**: `value -arm-> flow` — everything after the arrow is a flow that runs only on a match; the arm value may be a bool, a number or text; it may stand anywhere in a body. | **Landed 2026-12-05.** The one-line guard parses, formats and lowers anywhere in a body, on a bool, an integer or a string (ADR-0053 D3, slice 1), and since 2026-12-05 its arm may hold the arrow back (L1409 no longer names it) and write a `mut` declared before it. `countdown.mapal`, `carry-out.mapal` and `labels.mapal` print their recorded outputs and left `PENDING`. Still: its flow is a block (`{ … }`), never a bare chain. | ✔ `mapal run [--interp] docs/guide/programs/{countdown,carry-out,labels}.mapal`; `docs/tools/guide.py --check` | — (the brace-less flow is ADR-0053 D10's rejected alternative; reopen only if the designer asks). |
| D8.2 | **Guarded scope rule**: a name created inside a guarded scope is usable only inside it; to use a result outside, a `mut` name is declared in an enclosing scope before the guard and written inside. Reason: reachability stays provable, no implicit defaults. | **Landed 2026-12-05.** An arm writes a `mut` declared before its guard — in nested arms, blocks run once, loops and labeled loops, several names, a name written in some arms only; after the guard the name holds the merge of "written" and "kept" (one more component of the guard's join; L1408 retired). Reading, outside, a name made inside an arm is L1101. | ✔ `mapal-lower` `rejection/guide_forms.rs`; `mapal-rewrite` `testgen_guide_forms` (generated programs vs the rule's model, raw / rewritten / compiled); ADR-0053 "The guide's forms" | Still open: an arm that both acts **and gives the guard's value** (L1404, ADR-0053 slice 2). |
| D8.3 | **Effects in a guarded flow**: the flow after a guard arrow may print. | **Landed** (slice 1, 2026-12-04): a `println` in an arm runs only when its arm runs — in the several-arm form and, checked 2026-12-05, in the one-arm form, beside a write to a `mut` (`(x > 5) -true-> { "big" -> println; a + 10 -> a; }`). | ✔ `not-yet/print-in-arm.mapal` printed `big`; the generated programs of D8.2 print in one-arm guards | — |
| D8.4 | **The arrow back is a statement, not a jump**: `-> loop` / `-> :label` says "there is another trip". Nothing in the trip is skipped (skipping is a guard's job); reaching it twice in one trip means once; the next trip starts from the last `mut` values. | **Landed 2026-12-05, one part open** (ADR-0053 "The guide's forms" and its review). Legal in a one-arm guard, in nested guards, before other steps of its arm, several times, straight after a guard's `}` (no `;` needed), and from an inner block to an enclosing label (the outer block then has another trip). Where every arrow stands among the steps of one arm of a `true` / `false` guard of the block — its last step, or a one-arm guard with steps after it (they move into its arms) — the block is the routing-guard loop of before: the same IR as its two-arm twin, counted by `trip_split`, proven by `bounds_proof`. Any other placement (a nested guard, an integer or string match, several arms, an inner block's arrow) lowers through a flag, the continue condition "an arrow back was reached"; `bounds_proof` ranges its counter through the guard merges, so its reads keep their proof. L1304 is left for an arrow chained onto a value or reached on every trip, L1409 for a guard every arm of which continues its block, L1505 for an arrow with no block of its label around it (`-> loop` outside every `loop { … }` included: accepted silently for a few hours on 2026-12-05, found in review), L1502 / L1503 for a block no trip can change. **Still open:** `trip_split` does not count a flag-form loop; a flag-form loop cannot `-> ret` (L1405). | ✔ as D8.2; `the_one_arm_loop_is_the_routing_guard_loop` (five spellings); `mapal-lower` `rejection/guide_forms.rs` `steps_after_the_deciding_guard_are_the_routing_guard_loop` | Count a flag-form loop whose inner condition bounds the counter; decide whether a loop may return from any arm. |
| D8.5 | **Result out of a loop**: a `mut` name read after the loop holds its final value; the read waits for the loop because it depends on it. No leaving arm is needed. | **Landed 2026-12-05.** The loop's exit carries the assigned names the code after it reads; they are rebound to the exit's parts, so the read depends on the loop. The leaving-arm form (`-false-> x -> name;`) **stays legal** (the designer kept it on 2026-12-04): both coexist, in one loop too. L1107 is left for a loop whose exit cannot carry the name: a headless leaving arm (`-false-> -> c;`). A nested loop's leaving arm that binds a name does not hand it past the loop (L1101): write a `mut`. A `mut` a leaving arm's own steps write holds that value after the loop (review, 2026-12-05). A nested loop that writes a `mut` array shared with its outer loop writes it in place: no copy per call (`carry_through`, ADR-0053 review). | ✔ `mapal-lower` `rejection/guide_forms.rs` `a_mut_read_after_its_loop_holds_its_final_value`; `docs/guide/programs/labels.mapal` | — |
| D8.6 | **Nothing is sequential except by dependence**: a body's lines, a trip's work and the arrow back, and code after a loop are ordered only where one needs the other's value. Operations that touch the outside world (print, the clock) keep written order among themselves: one waits for its value and holds back only later ordered operations, never other work; which operations are ordered can depend on the backend. | Matches for prints: the as-implemented spec threads every effect in statement order. `docs/spec/user-guide.md` §5.2 still says "when ordering matters, use `seq`", which reads as if effects outside `seq` were unordered. | ◦ `docs/spec/mapal-as-implemented.md` §2.7–2.8; ◦ `user-guide.md` §5.2 | State the rule once in the spec (which operations are ordered, and that the set is a backend fact); say what `seq` is for now. |
| D8.7 | The clock: the guide may only mention it. | The working spelling is a stage with the unit as its input: `() -> time -> t0;` (milliseconds, `f64`), as `docs/spec` and the examples write it. `time -> t0` is L1101 because `time` is a stage, not a value. The guide only mentions the clock (`dataflow.html`, "reading the clock") and shows no clock program, so its text is right as it stands. | ✔ `() -> time -> t;` in the generated programs of D8.2 and `examples/` | If the guide is to show it: `() -> time -> t0;`. A clearer L1101 for `time -> t0` ("`time` is read as `() -> time`") is not done. |
| D8.8 | A pipeline inside an expression: `(i -> widen<f64>) + 0.5`. | P0002 "unclosed `(`"; a name must be bound first. | ◦ (the guide writer's run) | Decide: allowed (parser work) or not (a clear error that says "bind a name first"). |
| D8.9 | A guard with several arms whose arms are text, or that produces text. | L1206; strings are printed, compared or matched only. | ◦ | With D5.2. |
| D8.11 | Printing an array; text stored in an array. | L1207 (print an array); L1206 (text in an array). | ◦ (the guide's "not there yet" cards, `docs/guide/programs/not-yet/`) | With D5.2; printing an array is a small, separate step. |
| D8.12 | The REPL treats values like a file does. | A float literal defaults to `f64` there, so an `f32` function applied to an earlier REPL value fails with L1201 pointing at the earlier input; `x + 1 -> x` gives a confusing L1101 hint. | ◦ (the guide writer's runs) | Same literal typing as in a file; a message that says the name is not `mut`. |
| D8.13 | **A write nobody reads.** `mut` is renaming (each write a new version; a read takes the latest above it), which the designer confirmed as intended. A value written to a `mut` name and overwritten before any read is where line order decides a result with no dependence behind it. | Accepted silently: `7 -> proc1 -> a; 3 -> proc2 -> a; a -> b;` gives `proc2`'s result, `proc1`'s is dropped. | ✔ run in the interpreter and compiled (04:08 binary) | Warn or refuse when a value written to a `mut` name is never read. The designer has not chosen between warning and error. |
| D8.14 | A bare `-> f -> a;` (nothing on the left) for a function with no input. | L1201 "function takes no input; the call supplies an argument"; `() -> f -> a;` works. | ✔ | Decide what a leading arrow means; say so in the error. |
| D8.10 | Labels are highlighted on the site as in the editors. | **Landed 2026-12-05.** `docs/tools/highlight_mapal.py` is split (the lexer port is `docs/tools/mapal_lexer.py`: 867 + 176 lines) and has the editors' label rule (`:rows {`, `-> :rows`), the size brackets of a stage's format arguments (`-> to<bf16>`), the kind words of a format parameter and string guard arms; its `--test` agrees with the editors' fixture on all 918 tokens, and the pages were regenerated. | ✔ `docs/tools/highlight_mapal.py --test`; `docs/tools/guide.py --check` | — |

---

## What is solidly aligned (do not break while fixing the above)

- Source is clean; the rule is "fix the compiler, never the program".
- No decision is keyed on a hardware name or version; profiles are property sets with a source per value.
- Math builtins: a contract, a reference definition, and target realizations declared as data and admitted by the
  contract (`mapal_ir::math`, ADR-0046). This is the pattern D2.1–D2.3 should copy.
- Precision is a permission a backend honours or falls back from; correctness is the flow and the bound
  (ADR-0049), which frees every backend to reorder.
- About 90% of `mapal-ir` and all of `mapal-rewrite` are dataflow facts and laws.
- `mapal-place`'s design (ADR-0050) is the idea: places, executors, operations as rows, a source per value, ASIC
  parameters as a search. It is narrow and off, not wrong.
- The interpreter is a backend-neutral oracle; device placement falls back to the host.

## Suggested order

**Decided 2026-12-05 — [ADR-0055](decisions/ADR-0055-compilation-is-the-map-onto-the-machine-graph.md)** (amends ADR-0050): compilation is
the map of the category IR onto one machine graph (executors, places, reach edges, move edges; no CPU / GPU kinds),
computed on the IR with stated laws, translated by the backend, and bound in stages (compile / load / dispatch) so one
executable serves a family of machines. Its D5 orders D1.5, D1.6, D2, D3 below; ADR-0054's private CPU topology becomes
the runtime's instance of that graph, and "where a value's bytes are" a fact placement reads.

1. **Decisions (ADRs, no code):** the backend contract (D1.1); decouple general-purpose features from M5 and put
   them on the roadmap (D5.13, D5.14); the accumulator term of the bound (D2.1); hints (D4.1); the fate of the
   CUDA C++ crate and WASM (D6.3, D6.5).
2. **Prove the boundary cheaply:** the CPU as a machine description (D1.6, D3.5); the CUDA C++ crate or the
   interpreter as a second registered backend (D6.3).
3. **Move hardware out of the IR:** D2.1 → D2.4, each one query, tested.
4. **Widen and switch on the cost model, retiring flags:** D3.4, D3.3, D3.1, D3.2, D3.7.
5. **Split NVPTX and move neutral placement out of the LLVM crate:** D1.3, D1.4, D1.2 (the owner's restructuring).
6. **Then new backends:** AMD (D6.7), Verilog / FPGA (D6.4).
7. **Alongside, continuously:** general-purpose forms (D5.1–D5.12), stale docs (D5.16, D6.9, D3.1's count), the
   evidence pass and suites per backend (D7.1–D7.3, D7.7, D7.8).

## Limits of this map

- Counts marked ~ are heuristics; D2.4's file path needs locating; D1.8's ABI claim and D5.15's cost are
  inferences.
- The audit read bounded parts of `crates/backends/llvm` (75k lines); more NVIDIA-shaped assumptions may sit in
  files it did not open. Treat D1.4 as a class, not a complete list.
- No GPU or build was run; behaviour claims in D5 are from the binary built 2026-12-04 04:08.
