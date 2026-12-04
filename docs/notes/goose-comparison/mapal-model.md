# Mapal: the model, described for a comparison with Goose

Written 2026-12-04 from Mapal's own documents and from read-only checks of the working tree. Nothing in the repo was
changed except this file and `probes/` beside it.

Conventions:
- Every claim cites a repo path (relative to the repository root), a URL, or a command with its output.
  Inference is marked *(inference)*.
- State of the tree: `HEAD` is `d671a479` (2026-11-28, `git log -1`). The working tree carries a large uncommitted
  layer on top of it (see §10). Where a claim holds only in that layer it says so.
- No timing was taken. The probes in §12 check behaviour only. They ran on the interpreter (`mapal run --interp`) with
  a copy of the working tree's `target/release/mapal`, built 2026-12-04 03:41 (`stat`). They are smoke checks, not
  measurements.
- Goose itself is out of scope here. For context only, Goose's README describes it as "a memory-safe systems language
  with no heap allocator, garbage collector, or lifetime annotations" (`goose-src/README.md`, lines 9-11).

## 1. In one paragraph

Mapal is a research compiler for a dataflow language. A program states values and how they flow
(`data -> transform -> result;`), and the compiler decides where the work runs: CPU threads and vectors, NVIDIA GPU
kernels, or both. The source contains no threads, kernels or tile sizes (`README.md`, "A first look";
`docs/philosophy.md`). There is an interpreter that defines the language, an LLVM CPU backend, an NVIDIA GPU backend,
a formatter, a REPL and a language server. There is no packaged release (`README.md`, "Where it stands";
`docs/STATUS.md`, "At a glance"). The language is deliberately narrow. Recursion, sum types, dynamic arrays, closures,
string data and modules are all absent (`docs/STATUS.md`, line 29). It targets numeric array programs (kernels, layers,
a whole Llama-3.2-1B in `examples/llama.mapal`), not systems code.

## 2. Paradigm

- **Programs are flows.** `x -> f -> y;` is a statement, not an expression (ADR-0005; `docs/syntax.md`, "Form by
  form"). Values are objects and transforms are morphisms; the IR is that graph and its rewrites are category laws
  (`docs/philosophy.md`; `docs/spec/category-ir.md`).
- **Core forms** (`docs/syntax.md`):
  - `map`: every cell is independent.
  - `fold`: combines values, and on the default face the order is the compiler's.
  - `zip` / `enumerate`, tuples, structs (`type`), and fixed arrays `[T; n]`.
  - guards `(c) -> { -true-> a; -false-> b; }`: exactly one arm runs.
  - integer and string guard arms, with `-_->` required (string arms are uncommitted, §10).
  - loops: `mut` state plus a routing guard with `-> loop`. Labeled blocks `:name { … -> :name; }` are uncommitted
    (ADR-0052).
  - `seq { … }` for ordering, and pure fanout `x -> { -> a; -> b; }` (`docs/spec/mapal-as-implemented.md` §2.7).
  - size-generic functions `fn f<r, c>` (ADR-0047), and top-level bindings evaluated before the program runs
    (ADR-0048).
- **Captures.** `map` / `fold` bodies may read enclosing bindings. These are pure read captures, realized as broadcast
  edges; mutation of a capture and effects stay rejected (ADR-0027 D1-D3).
- **Immutability.** Bindings are immutable and there is no `const`. Only `mut` values change, and a rebind makes a
  fresh IR object: one definition per object (`docs/syntax.md`; `docs/spec/mapal-as-implemented.md` §2.2).
  `c[i] <- x;` is value-semantics `Update`: a fresh array with one slot replaced (ADR-0021; as-implemented §2.6).
- **Loops** are Elgot iteration in the partiality Kleisli category. Divergence is a defined outcome: the interpreter
  is fueled and returns `Diverged` instead of hanging (ADR-0002; as-implemented §2.5). Evaluation is guard-first: the
  continue branch is not evaluated on the exit trip (ADR-0016).
- **Effects** are threaded through a linear world token (`IoToken`), so effect order is dataflow, not scheduling
  (as-implemented §2.8; ADR-0013). The effects are `print` / `println`, `time` and `read` (`docs/STATUS.md`, "Effects").

## 3. Types

- Integers: `i32`, `i64`, `u8`. Floats: `f32`, `f64`. `bool`. Storage-only `bf16` / `f16`: no arithmetic, you
  convert with `to<bf16>` / `widen<f32>` (ADR-0043). fp8 formats appear in ADR-0051's format kinds.
- Tuples, named structs, and fixed arrays whose size is part of the type (`docs/spec/mapal-as-implemented.md` §2.1).
- Other integer widths are unknown types (L1102). `char` and function values do not exist (as-implemented §2.1).
- Array sizes are compile-time size expressions. A size-generic function compiles to one fixed-size function per size
  tuple (ADR-0047; `docs/syntax.md`).
- Index type: `i32` up to 2³¹ cells, `i64` past that (`CLAUDE.md` facts catalog, `Ty::index_ty`).

## 4. Memory model

- **What the user sees: nothing.** The source has no allocation, no pointers, no references and no lifetime
  annotations. The IR has no `Alloc`/`Load`/`Store`/`Free` ops (`docs/spec/mapal-as-implemented.md` §5.3, citing
  ADR-0013).
- **The guarantee is scoped.** ADR-0004 (E3) states no use-after-free, double-free, leak or heap race, with zero
  annotations, but only for "the first-order, non-cyclic dataflow core", and calls the full language open.
  `mapal-as-implemented.md` §5.3 adds that this scope currently contains zero heap operations, so the guarantee "holds
  vacuously" and `mapal-check` implements no E3 code. It reopens with the first heap-op ADR: dynamic arrays, ADR-0023,
  whose surface is still open.
- **Who allocates.** The backend and the runtime (`mapal-rt`):
  - Host values sit in per-object stack slots (`alloca`; registers after mem2reg). Large frames go to a per-call frame
    arena released at return (`docs/architecture-map.md`, Runtime objects: "per-object slot", "%Frame", "FrameSlot").
  - Big blocks (above a 256 KB threshold) of the entry function come from `mapal_rt_alloc`. They are released
    together by one `mapal_rt_free_all` at the last point that can read them. Source: the comment in
    `crates/mapal-rt/src/mem.rs` (lines 43-55, "ONE global mutex and a free-everything teardown") and `heap_teardown`
    in `crates/backends/llvm/src/func/core/ptrs.rs`.
  - Allocation failure aborts; it is not a language trap (`mem.rs`, `mapal_rt_alloc` doc).
- **Lifetimes come from facts.** `last_use_plan` gives each value's position, death point, whether it escapes, and
  loop-carried liveness over two iterations (`CLAUDE.md` facts catalog; `docs/architecture-map.md`, "LastUsePlan").
  Lifetime colouring packs buffers whose lifetimes do not overlap into shared bytes (architecture map: "Lifetime
  colouring of buffers", "First-fit interval colouring").
- **GPU residency.**
  - `ResidentPlan` decides per object: uploads, keeps, device-built producers, loop carries, the arena, units and
    merged launches. It "reads the graph facts and decides placement for every object; no data is moved that the
    facts do not require" (architecture map, `t-res.resident_plan`).
  - Each function gets one device arena slab (`cuMemAlloc`, 256-byte aligned) with lifetime-coloured offsets
    (architecture map, "device arena slab", "Arena").
  - Copies, in-place updates (`ResidentPlan::inplace`) and carry hand-off are rungs over `last_use_plan`,
    `residence_plan` and `access_plan` (`CLAUDE.md` facts catalog, backend row).
  - The user writes no device annotations. GPU compilation is selected with `--target=native-gpu`
    (`docs/getting-started.md`). The default target is `native` CPU (ADR-0038).
- **Measured footprint.** The Llama-3.2-1B run used 2.7–3.5 GB of GPU memory, "level with the leanest engines"
  (`README.md`, Results).

## 5. Safety

- **Bounds.** Indexing is bounds-checked. `bounds_proof` proves indices in bounds from signed ranges, guard
  conditions, loop counters and selecting folds, and a proven index drops its trap check (`CLAUDE.md` facts catalog,
  `bounds_proof`; architecture map, "Index with guard", `crates/backends/llvm/src/func/ops/index.rs`).
- **Traps.**
  - An index out of range or an integer divide by zero ends the process with exit 101. A failed `read` exits 103
    (architecture map, "Trap", "ReadFailure").
  - Probe p10 (§12): `mapal: trapped — array index out of bounds (ADR-0013).`, exit 101.
  - Device cells record a trap in a module trap word, raised at the next host checkpoint (`CLAUDE.md`,
    `trap_cell_plan`; architecture map, "module trap word").
  - Traps and divergence are outcomes, not panics (architecture map, Guarantees).
- **Guards gate their arms.** An untaken arm's work does not run, so a trap in it does not fire (`guard_plan`,
  plan-s39; as-implemented §2.4). ADR-0053 lists holes in this that predate it (nested re-close cascade, dead sinks,
  `LiftLoops`/CSE moving gated work). Its step 1 fixes most of them, uncommitted (ADR-0053, "Step 1 as landed",
  2026-12-04). It also records what is still open: a dead trap-capable line in an untaken arm still traps
  (`deadtrap.mapal`), and per-site trap positions after `Inline`.
- **Integer overflow wraps, but no ADR pins it.** The oracle uses two's-complement `wrapping_*`, and LLVM emits
  `add`/`sub`/`mul` without `nsw`. They agree "de facto", and wrap vs trap vs UB is unratified (as-implemented §5.2).
  Probe p11: `2147483647 + 1` prints `-2147483648`.
- **No data races by construction.** Pure fanout is the only parallel construct, and effects are forbidden in it
  (ADR-0003, enforced by T0201).

## 6. Parallelism: the compiler decides

- **The source never names a thread, stream, kernel or tile size** (`docs/philosophy.md`). Parallelism is the default
  for structurally independent pure work (as-implemented §2.7).
- **CPU.** `path_plan` gives independent tasks (a task DAG). The `mapal-rt` work-stealing pool runs them
  (`docs/STATUS.md` line 105, S24; architecture map: "Pool", "Run", "TaskDef"). Maps are threaded, vectorized and
  cache-blocked (`docs/STATUS.md`, "CPU backend"), and per-task core pinning was added in the Mojo gap fixes,
  uncommitted (`benches/results/evidence/local-rtx-5080/mojo-gap-fixes.md`, step 4).
- **GPU.** Kernels come from facts: `tile_plan` (sum-of-products sites), `cell_plan`, `unit_plan` (row-block groups),
  `stream_plan` (one pass over windows: attention, softmax), and fold combines (split-K, stream-K, atomics) (`CLAUDE.md`
  facts catalog).
  - Kernel boundaries are "a result, never a pass". There is no "fusion" concept (`CLAUDE.md`, Standing rules).
  - Merging, vertical and horizontal, is decided at compile time, with no runtime graph capture
    (`docs/philosophy.md`).
  - Tensor cores, `wgmma` and TMA are used where the part has them (`docs/STATUS.md`).
- **Placement today.** Rules over physical hardware properties (SMs, L2 bytes, bandwidths, measured rates) decide. The
  one-cost-model machine model (ADR-0050) is being built and is off by default (`docs/STATUS.md`, "Placement";
  `docs/target-specific.md` lists 167 rung flags still outside the model).
- **Determinism of effects vs numbers.** Effect order is fixed by the token. Float results may differ in the last
  bits between runs (§7).

## 7. The float face: correctness is the flow plus a bound

- **Correctness** (ADR-0049 D1-D4, accepted 2026-11-26): a program is correct when its flow is the dataflow and every
  value lies within the stated a-priori bound. Order is the compiler's (atomics, stream-K, split-K). Bits may differ
  between runs and targets. Bit-reproducibility is a development mode only.
- **The default face** (ADR-0040 D1-D2):
  - fma steps allowed, any order, full precision; the default never changes format.
  - The bound is `|out − exact| ≤ γ_{K+1}·M` with `M = |seed| + Σ|a_k·b_k|` (Higham Lemma 3.1).
  - Value gates check this bound, never bits.
  - Development modes: `--exact`, `--order=sequential`, and `--order=fixed`, the last replayed bit for bit by the
    interpreter.
  - No fast-math beyond `reassoc` / `contract` on the host, and none on the device (D4).
- **Past the range** (ADR-0040 amendment, 2026-12-03, uncommitted: `git status` shows ADR-0040 modified). The gate
  admits only the non-finite values a realization can actually produce (`FaceValues`, `face_admits`). This fixed the
  nightly macOS `-inf vs NaN` failure (§10).
- **Reduced precision is opt-in per product**: `: tf32 | f32`, `: bf16 | f32` (`docs/STATUS.md`, "Numbers";
  ADR-0041).

## 8. Targets

| target | state | source |
| --- | --- | --- |
| CPU via LLVM | working; LLVM IR text, needs clang; default target `native`; CI on `ubuntu-latest` and `macos-latest` (arm64) | `docs/getting-started.md`; ADR-0038; `.github/workflows/ci.yml`; `openspec/changes/value-gate-past-the-range/proposal.md` |
| NVIDIA GPU (LLVM NVPTX → PTX, CUDA driver) | working; value gates pass on RTX 5080, 3090, A100, 4090, H100 | `docs/STATUS.md`; `docs/performance/results.md` |
| CUDA C backend | a second emitter used as a differential check | `docs/architecture-map.md`, "CUDA backend" |
| Verilog / FPGA | placeholder crate, "not started" | architecture map, "Verilog backend"; `docs/STATUS.md` |
| AMD GPU | not supported; roadmap item 1 | `docs/roadmap.md` |
| ASIC | roadmap item 3 | `docs/roadmap.md` |
| Windows, multi-GPU, distributed | no mention found in the documents read *(inference: unsupported)* | — |

## 9. Tooling

- **Interpreter (the oracle).** `mapal run --interp`. It defines the language, and every backend is tested against it
  (`docs/STATUS.md`).
- **`mapal test`.** Compiled program against the interpreter, byte for byte, in the development modes
  (`docs/getting-started.md`).
- **`mapal repl`**, **`mapal dump-ir`** (stages, Mermaid diagrams), and `build` / `run`
  (`docs/getting-started.md`, "The command-line tool").
- **`mapal fmt`.** Four spaces, multiline braces, keeps comments; `--check`, `--stdout`, and stdin
  (`docs/getting-started.md`, "Formatting").
- **`mapal lsp`.** Definition, references, hover, rename, completion, diagnostics, semantic highlighting. Neovim and
  VS Code plugins load from disk; neither is published to a registry (`docs/getting-started.md`, "Editors").
- **Not present.** Modules, packages and a package manager (`docs/STATUS.md`: "modules" not in the language). No
  release.

## 10. Maturity

- **Tests.**
  - `docs/STATUS.md` (2026-11-27): "about 1,700 across the workspace; the GPU tests skip without a CUDA toolchain".
  - Session log: 1,731 tests in the per-push quick profile (`docs/sessions/2026-11-28-honest-results-split-archmap-ci.md`,
    line 24).
  - Static count in the working tree: `grep -rn '#[test]' --include='*.rs' crates | wc -l` gives 2048. This counts
    attributes; nothing was run.
  - Property tests over generated programs are the stated validation rule (`CLAUDE.md`, "Generic, proven on unseen
    cases").
- **CI per push.** `cargo fmt --check` plus `cargo nextest … --profile quick` on Ubuntu and macOS
  (`.github/workflows/ci.yml`, lines 43, 52, 67). The last push run succeeded on 2026-11-28 (`gh run list`). Note that
  `docs/STATUS.md` says "the full suite … per push", but the workflow runs the quick profile per push and the full
  suite nightly.
- **Nightly "Full tests"** (8 shards × 2 OS, `.github/workflows/full-tests.yml`). From `gh run list` and
  `gh run view --log-failed`:

  | date | result |
  | --- | --- |
  | 2026-11-28 | failure: macOS shard 2, `crates/backends/llvm/tests/narrow.rs:327`; Ubuntu shard 3, `crates/mapal-place/tests/props.rs:245` (`p2_large_grids`) |
  | 2026-11-29 | cancelled |
  | 2026-12-01 | failure: macOS shard 2, `narrow.rs:327` |
  | 2026-12-02 | failure: six macOS shards cancelled after about 5 h 38 m against a 340-minute limit *(inference: timeout)* |
  | 2026-12-03 | queued |

  The cause of the macOS failure: on arm64, clang fuses the default face's `contract` pair into `fmadd`. The program
  then prints `-inf`, where the exact face prints `NaN`. Both are legal, and the gate could not say so
  (`openspec/changes/value-gate-past-the-range/proposal.md`). The fix is the ADR-0040 amendment plus a new
  fused-emulator Linux leg in `full-tests.yml`. Both are uncommitted (`git status`; `git diff
  .github/workflows/full-tests.yml`). The nightly runs committed `main`, so it has not yet run the fix *(inference)*.
- **Uncommitted work.**
  - Size: `git status --short` lists 401 entries (271 modified, 116 untracked, 14 deleted). `git diff --stat` gives
    285 tracked files changed, +11,971 / −4,055.
  - It includes:
    - the Mojo gap fixes (window tiles, k-groups, host issue, CPU matmul pinning) and their evidence
      (`mojo*.md` untracked);
    - ADR-0052, labels and string guards, with its implementation (untracked `crates/mapal-lower/src/labels.rs`,
      `emit/labeled.rs`; the committed `docs/syntax.md` has neither form);
    - ADR-0053 step 1 (`crates/mapal-ir/src/algo/guard_own.rs`);
    - the past-the-range gate (`crates/mapal-interp/src/bound/`).
  - The user commits. Nothing is pushed (`CLAUDE.md`: "Never push").
- **Outside Core today.** Recursion (L1008), sum types / `Option` / pattern arms (P0105/P0106), dynamic arrays (P0104),
  closures and function values (L1105), string data (L1206), modules, `scan`, generics beyond sizes and formats
  (`docs/STATUS.md` line 29; `docs/decisions/README.md`, "Open": 0023, 0024, 0026, 0030, 0033-0036).
  Wrapping overflow is unpinned (§5).
- **Guard arms that cannot yet act.**
  - Effects in a value-position guard arm are rejected: L1404, "effectful operation in a Phi-position arm"
    (`crates/mapal-lower/src/emit/guards.rs`, `check_phi_arm`; probe p01).
  - The one-line guard `s -3-> { … }` is a parse error (P0115, probe p09).
  - ADR-0053 (accepted for slice 1, 2026-12-02) has landed only step 1 (ownership), uncommitted. Steps 2-6 remain:
    the token `Phi`, lowering of statement guards, backends, the one-line guard, docs.
  - Slice 2 covers arms that both act and give a value, and assigning an enclosing `mut`. Slice 3 covers `-> ret`
    from an arm and mid-body jumps.
  - Until then, effects in an arm are legal only in a loop's routing guard, or deferred into a loop's exit arm
    (ADR-0053 Context, D4).
  - The design-panel draft (`.claude/sprints/effectful-guard-arms/ADR-draft-effectful-guard-arms.md`, "proposed",
    numbered 0052) is the earlier text of ADR-0053. Its open questions Q1-Q3 were since decided (ADR-0053, "The user's
    answers").
- **Machine model** (ADR-0050): step 1, matrix products, is in progress and off by default (`docs/STATUS.md`,
  `docs/roadmap.md`).

## 11. Performance as measured (the documents' numbers; nothing here was re-timed)

Statistics rule. The CPU and Mojo tables report a median ratio with a 95 % bootstrap interval and Mann-Whitney p; a
side wins only when the interval excludes 1 and p < 0.05. The GPU suite classes each program as faster, level
(within the row's null or 5 %) or slower. No averages anywhere (`docs/performance/results.md`;
`benches/results/evidence/local-rtx-5080/mojo.md`).

### CPU: Threadripper 9970X, 32 cores / 64 threads at 4.5 GHz, 2026-11-28 (committed)

Source: `docs/performance/results.md`, "CPU against careful C++ and NumPy", and
`benches/results/evidence/local-rtx-5080/cpu/{shapes-fair,numpy-mt}.md`. Ratio = competitor ÷ Mapal, so above 1
means Mapal is faster.

| workload | 1 thread vs C++ | 1 thread vs NumPy (1 thread) | whole machine vs C++ |
| --- | --- | --- | --- |
| FIR 1M | 0.95× [0.94, 0.95] C++ faster | 6.23× [6.16, 6.24] | 0.94× [0.84, 1.07] no clear difference |
| conv2d 3×3 1024² | 1.52× [1.50, 1.54] Mapal faster | 23.76× [23.53, 24.06] | 0.94× [0.88, 1.07] no clear difference |
| saxpy 1M | 0.96× [0.93, 0.99] C++ faster | 2.09× [2.02, 2.14] | 0.95× [0.93, 0.99] C++ faster |
| sum 1M | 1.01× [0.99, 1.01] no clear difference | 4.31× [4.29, 4.35] | 0.44× [0.40, 0.46] C++ faster |
| transpose 1024² | 0.80× [0.79, 0.81] C++ faster | 5.21× [4.69, 5.37] | 0.92× [0.82, 0.98] C++ faster |
| gather 1M | 0.81× [0.81, 0.82] C++ faster | 1.42× [1.38, 1.44] | 1.26× [1.17, 1.35] Mapal faster |

Against multi-threaded NumPy (OpenBLAS 0.3.34), whole machine, NumPy ÷ Mapal:

| workload | ratio [95 %] |
| --- | --- |
| matmul 1024² | 1.09× [1.04, 1.16] Mapal faster |
| matmul 2048² | 1.57× [1.48, 1.61] Mapal faster |
| matmul 4096² | 0.62× [0.60, 0.64] NumPy faster |
| networks, width 512 | 1.25× and 1.33×, Mapal faster |
| networks, width 1024 | no clear difference |
| networks, width 2048 | 1.09× and 1.27×, Mapal faster |

Mapal's 64-thread sum being slower than its own one-thread sum is listed as open.

After the Mojo gap fixes (uncommitted tree, 2026-11-30, `mojo-gap-fixes.md`), NumPy ÷ Mapal reads 1.30 / 1.57 / 1.06
for matmul 1024² / 2048² / 4096², and 1.21–1.61 on the networks. That table prints no interval for the NumPy column.

### CPU against Mojo (Modular's `linalg` matmul and hand Mojo)

Source: `mojo-gap-fixes.md`, end check, 2026-11-30. Ratio = Mojo ÷ Mapal.

| workload | ratio [95 %] |
| --- | --- |
| matmul 1024² | 0.44 [0.42, 0.47] Mojo faster |
| matmul 2048² | 0.68 [0.68, 0.69] Mojo faster |
| matmul 4096² | 0.82 [0.81, 0.82] Mojo faster |
| networks 512 / 1024 | 0.42–0.58, Mojo faster |
| 2-layer network 2048 | 0.91 [0.91, 0.92], Mojo faster |
| 4-layer network 2048 | 1.03 [1.03, 1.04], Mapal faster |
| transpose, 1 thread | 1.07 [1.03, 1.09], Mapal faster |
| conv2d, 1 thread | 1.52 [1.48, 1.54], Mapal faster |
| FIR / saxpy / sum, 1 thread | 0.98 / 1.02 / 0.92 |
| FIR / conv2d / transpose / gather, whole machine | 1.78 / 1.17 / 1.56 / 1.89 |
| sum, whole machine | 0.41, Mojo faster |

Before the fixes (`mojo.md`, 2026-11-29), Mojo's CPU matmul led at every size (0.35-0.55). It runs at about 8.5
TFLOP/s at 2048², against Mapal's 4.7 and OpenBLAS's 3.7.

### GPU suite: 119 programs on five GPUs (2026-11-26 round, committed)

Source: `docs/performance/results.md`. Each program is compared against the fastest same-precision competitor among
cuBLAS, cuBLASLt, CUTLASS, PyTorch eager, `torch.compile` (with and without CUDA graphs), SDPA, FlashAttention-2/3,
FlashInfer, Triton, Liger and hand CUDA.

| GPU | faster | level | slower |
| --- | ---: | ---: | ---: |
| RTX 5080 | 46 | 43 | 30 |
| RTX 3090 | 39 | 30 | 50 |
| A100 | 57 | 11 | 51 |
| RTX 4090 | 49 | 24 | 46 |
| H100 | 30 | 8 | 81 |

- **Wins.**
  - Attention / softmax / long rows: faster on 9 / 9 / 12 / 12 / 5 of 14 programs.
  - Conv / FIR / elementwise: faster on 6 / 5 / 4 / 5 / 4 of 7.
  - The GPU order is RTX 5080 / 3090 / A100 / 4090 / H100.
- **Losses.**
  - GEMM cells and projections: slower on 15 / 22 / 24 / 19 / 39 of 46.
  - TF32 rows, mostly against cuBLAS: slower on 10-13 of 13 on every GPU.
  - bf16-weight LLM-layer rows against `torch.compile`: slower on 6-8 of 9.
  - H100: slower on 81 of 119 and on 8 of 14 attention programs.
- **Against cuBLAS on f32 GEMMs.** RTX 5080 session, 2026-11-29 (`mojo.md`): against the fastest non-Mojo leg of the
  29 f32 GEMM / MLP / fan rows, Mapal is within 5 % on 19, faster on 7 and slower on 3 (0.60-1.10). On `mm_4096³`,
  Mapal takes 3.85 ms; cuBLAS called from Mojo takes 3.49 ms and the suite's own cuBLAS leg 3.70 ms. No interval.

### GPU against Mojo / MAX (RTX 5080; `mojo.md` 2026-11-29 → `mojo-gap-fixes.md` 2026-11-30, uncommitted)

- **Rows with a like-for-like Mojo leg** (faster / no clear difference / slower, by interval + Mann-Whitney):
  58 / 5 / 45 before the fixes, 61 / 4 / 43 after.
- **Suite rule, Mojo legs included:** 27 / 41 / 52 → 32 / 43 / 45. Without the Mojo legs: 45 / 40 / 35 → 48 / 43 / 29.
- **Mapal faster** (before the fixes, `mojo.md`).
  - f32 GEMMs / MLPs against MAX's f32-accurate 3×TF32 path: 0.20-0.48. This is not against Mojo calling cuBLAS.
  - bf16 projections: faster on 14 of 16 (0.42-1.02).
  - Fan-in / fan-out and loops: 9 of 9.
- **Mojo / MAX still faster after the fixes.**
  - Step loops: 1.01-1.12 (decode is at its 4-launch host floor).
  - TF32 GEMMs (cuBLAS), LLM bf16 rows (MAX), and 4096-wide attention / softmax.
- **Caveat on the stencil wins.** The fixes turned conv / FIR wins to 0.39-0.83. These are wall times with Mapal's
  inputs L2-warm and Mojo's flushed. At equal L2 state, Mapal's conv / FIR kernels were still 1.3-1.6× slower than
  Mojo's (`mojo-gap-fixes.md`, after the targeted-rows table). `ew_4096` (0.33) is "not a kernel comparison": Mapal
  folds the index-function inputs into the kernel.
- **A MAX bug found.** MAX 26.7's split-K decode attention is wrong on `blkdec_b1_l4096` (`mojo.md`).

### Llama-3.2-1B, whole model (five GPUs, 2026-11-26; medians of 5, no intervals)

- **bf16, like for like:** Mapal is slower on all five GPUs. Per generated token: 1.06-1.57×. To first token:
  1.05-2.37× (`README.md`; `docs/performance/results.md` headline table).
- **f32 math:** Mapal is faster on every GPU, but this is not like for like. Mapal reads bf16 weights while the
  engines read f32 (`README.md`).
- **Footprint:** 2.7-3.5 GB of GPU memory.

## 12. What Mapal cannot express or compile today

Probe files are in `docs/notes/goose-comparison/probes/`. Each was run as
`mapal run --interp <file>` and the first output line is quoted. p04, p05 and p09 are deliberately invalid, so they
are exempt from `mapal fmt`. Every other probe passes `mapal fmt --check`.

| question | answer | evidence |
| --- | --- | --- |
| general systems code? | **no** | no pointers, heap or FFI. Effects are only `print`/`println`/`time`/`read`, and there is no file write (ADR-0053 D1: "no write builtin exists"). stdin is a future input-effect ADR (ADR-0035 D4) |
| recursion? | **no** | p02: `error[L1008] (lower) recursive call cycle: count -> count (recursion is out of Core)` |
| strings as data? | **no**: print, compare, match and `read` paths only | p03: `error[L1206] … a string is printed, compared or matched by a guard, never passed, stored or returned`. p12 (`s + "b"`): ``error[L1201] (lower) type mismatch: expected `str`, found `str` ``, a confusing message |
| string guard arms | **yes** (uncommitted) | p08 prints `10` |
| dynamic arrays / slices? | **no** | p04: ``error[P0104] (parse) dynamic array / slice types (`[T]`) are out of Mapal-Core`` |
| sum types / enums / Option? | **no** | p05 (`enum Shape {…}`): ``error[P0001] (parse) expected `;` after statement``, a generic parse error with no named post-Core diagnostic |
| function values / closures? | **no** (read-only captures in map/fold bodies only) | p06: ``error[L1105] (lower) function `inc` used as a value`` |
| effects in a map/fold body? | **no** | p07: `error[L1605] … its cells have no set order (they may run in parallel)` |
| effects in a guard arm? | **no**, until ADR-0053 slice 1 lands | p01: `error[L1404] (lower) effectful operation in a Phi-position arm` |
| one-line guard `s -3-> {…}` | **no** | p09: `error[P0115] (parse) anonymous block stage …` |
| nested loops via labels | **yes** (uncommitted) | p13 prints `36` |
| bounds trap | traps, exit 101 | p10: `mapal: trapped — array index out of bounds (ADR-0013).`, exit 101 |
| integer overflow | wraps (unpinned) | p11 prints `-2147483648` |
| dynamic data structures (lists, maps, trees, graphs)? | **no**: values are scalars, tuples, structs and fixed arrays | `docs/spec/mapal-as-implemented.md` §2.1 |
| early return or break from a loop? | **no**: an exit arm only; break is re-deferred | ADR-0052 D2 |

The examples run: `mapal run --interp examples/softmax.mapal` prints `0.6439143`.

## 13. Short answers along the comparison axes (Mapal side only)

| axis | Mapal |
| --- | --- |
| paradigm | dataflow over immutable values; map / fold / loop / guards / captures |
| allocation | none in the source; the backend and runtime allocate (stack slots, an entry-function arena, per-call frame arenas, one device slab per function) |
| lifetimes | inferred from `last_use_plan`, never annotated; the safety guarantee is scoped to a core that has no heap ops (ADR-0004; as-implemented §5.3) |
| safety | bounds-checked with proven checks dropped; traps exit 101; no data races (pure fanout only); integer overflow wraps, unratified |
| parallelism | implicit; CPU tasks, vectors and GPU kernels are chosen by the compiler from graph facts and hardware properties |
| numerics | correct within an a-priori bound, order free; bits are reproducible only in development modes |
| scope | numeric array programs; not a systems or general-purpose language today |
| maturity | research compiler, no release, about 1,700-2,000 tests, nightly CI red on committed `main` with the fix uncommitted, a large uncommitted layer |
