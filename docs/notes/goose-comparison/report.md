# Mapal and Goose compared: design, working parts, performance

Written 2026-12-04 for Mapal's author. The comparison treats both as general-purpose languages, as the author's framing requires: Mapal is meant to be a general language, portable to other hardware through backends and through builtins defined as a contract, a reference definition and per-target realizations. Where today's implementations do not overlap, this report says so and calls it implementation status, not a different niche. The designs are judged on the same workloads either way.

**Conventions.**
- `goose-src/…` is the Goose clone at the v2026.5 tag (`3fcfb2f`): `docs/notes/goose-comparison/goose-src`.
- Mapal paths are relative to the repository root.
- Sprint notes are cited by file name: `goose-design.md`, `goose-hands-on.md`, `goose-critiques.md` and `mapal-model.md`, all in this folder.
- **(inference)** marks my reasoning; everything else cites a file, a URL or a command.

**What I did.**
- Read the four sprint notes in full. Read these Mapal documents: `docs/philosophy.md`, `docs/roadmap.md`, `docs/target-specific.md`, and ADR-0004, 0023, 0026, 0035, 0045, 0046 and 0050. Read parts of ADR-0016, ADR-0021, the architecture map and `crates/mapal-rt/src/mem.rs`.
- Wrote three behaviour probes, `probes/r01_bfs_csr.mapal`, `probes/r02_bytecode_vm.mapal` and `probes/r02b_bytecode_vm_total_exit.mapal`. They are formatted with `mapal fmt` (`fmt --check` exit 0).
- Ran the probes on a copy of `target/release/mapal`, built 2026-12-04 03:56 from the uncommitted working tree, on the interpreter and as CPU builds (`nice -n 19 taskset -c 24-31,56-63`).
- **No timing was taken.** The machine is busy. Every number below is quoted from a source.

---

## 1. The answer

**Goose** is a CPU systems language that compiles a whole program to one C file.
- **Memory.** It has no heap. The compiler assigns bump-pointer data stacks the way registers are assigned, builds values in place at their destination, and stores variable-size records inline and packed.
- **What the programmer decides.** Where data lives: the owning scope, five array kinds, fixed- or variable-size enums, pools for lifetimes that do not nest, and a recursion shape that keeps growable data out of recursive calls.
- **Floats** are bit-exact: no contraction, and sums stay in order.
- **Parallelism** is explicit share-nothing workers.

**Mapal** is a dataflow language. The compiler decides threads, vectors, GPU kernels, buffer reuse and in-place writes from graph facts and hardware properties. A result is correct when it lies within a bound stated in advance.
- **Today** it compiles only numeric programs over fixed-size arrays: no recursion, no strings as data, no sum types, no run-time-sized arrays (`docs/STATUS.md:29`), and no FFI or file write (`mapal-model.md` §12).
- **Its general-purpose data story is mostly unwritten.** ADR-0023 (dynamic arrays) is accepted but scheduled post-M5, with its surface, growth and naming still open (`docs/decisions/README.md:78`). ADR-0026 (sums) is a candidate. Recursion is recorded only as "a CPU-only Core+1 feature" (`docs/decisions/ADR-0001-flow-core-scope.md:43-44`); no ADR covers recursive types (ADR-0026:78).

**Performance verdict.**
- **Data-parallel numeric work: Mapal.** Its design reaches much higher: all cores, vectorized and reassociated float reductions, FMA, and the GPU. Mapal is also the only one of the two measured there, with intervals.
- **Allocation-heavy, pointer-rich and string work: Goose.**
  - Its design is ahead of Mapal's as the ADRs are written today: ADR-0023 frees through `flow_alloc`/`flow_free`, thin over Rust's allocator, at death points (ADR-0023:24), and ADR-0026 stores every sum as a tag plus a slot as wide as its largest variant (ADR-0026:54).
  - Goose is also the only one that runs these programs. Its own gains are self-reported and close to its stated noise: a median of 1.10–1.14× and a geomean of 1.13–1.19× against best safe Rust, MSVC/clang (`goose-critiques.md` §1.3).
  - Mapal's facts could plausibly derive Goose's stack discipline without asking the programmer (inference, §2.4), but nobody has designed that. Where lifetimes do not nest (LRU, caches, graphs with deletion), neither design is automatic.
- **Plain scalar code: roughly level by design** (inference). Both end in an optimizing C or LLVM backend.
- **Conditions.**
  - Goose's numbers are best-of-3 runs on one Windows machine with no core pinning.
  - Mapal's CPU and Mojo tables are medians with bootstrap intervals and Mann–Whitney p. Its GPU suite uses a null-or-5 % rule, and its Llama and cuBLAS figures are medians without intervals (`mapal-model.md` §11). The post-fix Mojo comparison was run on the uncommitted tree.
  - Neither has been run on the other's workloads. Section 6 gives a head-to-head that would settle it, with outcomes predicted in advance.

---

## 2. Design side by side

### 2.1 The table

| | Goose | Mapal |
|---|---|---|
| Problem it says it solves | "A memory-safe systems language with no heap allocator, garbage collector, or lifetime annotations" (`goose-src/README.md:9-11`). Priorities: "Speed, Safety, Expressiveness" (`goose-src/docs/goose_spec.md:32`) | "You write what the data is and how it flows; the compiler works out how it runs: on the CPU, on the GPU, and across both" (`docs/philosophy.md:3-5`). Hardware is described as facts, and "adding a chip, a vendor or an ASIC is describing it as facts" (`docs/philosophy.md:24-32`) |
| Paradigm | Imperative, value-semantic, expression-oriented, whole-program, monomorphized. No closures as objects, no function pointers (`goose_spec.md:2992-2996`) | Dataflow statements `x -> f -> y;` over immutable values: `map`, `fold`, loops, guards, read-only captures. One definition per object; `c[i] <- x` makes a fresh array (ADR-0021, `mapal-model.md` §2) |
| Data | Packed structs; five array kinds (`T[k]`, `T[]`, `T[..k]`, `T[>..]`, `T[>..<]`); enums in fixed or variable mode; `u8` arrays as strings; transparent references; relative references of 1, 2, 4 or 8 bytes or a varint (`goose_spec.md:272-284, 331-344, 567-590, 635-642, 843-849`) | Scalars `i32 i64 u8 f32 f64 bool`, `bf16`/`f16` storage, tuples, structs, arrays whose size is fixed at compile time. Nothing else (`mapal-model.md` §3) |
| Memory model | N data stacks, one bump pointer each. At most one growable value per stack, always on top. Freed in one store at scope exit (`goose_spec.md:92-115`) | Nothing in the source. The backend allocates stack slots, frame blocks and entry blocks; lifetimes come from `last_use_plan`; buffers whose lifetimes do not overlap share bytes (first-fit interval colouring, `crates/backends/llvm/src/func/resident.rs:486`); a GPU function gets one arena slab (`docs/architecture-map.md:2765-2766, 3206-3207`) |
| Who decides where data lives | **The programmer.** "You must think about where data lives (owner + scope)"; pools for lifetimes that do not nest (`goose-src/README.md:424-438`) | **The compiler**, from death points, escapes and loop-carried liveness (CLAUDE.md facts catalog, `last_use_plan`). Proven only for fixed-size acyclic data (ADR-0004) |
| Safety | No out-of-bounds access, no wrong-type access, no dangling references. Not covered: aliasing, stale pool reads, integer wrap in release, C code (`goose_spec.md:32-37, 4122-4126, 2233-2246`). Three open use-after-free reports the checker accepts (GH#424, #425, #429; `goose-critiques.md` §3.2) | Bounds checked, with proven checks dropped (`bounds_proof`); traps exit 101; no data races, because pure fanout is the only parallel form (ADR-0003). The memory guarantee is "vacuous": the language has no heap operations yet (ADR-0004; `mapal-model.md` §4). Integer overflow wraps but no ADR fixes it (`mapal-model.md` §5) |
| Parallelism | `thread_fn` workers compiled as separate programs, flat values copied through typed queues; no shared-memory parallel loop (`goose_spec.md:4663-4759`; `goose-src/docs/design/child_threads.md:43`) | Implicit. `path_plan` tasks on a work-stealing pool; threaded, vectorized and cache-blocked maps; GPU kernels from `tile_plan`, `unit_plan` and `stream_plan` (`docs/STATUS.md` table; CLAUDE.md facts catalog) |
| SIMD | Left to the C compiler. `simd fn` multiversioning works under clang on x86-64 only (`goose_spec.md:3652-3668`) | LLVM vectorizes, and the compiler makes it legal by reassociating within the bound (ADR-0040, ADR-0049) |
| GPU, accelerators | Its own code cannot run on a GPU. The `gfx` module dispatches GLSL compute shaders (`goose-src/docs/stdlib.md:1775-1788`); compiling Goose to GPU is a deferred proposal (`goose-src/docs/design/llm_frontier.md:1473-1519`) | NVIDIA through NVPTX and the CUDA driver. ASIC, AMD and FPGA are designed for (ADR-0046 D5-D7, ADR-0050 D7, the ADR-0023 amendment) but not built (`docs/roadmap.md`) |
| Compilation | Whole program to one C file, built by MSVC, clang or gcc at `-O2`; TinyCC JIT for `goose run` (`goose-src/docs/command_line.md:140-164`) | Whole program to LLVM IR text, built by clang; PTX for the device; the interpreter is the reference (`mapal-model.md` §8-9) |
| Floating point | Bit-exact. Contraction is off in the whole translation unit and sums stay in order; FMA only through an explicit `mul_add` (`goose-src/docs/implementation.md:6330-6356`) | Correct within an a-priori bound; the compiler picks the order; FMA allowed; bit-exact runs are a development mode (ADR-0049 D1-D4, ADR-0040) |
| Effects, I/O | `os`, `csv`, `json`, `regex` modules, files, argv; no networking or subprocesses (`goose-design.md` §8) | `print`/`println`, `time`, and `read` of raw arrays whose size the program states. No file write, no stdin; `main` takes no parameters (ADR-0045:20; `mapal-model.md` §12) |
| FFI and hooks | `extern fn` to C, dynamic externs, `export fn`, shared libraries (`goose_spec.md:3440-3460, 3591-3600`) | No user FFI. Builtins are a contract, a reference definition from plain operations, and per-target units or definitions declared as data inside the compiler (ADR-0046 D3-D7) |
| Errors | `return E from f`, checked statically (`goose_spec.md:3402-3420`) | Traps (exit 101), and `read` failure (exit 103). Checked errors through sums are planned only (ADR-0023 amendment, ADR-0026 D6) |

### 2.2 The bets

**Goose bets four things** (inference, from the sources cited above):
1. Programmers will decide owners, scopes and pools in exchange for no allocator and inline layout.
2. Data layout beats code generation; the C compiler does the rest.
3. Bit-exact floats and share-nothing threads are worth what they cost in throughput.
4. A 64-bit address space with lazy commit is universal enough. wasm is a proposal that is not implemented (`goose-src/docs/design/wasm.md`); the author calls 32-bit "very tight" (`goose-critiques.md` §2.1).

**Mapal bets four things:**
1. Graph facts plus hardware properties decide placement, parallelism and memory better than a programmer, on every target (`docs/philosophy.md`; ADR-0050 D1).
2. Defining correctness as a bound buys the freedom to reorder (ADR-0049).
3. Value semantics with no aliasing make every placement legal. ADR-0035 says the IR "has no aliasing, so what must be transmitted … is an exact reachability answer" (ADR-0035:28-29).
4. The data side can be added without breaking bets 1–3: run-time sizes, sums, recursion, strings, maps. **This bet is unproven.** ADR-0004 itself calls whole-program lifetime inference over closures and cyclic data "historically treacherous", citing Tofte–Talpin (`docs/decisions/ADR-0004-memory-guarantee-scope.md:7-15`).

**Judged as general-purpose languages** (inference):
- Goose is narrow in hardware but broad in data, with documented holes: no resizable value inside an array or a growable parent (GH#100), no random index into arrays of variable-size elements, pool slots that read the next owner's data, no closures or dynamic dispatch beyond ADT tags (`goose-src/README.md:424-438`; `goose-critiques.md` §2.1). Mapal is broad in hardware, in design and on NVIDIA in practice, but its data side is a set of candidates.
- A general language needs both. Each project's gap sits where the other is strong.

### 2.3 Goose's home workloads in Mapal's model

| workload | Goose today | Mapal today | Mapal's written design | What Mapal's facts could do (not designed) |
|---|---|---|---|---|
| Strings (strlist, words, respond) | `u8` arrays. `str(...)` builds in place, even inside `push` (`goose_spec.md:663-666`). The hands-on p4 program ran first time (`goose-hands-on.md` §6) | Print, compare and match only: L1206; `s + "b"` gives the confusing error "expected `str`, found `str`" (probes p03 and p12, `mapal-model.md` §12) | No string ADR among those I read. Strings as dynamic arrays of `u8` would rest on ADR-0023 (inference) | Concatenation as a fresh value written in place when the left operand dies at the join: the existing dead-source rule (`in_place_source`, `crates/backends/llvm/src/func/ops/misc.rs:372-388`) extended to growth |
| Variant records (records, interp nodes) | Variable-mode enums at each variant's own size; 5- and 9-byte nodes against 12 bytes (`goose-src/bench/results.md:685-697`) | None: `enum` gives the generic parse error P0001 (probe p05) | ADR-0026 (candidate): tag plus a slot as wide as the largest variant, no recursion, strict select with a zero payload (`docs/decisions/ADR-0026-coproducts-sums-candidate.md:28, 34, 54, 78`). That is Goose's *fixed* mode, so it would give up Goose's largest memory win (records 3.7× against expert C++) | Pack an array of sums by variant size where every consumer reads it in order (`map`/`fold`), and use fixed slots where something indexes it. This is Goose's per-use-site choice made from access facts |
| Trees (tree, bintrees, sexp, scene) | Pools and typed relative references; recursion allowed if no growable local lives across the recursive call (`goose_spec.md:3126-3200`) | No recursion (L1008, probe p02) and no recursive types | None. ADR-0001 records recursion as "a CPU-only Core+1 feature" (ADR-0001:43-44). ADR-0026 says "tree types need the heap/cycle story and are their own ADR" (ADR-0026:78); ADR-0004 keeps an explicit reference-counting annotation for cyclic types (ADR-0004:24-25) | Trees as node arrays with child indices, the arena-and-indices form, once dynamic arrays exist. Recursion needs its own ADR |
| Interpreters (interp, calc) | Case functions through jump tables; `return from` (`goose-src/README.md:206-216`) | Fixed-array bytecode loops run in a state-machine form only. Probe r02b prints 35 interpreted and compiled. Multi-way routing is out of Core (L1409). The loop's exit value is evaluated on **every** trip, so r02 traps (exit 101) reading `stack[sp - 1]` while `sp = 0`. This is documented behaviour: "evaluate only the decision + exit cone" each iteration (`docs/decisions/ADR-0016-loop-guard-first-evaluation.md:56-63`; `docs/spec/mapal-as-implemented.md:98-103`) | Sums with pattern guards (ADR-0026 D3) | Gated arms (`guard_plan`) already skip untaken work (`examples/calc.mapal:12-15`), which is the jump-table analogue. ADR-0026 D4's "strict select" predates gating and reads as stale (inference) |
| LRU | `slot_pool` or links inside a pool. Self-relative links cost 1.5× against indices (`goose-src/bench/results.md:935-975`) | Not probed. It would need open addressing plus index links in fixed arrays, with every conditional write expressed as a select (see r01) | No map or hash ADR | In-place `Update` plus `write_delta`: a trip writes a few cells and only those move |
| Graphs (graph) | CSR or linked. Index types prove a loaded index once (`goose_spec.md:1118-1125`) | Fixed-size CSR BFS runs: r01 prints 22, interpreted and compiled. It uses uncommitted labels, and each conditional update must be written as a value guard choosing what to write, because a guard arm cannot assign an enclosing `mut` and a nested guard cannot route a loop | Run-time sizes need ADR-0023 | A range fact on array *contents* (every element below `v`, proven once at the producer or by one check) would remove the checks on loaded indices. Goose gets this from index types; Mapal's `bounds_proof` has no such fact today (inference) |

Run-time sizes cut across every row. Mapal array sizes are compile-time expressions, and even `read` needs the size in its type annotation (ADR-0045 D1-D2). A Mapal program cannot process a file or input whose length it does not know. Goose's hands-on matmul took `n` from argv (`goose-hands-on.md` §6, p2b). For a general-purpose language this is the largest single gap, ahead of strings and sums (inference).

### 2.4 Can Mapal's facts give Goose's memory behaviour without the programmer deciding?

Each Goose mechanism, set against the Mapal fact that could produce it:

| Goose mechanism (the programmer decides the scope; the compiler checks) | Mapal fact or code today | Status |
|---|---|---|
| Free in one store at scope exit; stacks reused by sequential lifetimes, "as registers are assigned" (`goose_spec.md:4376-4392`) | `last_use_plan` gives exact death points, which come no later than scope exit. First-fit interval colouring packs buffers into one slab (`crates/backends/llvm/src/func/resident.rs:486`; `crates/backends/llvm/src/func/resident/arena.rs:52`), and loop buffers are coloured across the back edge (`crates/backends/llvm/src/func/frame/loop_buffers.rs:6-10`) | **Exists for fixed sizes.** Colouring computes byte offsets, so sizes must be known |
| No allocator call on the hot path | GPU: one slab per function. CPU: the entry function's big blocks are allocated once and freed together (`crates/mapal-rt/src/mem.rs:43-65`). A non-entry function's big blocks are a separate `alloc::alloc` **per block per call**, released LIFO by mark (`mem.rs:141-172`), and a fresh block's pages fault and are zeroed on every call. `reside` touches one byte per 4 KiB page (`mem.rs:102-114`); it moves that fault cost, measured at "~0.10 ms warm / 0.30 ms cold per 4 MB", ahead of the timed work rather than adding to it (`mem.rs:80-98`) | **Partly.** The frame discipline is already a stack, but it is backed by the general allocator, and a fresh block's pages fault again on every call. Goose's stacks stay committed (`goose_spec.md:84-88`). The cost per call is unmeasured (inference) |
| Built in place at the destination, through calls; variable-size results return only lengths (`goose_spec.md:1402-1412, 2810-2868`) | Fixed-size outputs are already written into the caller's storage (`mem.rs:163`). `emission_plan` dissolves products into views. An `Update` writes in place when the source is proven dead (`misc.rs:372-388`) | **Exists for fixed sizes.** Destination passing for run-time sizes is not designed |
| Growth by bumping the top of a stack (`goose_spec.md:1558`) | Nothing. ADR-0023 leans to "fixed-but-unknown, growth ops never" (`ADR-0023:56`); its Q2 is still open | **Not designed.** With immutability, `push` is an `Update` that makes a fresh array one longer. When the old array dies at the push and sits on top of its own stack, the fresh array *is* the old one bumped: Goose's growth, with no annotation (inference) |
| One growable value per stack, stacks assigned statically | Colouring by (birth, death, bytes) exists | **Not designed.** For run-time sizes, colour into *stacks* rather than offsets: same intervals, LIFO within a colour. ADR-0023 D6 chose `flow_alloc`/`flow_free` at the death point instead (`ADR-0023:24`) |
| Recursion may not keep a growable local alive across the recursive call (`goose_spec.md:3126-3152`) | No recursion | **Mapal's semantics might help here** (inference, low confidence). Goose's stated reason is the stack count: each non-fixed local holds a data stack of its own, so one in scope at a recursive call would need a stack per activation (`goose_spec.md:3141-3146`). Goose already lets a finished variable-size value be buried (`goose_spec.md:92-115`, invariant 4). A Mapal value is immutable once built, so finished values could share one stack in LIFO order across activations; values still under construction across a recursive call stay the hard case. ADR-0001 plans recursion for the CPU only (ADR-0001:43-44) |
| Pools for lifetimes that do not nest (LRU, caches, graphs with deletions) | No references at all | **No help from facts.** Without references, a structure with deletions is index arrays plus a free list, and the programmer writes that list. Goose ships it as a library (`slot_pool`); Mapal cannot, because it has no generics beyond sizes and formats (ADR-0024 is a candidate). Critics say Goose users "end up writing malloc" (`goose-critiques.md` §2.2); a Mapal programmer would write it on arrays |
| Variable-size inline layout, packed structs, narrow relative links | Layout is invisible in Mapal source, so the compiler may choose it. GPU code already narrows indices to 32 bits where the range fits (`idx32`, `docs/target-specific.md:13`) | **Not designed, but it fits the thesis.** Choose packing from access facts (in-order consumers only) and link width from `bounds_proof` ranges, where Goose has the programmer write `Shape..` and `T&<u16>` (inference) |

**Verdict on axis (a)** (inference):
- **Where lifetimes nest, Mapal's facts are a stronger basis than Goose's scopes.** Death at the last use can free earlier than scope exit, though in a bump-stack realization that reclaims memory only when the dead value is on top of its stack or alone in its colour (inference); in-place proofs need no `copy`/`move` vocabulary. Goose's own prior-art section says it found no precedent for statically assigned stacks (`goose-src/docs/design/prior_art.md:439-455`). Assigning them from interval colouring is something Mapal's machinery is already shaped for.
- **The plan that is written goes another way.** ADR-0023 frees through `flow_alloc`/`flow_free` at the frontier and leans against growth (Q2 open); ADR-0026 fixes payload size; ADR-0023 rejects reference counting (`ADR-0023:62`); no ADR covers recursive types. Built that way, Mapal would pay a general-purpose allocator call where Goose pays a bump, and would store variants at full width where Goose stores them packed.
- **Where lifetimes do not nest, neither design is automatic.** Goose hands the work to a library; Mapal, with no generics, would hand it to every program.
- **A cost that would be invisible.** Value semantics hide copies. When a death-point proof fails, for example because the old version is read again later, an O(1) `Update` silently becomes an O(n) copy. Goose makes every copy explicit (`goose_spec.md:1203-1271`). Mapal has no per-line report of these decisions in the documents I read; see §5.

### 2.5 Portability (axis c)

| | Goose | Mapal |
|---|---|---|
| Mechanism | One C file. Anything with a C compiler and a 64-bit OS that can reserve address space: 2 GB per stack, 1 MB gaps, a 32 TB budget, at most 1024 stacks (`goose_spec.md:4417-4444`) | Backends plus builtin hooks. Each builtin is a contract plus a reference written in plain operations, so a target with no float unit "still has every builtin" (ADR-0046 D4, lines 56-60). Units and definitions are declared per target as data (D5, D7). The machine model treats hardware as facts and a new target as a translation plus a lowering (ADR-0050 D1, D7). Storage is a per-backend store (the heap on a CPU, a device pool on a GPU, a fixed-capacity store on an ASIC or FPGA) whose allocation is fallible and must be handled through a sum (ADR-0023:75-86); accepted, unbuilt, and dependent on ADR-0026 |
| Runs today | Prebuilt for Windows x64, Linux x64 and macOS arm64/x64; Homebrew (`goose-src/README.md:444-467`). Ran here (`goose-hands-on.md` §2) | Linux and macOS arm64 CPUs through LLVM (CI); NVIDIA GPUs, value-gated on five parts. No Windows in any document read; AMD is roadmap item 1, ASICs item 3; Verilog is an empty crate (`mapal-model.md` §8) |
| Accelerators | None for its own code: GLSL through `gfx` | NVIDIA built; everything else designed only |
| What blocks the next target | The memory model assumes a flat virtual address space, transparent machine-address references and lazy commit. That rules out wasm32, 32-bit embedded and memories that are not one address space; the GPU proposal lists the mismatches (`llm_frontier.md:1473-1519`) (inference on the general claim) | No user FFI: hooks are written inside the compiler. External backends (ADR-0030) and co-execution (ADR-0035) are unscheduled candidates. 167 rung flags still sit outside the machine model (`docs/target-specific.md:14`) |

Verdict (inference):
- **Today Goose is more portable across CPUs and operating systems.** It also carries the general-purpose hook Mapal lacks, a C FFI.
- **Mapal's design is more portable across kinds of hardware.** It has no aliasing and no addresses, its builtins have reference definitions, and its stores are per backend. Goose's design cannot follow there without changing its memory model.
- **Mapal's portability claim beyond NVIDIA is a design claim until a second backend exists.** ADR-0050's own test of that claim is whether `docs/target-specific.md` shrinks as targets are added.

---

## 3. Working parts: maturity matrix

| | Goose v2026.5 | Mapal (HEAD `d671a479` + uncommitted tree) |
|---|---|---|
| Release | v2026.5, 2026-12-02, checksummed (`gh release view`; `goose-hands-on.md` §1) | None. Research compiler (`docs/STATUS.md`) |
| Builds and runs here | Yes. 27 of 27 non-graphics samples pass when built, 25 in the JIT; all 16 benchmarks match the C++ and Rust checksums at two sizes (`goose-hands-on.md` §3, §5) | Yes. The interpreter and CPU build ran r01 (22) and r02b (35); r02 traps as documented (this report). The other probes are in `mapal-model.md` §12 |
| What broke when tried | Compiler segfault on `test/optimizer/optimize.goose` at `-O1`/`-O2`; one wrong diagnostic; `1 + if …` rejected without parentheses; six natural shapes rejected, each a documented limit (`goose-hands-on.md` §4, §6) | Recursion, strings as data, `enum`, dynamic arrays, function values, effects in maps or arms, one-line guards (`mapal-model.md` §12). Multi-way loop routing (L1409, r02 first draft). Conditional writes to state need selects (r01). An exit value must be in bounds on every trip (r02) |
| Tests | A subset of the fixtures, run here in the JIT and as native builds plus the parse and typecheck error sets: 3,297 checks ok, 5 failed, 6 skipped. Of the failures, 2 checks are a harness mistake and the rest are 2 real compiler defects (a segfault at `-O1`/`-O2`, a wrong diagnostic) (`goose-hands-on.md` §4) | About 1,700 per `docs/STATUS.md`; 2,048 `#[test]` attributes in the tree (not run; `mapal-model.md` §10). Property tests over generated programs are the stated rule (CLAUDE.md) |
| CI | **Red on the release commit**: baseline jobs on all three OSes, ASan+UBSan and tree-sitter (https://github.com/aardappel/goose/actions/runs/46985543444/job/143838138327) | **Nightly red on committed `main`** on 2026-11-28 and 2026-12-01; 2026-12-02 likely timed out. The fix exists but is uncommitted. The per-push quick profile passed on 2026-11-28 (`mapal-model.md` §10) |
| Uncommitted or unreleased work | None found beyond the tag | 401 `git status` entries, +11,971/−4,055 lines (Mojo gap fixes, ADR-0052 labels and string guards, ADR-0053 step 1) (`mapal-model.md` §10) |
| Platforms | Prebuilt for Windows x64, Linux x64, macOS arm64 and x64 (`goose-src/README.md:444-467`) | Linux and macOS CPUs; NVIDIA GPUs (5 parts gated) |
| Tooling | run, build, check, format, lsp, toolchain, debugger, tree-sitter, packages from git, `--bce-lines`, `--stats`, `checkfree` (`goose-design.md` §8) | interpreter (the oracle), build, run, test, dump-ir, fmt, repl, lsp; Neovim and VS Code plugins, neither published (`mapal-model.md` §9). No packages or modules |
| Standard library | std, dictionary, slot_pool, slice_pool, vec, mat, math, os, binary, base64, csv, json, regex; gfx, audio, physics, ui (`goose-design.md` §8) | Builtins only: `exp`, `sqrt`, `sin`, `cos`, `iota`, `fill`, `widen`, `to`, `zip`, `enumerate`, `read`, `time`, `print`/`println` (`docs/STATUS.md:139-142, 237, 247`; ADR-0046; ADR-0051) |
| Documentation | Spec ("v4 draft", `goose_spec.md:1`), tutorial, reference. Headline numbers disagree between README, tutorial and the generated report; a wrong C++ claim remains in `tutorial.md:51` (`goose-critiques.md` §1.1, §3.3) | 53 ADRs, a spec of the language as implemented, an architecture map. `docs/STATUS.md` says the full suite runs per push, but the workflow runs the quick profile (`mapal-model.md` §10) |
| Who wrote it | Designed by van Oortmerssen; "produced almost entirely with AI" (`goose-src/README.md:617-624`). 1,290 commits since 2026-08-30; about 78k lines of C++ in `src/` (`goose-critiques.md` §3.1) | One human author. `git log --format='%b' \| grep -c -i 'Co-Authored-By: Claude'` → 937 of 989 commits (`git log --oneline \| wc -l`); first commit 2026-06-11. Crates hold 262,572 lines of Rust including tests (`find crates -name '*.rs' \| xargs cat \| wc -l`). The same AI-authorship question raised against Goose applies here |
| Outside users and review | 4,023 stars; HN threads; one arXiv study; open soundness bugs reported by users (`goose-critiques.md` §1.10, §3.2, §4) | None found in the documents read |

Reading (inference):
- **Goose is further along as a usable general language.** You can write, build, ship and call out to C today.
- **Mapal is further along as a measured optimizing compiler.** It has value gates on five GPUs, intervals, and an evidence pass.
- **Both shipped or sit on a red test suite.** In Mapal's case a fix waits in a large uncommitted layer.

---

## 4. Performance by workload class

Each class gives the deciding mechanism, the evidence that exists, a **by-design** verdict (what each design can reach) and an **as-implemented** verdict (what exists today), with a confidence level.

### 4.1 Scalar systems code (branchy integer code, small calls, state machines)

**Mechanism.**
- *Goose:* C through `cc -O2`. Interprocedural bounds-check elimination with `checkfree` (`goose_spec.md:3718-3767`, 4465-4520). Exact-width integers. A `return from` costs one load and a branch per call on the propagation path (`goose_spec.md:5223-5229`). No `restrict` (`goose-hands-on.md` §7).
- *Mapal:* LLVM. `bounds_proof`; no aliasing, so no-alias information is available. But: no multi-way loop routing (L1409), conditional state writes become selects (r01 writes `dist[w]` and `queue[at]` on every edge), the exit cone is evaluated every trip (ADR-0016), and `Update` copies when a death proof fails.

**Evidence.**
- Goose: `calc` 0.91/0.89 against Rust, attributed to the `return from` discriminant and varint decoding (`goose-src/bench/results.md:985-987`).
- Mapal: none in this class.

**Verdicts.**
- **By design: about level.** Both reach an optimizing C or LLVM backend. Mapal's no-aliasing is a plus, Goose's visible layout and direct dispatch are pluses, and Mapal's select-written state and eager exit cone are costs. Confidence: medium.
- **As implemented: Goose.** Mapal expresses only fixed-size state machines (r01, r02b). Confidence: high.

### 4.2 Allocation-heavy, pointer-rich code (strings, records, trees, interpreters, LRU, graphs, JSON)

**Mechanism.**
- *Goose:* bump stacks with no capacity check, values built in place, variable-size packed records, narrow links, teardown in one store (`goose_spec.md:92-115, 1402-1412`; `goose-src/README.md:34-37`).
- *Mapal, as written:* `flow_alloc`/`flow_free` over the general allocator at the frontier (ADR-0023 D6), sums at the largest variant's size (ADR-0026:54), growth leaned against (ADR-0023 Q2, open), no recursive types.

**Evidence: Goose only.**
- Geomeans against expert C++ 1.24/1.26 and against best safe Rust 1.13/1.19, MSVC/clang (`goose-src/bench/results.md:68-86`).
- Medians 1.17–1.19 and 1.10–1.14; 6 of 16 Rust rows inside ±10% (`goose-critiques.md` §1.3).
- The project says differences under about 10% are noise, and the malloc-bound rows move by up to 23% (`goose-src/bench/results.md:1023-1031`).
- Method: best of 3, no pinning, one Windows machine, the fastest Goose variant chosen per row, no mimalloc or jemalloc row though its own plan asks for one (`goose-src/bench/summary.md:58-71`; `goose-src/bench/design.md:182, 188`).
- One commenter reports LLM-optimized safe Rust beating Goose on `records` (0.54×) and `graph` (0.75×). These numbers are unverified (`goose-critiques.md` §1.6).
- The memory wins rest on a few rows; the median row uses the same memory (`goose-critiques.md` §1.3).

**Verdicts.**
- **By design: Goose**, against Mapal's designs as written. Confidence: high.
- If Mapal adopted the stack realization of §2.4 and fact-chosen layouts, it could reach Goose on nested-lifetime workloads, and might beat it on peak memory where an earlier death lets a stack top rewind sooner. Mapal could also run independent builds, such as bintrees' separate trees, on several cores without explicit workers. Confidence: low; none of it is designed.
- **As implemented: Goose.** Mapal cannot express these programs. Confidence: certain.
- Goose's margin over careful Rust is small and self-reported. Against arena or index-based Rust it is probably near 1.1× (inference from its own medians).

### 4.3 Data-parallel array code on the CPU (maps, reductions, stencils, GEMM, MLPs)

**Mechanism.**
- *Goose:*
  - One core unless the programmer writes `thread_fn` workers. Queues copy, and Goose's own measurement shows 8 queue workers slower than one core on a 128 MB transform: 418 ms against 151 ms. Shared-memory `par for` is a research note (`goose-src/docs/design/child_threads.md:43, 127-138`).
  - Float sums stay in sequential order and contraction is off (`goose-src/docs/implementation.md:6330-6356`).
  - Clang reports "cannot prove it is safe to reorder floating-point operations" on every float sum in the four hands-on programs.
  - `goose build` uses gcc `-O2` with no `-march` here, which leaves the matmul inner loop, the f32 map and `scale_add` scalar (`goose-hands-on.md` §7).
  - `simd fn` measured 1–4%, within noise (`implementation.md:6378-6390`).
- *Mapal:* threads, vectors, cache blocking and reassociation within the bound, all automatic (ADR-0040, ADR-0049).

**Evidence.**
- *Mapal* (`benches/results/evidence/local-rtx-5080/cpu/shapes-fair.md`, Threadripper 9970X, medians of 31, intervals):
  - Against NumPy/OpenBLAS: matmul 1.09× [1.04, 1.16] and 1.57× [1.48, 1.61] faster at 1024² and 2048²; 0.62× [0.60, 0.64] at 4096², whole machine (`cpu/numpy-mt.md:17-19`).
  - Against careful C++ on one thread: conv2d 1.52× faster; FIR 0.95×, saxpy 0.96×, transpose 0.80× and gather 0.81× (C++ faster); sum level (`cpu/shapes-fair.md:20-25`).
  - Whole-machine sum 0.44× [0.40, 0.46]: Mapal slower, an open problem (`mapal-model.md` §11).
  - Mojo's CPU matmul is faster at 0.44–0.82, after the uncommitted Mojo gap fixes (`mapal-model.md` §11). Mapal's matmul runs at 4.7 TFLOP/s at 2048², against a peak of about 9.2 (`benches/results/evidence/local-rtx-5080/mojo.md:153-154`).
- *Goose:* no multi-core and no SIMD row in its suite (`goose-design.md` §11). Its one GEMM figure is 68 GFLOP/s at n = 400 on an i5-12600K with `mul_add` (`implementation.md:6375-6377`), on a different machine, size and thread count, so it is **not comparable**.
- *A proxy for Goose's float semantics on this machine:* the strict C++ f32 sum of 1M elements takes 0.4666 ms; the `-ffast-math` C++ build 0.0339 ms; Mapal on one thread 0.0337 ms (`shapes-fair.md:23`). Goose's sequential sum is in the strict class, so on an in-cache float reduction expect about 10× or more in Mapal's favour per core (inference; a C++ proxy, not a Goose measurement).

**Verdicts.**
- **By design: Mapal.** Confidence: high. The ceiling gap grows with core count, vector width and FMA: a single-core design with bit-exact sums against an automatic multi-core design with reassociation.
- **As implemented: Mapal.** Confidence: high. Mapal is the only side measured; Goose has not been run on these shapes.
- On one core, for integer or elementwise maps that do not reduce floats, Goose with clang `-march=native` should be close to Mapal, as Goose's `particles` and `sum` tie Rust (`goose-src/bench/summary.md:45-47`). Confidence: medium.

### 4.4 Data-parallel code on the GPU

**Mechanism.** Mapal compiles kernels from facts (tiles, units, streams, split-K and stream-K, tensor cores, TMA). Goose cannot compile its own code to a GPU: GPU work is GLSL written by hand and dispatched through `gfx`.

**Evidence: Mapal only.**
- 119 programs on five GPUs: faster on 30–57 per GPU, level on 8–43, slower on 30–81.
- Losses: TF32 against cuBLAS (10–13 of 13 slower), GEMM cells, bf16 LLM layers against `torch.compile`, and 81 of 119 on the H100.
- Llama-3.2-1B bf16 is 1.06–1.57× slower per token than the fastest engine (`mapal-model.md` §11).

**Verdicts.**
- **By design: Mapal.** Confidence: high. Goose's only GPU path for its own code is a deferred research proposal (`llm_frontier.md:1473-1519`).
- **As implemented: Mapal.** Confidence: certain. The only comparison is against libraries; Goose has no entry.

### 4.5 Other hardware (AMD, ASIC, FPGA, wasm, 32-bit embedded)

**Mechanism.**
- *Mapal:* builtins as references plus declared units (ADR-0046); a machine model in which targets are facts (ADR-0050); a per-backend fallible store (ADR-0023 amendment); co-execution (ADR-0035, candidate).
- *Goose:* a C compiler plus a 64-bit address space with lazy commit.

**Evidence.** None for either: Mapal's Verilog crate is empty and AMD is on the roadmap; Goose's wasm is a proposal.

**Verdicts.**
- **By design: Mapal** for accelerators. Confidence: medium; nothing proves the model off NVIDIA yet.
- For 64-bit CPUs with an OS the two are level. Goose's wasm and 32-bit story is blocked by its memory model.
- **As implemented: neither.** Goose runs on more CPU operating systems; Mapal runs only on NVIDIA among accelerators.

### 4.6 Whole-program costs (startup, I/O, build and edit loop)

**Mechanism.**
- *Goose:*
  - Small runtime; startup floor 13.1 ms against C++'s 13.8 ms on Windows (`goose-src/bench/results.md:52`).
  - Goose-to-C in 3–10 ms, a full build in 75–144 ms, on this machine as single smoke runs, not results (`goose-hands-on.md` §6).
  - JIT runs take 3.48× the built time as a geomean, compile time included; an empty program's JIT floor is 30.5 ms (`goose-src/bench/results.md:533-536`).
  - Files, csv and json, though `read_file` fails above 2 GB (GH#115, `goose-critiques.md` §2.1).
- *Mapal:*
  - `read` moves a 1 GiB weight file once into the host array (111.7 ms, 9.6 GB/s from the page cache) and once to the device (41.7 ms) (ADR-0045 D9).
  - No write, no stdin, no argv. Compile time is not reported in any document I read.

**Verdicts.**
- **By design:**
  - Goose for general I/O and the edit loop. Confidence: medium.
  - Mapal for bulk numeric loading: one read, one upload, no copies. Confidence: medium.
- **As implemented: Goose**, for anything beyond loading arrays. Confidence: high.

### 4.7 The verdict table

| workload class | by design | conf. | as implemented today | evidence that exists | not measured by anyone |
|---|---|---|---|---|---|
| Scalar systems code | Level: both reach an optimizing C or LLVM backend. Mapal: no aliasing, but select-written state and an exit value evaluated every trip. Goose: visible layout, direct dispatch | medium | **Goose**: Mapal expresses only fixed-size state machines | Mapal probes r01, r02, r02b; Goose `calc` loses to Rust 0.89–0.91 | any program run in both |
| Allocation-heavy, pointer-rich (strings, records, trees, interpreters, LRU, graphs) | **Goose**, against Mapal's written designs (ADR-0023 `flow_alloc`/`flow_free` over the general allocator, ADR-0026 full-width sums, no recursive types). Mapal could approach it only with an undesigned stack realization of `last_use_plan` | high (as written) / low (what Mapal could become) | **Goose only** | Goose self-reported: 1.13–1.19× geomean against safe Rust, medians 1.10–1.14, about 10% noise, best of 3, no mimalloc or jemalloc row | Mapal on any of these; Goose against a modern allocator or an optimized-Rust tier |
| Data-parallel arrays, CPU | **Mapal**: automatic cores and vectors, reassociated reductions, FMA. Goose: one core unless workers copy through queues, sequential float sums, contraction off, no `restrict` | high | **Mapal**, the only side measured, with intervals (wins and losses against C++, NumPy and Mojo) | Mapal `shapes-fair.md`, `mojo.md`; proxy for Goose's float order (C++, not Goose): strict f32 sum 0.467 ms against Mapal 0.034 ms (`cpu/shapes-fair.md:23`); Goose's own worker figures: 8 queue workers 38 ms against 78 ms on one core on image filters, but 418 ms against 151 ms on a 128 MB transform (`child_threads.md:127-138`) | Goose on any Mapal shape; one-core elementwise maps in both |
| GPU | **Mapal**. Goose cannot compile its own code to a GPU; emitting `par for` bodies as GLSL is a deferred research proposal (`goose-src/docs/design/llm_frontier.md:1473-1519`) | high | **Mapal only** | 119 programs × 5 GPUs against libraries | — |
| Other hardware (AMD, ASIC, FPGA, wasm, 32-bit) | **Mapal** (ADR-0046, 0050, 0023 amendment). Goose's model needs 64-bit virtual memory | medium | **neither**: Mapal is NVIDIA-only; Goose runs on CPUs with an OS | none | everything |
| Whole program (startup, I/O, build loop) | **Goose** for general I/O and fast builds; **Mapal** for bulk numeric loading | medium | **Goose**, broader | ADR-0045 D9 (Mapal `read`); Goose startup 13.1 ms; Goose compile times (smoke) | Mapal compile time; startup of both on one machine |

**Where Goose will beat Mapal** (today's implementation status, plus predictions marked inference):
- Any program needing strings, variants, trees, run-time sizes, recursion, I/O beyond raw arrays, or FFI. Today by existence; by design until Mapal writes its dynamic-data realization.
- The edit and build loop (inference: no document read reports Mapal's compile time).
- Windows.
- Plausibly BFS-like loops with data-dependent conditional writes, even at fixed size, because Mapal's form writes selected values on every edge (inference).

**Where Mapal will beat Goose** (predictions; inference throughout):
- Multi-core array workloads, by design. Goose's queue workers did gain 2× over one core on image filters (`child_threads.md:127-138`), so the margin varies with copy volume.
- In-cache float reductions, about 10× per core by the C++ proxy (not a Goose measurement).
- GEMM, conv and attention.
- Everything on a GPU.
- Probably peak memory on nested-lifetime data, once dynamic data exists, if death-point freeing is kept (inference).

**What neither has measured:**
- The same program in both languages.
- Goose on data-parallel array work across cores, beyond its own issue #234 figures (`child_threads.md:127-138`) and one arXiv study of parallel trees on 4 cores / 8 threads (`goose-critiques.md` §1.10). Goose's suite with SIMD, or on Linux or ARM (only single smoke runs exist there: `goose-hands-on.md` §6; `goose-critiques.md` §1.10).
- Mapal on any allocation-heavy program.
- Either project's compile time against program size.
- Goose against mimalloc or jemalloc baselines.

---

## 5. What Mapal could take from Goose, and what to avoid

### Take

1. **The stack discipline as the realization of dynamic data**, keeping value semantics.
   - Amend ADR-0023 D6: colour run-time-sized values into bump stacks from `last_use_plan` intervals (colour = stack, LIFO within a colour) instead of `flow_alloc`/`flow_free`.
   - Growth on top when the old value dies at the push.
   - Destination passing for run-time-sized results (`goose_spec.md:2810-2868`).
   - Immutability makes burial safe, so Goose's recursion restriction is unnecessary (§2.4).
   - Keep ADR-0023's fallible fixed-capacity store as the portable bound. A stack's reservation is that store; a full stack returns `Err`, not a guard-page abort.
2. **A small step that is available now:** back `mapal_rt_frame_alloc` with a per-thread bump region kept across calls.
   - The mark/release protocol is already LIFO (`crates/mapal-rt/src/mem.rs:141-172`).
   - Today each big block of a non-entry function is a fresh allocator call, so its pages fault and are zeroed on every call; `reside` touches one byte per page to take that cost before the timed work (`mem.rs:80-114, 149-160`).
   - Measure it under the evidence pass on a program that calls such a function in a loop, such as a decode step. The gain is unmeasured (inference).
3. **Layout chosen by the compiler.**
   - Variable-size packing for arrays of sums that are only consumed in order.
   - Link and index width from `bounds_proof` ranges.
   - Goose has the programmer choose both (`Shape` against `Shape..`, `T&<u16>`); in Mapal the facts would choose.
4. **Index types as a fact.** Add a range fact on array contents, proven at the producer or by one check, so loaded indices drop their checks. Goose's `u32 in a` shows how much of its bounds-check story this carries (`goose_spec.md:1118-1125`; "every check that survives … is an index that came out of memory", `goose-src/bench/results.md:847-852`).
5. **Make the hidden decisions visible.**
   - A per-source-line report in the style of `--bce-lines`: bounds checks kept or dropped, `Update`s in place or copied, arms gated or eager, values on the stack or the heap.
   - An assertion form in the style of `checkfree` that fails the build when a fact the programmer relies on fails.
   - Mapal's thesis hides these costs, so it owes the programmer this view. I did not find an equivalent in the documents I read.
6. **A user-level primitive hook.** Generalize ADR-0046's builtin framework into something a user can declare: a contract, a reference definition, and per-target realizations including an external symbol (`TargetDef::Symbol` already exists). That is a Mapal-shaped FFI. Goose's `extern fn` shows a general language needs one on day one.
7. **Packaging.** Prebuilt binaries, checksums, a toolchain command and a samples runner that checks expected output.
8. **Stated expected losses.** Goose's bench design lists where it expects to lose before measuring (`goose-src/bench/design.md`, "Where we should expect Goose to lose"). Section 6 does the same.

### Avoid

1. **Bit-exact floats as the default.** On this machine the strict-order f32 sum is 13.8× slower than the reassociated one (`shapes-fair.md:23`), and Goose measured contraction 2× *slower* on a matrix multiply under AVX-512, because FMA latency lengthens an in-order dot product's dependency chain (`goose-src/docs/implementation.md:6338-6340`): a cost of keeping sums in order. ADR-0049 is the right default; keep exactness as a mode.
2. **Share-nothing copying as the only parallelism.** Goose's own figures: 8 queue workers beat one core 2× on image filters (38 ms against 78 ms) but lost on a 128 MB transform (418 ms against 151 ms); pooled in-place workers took 10 ms and 50 ms (`goose-src/docs/design/child_threads.md:127-138`).
3. **Making the programmer pick memory classes.** Five array kinds, two enum modes, root structs and pools are Goose's price. Mapal's claim is that facts pick them, and that claim has to be shown on dynamic data before it is made.
4. **A memory model that needs a 64-bit virtual address space.** It forecloses the accelerators Mapal is designed for.
5. **Pools that keep their peak memory.** GH#191 reports 163–169 MiB against 5–11 MiB with `malloc`. If stacks come, release at death points.
6. **Benchmark practice.**
   - Best of 3, no pinning, best variant chosen per row, and headline numbers that disagree between documents.
   - Shipping a release with a red test suite and open soundness bugs while claiming safety.
   - Mapal currently has a red nightly on committed `main`. Once ADR-0023 makes the memory guarantee load-bearing, build the alloc/free balance counter it proposes (`ADR-0023:47`).

---

## 6. A measured head-to-head that would settle it

**Protocol.** Use the repo's own CPU protocol rather than a parallel one:
- **Harness.** Add Goose legs to `benches/local/cpu_shapes.sh` and its `stats.py` / `shapes_summary.py`. Medians of 31 interleaved runs, one process per run, a 95% bootstrap interval and Mann–Whitney p. A verdict only when the interval excludes 1 and p < 0.05. Report the A/A null variation for each leg. No averages.
- **Machine.** The local Threadripper 9970X, **quiet** (no other agent), clocks capped at 4.5 GHz. One-thread legs pinned to one core; whole-machine legs unpinned, as the protocol already does.
- **Value gates first.** Integer outputs must be equal. Float outputs must lie within Mapal's stated bound of the exact result (ADR-0040), for both languages.
- **Raw output.** Archive raw logs with `benches/gpu/archive_raw.sh`; commit only tables and the manifest (CLAUDE.md evidence rule).
- **Baselines** (careful, with like-for-like precision).
  - *Goose as shipped:* `goose build -O2` (gcc `-O2`).
  - *Goose best effort:*
    - `goose -O2 --standalone`, then clang `-O3 -march=native`.
    - `mul_add` in dot products, `simd fn` where it applies, and row-slice forms.
    - `thread_fn` workers wherever the workload splits.
  - *Mapal default face.*
  - *Mapal `--exact`*: separate roundings in sequential order (`docs/decisions/ADR-0040-default-float-face.md:40`). This leg has Goose's float semantics, which separates code generation from the float-model difference. (`--order=sequential` is the contract face, with FMA: ADR-0040:41.)
- **What to record.**
  - Peak RSS for both.
  - Whole-process wall clock (Goose's measure) and in-program `time` brackets (Mapal's measure), reported apart.
  - Each language's compile time.

**Workloads.**
- **A. Mapal's array programs in Goose:**
  - `benches/shapes/` saxpy, FIR and gather at 1M; conv2d 3×3 1024²; reduce 1M f32; transpose 1024².
  - matmul 1024², 2048² and 4096²; the width-512, 1024 and 2048 networks.
  - Written in idiomatic Goose by someone who knows it, reviewed against Goose's samples.
- **B. Goose's programs in idiomatic Mapal**, those expressible today:
  - `sum` (i32, N = 128M, scanned 8×), `particles` (4M, 200 steps) and `blur` (u8 3×3, 8192², 16 passes).
  - `graph` BFS in r01's form (CSR, V = 2M, 8V edges, 4 sources; inputs generated in the program or by `read`).
  - The other twelve are blocked: strlist, records, tree, interp, words, sexp, lru, scene, calc, bintrees, respond and push need ADR-0023, ADR-0026, recursion and strings. Rerun them when those land. **They are the real test of axis (a).** Do not express `tree` as an implicit heap array: that measures a different program.

**Expected outcomes, stated in advance** (inference). Each would be confirmed or refuted by its interval.

| workload | prediction (competitor ÷ Mapal; above 1 means Mapal faster) | what would refute it |
|---|---|---|
| reduce 1M f32, one thread | Mapal ≥ 8× against both Goose legs; about 1.0 against Mapal `--exact` | Goose within 2×: then the 8-block sum vectorizes more than the remarks show |
| saxpy, FIR, conv2d, one thread | Goose as shipped: Mapal 2–8× faster (gcc `-O2` does not vectorize). Goose best effort: 0.9–1.5 | Goose best effort beats Mapal beyond the null |
| matmul 1024²–4096² | One thread: Mapal 2–5× faster (tiled with FMA, against i-k-j without FMA). Whole machine against Goose workers: Mapal ≥ 10× faster | Goose workers within 3× of Mapal's whole-machine time |
| sum i32 128M ×8 | One thread: level (memory bound). Whole machine: Mapal 2–6× faster | One-thread Goose faster beyond the null |
| particles | One thread: level ±15%. Whole machine: Mapal faster, by roughly the bandwidth or core ratio | Mapal slower on one thread beyond the null |
| blur u8 | One thread: level ±20% against Goose clang. Whole machine: Mapal faster | — |
| graph BFS (fixed CSR) | **Goose 1.2–2× faster**: Mapal's select-written updates store on every edge, and neither proves loaded indices. No automatic parallel gain for Mapal (the BFS loop is carried) | Mapal level or faster: then the selects cost nothing after LLVM |
| compile time | Goose faster (milliseconds to C plus the C compiler) | Mapal's CPU builds within 2× |
| peak RSS | Level on arrays. On `graph`, Goose's committed stacks against Mapal's frames are unknown | — |

**What would change the verdicts.**
- Goose workers matching Mapal on whole-machine maps would weaken §4.3.
- Mapal tying Goose on BFS would weaken the scalar-code caveat in §4.1.
- After ADR-0023 and 0026, the twelve blocked programs decide §4.2. If Mapal's realization stays `malloc`/`free` with full-width sums, the prediction is Goose faster by 1.2–3× on records, interp and sexp and level on graph and lru (inference).

---

## Files
- This report: `docs/notes/goose-comparison/report.md`, assembled from the synthesis handback (the harness refused the synthesis agent's write) and corrected by the review below.
- New probes, formatted with `mapal fmt`:
  - `docs/notes/goose-comparison/probes/r01_bfs_csr.mapal` prints 22 (interpreter and CPU build).
  - `docs/notes/goose-comparison/probes/r02_bytecode_vm.mapal` traps (exit 101) by ADR-0016's exit cone.
  - `docs/notes/goose-comparison/probes/r02b_bytecode_vm_total_exit.mapal` prints 35 (interpreter and CPU build).
- Sources: `goose-design.md`, `goose-hands-on.md`, `goose-critiques.md` and `mapal-model.md` in the same folder.
- Scratch, not in the repo: a copy of the `mapal` binary and `libmapal_rt.a`, plus the CPU build outputs, are in `/tmp/claude-1000/-mnt-data-Personal-mapal/e98f8641-d153-4873-8f64-97993c2c9b28/scratchpad/gc/`. Nothing in the repo or in git changed besides the three probe files.

---

## Changes after review

Review of 2026-12-04 against the four sprint notes, the cited Mapal files and the Goose clone. Nothing was timed.

1. **Structure.** §1 and §4.7 only pointed to text outside the report; the answer and the verdict table are now inline.
2. **Wrong citations fixed.** `docs/target-specific.md` has 18 lines: `idx32` is line 13 and the 167 rung flags line 14
   (cited 73 and 74). ADR-0026's max-width slot is line 54. NumPy matmul ratios come from `cpu/numpy-mt.md:17-19`, not
   `shapes-fair.md`. "No FFI" is not on `STATUS.md:29`. `arena.rs` now has its full path. ADR-0046's quote ends at line 60.
3. **`reside` misread.** It touches one byte per 4 KiB page and moves the fault cost earlier (`mem.rs:80-114`); it does
   not write every byte. The real per-call cost is a fresh allocation whose pages fault again.
4. **Wrong development mode.** Goose's float semantics match Mapal `--exact` (separate roundings, sequential,
   ADR-0040:40). `--order=sequential` is the contract face, with FMA (ADR-0040:41).
5. **Goose's recursion rule.** Its stated reason is the static stack count (each non-fixed local holds a stack,
   `goose_spec.md:3141-3146`), not that a buried value could grow. The Mapal inference is kept, at low confidence.
6. **Mapal's plans stated as they are.** ADR-0023's allocator is `flow_alloc`/`flow_free` over Rust's allocator (not
   literally `malloc`), and its no-growth stance is a lean with Q2 open. The ADR-0023 store is a heap, a device pool or a
   fixed-capacity store by backend, accepted but unbuilt and dependent on ADR-0026. ADR-0001 records recursion as a
   CPU-only Core+1 feature.
7. **Mapal's results balanced.** Added the one-thread losses to careful C++ (FIR, saxpy, transpose, gather). Marked
   the post-fix Mojo figures as uncommitted, and said which Mapal tables have intervals (CPU and Mojo) and which do not
   (GPU suite rule, Llama, cuBLAS).
8. **Goose's strengths and limits balanced.** Goose's queue workers gained 2× on image filters and lost only on the
   128 MB transform, so "slower than one core" no longer stands alone. The GPU by-design confidence goes from
   "certain" to "high" (Goose has a deferred GPU proposal). "Nearly complete in data" became "broad in data, with
   documented holes". "Goose on more than one core: not measured" is corrected: the arXiv study and issue #234 exist.
9. **Inference labelled.** The "will beat" lists, the 10× reduction proxy, "level by design" for scalar code, the
   edit-loop claim and peak memory after death-point freeing are now marked as predictions. The peak-memory point
   notes that a bump stack reclaims a dead value only when it is on top.
10. **Small facts.** Goose relative references are 1, 2, 4 or 8 bytes or a varint. Goose prebuilt platforms are
    listed exactly. The JIT ratio includes compile time. The Goose test count is 3,297 passing checks, not fixtures.
    Mapal's builtins now include `fill`, `widen` and `to`. Goose's FMA finding is now cited exactly
    (`implementation.md:6338-6340`).
11. **Checked and kept.** The Goose suite table (`bench/results.md:68-86`), the GPU suite counts, the Llama ratios,
    the strict-sum proxy (`shapes-fair.md:23`), the 9.2 TFLOP/s peak (`mojo.md:153-154`), Goose issues #424, #425,
    #429, #431 and #449 (still open on 2026-12-04, `gh issue view`), the 937 of 989 co-authored commits, the probe
    results (r01 22, r02 exit 101, r02b 35, rerun on the interpreter and the CPU build), and L1408/L1409 (rerun:
    assigning an enclosing `mut` in an arm and routing from a nested guard are both rejected).
