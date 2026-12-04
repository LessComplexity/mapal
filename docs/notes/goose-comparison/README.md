# Mapal and Goose compared

Written 2026-12-04. [Goose](https://github.com/aardappel/goose) is a new systems language by Wouter van Oortmerssen (the
author of Lobster), first published 2026-08-30; this compares it with Mapal as **two general-purpose languages** —
Mapal is meant to be a general language that reaches any hardware through a backend or through builtins defined as a
contract plus per-target realizations ([ADR-0046](../../decisions/ADR-0046-math-builtins-and-target-realizations.md),
[ADR-0050](../../decisions/ADR-0050-the-machine-model-placement-by-one-cost-model.md)). Where today's implementations do
not overlap, that is implementation status, not a different niche.

This page is the short version. The detail, with a source for every claim, is in [`report.md`](report.md); the notes
it was built from are [`goose-design.md`](goose-design.md), [`goose-hands-on.md`](goose-hands-on.md),
[`goose-critiques.md`](goose-critiques.md) and [`mapal-model.md`](mapal-model.md).

## In short

- **Two opposite bets.** Goose gets speed from *data layout the programmer chooses*: no heap; dynamic data lives on
  bump-pointer stacks freed at scope exit, values are built in place, records are packed at their real size. The
  programmer decides where data lives (owners, five array kinds, two enum modes, pools, a recursion shape). Mapal has
  *the compiler decide* placement, parallelism, memory and the hardware from facts about the program and the machine;
  results are correct within a stated error bound.
- **Today, Goose runs everyday programs; Mapal runs numeric ones.** Goose handles strings, records, trees, files, JSON
  and C libraries now. Mapal compiles only numeric programs over fixed-size arrays — no strings as data, no sum types,
  no recursion, no run-time sizes, no FFI yet.
- **Performance by design:** Mapal should win data-parallel work on the CPU, everything on the GPU and other hardware;
  Goose should win allocation-heavy, pointer-rich and string work against Mapal's designs *as written*; plain scalar
  code is about level.
- **Maturity and use: Goose, clearly.** Releases, binaries for three operating systems, a standard library, outside
  users. Mapal's depth is in measurement discipline, not usability.
- **The biggest gap for Mapal as a general language is run-time sizes** (strings, records, sums and recursion all wait on
  them), ahead of any performance question.

## Which is more mature, and more widely used

Numbers from GitHub on 2026-12-04.

| | Goose | Mapal |
|---|---|---|
| Public use | 4,025 stars, 213 forks, 53 contributors, Hacker News threads, an arXiv study, bug reports from outside users | 13 stars, 1 fork, 1 contributor; no outside users found |
| Public since | 2026-08-30 | 2026-07-26 |
| Releases | 5 compiler releases; prebuilt, checksummed binaries for Windows x64, Linux x64, macOS (Intel and ARM); Homebrew | No compiler release: the repository's 4 GitHub releases hold raw benchmark evidence; you build from source |
| Can you write a real program today? | Yes: strings, records, trees, JSON / CSV / regex, files, C FFI, graphics / audio / physics packages, 31 samples | Only numeric programs over fixed-size arrays |
| Tooling | run, build, in-process JIT, debugger, LSP, formatter, packages from git, tree-sitter, a per-line bounds-check report | interpreter (the oracle), build, test, fmt, LSP, REPL, editor plugins |
| Tried on this machine | v2026.5 ran (checksum verified): 27 of 27 non-graphics samples pass built, all 16 benchmarks match the C++ / Rust checksums; 3,297 test checks pass, with 2 real compiler defects found (a segfault at `-O1`/`-O2`) | builds and runs; the quick test suite (1,880 tests) passed on the tree merged 2026-12-03, before the current effects work |
| Stability | CI red on the release commit; open use-after-free reports (#424, #425, #429) | nightly red on committed `main` (the fix is uncommitted); a large uncommitted layer; no release |
| Who wrote it | designed by one person, code "produced almost entirely with AI" (its README); 1,290 commits since August | one human author |

**Verdict.** Goose is a young but usable general language that people are actually trying. Mapal is a deeper research
compiler — every optimization goes through an evidence pass, results carry value gates, intervals and significance tests,
decisions are written down in 53 ADRs — but only its author uses it, and it cannot yet run the everyday programs a
general language needs. Goose's own headline numbers are self-reported best-of-3 runs, and its README, tutorial and
generated report disagree with each other.

## Performance: who should win what

"By design" = what each language's model can reach; "today" = what each implementation has shown. Full table with
evidence and confidence: [report §4.7](report.md#47-the-verdict-table).

| Workload | By design | Today |
|---|---|---|
| Plain scalar code (branches, integer state machines) | about level (inference): both end in an optimizing C or LLVM backend | Goose; Mapal expresses only fixed-size state machines |
| Strings, records, trees, interpreters, LRU caches, graphs | **Goose**, against Mapal's designs as written today (high confidence); Mapal could catch up only with a memory design nobody has written (low confidence either way) | **Goose only.** Its own suite: 1.13–1.19× faster than the best safe Rust, inside its stated ~10 % noise |
| Data-parallel arrays on the CPU | **Mapal**: all cores and vector units automatically, sums reordered, FMA. Goose sums in strict order, has contraction off, and parallelizes only through workers that copy data | **Mapal**, the only one measured — with wins and losses against C++, NumPy and Mojo |
| GPU | **Mapal**; Goose's GPU path is a deferred research note | **Mapal only**: 119 programs on 5 GPUs, losing to the libraries on 30–81 of them per GPU |
| Other hardware (AMD, ASICs, FPGAs, 32-bit) | **Mapal**, through builtin contracts and the machine model; Goose's memory model needs a 64-bit address space | neither: Mapal is NVIDIA-only among accelerators |
| Whole program (I/O, FFI, builds) | **Goose** for general I/O and FFI; Mapal for bulk numeric loading | **Goose**: three operating systems, C FFI, a JIT; Mapal has print, time and read only |

Predictions in the report are marked as inference. Nobody has run the same program in both languages.

## The gaps

**What Mapal lacks that Goose has, as a general language** (implementation status):
- run-time-sized data: arrays whose length is known only at run time, strings as values, growable arrays ([ADR-0023](../../decisions/ADR-0023-dynamic-sized-arrays-candidate.md));
- sum types ([ADR-0026](../../decisions/ADR-0026-coproducts-sums-candidate.md)), recursion, recursive data structures;
- FFI (calling C), file writing, I/O beyond `print` / `time` / `read`;
- a standard library (Goose: dictionaries, pools, JSON, CSV, regex, base64, math, OS, graphics, audio, physics);
- releases with prebuilt binaries, Windows, packages, a debugger;
- outside users.

**What Goose lacks that Mapal has, by design:**
- automatic parallelism across cores (Goose: share-nothing workers that copy through queues);
- GPUs and other accelerators, and a path to new hardware without new code paths;
- a float model that lets the compiler reorder and fuse (Goose: bit-exact floats — on this machine a strict-order f32
  sum is 13.8× slower than a reordered one, and Goose itself measured FMA contraction 2× slower on one matrix multiply);
- memory decisions made by the compiler from facts, with no memory classes for the programmer to pick;
- a measurement discipline (value gates, intervals, an evidence pass per optimization).

**What both lack:** a measured comparison on the same programs; a green test suite on the released or committed code.

## What Mapal could take from Goose, and what to avoid

Full list with sources: [report §5](report.md#5-what-mapal-could-take-from-goose-and-what-to-avoid).

**Take:**
1. **Bump stacks as the storage for dynamic data**, chosen by the compiler: colour run-time-sized values into
   stacks from the death points `last_use_plan` already computes, grow the value on top in place, and pass result
   destinations down — an amendment to ADR-0023 D6, which today frees through a general allocator.
2. **A small step available now:** back the frame allocator (`mapal_rt_frame_alloc`) with a per-thread bump region
   kept across calls, so a function called in a loop stops paying fresh page faults each call. Unmeasured.
3. **Layout chosen by the compiler:** packed variable-size storage for arrays of sums read only in order; index and link
   widths from `bounds_proof` ranges (Goose makes the programmer choose both).
4. **Index ranges as a fact:** a proven range on an array's contents, so loaded indices drop their checks.
5. **Show the hidden decisions:** a per-line report (bounds checks kept, updates in place or copied, arms gated or
   eager, values on stack or heap), like Goose's `--bce-lines`, and an assertion that fails the build when a fact the
   programmer relies on stops holding.
6. **A user-level primitive hook:** let users declare ADR-0046-style builtins — a contract, a reference definition,
   per-target realizations including an external symbol. That would be Mapal's FFI.
7. **Packaging:** prebuilt binaries with checksums, a toolchain command, a samples runner that checks expected output.
8. **State expected losses before measuring**, as Goose's benchmark design does.

**Avoid:**
1. bit-exact floats as the default (the cost above);
2. copying as the only form of parallelism (Goose's queue workers won 2× on image filters but lost 2.8× on a 128 MB
   transform);
3. making the programmer pick memory classes — Mapal's claim is that facts pick them, and that has to be shown on
   dynamic data before it is made;
4. a memory model that needs a 64-bit virtual address space (it rules out the accelerators Mapal is designed for);
5. pools that keep their peak memory (a Goose issue reports 163–169 MiB against 5–11 MiB with `malloc`);
6. weak benchmark practice: best-of-3, no pinning, the best variant picked per row, headline numbers that disagree, a
   release shipped on a red test suite.

## Five points for Mapal's author

1. **Run-time sizes are the biggest gap as a general language, ahead of performance.** Strings, sums and recursion come
   after them; even `read` needs the length in its type. Of Goose's sixteen benchmark programs, Mapal today expresses
   only four (`sum`, `particles`, `blur`, and `graph` as a fixed-size BFS).
2. **For fixed sizes, Mapal's facts already give Goose-like memory with no programmer decisions** (stack slots, in-place
   updates when the source dies, lifetime colouring, LIFO frames). The written plan for dynamic data does not: amend
   ADR-0023 D6 as in "Take" 1 before claiming it.
3. **Data-parallel and GPU work is Mapal's by design, but its measured record is mixed:** it loses to Mojo on CPU
   matmul, to cuBLAS on TF32, on 81 of 119 programs on the H100, and per token on Llama bf16.
4. **Portability:** Goose reaches more CPUs and operating systems today; only Mapal's design reaches accelerators, and
   beyond NVIDIA that is still a design claim (ADR-0050's first step is off by default).
5. **Both evidence bases have holes:** Goose's numbers are self-reported and inside its own noise, shipped on red CI with
   open soundness bugs; Mapal's nightly is red on committed `main` and much of its work is uncommitted.

## How to settle it

[Report §6](report.md#6-a-measured-head-to-head-that-would-settle-it) specifies a head-to-head on the repo's own CPU
protocol (quiet machine, value gates first, medians of 31 interleaved runs with intervals and Mann–Whitney p), with
predictions written down in advance: Mapal's array programs in Goose (shapes, matmul, small networks) and the four Goose
programs Mapal can express today. The other twelve Goose programs need run-time sizes, sums, recursion and strings —
they are the real test of whether Mapal's facts can match Goose's memory model, and wait on ADR-0023 and ADR-0026.

## How this was made

Four readers (Goose's design, Goose tried hands-on, outside critiques, Mapal described in the same terms), one synthesis
and one review that corrected 48 points against the sources. Goose v2026.5 was run on this machine in a capped
background scope; **no timing was taken** (the machine was busy), so every number is quoted from a source. Probe
programs: [`probes/`](probes/) (Mapal), [`hands-on/progs/`](hands-on/progs/) (Goose, with their outputs). Paths written
`goose-src/…` in the notes are files of Goose at tag v2026.5:
<https://github.com/aardappel/goose/tree/v2026.5>. The Goose clone, release download and built binaries stayed local.

Sources outside the repository: [aardappel/goose](https://github.com/aardappel/goose),
[its benchmark results](https://github.com/aardappel/goose/blob/main/bench/results.md),
[Dominic Plouffe's review](https://dplouffe.ca/2026/10/26/goose-programming-language-ai-written-compiler/),
[a critique of the speed claims](https://note.com/humble_bobcat51/n/n74637f4c6e22?hl=en); more in
[`goose-critiques.md`](goose-critiques.md).
