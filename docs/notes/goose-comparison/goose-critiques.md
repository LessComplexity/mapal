# What others say about Goose (aardappel/goose)

Collected 2026-12-04. Clone read: `goose-src` at `3fcfb2f` (2026-12-01), below written as
`goose-src/<path>` (= `docs/notes/goose-comparison/goose-src/<path>`).
No timing was taken for this note; every number is quoted from a source or computed from a
source's own table. My own reasoning is marked **(inference)**.

## Sources and what could not be read

| key | source | who / when |
|---|---|---|
| DP | https://dplouffe.ca/2026/10/26/goose-programming-language-ai-written-compiler/ | Dominic Plouffe (CTO, Trellis), 2026-10-26 |
| NOTE | https://note.com/humble_bobcat51/n/n74637f4c6e22?hl=en | ゆいまる (`humble_bobcat51`), 2026-10-27 (AI-translated page) |
| HN1 | https://news.ycombinator.com/item?id=49748954 | first submission, 2026-09-18, 54 pts / 69 comments |
| HN2 | https://news.ycombinator.com/item?id=50224100 | main thread, 2026-10-24, 605 pts / 368 comments; author AMA (user `Aardappel`) |
| HN2b | https://news.ycombinator.com/item?id=50224300 | duplicate, 176 pts; comments moved to HN2 by dang |
| HN3 | https://news.ycombinator.com/item?id=50424157 ("What is malloc doing, anyway?"), comments 50428413, 50432866 | 2026-11-09 |
| HN4 | https://news.ycombinator.com/item?id=50593492 | `pron`, 2026-11-21 |
| ARX | https://arxiv.org/abs/2611.32653 | Rafał Frączek, 2026-11-24 |
| JUL | https://discourse.julialang.org/t/goose-programming-language-julia-comparison/140207 | 2026-10-24 to 11-03 |
| DEV | https://dev.to/jamilxt/goose-vs-rust-can-a-new-language-beat-rust-at-memory-safe-performance-5dpb | jamilxt, Oct 25 (edited Nov 14) |
| BYTE | https://byteiota.com/?p=25807 | "ByteBot", 2026-10-25 |
| TB | https://techbytes.app/posts/the-goose-programming-language/ | Dillip Chowdary, 2026-10-25 |
| LAVX | https://news.lavx.hu/article/goose-programming-language-claims-speed-wins-over-c-and-rust-with-zero-heap-allocations | Marta Kowalska, 2026-09-18 |
| YT | https://www.youtube.com/watch?v=88Mp3GkK6Bo | channel MrTeamlead, title "Goose БЫСТРЕЕ Rust в 2 раза?! Разоблачение бенчмарка" ("Goose 2x faster than Rust?! Debunking the benchmark") |
| LA | https://github.com/kostya/LangArena (README) | the "independent" suite the author cites |
| GH#n | https://github.com/aardappel/goose/issues/n | GitHub issues |

How they were read: HN threads through the Algolia API
(`curl https://hn.algolia.com/api/v1/items/<id>`; points and comment counts above are from that call
on 2026-12-04; NOTE reported 591/365 and BYTE 224/152 for HN2 at earlier times). Issues with
`gh issue list -R aardappel/goose --state all --limit 300` (169 issues, 32 open) and `gh issue view`.
Repo facts with `gh repo view`, `gh release list`, `gh api .../contributors`, `gh api .../commits`.

Not read: Reddit (search returned a JavaScript wall), lobste.rs (bot check page), the Rust users
forum (its search API returned no Goose topic; NOTE mentions "a Rust forum thread" without a link),
the author's X posts (x.com returned HTTP 402; a mirror fetch was denied by the permission
system, so it was not retried), and the YT video's content (only title and channel through
YouTube oEmbed). Claims that appeared only in a search-engine summary (the author saying Goose was
"42%" or "83%" faster on Kostya benchmarks) are left out as unverified.

---

## 1. The speed claims

### 1.1 What the claim is (facts)

* README headline: "3.3x the speed of idiomatic C++, 1.16x hand-optimized C++ and 1.12x the best
  safe Rust" over sixteen benchmarks (`goose-src/README.md:29-31`). The same README's table says
  3.51x / 1.24x / 1.13x (MSVC) and 3.54x / 1.26x / 1.19x (clang) (`goose-src/README.md:412-416`).
  DP noticed the two sets of numbers disagree and called it a sign that agent-written docs go stale.
* The author's own scoping on X, as quoted on HN2 (comment 50225192 by `vanderZwan`): "Safer, faster
  and less memory than Rust/C++ for algorithms where tightly packed, flat data structures matter."
* Setup (`goose-src/bench/results.md:36-50`): one AMD Ryzen 9 9950X3D, Windows 11, MSVC 19.51
  `/O2` and clang-cl 22.1.3 `/O2`, rustc 1.98.0 `-O -C codegen-units=1`; Goose is `goose -O2` to C,
  then the same C compilers. Results generated 2026-10-16.

### 1.2 What the project itself concedes (facts from the clone)

* **The aggregate picks the best Goose program per row.** "For each backend and comparison tier, it
  uses the fastest Goose implementation. Memory figures are selected separately ... No single
  implementation has all of these results." (`goose-src/bench/summary.md:58-66`). DEV and NOTE both
  repeat this caveat.
* **Noise vs. headline.** "Differences under ~10% are within measurement noise"
  (`goose-src/bench/results.md:1023`); "The allocator-heavy rows are the least reproducible in the
  suite, and they are the ones the headline ratio rests on ... the malloc-bound rows move by up to
  23%" (`goose-src/bench/results.md:1027-1031`).
* **Method differs from its own plan.** The plan says "Pin to a core, fix the clock where possible
  ... and report a distribution rather than a best of N" (`goose-src/bench/design.md:188`); the
  report uses "the best of three runs after two warm-ups, and do not pin cores"
  (`goose-src/bench/summary.md:69-71`).
* **Backend sensitivity.** Flat blur: 952 ms under MSVC vs 266 ms under clang for the same Goose C
  (`goose-src/bench/summary.md:41`); `lru` "loses under MSVC and wins under clang"
  (`goose-src/bench/summary.md:34-35`).
* **Reports drift with the machine.** Between two reports "most C++ and Rust rows got up to 6%
  faster ... with no change to their sources" (`goose-src/bench/results.md` "Reports are not
  comparable" bullet, line 1036).

### 1.3 My reading of the project's own table (computed, not measured)

Computed with a short Python script over the 16 rows at `goose-src/bench/results.md:69-85`:

| column | median | rows within 0.90-1.10 | rows below 1.00 |
|---|---:|---:|---:|
| vs expert C++ (MSVC / clang) | 1.165 / 1.190 | 4 / 4 | 1 / 1 |
| vs best safe Rust (MSVC / clang) | 1.100 / 1.140 | 6 / 6 | 3 / 2 |
| memory vs expert C++ | 1.000 | 8 | 1 |
| memory vs Rust | 1.000 | 11 | 1 |

**(inference)** The headline Rust lead (1.13x / 1.19x) sits at roughly the ~10% noise threshold the
report itself states, and 6 of 16 Rust rows fall inside that band. The memory advantage vs expert
C++ and Rust is carried by a few rows (`records` 3.74x / 3.98x, `sexp`, `interp`, `scene`); the
median row uses the same memory. HN3 commenter `kbolino` made the same "mean skewed by a couple of
benchmarks ... variable-length enums" point; his further claim that the median shows Goose using
"slightly more" memory is not what the aggregate table shows (median 1.00x).

### 1.4 Benchmark selection

Facts:
* The suite was designed around Goose's expected strengths: "Where the gains should compound ...
  The biggest expected wins" lists parse trees, ASTs, lists of strings, growth with pointers
  (`goose-src/bench/design.md`, section "Where the gains should compound"); it also deliberately
  includes expected losses (`lru`, `blur`, `particles`, `sum` as control; same file, "Where we
  should expect Goose to lose").
* The suite is single-threaded in practice: the author on HN2 (50233988): "I think all my
  benchmarks (and external benchmarks) are mostly single threaded."

Opinions:
* `Mawr` (HN1): the precise small ratios mean "You certainly just cherry-picked favorable
  benchmarks"; "Over sixteen microbenchmarks" is not the same statement as the title; "You need a
  test suite comprised of a wide variety of real world programs." Submitter `bobbydigitales`
  replied that the README is clear and a new language cannot have real-world benchmarks yet.
* `pizlonator` (HN1): "the benchmarks are tiny, and it's likely that Goose was tuned on them."
* `nextaccountic` (HN2, 50229056): message passing by memcpy loses on large messages, and some
  algorithms are faster with atomics or locks; "if you didn't find such examples, it's because you
  didn't specifically write benchmarks with those scenarios in mind". The author agreed "those cases
  could bite".
* BYTE: "Sixteen microbenchmarks are sixteen microbenchmarks"; gains depend on flat-data workloads.

### 1.5 C++ baselines

Facts:
* Two tiers, idiomatic and "expert" (arena with indices, `string_view`, open addressing, CSR)
  (`goose-src/bench/results.md:58-63`). The 3.3x/3.5x headline is against idiomatic
  (`unique_ptr`, `vector<string>`, `unordered_map`).
* `reserve` appears in only 6 of 16 C++ files (`grep -c reserve goose-src/bench/cpp/*.cpp`:
  graph 2, particles 1, push 3, tree 2, words 1, sum 3; the rest 0).

Opinions:
* `erfgh` (HN2): "How can you claim Goose is faster than C++, i.e. faster than the language whose
  subset (i.e. C) it compiles to?" Author: "C++ code that does what Goose does is a soup of pointer
  manipulation, casts and byte stuffing ... The moment you write "reasonable" code in C++, it is
  actually a lot slower than Goose." `erfgh`: "So it's not faster than C++, it's faster than
  whatever you deem "reasonable C++". I think you should clearly state that."
* `pixelesque` (HN2): the "hand optimized" C++ in `bench/cpp/` "don't look that optimized", with "a
  general lack of reserve()s". The author answered "the real hand optimized files are private, the
  ones in the repo are decoys"; `nlitened` read it as sarcasm. No follow-up clarification appears in
  the thread.
* `ModernMech` (HN2): for "expert" rows use Benchmarks Game submissions for C++ and Rust "instead of
  LLM generated code".
* `mgaunard`, `felixguendling` (HN2): flat inline string layouts are expressible in C++ (offset
  sequences, `cista::raw::vecvec`).
* DP: "faster than idiomatic C++" is a different claim from "faster than C++".

### 1.6 Rust baselines

Facts:
* Rust has only a safe, idiomatic tier: "A faster time alone is not a reason to include another
  representation" (`goose-src/bench/design.md:222-228`). There is no optimized or `unsafe` Rust
  tier, unlike C++.
* `with_capacity` is used in 6 of 26 Rust files (`grep -c with_capacity goose-src/bench/rust/*.rs`).
* `records`: the only Rust row is `enum + String` built with `Vec::new()` (`goose-src/bench/rust/records.rs:12-33`,
  `goose-src/bench/results.md:224-230`); the C++ expert row uses an inline buffer. Goose wins this
  row 2.02-2.26x on 3.98x less memory and it is the largest Rust ratio in the table.
* GH#195 (`levk-m`, 2026-11-02): the Rust `records` uses "~500,000 heap allocations and ~290,000
  vector reallocations" and "the Rust baseline should also use a flat representation"; links YT.
  The author replied the video compared against `records_fixed.goose`, "the slower way to do it",
  called the video "very misguided", noted "The video also doesn't show their "improved" Rust code
  anywhere", and removed `records_fixed.goose` (commit 74c641c). The Rust baseline was not changed in
  that exchange. GH#217 ("Goose 2x slower then Rust", same video) was closed as a duplicate.

Opinions:
* `ModernMech` (HN2, 50238979): "you're missing a column for optimized Rust"; with LLM-optimized,
  still-safe Rust on an M1 he reported Goose at 0.95x (`sexp`), 0.54x (`records`), 0.75x (`graph`)
  versus the optimized Rust. Unverified numbers in a comment.
* `pixelesque` (HN2): Rust code uses `Vec::new()`/`String::new()` "instead of ::with_capacity()".
* `MeetingsBrowser` (HN2), quoting Goose's docs (cf. `goose-src/docs/reference.md:678`; "Goose code holds typed references where the
  equivalent Rust holds u32 indices into an arena — and it is where a good share of the benchmark
  wins come from"): "Isn't this just re-inventing the index arena pattern, which nullifies much of
  the benefit over rust?"
* DEV: some comparisons are "not an apples-to-apples language-only contest" (typed refs vs indices).

### 1.7 Flags

Facts:
* C/C++ `/O2` (clang-cl `/O2`), C++20, no `/GL`/LTO, no `-march`/`/arch`
  (`goose-src/scripts/toolchain.py:239-260`; C/C++ get `/O2` or `-O2` plus `-std=c++20` for C++); each benchmark is one translation unit.
* Rust `-O -C codegen-units=1`, "no target-cpu beyond the x86-64 baseline the C++ rows also build
  for", panics unwind, bounds checks on (`goose-src/bench/run_bench.py:451-464`). Local
  `rustc --help` (1.100.1) prints `-O  Equivalent to -C opt-level=3`.
* Goose emits C with `-D GS_STACK_RESERVE=2147483648ull` (2 GiB reserve per data stack)
  (`goose-src/bench/run_bench.py:64`).
* GH#121 reported a crash under `-O3 -march=native`; the author replied "The flags quoted are not
  Goose's ... it gives gcc-style toolchains `-O2` only" and closed it as not planned.

**(inference)** Flag parity looks fair (same baseline ISA, one TU each, Rust given
`codegen-units=1`). Nobody in the sources raised flags as a problem.

### 1.8 Allocator effects

Facts:
* The plan asked for it: "Give C++/Rust a fair allocator: system malloc is the default idiom, but a
  mimalloc or jemalloc row is the strong baseline" (`goose-src/bench/design.md:182`).
* No benchmark uses one: `grep -rl -E 'global_allocator|mimalloc|jemalloc' goose-src/bench/rust
  goose-src/bench/cpp` returns nothing (exit 1). Arena rows exist for C++ and Rust in the
  allocation-heavy benchmarks (`bintrees`, `tree`, `sexp`, `calc`, `scene`, `lru`).
* Rust's default `System` allocator "is based on `malloc` on Unix platforms and `HeapAlloc` on
  Windows" (https://doc.rust-lang.org/std/alloc/struct.System.html).
* The report says the malloc-bound rows are the noisiest (§1.2).

**(inference)** The idiomatic rows measure the Windows process heap, not a modern allocator, and
the 3.3-3.5x "vs idiomatic" figure (and `bintrees` 15.6x) is largely an allocator-plus-teardown
result. The expert and Rust-arena rows control for this better, which is why those ratios shrink to
1.1-1.3x. No source reports a mimalloc/jemalloc rerun. I did not confirm from a Microsoft page that
the UCRT `malloc` sits on `HeapAlloc` (the `malloc` reference page does not say).

### 1.9 Whole-process timing on Windows

Facts:
* "Times are the best of 3 whole-process wall clocks, after two discarded warm-up runs ... Everything
  a program does, including generating its input, building its structure and tearing it down, is
  inside the measurement" (`goose-src/bench/results.md:28-35`). Teardown inside the timed region is
  a stated design choice: "Freeing the structure is a real cost that Goose does not pay"
  (`goose-src/bench/design.md:180`).
* Startup floor: Goose 13.1 ms, C++ 13.8 ms (`goose-src/bench/results.md:52`). Warm-ups exist
  because otherwise "the toolchain comparison would measure the virus scanner"
  (`goose-src/bench/run_bench.py:467-474`).
* Memory is "peak working set" (`goose-src/bench/results.md:30-31`). Goose's data stacks reserve
  address space and commit on fault; a Windows fault "commits a 1 MiB `GS_COMMIT_CHUNK` on any
  fault" (author's AI-generated reply on GH#191; follow-up GH#287).
* Nobody in HN1/HN2 discussed Windows-specific timing; DP and NOTE only note "one Windows machine".

**(inference)** Counting teardown favors Goose on pointer-heavy idiomatic rows, because C++/Rust
programs can skip teardown at exit (leak-at-exit, `std::process::exit`, `quick_exit`) and still be
correct; the suite does not offer such a row. Input generation inside the timed region dilutes
differences (the report says so at `results.md:31-33`). The 1 MiB commit chunk can affect peak
working-set figures on Windows; no source quantified that.

### 1.10 Independent or third-party data

* ARX (only paper found): Goose v2026.3 vs C++ and Rust, parallel workloads on a 4-core/8-thread
  workstation, 15 runs each. Depth-20 trees with 8 workers: Goose median time 5.62% below C++ arenas
  and 10.95% below Rust arenas; dynamic arrays "mixed"; much larger virtual memory; "logical
  reclamation did not always reduce resident memory"; lower weak-scaling efficiency than the arenas.
  The abstract page does not name the C++/Rust allocators.
* LangArena (the author's "independent benchmarks", HN2 50225091): its README says the other
  languages "were ported from [Crystal] with LLM assistance" and that "The aim is not to squeeze the
  maximum performance out of each language". The Goose port of its 50 tasks lives in Goose's own repo
  (`goose-src/bench/kostya/README.md`: "A Goose implementation of the 50 benchmarks of LangArena").
  `Jtarii` (HN2): "That site is just benchmarking how well an AI can implement things".
* Anecdotes: `jeff_ciesielski` (HN2) ported algorithms from a Rust codebase; they were faster in
  Goose, but "porting them back kept nearly all of the gain" because Goose led the LLM to better data
  structures. `sergiotapia` (HN2): a Rust pet project went from 17 MB to 6 MB RAM.
* DP ran one sample (sieve, 121.9 ms, Linux, clang 22.1.8), explicitly not a benchmark; neither DP
  nor NOTE found any independent reproduction of the headline numbers.

---

## 2. No heap: what gets awkward or impossible

### 2.1 Facts (project documents, issues)

* The project's own list (`goose-src/README.md:422-440`): recursive functions cannot keep growable
  data across a recursive call; arrays of variable-size elements "can be iterated but not indexed";
  no escaping closures, no function pointers, no dynamic dispatch beyond ADT tags; whole-program
  compilation only; a slot returned to a pool but still referenced "reads whatever its next owner put
  there". Out of scope for now: "moves for resizable values, more than one resizable per struct"
  (`goose-src/README.md:601-608`).
* No shared-memory threads: workers exchange copies through typed queues (README "Threads with no
  shared memory"). Author: shared data structures accessed concurrently "yes", that is given up
  (HN2 50228791). GH#234 (open) asks for data parallelism with shared reads; the author agreed and
  pointed to design docs, not code.
* Needs a 64-bit address space: author, HN2: 32-bit "very tight"; wasm needs wasm64 with lazy
  commit, "I don't think it is possible today". GH#246 "32-bit embedded support" (closed).
* Long-lived pools keep their high-water memory: GH#191 measured a `slice_pool` editor workload
  staying at 163-169 MiB where `malloc` ended at 5-11 MiB; the maintainer accepted an explicit
  `trim()` (PR #241).
* Nested growth: GH#100 (open) asks for growable children inside a growable parent; the author:
  "you can't have recursive value types like that currently, nor put resizables in an array"; options
  in `goose-src/docs/design/nested_growth.md`.
* Large inputs: GH#115 (open) "read_file cannot read a file over 2 GB, and os cannot read in pieces".
* C callbacks: GH#322, an `export fn` called back from C "overwrites its callers' data-stack locals";
  the author: "This form of re-entry will simply not be supported for the moment."
* No automatic AoS-to-SoA; the author: "not a great fit with how Goose tracks arrays" (HN2 50228693).
* GH#58 asked how to live with the recursion and indexing limits; the author's answer: declare the
  accumulating array in the caller, use fixed-size elements or a side array of references, and
  dispatch through ADTs (`samples/05_shapes.goose`); no vtable-style dispatch planned.

### 2.2 Opinions

* `malisper` (HN2): a hash table of strings with random insert/delete: `dictionary` keys and values
  are fixed-size, so "at that point you're basically implementing your own malloc by hand".
  `pron` (HN4): for what does not fit arenas you "write the equivalent of malloc/free on top of
  arenas, which is what you need to do in Goose", citing Goose's own `cache_simulation.goose`.
* `SkiFire13` (HN2): Goose supports a `Vec<Box<[T]>>` shape but not `Vec<Vec<T>>` (many resizable
  values); rebuilding it leaks until scope exit. `randfur`: "the max capacity is decided at
  construction time". `thayne` (HN1): a map from runtime keys to growable arrays is hard to express.
* `thayne` (HN1): pool slot reuse can "leak sensitive information from one user to another" even
  though it is memory-safe. LAVX repeats the README's "a logic bug, never memory corruption".
* `dananabread` (HN2): 2 GiB-apart stacks could overflow on hostile input; author "No, not yet ...
  2GB is a pretty optimal default."
* `adwn` (HN2): only 47-48 bits of user address space, not 64; some Android configs 39 bits.
* `netbioserror` (HN1): "Goose is a straightjacket by comparison" (to Nim's `ref`/`ptr` escape
  hatches). `Panzerschrek` (HN2): "Sooner or later one needs proper heap." `backlands` (HN1):
  designs "not translate to it as well as they fit in Rust or Java".
* JUL: `greatpet` called it a "very restrictive memory model"; `Tarny_GG_Channie`: no
  general-purpose allocator, fast for simple patterns but limits generality.
* DP: a normal web backend is not a good fit; worth an hour for parser or game code. BYTE: for
  dynamic dispatch or runtime-shaped data "Goose will fight you". TB: teams needing long-lived
  random-access heaps "will find the stack-bound lifetime hierarchy restrictive".
* Positive: `com2kid` (HN1) and `kadw` (HN2): embedded and MISRA code already avoid the heap;
  `vanderZwan` (HN2) writes Goose by hand for fun; the author: "you need to think a bit on where to
  store your data".

---

## 3. The AI-written compiler

### 3.1 Facts

* Disclosure: "This repo was produced almost entirely with AI, from a human language design"; authors
  listed as Wouter van Oortmerssen (design) and "Claude Fable: Compiler implementation,
  Benchmarking, Sample & Doc writing" (`goose-src/README.md:615-628`). The author on HN2: the model
  distilled a style guide from his Lobster compiler and wrote the new one "pass by pass in that
  style".
* Size: README "about thirty thousand lines of C++" (`goose-src/README.md:603`); DP counted 61,518
  lines in `src/` in late October; `find goose-src/src -name '*.cpp' -o -name '*.h' -o -name '*.c' | xargs wc -l`
  gives 78,329 lines today. **(inference)** the README figure is stale by ~2.6x.
* Pace: 1,290 commits since 2026-08-30 (`gh api repos/aardappel/goose/commits?per_page=1`, last-page
  link), 1,097 by `aardappel`; 270 PRs; 5 releases v2026.1 (10-14) to v2026.5 (12-02).
* Process: issue and PR templates ask for `model-id`, `effort`, `prompt` and "please use "frontier"
  LLMs at high effort" (`goose-src/.github/ISSUE_TEMPLATE/bug_report.md`,
  `goose-src/.github/pull_request_template.md`). Maintainer replies are often labeled "Initial
  analysis by claude-opus-5-5" (GH#191, #251, #254). Optimization work ran as "sixteen branches ...
  implemented, with tests, by its own agent" (`goose-src/bench/adoption.md`).
* Tests: CI on Windows/macOS/Linux plus a sanitizer job (README "Status"; DP).

### 3.2 Reported correctness bugs (GitHub issues)

Of 169 issues, 24 are bug-titled or bug-labeled; 12 of those are open (from the `gh issue list`
JSON). Notable:

* **Memory-safety holes the checker accepts (open):** GH#424 a block returns a slice of its own
  by-value parameter (prints `99` from another function's storage); GH#425 an implicit
  `T[>..<]& -> T[:]` argument bypasses the grow-shrink store check (prints `999`); GH#429 shrinks
  invalidating references read in `defer` (use-after-free). All filed 2026-11-25/26 with minimal
  repros. These contradict the author's "fully memory safe" (HN2 50226073) as of `1838de4`.
* **Miscompiles under optimization:** GH#313 `u16 * u32` computed at 16 bits at -O1/-O2 (closed);
  GH#332 nested call result stored as empty string at -O1/-O2 (closed); GH#449 a write through a
  self-relative link is lost when the generated C is optimized (open); GH#431 `defer` skipped on the
  false path when a bool function is inlined into a condition (open).
* **Undefined behavior / generated-C issues:** GH#114 UBSan alignment failure on packed data (fixed);
  GH#275 `INT32_MIN` literal formally UB in C (closed); GH#255/#268 stale length in bounds-check
  elimination "allowing OOB write" (closed).
* **Checker performance:** GH#226 exponential check time for nested calls/`defer` (20 levels: ~4 s
  to 0.06 s after the fix).
* **Report noise:** one account filed 32 issues, almost all on 2026-11-07, several duplicating each
  other (#253/#274, #255/#268, #264/#272/#276); two were answered "Not a bug" (#251, #254). GH#121's
  flags and disassembly did not match Goose ("the disassembly shown is not from this program").

### 3.3 Opinions

* Docs: `IshKebab`, `adastra22`, `cartothug`, `jghn`, `wegwerper`, `nnevatie` (HN2) and `tom_`,
  `sodacanner` (HN1) object to LLM-written prose; `adastra22`: he cannot tell "what part of the design
  is yours and what part is accident by Claude". Defenders: `felixgallo`, `knowsuchagency`, `dirkt`,
  `anigbrowl` (HN2) found the docs clear.
* Doc accuracy: `jcmoyer` (HN2) showed the tutorial's first example wrongly says C++
  `vector<string>` makes one allocation per string (SSO); `ModernMech`: "If it can say something
  wrong about a language it has much training data on, what's it saying wrong about a language with
  no training data at all?" The sentence is still there (`goose-src/docs/tutorial.md:51-53`).
  `lilbigdoot` described a similar false comparison claim in another LLM-documented language.
* UB claim: the author says "no undefined behavior"; `groundzeros2015` asked where behavior is
  specified, then "Have you read this document?" (spec is "v4 draft", `goose-src/docs/goose_spec.md:1`).
  DP: a claim, not a proof; he tested one dangling-slice case, which was rejected correctly.
* `fwlr` (HN1): "a pity it was implemented by LLM instead of explored by someone with curiosity";
  `bobbydigitales`/`insanitybit`: an expert using a tool to explore. JUL `Tamas_Papp`: "seems to be a
  single-author AI coded language". NOTE lists maintainability of AI-written code as a challenge.
* Maintenance view from the author (GH#377): "people will more readily try a new language because..
  they don't actually have to learn it"; HN2: "the better LLMs don't break a sweat using it".
* Nobody in the sources reviewed the compiler's code quality directly; DP said no significant
  compiler bugs in his short trial.

---

## 4. Maturity

Facts:
* Repo created 2026-08-30; 4,023 stars and 213 forks on 2026-12-04 (`gh repo view`); latest
  release v2026.5 (2026-12-02). DP saw ~1,800 stars, NOTE 2,245, in late October.
* Spec "v4 draft" (`goose-src/docs/goose_spec.md:1`); README: "Goose is new"; `reusable` builtins
  already deprecated in favor of `slot_pool`/`slice_pool` (banner atop `goose-src/bench/results.md`).
* GH#392 (move to an org): author "it is early, would like things to stabilize a bit first".
* Optimized builds go through the system C compiler; dev builds use libtcc at about 3x runtime cost
  (author, HN2 50225797). Packages come from git repositories or directories (`goose-src/docs/packages.md`); there is no central registry, and GH#176 exploring one was closed as not planned. NOTE, BYTE and DEV list the missing ecosystem as a weakness.
* No independent audit found (DP, TB).

Opinions:
* DP: do not use in production yet; Trellis will not adopt; the workflow (design, numbered plan,
  checksums, verdict column) is worth copying.
* NOTE: "still in an experimental stage". BYTE: doubts a language with "no package manager, a
  minimal standard library" lasts. DEV: "Rust is the lower-risk default"; worth "a small,
  reproducible experiment". `pradn` (HN2): fine as a restricted-purpose language.

---

## 5. Claim-by-claim status

| claim | status | basis |
|---|---|---|
| ~3.5x vs idiomatic C++ | supported by the project's suite, but mostly allocator + teardown against the Windows default heap, no mimalloc row | §1.5, §1.8, §1.9 |
| ~1.2x vs expert C++ | project-only; median 1.17-1.19; expert C++ rows questioned on HN (no `reserve`) | §1.3, §1.5 |
| ~1.1-1.2x vs best safe Rust | project-only; near the suite's own ~10% noise band; no optimized-Rust tier; one commenter's LLM-optimized Rust reverses `records`/`graph` | §1.3, §1.6 |
| less memory | carried by a few variable-enum rows; median row 1.00x vs expert C++ and Rust; ARX: much larger virtual memory | §1.3, §1.10 |
| memory safe, no UB | contested: three open use-after-free repros the checker accepts (GH#424/425/429) | §3.2 |
| independent confirmation | one arXiv study on parallel trees (small win, worse scaling); LangArena's Goose port is the project's own | §1.10 |
