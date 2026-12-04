# Goose: a design model (v2026.5)

Subject: the Goose programming language by Wouter van Oortmerssen,
<https://github.com/aardappel/goose>, release v2026.5 (published
2026-12-02T22:38:39Z, `gh release view v2026.5 -R aardappel/goose`).

## 0. Sources, conventions, what was and was not done

* **`G/`** = the clone `docs/notes/goose-comparison/goose-src`.
  Its HEAD is `3fcfb2f` ("Table-drive BF_FIXELEM member checks…"), and
  `git tag --contains 3fcfb2f` prints `v2026.5`; `gh api repos/aardappel/goose/commits/v2026.5`
  gives the same `3fcfb2f`. So the clone **is** the v2026.5 tag.
* Citations are `G/<path>:<line>` (line numbers from `awk`/`cat -n` on that clone), a URL, or a
  command and what it printed. Anything marked **(inference)** is mine, not the source's.
* Read: `G/README.md`; `G/docs/goose_spec.md` (sections 1–12, App. B, C);
  `G/docs/tutorial.md` §1, §2, §14, §17, §18, §19; `G/docs/command_line.md` §2–5;
  `G/docs/stdlib.md` (std byte sets, slot_pool, slice_pool, vec, base64, gfx compute);
  `G/docs/implementation.md` §6.13, §6.14; `G/docs/design/*` (status lines of all; read in part:
  child_threads, llm_frontier §0 §4.4 §4.5, prior_art §5, soa, jit_backend, wasm);
  `G/bench/design.md`, `G/bench/summary.md`, `G/bench/results.md` (all 1,313 lines);
  `G/bench/run_bench.py` (flags only); release notes v2026.3–v2026.5 via `gh release view`.
  `docs/reference.md` was used only for its section list and one passage.
* **Wiki: empty.** `curl -s -o /dev/null -w '%{http_code} %{redirect_url}' https://github.com/aardappel/goose/wiki`
  printed `302 https://github.com/aardappel/goose`, and
  `git ls-remote https://github.com/aardappel/goose.wiki.git` printed
  `remote: Repository not found.` (the repo reports `"has_wiki":true` via `gh api repos/aardappel/goose`,
  but no wiki page exists).
* **Nothing was built or run.** No Goose compiler was built, no program executed, and no timing was
  taken. Every number below is quoted from Goose's own files.

---

## 1. Identity, goals, non-goals

* One-line pitch: "A memory-safe systems language with no heap allocator, garbage collector, or
  lifetime annotations" (G/README.md:9-11). "There is no heap. Every dynamic value lives inline on
  data stacks managed by the compiler" (G/README.md:19-22).
* Priorities, in order: **"Speed, Safety, Expressiveness."** (G/docs/goose_spec.md:32).
* The language says it has the *only* borrow checker it needs in one rule: a reference must not
  outlive the variable owning its target, and must never observe its target at a wrong type; "no
  aliasing or exclusivity restrictions" (G/docs/goose_spec.md:3903-3911).
* Benchmark aim: "Goose tests whether inline data structures and language-level memory management
  can outperform C++ and Rust while preserving memory safety" (G/bench/design.md:7-8); C++ expert
  layouts are reproducible by hand, and "Goose aims to make them convenient and memory safe in
  ordinary code" (G/bench/design.md:67-70).
* Stated non-goals / out of scope for v1 (G/docs/goose_spec.md:4826-4831): error-value conventions;
  move operations for resizables; nested root owners and arrays of root owners; two-way growth
  arrays; inline compaction / copying GC for pools; mixed-type pools; **alignment annotations and
  explicit vector types**; dynamic stacks; labeled break; namespace privacy, re-exports, nesting.
  README repeats a subset (G/README.md:605-609).
* Provenance: designed by van Oortmerssen; "This repo was produced almost entirely with AI, from a
  human language design" — the README credits "Claude Fable" with "Compiler implementation,
  Benchmarking, Sample & Doc writing" (G/README.md:617-624). Compiler written in C++, styled after
  his Lobster compiler (G/README.md:633-650).
* Maturity: repo created 2026-08-30, 4,023 stars at query time
  (`gh api repos/aardappel/goose --jq '{created_at,stargazers_count}'`); releases v2026.1 (Oct 14)
  through v2026.5 (Dec 2) (WebFetch of https://github.com/aardappel/goose/releases). README: "Goose is new"
  (G/README.md:603).

---

## 2. Paradigm and surface

**Paradigm.** Imperative, value-semantic, expression-oriented, whole-program, monomorphized. No
inheritance, traits or vtables: ADTs are "the only dynamic-polymorphism mechanism"
(G/docs/goose_spec.md:562-564). No closures-as-objects or runtime function pointers
(G/docs/goose_spec.md:2992-2996).

**Syntax.** C/Rust style: `{}` blocks, `//` and nesting `/* */`, semicolons, postfix type
annotations `x: T` (G/docs/goose_spec.md:121-124). `if`, `match`, `block` and bare blocks are
expressions; assignment and `++`/`--` are statements (G/docs/goose_spec.md:165-168). Type syntax
is postfix throughout (`T[k]`, `T&`, `T[:]`, `T?`, `T&<u8>`, `Shape..`); the only prefix is
`const` (G/docs/goose_spec.md:187-194). Left-to-right evaluation everywhere
(G/docs/goose_spec.md:202-205). Other surface: `let`/`var`, `guard … else {}`, `loop`, `defer`
(block-scoped, runs on every exit incl. `return … from`; G/docs/goose_spec.md:2596-2614),
`const for` / `const if` specialization-time expansion (implemented; G/docs/design/const_for.md:3-6),
UFCS `a.f(x)` ≡ `f(a, x)` (G/docs/goose_spec.md:441-443), `.=` to bind/rebind a reference vs `=`
to write through it (G/docs/goose_spec.md:751-773).

**Types.**
* Scalars `i8..i64 u8..u64 f32 f64 bool`; every integer op computes at its operands' exact width,
  no promotion (G/docs/goose_spec.md:222-226, 2203-2206). `%` is Euclidean
  (G/docs/goose_spec.md:2211-2218). Signed overflow: abort in debug, **wrap in release**; unsigned
  always wraps; division by zero always aborts (G/docs/goose_spec.md:2233-2246). `f32` stays 32-bit;
  implicit widening only when value-preserving (G/docs/goose_spec.md:233-240, 261-264).
* `varint` (LEB128 / zigzag) is a storage-only type for fields and elements, written only at
  construction (G/docs/goose_spec.md:230-232, 598-625).
* Structs are **packed by default**, no automatic padding; `pad`/`pad n` for foreign layouts;
  fields mutable unless `let` (G/docs/goose_spec.md:272-284). Nominal; generic structs
  monomorphized (G/docs/goose_spec.md:309-311).
* The array family, all laid out `[metadata][elements…]` inline (G/docs/goose_spec.md:331-344):
  `T[k]` fixed; `T[]`/`T[u8]`/`T[varint]` sized at construction then frozen; `T[..k]` / `T[..]`
  limited (inline capacity); `T[>..]` grow-only; `T[>..<]` grow-shrink. Arrays of variable-size
  elements are **sequential**: iterate, no random index, no pop (G/docs/goose_spec.md:394-401).
* ADTs: tag + payload; each ADT usable in **fixed mode** (`Shape`: max-payload size, overwritable,
  no interior references) or **variable mode** (`Shape..`: own-variant size, interior references,
  never variant-replaced) chosen at use site (G/docs/goose_spec.md:567-590). Case functions = one
  overload per variant, dispatched through a jump table (G/README.md:206-216).
* Strings: no string type; any `u8` array (`u8[>..]` builder, `u8[]` finished, `u8[..16]` small
  inline, `u8[:]` view); literals are static `const u8[:]`; UTF-8 is a library convention
  (G/docs/goose_spec.md:635-642; G/README.md:161-163).
* References `T&`: one machine address, transparent (no `*`/`->`), no pointer arithmetic or casts,
  "never dangles" (G/docs/goose_spec.md:733-741). Optionals `T?` = nullable reference, narrowed by
  `if`/`while`/`guard`/`assert` (G/docs/goose_spec.md:803-828).
* Relative references `T&<u8|u16|u32|u64|varint>`: self-relative (offset from the field, same
  array) or pool-relative `T&<u32 in pool>` (offset from a named global pool's base, biased by 1)
  (G/docs/goose_spec.md:843-849; G/docs/goose_spec.md:5142-5146). A value containing
  self-relative links cannot be copied (G/docs/goose_spec.md:896-900).
* Slices `T[:]` = reference + element count, carry a root, "the universal 'process a range'
  parameter type" (G/docs/goose_spec.md:1068-1074).
* Index/bound types `u32 in a` / `u32 upto a`: an integer validated once against a global grow-only
  array `a` that then can never shrink; indexing `a` with it needs no check
  (G/docs/goose_spec.md:1118-1125, 1183-1187).
* `root struct`: an owner grouping independently stored fields (several resizables), only as a
  local/global, never copied, passed by `&` (G/docs/goose_spec.md:498-541).

**Generics and function values.** An untyped parameter is generic; everything monomorphized;
type args inferred (G/README.md:324, 340-347). No size/const-generic parameters
(`fn f<N>(a: i64[N])` is an error; G/docs/goose_spec.md:373-374). Function values are
compile-time entities passed as generic parameters (`foo(1) { print(it) }`, `{ x => … }`), cannot
be stored/returned/put in data; every call is direct and inlinable; a `return` inside a block
returns from the lexically enclosing function, via the `return from` mechanism
(G/docs/goose_spec.md:2947-3002). Polymorphic-recursion / nested instantiation limit 16
(G/docs/goose_spec.md:320-327).

**Errors.** `return E from f` returns from the innermost active call of `f` any number of frames
up; statically checked that every call site lies inside an `f` call; implemented as a hidden
per-frame discriminant, no unwinder (G/docs/goose_spec.md:3402-3420); the discriminant is one
thread-local int, a load plus never-taken branch per call on a propagation path
(G/docs/goose_spec.md:5223-5229). No required error convention (G/docs/goose_spec.md:3431-3434).

**Modules.** `import a.b.c;` includes a file once; packages via `import name from "source";` in
the root file only (dir or git `owner/repo@ref`), one version per program; `namespace image;` with
`image::name`; **all declarations public in v1**; order-independent top level
(G/docs/goose_spec.md:4528-4560). File-local namespace aliases added in v2026.5 (PR #325, release notes).

---

## 3. Memory model

### 3.1 The pieces

A program's memory is (G/docs/goose_spec.md:66-82):
* the native call stack (fixed-size locals and temporaries);
* **N data stacks**: large virtual reservations, committed on use; N computed statically;
  each is a bump pointer; growth never moves memory;
* static data (literals, `const` globals with compile-time initializers), shared by all thread
  instances.

"There is no general-purpose heap and no `malloc`" — the runtime itself allocates only for thread
queues (G/docs/goose_spec.md:80-82; queues "stored outside stack memory", G/docs/goose_spec.md:4746-4747).

**The stack invariant** (G/docs/goose_spec.md:92-115): (1) values pushed in lifetime order,
popped en masse at scope exit; lifetimes on a stack strictly nested; (2) **at most one resizable
live per stack, always topmost**, so growth is a bump with **no capacity check** (address space
pre-reserved, guard pages abort); (3) two simultaneously live resizables never share a stack,
sequential lifetimes reuse stacks; (4) a variable-size value may be buried once constructed; while
it is under construction nothing else allocates on that stack; (5) fixed values on the native stack;
the outermost resizable's length header lives in the owning frame. "The compiler proves all of this
statically; there is no runtime bookkeeping beyond the bump pointers themselves."

**Runtime representation** (G/docs/goose_spec.md:5111-5115, 5159-5165): a data stack is
`{ top: byte* }`; allocation `p = S.top; S.top += size`; scope exit restores the watermark; push is
`*(T*)S.top = e; S.top += size; h.len++`. A resizable is a frame header `{ base, len }` + element
region on its stack.

**Stack assignment** (G/docs/goose_spec.md:4376-4392): DFS over specializations from `main`, each
simultaneously live resizable (and stack-resident variable value) takes the lowest free index,
freed at scope exit — "as registers are assigned" (G/docs/design/prior_art.md:441-442). N = max
index + 1. The C backend also moves fixed locals/temporaries > 4096 bytes onto data stacks
(G/docs/goose_spec.md:4394-4400). Variable-class locals *may* use `alloca`, but "the current backend
places them on data stacks" (G/docs/goose_spec.md:4410-4412).

**Runtime environment** (G/docs/goose_spec.md:4417-4444; G/docs/command_line.md:204, 222-229):
default reservation 2 GB per stack (`--stack-reserve` 64K..256T), 1 MB unmapped gap after each,
32 TB total budget which also caps `hardware_threads()`, max 1024 stacks per thread program
(`GS_MAX_STACKS`). Every value/array ≤ 2^48 bytes/elements, so size arithmetic "cannot overflow" and
the BCE relies on it. Linux/macOS map read/write and let the kernel supply pages on touch; Windows
commits on fault (G/docs/goose_spec.md:5233-5246). Freed (rewound) stack memory stays committed;
`trim_memory()` returns unused pages (G/docs/goose_spec.md:84-88).
Platforms without address-space reservation (wasm) would fall back to index-based references and
checked growth — **a proposal, not implemented** (G/docs/design/wasm.md, "This is a proposal and is
not implemented").

### 3.2 How dynamic data works

* **Growable arrays.** `T[>..]` / `T[>..<]` top their own stack; push/append bump the stack
  (G/docs/goose_spec.md:1558). References into `T[>..]` stay valid as long as they can be named;
  `push` returns a reference to the new element (G/docs/goose_spec.md:416-417, 835-837).
  Exact-size growth: a grown-to-n array occupies n elements (G/bench/design.md:56-57).
* **Strings** are `u8` arrays (above); `str(...)` builds a fresh `u8[>..]` at its destination, so
  `words.push(str("item", i))` writes directly into the element (G/docs/goose_spec.md:663-666).
* **Nested variable data stays inline**: e.g. `u8[][>..]` (array of strings) is one block, no
  pointers (G/docs/tutorial.md:44-63); a struct may hold variable-size fields at any position
  (reached by dynamic offset) but at most **one resizable, as its final field**
  (G/docs/goose_spec.md:472-482, 498). The README's `Order` example: 29 bytes, 0 allocations vs C++
  160 B/1 alloc and Rust 153 B/4 allocs (G/README.md:167-179).
* **In-place construction guarantee**: a constructed non-fixed value is built directly in its
  receiving storage through any depth of calls and `if`/`match`/case dispatch
  (G/docs/goose_spec.md:1402-1412). Construction contexts: `let`/`var`, by-value argument slot,
  `return`, `push`/`append`, a field/element of a value under construction
  (G/docs/goose_spec.md:1277-1284).
* **Dynamically sized returns**: the callee is compiled knowing the destination stack (statically or
  as a hidden argument), writes the element data there, and returns only metadata (lengths) in
  registers; destinations are `let x = f()` (fresh region), `v.push(f())` (top of `v`'s stack),
  `g(f())` (arg slot), `x = f()` (x's stack) (G/docs/goose_spec.md:2810-2824). Two request kinds —
  "one value of type R" or "a run of elements" (for `append`) — are part of the specialization
  signature (G/docs/goose_spec.md:2850-2868). Guaranteed NRVO when every return returns the same
  local; different locals on different paths → copies, with a compiler warning
  (G/docs/goose_spec.md:2826-2839).
* **Copies are explicit.** Fixed-size values copy by value; non-fixed lvalues are never copied
  implicitly (bind by reference or need `copy(x)`); O(size) cost; no move in v1
  (G/docs/goose_spec.md:1203-1271).
* **Freeing**: only scope exit resets stack pointers; "no destructors, no `Drop`, no reference
  counting"; `defer` runs code but releases nothing (G/docs/goose_spec.md:1263-1268). Freeing a
  nested million-element structure "takes a single store" (G/README.md:34-37).
* **Shrinking a grow-only array** is legal only where the compiler sees nothing live refers into it;
  checked "exact to the store", naming the holder and the line (G/docs/goose_spec.md:1553-1598).
* **Non-nested lifetimes**: stdlib `slot_pool<T>` (root struct of `items: T[>..]` + free list;
  `alloc_ref`, `free`) and `slice_pool<T>` (contiguous runs, first-fit, coalescing,
  `realloc_slice`, `trim` for `u8`) replace the deprecated `reusable`/`reusable[]` builtins
  (G/docs/stdlib.md:706-724, 808-823; G/docs/goose_spec.md:1978-1984). Freed slots are never
  returned to the OS by the pool itself; a stale reference reads "a different value of the correct
  type" (G/docs/goose_spec.md:2003-2007).
* **Recursion**: opt-in via `recursive fn` on a cycle's entry; all cycle functions fully typed;
  **no function in the cycle may call into the cycle while one of its non-fixed locals is in scope**
  (and no non-fixed temporary of the calling statement may be live), so recursion depth consumes
  only the native stack; growable data that outlives a recursive call is owned outside the cycle and
  passed in (G/docs/goose_spec.md:3126-3200). A recursive call's non-fixed result may only be
  returned or pushed into storage owned outside the cycle (G/docs/goose_spec.md:3186-3200).

### 3.3 Roots and lifetimes

* Every reference/slice has one or more static **roots** (a local, global or temporary bounding the
  target's scope); exact vs inexact roots; functions are compiled in call-graph order and
  **specialized per distinct root**, "the precision of Rust lifetimes through monomorphization, with
  no syntax" (G/docs/goose_spec.md:3915-3927).
* Store rule: `r` may be stored into a location owned by `L` only if `scope(root(r)) ⊇ scope(L)`
  (G/docs/goose_spec.md:3946-3960). Errors name the root and destination (G/README.md:123-140).
* Prior-art claim: no precedent found for liveness-assigned stacks, the one-resizable-on-top
  invariant, specialization per root in place of lifetime parameters, a recursion restriction that
  keeps the stack count constant (G/docs/design/prior_art.md:439-455).

### 3.4 What is forbidden (consolidated)

| Forbidden | Source |
|---|---|
| A resizable as an array element, or anywhere but local/global, by-value param, return, last field of a struct, variable-ADT payload | G/docs/goose_spec.md:477-482 |
| More than one resizable in an ordinary struct (use `root struct`) | G/docs/goose_spec.md:498 |
| Random indexing / pop of arrays of variable-size elements | G/docs/goose_spec.md:394-401 |
| References into a fixed-mode ADT payload; replacing a variable-mode ADT's variant in place | G/docs/goose_spec.md:570-587 |
| Copying any value that contains self-relative references | G/docs/goose_spec.md:896-900 |
| Shrinking a grow-only array while a reference/slice into it is live; any shrink of an array named by an index type | G/docs/goose_spec.md:1553-1598, 1183-1187 |
| References/slices into `T[>..<]` outside variables, or live across its next shrink | G/docs/goose_spec.md:830-833 |
| Non-fixed locals/temporaries live across a call into a recursive cycle; by-value non-fixed params in cycle functions | G/docs/goose_spec.md:3136-3152 |
| Escaping closures, stored function values, runtime function pointers | G/docs/goose_spec.md:2992-2996 |
| Root owners copied, passed/returned by value, put in arrays | G/docs/goose_spec.md:526-528 |
| Non-flat values (any reference at any depth) across threads; non-flat globals reachable from a worker | G/docs/goose_spec.md:4723-4739 |
| Separate compilation / shared libraries of Goose code | G/docs/tutorial.md:1659-1661 |

---

## 4. Safety

**Definition.** "Safety here means: no out-of-bounds access, no access to memory at a type other
than the one it was written with, no dangling references into freed or retyped memory. It does
*not* mean Rust-style aliasing control; type-safe reuse of an element (reading a valid but
logically stale value) is permitted where explicitly noted." (G/docs/goose_spec.md:32-37).

**Runtime checks that remain** (abort; uncatchable except that a contained worker's abort ends only
that worker) (G/docs/goose_spec.md:4079-4108): array/slice index out of bounds and index-type
conversions (elided where proven); pool `free` out of range; slice-pool misuse; limited-array
capacity overflow; shrink below empty; relative-reference offset overflow at store (only where the
root can exceed the width); debug-only integer overflow and value-changing `as`; division by zero;
`assert`/`abort`; guard-page hits; native stack exhaustion. Spec says bounds checks "can be disabled
wholesale in a designated unsafe-fast build" (G/docs/goose_spec.md:4083-4086); **no such flag is
listed** in `G/docs/command_line.md` (my `grep -n -i 'unsafe' docs/command_line.md` finds only
`--unsafe-no-rf-check`, line 506, which drops `return from` checks "only for measuring").

**Bounds-check elimination** (G/docs/goose_spec.md:4465-4520): required to be sound only; runs per
specialization after optimization; facts beyond ordinary flow: index types, type-based effect
separation, grow-only monotonicity, static roots, static extents, total ops (Euclidean `%`,
completed `pop`); interprocedural — each call site records facts about lengths/integers it passes,
callee enters with the meet; callees summarized (what they may resize/overwrite) as a call-graph
fixpoint. Known gap: indices loaded from memory keep their check unless stored with an index type
(G/docs/goose_spec.md:4964-4973). Bench: "Every check that survives elsewhere is an index that came
out of memory" (G/bench/results.md:847-852).

**`checkfree fn`**: compile error if any index/slice check (or index-type conversion) remains in
the function, its specializations, `simd` versions, inlined copies, and everything it calls; the
spec fixes a minimum set of proofs every implementation must make (G/docs/goose_spec.md:3718-3767).

**`--bce-lines`**: "Report, for each source line, how many bounds checks the compiler removed and
how many it kept" (G/docs/command_line.md:206); a check in inlined stdlib code counts on the line of
the call (G/docs/implementation.md:5017-5020). `--no-bce` keeps every check and disables
`checkfree` verification (G/docs/command_line.md:207); it also loses the loop-view hoist
(G/docs/implementation.md:218). `--stats` prints totals, e.g.
`bce: elided 11/11 index and 0/4 slice checks` (G/docs/tutorial.md:1584-1588). BCE is also fuzzed
(`bench/bce_fuzz.py`, off-by-one mutations, JIT on/off; G/docs/implementation.md:5021-5026).

**Serialization safety**: `from_bytes` verifies framing, tags, lengths, canonical varints and every
self-relative link before the bytes become a value; failure → `false` + empty array; verifies
safety, not integrity (G/docs/goose_spec.md:4128-4134, 4810-4818).

**What "memory-safe" does NOT cover** (from the sources):
* Stale reads through pool slots / limited arrays / removed grow-only elements: logic bugs by
  design (G/docs/goose_spec.md:4122-4126; G/README.md:436-438).
* Pool double-free can hand out the same elements twice — "never anything outside the array"
  (G/docs/goose_spec.md:2050-2053).
* Aliasing: permitted; no exclusivity (G/docs/goose_spec.md:3908-3911).
* Integer overflow wraps silently in release (G/docs/goose_spec.md:2233-2246); the bench notes a
  real `u8` wrap bug in the first `blur` (G/bench/results.md:1095-1099).
* C code via `extern fn` / packages: "all bets are off" (G/docs/tutorial.md:1464-1467;
  G/docs/tutorial.md:1652-1658).
* Leak-freedom inside pools is not claimed; owning handles that would close "the leak and
  double-free hole of pools" are a research proposal (G/docs/design/llm_frontier.md:112-118;
  G/docs/design/ownership.md: "Research note, November 2026. Nothing here is implemented").
* Spec conformance is not complete: v2026.5 added "strict expected-failure fixtures" for confirmed
  compiler defects and several spec violations (release notes PRs #442, #450–#454, #458).

---

## 5. Concurrency, parallelism, SIMD, GPU

**Threads share nothing** (G/docs/goose_spec.md:4663-4759):
* `thread_fn` + everything it calls is compiled as a **separate program** with its own stack
  assignment N′; each thread instance carries a pointer to its own block of stacks (one hidden base
  in a register).
* Worker count decided at run time: `thread_spawn(worker, args…) -> id`, `thread_wait(id) -> bool`,
  `thread_spawn_contained` (abort ends only that worker; message retrievable via
  `thread_wait(id, msg)`), `hardware_threads()`.
* Globals are **copied** into each worker at spawn; no global is shared; non-flat globals are
  errors in worker-reachable code (except `let`/`const` globals viewing static data).
* Args and messages must be **flat** (no references at any depth); passing is a copy (memcpy of a
  contiguous value). Typed queues, one per flat type: `qput(v) -> bool` (never blocks; false when
  at its limit), `qget<T>()` (blocking), `qpoll<T>()`, `qget<T>(ms)`, `qlimit<T>(n)`.
* "Data races, locks, atomics and memory orderings do not exist in the language"
  (G/README.md:65-68). JIT runs cannot start threads (TinyCC cannot place TLS;
  G/docs/command_line.md:95-97).
* Relative-reference structures cannot go through queues directly (not flat); serialized byte
  images can (G/bench/design.md:216-220).

**Cost of share-nothing on data-parallel kernels** (Goose's own measurements, issue #234, 8 cores,
G/docs/design/child_threads.md:127-138): image filters 4K: 1 core 78 ms, 8 queue workers 38 ms,
8 pooled in-place workers (prototype) 10 ms; 128 MB i64 transform: 151 / **418** / 50 ms (queues
slower than one core because main copies 128 MB through messages each pass). `thread_spawn` +
`thread_wait` ≈ 40 µs per worker + 7–10 µs per 2 GB stack region (Windows, 32-thread box;
G/docs/design/child_threads.md:145-160).

**Shared-memory parallel loops: not implemented.** `par for` / `simd for` / `par simd for` with a
dormant parent and proven disjoint writes is a research note: "Research note, November 2026.
Nothing here is implemented" (G/docs/design/child_threads.md:43, 59-112). Coroutines likewise
(G/docs/design/coroutines.md: "Research note, October 2026. Nothing here is implemented").

**SIMD — what exists:**
* No explicit vector types (out of scope, G/docs/goose_spec.md:4829-4830). Vectorization is left
  to the C compiler; exact-width integer arithmetic is meant to let it vectorize
  (G/docs/goose_spec.md:225-226).
* `simd fn`: function multiversioning — baseline + AVX2 (level 1) + AVX-512 (level 2) copies,
  dispatched per call by a CPU check; must compute exactly what the baseline does; **only under
  clang on x86-64**, ignored by MSVC, gcc, TinyCC (G/docs/goose_spec.md:3652-3668;
  G/docs/implementation.md:6298-6317). Measured over 50 programs: 1–4% total, "inside the run-to-run
  noise" (G/docs/implementation.md:6378-6390). No benchmark in the suite uses it (my
  `grep -n 'simd' bench/goose/*.goose` printed nothing).
* Elementwise `+ - * /` on structs of 2/4/8/16 same-width floats (≤ 64 B) lowered to GCC/clang
  vector extensions (`GS_VEC`, clang/gcc only); 1.25–1.6x on goose-fft radix-8
  (G/docs/implementation.md:6394-6438).
* Runtime byte-set scans use SSE2/SSSE3 on x86-64 and NEON on AArch64 (G/docs/stdlib.md:303-310).
* **FP contraction is turned off for the whole translation unit** (`#pragma clang fp
  contract(off)` etc.) so versions and targets give identical float results; FMA only through
  explicit `math.mul_add`, whose rounding is implementation-chosen
  (G/docs/implementation.md:6330-6356; G/docs/goose_spec.md:3670-3680). Multiply-then-add is never
  fused.
* Packed (unaligned) layouts are a known SIMD risk; alignment is open item 10
  (G/docs/goose_spec.md:5021-5028; G/bench/design.md:117-124).
* No `restrict` is emitted today; emitting it from distinct roots is proposed
  (G/docs/design/llm_frontier.md:77-83). This is why MSVC leaves the flat `blur` scalar
  (G/bench/results.md:732-739).

**GPU.** The stdlib `gfx` module (SDL3 GPU: D3D12/Vulkan/Metal) has compute pipelines and
`dispatch(x,y,z)` (G/docs/stdlib.md:1742-1749, 2158-2168), but kernels are **GLSL 450** compiled at
build time by `embed_shader` to SPIR-V/MSL/HLSL (G/docs/stdlib.md:1775-1788). Compiling Goose code
itself to GPU is a proposal deferred until `par for` exists, with listed mismatches (packed vs
std430 layout, i64 `.len`, no workgroup/shared-memory/barrier/atomic expression, float semantics)
(G/docs/design/llm_frontier.md:1473-1519).

---

## 6. Compilation model

* Closed-world, whole-program compiler; functions typechecked and specialized in call-graph order
  (callers before callees) (G/docs/goose_spec.md:4359-4362).
* Each function compiled once per unique (argument types, reference roots, writability
  provenances, destination/target stacks and request kinds, static fn values); stacks are
  compile-time constants inside a specialization, so pushes become direct bumps of a known global;
  hidden stack arguments where one body is shared (G/docs/goose_spec.md:4366-4372). Identical C for
  different specializations is merged into one C function (v2026.5 PR #369, release notes).
* Output: **one C file** for the whole program (G/README.md:73-75, 397). "Compilation target: C/C++
  first, LLVM later" (G/docs/goose_spec.md:4460).
* C compilers for `goose build`: `msvc`/`cl`, `clang-cl`, `clang`, `gcc`, `cc`; chosen by `--cc`,
  `GOOSE_CC`, `~/.goose/config`, else auto-detect (G/docs/command_line.md:140-155). C always built
  at `/O2` or `-O2` except under `--debug` (`/Od /Zi`, `-O0 -g`) (G/docs/command_line.md:157-164).
  Goose's own `-O0/-O1/-O2` controls Goose-level inlining; constant folding/propagation at all
  levels (G/docs/command_line.md:200).
* **TinyCC JIT** (`goose file.goose` / `goose run` / `--jit`): same C compiled in-process by vendored
  TinyCC, no file written, no toolchain needed (Linux needs libc headers)
  (G/docs/design/jit_backend.md:18-31; G/docs/command_line.md:68-72). TinyCC does not optimize; no
  threads; extern libm only (G/docs/command_line.md:95-104). Bench: JIT is 3.48x the compiled time
  (geomean, incl. compile), floor 30.5 ms (G/bench/results.md:533-536).
* Runtime macros: `GS_DEBUG`, `GS_STACK_RESERVE`, `GS_THREAD_STACK` (8 MB), `GS_STACK_GAP`,
  `GS_STACK_BUDGET`, `GS_MAX_STACKS`, `GS_SIMD` (G/docs/command_line.md:220-229).
* Prebuilt compilers: Windows x64, Linux x64 (glibc ≥ 2.35), macOS arm64/x64 (≥ 13.3); Homebrew
  `goose-lang` (G/README.md:444-467).
* Compiler size: README says "about thirty thousand lines of C++" (G/README.md:603-604); my
  `cloc --include-lang='C++,C/C++ Header' --exclude-dir=runtime src` printed **54,439 code lines**
  (66 files; 72,157 physical lines by `wc -l`), plus 5,715 physical lines in `src/runtime`. The
  README figure is stale or counts differently (inference).

---

## 7. Interop

* `extern fn name(...) -> T [= "c_symbol"];` binds a C function; top-level, fully typed, not
  generic; direct C call; slices cross as `{data, len}`; only C-representable types; prototypes
  emitted (G/docs/goose_spec.md:3440-3460; G/README.md:388-396).
* `extern "lib" { ... }` dynamic externs: bind a shared library by name at program start, works in
  the JIT without a toolchain (G/docs/design/jit_backend.md:27-31; implemented since v2026.4 PR #59).
* `export fn` makes a Goose function C-callable (top-level, non-generic, ≤ 1 typed return, no
  `return from`, no builder params); host calls `goose_init`/`goose_exit`; not thread-safe
  (G/docs/goose_spec.md:3591-3600; G/docs/tutorial.md:1680-1735). `goose build --shared` builds a
  `.so/.dylib/.dll` (G/docs/command_line.md:168); `--standalone --header` emits C + header for a C
  host (G/docs/tutorial.md:1705-1708).
* A program's own C: sidecar `foo.build` with `c_sources = [...]` (G/README.md:534-541).

---

## 8. Tooling

`goose run|build|check|format|lsp|toolchain|completion|help` (G/docs/command_line.md §1–11 headings);
`--diagnostics json`, `--stacks`, `--specs`, `--stats`, `--bce-lines` (G/docs/command_line.md:198-216);
formatter `goose format` (v2026.4 PR #80); language server with VS Code extension, Neovim/Helix/Emacs
configs (G/README.md:553-563); tree-sitter grammar (v2026.3 PR #50; checked in, v2026.5 PR #320);
debugger support via `-g` (`#line` directives + `<stem>.debug.json`) (G/docs/command_line.md:165) and
"Goose Debugger" (v2026.5 PR #396); packages from git/dirs (G/docs/packages.md); test suite on
Windows/macOS/Linux CI plus a sanitizer job (G/README.md:546-551, 603-606); 32 sample programs in `ls G/samples` (`01_tour` … `32_pool_worker_snapshots`; the README
says "thirty-one", G/README.md:87, 577). Stdlib modules: std, exception, dictionary, slot_pool, slice_pool, vec, mat, quat,
math, os, ffi, binary, base64, csv, json, regex, plus packages gfx, audio, physics (Box3D), ui
(Nuklear) (G/docs/stdlib.md section list; G/README.md:581-589). No subprocesses or networking in v1
(G/docs/tutorial.md:1668-1671).

---

## 9. Limitations (as stated)

README list (G/README.md:424-438) and tutorial §18 (G/docs/tutorial.md:1622-1671):
1. You must think about where data lives (owner + scope); non-nesting lifetimes need pools.
2. Recursive functions cannot keep growable data across a recursive call.
3. Arrays of variable-size elements can be iterated but not indexed (unless a side index is kept).
4. Fixed-mode enum: no interior references; variable-mode enum: no overwrite.
5. No escaping closures, no function pointers, no dynamic dispatch beyond ADT tags; whole-program
   only ("also what stops you writing a plugin system").
6. Non-standard FFI is outside worker isolation.
7. Pools manage elements loosely: stale slots read the next owner's data.
8. v1 omissions: no move for resizables, no nested root structs or arrays of them, no labeled break,
   no namespace privacy, no subprocesses/networking.
9. One resizable per ordinary struct (tail).

Plus the costs the bench names (G/bench/design.md:117-151): exact-width arithmetic (u8 wrap),
packed unaligned layout vs SIMD, **no aliasing information** to the backend, bounds checks, O(size)
copies with no move, stack-discipline friction (non-nested lifetimes, recursion), page-granular
commit at tiny sizes. Open items (G/docs/goose_spec.md:4948-5035): mixed-signedness ergonomics, BCE
gaps (disjunctive loop exits, loaded indices), lifetime precision in `return from` and cycles,
error sugar, move, "current pool" destinations, mixed-type pools / pool GC, nested owners, queue
surface (select, fairness, sending relative-ref trees), SIMD/alignment, labels, wasm, region
tracking for self-relative copies.

---

## 10. The benchmark suite

### 10.1 Methodology as stated

* Generated by `bench/run_bench.py` on **2026-10-16 14:59** (G/bench/results.md:9), compiler built
  in Release from `f6d31d0e`, no optional native packages (G/bench/results.md:541-549). 528
  measurements, 48 benchmark/size combinations, checksums agree across all implementations and
  toolchains (G/bench/results.md:36-37, 558-561).
* Machine: AMD Ryzen 9 9950X3D, 94 GB RAM, Windows 11 10.0.26200 (G/bench/results.md:43-45).
* Toolchains (G/bench/results.md:46-50): MSVC 19.51.36260 (`v145`) `/O2`; clang-cl 22.1.3 `/O2`
  (C++20 for C++ rows); Goose `goose -O2` → C (`--standalone`, G/bench/run_bench.py:433) then each
  C toolchain on the same C; Goose JIT `-O2 --jit`; Rust rustc 1.98.0 `-O -C codegen-units=1`.
  No `target-cpu` beyond x86-64 baseline for Rust or C++; Rust bounds checks on, unwinding panics
  (G/bench/results.md:673-679). Goose and Rust are both checked; C++ is the unchecked baseline
  (G/bench/design.md:129-133).
* Timing: **best of 3 whole-process wall clocks after 2 discarded warm-ups**; memory = peak working
  set (larger of the toolchains) (G/bench/results.md:28-30); input generation, construction and
  teardown inside the timing (G/bench/results.md:31-35); **no core pinning**
  (G/bench/summary.md:69-71). Startup floor: Goose 13.1 ms / 7.8 MB, C++ 13.8 ms / 7.8 MB
  (G/bench/results.md:52).
* Three sizes per benchmark; ratios read only at `large` (G/bench/results.md:19-21,
  1050-1052).
* Tiers: *idiomatic* C++ (`unique_ptr`, `vector<string>`, `unordered_map`, `std::variant`),
  *expert* C++ (reserved arena + indices, `string_view`, flat offsets, open addressing, CSR), *rust*
  = best safe Rust row per benchmark; suite number = geometric mean over 16 at `large`
  (G/bench/results.md:57-63). Only std in Rust (no hasher crates) (G/bench/results.md:656-658).
* **Aggregate selection rule (disclosed)**: per backend and tier it takes the *fastest* Goose
  implementation; memory uses the *lowest-memory* Goose implementation separately — "No single
  implementation has all of these results" (G/bench/summary.md:58-67).
* Stated noise: differences < ~10% are noise, ~15% for graph-linked and lru; malloc-bound rows move
  up to 23% run to run; a < ~10% change in the "vs idiomatic" geomean is not significant
  (G/bench/results.md:1023-1035). Raw results kept locally in git-ignored `bench/gen/`
  (G/bench/results.md:621-623).

### 10.2 The sixteen benchmarks (large size; ratios > 1 = Goose ahead)

Ratios from G/bench/results.md:68-86; "stresses" from the per-benchmark sections
(G/bench/results.md:166-447) and G/bench/design.md:193-209. Time cells are v145 / clang.

| # | benchmark | what it does / stresses | vs idiomatic C++ | vs expert C++ | vs best safe Rust | memory vs idiom / expert / Rust |
|---|---|---|---:|---:|---:|---:|
| 1 | sum | control: build flat i32 array (N=128M), scan 8× | 1.60 / 1.52 | 1.11 / 1.14 | 1.05 / **0.98** | 1.42 / 1.00 / 1.00 |
| 2 | push | push N=64M records, keep refs to every 64th (stable refs into growing array) | 3.13 / 3.08 | 1.19 / 1.93 | 1.08 / 1.08 | 1.87 / 1.00 / 1.00 |
| 3 | strlist | split text into N=8M words, keep list, scan 4× (array of variable-size strings) | 3.52 / 3.27 | 1.32 / 1.20 | 1.24 / 1.22 | 3.12 / **0.88** / 1.04 |
| 4 | records | log of N=16M variant records, aggregate 4× (variable-mode enum) | 2.77 / 2.28 | 1.49 / 1.42 | 2.26 / 2.02 | 4.79 / 3.74 / 3.98 |
| 5 | tree | complete binary tree depth 24, sum 8× (pool + typed relative refs) | 4.41 / 4.07 | 1.19 / 1.12 | 1.09 / 1.03 | 2.65 / 1.00 / 1.00 |
| 6 | interp | expression tree depth 24, evaluate 8× (case-function dispatch, 5/9-byte nodes) | 5.51 / 6.13 | 1.35 / 1.39 | 1.41 / 1.29 | 3.68 / 2.26 / 2.04 |
| 7 | graph | V=2M vertices, 8V edges, BFS from 4 sources (linked vs CSR, index types, `checkfree`) | 4.96 / 5.49 | 1.12 / 1.23 | 1.16 / 1.32 | 1.31 / 1.00 / 1.00 |
| 8 | words | word frequency over N=16M words (hash table, string keys) | 2.20 / 2.53 | 1.38 / 1.66 | 1.30 / 1.74 | 1.34 / 1.51 / 1.32 |
| 9 | particles | N=4M particles, 200 steps of f32 vector math (flat float control) | 1.20 / 1.00 | 1.07 / 1.00 | 1.00 / 1.03 | 1.00 / 1.00 / 1.00 |
| 10 | sexp | generate/parse N=300k s-expressions, walk 4× ("flagship": many small linked nodes, inline text) | 3.72 / 3.41 | 1.14 / 1.18 | 1.11 / 1.16 | 5.04 / 2.57 / 2.43 |
| 11 | lru | LRU of cap N/8 under N=32M skewed lookups, invalidate every 16th (non-nested lifetimes, relinking) | 3.36 / 4.23 | **0.88** / 1.09 | **0.81** / 1.09 | 3.16 / 1.36 / 1.03 |
| 12 | scene | scene graph depth 16, 16 animated frames (inline child refs, float + pointer) | 5.78 / 7.06 | 1.09 / 1.22 | **0.82** / 1.02 | 1.33 / 1.99 / 1.35 |
| 13 | calc | parse+eval N=1.6M small expressions, a third malformed (`return from`, local pools in recursion) | 4.06 / 3.74 | 1.07 / **0.91** | **0.91 / 0.89** | 1.00 / 1.00 / 1.00 |
| 14 | bintrees | Benchmarks Game binary-trees depth 19 (allocator benchmark) | 15.58 / 15.82 | 1.91 / 2.00 | 1.14 / 1.16 | 2.27 / 1.13 / **0.99** |
| 15 | respond | build+render N=1.6M JSON responses (DTO with string + list of records) | 2.10 / 2.08 | 1.09 / 1.01 | 1.19 / 1.35 | 1.01 / 1.00 / 1.00 |
| 16 | blur | 16 passes of 3×3 blur over 8192² u8 image (flat scalar, bounds checks, no alias info) | 3.59 / 3.96 | 1.90 / 1.16 | 1.00 / 1.12 | 1.34 / 1.00 / 1.00 |
| | **geomean** | | **3.51 / 3.54** | **1.24 / 1.26** | **1.13 / 1.19** | **1.95 / 1.32 / 1.25** |

### 10.3 Where Goose loses or ties (as stated)

* `calc`: 481/491 ms vs Rust arena 436 ms (G/bench/summary.md:33-34); attributed to a global
  cursor, the `return from` discriminant and varint decode (G/bench/results.md:985-987).
* `lru`: 2,760/2,068 ms vs Rust 2,249 — loses under MSVC, wins under clang
  (G/bench/summary.md:34-35). Self-relative relinking cost 1.5x vs indices; the `in pool` form makes
  it competitive under clang; MSVC schedules base+offset loads worse (G/bench/results.md:935-975).
* `scene`: 460/371 ms vs Rust 379 — loss under MSVC, level under clang (G/bench/summary.md:35-36).
* `blur` flat form: 952/266 ms; MSVC keeps it scalar because it cannot rule out `dst` aliasing
  `src` (no `restrict`); row-slice form 298/269 vs Rust 299–300 (G/bench/summary.md:40-47;
  G/bench/results.md:989-996).
* `particles` and `sum`: flat numeric, no representation advantage; "small differences are not
  evidence of a language advantage" (G/bench/summary.md:45-47; G/bench/results.md:180, 326).
* Memory: `strlist` 0.88x vs C++ flat offsets (borrowing, different lifetime semantics);
  `bintrees` 0.99x vs Rust arena (G/bench/results.md:72, 83).
* Bench authors' own grouping: wins from data representation; losses that are backend not
  language (lru/scene/blur under MSVC); costs required by the semantics (loaded-index checks,
  `return from` discriminant) (G/bench/results.md:1212-1254).

### 10.4 Other measured facts in the bench files

* BCE A/B (`bench/bce_ab.py`): matters only for `blur` under MSVC (+82% flat, +191% row slices);
  under clang ±3% (G/bench/results.md:785-799, 808-826).
* Stdlib vs hand-written loops: no measurable cost (0.98–1.07) (G/bench/results.md:882-891).
* v145 vs clang on the same Goose C: up to 3.58x apart (flat blur) (G/bench/results.md:454-457).
* Node sizes: tree 12 B in all; interp Goose 5/9 B vs 12; calc Goose 2–6 B vs 12/16; scene 117 vs
  120 (G/bench/results.md:685-697).

### 10.5 Inconsistencies found in the sources

* Headline numbers disagree across files: README "Why Goose" says 3.3x / 1.16x / 1.12x and 1.9x /
  1.3x / 1.2x memory (G/README.md:29-31), README table says 3.51/3.54, 1.24/1.26, 1.13/1.19
  (G/README.md:412-416), tutorial says 3.3x / 1.16x / "1.05–1.11x" and "calc, at 0.82x"
  (G/docs/tutorial.md:79-81, 1602-1609); the generated report gives 3.51/3.54, 1.24/1.26,
  1.13/1.19 and calc 0.91/0.89 (G/bench/results.md:68-86). The generated table is the authoritative
  one ("Generated … Do not edit by hand", G/bench/results.md:9).
* `calc` error rate: "a quarter of the time" (G/bench/design.md:202-203) vs "a third of them
  malformed" (G/bench/results.md:381).
* Planned vs actual method: design asks to "Pin to a core, fix the clock where possible, run each
  size cold and warm, and report a distribution rather than a best of N" (G/bench/design.md:188-189);
  the suite reports best-of-3, no pinning (G/bench/results.md:28; G/bench/summary.md:69-71). Design
  also says build C++ and Goose C "through the same clang version" (G/bench/design.md:177-179); the
  suite does this for clang-cl and additionally MSVC.
* Compiler size: README ~30k lines vs 54k code lines measured (section 6).

---

## 11. Inference (my reading, not stated as such by the sources)

* The speed thesis is a **data-layout and allocation thesis**, not a code-generation thesis: Goose
  emits C and relies on MSVC/clang for scheduling and vectorization; every win it claims is
  explained by bytes touched (packed/variable-size records, narrow links, no allocator/teardown),
  and every flat-numeric row is a tie or backend-dependent. Supported by G/bench/design.md:91-111
  and G/bench/results.md:1212-1254.
* The comparison baselines are single-threaded CPU programs; there is no multi-core, SIMD-intrinsic
  or GPU row in the suite (no `thread_fn` or `simd fn` in `bench/goose/*.goose` per my grep for
  `simd`; thread benchmarks were explicitly not done, G/bench/design.md:216-220).
* The float model is "bit-identical across versions": contraction is globally off and only
  `mul_add` may fuse (G/docs/implementation.md:6330-6356) — a deliberate determinism choice that
  costs FMA throughput in dot-product kernels except where `mul_add` is written (the source itself
  reports 1.3x from adding `mul_add` to a GEMM block, G/docs/implementation.md:6375-6377).
* Static N data stacks + per-root specialization mean code size and stack count grow with call-site
  diversity; the sources mention mitigations (hidden stack args, identical-function merging) but I
  found no measurement of compile time or binary size versus program size.
