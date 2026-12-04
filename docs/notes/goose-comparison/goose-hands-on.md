# Goose v2026.5, hands-on (2026-12-04)

Everything here ran on the Threadripper / Arch box while another agent was doing heavy builds and GPU timing.
Every Goose program, build and test ran in the capped scope the brief specifies:

```
systemd-run --user --scope -q -p MemoryMax=8G -p CPUWeight=10 -p IOWeight=10 -- nice -n 19 taskset -c 24-31,56-63 <command>
```

I checked it with `grep Cpus_allowed_list /proc/self/status`, which printed `24-31,56-63`. I used
`GOOSE_HOME=docs/notes/goose-comparison/goose-home` so that Goose's cache stayed inside the sprint directory.
**No performance numbers.** Every time below is a single wall-clock reading, labelled *smoke, busy machine, not a
result*. Paths are relative to `docs/notes/goose-comparison/` unless they start with `/`.
Lines marked *(inference)* are my reading, not something a command showed.

## 1. Provenance and install

| what | evidence |
|---|---|
| release | `gh release view v2026.5 -R aardappel/goose` → published `2026-12-02T22:38:39Z`, asset `goose-v2026.5-linux-x64.tar.gz` 12218258 B |
| checksum | in `goose-release/`: `sha256sum -c --ignore-missing SHA256SUMS` → `goose-v2026.5-linux-x64.tar.gz: OK` (sha256 `2a35f7bc…f9f6`) |
| archive | `tar tzf` showed no absolute paths and no `..`; contents: `goose` (ELF x86-64 PIE, not stripped), `stdlib/`, `tcclib/` (TinyCC runtime and headers), `samples/`, `docs/`, `pkg/` |
| version | `goose --version` → `goose v2026.5 (runtime e5a0f153665a)` |
| source clone | `goose-src` is a shallow clone at `3fcfb2f`, which is the commit of tag `v2026.5` (`git ls-remote --tags origin` → `refs/tags/v2026.5^{}` = `3fcfb2fd…`) |
| toolchain | `goose toolchain` → `C compiler: gcc 20260810 … /usr/bin/cc`, `built in: physics, gfx, audio, ui`; local `clang version 23.1.5`, `gcc (GCC) 16.2.1` |

## 2. Does it run on this box? Yes

- **In-process run (TinyCC JIT).** `goose 01_tour.goose` printed the tour's output and exited with 0. There was **no
  `stdint.h not found` error**: `/usr/include/stdint.h` exists, and the JIT found it. *(inference)* The v2026.4
  notes list "Let packagers set TinyCC's runtime and libc paths" (PR #73). That change may be the fix for the
  v2026.3 failure in the earlier report. I did not test v2026.3.
- **Native build.** `goose build -v -O2 -o p2_matmul p2_matmul.goose` printed the exact C command it uses:
  `/usr/bin/cc -O2 …/p2_matmul.c …/goose_runtime.o -o p2_matmul -lm -pthread -ldl`. The C compiler gets plain
  `-O2`: no `-march`, no `-O3`. The documentation says the same: "The C is always compiled optimized (`/O2` or
  `-O2`)" (`goose-src/docs/command_line.md:157`). `goose build --cc clang …` also worked: it printed "compiling the
  runtime for clang 23.1.5" and the program ran.

## 3. Samples (`samples/run_samples.py`, read in full)

The script compiles each sample, builds it with `goose build -O2`, runs it and compares the output byte for byte
with `expected/<name>.out`. It also runs each sample in the JIT (`goose -O2 --jit`). Its helper
`scripts/toolchain.py` only runs `goose`, `cc` and the built programs, and writes under `build/`.

The samples that import `gfx` (27, 28, 29, 30, 31; `grep -E '^import (gfx|…);'`) draw on the GPU, even in
headless mode. I left them out so the other agent's GPU timing would not be disturbed. To do that I copied the
runner, `toolchain.py` and the other 27 samples into `hands-on/samples-run/` and ran:

```
python3 -I hands-on/samples-run/samples/run_samples.py --exe goose-release/goose-v2026.5-linux-x64/goose -j 4
→ 52 "ok" lines, 0 FAIL, "all samples passed"
  skip JIT for sample(s) the backend cannot run yet: 23_mandelbrot_threads.goose, 32_pool_worker_snapshots.goose
```

All 27 samples pass natively, and 25 also pass in the JIT. The two JIT skips are thread programs. The README says
these must be built natively, "since TinyCC cannot place thread-local storage" (`goose-src/README.md:518`). Log:
`hands-on/samples-run.log`.

## 4. Part of the test suite (`test/run_tests.py`, read: docstring, `main()`, the check helpers)

The full runner is 3199 lines. Beyond the fixtures it also does these:
- runs the three-generation `goose_in_goose` bootstrap;
- runs the samples again, gfx included;
- runs the `gfx/` tests on the GPU;
- fetches packages from git (`packages_git.py`);
- builds C++ units against `src/`;
- checks huge pages and the commit limit.

That was too much for a shared, busy box, so I did not run it whole. Instead,
`hands-on/mini_suite.py` repeats run_tests.py's per-fixture checks, copied from its `check_run`, `check_stdout` and
`check_error` and from its first-line markers. It runs them on these subsets:

- **Positive fixtures:** `typing lifetimes storage stdlib runtime syntax optimizer threads`. Each runs in the JIT
  (`goose -O2 --jit`, skipped for `threads/`) and as a native build (`goose build -O2`). The output is compared with
  `expected/<name>.out`, and fixtures with a `.aborts` file must exit nonzero.
- **Parse errors:** every file in `errors/` (`--parse`).
- **Typecheck errors:** every file in `errors_tc/` (`--check`). Each `// error:` marker must appear in the
  diagnostics.

I did **not** run `codegen/` (it has special C-shape checks), the gfx/ui/audio/physics fixtures, packages, lsp, the
goose_in_goose bootstrap, `errors_tc/recovery`, the warning matching, or the -O0 versus -O2 comparison.

```
python3 -I hands-on/mini_suite.py <goose> goose-src/test hands-on/suite-bin -j 4      (19 s, smoke)
total: {'ok': 3297, 'FAIL': 5, 'skip': 6}
```

| FAIL | cause |
|---|---|
| `syntax/lexer_tokens.goose` (jit and build) | **A mistake in my harness.** run_tests.py excludes this file (`goose-src/test/run_tests.py:1612`) and checks it with `--tokens` instead. |
| `optimizer/optimize.goose` (jit and build) | **The compiler crashes.** `goose -O1 -o x.c test/optimizer/optimize.goose` → exit 139 (SIGSEGV); the same with `-O2`; `-O0` → exit 0. |
| `errors_tc/rebuild_alias_through_ref_field.goose` | The fixture expects a `holder.r` diagnostic. The compiler prints instead: `cannot assign b while holder is still used: a reference into it was stored there at …:9 (§5.1)`. |

**Both real failures also fail in upstream CI on the release commit.** The `ubuntu-latest / baseline` job
(https://github.com/aardappel/goose/actions/runs/46985543444/job/143838138327) printed these lines (`gh run view --job
143838138327 --log-failed`):
- `FAIL cgen -O2 optimize.goose`
- `FAIL expected-stderr jit -O2 optimize.goose`
- `FAIL expected-diagnostic rebuild_alias_through_ref_field.goose`
- `6 FAILURE(S)`

The baseline jobs on all three OSes, ASan+UBSan and tree-sitter all report `failure` for `3fcfb2f` (`gh api …/commits/3fcfb2f…/check-runs`).
v2026.5 therefore shipped with a red test suite. The other upstream failures were `rzshape_pad_and_str_var_slot`
warnings, `inline fn C` and `recovery overload_trials`, which are in parts my subset does not cover. Skips: 5 JIT
"does not support" cases and 2 `parse-only` markers (which are not errors). Log: `hands-on/mini-suite.log`.

## 5. Benchmarks: do the checksums match?

`bench/run_bench.py` builds each implementation and runs each one 2 times as warm-up plus `--reps` more. It then
requires every implementation's stripped stdout to be identical (`goose-src/bench/run_bench.py:668-672`). I wanted
correctness only, so `hands-on/bench_check.py` imports the harness's own `BENCHMARKS` manifest and
`write_sized`/`GOOSE_N`/`RUST_N` helpers. It uses the harness's build commands:
- Goose: `goose -O2 --standalone`, then gcc **and** clang `-O2 -DGS_STACK_RESERVE=…`, plus the JIT row.
- C++: `g++ -O2 -std=c++20 -DBENCH_N -DVARIANT`.
- Rust: `rustc 1.100.1 -O -C codegen-units=1`.

It runs each implementation **once** and applies the same equality rule.

**Result: all 16 manifest benchmarks MATCH at both the small and the medium size**
(`hands-on/bench-check-small.log`, `hands-on/bench-check-medium.log`). Checksums at the small size:

| bench | impls | checksum (stdout lines) |
|---|---:|---|
| sum N=1e6 | 6 | 1000000 / 3998750656 |
| push N=1e6 | 7 | 1000000 / 15625 / 499758894813 / 750050 |
| strlist N=2e5 | 8 | 200000 / 184370712 |
| records N=5e5 | 7 | 500000 / 87531239268 |
| tree depth 16 | 8 | 131071 / 522963940 |
| interp depth 16 | 8 | 36407 / 675881 |
| graph V=1e5 | 12 | 900000 / 2296959 |
| words N=5e5 | 11 | 500000 / 37227 / 58988349 |
| particles N=1e5 | 11 | 100000 / 1930703251 |
| sexp N=2e4 | 7 | 9594225 / 1523168 / 20000 / 0 / 109567807650 |
| lru N=2e6 | 7 | 1232608 / 641958 / 82565 / 250000 / 16746048090193918132 / 125422431 |
| scene depth 12 | 7 | 40724 / 2731850 |
| calc N=1e5 | 7 | 4149826 / 1689408 / 64873 / 1451 / 15377 / 14237 / 4062 / 2440448890907290840 |
| bintrees depth 15 | 7 | 20 lines, last 65535 |
| respond N=1e5 | 10 | 100000 / 22983649 / 4263108621399969415 |
| blur W=1024 | 10 | 1024 / 125433619 |

"impls" counts every row that ran: Goose (gcc, clang, JIT), the C++ variants and the Rust variants. Every one built
and exited with 0.

**Variants outside the manifest**, built with `goose build -O2` at their default sizes (`hands-on/bench-extra/`):
- `blur_assert` and `blur_rows` print the same output as `blur` (`2048 502239988`).
- `lru_indices` and `lru_nonopt` print the same output as `lru`.
- `calc_slices` prints the same output as `calc`.
- `calc_noerr` and `calc_noparen` are different workloads. Their headers say so.
- `push_ref` and `push_root` print the same as each other, but differ from `push` in line 3
  (`1999719066513` vs `1999475402287`). These two have no C++ or Rust counterpart to compare against.
- `slice_pool.goose` fails to build standalone (`error: unknown type: slice_pool`). It does `import slice_pool;`,
  which resolves to itself. *(inference)* It is meant to be run by `bench/slice_pool.py`, which writes the library
  as `slice_pool.goose` into its output directory (`goose-src/bench/slice_pool.py:134`).

Smoke timings, one run each: each manifest Goose source compiled to C in 0.00–0.01 s, and `gcc -O2` on the
standalone C took 0.14–0.27 s.

## 6. My four programs (`hands-on/progs/`)

| program | first try | fixes needed | output (checked) |
|---|---|---|---|
| `p1_mapsum.goose`: f32 `xs.map(){ it*2+1 }`, std `sum`, a hand-written `total`, and a `scale_add` kernel | ran | only a warning: `redundant `as f32`: an i64 converts to f32 implicitly here` | `sum(ys) = 1999000.8`. The C reference `ref/ref_p1p2.c` gives `1999000.75`; at that magnitude the f32 grid spacing is 0.125, so this is the same float |
| `p2_matmul.goose`: 512×512 f32, i-k-j order, `fn matmul(c, a, b: f32[:], n)` | ran | none | `100662527.125 381.625 383.25`, **identical** to the C reference |
| `p2b_matmul_rt.goose`: the same kernel with `n` from argv, called twice, plus an `assert`ed copy | ran | none | `201325054.25 …` (= 2× p2, as intended) |
| `p3_tree.goose`: BST in a `Node[>..]` pool with `Node&<u32>?` links; recursive `insert`, `height` and in-order `collect` | `error: expression expected, found 'if'` at `1 + if hl > hr { hl } else { hr }` | wrap the `if` in parentheses (`if` is an expression, but not as a bare operand); one redundant-cast warning | `100001 nodes, height 40, sorted true, sum 50112829263` |
| `p4_strings.goose`: `format` a 100k-row CSV, `split` lines and fields, `parse_int`, `words`, `join`, `format_replaced`, `split_once`, a `u8[][>..]` list | ran | none | `built 1902890 bytes / 100001 lines, total 49950000, paris 25000` (checked in Python); `the-quick-brown-fox / the-QUICK-brown-fox` |

**Probes: natural shapes that the compiler rejects.** Each is a documented limitation, and each error message is
specific.

```
p3_probe_children.goose (struct Node { val, kids: Node&<u32>[>..] } in a Node[>..]):
  error: array elements may not be resizable: Node
  → fix that works: kids: Node&<u32>[..8]  (p3_probe_children_fix.goose → "3 children, 10 nodes, sum 1237", correct)
p3_probe_scratch.goose (growable local alive across a recursive call):
  error: paths calls into its recursive cycle while non-fixed-size local seen (declared at …:3) is in scope (§7.8): end its scope before the call
p3_probe_return_tree.goose (build a tree in a local pool, return its root):
  error: returning a reference rooted in pool, which dies with this function (§9.2)
p4_probe_clear.goose (clear the text while split() slices are used):
  error: cannot clear text while parts is still used: a reference into it was stored there at …:6 (§5.1)
p4_probe_escape.goose (return split() slices of a local):
  error: returning a reference rooted in text, which dies with this function (§9.2)
p4_probe_index_str.goose (names: u8[][>..]; names[1]):
  error: arrays of variable-size elements cannot be indexed, only iterated; for random access, keep your own array of references to them (§3.3)
p4_probe_grow.goose (push 100000 bytes onto text while split() slices are alive): accepted, prints ["a", "b", "c"] 100005
```

**Compile times.** One run each, from `hands-on/time_progs.sh`: *smoke, busy machine, not a result*.

| program | goose → C | `goose build -O2` (goose + gcc -O2 + link) | native run | JIT compile+run | native and JIT output |
|---|---:|---:|---:|---:|---|
| p1_mapsum | 9 ms | 80 ms | 5 ms | 25 ms | same |
| p2_matmul | 3 ms | 75 ms | 36 ms | 227 ms | same |
| p3_tree | 4 ms | 87 ms | 14 ms | 24 ms | same |
| p4_strings | 10 ms | 144 ms | 4 ms | 25 ms | same |

A larger program, the 3321-line `test/goose_in_goose` compiler:
- `goose -O2 --stats -o gig.c main.goose` took 124 ms and wrote 29416 lines of C. `--stats` reported
  `bce: elided 352/1336 index and 11/26 slice checks`.
- `gcc -O2 -c gig.c` took 2898 ms.

Both are smoke timings.

## 7. The generated C (`goose -O2 -o x.c x.goose`)

**Loop shape.**
- At `-O2`, single-use functions are inlined into `main_g`. In p2, `matmul` became a plain triple loop in which
  `n = 512` is constant-propagated (`hands-on/progs/p2_matmul.c:1807-1826`).
- Indices are computed with `gs_add_i64` and `gs_mul_i64`. In release builds these are macros that wrap modulo 2⁶⁴
  (`#define gs_add_i64(a, b, f, l) ((int64_t)((uint64_t)(a) + (uint64_t)(b)))`, `p2_matmul.c:715`). They become
  overflow checks only under `GS_DEBUG`.
- The optimizer's loop-shaping pass (`goose-src/src/optimize_loops.h:1-30`) writes two restatements, each marked with
  a comment:
  - `/* loop shape: strip-mined by 7 */` makes `i % 7` the counter of an inner loop.
  - `/* loop shape: sum terms in blocks of 8 */` computes 8 terms into a `T[8]` and then adds them to `s` **in
    order**. The source comment explains why: "Floating-point addition is not associative, so the C compiler keeps
    the whole loop scalar; computing the terms of a block of iterations first and adding them to `s` one by one in
    order keeps every result bit for bit, and the term computation vectorizes."

**Bounds checks (`--bce-lines`).**
- p1: all checks elided (`p1_mapsum.goose:8: 2 elided, 0 kept`).
- p2: all elided (`:7 1 elided`, `:9 2 elided`). Inlining shows the compiler that the arrays were filled to `N*N`
  and that `n = 512`.
- **p2b, with `n` known only at run time: every check is kept.** The report shows `:9 0 elided, 2 kept` and
  `:11 0 elided, 4 kept`. Even after `assert(a.len == n*n && b.len == n*n && c.len == n*n)`, it shows
  `:22 0 elided, 1 kept` and `:24 0 elided, 2 kept`.
- Each kept check is `GS_IDX(i, n, f, l)`: `(uint64_t)(i) < (uint64_t)(n) ? (i) : gs_idxfail(…)`
  (`p2b_matmul_rt.c:259`), inside the inner loop (`p2b_matmul_rt.c:2203-2209`).
- *(inference)* The elimination does not reason through `i*n + k < n*n`. The README's claim that "an `assert` on a
  slice length often lets the compiler remove the remaining checks" (`README.md:405`) does not cover a 2-D index
  computed into a flat array.

**Aliasing.**
- Slices are passed as `void *data, int64_t len` pairs with **no `restrict`** (`p2b_matmul_rt.c:2178`).
  `grep -cw restrict` gives 0 for p1 and p2. In the LLVM IR the parameters carry `captures(none)` but no `noalias`
  (`hands-on/vec/p2b.ll`, `define internal fastcc void @matmul_assert_g(ptr nofree noundef captures(none) …`).
- The only `__restrict` the compiler emits is on by-value parameters passed through a pointer, and on fresh result
  destinations (`goose-src/src/codegen_frames.h:582-589, 631-635`). This matches the language: "there are no aliasing or exclusivity
  rules" (`README.md:42`).
- Element types are `aligned(1)` (`typedef float gs_f32 GS_ALIGN1;`, `p2_matmul.c:88`), so every vector load in the
  IR is `align 1`.
- The C turns off FP contraction for each compiler: `#pragma clang fp contract(off)` for clang,
  `#pragma GCC optimize("fp-contract=off")` for gcc, `#pragma fp_contract(off)` for MSVC
  (`p2c_matmul_simd.c:90-101`, from `goose-src/src/runtime_inline.h`). Its comment says: "Every float operation
  rounds on its own". Check: the clang `-O2 -march=native` asm of p2b (`hands-on/vec/p2b.s`) has 0 `vfmadd`/`vfmsub`
  and 27 `vmulps`.

**Vectorization.** Commands:
- `clang -O2 -march=native -c X.c -Rpass=loop-vectorize -Rpass-missed=… -Rpass-analysis=…`
- `gcc <opts> -fopt-info-vec-*`

Remarks are in `hands-on/vec/`.

| loop | clang -O2 -march=native | gcc -O2 (**what `goose build` runs here**) | gcc -O3 -march=native |
|---|---|---|---|
| p2 matmul inner `j` loop (`p2_matmul.c:1816`) | `vectorized loop (vectorization width: 16, interleaved count: 4)` | `missed: couldn't vectorize loop` (also `no vectype for stmt`, `complicated access pattern`) | `loop vectorized using 64 byte vectors and unroll factor 16` |
| p2b matmul `j` loops, runtime `n`, bounds checks kept (`p2b_matmul_rt.c:1929,1956,2203`) | width 16, interleave 4, all three. The IR has `!alias.scope`/`!noalias` on the vector loads; *(inference)* these are loop versioning with runtime alias checks | not vectorized | `loop vectorized using 64 byte vectors … loop versioned for vectorization because of possible aliasing` (all three) |
| p1 map and `scale_add` (`p1_mapsum.c:1822,1921`) | width 16, interleave 4 | `missed: couldn't vectorize loop` (both) | `loop vectorized using 64 byte vectors and unroll factor 16` (both) |
| every float sum, std `sum` or hand-written (`p1_mapsum.c:1857,1884,1939`; `p2_matmul.c:1830`) | `loop not vectorized: cannot prove it is safe to reorder floating-point operations` | only the term-loading inner loop of the 8-block (`p1_mapsum.c:1863,1890,1945`: `loop vectorized using 16 byte vectors`); the adds stay scalar | — |

Width 16 f32 is AVX-512 on this CPU. So the default native path, gcc `-O2` with no `-march`, leaves the matmul
kernel, the f32 map and the `scale_add` kernel **scalar**. The C is vectorizable, but only with `-O3`, or with clang, and with `-march=native` for wide
vectors. Float reductions are scalar by design, because Goose keeps sequential float semantics bit for bit.

**SIMD and threads.**
- `simd fn` builds the function once per ISA level and dispatches at run time. `GS_SIMD_TARGET1` is
  `target("avx2,fma,…")` and `GS_SIMD_TARGET2` is `avx512f,…`; they produce `matmul_assert_g_simd1/2` and a
  `switch (gs_simd_level())` (`hands-on/progs/p2c_matmul_simd.c:327-329, 2181, 2224, 2264-2271`). This applies only
  under clang: "A backend may ignore it, as the C backend does under compilers other than clang"
  (`goose-src/docs/reference.md:3394-3402`). With `--cc clang` it built and printed the same result as p2b.
- GCC vector extensions are used only for whole-struct and fixed-array elementwise arithmetic on 2–16 floats
  (`p2_matmul.c:286-300`).
- None of the four programs creates threads. Goose threads are explicit `thread_fn` workers, "compiled as a separate
  program with its own memory", and they exchange flat values through queues (`README.md:65`). The compiler does
  not parallelize anything automatically *(inference from the docs and from the generated C, which has no
  thread code for these programs)*.

## 8. What this means for Mapal *(inference throughout)*

- Goose is a CPU language that compiles to C. Its speed comes from memory layout: data stacks, inline nested data,
  narrow relative links. Its correctness position is the opposite of ADR-0049. Goose keeps float results bit-exact
  and passes `fp-contract=off`, so reductions are never reassociated. Mapal deliberately allows reordering within a
  stated bound.
- On numeric kernels Goose leaves everything to the C compiler: no restrict, no tiling, no threads, and `cc -O2` by
  default. A Mapal matmul/sum comparison should use `--cc clang` with explicit flags, or both sides look worse than
  they need to.
- Its 16 benchmarks are allocation and data-structure workloads (trees, pools, strings, LRU, JSON). They do not
  overlap with Mapal's GEMM/attention/reduction suite, apart from `sum`, `particles` and `blur`.

## Files

- `hands-on/samples-run/` and `samples-run.log`: the samples runner copy without the gfx samples, and its log.
- `hands-on/mini_suite.py` and `mini-suite.log`: the test-suite subset and its log.
- `hands-on/bench_check.py`, `bench-check-{small,medium}.log` and `bench-extra/`: the checksum replay.
- `hands-on/progs/`: p1–p4, the probes, the generated `.c` files, `ref/ref_p1p2.c`; `hands-on/time_progs.sh`.
- `hands-on/vec/`: clang remarks, LLVM IR and asm.
- `hands-on/gig/`: the goose_in_goose C.
