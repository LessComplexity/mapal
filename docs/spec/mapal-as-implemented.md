# Mapal as Implemented — the operative index of the language

**Date:** 2026-07-18 · **Status:** Operative index of the language (designated this date; governance record: ADR-0022) · **Scope:** Mapal-Core as compiled by the workspace at M2 (Session 13, 558 tests green)

---

## 0. Why this document exists

The v0.2 specification corpus (`category-ir.md`, `user-guide.md`, `architecture.md`, `getting-started.md`, `CHANGES.md`) is frozen **as text**: since bootstrap on 2026-06-11, no design change has touched those files directly except inline errata markers. The **language** has not been frozen. Thirty-one recorded normative deltas — errata E1–E5, later corrections LC-1–LC-5, and ADR-0001…0021 — sit on top of the frozen text, and the realized compiler implements the composition of all of them. Until today, knowing the language meant reading the spec, then the errata, then twenty-one ADRs. This document is the single description of Mapal **as it is actually implemented**, written in the errata register: every claim carries its normative source, and everything unproven is labeled unproven.

What this document is **not**: it is not a new authority layer, and it is not a rewrite of the v0.2 texts. It restates and indexes; it does not legislate. Where its prose disagrees with an accepted ADR, the ADR wins and this file gets patched — the same rule ERRATA.md lives under.

---

## 1. Authority order

When two documents disagree, the higher rank wins (HANDOFF §2.2, restated in ERRATA.md):

| Rank | Artifact | Decides |
|---|---|---|
| 1 | Accepted ADRs in `docs/decisions/` (including the bootstrap ADRs encoding E1–E5; `FRAMEWORK.md` governs compiler-internal Level-B modeling and defers to ADRs on any spec question) | everything they touch |
| 2 | `docs/spec/category-ir.md` v0.2 | formal semantics |
| 3 | `docs/spec/user-guide.md` v0.2 and `docs/spec/architecture.md` v0.2 (tie) | language behavior vs. compiler structure |
| 4 | `docs/spec/getting-started.md` v0.2 | the newcomer surface |
| 5 | `docs/spec/CHANGES.md` | rationale — not normative |
| 6 | `docs/spec/mapal-language-design.docx` | historical |

Two meta-rules sit above the table:

- **The compiler is the ground truth of what is implemented.** Where a document and the code disagree, one of them is wrong; the disagreement is recorded (erratum or ADR), never silently resolved (HANDOFF §0).
- **"Frozen" describes the texts, not the language.** The language is exactly what ranks 1–4 compose to after the ADR stack is applied. This file is that composition, stated once; it stands outside the ranks as the index that reads them for you.

---

## 2. The Core language as implemented

Mapal-Core (HANDOFF §4, ADR-0001) is the frozen implementation scope through M5. This section describes it as realized in the workspace today: `mapal-syntax` → `mapal-lower` → `mapal-ir` (sealed + validated) → `mapal-check` → `mapal-rewrite` → `mapal-interp` (the oracle) and `mapal-backend-llvm`. Anything outside Core is rejected with a named diagnostic (§3), never silently accepted.

### 2.1 Types and values

| Surface | IR `Ty` | Notes |
|---|---|---|
| `i32`, `i64`, `u8` | `Int { bits, signed }` | exactly these three widths; `i8`/`u32`/etc. are unknown types (L1102) |
| `f32`, `f64` | `Float { bits }` | IEEE 754 binary32/binary64 |
| `bool` | `Bool` | |
| — | `Unit` | the type of `main`'s input and of unwritten returns |
| `(T1, T2, …)` | `Tuple` | anonymous product, arity ≥ 2 |
| `type Point { x: f32, y: f32 }` | `Struct { name, fields }` | named product (E5 renamed the keyword to `type`); ≥ 1 field (L1010) |
| `[T; n]` | `Array { elem, size }` | fixed size, `n ≥ 1` (L1208); `n` is part of the type |
| `"literal"` | `Str` | valid **only** directly feeding `print`/`println` (L1206) or as the path of `read` (ADR-0045); no string data |
| `[T; n]` | `Array { elem, size }` | fixed size, `n ≥ 1` (L1208); `n` is part of the type — a literal or a size expression over a size-generic function's size names (ADR-0047, §2.3) |
| `[T; n]` | `Array { elem, size }` | fixed size, `n ≥ 1` (L1208); `n` is part of the type — a literal or a size expression over a size-generic function's or type's size names and the top-level integers (ADR-0047, ADR-0048; §2.3) |
| `type Hidden { _: [f32; hidden_size] }` | the `_` field's type | ADR-0048 D5: a type whose only field is `_` is a transparent alias (no struct in the IR); `_` beside other fields is the struct's default interpretation, read where its own type does not fit (§2.3) |
| `type Matrix<rows, columns> { … }`, used as `Matrix<64, n>` | `Struct { name: "Matrix<64, 8>", … }` or the alias's type | ADR-0048 D4: a size-generic type, instantiated at a use's sizes (L1809 for a wrong count) |
| `"literal"` | `Str` | valid **only** directly feeding `print`/`println` (L1206); no string data |
| (not denotable) | `IoToken` | the linear world token — §2.8 |

Values are scalars, tuples, structs, arrays, and `Unit` (the interpreter's `RValue`). Products and arrays nest (depth ≤ 64, L1209).

What does **not** exist in Core: dynamic arrays `[T]` (P0104), coproducts/enums/`Option`/`Result` and `?` (P0105/P0106/P0101), `char`, string data, function values (L1105), `Never`. The user-guide's wider primitive list (§2.1) and enum syntax (§2.1, §3.4) describe the full language, not Core.

Literals: integers (width-unified against context — L1202/L1203), floats, bools, strings, array literals `[1, 2, 3]`, tuple and struct literals. Unary minus is `Neg` (a real op; `0 − x` would differ from `fneg` on `−0.0` — ADR-0013 context).

### 2.2 Statements, flows, bindings

- **A flow is a statement, not a value-producing expression** (E4 / ADR-0005). `a -> f -> g -> t;` composes left to right; `->`/`<-` bind looser than arithmetic, so `a -> b + c -> d` ≡ `a -> (b + c) -> d`.
- Operator shorthand: `data * 2 -> + 5 -> ret;` — a stage like `+ 5` is sugar for `⟨·, 5⟩ ; add` (user-guide §3.3).
- Binding works both directions: `x: i32 <- 5;` ≡ `5 -> x: i32;`. Rebinding requires a `mut` declaration (L1104); a rebind allocates a fresh IR object — the graph keeps a one-definition rule (ADR-0013 consequences). Immutability-by-default is what makes parallel fanout safe.
- Indexed rebinding `c[i] <- x;` is the array-update sugar — §2.6.

### 2.3 Functions and calls

- `fn name(p1: T1, …) -> R { … }` (E5 keyword set). The single-input convention is real: the parameter list is one product object, so calls are tuple flows `(a, b) -> f -> r;` (pipeline form `x -> f` for unary input). Named-parameter partial application (`15 -> add.a;`) is rejected — L1106, Core+1.
- `ret` names the return object. Tuple outputs are written per slot (`ret.0`, `ret.1`) and must be covered completely and unmixed (L1306). Exactly one write to a given `Return` may fire on any path — enforced at check (T0101); the oracle trusts it (interp IN3).
- The call graph must be **acyclic** — recursion is L1008, Core+1, CPU-only when it lands. Function names in expression position are L1105.
- An effectful function's surface signature `A → B` lowers token-threaded as `(IoToken × A) → (IoToken × B)` (signature synthesis, ADR-0013 law i); `fn main()` declares as `main : IoToken → IoToken`. An effectful fn has at most one surface return site and no `ret.k` slot writes (L1307).
- **Size-generic functions** (ADR-0047): `fn project<rows, columns>(weight: [bf16; rows * columns], x: [f32; columns]) -> [f32; rows] { … }` declares size parameters once, after the name; an array length anywhere is a size expression — `+`, `-`, `*` over integer literals and the size names, parenthesized (`/` and `%` are P0119: not invertible). The call stays a flow, `(layer.query, normed) -> project -> query;`: the sizes are **inferred** from the argument's type — a bare dimension binds its name, a compound one is inverted for its one unknown (exactly: `rows = 4096 / columns` must divide), a repeated unknown in a non-decreasing expression (`[f32; n * n]`) by bisection, a size only the output mentions from the result's annotation (`-> z: [f32; 8]`) or the declared output at `-> ret`. Errors: L1701 an undeclared name in a size position (no implicit size parameters), L1702 a duplicate or clashing size name, L1703 a binding that reuses a size name, L1704 conflicting sizes, L1705 a size that is not a whole number, L1706 a size no argument determines (also at the declaration: in no parameter or output type), L1707 a dimension outside `1 ..= 2⁶³ − 1`; `main` takes none (L1002). In the body a size is an integer literal of the instance's value (unpinned `Ty::index_ty`: `i32` below 2³¹, `i64` past it), and a size expression in value position (`rows * columns -> iota`, `x[n - 1]`) is one literal. Lowering **monomorphizes**: one fixed-size function per (generic, size tuple) the calls reach, named `project<4096, 4096>`, declared at the generic's position by size tuple — every fact and backend sees ordinary fixed-size functions; an uncalled generic lowers to nothing (its body is typed per instance).

- **Top-level bindings and compile-time evaluation** (ADR-0048): a chain at the top level binds program-wide values — `2048 -> hidden_size;`, `hidden_size / query_heads -> head_size;`, `8 -> iota -> map { … } -> table;` — order-independent (an acyclic dependency graph through the functions and types they reach, L1807), never `mut` (L1801), never effectful (L1806), a name bound once (L1804), at least one binding (L1805), no `ret` / `loop` (L1803); a local, a parameter or a size parameter may not reuse a top-level name (L1802). Lowering computes the top-level scalars before the program runs — on the interpreter, in dependency rounds — and each that comes out is a **literal** from then on (unannotated: its width from context, a one-literal float its own text; annotated: a constant of its type); a positive integer is usable as a **size** (`[f32; hidden_size]`, `Matrix<hidden_size, 4>`; a size that does not come out is L1808). Other top-level values (arrays, structs, a scalar that traps or exceeds the budget) are their chains, emitted at the outermost scope of each function that reads them. On the graph, **`static_plan`** (mapal-ir) marks every value computable before the program runs (`unchanged_plan.inputs` 0: no input slot, no IO token in its cone; a loop only whole) and realizes each root by bytes against work — embedded (≤ 1 KiB, ≤ 2²⁰ oracle steps, more steps than cells, no closed-form element law), attempted under the budget (a loop that is not counted), or computed at run time; `mapal_rewrite::fold_static` (shipped pipeline before `rewrite`; `--static=off`) replaces the embedded ones by the oracle's values and drops their cones (a whole loop included). A trapping value is left to trap at run time.
- **`_`** (ADR-0048 D5): a value used where its own type does not fit but its `_` field's type does reads as `x._` — a call argument (per tuple component), a generic call's inference, an annotation, `x[i]`, a `map` / `fold` source, `x.f` of `_`'s field; as is when both fit; `x._._` … followed deterministically. An error where `_` could apply says so.
- **Size-generic types** (ADR-0048 D4): `type Matrix<rows, columns> { _: [bf16; rows * columns] }`, `type Layer<n> { weight: Matrix<n, n>, bias: [f32; n] }`; a use states the sizes, a struct literal infers them from its fields, a size-generic function infers them through the declaration's fields.
- **Format generics** (ADR-0051): a declared list holds format parameters with a kind beside the sizes — `fn attend<positions, cache: float>(…)`, `type Matrix<rows, columns, element: float> { _: [element; rows * columns] }` (kinds `float` = `f64 f32 bf16 f16 f8e4m3 f8e5m2`, `narrow` = the floats narrower than `f32`, `int` = `i32 i64 u8`, `number` = both; L1711 another); a format parameter stands wherever a scalar type does. A stage may give a prefix of the arguments explicitly, `x -> to<bf16>`, `(w, x) -> project<4096, 2048>` (sizes as size expressions, formats as names or the caller's format parameters; L1712 on a stage that takes none or too many); the rest are inferred from the argument's type, then from the expected type — the same sources for a conversion and a user generic: the next stage's annotation, the output at `-> ret` / `ret.k` or at the function body's tail, a fixed function's one parameter. L1708 a format nothing determines, L1709 two different determinations (the expected type is one: `0.5 -> to<bf16> -> y: f16` is L1709), L1710 a format outside its kind (or a size given where a format is declared, and back; a format as an array's length, at the declaration). A binding's annotation states the value's type everywhere: a value of another type is L1201. Instances are named `name<a₁, …>` with formats by name (`store<4, bf16>`), and the precision plan and bound are per instance.
- **`to<target>` / `widen<target>`** (ADR-0051 D4): `fn to<target: number, source: number>(value: source) -> target` rounds to nearest (`f32` → a narrow format: `Operation::Narrow`, ADR-0043; an `i32` → `f32` / `f64`: `Operation::Widen`, `sitofp`), `widen<…>` with the same signature is exact — admitted where every value of the source is a value of the target (narrow → `f32` / `f64`, `f32` → `f64`, `i32` → `i64` / `f64`), or where the facts prove the value is one: `widen<f32>` of an `i32` checks, once the IR is sealed, that `bounds_proof`'s `widen_range` of the value (or its compile-time value, `static_plan`) lies within ±2²⁴; anything else is **L1614** naming `to<target>`. An identity is erased. `to` admits the exact pairs too (rounding to nearest of a representable value is the value). Open (L1614 / L1616 with the reason): an `f64` source, float → int, an int → narrow (two roundings through `f32`), `u8` / `i64` sources (no IR conversion yet). The names `to_bf16`, `to_f16`, `to_f8e4m3`, `to_f8e5m2`, `widen_i64`, `widen_f32`, `widen_f64` are **L1713** naming the replacement; `to` and `widen` are reserved (L1009).

### 2.4 Guards and Phi

- Surface forms: `-true->` / `-false->`, integer-literal arms (`-0->`), and the `-_->` default. Guard arrows are **single lexemes**: `-7->x;` is a guard arm; to flow negative seven, write `-7 -> x;` (ADR-0010).
- Coverage: both bool poles (a default may stand for one) or, for integer matching, a mandatory `-_->` (L1401); no duplicate or mixed discriminants (L1402/L1403); scrutinee typing L1406.
- **Core semantics is a gated Phi** (plan-s39): `Phi : (T × T × Bool) → T`, and the condition **gates** the arms — an arm's exclusive work runs only if the condition selects that arm. Both arms are still *compiled*; only *running* is conditional. Arms must be **pure**, and purity is not enough on its own: `Div`/`Mod`/`Index`/`Update` are pure but **partial**, so an ungated arm could trap on a path never taken (`(1 > 0) -> { -true-> 42; -false-> 7 / 0; }` used to exit 101). `mapal_ir::guard_plan` deduces each arm's exclusive work and whether it can trap; a site whose arms are cheap and total keeps today's `select` (gating and computing are then the same work). An effectful arm is L1404 (honest coproduct lowering is Core+1), `-> ret` inside an arm is L1405, and assigning an enclosing `mut` inside an arm is L1408 (the rebind would apply unconditionally).
- Pattern arms (`-Some(x)->`, `-[h, ...t]->`) parse and are rejected as P0106 — coproducts are Core+1.

### 2.5 Loops — guard-first evaluation

Surface: `loop { … }`, or a labeled block `:label { … }` with the arrow back `-> :label;` (ADR-0012) — the same canonical loop; a labeled block no arrow names runs once. **The arrow back is a statement** (the designer's rule of 2026-12-04, ADR-0053 "The guide's forms"): the block takes another trip iff an arrow back to it was reached in the trip; nothing is skipped, twice means once, the next trip starts from the last `mut` values, and a `mut` read after the loop holds its final value. Arrows name enclosing labels only (L1505); a labeled block may not reuse an enclosing label (L1506); `-> loop` names the innermost keyword loop. Where the body ends in a guard over `{true, false}` (`-_->` may stand for one pole) and every arrow back to the block stands among the steps of one of its arms, that guard is the **routing guard**: that arm continues, the other — written (the leaving arm: it may bind the loop's result or return) or not (the one-arm guard) — leaves. A one-arm `true` / `false` guard that holds every arrow and has steps after it is that routing guard too: the steps after it run at the end of its arm and in a leaving arm of their own (`mapal-lower` `normal.rs`; not where one of them is a block, a loop, a return or an arrow, mentions a name the arm declares, or — the last — binds a name). Any other placement (a nested guard, an integer or string match, an inner block's arrow) lowers through a flag: the same canonical loop whose continue condition is "an arrow back was reached"; `bounds_proof` ranges its counter through the guard merges, `trip_split` does not count it, and no arm there may return (L1405). After a guard's `}` the arrow back is the next step (no `;` needed). A loop nested in another is lowered as its own function, called where it stands (one canonical loop a function; an array it carries from an argument to its output — `carry_through` — stays in the argument's buffer, written in place where the argument is dead after the call), its leaving arm's steps after the call — the nested shape of before, an inner loop whose leaving arm returns, stays in place. An arrow chained onto a value, or one no guard arm stands before, is L1304; `-> loop` with no `loop { … }` around it is L1505; a guard naming every case each of whose arms reaches the arrow, outside every other arm, is L1409. Carried state is the set of enclosing `mut` bindings the body assigns (L1502) that some path from the loop's head reads before writing (a value made anew every trip, a counter reset before every use, is no state); an outlined inner loop returns only the `mut`s read after its call. A labeled block takes a compute type as `loop` does (`:acc: bf16 | f32 { … }`, ADR-0041 D2). The guard's condition and next-state must derive from the loop merge (L1503).

Meaning: Elgot / least-fixpoint iteration of a step `U → B ⊕ U` in the Kleisli category of the divergence monad (E1 / ADR-0002; the total core of Mapal-Cat has no trace). Divergence is a **defined outcome** (`Diverged` under fuel), never a hang.

**Guard-first (ADR-0016, the operative loop semantics).** On each iteration the evaluator:

1. writes the state to the merge;
2. evaluates only the **decide/exit cone** — the shared guard `cond` and the `LoopExit` route's payload, **including any effect that feeds the exit** (countdown's in-loop `println` fires exactly once per iteration, the exit one included);
3. reads the guard; on *exit* it takes the exit value and stops **without evaluating the continue-branch** — the `LoopBack` next-state sub-DAG (the `inr(U)` arm) is **not evaluated on the exit step**;
4. only on *continue* evaluates the advance set and iterates.

```mermaid
flowchart LR
    merge(["merge: state"]) --> cone["decide / exit cone"]
    cone --> guard{"cond"}
    guard -- "false" --> stop["exit payload; stop"]
    guard -- "true" --> adv["advance: next state"]
    adv --> merge
```

This is the meaning of category-ir §4.5 under E1, and it is load-bearing: the eager-both reading (evaluate the whole body, then test) speculatively evaluates `coeffs[k]` at the exit state `k = 4` of `examples/fir.mapal` — `Index` on a `[f32; 4]` ⇒ trap — instead of the pinned golden `5.375`. Speculation is unsound exactly because the continue-branch can trap or emit; it is the loop-shaped twin of an effect in a parallel fanout. Every consumer of the IR inherits this rule from the oracle; backends are differential-tested against it (ADR-0016, ADR-0020).

IR shape: a `LoopMerge` object receives exactly one `LoopEnter` (initial state) and ≥ 1 `LoopBack` edges (real, SCC-visible — the trace *is* the cycle; `Operation::Trace` is never materialized, CHANGES §1.3 / ADR-0013); `LoopExit` edges leave the cycle. Polarity is pinned: `LoopBack` fires on `true`, `LoopExit` on `false` (ir D7; lowering inserts `Not` if the surface polarity differs). Supported shapes are single-merge / single-back / single-exit canonical loops; a nested loop is legal and the LLVM backend compiles it (refreshed 2026-12-05); L1504 is left for a nested loop that returns sharing a `mut` or the token with its outer loop (§3).

### 2.6 Collections: `map` / `fold` / `zip` / `enumerate` / `Update`

- **The collection-operator law** (LC-2 / ADR-0009): data arrives through the wire; the inline block is **postfix operator syntax, never an argument**, and the operator's input tuple corresponds positionally to the block's parameters. Canonical forms: `array -> map { item -> … }` and `(init, array) -> fold { acc, item -> … }`. The block is **not a first-class value**.
- A body may **read** an enclosing local — a capture (ADR-0027): the value enters the body as an operand, through nested bodies too. **Writing** an enclosing name from a body (an indexed bind onto it) is **L1108**. Arity is enforced (L1601); the body must produce a tail value (L1604) and be token-free — no effects (L1605).
- `zip : ([A;n], [B;n]) → [(A,B);n]` and `enumerate : [A;n] → [(i32, A);n]` are pure builtins resolved by name in lower, like `print` (ADR-0018; the index is pinned `i32`, so `n ≤ i32::MAX` — L1610; size mismatch — L1608). Both are effect-free and fanout-legal.
- **`exp`** (ADR-0042) is a pure pipeline builtin resolved by name like `widen<f32>`: `x -> exp` / `x -> exp -> y`, never call syntax. `Float{b} → Float{b}` (IR `Operation::Exp`), effect-free, trap-free, fanout-legal, legal in map and fold bodies; any other operand is **L1615**, and `exp` is reserved (L1009). Semantics: the algorithm `E_b` of `mapal-ir/src/exp.rs` (clamp, Cody–Waite reduction, Taylor polynomial of degree 7 / 13, two exact power-of-two scalings; `x > hi → +inf`, `x < lo → +0`, `NaN → NaN`) — bit for bit on the exact, contract and fixed faces on every backend; on the default face any form within `|got − eˣ| ≤ 2⁻²¹·eˣ + 2⁻¹⁴⁹` (f32; `2⁻⁵⁰`, `2⁻¹⁰⁷⁴` f64) with the same special values (host: the contracted polynomial; device f32: `ex2.approx` after the reduction, where the part's measured `ex2` error admits it; OFF arm `--no-exp-hw`). `fold_combine` gives a value read only through `exp(κ·(x − v))` the **rescale** law (online softmax on the default face; `--no-exp-rescale`).
- **`read`** (ADR-0045) is an effectful pipeline builtin resolved by name like `time`: `"weights/embedding.bin" -> read -> token_embedding: [bf16; n];` — a string literal path in (string literals feed only `print`, `println` and `read`; anything else is **L1618**), the array the binding's required annotation names out (a missing or non-array annotation, or an element type other than `i32`, `i64`, `u8`, `f32`, `f64`, `bf16`, `f16`, is **L1617**); reserved (L1009). IR `Operation::Read : (IoToken × Str) → (IoToken × [T; n])`, token-threaded, so illegal in map/fold bodies (L1605), guard arms and fanout branches. The file is raw little-endian elements, exactly `n·|T|` bytes; a missing file or another length exits **103** on every backend with `mapal: read failed: <path>: expected E bytes, found A` (or the OS error). A relative path resolves against `$MAPAL_DATA_DIR` when set, else the source file's directory recorded at compile time (`CategoryIr::data_dir`, baked into the binary), else the working directory; an absolute path as written. After the read the array is an ordinary immutable value (the same at every call and trip for `unchanged_plan`); the host reads the file once into the array's storage, a GPU build uploads it once through the residency machinery. The CUDA C++ backend reports it `Unsupported`.
- **`sqrt`, `sin`, `cos`** (ADR-0046) are pure pipeline builtins of the same kind (`x -> sqrt`, never `sqrt(x)`), `Float{b} → Float{b}`, IR `Operation::Math(MathFn)` — the family `exp` belongs to (`Operation::Exp` = `Math(Exp)`); L1615 for any other operand, reserved names (L1009). Each has a **contract** (`mapal-ir/src/math.rs`: the exact, contract and fixed faces are the reference's bits; the default face `|got − f(x)| ≤ rel·|f(x)| + abs` with fixed special values — `sqrt` 2⁻²² / 2⁻⁵¹, `sin` / `cos` 2⁻²¹ / 2⁻⁵⁰ over every finite `x`), a **reference definition** written once from plain operations (`sqrt` the correctly rounded digit recurrence; `sin` / `cos` integer Payne–Hanek for `|x| ≥ π/4`, Cephes f32 / fdlibm f64 polynomials) that the interpreter runs natively and every backend prints from its trace (one LLVM printer, one C printer), and **realizations as capability data** — `TargetProfile::math` (the host: IEEE `llvm.sqrt`) and `Caps::math` (a device: `ex2.approx`, `sqrt.rn`, and on the RTX 5080 the measured `sqrt.approx` 2⁻²³·²⁵, `sin.approx` absolute 2⁻²¹·⁴⁶, `cos.approx` 2⁻²¹·⁵⁸) plus target-supplied definitions — admitted per face (`Exact` only on the exact faces; a measured bound needs evidence; a plain-operation definition is re-measured over the contract's test domain) and chosen by cost (`math::choose`). `precision_plan.math(m)` records each builtin's form and contract. The profile `plain-fp` (no unit) runs every reference. OFF arm `--no-math-hw` / `--gpu-off=math-hw` (the exact face's choice everywhere); `--no-exp-hw` stays `exp`'s.
- **`bf16` / `f16`** (ADR-0043) are storage types (`Ty::Narrow`): no arithmetic, comparison or print takes one. **`to<bf16>`** / **`to<f16>`** are pure pipeline builtins rounding an `f32` once (IEEE `convertFormat`, ties to even, subnormals kept, `±inf` past the threshold; IR `Operation::Narrow`; any other source is **L1616**, an integer literal L1203), `widen<f32>` / `widen<f64>` widen them exactly; the names are reserved (L1009). Exact on every face on every backend (host `bf16`: the integer sequence `(b + 0x7fff + lsb) >> 16`; `f16`: F16C; device: `cvt.rn.{bf16,f16}.f32`). `tile_plan_narrow` sites (an operand the widening of a narrow element) run as the device's one-thread-per-cell kernel loading the format or the register-staged tile widening its panels as it copies them (`--gpu-off=narrow-tile`: a per-cell map). An `f64` source, fp8 and 16-bit tensor-core products are open (ADR-0043 slices 2–3).
- **Element write** (ADR-0021): `c[i] <- x;` is rebind sugar over one pure IR op, `Update : (Array{T,n} × I × T) → Array{T,n}` — a **fresh array** with slot `i` replaced; value semantics, `n` stays in the type, no token, fanout-legal. Out of bounds (`i < 0 ∨ i ≥ n`) ⇒ `Trapped(IndexOob)` — the same trap class as a read (no new kind). The index form takes no `mut` keyword and no type annotation, and nested targets (`c[i][j] <- x`) are rejected (parse codes P0013–P0015). It **is** a rebind: the target array must be `mut`, Phi-arm/loop-carried rules are inherited (loop-carried arrays route through merges like tuple state). The semantics everywhere is a naive O(n) copy; in-place update via the last-use frontier is recorded optimization headroom, not semantics. Array reads `a[i]` are bounds-checked; a negative index is a trap, not a type error (there is no `Nat` in Core).

### 2.7 Parallel fanout and `seq`

- `x -> { -> a; -> b; }` is a fanout of **pure** branches with an implicit join; branch bindings escape to the enclosing scope (the `fanout.mapal` idiom). Parallelism is the default for structurally independent pure morphisms (user-guide §5; category-ir §9.5).
- **E2 / ADR-0003: effects are never permitted in parallel fanout.** This is enforced at check (T0201), and it is partly structural before that — token linearity makes two unsequenced prints unorderable, so the graph itself forbids them (ADR-0013).
- **`seq { … }` is a statement block in stage position** (ADR-0019; its own parse node, not a fanout kind). Its body is the ordinary block production — chains, `x <- e` rebinds, `loop`s, an optional tail chain; guard arms are illegal inside it (P0004/P0005/P0106, +P0006 when mixed with statements). Pinned semantics: (a) headless statements and the tail seed from the seq's input; (b) the block lowers **in the enclosing scope** — bindings escape; (c) the seq's value is its tail chain's value — a seq whose chain continues (or that sits in return position) with no tail is L1611; (d) **`seq` has no IR footprint** — its ordering guarantee *is* the effect-token thread that statement-order lowering already produces, so pure statements inside carry no observable order and rewrites may still parallelize them; (e) `seq` is the legal effect site, and an effectful `seq` inside a fanout branch is simply an effectful composite morphism in a branch — rejected by E2 verbatim (the OQ-C1 question is closed by construction).

  ```flow
  sq -> seq {
      -> println;      // seeds from the seq input
      db -> println;   // enclosing-scope binding
  }
  ```

- A non-chain statement (`x <- e`, `loop { }`) inside a *fanout* block is no longer silently dropped: each one draws **P0117** at its span (structural error, not out-of-Core — ADR-0019 defect #3).

### 2.8 Effects: `print` / `println` and the IO world token

The Core effect surface is `{print, println}` (ADR-0015), plus the value-producing `time` (plan-time-builtin) and `read` (ADR-0045): `print` writes its argument's rendered text raw; `println` appends `"\n"`. Both are one parameterized IR op, `Operation::Print { newline }`. Printables are numeric scalars, bools, and string literals (L1206/L1207) — arrays are not printable. Effects are legal only in sequential context (E2).

Kleisli(IO) is realized as **linear world-token threading** (ADR-0013): `Ty::IoToken`, with `Print : (IoToken × P) → IoToken`. Three token rules are law:

1. **Signature synthesis** — an effectful fn `A → B` lowers as `(IoToken × A) → (IoToken × B)`; `main : IoToken → IoToken` and its input Parameter is the seed token.
2. **Token sink** — a token-bearing object with no token-bearing out-edge must be the function's Return; tokens are never dropped.
3. **Token-in ⇒ token-out for loops** — when the carried state contains the token, every `LoopExit` of that merge carries it out.

Token-bearing objects are linear (at most one token-bearing consumer) with exactly one sanctioned exception: the structural loop fork into one mutually-exclusive `LoopBack` + `LoopExit` pair. Tokens may not pass through `Phi`, and map/fold bodies are token-free. Effect order is thereby dataflow — E2's determinism is structural, not scheduled. At codegen the token is erased; compiled prints call `mapal-rt` externs whose float text is Rust `Display` — oracle render parity by construction (ADR-0020).

**Honest status: this is under-specified at spec level.** The frozen corpus says almost nothing here — category-ir §2.6 names an `IO` monad in a table row and stops; the user guide knows `print` alone. The entire token design exists only in ADR-0013 plus `ir/DESIGN.md` §8, and `println` only in ADR-0015. The IO realization is the least spec-anchored part of the language; this section is its authoritative statement by default, and any Core+1 effect work should start by promoting it into the corpus.

---

## 3. What the compiler rejects

Out-of-Core means **rejected with a named diagnostic, never silently accepted** (ADR-0001). The code bands: L0001–L0008 (lexer), P0001–P0015 (parse errors), P0101–P0117 (out-of-Core / structural parse rejections), L1000–L1901 (lower), T0101/T0201 (check).

### 3.1 Parses but is rejected — P0101–P0117

These constructs are part of the full-surface grammar (the user guide teaches several of them) and are parsed precisely, then rejected — P0101–P0116 with an out-of-Core scope message, P0117 as a structural error:

| Code | Construct | Code | Construct |
|---|---|---|---|
| P0101 | `?` postfix (Kleisli `Result`) | P0110 | an un-sigiled loop-shaped `l { … }` (a labeled block is written `:l { … }`, ADR-0012) |
| P0102 | `@` annotations (`@executor(…)`) | P0111 | `executor` declarations |
| P0103 | generic type args (`Result<T, E>`) | P0112 | `pub` / `use` (modules) |
| P0104 | dynamic array / slice `[T]` | P0113 | `void` fanout / bare `void` |
| P0105 | enum/coproduct variants in a `type` body | P0114 | collection operators beyond `map`/`fold` (`filter { … }`) |
| P0106 | pattern guard arms (`-Some(x)->`, `-[h, ...t]->`) | P0115 | anonymous block stage (`-> { … }`) |
| P0107 | `...` rest patterns outside guard arms | P0116 | destructuring op-block parameter (`map { (x, y) -> … }`) |
| P0108 | call expressions `f(args)` — use tuple-input flow | P0117 | non-chain statement inside a fanout block (**structural**, not scope — replaces the old silent drop) |
| P0109 | `::` paths (`List::map`) | | |

(Full details: `syntax/DESIGN.md` §16.)

### 3.2 Rejected at lower — "we did not invent the semantics yet"

A second, subtler class parses *cleanly* and is in Core's grammar neighborhood, but lower rejects it because the semantics itself is undesigned. These are not user errors and not scope flags; each is a designed-out construct awaiting its ADR:

| Class | Codes | Why rejected |
|---|---|---|
| Effectful control flow (honest coproducts are Core+1, category-ir §4.6) | L1404 an arm that acts and gives the guard's value · L1405 `ret` in a guard arm · L1307 effectful return shapes (L1408, an enclosing-`mut` assignment in an arm, is retired: the guard merges the write, 2026-12-04) | Phi computes both arms; effects/multi-return need the coproduct lowering nobody has specified for Core |
| Functions as values / richer calls | L1105 function as value · L1106 named-param application · L1008 recursion | closures and cycles need their own ADRs |
| Collection bodies | L1108 a write to an enclosing name from a map/fold body · L1605 effectful body | read captures are legal (ADR-0027); a body that writes outside itself or acts has no designed meaning |
| Richer loops | L1409 a guard every arm of which continues its block · L1504 a nested loop that returns sharing a `mut` or the token with its outer loop · L1107 a `mut` read after a loop whose exit cannot carry it (a headless leaving arm) | multi-route loops are IR-expressible but their cond/polarity/token-fork surface rules need an ADR |
| General stages | L1302 expression stage not consuming the wire | the general E4 stage semantics is unpinned (OQ2) |

The remaining L-codes are ordinary user errors — name resolution (L1101–L1103), typing and literals (L1201–L1209), shape discipline (L1001–L1010, L1301–L1306, L1401–L1407, L1501–L1503, L1601–L1618). Full catalogue: `lower/DESIGN.md` §4.

### 3.3 Rejected at check

`mapal-check` owns two passes: **T0101** (Return exclusivity — at most one firing writer per Return, strictly) and **T0201** (the E2 effect rule — an effectful composite anywhere inside a `Plain` fanout is illegal; the context is node-kind-keyed after ADR-0019, `seq` keeps it sticky). Typing itself is discharged **by construction** at the IR boundary (builder invariant I2 + independent `validate`), not by a separate pass. E3 has no code at all — see §5, item 3.

---

## 4. How correctness is defined — empirically

### 4.1 The oracle

`mapal-interp` is the oracle (HANDOFF §5.4, §7.3 hard rule: no backend or rewrite correctness claim without differential/property tests against it). It is a fueled evaluator (E1: divergence is a defined outcome, not a hang) with three first-class outcomes — `Done(output)`, `Diverged`, `Trapped(DivZero | IndexOob)` — plus `ReadFailed(message)` (ADR-0045, exit 103) — and its semantic pins are recorded as the IN1–IN8 ledger (`interp/DESIGN.md` §13): float rendering is Rust shortest round-trip `Display`; integer div/mod by zero traps while float ÷0 is IEEE ±inf/NaN with no trap (ADR-0013's S13 amendment); the print/println split is ADR-0015. The oracle's behavior **is** the language semantics by definition; ADR-0016 lives in the oracle and every consumer inherits it.

### 4.2 The equality relation and the differential duty

The equality relation (rewrite R1, adopted by ADR-0020): `Done` ⟺ exit 0 plus **byte-equal stdout**; `Trapped(_)` ⟺ exit 101 (traps ⊥-identified, stdout ignored, classes never cross); divergence has no compiled fuel analog, so differential inputs are terminating by construction. Rewrite passes are property-tested over the `testgen` random-program generator (per-pass and full `rewrite()`, determinism, idempotence). Every backend owes the **differential duty** (ADR-0020): all `examples/*.mapal` plus the testgen sweep, on raw **and** rewritten IR, compiled and run against the oracle; toolchain absence ⇒ skip-with-reason, never a faked pass; the shared `mapal-rt` runtime gives render parity and `mapal_trap` exit-101 by construction.

### 4.3 The tested pairs, counted honestly

*(Refreshed 2026-12-05; the paragraph of 2026-07-18 said one target pair at `-O0` and nested loops unsupported.)* One backend crate is wired into the CLI — `mapal-backend-llvm` — and it emits for two families of hardware: CPUs through LLVM, and NVIDIA GPUs through LLVM's NVPTX target inside the same crate (not a backend of its own: drift map D1.3). It is differential-tested against the oracle on `examples/`, the committed benchmark programs and the `testgen` generated programs, raw and rewritten, at `-O0` and `-O2`, on the host and — where a device or its emulator is present — on the device; the count of record is the CI suite's (`docs/STATUS.md`). The CUDA C++ crate (`crates/backends/cuda`) is standalone: not a dependency of the CLI, it rejects `time` and `read`, and its status was last updated 2026-10-21 (drift map D6.3). Verilog is a one-line stub with zero tested pairs. The empirical base is: **one oracle, one backend crate, two hardware families (CPU, NVIDIA GPU).**

### 4.4 The one informal theorem — and what is not proven

The project contains exactly one theorem with content: E1's trace-preservation / done-protocol result (category-ir §8.3) — *the iteration terminates in n steps with value v ⟺ the circuit asserts `done` at cycle n with output v*. It is stated precisely and **discharged informally**; mechanization is deferred to write-up time (HANDOFF §5.8). The functor-law and naturality claims behind the rewrite layers are recorded as "plausible but not mechanized" (CHANGES §8). Nothing in the project is machine-proven. "Same source, provably the same function across targets" is the thesis the methodology serves — it is **not** a property the current artifact has. The honest claim today is: defined oracle + property-tested rewrites + differential-tested LLVM backend, at the stated coverage.

---

## 5. Known thin ice

1. **The shared-guard loop convention is unenforced.** ir D7 pins the polarity (`LoopBack` on true, `LoopExit` on false) and `validate` checks that each loop route's slot 1 is a `Bool`, but nothing checks that the back-route and exit-route Bools are the **same object**; the oracle's driver reads the guard from the exit route only. Lower always produces a shared guard, so no program from the supported pipeline can desynchronize — but the invariant holds **by construction, not by validation**. A hand-built IR could violate it, and the resulting behavior would be driver-defined, not rejected.
2. **Wrapping overflow is unpinned (IN7).** The oracle computes `wrapping_*` two's-complement arithmetic; the rewriter constant-folds oracle-exact wrapping; the LLVM emitter emits `add`/`sub`/`mul` without `nsw`. Three implementations agree **de facto** — but no ADR ratifies wrap-vs-trap-vs-UB, and IN7 defers the pin to a check/backend ADR. Overflow behavior is stable in practice and unowned on paper.
3. **E3 is vacuous-by-proof.** The memory guarantee (no use-after-free / double-free / leak / race) is scoped to the first-order non-cyclic core (ADR-0004) — and that scope currently contains **zero heap operations**: the IR omits the `Alloc`/`Load`/`Store`/`Free` quartet (ADR-0013), and `Update` is value semantics on stack-resident fixed arrays. `mapal-check` implements no E3 code; the guarantee holds vacuously. The reopen trigger is pinned: the first heap-op ADR (dynamic arrays being the expected one).

---

## 6. Reading map

| To answer… | Read (normative) |
|---|---|
| The formal frame — Mapal-Cat, trace, functors | `category-ir.md` §2/§4/§8, with the E1 markers applied |
| Surface syntax as designed | `user-guide.md` — it teaches Core+1 forms too; §3.1 above tells which |
| The realized IR op set and token laws | ADR-0013 + `ir/DESIGN.md` §5/§7/§8 |
| Loop meaning | ADR-0002 (E1) + ADR-0016 + `interp/DESIGN.md` §4 |
| Collections | ADR-0009 (forms), ADR-0018 (`zip`/`enumerate`), ADR-0021 (`Update`) |
| Effects | ADR-0003 (E2), ADR-0013 (token), ADR-0015 (`println`) |
| `seq` | ADR-0019 + ERRATA LC-5 |
| Scope | HANDOFF §4 + ADR-0001 |
| Correctness machinery | ADR-0020 + the rewrite/interp/backend DESIGNs |
| The full delta ledger | ERRATA.md + the Errata/ADR table in global `STATUS.md` |
| The acceptance surface | `examples/*.mapal` — ten Core programs; `vector.mapal` is the aspirational-dialect exhibit, not Core |

---

_This index is dated 2026-07-18. Each semantics-bearing ADR after this date updates this file in the same change — otherwise it stops being the index. That maintenance rule is part of its designation as the operative index (ADR-0022)._
