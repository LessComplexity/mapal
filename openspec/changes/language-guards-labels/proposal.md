# String-literal guard arms and labeled blocks / jumps

## Why

The user's post shows two queued forms as Mapal syntax; both were rejected:

- `"a" -> s; s -> { -"a"-> 10; -_-> 20; } -> r;` — P0115 + P0006: the guard arrow knew `true`, `false`, `_` and
  integers only.
- `:outer { (k < 3) -> { -true-> { k + 1 -> k; -> :outer; } -false-> k -> ret; } }` — P0110 twice: labeled blocks
  and labeled jumps (ADR-0012) were parsed but kept out of Mapal-Core.

## What changes

1. **String-literal guard arms** (`-"text"->`), end to end.
   - Lexer: `GuardKind::Str`, the literal scanned by the string rules (escapes, `->` inside, unknown escapes L0003,
     no closing quote on the line ⇒ no guard). Same context gate as every guard arrow (after `{`, `;`, `}`), so the
     later one-line guard form (`s -3-> { … }`, a guard arrow straight after a scrutinee) stays open.
   - Parser: `GuardDiscr::Str(span)`; the spaced form `- "a" ->` is the P0005 arm with a fix keeping the spelling.
   - Lowering: a value match over strings — `cond_i = Eq(scrutinee, "lit_i")`, right-folded `Phi`s, as integer
     arms. Duplicates by value (L1402), a missing `-_->` (L1401), a non-string scrutinee (L1406), mixed kinds
     (L1403), string routing arms (L1409, as integer ones).
   - **IR: string equality** — `Eq` / `Neq` admit `(Str, Str)` (`A ∈ N ∪ {Bool, Str}`); I9s admits the `(Str, Str)`
     pair whose every consumer is `Eq` / `Neq`, one predicate (`validate::str_admitted`) for `seal` and `validate`.
     No literal special case: the interpreter compares values; `ConstFold` folds two constants (its generic
     `a == b`); the LLVM backend compares the literals' private globals by length and `memcmp` (declared only when
     emitted); the CUDA host emitter by `__builtin_memcmp`. Surface `==` / `!=` on strings follows.
2. **Labeled blocks and jumps** (ADR-0012 lifted into Core).
   - Parser: `:name { … }` and `-> :name` parse clean (`StageKind::LoopJump { label }`; `-> loop` is `label: None`).
     P0110 stays only for the un-sigiled loop-shaped `name { … }` recovery, with the sigiled spelling as hint.
   - Lowering (`labels.rs`): lexical resolution — a jump targets an enclosing label (L1505: unknown, from outside its
     block, out of a map / fold body, or `-> loop` with no keyword loop around); no labeled block reuses an enclosing
     label (L1506). A labeled block a jump targets lowers exactly as `loop` (the same canonical IR loop — a one-level
     labeled program's IR is its `loop` twin's, spans aside); one no jump targets runs once.
   - **A jump to an outer label** (`-> :outer` from inside `:inner`): the inner loop's exit arm jumps to the enclosing
     label, so the inner loop is outlined into its own function (one canonical loop per function — the IR's loop
     facts reject multi-merge SCCs). The function holds the loop alone: it takes what the loop reads and the muts
     it assigns (and the token when it has effects) — a value constant at the call site is its own constant, so a
     counter's reset `0 -> j` is the loop's init — and exits with the muts (and the body's values the exit arm
     reads) through its return; the exit arm's steps run after the call, in the outer loop's function, where the
     outer counter's advance stays affine. No new loop machinery in any backend: `loop_plan`, `loop_structure`,
     `trip_split`, `bounds_proof`, `last_use_plan` see each loop as its one-level twin, and a `Call`.
   - Routing (`labels::check_routing`): a loop decides at its last step through one guard; a jump ending an arm of
     any other guard is L1409, a loop exiting to a label it does not end a routing arm of is L1304.
   - Recorded as ADR-0052 (proposed): continue, not break (break-to-after re-deferred), run-once blocks, outlining.
3. Formatter (`:outer {`, `-> :outer;`, `-"a"->`), LSP (labels resolve: definition / references; no completion),
   Vim / TextMate highlighting (label class; a string arm's literal as a string), `docs/syntax.md`.

## Out of scope (a design is being drafted; the user approves it first)

Effects inside guard arms (L1404) and the one-line guard `s -3-> { 7 -> println; }`.

## Evidence

- `crates/mapal-rewrite/tests/testgen_labels.rs` — generated labeled loop trees (children, exit-arm successors
  jumping past their parent, four routing forms, exit arms reading body locals, array reads, keyword mixes, blocks
  run once, printing, sibling nests reusing labels) and string-guard programs against a Rust model, interpreter
  before and after `rewrite`, every loop canonical, counted over `[0, bound)` and its reads proven; one-loop nests
  equal their `loop` twin's IR.
- `crates/mapal-lower/tests/labels_facts.rs` — each routing form standalone and outlined: equal `trip_split` /
  `bounds_proof`; the outlined function's signature.
- `crates/backends/llvm/tests/labels_strings.rs` — the snippets and generated programs natively (raw and rewritten)
  against the interpreter; raw IR keeps `memcmp`.
- `crates/mapal-lower/tests/rejection/strings_labels.rs`, `crates/mapal-syntax/src/parser/tests/strings_labels.rs`,
  lexer / format tests, editor tests (`editors/test.sh`).
