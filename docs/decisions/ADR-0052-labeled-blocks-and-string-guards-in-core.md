# ADR-0052: Labeled blocks and jumps, and string-literal guard arms, in Mapal-Core

Date: 2026-12-02 · Status: **accepted** (2026-12-03, by the user: D1–D6, including D4's exit arm that ends in a loop or a run-once block, IR exit attribution that stops at a `LoopExit`, and a pure loop's `-> ret` from an effectful function) · Lifts: ADR-0012's
P0110 (Core+1) · Extends: ADR-0010 (guard discriminant lexemes), ADR-0016 (deferred exit arms)

## Context

ADR-0012 fixed the surface of labeled blocks (`:label { … }`, `-> :label`, enclosing labels only, continue at the
head) and kept them out of Core with P0110. It required the ADR that lifts P0110 to decide or re-defer
break-to-after-a-loop. The change `language-guards-labels` lifts P0110 and adds a second queued form, string-literal
guard arms (`s -> { -"a"-> 10; -_-> 20; }`), which extends ADR-0010's set of guard lexemes. This record states what was
decided, so neither is re-litigated.

## Decision

**D1 — Labels are Core.** `:label { … }` marks a block; `-> :label` jumps to it. A jump targets a block around it
(L1505: unknown label, a jump from outside its block, a jump out of a map / fold body). A block may not reuse the label
of a block around it (L1506). *Open: the alternative is to allow it, the innermost block winning, as nested `loop`
blocks do.* `-> loop` targets the innermost `loop { … }` around it; `:loop` is the P0110 spelling hint (the keyword
loop is the block labeled `loop`). The label is the loop's introducer: `:outer loop { … }` is one P0110 that says so,
and a keyword is no label (`:ret`, one P0110). A labeled block takes a compute type as every block does
(ADR-0041 D2): `:acc: bf16 | f32 { … }` admits what `loop: bf16 | f32 { … }` admits, run once or outlined alike.

**D2 — Continue, not break.** A jump continues its block at the head. Break-to-after-a-loop is **re-deferred**: a loop
is left through its exit arm, and an exit arm that ends in `-> :outer` continues `:outer`.

**D3 — One routing guard per loop.** A loop decides once a trip, at the last step of its body: a guard with one arm
whose control ends in a jump back to the loop and one exit arm. The jump ends its arm (one before its block's last
step is L1304, said before the errors it leads to). It may also end the exit arm of
a loop that stands last in that arm (that loop leaves to the label). A jump ending an arm of any other guard (an early
exit from a nested guard, several arms that continue the loop) is multi-way routing, out of Core (L1409). A loop that
exits to a label but does not end a routing arm of that label is L1304. The routing guard is the last step of the
loop's own body: where an arm ends, a trailing block run once is seen through (its steps are the arm's), but a loop's
body is not — `:a { :b { (i < 2) -> { -true-> { …; -> :a; } … } } }` routes nothing (L1409, which names `:a`'s
routing guard; drop the `:b` wrapper).

**D4 — A block nothing jumps to runs once.** Its steps run in place, in a child scope; a Phi-arm error (L1404 /
L1405 / L1408) in the guard that is its last step says the block runs once. *Open: the alternative is to reject it.*
An exit arm runs once, after its loop, and so does a loop (or a block run once) that ends it: `-false-> { 0 -> j; :b {
… -false-> s -> d; } }` is the loop `:a`, then `:b` — two loops in sequence, not nested. `:b`'s exit binding (`d`) is
the arm's, seen after `:a`; its `-> ret` returns. The loops share muts as any two loops in sequence do (the inner-loop
L1504 does not apply).

**D5 — No new loop form below the surface.** A block some jump targets lowers to the canonical loop `loop { … }` gives
(a one-level program's IR is its keyword twin's, spans aside). A loop whose exit arm jumps to an enclosing label gets
its own function, called where it stands: the function holds the loop and nothing else. A value that is a constant at
the call site (its only one) becomes the function's own constant; the loop exits through the return with the muts
read after the call (by the exit arm's steps, or by the loop they jump back to) and the body's values the exit arm
reads; the exit arm's steps run after the call. Which muts those are is liveness over the function's tree
(`mapal-lower/src/live.rs`), the rule every loop follows: a loop carries a `mut` only where some path from its head
reads it before writing it, so a counter reset before every use is neither carried by the outer loop nor returned by
the inner one. An effectful loop whose every input is a call-site constant takes the bare token: its call is the
loop fork's back-route consumer — IR I4 classifies each of the fork's two token consumers by what it reaches
(`LoopBack` / `LoopExit`), whatever its operation, so `() -> p` in any loop forks the same way. Every IR function holds
canonical one-merge loops. What was checked equal to the one-level twin (and to the nest written with a helper
function by hand): `trip_split`'s intervals; `bounds_proof` on reads through the loop's own counter; on generated
nests (`testgen_labels`), each against the program's helper twin built from the generated tree, not from lowering
(`LabelProg::helper_twin`: each loop below the root a function taking what it reads and returning the muts read
after it) — the same values, R-LF / R-LM lifting as many outlined loops as helper loops, and after `rewrite` the same
loops left, lifted functions and unproven reads — and the lifted count equal to the generator's lift model
(`LabelProg::liftable`); on fixed nests, after `rewrite`, the same loops lifted and the same reads proven as the
helper version (`a_labeled_nest_rewrites_as_its_helper_twin`). Not asserted: `loop_plan`'s object counts (equal on the 2-D sum
and its helper; off by one object on a row fill, where the helper's own `row -> ret` differs from the steps run
after the call). A read through an enclosing counter or a bound the call passes is unproven inside the outlined
function before `rewrite` inlines it — as in a helper function written by hand. `-> ret` inside such a loop is L1504: the function would need to return a tagged value (return vs
continue). *Open: confirm outlining (function `owner:label`, `@offset` beside a sibling of the same label).* Loops
in sequence thread the token as straight-line code does: a loop that prints, then a pure loop over its result, keeps
its own exit (IR exit attribution stops at a `LoopExit`: a later loop's exit is not the printing loop's, whose
token-in ⇒ token-out rule it used to fail, `TokenNotEscaping`); a pure loop returning from an effectful function
returns after its exit, with the token there. A loop that overwrites a `mut` without reading it (`c * 2 -> t`, `t`
read after the loop) lifts to a fold whose every trip overwrites its accumulator; replay retires that accumulator's
state view with the loop (it used to panic, "feeder … is not mapped").

**D6 — String-literal guard arms.** `-"…"->` is one guard lexeme, scanned by the string rules (escapes, `->` inside
the literal). Its scrutinee is a string (L1406). Arms compare by value, so `"\t"` and a tab are one arm (L1402). `-_->`
is required (L1401). A string arm never routes a loop (L1409). Below the surface, string equality is an IR operation:
`Eq` / `Neq` admit `(Str, Str)`, and I9s admits that pair only while a comparison reads it. Constant folding takes
literal pairs; the CPU backend compares lengths, then calls `memcmp` on the literal globals. *Open: `s == "a"` and
`s != "a"` work in source as a consequence; keep that, or limit strings to guard arms.*

## Consequences

- Nested loops are written as nests (`:rows { … :cols { … -> :rows; } }`) without a helper function per level, and
  rewrite to the code the helpers give (the facts named in D5). A `mut` declared before the nest and fully
  overwritten each trip by an inner loop (`row[j] <- …` over every `j`) is still carried by the outer loop: liveness
  sees the element update read the old array; a helper making the row per call does not carry it. Declaring the
  row inside the arm is the twin.
- Multi-way routing (an early exit from a nested guard, a binary search's three-way step) stays out of Core. When
  break-to-after or multi-way routing is decided, it is a new ADR.
- Effects inside guard arms (L1404) and the one-line guard `s -3-> { … }` are separate queued forms; the guard lexer
  keeps its context gate, so neither is blocked by this one.

## Alternatives considered

- **Several loop merges per function** (the inner loop's exit feeding the outer loop's back edge in one SCC):
  rejected. Every loop fact and both backends read one merge per SCC; outlining keeps them unchanged.
- **Outlining with the exit arm inside the callee:** the first cut. The outer counter's advance then came back
  through the call, and a counter reset before the inner loop entered as a parameter. `trip_split` and `bounds_proof`
  lost both counters, and a bounds trap stayed. Superseded by D5.
- **A string arm as a literal special case:** rejected for string equality in the IR, which `==` / `!=` share.
