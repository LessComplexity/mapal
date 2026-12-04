# Tasks

- [x] 1 string guard arms: lexer `GuardKind::Str` (string rules, L0003, unterminated ⇒ no guard), parser
  `GuardDiscr::Str`, P0005 spaced arm, lowering value match over strings (L1401 / L1402 / L1403 / L1406 / L1409)
- [x] 2 IR string equality: `Eq` / `Neq` over `(Str, Str)` in the builder, `validate` and `seal` (one I9s predicate),
  interpreter, `ConstFold`, LLVM (`memcmp`, gated declaration), CUDA host (`__builtin_memcmp`); IR DESIGN §5.1 / I9s
- [x] 3 labeled blocks / jumps in the parser (`LoopJump { label }`; P0110 only for the un-sigiled heuristic); the
  out-of-Core fixture and snapshots
- [x] 4 lowering: `labels.rs` (L1505 / L1506, shapes: loop / once / outlined), routing by target label, blocks run
  once, outlined loops (`emit/labeled.rs`, `FnBuilder::module`, token threading)
- [x] 5 formatter, LSP (label definitions and reads), Vim / TextMate highlighting, fixture and tokens
- [x] 6 tests: lexer / parser / format / rejection on both sides of each boundary; generated programs
  (`testgen_labels`, `labels_strings`): values vs the interpreter and a model, canonical loops, `loop` twin IR
- [x] 7 docs: `docs/syntax.md`, syntax / lower / IR DESIGN, user guide §3.5 / §8.5, `mapal-as-implemented.md`
- [ ] 8 the user's call on the open decisions (label shadowing rejected; `-> loop` only to a keyword loop; a block
  no jump targets runs once; string `==` in the surface; outlining) — recorded as proposed in ADR-0052
- [x] 9 review fixes: one condition object for a loop's back edge and exit (swapped arms `-true->` exit /
  `-false->` jump stay canonical); the outlined function holds the loop alone — call-site constants become its
  constants, it exits with its state (and the body values the exit arm reads) through the return
  (`FnBuilder::settle_output_ty`), the exit arm's steps run after the call — so `trip_split` / `bounds_proof` see
  every outlined loop as its one-level twin (`labels_facts.rs`)
- [x] 10 facts: `trip_split` reads a continue condition through `Not` and `t != C`; `bounds_proof` ranges a unit
  step continued while `t != K` (`== `/ `>=` routing on `-false->` is counted and proven)
- [x] 11 diagnostics: a jump ending an arm of a guard that routes no loop is L1409 (`labels::check_routing`), a jump
  chained onto a step and a loop exiting to a label it does not end a routing arm of are L1304; `:loop` / `-> :loop`
  one P0110 each; label hover in the LSP; I9s requires the string pair's reader; label resolution linear in the nest
- [x] 12 generator: a loop tree — children, exit-arm successors (skip-level jumps), four routing forms, exit arms
  reading body locals and printing, array reads — values vs the model, counted / proven facts per loop
- [x] 13 ADR-0052 drafted (proposed): Core labels, continue-not-break (break re-deferred), one routing guard, run-once
  blocks, outlining, string arms and string equality
- [x] 14 loop state from liveness (`mapal-lower/src/live.rs`): a loop carries a `mut` only where a path from its head
  reads it before writing it; an outlined loop returns only the muts read after the call — a counter reset before
  every call is neither returned nor carried, so R-LF / R-LM lift a labeled nest as they lift its helper twin
  (`a_labeled_nest_rewrites_as_its_helper_twin`, `loop_state.rs`)
- [x] 15 `:label: compute { … }` (ADR-0041 D2) parsed, formatted and lowered (loop, run once, outlined), as
  `loop: compute { … }`
- [x] 16 diagnostics: `:outer loop {` and keyword labels (`:ret`, `-> :ret`) one P0110 each; a headless `-> outer`
  inside `:outer` is L1505 naming `-> :outer`; L1206 reworded (printed, compared or matched — never passed, stored,
  returned); the REPL reads `:name {` / `:name:` as source
- [x] 17 generator: reads through an enclosing counter, bounds the call passes, rows filled in the nest, `mut`
  locals made anew every trip; every outlined loop lifted exactly when its one-level twin is
- [x] 18 docs: `docs/syntax.md` (compute types, liveness, strings in map bodies), syntax / lower DESIGN, ADR-0052 D1 /
  D5 / consequences stated as checked, ADR-0041 D2 note
- [x] 19 IR I4: the loop fork classifies each token consumer by what its cone reaches, whatever its operation — an
  effectful loop whose every input is a call-site constant takes the bare token (`Call`), as `() -> p` in a keyword
  loop does (both were `TokenNotLinear`); seal and `validate` alike (`a_bare_token_call_forks_a_loop`)
- [x] 20 generator: a leaf printing its own counter under a constant bound (its call takes the bare token); each
  generated nest against its helper twin built from the tree (`LabelProg::helper_twin`): values, loops lifted before
  `rewrite`, loops left / lifted functions / unproven reads after it
- [x] 21 formatter: after a statement block's `}` (`loop { … }`, `:name { … }`) a jump or `-1 -> x;` starts the next
  statement; only a guard's or a map/fold's `}` continues its chain
- [x] 22 diagnostics: a jump before its block's last step is L1304, said first; a Phi-arm error in the last guard of a
  block nothing jumps to says the block runs once
- [x] 23 rewrite replay: a lifted loop retires its whole driver region (SCC + decide / advance targets), so an
  accumulator a trip overwrites without reading it (`c * 2 -> t`) no longer panics replay ("feeder … is not mapped",
  pre-existing for keyword loops); generator: a leaf overwriting a `mut` its exit reads, half of them the lift form
- [x] 24 lower: a loop (or a block run once) ending an exit arm runs after its loop, in sequence (review cases
  r1–r6, formerly L1504 "enclosing-loop-carried"); its exit binding is the arm's; a pure loop returning from an
  effectful fn returns after its exit with the token; L1504's shared-`mut` message says "also assigns"; generator:
  a `:tail` loop ending the root's exit arm
- [x] 25 IR exit attribution (seal and validate) stops at a `LoopExit`: a pure loop after a printing one keeps its
  own exit (was `TokenNotEscaping`, pre-existing)
- [x] 26 diagnostics: an unclosed string arm literal (`-"a-> 1;`) is its L0002 alone, no P0115 block-stage fallback;
  a routing guard inside a block run once that ends its loop: L1409 names the loop's own last step (ADR-0052 D3)
