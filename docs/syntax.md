# Syntax

The language, form by form. Back to the [README](../README.md); to build and run the examples:
[getting started](getting-started.md).

## The core forms in one program

The core forms in one whole program. It reads 12 `bf16` values from `weights.bin` (the directory comes from
`MAPAL_DATA_DIR`) and prints one number.

```flow
// Top-level values: immutable (there is no `const`), computed before the program runs.
3 -> rows;
4 -> columns;

// `_` is a type's default interpretation: a Matrix is its array wherever an array fits.
type Matrix<r, c> {
    _: [bf16; r * c]
}

// Size-generic: `r` and `c` are inferred from the arguments at each call.
fn project<r, c>(weight: Matrix<r, c>, x: [f32; c]) -> [f32; r] {
    c -> iota -> along;
    r -> iota -> map {
        row -> (0.0, along) -> fold {
            sum, column ->
            weight[row * c + column] -> widen<f32> -> w;
            sum + w * x[column]
        }
    } -> ret;
}

// A guard: one arm runs, chosen by the condition.
fn relu(v: f32) -> f32 {
    (v > 0.0) -> {
        -true-> v;
        -false-> 0.0;
    } -> ret;
}

// A loop: `mut` state, and a guard that either goes round again or leaves.
fn total<n>(values: [f32; n]) -> f32 {
    mut step: i32 <- 0;
    mut sum: f32 <- 0.0;
    loop {
        (step < n) -> {
            -true-> {
                sum + values[step] -> sum;
                step + 1 -> step;
                -> loop;
            }
            -false-> sum -> ret;
        }
    }
}

fn main() {
    "weights.bin" -> read -> weight: Matrix<rows, columns>;
    columns -> iota -> map {
        i -> i -> widen<f32> -> sqrt
    } -> x;
    (weight, x) -> project -> y;
    y -> map {
        v -> v -> relu
    } -> activated;
    activated -> total -> println;
}
```

## Form by form

| form | what it says | decision |
| --- | --- | --- |
| `x -> f -> y;` | a pipeline: `x` flows through `f`, the result is bound as `y` | [ADR-0005](decisions/ADR-0005-flow-is-a-statement.md) |
| `2048 -> hidden_size;` | a top-level binding: immutable (no `const`; only `mut` values change), computed before the program runs when its dataflow reads no input | [ADR-0048](decisions/ADR-0048-top-level-bindings-compile-time-evaluation.md) |
| `type Matrix<rows, columns> { _: [bf16; rows * columns] }` | `_` is the type's default interpretation: with no other field the type is an alias, with others it reads as `_` wherever only that fits | [ADR-0048](decisions/ADR-0048-top-level-bindings-compile-time-evaluation.md) |
| `fn project<rows, columns>(…)` | size-generic: the sizes are inferred at each call, one fixed-size function per size tuple | [ADR-0047](decisions/ADR-0047-size-generic-functions.md) |
| `x -> exp`, `-> sqrt`, `-> sin`, `-> cos` | math builtins in pipeline position (no call syntax), bit-defined on the exact faces | [ADR-0042](decisions/ADR-0042-exp-builtin.md), [ADR-0046](decisions/ADR-0046-math-builtins-and-target-realizations.md) |
| `"file" -> read -> w: [bf16; n];` | load a value's raw bytes from a file: an array, or a whole struct of arrays | [ADR-0045](decisions/ADR-0045-read-builtin.md) |
| `bf16`, `f16` | narrow storage: one rounding in (`to<bf16>`), exact widening out (`widen<f32>`), f32 compute | [ADR-0043](decisions/ADR-0043-narrow-float-storage.md) |
| `n -> iota -> map { i -> … }` | a value per cell, every cell independent | |
| `(seed, xs) -> fold { acc, x -> … }` | combine values; on the default face the order is the compiler's | [ADR-0040](decisions/ADR-0040-default-float-face.md) |
| `(c) -> { -true-> a; -false-> b; }` | a guard: exactly one arm runs; its arms may print, read and call effectful functions, in order with the code around it | [ADR-0053](decisions/ADR-0053-effectful-guard-arms.md) |
| `(c) -> { -true-> { "yes" -> println; } -false-> { "no" -> println; } }` | a guard as a statement: only the chosen arm's effects happen, after everything before the guard and before everything after it; a case no arm names does nothing | [ADR-0053](decisions/ADR-0053-effectful-guard-arms.md) |
| `s -3-> { 7 -> println; }` | a one-line guard: the block runs only when `s` is 3; otherwise nothing happens. `c -true-> { … } -false-> { … }`, the arrows chained on each `}`'s line, is one guard | [ADR-0053](decisions/ADR-0053-effectful-guard-arms.md) |
| `s -> { -"yes"-> a; -_-> b; }` | a guard on a string: the arm whose literal equals `s` runs (`-_->` required) | |
| `mut s: T <- init; loop { … -> loop; }` | a loop: `mut` state, an arm that goes round again or leaves | |
| `:outer { … -> :outer; }` | a labeled block: a jump to its label goes round again; the jump ends an arm of the loop's last guard, or of a loop inside that arm that leaves to it | [ADR-0012](decisions/ADR-0012-labeled-blocks-sigil.md) |

Every decision record, with the alternatives it rejected: [`docs/decisions/`](decisions/README.md).

## Strings in guards, and labeled loops

A guard's arms can be string literals. The arm whose literal equals the string runs; `-_->` covers the rest:

```flow
fn main() {
    "a" -> s;
    s -> {
        -"a"-> 10;
        -_-> 20;
    } -> r;
    r -> println;
}
```

Prints `10`. Literals compare by value (`"\t"` and a tab are one arm), so two arms with one value are an error;
`s == "a"` and `s != "a"` compare the same way. A string is printed, compared or matched — never passed to a
function, stored in an array or returned (L1206). Inside a `map` / `fold` body, match a string from outside the body
before it (`s -> { -"a"-> 2; -_-> 1; } -> k;`, then read `k` in the body): the body is built before the function
around it, so a string it captures is not known there yet.

`:name { … }` labels a block; `-> :name` — the arrow back — says the block has another trip, so the block loops.
`loop { … -> loop; }` is the block labeled `loop`. An arrow back may name any label around it: here `-> :rows`, in
the inner loop's leaving arm, continues the outer one.

```flow
fn grid(n: i32) -> i32 {
    mut i: i32 <- 0;
    mut j: i32 <- 0;
    mut sum: i32 <- 0;
    :rows {
        (i < n) -> {
            -true-> {
                0 -> j;
                :cols {
                    (j < n) -> {
                        -true-> {
                            sum + i * j -> sum;
                            j + 1 -> j;
                            -> :cols;
                        }
                        -false-> {
                            i + 1 -> i;
                            -> :rows;
                        }
                    }
                }
            }
            -false-> sum -> ret;
        }
    }
}
```

**The arrow back is a statement, not a jump.** It says "this block has another trip": the block takes another trip
when an arrow back to it was reached in the trip, and ends otherwise. Nothing in the trip is skipped — steps written
after the arrow still run — reaching it twice in a trip means once, and the next trip starts from the last values of
the `mut` names. So a loop needs no leaving arm: a one-arm guard is enough, and a `mut` read after the loop holds
its final value.

```flow
fn main() {
    mut n: i32 <- 3;
    mut trips: i32 <- 0;
    loop {
        n -> println;
        (n > 1) -true-> {
            -> loop;
            n - 1 -> n;
        }
        trips + 1 -> trips;
    }
    trips -> println;
}
```

Prints `3`, `2`, `1`, then `3`: `n - 1 -> n` runs although it stands after the arrow, `trips + 1 -> trips` runs on
every trip, the last one included, and `trips` is read after the loop. The arrow may stand in a guard nested in an
arm, in several arms, and in an inner block's body, naming an enclosing block (that block then has another trip
too). Where one guard over `true` / `false` holds every arrow back to the block among the steps of one of its arms
(or ends that arm through an inner loop's leaving arm, as `-> :rows` above) — the block's last step, or a one-arm
guard with steps after it, as above — the block is exactly the loop with that arm continuing and the other, written
or not, leaving: one condition a trip, the form the compiler counts and proves bounds on. Any other placement is
the same loop with the condition "an arrow back was reached"; its reads keep their bounds proof, its trips are not
counted. A loop nested in another is compiled as a function of its own, called where it stands; a `mut` array the
two share is written in place, never copied per call.

The leaving-arm form stays: `-false-> sum -> total;` names the loop's result, seen after the loop; the leaving arm
runs once, after its loop, and so does a loop that ends it (`-false-> { 0 -> j; :cols { … -false-> sum -> total; } }`
runs `:cols` after the outer loop, and `total` is seen after both). `-> ret` belongs in a leaving arm, so a loop
that returns needs its last guard to route it: in an arm of any other guard it is an error (L1405; read the `mut`
after the loop and return it there).

What stays an error: an arrow back chained onto a value (`x -> loop;`) and one that no guard arm stands before, so
that every trip would reach it (both L1304; after a guard's `}` the arrow is the next step, with or without a `;`);
a guard naming every case each of whose arms reaches the arrow back, outside every other arm (L1409: the block
would never end); a block no trip can change — it writes no `mut` declared outside it (L1502), or the condition its
arrow stands under reads nothing a trip writes (L1503): it would run once or never end. An arrow back names a block
around it, never a later or a neighbouring one (L1505 — `-> loop` with no `loop { … }` around it included), and a
block inside another may not reuse its label. A block nothing points back to runs once. The label is the loop's introducer: `:rows loop
{ … }` is an error that says so, and a label is a name, never a keyword (`:ret` is not one). A labeled block takes
a compute type as `loop` does: `:acc: bf16 | f32 { … }`.

A loop keeps only the `mut` values it reads before writing again: `j` above, reset by `0 -> j` before the inner loop
starts, is not part of what the outer loop carries, and the inner loop hands back only `sum`. Each loop compiles as
the same loop written alone in a function would.

## Guards that act

A guard whose value nothing reads is a statement: its arms may print, read a file, read the clock or call a function
that does, and only the chosen arm's effects happen — after everything written before the guard, before everything
after it. A case no arm names does nothing. A one-line guard `s -3-> { … }` runs its block only when `s` matches;
arrows chained on each `}`'s line are the arms of one guard:

```flow
fn main() {
    "start" -> println;
    5 -> v;
    (v > 0) -> {
        -true-> {
            "positive" -> println;
        }
        -false-> {
            "not positive" -> println;
        }
    }
    3 -> s;
    s -3-> {
        "three" -> println;
    }
    s -1-> {
        "one" -> println;
    } -3-> {
        "three again" -> println;
    }
    "end" -> println;
}
```

Prints `start`, `positive`, `three`, `three again`, `end`. An untaken arm never prints, traps or reads: a division by
zero or a missing file in it is no error. Every line written in an arm runs only when its arm runs, an unused one too
(a warning, L1414), and what an arm binds is the arm's alone: to use a value after the guard, declare a `mut`
before the guard and write it in the arm — after the guard the name holds what the arm wrote when the arm ran, and
the value it had before otherwise (`mut fan: i32 <- 0; (t > 25) -true-> { 1 -> fan; } fan -> println;`). Reading,
after the guard, a name made inside an arm is an error (L1101: unknown name). A line written before the guard is the enclosing scope's: it runs where it is written whether or not an arm that
reads it is taken, so `10 / z -> q;` above a guard only one arm of which reads `q` traps when `z` is 0, whichever arm
runs. The one exception is a loop's leaving arm, whose value flows out as a value guard's arm value does: its last
binding is the loop's result, seen after the loop (`total` above), since every run that gets past the loop ran that
arm; its other bindings stay the arm's. A guard read as a value — its chain goes on (`… } -> r;`) or it ends a block whose value is read — needs a value
from every arm (L1410) and every case (L1401), and its arms cannot act yet (L1404); a statement guard that neither
acts nor gives a value is an error (L1413: an arm acts when it prints, reads, times, calls a function that does, or
writes a `mut` declared before the guard). Not yet, in any arm: returning (`-> ret`, L1405), and both acting and
giving the guard's value (L1404).

The one-line form is the arrow after its value, on that value's line, with a space before the arrow and the block
next: `s -3-> {`. Without the space (`s-3->{`), without the block or with the arrow on the next line, the old
readings hold (`s - 3 -> …`). A one-line guard gives no value (L1411: write every case in a block for one) and
`-_->` alone always runs (L1412: drop the guard); its block may hold the arrow back (`(n > 1) -true-> { …; -> loop;
}`). Its next arm follows the `}` on the same line; one on the next line, or an arm at the
start of the block, is an error that says so (P0004), and so is a one-line guard as a stage of an arm's chain (P0016:
put the arm in a block). In a loop a guard is a step of the body: before the deciding guard it runs on every trip it
is reached, in the arm that goes round on the trips that continue, in the leaving arm once, after the loop.

## A step of a real model

RMSNorm, one of the steps of a transformer, for any number of tokens (`hidden_size` and `rms_epsilon` are top-level
values of the model's file):

```flow
fn rms_norm<tokens>(x: [f32; tokens * hidden_size], gain: [bf16; hidden_size]) -> [f32; tokens * hidden_size] {
    hidden_size -> iota -> features;
    hidden_size -> widen<f32> -> width;
    tokens -> iota -> map {
        t -> (0.0, features) -> fold {
            sum, i -> sum + x[t * hidden_size + i] * x[t * hidden_size + i]
        }
    } -> sum_of_squares;
    tokens * hidden_size -> iota -> map {
        cell ->
        sum_of_squares[cell / hidden_size] / width + rms_epsilon -> sqrt -> root;
        gain[cell % hidden_size] -> widen<f32> -> g;
        x[cell] * (1.0 / root) * g
    } -> ret;
}
```

No threads, tiles or kernels in the source: the compiler derives that every `map` cell is independent, how the `fold`
combines, and where each value lives. The whole Llama-3.2-1B is one readable file,
[`examples/llama.mapal`](../examples/llama.mapal) (403 lines).
