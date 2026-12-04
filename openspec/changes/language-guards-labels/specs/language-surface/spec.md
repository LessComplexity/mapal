## ADDED Requirements

### Requirement: String-literal guard arms
A guard SHALL accept string-literal arms (`-"text"->`) over a string scrutinee: the arm whose literal equals the
string (by value, escapes resolved) runs, and `-_->` covers every other string. Two arms with one value, a missing
`-_->`, string arms on a non-string scrutinee, or string arms mixed with bool or integer arms MUST be rejected with a
diagnostic. Interpreted and compiled runs MUST print the same output. `==` and `!=` SHALL compare strings the same
way.

#### Scenario: The matching arm runs
- **WHEN** `"a" -> s; s -> { -"a"-> 10; -_-> 20; } -> r; r -> println;` runs
- **THEN** it prints `10`, interpreted and compiled

#### Scenario: Duplicate value
- **WHEN** a guard has the arms `-"\t"->` and a literal holding a tab
- **THEN** lowering rejects the second arm as a duplicate discriminant

### Requirement: Labeled blocks and jumps
A block written `:name { … }` SHALL loop when a `-> :name` inside it jumps back to its start, exactly as
`loop { … -> loop; }` does, and run once when nothing jumps to it. A jump SHALL name only a labeled block around it;
a jump from inside an inner loop to an outer label MUST leave the inner loop and continue the outer one. An unknown
label, a jump from outside its block and a labeled block reusing an enclosing label MUST be rejected with a
diagnostic. Interpreted and compiled runs MUST print the same output.

#### Scenario: A labeled loop with state and return
- **WHEN** `fn count() -> i32 { mut k: i32 <- 0; :outer { (k < 3) -> { -true-> { k + 1 -> k; -> :outer; } -false-> k -> ret; } } }` is called from `main` and its result printed
- **THEN** it prints `3`, interpreted and compiled

#### Scenario: Jump to an outer label
- **WHEN** an inner labeled loop's exit arm advances the outer counter and jumps to the outer label
- **THEN** the inner loop ends and the outer loop takes its next trip, and the nest computes the same values as the
  same loops written with a helper function

#### Scenario: Unknown label
- **WHEN** a jump names a label no enclosing block carries
- **THEN** lowering rejects it, naming the label

### Requirement: Formatting and highlighting of the new forms
The formatter SHALL write `:name {`, `-> :name;` and `-"text"->` with the sigil and the quotes tight, and formatting
its output MUST leave it unchanged. Editors SHALL highlight a label (sigil and name) as a label and a string arm's
literal as a string; the language server SHALL resolve `-> :name` to its labeled block.

#### Scenario: Round trip
- **WHEN** a compact program with nested labeled blocks and string arms is formatted twice
- **THEN** the second pass changes nothing
