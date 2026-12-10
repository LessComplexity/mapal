; Zed evaluates highlights.scm last-match-wins (general patterns first, specific
; overrides below). Classes match editors/test/classes.tsv (where plain
; `variable` reads stay unstyled, matching Zed's Rust grammar); semantic_token_rules.json
; layers mapal lsp semantic tokens on top when `semantic_tokens` is "combined".

; Comments
(comment) @comment

; Punctuation & delimiters
[
  "("
  ")"
  "["
  "]"
  "{"
  "}"
] @punctuation.bracket

[
  ","
  ";"
  ":"
  "."
] @punctuation.delimiter

(size_bracket) @punctuation.bracket

; Literals
(string) @string
(escape_sequence) @string.escape
(int_literal) @number
(float_literal) @number
(boolean_literal) @boolean

; Operators & flow arrows
(operator) @operator
(arrow) @keyword

; Guard arrows: chrome as flow plumbing, discriminant by what it is
(guard_open) @keyword
(guard_close) @keyword
(guard_bool) @boolean
(guard_int) @number
(guard_default) @variable.special

; Keywords
[
  "fn"
  "type"
  "mut"
  "loop"
  "seq"
  "map"
  "fold"
  "pub"
] @keyword

"ret" @keyword

((identifier) @keyword
  (#any-of? @keyword "executor" "use" "void"))

; Reserved and rejected v0.1 spelling (ADR-0006)
(reserved_keyword) @emphasis.strong

; Labels (`:outer { ... }`, `-> :outer;`)
(label) @label
(label
  name: (identifier) @label)

; PascalCase names are types
((identifier) @type
  (#match? @type "^[A-Z]"))

; Fields & parameters
(field_declaration
  name: (identifier) @property)
(field_init
  name: (identifier) @property)
(member_expression
  field: (identifier) @property)

(parameter
  name: (identifier) @variable.parameter)
(closure_params
  param: (identifier) @variable.parameter)

; Declarations & type references
(fn_declaration
  name: (identifier) @function)

(type_declaration
  name: (identifier) @type)

(struct_literal
  type: (identifier) @type)

(named_type
  (identifier) @type)

(generic_type
  name: (identifier) @type)

(generic_stage
  name: (identifier) @function)

; Size & format parameters (`<rows, columns>`, `<columns, cache: float>`)
(generic_param
  name: (identifier) @constant)

(generic_param
  kind: (identifier) @type.builtin
  (#any-of? @type.builtin "float" "narrow" "int" "number"))

(size_expression
  (identifier) @constant)

; Call position between two arrows (`a -> f -> b`)
(chain
  (arrow_stage
    (primary_expression
      (identifier) @function))
  (arrow_stage))

(block_ending_chain
  (arrow_stage
    (primary_expression
      (identifier) @function))
  (arrow_stage))

(block_ending_chain
  (arrow_stage
    (primary_expression
      (identifier) @function))
  (block_arrow_stage))

(block_ending_chain
  (arrow_stage
    (primary_expression
      (identifier) @function))
  (one_line_guard_stage))

; Compute precision members (`: bf16 | f32`, `: tf32 | f32`)
(compute_clause
  member: (identifier) @type.builtin)

; Default interpretation field `_` (ADR-0048 D5) — overrides @property on `_: T`
((identifier) @variable.special
  (#eq? @variable.special "_"))

; Language-owned primitive types (mapal-lower SCALAR_TYPES + PRECISION_MEMBERS)
((identifier) @type.builtin
  (#any-of? @type.builtin
    "i32" "i64" "u8" "f32" "f64" "bf16" "f16" "f8e4m3" "f8e5m2" "bool" "tf32"))

; Language-owned builtins (mapal-lower builtin_names + REMOVED_BUILTINS)
((identifier) @function.builtin
  (#any-of? @function.builtin
    "print" "println" "time" "read" "zip" "enumerate" "iota" "fill"
    "exp" "sqrt" "sin" "cos" "to" "widen"
    "widen_i64" "widen_f32" "widen_f64"
    "to_bf16" "to_f16" "to_f8e4m3" "to_f8e5m2"))
