/// <reference types="tree-sitter-cli/dsl" />
// @ts-check

const PREC = {
  OR: 1,
  AND: 2,
  EQUALITY: 3,
  COMPARE: 4,
  ADD: 5,
  MUL: 6,
  UNARY: 7,
  POSTFIX: 8,
};

module.exports = grammar({
  name: "mapal",

  extras: ($) => [/[ \t\r\n]+/, $.comment],

  externals: ($) => [$.guard_open],

  word: ($) => $.identifier,

  conflicts: ($) => [
    [$.closure_params, $.primary_expression],
    [$.generic_stage, $.primary_expression],
    [$.bind_statement, $.primary_expression],
    [$.one_line_guard_stage],
    [$.block_arrow_stage, $._stage_body],
  ],

  rules: {
    source_file: ($) => repeat($._item),

    _item: ($) =>
      choice(
        $.fn_declaration,
        $.type_declaration,
        $.bind_statement,
        $.chain_statement,
      ),

    // -------------------------------------------------------------------------
    // Declarations
    // -------------------------------------------------------------------------

    fn_declaration: ($) =>
      seq(
        optional("pub"),
        "fn",
        field("name", $.identifier),
        optional($.generic_params),
        $.parameter_list,
        optional(seq(alias("->", $.arrow), field("return_type", $._type))),
        optional($.compute_clause),
        field("body", $.block),
      ),

    type_declaration: ($) =>
      seq(
        optional("pub"),
        choice("type", alias("category", $.reserved_keyword)),
        field("name", $.identifier),
        optional($.generic_params),
        "{",
        optional(
          seq(
            $.field_declaration,
            repeat(seq(",", $.field_declaration)),
            optional(","),
          ),
        ),
        "}",
      ),

    field_declaration: ($) =>
      seq(field("name", $.identifier), ":", field("type", $._type)),

    generic_params: ($) =>
      seq(
        alias("<", $.size_bracket),
        $.generic_param,
        repeat(seq(",", $.generic_param)),
        optional(","),
        alias(">", $.size_bracket),
      ),

    generic_param: ($) =>
      seq(
        field("name", $.identifier),
        optional(seq(":", field("kind", $.identifier))),
      ),

    generic_arguments: ($) =>
      seq(
        alias("<", $.size_bracket),
        $.size_expression,
        repeat(seq(",", $.size_expression)),
        optional(","),
        alias(">", $.size_bracket),
      ),

    parameter_list: ($) =>
      seq(
        "(",
        optional(
          seq($.parameter, repeat(seq(",", $.parameter)), optional(",")),
        ),
        ")",
      ),

    parameter: ($) =>
      seq(
        optional("mut"),
        field("name", $.identifier),
        ":",
        field("type", $._type),
      ),

    compute_clause: ($) =>
      seq(
        ":",
        field("member", $.identifier),
        repeat(seq(alias("|", $.operator), field("member", $.identifier))),
      ),

    // -------------------------------------------------------------------------
    // Types & size expressions
    // -------------------------------------------------------------------------

    _type: ($) =>
      choice(
        $.generic_type,
        $.named_type,
        $.array_type,
        $.tuple_type,
        $.unit_type,
      ),

    named_type: ($) => $.identifier,

    generic_type: ($) =>
      seq(field("name", $.identifier), $.generic_arguments),

    array_type: ($) =>
      seq(
        "[",
        field("element", $._type),
        optional(seq(";", field("size", $.size_expression))),
        "]",
      ),

    unit_type: ($) => seq("(", ")"),

    tuple_type: ($) =>
      seq(
        "(",
        $._type,
        repeat(seq(",", $._type)),
        optional(","),
        ")",
      ),

    size_expression: ($) =>
      choice(
        prec.left(
          1,
          seq(
            $.size_expression,
            alias(choice("+", "-"), $.operator),
            $.size_expression,
          ),
        ),
        prec.left(
          2,
          seq($.size_expression, alias("*", $.operator), $.size_expression),
        ),
        seq("(", $.size_expression, ")"),
        $.int_literal,
        $.identifier,
      ),

    // -------------------------------------------------------------------------
    // Blocks & statements
    // -------------------------------------------------------------------------

    block: ($) =>
      seq("{", repeat($._block_item), optional($.tail_chain), "}"),

    map_fold_block: ($) =>
      seq(
        "{",
        optional($.closure_params),
        repeat($._block_item),
        optional($.tail_chain),
        "}",
      ),

    closure_params: ($) =>
      seq(
        field("param", $.identifier),
        repeat(seq(",", field("param", $.identifier))),
        alias("->", $.arrow),
      ),

    _block_item: ($) =>
      choice(
        $.guard_arm,
        $.loop_statement,
        $.bind_statement,
        $.chain_statement,
      ),

    tail_chain: ($) => $.chain,

    loop_statement: ($) =>
      seq(
        choice("loop", $.label),
        optional($.compute_clause),
        field("body", $.block),
      ),

    label: ($) => seq(":", field("name", $.identifier)),

    bind_statement: ($) =>
      seq(
        optional("mut"),
        field("name", $.identifier),
        optional(seq("[", field("index", $._expression), "]")),
        optional(seq(":", field("type", $._type))),
        alias("<-", $.arrow),
        field("value", $._expression),
        ";",
      ),

    chain_statement: ($) =>
      choice(
        seq($.chain, ";"),
        $.block_ending_chain,
      ),

    // Chains whose final stage ends in a `{ ... }` block do not require `;`.
    block_ending_chain: ($) =>
      choice(
        seq(
          $._expression,
          repeat($.arrow_stage),
          $._block_stage,
        ),
        seq(
          repeat($.arrow_stage),
          $.block_arrow_stage,
        ),
      ),

    // -------------------------------------------------------------------------
    // Chains & stages
    // -------------------------------------------------------------------------

    chain: ($) =>
      choice(
        seq($._expression, repeat($.arrow_stage)),
        repeat1($.arrow_stage),
      ),

    _block_stage: ($) => choice($.block_arrow_stage, $.one_line_guard_stage),

    arrow_stage: ($) => seq(alias("->", $.arrow), $._stage_body),

    block_arrow_stage: ($) =>
      seq(
        alias("->", $.arrow),
        choice($.map_fold_stage, $.seq_stage, $.block_stage),
      ),

    one_line_guard_stage: ($) => repeat1(seq($.guard_arrow, $.block)),

    _stage_body: ($) =>
      choice(
        $.ret_stage,
        $.jump_stage,
        $.mut_bind_stage,
        $.typed_bind_stage,
        $.map_fold_stage,
        $.seq_stage,
        $.block_stage,
        $.generic_stage,
        $.op_shorthand_stage,
        $._expression,
      ),

    ret_stage: ($) => seq("ret", optional(seq(".", $.int_literal))),

    jump_stage: ($) => choice("loop", $.label),

    mut_bind_stage: ($) =>
      seq(
        "mut",
        field("name", $.identifier),
        optional(seq(":", field("type", $._type))),
      ),

    typed_bind_stage: ($) =>
      seq(field("name", $.identifier), ":", field("type", $._type)),

    generic_stage: ($) =>
      seq(field("name", $.identifier), $.generic_arguments),

    map_fold_stage: ($) =>
      seq(
        choice("map", "fold"),
        optional($.compute_clause),
        field("body", $.map_fold_block),
      ),

    seq_stage: ($) =>
      seq("seq", optional($.compute_clause), field("body", $.block)),

    block_stage: ($) => $.block,

    op_shorthand_stage: ($) =>
      seq(
        alias(
          choice(
            "||",
            "&&",
            "==",
            "!=",
            "<=",
            ">=",
            "<",
            ">",
            "+",
            "-",
            "*",
            "/",
            "%",
          ),
          $.operator,
        ),
        $._expression,
      ),

    // -------------------------------------------------------------------------
    // Guard arms
    // -------------------------------------------------------------------------

    guard_arm: ($) =>
      seq(
        $.guard_arrow,
        choice(
          $.block,
          seq($.chain, ";"),
          $.block_ending_chain,
        ),
      ),

    guard_arrow: ($) =>
      choice(
        seq(
          $.guard_open,
          alias(token.immediate("true"), $.guard_bool),
          alias(token.immediate("->"), $.guard_close),
        ),
        seq(
          $.guard_open,
          alias(token.immediate("false"), $.guard_bool),
          alias(token.immediate("->"), $.guard_close),
        ),
        seq(
          $.guard_open,
          alias(token.immediate("_"), $.guard_default),
          alias(token.immediate("->"), $.guard_close),
        ),
        seq(
          $.guard_open,
          alias(token.immediate(/[0-9]+/), $.guard_int),
          alias(token.immediate("->"), $.guard_close),
        ),
        seq(
          $.guard_open,
          alias($.immediate_string, $.string),
          alias(token.immediate("->"), $.guard_close),
        ),
      ),

    // -------------------------------------------------------------------------
    // Expressions
    // -------------------------------------------------------------------------

    _expression: ($) =>
      choice(
        $.binary_expression,
        $.unary_expression,
        $.index_expression,
        $.member_expression,
        $.primary_expression,
      ),

    binary_expression: ($) =>
      choice(
        prec.left(
          PREC.OR,
          seq($._expression, alias("||", $.operator), $._expression),
        ),
        prec.left(
          PREC.AND,
          seq($._expression, alias("&&", $.operator), $._expression),
        ),
        prec.left(
          PREC.EQUALITY,
          seq(
            $._expression,
            alias(choice("==", "!="), $.operator),
            $._expression,
          ),
        ),
        prec.left(
          PREC.COMPARE,
          seq(
            $._expression,
            alias(choice("<=", ">=", "<", ">"), $.operator),
            $._expression,
          ),
        ),
        prec.left(
          PREC.ADD,
          seq(
            $._expression,
            alias(choice("+", "-"), $.operator),
            $._expression,
          ),
        ),
        prec.left(
          PREC.MUL,
          seq(
            $._expression,
            alias(choice("*", "/", "%"), $.operator),
            $._expression,
          ),
        ),
      ),

    unary_expression: ($) =>
      prec(
        PREC.UNARY,
        seq(alias(choice("-", "!"), $.operator), $._expression),
      ),

    index_expression: ($) =>
      prec(
        PREC.POSTFIX,
        seq(
          field("base", $._expression),
          "[",
          field("index", $._expression),
          "]",
        ),
      ),

    member_expression: ($) =>
      prec(
        PREC.POSTFIX,
        seq(
          field("base", $._expression),
          ".",
          field("field", choice($.identifier, $.int_literal)),
        ),
      ),

    primary_expression: ($) =>
      choice(
        $.float_literal,
        $.int_literal,
        $.string,
        $.boolean_literal,
        $.unit_literal,
        $.struct_literal,
        $.array_literal,
        $.tuple_expression,
        $.parenthesized_expression,
        $.identifier,
      ),

    unit_literal: ($) => seq("(", ")"),

    parenthesized_expression: ($) => seq("(", $._expression, ")"),

    tuple_expression: ($) =>
      seq(
        "(",
        $._expression,
        repeat1(seq(",", $._expression)),
        optional(","),
        ")",
      ),

    array_literal: ($) =>
      seq(
        "[",
        optional(
          seq($._expression, repeat(seq(",", $._expression)), optional(",")),
        ),
        "]",
      ),

    struct_literal: ($) =>
      seq(
        field("type", $.identifier),
        "{",
        optional(
          seq($.field_init, repeat(seq(",", $.field_init)), optional(",")),
        ),
        "}",
      ),

    field_init: ($) =>
      seq(
        field("name", $.identifier),
        optional(seq(":", field("value", $._expression))),
      ),

    // -------------------------------------------------------------------------
    // Lexical tokens
    // -------------------------------------------------------------------------

    boolean_literal: ($) => choice("true", "false"),

    float_literal: ($) => token(/[0-9]+\.[0-9]+/),

    int_literal: ($) => token(/[0-9]+/),

    string: ($) =>
      seq(
        '"',
        repeat(
          choice($.escape_sequence, token.immediate(prec(1, /[^"\\\n]+/))),
        ),
        token.immediate('"'),
      ),

    immediate_string: ($) =>
      seq(
        token.immediate('"'),
        repeat(
          choice($.escape_sequence, token.immediate(prec(1, /[^"\\\n]+/))),
        ),
        token.immediate('"'),
      ),

    escape_sequence: ($) => token.immediate(seq("\\", /./)),

    identifier: ($) => /[A-Za-z_][A-Za-z0-9_]*/,

    comment: ($) => token(seq("//", /[^\n]*/)),
  },
});
