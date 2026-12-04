//! Source layout over the existing lexer, preserving lexemes and line comments.

use crate::{Diagnostic, Severity, SourceLoc, Token, TokenKind, lex, parse};

/// Format valid Mapal source using four-space indentation and multiline braces.
///
/// No files are read or written. Invalid input returns the parser's diagnostics;
/// output is returned only after checking that it parses and retains every token
/// kind and lexeme. Comments and literal spellings are retained verbatim (CRLF
/// line endings become LF). Intentional line and paragraph breaks are retained.
pub fn format_source(source: &str) -> Result<String, Vec<Diagnostic>> {
    let diagnostics = parse(source).diagnostics;
    if diagnostics.iter().any(|d| d.severity == Severity::Error) {
        return Err(diagnostics);
    }

    let tokens = lex(source).tokens;
    let formatted = Formatter::new(source, &tokens).run();
    let output_tokens = lex(&formatted).tokens;
    let same_tokens = tokens.len() == output_tokens.len()
        && tokens
            .iter()
            .zip(&output_tokens)
            .all(|(a, b)| a.kind == b.kind && token_text(source, a) == token_text(&formatted, b));
    if !same_tokens
        || parse(&formatted)
            .diagnostics
            .iter()
            .any(|d| d.severity == Severity::Error)
    {
        return Err(vec![Diagnostic::error(
            "F0001",
            SourceLoc::empty_at(0),
            "formatting could not preserve this source; the original text was left unchanged",
        )]);
    }
    Ok(formatted)
}

fn token_text<'a>(source: &'a str, token: &Token) -> &'a str {
    &source[token.span.start as usize..token.span.end as usize]
}

#[derive(Clone, Copy)]
struct Frame {
    open: TokenKind,
    indent: usize,
    /// A map/fold parameter list ends at its first arrow, not at its commas.
    params: bool,
    /// A statement block — `loop { … }` or a labeled block `:name { … }`: its
    /// `}` ends the statement, so what follows starts the next one.
    statement: bool,
    /// A one-line guard's block (ADR-0053 D10): an arrow after its `}` is the
    /// guard's next arm, written on that line (`} -false-> {`).
    one_line: bool,
}

struct Formatter<'a> {
    source: &'a str,
    tokens: &'a [Token],
    out: String,
    frames: Vec<Frame>,
    line_indent: usize,
    previous: Option<TokenKind>,
    previous_unary: bool,
    /// The `:` sigil of a label (`:outer {`, `-> :outer`, ADR-0012) was just
    /// written: its identifier follows tight.
    after_sigil: bool,
    break_after: bool,
    after_params: bool,
    /// The `}` just written closed a statement block (`Frame::statement`).
    after_statement: bool,
    /// The `}` just written closed a one-line guard's block (`Frame::one_line`).
    after_one_line: bool,
    /// The token just written is a one-line guard's arrow: its `{` opens a
    /// one-line guard's block.
    one_line_arrow: bool,
    /// Inside a function's size parameter list `fn f<a, b>` (ADR-0047 D1),
    /// written tight: no space around `<` / `>`, none before the `(`.
    sizes: bool,
    /// The `>` closing a size list was just written.
    after_sizes: bool,
    /// ADR-0048 D4: the size-generic type names (`type Matrix<rows, columns>`)
    /// — their uses' size lists are written tight too, `Matrix<64, n>`.
    generic_types: Vec<&'a str>,
}

impl<'a> Formatter<'a> {
    fn new(source: &'a str, tokens: &'a [Token]) -> Self {
        Self {
            source,
            tokens,
            out: String::with_capacity(source.len()),
            frames: Vec::new(),
            line_indent: 0,
            previous: None,
            previous_unary: false,
            after_sigil: false,
            break_after: false,
            after_params: false,
            after_statement: false,
            after_one_line: false,
            one_line_arrow: false,
            sizes: false,
            after_sizes: false,
            generic_types: tokens
                .windows(3)
                .filter(|w| {
                    w[0].kind == TokenKind::KwType
                        && w[1].kind == TokenKind::Ident
                        && w[2].kind == TokenKind::Lt
                })
                .map(|w| token_text(source, &w[1]))
                .collect(),
        }
    }

    fn run(mut self) -> String {
        let mut end = 0;
        for (i, token) in self.tokens.iter().enumerate() {
            let gap = &self.source[end..token.span.start as usize];
            let source_break = gap.contains('\n');
            let has_comment = gap.contains("//");
            self.trivia(gap);
            let kind = token.kind;
            if kind == TokenKind::Eof {
                break;
            }

            let closing = matches!(
                kind,
                TokenKind::RBrace | TokenKind::RParen | TokenKind::RBracket
            );
            let frame = if closing { self.frames.pop() } else { None };
            let closes_statement = frame.as_ref().is_some_and(|f| f.statement);
            let closes_one_line = frame.as_ref().is_some_and(|f| f.one_line);
            // ADR-0053 D10: a one-line guard's arrow stays after its operand
            // (the lexer makes a guard there only on the operand's line), and
            // a chained arrow after its previous arm's `}`.
            let inline_guard = matches!(kind, TokenKind::Guard(_))
                && (self.previous.is_some_and(TokenKind::ends_operand)
                    || (self.previous == Some(TokenKind::RBrace) && self.after_one_line));
            // Only a guard's or a map/fold's `}` continues its chain; after a
            // statement block's, `-> :outer;` or `-1 -> x;` is a new statement.
            // The arrow back after a `}` is a step of its own (drift-map
            // D8.4: it carries no value, so nothing chains it onto a guard).
            let arrow_back = kind == TokenKind::Arrow
                && self.previous == Some(TokenKind::RBrace)
                && match self.tokens.get(i + 1).map(|t| t.kind) {
                    Some(TokenKind::KwLoop) => true,
                    Some(TokenKind::Colon) => {
                        self.tokens.get(i + 2).map(|t| t.kind) == Some(TokenKind::Ident)
                    }
                    _ => false,
                };
            let mandatory = self.break_after
                || arrow_back
                || kind == TokenKind::RBrace
                || (matches!(kind, TokenKind::Guard(_)) && !inline_guard)
                || (self.previous == Some(TokenKind::RBrace)
                    && !inline_guard
                    && (self.after_statement || !continues_after_brace(kind)));
            if mandatory {
                self.newline();
            }
            if self.frames.is_empty()
                && matches!(kind, TokenKind::KwFn | TokenKind::KwType)
                && self.previous.is_some()
                && !has_comment
            {
                self.blank_line();
            }

            let indent = if let Some(frame) = frame {
                frame.indent
            } else {
                let base = self.body_indent();
                // A manually wrapped expression/chain is one level deeper than
                // its containing block, regardless of how many times it wraps.
                let continuation = source_break
                    && !mandatory
                    && !self.after_params
                    && self
                        .frames
                        .last()
                        .is_some_and(|f| f.open == TokenKind::LBrace)
                    && !matches!(self.previous, None | Some(TokenKind::LBrace));
                base + usize::from(continuation)
            };
            // `fn name <` / `type Name <`: the `<` opens the generic list;
            // `Name <` of a size-generic type opens its sizes; `-> name <` a
            // stage's explicit arguments (ADR-0051 D2: `to<bf16>`).
            let opens_sizes = kind == TokenKind::Lt
                && i >= 2
                && self.tokens[i - 1].kind == TokenKind::Ident
                && (matches!(self.tokens[i - 2].kind, TokenKind::KwFn | TokenKind::KwType)
                    || self
                        .generic_types
                        .contains(&token_text(self.source, &self.tokens[i - 1]))
                    || (self.tokens[i - 2].kind == TokenKind::Arrow
                        && stage_args_close(self.tokens, i)));
            let sigil = label_sigil(self.tokens, i);
            let tight = opens_sizes
                || self.after_sigil
                || (self.after_sizes && kind == TokenKind::LParen)
                || (self.sizes && kind == TokenKind::Gt)
                || (self.sizes && self.previous == Some(TokenKind::Lt));
            // A jump's sigil is a stage after its arrow: `-> :outer`.
            let jump_sigil = sigil && self.previous == Some(TokenKind::Arrow);
            if jump_sigil || !tight && self.needs_space(kind) {
                self.space();
            }
            self.write(token_text(self.source, token), indent);
            self.after_sizes = self.sizes && kind == TokenKind::Gt;
            if opens_sizes {
                self.sizes = true;
            } else if self.after_sizes {
                self.sizes = false;
            }

            self.break_after = false;
            self.after_params = false;
            match kind {
                TokenKind::LBrace | TokenKind::LParen | TokenKind::LBracket => {
                    self.frames.push(Frame {
                        open: kind,
                        indent: self.line_indent,
                        params: kind == TokenKind::LBrace
                            && opens_map_fold(self.source, self.tokens, i),
                        statement: kind == TokenKind::LBrace
                            && opens_statement_block(self.source, self.tokens, i),
                        one_line: kind == TokenKind::LBrace && self.one_line_arrow,
                    });
                    self.break_after = kind == TokenKind::LBrace;
                }
                TokenKind::Arrow => {
                    if let Some(frame) = self.frames.last_mut()
                        && frame.params
                    {
                        frame.params = false;
                        self.after_params = true;
                    }
                }
                TokenKind::Semi => {
                    self.break_after = self
                        .frames
                        .last()
                        .is_some_and(|f| f.open == TokenKind::LBrace);
                }
                TokenKind::Comma => {
                    self.break_after = !self.sizes
                        && self
                            .frames
                            .last()
                            .is_some_and(|f| f.open == TokenKind::LBrace && !f.params);
                }
                _ => {}
            }
            self.after_sigil = sigil;
            self.previous_unary = matches!(kind, TokenKind::Bang)
                || (kind == TokenKind::Minus
                    && (self.after_statement || !self.previous.is_some_and(ends_expression)));
            self.after_statement = closes_statement;
            self.after_one_line = closes_one_line;
            self.one_line_arrow = inline_guard;
            self.previous = Some(kind);
            end = token.span.end as usize;
        }
        while self.out.ends_with('\n') {
            self.out.pop();
        }
        if !self.out.is_empty() {
            self.out.push('\n');
        }
        self.out
    }

    fn body_indent(&self) -> usize {
        self.frames.last().map_or(0, |f| f.indent + 1)
    }

    fn line_start(&self) -> bool {
        self.out.is_empty() || self.out.ends_with('\n')
    }

    fn write(&mut self, text: &str, indent: usize) {
        if self.line_start() {
            self.line_indent = indent;
            for _ in 0..indent {
                self.out.push_str("    ");
            }
        }
        self.out.push_str(text);
    }

    fn space(&mut self) {
        if !self.line_start() && !self.out.ends_with(' ') {
            self.out.push(' ');
        }
    }

    fn newline(&mut self) {
        if !self.line_start() {
            self.out.push('\n');
        }
    }

    fn blank_line(&mut self) {
        self.newline();
        if !self.out.is_empty() && !self.out.ends_with("\n\n") {
            self.out.push('\n');
        }
    }

    /// Gaps contain only whitespace and `//` comments after parsing succeeds.
    /// Write trailing comments before deferred statement/delimiter breaks.
    fn trivia(&mut self, mut gap: &str) {
        loop {
            let whitespace = gap.len() - gap.trim_start_matches([' ', '\t', '\r', '\n']).len();
            let lines = gap[..whitespace].bytes().filter(|&b| b == b'\n').count();
            if lines >= 2 {
                self.blank_line();
            } else if lines == 1 {
                self.newline();
            }
            gap = &gap[whitespace..];
            if gap.is_empty() {
                break;
            }
            debug_assert!(gap.starts_with("//"));
            let end = gap.find('\n').unwrap_or(gap.len());
            let comment = gap[..end].strip_suffix('\r').unwrap_or(&gap[..end]);
            self.space();
            self.write(comment, self.body_indent());
            gap = &gap[end..];
            // Also terminate a comment at EOF: it must never eat a later token.
            self.newline();
        }
    }

    fn needs_space(&self, next: TokenKind) -> bool {
        use TokenKind::*;
        let Some(previous) = self.previous else {
            return false;
        };
        if self.line_start() {
            return false;
        }
        if next == Dot {
            // `x.0 .1` must not become `x.0.1` (the lexer would read 0.1).
            return previous == Int;
        }
        if matches!(next, RParen | RBracket | Comma | Semi | Colon)
            || matches!(previous, LParen | LBracket | Dot)
            || self.previous_unary
        {
            return false;
        }
        if next == LParen && previous == Ident {
            return false;
        }
        if next == LBracket && ends_expression(previous) {
            return false;
        }
        true
    }
}

/// Whether the `:` at `i` is a label's sigil (ADR-0012): a labeled block
/// `:name {` (or `:name: compute {`) where a statement starts, or a jump
/// `-> :name`.
fn label_sigil(tokens: &[Token], i: usize) -> bool {
    use TokenKind::*;
    let kind = |k: usize| tokens.get(k).map(|t| t.kind);
    if kind(i) != Some(Colon) || kind(i + 1) != Some(Ident) {
        return false;
    }
    let previous = i.checked_sub(1).and_then(kind);
    previous == Some(Arrow)
        || (matches!(previous, None | Some(LBrace | Semi | RBrace))
            && matches!(kind(i + 2), Some(LBrace | Colon)))
}

/// Whether the `{` at `open` opens a statement block: a keyword `loop {` or a
/// labeled block `:name {` (ADR-0012), either with its compute type
/// (`loop: f32 {`, `:acc: bf16 | f32 {`, ADR-0041 D2).
fn opens_statement_block(source: &str, tokens: &[Token], open: usize) -> bool {
    use TokenKind::*;
    let head = |k: usize| {
        tokens[k].kind == KwLoop
            || (tokens[k].kind == Ident && k >= 1 && label_sigil(tokens, k - 1))
    };
    if open == 0 {
        return false;
    }
    if head(open - 1) {
        return true;
    }
    // A compute type `: f32 | tf32` between the head and its brace.
    let mut i = open;
    while i > 0 {
        i -= 1;
        match (tokens[i].kind, token_text(source, &tokens[i])) {
            (Ident, _) | (Error, "|") => {}
            (Colon, _) => return i > 0 && head(i - 1),
            _ => return false,
        }
    }
    false
}

/// Whether the `<` at `open` (after `-> name`) opens a stage's explicit
/// argument list (ADR-0051 D2): a `>` closes it, over size-expression tokens
/// only, where the stage ends — the parser's own rule.
fn stage_args_close(tokens: &[Token], open: usize) -> bool {
    use TokenKind::*;
    let mut i = open + 1;
    while let Some(t) = tokens.get(i) {
        match t.kind {
            Ident | Int | Plus | Minus | Star | LParen | RParen | Comma => i += 1,
            Gt => {
                return tokens.get(i + 1).is_some_and(|n| {
                    matches!(
                        n.kind,
                        Arrow | Semi | RBrace | RParen | RBracket | Comma | Eof
                    )
                });
            }
            _ => return false,
        }
    }
    false
}

/// Only map/fold braces introduce parameters. Inspect the immediate opener,
/// allowing its optional `: f32 | tf32` annotation (or `bf16`, `f16`); do not infer parameters
/// from a body's first chain, which can equally begin with an identifier.
fn opens_map_fold(source: &str, tokens: &[Token], open: usize) -> bool {
    let is_op = |kind| matches!(kind, TokenKind::KwMap | TokenKind::KwFold);
    if open > 0 && is_op(tokens[open - 1].kind) {
        return true;
    }
    let mut i = open;
    while i > 0 {
        i -= 1;
        match (tokens[i].kind, token_text(source, &tokens[i])) {
            (TokenKind::Ident, "f32" | "tf32" | "bf16" | "f16") | (TokenKind::Error, "|") => {}
            (TokenKind::Colon, _) => return i > 0 && is_op(tokens[i - 1].kind),
            _ => return false,
        }
    }
    false
}

fn ends_expression(kind: TokenKind) -> bool {
    use TokenKind::*;
    matches!(
        kind,
        Ident | Int | Float | Str | KwTrue | KwFalse | RParen | RBracket | RBrace
    )
}

fn continues_after_brace(kind: TokenKind) -> bool {
    use TokenKind::*;
    matches!(
        kind,
        Arrow | Comma | Semi | RParen | RBracket | Dot | LBracket
    ) || matches!(
        kind,
        Plus | Minus
            | Star
            | Slash
            | Percent
            | EqEq
            | BangEq
            | Lt
            | Gt
            | Le
            | Ge
            | AmpAmp
            | PipePipe
    )
}
