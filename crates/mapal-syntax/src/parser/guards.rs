//! Parser methods for guard arms (DESIGN section 14.3).

use super::*;

impl<'a> Parser<'a> {
    // ======================================================================
    // §14.3 — guard arms
    // ======================================================================

    /// `guard-arm := GUARD arm-payload | spaced-arm | pattern-arm`.
    pub(super) fn parse_guard_arm(&mut self) -> GuardArm {
        let start = self.cur_span().start;
        let (discr, discr_span) = self.parse_guard_discr();
        let payload = self.parse_arm_payload();
        let payload_span = match &payload {
            ArmPayload::Chain(c) => c.span,
            ArmPayload::Block(b) => b.span,
        };
        let span = self.node_span_covering(start, payload_span);
        GuardArm {
            discr,
            discr_span,
            payload,
            span,
        }
    }

    /// Parse the discriminant portion of a guard arm, returning its kind and the
    /// span covering the discriminant lexeme(s) up to and including the `->`.
    pub(super) fn parse_guard_discr(&mut self) -> (GuardDiscr, SourceLoc) {
        if let TokenKind::Guard(gk) = self.kind() {
            let span = self.bump().span;
            return (guard_discr_of(gk, span), span);
        }
        // Spaced bool/default arm (rule 1) → P0005, recovered as the meant arm.
        if self.at(TokenKind::Minus) && self.is_spaced_bool_or_default_arm() {
            let start = self.cur_span().start;
            self.bump(); // `-`
            let disc = match self.kind() {
                TokenKind::KwTrue => {
                    self.bump();
                    GuardDiscr::True
                }
                TokenKind::KwFalse => {
                    self.bump();
                    GuardDiscr::False
                }
                TokenKind::Str => GuardDiscr::Str(self.bump().span),
                _ => {
                    // Ident `_`.
                    self.bump();
                    GuardDiscr::Default
                }
            };
            let arrow = self.eat(TokenKind::Arrow).unwrap_or_else(|| self.here());
            let span = self.span(start, arrow.end);
            // Fix: remove interior whitespace (write `-true->`).
            let lexeme = self.canonical_arm_lexeme(disc);
            self.diag_fix(
                "P0005",
                span,
                "guard arrows are written without interior spaces",
                SuggestedFix {
                    span,
                    replacement: lexeme,
                    label: "remove the spaces inside the guard arrow",
                },
            );
            return (disc, span);
        }
        // Pattern arm (rule 2) → P0106; OutOfCore discr, payload parsed.
        if self.at(TokenKind::Minus) && self.is_pattern_arm() {
            let start = self.cur_span().start;
            self.bump(); // `-`
            // Skip head + optional balanced group up to the `->`.
            if self.at(TokenKind::Ident) {
                self.bump();
            }
            if self.at(TokenKind::LParen) {
                self.skip_balanced(TokenKind::LParen, TokenKind::RParen);
            } else if self.at(TokenKind::LBracket) {
                self.skip_balanced(TokenKind::LBracket, TokenKind::RBracket);
            }
            let arrow = self.eat(TokenKind::Arrow).unwrap_or_else(|| self.here());
            let span = self.span(start, arrow.end);
            self.diag(
                "P0106",
                span,
                "pattern guard arms (`-Some(x)->`, `-[h, ...t]->`) are out of Mapal-Core \
                 (HANDOFF §4); planned for Core+1 coproducts",
            );
            return (GuardDiscr::OutOfCore, span);
        }
        // Should not be reached (classify_block_item gates this), but stay total.
        let span = self.cur_span();
        (GuardDiscr::OutOfCore, span)
    }

    /// Build the canonical no-space guard lexeme for a spaced-arm fix.
    pub(super) fn canonical_arm_lexeme(&self, disc: GuardDiscr) -> String {
        match disc {
            GuardDiscr::True => "-true->".to_string(),
            GuardDiscr::False => "-false->".to_string(),
            GuardDiscr::Default => "-_->".to_string(),
            // The literal's own spelling, escapes kept.
            GuardDiscr::Str(lit) => format!("-{}->", self.text(lit)),
            // Invariant: P0005 (the only caller) fires solely for the spaced
            // bool/default/string arms, so `disc` is never Int/OutOfCore here;
            // those discriminants never reach this fix builder.
            GuardDiscr::Int(_) | GuardDiscr::OutOfCore => {
                unreachable!("canonical_arm_lexeme only builds the P0005 bool/default fix")
            }
        }
    }

    /// `arm-payload := chain (';' per statement rule) | block`.
    pub(super) fn parse_arm_payload(&mut self) -> ArmPayload {
        // A plain payload block (`-true-> { … }`) is NOT classified (§14.4).
        if self.at(TokenKind::LBrace) {
            let block = self.parse_payload_block();
            ArmPayload::Block(block)
        } else {
            // A chain payload (incl. bare expr `-true-> x;` and headless
            // `-false-> -> ret;`). A one-line guard is never its stage (P0016).
            let start = self.cur_span().start;
            let arm_chain = std::mem::replace(&mut self.in_arm_chain, true);
            let chain = self.parse_chain();
            self.in_arm_chain = arm_chain;
            // Termination: consume `;` if present; a `}` ends the enclosing block.
            self.eat(TokenKind::Semi);
            let _ = start;
            ArmPayload::Chain(chain)
        }
    }

    /// A plain payload block: statements + tail, NOT classified (§14.4).
    pub(super) fn parse_payload_block(&mut self) -> Block {
        let block = self.parse_payload_block_body();
        // A trailing `;` after the payload block is legal (statement form).
        self.eat(TokenKind::Semi);
        block
    }

    /// Whether the cursor is at a one-line guard's arrow (ADR-0053 D10): a
    /// guard token right after an operand. The lexer makes one there only
    /// through its one-line gate (same line, `{` next), so the statement
    /// arms' reading never meets this.
    pub(super) fn at_one_line_guard(&self) -> bool {
        matches!(self.kind(), TokenKind::Guard(_))
            && self.pos > 0
            && self.tokens[self.pos - 1].kind.ends_operand()
    }

    /// A one-line guard `e -D-> { … }` and the arrows chained after its `}`
    /// on that `}`'s line (`c -true-> { … } -false-> { … }`, ADR-0053 D3, Q3
    /// (b)): one guard stage whose arms are the arrows, in order — the block
    /// form `e -> { -D-> { … } … }` whose unnamed cases do nothing. No new
    /// node: the stage's arrow is its first arm's guard lexeme
    /// ([`Stage::is_one_line_guard`]). It never gives a value (lowering's
    /// L1411); inside a guard arm's chain it is P0016.
    pub(super) fn parse_one_line_guard(&mut self) -> Stage {
        let arrow_span = self.cur_span();
        let start = arrow_span.start;
        if self.in_arm_chain {
            self.diag(
                "P0016",
                arrow_span,
                "a one-line guard cannot be a stage of a guard arm's chain: put this arm in a \
                 block — `-true-> { s -3-> { … } }`",
            );
        }
        let mut arms = Vec::new();
        loop {
            let arm_start = self.cur_span().start;
            let (discr, discr_span) = self.parse_guard_discr();
            self.stray_hint = Some(
                "a one-line guard's block holds statements: for several cases write \
                 `s -> { -3-> { … } -_-> { … } }`, or chain the arrows on the `}`'s line",
            );
            let block = self.parse_payload_block_body();
            self.stray_hint = None;
            let span = self.node_span_covering(arm_start, block.span);
            arms.push(GuardArm {
                discr,
                discr_span,
                payload: ArmPayload::Block(block),
                span,
            });
            let close = self.pos - 1;
            if self.tokens[close].kind != TokenKind::RBrace {
                break;
            }
            self.one_line_close = Some(close);
            let chained = matches!(self.kind(), TokenKind::Guard(_))
                && !self
                    .text(SourceLoc::new(
                        self.tokens[close].span.end,
                        self.cur_span().start,
                    ))
                    .contains('\n');
            if !chained {
                break;
            }
        }
        let mut span = self.node_span(start);
        if let Some(last) = arms.last() {
            span = SourceLoc::new(span.start.min(last.span.start), span.end.max(last.span.end));
        }
        Stage {
            arrow_span,
            kind: StageKind::Guard(arms),
            span,
        }
    }

    /// The P0004 hint for a stray guard arrow right after a `}` (ADR-0053
    /// D10): after a one-line guard's block on a later line, chained arms
    /// follow the `}` on its line; after any other `}` on the same line, the
    /// guarded value is bound first.
    pub(super) fn stray_after_brace_hint(&self) -> Option<&'static str> {
        let close = self.pos.checked_sub(1)?;
        if self.tokens[close].kind != TokenKind::RBrace {
            return None;
        }
        if self.one_line_close == Some(close) {
            return Some(
                "a one-line guard's next arm follows its `}` on the same line: \
                 `} -4-> { … }`",
            );
        }
        let gap = SourceLoc::new(self.tokens[close].span.end, self.cur_span().start);
        (!self.text(gap).contains('\n')).then_some(
            "a one-line guard reads a value, not a block: bind it first — \
             `… -> m; m -3-> { … }`",
        )
    }

    /// The braces and body of a payload block, without its optional `;`.
    fn parse_payload_block_body(&mut self) -> Block {
        let start = self.cur_span().start;
        if !self.enter() {
            self.skip_balanced(TokenKind::LBrace, TokenKind::RBrace);
            self.leave();
            return self.empty_block();
        }
        self.bump(); // `{`
        // An arm-payload block is NOT classified (§14.4): it holds statements and
        // a tail, never guard arms — a leading guard here is stray (P0004).
        let (items, tail) = self.parse_block_body(false);
        if self.eat(TokenKind::RBrace).is_none() {
            self.diag("P0002", self.span(start, start + 1), "unclosed `{`");
        }
        self.leave();
        let span = self.block_span(start, &items, &tail);
        Block {
            items,
            tail,
            span,
            compute: None,
        }
    }

    /// Whether tokens `from..to` hold a string arm whose literal does not close
    /// on its line (`-"a-> 1;`): no guard lexeme forms, so the lexer reads `-`
    /// and an unterminated string (L0002 at the literal) where an arm starts
    /// (after `{`, `;` or `}`, the `-` touching the quote). The block then
    /// holds no arm; its L0002 names the cause, not the block-stage fallback.
    pub(super) fn broken_string_arm(&self, from: usize, to: usize) -> bool {
        let to = to.min(self.tokens.len());
        self.tokens[from.min(to)..to].windows(3).any(|w| {
            matches!(
                w[0].kind,
                TokenKind::LBrace | TokenKind::Semi | TokenKind::RBrace
            ) && w[1].kind == TokenKind::Minus
                && w[2].kind == TokenKind::Str
                && w[1].span.end == w[2].span.start
                && self
                    .diagnostics
                    .iter()
                    .any(|d| d.code.0 == "L0002" && d.span == w[2].span)
        })
    }

    /// Whether the block opening at token `first` is the stage a stray guard
    /// arrow's recovery reads (`-4-> { … }` on the line after a one-line
    /// guard's `}`): its P0004 names the cause, so no P0115 follows.
    pub(super) fn after_stray_arrow(&self, first: usize) -> bool {
        first
            .checked_sub(1)
            .and_then(|i| self.tokens.get(i))
            .is_some_and(|t| {
                matches!(t.kind, TokenKind::Guard(_))
                    && self
                        .diagnostics
                        .iter()
                        .any(|d| d.code.0 == "P0004" && d.span == t.span)
            })
    }
}
