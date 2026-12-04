#!/usr/bin/env python3
"""A port of the Mapal lexer (crates/mapal-syntax/src/lexer.rs): token kinds and boundaries only.

Used by docs/tools/highlight_mapal.py, which classifies the tokens as the editors do and checks the
port token by token against editors/test/fixture.tokens.tsv (`highlight_mapal.py --test`).
Offsets are Python string indices (code points); every decision the lexer makes is on ASCII.
Python 3.9+, standard library only.
"""

from __future__ import annotations


SINGLE = {
    "+": "plus", "*": "star", "/": "slash", "%": "percent", "(": "lparen", ")": "rparen",
    "{": "lbrace", "}": "rbrace", "[": "lbracket", "]": "rbracket", ",": "comma", ":": "colon",
    ";": "semi", "?": "question", "@": "at",
}
KNOWN = set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_0123456789\"-<>=!&|.+*/%(){}[],:;?@ \t\r\n")
OPERATORS = {"plus", "minus", "star", "slash", "percent", "eqeq", "bangeq", "lt", "gt", "le", "ge",
             "ampamp", "pipepipe", "bang"}


def is_digit(c: str) -> bool:
    return "0" <= c <= "9"


def is_word(c: str) -> bool:
    return c.isascii() and (c.isalnum() or c == "_")


class Tok:
    __slots__ = ("kind", "start", "end", "guard")

    def __init__(self, kind: str, start: int, end: int, guard: str | None = None):
        self.kind, self.start, self.end, self.guard = kind, start, end, guard


def lex(src: str, keywords: set[str]) -> tuple[list[Tok], list[tuple[int, int]]]:
    """Tokens (no Eof) and line comments `(start, end)` -- trivia to the lexer."""
    toks: list[Tok] = []
    comments: list[tuple[int, int]] = []
    n = len(src)
    i = 0

    def at(k: int) -> str:
        return src[k] if k < n else ""

    def push(kind: str, s: int, e: int, guard: str | None = None) -> None:
        toks.append(Tok(kind, s, e, guard))

    while i < n:
        c = src[i]
        if c in " \t\r\n":
            i += 1
            continue
        if c == "/" and at(i + 1) == "/":
            j = src.find("\n", i)
            j = n if j < 0 else j
            comments.append((i, j))
            i = j
            continue
        if c == "/" and at(i + 1) == "*":
            # Not Mapal syntax (L0007); skipped as trivia -- no class of its own.
            j = src.find("*/", i + 2)
            i = n if j < 0 else j + 2
            continue
        if c.isascii() and (c.isalpha() or c == "_"):
            j = i + 1
            while j < n and is_word(src[j]):
                j += 1
            push("kw" if src[i:j] in keywords else "ident", i, j)
            i = j
        elif is_digit(c):
            j = i
            while j < n and is_digit(src[j]):
                j += 1
            if at(j) == "." and is_digit(at(j + 1)):
                j += 1
                while j < n and is_digit(src[j]):
                    j += 1
                push("float", i, j)
            else:
                push("int", i, j)
            i = j
        elif c == '"':
            j = i + 1
            while j < n:
                ch = src[j]
                if ch == "\n":
                    break
                if ch == '"':
                    j += 1
                    break
                if ch == "\\":
                    if j + 1 >= n or src[j + 1] == "\n":
                        j += 1
                        break
                    j += 2
                    continue
                j += 1
            push("str", i, j)
            i = j
        elif c == "-":
            # `-D->` with no space inside: an arm's arrow where a statement starts (ADR-0010), or a
            # one-line guard's after an operand -- spaces or tabs before it, its `{` on the line
            # (ADR-0053 D10). `D`: digits, `_`, `true`, `false` or a string literal (ADR-0052).
            guard = None
            last = toks[-1] if toks else None
            gap = src[last.end:i] if last else ""
            one_arm = (last is not None and (last.kind in ("rparen", "rbracket", "ident", "int", "float", "str")
                                             or (last.kind == "kw" and src[last.start:last.end] in ("true", "false")))
                       and gap != "" and all(ch in " \t" for ch in gap))
            if last is None or last.kind in ("lbrace", "semi", "rbrace") or one_arm:
                k = i + 1
                if is_digit(at(k)):
                    while is_digit(at(k)):
                        k += 1
                    guard = "int"
                elif at(k) == '"':
                    j = k + 1
                    while j < n and src[j] not in '"\n':
                        j += 2 if src[j] == "\\" and j + 1 < n and src[j + 1] != "\n" else 1
                    if j < n and src[j] == '"':
                        guard, k = "str", j + 1
                elif at(k) == "_" and at(k + 1) == "-":
                    guard, k = "default", k + 1
                elif src.startswith("true", k) and at(k + 4) == "-":
                    guard, k = "true", k + 4
                elif src.startswith("false", k) and at(k + 5) == "-":
                    guard, k = "false", k + 5
                if guard and not (at(k) == "-" and at(k + 1) == ">"):
                    guard = None
                if guard and one_arm and src[k + 2:].lstrip(" \t")[:1] != "{":
                    guard = None  # a one-line guard's block opens on its line; else `a -1-> b` stays minus
            if guard:
                push("guard", i, k + 2, guard)
                i = k + 2
            elif at(i + 1) == ">":
                push("arrow", i, i + 2)
                i += 2
            else:
                push("minus", i, i + 1)
                i += 1
        elif c == "<":
            kind = {"-": "backarrow", "=": "le"}.get(at(i + 1), "lt")
            w = 1 if kind == "lt" else 2
            push(kind, i, i + w)
            i += w
        elif c == ">":
            kind = "ge" if at(i + 1) == "=" else "gt"
            w = 2 if kind == "ge" else 1
            push(kind, i, i + w)
            i += w
        elif c in "=!&|":
            pair = {"=": "eqeq", "!": "bangeq", "&": "ampamp", "|": "pipepipe"}[c]
            second = "&" if c == "&" else "|" if c == "|" else "="
            if at(i + 1) == second:
                push(pair, i, i + 2)
                i += 2
            else:
                push("bang" if c == "!" else "error", i, i + 1)
                i += 1
        elif c == ".":
            w = 3 if src.startswith("...", i) else 1
            push("dotdotdot" if w == 3 else "dot", i, i + w)
            i += w
        elif c in SINGLE:
            push(SINGLE[c], i, i + 1)
            i += 1
        else:
            j = i + 1
            while j < n and src[j] not in KNOWN:
                j += 1
            push("error", i, j)
            i = j
    return toks, comments
