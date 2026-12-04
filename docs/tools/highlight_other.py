#!/usr/bin/env python3
"""Highlight the guide's non-Mapal code (C, Python, JavaScript, Rust, shell) with the Mapal blocks' colours.

The snippets are tiny, so a small tokenizer per language is enough: comments, strings (with their escapes),
numbers, keywords, type names, function names (a name followed by `(`, or after `def` / `fn` / `function`),
operators and punctuation. Each class is one of the Mapal highlighter's (`mp-…`, colours and their WCAG AA
contrast on the code surface come from docs/tools/highlight_mapal.py), so both kinds of code read alike in both
themes. Nothing runs in the reader's browser: the spans are written into the page.

A region in a page; the language is marked in the marker, and the plain text stays recoverable (tags stripped,
entities decoded), so a region is regenerated from what it already shows, or from a file with `src=`:

    <!-- code:hl begin lang=c --><pre class="known"><code>...</code></pre><!-- code:hl end -->
    <!-- code:hl begin lang=shell class=shell --><pre class="shell"><code>...</code></pre><!-- code:hl end -->
    <!-- code:hl begin lang=python src=docs/guide/programs/make_temps.py title="..." id=NAME -->...<!-- code:hl end -->

Usage: highlight_other.py LANG FILE   print FILE highlighted (an HTML fragment)
"""

from __future__ import annotations

import html
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GITHUB_BLOB = "https://github.com/LessComplexity/mapal/blob/main/"

C_KEYWORDS = "if else switch case default return while do for break continue goto sizeof struct const static"
C_TYPES = "int float double char void long short unsigned signed bool size_t"
LANGS = {
    "c": dict(line="//", block=("/*", "*/"), quotes="\"'", keywords=C_KEYWORDS, types=C_TYPES, builtins="printf"),
    "python": dict(line="#", quotes="\"'", keywords="import from as with def return if elif else for while in "
                   "not and or is lambda class pass break continue None True False",
                   types="int float str bytes list dict tuple bool", builtins="print open len range"),
    "javascript": dict(line="//", block=("/*", "*/"), quotes="\"'`", keywords="const let var function return if "
                       "else for while do switch case default break continue new of in true false null undefined",
                       types="", builtins="console"),
    "rust": dict(line="//", block=("/*", "*/"), quotes="\"", keywords="fn let mut const if else match for while "
                 "loop return use pub struct impl where in as", types="i32 i64 u8 usize f32 f64 bool str String Vec",
                 builtins="println"),
    "shell": dict(line="#", quotes="\"'", keywords="export cd if then fi for do done", types="", builtins=""),
}
DECLARES = {"def", "fn", "function"}
OPERATORS = set("=<>!+-*/%&|^~?:")
PUNCT = set("(){}[],;.")


def span(cls: str | None, text: str) -> str:
    t = html.escape(text, quote=False)
    return f'<span class="mp-{cls}">{t}</span>' if cls else t


def string_html(s: str) -> str:
    """A string literal with its backslash escapes (and a shell string's `$NAME`s) marked inside it."""
    parts = re.split(r"(\\.|\$\w+)", s)
    inner = "".join(span("escape" if p.startswith("\\") else "global", p) if re.fullmatch(r"\\.|\$\w+", p)
                    else html.escape(p, quote=False) for p in parts if p)
    return f'<span class="mp-string">{inner}</span>'


def highlight(lang: str, src: str) -> str:
    """The source as HTML spans; the text, tags stripped and entities decoded, is `src` exactly."""
    spec = LANGS[lang]
    keywords, types, builtins = (set(spec[k].split()) for k in ("keywords", "types", "builtins"))
    out: list[str] = []
    i, n, prev_word, line_start = 0, len(src), "", True
    while i < n:
        c = src[i]
        if c == "\n":
            out.append(c)
            i, line_start = i + 1, True
            continue
        if c in " \t":
            j = i
            while j < n and src[j] in " \t":
                j += 1
            out.append(src[i:j])
            i = j
            continue
        if src.startswith(spec["line"], i) and (lang != "shell" or i == 0 or src[i - 1] in " \t\n"):
            j = src.find("\n", i)
            j = n if j < 0 else j
            out.append(span("comment", src[i:j]))
            i = j
            continue
        if "block" in spec and src.startswith(spec["block"][0], i):
            j = src.find(spec["block"][1], i + 2)
            j = n if j < 0 else j + 2
            out.append(span("comment", src[i:j]))
            i = j
            continue
        if c in spec["quotes"]:
            j = i + 1
            while j < n and src[j] != c:
                j += 2 if src[j] == "\\" else 1
            j = min(j + 1, n)
            out.append(string_html(src[i:j]))
            i, line_start = j, False
            continue
        if c.isdigit() or (c == "." and i + 1 < n and src[i + 1].isdigit()):
            m = re.match(r"0[xX][0-9a-fA-F_]+|\d[\d_]*(\.\d+)?([eE][+-]?\d+)?[a-zA-Z]*|\.\d+", src[i:])
            out.append(span("number", m.group(0)))
            i, line_start = i + len(m.group(0)), False
            continue
        if lang == "shell" and c == "$":
            m = re.match(r"\$\w+", src[i:]) or re.match(r"\$", src[i:])
            out.append(span("global", m.group(0)))
            i += len(m.group(0))
            continue
        if lang == "shell":  # a word: the command at a line's start, a `-flag`, a keyword, or plain text
            word = re.match(r"[^\s\"'#$]+", src[i:]).group(0)
            cls = ("keyword" if word in keywords else "function" if line_start else
                   "parameter" if word.startswith("-") else None)
            out.append(span(cls, word))
            i, line_start = i + len(word), False
            continue
        if c.isalpha() or c == "_":
            m = re.match(r"[A-Za-z_][\w]*", src[i:])
            word = m.group(0)
            rest = src[i + len(word):].lstrip(" \t")
            if word in keywords:
                cls = "keyword"
            elif word in types:
                cls = "type"
            elif prev_word in DECLARES:
                cls = "function-declaration"
            elif word in builtins:
                cls = "builtin"
            elif lang == "shell" and line_start:
                cls = "function"
            elif rest.startswith("("):
                cls = "function"
            else:
                cls = None
            out.append(span(cls, word))
            prev_word = word
            i, line_start = i + len(word), False
            continue
        if c in OPERATORS:
            j = i
            while j < n and src[j] in OPERATORS:
                j += 1
            out.append(span("operator", src[i:j]))
            i, line_start = j, False
            continue
        out.append(span("punctuation" if c in PUNCT else None, c))
        i, line_start = i + 1, False
    return "".join(out)


REGION = re.compile(r"<!-- code:hl begin (?P<attrs>.*?) -->(?P<body>.*?)<!-- code:hl end -->", re.S)
ATTR = re.compile(r'(\w+)=(?:"([^"]*)"|(\S+))')
CODE = re.compile(r"<code[^>]*>(?P<code>.*?)</code>", re.S)


def plain(fragment: str) -> str:
    return html.unescape(re.sub(r"<[^>]*>", "", fragment))


def render(a: dict, body: str) -> str:
    lang = a["lang"]
    if lang not in LANGS:
        raise SystemExit(f"code:hl: unknown lang={lang} (one of {', '.join(LANGS)})")
    if "src" not in a:
        m = CODE.search(body)
        if not m:
            raise SystemExit(f"code:hl lang={lang}: no <code> to regenerate from")
        cls = a.get("class", "known")  # `known`: a language the reader may know beside Mapal; `shell`: a command
        return f'<pre class="{cls}" data-lang="{lang}"><code>{highlight(lang, plain(m.group("code")))}</code></pre>'
    path, rid = a["src"], a.get("id", Path(a["src"]).stem)
    text = (ROOT / path).read_text(encoding="utf-8")
    shown = text[:-1] if text.endswith("\n") else text
    eol = ' data-eol="1"' if text.endswith("\n") else ""
    href = html.escape(GITHUB_BLOB + path)
    return (f'<figure class="hl-demo" id="{rid}"><pre class="known" data-lang="{lang}" id="{rid}-src"><code>'
            f'{highlight(lang, shown)}</code></pre><figcaption><span>{html.escape(a.get("title", "The whole file"))} — '
            f'<a href="{href}"><code>{html.escape(path)}</code></a>, {shown.count(chr(10)) + 1} lines</span>'
            f'<button type="button" class="hl-copy" data-copy="{rid}-src"{eol}>Copy</button></figcaption></figure>')


def regenerate(page: str) -> tuple[str, list[str]]:
    """The page with every code:hl region rebuilt; a label per region that changed."""
    changed: list[str] = []

    def one(m: re.Match) -> str:
        a = {k: v1 if v1 else v2 for k, v1, v2 in ATTR.findall(m.group("attrs"))}
        body = render(a, m.group("body"))
        if body != m.group("body"):
            changed.append(a.get("id", f"{a['lang']} snippet"))
        return f"<!-- code:hl begin {m.group('attrs')} -->{body}<!-- code:hl end -->"

    return REGION.sub(one, page), changed


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    print(highlight(sys.argv[1], Path(sys.argv[2]).read_text(encoding="utf-8")))
