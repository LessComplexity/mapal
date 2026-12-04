"""The guide's site shell: the chapter list, and the parts of every page that are not its content.

Each page keeps only its own text between `<!-- guide:content begin -->` and `<!-- guide:content end -->`;
docs/tools/guide.py rebuilds everything around it from CHAPTERS: the head, the header, the chapter list with the
current one marked, "Chapter n of N", the previous / next links. Adding or reordering a chapter is one edit to
CHAPTERS (a page that does not exist yet is created with an empty content region).
"""

from __future__ import annotations

import html
import re
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1]
GUIDE = DOCS / "guide"
HOME = DOCS / "index.html"
GITHUB = "https://github.com/LessComplexity/mapal"

# (file stem in docs/guide/, title, one line for the page's description)
CHAPTERS = [
    ("index", "Introduction", "What Mapal is, and how this guide is organised."),
    ("install", "Install and run", "Build Mapal, run a first program in the interpreter and compiled, and set up an editor."),
    ("arrow", "The arrow", "How a value flows through steps and gets a name: ->, <- and mut."),
    ("dataflow", "Thinking in dataflow", "A program is a graph of values, and what that lets the compiler do."),
    ("values", "Values and functions", "Numbers, tuples, structs and arrays, and functions."),
    ("map-fold", "map and fold", "A new value for every cell, and many values combined into one."),
    ("guards", "Guards", "Choosing a value by a condition, a number or a piece of text."),
    ("loops", "Loops and labels", "State that changes from one trip to the next, and loops inside loops."),
    ("types", "Top-level values, types and generic functions", "Program-wide values, a type's default meaning, and functions for any size."),
    ("math-files", "Math, files and number formats", "sqrt, exp, sin and cos; reading a file; bf16 and its conversions."),
    ("compile", "From code to a running program", "How the facts about your program meet the facts about the hardware."),
    ("cpu-gpu", "One program, CPU and GPU", "The same file run in the interpreter, compiled for the CPU, and compiled for a GPU."),
    ("status", "Backends and where things stand", "What runs today, how new hardware comes in, and what the language cannot do yet."),
    ("tools", "Tools", "The REPL, the formatter, the tester and the language server."),
    ("next", "Where next", "The exposition, the architecture, the reference and the examples."),
]

CONTENT = re.compile(r"<!-- guide:content begin -->\n?(?P<body>.*?)<!-- guide:content end -->", re.S)
LOGO = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 80" aria-hidden="true" focusable="false"><g fill="none" '
        'stroke="#14B8A6" stroke-width="6" stroke-linecap="round" stroke-linejoin="round"><path d="M22 22 H42"/>'
        '<path d="M22 58 H42"/><path d="M42 22 V58"/><path d="M42 40 H60"/><circle cx="14" cy="22" r="7"/>'
        '<circle cx="14" cy="58" r="7"/><circle cx="67" cy="40" r="7" fill="#14B8A6"/></g></svg>')
# The stored theme applies before the first paint, so a light reader never sees a dark flash.
THEME = ('<script>try{var t=localStorage.getItem("mapal-theme");if(t==="light"||t==="dark")'
         'document.documentElement.setAttribute("data-theme",t);}catch(e){}</script>')
CURRENT = ' aria-current="page"'
FOOT = "Every program output on these pages was printed by the real compiler when the page was built."


def esc(s: str) -> str:
    return html.escape(s, quote=True)


def path_of(stem: str) -> Path:
    return GUIDE / f"{stem}.html"


def content_of(path: Path) -> str:
    """A page's own text: what lies between its content markers (empty for a page not written yet)."""
    if not path.exists():
        return ""
    m = CONTENT.search(path.read_text(encoding="utf-8"))
    if not m:
        raise SystemExit(f"{path}: no <!-- guide:content begin --> ... <!-- guide:content end --> region")
    return m.group("body")


def head(title: str, desc: str, up: str, prev: str | None = None, nxt: str | None = None) -> str:
    rel = "".join(f'<link rel="{r}" href="{h}">\n' for r, h in (("prev", prev), ("next", nxt)) if h)
    return (f'<!DOCTYPE html>\n<html lang="en" data-theme="dark">\n<head>\n<meta charset="UTF-8">\n'
            f'<meta name="viewport" content="width=device-width, initial-scale=1.0">\n'
            f'<meta name="color-scheme" content="dark light">\n<title>{esc(title)}</title>\n'
            f'<meta name="description" content="{esc(desc)}">\n'
            f'<link rel="stylesheet" href="{up}guide/guide.css">\n{rel}{THEME}\n</head>\n')


def site_nav(up: str, current: str | None, brand: bool) -> str:
    links = [("Guide", f"{up}guide/index.html"), ("Exposition", f"{up}language-exposition.html"),
             ("Architecture", f"{up}architecture-map.html"), ("GitHub", GITHUB)]
    if not brand:
        links = links[1:]
    nav = "".join(f'<a href="{h}"{CURRENT if t == current else ""}>{t}</a>' for t, h in links)
    mark = f'<a class="brand" href="{up}index.html" aria-label="Mapal, home">{LOGO}<span>Mapal</span></a>\n' if brand else ""
    return (f'<header class="top">\n{mark}<nav aria-label="Site">{nav}</nav>\n'
            f'<button type="button" class="themebtn" id="themebtn">Light theme</button>\n</header>\n')


def home_page(content: str) -> str:
    first = CHAPTERS[0][0]
    return (head("Mapal — a general-purpose dataflow language",
                 "Mapal: write what your data is and how it flows; the compiler fits that flow onto the hardware. "
                 "Start with the guide.", "", nxt=f"guide/{first}.html")
            + '<body class="home">\n<a class="skip" href="#main">Skip to the content</a>\n'
            + site_nav("", None, brand=False)
            + f'<main class="landing" id="main">\n<h1 class="wordmark">{LOGO}<span>Mapal</span></h1>\n'
            + "<!-- guide:content begin -->\n" + content + "<!-- guide:content end -->\n</main>\n"
            + f'<footer class="home-foot">{FOOT}</footer>\n<script src="guide/guide.js"></script>\n</body>\n</html>\n')


def chapter_page(i: int, content: str) -> str:
    stem, title, desc = CHAPTERS[i]
    n = len(CHAPTERS)
    prev = (f"{CHAPTERS[i - 1][0]}.html", CHAPTERS[i - 1][1]) if i else ("../index.html", "Mapal home")
    nxt = (f"{CHAPTERS[i + 1][0]}.html", CHAPTERS[i + 1][1]) if i + 1 < n else None
    items = "".join(
        f'<li><a href="{s}.html"{CURRENT if k == i else ""}>{esc(t)}</a></li>\n'
        for k, (s, t, _d) in enumerate(CHAPTERS))
    side = (f'<nav class="side" aria-label="Guide chapters">\n<details id="chapters" open>'
            f'<summary>Chapters <span>{i + 1} of {n}</span></summary>\n<ol>\n{items}</ol>\n'
            f'<p class="keys"><kbd>←</kbd> <kbd>→</kbd> move between chapters</p>\n</details>\n</nav>\n')

    def top_link(link: tuple[str, str] | None, rel: str, arrow: str, short: str) -> str:
        if not link:
            return "<span></span>"
        t = f'<span class="t">{esc(link[1])}</span><span class="s">{short}</span>'
        return f'<a href="{link[0]}" rel="{rel}">{arrow + " " if rel == "prev" else ""}{t}{" " + arrow if rel == "next" else ""}</a>'

    pager_top = (f'<nav class="pager-top" aria-label="Chapter {i + 1} of {n}">\n'
                 f'{top_link(prev, "prev", "←", "Previous")}\n<span class="of">Chapter {i + 1} of {n}</span>\n'
                 f'{top_link(nxt, "next", "→", "Next")}\n</nav>\n'
                 f'<div class="meter" aria-hidden="true"><i style="width:{round(100 * (i + 1) / n)}%"></i></div>\n')
    pager = ('<nav class="pager" aria-label="Previous and next chapter">\n'
             f'<a class="prev" href="{prev[0]}"><span>Previous</span><b>{esc(prev[1])}</b></a>\n'
             + (f'<a class="next" href="{nxt[0]}"><span>Next</span><b>{esc(nxt[1])}</b></a>\n' if nxt else "")
             + "</nav>\n")
    return (head(f"{title} — the Mapal guide", desc, "../", prev[0], nxt[0] if nxt else None)
            + '<body>\n<a class="skip" href="#main">Skip to the chapter</a>\n'
            + site_nav("../", "Guide", brand=True)
            + '<div class="page">\n' + side + '<main class="chapter" id="main">\n' + pager_top
            + f"<h1>{esc(title)}</h1>\n<!-- guide:content begin -->\n" + content + "<!-- guide:content end -->\n"
            + pager + "</main>\n</div>\n"
            + f'<footer class="site">{FOOT}</footer>\n<script src="guide.js"></script>\n</body>\n</html>\n')


def pages() -> list[tuple[Path, object]]:
    """Every page of the site and how to build it from its content: the home page, then the chapters in order."""
    return [(HOME, home_page)] + [(path_of(s), (lambda k: lambda c: chapter_page(k, c))(k)) for k, (s, _t, _d) in enumerate(CHAPTERS)]


HREF = re.compile(r'\b(?:href|src)="([^"]+)"')
IDS = re.compile(r'\bid="([^"]+)"')


def broken_links(texts: dict[Path, str]) -> list[str]:
    """Every relative link and asset on the site resolves: the file exists and, for `#id`, the id is on it."""
    bad = []
    for path, text in texts.items():
        for href in set(HREF.findall(text)):
            if re.match(r"[a-z]+:", href):
                continue
            target, _, frag = href.partition("#")
            dest = (path.parent / target).resolve() if target else path
            if not dest.exists():
                bad.append(f"{path.relative_to(DOCS)}: {href} (no such file)")
                continue
            if frag and dest.suffix == ".html":
                body = texts.get(dest) or dest.read_text(encoding="utf-8")
                if frag not in IDS.findall(body):
                    bad.append(f"{path.relative_to(DOCS)}: {href} (no id `{frag}` there)")
    return bad
