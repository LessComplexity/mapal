#!/usr/bin/env python3
"""Regenerate the guide, the site at docs/index.html (home) and docs/guide/*.html (one page per chapter), from the
real tools.

Each page keeps its own text between `<!-- guide:content begin -->` and `<!-- guide:content end -->`; everything
around it (head, header, chapter list, "Chapter n of N", previous / next) is rebuilt from the chapter list in
docs/tools/guide_site.py. Inside the text, the exposition's machinery fills the regions: docs/tools/exposition.py
for generated regions (`<!-- exposition:gen ... begin -->...<!-- exposition:gen end -->`, the pre-rendered Mermaid
diagrams) and docs/tools/highlight_mapal.py for highlighted Mapal (`<!-- mapal:hl ... -->`; the colours go into
the shared docs/guide/guide.css). The guide's own kinds show exactly what a reader would see in a terminal:

    cmd   file cmds="run --interp|run|test"   each command on the file, then its real output; `fail=1`: the
                                              command must fail, and its error is shown
    build file                                `mapal build FILE -o NAME`, then `./NAME` (in a scratch directory)
    gpu   file target [scale]                 a GPU compile, `--emit-only` (nothing runs on a GPU): the files
                                              written, the device module's plan lines, each kernel kind in plain words
    graph file [static=off]                   `mapal dump-ir --mermaid=flow`, pre-rendered as the exposition does
    gaps  files                               per program: its source (its first line says what it tries) and the
                                              compiler's first error
    repl  file                                a REPL session: each line of the file, then what the REPL answered

`scale` rewrites the program's leading `N -> name;` lines, so a GPU compile can show the size where a GPU matters;
the copy lives in a scratch directory, never beside the source. A highlighted region with `excerpt=PATH:FROM-TO`
shows those lines of a program, refilled from the file on every run. Code in other languages (C, Python,
JavaScript, Rust, shell) is highlighted by docs/tools/highlight_other.py (`<!-- code:hl begin lang=... -->`). The programs live in docs/guide/programs/ and are
checked with `mapal fmt --check` (the two parse-error fixtures in UNFORMATTABLE excepted: the formatter rejects
invalid input; and a PENDING program, shown in a form the compiler is about to accept, with its recorded
output). `--check` also follows every relative link and asset of every page, and checks that the committed
temps.bin is byte for byte what make_temps.py (the script the guide shows) writes.

Usage:  docs/tools/guide.py            rewrite every page (and the colours in guide.css) in place
        docs/tools/guide.py --check    exit 1 if any page, region, link or program's formatting is stale
Env:    MAPAL_BIN (default target/release/mapal)
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import exposition as ex  # noqa: E402
import guide_site as site  # noqa: E402
import highlight_mapal as hm  # noqa: E402
import highlight_other as ho  # noqa: E402

ROOT = ex.ROOT
PROGRAMS = site.GUIDE / "programs"
STYLE = site.GUIDE / "guide.css"
# Programs the parser rejects on purpose (the "not yet" list): `mapal fmt` refuses invalid input, so they are
# exempt from the formatting check; every other program in docs/guide/programs/ must be formatted.
UNFORMATTABLE = {
    "not-yet/dynamic-array.mapal": "shows the parse error for a slice type `[T]`",
    "not-yet/enum.mapal": "shows the parse error for enum variants",
}
# The one exception to "every output is generated": a program written in a form the compiler is about to accept.
# Its output regions (`run` commands only) show the recorded expected output, its formatting is not checked, and
# every run of this script tries it: the day it runs, the script fails until the entry is removed here (and says
# whether the real output matches the recorded one). The status chapter says, once, that such a form is shown early.
PENDING: dict[str, dict] = {}  # 2026-12-04: countdown, carry-out and labels run (drift-map D8.1 / D8.2 / D8.4 / D8.5)
ex.DATA = PROGRAMS  # a program's `read` finds its file beside it, as it does for a reader running it there

esc = ex.esc


def mapal(args: list[str], cwd: Path, fail: bool = False) -> subprocess.CompletedProcess:
    p = ex.sh([ex.exe()] + args, cwd=cwd, ok=True)
    if fail and p.returncode == 0:
        raise SystemExit(f"expected `mapal {' '.join(args)}` to fail, and it succeeded")
    if not fail and p.returncode != 0:
        raise SystemExit(f"failed: mapal {' '.join(args)}\n{p.stderr[-800:]}")
    return p


def both(p: subprocess.CompletedProcess) -> str:
    """What a terminal shows of a command: its standard output, then its standard error."""
    return "\n".join(x.rstrip("\n") for x in (p.stdout, p.stderr) if x.strip())


def term(lines: list[tuple[str, str]], label: str | None = None, cls: str = "out term") -> str:
    """A terminal block: each `$ command` line, then what it printed."""
    body = []
    for cmd, out in lines:
        body.append(f'<span class="prompt">$ </span><span class="cmd">{esc(cmd)}</span>')
        if out:
            body.append(esc(out.rstrip("\n")))
    cap = f'<div class="io-h">{label}</div>' if label else ""
    return f'<div class="io">{cap}<pre class="{cls}"><code>' + "\n".join(body) + "</code></pre></div>"


def scratch(file: str, scale: str | None) -> Path:
    """A copy of the program in its own scratch directory, its sizes rewritten by `scale`."""
    text = (ROOT / file).read_text(encoding="utf-8")
    for kv in (scale or "").split(",") if scale else []:
        name, val = kv.split("=")
        text, n = re.subn(rf"(?m)^\d+ -> {name};", f"{val} -> {name};", text, count=1)
        if n != 1:
            raise SystemExit(f"{file}: no `N -> {name};` line to scale")
    d = ex.TMP / f"s{len(list(ex.TMP.iterdir()))}"
    d.mkdir()
    out = d / Path(file).name
    out.write_text(text, encoding="utf-8")
    return out


def pending(src: Path) -> dict | None:
    return PENDING.get(str(src.relative_to(PROGRAMS))) if src.is_relative_to(PROGRAMS) else None


def k_cmd(a: dict) -> str:
    src = ROOT / a["file"]
    fail = bool(a.get("fail"))
    shown = []
    for c in a.get("cmds", "run --interp").split("|"):
        args = c.split() + [src.name]
        if (early := pending(src)) is not None:
            if args[0] != "run" or fail:
                raise SystemExit(f"{a['file']} is PENDING: only its `run` output can be shown (the recorded one)")
            shown.append(("mapal " + " ".join(args), (PROGRAMS / early["expected"]).read_text(encoding="utf-8")))
            continue
        p = mapal(args, src.parent, fail)
        shown.append(("mapal " + " ".join(args), p.stderr if fail else p.stdout))
    return term(shown, a.get("label"), "out term err" if fail else "out term")


def k_build(a: dict) -> str:
    p = scratch(a["file"], None)
    name = p.stem
    b = mapal(["build", p.name, "-o", name], p.parent)
    r = subprocess.run([str(p.parent / name)], cwd=p.parent, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"./{name} exited {r.returncode}")
    return term([(f"mapal build {p.name} -o {name}", both(b)), (f"./{name}", r.stdout)])


# Plain words per kernel kind, each checked against the emitted kernels it names (a kind not listed reads
# "a GPU kernel" until someone checks what it does and adds it).
KERNEL = {
    "gen": "builds an array right on the GPU from its formula: nothing is copied over",
    "cell": "runs a map on the GPU: its cells side by side, each on its own thread",
}


def k_gpu(a: dict) -> str:
    """The compile, as a terminal shows it, then the device module's own plan lines (what `grep` prints) and,
    apart from the output, each kernel kind in plain words."""
    target = a.get("target", "rtx-5080")
    p = scratch(a["file"], a.get("scale"))
    name = p.stem
    args = ["build", "--emit-only", f"--target={target}", p.name, "-o", name]
    b = mapal(args, p.parent)
    dev = p.parent / f"{name}.dev.ll"
    text = dev.read_text() if dev.exists() else ""
    plans = [ln for ln in text.splitlines() if "; mapal.plan" in ln]
    shown = [("mapal " + " ".join(args[:3] + [p.name]), both(b))]
    if dev.exists():
        shown.append((f'grep "; mapal.plan" {name}.dev.ll', "\n".join(plans)))
    sizes = ", ".join(f"{v} -> {n};" for n, v in (kv.split("=") for kv in a["scale"].split(","))) if a.get("scale") else ""
    label = "Compile only, for a GPU" + (f" <span>the same file with <code>{esc(sizes)}</code></span>" if sizes else "")
    kinds = list(dict.fromkeys(k.get("kind", "?") for k in ex.kernels(text)))
    legend = "".join(f"<li><code>kind={esc(k)}</code> {esc(KERNEL.get(k, 'a GPU kernel'))}</li>" for k in kinds)
    n = len(plans)
    note = (f'<p class="kinds-h">{n} GPU kernel{"s" if n != 1 else ""}, in plain words:</p><ul class="kinds">{legend}</ul>'
            if plans else "<p>No GPU kernel: at this size everything stays on the CPU.</p>")
    return term(shown, label) + "\n" + note


def k_graph(a: dict) -> str:
    src = ROOT / a["file"]
    args = ["dump-ir", "--mermaid=flow"] + (["--static=off"] if a.get("static") == "off" else []) + [src.name]
    text = mapal(args, src.parent).stdout.rstrip("\n")
    return f'<div class="io-h">The graph <span>mapal {esc(" ".join(args))}</span></div>\n' + ex.mermaid_div(text, "mdiag guide-graph")


def k_gaps(a: dict) -> str:
    hl = hm.Highlighter(ex.exe())
    rows = []
    try:
        for f in a["files"].split(","):
            src = ROOT / f
            text = src.read_text(encoding="utf-8").rstrip("\n")  # whole, so the error's line numbers match
            err = mapal(["run", "--interp", src.name], src.parent, fail=True).stderr.splitlines()[0]
            code = hl.html(src.as_uri(), text)
            rows.append(f'<div class="gap"><pre class="hl"><code>{code}</code></pre>'
                        f'<pre class="out err"><code>{esc(err)}</code></pre></div>')
    finally:
        hl.close()
    return '<div class="gaps">' + "\n".join(rows) + "</div>"


def k_repl(a: dict) -> str:
    src = ROOT / a["file"]
    inputs = [ln for ln in src.read_text(encoding="utf-8").splitlines() if ln.strip()]
    out, seen = [], ""
    for k in range(1, len(inputs) + 1):  # the REPL answers line by line: a longer session only appends
        p = subprocess.run([ex.exe(), "repl"], input="\n".join(inputs[:k] + [":quit"]) + "\n", cwd=src.parent,
                           capture_output=True, text=True)
        now = p.stdout + p.stderr
        if not now.startswith(seen):
            raise SystemExit(f"{a['file']}: the REPL's answer to line {k} rewrote earlier output")
        out.append((inputs[k - 1], now[len(seen):].rstrip("\n")))
        seen = now
    body = "\n".join(f'<span class="prompt">mapal&gt; </span><span class="cmd">{esc(i)}</span>' + (f"\n{esc(o)}" if o else "")
                     for i, o in out)
    return f'<div class="io"><div class="io-h">A session <span>mapal repl</span></div><pre class="out term"><code>{body}</code></pre></div>'


ex.KINDS.update({"cmd": k_cmd, "build": k_build, "gpu": k_gpu, "graph": k_graph, "gaps": k_gaps, "repl": k_repl})


def pending_landed() -> list[str]:
    """PENDING programs the compiler now accepts: each is a reason to remove its entry."""
    out = []
    for f, early in PENDING.items():
        p = ex.sh([ex.exe(), "run", "--interp", f], cwd=PROGRAMS, ok=True)
        if p.returncode == 0:
            want = (PROGRAMS / early["expected"]).read_text(encoding="utf-8")
            same = "equals" if p.stdout == want else f"DIFFERS from (got {p.stdout!r}, recorded {want!r})"
            out.append(f"docs/guide/programs/{f} now runs ({early['reason']}): remove it from PENDING in "
                       f"docs/tools/guide.py; its real output {same} {early['expected']}")
    return out


def temps_stale() -> list[str]:
    """The committed temps.bin is exactly what make_temps.py, the script the guide shows, writes."""
    with tempfile.TemporaryDirectory() as d:
        shutil.copy(PROGRAMS / "make_temps.py", d)
        p = subprocess.run([sys.executable, "-I", "make_temps.py"], cwd=d, capture_output=True, text=True)
        if p.returncode:
            return [f"docs/guide/programs/make_temps.py failed: {p.stderr.strip()[-300:]}"]
        if (Path(d) / "temps.bin").read_bytes() != (PROGRAMS / "temps.bin").read_bytes():
            return ["docs/guide/programs/temps.bin differs from what make_temps.py writes: run the script there"]
    return []


def unformatted() -> list[str]:
    files = sorted(str(p.relative_to(PROGRAMS)) for p in PROGRAMS.rglob("*.mapal"))
    todo = [f for f in files if f not in UNFORMATTABLE and f not in PENDING]
    p = subprocess.run([ex.exe(), "fmt", "--check"] + todo, cwd=PROGRAMS, capture_output=True, text=True)
    return [f for f in todo if f in p.stdout + p.stderr]


NO_CSS = "\n/* mapal:hl css begin */\n/* mapal:hl css end */"


# A highlighted excerpt of a program: `<!-- mapal:hl begin id=NAME excerpt=PATH:FROM-TO --><!-- mapal:hl end -->`
# holds those lines of the file (their common indentation removed), refilled from the file on every run.
EXCERPT = re.compile(r"(?P<open><!-- mapal:hl begin [^>]*?\bexcerpt=(?P<path>[^:\s]+):(?P<lo>\d+)-(?P<hi>\d+)[^>]*? -->)"
                     r"(?P<body>.*?)(?P<close><!-- mapal:hl end -->)", re.S)


def excerpts(text: str) -> str:
    def one(m: re.Match) -> str:
        lines = (ROOT / m.group("path")).read_text(encoding="utf-8").splitlines()[int(m.group("lo")) - 1: int(m.group("hi"))]
        code = textwrap.dedent("\n".join(lines)).strip("\n")
        return f'{m.group("open")}<pre class="hl"><code>{esc(code)}</code></pre>{m.group("close")}'
    return EXCERPT.sub(one, text)


def fill(content: str, hl: hm.Highlighter) -> tuple[str, list[str]]:
    """A page's text with its generated and highlighted regions rebuilt; the ids of those that changed. (The
    highlighter wants its colour region in the text it reads: the colours live in guide.css, so a stand-in is
    added and dropped.)"""
    out, stale = ex.regenerate(content)
    out, changed, _n = hm.regenerate(excerpts(out) + NO_CSS, hl)
    out, other = ho.regenerate(out[: out.rindex("\n/* mapal:hl css begin")])  # the C, Python, JS, Rust and shell
    return out, stale + [c for c in changed if c != "css"] + other


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="ignore the SVG cache: re-render every diagram")
    args = ap.parse_args()
    ex.FRESH = args.fresh
    new: dict[Path, str] = {}
    stale: list[str] = []
    hl = hm.Highlighter(ex.exe())
    try:
        for path, build in site.pages():
            content, changed = fill(site.content_of(path), hl)
            new[path] = build(content)
            old = path.read_text(encoding="utf-8") if path.exists() else ""
            if new[path] != old:
                stale.append(f"{path.relative_to(site.DOCS)}" + (f" ({', '.join(changed)})" if changed else ""))
    finally:
        hl.close()
    css_old = STYLE.read_text(encoding="utf-8")
    found = hm.CSS.search(css_old)
    if not found:
        raise SystemExit(f"{STYLE}: no /* mapal:hl css begin */ ... /* mapal:hl css end */ region")
    css_new = css_old[: found.start()] + hm.css_region() + css_old[found.end():]
    if css_new != css_old:
        stale.append(str(STYLE.relative_to(site.DOCS)))
    bad = (site.broken_links(new) + [f"docs/guide/programs/{f} needs `mapal fmt`" for f in unformatted()]
           + pending_landed() + temps_stale())
    for b in bad:
        print(b)
    regions = sum(len(ex.REGION.findall(t)) + len(hm.REGION.findall(t)) for t in new.values())
    if args.check:
        if stale:
            print(f"stale: {', '.join(stale)} (run docs/tools/guide.py)")
        if stale or bad:
            return 1
        print(f"current: {len(new)} pages, {regions} regions, every link resolves, every program formatted")
        return 0
    for path, text in new.items():
        if not path.exists() or path.read_text(encoding="utf-8") != text:
            path.write_text(text, encoding="utf-8")
    if css_new != css_old:
        STYLE.write_text(css_new, encoding="utf-8")
    print(f"{len(new)} pages, {regions} regions, {len(stale)} rewritten" + (f": {', '.join(stale)}" if stale else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
