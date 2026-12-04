#!/usr/bin/env python3
"""A bounded subset of Goose's test/run_tests.py, with the same per-fixture checks
(read from run_tests.py: check_run, check_stdout, check_error, the first-line markers):

  positive fixtures (typing lifetimes storage stdlib runtime syntax optimizer threads):
    JIT  : goose [-D..] -O2 --jit F          stdout == expected/<name>.out
    build: goose build [-D..] -O2 -o E F; E  stdout == expected/<name>.out
    a fixture with expected/<name>.aborts must exit nonzero; first-line xfail/parse-only are skipped;
    `no-jit` skips the JIT run; threads/ fixtures are not run in the JIT (TinyCC has no TLS).
  errors/    : goose --parse F  exits 1, every `// error:` marker in the diagnostics
  errors_tc/ : goose --check F  exits 1, every `// error:` marker in the diagnostics

usage: mini_suite.py GOOSE TESTDIR OUTDIR [-j N]
"""
import concurrent.futures, os, re, subprocess, sys
from pathlib import Path

goose, testdir, outdir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
jobs = int(sys.argv[5]) if len(sys.argv) > 5 and sys.argv[4] == "-j" else 4
outdir.mkdir(parents=True, exist_ok=True)
POSITIVE = ("typing", "lifetimes", "storage", "stdlib", "runtime", "syntax", "optimizer", "threads")


def run(argv, cwd=None):
    try:
        r = subprocess.run([str(a) for a in argv], capture_output=True, cwd=cwd, timeout=120)
        return r.returncode, r.stdout.decode("utf-8", "replace").replace("\r\n", "\n"), \
            r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
    except subprocess.TimeoutExpired:
        return -999, "", "TIMEOUT 120s"


def first_line(f):
    return f.read_text(encoding="utf-8", errors="replace").split("\n", 1)[0]


def defines(f):
    return ["-D" + d for d in re.findall(r"^// runtime-define: (\w+=\w+)$", first_line(f))]


def check_output(f, code, out, err):
    name = f.stem
    aborts = (testdir / "expected" / f"{name}.aborts").exists()
    if (aborts and code == 0) or (not aborts and code != 0):
        return f"exit {code}: {err.strip().splitlines()[-1:] if err.strip() else ''}"
    se = testdir / "expected" / f"{name}.stderr"
    if se.exists():
        for m in [l.strip() for l in se.read_text(errors="replace").splitlines() if l.strip()]:
            if m not in err:
                return f"stderr marker missing: {m}"
    exp = testdir / "expected" / f"{name}.out"
    if not exp.exists():
        return "no expected .out"
    if out.rstrip("\n") != exp.read_text(errors="replace").replace("\r\n", "\n").rstrip("\n"):
        return "stdout differs"
    return None


def positive(f):
    line = first_line(f)
    if "xfail:" in line or "parse-only" in line:
        return [("skip", f"{f.parent.name}/{f.name}", "marker: " + line[:60])]
    res = []
    if "no-jit" not in line and f.parent.name != "threads":
        code, out, err = run([goose, *defines(f), "-O2", "--jit", f], cwd=testdir.parent)
        if "JIT mode does not support" in err:
            res.append(("skip", f"jit {f.parent.name}/{f.name}", "JIT unsupported"))
        else:
            why = check_output(f, code, out, err)
            res.append(("FAIL" if why else "ok", f"jit {f.parent.name}/{f.name}", why or ""))
    exe = outdir / f"{f.stem}"
    code, out, err = run([goose, "build", *defines(f), "-O2", "-o", exe, f])
    if code != 0:
        res.append(("FAIL", f"build {f.parent.name}/{f.name}", "build failed: " + " | ".join(err.strip().splitlines()[:2])))
    else:
        code, out, err = run([exe], cwd=testdir.parent)
        why = check_output(f, code, out, err)
        res.append(("FAIL" if why else "ok", f"build {f.parent.name}/{f.name}", why or ""))
        exe.unlink(missing_ok=True)
    return res


def negative(f, mode):
    markers = re.findall(r"^// error: (.+)$", f.read_text(encoding="utf-8", errors="replace"), re.M)
    line = first_line(f)
    code, out, err = run([goose, mode, f])
    if line.startswith("// xfail:"):
        return [("skip", f"{f.parent.name}/{f.name}", "xfail marker")]
    if code != 1:
        return [("FAIL", f"{f.parent.name}/{f.name}", f"exit {code}")]
    diags = []
    for l in err.splitlines():
        m = (re.match(r"^\S.*:\d+(?::\d+)?: error: (.*)$", l) or
             re.match(r"^  (in (?:fn|thread_fn) .*) instantiated from .*:\d+$", l) or
             re.match(r"^  candidate \S+ at .*?:\d+: (.*)$", l))
        if m:
            diags.append(m[1])
        elif l.startswith("  in const for ") or l == "program needs exactly one global fn main()":
            diags.append(l.strip())
    missing = [m for m in markers if m not in "\n".join(diags)]
    if not markers or missing:
        return [("FAIL", f"{f.parent.name}/{f.name}", f"missing diagnostic {missing[:1] or 'marker'}")]
    return [("ok", f"{f.parent.name}/{f.name}", "")]


work = [(positive, f) for c in POSITIVE for f in sorted((testdir / c).glob("*.goose"))]
work += [(lambda f: negative(f, "--parse"), f) for f in sorted((testdir / "errors").glob("*.goose"))]
work += [(lambda f: negative(f, "--check"), f) for f in sorted((testdir / "errors_tc").glob("*.goose"))]
with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
    results = [r for rs in pool.map(lambda w: w[0](w[1]), work) for r in rs]
tally = {}
for status, what, why in results:
    group = ("jit " if what.startswith("jit ") else "build " if what.startswith("build ") else "") + \
        what.split()[-1].split("/")[0]
    tally.setdefault(group, {"ok": 0, "FAIL": 0, "skip": 0})[status] += 1
    if status != "ok":
        print(f"{status} {what}: {why}")
print("\nsummary (group: ok / FAIL / skip)")
for g in sorted(tally):
    t = tally[g]
    print(f"  {g:22s} {t['ok']:5d} / {t['FAIL']:3d} / {t['skip']:3d}")
print("total:", {k: sum(t[k] for t in tally.values()) for k in ("ok", "FAIL", "skip")})
