#!/usr/bin/env python3
"""Correctness-only replay of bench/run_bench.py at one size: the same manifest
(BENCHMARKS, imported from the clone's bench/run_bench.py), the same build
commands, ONE run per implementation (no warm-ups, no reps), and the harness's
rule that every implementation's stripped stdout must be identical.

  goose : goose -O2 --standalone -o X.c SRC ; {gcc,clang} -O2 -DGS_STACK_RESERVE=2147483648ull X.c -pthread -lm -ldl
          goose -O2 --jit -DGS_STACK_RESERVE=2147483648ull SRC        (the harness's JIT row)
  cpp   : g++ -O2 -std=c++20 -DBENCH_N=n -DVARIANT=v FILE.cpp -pthread -lm -ldl
  rust  : rustc -O -C codegen-units=1 SRC.rs

The wall time printed beside each Goose gcc run is a single smoke wall-clock on a
busy machine, not a result.

usage: bench_check.py GOOSE CLONE OUTDIR [size]     size: small (default) | medium
"""
import shutil, subprocess, sys, time
from pathlib import Path

goose, clone, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
size = sys.argv[4] if len(sys.argv) > 4 else "small"
sys.path.insert(0, str(clone / "bench"))
sys.path.insert(0, str(clone / "scripts"))
import run_bench as rb  # module level only defines the manifest and helpers

si = rb.SIZE_NAMES.index(size)
out.mkdir(parents=True, exist_ok=True)
shutil.copy(rb.GOOSEDIR / "rng.goose", out)
shutil.copy(rb.RUSTDIR / "bench.rs", out)
LIBS = ["-pthread", "-lm", "-ldl"]


def sh(argv, log):
    r = subprocess.run([str(a) for a in argv], capture_output=True, text=True, errors="replace")
    (out / log).write_text(r.stdout + r.stderr)
    return r.returncode


def run(exe_argv):
    t = time.perf_counter()
    r = subprocess.run([str(a) for a in exe_argv], capture_output=True, text=True, errors="replace",
                       timeout=600)
    return r.returncode, r.stdout.strip(), r.stderr.strip(), time.perf_counter() - t


def goose_rows(file, n, tag):
    src = out / f"{tag}.goose"
    rb.write_sized(rb.GOOSEDIR / file, src, n, rb.GOOSE_N)
    rows = {}
    t = time.perf_counter()
    if sh([goose, "-O2", "--standalone", "-o", out / f"{tag}.c", src], f"{tag}.goose.log"):
        return {"goose-compile": (None, "goose compile failed", None)}
    gt = time.perf_counter() - t
    for cc in ("gcc", "clang"):
        exe = out / f"{tag}_{cc}"
        t = time.perf_counter()
        if sh([cc, "-O2", "-DGS_STACK_RESERVE=2147483648ull", out / f"{tag}.c", "-o", exe, *LIBS],
              f"{tag}_{cc}.cc.log"):
            rows[cc] = (None, f"{cc} build failed", None)
            continue
        ct = time.perf_counter() - t
        code, o, e, w = run([exe])
        rows[cc] = (o if code == 0 else None, f"exit {code} {e[:80]}" if code else "",
                    (gt, ct, w))
    code, o, e, w = run([goose, "-O2", "--jit", "-DGS_STACK_RESERVE=2147483648ull", src])
    rows["jit"] = (o if code == 0 else None, f"exit {code} {e[:80]}" if code else "", (None, None, w))
    return rows


report = []
for b in rb.BENCHMARKS:
    n = b["sizes"][si]
    outs, notes = {}, []
    for g in b["goose"]:
        tag = f"{b['name']}_{Path(g['file']).stem}"
        for k, (o, why, t) in goose_rows(g["file"], n, tag).items():
            label = f"goose {g['file']} [{k}]"
            if o is None:
                notes.append(f"{label}: {why}")
            else:
                outs[label] = o
            if k == "gcc" and t:
                notes.append(f"{label}: goose->C {t[0]:.2f}s, gcc {t[1]:.2f}s, run {t[2]:.2f}s "
                             "(smoke, busy machine, not a result)")
    for c in b["cpp"]:
        exe = out / f"{b['name']}_cpp{c['variant']}"
        if sh(["g++", "-O2", "-std=c++20", f"-DBENCH_N={n}", f"-DVARIANT={c['variant']}",
               rb.CPPDIR / c["file"], "-o", exe, *LIBS], f"{exe.name}.log"):
            notes.append(f"cpp {c['label']}: build failed")
            continue
        code, o, e, _ = run([exe])
        if code:
            notes.append(f"cpp {c['label']}: exit {code}")
        else:
            outs[f"cpp {c['label']} [g++]"] = o
    for u in b.get("rust", []):
        src = out / f"{b['name']}_{Path(u['file']).stem}.rs"
        rb.write_sized(rb.RUSTDIR / u["file"], src, n, rb.RUST_N)
        exe = src.with_suffix("")
        if sh(["rustc", "-O", "-C", "codegen-units=1", "-o", exe, src], f"{exe.name}.rs.log"):
            notes.append(f"rust {u['label']}: build failed")
            continue
        code, o, e, _ = run([exe])
        if code:
            notes.append(f"rust {u['label']}: exit {code}")
        else:
            outs[f"rust {u['label']}"] = o
    distinct = set(outs.values())
    verdict = "MATCH" if len(distinct) == 1 else ("MISMATCH" if distinct else "NO OUTPUT")
    print(f"== {b['name']} ({rb.SIZE_NAMES[si]}, {b.get('param', 'N')}={n}): {verdict} "
          f"over {len(outs)} implementations")
    first = next(iter(outs.values()), "")
    print("   checksum: " + " | ".join(first.splitlines()))
    if verdict == "MISMATCH":
        for k, v in outs.items():
            print(f"   {k}: {' | '.join(v.splitlines())}")
    for note in notes:
        print("   " + note)
    sys.stdout.flush()
