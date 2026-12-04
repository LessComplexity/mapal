#!/usr/bin/env python3
"""The summary of benches/local/cpu_shapes.sh: every leg's median, and three fair comparisons per workload,
each with its 95 % interval, p-value and verdict (benches/local/stats.py).

  one thread:     Mapal's best 1t build  vs  C++'s best 1t build (strict or -ffast-math), NumPy (1 thread),
                  Mojo (1 thread)
  whole machine:  Mapal's best par build vs  C++'s best of its 1t and mt builds, strict or -ffast-math;
                  Mojo's better of its 1t and mt legs

The Mojo legs are optional (cpu_shapes.sh skips them without a Mojo compiler): their columns then read "skipped".

"Best" = the build with the lower median; its whole sample is then compared.
Besides <out.json>, writes comp_lines.txt next to it: one comp_bench-format line per (stem, leg) with every sample
(`comp prog=<stem> leg=<leg> family= prec= n= min_ms= med_ms= max_ms= within= maxdev= tol= face= samples=<sorted ms>`;
maxdev from the value gate's log/gate_dev.txt, 0 = byte-equal to Mapal's 1t values), and a
`comp prog=<stem> leg=<leg> ... SKIPPED <reason>` line for each Mojo leg cpu_shapes.sh skipped (mojo_skipped.txt).
usage: shapes_summary.py <log dir> <out.json>
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import stats  # noqa: E402

LABEL = {"fir": "FIR filter, 1M", "conv2d": "conv2d 3x3, 1024²", "saxpy": "saxpy, 1M",
         "reduce": "sum reduction, 1M", "transpose": "transpose, 1024²", "gather": "gather x[idx[i]], 1M"}
LEGS = ["mapal-conf-1t", "mapal-fma-1t", "mapal-conf-par", "mapal-fma-par",
        "cpp-1t", "cpp-fast-1t", "cpp-mt", "cpp-fast-mt", "numpy-1t", "mojo-1t", "mojo-mt"]
STEM = {"fir": "fir_1048576", "conv2d": "conv2d_1024", "saxpy": "saxpy_1048576", "reduce": "reduce_1048576",
        "transpose": "transpose_1024", "gather": "gather_1048576"}
# The realized float face of each leg (every value gate passed before timing; the inputs are small integers, so
# every order and contraction gives the same values). Per shape where the arithmetic differs.
FACE = {"mapal-conf": "f32 (no contraction)", "mapal-fma": "f32+fma", "cpp": "f32 (-ffp-contract=fast)",
        "cpp-fast": "f32 (-ffast-math)", "numpy": "f32", "mojo": "f32+fma (explicit .fma)"}
FACE_SHAPE = {
    "reduce": {"mapal-conf": "f32 (default face: order free)", "mapal-fma": "f32 (default face: order free)",
               "cpp": "f32 sequential per chunk", "cpp-fast": "f32 reassociated (-ffast-math)",
               "numpy": "f32 pairwise", "mojo": "f32 reassociated (8x16 lane partials + tree)"},
    "transpose": dict.fromkeys(FACE, "exact (no arithmetic)"),
    "gather": dict.fromkeys(FACE, "exact (no arithmetic)"),
}
CMP = [("one_thread_cpp", "1 thread vs C++"), ("one_thread_numpy", "1 thread vs NumPy"),
       ("one_thread_mojo", "1 thread vs Mojo"), ("whole_machine_cpp", "whole machine vs C++"),
       ("whole_machine_mojo", "whole machine vs Mojo")]


def main() -> int:
    log, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    rows, lines = [], []
    dev = {}  # (shape, leg) -> the gate's max relative deviation
    if (log / "gate_dev.txt").exists():
        for ln in (log / "gate_dev.txt").read_text().split("\n"):
            if len(f := ln.split()) == 3:
                dev[(f[0], f[1])] = f[2]
    skip = out.parent / "mojo_skipped.txt"
    why = skip.read_text().strip().removeprefix("mojo legs SKIPPED: ") if skip.exists() else None
    print("ms, median of n interleaved runs (one process per run). Ratio = competitor ÷ Mapal (> 1 = Mapal faster),")
    print("[95 % bootstrap interval], Mann–Whitney p; a verdict only when the interval excludes 1 and p < 0.05.\n")
    print("| workload | " + " | ".join(LEGS) + " | " + " | ".join(h for _, h in CMP) + " |")
    print("| --- |" + " ---: |" * (len(LEGS) + len(CMP)))
    for shape, name in LABEL.items():
        s = {}
        for leg in LEGS:
            f = log / f"L_{shape}_{leg}"
            if f.exists():
                s[leg] = [float(x) for x in f.read_text().split()]
        best = lambda legs: min((l for l in legs if l in s), key=lambda l: stats.median(s[l]))
        m1, mp = best(["mapal-conf-1t", "mapal-fma-1t"]), best(["mapal-conf-par", "mapal-fma-par"])
        c1, cw = best(["cpp-1t", "cpp-fast-1t"]), best(["cpp-1t", "cpp-fast-1t", "cpp-mt", "cpp-fast-mt"])
        cmp = {"one_thread_cpp": stats.compare(s[c1], s[m1]),
               "one_thread_numpy": stats.compare(s["numpy-1t"], s[m1]),
               "whole_machine_cpp": stats.compare(s[cw], s[mp])}
        picks = {"mapal_1t": m1, "mapal_par": mp, "cpp_1t": c1, "cpp_whole": cw}
        if "mojo-1t" in s:
            cmp["one_thread_mojo"] = stats.compare(s["mojo-1t"], s[m1])
        if "mojo-1t" in s or "mojo-mt" in s:
            jw = best(["mojo-1t", "mojo-mt"])
            cmp["whole_machine_mojo"] = stats.compare(s[jw], s[mp])
            picks["mojo_whole"] = jw
        print(f"| {name} | " + " | ".join(f"{stats.median(s[l]):.4f}" if l in s else "–" for l in LEGS) + " | "
              + " | ".join(stats.fmt(cmp[k]) if k in cmp else "skipped" for k, _ in CMP) + " |")
        for leg, v in s.items():
            fam = leg.rsplit("-", 1)[0]
            face = FACE_SHAPE.get(shape, FACE).get(fam, FACE[fam]).replace(" ", "_")
            d = dev.get((shape, leg))
            md = "na" if d is None else ("count" if d == "count" else f"{float(d):.3e}")
            ok = "yes" if d is not None and d != "count" and float(d) <= 1e-4 else ("no" if d is not None else "na")
            lines.append(f"comp prog={STEM[shape]} leg={leg} family={fam.split('-')[0]} prec=f32 n={len(v)} "
                         f"min_ms={min(v):.6f} med_ms={stats.median(v):.6f} max_ms={max(v):.6f} within={ok} "
                         f"maxdev={md} tol=1e-4 face={face} samples={','.join(f'{x:.6f}' for x in sorted(v))}")
        if why:  # never silently dropped
            for leg in ("mojo-1t", "mojo-mt"):
                lines.append(f"comp prog={STEM[shape]} leg={leg} family=mojo prec=f32 SKIPPED {why}")
        rows.append({"name": name, "shape": shape, "picks": picks, "compare": cmp,
                     "median_ms": {l.replace("-", "_"): stats.median(v) for l, v in s.items()},
                     "samples_ms": {l.replace("-", "_"): v for l, v in s.items()}})
    out.write_text(json.dumps({"stat": "median of interleaved runs; bootstrap 95 % interval; Mann–Whitney",
                               "workloads": rows}, indent=1))
    (out.parent / "comp_lines.txt").write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
