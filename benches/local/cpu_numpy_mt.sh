#!/bin/bash
# Mapal against multi-threaded NumPy (OpenBLAS) and Mojo on the whole machine, where both actually use threads:
# matrix multiply (1024 / 2048 / 4096, f32) and small linear networks (nn2 / nn4 at d = 512 / 1024 / 2048).
# Each side runs at 32 and at 64 threads (OpenBLAS loses at 64 on this SMT machine) and gets its better one.
#
# Mojo (when a Mojo compiler is found: MOJO, default ~/.cache/mapal/venv-mojo/bin/mojo; otherwise its legs are
# skipped, said so): Modular's CPU matmul (`linalg.matmul`, IEEE f32) for the matrix multiply
# (benches/matmul/mojo_matmul.mojo) and for every layer of the networks (benches/nn/nn_mojo.mojo), each built once
# with `mojo build -O3` (Mojo's default and highest level, host CPU) before the gate. Its thread count is the
# library matmul's `num_threads`, the counterpart of OPENBLAS_NUM_THREADS, on the runtime's default pool (one
# unpinned worker per logical CPU): 64 is the library's own default here, 32 one task per physical core when the
# OS spreads them. Where the runtime's own physical-core mode (MODULAR_ENABLE_AFFINITY=1: one worker per physical
# core of the CPU set, each pinned) has a pool of one of the thread counts, Mojo also runs that way at it (leg
# mojo-<t>p, gated and timed like the rest), and its better leg is the best of the three (mojo_matmul.mojo's header:
# what each does on this machine).
#
# Value gate before timing, over every timed leg (rel ≤ 1e-3 against NumPy at the last thread count; matmul inputs
# are integers, exact). Then CYCLES interleaved cycles: every leg of every workload once per cycle, one process per
# sample. Timing boundaries: NumPy warms up 3 untimed passes in its own process (numpy_bench.py / nn_numpy.py)
# and times the call with the host clock; Mojo's boundary is NumPy's (3 untimed calls or passes, then the host
# clock around the call or forward pass), except that its result and activations are allocated before the timer
# (NumPy allocates them inside); Mapal times its first call after its pool starts. Both differences favour the
# competitors. Summary: medians, 95 % bootstrap intervals, Mann–Whitney (stats.py).
#
# usage: cpu_numpy_mt.sh <outdir>      env: CYCLES (21) PYTHON TARGET (native) THREAD_SET ("32 64") MOJO
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUTDIR="${1:?usage: cpu_numpy_mt.sh <outdir>}"
CYCLES="${CYCLES:-21}"
PYTHON="${PYTHON:-python3}"
TARGET="${TARGET:-native}"
EMIT="${EMIT:-$ROOT/target/release/examples/emit}"
RT="$ROOT/target/release/libmapal_rt.a"
MOJO="${MOJO:-$HOME/.cache/mapal/venv-mojo/bin/mojo}"
MOJO_SKIP=""
[ -x "$MOJO" ] || MOJO_SKIP="no Mojo compiler at '$MOJO' (set MOJO=<path to mojo>)"
MOJO_PIN=""   # the thread count at which Mojo also runs on its pinned physical-core pool (set after the build)
unset MODULAR_ENABLE_AFFINITY MODULAR_THREAD_BUSY_WAIT_US   # Mojo's runtime at its defaults unless a leg says so
mkdir -p "$OUTDIR/bin" "$OUTDIR/log"
WORK=(mm:1024 mm:2048 mm:4096 nn2:512 nn4:512 nn2:1024 nn4:1024 nn2:2048 nn4:2048)
read -r -a THREADS <<< "${THREAD_SET:-32 64}"   # the thread counts every side runs at (development: fewer)

# NumPy must call a threaded BLAS: a distribution NumPy linked to the reference BLAS (single-threaded,
# ~250 ms for a 1024² matmul) makes every result meaningless. Use the official wheel (bundled OpenBLAS),
# e.g. `uv venv np && VIRTUAL_ENV=np uv pip install numpy threadpoolctl`, then PYTHON=np/bin/python.
# The BLAS loaded at run time (threadpoolctl), else the one NumPy was built with (its build config).
blas=$("$PYTHON" -c '
import numpy
try:
    import threadpoolctl as t
    print(" ".join(d["internal_api"] + "-" + str(d.get("version")) for d in t.threadpool_info() if d["user_api"] == "blas"))
except ImportError:
    b = numpy.show_config(mode="dicts")["Build Dependencies"]["blas"]
    print(b["name"] + "-" + str(b.get("version")) + " (NumPy build config; no threadpoolctl)")' 2>/dev/null || true)
case "$blas" in
    *openblas*|*mkl*|*blis*) ;;
    *) echo "refusing to run: NumPy's BLAS is '${blas:-unknown}' (need OpenBLAS / MKL / BLIS)" >&2; exit 2 ;;
esac
{
echo "== Mapal vs multi-threaded NumPy and Mojo =="
echo "blas:    $blas"
echo "machine: $(lscpu | sed -n 's/^Model name: *//p') · $(nproc) logical"
echo "numpy:   $("$PYTHON" -c 'import numpy;print(numpy.__version__)') / $("$PYTHON" -c "import numpy;print(numpy.__config__.show(mode='dicts')['Build Dependencies']['blas']['name'])")"
echo "mojo:    ${MOJO_SKIP:-$("$MOJO" --version 2>/dev/null | head -1)}"
echo "clang:   $(clang --version | head -1)"
echo "git:     $(git -C "$ROOT" rev-parse --short HEAD) · CYCLES=$CYCLES · threads ${THREADS[*]}"
} | tee "$OUTDIR/header.txt"

src_of() { case $1 in mm) echo "$ROOT/benches/matmul/matmul$2_cap_f32.mapal" ;; *) echo "$ROOT/benches/nn/$1_$2.mapal" ;; esac; }
np_cmd() { case $1 in mm) echo "$ROOT/benches/matmul/numpy_bench.py $2 1" ;; *) echo "$ROOT/benches/nn/nn_numpy.py $1 $2 1" ;; esac; }
mojo_cmd() { case $1 in mm) echo "$OUTDIR/bin/mojo_matmul $2 1" ;; *) echo "$OUTDIR/bin/nn_mojo $1 $2 1" ;; esac; }

echo "-- emit + build"
for w in "${WORK[@]}"; do
    s=${w%%:*}; n=${w#*:}
    "$EMIT" "$(src_of "$s" "$n")" - --rewrite "--target=$TARGET" --contract > "$OUTDIR/bin/$s$n.ll"
    clang -O2 -march=native -ffp-contract=fast "$OUTDIR/bin/$s$n.ll" "$RT" -lpthread -ldl -lm -o "$OUTDIR/bin/$s$n" 2>/dev/null
done
if [ -z "$MOJO_SKIP" ]; then
    : > "$OUTDIR/log/mojo_build.txt"
    for m in matmul/mojo_matmul nn/nn_mojo; do
        "$MOJO" build -O3 "$ROOT/benches/$m.mojo" -o "$OUTDIR/bin/${m#*/}" 2>> "$OUTDIR/log/mojo_build.txt" ||
            { MOJO_SKIP="mojo build of $m.mojo failed (log/mojo_build.txt)"; break; }
    done
fi
[ -z "$MOJO_SKIP" ] || echo "mojo legs SKIPPED: $MOJO_SKIP" | tee "$OUTDIR/mojo_skipped.txt"
if [ -z "$MOJO_SKIP" ]; then
    pool=$(env MODULAR_ENABLE_AFFINITY=1 "$OUTDIR/bin/mojo_matmul" 64 1 2>/dev/null | sed -n 's/.* pool=\([0-9]*\).*/\1/p')
    for t in "${THREADS[@]}"; do [ "$t" != "$pool" ] || MOJO_PIN=$t; done
    pin="no pinned leg (not one of the thread counts)"; [ -z "$MOJO_PIN" ] || pin="leg mojo-${MOJO_PIN}p"
    echo "mojo:    pinned pool (MODULAR_ENABLE_AFFINITY=1) ${pool:-?} workers: $pin" | tee -a "$OUTDIR/header.txt"
fi

# Mapal prints its values and `iter ms=`; numpy_bench.py / mojo_matmul print `.. N=<n> <ms> ms .. c0=<v> clast=<v>`;
# nn_numpy.py / nn_mojo print `iter ms=` and one value a line.
mapal_vals() { "$@" | grep -v '^iter ms=' | tr '\n' ' '; }
np_vals() { "$@" | sed -n -e 's/.*c0=\([-0-9.e+]*\) clast=\([-0-9.e+]*\).*/\1 \2/p' -e '/^[-0-9.e+]*$/p' | tr '\n' ' '; }
ms_of() { "$@" 2>/dev/null | sed -n -e 's/.* N=[0-9]* \([0-9.]*\) ms.*/\1/p' -e 's/^iter ms=//p' | head -1; }
echo "== value gate =="
for w in "${WORK[@]}"; do
    s=${w%%:*}; n=${w#*:}
    last=${THREADS[${#THREADS[@]} - 1]}
    ref=$(np_vals env OPENBLAS_NUM_THREADS=$last OMP_NUM_THREADS=$last $PYTHON $(np_cmd "$s" "$n"))
    legs=()
    for t in "${THREADS[@]}"; do
        legs+=("mapal-$t=$(mapal_vals env MAPAL_PAR=$t "$OUTDIR/bin/$s$n")")
        [ "$t" = "$last" ] || legs+=("numpy-$t=$(np_vals env OPENBLAS_NUM_THREADS=$t OMP_NUM_THREADS=$t $PYTHON $(np_cmd "$s" "$n"))")
        [ -n "$MOJO_SKIP" ] || legs+=("mojo-$t=$(np_vals env THREADS=$t $(mojo_cmd "$s" "$n") 2>> "$OUTDIR/log/mojo_run.txt")")
        [ "$t" != "$MOJO_PIN" ] ||
            legs+=("mojo-${t}p=$(np_vals env THREADS=$t MODULAR_ENABLE_AFFINITY=1 $(mojo_cmd "$s" "$n") 2>> "$OUTDIR/log/mojo_run.txt")")
    done
    "$PYTHON" -c '
import sys
name, ref, legs = sys.argv[1], sys.argv[2], sys.argv[4:]
b = [float(x) for x in ref.split()]
worst, bad = 0.0, []
for leg in legs:
    k, _, v = leg.partition("=")
    a = [float(x) for x in v.split()]
    if not b or len(a) != len(b):
        bad.append(f"{k} count [{v.strip()}]")
        continue
    e = max(abs(x - y) / max(abs(y), 1.0) for x, y in zip(a, b))
    worst = max(worst, e)
    if e > 1e-3:
        bad.append(f"{k} rel {e:.2e} [{v.strip()}]")
if bad:
    sys.exit(f"MISMATCH {name} against numpy-{sys.argv[3]} [{ref.strip()}]: " + "; ".join(bad))
names = " ".join(l.partition("=")[0] for l in legs)
print(f"{name:<9} values OK  max rel {worst:.2e}  [{ref.strip()}]  ({names} against numpy-{sys.argv[3]})")
' "$s$n" "$ref" "$last" "${legs[@]}"
done | tee "$OUTDIR/gate.txt"

L="$OUTDIR/log"; rm -f "$L"/S_*
echo "== timing: $CYCLES interleaved cycles =="
for ((c = 0; c < CYCLES; ++c)); do
    for w in "${WORK[@]}"; do
        s=${w%%:*}; n=${w#*:}
        for t in "${THREADS[@]}"; do
            v=$(env MAPAL_PAR=$t "$OUTDIR/bin/$s$n" 2>/dev/null | sed -n 's/^iter ms=//p' | head -1)
            [ -n "$v" ] && echo "$v" >> "$L/S_$s${n}_mapal-$t"
            v=$(ms_of env OPENBLAS_NUM_THREADS=$t OMP_NUM_THREADS=$t $PYTHON $(np_cmd "$s" "$n"))
            [ -n "$v" ] && echo "$v" >> "$L/S_$s${n}_numpy-$t"
            if [ -z "$MOJO_SKIP" ]; then
                v=$(ms_of env THREADS=$t $(mojo_cmd "$s" "$n"))
                [ -n "$v" ] && echo "$v" >> "$L/S_$s${n}_mojo-$t"
            fi
            if [ "$t" = "$MOJO_PIN" ]; then
                v=$(ms_of env THREADS=$t MODULAR_ENABLE_AFFINITY=1 $(mojo_cmd "$s" "$n"))
                [ -n "$v" ] && echo "$v" >> "$L/S_$s${n}_mojo-${t}p"
            fi
        done
    done
    printf '.' >&2
done
echo >&2
"$PYTHON" - "$L" "$OUTDIR/numpy-mt.json" "$ROOT/benches/local" "${THREADS[*]}" <<'PY' | tee "$OUTDIR/summary.md"
import json, pathlib, sys
L, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
sys.path.insert(0, sys.argv[3]); import stats
T = sys.argv[4].split()
NAME = {"mm": "matrix multiply {n}²", "nn2": "2-layer network, width {n}", "nn4": "4-layer network, width {n}"}
SIDES = [("mapal", "Mapal"), ("numpy", "NumPy")] + ([("mojo", "Mojo")] if any(L.glob("S_*_mojo-*")) else [])
# Legs `<side>-<t>`, and Mojo's `mojo-<t>p` (its pinned physical-core pool at t) where the run made one.
LEGS = [(k, f"{k}-{t}{p}") for k, _ in SIDES for t in T for p in ("", "p") if p == "" or any(L.glob(f"S_*_{k}-{t}p"))]
threads_of = lambda leg: int(leg.split("-")[1].rstrip("p"))
pinned = lambda leg: leg.endswith("p")
rows = []
print(f"ms, median of interleaved runs; each side at its better of {' / '.join(T)} threads (Mojo also pinned where")
print("a leg says so). Ratio = competitor ÷ Mapal (> 1 = Mapal faster), [95 % bootstrap interval], Mann–Whitney p;")
print("a verdict only when the interval excludes 1 and p < 0.05.\n")
LABEL = dict(SIDES)
cols = [f"{LABEL[k]} {threads_of(x)}" + (" pinned" if pinned(x) else "") for k, x in LEGS]
cmp_cols = [label for k, label in SIDES[1:]]
print("| workload | " + " | ".join(cols) + " | " + " | ".join(f"{c} ÷ Mapal" for c in cmp_cols) + " |")
print("| --- | " + " | ".join("---:" for _ in cols) + " | " + " | ".join("---" for _ in cmp_cols) + " |")
for w in ["mm1024", "mm2048", "mm4096", "nn2512", "nn4512", "nn21024", "nn41024", "nn22048", "nn42048"]:
    s = {f.name.split("_", 2)[2]: [float(x) for x in f.read_text().split()] for f in L.glob(f"S_{w}_*")}
    s = {k: v for k, v in s.items() if v}
    best = {k: min((x for j, x in LEGS if j == k and x in s), key=lambda x: stats.median(s[x]), default=None)
            for k, _ in SIDES}
    m = best["mapal"]
    kind = "mm" if w.startswith("mm") else w[:3]
    name = NAME[kind].format(n=w[len(kind):])
    cells = [f"{stats.median(s[x]):.3f}" if x in s else "–" for _, x in LEGS]
    row = {"name": name, "mapal_threads": threads_of(m) if m else None,
           "median_ms": {k: stats.median(v) for k, v in s.items()}, "samples_ms": s}
    verdicts = []
    for k, label in SIDES[1:]:
        if not (m and best[k]):
            verdicts.append("–")
            continue
        c = stats.compare(s[best[k]], s[m])
        th = threads_of(best[k])
        pin = ", pinned" if pinned(best[k]) else ""
        note = f"Mapal {threads_of(m)}, NumPy {th} threads" if k == "numpy" else f"{label} {th} threads{pin}"
        verdicts.append(f"{stats.fmt(c)} ({note})")
        row["compare" if k == "numpy" else f"compare_{k}"] = c
        row[f"{k}_threads"] = th
        if k == "mojo":
            row["mojo_pinned"] = pinned(best[k])
    print(f"| {name} | " + " | ".join(cells) + " | " + " | ".join(verdicts) + " |")
    rows.append(row)
out.write_text(json.dumps({"stat": "median of interleaved runs; bootstrap 95 % interval; Mann–Whitney",
                           "threads": [int(t) for t in T], "workloads": rows}, indent=1))
PY
