#!/bin/bash
# model-scale: one timed run per program, for the natural forms whose shipped placement runs the attention on the host
# (model-scale.md findings 2-4: 45 s - 9 min per run, so box_run.sh's value gates over every site candidate, tune
# run and repetitions would take hours). Same machine protocol as model_scale_run.sh (bench lock, the timed CPUs idle and
# pinned, no game, Tctl < 85 C). The values answer to the `_pv` twin's exact-face oracle (`tiles/<twin>_x.expect`,
# the device's exact face: the twins compute the same function, only the RoPE indices are written otherwise)
# within ADR-0040 D2's bound (value_gate.py, `tiles/<stem>.kmax`); a stem without a twin oracle prints `gate=none`.
# usage: model_scale_once.sh <bundle> <results dir> <stem>...   -> <results>/once-rtx-5080.txt
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
B=$(cd "$1" && pwd); R=$2; shift 2
LOCK=${BENCH_LOCK:?BENCH_LOCK=<the shared bench lock file>}
CPUS=${CPUS:-0-7}
mkdir -p "$R"; R=$(cd "$R" && pwd); LOG=$R/once-rtx-5080.txt
. "$(dirname "$0")/timed_cpus.sh"  # busy (over $CPUS), cppc (the set's per-core clock ceiling)
tctl() { sensors 2>/dev/null | awk '/^Tctl/ { gsub(/[+°C]/, "", $2); print int($2) }'; }
why_not() {
    pgrep -x MapleStory.exe > /dev/null && { echo "MapleStory.exe running"; return; }
    local t; t=$(tctl); [ "${t:-99}" -lt 85 ] || { echo "Tctl=${t}C"; return; }
    local u; u=$(busy); [ "$u" -lt 10 ] || echo "cpu$CPUS busy=${u}%"
}
cd "$B" || exit 1
exec 9> "$LOCK"
for s in "$@"; do
    cc "rtx-5080/$s.host.o" mapal_gpu.c libmapal_rt.a -I/opt/cuda/include -L/opt/cuda/lib64/stubs -lcuda -lpthread -ldl \
        -lm -o "once_$s" || { echo "once prog=$s LINK FAILED" | tee -a "$LOG"; continue; }
    while :; do
        w=$(why_not); [ -z "$w" ] || { echo "waiting: $w"; sleep 30; continue; }
        flock 9; w=$(why_not); [ -z "$w" ] && break
        flock -u 9; sleep 30
    done
    c0="tctl=$(tctl)C cpu${CPUS}_busy=$(busy)% cppc=$(cppc)"
    got=$(MAPAL_WISDOM=$B/wisdom MAPAL_GPU_TUNE=0 MAPAL_PTX="rtx-5080/$s.ptx" taskset -c "$CPUS" "./once_$s" 2>/dev/null | tr '\n' ' ')
    rc=$?
    flock -u 9
    vals=${got%%iter ms=*}; twin=${s}_pv; g=none
    if [ -s "tiles/${twin}_x.expect" ] && [ -s "tiles/$s.kmax" ]; then
        # The twin's composed bound where the bundle made one (`_xbound.expect`, as box_run.sh): it decides a value
        # past the range the K form leaves unchecked.
        xb=(); [ -s "tiles/${twin}_xbound.expect" ] && xb=(--bound "tiles/${twin}_xbound.expect")
        g=$(python3 value_gate.py "tiles/${twin}_x.expect" "$vals" "$(cat "tiles/$s.kmax")" ${xb[@]+"${xb[@]}"}) \
            && g="pass ($g)" || g="FAIL ($g)"
    fi
    echo "once prog=$s rc=$rc out=[$got] gate=$g K=$(cat "tiles/$s.kmax" 2>/dev/null) $c0" | tee -a "$LOG"
done
