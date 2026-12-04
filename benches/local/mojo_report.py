#!/usr/bin/env python3
"""Mapal vs the Mojo families (MAX graph, hand Mojo) on the RTX 5080: a view over matrix.py's output, adding only the
interval the GPU suite's level band does not give.

Pairing, precision classes, bf16 twins and per-step decode rows are matrix.py's (`rows_for`) — this script re-derives
none of them. Per row it
takes the Mojo legs among the row's legs at its precision (`every_leg`, families `max` / `mojo` by `cfam`), the
fastest of them (a careful Mojo programmer picks the best form), and the fastest non-Mojo leg of the same session.
From the raw samples (Mapal: the probe reps of arm `on`, PROBE_REPS=30; a leg: its 30 `samples=`) it gives the
ratio of medians, its 95 % bootstrap interval and the Mann–Whitney p (stats.py). Verdict (stats.py's rule): a side
is faster only when the interval excludes 1 AND p < 0.05, else "no clear difference"; the published suite's rule
(level = within the row's null or 5 %, matrix.py `verdict`) is shown beside it. Ratio = Mapal ÷ leg, the suite's
direction (below 1: Mapal faster). No averages: faster, no clear difference and slower are listed apart.

usage: mojo_report.py <matrix.json of this round> <out.md> <out.json> <results file>...
"""
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matrix  # noqa: E402
import stats  # noqa: E402

SAMPLES = re.compile(r'^comp prog=(\S+) leg=(\S+) .*?within=yes.*?samples=([\d.,eE+-]+)')
LINE = re.compile(r'^comp prog=(\S+) leg=(\S+) family=(\S+) prec=(\S+) n=\d+ .*?med_ms=([\d.]+) .*?within=(\w+)')
MOJO = ('max', 'mojo')


def samples(paths):
    mapal, legs, lines = defaultdict(list), {}, {}
    for p in paths:
        for line in open(p, errors='replace'):
            if (m := matrix.PROBE.match(line)) and m[2] == 'on':
                mapal[m[1]].append(float(m[3]))
            elif (m := matrix.CELL.match(line)) and m[1] == m[2]:
                mapal[m[1]].append(float(m[3]))
            elif m := SAMPLES.match(line):
                legs[(matrix.unpv(m[1]), m[2])] = [float(x) for x in m[3].split(',') if x]
            if (m := LINE.match(line)) and matrix.cfam(m[2]) in MOJO:
                lines[(matrix.unpv(m[1]), m[2])] = (m[4], float(m[5]), m[6] == 'yes')
    return mapal, legs, lines


def f4(x):
    return '—' if x is None else f'{x:.4g}'


def main(argv):
    if len(argv) < 4:
        sys.exit(__doc__)
    rows = [r for r in json.load(open(argv[0]))['rows'] if r['part'] == 'rtx-5080']
    mapal, legs, lines = samples(argv[3:])
    out = []
    for r in rows:
        w = r['workload']
        prog = w if re.match(r'mm_\d+x', w) else 'pt_' + w
        src = 'pt_' + r['legs_from'] if r.get('legs_from') else prog
        ev = r.get('every_leg', {})
        mojo = {k: v[0] for k, v in ev.items() if matrix.cfam(k) in MOJO and not v[1]}
        other = {k: v for k, v in (r.get('legs') or {}).items() if matrix.cfam(k) not in MOJO}
        failed = {k: v[1] for k, v in ev.items() if matrix.cfam(k) in MOJO and v[1]}
        row = dict(workload=w, family=r['family'], precision=r['precision'], unit=r['unit'], mapal_ms=r['mapal_ms'],
                   null=r['null'], mojo_legs=mojo, mojo_failed=failed,
                   other_best_ms=min(other.values()) if other else None,
                   other_best_leg=min(other, key=other.get) if other else None)
        if mojo:
            leg = min(mojo, key=mojo.get)
            ratio = r['mapal_ms'] / mojo[leg]
            row.update(leg=leg, leg_ms=mojo[leg], ratio=ratio, suite_verdict=matrix.verdict(ratio, r['null']),
                       verdict='no samples')
            a = mapal.get(prog, [])
            b = next((legs[(t, leg)] for t in (prog, src, *matrix.twins(prog)) if (t, leg) in legs), [])
            if len(a) >= 3 and len(b) >= 3:
                q, lo, hi = stats.ratio_ci(a, b)
                pv = stats.mann_whitney_p(a, b)
                v = ('win' if hi < 1 and pv < stats.ALPHA else 'loss' if lo > 1 and pv < stats.ALPHA else 'even')
                row.update(lo=lo, hi=hi, p=pv, n=[len(a), len(b)], verdict=v)
        out.append(row)
    json.dump({'rows': out}, open(argv[2], 'w'), indent=1)
    L = ['# Mapal vs Mojo / MAX — RTX 5080 (one session)', '',
         'Ratio = Mapal ÷ the fastest Mojo leg at the row\'s precision (below 1: Mapal faster), ratio of medians, '
         '[95 % bootstrap interval], Mann–Whitney p (Mapal: 30 probe runs; a leg: 30 reps). A side is faster only when '
         'the interval excludes 1 and p < 0.05. "suite rule" = the published suite\'s verdict on the same ratio (level: '
         'within the row\'s measured null or 5 %). "best other" = the fastest non-Mojo leg of the same session at the '
         'row\'s precision. No averages.', '']
    timed = [x for x in out if 'leg' in x]
    for v, title in (('win', 'Mapal faster'), ('even', 'No clear difference'), ('loss', 'Mapal slower'),
                     ('no samples', 'No samples (no interval)')):
        sel = sorted((x for x in timed if x['verdict'] == v), key=lambda x: (x['family'], x['workload']))
        L += [f'## {title}: {len(sel)} rows', '',
              '| row | prec | Mapal | fastest Mojo leg | leg | Mapal ÷ Mojo [95 %] | p | suite rule | best other (leg) '
              '| Mapal ÷ other |',
              '| --- | --- | ---: | --- | ---: | --- | ---: | --- | --- | ---: |']
        for x in sel:
            ci = f" [{x['lo']:.2f}, {x['hi']:.2f}]" if 'lo' in x else ''
            p = '' if 'p' not in x else 'p<0.001' if x['p'] < 0.001 else f"{x['p']:.3f}"
            ob = x['other_best_ms']
            vs_other = f"{x['mapal_ms'] / ob:.2f}" if ob else ''
            L.append(f"| {x['workload']} | {x['precision']} | {f4(x['mapal_ms'])} | {x['leg']} | {f4(x['leg_ms'])} | "
                     f"{x['ratio']:.2f}{ci} | {p} | {x['suite_verdict']} | {f4(ob)} ({x['other_best_leg'] or '—'}) | "
                     f"{vs_other} |")
        L.append('')
    L += ['## Not like for like (reference only, never a verdict)', '',
          'Mojo legs whose realized precision (`prec=`, from the launched kernels) is not the row\'s: e.g. MAX\'s f32 '
          'matmuls run on TF32 tensor cores on this GPU with no opt-out, so its plain leg on an f32 GEMM row is a TF32 '
          'time.', '', '| row | prec | Mapal | leg | leg prec | gate | leg ms | Mapal ÷ leg |', '| --- | --- | ---: | --- | --- | --- | ---: | ---: |']
    for r in sorted(rows, key=lambda r: (r['family'], r['workload'])):
        w = r['workload']
        prog = w if re.match(r'mm_\d+x', w) else 'pt_' + w
        fair = matrix.FAIR[r['precision']]
        s = matrix.per(w)
        for (stem, leg), (lp, ms, ok) in sorted(lines.items()):
            if stem == prog and matrix.leg_prec(leg, (0, 0, 0, 0, lp)) != fair:
                L.append(f"| {w} | {r['precision']} | {f4(r['mapal_ms'])} | {leg} | {lp} | {'yes' if ok else 'outside'} | "
                         f"{f4(ms / s)} | {r['mapal_ms'] / (ms / s):.2f} |")
    L.append('')
    none = sorted(x['workload'] for x in out if 'leg' not in x)
    L += [f'## No Mojo leg at the row\'s precision: {len(none)} rows', '', ', '.join(f'`{w}`' for w in none) or '—', '']
    Path(argv[1]).write_text('\n'.join(L) + '\n')
    print(f'wrote {argv[1]}, {argv[2]}: {len(timed)} rows with a Mojo leg, {len(none)} without')


if __name__ == '__main__':
    main(sys.argv[1:])
