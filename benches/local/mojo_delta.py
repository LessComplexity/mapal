#!/usr/bin/env python3
"""Before → after of the Mojo comparison: two mojo_report.py JSONs (each from its own timed session) and the raw
results files of both sessions, per row.

Per row: Mapal's median before and after with the ratio's 95 % bootstrap interval and Mann–Whitney p (stats.py; the
samples are each session's probe runs of arm `on`), and Mapal ÷ the fastest like-for-like Mojo leg before and after
(each session's own Mojo legs; mojo_report.py's verdict rule). No averages: rows are listed by family, the counts of
verdicts apart.

endcheck-regressions: beside it, before ÷ after at arm `rules` (candidate 0 on every site: the code, the same plan in
every session) — a row slower at `on` but not at `rules` moved by its tuned picks, not its code (three of the 2026-11-30
end check's eight slower rows). A slower row is re-timed with both sessions' bundles in one session (ABBA) before it is
called a regression: two sessions a day apart differ by the GPU's clock states alone (1-3 % on compute-bound rows).

usage: mojo_delta.py <before mojo-gpu.json> <after mojo-gpu.json> <out.md> <out.json> --before <results...> --after <results...>
"""
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matrix  # noqa: E402
import stats  # noqa: E402


def mapal_samples(paths, arm='on'):
    out = defaultdict(list)
    for p in paths:
        for line in open(p, errors='replace'):
            if (m := matrix.PROBE.match(line)) and m[2] == arm:
                out[m[1]].append(float(m[3]))
            elif (m := matrix.CELL.match(line)) and m[1] == m[2]:
                out[m[1]].append(float(m[3]))
    return out


def main(argv):
    i_b, i_a = argv.index('--before'), argv.index('--after')
    bj, aj, out_md, out_json = argv[:4]
    before_files, after_files = argv[i_b + 1:i_a], argv[i_a + 1:]
    B = {r['workload']: r for r in json.load(open(bj))['rows']}
    A = {r['workload']: r for r in json.load(open(aj))['rows']}
    sb, sa = mapal_samples(before_files), mapal_samples(after_files)
    rb, ra = mapal_samples(before_files, 'rules'), mapal_samples(after_files, 'rules')
    rows = []
    for w in sorted(set(B) | set(A)):
        b, a = B.get(w, {}), A.get(w, {})
        prog = w if w.startswith('mm_') else 'pt_' + w
        s = matrix.per(w)
        x, y = [v / s for v in sb.get(prog, [])], [v / s for v in sa.get(prog, [])]
        row = dict(workload=w, family=(a or b).get('family'), precision=(a or b).get('precision'),
                   mapal_before=b.get('mapal_ms'), mapal_after=a.get('mapal_ms'),
                   vs_mojo_before=b.get('ratio'), vs_mojo_after=a.get('ratio'),
                   verdict_before=b.get('verdict'), verdict_after=a.get('verdict'),
                   leg_before=b.get('leg'), leg_after=a.get('leg'))
        if len(x) >= 3 and len(y) >= 3:
            r, lo, hi = stats.ratio_ci(x, y)  # before ÷ after: > 1 = faster now
            p = stats.mann_whitney_p(x, y)
            row.update(speedup=r, lo=lo, hi=hi, p=p,
                       change='faster' if lo > 1 and p < stats.ALPHA else 'slower' if hi < 1 and p < stats.ALPHA
                       else 'no clear change')
        x, y = [v / s for v in rb.get(prog, [])], [v / s for v in ra.get(prog, [])]
        if len(x) >= 3 and len(y) >= 3:
            r, lo, hi = stats.ratio_ci(x, y)
            row.update(rules_speedup=r, rules_lo=lo, rules_hi=hi)
        rows.append(row)
    json.dump({'rows': rows}, open(out_json, 'w'), indent=1)
    f4 = lambda v: '—' if v is None else f'{v:.4g}'  # noqa: E731
    f2 = lambda v: '—' if v is None else f'{v:.2f}'  # noqa: E731
    L = ['# Mapal vs Mojo — before and after the gap fixes (RTX 5080)', '',
         'Mapal before ÷ after: the ratio of medians of each session\'s 30 probe runs, 95 % bootstrap interval, Mann–'
         'Whitney p (> 1 = faster now; "faster" / "slower" only when the interval excludes 1 and p < 0.05). Mapal ÷ '
         'Mojo: the fastest like-for-like Mojo / MAX leg of each session (below 1 = Mapal faster), its verdict by '
         'interval + Mann–Whitney. No averages. Arm `on` is tuned by the harness (the runtime trial, then '
         '`confirm_pick.py`: each pick confirmed in its program, a trial that kept candidate 0 challenged; a '
         'program tuned alone by `MAPAL_GPU_TUNE=1` keeps the trial\'s picks); arm `rules` is candidate 0 on every '
         'site (the code).', '']
    ch = Counter(r.get('change', 'no samples') for r in rows)
    vb = Counter(r['verdict_before'] for r in rows if r['verdict_before'])
    va = Counter(r['verdict_after'] for r in rows if r['verdict_after'])
    L += ['| | count |', '| --- | ---: |']
    L += [f"| Mapal faster now than before | {ch['faster']} |", f"| no clear change | {ch['no clear change']} |",
          f"| Mapal slower now than before | {ch['slower']} |", f"| no samples | {ch['no samples']} |",
          f"| vs Mojo before: Mapal faster / no clear difference / slower | {vb['win']} / {vb['even']} / {vb['loss']} |",
          f"| vs Mojo after: Mapal faster / no clear difference / slower | {va['win']} / {va['even']} / {va['loss']} |", '']
    L += ['| row | prec | Mapal before → after ms | before ÷ after [95 %] | p | change | at `rules` (candidate 0) |'
          ' Mapal ÷ Mojo before → after | verdict before → after |', '| --- | --- | --- | --- | ---: | --- | --- | --- | --- |']
    for r in sorted(rows, key=lambda r: (r['family'] or '', r['workload'])):
        ci = f"{r['speedup']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}]" if 'speedup' in r else '—'
        p = '' if 'p' not in r else 'p<0.001' if r['p'] < 0.001 else f"{r['p']:.3f}"
        rc = f"{r['rules_speedup']:.2f} [{r['rules_lo']:.2f}, {r['rules_hi']:.2f}]" if 'rules_speedup' in r else '—'
        L.append(f"| {r['workload']} | {r['precision']} | {f4(r['mapal_before'])} → {f4(r['mapal_after'])} | {ci} | {p} | "
                 f"{r.get('change', '—')} | {rc} | {f2(r['vs_mojo_before'])} → {f2(r['vs_mojo_after'])} | "
                 f"{r['verdict_before'] or '—'} → {r['verdict_after'] or '—'} |")
    Path(out_md).write_text('\n'.join(L) + '\n')
    print(f'wrote {out_md}: {dict(ch)}; vs Mojo before {dict(vb)} after {dict(va)}')


if __name__ == '__main__':
    main(sys.argv[1:])
