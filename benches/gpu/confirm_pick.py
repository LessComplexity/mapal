#!/usr/bin/env python3
"""sweep-runtime-2: a tuned pick confirmed in its program (the tune's in-context step, fp8-leftovers M3).

The trial (`mapal_choice.h`) times a site's candidates alone: back to back, the L2 evicted where the site's operand
lives in DRAM. Its pick can still lose inside the program — the kernels around the site, the clock the whole
program holds — and two sessions' trials can pick differently on equal code (integration: `llm_dec_b32_l2048`
4.7 % slower on one site's candidate 3 against 0, three such rows). This step runs the program itself with the
pick against the same wisdom with that site's candidate 0 (one appended line: the last line of a key wins), in
alternating pairs (0, w), (w, 0), ... of whole processes, and keeps the pick only where the program is faster
with it. Otherwise candidate 0 — the rules' plan, the same in every session — is appended to the wisdom.

endcheck-regressions: the decision is the pairs' interval, not three pairs' median. A pair's two processes are
adjacent, so a clock state that holds over several processes cancels in its ratio w / 0; from CONFIRM_MIN pairs
on, after each pair, the exact signed-rank interval of the log ratios at CONFIRM_LEVEL (paired.py: Hodges-Lehmann,
distribution-free — one disturbed process moves it by one Walsh rank) decides:
  revert  its lower end lies above 1 - CONFIRM_MARGIN: the pick gains less than the margin (equal within it, or
          slower) — candidate 0, the rules' plan the same in every session, stays the default;
  keep    else, the whole interval lies below 1: the program is faster with the pick (by more than the margin
          somewhere inside the interval);
  else    another pair, up to CONFIRM_MAX pairs; there, revert.
The interval is looked at after every pair, so a look's level is above one decision's: at 99 % a look over 8-24
pairs a null pick is kept at most 2.2 % of the time (0.7 % when timed tightly) and a 1 % loss 0.4 %, against 8 %
and 2 % at 95 % a look over 6-21 (endcheck-regressions phase2/confirm/sim.py, sim-8-24-0.99.txt). Three pairs and
a 1 % margin on their median reverted a 7-9 % pick of a 40 us program in 2 of 30 repeats (its single-process
`iter ms` moves +-10 %, 20 of 90 pair ratios >= 0.99) and read a 1.2 % pick as 0.5 % (`llm_dec_b1_l8192_bf16`,
endcheck-regressions.md).

The tuned arm this step leaves is the harness's (the trial in `mapal_choice.h`, then this step and its challenger);
a program tuned alone by MAPAL_GPU_TUNE keeps the trial's own picks (its 3 % margin), as before this step existed.

usage: confirm_pick.py <exe> <wisdom dir> <key:pick:src>...   (box_run.sh, after a stem's tune run; CONFIRM=0: off)
env:   the program's own (MAPAL_PTX, ...); CONFIRM_MARGIN (default 0.005), CONFIRM_LEVEL (default 0.99: a look's
       two-sided level), CONFIRM_MIN (default 8: the fewest pairs an exact 99 % interval exists for), CONFIRM_MAX
       (default 24); CONFIRM_PAIRS=<n> fixes both at n (a measurement override); CONFIRM_SCREEN (default 0.01): a
       trial that kept candidate 0 is challenged by its fastest candidate where the trial timed that one at least
       this much faster (the trial's 3 % margin flips between sessions on a candidate sitting at it); 0: off
prints one line per decided key: `confirm key=<k> pick=<w>[ challenge] pairs=<r1,..> est=<e> ci=<lo>,<hi> n=<n>
keep|revert` (a challenger kept is the wisdom's pick; reverted, candidate 0 is appended)
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paired import paired_ratio  # noqa: E402

ITER = re.compile(r'iter ms=([0-9.]+)')


def wisdom_line(wdir, key):
    """The file holding `key` and its last line's fields (the decision the program reads)."""
    found = None
    for f in sorted(Path(wdir).glob('wisdom-*.tsv')):
        for line in f.read_text().splitlines():
            x = line.split('\t')
            if len(x) >= 4 and x[0] == key:
                found = (f, x)
    return found


def run(exe, wdir):
    env = dict(os.environ, MAPAL_WISDOM=str(wdir), MAPAL_GPU_TUNE='0', MAPAL_GPU_PICK='auto')
    env.pop('MAPAL_GPU_TRACE', None)
    out = subprocess.run([exe], env=env, capture_output=True, text=True).stdout
    m = ITER.search(out)
    if not m:
        raise SystemExit(f'confirm: no `iter ms=` from {exe}')
    return float(m.group(1))


def decide(ratios, margin, lo_n, hi_n, level=0.99):
    """The pairs' verdict so far: 'keep', 'revert', or None (another pair); with the estimate and interval."""
    if len(ratios) < lo_n:
        return None, None, None, None
    est, lo, hi, _ = paired_ratio(ratios, [1.0] * len(ratios), level)
    if lo is None:
        # Fewer pairs than an interval needs (a CONFIRM_PAIRS override): their median under the margin, most agreeing.
        if len(ratios) < hi_n:
            return None, est, lo, hi
        med = sorted(ratios)[len(ratios) // 2]
        keep = med < 1 - margin and sum(r < 1 for r in ratios) * 2 > len(ratios)
        return ('keep' if keep else 'revert'), est, lo, hi
    # A gain under the margin (equal, or slower) reverts first: a sub-margin gain kept would be the next session's
    # flip on equal code — the class of row this step exists for.
    if lo > 1 - margin:
        return 'revert', est, lo, hi
    if hi < 1:
        return 'keep', est, lo, hi
    return (None if len(ratios) < hi_n else 'revert'), est, lo, hi


def challenger(x, screen):
    """A trial that kept candidate 0: its fastest candidate by the trial's minima, where that is at least `screen`
    under candidate 0's (None: no such candidate, or a line without minima: a revert's)."""
    n = int(x[2])
    try:
        mins = [int(v) for v in x[5:5 + n]]
    except ValueError:
        return None
    if len(mins) < 2 or mins[0] <= 0:
        return None
    j = min(range(1, len(mins)), key=lambda i: mins[i])
    return j if mins[j] < mins[0] * (1 - screen) else None


def confirm(exe, wdir, key, margin, lo_n, hi_n, screen=0.0, level=0.99):
    hit = wisdom_line(wdir, key)
    if not hit:
        return f'confirm key={key} absent'
    f, x = hit
    pick = int(x[3])
    challenge = ''
    if pick == 0:
        # endcheck-regressions: the trial's margin (3 % on candidates timed alone) flips between sessions on a
        # candidate sitting at it (llm_dec_b1_l8192_bf16: 2.9 % one session, 1.0 % the next); a candidate the trial
        # times `screen` faster is decided here, in its program, by the pairs' interval.
        j = challenger(x, screen) if screen > 0 else None
        if j is None:
            return f'confirm key={key} pick=0 keep'
        # A decision line without the trial's minima (as a revert's): the trial stays the key's (evidence.py).
        with open(f, 'a') as o:
            o.write('\t'.join([x[0], x[1], x[2], str(j), '0']) + '\n')
        pick, challenge = j, ' challenge'
    zero = '\t'.join([x[0], x[1], x[2], '0', '0']) + '\n'
    with tempfile.TemporaryDirectory() as tmp:
        for g in Path(wdir).glob('wisdom-*.tsv'):
            shutil.copy(g, Path(tmp) / g.name)
        with open(Path(tmp) / f.name, 'a') as o:
            o.write(zero)
        ratios = []
        verdict = None
        while verdict is None:
            order = [('0', tmp), ('w', wdir)] if len(ratios) % 2 == 0 else [('w', wdir), ('0', tmp)]
            t = {arm: run(exe, d) for arm, d in order}
            ratios.append(t['w'] / t['0'])
            verdict, est, lo, hi = decide(ratios, margin, lo_n, hi_n, level)
    if verdict == 'revert':
        with open(f, 'a') as o:
            o.write(zero)
    rs = ','.join(f'{r:.3f}' for r in ratios)
    ci = 'none' if lo is None else f'{lo:.3f},{hi:.3f}'
    return f'confirm key={key} pick={pick}{challenge} pairs={rs} est={est:.3f} ci={ci} n={len(ratios)} {verdict}'


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    exe, wdir = argv[0], argv[1]
    margin = float(os.environ.get('CONFIRM_MARGIN', '0.005'))
    level = float(os.environ.get('CONFIRM_LEVEL', '0.99'))
    lo_n = int(os.environ.get('CONFIRM_MIN', '8'))
    hi_n = max(lo_n, int(os.environ.get('CONFIRM_MAX', '24')))
    if os.environ.get('CONFIRM_PAIRS'):
        lo_n = hi_n = int(os.environ['CONFIRM_PAIRS'])
    screen = float(os.environ.get('CONFIRM_SCREEN', '0.01'))
    for item in argv[2:]:
        key, pick, src = (item.split(':') + ['', ''])[:3]
        if src != 'trial' or not pick.isdigit() or (int(pick) == 0 and screen <= 0):
            continue
        line = confirm(exe, wdir, key, margin, lo_n, hi_n, screen, level)
        if not line.endswith('pick=0 keep'):
            print(line, flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
