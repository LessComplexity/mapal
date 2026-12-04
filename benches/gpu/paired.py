"""endcheck-regressions: the paired interval of A/B timings taken back to back (ABBA pairs, one process each).

A pair's two runs are adjacent, so the machine's slow drift (a clock state that holds over several processes: the
RTX 5080's 2655 and 2880 MHz modes) cancels in its ratio; a bootstrap of the two arms' medians apart does not
(llm_dec_b1_l8192_bf16: unpaired [0.920, 1.037], paired [0.975, 0.982] on the same 40 repetitions). The location of
the pairs' log ratios is the Hodges-Lehmann estimate (the median of the Walsh averages); its interval is the
signed-rank law's exact one (distribution-free: one disturbed process — a 40 us program once ran 6x in a pair —
moves it by one Walsh rank, not its mean). The two-sided Wilcoxon p comes from the same law.
Standard library only (the bench boxes have no SciPy); shared by confirm_pick.py and benches/local/stats.py.
"""
import math


def _rank_counts(n):
    """counts[t] = the subsets of {1..n} whose sum is t (the signed-rank statistic's law, times 2^n)."""
    counts = [1]
    for k in range(1, n + 1):
        nxt = counts + [0] * k
        for t, c in enumerate(counts):
            nxt[t + k] += c
        counts = nxt
    return counts


def _crit(n, level):
    """The largest c with P(T <= c) <= (1 - level) / 2 under the null (-1: none, n too small)."""
    counts, total, acc, c = _rank_counts(n), 2 ** n, 0, -1
    for t, k in enumerate(counts):
        acc += k
        if acc / total > (1 - level) / 2:
            break
        c = t
    return c


def walsh_ci(xs, level=0.95):
    """Hodges-Lehmann estimate of `xs`' location and its exact signed-rank interval (None bounds: too few)."""
    n = len(xs)
    w = sorted((xs[i] + xs[j]) / 2 for i in range(n) for j in range(i, n))
    m = len(w)
    est = (w[(m - 1) // 2] + w[m // 2]) / 2
    c = _crit(n, level)
    if c < 0:
        return est, None, None
    return est, w[c], w[m - 1 - c]


def wilcoxon_p(xs):
    """Two-sided exact Wilcoxon signed-rank p of `xs` against 0 (zeros dropped, ties at mid-rank rounded)."""
    xs = [x for x in xs if x != 0]
    n = len(xs)
    if n == 0:
        return 1.0
    order = sorted(range(n), key=lambda i: abs(xs[i]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(xs[order[j + 1]]) == abs(xs[order[i]]):
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    tp = round(sum(r for r, x in zip(ranks, xs) if x > 0))
    t = min(tp, n * (n + 1) // 2 - tp)
    counts = _rank_counts(n)
    return min(1.0, 2 * sum(counts[: t + 1]) / 2 ** n)


def paired_ratio(num, den, level=0.95):
    """Pairs (num[i], den[i]) taken back to back: their ratio's estimate, interval and Wilcoxon p.

    Returns (ratio, lo, hi, p); lo / hi are None below 6 pairs (no 95 % interval exists)."""
    xs = [math.log(a / b) for a, b in zip(num, den)]
    est, lo, hi = walsh_ci(xs, level)
    ex = (lambda v: None if v is None else math.exp(v))
    return math.exp(est), ex(lo), ex(hi), wilcoxon_p(xs)
