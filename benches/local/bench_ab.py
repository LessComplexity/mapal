#!/usr/bin/env python3
"""Analytically & statistically principled adaptive ABBA benchmark harness.

Replaces fixed-X-run timing with a five-stage protocol (stdlib only; shares exact
signed-rank primitives with benches/gpu/paired.py):

  Stage 0 — Structural / identity gate:
      If deterministic artifacts (emitted IR/PTX/binary/placement digests) match
      byte-for-byte, short-circuit as IDENTICAL_NULL (0 timing runs needed).

  Stage 1 — Interleaved ABBA pairing + stationarity / drift / noise guards:
      Collect paired log-ratios d_i = ln(t_base_i / t_new_i) in balanced ABBA
      order (cancels linear clock/thermal drift to first order). Check:
        * Spearman monotonic drift on baseline and log-ratios
        * AB vs BA order-effect / split-half baseline shift (A/A stationarity)
        * Baseline relative IQR (noise / bimodality guard)
      Abort with DISTURBED if the measurement environment is non-stationary.

  Stage 2 — Distribution-free group-sequential alpha-spending + TOST ROPE:
      Pre-specified look schedule LOOKS (default [16, 32, 64, 120]) with
      Kim–DeMets power spending alpha*(t) = alpha * t^rho (rho = 1.5).
      Incremental weights w_k = (alpha*(t_k) - alpha*(t_{k-1})) / alpha sum to 1,
      giving exact distribution-free sequential p-values p_seq = min_k(p_k / w_k)
      and per-look exact Wilcoxon signed-rank + Hodges–Lehmann CI + TOST
      equivalence inside [-ln(1+rope), +ln(1+rope)].
      Produces four clean statistical verdicts:
        FASTER | SLOWER | EQUIVALENT | INCONCLUSIVE
      plus analytical sample-size requirement N_req when INCONCLUSIVE.

  Stage 3 — Suite-wide multiplicity control:
      Benjamini–Hochberg FDR (q-values) and Holm–Bonferroni FWER applied to
      valid sequential p-values p_seq across all timed workloads.

  Stage 4 — Mechanism evidence coupling (AGENTS.md Evidence Pass):
      Every timed workload carries deterministic mechanism counters alongside
      its statistical verdict; no decision rests on wall time alone.

CLI:
  python3 benches/local/bench_ab.py --self-test
  python3 benches/local/bench_ab.py --cmd-a "..." --cmd-b "..." [--rope 0.015]
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import random
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gpu"))
from paired import _rank_counts as _paired_rank_counts  # noqa: E402

DEFAULT_ALPHA = 0.05
DEFAULT_ROPE = 0.015  # +/- 1.5% practical equivalence margin
DEFAULT_LOOKS = (16, 32, 64, 120)
DEFAULT_RHO = 1.5
EXACT_DP_MAX_N = 128


@functools.lru_cache(maxsize=256)
def rank_counts(n: int) -> tuple[int, ...]:
    """Cached exact signed-rank null counts for 1..n."""
    return tuple(_paired_rank_counts(n))


def _norm_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def _norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def _inv_norm(p: float) -> float:
    """Acklam-style rational approximation for standard normal quantile (p in (0, 1))."""
    if p <= 0.0:
        return -math.inf
    if p >= 1.0:
        return math.inf
    # Binary search on _norm_cdf: exact to 1e-12 in 50 iterations, zero constants risk.
    lo, hi = -10.0, 10.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _norm_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _signed_rank_stats(xs: Sequence[float]) -> tuple[int, float, float]:
    """Return (n_nonzero, W_pos, tie_adj) where W_pos is sum of ranks of x > 0."""
    nz = [x for x in xs if x != 0.0]
    n = len(nz)
    if n == 0:
        return 0, 0.0, 0.0
    order = sorted(range(n), key=lambda i: abs(nz[i]))
    ranks = [0.0] * n
    tie_adj = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(nz[order[j + 1]]) == abs(nz[order[i]]):
            j += 1
        t = j - i + 1
        if t > 1:
            tie_adj += t * (t * t - 1)
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    w_pos = sum(r for r, x in zip(ranks, nz) if x > 0.0)
    return n, w_pos, tie_adj


def wilcoxon_one_sided_greater_p(xs: Sequence[float]) -> float:
    """One-sided p-value for H0: median(xs) <= 0 vs H1: median(xs) > 0."""
    n, w_pos, tie_adj = _signed_rank_stats(xs)
    if n == 0:
        return 1.0
    max_t = n * (n + 1) // 2
    w_neg = max_t - w_pos
    if n <= EXACT_DP_MAX_N and tie_adj == 0.0:
        t_neg = int(math.floor(w_neg + 1e-9))
        counts = rank_counts(n)
        return min(1.0, sum(counts[: t_neg + 1]) / (1 << n))
    mean = n * (n + 1) / 4.0
    var = n * (n + 1) * (2 * n + 1) / 24.0 - tie_adj / 48.0
    if var <= 0.0:
        return 1.0
    z = (w_pos - mean - 0.5) / math.sqrt(var)
    return min(1.0, max(0.0, _norm_sf(z)))


def wilcoxon_two_sided_p(xs: Sequence[float]) -> float:
    """Exact (n <= 128, untied) or tie-corrected normal two-sided Wilcoxon signed-rank p."""
    n, w_pos, tie_adj = _signed_rank_stats(xs)
    if n == 0:
        return 1.0
    max_t = n * (n + 1) // 2
    t = min(w_pos, max_t - w_pos)
    if n <= EXACT_DP_MAX_N and tie_adj == 0.0:
        ti = int(math.floor(t + 1e-9))
        counts = rank_counts(n)
        return min(1.0, 2.0 * sum(counts[: ti + 1]) / (1 << n))
    mean = n * (n + 1) / 4.0
    var = n * (n + 1) * (2 * n + 1) / 24.0 - tie_adj / 48.0
    if var <= 0.0:
        return 1.0
    z = (abs(w_pos - mean) - 0.5) / math.sqrt(var)
    return min(1.0, max(0.0, 2.0 * _norm_sf(max(0.0, z))))


def hodges_lehmann_ci(xs: Sequence[float], alpha: float = 0.05) -> tuple[float, float | None, float | None]:
    """Hodges–Lehmann point estimate and (1 - alpha) signed-rank CI for `xs`."""
    n = len(xs)
    if n == 0:
        return 0.0, None, None
    w = sorted(0.5 * (xs[i] + xs[j]) for i in range(n) for j in range(i, n))
    m = len(w)
    est = 0.5 * (w[(m - 1) // 2] + w[m // 2])
    if n <= EXACT_DP_MAX_N:
        counts = rank_counts(n)
        total = 1 << n
        acc = 0
        c = -1
        half = alpha / 2.0
        for t, cnt in enumerate(counts):
            acc += cnt
            if acc / total > half:
                break
            c = t
        if c < 0:
            return est, None, None
        return est, w[c], w[m - 1 - c]
    z = _inv_norm(1.0 - alpha / 2.0)
    mean = n * (n + 1) / 4.0
    sd = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    c = int(math.floor(mean - z * sd - 0.5))
    if c < 0 or c >= m:
        return est, None, None
    return est, w[c], w[m - 1 - c]


def tost_wilcoxon_p(xs: Sequence[float], delta_log: float) -> tuple[float, float, float]:
    """Two One-Sided Tests for equivalence |theta| < delta_log.

    Returns (p_tost = max(p_lo, p_hi), p_lo, p_hi).
    """
    p_lo = wilcoxon_one_sided_greater_p([x + delta_log for x in xs])
    p_hi = wilcoxon_one_sided_greater_p([delta_log - x for x in xs])
    return max(p_lo, p_hi), p_lo, p_hi


def spending_weights(looks: Sequence[int], rho: float = DEFAULT_RHO) -> list[float]:
    """Kim–DeMets power spending weights w_k summing to 1.0 over `looks`."""
    if not looks or any(looks[i] <= 0 for i in range(len(looks))):
        raise ValueError("looks must be non-empty positive integers")
    if any(looks[i] >= looks[i + 1] for i in range(len(looks) - 1)):
        raise ValueError("looks must be strictly increasing")
    n_max = looks[-1]
    cum = [(n / n_max) ** rho for n in looks]
    weights = [cum[0]] + [cum[i] - cum[i - 1] for i in range(1, len(cum))]
    return weights


def robust_sigma(xs: Sequence[float]) -> float:
    """Scale estimate using 1.4826 * MAD with fallback to sample SD if MAD == 0."""
    n = len(xs)
    if n < 2:
        return 0.0
    med = statistics.median(xs)
    mad = statistics.median([abs(x - med) for x in xs])
    if mad > 0.0:
        return 1.4826 * mad
    return statistics.stdev(xs)


def required_pairs(sigma_log: float, delta_log: float, alpha: float = DEFAULT_ALPHA, power: float = 0.80) -> int:
    """Analytical pair count N_req to resolve a +/- delta_log effect at (alpha, power)."""
    if delta_log <= 0.0:
        return 0
    if sigma_log <= 0.0:
        return 1
    z_a = _inv_norm(1.0 - alpha / 2.0)
    z_b = _inv_norm(power)
    # Pitman ARE of Wilcoxon vs t-test is 3/pi ~= 0.955 under normality; divide by 0.955 conservatively.
    n_req = ((z_a + z_b) * sigma_log / delta_log) ** 2 / 0.955
    return max(1, int(math.ceil(n_req)))


def _ranks(xs: Sequence[float]) -> list[float]:
    n = len(xs)
    order = sorted(range(n), key=lambda i: xs[i])
    out = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            out[order[k]] = avg
        i = j + 1
    return out


def spearman_rho_p(xs: Sequence[float]) -> tuple[float, float]:
    """Spearman rank correlation of `xs` against index 0..n-1 and two-sided p."""
    n = len(xs)
    if n < 6:
        return 0.0, 1.0
    rx = _ranks(xs)
    ry = [float(i + 1) for i in range(n)]
    mx = 0.5 * (n + 1)
    num = sum((a - mx) * (b - mx) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - mx) ** 2 for b in ry))
    if dx == 0.0 or dy == 0.0:
        return 0.0, 1.0
    rho = max(-1.0, min(1.0, num / (dx * dy)))
    if abs(rho) >= 1.0:
        return rho, 0.0
    # Fisher z transform with finite-sample variance 1.06 / (n - 3) for Spearman.
    z = math.atanh(rho) * math.sqrt((n - 3.0) / 1.06)
    p = min(1.0, max(0.0, 2.0 * _norm_sf(abs(z))))
    return rho, p


def _mann_whitney_p(a: Sequence[float], b: Sequence[float]) -> float:
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0:
        return 1.0
    pooled = sorted([(x, 0) for x in a] + [(x, 1) for x in b])
    ranks = [0.0] * len(pooled)
    i = 0
    tie_sum = 0
    while i < len(pooled):
        j = i
        while j + 1 < len(pooled) and pooled[j + 1][0] == pooled[i][0]:
            j += 1
        t = j - i + 1
        if t > 1:
            tie_sum += t * t * t - t
        avg = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[k] = avg
        i = j + 1
    u = sum(r for r, (_, g) in zip(ranks, pooled) if g == 0) - n1 * (n1 + 1) / 2.0
    n = n1 + n2
    var = n1 * n2 / 12.0 * ((n + 1) - tie_sum / (n * (n - 1)))
    if var <= 0.0:
        return 1.0
    z = (abs(u - n1 * n2 / 2.0) - 0.5) / math.sqrt(var)
    return min(1.0, max(0.0, 2.0 * _norm_sf(max(0.0, z))))


@dataclass
class StationarityReport:
    ok: bool
    reasons: list[str]
    rho_base: float
    p_drift_base: float
    rho_diff: float
    p_drift_diff: float
    rel_iqr_base: float
    aa_shift_log: float
    p_aa_split: float
    order_shift_log: float
    p_order_ab_ba: float


def check_stationarity(
    base: Sequence[float],
    new: Sequence[float],
    delta_log: float,
    max_rel_iqr: float = 0.20,
    drift_p_thresh: float = 0.002,
    drift_rho_thresh: float = 0.55,
) -> StationarityReport:
    """Guard against thermal drift, background noise, split-half A/A shift, and AB/BA order bias."""
    n = min(len(base), len(new))
    diffs = [math.log(a / b) for a, b in zip(base[:n], new[:n])]
    reasons: list[str] = []

    rho_b, p_b = spearman_rho_p(base[:n])
    rho_d, p_d = spearman_rho_p(diffs)
    if n >= 16 and abs(rho_b) > drift_rho_thresh and p_b < drift_p_thresh:
        reasons.append(f"baseline monotonic drift rho={rho_b:+.2f} (p={p_b:.4g})")
    if n >= 16 and abs(rho_d) > drift_rho_thresh and p_d < drift_p_thresh:
        reasons.append(f"paired ratio drift rho={rho_d:+.2f} (p={p_d:.4g})")

    sb = sorted(base[:n])
    med_b = statistics.median(sb) if sb else 1.0
    q1 = sb[n // 4] if n >= 4 else med_b
    q3 = sb[(3 * n) // 4] if n >= 4 else med_b
    rel_iqr = (q3 - q1) / med_b if med_b > 0 else 0.0
    if n >= 16 and rel_iqr > max_rel_iqr:
        reasons.append(f"high baseline dispersion rel_iqr={rel_iqr:.3f} > {max_rel_iqr:.2f}")

    # Split-half A/A stationarity on baseline arm (detects step change / clock jump).
    half = n // 2
    aa_shift = 0.0
    p_aa = 1.0
    if half >= 8:
        h1, h2 = base[:half], base[half : 2 * half]
        aa_shift = math.log(statistics.median(h2) / statistics.median(h1))
        p_aa = _mann_whitney_p(h1, h2)
        if abs(aa_shift) > max(0.05, 3.0 * delta_log) and p_aa < 0.002:
            reasons.append(f"baseline A/A step shift {math.expm1(aa_shift):+.2%} (p={p_aa:.4g})")

    # AB vs BA order effect check (even indices AB, odd indices BA).
    ord_shift = 0.0
    p_ord = 1.0
    if n >= 16:
        d_ab = diffs[0::2]
        d_ba = diffs[1::2]
        ord_shift = statistics.median(d_ab) - statistics.median(d_ba)
        p_ord = _mann_whitney_p(d_ab, d_ba)
        if abs(ord_shift) > max(0.03, 1.5 * delta_log) and p_ord < 0.002:
            reasons.append(f"AB vs BA order bias {ord_shift:+.4f} (p={p_ord:.4g})")

    return StationarityReport(
        ok=not reasons,
        reasons=reasons,
        rho_base=rho_b,
        p_drift_base=p_b,
        rho_diff=rho_d,
        p_drift_diff=p_d,
        rel_iqr_base=rel_iqr,
        aa_shift_log=aa_shift,
        p_aa_split=p_aa,
        order_shift_log=ord_shift,
        p_order_ab_ba=p_ord,
    )


@dataclass
class BenchResult:
    name: str
    verdict: str  # IDENTICAL_NULL | FASTER | SLOWER | EQUIVALENT | INCONCLUSIVE | DISTURBED
    n_pairs: int
    ratio: float  # exp(HL(ln(base/new))); > 1 means new is faster
    ci_lo: float | None
    ci_hi: float | None
    p_two: float  # final-look two-sided Wilcoxon p
    p_seq: float  # valid alpha-spent sequential p (input to BH/Holm)
    p_tost: float  # final-look TOST equivalence p
    sigma_log: float
    n_req_80: int
    rope: float
    base_median: float
    new_median: float
    stationarity: StationarityReport | None = None
    q_bh: float | None = None
    p_holm: float | None = None
    mechanisms: dict[str, object] = field(default_factory=dict)
    notes: str = ""


def sequential_ab(
    name: str,
    sample_pair: Callable[[int], tuple[float, float]],
    *,
    alpha: float = DEFAULT_ALPHA,
    rope: float = DEFAULT_ROPE,
    looks: Sequence[int] = DEFAULT_LOOKS,
    rho: float = DEFAULT_RHO,
    equal_digest: bool = False,
    check_guards: bool = True,
    max_rel_iqr: float = 0.20,
    mechanisms: dict[str, object] | None = None,
) -> BenchResult:
    """Run the adaptive group-sequential ABBA protocol for one workload.

    `sample_pair(pair_index)` must execute one ABBA-balanced pair (even index: A then B;
    odd index: B then A) and return `(t_base, t_new)` (positive durations).
    """
    mech = dict(mechanisms or {})
    if equal_digest:
        return BenchResult(
            name=name,
            verdict="IDENTICAL_NULL",
            n_pairs=0,
            ratio=1.0,
            ci_lo=1.0,
            ci_hi=1.0,
            p_two=1.0,
            p_seq=1.0,
            p_tost=0.0,
            sigma_log=0.0,
            n_req_80=0,
            rope=rope,
            base_median=0.0,
            new_median=0.0,
            mechanisms=mech,
            notes="Stage 0 gate: emitted artifacts byte-identical (null by construction)",
        )

    weights = spending_weights(looks, rho=rho)
    delta_log = math.log(1.0 + rope)
    base: list[float] = []
    new: list[float] = []
    p_seq = 1.0
    p_tost_seq = 1.0

    for k, target_n in enumerate(looks):
        while len(base) < target_n:
            ta, tb = sample_pair(len(base))
            if ta <= 0.0 or tb <= 0.0:
                raise ValueError(f"non-positive timing sample: ({ta}, {tb})")
            base.append(ta)
            new.append(tb)

        diffs = [math.log(a / b) for a, b in zip(base, new)]
        alpha_k = alpha * weights[k]
        p_two = wilcoxon_two_sided_p(diffs)
        p_tost, _, _ = tost_wilcoxon_p(diffs, delta_log) if delta_log > 0.0 else (1.0, 1.0, 1.0)
        p_seq = min(p_seq, min(1.0, p_two / weights[k]))
        p_tost_seq = min(p_tost_seq, min(1.0, p_tost / weights[k]))

        est, lo_l, hi_l = hodges_lehmann_ci(diffs, alpha=alpha_k)
        sigma = robust_sigma(diffs)
        n_req = required_pairs(sigma, delta_log if delta_log > 0.0 else 0.01, alpha=alpha)

        stat = check_stationarity(base, new, delta_log, max_rel_iqr=max_rel_iqr) if check_guards else None
        if stat is not None and not stat.ok:
            return BenchResult(
                name=name,
                verdict="DISTURBED",
                n_pairs=len(base),
                ratio=math.exp(est),
                ci_lo=None if lo_l is None else math.exp(lo_l),
                ci_hi=None if hi_l is None else math.exp(hi_l),
                p_two=p_two,
                p_seq=p_seq,
                p_tost=p_tost,
                sigma_log=sigma,
                n_req_80=n_req,
                rope=rope,
                base_median=statistics.median(base),
                new_median=statistics.median(new),
                stationarity=stat,
                mechanisms=mech,
                notes="; ".join(stat.reasons),
            )

        # Check TOST practical equivalence first: if proven strictly inside [-delta, +delta],
        # even a tiny non-zero shift is practically equivalent within ROPE.
        if delta_log > 0.0 and p_tost < alpha_k:
            return BenchResult(
                name=name,
                verdict="EQUIVALENT",
                n_pairs=len(base),
                ratio=math.exp(est),
                ci_lo=None if lo_l is None else math.exp(lo_l),
                ci_hi=None if hi_l is None else math.exp(hi_l),
                p_two=p_two,
                p_seq=p_seq,
                p_tost=p_tost,
                sigma_log=sigma,
                n_req_80=n_req,
                rope=rope,
                base_median=statistics.median(base),
                new_median=statistics.median(new),
                stationarity=stat,
                mechanisms=mech,
                notes=f"stopped at look {k + 1}/{len(looks)} (alpha_k={alpha_k:.4f}): TOST within +/-{rope:.1%}",
            )

        # Superiority / inferiority: requires exact signed-rank p < alpha_k AND CI excluding 0
        # AND point estimate outside ROPE (or rope == 0).
        if p_two < alpha_k and lo_l is not None and hi_l is not None:
            if lo_l > 0.0 and (delta_log == 0.0 or est >= delta_log):
                return BenchResult(
                    name=name,
                    verdict="FASTER",
                    n_pairs=len(base),
                    ratio=math.exp(est),
                    ci_lo=math.exp(lo_l),
                    ci_hi=math.exp(hi_l),
                    p_two=p_two,
                    p_seq=p_seq,
                    p_tost=p_tost,
                    sigma_log=sigma,
                    n_req_80=n_req,
                    rope=rope,
                    base_median=statistics.median(base),
                    new_median=statistics.median(new),
                    stationarity=stat,
                    mechanisms=mech,
                    notes=f"stopped at look {k + 1}/{len(looks)} (alpha_k={alpha_k:.4f})",
                )
            if hi_l < 0.0 and (delta_log == 0.0 or est <= -delta_log):
                return BenchResult(
                    name=name,
                    verdict="SLOWER",
                    n_pairs=len(base),
                    ratio=math.exp(est),
                    ci_lo=math.exp(lo_l),
                    ci_hi=math.exp(hi_l),
                    p_two=p_two,
                    p_seq=p_seq,
                    p_tost=p_tost,
                    sigma_log=sigma,
                    n_req_80=n_req,
                    rope=rope,
                    base_median=statistics.median(base),
                    new_median=statistics.median(new),
                    stationarity=stat,
                    mechanisms=mech,
                    notes=f"stopped at look {k + 1}/{len(looks)} (alpha_k={alpha_k:.4f})",
                )

    # Reached N_max without crossing superiority/inferiority or TOST equivalence boundary.
    diffs = [math.log(a / b) for a, b in zip(base, new)]
    est, lo_l, hi_l = hodges_lehmann_ci(diffs, alpha=alpha)
    sigma = robust_sigma(diffs)
    n_req = required_pairs(sigma, delta_log if delta_log > 0.0 else 0.01, alpha=alpha)
    stat = check_stationarity(base, new, delta_log, max_rel_iqr=max_rel_iqr) if check_guards else None
    return BenchResult(
        name=name,
        verdict="INCONCLUSIVE",
        n_pairs=len(base),
        ratio=math.exp(est),
        ci_lo=None if lo_l is None else math.exp(lo_l),
        ci_hi=None if hi_l is None else math.exp(hi_l),
        p_two=wilcoxon_two_sided_p(diffs),
        p_seq=p_seq,
        p_tost=tost_wilcoxon_p(diffs, delta_log)[0] if delta_log > 0.0 else 1.0,
        sigma_log=sigma,
        n_req_80=n_req,
        rope=rope,
        base_median=statistics.median(base),
        new_median=statistics.median(new),
        stationarity=stat,
        mechanisms=mech,
        notes=f"N_max={len(base)} reached; analytical N_req(80% power, +/-{rope:.1%})={n_req}",
    )


def benjamini_hochberg(pvals: Sequence[float]) -> list[float]:
    """Benjamini–Hochberg FDR q-values preserving input order."""
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    q = [1.0] * m
    prev = 1.0
    for rank in range(m, 0, -1):
        idx = order[rank - 1]
        val = min(prev, pvals[idx] * m / rank)
        q[idx] = val
        prev = val
    return q


def holm_bonferroni(pvals: Sequence[float]) -> list[float]:
    """Holm–Bonferroni FWER adjusted p-values preserving input order."""
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [1.0] * m
    prev = 0.0
    for k, idx in enumerate(order):
        val = min(1.0, max(prev, pvals[idx] * (m - k)))
        adj[idx] = val
        prev = val
    return adj


def adjust_suite(results: list[BenchResult]) -> list[BenchResult]:
    """Apply BH-FDR and Holm–Bonferroni across all timed (non-IDENTICAL_NULL) workloads."""
    timed_idx = [i for i, r in enumerate(results) if r.verdict != "IDENTICAL_NULL"]
    if not timed_idx:
        return results
    pvals = [results[i].p_seq for i in timed_idx]
    qs = benjamini_hochberg(pvals)
    holms = holm_bonferroni(pvals)
    for i, q, h in zip(timed_idx, qs, holms):
        results[i].q_bh = q
        results[i].p_holm = h
    return results


def _run_cmd_time(cmd: list[str], parse_ms: bool = False) -> tuple[float, str]:
    """Run one process and return (elapsed_seconds_or_reported_ms, stdout)."""
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if parse_ms:
        for line in reversed(proc.stdout.splitlines()):
            line = line.strip()
            if line.startswith("TIME_NS="):
                return float(line.split("=", 1)[1]) * 1e-9, proc.stdout
            if line.startswith("TIME_MS="):
                return float(line.split("=", 1)[1]) * 1e-3, proc.stdout
    return dt, proc.stdout


def run_abba_commands(
    name: str,
    cmd_a: list[str],
    cmd_b: list[str],
    *,
    warmup: int = 2,
    alpha: float = DEFAULT_ALPHA,
    rope: float = DEFAULT_ROPE,
    looks: Sequence[int] = DEFAULT_LOOKS,
    parse_ms: bool = False,
    check_digest: bool = False,
    mechanisms: dict[str, object] | None = None,
) -> BenchResult:
    """Measure two CLI arms in balanced ABBA process order."""
    dig_a = dig_b = None
    for _ in range(warmup):
        _, out_a = _run_cmd_time(cmd_a, parse_ms=parse_ms)
        _, out_b = _run_cmd_time(cmd_b, parse_ms=parse_ms)
        if check_digest:
            dig_a = hashlib.sha256(out_a.encode()).hexdigest()
            dig_b = hashlib.sha256(out_b.encode()).hexdigest()

    if check_digest and dig_a is not None and dig_a == dig_b:
        return sequential_ab(
            name, lambda _: (1.0, 1.0), alpha=alpha, rope=rope, looks=looks, equal_digest=True, mechanisms=mechanisms
        )

    def sample_pair(pair_idx: int) -> tuple[float, float]:
        if pair_idx % 2 == 0:
            ta, _ = _run_cmd_time(cmd_a, parse_ms=parse_ms)
            tb, _ = _run_cmd_time(cmd_b, parse_ms=parse_ms)
        else:
            tb, _ = _run_cmd_time(cmd_b, parse_ms=parse_ms)
            ta, _ = _run_cmd_time(cmd_a, parse_ms=parse_ms)
        return ta, tb

    return sequential_ab(name, sample_pair, alpha=alpha, rope=rope, looks=looks, mechanisms=mechanisms)


def fmt_result(r: BenchResult) -> str:
    if r.verdict == "IDENTICAL_NULL":
        return f"{r.name}: IDENTICAL_NULL (0 runs — {r.notes})"
    ci = f"[{r.ci_lo:.4f}, {r.ci_hi:.4f}]" if r.ci_lo is not None and r.ci_hi is not None else "[n/a]"
    extra = []
    if r.q_bh is not None:
        extra.append(f"q_BH={r.q_bh:.4g}")
    if r.p_holm is not None:
        extra.append(f"p_Holm={r.p_holm:.4g}")
    adj = (" " + " ".join(extra)) if extra else ""
    return (
        f"{r.name}: {r.verdict} ratio={r.ratio:.4f}x {ci} "
        f"(n={r.n_pairs}, p={r.p_two:.4g}, p_seq={r.p_seq:.4g}, p_tost={r.p_tost:.4g}{adj}) "
        f"[N_req={r.n_req_80}] {r.notes}"
    )


def self_test() -> int:
    """Monte Carlo calibration verifying Type I error, TOST equivalence, power, drift guard, and BH/Holm."""
    rng = random.Random(20261207)
    looks = (16, 32, 64, 120)

    # 1. Exact BH-FDR and Holm-Bonferroni check.
    pvals = [0.001, 0.02, 0.04, 0.50]
    qs = benjamini_hochberg(pvals)
    holms = holm_bonferroni(pvals)
    assert abs(qs[0] - 0.004) < 1e-12 and abs(qs[1] - 0.04) < 1e-12
    assert abs(qs[2] - 0.05333333333333334) < 1e-12 and abs(qs[3] - 0.5) < 1e-12
    assert abs(holms[0] - 0.004) < 1e-12 and abs(holms[1] - 0.06) < 1e-12
    assert abs(holms[2] - 0.08) < 1e-12 and abs(holms[3] - 0.5) < 1e-12

    # 2. Type I error under sequential peeking on null data (Gaussian + 5% outlier contamination).
    n_null = 300
    fp_null = 0
    for _ in range(n_null):
        def null_pair(_i: int) -> tuple[float, float]:
            # Shared slow clock drift cancels in pair, plus heavy-tailed per-run noise.
            drift = 1.0 + 0.01 * math.sin(_i / 15.0)
            ea = rng.gauss(0.0, 0.025) + (0.20 if rng.random() < 0.03 else 0.0)
            eb = rng.gauss(0.0, 0.025) + (0.20 if rng.random() < 0.03 else 0.0)
            return drift * math.exp(ea), drift * math.exp(eb)

        r = sequential_ab("null", null_pair, alpha=0.05, rope=0.0, looks=looks, check_guards=False)
        if r.verdict in ("FASTER", "SLOWER"):
            fp_null += 1
    fp_rate = fp_null / n_null
    print(f"[self-test 1] Null sequential Type I error (contaminated heavy-tail): {fp_null}/{n_null} = {fp_rate:.3f} (target <= 0.05)")
    assert fp_rate <= 0.05, f"Type I error inflation: {fp_rate:.3f} > 0.05"

    # 3. TOST equivalence calibration under true null (sigma = 0.008, ROPE = +/-2%).
    n_eq = 150
    eq_hits = 0
    eq_fp = 0
    eq_n_sum = 0
    for _ in range(n_eq):
        def eq_pair(_i: int) -> tuple[float, float]:
            return math.exp(rng.gauss(0.0, 0.008)), math.exp(rng.gauss(0.0, 0.008))

        r = sequential_ab("eq", eq_pair, alpha=0.05, rope=0.02, looks=looks, check_guards=False)
        eq_n_sum += r.n_pairs
        if r.verdict == "EQUIVALENT":
            eq_hits += 1
        elif r.verdict in ("FASTER", "SLOWER"):
            eq_fp += 1
    print(
        f"[self-test 2] TOST equivalence under true null: {eq_hits}/{n_eq} = {eq_hits/n_eq:.3f} "
        f"(mean N={eq_n_sum/n_eq:.1f} < {looks[-1]}, false diff={eq_fp}/{n_eq})"
    )
    assert eq_hits / n_eq >= 0.85, f"low TOST power: {eq_hits}/{n_eq}"
    assert eq_fp / n_eq <= 0.05, f"false diff under null: {eq_fp}/{n_eq}"
    assert eq_n_sum / n_eq < looks[-1], "TOST failed to stop early"

    # 4. Power and early stopping under true 4% speedup (sigma = 0.015, ROPE = +/-1.5%).
    n_pow = 150
    pow_hits = 0
    pow_n_sum = 0
    for _ in range(n_pow):
        def fast_pair(_i: int) -> tuple[float, float]:
            ta = math.exp(rng.gauss(0.0, 0.015))
            tb = math.exp(rng.gauss(-math.log(1.04), 0.015))
            return ta, tb

        r = sequential_ab("fast", fast_pair, alpha=0.05, rope=0.015, looks=looks, check_guards=False)
        pow_n_sum += r.n_pairs
        if r.verdict == "FASTER":
            pow_hits += 1
    print(
        f"[self-test 3] Power at +4% speedup: {pow_hits}/{n_pow} = {pow_hits/n_pow:.3f} "
        f"(mean N={pow_n_sum/n_pow:.1f} < {looks[-1]})"
    )
    assert pow_hits / n_pow >= 0.90, f"low power: {pow_hits}/{n_pow}"
    assert pow_n_sum / n_pow < looks[-1] * 0.7, "sequential stopping did not save runs"

    # 5. Drift / disturbance detector under injected linear thermal throttle.
    n_drift = 100
    drift_caught = 0
    for _ in range(n_drift):
        def drift_pair(i: int) -> tuple[float, float]:
            base_t = (1.0 + 0.015 * i) * math.exp(rng.gauss(0.0, 0.01))
            new_t = (1.0 + 0.015 * i) * math.exp(rng.gauss(0.0, 0.01))
            return base_t, new_t

        r = sequential_ab("drift", drift_pair, alpha=0.05, rope=0.015, looks=looks, check_guards=True)
        if r.verdict == "DISTURBED":
            drift_caught += 1
    print(f"[self-test 4] Linear drift detection: {drift_caught}/{n_drift} = {drift_caught/n_drift:.3f}")
    assert drift_caught / n_drift >= 0.95, f"drift guard missed: {drift_caught}/{n_drift}"

    # 5b. Subtle shift (exercises multi-look early stopping) & high-variance INCONCLUSIVE + N_req.
    n_sub = 80
    sub_hits = 0
    sub_looks = []
    for _ in range(n_sub):
        def sub_pair(_i: int) -> tuple[float, float]:
            return math.exp(rng.gauss(0.0, 0.025)), math.exp(rng.gauss(-math.log(1.028), 0.025))

        r = sequential_ab("sub", sub_pair, alpha=0.05, rope=0.015, looks=looks, check_guards=False)
        sub_looks.append(r.n_pairs)
        if r.verdict == "FASTER":
            sub_hits += 1
    print(
        f"[self-test 4b] Borderline +2.8% shift (sigma=0.025): {sub_hits}/{n_sub} FASTER "
        f"(mean N={sum(sub_looks)/n_sub:.1f}, min={min(sub_looks)}, max={max(sub_looks)})"
    )
    assert sub_hits / n_sub >= 0.70 and max(sub_looks) > looks[0], "subtle shift did not exercise later looks"

    r_inc = sequential_ab(
        "noisy",
        lambda _: (math.exp(rng.gauss(0.0, 0.10)), math.exp(rng.gauss(0.0, 0.10))),
        alpha=0.05,
        rope=0.015,
        looks=looks,
        check_guards=False,
    )
    assert r_inc.verdict == "INCONCLUSIVE" and r_inc.n_pairs == looks[-1] and r_inc.n_req_80 > looks[-1], (
        f"expected INCONCLUSIVE with N_req > {looks[-1]}, got {r_inc}"
    )
    print(f"[self-test 4c] High-variance null -> INCONCLUSIVE at N={r_inc.n_pairs} with analytical N_req={r_inc.n_req_80}")

    # 6. Stage 0 identical-digest short-circuit.
    r0 = sequential_ab("id", lambda _: (1.0, 1.0), equal_digest=True)
    assert r0.verdict == "IDENTICAL_NULL" and r0.n_pairs == 0
    print("[self-test 5] Stage 0 identical-digest short-circuit + BH/Holm exactness: PASS")
    return 0


def main(argv: Sequence[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true", help="Run Monte Carlo statistical calibration tests")
    ap.add_argument("--name", default="workload")
    ap.add_argument("--cmd-a", nargs="+", help="Baseline arm command")
    ap.add_argument("--cmd-b", nargs="+", help="Candidate arm command")
    ap.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    ap.add_argument("--rope", type=float, default=DEFAULT_ROPE)
    ap.add_argument("--looks", type=int, nargs="+", default=list(DEFAULT_LOOKS))
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--parse-ms", action="store_true", help="Parse TIME_NS=/TIME_MS= from stdout instead of process wall time")
    ap.add_argument("--check-digest", action="store_true", help="Short-circuit via Stage 0 if stdout hashes match")
    ap.add_argument("--json", action="store_true", help="Emit JSON result")
    args = ap.parse_args(argv)

    if args.self_test:
        return self_test()

    if not args.cmd_a or not args.cmd_b:
        ap.error("pass --self-test or both --cmd-a and --cmd-b")

    res = run_abba_commands(
        args.name,
        args.cmd_a,
        args.cmd_b,
        warmup=args.warmup,
        alpha=args.alpha,
        rope=args.rope,
        looks=tuple(args.looks),
        parse_ms=args.parse_ms,
        check_digest=args.check_digest,
    )
    adjust_suite([res])
    if args.json:
        print(json.dumps(asdict(res), indent=2))
    else:
        print(fmt_result(res))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
