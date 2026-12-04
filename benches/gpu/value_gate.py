"""ADR-0040 D2's whole-program gate for the default face, u = 2⁻²⁴, γ_n = n·u/(1 − n·u).

With the program's magnitude oracle (`<stem>_xabs.expect`, gen_tiles.py `xabs`: every fold step's term
replaced by its magnitude, so each printed value's M = |seed| + Σ|terms| through the whole fold chain):
D2 itself, absolute — |got − exact| ≤ (γ_{K+1}(2⁻²⁴) + γ_{K+1}(2⁻⁵³))·M. Without one: every printed value
within relative 2·γ_{K+1} of the exact face's (which fails a correct result under cancellation, S64
`pt_rowsum_2048`: |exact| ≪ M). Non-numeric tokens equal.

A program whose products admit TF32 (`: tf32 | f32`, ADR-0041) passes `--tf32`: D3's coefficient
(1 + u_t)²·(1 + γ_{K+1}(2⁻²³)) − 1, u_t = 2⁻¹¹, replaces γ_{K+1}(2⁻²⁴); a 16-bit member (ADR-0043 D4:
`: bf16 | f32`, `: f16 | f32`) passes `--bf16` (u_t = 2⁻⁸) / `--f16` (2⁻¹¹).

A program whose products admit a reduced member answers to its composed bound instead (`--bound <xbound.expect>`:
`mapal run --interp --bound`, ADR-0041 D5 `bound(o)` — each printed value's bound, every operation's own default-face
bound composed through the program's derivatives): |got − exact| ≤ bound per token. The one-site coefficient above
counts one product's two roundings for the whole program, not a chain of admitting products (bound-blkdec:
`px_llm_blkdec_b2_l16_bf16`, every realized rounding admitted, 2.3·10⁻² relative against 1.6·10⁻²).

usage: python3 value_gate.py <exact.expect> "<got, one line>" <K> [<xabs.expect>] [--tf32|--bf16|--f16]
                             [--bound <xbound.expect>]
K is the program's longest fold chain (`tiles/<stem>.kmax`, else the probe stem's `_d<d>_h<h>`).
Past the format's range (`admits`, the twin of `mapal_ir::face_admits`): a value is past it where a deviation reaching
it may decide an overflow — the composed bound's `past:<bound>:<lo>:<hi>:<specials>` token (`mapal run --interp
--bound`, `mapal_interp::Bound::past`, `mapal_ir::FaceValues::token`): the values its realizations may take, a finite
value in [lo, hi] (a fused step keeps a product the exact face rounds to an infinity, ADR-0040 D1), `+` +inf, `-`
−inf, `n` NaN (which partial overflows is the order's). There a value admits one of those (or, against a finite exact
value, a finite one within the bound); elsewhere a non-finite exact value admits only itself and a finite one only a
finite value within the bound. A bare `past:<bound>` (an older oracle) admits any value. The M and relative forms have
no such fact: a token whose exact value is non-finite, or whose M reaches f32's overflow threshold, is not decided
there — admitted and reported as unchecked (`--bound` decides it).

Exit 0 inside the bound, 1 outside (the offending tokens printed)."""
import math
import sys


def gamma(n, u=2.0 ** -24):
    return n * u / (1 - n * u)


def coef(k, tf32=False):
    """The bound's coefficient of M at fold length k: ADR-0040 D2, or ADR-0041 D3 under a reduced member —
    `tf32` True (u_t = 2⁻¹¹) or the member's u_t itself (ADR-0043 D4: bf16 2⁻⁸, f16 2⁻¹¹)."""
    if not tf32:
        return gamma(k + 1)
    ut = 2.0 ** -11 if tf32 is True else tf32
    return (1 + ut) ** 2 * (1 + gamma(k + 1, 2.0 ** -23)) - 1


# f32's overflow threshold: its largest finite value plus half its ulp, (2 − 2⁻²⁴)·2¹²⁷.
F32_TOP = (2.0 - 2.0 ** -24) * 2.0 ** 127


# Every value (`FaceValues::ANY`): lo, hi, +inf, −inf, NaN.
ANY = (-math.inf, math.inf, True, True, True)


def parse_past(token):
    """A composed bound's token: `(bound, values)` — `values` None where not past, else `(lo, hi, pinf, ninf, nan)`
    (`mapal_ir::FaceValues::token`; a bare `past:<bound>` every value)."""
    if not token.startswith("past:"):
        return float(token), None
    parts = token[5:].split(":")
    if len(parts) != 4:
        return float(parts[0]), ANY
    s = parts[3]
    return float(parts[0]), (float(parts[1]), float(parts[2]), "+" in s, "-" in s, "n" in s)


def has(values, x):
    """`x` is one of `values` (`FaceValues::has`)."""
    lo, hi, pinf, ninf, nan = values
    if math.isnan(x):
        return nan
    if math.isinf(x):
        return pinf if x > 0 else ninf
    return lo <= x <= hi


def admits(exact, got, bound, past=None):
    """ADR-0040 D2 on one value past the format's range too (`mapal_ir::face_admits`): not past (`past` None) — a
    finite exact value admits a finite `got` within `bound`, a non-finite one only itself; past — one of the values its
    realizations may take beyond `bound` (`past`: `(lo, hi, pinf, ninf, nan)`, each end widened by the print's own
    rounding at the source: `FaceValues::printed`), or a finite `got` within `bound` of a finite exact value. A NaN
    bound admits nothing by itself."""
    near = math.isfinite(exact) and math.isfinite(got) and abs(got - exact) <= bound
    if past is not None:
        return has(past, got) or near
    if math.isfinite(exact) or math.isfinite(got):
        return near
    return got == exact or (math.isnan(got) and math.isnan(exact))


def within(want, got, k, mags=None, tf32=False):
    """`(ok, bad, unchecked)`: D2 token by token (absolute against M where `mags`, else relative); a token past the
    range here (a non-finite exact value, or an M at f32's overflow threshold) has no fact to decide it — unchecked."""
    w, g = want.split(), got.split()
    m = mags.split() if mags is not None else None
    if len(w) != len(g) or (m is not None and len(m) != len(w)):
        return False, [f"{len(g)} tokens, want {len(w)}" + (f" (M: {len(m)})" if m is not None else "")], []
    bad, unchecked = [], []
    rel = 2 * coef(k, tf32)
    absb = coef(k, tf32) + gamma(k + 1, 2.0 ** -53)
    for i, (x, y) in enumerate(zip(w, g)):
        try:
            a, b = float(x), float(y)
        except ValueError:
            if x != y:
                bad.append(f"{y} != {x}")
            continue
        mag = abs(float(m[i])) if m is not None else None
        if admits(a, b, absb * mag if mag is not None else rel * abs(a)):
            continue
        if not math.isfinite(a) or (mag is not None and not mag < F32_TOP and not math.isfinite(b)):
            unchecked.append(f"{y} vs {x}" + (f" (M {mag:.6g})" if mag is not None else ""))
        elif mag is not None:
            bad.append(f"{y} vs {x}: |d| {abs(a - b):.3e} > {absb:.3e}·M ({mag:.6g})")
        else:
            bad.append(f"{y} vs {x}: rel {abs(a - b) / max(abs(a), 1e-300):.3e} > {rel:.3e}")
    return not bad, bad, unchecked


def within_bound(want, got, bounds):
    """|got − exact| ≤ the composed bound, token by token (`mapal run --interp --bound`: the output's shape, each
    float its bound); the clock's `iter ms=` line drops on every side, as box_run.sh drops it from `got`."""
    def body(s):
        return " ".join(ln for ln in s.splitlines() if not ln.startswith("iter ms="))
    w, g, b = body(want).split(), body(got).split(), body(bounds).split()
    if len(w) != len(g) or len(b) != len(w):
        return False, [f"{len(g)} tokens, want {len(w)} (bounds: {len(b)})"]
    bad = []
    for x, y, e in zip(w, g, b):
        try:
            a, c = float(x), float(y)
        except ValueError:
            if x != y:
                bad.append(f"{y} != {x}")
            continue
        bound, past = parse_past(e)
        if not admits(a, c, bound, past):
            bad.append(f"{y} vs {x}: |d| {abs(a - c):.3e} > composed {e}")
    return not bad, bad


def demo():
    assert within("1.0 2.0", "1.0 2.0", 512)[0]
    assert within("1000.0", "1000.05", 512)[0]  # 5e-5 < 2·γ_513 = 6.1e-5
    assert not within("1000.0", "1000.1", 512)[0]
    assert not within("1.0 x", "1.0 y", 8)[0]
    assert not within("1.0", "1.0 2.0", 8)[0]
    # S64 pt_rowsum_2048 (K 4096): relative 8.3e-4 fails; against M it is a cancellation inside the bound.
    assert not within("38.090485", "38.058914", 4096)[0]
    assert within("38.090485", "38.058914", 4096, "200000.0")[0]  # |d| 0.032 ≤ 2.44e-4 · 2e5
    assert not within("38.090485", "38.058914", 4096, "100.0")[0]
    assert not within("1.0", "1.0", 8, "1.0 2.0")[0]
    # ADR-0041 D3 (K 576): two TF32 operand roundings ≈ 1e-3 relative pass only under `--tf32`.
    assert not within("100.0", "100.09", 576)[0]
    assert within("100.0", "100.09", 576, tf32=True)[0]
    assert not within("100.0", "100.3", 576, tf32=True)[0]
    # ADR-0043 D4 (K 576): bf16 multiplicands, 2·(2·2⁻⁸) ≈ 1.6e-2 relative.
    assert not within("100.0", "101.0", 576, tf32=True)[0]
    assert within("100.0", "101.0", 576, tf32=2.0 ** -8)[0]
    # bound-blkdec: the five-GPU round's px_llm_blkdec_b2_l16_bf16 element 2 is outside the one-site coefficient,
    # inside its composed bound (0.142 there).
    assert not within("0.12759829", "0.13053171", 2168, tf32=2.0 ** -8)[0]
    assert within_bound("0.12759829 x", "0.13053171 x", "1.42e-1 0e0")[0]
    assert not within_bound("0.12759829", "0.13053171", "1e-3")[0]
    assert not within_bound("1.0 2.0", "1.0", "0 0")[0]
    # Past the range (ci-narrow, the nightly arm64 failure): a column over a −inf weight whose finite products
    # overflow when rounded alone (the exact face: NaN) and stay exact in a fused step (−inf) — its values {−∞, NaN};
    # a fused step avoiding the exact face's overflow (finite, near the extended-range reference); a positive overflow
    # (+∞ alone); a special value no deviation decides is itself on every face.
    ci = "past:0e0:inf:-inf:-n"
    assert within_bound("NaN 1.0", "-inf 1.0", ci + " 0e0")[0]
    assert not within_bound("NaN", "inf", ci)[0] and not within_bound("NaN", "3.0", ci)[0]
    keep = "past:0e0:-2.59e38:-2.58e38:+-n"
    assert within_bound("inf", "-2.5887e38", keep)[0] and not within_bound("inf", "1.0", keep)[0]
    pos = "past:0e0:inf:-inf:+"
    assert within_bound("inf", "inf", pos)[0]
    assert not within_bound("inf", "-inf", pos)[0] and not within_bound("inf", "NaN", pos)[0]
    assert within_bound("2.0", "2.9", "past:1e-6:1.0:3.0:+")[0] and within_bound("2.0", "inf", "past:1e-6:1.0:3.0:+")[0]
    assert not within_bound("2.0", "3.5", "past:1e-6:1.0:3.0:+")[0] and not within_bound("2.0", "3.5", "past:NaN:1:3:+")[0]
    assert within_bound("inf", "NaN", "past:0e0")[0] and within_bound("1.0", "7.0", "past:0e0")[0]
    assert not within_bound("inf", "NaN", "0e0")[0] and not within_bound("-inf", "inf", "0e0")[0]
    assert not within_bound("inf", "NaN", "inf")[0] and not within_bound("1.0", "inf", "1e-3")[0]
    assert within_bound("inf", "inf", "0e0")[0] and within_bound("NaN", "NaN", "0e0")[0]
    # The M and relative forms have no fact past the range: such a token is unchecked (admitted, reported); a finite
    # exact value with M below the threshold still rejects a non-finite one.
    ok, bad, unchecked = within("NaN", "-inf", 8, "inf")
    assert ok and not bad and len(unchecked) == 1
    assert within("NaN", "-inf", 8)[0] and within("inf", "3.0", 8)[0] and within("0.0", "NaN", 8, "1.28e40")[0]
    assert within("inf", "inf", 8)[2] == [] and within("NaN", "NaN", 8, "inf")[2] == []
    assert not within("3.0", "NaN", 8)[0] and not within("3.0", "inf", 8)[0]
    assert not within("3.0", "inf", 8, "4.0")[0]
    assert within("0.0", "1e30", 8, "1.28e40")[0] and not within("0.0", "1e35", 8, "1.28e40")[0]


if __name__ == "__main__":
    if len(sys.argv) == 1:
        demo()
        print("ok")
        sys.exit(0)
    if "--bound" in sys.argv:
        i = sys.argv.index("--bound")
        ok, bad = within_bound(open(sys.argv[1]).read(), sys.argv[2], open(sys.argv[i + 1]).read())
        print("within (composed bound)" if ok else "OUTSIDE " + "; ".join(bad))
        sys.exit(0 if ok else 1)
    flags = {"--tf32": True, "--bf16": 2.0 ** -8, "--f16": 2.0 ** -11}
    tf32 = next((v for f, v in flags.items() if f in sys.argv), False)
    argv = [a for a in sys.argv if a not in flags]
    mags = open(argv[4]).read() if len(argv) > 4 else None
    ok, bad, unchecked = within(open(argv[1]).read(), argv[2], int(argv[3]), mags, tf32)
    note = f" [{len(unchecked)} past the range unchecked, --bound decides: " + "; ".join(unchecked) + "]" if unchecked else ""
    print(("within" + (" (absolute, M)" if mags is not None else "") + note) if ok else "OUTSIDE " + "; ".join(bad))
    sys.exit(0 if ok else 1)
