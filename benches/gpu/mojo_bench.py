#!/usr/bin/env python3
"""competitors: the `mojo` leg — hand-written Mojo GPU programs (benches/gpu/mojo/*.mojo), what a careful Mojo programmer
writes for the suite rows where the language matters, and Modular's kernel library (`linalg.matmul`) where a Mojo
programmer calls it. Each program builds its operands on the device with torch_bench.py's laws (mojo/harness.mojo),
times itself with torch_bench.timed's protocol (5 warm-ups; each repetition after a 256 MB L2 flush, the host clock
around the enqueue and DeviceContext.synchronize) and prints its outputs' corners; this runner builds each program
once (`mojo build`, -O3, the row's shape as `-D` defines), runs it, gates the corners with torch_bench.gate's rule
against Mapal's printed values (comp_bench.gate_f64 for a GEMM cell) and prints comp_bench's line format.

legs: `mojo` (the row's precision: IEEE f32 on f32 rows, TF32 on `_tf32` rows, bf16 on `_bf16` rows); on the f32 GEMM
cells, `mojo-tf32` (Modular's own `linalg.matmul` dispatch, which on sm_120 runs f32 on TF32 tensor cores: not like for
like with the f32 row; it answers the row's `_tf32` twin); on every `_tf32` row (MLP, projections), `mojo-cublas` (the
products on cuBLAS TF32 through linalg's vendor route, which rounds operands to TF32, beside `mojo`'s linalg TF32
kernels, which truncate them: on the MLP rows their values miss the 1e-3 gate by the truncation's bias). `prec=` is the
REALIZED precision of the launched kernels (`programs()`: decided from the captured kernel names, the PTX, Modular's
dispatch source and the gate).

usage: mojo_bench.py <reps> <vals dir> <stem>...   (MOJO=<mojo binary>, MOJO_BUILD=<build cache dir>, MOJO_JOBS=8,
       MOJO_LEGS=<leg,...>: only those legs, MOJO_TIMEOUT=<s per run>; MOJO_KTRACE=<ktrace.so> MOJO_KTRACE_DIR=<dir>:
       after each timed leg one more run (3 repetitions) under CUPTI, its trace <dir>/<stem>.<leg>.tsv and a
       `comp ktrace prog= leg= runs=9 kernel=<name>|<launches a run>|<median us>` line per kernel; MOJO_BUILD_ONLY=1:
       build every program, run none — `comp build prog= leg= build_s= bin=` — so a timed round never builds)
prints `comp versions mojo=...`, then per (stem, leg) `comp prog=<stem> leg=<leg> family=mojo prec=<p> n= min_ms= med_ms=
max_ms= within= maxdev= tol= setup_s= build_s= peak_mb= values= samples=<every timed rep, sorted, ms>` (or `... FAILED`).
"""
import hashlib
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / 'mojo'
sys.path.insert(0, str(HERE))

MOJO = os.environ.get('MOJO', str(Path.home() / '.cache/mapal/venv-mojo/bin/mojo'))
BUILD = Path(os.environ.get('MOJO_BUILD', Path.home() / '.cache/mapal/mojo-build'))
JOBS = os.environ.get('MOJO_JOBS', '8')
TIMEOUT = int(os.environ.get('MOJO_TIMEOUT', '900'))


# attention (T, D) -> (FUSED, NS): the form picked per shape on the 5080 dev round. With cuBLAS's workspace set once
# (mm.Blas) the unfused form — q·kᵀ and p·v on cuBLAS IEEE f32 (SIMT FFMA), a row-softmax kernel between — is the
# faster one at every suite shape (review dev round: 1024×64 0.032 vs 0.039 ms fused NS 4; 2048×64 0.073 vs 0.097
# fused NS 8; 2048×128 0.103 ms). The fused FFMA flash-attention kernel (fattn.mojo, its shared-memory reads the
# bound) stays as the FUSED=1 option.
ATTN = {(1024, 64): (0, 1), (2048, 64): (0, 1), (2048, 128): (0, 1)}


# the step loops' cache rows an `attend` block (CAUSAL -> CH), picked on the dev round: 16 for decode, 32 for the
# softmax loops (64 was 1.2-1.3x slower on both: fewer blocks over the cache at every step).
STEP_CH = {0: 16, 1: 32}


def gevm_kc(n, k, sms=84):
    """gevm.mojo's rows a block (KC) for a 1×k·k×n product: the fewest K splits that still give each of the 5080's
    `sms` SMs a block (a block 256 columns; fewer, longer blocks add fewer atomics). Review dev sweep, wall ms
    flushed: n4096 k4096 KC 64/128/256/512/1024/2048: 0.060/0.055/0.053/0.049/0.048/0.062 (rule: 512); n6144 k4096
    1024: 0.070 (512: 0.071); n28672 k4096 4096: 0.283 (2048: 0.283); n4096 k14336 2048: 0.147 (1024: 0.150)."""
    cols = n // 256
    for splits in range(1, k // 32 + 1):
        if k % splits == 0 and (k // splits) % 32 == 0 and cols * splits >= sms:
            return k // splits
    return 32


def programs(stem):
    """-> [(leg, source, {define: value}, prec)] for a stem ([] when no Mojo program covers it)."""
    m = re.fullmatch(r'pt_ew_(\d+)', stem)
    if m:
        return [('mojo', 'ew.mojo', dict(N=m[1]), 'f32')]
    m = re.fullmatch(r'pt_fir_(\d+)_(\d+)', stem)
    if m:
        return [('mojo', 'stencil.mojo', dict(KIND=1, N=m[1], TAPS=m[2]), 'f32')]
    m = re.fullmatch(r'pt_firew_rowsum_(\d+)x(\d+)_(\d+)', stem)
    if m:
        return [('mojo', 'stencil.mojo', dict(KIND=2, R=m[1], C=m[2], TAPS=m[3]), 'f32')]
    m = re.fullmatch(r'pt_(conv|ewconvew)_(\d+)_(\d+)', stem)
    if m:
        return [('mojo', 'conv.mojo', dict(EW=int(m[1] == 'ewconvew'), N=m[2], KK=m[3]), 'f32')]
    m = re.fullmatch(r'pt_lsm_(\d+)_(\d+)', stem)
    if m:
        return [('mojo', 'lsm.mojo', dict(R=m[1], L=m[2]), 'f32')]
    m = re.fullmatch(r'pt_(softmax_rows|rowsum)_(\d+)', stem)
    if m:
        return [('mojo', 'rows.mojo', dict(KIND=int(m[1] == 'rowsum'), N=m[2]), 'f32')]
    m = re.fullmatch(r'pt_attn_(\d+)_(\d+)', stem)
    if m:  # the fused kernel with its key splits where it is the faster form on the dev round, else the unfused one
        fused, ns = ATTN.get((int(m[1]), int(m[2])), (0, 1))
        return [('mojo', 'attn.mojo', dict(T=m[1], D=m[2], FUSED=fused, NS=ns), 'f32')]
    m = re.fullmatch(r'pt_(decode|causal)_(\d+)_(\d+)', stem)
    if m:
        causal = int(m[1] == 'causal')
        return [('mojo', 'steps.mojo', dict(CAUSAL=causal, T=m[2], P=0, D=m[3], CH=STEP_CH[causal]), 'f32')]
    m = re.fullmatch(r'pt_(prefill|gen)_(\d+)_(\d+)_(\d+)', stem)
    if m:
        return [('mojo', 'steps.mojo', dict(CAUSAL=1, T=m[2], P=m[3], D=m[4], CH=STEP_CH[1]), 'f32')]
    m = re.fullmatch(r'pt_pj_m(\d+)_n(\d+)_k(\d+)_(tf32|bf16)', stem)
    if m:
        d = dict(KIND=0, M=m[1], N=m[2], K=m[3], BF16=int(m[4] == 'bf16'), IEEE=0)
        if m[1] == '1' and m[4] == 'bf16':  # the hand-written 16-byte-load GEVM (gevm.mojo), not linalg's gevm_kernel
            d.update(GEVM=1, KC=gevm_kc(int(m[2]), int(m[3])))
        if m[4] == 'tf32':  # linalg's TF32 kernels (operands truncated) and cuBLAS TF32 (rounded), as for the MLP rows
            return [('mojo', 'gemm.mojo', d, 'tf32'), ('mojo-cublas', 'gemm.mojo', dict(d, CUBLAS=1), 'tf32')]
        return [('mojo', 'gemm.mojo', d, m[4])]
    m = re.fullmatch(r'pt_(mlp|mlp2)_(\d+)_tf32', stem)
    if m:  # linalg's TF32 kernels (operands truncated to TF32), and cuBLAS TF32 (rounded) through linalg's vendor route
        d = dict(KIND=1 if m[1] == 'mlp' else 2, M=m[2], N=m[2], K=m[2], BF16=0, IEEE=0)
        return [('mojo', 'gemm.mojo', d, 'tf32'), ('mojo-cublas', 'gemm.mojo', dict(d, CUBLAS=1), 'tf32')]
    m = re.fullmatch(r'mm_(\d+)x(\d+)x(\d+)', stem)
    if m:
        d = dict(KIND=0, M=m[1], N=m[2], K=m[3], BF16=0)
        return [('mojo', 'gemm.mojo', dict(d, IEEE=1), 'f32'), ('mojo-tf32', 'gemm.mojo', dict(d, IEEE=0), 'tf32')]
    return []


def mojo_version():
    try:
        return subprocess.run([MOJO, '--version'], capture_output=True, text=True, timeout=60).stdout.split()[1]
    except Exception:  # noqa: BLE001
        return 'missing'


def modules(source, seen=None):
    """The program's source and, transitively, every module of benches/gpu/mojo/ it imports."""
    seen = [] if seen is None else seen
    f = SRC / source
    if f in seen or not f.exists():
        return seen
    seen.append(f)
    for m in re.findall(r'^from (\w+) import', f.read_text(), re.M):
        modules(f'{m}.mojo', seen)
    return seen


def build(source, defines, version):
    """The program's binary, built once per (sources, defines, mojo version): -> (path, build seconds; 0 if cached)."""
    h = hashlib.sha1(version.encode())
    for f in modules(source):  # the program and the helper modules it imports
        h.update(f.name.encode() + f.read_bytes())
    tag = '_'.join(f'{k}{v}' for k, v in sorted(defines.items()))
    h.update(tag.encode())
    out = BUILD / f'{Path(source).stem}_{tag}_{h.hexdigest()[:12]}'
    if out.exists():
        return out, 0.0
    BUILD.mkdir(parents=True, exist_ok=True)
    cmd = [MOJO, 'build', '-O3', '-j', JOBS, '-I', str(SRC)] + [f'-D{k}={v}' for k, v in defines.items()] + \
        [str(SRC / source), '-o', str(out) + '.tmp']
    t0 = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT)
    if r.returncode != 0:
        err = [x for x in (r.stdout + r.stderr).splitlines() if 'error' in x and 'Crashpad' not in x]
        raise RuntimeError(f'mojo build failed: {" | ".join(err[:3])[:300]}')
    os.replace(str(out) + '.tmp', out)
    return out, time.perf_counter() - t0


class Summ:
    """One output as the program summarized it (numel, first, last, Σx²): the tensor operations torch_bench.gate,
    torch_bench.ends and comp_bench.gate_f64 apply to an output (`o[0].item()`, `o[-1].item()`, `o.numel()`,
    `(o.double() ** 2).mean()`), so they gate it unchanged."""

    class _V:
        def __init__(self, v):
            self.v = v

        def item(self):
            return self.v

        def mean(self):
            return self.v

        def __float__(self):
            return float(self.v)

    def __init__(self, numel, first, last, sumsq):
        self.n, self.first, self.last, self.sumsq = numel, first, last, sumsq

    def numel(self):
        return self.n

    def __getitem__(self, i):
        if i in (0, -self.n):
            return Summ._V(self.first)
        if i in (-1, self.n - 1):
            return Summ._V(self.last)
        raise IndexError(i)

    def double(self):
        return self

    def reshape(self, *_):
        return self

    def __pow__(self, p):
        assert p == 2
        return Summ._V(self.sumsq / self.n)


def run(path, reps):
    r = subprocess.run([str(path), str(reps)], capture_output=True, text=True, timeout=TIMEOUT)
    lines = [x for x in r.stdout.splitlines() if x.startswith('mojo ')]
    if r.returncode != 0 or not any(x.startswith('mojo samples=') for x in lines):
        text = [x for x in (r.stdout + r.stderr).splitlines() if x.strip() and 'Crashpad' not in x]
        err = [x for x in text if re.search(r'error|Error|ERROR|out of memory', x) and 'stack trace' not in x]
        raise RuntimeError(f'run failed rc={r.returncode}: {" | ".join((err or text)[-3:])[:300]}')
    first, last, info, samples = [], [], {}, []
    cur = first  # the first call's outputs; after `mojo after_timed`, the last timed repetition's
    for x in lines:
        if x == 'mojo after_timed':
            cur = last
        elif x.startswith('mojo out '):
            kv = dict(t.split('=', 1) for t in x.split()[2:])
            cur.append(Summ(int(kv['numel']), float(kv['first']), float(kv['last']), float(kv['sumsq'])))
        elif x.startswith('mojo samples='):
            samples = sorted(float(v) for v in x.split('=', 1)[1].split(',') if v)
        else:
            k, v = x.split()[1].split('=', 1)
            info[k] = v
    if len(last) != len(first):
        raise RuntimeError(f'the program printed {len(first)} outputs after its first call, {len(last)} after its '
                           'timed repetitions')
    return first, last, info, samples


def ktrace(path, stem, leg):
    """The kernels one more run launches (1 gate call + 5 warm-ups + 3 timed = 9 program runs), from the trace."""
    kt, odir = os.environ.get('MOJO_KTRACE'), os.environ.get('MOJO_KTRACE_DIR')
    if not kt or not odir:
        return
    os.makedirs(odir, exist_ok=True)
    tsv = os.path.join(odir, f'{stem}.{leg}.tsv')
    if os.path.exists(tsv):
        os.remove(tsv)
    subprocess.run([str(path), '3'], capture_output=True, text=True, timeout=TIMEOUT,
                   env=dict(os.environ, CUDA_INJECTION64_PATH=kt, KTRACE_OUT=tsv))
    agg = {}
    for ln in open(tsv) if os.path.exists(tsv) else []:
        f = ln.rstrip('\n').split('\t')
        if f[0] == 'K':
            agg.setdefault(f[1], []).append((int(f[8]) - int(f[7])) / 1e3)
        elif f[0] == 'S':
            agg.setdefault(f'memset_{f[1]}B', []).append((int(f[3]) - int(f[2])) / 1e3)
    for name, us in sorted(agg.items(), key=lambda kv: -sum(kv[1])):
        us.sort()
        print(f'comp ktrace prog={stem} leg={leg} runs=9 kernel={name}|{len(us) / 9:g}|{us[len(us) // 2]:.2f}',
              flush=True)


def main():
    import torch_bench as tb  # torch imported for the gate's rules only (no CUDA context unless a GEMM cell's f64 ref)
    reps, vals_dir, stems = int(sys.argv[1]), sys.argv[2], sys.argv[3:]
    keep = [x for x in os.environ.get('MOJO_LEGS', '').split(',') if x]
    version = mojo_version()
    print(f'comp versions mojo={version} family=mojo', flush=True)
    for stem in stems:
        progs = programs(stem)
        if not progs:
            print(f'comp prog={stem} leg=mojo family=mojo prec=- FAILED no Mojo program for this stem', flush=True)
            continue
        for leg, source, defines, prec in progs:
            if keep and leg not in keep:
                continue
            scale = stem.startswith('pt_pj_')
            tol = 5e-2 if prec == 'bf16' else 1e-2 if scale and prec == 'tf32' else 1e-3
            try:
                path, build_s = build(source, defines, version)
                if os.environ.get('MOJO_BUILD_ONLY') == '1':
                    print(f'comp build prog={stem} leg={leg} build_s={build_s:.1f} bin={path}', flush=True)
                    continue
                outs, last, info, ts = run(path, reps)
                if stem.startswith('mm_'):
                    import comp_bench as cb
                    ok, dv = cb.gate_f64(stem, outs, tol)
                    ok2, dv2 = cb.gate_f64(stem, last, tol)
                else:
                    ok, dv = tb.gate(stem, outs, vals_dir, tol)
                    ok2, dv2 = tb.gate(stem, last, vals_dir, tol)
                # the gate holds for the first call AND for what the last timed repetition left (no drift)
                ok = ok if ok != 'yes' else ok2
                dv = max(dv, dv2)
                vals = tb.ends(outs)
                print(f'comp prog={stem} leg={leg} family=mojo prec={prec} n={len(ts)} min_ms={ts[0]:.4f} '
                      f'med_ms={ts[len(ts) // 2]:.4f} max_ms={ts[-1]:.4f} within={ok} maxdev={dv:.3e} tol={tol:g} '
                      f'setup_s={float(info.get("setup_s", "nan")):.1f} build_s={build_s:.1f} '
                      f'peak_mb={float(info.get("alloc_mb", "nan")):.1f} '
                      f'values={",".join(f"{v:.6g}" for v in vals)} samples={",".join(f"{t:.5f}" for t in ts)}',
                      flush=True)
                ktrace(path, stem, leg)
            except Exception as ex:  # noqa: BLE001 — one leg's failure is a row, not the session
                print(f'comp prog={stem} leg={leg} family=mojo prec={prec} FAILED {type(ex).__name__}: '
                      f'{str(ex)[:300]}', flush=True)


if __name__ == '__main__':
    main()
