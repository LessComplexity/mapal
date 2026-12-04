#!/usr/bin/env python3
"""MAX legs (comp_bench.py family `max`): the suite's non-LLM GPU rows as Modular MAX graphs (MAX 26.7, its kernels
written in Mojo), on torch_bench.py's own operands, gated and timed by comp_bench.py the way every leg is.

A row is written the way a MAX user writes it: `max.graph.ops` (matmul, softmax, reductions, conv2d — a conv1d through
it, as MAX's own `nn.Conv1D` does —, relu, where, elementwise), one graph per row compiled once by
`InferenceSession.load`; fusion and kernel choice are MAX's own. Operands are torch_bench's tensors (`tb.workload`,
`tb.op` / `law` / `bias`, the same values), handed to MAX zero-copy (DLPack); each output is the corner set
torch_bench's workload returns. `fn(*args)` executes and waits for MAX's stream (`Accelerator.synchronize`), so it
returns only when its work is done and `tb.timed`'s host clock covers it (MAX runs in torch's own primary CUDA
context — checked: one `cuCtx`, and
torch.cuda.synchronize waits for an executing MAX graph — so the harness's flush and sync act on the same device
context, with no context switch between them). Convolutions hold their data in MAX's native layouts (NHWC input; NCHW
does not compile on the GPU), made once at setup, and are autotuned at setup between MAX's NVIDIA conv routes and, on
the one-channel rows, the direct form (`pick`, as torch_bench's cudnn.benchmark autotunes torch's).

legs:
  max        the row as written; printed `max-tf32` when it realized TF32. Its precision is the REALIZED one, on this
             dispatch (sm_120: no tcgen05, not H100): an f32 matmul with both output extents > 1 runs on TF32 tensor
             cores (MAX's multistage GEMM, f32 in = mma m16n8k8 TF32, or cuBLAS TF32 where MAX hands the shape over;
             no opt-out: `use_tf32=False` is SM100-only), m == 1 or n == 1 MAX's f32 GEMV / GEVM; a conv2d with an
             RSCF filter runs MAX's naive Mojo kernel (f32), with an FCRS filter cuDNN under CUDNN_DEFAULT_MATH (TF32
             admitted: a numeric check against the f32 route decides what it took); a one-channel conv / FIR also as the
             direct form, Σ_k x[shifted by k]·w[k] over slices, which MAX fuses into one elementwise kernel (f32 FMA;
             `form=taps`); an attention row also as MAX's fused flash_attention_gpu (autotuned against the unfused
             graph; its realized precision from a check against the f64 attention — TF32 at d = 128, f32 at d = 64 —
             and a route of `max-x3` only when f32). `prec=tf32` when any op of the row
             took a TF32 path (`Ctx.tf32`), else f32 — checked against the CUPTI-captured kernels of every leg.
  max-x3     the f32 rows' like-for-like-f32 form: every TF32-path matmul / conv as Modular's own f32-accuracy pattern
             (pipelines/architectures/minimax_music3/layers/conv.py `split_matmul`): x = hi + lo with hi = x rounded
             to bf16, x·w = hi·hi + hi·lo + lo·hi (lo·lo dropped), each term a TF32 op, the operands split inside the
             graph per call — but a projection's weight (pj rows: a stored parameter) is split once at setup and the
             activation halves stacked, [x_hi; x_lo]·w_hi + x_hi·w_lo, as max_llm.py does for the layer's weights.
             f32-class, not IEEE f32 (measured ~1e-5 from the f64 product, against ~1e-6 for f32 and ~5e-4 for TF32).
             A row whose every op already runs f32 has no max-x3 leg (`legs`, `skipped`; a conv row whose both
             routes ran f32: `Skip`).
  max-bf16   the projections in bfloat16, as torch_bench's bf16 mode runs them (a, b bf16 throughout).
  -cg twins  max-cg, max-x3-cg, max-cg-bf16: the same compiled model under MAX's device graphs (`Model.capture` /
             `replay`, as MAX's serving pipelines replay their decode graphs — pipelines/lib/graph_capture.py):
             captured once at setup, each call one replay of the captured launches (no per-op host dispatch). A step
             loop captures one graph per step: a step's host index (the slice offset) is baked into its captured
             launch, as MAX's pipelines key a graph per length.
Step loops (decode / causal / prefill / gen): one compiled step graph executed per step from Python (MAX's own
pipelines drive their step graphs from Python), the K / V cache two device buffers the step stores its row into in
place (`BufferType`, `buffer_store_slice`), the masked softmax MAX's fused `ops.softmax` over the masked scores, a
zeroing graph first and a sum graph last (torch_bench's `zero_()` and
`o.sum()`), the prompt of a prefill one graph. The step index is a host scalar (slices take host offsets) and a device
scalar (the causal mask), both made once at setup.
"""
import functools
import importlib.metadata
import operator
import os
import re

# MAX's device memory manager (a VMM pool) grows by default to 95 % of the free device memory; capped (bytes) so a
# process beside others on the card stays moderate — the largest row, a 2048 x 28672 x 4096 split product, holds
# ~2.3 GB beside torch's operands; MAX commits the whole cap at its first allocation (device chunk 100 %). Set only
# when neither knob is: MAX reads the byte size first and ignores the percent when it is set (MLRT
# DeviceAllocator.cpp), so in one comp_bench process (max_llm.py sets the percent) this cap covers both modules' legs.
# MAX_POOL_BYTES overrides.
if not any(k in os.environ for k in ('MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE',
                                     'MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT')):
    os.environ['MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE'] = os.environ.get('MAX_POOL_BYTES', str(4 << 30))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from max import driver, engine  # noqa: E402
from max.dtype import DType  # noqa: E402
from max.graph import BufferType, DeviceRef, Graph, TensorType, ops  # noqa: E402
from max.graph.type import FilterLayout  # noqa: E402

import torch_bench as tb  # noqa: E402

__version__ = importlib.metadata.version('max')
GPU, CPU = DeviceRef.GPU(), DeviceRef.CPU()
DT = {torch.float32: DType.float32, torch.bfloat16: DType.bfloat16, torch.int64: DType.int64}
_ACC = _SESS = None
_KINDS = ('pj', 'fir', 'conv', 'convmc', 'attn', 'lsm', 'smlp', 'firew', 'ewconvew', 'decode', 'causal', 'prefill',
          'gen', 'loopmm', 'rt', 'softmax', 'rowsum', 'ew', 'fanout', 'diamond', 'mlp', 'mlp2', 'twin', 'epi', 'indep',
          'loop')
CONVS = ('fir', 'firew', 'conv', 'ewconvew', 'convmc')
TAPS = ('fir', 'firew', 'conv', 'ewconvew')  # one channel: the direct form over shifted slices is a route too
# rows whose every op runs f32 on MAX (GEMV-only matmuls or none): their max leg is already f32, no max-x3 twin.
_ALL_F32 = re.compile(r'pt_(ew_\d+|decode_\d+_\d+|causal_\d+_\d+|pj_m1_n\d+_k\d+|lsm_1_\d+)')


class Skip(Exception):
    """A leg this row does not run (comp_bench prints a SKIPPED line with the reason)."""


def session():
    global _ACC, _SESS
    if _SESS is None:
        _ACC = driver.Accelerator()
        _SESS = engine.InferenceSession(devices=[_ACC])
    return _ACC, _SESS


def kind(stem):
    if re.fullmatch(r'mm_\d+x\d+x\d+', stem):
        return 'mm'
    k = stem.split('_')[1] if stem.startswith('pt_') else ''
    return k if k in _KINDS else None


def legs(stem):
    """The max legs of a non-LLM row (comp_bench.legs_for): `_tf32` rows only `max` (TF32 is their face), the
    projections also bf16; `-cg` twins of each."""
    tf = stem.endswith('_tf32')
    base = stem.removesuffix('_tf32')
    if kind(base) is None:
        return []
    out = ['max'] if tf or _ALL_F32.fullmatch(base) or base.endswith('_bf16') else ['max', 'max-x3']
    if base.startswith('pt_pj_') and not tf:
        out.append('max-bf16')
    return out + [cg_name(x) for x in out]


def cg_name(leg):
    """A leg's device-graph twin: `-cg` before the precision suffix (max-cg, max-x3-cg, max-cg-bf16)."""
    return leg.replace('-bf16', '-cg-bf16') if leg.endswith('-bf16') else f'{leg}-cg'


def halves(x):
    """Modular's split_halves: a bf16-exact part and its f32 remainder."""
    hi = ops.cast(ops.cast(x, DType.bfloat16), DType.float32)
    return hi, x - hi


class Ctx:
    """A graph's build state: the leg's form (split, conv filter layout), and whether an op took a TF32 tensor-core
    path (the realized precision; a cuDNN conv's is set by `pick`'s numeric check)."""

    def __init__(self, x3, fcrs=False):
        self.x3, self.fcrs, self.tf32, self.split, self.form = x3, fcrs, False, 0, None

    def mm(self, a, b):
        m = int(a.shape[-2]) if a.rank > 1 else 1
        n = int(b.shape[-1]) if b.rank > 1 else 1
        # f32, both extents > 1: a TF32 tensor-core GEMM (MAX's multistage kernels, or cuBLAS TF32 where MAX hands the
        # shape to the vendor library); m == 1 / n == 1: MAX's f32 GEMV / GEVM
        tc = a.dtype == DType.float32 and m > 1 and n > 1
        if tc and self.x3:
            self.split += 1
            (ah, al), (bh, bl) = halves(a), halves(b)
            return ah @ bh + ah @ bl + al @ bh
        self.tf32 |= tc
        return a @ b

    def mm_w(self, a, wh, wl):
        """`-x3` against a stored weight split once at setup (wh, wl: its halves): [a_hi; a_lo]·w_hi as one GEMM (w_hi
        read once) + a_hi·w_lo — the same three products as `mm`'s split."""
        self.split += 1
        m = int(a.shape[0])
        ah, al = halves(a)
        hh = ops.concat([ah, al], 0) @ wh
        return hh[0:m] + hh[m:2 * m] + ah @ wl

    def conv(self, x, w):
        """NHWC conv2d. On this dispatch (NVIDIA, not SM100) an RSCF filter runs MAX's naive Mojo kernel
        (conv2d_gpu_naive_nhwc_rscf, f32 FMA), an FCRS one cuDNN under CUDNN_DEFAULT_MATH (TF32 admitted: the engine
        cuDNN picks decides). `-x3` splits a cuDNN conv."""
        lay = FilterLayout.FCRS if self.fcrs else FilterLayout.RSCF
        if self.x3 and self.fcrs and x.dtype == DType.float32:
            self.split += 1
            (xh, xl), (wh, wl) = halves(x), halves(w)
            return sum(ops.conv2d(p, q, filter_layout=lay) for p, q in ((xh, wh), (xh, wl), (xl, wh)))
        return ops.conv2d(x, w, filter_layout=lay)


def ttype(x, dev=None):
    return TensorType(DT[x.dtype], list(x.shape), dev or (CPU if x.device.type == 'cpu' else GPU))


def compile_graph(name, types, body, ctx):
    """types: [(TensorType | BufferType)]; body(ctx, *values) -> [outputs]."""
    _, sess = session()
    with Graph(name, input_types=types) as g:
        vals = [v.buffer if isinstance(t, BufferType) else v.tensor for v, t in zip(g.inputs, types)]
        g.output(*body(ctx, *vals))
    return sess.load(g)


def buf(x):
    if x.device.type == 'cpu':  # a host scalar input
        return driver.Buffer.from_numpy(x.numpy())
    return driver.Buffer.from_dlpack(x.contiguous())


def flat(outs):
    return [torch.from_dlpack(o).reshape(-1) for o in outs]


def law_g(n, key, shift, base):
    """tb.op(key, n, shift) in the graph: ((t + shift)·mul + add) % mod − off, widened, ÷ div; t counted from
    `base`, a run-time host scalar (0): with literal bounds MAX folds the whole law into a compile-time constant."""
    mul, add, mod, off, div = tb.OPS[key]
    t = ops.range(base + shift, base + (n + shift), 1, out_dim=n, dtype=DType.int64, device=GPU)
    return ops.cast((t * mul + add) % mod - off, DType.float32) / div


def total(xs):
    xs = list(xs)
    return functools.reduce(operator.add, xs[1:], xs[0])


def plain(stem, bf, fcrs=False, x3=False, route=None):
    """A one-graph row -> (operands, body(ctx, *values) -> outputs), torch_bench.workload's math on its operands
    (`fcrs`: a conv's filter in FCRS — torch's own [out, in, kh, kw] — else RSCF; `x3`: a projection's weight split
    once at setup; route `taps`: a one-channel conv / FIR as the direct form, Σ over the filter's taps of the input
    slice the tap reads times the tap — conv1d / conv2d's own definition, fused by MAX into one elementwise kernel;
    route `flash`: an attention row as MAX's fused flash_attention_gpu, one head of [1, T, 1, d])."""
    m = re.fullmatch(r'mm_(\d+)x(\d+)x(\d+)', stem)
    if m:  # a tile_bench cell (comp_bench gates it against the f64 product)
        M, N, K = map(int, m.groups())
        return (tb.op('a', M * K).view(M, K), tb.op('b', K * N).view(K, N)), lambda c, a, b: [c.mm(a, b)]
    if stem.startswith('pt_rt_mlp2_'):  # every request's operands made inside the call, as the torch leg does: from
        # a run-time base (a host scalar input, 0). With literal bounds MAX folds the 16 request operands into
        # compile-time constants (captured: no range / law kernel in the call), skipping the row's per-request work.
        n = int(stem.rsplit('_', 1)[1])
        _, args = tb.workload(stem)

        def rt(c, z, b, e, g, p, b1, b2):
            firsts = []
            for it in range(8):
                a, f = law_g(n * n, 'a', it, z).reshape([n, n]), law_g(n * n, 'f', it, z).reshape([n, n])
                h = c.mm(ops.relu(c.mm(a, b) + b1), e) + c.mm(ops.relu(c.mm(f, g) + b2), p)
                firsts.append(h[0:1, 0:1].reshape([1]))
            return [h, ops.concat(firsts, 0)]
        return (torch.zeros((), dtype=torch.int64),) + tuple(args), rt
    _, args = tb.workload(stem, 'bf16' if bf else 'eager')
    k = kind(stem)
    if k == 'pj' and x3:  # the projection's weight is a stored parameter (gen_tiles.py; its `_bf16` twin stores it
        a, b = args       # narrowed): its halves made once at setup, as max_llm.py's legs split the layer's weights
        bh = b.to(torch.bfloat16).to(torch.float32)
        return (a, bh, b - bh), lambda c, a, bh, bl: [c.mm_w(a, bh, bl)]
    if k == 'pj':
        return args, lambda c, a, b: [c.mm(a, b)]
    taps = route == 'taps'
    if taps and k in ('fir', 'firew'):  # out[i] = Σ_j s[i + j]·c[j]
        s, w = args[0].reshape(-1), args[1].reshape(-1)
        nt, n = w.numel(), args[0].numel() - args[1].numel() + 1

        def fir(s, w):
            return total(s[j:j + n] * w[j:j + 1] for j in range(nt))
        if k == 'fir':
            return (s, w), lambda c, s, w: [fir(s, w)]
        R, C, _ = map(int, re.findall(r'\d+', stem))
        return (s, w), lambda c, s, w: [ops.sum(ops.relu(fir(s, w) * 0.5).reshape([R, C]), axis=1)]
    if taps and k in ('conv', 'ewconvew'):  # out[y, x] = Σ_ij img[y + i, x + j]·w[i, j]
        img, wt = args
        kk, n = wt.shape[-1], img.shape[-1] - wt.shape[-1] + 1
        x, f = img.view(img.shape[2], img.shape[3]), wt.view(kk, kk)

        def conv(x, f):
            return total(x[i:i + n, j:j + n] * f[i:i + 1, j:j + 1] for i in range(kk) for j in range(kk))
        if k == 'conv':
            return (x, f), lambda c, x, f: [conv(x, f)]
        return (x, f), lambda c, x, f: [ops.relu(conv(x * 0.5 + 0.25, f))]
    if k in ('fir', 'firew'):  # conv1d through conv2d: NHWC [1, 1, L, 1], RSCF [1, taps, 1, 1] / FCRS [1, 1, 1, taps]
        s, w = args[0].view(1, 1, -1, 1), args[1].view(1, 1, 1, -1) if fcrs else args[1].view(1, -1, 1, 1)
        if k == 'fir':
            return (s, w), lambda c, s, w: [c.conv(s, w)]
        R, C, _ = map(int, re.findall(r'\d+', stem))
        return (s, w), lambda c, s, w: [ops.sum(ops.relu(c.conv(s, w) * 0.5).reshape([R, C]), axis=1)]
    if k in ('conv', 'ewconvew'):  # one channel: NCHW [1, 1, w, w] is NHWC [1, w, w, 1]
        img, wt = args
        x, f = img.view(1, img.shape[2], img.shape[3], 1), wt if fcrs else wt.view(wt.shape[2], wt.shape[3], 1, 1)
        if k == 'conv':
            return (x, f), lambda c, x, f: [c.conv(x, f)]
        return (x, f), lambda c, x, f: [ops.relu(c.conv(x * 0.5 + 0.25, f))]
    if k == 'convmc':  # NCHW -> NHWC, FCRS -> RSCF; NHWC's flat [0] / [last] are NCHW's
        img, wt = args
        return (img.permute(0, 2, 3, 1).contiguous(), wt if fcrs else wt.permute(2, 3, 1, 0).contiguous()), \
            lambda c, x, f: [c.conv(x, f)]
    if k == 'attn':
        d = int(stem.rsplit('_', 1)[1])
        sd = float(f'{d ** 0.5:.1f}')
        if route == 'flash':
            from max.nn.attention import MHAMaskVariant
            from max.nn.kernels import flash_attention_gpu
            T = int(args[0].shape[0])
            return tuple(x.view(1, T, 1, d) for x in args), lambda c, q, kk, v: [flash_attention_gpu(
                q, kk, v, mask_variant=MHAMaskVariant.NULL_MASK, scale=1.0 / sd)]
        return args, lambda c, q, kk, v: [c.mm(ops.softmax(c.mm(q, kk.T) / sd), v)]
    if k == 'lsm':
        return args, lambda c, q, w: [ops.softmax(c.mm(q, w) / 4.0)]
    if k == 'smlp':
        return args, lambda c, x, w1, w2, b1: [c.mm(ops.relu(c.mm(x, w1) + b1), w2)]
    if k == 'loopmm':
        iters = int(stem.rsplit('_', 1)[1])

        def loopmm(c, x, w):
            for _ in range(iters):
                x = c.mm(x, w)
            return [x[0:1, 0:1].reshape([1])]
        return args, loopmm
    n = int(stem.rsplit('_', 1)[1])
    bodies = {
        'softmax': lambda c, a, b: [ops.softmax(c.mm(a, b) / float(n))],
        'rowsum': lambda c, a, b: [ops.sum(c.mm(a, b), axis=1)],
        'ew': lambda c, a, b: [(a * 3.0 + 2.0) * b],
        'fanout': lambda c, a, b, e: (lambda cc: [cc, cc * 0.5 + 1.0, c.mm(cc, e)])(c.mm(a, b)),
        'diamond': lambda c, a, b, e, g: (lambda cc: [c.mm(cc, e) + c.mm(cc, g)])(c.mm(a, b)),
        'mlp': lambda c, a, b, e: [c.mm(c.mm(a, b) * 0.5, e)],
        'mlp2': lambda c, a, b, e, f, g, p, b1, b2: [c.mm(ops.relu(c.mm(a, b) + b1), e),
                                                     c.mm(ops.relu(c.mm(f, g) + b2), p)],
        'twin': lambda c, a, b, e, f: [c.mm(a, b), c.mm(e, f)],
        'epi': lambda c, a, b: [c.mm(a, b) * 0.5 + 1.0],
        'indep': lambda c, a, b, e, f: [c.mm(a, b) + c.mm(e, f)],
    }
    if k == 'loop':
        def lp(c, x, w):
            for _ in range(8):
                x = ops.relu(c.mm(x, w))
            return [x]
        return args, lp
    return args, bodies[k]


def build(stem, x3, bf, fcrs, route=None):
    ops_, body = plain(stem, bf, fcrs, x3, route)
    ctx = Ctx(x3, fcrs)
    model = compile_graph(stem + ('_fcrs' if fcrs else f'_{route}' if route else ''), [ttype(x) for x in ops_], body,
                          ctx)
    return model, tuple(buf(x) for x in ops_), ctx, ops_  # the torch operands back the zero-copy buffers


def execute(model, bufs):
    o = model.execute(*bufs)
    _ACC.synchronize()
    return o


def pick(stem, x3, bf):
    """The row's graph. A conv row is autotuned at setup between its MAX routes (as torch_bench's cudnn.benchmark
    autotunes torch's): the RSCF naive kernel (f32), cuDNN (FCRS) — cuDNN's realized precision from a numeric check
    against the f32 kernel (TF32 when they differ past 1e-5), split under `-x3` when TF32 — and on a one-channel row
    the direct form over shifted slices (`taps`, f32 FMA); the fastest (median of 10 calls) is the leg's."""
    if kind(stem) == 'attn':
        return pick_attn(stem, x3, bf)
    if kind(stem) not in CONVS:
        return build(stem, x3, bf, False)
    rs, fc = build(stem, False, bf, False), build(stem, False, bf, True)
    ref, got = flat(execute(rs[0], rs[1]))[0].double(), flat(execute(fc[0], fc[1]))[0].double()
    fc[2].tf32 = ((got - ref).abs().max() / ref.abs().max()).item() > 1e-5
    if x3 and not fc[2].tf32:
        raise Skip('every MAX conv route runs f32 on this row (the naive kernel, cuDNN\'s FMA engine, the direct '
                   'form): max-x3 would be the max leg')
    if x3:
        fc = build(stem, True, bf, True)
    rs[2].form, fc[2].form = 'rscf-naive', 'fcrs-cudnn' + ('-x3' if fc[2].split else '')
    routes = [rs, fc]
    if kind(stem) in TAPS and not x3:
        routes.append(build(stem, False, bf, False, 'taps'))
        routes[-1][2].form = 'taps'
    return fastest(routes)


def fastest(routes):
    """The route with the smallest median of 10 calls (setup, untimed)."""
    ms = [tb.timed(lambda *b, m=c[0]: execute(m, b), c[1], 10, None)[5] for c in routes]
    return routes[ms.index(min(ms))]


def pick_attn(stem, x3, bf):
    """An attention row, autotuned at setup between the unfused graph (matmul, softmax, matmul) and MAX's fused
    flash_attention_gpu. The flash kernel's realized precision is decided against the f64 attention: on f32 inputs
    MAX dispatches its fused flash kernel at head size 128 (captured: mha_depth128_float32, f32 operands on TF32 mma:
    2e-3 from f64) and its naive path otherwise (nn/attention/gpu/mha.mojo `mha_gpu_naive`, "depth != 128"; captured:
    mha_bmm0 / softmax_temperature / mha_bmm1 float32, f32 FMA: 1e-6), so it is a route of the `max` leg always, and of
    the f32-class `max-x3` leg only when it ran f32 (`form=attn-op-tf32` / `attn-op-f32`)."""
    un, fa = build(stem, x3, bf, False), build(stem, False, bf, False, 'flash')
    q, kk, v = (x.double().reshape(-1, x.shape[-1]) for x in fa[3])
    ref = torch.softmax(q @ kk.T / float(f'{q.shape[1] ** 0.5:.1f}'), dim=1) @ v
    got = flat(execute(fa[0], fa[1]))[0].double().view_as(ref)
    fa[2].tf32 = ((got - ref).abs().max() / ref.abs().max()).item() > 1e-5
    un[2].form, fa[2].form = 'unfused' + ('-x3' if un[2].split else ''), 'attn-op-' + ('tf32' if fa[2].tf32 else 'f32')
    return fastest([un] + ([fa] if not (x3 and fa[2].tf32) else []))


def one_graph(stem, x3, bf, cg):
    model, bufs, ctx, keep = pick(stem, x3, bf)
    acc, _ = session()
    if cg:
        outs = model.capture(0, *bufs)
        model.replay(0, *bufs)
        acc.synchronize()

        def fn(*b):
            model.replay(0, *b)
            acc.synchronize()
            return outs
    else:
        def fn(*b):
            o = model.execute(*b)
            acc.synchronize()
            return o
    fn.outs, fn.ctx, fn.keep = flat, ctx, (keep, model)
    if ctx.form:
        fn.form = ctx.form
    return fn, bufs


def loop_operands(T, d):
    """torch_bench's decode / causal / prefill operands (row t's written values F, queries Q, the projections)."""
    w = 16 * d
    wk = tb.law(d * d, 7, 13, 101, 50, float(w)).view(d, d)
    wv = tb.law(d * d, 11, 57, 103, 51, float(w)).view(d, d)
    F = tb.law(T * d, 7, 13, 101, 50, 64.0).view(T, d)
    Q = tb.law(T * d, 5, 3, 97, 48, float(w)).view(T, d)
    return F, Q, wk, wv


def step_loop(stem, x3, cg):
    """decode / causal / prefill / gen: torch_bench's loops — S steps, each storing its K / V row in place and
    attending; the outputs [o, o, Σo] (+ Σpo after a prefill's prompt)."""
    k = kind(stem)
    n = [int(v) for v in stem.split('_')[2:]]
    T, P, d = n if len(n) == 3 else (n[0], 0, n[1])
    causal = k != 'decode'
    scale = d ** 0.5
    acc, _ = session()
    F, Q, wk, wv = loop_operands(T, d)
    Kt, Vt = torch.empty(T, d, device='cuda'), torch.empty(T, d, device='cuda')
    ctx = Ctx(x3)
    f32, i64 = DType.float32, DType.int64
    cache = [BufferType(f32, [T, d], GPU), BufferType(f32, [T, d], GPU)]

    def softmax_v(c, s, mask, V):  # masked rows contribute 0 (torch_bench softmax_v)
        # MAX's fused softmax over the masked scores: a masked score's exp((-1e9 - max) / scale) is 0 in f32, so this
        # is torch_bench's where(mask, exp((s - max) / scale), 0) @ V / Σp, normalized before the product
        return c.mm(ops.softmax(ops.where(mask, s, ops.constant(-1e9, f32, GPU)) / scale), V)

    def init(c, K, V):
        K[...] = ops.broadcast_to(ops.constant(0.0, f32, GPU), [T, d])
        V[...] = ops.broadcast_to(ops.constant(0.0, f32, GPU), [T, d])
        return [ops.broadcast_to(ops.constant(0.0, f32, GPU), [d])]

    def step(c, th, td, o, Fv, Qv, wkv, wvv, K, V):
        xr = (Fv[th] + o).reshape([1, d])
        K[th] = c.mm(xr, wkv).reshape([d])
        V[th] = c.mm(xr, wvv).reshape([d])
        s = c.mm(K[...], Qv[th].reshape([d, 1])).reshape([1, T])  # the cache after this step's store
        if not causal:
            return [c.mm(s, V[...]).reshape([d])]
        rows = ops.range(0, T, 1, out_dim=T, dtype=i64, device=GPU).reshape([1, T])
        return [softmax_v(c, s, rows <= td, V[...]).reshape([d])]

    def prompt(c, Fv, Qv, wkv, wvv, K, V):
        init(c, K, V)
        K[0:P] = c.mm(Fv[0:P], wkv)
        V[0:P] = c.mm(Fv[0:P], wvv)
        rows = ops.range(0, T, 1, out_dim=T, dtype=i64, device=GPU).reshape([1, T])
        cols = ops.range(0, P, 1, out_dim=P, dtype=i64, device=GPU).reshape([P, 1])
        po = softmax_v(c, c.mm(Qv[0:P], K[...].T), rows <= cols, V[...])
        return [po[P - 1], ops.sum(po.reshape([P * d]), axis=0)]

    ops_t = [ttype(x) for x in (F, Q, wk, wv)]
    step_t = [TensorType(i64, [], CPU), TensorType(i64, [], GPU), TensorType(f32, [d], GPU)] + ops_t + cache
    m_step = compile_graph(f'{stem}_step', step_t, step, ctx)
    m_first = (compile_graph(f'{stem}_prompt', ops_t + cache, prompt, ctx) if P else
               compile_graph(f'{stem}_init', cache, init, ctx))
    m_sum = compile_graph(f'{stem}_sum', [TensorType(f32, [d], GPU)], lambda c, o: [ops.sum(o, axis=0)], ctx)
    bF, bQ, bk, bv, bK, bV = (buf(x) for x in (F, Q, wk, wv, Kt, Vt))
    th = [driver.Buffer.from_numpy(np.array(t, dtype=np.int64)) for t in range(T)]
    td = [driver.Buffer.from_numpy(np.array(t, dtype=np.int64)).to(acc) for t in range(T)]
    first_in = (bF, bQ, bk, bv, bK, bV) if P else (bK, bV)

    if not cg:
        def run():
            r = m_first.execute(*first_in)
            o, extra = r[0], r[1:]
            for t in range(P, T):
                o = m_step.execute(th[t], td[t], o, bF, bQ, bk, bv, bK, bV)[0]
            s = m_sum.execute(o)[0]
            acc.synchronize()
            return [o, o, s] + extra
    else:  # one captured graph per step (its host offset baked in), chained through the captured output buffers
        r = m_first.capture(0, *first_in)
        extra, last, steps = r[1:], r[0], []
        for t in range(P, T):
            ins = (th[t], td[t], last, bF, bQ, bk, bv, bK, bV)
            last = m_step.capture(t + 1, *ins)[0]
            steps.append((t + 1, ins))
        res = [last, last, m_sum.capture(0, last)[0]] + extra

        def run():
            m_first.replay(0, *first_in)
            for key, ins in steps:
                m_step.replay(key, *ins)
            m_sum.replay(0, last)
            acc.synchronize()
            return res
        run()

    def fn(*_):
        return run()

    def post(outs):
        t = [torch.from_dlpack(x).reshape(-1) for x in outs]
        return [t[0], t[1], t[2]] + t[3:]
    fn.outs, fn.ctx, fn.keep = post, ctx, (F, Q, wk, wv, Kt, Vt, m_step, m_first, m_sum, th, td)
    return fn, ()


def workload(stem, leg):
    """-> (fn, args): fn(*args) runs the row on MAX and returns MAX's output buffers; fn.outs maps them to
    torch_bench's corner list (gating), fn.prec is the leg's realized precision."""
    base = re.sub(r'^pt_gen_', 'pt_prefill_', stem.removesuffix('_tf32'))  # pt_gen is pt_prefill's math
    if leg not in legs(stem):
        raise LookupError(f'no {leg} leg for {stem}')
    form = leg.replace('-cg', '')
    x3, bf, cg = form == 'max-x3', form == 'max-bf16', '-cg' in leg
    loop = kind(base) in ('decode', 'causal', 'prefill')
    fn, args = step_loop(base, x3, cg) if loop else one_graph(base, x3, bf, cg)
    # the realized precision: bf16 / f32 for the bf16 and split forms, else tf32 when an op took a TF32 path
    fn.prec = 'bf16' if bf else 'f32' if x3 or not fn.ctx.tf32 else 'tf32'
    return fn, args


def skipped(stem):
    """(leg, reason) of the max legs a row does not run (printed as `SKIPPED` lines)."""
    base = stem.removesuffix('_tf32')
    if kind(base) is None or stem.endswith('_tf32') or base.endswith('_bf16') or not _ALL_F32.fullmatch(base):
        return []
    why = 'every op of this row runs f32 on MAX (GEMV or no matmul): max-x3 would be the max leg'
    return [('max-x3', why), ('max-x3-cg', why)]
