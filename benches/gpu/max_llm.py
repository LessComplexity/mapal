#!/usr/bin/env python3
"""mojo-competitor-legs: the LLM layer rows as a MAX graph (Modular MAX 26.7, kernels written in Mojo), the way MAX's
own Llama runs a layer — the same layer, tensors and printed cells as torch_bench.llm_workload (`llm_tensors`'s laws,
the program's RoPE tables, GQA, causal mask, LLM_STEPS decode steps over a cache of the row's length).

The layer (max/nn/attention/attention_with_rope.py `AttentionWithRope`, max/nn/linear.py `MLP`):
  `ops.rms_norm` (Llama form) -> one fused QKV matmul (`x @ Wqkv.T`, MAX's Linear layout: weights [out, in]) ->
  `rope_split_store_ragged` (RoPE of Q and K, rotate-half: `interleaved=False`, K / V written into the paged KV cache)
  -> `flash_attention_ragged` (causal, GQA, over the paged cache) -> `x @ Wo.T` + residual [-> `ops.rms_norm` -> the
  fused gate|up matmul -> `ops.silu(g) * u` -> `x @ Wd.T` + residual].
The KV cache is MAX's paged cache (`MHAKVCacheParams`, page 128, one layer): its pages hold the row's cache laws, each
decode step writes its K / V in place at position p = L - S + t (`cache_lengths` = p) and attends rows <= p. A prefill
row is one ragged sequence of T tokens (cache length 0) through the same kernels. RoPE tables: the program's own
`cs` / `sn` interleaved into MAX's `freqs_cis` [positions, dh].

Decode is one compiled step graph run S times from Python, as MAX's pipelines run it. Each leg has two forms, named
as max_legs.py names them: `max` / `max-x3` / `max-bf16` call `Model.execute` per step (MAX's default path; the
step's KV inputs and dispatch metadata — MAX's own per-step `resolve_attn_key` partition count — prebuilt at setup);
the `-cg` twins (`max-cg`, `max-x3-cg`, `max-cg-bf16`) run under MAX's device graphs (`Model.capture` / `replay`, the
pipelines' `device_graph_capture=True`): one graph captured at the bucket length the serving runner captures
(`max_cache_length` = L: graph_capture.py buckets a cache length up to a probed multiple of 256 or the maximum), each
replay after the refresh copies of the step's inputs (`batch_inplace_copy`: the previous step's output, this step's
`cache_lengths`). A prefill row is one execute / one replay. Both forms are timed; the matrix takes the faster.
`fn.form` (printed by comp_bench as `form=`) records the form and the decode attention's partition count.

legs (`workload(stem, leg)`), precision = what the launched kernels compute (CUPTI names + their PTX):
  max       f32 tensors. Projections: M > 1 on MAX's multistage GEMM, `mma.sync` TF32 (linalg/matmul/gpu
            `_matmul_gpu`: `use_tf32=False` is SM100-only); M = 1 (b1 decode) on its GEMV, FFMA f32. Attention:
            MAX's f32 flash attention is `mma.sync` TF32 too (prefill `mha_depth128_float32`, decode
            `mha_decoding_depth128_float32`). prec = tf32 (b1 decode: f32 projections, tf32 attention).
  max-x3    f32 rows: every projection with M > 1 as Modular's own 3-term split (pipelines/.../minimax_music3/layers/
            conv.py `split_matmul`: hi = x rounded to bf16, lo = x - hi; x_hi·w_hi + x_hi·w_lo + x_lo·w_hi), the
            weight halves split once at setup, x_hi·w_hi and x_lo·w_hi as one matmul over [x_hi; x_lo] (w_hi read
            once); M = 1 keeps the f32 GEMV (nothing to split: on the b1 rows max-x3 would be the `max` graph, so it
            prints SKIPPED). Attention stays
            MAX's flash attention: MAX has no f32 attention on this GPU and its batched matmul is TF32 as well, so
            the leg is f32 in the projections, TF32 in attention: not like for like with Mapal's f32 rows.
  max-bf16  the layer in bfloat16 as torch_bench's bf16 mode does it (weights, cache, activations bf16; bf16
            `mma.sync` / GEMV with f32 accumulation): the `_bf16` rows' like-for-like leg; on `_bf16w` / `_bf16kv`
            (Mapal: f32 compute on bf16-stored weights / cache) the bf16 leg matrix.py counts for them, as it counts
            FlashAttention / FlashInfer (competitors.md), with less precise compute than Mapal's; the f32 rows'
            bf16 reference.
`_f8w` rows: no MAX leg (`Skip`, printed by comp_bench as a SKIPPED line with the reason): MAX's fp8 matmuls are
W8A8 (`matmul_static_scaled_float8`, `dynamic_scaled_matmul`: the activations quantized to fp8, bf16 out); the rows'
f8e4m3 weights against f32 activations have no MAX kernel (weight-only fp8 is Apple-only,
`_apple_weight_only_scaled_float8_matmul`). `px_` twins: `Skip` (dh = 16).
Split-K decode attention: MAX picks the partition count (`mha_decode_num_partitions`, as `resolve_attn_key`); with
more than one partition (B = 1 here) its combine is wrong on this GPU (`_Cache.inputs`) — MAX_LLM_NPART=1 forces
one, `label()` names that leg `<leg>-np1` and `fn.form` carries `np1`.

fn(*args) returns the layer's output [rows, D] (a torch tensor viewing MAX's buffer, through DLPack) after
`Accelerator().synchronize()` — torch_bench.gate's LLM form. For the results line: `prec(stem, leg)` (realized),
`label(leg)`, `legs_for(stem)`, `fn.form`, `fn.keep['compile_s']` / `fn.keep['npart']`.
"""
import importlib.metadata
import os
import re
import time

import numpy as np
import torch

import torch_bench as tb

try:  # comp_bench's `versions` line; this file imports in any venv (MAX itself only inside `workload`)
    __version__ = importlib.metadata.version('max')
except importlib.metadata.PackageNotFoundError:
    __version__ = 'missing'

# MAX's device memory manager grows its pool by a large share of the free device memory on a second model load in one
# process (measured: +11.8 GiB at the second prefill graph); the GPU is shared, so the pool is capped at 25 % (the
# legs' weights and caches are torch tensors shared through DLPack: MAX holds only the intermediates).
os.environ.setdefault('MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT', '25')

FORMS = ('max', 'max-x3', 'max-bf16')  # each with its device-graph twin (`cg_name`)
PAGE = 128  # MAX's default page (KVCacheParams.page_size: a multiple of 128)
SUFFIXES = ('_bf16w', '_bf16kv', '_bf16', '_tf32', '_f8w')


class Skip(LookupError):
    """A (row, leg) without a MAX form; comp_bench prints `SKIPPED <reason>` for it (never a silent drop)."""


def cg_name(leg):
    """A leg's device-graph twin, as max_legs.py names it: max-cg, max-x3-cg, max-cg-bf16."""
    return leg.replace('-bf16', '-cg-bf16') if leg.endswith('-bf16') else f'{leg}-cg'


def form_of(leg):
    """-> (form in FORMS, device graphs?)."""
    return leg.replace('-cg', ''), '-cg' in leg


LEGS = list(FORMS) + [cg_name(f) for f in FORMS]


def parse(stem):
    """-> dict(base, suffix, px, kind, B, L | T, S)."""
    suf = next((s for s in SUFFIXES if stem.endswith(s)), '')
    base = stem.replace('_pv', '').removesuffix(suf) if suf else stem.replace('_pv', '')
    px = base.startswith('px_')
    m = re.fullmatch(r'p[tx]_llm_(dec|blkdec)_b(\d+)_l(\d+)', base)
    if m:
        return dict(base=base, suffix=suf, px=px, kind=m[1], B=int(m[2]), L=int(m[3]),
                    S=3 if px else tb.LLM_STEPS, ffn=m[1] == 'blkdec')
    m = re.fullmatch(r'p[tx]_llm_(pre|blkpre)_t(\d+)', base)
    if m:
        return dict(base=base, suffix=suf, px=px, kind=m[1], T=int(m[2]), ffn=m[1] == 'blkpre')
    raise LookupError(f'max_llm: {stem} is not an LLM layer row (dec / blkdec / pre / blkpre)')


def b1(r):
    """A b1 decode row: every projection has M = 1 (MAX's f32 GEMV)."""
    return r['kind'] in ('dec', 'blkdec') and r['B'] == 1


def check(stem, leg):
    """-> the parsed row; raises LookupError for an unknown leg or stem, `Skip` (with the reason) for a (stem, leg)
    this module has no MAX form of."""
    if leg not in LEGS:
        raise LookupError(f'max_llm: unknown leg {leg} (legs: {", ".join(LEGS)})')
    r = parse(stem)
    if r['suffix'] == '_f8w':
        raise Skip('max_llm: no MAX f8e4m3-weight / f32-activation matmul on NVIDIA — its fp8 matmuls quantize the '
                   'activations too (W8A8, bf16 out); weight-only fp8 is Apple-only')
    if r['px']:
        raise Skip('max_llm: px_ twins have dh = 16; MAX flash attention takes depth 64 / 128 on NVIDIA')
    if form_of(leg)[0] == 'max-x3' and b1(r):
        raise Skip('max_llm: M = 1 — every projection already runs f32 on MAX (GEMV, FFMA); max-x3 would be the max '
                   'leg')
    return r


def label(leg):
    """The leg's name in a results line: `-np1` when MAX_LLM_NPART=1 forces one split-K decode partition (the
    correctness workaround below; it changes only the b1 decode rows — MAX already picks one partition at B >= 8)."""
    n = os.environ.get('MAX_LLM_NPART')
    return f'{leg}-np{n}' if n else leg


def legs_for(stem):
    """The legs of a row (each form and its `-cg` twin): `max` on f32 / _tf32 (like for like with _tf32 only),
    `max-x3` on f32 (b1 decode: SKIPPED, it is the `max` graph), `max-bf16` on every bf16 storage row (and as the f32
    rows' bf16 reference). A row without a MAX form (`_f8w`, `px_`) gets one leg whose workload raises `Skip`, so the
    results carry its SKIPPED line."""
    try:
        r = parse(stem)
    except LookupError:
        return []
    s = r['suffix']
    if s == '_f8w' or r['px']:
        return [cg_name('max')]
    out = (['max'] if s == '_tf32' else ['max-bf16'] if s in ('_bf16w', '_bf16kv', '_bf16')
           else ['max', 'max-x3', 'max-bf16'])
    return out + [cg_name(x) for x in out]


# REALIZED: what the launched kernels compute per leg and projection shape (M = 1: b1 decode), from the CUPTI
# kernel names of every row and the PTX of each kernel kind: `gemv_split_k_float32` fma.rn.f32,
# `multistage_gemm*_float32` / `mha*_float32` mma.sync tf32, `*_bfloat16` mma.sync bf16 (f32 accumulation).
REALIZED = {('max', 'm1'): 'f32-proj+tf32-attn', ('max', 'mn'): 'tf32',
            ('max-x3', 'm1'): 'f32-proj+tf32-attn', ('max-x3', 'mn'): 'f32x3-proj+tf32-attn',
            ('max-bf16', 'm1'): 'bf16', ('max-bf16', 'mn'): 'bf16'}


def prec(stem, leg):
    """The realized precision label of a (stem, leg) (comp_bench's `prec=`; its tolerance: bf16 5e-2, tf32 1e-2,
    anything else the f32 1e-3). LookupError as `workload` for a (stem, leg) without a MAX form."""
    r = check(stem, leg)
    return REALIZED[(form_of(leg)[0], 'm1' if b1(r) else 'mn')]


# ---- tensors ---------------------------------------------------------------------------------------------------

def _law_fill(dst, key, div, offset=0):
    """dst (any view) <- llm_law's values `((t % mod)·mul + add) % mod - off) / div` for t = offset + its flat
    index, in chunks (a b32 l8192 cache is 2^28 elements: no int64 index tensor of that size)."""
    mul, add, mod, off, _ = tb.OPS[key]
    flat, n = dst.view(-1), dst.numel()  # (dst contiguous)
    step = 1 << 24
    for s in range(0, n, step):
        t = torch.arange(offset + s, offset + min(n, s + step), device=tb.dev, dtype=torch.int64)
        flat[s:s + t.numel()] = ((((t % mod) * mul + add) % mod - off).to(torch.float32) / div).to(dst.dtype)


def _weights(P, rows, positions, ffn, dt, w16):
    """torch_bench.llm_tensors (no cache), weights transposed once to MAX's Linear layout [out, in]; gate | up
    concatenated as MAX's MLP fuses them. `w16`: weights rounded once to bf16 (the `_bf16w` rows' values)."""
    w = tb.llm_tensors(P, rows, positions, 0, ffn, torch.float32)
    r16 = (lambda t: t.to(torch.bfloat16).to(torch.float32)) if w16 else (lambda t: t)
    out = dict(x0=w['x0'], g1=w['g1'], wqkv=r16(w.pop('wqkv')).T.contiguous(), wo=r16(w.pop('wo')).T.contiguous(),
               fc=torch.stack((w['cs'], w['sn']), -1).reshape(positions, P['dh']).contiguous())
    if ffn:
        out['g2'] = w['g2']
        out['wgu'] = torch.cat((r16(w.pop('wg')).T, r16(w.pop('wu')).T), 0).contiguous()
        out['wd'] = r16(w.pop('wd')).T.contiguous()
    del w
    return {k: v.to(dt) for k, v in out.items()}


def _split(w):
    """Modular's split_halves: hi = w rounded to bf16 (exact in TF32), lo = w - hi."""
    hi = w.to(torch.bfloat16).to(torch.float32)
    return hi, w - hi


# ---- the MAX graph ---------------------------------------------------------------------------------------------

def _mx():
    from max import driver, engine, tree  # noqa: F401 — imported here: comp_bench imports this file in any venv
    from max.dtype import DType
    from max.graph import DeviceRef, Graph, TensorType, ops
    from max.nn.attention import MHAMaskVariant
    from max.nn.kernels import flash_attention_ragged, rope_split_store_ragged
    from max.nn.kv_cache import MHAAttnKey, MHAKVCacheParams, padded_lut_cols
    from max.nn.kv_cache.cache_params import packed_page_stride
    from max._kv_cache_ops import mha_decode_num_partitions
    return dict(driver=driver, engine=engine, tree=tree, DType=DType, DeviceRef=DeviceRef, Graph=Graph,
                TensorType=TensorType, ops=ops, MHAMaskVariant=MHAMaskVariant, fa=flash_attention_ragged,
                rope_store=rope_split_store_ragged, MHAAttnKey=MHAAttnKey, MHAKVCacheParams=MHAKVCacheParams,
                padded_lut_cols=padded_lut_cols, packed_page_stride=packed_page_stride,
                npart=mha_decode_num_partitions)


ACC = {}


def _acc(mx):
    if 'acc' not in ACC:
        ACC['acc'] = mx['driver'].Accelerator()
        ACC['sess'] = mx['engine'].InferenceSession(devices=[ACC['acc']])
    return ACC['acc'], ACC['sess']


def _build_graph(mx, P, rows, seqs, positions, ffn, dt, x3, params):
    """The layer as one graph over `rows` tokens of `seqs` ragged sequences: inputs (x, row offsets, g1, wqkv..,
    wo.., fc[, g2, wgu.., wd..], the paged KV cache's inputs...)."""
    ops, DType, TT, gpu = mx['ops'], mx['DType'], mx['TensorType'], mx['DeviceRef'].GPU()
    D, H, Hk, dh, F = P['D'], P['H'], P['Hk'], P['dh'], P['F']
    NQ = (H + 2 * Hk) * dh
    nw = 2 if x3 else 1
    names = ['x', 'ro', 'g1'] + [f'wqkv{i}' for i in range(nw)] + [f'wo{i}' for i in range(nw)] + ['fc']
    shapes = {'x': [rows, D], 'g1': [D], 'fc': [positions, dh], 'g2': [D]}
    for i in range(nw):
        shapes[f'wqkv{i}'], shapes[f'wo{i}'] = [NQ, D], [D, D]
        shapes[f'wgu{i}'], shapes[f'wd{i}'] = [2 * F, D], [D, F]
    if ffn:
        names += ['g2'] + [f'wgu{i}' for i in range(nw)] + [f'wd{i}' for i in range(nw)]
    kv_types = params.get_symbolic_inputs()
    flat_kv, kv_def = mx['tree'].flatten(kv_types)
    types = [TT(DType.uint32, [seqs + 1], gpu) if n == 'ro' else TT(dt, shapes[n], gpu) for n in names]

    def lin(x, w):  # MAX's Linear: x @ W.T
        if not x3:
            return x @ w[0].T
        xh = ops.cast(ops.cast(x, DType.bfloat16), dt)
        xl = x - xh
        m = x.shape[0]
        y = ops.concat([xh, xl], 0) @ w[0].T  # x_hi·w_hi and x_lo·w_hi: w_hi read once
        return y[:m] + y[m:] + xh @ w[1].T

    with mx['Graph']('max_llm_layer', input_types=types + list(flat_kv)) as g:
        v = {n: t.tensor for n, t in zip(names, g.inputs[:len(names)])}
        kv = mx['tree'].unflatten(kv_def, iter(g.inputs[len(names):]))[0]
        w = lambda n: [v[f'{n}{i}'] for i in range(nw)]  # noqa: E731
        lid = ops.constant(0, DType.uint32, device=mx['DeviceRef'].CPU())
        x = v['x']
        qkv = lin(ops.rms_norm(x, v['g1'], 1e-5), w('wqkv'))
        xq = mx['rope_store'](params, qkv, v['ro'], v['fc'], kv, lid, n_heads=H, interleaved=False)
        att = mx['fa'](params, xq.reshape((rows, H, dh)), v['ro'], kv, lid, mx['MHAMaskVariant'].CAUSAL_MASK,
                       dh ** -0.5)
        h1 = x + lin(att.reshape((rows, D)), w('wo'))
        if ffn:
            gu = lin(ops.rms_norm(h1, v['g2'], 1e-5), w('wgu'))
            h1 = h1 + lin(ops.silu(gu[:, :F]) * gu[:, F:], w('wd'))
        g.output(h1)
    return g, names, kv_types


class _Cache:
    """MAX's paged KV cache for `seqs` sequences of `length` positions (one layer, page 128): the pages as one torch
    tensor [pages + 1 (MAX's null page), 2, 1, 128, Hk, dh] shared with MAX through DLPack, the lookup table, and
    per-step host inputs (cache lengths, max lengths, dispatch metadata) built once."""

    def __init__(self, mx, P, seqs, length, dt, params):
        self.mx, Hk, dh = mx, P['Hk'], P['dh']
        self.np_ = -(-length // PAGE)
        n = seqs * self.np_
        self.blocks = torch.zeros(n + 1, 2, 1, PAGE, Hk, dh, device=tb.dev, dtype=dt)
        lut = torch.full((seqs, mx['padded_lut_cols'](self.np_)), n, dtype=torch.int32, device=tb.dev)
        lut[:, :self.np_] = torch.arange(n, dtype=torch.int32, device=tb.dev).view(seqs, self.np_)
        self.lut, self.seqs, self.params = lut, seqs, params

    def fill(self, kv16):
        """The decode rows' cache laws (kc0 'p', vc0 'a', ÷ 29; `kv16`: each rounded once to bf16) into the pages,
        sequence by sequence in torch_bench's [B, L, Hk, dh] order."""
        seqs, np_ = self.seqs, self.np_
        L = np_ * PAGE
        row = L * self.blocks.shape[4] * self.blocks.shape[5]
        tmp = torch.empty(np_, PAGE, self.blocks.shape[4], self.blocks.shape[5], device=tb.dev, dtype=torch.float32)
        for b in range(seqs):
            for side, key in ((0, 'p'), (1, 'a')):
                _law_fill(tmp, key, 29.0, offset=b * row)
                src = tmp.to(torch.bfloat16).to(torch.float32) if kv16 else tmp
                self.blocks[b * np_:(b + 1) * np_, side, 0] = src.to(self.blocks.dtype)
        del tmp

    def inputs(self, acc, cache_len, new):
        """The KV-cache graph inputs for a forward writing `new` tokens a sequence after `cache_len` cached ones."""
        mx = self.mx
        drv, tree = mx['driver'], mx['tree']
        valid = cache_len + new
        cl = torch.full((self.seqs,), cache_len, dtype=torch.int32, device=tb.dev)
        # MAX's split-K decode partition count (KVCacheParams.resolve_attn_key); MAX_LLM_NPART (a measurement flag)
        # forces one: on NVIDIA without FA3 the split-K combine (`mha_splitk_reduce[use_exp2=False]`) weighs the
        # partitions by e^(m_i - M) while the decode kernel keeps m_i in the log2 domain (an emulation of that combine
        # matches MAX to 1.1e-3 on a blkdec step, 9 % off the exact result) — NPART=1 has no combine.
        self.held = getattr(self, 'held', []) + [cl]  # the DLPack-shared tensors outlive their MAX buffers
        npart = int(os.environ.get('MAX_LLM_NPART') or mx['npart'](self.seqs, valid, self.params.n_kv_heads_per_device,
                                                                   acc))
        md = mx['MHAAttnKey'](batch_size=self.seqs, max_prompt_length=new,
                              num_partitions=npart).pack_into_buffer(acc, valid)
        blk = drv.Buffer.from_dlpack(self.blocks)
        kvt = type(self.params.get_symbolic_inputs()[0])
        kvv = kvt(kv_blocks=blk, cache_lengths=drv.Buffer.from_dlpack(cl.view(torch.uint32)),
                  lookup_table=drv.Buffer.from_dlpack(self.lut.view(torch.uint32)),
                  max_prompt_length=drv.Buffer.from_numpy(np.array([new], np.uint32)),
                  max_cache_length=drv.Buffer.from_numpy(np.array([valid], np.uint32)),
                  page_stride=mx['packed_page_stride'](blk), attention_dispatch_metadata=md)
        return tree.flatten((kvv,))[0], kvv, npart


def _instantiated(model):
    """MAX instantiates a captured device graph on background threads; its serving runner awaits them before the
    first replay (graph_capture.py `warmup_pre_ready`: `_await_device_graphs`) — so does setup here."""
    wait = getattr(model, '_await_device_graphs', None)
    if wait is not None:
        wait()


def workload(stem, leg):
    """-> (fn, args): fn(*args) runs the row (a decode row: its S steps) and returns the layer's output [rows, D]
    after MAX's stream is synchronized. Raises LookupError for a (stem, leg) without a MAX form."""
    r = check(stem, leg)
    mx = _mx()
    acc, sess = _acc(mx)
    DType = mx['DType']
    P = tb.LLM
    form, graph = form_of(leg)
    bf, x3 = form == 'max-bf16', form == 'max-x3'
    tdt, mdt = (torch.bfloat16, DType.bfloat16) if bf else (torch.float32, DType.float32)
    suf = r['suffix']
    w16, kv16 = suf in ('_bf16w', '_bf16kv', '_bf16'), suf in ('_bf16kv', '_bf16')
    dec = r['kind'] in ('dec', 'blkdec')
    rows = r['B'] if dec else r['T']
    seqs = rows if dec else 1  # decode: one token per sequence; prefill: one sequence of T tokens
    positions = r['L'] if dec else r['T']
    params = mx['MHAKVCacheParams'](dtype=mdt, head_dim=P['dh'], num_layers=1, devices=[mx['DeviceRef'].GPU()],
                                    n_kv_heads=P['Hk'], page_size=PAGE)
    t0 = time.perf_counter()
    g, names, _ = _build_graph(mx, P, rows, seqs, positions, r['ffn'], mdt, x3, params)
    model = sess.load(g)
    compile_s = time.perf_counter() - t0
    w = _weights(P, rows, positions, r['ffn'], tdt, w16 and not bf)
    if x3:
        for k in ('wqkv', 'wo', 'wgu', 'wd'):
            if k in w:
                w[k + '0'], w[k + '1'] = _split(w.pop(k))
    else:
        for k in ('wqkv', 'wo', 'wgu', 'wd'):
            if k in w:
                w[k + '0'] = w.pop(k)
    cache = _Cache(mx, P, seqs, positions, tdt, params)
    if dec:
        cache.fill(kv16 and not bf)
    ro = torch.arange(seqs + 1, dtype=torch.int32, device=tb.dev) * (1 if dec else rows)
    w['ro'] = ro.view(torch.uint32)
    torch.cuda.synchronize()
    Bf = mx['driver'].Buffer.from_dlpack
    consts = [Bf(w[n]) for n in names[1:]]
    x0 = Bf(w['x0'])
    # fn.keep: what the call reads (alive as long as fn) + compile_s (MAX's graph compile; the on-disk cache
    # ~/.cache/modular makes a repeat ~1 s) + npart (the decode steps' split-K partition counts).
    keep = dict(w=w, cache=cache, model=model, consts=consts, compile_s=compile_s, npart=[])
    mode = 'cg' if graph else 'eager'
    if not dec:
        kvin, _, _ = cache.inputs(acc, 0, rows)
        keep['kvin'] = kvin
        if graph:
            out = model.capture(1, x0, *consts, *kvin)
            _instantiated(model)
            keep['out'] = out

            def run_pre():
                model.replay(1, x0, *consts, *kvin)
                acc.synchronize()
                return torch.from_dlpack(out[0])
        else:
            def run_pre():
                o = model.execute(x0, *consts, *kvin)[0]
                acc.synchronize()
                return torch.from_dlpack(o)
        run_pre.keep, run_pre.form = keep, mode
        return run_pre, ()
    L, S = r['L'], r['S']
    steps = [cache.inputs(acc, L - S + t, 1) for t in range(S)]  # (flat kv inputs, their fields, npart)
    keep.update(steps=steps, npart=[s[2] for s in steps])
    drv = mx['driver']
    if graph:
        # graph_capture.py: one graph per dispatch key, captured at the bucket length (the probes' max_cache_length
        # = L); replay refreshes the device inputs (x, cache_lengths) by copy. Host inputs are read at capture.
        cap_in, cap_kv, cap_np = cache.inputs(acc, L - 1, 1)
        keep['npart'] = [cap_np] * S  # the captured graph's
        keep['xbuf'] = torch.empty_like(w['x0'])
        cap_x = Bf(keep['xbuf'])
        cap_x.inplace_copy_from(x0)
        out = model.capture(1, cap_x, *consts, *cap_in)
        _instantiated(model)
        keep.update(cap=(cap_x, cap_in, out))
        cl_src = [s[1].cache_lengths for s in steps]
        cl_dst = cap_kv.cache_lengths

        def run_dec():
            drv.batch_inplace_copy([cap_x, cl_dst], [x0, cl_src[0]])
            for t in range(S):
                if t:
                    drv.batch_inplace_copy([cap_x, cl_dst], [out[0], cl_src[t]])
                model.replay(1, cap_x, *consts, *cap_in)
            acc.synchronize()
            return torch.from_dlpack(out[0])
        run_dec.keep, run_dec.form = keep, f'cg:np{cap_np}'
        return run_dec, ()

    def run_eager():
        xb = x0
        for t in range(S):
            xb = model.execute(xb, *consts, *steps[t][0])[0]
        acc.synchronize()
        return torch.from_dlpack(xb)
    run_eager.keep, run_eager.form = keep, f'eager:np{"/".join(map(str, sorted(set(keep["npart"]))))}'
    return run_eager, ()
