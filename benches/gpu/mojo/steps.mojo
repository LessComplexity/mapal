# The step loops (torch_bench `decode`, `causal`, `prefill`; `gen` is prefill's math): T steps over a K / V cache of
# T rows of D, the loop on the host in Mojo — no Python in it, two launches a step, compiled once.
#   wk, wv = law(D², …) ÷ 16D; F = law(T·D, 7, 13, 101, 50) ÷ 64 (row t: step t's input before + o); Q ÷ 16D.
#   step t: xr = F[t] + o; K[t] = xr·wk; V[t] = xr·wv; s_j = K[j]·Q[t] (j ≤ t)
#     CAUSAL=0 (decode): o = Σ_j s_j·V[j]
#     CAUSAL=1:          o = Σ_j p_j·V[j] / Σ_j p_j,  p_j = exp((s_j − max s) / √D)
#   P > 0 (prefill / gen): first K[:P] = F[:P]·wk, V[:P] = F[:P]·wv, po = causal softmax(Q[:P]·K[:P]ᵀ)·V[:P]
#     (mm.Blas.mm, cuBLAS IEEE f32, and a row kernel), o = po[P − 1]; the steps run t = P … T − 1.
#   outputs (torch_bench's order): o, o, Σo (+ Σpo), the sums on the device inside the clock as torch's are.
# Kernels (IEEE f32 FFMA): `kv` — o from the previous step's attention partials (each block combines them), then
# K[t] and V[t], 32 columns a block; `attend` — the rows j ≤ t in chunks of CH, a block a chunk: its scores (a warp a
# row), the chunk's (max, Σp, Σ p·V) partial; `combine` — the last step's o; `sums`.
from std.math import ceildiv, exp
from std.sys import get_defined_int
from std.time import perf_counter_ns
from std.utils.numerics import min_or_neg_inf

from max.gpu import block_idx, thread_idx, lane_id, warp_id
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.primitives import block, warp
from max.gpu.sync import barrier
from std.memory import stack_allocation

from harness import F32, FPtr, Program, arg_reps, bench, fill_law, new_op, summary
from mm import Blas

comptime CAUSAL = get_defined_int["CAUSAL", 0]()
comptime T = get_defined_int["T", 1024]()
comptime P = get_defined_int["P", 0]()
comptime D = get_defined_int["D", 256]()
comptime BLOCK = 256
comptime NW = BLOCK // 32  # warps a block
comptime CH = get_defined_int["CH", 64]()  # cache rows an `attend` block
comptime PW = D + 2  # a partial: (max, Σp, Σ p·V[·, 0..D))
comptime COLS = 32  # output columns a `kv` block
comptime SUMS = 1024  # the sums kernel's threads
comptime INV_SCALE = Float32(1.0) / Float32(16.0) if D == 256 else Float32(-1.0)  # ÷ √D (exact for D = 256)


@inline(.always)
def combined(part: FPtr, nb: Int, d: Int) -> Float32:
    """o[d] from nb partials."""
    comptime if CAUSAL == 0:
        var o: Float32 = 0
        for b in range(nb):
            o += part[unsafe_offset=b * PW + 2 + d]
        return o
    else:
        var big = min_or_neg_inf[F32]()
        for b in range(nb):
            big = max(big, part[unsafe_offset=b * PW])
        var num: Float32 = 0
        var den: Float32 = 0
        for b in range(nb):
            var w = exp((part[unsafe_offset=b * PW] - big) * INV_SCALE)
            den += w * part[unsafe_offset=b * PW + 1]
            num += w * part[unsafe_offset=b * PW + 2 + d]
        return num / den


def kv_kernel(kc: FPtr, vc: FPtr, part: FPtr, o0: FPtr, f: FPtr, wk: FPtr, wv: FPtr, t: Int64, nb: Int64):
    """xr = F[t] + o (o: o0 when nb = 0, else the partials combined); K[t] or V[t], columns COLS·(block % D/COLS)."""
    var xs = stack_allocation[D, F32, address_space=.SHARED]()
    var red = stack_allocation[NW * COLS, F32, address_space=.SHARED]()
    var tid = Int(thread_idx.x)
    var ti = Int(t)
    for d in range(tid, D, BLOCK):
        var o = o0[unsafe_offset=d] if nb == 0 else combined(part, Int(nb), d)
        xs[unsafe_offset=d] = f[unsafe_offset=ti * D + d] + o
    barrier()
    comptime per = D // COLS
    var w = wk if Int(block_idx.x) < per else wv
    var dst = kc if Int(block_idx.x) < per else vc
    var col = (Int(block_idx.x) % per) * COLS + tid % COLS
    var g = tid // COLS  # this thread's rows: g, g + BLOCK/COLS, …
    var acc: Float32 = 0
    for i in range(g, D, BLOCK // COLS):
        acc += xs[unsafe_offset=i] * w[unsafe_offset=i * D + col]
    red[unsafe_offset=g * COLS + tid % COLS] = acc
    barrier()
    if g == 0:
        var s: Float32 = 0
        comptime for h in range(BLOCK // COLS):
            s += red[unsafe_offset=h * COLS + tid]
        dst[unsafe_offset=ti * D + col] = s


def attend_kernel(part: FPtr, kc: FPtr, vc: FPtr, q: FPtr, t: Int64):
    """The chunk of rows j0 … j0 + CH − 1 (j ≤ t) of step t: its partial."""
    var sc = stack_allocation[CH, F32, address_space=.SHARED]()
    var tid = Int(thread_idx.x)
    var lane = Int(lane_id())
    var wid = Int(warp_id())
    var ti = Int(t)
    var j0 = Int(block_idx.x) * CH
    var n = min(CH, ti + 1 - j0)  # valid rows
    var qv = SIMD[F32, D // 32]()
    comptime for k in range(D // 32):
        qv[k] = q[unsafe_offset=ti * D + 32 * k + lane]
    for r in range(wid, CH, NW):
        var s: Float32 = 0
        if r < n:
            comptime for k in range(D // 32):
                s += kc[unsafe_offset=(j0 + r) * D + 32 * k + lane] * qv[k]
            s = warp.sum(s)
        if lane == 0:
            sc[unsafe_offset=r] = s
    barrier()
    var m: Float32 = 0
    var l: Float32 = 0
    comptime if CAUSAL == 1:
        m = min_or_neg_inf[F32]()
        for r in range(n):
            m = max(m, sc[unsafe_offset=r])
    for d in range(tid, D, BLOCK):
        var acc: Float32 = 0
        for r in range(n):
            var p = sc[unsafe_offset=r]
            comptime if CAUSAL == 1:
                p = exp((p - m) * INV_SCALE)
                l += p
            acc += p * vc[unsafe_offset=(j0 + r) * D + d]
        part[unsafe_offset=Int(block_idx.x) * PW + 2 + d] = acc
    if tid == 0:
        part[unsafe_offset=Int(block_idx.x) * PW] = m
        part[unsafe_offset=Int(block_idx.x) * PW + 1] = l


def combine_kernel(o: FPtr, part: FPtr, nb: Int64):
    for d in range(Int(thread_idx.x), D, BLOCK):
        o[unsafe_offset=d] = combined(part, Int(nb), d)


def sums_kernel(dst: FPtr, o: FPtr, po: FPtr, npo: Int64):
    """dst[0] = Σ o (D), dst[1] = Σ po (npo values, a multiple of 4; 0 without a prefill): one block of SUMS threads."""
    var tid = Int(thread_idx.x)
    var a: Float32 = 0
    for d in range(tid, D, SUMS):
        a += o[unsafe_offset=d]
    var b = SIMD[F32, 4](0)
    for i in range(tid, Int(npo) // 4, SUMS):
        b += po.unsafe_load[width=4, alignment=16](4 * i)
    var sa = block.sum[block_size=SUMS, broadcast=False](a)
    var sb = block.sum[block_size=SUMS, broadcast=False](b.reduce_add())
    if tid == 0:
        dst[unsafe_offset=0] = sa
        dst[unsafe_offset=1] = sb


def prompt_softmax_kernel(s: FPtr):
    """Row i of the prompt's P×P scores: causal (j ≤ i) softmax((s − max) / √D), zero past i."""
    var i = Int(block_idx.x)
    var row = s + i * P
    var tid = Int(thread_idx.x)
    comptime VPT = P // BLOCK
    var x = SIMD[F32, VPT]()
    var mx = min_or_neg_inf[F32]()
    comptime for k in range(VPT):
        var j = tid + BLOCK * k
        x[k] = row[unsafe_offset=j]
        if j <= i:
            mx = max(mx, x[k])
    var m = block.max[block_size=BLOCK](mx)
    var e = SIMD[F32, VPT](0)
    comptime for k in range(VPT):
        if tid + BLOCK * k <= i:
            e[k] = exp((x[k] - m) * INV_SCALE)
    var den = block.sum[block_size=BLOCK](e.reduce_add())
    comptime for k in range(VPT):
        row[unsafe_offset=tid + BLOCK * k] = e[k] / den


struct Steps(Program):
    var wk: DeviceBuffer[F32]
    var wv: DeviceBuffer[F32]
    var f: DeviceBuffer[F32]
    var q: DeviceBuffer[F32]
    var kc: DeviceBuffer[F32]
    var vc: DeviceBuffer[F32]
    var part: DeviceBuffer[F32]
    var o: DeviceBuffer[F32]
    var zero: DeviceBuffer[F32]
    var sums: DeviceBuffer[F32]
    var sp: DeviceBuffer[F32]  # the prompt's scores (P×P)
    var po: DeviceBuffer[F32]  # the prompt's outputs (P×D)
    var blas: Blas

    def __init__(out self, ctx: DeviceContext) raises:
        self.wk = ctx.enqueue_create_buffer[F32](D * D)
        fill_law(ctx, self.wk, D * D, 7, 13, 101, 50, Float64(16 * D))
        self.wv = ctx.enqueue_create_buffer[F32](D * D)
        fill_law(ctx, self.wv, D * D, 11, 57, 103, 51, Float64(16 * D))
        self.f = ctx.enqueue_create_buffer[F32](T * D)
        fill_law(ctx, self.f, T * D, 7, 13, 101, 50, 64.0)
        self.q = ctx.enqueue_create_buffer[F32](T * D)
        fill_law(ctx, self.q, T * D, 5, 3, 97, 48, Float64(16 * D))
        self.kc = ctx.enqueue_create_buffer[F32](T * D)
        self.vc = ctx.enqueue_create_buffer[F32](T * D)
        self.part = ctx.enqueue_create_buffer[F32](ceildiv(T, CH) * PW)
        self.o = ctx.enqueue_create_buffer[F32](D)
        self.zero = ctx.enqueue_create_buffer[F32](D)
        self.zero.enqueue_fill(0)
        self.sums = ctx.enqueue_create_buffer[F32](2)
        self.sp = ctx.enqueue_create_buffer[F32](max(P * P, 1))
        self.po = ctx.enqueue_create_buffer[F32](max(P * D, 1))
        self.blas = Blas(ctx, live=P > 0)

    def run(mut self, ctx: DeviceContext) raises:
        var kv = ctx.compile_function[kv_kernel]()
        var att = ctx.compile_function[attend_kernel]()
        ctx.enqueue_memset(self.kc, Float32(0))  # the cache: zero rows past t (torch_bench `K.zero_()`)
        ctx.enqueue_memset(self.vc, Float32(0))
        var o0 = self.zero.create_sub_buffer[F32](0, D)
        comptime if P > 0:
            self.blas.mm[P, D, D](self.kc, self.f, self.wk)
            self.blas.mm[P, D, D](self.vc, self.f, self.wv)
            self.blas.mm[P, P, D, transpose_b=True](self.sp, self.q, self.kc)
            ctx.enqueue_function[prompt_softmax_kernel](self.sp, grid_dim=P, block_dim=BLOCK)
            self.blas.mm[P, D, P](self.po, self.sp, self.vc)
            o0 = self.po.create_sub_buffer[F32]((P - 1) * D, D)
        for t in range(P, T):
            var nb = 0 if t == P else ceildiv(t, CH)  # the previous step's partials (rows 0 … t − 1)
            ctx.enqueue_function(
                kv,
                self.kc,
                self.vc,
                self.part,
                o0,
                self.f,
                self.wk,
                self.wv,
                Int64(t),
                Int64(nb),
                grid_dim=2 * (D // COLS),
                block_dim=BLOCK,
            )
            ctx.enqueue_function(
                att, self.part, self.kc, self.vc, self.q, Int64(t), grid_dim=ceildiv(t + 1, CH), block_dim=BLOCK
            )
        ctx.enqueue_function[combine_kernel](self.o, self.part, Int64(ceildiv(T, CH)), grid_dim=1, block_dim=BLOCK)
        ctx.enqueue_function[sums_kernel](self.sums, self.o, self.po, Int64(P * D), grid_dim=1, block_dim=SUMS)

    def outputs(self, ctx: DeviceContext) raises:
        summary(ctx, self.o, D)
        summary(ctx, self.o, D)
        summary(ctx, self.sums, 1, 0)
        comptime if P > 0:
            summary(ctx, self.sums, 1, 1)


def main() raises:
    comptime assert D == BLOCK and INV_SCALE > 0 and (P == 0 or P % BLOCK == 0)
    var reps = arg_reps()
    var t0 = perf_counter_ns()
    var ctx = DeviceContext()
    var p = Steps(ctx)
    bench(
        p, ctx, reps, t0, (2 * D * D + 4 * T * D + ceildiv(T, CH) * PW + 2 * D + 2 + P * P + P * D) * 4 + p.blas.bytes()
    )
