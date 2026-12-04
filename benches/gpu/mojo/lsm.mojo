# pt_lsm_<R>_<L> (torch_bench `lsm`, long-rows): y = softmax_rows((q·w − rowmax) / 4) with q = op('a') [R, 16],
# w = op('b') [16, L]. Few long rows: each row's L cells are cut into chunks of CHUNK cells so the grid fills the GPU.
#   pass 1 (one block a chunk): the scores s = q·w (16 FFMA a cell, IEEE f32) written to y, and the chunk's
#           (max m_c, Σ exp((s − m_c) / 4)) to a partials buffer;
#   pass 2 (the same grid): each block combines its row's partials (M = max m_c, Σ = Σ_c sum_c · exp((m_c − M) / 4))
#           and rewrites its chunk in place, y = exp((s − M) / 4) / Σ.
from std.math import ceildiv, exp
from std.sys import get_defined_int
from std.time import perf_counter_ns
from std.utils.numerics import min_or_neg_inf

from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.primitives import block

from harness import F32, FPtr, Program, arg_reps, bench, new_op, summary

comptime R = get_defined_int["R", 1]()
comptime L = get_defined_int["L", 131072]()
comptime KQ = 16  # the scores' inner extent (torch_bench: q [R, 16])
comptime BLOCK = 256
comptime V = 2  # cells a thread
comptime CHUNK = BLOCK * V
comptime S = L // CHUNK  # chunks a row
comptime INV_T = Float32(0.25)  # ÷ 4


def scores_kernel(y: FPtr, part: FPtr, q: FPtr, w: FPtr):
    var row = Int(block_idx.y)
    var c = Int(block_idx.x)
    var j = c * CHUNK + Int(thread_idx.x) * V
    var qr = q.unsafe_load[width=KQ](row * KQ)
    var s = SIMD[F32, V](0)
    comptime for k in range(KQ):
        s += qr[k] * w.unsafe_load[width=V, alignment=V * 4](k * L + j)
    y.unsafe_store[alignment=V * 4](row * L + j, s)
    var m = block.max[block_size=BLOCK](s.reduce_max())
    var e = block.sum[block_size=BLOCK, broadcast=False](exp((s - m) * INV_T).reduce_add())
    if thread_idx.x == 0:
        part[unsafe_offset=2 * (row * S + c)] = m
        part[unsafe_offset=2 * (row * S + c) + 1] = e


def normalize_kernel(y: FPtr, part: FPtr):
    var row = Int(block_idx.y)
    var c = Int(block_idx.x)
    var t = Int(thread_idx.x)
    var mc = min_or_neg_inf[F32]()
    var sc: Float32 = 0
    for p in range(t, S, BLOCK):  # S ≤ BLOCK for every suite row; the loop keeps it general
        var pm = part[unsafe_offset=2 * (row * S + p)]
        var ps = part[unsafe_offset=2 * (row * S + p) + 1]
        var nm = max(mc, pm)
        sc = sc * exp((mc - nm) * INV_T) + ps * exp((pm - nm) * INV_T)
        mc = nm
    var big = block.max[block_size=BLOCK](mc)
    var den = block.sum[block_size=BLOCK](sc * exp((mc - big) * INV_T) if sc > 0 else Float32(0))
    var j = row * L + c * CHUNK + t * V
    var s = y.unsafe_load[width=V, alignment=V * 4](j)
    y.unsafe_store[alignment=V * 4](j, exp((s - big) * INV_T) / den)


struct Lsm(Program):
    var q: DeviceBuffer[F32]
    var w: DeviceBuffer[F32]
    var y: DeviceBuffer[F32]
    var part: DeviceBuffer[F32]

    def __init__(out self, ctx: DeviceContext) raises:
        self.q = new_op(ctx, "a", R * KQ)
        self.w = new_op(ctx, "b", KQ * L)
        self.y = ctx.enqueue_create_buffer[F32](R * L)
        self.part = ctx.enqueue_create_buffer[F32](2 * R * S)

    def run(mut self, ctx: DeviceContext) raises:
        ctx.enqueue_function[scores_kernel](self.y, self.part, self.q, self.w, grid_dim=(S, R), block_dim=BLOCK)
        ctx.enqueue_function[normalize_kernel](self.y, self.part, grid_dim=(S, R), block_dim=BLOCK)

    def outputs(self, ctx: DeviceContext) raises:
        summary(ctx, self.y, R * L)


def main() raises:
    comptime assert L % CHUNK == 0
    var reps = arg_reps()
    var t0 = perf_counter_ns()
    var ctx = DeviceContext()
    var p = Lsm(ctx)
    bench(p, ctx, reps, t0, (R * KQ + KQ * L + R * L + 2 * R * S) * 4)
