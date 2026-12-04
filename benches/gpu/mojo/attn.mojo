# pt_attn_<T>_<D> (torch_bench `attn`, one head): o = softmax((q·kᵀ − rowmax) / sd)·v with q, k, v = op('a'/'b'/'e')
# [T, D] and sd = the program's literal √D to one decimal. IEEE f32 throughout.
#   FUSED=1: one flash-attention kernel (fattn.mojo; NS key splits, merged by a second kernel when NS > 1)
#   FUSED=0: the two products on mm.Blas.mm (cuBLAS IEEE f32; q·kᵀ with transpose_b) and a row-softmax kernel
#            between them.
from std.math import exp
from std.sys import get_defined_int
from std.time import perf_counter_ns

from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.primitives import block

from fattn import NT, combine_kernel, fa_kernel
from harness import F32, FPtr, Program, arg_reps, bench, new_op, summary
from mm import Blas

comptime T = get_defined_int["T", 1024]()
comptime D = get_defined_int["D", 64]()
comptime SD = Float32(8.0) if D == 64 else Float32(11.3) if D == 128 else Float32(-1.0)  # f'{√D:.1f}'
comptime FUSED = get_defined_int["FUSED", 1]()
comptime NS = get_defined_int["NS", 1]()
comptime TX = get_defined_int[
    "TX", 16
]()  # lanes a query row (D = 128: TX 32 = 4 × 4 thread tiles, or 16 = 4 × 8 + SHARE)
comptime SHARE = get_defined_int["SHARE", 0]() == 1
comptime BQ = (NT // TX) * 4
comptime BK = 32
comptime BLOCK = 256
comptime VPT = T // BLOCK


def softmax_kernel(s: FPtr):
    var row = s + Int(block_idx.x) * T
    var t = Int(thread_idx.x)
    var x = SIMD[F32, VPT]()
    comptime for j in range(VPT // 4):
        var v = row.unsafe_load[width=4, alignment=16](4 * (t + BLOCK * j))
        comptime for q in range(4):
            x[4 * j + q] = v[q]
    var m = block.max[block_size=BLOCK](x.reduce_max())
    var e = exp((x - m) / SD)
    var den = block.sum[block_size=BLOCK](e.reduce_add())
    var y = e / den
    comptime for j in range(VPT // 4):
        row.unsafe_store[alignment=16](4 * (t + BLOCK * j), y.slice[4, offset=4 * j]())


struct Attn(Program):
    var q: DeviceBuffer[F32]
    var k: DeviceBuffer[F32]
    var v: DeviceBuffer[F32]
    var s: DeviceBuffer[F32]
    var o: DeviceBuffer[F32]
    var blas: Blas

    def __init__(out self, ctx: DeviceContext) raises:
        self.q = new_op(ctx, "a", T * D)
        self.k = new_op(ctx, "b", T * D)
        self.v = new_op(ctx, "e", T * D)
        self.s = ctx.enqueue_create_buffer[F32](T * T if FUSED == 0 else NS * T * (D + 4))
        self.o = ctx.enqueue_create_buffer[F32](T * D)
        self.blas = Blas(ctx, live=FUSED == 0)

    def run(mut self, ctx: DeviceContext) raises:
        comptime if FUSED == 1:
            ctx.enqueue_function[fa_kernel[T, D, NS, TX, BK, SHARE]](
                self.o, self.s, self.q, self.k, self.v, SD, grid_dim=(T // BQ, NS), block_dim=NT
            )
            comptime if NS > 1:
                ctx.enqueue_function[combine_kernel[T, D, NS]](
                    self.o, self.s, SD, grid_dim=(T * D // 4 + NT - 1) // NT, block_dim=NT
                )
            return
        self.blas.mm[T, T, D, transpose_b=True](self.s, self.q, self.k)
        ctx.enqueue_function[softmax_kernel](self.s, grid_dim=T, block_dim=BLOCK)
        self.blas.mm[T, D, T](self.o, self.s, self.v)

    def outputs(self, ctx: DeviceContext) raises:
        summary(ctx, self.o, T * D)


def main() raises:
    comptime assert SD > 0 and T % (4 * BLOCK) == 0 and T % (NS * BK) == 0 and T % BQ == 0
    var reps = arg_reps()
    var t0 = perf_counter_ns()
    var ctx = DeviceContext()
    var p = Attn(ctx)
    bench(p, ctx, reps, t0, (4 * T * D + (T * T if FUSED == 0 else NS * T * (D + 4))) * 4 + p.blas.bytes())
