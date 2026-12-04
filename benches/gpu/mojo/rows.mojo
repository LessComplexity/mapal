# The row-fold rows after one n×n×n product (torch_bench `softmax_rows`, `rowsum`), c = a·b with a = op('a'),
# b = op('b') (IEEE f32: mm.Blas.mm, cuBLAS), then one row kernel (a block a row, the row in registers, 16-byte accesses):
#   KIND=0  pt_softmax_rows_<N>:  y = exp((c − rowmax) / N) / rowsum(…), written over c
#   KIND=1  pt_rowsum_<N>:        r = Σ_j c[i, j]
from std.math import exp
from std.sys import get_defined_int
from std.time import perf_counter_ns

from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.primitives import block

from harness import F32, FPtr, Program, arg_reps, bench, new_op, summary
from mm import Blas

comptime KIND = get_defined_int["KIND", 0]()
comptime N = get_defined_int["N", 2048]()
comptime BLOCK = 256
comptime VPT = N // BLOCK  # a thread's values of its row
comptime INV_N = Float32(1.0) / Float32(N)  # exact: N is a power of two (÷ N)


def softmax_kernel(c: FPtr):
    var row = c + Int(block_idx.x) * N
    var t = Int(thread_idx.x)
    var x = SIMD[F32, VPT]()
    comptime for j in range(VPT // 4):
        var v = row.unsafe_load[width=4, alignment=16](4 * (t + BLOCK * j))
        comptime for q in range(4):
            x[4 * j + q] = v[q]
    var m = block.max[block_size=BLOCK](x.reduce_max())
    var e = exp((x - m) * INV_N)
    var s = block.sum[block_size=BLOCK](e.reduce_add())
    var y = e / s
    comptime for j in range(VPT // 4):
        row.unsafe_store[alignment=16](4 * (t + BLOCK * j), y.slice[4, offset=4 * j]())


def rowsum_kernel(r: FPtr, c: FPtr):
    var row = c + Int(block_idx.x) * N
    var t = Int(thread_idx.x)
    var acc = SIMD[F32, 4](0)
    comptime for j in range(VPT // 4):
        acc += row.unsafe_load[width=4, alignment=16](4 * (t + BLOCK * j))
    var s = block.sum[block_size=BLOCK, broadcast=False](acc.reduce_add())
    if t == 0:
        r[unsafe_offset=Int(block_idx.x)] = s


struct Rows(Program):
    var a: DeviceBuffer[F32]
    var b: DeviceBuffer[F32]
    var c: DeviceBuffer[F32]
    var r: DeviceBuffer[F32]
    var blas: Blas

    def __init__(out self, ctx: DeviceContext) raises:
        self.a = new_op(ctx, "a", N * N)
        self.b = new_op(ctx, "b", N * N)
        self.c = ctx.enqueue_create_buffer[F32](N * N)
        self.r = ctx.enqueue_create_buffer[F32](N)
        self.blas = Blas(ctx)

    def run(mut self, ctx: DeviceContext) raises:
        self.blas.mm[N, N, N](self.c, self.a, self.b)
        comptime if KIND == 0:
            ctx.enqueue_function[softmax_kernel](self.c, grid_dim=N, block_dim=BLOCK)
        else:
            ctx.enqueue_function[rowsum_kernel](self.r, self.c, grid_dim=N, block_dim=BLOCK)

    def outputs(self, ctx: DeviceContext) raises:
        comptime if KIND == 0:
            summary(ctx, self.c, N * N)
        else:
            summary(ctx, self.r, N)


def main() raises:
    comptime assert N % (4 * BLOCK) == 0 and N & (N - 1) == 0
    var reps = arg_reps()
    var t0 = perf_counter_ns()
    var ctx = DeviceContext()
    var p = Rows(ctx)
    bench(p, ctx, reps, t0, (3 * N * N + N) * 4 + p.blas.bytes())
