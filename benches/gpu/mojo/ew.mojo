# pt_ew_<n>: z = (a·3 + 2)·b over n² cells (torch_bench `ew`). One float4 per thread, the loads and stores 16 B.
from std.math import ceildiv
from std.sys import get_defined_int
from std.time import perf_counter_ns

from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from harness import F32, FPtr, Program, arg_reps, bench, new_op, summary

comptime N = get_defined_int["N", 4096]()
comptime CELLS = N * N
comptime BLOCK = 256


def ew_kernel(z: FPtr, a: FPtr, b: FPtr):
    var i = Int(global_idx.x) * 4
    if i < CELLS:
        var x = a.unsafe_load[width=4, alignment=16](i)
        var y = b.unsafe_load[width=4, alignment=16](i)
        z.unsafe_store[alignment=16](i, (x * 3.0 + 2.0) * y)


struct Ew(Program):
    var a: DeviceBuffer[F32]
    var b: DeviceBuffer[F32]
    var z: DeviceBuffer[F32]

    def __init__(out self, ctx: DeviceContext) raises:
        self.a = new_op(ctx, "a", CELLS)
        self.b = new_op(ctx, "b", CELLS)
        self.z = ctx.enqueue_create_buffer[F32](CELLS)

    def run(mut self, ctx: DeviceContext) raises:
        ctx.enqueue_function[ew_kernel](self.z, self.a, self.b, grid_dim=ceildiv(CELLS // 4, BLOCK), block_dim=BLOCK)

    def outputs(self, ctx: DeviceContext) raises:
        summary(ctx, self.z, CELLS)


def main() raises:
    comptime assert CELLS % 4 == 0
    var reps = arg_reps()
    var t0 = perf_counter_ns()
    var ctx = DeviceContext()
    var p = Ew(ctx)
    bench(p, ctx, reps, t0, 3 * CELLS * 4)
