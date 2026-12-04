# The 2-D window rows (torch_bench `conv`, `ewconvew`): one channel, valid, a KK×KK filter over an (N+KK−1)² image.
#   EW=0  pt_conv_<N>_<KK>:      y = conv2d(img, wt)
#   EW=1  pt_ewconvew_<N>_<KK>:  y = relu(conv2d(img·0.5 + 0.25, wt))
# img = op('a'), wt = op('e'). A block computes a 128×32 output tile from its (32+KK−1)×(128+KK−1) window staged in
# shared memory with 16-byte loads (the prologue applied as it is staged); each thread computes 4×4 outputs from
# 16-byte shared reads against the filter in registers, and stores four float4.
from std.math import ceildiv
from std.sys import get_defined_int
from std.time import perf_counter_ns

from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.sync import barrier
from std.bit import next_power_of_two
from std.memory import stack_allocation

from harness import F32, FPtr, Program, arg_reps, bench, new_op, summary

comptime EW = get_defined_int["EW", 0]()
comptime N = get_defined_int["N", 2048]()
comptime KK = get_defined_int["KK", 5]()
comptime W = N + KK - 1  # the image's side
comptime TX = 32  # threads along a row (4 outputs each)
comptime TY = 8  # thread rows (4 output rows each)
comptime BW = TX * 4  # the tile: BW × BH outputs
comptime BH = TY * 4
comptime HX = ((KK - 1 + 3) // 4) * 4  # the window's extra columns (whole float4s)
comptime SW = BW + HX  # the window: (BH + KK − 1) rows of SW floats
comptime SH = BH + KK - 1
comptime NV = (4 + KK - 1 + 3) // 4  # float4 shared reads per window row a thread needs
comptime WV = next_power_of_two(4 * NV)


@inline(.always)
def pro(x: SIMD[F32, _]) -> type_of(x):
    comptime if EW == 1:
        return x * 0.5 + 0.25
    else:
        return x


def conv_kernel(y: FPtr, img: FPtr, wt: FPtr):
    var sh = stack_allocation[SH * SW, F32, alignment=16, address_space=.SHARED]()
    var tid = Int(thread_idx.y) * TX + Int(thread_idx.x)
    var r0 = Int(block_idx.y) * BH
    var c0 = Int(block_idx.x) * BW
    for v in range(tid, SH * (SW // 4), TX * TY):  # stage the window (zero past the image)
        var r = v // (SW // 4)
        var c = (v % (SW // 4)) * 4
        var gr = r0 + r
        var gc = c0 + c
        if gr < W and gc + 4 <= W and W % 4 == 0:
            sh.unsafe_store[alignment=16](r * SW + c, pro(img.unsafe_load[width=4, alignment=16](gr * W + gc)))
        else:
            for q in range(4):
                sh[unsafe_offset=r * SW + c + q] = pro(img[unsafe_offset=gr * W + gc + q]) if (
                    gr < W and gc + q < W
                ) else 0.0
    barrier()
    var f = SIMD[F32, next_power_of_two(KK * KK)]()
    comptime for k in range(KK * KK):
        f[k] = wt[unsafe_offset=k]
    var acc = SIMD[F32, 16](0)  # acc[4·i + q]: output row i, column q
    var lc = 4 * Int(thread_idx.x)
    var lr = 4 * Int(thread_idx.y)
    comptime for wr in range(4 + KK - 1):  # each window row feeds up to KK output rows
        var w = SIMD[F32, WV]()
        comptime for j in range(NV):
            var v = sh.unsafe_load[width=4, alignment=16]((lr + wr) * SW + lc + 4 * j)
            comptime for q in range(4):
                w[4 * j + q] = v[q]
        comptime for i in range(4):
            comptime u = wr - i
            comptime if u >= 0 and u < KK:
                comptime for v in range(KK):
                    comptime for q in range(4):
                        acc[4 * i + q] += w[q + v] * f[u * KK + v]
    comptime for i in range(4):
        var gr = r0 + lr + i
        var gc = c0 + lc
        var o = acc.slice[4, offset=4 * i]()
        comptime if EW == 1:
            o = max(o, 0.0)
        if gr < N:
            if gc + 4 <= N and N % 4 == 0:
                y.unsafe_store[alignment=16](gr * N + gc, o)
            else:
                for q in range(4):
                    if gc + q < N:
                        y[unsafe_offset=gr * N + gc + q] = o[q]


struct Conv(Program):
    var img: DeviceBuffer[F32]
    var wt: DeviceBuffer[F32]
    var y: DeviceBuffer[F32]

    def __init__(out self, ctx: DeviceContext) raises:
        self.wt = new_op(ctx, "e", KK * KK)
        self.img = new_op(ctx, "a", W * W)
        self.y = ctx.enqueue_create_buffer[F32](N * N)

    def run(mut self, ctx: DeviceContext) raises:
        ctx.enqueue_function[conv_kernel](
            self.y,
            self.img,
            self.wt,
            grid_dim=(ceildiv(N, BW), ceildiv(N, BH)),
            block_dim=(TX, TY),
        )

    def outputs(self, ctx: DeviceContext) raises:
        summary(ctx, self.y, N * N)


def main() raises:
    var reps = arg_reps()
    var t0 = perf_counter_ns()
    var ctx = DeviceContext()
    var p = Conv(ctx)
    bench(p, ctx, reps, t0, (W * W + KK * KK + N * N) * 4)
