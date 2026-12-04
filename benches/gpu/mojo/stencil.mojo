# The 1-D window rows (torch_bench `fir`, `firew_rowsum`), one kernel each.
#   KIND=1  pt_fir_<N>_<TAPS>:  y[i] = Σ_k s[i + k]·c[k], i < N (conv1d, valid); s = op('a') (N + TAPS − 1), c = op('e').
#   KIND=2  pt_firew_rowsum_<R>x<C>_<TAPS>:  r[i] = Σ_j relu(0.5·y[i·C + j]) over that FIR of R·C outputs.
# A block stages its signal window (+ the TAPS − 1 halo) in shared memory with 16-byte loads; each thread computes four
# adjacent outputs from five 16-byte shared reads (conflict-free) against the taps held in registers.
from std.math import ceildiv
from std.sys import get_defined_int
from std.time import perf_counter_ns

from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.primitives import block
from max.gpu.sync import barrier
from std.bit import next_power_of_two
from std.memory import stack_allocation

from harness import F32, FPtr, Program, arg_reps, bench, new_op, summary

comptime KIND = get_defined_int["KIND", 1]()
comptime TAPS = get_defined_int["TAPS", 16]()
comptime R = get_defined_int["R", 1]()
comptime C = get_defined_int["C", 1]()
comptime N = get_defined_int["N", 4194304]() if KIND == 1 else R * C
comptime SIG = N + TAPS - 1
comptime BLOCK = 256
comptime TILE = BLOCK * 4 if KIND == 1 else C  # outputs a block computes
comptime HALO = ((TAPS - 1 + 3) // 4) * 4 + 4  # the shared window's tail (whole float4s past the tile)
comptime WIN = TILE + HALO
comptime NV = (TAPS + 3 + 3) // 4  # float4 shared reads per four outputs
comptime WV = next_power_of_two(4 * NV)  # their registers (a SIMD length is a power of two)


@inline(.always)
def window(sh: Pointer[Float32, MutUntrackedOrigin, address_space=.SHARED], s: FPtr, base: Int):
    """Stage s[base, base + WIN) (zero past the signal) in shared memory."""
    var t = Int(thread_idx.x)
    for v in range(t, TILE // 4, BLOCK):  # the tile: 16-byte loads (base is a multiple of 4 floats)
        var g = base + 4 * v
        if g + 4 <= SIG:
            sh.unsafe_store[alignment=16](4 * v, s.unsafe_load[width=4, alignment=16](g))
        else:
            for q in range(4):
                sh[unsafe_offset=4 * v + q] = s[unsafe_offset=g + q] if g + q < SIG else 0.0
    if t < HALO:
        var g = base + TILE + t
        sh[unsafe_offset=TILE + t] = s[unsafe_offset=g] if g < SIG else 0.0
    barrier()


@inline(.always)
def four(
    sh: Pointer[Float32, MutUntrackedOrigin, address_space=.SHARED], at: Int, taps: SIMD[F32, TAPS]
) -> SIMD[F32, 4]:
    """Outputs at, …, at + 3 of the window (at a multiple of 4)."""
    var w = SIMD[F32, WV]()
    comptime for j in range(NV):
        var v = sh.unsafe_load[width=4, alignment=16](at + 4 * j)
        comptime for q in range(4):
            w[4 * j + q] = v[q]
    var y = SIMD[F32, 4](0)
    comptime for k in range(TAPS):
        comptime for q in range(4):
            y[q] += w[q + k] * taps[k]
    return y


@inline(.always)
def load_taps(c: FPtr) -> SIMD[F32, TAPS]:
    var taps = SIMD[F32, TAPS]()
    comptime for k in range(TAPS):
        taps[k] = c[unsafe_offset=k]
    return taps


def fir_kernel(y: FPtr, s: FPtr, c: FPtr):
    var sh = stack_allocation[WIN, F32, alignment=16, address_space=.SHARED]()
    var base = Int(block_idx.x) * TILE
    window(sh, s, base)
    var taps = load_taps(c)
    var o = base + 4 * Int(thread_idx.x)
    var v = four(sh, 4 * Int(thread_idx.x), taps)
    if o + 4 <= N:
        y.unsafe_store[alignment=16](o, v)
    else:
        for q in range(4):
            if o + q < N:
                y[unsafe_offset=o + q] = v[q]


def firew_rowsum_kernel(r: FPtr, s: FPtr, c: FPtr):
    var sh = stack_allocation[WIN, F32, alignment=16, address_space=.SHARED]()
    var row = Int(block_idx.x)
    window(sh, s, row * C)
    var taps = load_taps(c)
    var acc: Float32 = 0
    for v in range(Int(thread_idx.x), C // 4, BLOCK):
        var y = four(sh, 4 * v, taps) * 0.5
        acc += max(y, 0.0).reduce_add()
    var tot = block.sum[block_size=BLOCK, broadcast=False](acc)
    if thread_idx.x == 0:
        r[unsafe_offset=row] = tot


struct Window(Program):
    var s: DeviceBuffer[F32]
    var c: DeviceBuffer[F32]
    var y: DeviceBuffer[F32]

    def __init__(out self, ctx: DeviceContext) raises:
        self.c = new_op(ctx, "e", TAPS)
        self.s = new_op(ctx, "a", SIG)
        self.y = ctx.enqueue_create_buffer[F32](N if KIND == 1 else R)

    def run(mut self, ctx: DeviceContext) raises:
        comptime if KIND == 1:
            ctx.enqueue_function[fir_kernel](self.y, self.s, self.c, grid_dim=ceildiv(N, TILE), block_dim=BLOCK)
        else:
            ctx.enqueue_function[firew_rowsum_kernel](self.y, self.s, self.c, grid_dim=R, block_dim=BLOCK)

    def outputs(self, ctx: DeviceContext) raises:
        summary(ctx, self.y, N if KIND == 1 else R)


def main() raises:
    comptime assert KIND == 1 or C % 4 == 0
    var reps = arg_reps()
    var t0 = perf_counter_ns()
    var ctx = DeviceContext()
    var p = Window(ctx)
    bench(p, ctx, reps, t0, (SIG + TAPS + (N if KIND == 1 else R)) * 4)
