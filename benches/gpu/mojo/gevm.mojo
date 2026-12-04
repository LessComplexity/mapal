# A hand-written GEVM for the m = 1 bf16 projection rows (gemm.mojo GEVM=1): c[n] = Σ_k a[k]·b[k, n], a [K] and
# b [K, N] bf16 in the program's row-major layout, c f32. linalg.matmul's m = 1 route for a [K, N] b (transpose_b
# False) is `gevm_kernel` (linalg/gemv.mojo: a warp's 32 columns, one 2-byte b load a thread a row; ~60 % of DRAM
# bandwidth here); its vectorized split-K GEMV needs b as [N, K]. This kernel reads b in 16-byte loads (8 columns a
# thread), the block's KC rows split over TY thread rows and summed in shared memory, the K splits added into c by
# f32 atomics (c zeroed first, inside the clock). Precision as linalg's: bf16 operands, products and sums in f32 FFMA.
from std.atomic import Atomic

from max.gpu import block_idx, thread_idx
from max.gpu.sync import barrier
from std.memory import stack_allocation

comptime VW = 8  # columns a thread (one 16-byte load of b a row)
comptime TX = 32  # threads along N: a block's TX·VW = 256 columns
comptime TY = 8  # thread rows along K
comptime UNROLL = 4  # rows a thread loads before it multiplies
comptime COLS = TX * VW


def gevm_kernel[
    N: Int, K: Int, KC: Int
](c: Pointer[Float32, MutAnyOrigin], a: Pointer[BFloat16, MutAnyOrigin], b: Pointer[BFloat16, MutAnyOrigin],):
    comptime assert KC % (TY * UNROLL) == 0 and K % KC == 0 and N % COLS == 0
    var tx = Int(thread_idx.x)
    var ty = Int(thread_idx.y)
    var col = Int(block_idx.x) * COLS + tx * VW
    var k0 = Int(block_idx.y) * KC + ty
    var acc = SIMD[DType.float32, VW](0)
    for kb in range(0, KC, TY * UNROLL):
        var bv = SIMD[DType.bfloat16, VW * UNROLL]()  # the UNROLL rows' loads, all issued first
        var av = SIMD[DType.float32, UNROLL]()
        comptime for u in range(UNROLL):
            var k = k0 + kb + u * TY
            bv = bv.insert[offset=u * VW](b.unsafe_load[width=VW, alignment=16](k * N + col))
            av[u] = a[unsafe_offset=k].cast[DType.float32]()
        comptime for u in range(UNROLL):
            acc = bv.slice[VW, offset=u * VW]().cast[DType.float32]().fma(SIMD[DType.float32, VW](av[u]), acc)
    var sh = stack_allocation[TY * COLS, Float32, alignment=16, address_space=.SHARED]()
    sh.unsafe_store[alignment=16](ty * COLS + tx * VW, acc)
    barrier()
    var t = ty * TX + tx  # one of the block's COLS columns a thread (TX·TY = COLS)
    var s: Float32 = 0
    comptime for y in range(TY):
        s += sh[unsafe_offset=y * COLS + t]
    _ = Atomic.fetch_add(c.unsafe_offset(Int(block_idx.x) * COLS + t), s)
