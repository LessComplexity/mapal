# The GEMM rows through Modular's kernel library, as a Mojo programmer calls it (static shapes, so `linalg.matmul`
# picks its tuned tensor-core kernels), operands as torch_bench builds them:
#   KIND=0  pt_pj_m<M>_n<N>_k<K>_{tf32,bf16}, mm_<M>x<N>x<K>:  c = a·b, a = op('a') [M, K], b = op('b') [K, N]
#           BF16=1: a, b rounded to bf16 (torch_bench's bf16 leg: `.to(bfloat16)`), c f32 (the program's output).
#           GEVM=1 (M = 1, bf16): the hand-written 16-byte-load GEVM of gevm.mojo (KC rows a block) instead of
#           linalg's m = 1 `gevm_kernel`.
#           IEEE=1 (the f32 GEMM cells): mm.Blas.mm (vendor BLAS, CUBLAS_COMPUTE_32F) instead of linalg's TF32 dispatch.
#           CUBLAS=1 (the `mojo-cublas` leg of the `_tf32` rows): cuBLAS TF32 (mm.Blas.mm tf32, below).
#   KIND=1  pt_mlp_<n>_tf32:   d = ((a·b)·0.5)·e        (the ·0.5 in the first product's epilogue)
#   KIND=2  pt_mlp2_<n>_tf32:  d1 = relu(a·b + bias)·e, d2 = relu(f·g + bias2)·p   (bias + relu in the epilogue)
#           CUBLAS=1 (the `mojo-cublas` leg): the products on cuBLAS TF32 (mm.Blas.mm tf32: linalg's
#           vendor route with use_tf32, operands rounded to TF32 by cuBLAS) — the ·0.5 as cuBLAS's alpha, bias + relu
#           one elementwise kernel over h — instead of linalg's own TF32 kernels, which feed the f32 bits to
#           mma.sync…tf32 unconverted (operands truncated: a −2⁻¹¹ mean bias an operand).
from std.math import ceildiv
from std.sys import get_defined_int
from std.time import perf_counter_ns

from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from layout import Coord, TileTensor, row_major
from linalg.matmul import matmul
from linalg.utils import elementwise_compute_lambda_type

from gevm import COLS, TX, TY, gevm_kernel
from harness import F32, FPtr, Program, arg_reps, bench, fill_bias, new_op, summary, to_dtype
from mm import Blas

comptime KIND = get_defined_int["KIND", 0]()
comptime M = get_defined_int["M", 2048]()
comptime N = get_defined_int["N", 2048]()
comptime K = get_defined_int["K", 2048]()
comptime BF16 = get_defined_int["BF16", 0]()
comptime IEEE = get_defined_int["IEEE", 0]()
comptime GEVM = get_defined_int["GEVM", 0]()
comptime CUBLAS = get_defined_int["CUBLAS", 0]()
comptime KC = get_defined_int["KC", 128]()


def lib_mm[
    m: Int, n: Int, k: Int, dt: DType
](ctx: DeviceContext, c: DeviceBuffer[F32], a: DeviceBuffer[dt], b: DeviceBuffer[dt]) raises:
    var cv = c.create_sub_buffer[F32](0, m * n)  # local views: a mutable origin for c
    var ct = TileTensor(cv, row_major[m, n]())
    var at = TileTensor(a, row_major[m, k]())
    var bt = TileTensor(b, row_major[k, n]())
    matmul[target="gpu"](ct, at, bt, ctx)


def half_mm[n: Int](ctx: DeviceContext, c: DeviceBuffer[F32], a: DeviceBuffer[F32], b: DeviceBuffer[F32]) raises:
    """c = (a·b)·0.5, the scale in linalg's compute epilogue."""
    var cv = c.create_sub_buffer[F32](0, n * n)
    var ct = TileTensor(cv, row_major[n, n]())
    var at = TileTensor(a, row_major[n, n]())
    var bt = TileTensor(b, row_major[n, n]())

    @__parameter
    @inline(.always)
    def half[
        _dtype: DType, width: SIMDLength, *, alignment: Int = 1
    ](idx: Coord, val: SIMD[_dtype, width]) capturing -> SIMD[_dtype, width]:
        return val * 0.5

    comptime fn_ = Optional[elementwise_compute_lambda_type](half)
    matmul[target="gpu", elementwise_compute_lambda_fn=fn_](ct, at, bt, ctx)


def bias_relu_mm[
    n: Int
](
    ctx: DeviceContext,
    c: DeviceBuffer[F32],
    a: DeviceBuffer[F32],
    b: DeviceBuffer[F32],
    bias: DeviceBuffer[F32],
) raises:
    """c = relu(a·b + bias[column]), the bias and relu in linalg's compute epilogue."""
    var cv = c.create_sub_buffer[F32](0, n * n)
    var ct = TileTensor(cv, row_major[n, n]())
    var at = TileTensor(a, row_major[n, n]())
    var bt = TileTensor(b, row_major[n, n]())
    var bp = bias.unsafe_ptr()

    @__parameter
    @inline(.always)
    @__copy_capture(bp)
    def bias_relu[
        _dtype: DType, width: SIMDLength, *, alignment: Int = 1
    ](idx: Coord, val: SIMD[_dtype, width]) capturing -> SIMD[_dtype, width]:
        var j = Int(idx[1].value())
        var bv = bp.unsafe_load[width=width, alignment=4](j).cast[_dtype]()
        return max(val + bv, 0)

    comptime fn_ = Optional[elementwise_compute_lambda_type](bias_relu)
    matmul[target="gpu", elementwise_compute_lambda_fn=fn_](ct, at, bt, ctx)


def bias_relu_kernel[n: Int](h: FPtr, bias: FPtr):
    """h = relu(h + bias[column]) in place, four columns a thread."""
    var i = Int(global_idx.x) * 4
    if i < n * n:
        var v = h.unsafe_load[width=4, alignment=16](i) + bias.unsafe_load[width=4, alignment=16](i % n)
        h.unsafe_store[alignment=16](i, max(v, 0.0))


struct Gemm(Program):
    var a: DeviceBuffer[F32]
    var b: DeviceBuffer[F32]
    var a16: DeviceBuffer[DType.bfloat16]
    var b16: DeviceBuffer[DType.bfloat16]
    var c: DeviceBuffer[F32]
    var x: List[DeviceBuffer[F32]]  # the MLP rows' other operands, biases and intermediates
    var blas: Blas

    def __init__(out self, ctx: DeviceContext) raises:
        self.x = List[DeviceBuffer[F32]]()
        self.blas = Blas(ctx, live=IEEE == 1 or CUBLAS == 1)
        comptime if KIND == 0:
            self.a = new_op(ctx, "a", M * K)
            self.b = new_op(ctx, "b", K * N)
            comptime if BF16 == 1:
                self.a16 = to_dtype[DType.bfloat16](ctx, self.a, M * K)
                self.b16 = to_dtype[DType.bfloat16](ctx, self.b, K * N)
            else:
                self.a16 = ctx.enqueue_create_buffer[DType.bfloat16](1)
                self.b16 = ctx.enqueue_create_buffer[DType.bfloat16](1)
            self.c = ctx.enqueue_create_buffer[F32](M * N)
        else:
            self.a = new_op(ctx, "a", N * N)
            self.b = new_op(ctx, "b", N * N)
            self.a16 = ctx.enqueue_create_buffer[DType.bfloat16](1)
            self.b16 = ctx.enqueue_create_buffer[DType.bfloat16](1)
            self.c = ctx.enqueue_create_buffer[F32](N * N)  # d (mlp) / d1 (mlp2)
            self.x.append(new_op(ctx, "e", N * N))  # 0: e
            self.x.append(ctx.enqueue_create_buffer[F32](N * N))  # 1: h / h1
            comptime if KIND == 2:
                self.x.append(new_op(ctx, "f", N * N))  # 2: f
                self.x.append(new_op(ctx, "g", N * N))  # 3: g
                self.x.append(new_op(ctx, "p", N * N))  # 4: p
                var b1 = ctx.enqueue_create_buffer[F32](N)
                fill_bias(ctx, b1, N, 13, 6, 5.0)
                self.x.append(b1^)  # 5: bias
                var b2 = ctx.enqueue_create_buffer[F32](N)
                fill_bias(ctx, b2, N, 11, 5, 4.0)
                self.x.append(b2^)  # 6: bias2
                self.x.append(ctx.enqueue_create_buffer[F32](N * N))  # 7: h2
                self.x.append(ctx.enqueue_create_buffer[F32](N * N))  # 8: d2

    def run(mut self, ctx: DeviceContext) raises:
        comptime if KIND == 0:
            comptime if IEEE == 1:
                self.blas.mm[M, N, K](self.c, self.a, self.b)
            elif CUBLAS == 1:
                self.blas.mm[M, N, K, tf32=True](self.c, self.a, self.b)
            elif BF16 == 1:
                comptime if GEVM == 1:
                    ctx.enqueue_memset(self.c, Float32(0))  # the K splits add into c
                    ctx.enqueue_function[gevm_kernel[N, K, KC]](
                        self.c, self.a16, self.b16, grid_dim=(N // COLS, K // KC), block_dim=(TX, TY)
                    )
                else:
                    lib_mm[M, N, K](ctx, self.c, self.a16, self.b16)
            else:
                lib_mm[M, N, K](ctx, self.c, self.a, self.b)
        elif CUBLAS == 1 and KIND == 1:
            self.blas.mm[N, N, N, tf32=True](self.x[1], self.a, self.b, alpha=0.5)
            self.blas.mm[N, N, N, tf32=True](self.c, self.x[1], self.x[0])
        elif CUBLAS == 1:
            self.blas.mm[N, N, N, tf32=True](self.x[1], self.a, self.b)
            ctx.enqueue_function[bias_relu_kernel[N]](
                self.x[1], self.x[5], grid_dim=ceildiv(N * N // 4, 256), block_dim=256
            )
            self.blas.mm[N, N, N, tf32=True](self.c, self.x[1], self.x[0])
            self.blas.mm[N, N, N, tf32=True](self.x[7], self.x[2], self.x[3])
            ctx.enqueue_function[bias_relu_kernel[N]](
                self.x[7], self.x[6], grid_dim=ceildiv(N * N // 4, 256), block_dim=256
            )
            self.blas.mm[N, N, N, tf32=True](self.x[8], self.x[7], self.x[4])
        elif KIND == 1:
            half_mm[N](ctx, self.x[1], self.a, self.b)
            lib_mm[N, N, N](ctx, self.c, self.x[1], self.x[0])
        else:
            bias_relu_mm[N](ctx, self.x[1], self.a, self.b, self.x[5])
            lib_mm[N, N, N](ctx, self.c, self.x[1], self.x[0])
            bias_relu_mm[N](ctx, self.x[7], self.x[2], self.x[3], self.x[6])
            lib_mm[N, N, N](ctx, self.x[8], self.x[7], self.x[4])

    def outputs(self, ctx: DeviceContext) raises:
        comptime if KIND == 0:
            summary(ctx, self.c, M * N)
        elif KIND == 1:
            summary(ctx, self.c, N * N)
        else:
            summary(ctx, self.c, N * N)
            summary(ctx, self.x[8], N * N)


def main() raises:
    comptime assert KIND == 0 or BF16 == 0
    comptime assert GEVM == 0 or (M == 1 and BF16 == 1)
    comptime assert CUBLAS == 0 or (BF16 == 0 and IEEE == 0)
    var reps = arg_reps()
    var t0 = perf_counter_ns()
    var ctx = DeviceContext()
    var p = Gemm(ctx)
    comptime bytes = (M * K + K * N) * (6 if BF16 == 1 else 4) + M * N * 4 if KIND == 0 else (
        5 if KIND == 1 else 12
    ) * N * N * 4
    bench(p, ctx, reps, t0, bytes + p.blas.bytes())
