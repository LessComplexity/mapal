# The matrix products of the `mojo` leg, through Modular's kernel library (linalg) the way a Mojo programmer calls it.
#   Blas.mm:  IEEE-f32 products. On sm_120 `linalg.matmul` has no IEEE f32 path for static shapes (its tensor-core
#             `multistage_gemm` runs f32 as TF32, and `use_tf32=False` is asserted SM100-only in
#             linalg/matmul/gpu/__init__.mojo), so this is linalg's vendor-BLAS route: cuBLAS `cublasGemmEx` with
#             CUBLAS_COMPUTE_32F and CUBLAS_DEFAULT_MATH (captured: cutlass `simt_sgemm` kernels, FFMA), called the way
#             `linalg.matmul.vendor.blas._cublas_matmul` calls it (row-major by the operand swap, Algorithm.DEFAULT), on
#             linalg's per-context cuBLAS handle — but with its 32 MiB workspace made, zeroed and set ONCE, as torch
#             keeps its handle's workspace. linalg 26.7's `vendor_matmul` allocates and zeroes a fresh 32 MiB workspace
#             on every call (an initcheck workaround, 15-40 us of GPU time a call; the nightly gates it behind
#             VENDOR_BLAS_ZERO_WORKSPACE, off by default): a careful programmer does not pay it per call.
#   lib_mm:   (gemm.mojo) `linalg.matmul[target="gpu"]` with static shapes, Modular's own dispatch (f32: TF32
#             multistage_gemm on sm_120; bf16: its bf16 tensor-core kernels / gemv), an optional elementwise epilogue.
from max.gpu.host import DeviceBuffer, DeviceContext
from _cublas.cublas import (
    Algorithm,
    ComputeType,
    _convert_to_cublas_datatype,
    _convert_to_cublas_transpose,
    check_cublas_error,
    cublasGemmEx,
    cublasMath_t,
    cublasOperation_t,
    cublasSetMathMode,
    cublasSetWorkspace,
)
from linalg.matmul.vendor.blas import Backend, Handle, _ffi_void_ptr, _get_global_handle

comptime WS_BYTES = 32 * 1024 * 1024  # linalg's vendor-route workspace size


struct Blas(Movable):
    """The IEEE-f32 products' cuBLAS state, made with the program's other state (outside the clock): linalg's handle
    for this context (bound to its stream), CUBLAS_DEFAULT_MATH, one zeroed 32 MiB workspace. `live=False` (a program
    variant with no IEEE product) makes none of it."""

    var handle: Optional[Handle[Backend.CUBLAS]]
    var ws: Optional[DeviceBuffer[DType.uint8]]

    def __init__(out self, ctx: DeviceContext, live: Bool = True) raises:
        self.handle = None
        self.ws = None
        if not live:
            return
        var h = _get_global_handle[DType.float32, Backend.CUBLAS](ctx)
        var ws = ctx.enqueue_create_buffer[DType.uint8](WS_BYTES)
        ctx.enqueue_memset(ws, UInt8(0))
        ctx.synchronize()
        check_cublas_error(cublasSetMathMode(h._get_cublas(), cublasMath_t.CUBLAS_DEFAULT_MATH))
        check_cublas_error(
            cublasSetWorkspace(
                h._get_cublas(), ws.unsafe_ptr().unsafe_bitcast[NoneType]().as_unsafe_any_origin(), WS_BYTES
            )
        )
        self.handle = h
        self.ws = ws^

    def bytes(self) -> Int:
        """The device bytes this state holds (the workspace)."""
        return WS_BYTES if self.ws else 0

    def mm[
        M: Int,
        N: Int,
        K: Int,
        dt: DType = DType.float32,
        *,
        transpose_b: Bool = False,
        tf32: Bool = False,
    ](
        self,
        c: DeviceBuffer[dt],
        a: DeviceBuffer[dt],
        b: DeviceBuffer[dt],
        c_off: Int = 0,
        a_off: Int = 0,
        b_off: Int = 0,
        alpha: Float32 = 1.0,
    ) raises:
        """c[M, N] = alpha · a[M, K] · b[K, N] (b [N, K] when transpose_b), row-major, at the given element offsets:
        cuBLAS computes cᵀ = bᵀ·aᵀ column-major (vendor/blas.mojo's `c_row_major` swap). `tf32`:
        CUBLAS_COMPUTE_32F_FAST_TF32 (vendor/blas.mojo's `use_tf32=True`: cuBLAS's TF32 tensor-core kernels, operands
        rounded to TF32 by cuBLAS)."""
        comptime assert dt == DType.float32
        var al = alpha
        var beta: Float32 = 0.0
        check_cublas_error(
            cublasGemmEx(
                self.handle.value()._get_cublas(),
                _convert_to_cublas_transpose(transpose_b),
                cublasOperation_t.CUBLAS_OP_N,
                Int32(N),
                Int32(M),
                Int32(K),
                Pointer(to=al).unsafe_bitcast[NoneType]().as_imm().as_unsafe_any_origin(),
                _ffi_void_ptr(b.unsafe_ptr().unsafe_offset(b_off)),
                _convert_to_cublas_datatype[dt](),
                Int32(K if transpose_b else N),
                _ffi_void_ptr(a.unsafe_ptr().unsafe_offset(a_off)),
                _convert_to_cublas_datatype[dt](),
                Int32(K),
                Pointer(to=beta).unsafe_bitcast[NoneType]().as_imm().as_unsafe_any_origin(),
                _ffi_void_ptr(c.unsafe_ptr().unsafe_offset(c_off)),
                _convert_to_cublas_datatype[dt](),
                Int32(N),
                ComputeType.COMPUTE_32F_FAST_TF32 if tf32 else ComputeType.COMPUTE_32F,
                Algorithm.DEFAULT,
            )
        )
