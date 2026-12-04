# The `mojo` competitor leg's shared helpers (benches/gpu/mojo_bench.py builds and runs every program here):
# torch_bench.py's operand laws on the device, its timing protocol, and the output summaries the runner gates.
#
# Operands: `law` = ((t + shift)·mul + add) % mod − off, widened to f32, ÷ div; `op(key)` = law with torch_bench.OPS;
# `bias(n, mod, off, div)` = ((t % mod) − off) / div. Built on the device before the clock, as torch_bench's tensors are.
# Timing (torch_bench.timed's boundary): 5 warm-ups, then `reps` repetitions, each after a 256 MB L2 flush (a device
# memset) and a synchronize; the host clock around the program's enqueue + DeviceContext.synchronize.
# Output (parsed by mojo_bench.py): `mojo setup_s=`, one `mojo out numel= first= last= sumsq=` per output in
# torch_bench's print order (sumsq in f64 over the whole output: the gate's rms), `mojo alloc_mb=`, `mojo samples=`,
# then `mojo after_timed` and the outputs again as the last timed repetition left them (the runner gates both: a
# program whose repeated runs drift from its first is caught).

from std.math import ceildiv
from std.sys import argv
from std.time import perf_counter_ns

from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext

comptime F32 = DType.float32
comptime FPtr = Pointer[Float32, MutAnyOrigin]


def law_kernel(
    dst: FPtr,
    n: Int64,
    mul: Int64,
    add: Int64,
    mod: Int64,
    off: Int64,
    div: Float32,
    shift: Int64,
):
    var i = Int64(global_idx.x)
    if i < n:
        var t = i + shift
        dst[unsafe_offset=Int(i)] = Float32((t * mul + add) % mod - off) / div


def bias_kernel(dst: FPtr, n: Int64, mod: Int64, off: Int64, div: Float32):
    var i = Int64(global_idx.x)
    if i < n:
        dst[unsafe_offset=Int(i)] = Float32(i % mod - off) / div


def fill_law(
    ctx: DeviceContext,
    buf: DeviceBuffer[F32],
    n: Int,
    mul: Int,
    add: Int,
    mod: Int,
    off: Int,
    div: Float64,
    shift: Int = 0,
) raises:
    ctx.enqueue_function[law_kernel](
        buf,
        Int64(n),
        Int64(mul),
        Int64(add),
        Int64(mod),
        Int64(off),
        Float32(div),
        Int64(shift),
        grid_dim=ceildiv(n, 256),
        block_dim=256,
    )


def fill_op(ctx: DeviceContext, buf: DeviceBuffer[F32], key: String, n: Int, shift: Int = 0) raises:
    """`torch_bench.op(key, n, shift)`: the OPS table's law."""
    if key == "a":
        fill_law(ctx, buf, n, 7, 13, 101, 50, 7.0, shift)
    elif key == "b":
        fill_law(ctx, buf, n, 11, 57, 103, 51, 9.0, shift)
    elif key == "e":
        fill_law(ctx, buf, n, 5, 3, 97, 48, 11.0, shift)
    elif key == "f":
        fill_law(ctx, buf, n, 3, 1, 89, 44, 13.0, shift)
    elif key == "g":
        fill_law(ctx, buf, n, 13, 7, 107, 53, 15.0, shift)
    elif key == "p":
        fill_law(ctx, buf, n, 17, 29, 109, 54, 17.0, shift)
    else:
        raise Error("no operand law ", key)


def fill_bias(ctx: DeviceContext, buf: DeviceBuffer[F32], n: Int, mod: Int, off: Int, div: Float64) raises:
    ctx.enqueue_function[bias_kernel](
        buf,
        Int64(n),
        Int64(mod),
        Int64(off),
        Float32(div),
        grid_dim=ceildiv(n, 256),
        block_dim=256,
    )


def new_op(ctx: DeviceContext, key: String, n: Int, shift: Int = 0) raises -> DeviceBuffer[F32]:
    var b = ctx.enqueue_create_buffer[F32](n)
    fill_op(ctx, b, key, n, shift)
    return b^


def cast_kernel[dt: DType](dst: Pointer[Scalar[dt], MutAnyOrigin], src: FPtr, n: Int64):
    var i = Int64(global_idx.x)
    if i < n:
        dst[unsafe_offset=Int(i)] = src[unsafe_offset=Int(i)].cast[dt]()


def to_dtype[dt: DType](ctx: DeviceContext, src: DeviceBuffer[F32], n: Int) raises -> DeviceBuffer[dt]:
    """`src.to(dt)` (round to nearest even), a new buffer."""
    var b = ctx.enqueue_create_buffer[dt](n)
    ctx.enqueue_function[cast_kernel[dt]](b, src, Int64(n), grid_dim=ceildiv(n, 256), block_dim=256)
    return b^


def arg_reps() raises -> Int:
    var a = argv()
    if len(a) < 2:
        raise Error("usage: <program> <reps>")
    return atol(a[1])


trait Program:
    def run(mut self, ctx: DeviceContext) raises:
        """Enqueue the timed program (the device work between the clock reads)."""
        ...

    def outputs(self, ctx: DeviceContext) raises:
        """Print every output's summary (`summary`) in torch_bench's print order."""
        ...


def summary[dt: DType](ctx: DeviceContext, buf: DeviceBuffer[dt], n: Int, offset: Int = 0) raises:
    """One output: elements [offset, offset + n) of `buf` — its first, last and Σx² (f64, for the gate's rms)."""
    ctx.synchronize()
    var h = ctx.enqueue_create_host_buffer[dt](n)
    ctx.enqueue_copy(h, buf.create_sub_buffer[dt](offset, n))
    ctx.synchronize()
    var ss: Float64 = 0
    for i in range(n):
        var v = h[i].cast[DType.float64]()
        ss += v * v
    print(
        "mojo out numel=",
        n,
        " first=",
        h[0].cast[DType.float64](),
        " last=",
        h[n - 1].cast[DType.float64](),
        " sumsq=",
        ss,
        sep="",
    )


def bench[P: Program](mut p: P, ctx: DeviceContext, reps: Int, t_start: Int, alloc_bytes: Int) raises:
    """The first call (values), 5 warm-ups, then `reps` flushed and clocked repetitions; prints everything."""
    p.run(ctx)
    ctx.synchronize()
    print("mojo setup_s=", Float64(perf_counter_ns() - t_start) / 1e9, sep="")
    p.outputs(ctx)
    print("mojo alloc_mb=", Float64(alloc_bytes) / Float64(1 << 20), sep="")
    var flush = ctx.enqueue_create_buffer[F32](64 << 20)  # 256 MB
    for _ in range(5):
        p.run(ctx)
    ctx.synchronize()
    var ts = List[Float64]()
    for _ in range(reps):
        ctx.enqueue_memset(flush, Float32(0))
        ctx.synchronize()
        var t0 = perf_counter_ns()
        p.run(ctx)
        ctx.synchronize()
        ts.append(Float64(perf_counter_ns() - t0) / 1e6)
    print("mojo after_timed")
    p.outputs(ctx)
    sort(ts)
    var s = String("mojo samples=")
    for i in range(len(ts)):
        if i:
            s += ","
        s += String(ts[i])
    print(s)
