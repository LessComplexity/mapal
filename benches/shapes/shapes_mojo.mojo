# Mojo CPU baselines for the six Mapal shapes (fir, conv2d, saxpy, reduce, transpose, gather), the Mojo leg of
# benches/local/cpu_shapes.sh. One program; the shape, 1t / mt and size come from argv exactly as for the C++
# baselines (shapes_baseline.cpp, ladder2_baseline.cpp), and it prints the same values and `iter ms=` lines.
#
# Build: mojo build -O3 shapes_mojo.mojo -o shapes_mojo   (Mojo 1.2; -O3 is the default and highest level, the
#        target CPU defaults to the host's, so AVX-512 on the Threadripper; FMA contraction is on by default)
# Run:   [THREADS=<n>] shapes_mojo <fir|conv2d|saxpy|reduce|transpose|gather> <1t|mt> <iters> [size]
#
# Written the way a careful Mojo programmer would, matching the care of the C++ baselines:
#   - fir / conv2d: a register tile of TILE = 16 vectors of outputs (one SIMD[f32, 256] value) accumulates across
#     every tap and is stored once; each output still adds its terms in tap order (bit-identical to the textbook
#     loop); a tail shorter than a tile uses the plain loop.
#   - saxpy / gather: `vectorize` at the native width (16 lanes), the gather through the SIMD gather.
#   - reduce: eight independent vector accumulators, then one horizontal add (Mapal's default float face
#     reassociates too; the inputs are small integers, so every order gives the same sum).
#   - transpose: 32 x 32 blocks, as the C++ leg.
#   - mt: `parallelize` over contiguous chunks (the C++ pool's split). Mojo's runtime starts its worker threads
#     before `main`; one empty dispatch before the data are generated settles any lazy setup, and the generation
#     after it leaves the workers parked again, as the C++ pool's are when its timer starts. The caller of
#     `parallelize` is not one of the runtime's workers: it awaits on a CPU of its own, running queued tasks and
#     then spinning for the runtime's 200 us busy-wait before it sleeps (AsyncRT ThreadPoolWorkQueue::await,
#     "asyncrt.await.spinning"). Given as many tasks as the pool has workers, one more thread is runnable than there
#     are CPUs and the last task waits for a CPU (measured on 8 CPUs: 0.22 ms an empty dispatch against 0.03 ms with
#     one task fewer; saxpy 0.27 ms against 0.08, reduce 0.23 against 0.03), so the split is min(THREADS, pool - 1)
#     chunks: one CPU stays with the waiting caller, as the C++ pool's caller is its worker 0.
# Data generation is outside the timer; the output buffers are allocated and touched before it.

from std.algorithm import vectorize
from std.os import getenv
from std.runtime import parallelism_level
from std.sys import argv, simd_width_of
from std.time import perf_counter_ns

from max.algorithm import parallelize

comptime F32 = DType.float32
comptime W = simd_width_of[F32]()
comptime TILE = 16 * W
comptime FPtr = Pointer[Float32, MutAnyOrigin]
comptime IPtr = Pointer[Int32, MutAnyOrigin]


def ptr(mut v: List[Float32]) -> FPtr:
    return v.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


def iptr(mut v: List[Int32]) -> IPtr:
    return v.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


# Mapal does integer arithmetic first, then widens to f32.
def gen(n: Int, mul: Int, add: Int, modulus: Int, sub: Int) -> List[Float32]:
    var v = List[Float32](length=n, fill=0)
    for t in range(n):
        v[t] = Float32((t * mul + add) % modulus - sub)
    return v^


# Mapal prints f32 through Rust's Display: integral values without a trailing ".0".
def show(v: Float32) -> String:
    if v == Float32(Int(v)) and abs(v) < 16777216:
        return String(Int(v))
    return String(v)


# `iter ms=%.6f` from a nanosecond count (exact: six decimals of a millisecond are nanoseconds).
def print_ms(ns: Int):
    var frac = String(ns % 1000000)
    while frac.byte_length() < 6:
        frac = "0" + frac
    print("iter ms=" + String(ns // 1000000) + "." + frac)


# The number of chunks a timed call splits into: 1 for 1t; for mt THREADS (default: the runtime's pool size),
# at most pool - 1 (header).
def width_of(mt: Bool) -> Int:
    if not mt:
        return 1
    var pool = parallelism_level()
    var want = pool
    var t = getenv("THREADS", "")
    if t != "":
        try:
            want = max(1, Int(t))
        except:
            pass
    return max(1, min(want, pool - 1))


# ---------------------------------------------------------------------------------------------------------------
# Kernels: each takes the half-open range of outputs (or rows / row blocks) one worker owns.
# ---------------------------------------------------------------------------------------------------------------


# y[t] = sum_k w[k] * x[t + k] for t in [begin, end).
def fir_range(x: FPtr, w: FPtr, y: FPtr, taps: Int, begin: Int, end: Int):
    var t0 = begin
    while t0 + TILE <= end:
        var acc = SIMD[F32, TILE](0)
        for k in range(taps):
            acc = SIMD[F32, TILE](w.unsafe_load(k)).fma(x.unsafe_load[width=TILE](t0 + k), acc)
        y.unsafe_store(t0, acc)
        t0 += TILE
    while t0 < end:
        var a = Float32(0)
        for k in range(taps):
            a = w.unsafe_load(k).fma(x.unsafe_load(t0 + k), a)
        y.unsafe_store(t0, a)
        t0 += 1


# out[i][j] = sum_k w[k] * img[i + k/3][j + k%3] for rows [row_begin, row_end) of a (side+2)^2 image.
def conv_range(img: FPtr, w: FPtr, dst: FPtr, side: Int, row_begin: Int, row_end: Int):
    var stride = side + 2
    for i in range(row_begin, row_end):
        var o = i * side
        var j0 = 0
        while j0 + TILE <= side:
            var acc = SIMD[F32, TILE](0)
            comptime for k in range(9):
                var row = (i + k // 3) * stride + k % 3 + j0
                acc = SIMD[F32, TILE](w.unsafe_load(k)).fma(img.unsafe_load[width=TILE](row), acc)
            dst.unsafe_store(o + j0, acc)
            j0 += TILE
        while j0 < side:
            var a = Float32(0)
            for k in range(9):
                a = w.unsafe_load(k).fma(img.unsafe_load((i + k // 3) * stride + k % 3 + j0), a)
            dst.unsafe_store(o + j0, a)
            j0 += 1


# y[i] = 2.5 * x[i] + y0[i].
def saxpy_range(x: FPtr, y0: FPtr, y: FPtr, lo: Int, hi: Int):
    def body[width: Int](i: Int) {imm}:
        var j = lo + i
        var v = SIMD[F32, width](2.5).fma(x.unsafe_load[width=width](j), y0.unsafe_load[width=width](j))
        y.unsafe_store(j, v)

    vectorize[W, unroll_factor=4](hi - lo, body)


# sum of x[lo:hi] over eight independent vector accumulators.
def sum_range(x: FPtr, lo: Int, hi: Int) -> Float32:
    comptime V = 8 * W
    var acc = SIMD[F32, V](0)
    var i = lo
    while i + V <= hi:
        acc += x.unsafe_load[width=V](i)
        i += V
    var s = acc.reduce_add()
    while i < hi:
        s += x.unsafe_load(i)
        i += 1
    return s


# b[r * side + c] = a[c * side + r] for row blocks [rb_lo, rb_hi), in 32 x 32 blocks.
def transpose_blocks(a: FPtr, b: FPtr, side: Int, rb_lo: Int, rb_hi: Int):
    comptime TB = 32
    var nb = (side + TB - 1) // TB
    for rb in range(rb_lo, rb_hi):
        var r_end = min(side, rb * TB + TB)
        for cb in range(nb):
            var c_end = min(side, cb * TB + TB)
            if c_end - cb * TB == TB:
                # A whole block's row: the 32 strided reads unrolled at compile time.
                for r in range(rb * TB, r_end):
                    var src = a.unsafe_offset(cb * TB * side + r)
                    var dst = b.unsafe_offset(r * side + cb * TB)
                    comptime for c in range(TB):
                        dst.unsafe_store(c, src.unsafe_load(c * side))
            else:
                for r in range(rb * TB, r_end):
                    for c in range(cb * TB, c_end):
                        b.unsafe_store(r * side + c, a.unsafe_load(c * side + r))


# y[i] = x[idx[i]].
def gather_range(x: FPtr, idx: IPtr, y: FPtr, lo: Int, hi: Int):
    def body[width: Int](i: Int) {imm}:
        var j = lo + i
        y.unsafe_store(j, x.unsafe_gather(idx.unsafe_load[width=width](j)))

    vectorize[W](hi - lo, body)


# ---------------------------------------------------------------------------------------------------------------
# Drivers: generation outside the timer, `iters` timed calls, then the probe values.
# ---------------------------------------------------------------------------------------------------------------


def run_fir(width: Int, iters: Int, n: Int):
    var xs = gen(n + 63, 7, 13, 101, 50)
    var ws = gen(64, 5, 3, 31, 15)
    var ys = List[Float32](length=n, fill=0)
    var x = ptr(xs)
    var w = ptr(ws)
    var y = ptr(ys)

    def chunk(t: Int) {imm}:
        var lo = n * t // width
        var hi = n * (t + 1) // width
        if lo < hi:
            fir_range(x, w, y, 64, lo, hi)

    for _ in range(iters):
        var t0 = perf_counter_ns()
        if width == 1:
            fir_range(x, w, y, 64, 0, n)
        else:
            parallelize(chunk, width, width)
        print_ms(Int(perf_counter_ns() - t0))
    print(show(ys[0]))
    print(show(ys[n - 1]))


def run_conv(width: Int, iters: Int, side: Int):
    var stride = side + 2
    var imgs = gen(stride * stride, 7, 13, 101, 50)
    var ws = gen(9, 5, 3, 31, 15)
    var outs = List[Float32](length=side * side, fill=0)
    var img = ptr(imgs)
    var w = ptr(ws)
    var dst = ptr(outs)

    def chunk(t: Int) {imm}:
        var lo = side * t // width
        var hi = side * (t + 1) // width
        if lo < hi:
            conv_range(img, w, dst, side, lo, hi)

    for _ in range(iters):
        var t0 = perf_counter_ns()
        if width == 1:
            conv_range(img, w, dst, side, 0, side)
        else:
            parallelize(chunk, width, width)
        print_ms(Int(perf_counter_ns() - t0))
    print(show(outs[0]))
    print(show(outs[side * side - 1]))


def run_saxpy(width: Int, iters: Int, n: Int):
    var xs = gen(n, 7, 13, 101, 50)
    var y0s = gen(n, 5, 3, 31, 15)
    var ys = List[Float32](length=n, fill=0)
    var x = ptr(xs)
    var y0 = ptr(y0s)
    var y = ptr(ys)

    def chunk(t: Int) {imm}:
        var lo = n * t // width
        var hi = n * (t + 1) // width
        if lo < hi:
            saxpy_range(x, y0, y, lo, hi)

    for _ in range(iters):
        var t0 = perf_counter_ns()
        if width == 1:
            saxpy_range(x, y0, y, 0, n)
        else:
            parallelize(chunk, width, width)
        print_ms(Int(perf_counter_ns() - t0))
    print(show(ys[0]))
    print(show(ys[n - 1]))


def run_reduce(width: Int, iters: Int, n: Int):
    var xs = gen(n, 7, 13, 101, 50)
    var partials = List[Float32](length=width * 16, fill=0)  # one cache line per worker
    var x = ptr(xs)
    var part = ptr(partials)
    var total = Float32(0)

    def chunk(t: Int) {imm}:
        part.unsafe_store(t * 16, sum_range(x, n * t // width, n * (t + 1) // width))

    for _ in range(iters):
        var t0 = perf_counter_ns()
        if width == 1:
            total = sum_range(x, 0, n)
        else:
            parallelize(chunk, width, width)
            total = Float32(0)
            for t in range(width):
                total += part.unsafe_load(t * 16)
        print_ms(Int(perf_counter_ns() - t0))
    print(show(total))


def run_transpose(width: Int, iters: Int, side: Int):
    var n = side * side
    var nb = (side + 31) // 32
    var as_ = gen(n, 7, 13, 101, 50)
    var bs = List[Float32](length=n, fill=0)
    var a = ptr(as_)
    var b = ptr(bs)

    def chunk(t: Int) {imm}:
        var lo = nb * t // width
        var hi = nb * (t + 1) // width
        if lo < hi:
            transpose_blocks(a, b, side, lo, hi)

    for _ in range(iters):
        var t0 = perf_counter_ns()
        if width == 1:
            transpose_blocks(a, b, side, 0, nb)
        else:
            parallelize(chunk, width, width)
        print_ms(Int(perf_counter_ns() - t0))
    print(show(bs[0]))
    print(show(bs[n - 1]))


def run_gather(width: Int, iters: Int, n: Int):
    var xs = gen(n, 7, 13, 101, 50)
    var idxs = List[Int32](length=n, fill=0)
    for i in range(n):
        idxs[i] = Int32((i * 1021 + 12347) % n)
    var ys = List[Float32](length=n, fill=0)
    var x = ptr(xs)
    var idx = iptr(idxs)
    var y = ptr(ys)

    def chunk(t: Int) {imm}:
        var lo = n * t // width
        var hi = n * (t + 1) // width
        if lo < hi:
            gather_range(x, idx, y, lo, hi)

    for _ in range(iters):
        var t0 = perf_counter_ns()
        if width == 1:
            gather_range(x, idx, y, 0, n)
        else:
            parallelize(chunk, width, width)
        print_ms(Int(perf_counter_ns() - t0))
    print(show(ys[0]))
    print(show(ys[n - 1]))


def nop(t: Int):
    pass


def main() raises:
    var args = argv()
    if len(args) < 4 or (args[2] != "1t" and args[2] != "mt"):
        print("usage: shapes_mojo <fir|conv2d|saxpy|reduce|transpose|gather> <1t|mt> <iters> [size]")
        raise Error("bad arguments")
    var shape = String(args[1])
    var width = width_of(args[2] == "mt")
    var iters = Int(args[3])
    if iters < 1:
        raise Error("iters must be >= 1")
    var size = 1048576
    if shape == "fir":
        size = 65536
    elif shape == "conv2d":
        size = 512
    elif shape == "transpose":
        size = 1024
    if len(args) > 4:
        size = Int(args[4])
    if width > 1:
        parallelize(nop, width, width)

    if shape == "fir":
        run_fir(width, iters, size)
    elif shape == "conv2d":
        run_conv(width, iters, size)
    elif shape == "saxpy":
        run_saxpy(width, iters, size)
    elif shape == "reduce":
        run_reduce(width, iters, size)
    elif shape == "transpose":
        run_transpose(width, iters, size)
    elif shape == "gather":
        run_gather(width, iters, size)
    else:
        raise Error("unknown shape " + shape)
