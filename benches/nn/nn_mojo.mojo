# Mojo CPU leg for the linear networks (nn2 / nn4), the Mojo side of benches/local/cpu_numpy_mt.sh. It mirrors
# benches/nn/nn_numpy.py: the same integer generator, the same layer order, the same printed values, and
# `iter ms=` around the forward pass only.
#
# Build: mojo build -O3 nn_mojo.mojo -o nn_mojo   (Mojo 1.2 / MAX 26.7; -O3 is the default and highest level, the
#        target CPU defaults to the host's: AVX-512 on the Threadripper)
# Run:   [THREADS=<n>] [NN_WARMUP=<w>] nn_mojo <nn2|nn4> <d> <iters>
#
# Written the way a Mojo programmer writes a chain of products: every layer is Modular's own CPU matmul
# (`linalg.matmul`, the MAX kernel library's IEEE f32 kernel, as benches/matmul/mojo_matmul.mojo), into buffers
# allocated and touched before the timer (two activations, used in turn). The networks are linear: no bias,
# no activation function, so there is no elementwise step to fuse.
#
# Timing, as nn_numpy.py: NN_WARMUP (default 3) untimed forward passes, then `iters` timed ones, each bracketed by
# the host clock and printed `iter ms=`. NumPy allocates every intermediate result inside its timer; here the
# activations exist before it.
#
# Threads: THREADS=<n> passes n as the library matmul's `num_threads` (`linalg.matmul.cpu.matmul`; the public
# `matmul` passes -1, which is `parallelism_level()`: one task per runtime worker, every logical CPU the process
# may run on). Without THREADS, the library's own choice. MODULAR_ENABLE_AFFINITY=1 (the runtime's physical-core
# mode: one pinned worker per physical core) is the pinned leg of cpu_numpy_mt.sh. benches/matmul/mojo_matmul.mojo's
# header says what the thread count and the pinning do on this machine.

from std.memory import Alignment, alloc, Layout
from std.os import getenv
from std.runtime import parallelism_level
from std.sys import argv
from std.time import perf_counter_ns

from layout import TileTensor, row_major
from linalg.matmul import cpu as matmul_cpu

comptime FPtr = Pointer[Float32, MutAnyOrigin]


# The generator of nn_numpy.py `mat` and nn_gen.py: ((t * mul + add) % 9 + 1) as f32, row-major d x d.
def fill(p: FPtr, count: Int, mul: Int, add: Int):
    for t in range(count):
        p.unsafe_store(t, Float32((t * mul + add) % 9 + 1))


def zero(p: FPtr, count: Int):
    for t in range(count):
        p.unsafe_store(t, Float32(0))


# `iter ms=%.6f` from a nanosecond count (exact: six decimals of a millisecond are nanoseconds).
def print_ms(ns: Int):
    var frac = String(ns % 1000000)
    while frac.byte_length() < 6:
        frac = "0" + frac
    print("iter ms=" + String(ns // 1000000) + "." + frac)


def main() raises:
    var args = argv()
    if len(args) != 4 or (args[1] != "nn2" and args[1] != "nn4"):
        print("usage: nn_mojo <nn2|nn4> <d> <iters>")
        raise Error("bad arguments")
    var layers = 2 if args[1] == "nn2" else 4
    var d = Int(args[2])
    var iters = Int(args[3])
    var warmup = Int(getenv("NN_WARMUP", "3"))
    var threads = -1
    var t = getenv("THREADS", "")
    if t != "":
        threads = max(1, Int(t))
    var dd = d * d
    var tasks = threads if threads > 0 else parallelism_level()
    print("mojo", args[1], "d=" + String(d), "threads=" + String(tasks), "pool=" + String(parallelism_level()))

    comptime alignment = Alignment.of_bytes[64]()
    var x_alloc = alloc(Layout[Float32, alignment=alignment](count=dd)).into_managed()
    var w1_alloc = alloc(Layout[Float32, alignment=alignment](count=dd)).into_managed()
    var w2_alloc = alloc(Layout[Float32, alignment=alignment](count=dd)).into_managed()
    var w3_alloc = alloc(Layout[Float32, alignment=alignment](count=dd)).into_managed()
    var w4_alloc = alloc(Layout[Float32, alignment=alignment](count=dd)).into_managed()
    var h1_alloc = alloc(Layout[Float32, alignment=alignment](count=dd)).into_managed()
    var h2_alloc = alloc(Layout[Float32, alignment=alignment](count=dd)).into_managed()
    # nn_numpy.py SEEDS: x (7, 13), w1 (5, 29), w2 (3, 41), w3 (11, 7), w4 (13, 17).
    fill(x_alloc.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), dd, 7, 13)
    fill(w1_alloc.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), dd, 5, 29)
    fill(w2_alloc.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), dd, 3, 41)
    fill(w3_alloc.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), dd, 11, 7)
    fill(w4_alloc.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), dd, 13, 17)
    zero(h1_alloc.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), dd)
    zero(h2_alloc.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), dd)

    var shape = row_major(Int64(d), Int64(d))
    var x = TileTensor(x_alloc.unsafe_ptr().unsafe_origin_cast[origin_of(x_alloc)](), shape)
    var w1 = TileTensor(w1_alloc.unsafe_ptr().unsafe_origin_cast[origin_of(w1_alloc)](), shape)
    var w2 = TileTensor(w2_alloc.unsafe_ptr().unsafe_origin_cast[origin_of(w2_alloc)](), shape)
    var w3 = TileTensor(w3_alloc.unsafe_ptr().unsafe_origin_cast[origin_of(w3_alloc)](), shape)
    var w4 = TileTensor(w4_alloc.unsafe_ptr().unsafe_origin_cast[origin_of(w4_alloc)](), shape)
    var h1 = TileTensor(h1_alloc.unsafe_ptr().unsafe_origin_cast[origin_of(h1_alloc)](), shape)
    var h2 = TileTensor(h2_alloc.unsafe_ptr().unsafe_origin_cast[origin_of(h2_alloc)](), shape)

    # x @ w1 @ w2 [@ w3 @ w4], left to right as NumPy evaluates it; the result is in h2.
    @inline(.always)
    def forward() raises {imm}:
        matmul_cpu.matmul(h1, x.as_imm(), w1.as_imm(), 0, num_threads=threads)
        matmul_cpu.matmul(h2, h1.as_imm(), w2.as_imm(), 0, num_threads=threads)
        if layers == 4:
            matmul_cpu.matmul(h1, h2.as_imm(), w3.as_imm(), 0, num_threads=threads)
            matmul_cpu.matmul(h2, h1.as_imm(), w4.as_imm(), 0, num_threads=threads)

    for i in range(warmup + iters):
        var t0 = perf_counter_ns()
        forward()
        var ns = Int(perf_counter_ns() - t0)
        if i >= warmup:
            print_ms(ns)
    var out = h2_alloc.unsafe_ptr()
    print(out.unsafe_load(0))
    print(out.unsafe_load(dd - 1))
