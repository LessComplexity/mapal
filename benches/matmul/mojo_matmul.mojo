# Mojo f32 matmul baseline on the CPU: Modular's own `linalg.matmul` (the MAX kernel library's CPU matmul,
# the way a Mojo programmer multiplies matrices), the Mojo matmul leg of benches/local/cpu_numpy_mt.sh.
#
# Build: mojo build -O3 mojo_matmul.mojo -o mojo_matmul   (Mojo 1.2 / MAX 26.7; host CPU, AVX-512 here)
# Run:   [THREADS=<n>] mojo_matmul N ITERS        -> what numpy_bench.py prints: `mojo N=.. <ms> ms .. c0= clast=`
#        [THREADS=<n>] mojo_matmul N ITERS check  -> the precision check below, then the same line
#
# Operands as benches/matmul/numpy_bench.py and matmul<N>_cap_f32.mapal: a[i] = (7i + 13) % 101 - 50,
# b[i] = (7i + 57) % 101 - 50, row-major N x N f32; c = a @ b. As in numpy_bench.py: three untimed calls, then
# the best of ITERS timed calls (host clock around the call); c is allocated before the timer (NumPy allocates
# its result inside it). The matmul packs b itself on every call (b_packed=False), as NumPy's BLAS does.
#
# Threads: THREADS=<n> passes n as the library matmul's `num_threads` (`linalg.matmul.cpu.matmul`), the
# counterpart of OPENBLAS_NUM_THREADS for the NumPy leg; without THREADS the public `matmul`'s own choice (-1:
# `parallelism_level()` tasks, one per runtime worker, i.e. every logical CPU the process may run on). The
# library splits M x N into n equal tasks (`get_partitioned_matmul`, no split of k), and the caller of the
# parallel dispatch is not one of the runtime's workers (the Mojo stdlib runtime is made `withMainWillNotDonate`:
# the caller sleeps while the pool works). Measured on 8 CPUs (4 cores x 2 SMT), the timed call after the 3
# untimed ones, one process per sample, 11 processes each (2026-11-29):
#   - n = 8, one task per worker (the library's default): bimodal by process: N=1024 1.96 ms in 5, 2.2 to 3.13 in
#     6; N=2048 15.9 to 16.05 in 7, up to 18.8 in 4 (benches/nn/nn_mojo.mojo nn2 d=1024: 3.95 or 5.9 ms). Not the
#     caller: its thread took 0 CPU ticks over 2 s of N=4096 calls while each worker took 100 % (/proc stat);
#   - n = 4, one task per physical core, four workers idle: 1.95 to 1.99 / 15.70 to 15.84 ms (nn2 d=1024 3.91),
#     never slow, and as fast as n = 8's fast mode: the AVX-512 kernel gains nothing from the SMT sibling;
#   - n = 4 on the runtime's physical-core mode (MODULAR_ENABLE_AFFINITY=1: a pool of 4 workers pinned to one CPU
#     of each core, inside the process's CPU set): median 1.952 ms against 1.953 unpinned (N=1024), nn2 d=512
#     0.510 against 0.511, nn4 d=1024 7.827 against 7.828: the same here; on 32 cores it is not measured;
#   - n = 7 (the pool less one, as shapes_mojo.mojo's mt split): never slow but 2.28 to 2.40 / 18.4 to 19.0 ms
#     (nn2 d=1024 4.77): with equal tasks three cores carry two at half speed each (2/7 of the work against 1/4).
# So on the 64-CPU box the protocol's 32-thread leg is 32 tasks on the default pool (one per physical core where
# the OS spreads them), the 64-thread leg is the library's default, and cpu_numpy_mt.sh adds the 32-thread leg on
# the pinned physical-core pool (mojo-32p), so one task per core does not rest on the OS; Mojo gets the best of
# the three, as every side gets its best. The pool less one (63 tasks) would carry 2/63 per core against 1/32:
# never better than the 32-thread leg, so it is not a leg.
#
# Precision: the CPU path is IEEE f32 (linalg/matmul/__init__.mojo: "The CPU path is always IEEE fp32"; its
# x86 kernel is vfmadd231ps on zmm registers, one rounding per multiply-add, f32 accumulators). `check` measures
# it: fractional operands, a float64 reference over 16 rows, and the worst error of an element against
# u * sum_k |a_ik b_kj| (f32: u = 2^-24 = 6e-8; a TF32 product would be ~5e-4 of that sum).

from std.math import abs
from std.memory import Alignment, alloc, Layout
from std.os import getenv
from std.runtime import parallelism_level
from std.sys import argv
from std.time import perf_counter_ns

from layout import TileTensor, row_major
from linalg.matmul import matmul
from linalg.matmul import cpu as matmul_cpu


# `v` with `d` decimals, rounded half away from zero (Python's f"{v:.{d}f}" on these values).
def fixed(v: Float64, d: Int) -> String:
    var scale = 1
    for _ in range(d):
        scale *= 10
    var q = Int(abs(v) * Float64(scale) + 0.5)
    var frac = String(q % scale)
    while frac.byte_length() < d:
        frac = "0" + frac
    var sign = "-" if v < 0 and q != 0 else ""
    if d == 0:
        return sign + String(q)
    return sign + String(q // scale) + "." + frac


def main() raises:
    var args = argv()
    if len(args) < 3:
        print("usage: mojo_matmul N ITERS [check]")
        raise Error("bad arguments")
    var n = Int(args[1])
    var iters = Int(args[2])
    var check = len(args) > 3 and args[3] == "check"
    var nn = n * n
    var threads = -1
    var t = getenv("THREADS", "")
    if t != "":
        threads = max(1, Int(t))
    comptime alignment = Alignment.of_bytes[64]()
    var a_alloc = alloc(Layout[Float32, alignment=alignment](count=nn)).into_managed()
    var b_alloc = alloc(Layout[Float32, alignment=alignment](count=nn)).into_managed()
    var c_alloc = alloc(Layout[Float32, alignment=alignment](count=nn)).into_managed()
    var ap = a_alloc.unsafe_ptr()
    var bp = b_alloc.unsafe_ptr()
    var cp = c_alloc.unsafe_ptr()
    var a = TileTensor(ap.unsafe_origin_cast[origin_of(a_alloc)](), row_major(Int64(n), Int64(n)))
    var b = TileTensor(bp.unsafe_origin_cast[origin_of(b_alloc)](), row_major(Int64(n), Int64(n)))
    var c = TileTensor(cp.unsafe_origin_cast[origin_of(c_alloc)](), row_major(Int64(n), Int64(n)))

    @inline(.always)
    def mm() raises {imm}:
        if threads > 0:
            matmul_cpu.matmul(c, a.as_imm(), b.as_imm(), 0, num_threads=threads)
        else:
            matmul(c, a, b)

    if check:
        for i in range(nn):
            ap.unsafe_store(i, Float32((i * 7 + 13) % 101 - 50) / 7.3)
            bp.unsafe_store(i, Float32((i * 7 + 57) % 101 - 50) / 3.1)
            cp.unsafe_store(i, Float32(0))
        mm()
        var worst = 0.0
        var rows = min(n, 16)
        for r in range(rows):
            var i = (r * 997) % n
            for j in range(n):
                var exact = Float64(0)
                var mag = Float64(0)
                for k in range(n):
                    var p = Float64(ap.unsafe_load(i * n + k)) * Float64(bp.unsafe_load(k * n + j))
                    exact += p
                    mag += abs(p)
                var e = abs(Float64(cp.unsafe_load(i * n + j)) - exact) / mag
                worst = max(worst, e)
        print("check N=", n, " rows=", rows, " max |c - ref| / sum|a b| = ", worst, sep="")
        print("  (f32 u = 5.96e-08, tf32 u = 4.88e-04)")

    for i in range(nn):
        ap.unsafe_store(i, Float32((i * 7 + 13) % 101 - 50))
        bp.unsafe_store(i, Float32((i * 7 + 57) % 101 - 50))
        cp.unsafe_store(i, Float32(0))
    for _ in range(3):
        mm()
    var best = Int.MAX
    for _ in range(iters):
        var t0 = perf_counter_ns()
        mm()
        best = min(best, Int(perf_counter_ns() - t0))
    var ms = Float64(best) / 1e6
    var gflops = 2.0 * Float64(n) * Float64(n) * Float64(n) / (ms * 1e6)
    var c0 = fixed(Float64(cp.unsafe_load(0)), 1)
    var clast = fixed(Float64(cp.unsafe_load(nn - 1)), 1)
    var tasks = threads if threads > 0 else parallelism_level()
    print(
        "mojo N=",
        n,
        " ",
        fixed(ms, 4),
        " ms ",
        fixed(gflops, 1),
        " GFLOP/s c0=",
        c0,
        " clast=",
        clast,
        " threads=",
        tasks,
        " pool=",
        parallelism_level(),
        sep="",
    )
