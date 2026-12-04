# The fused single-head attention kernel of attn.mojo (FUSED=1): flash-attention (online softmax) in IEEE f32 FFMA.
# A block takes BQ query rows and one of NS splits of the keys, in tiles of BK keys staged in shared memory (16-byte
# copies; K rows padded to D + 4 floats so the row-strided 16-byte reads are conflict-free); 128 threads as TY × TX:
# a thread owns 4 query rows — their scores at key columns tx + TX·c (SC = BK / TX of them), their online softmax
# state (max, Σp; reduced over the TX lanes of a row with shuffles) and output columns OC·tx … OC·tx + OC − 1.
# NS = 1: the block writes o = acc / Σp; NS > 1: it writes (acc, max, Σp) and `combine_kernel` merges the splits.
# SHARE: the V tile is staged into the K tile's buffer after the scores (one more barrier a tile, a third less shared
# memory: what fits a 4-row × 8-column thread tile at D = 128 in the 48 KB of static shared memory).
from std.math import exp
from std.sys import get_defined_int
from std.utils.numerics import min_or_neg_inf

from max.gpu import block_idx, thread_idx
from max.gpu.primitives import warp
from max.gpu.sync import barrier
from std.memory import stack_allocation

from harness import F32, FPtr

comptime NT = 128  # threads a block


@inline(.always)
def row_reduce[tx_lanes: Int, is_max: Bool](x: Float32) -> Float32:
    """Max / sum over the tx_lanes adjacent lanes holding one query row."""
    var v = x
    comptime o = tx_lanes // 2
    comptime for i in range(5):
        comptime off = o >> i
        comptime if off >= 1:
            var y = warp.shuffle_xor(v, UInt32(off))
            comptime if is_max:
                v = max(v, y)
            else:
                v = v + y
    return v


def fa_kernel[
    T: Int, D: Int, NS: Int, TX: Int, BK: Int, SHARE: Bool
](o: FPtr, part: FPtr, q: FPtr, k: FPtr, v: FPtr, sd: Float32):
    comptime TY = NT // TX
    comptime BQ = TY * 4
    comptime SC = BK // TX
    comptime OC = D // TX
    comptime DP = D + 4
    comptime KPS = T // NS
    var qs = stack_allocation[BQ * DP, F32, alignment=16, address_space=.SHARED]()
    var ks = stack_allocation[BK * DP, F32, alignment=16, address_space=.SHARED]()
    var vs = ks if SHARE else stack_allocation[BK * D, F32, alignment=16, address_space=.SHARED]()
    var ps = stack_allocation[BQ * BK, F32, alignment=16, address_space=.SHARED]()
    var tid = Int(thread_idx.x)
    var tx = tid % TX
    var ty = tid // TX
    var q0 = Int(block_idx.x) * BQ
    var split = Int(block_idx.y)
    for f in range(tid, BQ * D // 4, NT):  # the query tile, once
        var r = f // (D // 4)
        var c = (f % (D // 4)) * 4
        qs.unsafe_store[alignment=16](r * DP + c, q.unsafe_load[width=4, alignment=16]((q0 + r) * D + c))
    var m = SIMD[F32, 4](min_or_neg_inf[F32]())
    var l = SIMD[F32, 4](0)
    var acc = SIMD[F32, 4 * OC](0)  # acc[i·OC + c]: row 4ty + i, column OC·tx + c
    for k0 in range(split * KPS, (split + 1) * KPS, BK):
        barrier()  # the previous tile's readers are done
        for f in range(tid, BK * D // 4, NT):
            var r = f // (D // 4)
            var c = (f % (D // 4)) * 4
            ks.unsafe_store[alignment=16](r * DP + c, k.unsafe_load[width=4, alignment=16]((k0 + r) * D + c))
            comptime if not SHARE:
                vs.unsafe_store[alignment=16](r * D + c, v.unsafe_load[width=4, alignment=16]((k0 + r) * D + c))
        barrier()
        var s = SIMD[F32, 4 * SC](0)  # s[i·SC + c]: row 4ty + i, key tx + TX·c
        for d in range(0, D, 4):
            var kv = SIMD[F32, 4 * SC]()
            comptime for c in range(SC):
                var x = ks.unsafe_load[width=4, alignment=16]((tx + TX * c) * DP + d)
                comptime for e in range(4):
                    kv[c * 4 + e] = x[e]
            comptime for i in range(4):
                var qv = qs.unsafe_load[width=4, alignment=16]((4 * ty + i) * DP + d)
                comptime for c in range(SC):
                    comptime for e in range(4):
                        s[i * SC + c] += qv[e] * kv[c * 4 + e]
        comptime for i in range(4):
            var mt = s[i * SC]
            comptime for c in range(1, SC):
                mt = max(mt, s[i * SC + c])
            mt = row_reduce[TX, True](mt)
            var mn = max(m[i], mt)
            var alpha = exp((m[i] - mn) / sd)
            var rs: Float32 = 0
            comptime for c in range(SC):
                var p = exp((s[i * SC + c] - mn) / sd)
                rs += p
                ps[unsafe_offset=(4 * ty + i) * BK + tx + TX * c] = p
            l[i] = l[i] * alpha + row_reduce[TX, False](rs)
            m[i] = mn
            comptime for c in range(OC):
                acc[i * OC + c] *= alpha
        barrier()
        comptime if SHARE:  # the scores are done with the K tile: V into its buffer
            for f in range(tid, BK * D // 4, NT):
                var r = f // (D // 4)
                var c = (f % (D // 4)) * 4
                vs.unsafe_store[alignment=16](r * D + c, v.unsafe_load[width=4, alignment=16]((k0 + r) * D + c))
            barrier()
        for kk in range(0, BK, 4):
            var pv = SIMD[F32, 16]()
            comptime for i in range(4):
                var x = ps.unsafe_load[width=4, alignment=16]((4 * ty + i) * BK + kk)
                comptime for e in range(4):
                    pv[i * 4 + e] = x[e]
            comptime for e in range(4):
                var vv = vs.unsafe_load[width=OC, alignment=16]((kk + e) * D + OC * tx)
                comptime for i in range(4):
                    comptime for c in range(OC):
                        acc[i * OC + c] += pv[i * 4 + e] * vv[c]
    comptime for i in range(4):
        var r = q0 + 4 * ty + i
        var out = acc.slice[OC, offset=i * OC]()
        comptime if NS == 1:
            o.unsafe_store[alignment=16](r * D + OC * tx, out / l[i])
        else:
            part.unsafe_store[alignment=16]((split * T + r) * (D + 4) + 4 + OC * tx, out)
            if tx == 0:
                part[unsafe_offset=(split * T + r) * (D + 4)] = m[i]
                part[unsafe_offset=(split * T + r) * (D + 4) + 1] = l[i]


def combine_kernel[T: Int, D: Int, NS: Int](o: FPtr, part: FPtr, sd: Float32):
    """o[r, ·] = Σ_s e^{(m_s − M)/sd}·acc_s / Σ_s e^{(m_s − M)/sd}·l_s; a thread a (row, 4 columns)."""
    var f = Int(block_idx.x) * NT + Int(thread_idx.x)
    if f >= T * D // 4:
        return
    var r = f // (D // 4)
    var c = (f % (D // 4)) * 4
    var big = min_or_neg_inf[F32]()
    comptime for s in range(NS):
        big = max(big, part[unsafe_offset=(s * T + r) * (D + 4)])
    var num = SIMD[F32, 4](0)
    var den: Float32 = 0
    comptime for s in range(NS):
        var at = (s * T + r) * (D + 4)
        var w = exp((part[unsafe_offset=at] - big) / sd)
        den += w * part[unsafe_offset=at + 1]
        num += w * part.unsafe_load[width=4, alignment=16](at + 4 + c)
    o.unsafe_store[alignment=16](r * D + c, num / den)
