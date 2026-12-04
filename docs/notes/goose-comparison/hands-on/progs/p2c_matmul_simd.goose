// p2c (p2b with matmul_assert marked simd): the p2 kernel with n known only at run time (first argument, default 512),
// called from two places so it stays a function of its own.
import std;
import os;

fn matmul(c: f32[:], a: f32[:], b: f32[:], n: i64) {
    for i in n {
        for k in n {
            let aik = a[i * n + k];
            for j in n {
                c[i * n + j] += aik * b[k * n + j];
            }
        }
    }
}

// the same kernel, with the lengths stated up front
simd fn matmul_assert(c: f32[:], a: f32[:], b: f32[:], n: i64) {
    assert(a.len == n * n && b.len == n * n && c.len == n * n);
    for i in n {
        for k in n {
            let aik = a[i * n + k];
            for j in n {
                c[i * n + j] += aik * b[k * n + j];
            }
        }
    }
}

fn sum32(xs: f32[:]) -> f64 {
    var s: f64 = 0.0;
    for x in xs { s += x; }
    s
}

fn main() {
    var n = 512;
    if arg_count() > 1 {
        var t: u8[>..] = [];
        arg(1, t);
        let v, ok = parse_int(t);
        if ok { n = v; }
    }
    var a: f32[>..] = [];
    var b: f32[>..] = [];
    var c: f32[>..] = [];
    var d: f32[>..] = [];
    for i in n * n {
        a.push((i % 7) * 0.5);
        b.push((i % 5) * 0.25);
        c.push(0.0);
        d.push(0.0);
    }
    matmul(c, a, b, n);
    matmul(d, b, a, n);
    matmul_assert(c, a, b, n);
    matmul_assert(d, b, a, n);
    print(sum32(c), " ", sum32(d), " ", c[0], " ", d[n * n - 1]);
}
