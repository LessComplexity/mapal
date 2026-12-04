// p2: a 512x512 f32 matrix multiply, c = a * b, row-major, i-k-j order.
let N = 512;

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

fn main() {
    var a: f32[>..] = [];
    var b: f32[>..] = [];
    var c: f32[>..] = [];
    for i in N * N {
        a.push((i % 7) * 0.5);
        b.push((i % 5) * 0.25);
        c.push(0.0);
    }
    matmul(c, a, b, N);
    var s: f64 = 0.0;
    for x in c { s += x; }
    print(s, " ", c[0], " ", c[N * N - 1]);
}
