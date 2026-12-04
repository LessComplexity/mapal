// p1: an f32 array, an elementwise map, and a sum.
import std;

let N = 1000000;

// The kernels as functions of their own, so their C can be read.
fn scale_add(dst: f32[:], src: f32[:], a: f32, b: f32) {
    for i in src.len { dst[i] = src[i] * a + b; }
}

fn total(xs: f32[:]) -> f32 {
    var s: f32 = 0.0;
    for x in xs { s += x; }
    s
}

fn main() {
    var xs: f32[>..] = [];
    for i in N { xs.push((i % 1000) * 0.001); }

    // the library map: builds the result directly in ys
    let ys = xs.map() { it * 2.0 + 1.0 };
    print("map: ", ys.len, " sum(ys) = ", sum(ys), " total(ys) = ", total(ys));

    // the hand-written kernel into a second array
    var zs: f32[>..] = [];
    for i in N { zs.push(0.0); }
    scale_add(zs, xs, 2.0, 1.0);
    print("kernel: total(zs) = ", total(zs));
}
