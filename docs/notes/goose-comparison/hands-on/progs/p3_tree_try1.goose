// p3, first try: a binary search tree written the way C or Rust code would be,
// each node owning its children through a recursive insert.
import rng;

struct Node { key: i64, left: Node&<u32>?, right: Node&<u32>? }

recursive fn insert(pool: Node[>..]&, n: Node&, key: i64) {
    if key < n.key {
        let l = n.left;
        if l { insert(pool, l, key); } else { n.left .= pool.push(Node { key: key }); }
    } else {
        let r = n.right;
        if r { insert(pool, r, key); } else { n.right .= pool.push(Node { key: key }); }
    }
}

recursive fn height(n: Node&) -> i64 {
    var hl = 0;
    var hr = 0;
    let l = n.left;
    if l { hl = height(l); }
    let r = n.right;
    if r { hr = height(r); }
    1 + (if hl > hr { hl } else { hr })
}

// in-order walk collecting keys into an output array
recursive fn collect(n: Node&, out: i64[>..]&) {
    let l = n.left;
    if l { collect(l, out); }
    out.push(n.key);
    let r = n.right;
    if r { collect(r, out); }
}

fn main() {
    var pool: Node[>..] = [];
    let root .= pool.push(Node { key: 500000 });
    var r: u64 = 7;
    for i in 100000 {
        r = xs_next(r);
        insert(pool, root, xs_mod(r, 1000000) as i64);
    }
    var keys: i64[>..] = [];
    collect(root, keys);
    var sorted = true;
    for i in 1..keys.len { if keys[i - 1] > keys[i] { sorted = false; } }
    var s = 0;
    for k in keys { s += k; }
    print(pool.len, " nodes, height ", height(root), ", sorted ", sorted, ", sum ", s);
}
