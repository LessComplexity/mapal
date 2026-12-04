// p3 probe A, fixed: children in an inline list of up to 8 relative links.
struct Node { val: i64, kids: Node&<u32>[..8] }

recursive fn sum(n: Node&) -> i64 {
    var t = n.val;
    for k in n.kids { t += sum(k); }
    t
}

fn main() {
    var pool: Node[>..] = [];
    let root .= pool.push(Node { val: 1, kids: [] });
    for i in 3 {
        let k .= pool.push(Node { val: 10 + i, kids: [] });
        root.kids.push(k);
        for j in 2 {
            k.kids.push(pool.push(Node { val: 100 * (i + 1) + j, kids: [] }));
        }
    }
    print(root.kids.len, " children, ", pool.len, " nodes, sum ", sum(root));
}
