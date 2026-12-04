// p3 probe A: an n-ary tree whose nodes hold a growable list of children.
struct Node { val: i64, kids: Node&<u32>[>..] }

fn main() {
    var pool: Node[>..] = [];
    let root .= pool.push(Node { val: 1, kids: [] });
    for i in 3 {
        let k .= pool.push(Node { val: i, kids: [] });
        root.kids.push(k);
    }
    print(root.kids.len);
}
