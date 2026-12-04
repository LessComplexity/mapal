// p3 probe C: a function that builds a tree in a local pool and returns a reference to its root.
struct Node { key: i64, left: Node&<u32>?, right: Node&<u32>? }

fn build() -> Node& {
    var pool: Node[>..] = [];
    let l .= pool.push(Node { key: 1 });
    let r .= pool.push(Node { key: 3 });
    return pool.push(Node { key: 2, left: l, right: r });
}

fn main() { let root = build(); print(root.key); }
