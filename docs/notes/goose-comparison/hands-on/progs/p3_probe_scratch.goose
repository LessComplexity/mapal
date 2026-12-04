// p3 probe B: a recursive function that keeps a growable local across its recursive call.
recursive fn paths(depth: i64) -> i64 {
    var seen: i64[>..] = [];
    seen.push(depth);
    if depth == 0 { return seen.len; }
    let below = paths(depth - 1);
    seen.push(below);
    seen.len + below
}

fn main() { print(paths(10)); }
