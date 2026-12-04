// p4 probe: grow the text while slices from split are alive, then read them.
import std;
fn main() {
    var text: u8[>..] = [];
    format(text, "a,b,c");
    let parts = split(text, ',');
    for i in 100000 { text.push('x'); }
    print(parts, " ", text.len);
}
