// p4 probe: clear the text while slices from split are still used.
import std;
fn main() {
    var text: u8[>..] = [];
    format(text, "a,b,c");
    let parts = split(text, ',');
    text.clear();
    format(text, "zzzzz");
    print(parts);
}
