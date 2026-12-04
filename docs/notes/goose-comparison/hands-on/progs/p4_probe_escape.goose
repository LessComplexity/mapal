// p4 probe: return slices into a local string from a function.
import std;
fn fields() -> const u8[:][>..] {
    var text: u8[>..] = [];
    format(text, "a,b,c");
    return split(text, ',');
}
fn main() { print(fields()); }
