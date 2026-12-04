// p4 probe: an array of variable-size strings, indexed.
fn main() {
    var names: u8[][>..] = [];
    names.push("ada");
    names.push("grace");
    print(names[1], " ", names.len);
}
