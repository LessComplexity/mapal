// p4: build a CSV text, split it into lines and fields, parse, aggregate, rebuild.
import std;

let ROWS = 100000;

fn main() {
    // build: "name<i>,<i*7 % 1000>,<city>\n" per row
    let cities = ["paris", "oslo", "lima", "kyiv"];
    var text: u8[>..] = [];
    for i in ROWS {
        format(text, "name", i, ",", i * 7 % 1000, ",", cities[i % 4], "\n");
    }
    print("built ", text.len, " bytes");

    // split into lines, then each line into fields
    let lines = split(text, '\n');
    var total = 0;
    var bad = 0;
    var paris = 0;
    for line in lines {
        if line.len == 0 { continue; }
        let f = split(line, ',');
        let v, ok = parse_int(f[1]);
        if !ok { bad++; continue; }
        total += v;
        if f[2] == "paris" { paris++; }
    }
    print(lines.len, " lines, total ", total, ", paris ", paris, ", bad ", bad);

    // words, join, replace
    let ws = words("  the quick  brown\tfox  ");
    var joined: u8[>..] = [];
    join(joined, ws, "-");
    var shouted: u8[>..] = [];
    format_replaced(shouted, joined, "quick", "QUICK");
    print(ws.len, " words: ", joined, " / ", shouted);

    // a list of owned strings: keep every 10000th name
    var names: u8[][>..] = [];
    for line in lines {
        let name, rest, found = split_once(line, ',');
        if found && name.len > 0 && name[name.len - 1] == '0' && names.len < 5 { names.push(name); }
    }
    print(names);
}
