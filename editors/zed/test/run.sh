#!/usr/bin/env bash
# Validate the Zed Mapal extension:
#   1. Manifest, language config, icon theme, and semantic_token_rules.json schema & LSP parity
#   2. highlights.scm builtin / primitive / keyword lists match the compiler's lists
#   3. Tree-sitter grammar parses editors/test/fixture.mapal, valid examples/*.mapal,
#      and crates/mapal-lsp/tests/programs/*.mapal with zero errors; all .scm queries compile
#   4. grammars/mapal.wasm compiles and exports tree_sitter_mapal with dylink.0 & zero libc imports
#   5. `mapal lsp` responds to initialize, formatting, and semanticTokens/full
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ZED_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$ZED_DIR/../.." && pwd)"

echo "1. Checking extension.toml, config.toml, icon theme, semantic_token_rules.json, and highlights.scm lists"
python3 - "$ZED_DIR" "$REPO_ROOT" <<'PY'
import json
import os
import re
import sys
import tomllib
import xml.etree.ElementTree as ET

zed_dir = sys.argv[1]
repo_root = sys.argv[2]

ext = tomllib.load(open(os.path.join(zed_dir, "extension.toml"), "rb"))
assert ext["id"] == "mapal", ext
assert "mapal" in ext["grammars"], ext
assert "mapal" in ext["language_servers"], ext
assert "Mapal" in ext["language_servers"]["mapal"]["languages"], ext
assert ext["language_servers"]["mapal"]["language_ids"]["Mapal"] == "mapal", ext

cfg = tomllib.load(open(os.path.join(zed_dir, "languages/mapal/config.toml"), "rb"))
assert cfg["name"] == "Mapal", cfg
assert cfg["grammar"] == "mapal", cfg
assert "mapal" in cfg["path_suffixes"], cfg
assert cfg["tab_size"] == 4, cfg
assert cfg["hard_tabs"] is False, cfg

# Check icon theme JSON and SVG asset
icon_theme_path = os.path.join(zed_dir, "icon_themes/mapal.json")
icon_theme = json.load(open(icon_theme_path, encoding="utf-8"))
assert icon_theme["$schema"] == "https://zed.dev/schema/icon_themes/v0.3.0.json", icon_theme
assert icon_theme["name"] == "Mapal", icon_theme
themes = icon_theme["themes"]
appearances = {t["appearance"]: t for t in themes}
assert "dark" in appearances and "light" in appearances, themes
for t in themes:
    assert t["file_suffixes"].get("mapal") == "mapal", t
    rel = t["file_icons"]["mapal"]["path"]
    svg_path = os.path.normpath(os.path.join(zed_dir, rel))
    assert os.path.isfile(svg_path), f"missing icon SVG: {svg_path}"
    root = ET.parse(svg_path).getroot()
    assert root.tag.endswith("svg"), root.tag
canonical_svg = open(os.path.join(repo_root, "assets/logo-icon.svg"), encoding="utf-8").read()
zed_svg = open(os.path.join(zed_dir, "icons/mapal.svg"), encoding="utf-8").read()
assert zed_svg == canonical_svg, "editors/zed/icons/mapal.svg drifted from assets/logo-icon.svg"

# Check every LSP token in editors/test/classes.tsv has a rule in semantic_token_rules.json
rules = json.load(open(os.path.join(zed_dir, "languages/mapal/semantic_token_rules.json"), encoding="utf-8"))
rule_keys = set()
for r in rules:
    tt = r["token_type"]
    mods = tuple(sorted(r.get("token_modifiers", [])))
    assert len(r.get("style", [])) >= 1, r
    rule_keys.add((tt, mods))

classes_path = os.path.join(repo_root, "editors/test/classes.tsv")
for line in open(classes_path, encoding="utf-8"):
    line = line.strip()
    if not line or line.startswith("#") or line.startswith("class\t"):
        continue
    cls, _vim, _tm, lsp = line.split("\t")
    if lsp == "-":
        continue
    if "." in lsp:
        tt, mod = lsp.split(".", 1)
        key = (tt, (mod,))
    else:
        tt, key = lsp, (lsp, ())
    assert key in rule_keys, f"missing semantic_token_rules.json entry for {cls} ({lsp})"

# Check builtin and primitive lists in highlights.scm match the TextMate grammar
# (which crates/mapal-lsp/tests/highlight.rs verifies against the compiler's own lists).
tm = json.load(open(os.path.join(repo_root, "editors/vscode/syntaxes/mapal.tmLanguage.json"), encoding="utf-8"))
def tm_words(scope):
    for p in tm["repository"]["keywords"]["patterns"]:
        if p["name"] == scope:
            m = p["match"]
            inner = m.removeprefix("\\b(").removesuffix(")\\b")
            return sorted(inner.split("|"))
    raise AssertionError(scope)

hl = open(os.path.join(zed_dir, "languages/mapal/highlights.scm"), encoding="utf-8").read()
def scm_any_of(capture):
    m = re.search(
        r'\(\(identifier\)\s+@' + re.escape(capture) + r'\s+\(#any-of\?\s+@' + re.escape(capture) + r'([^)]+)\)\)',
        hl,
        re.S,
    )
    assert m, f"missing #any-of? for @{capture} in highlights.scm"
    return sorted(re.findall(r'"([^"]+)"', m.group(1)))

assert scm_any_of("function.builtin") == tm_words("support.function.builtin.mapal"), (
    scm_any_of("function.builtin"),
    tm_words("support.function.builtin.mapal"),
)
assert scm_any_of("type.builtin") == tm_words("support.type.primitive.mapal"), (
    scm_any_of("type.builtin"),
    tm_words("support.type.primitive.mapal"),
)

# Check keywords (literals + #any-of?) match TextMate keyword.control.mapal
lit_kw_m = re.search(r'\[\s*("fn"[^\]]+)\]\s*@keyword', hl, re.S)
assert lit_kw_m, "missing keyword literal array in highlights.scm"
scm_keywords = sorted(set(re.findall(r'"([^"]+)"', lit_kw_m.group(1))) | set(scm_any_of("keyword")))
assert scm_keywords == tm_words("keyword.control.mapal"), (
    scm_keywords,
    tm_words("keyword.control.mapal"),
)
print("   OK: manifests, icon theme, semantic_token_rules.json, and highlights.scm lists match")
PY

echo "2. Checking Tree-sitter grammar and queries"
TS_CMD=()
if command -v tree-sitter >/dev/null 2>&1; then
    TS_CMD=(tree-sitter)
elif command -v bunx >/dev/null 2>&1; then
    TS_CMD=(bunx tree-sitter-cli)
fi

if [ ${#TS_CMD[@]} -gt 0 ]; then
    FILES=("$REPO_ROOT/editors/test/fixture.mapal")
    for f in "$REPO_ROOT"/examples/*.mapal "$REPO_ROOT"/crates/mapal-lsp/tests/programs/*.mapal; do
        [ -f "$f" ] || continue
        case "$(basename "$f")" in
            vector.mapal) continue ;; # aspirational out-of-Core sketch
        esac
        FILES+=("$f")
    done
    (cd "$ZED_DIR/grammar" && "${TS_CMD[@]}" parse -q "${FILES[@]}")
    for q in "$ZED_DIR"/languages/mapal/*.scm; do
        (cd "$ZED_DIR/grammar" && "${TS_CMD[@]}" query "$q" "$REPO_ROOT/editors/test/fixture.mapal" >/dev/null)
    done
    echo "   OK: parsed ${#FILES[@]} Mapal files with zero errors and validated all .scm queries"
else
    echo "   SKIP: neither tree-sitter nor bunx found on PATH"
fi

echo "3. Checking Tree-sitter WASM grammar module"
if [ -f "$ZED_DIR/grammars/mapal.wasm" ] && command -v node >/dev/null 2>&1; then
    node -e '
const fs = require("fs");
const buf = fs.readFileSync(process.argv[1]);
const mod = new WebAssembly.Module(buf);
const imports = WebAssembly.Module.imports(mod);
const exports = WebAssembly.Module.exports(mod).map((e) => e.name);
const dylink = WebAssembly.Module.customSections(mod, "dylink.0");
if (!exports.includes("tree_sitter_mapal")) throw new Error("missing tree_sitter_mapal export");
if (dylink.length < 1) throw new Error("missing dylink.0 custom section");
const badImports = imports.filter((i) => i.kind === "function");
if (badImports.length > 0) throw new Error("unexpected function imports: " + JSON.stringify(badImports));
console.log("   OK: grammars/mapal.wasm valid (dylink.0, exports tree_sitter_mapal, 0 libc imports)");
' "$ZED_DIR/grammars/mapal.wasm"
else
    echo "   SKIP: grammars/mapal.wasm not built yet (or node missing)"
fi

echo "4. Checking mapal lsp initialize + formatting + semanticTokens"
MAPAL_BIN="${MAPAL_BIN:-}"
if [ -z "$MAPAL_BIN" ]; then
    for cand in "$REPO_ROOT/target/release/mapal" "$REPO_ROOT/target/debug/mapal" "$(command -v mapal 2>/dev/null || true)"; do
        if [ -n "$cand" ] && [ -x "$cand" ]; then
            MAPAL_BIN="$cand"
            break
        fi
    done
fi
if [ -n "$MAPAL_BIN" ]; then
    python3 - "$MAPAL_BIN" "$REPO_ROOT/editors/test/fixture.mapal" <<'PY'
import json
import subprocess
import sys

mapal_bin, fixture_path = sys.argv[1], sys.argv[2]
fixture_text = open(fixture_path, encoding="utf-8").read()
uri = "file://" + fixture_path

proc = subprocess.Popen(
    [mapal_bin, "lsp"],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
)

def send(msg):
    body = json.dumps(msg).encode("utf-8")
    proc.stdin.write(f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body)
    proc.stdin.flush()

def recv():
    headers = {}
    while True:
        line = proc.stdout.readline()
        if not line:
            raise EOFError("LSP exited unexpectedly")
        line = line.decode("ascii")
        if line == "\r\n":
            break
        k, v = line.split(":", 1)
        headers[k.strip().lower()] = v.strip()
    n = int(headers["content-length"])
    return json.loads(proc.stdout.read(n).decode("utf-8"))

def wait_response(req_id):
    while True:
        m = recv()
        if m.get("id") == req_id:
            return m

send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"capabilities": {}}})
init = wait_response(1)["result"]
caps = init["capabilities"]
assert caps.get("documentFormattingProvider") is True, caps
assert "semanticTokensProvider" in caps, caps

send({"jsonrpc": "2.0", "method": "initialized", "params": {}})
send({
    "jsonrpc": "2.0",
    "method": "textDocument/didOpen",
    "params": {
        "textDocument": {
            "uri": uri,
            "languageId": "mapal",
            "version": 1,
            "text": "fn main(){1->x;}\n",
        }
    },
})

send({
    "jsonrpc": "2.0",
    "id": 2,
    "method": "textDocument/formatting",
    "params": {
        "textDocument": {"uri": uri},
        "options": {"tabSize": 4, "insertSpaces": True},
    },
})
edits = wait_response(2)["result"]
assert edits and edits[0]["newText"] == "fn main() {\n    1 -> x;\n}\n", edits

send({
    "jsonrpc": "2.0",
    "method": "textDocument/didChange",
    "params": {
        "textDocument": {"uri": uri, "version": 2},
        "contentChanges": [{"text": fixture_text}],
    },
})
send({
    "jsonrpc": "2.0",
    "id": 3,
    "method": "textDocument/semanticTokens/full",
    "params": {"textDocument": {"uri": uri}},
})
sem = wait_response(3)["result"]
assert sem and len(sem.get("data", [])) > 0, sem

send({"jsonrpc": "2.0", "id": 4, "method": "shutdown", "params": None})
wait_response(4)
send({"jsonrpc": "2.0", "method": "exit", "params": None})
proc.wait(timeout=5)
print(f"   OK: {mapal_bin} lsp verified (formatting + {len(sem['data']) // 5} semantic tokens)")
PY
else
    echo "   SKIP: mapal binary not found (build with \`cargo build -p mapal-cli\`)"
fi
