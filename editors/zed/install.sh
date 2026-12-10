#!/usr/bin/env bash
# Build and install the Mapal extension (Tree-sitter syntax, LSP, formatting, file icon) for Zed.
#
# Usage:
#   editors/zed/install.sh [options]
#
# Options:
#   --build-only          Build grammars/mapal.wasm and extension.wasm without installing
#   --no-settings         Install the extension without editing Zed's settings.json
#   --no-icon-theme       Do not set icon_theme in Zed's settings.json
#   --zed-dir <dir>       Override Zed extensions directory
#   --settings <file>     Override Zed settings.json path
#   --mapal-bin <path>    Pin lsp.mapal.binary.path in Zed settings.json
#   -h, --help            Show this help
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

BUILD_ONLY=0
UPDATE_SETTINGS=1
SET_ICON_THEME=1
ZED_EXT_DIR=""
ZED_SETTINGS=""
MAPAL_BIN_OVERRIDE=""

usage() {
    sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
}

while [ $# -gt 0 ]; do
    case "$1" in
        --build-only)
            BUILD_ONLY=1
            shift
            ;;
        --no-settings)
            UPDATE_SETTINGS=0
            shift
            ;;
        --no-icon-theme)
            SET_ICON_THEME=0
            shift
            ;;
        --zed-dir)
            ZED_EXT_DIR="$2"
            shift 2
            ;;
        --settings)
            ZED_SETTINGS="$2"
            shift 2
            ;;
        --mapal-bin)
            MAPAL_BIN_OVERRIDE="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "error: unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

case "$(uname -s)" in
    Darwin)
        DEFAULT_EXT_DIR="$HOME/Library/Application Support/Zed/extensions"
        DEFAULT_SETTINGS="${XDG_CONFIG_HOME:-$HOME/.config}/zed/settings.json"
        ;;
    *)
        DEFAULT_EXT_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/zed/extensions"
        DEFAULT_SETTINGS="${XDG_CONFIG_HOME:-$HOME/.config}/zed/settings.json"
        ;;
esac

ZED_EXT_DIR="${ZED_EXT_DIR:-$DEFAULT_EXT_DIR}"
ZED_SETTINGS="${ZED_SETTINGS:-$DEFAULT_SETTINGS}"

# ---------------------------------------------------------------------------
# 1. Build grammars/mapal.wasm
# ---------------------------------------------------------------------------
build_grammar() {
    echo "==> Building grammars/mapal.wasm"
    mkdir -p "$SCRIPT_DIR/grammars"
    local out="$SCRIPT_DIR/grammars/mapal.wasm"
    local src="$SCRIPT_DIR/grammar/src"

    if [ ! -f "$src/parser.c" ]; then
        echo "error: $src/parser.c is missing; run \`tree-sitter generate --abi 14\` in editors/zed/grammar" >&2
        exit 1
    fi

    if [ -n "${WASI_SDK_PATH:-}" ] && [ -x "$WASI_SDK_PATH/bin/clang" ]; then
        "$WASI_SDK_PATH/bin/clang" \
            -fPIC -shared -Os \
            -Wl,--export=tree_sitter_mapal \
            -Wl,--max-memory=4294967296 \
            -I "$src" \
            "$src/parser.c" "$src/scanner.c" \
            -o "$out"
    elif command -v clang >/dev/null 2>&1 && command -v wasm-ld >/dev/null 2>&1; then
        local tmp
        tmp="$(mktemp -d)"
        trap 'rm -rf "$tmp"' RETURN
        # parser.h includes <stdlib.h> only for NULL/size_t; parser.c and
        # scanner.c make zero libc calls.
        printf '#include <stddef.h>\n' > "$tmp/stdlib.h"
        clang --target=wasm32-unknown-unknown -fPIC -Os -I "$src" -isystem "$tmp" \
            -c "$src/parser.c" -o "$tmp/parser.o"
        clang --target=wasm32-unknown-unknown -fPIC -Os -I "$src" -isystem "$tmp" \
            -c "$src/scanner.c" -o "$tmp/scanner.o"
        wasm-ld --shared --no-entry --experimental-pic \
            --export=tree_sitter_mapal --allow-undefined \
            "$tmp/parser.o" "$tmp/scanner.o" -o "$out"
    elif command -v tree-sitter >/dev/null 2>&1; then
        (cd "$SCRIPT_DIR/grammar" && tree-sitter build --wasm -o "$out")
    else
        echo "error: cannot build grammars/mapal.wasm." >&2
        echo "Install clang + lld (wasm-ld), set WASI_SDK_PATH, or install tree-sitter-cli." >&2
        exit 1
    fi
    echo "    built $out ($(wc -c < "$out") bytes)"
}

# ---------------------------------------------------------------------------
# 2. Build extension.wasm (wasm32-wasip2 component)
# ---------------------------------------------------------------------------
has_local_wasip2() {
    if command -v rustc >/dev/null 2>&1; then
        local sysroot
        sysroot="$(rustc --print sysroot 2>/dev/null || true)"
        if [ -n "$sysroot" ] && [ -d "$sysroot/lib/rustlib/wasm32-wasip2" ]; then
            return 0
        fi
    fi
    if command -v rustup >/dev/null 2>&1; then
        if rustup target list --installed 2>/dev/null | grep -qx "wasm32-wasip2"; then
            return 0
        fi
    fi
    return 1
}

build_extension_wasm() {
    echo "==> Building extension.wasm (wasm32-wasip2)"
    local out="$SCRIPT_DIR/extension.wasm"

    if has_local_wasip2; then
        (cd "$SCRIPT_DIR" && cargo build --release --target wasm32-wasip2)
        cp "$SCRIPT_DIR/target/wasm32-wasip2/release/mapal_zed.wasm" "$out"
    elif command -v rustup >/dev/null 2>&1; then
        rustup target add wasm32-wasip2
        (cd "$SCRIPT_DIR" && cargo build --release --target wasm32-wasip2)
        cp "$SCRIPT_DIR/target/wasm32-wasip2/release/mapal_zed.wasm" "$out"
    elif command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
        echo "    local wasm32-wasip2 target not found; building in rust:slim container..."
        local tmp_wasm
        tmp_wasm="$(mktemp)"
        trap 'rm -f "$tmp_wasm"' RETURN
        tar -cf - -C "$SCRIPT_DIR" Cargo.toml src | \
            docker run --rm -i rust:slim sh -c '
                set -e
                mkdir -p /work && tar -xf - -C /work
                cd /work
                rustup target add wasm32-wasip2 >&2
                cargo build --release --target wasm32-wasip2 >&2
                cat target/wasm32-wasip2/release/mapal_zed.wasm
            ' > "$tmp_wasm"
        chmod 644 "$tmp_wasm"
        mv "$tmp_wasm" "$out"
    else
        echo "error: cannot build extension.wasm (missing wasm32-wasip2 Rust target)." >&2
        echo "Install rustup (\`rustup target add wasm32-wasip2\`), distro wasm packages" >&2
        echo "(e.g. Arch: \`sudo pacman -S rust-wasm wasm-component-ld\`), or Docker." >&2
        exit 1
    fi
    echo "    built $out ($(wc -c < "$out") bytes)"
}

# ---------------------------------------------------------------------------
# 3. Install into Zed's extensions/installed/mapal
# ---------------------------------------------------------------------------
install_extension() {
    local dest="$ZED_EXT_DIR/installed/mapal"
    echo "==> Installing Mapal extension to $dest"
    rm -rf "$dest"
    mkdir -p "$dest/grammars" "$dest/languages/mapal" "$dest/icon_themes" "$dest/icons"

    cp "$SCRIPT_DIR/extension.wasm" "$dest/extension.wasm"
    cp "$SCRIPT_DIR/grammars/mapal.wasm" "$dest/grammars/mapal.wasm"
    cp "$SCRIPT_DIR/languages/mapal/"* "$dest/languages/mapal/"
    cp "$SCRIPT_DIR/icon_themes/"* "$dest/icon_themes/"
    cp "$SCRIPT_DIR/icons/"* "$dest/icons/"

    # Write packaged extension.toml including [lib], languages, and icon_themes metadata,
    # matching the format Zed expects in extensions/installed/<id>/.
    cat > "$dest/extension.toml" <<'EOF'
id = "mapal"
name = "Mapal"
version = "0.1.0"
schema_version = 1
description = "Mapal language support: Tree-sitter syntax highlighting, outline, formatting, file icon, and mapal lsp."
repository = "https://github.com/LessComplexity/mapal"
authors = ["Mapal contributors"]
themes = []
icon_themes = ["icon_themes/mapal.json"]
languages = ["languages/mapal"]
capabilities = []

[lib]
kind = "Rust"
version = "0.7.0"

[grammars.mapal]
repository = "https://github.com/LessComplexity/mapal"
rev = "HEAD"
path = "editors/zed/grammar"

[language_servers.mapal]
name = "Mapal LSP"
languages = ["Mapal"]

[language_servers.mapal.language_ids]
"Mapal" = "mapal"
EOF

    # Remove index.json so Zed rescans extensions/installed/ on next launch.
    if [ -f "$ZED_EXT_DIR/index.json" ]; then
        rm -f "$ZED_EXT_DIR/index.json"
        echo "    cleared $ZED_EXT_DIR/index.json (Zed will rebuild it on restart)"
    fi
}

# ---------------------------------------------------------------------------
# 4. Configure Zed settings.json (semantic tokens, LSP formatting, icon theme)
# ---------------------------------------------------------------------------
configure_settings() {
    echo "==> Updating Zed settings at $ZED_SETTINGS"
    mkdir -p "$(dirname "$ZED_SETTINGS")"
    python3 - "$ZED_SETTINGS" "$MAPAL_BIN_OVERRIDE" "$SET_ICON_THEME" <<'PY'
import json
import os
import re
import sys

settings_path = sys.argv[1]
mapal_bin = sys.argv[2]
set_icon_theme = sys.argv[3] == "1"

if not os.path.exists(settings_path):
    data = {
        "languages": {
            "Mapal": {
                "formatter": "language_server",
                "semantic_tokens": "combined",
                "tab_size": 4,
            }
        }
    }
    if set_icon_theme:
        data["icon_theme"] = {
            "mode": "system",
            "light": "Mapal Light",
            "dark": "Mapal",
        }
    if mapal_bin:
        data["lsp"] = {"mapal": {"binary": {"path": mapal_bin, "arguments": ["lsp"]}}}
    with open(settings_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    print("    created settings.json with Mapal configuration")
    sys.exit(0)

text = open(settings_path, "r", encoding="utf-8").read()

def strip_jsonc(s: str) -> str:
    # Remove // and /* */ comments outside strings, and trailing commas before } or ].
    out = []
    i = 0
    n = len(s)
    in_str = False
    while i < n:
        c = s[i]
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(s[i + 1])
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
        elif c == '"':
            in_str = True
            out.append(c)
            i += 1
        elif c == "/" and i + 1 < n and s[i + 1] == "/":
            while i < n and s[i] != "\n":
                i += 1
        elif c == "/" and i + 1 < n and s[i + 1] == "*":
            i += 2
            while i + 1 < n and not (s[i] == "*" and s[i + 1] == "/"):
                i += 1
            i += 2
        else:
            out.append(c)
            i += 1
    cleaned = "".join(out)
    cleaned = re.sub(r",(\s*[}\]])", r"\1", cleaned)
    return cleaned

parsed = json.loads(strip_jsonc(text))

def find_matching_brace(s: str, open_idx: int) -> int:
    depth = 0
    i = open_idx
    n = len(s)
    in_str = False
    while i < n:
        c = s[i]
        if in_str:
            if c == "\\" and i + 1 < n:
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
        elif c == '"':
            in_str = True
            i += 1
        elif c == "/" and i + 1 < n and s[i + 1] == "/":
            while i < n and s[i] != "\n":
                i += 1
        elif c == "/" and i + 1 < n and s[i + 1] == "*":
            i += 2
            while i + 1 < n and not (s[i] == "*" and s[i + 1] == "/"):
                i += 1
            i += 2
        elif c == "{":
            depth += 1
            i += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
            i += 1
        else:
            i += 1
    raise ValueError("unmatched brace in settings.json")

def find_key_object(s: str, root_open: int, root_close: int, key: str):
    """Find a direct child object `{...}` for `key` inside s[root_open:root_close]."""
    depth = 0
    i = root_open + 1
    in_str = False
    while i < root_close:
        c = s[i]
        if in_str:
            if c == "\\" and i + 1 < root_close:
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
        elif c == "/" and i + 1 < root_close and s[i + 1] == "/":
            while i < root_close and s[i] != "\n":
                i += 1
        elif c == "/" and i + 1 < root_close and s[i + 1] == "*":
            i += 2
            while i + 1 < root_close and not (s[i] == "*" and s[i + 1] == "/"):
                i += 1
            i += 2
        elif c == "{":
            depth += 1
            i += 1
        elif c == "}":
            depth -= 1
            i += 1
        elif c == '"' and depth == 0:
            end = i + 1
            while end < root_close:
                if s[end] == "\\":
                    end += 2
                    continue
                if s[end] == '"':
                    break
                end += 1
            k = s[i + 1 : end]
            j = end + 1
            while j < root_close and s[j] in " \t\r\n":
                j += 1
            if j < root_close and s[j] == ":" and k == key:
                j += 1
                while j < root_close and s[j] in " \t\r\n":
                    j += 1
                if j < root_close and s[j] == "{":
                    return (j, find_matching_brace(s, j))
            i = end + 1
        else:
            i += 1
    return None

def insert_into_object(s: str, obj_open: int, obj_close: int, entry: str) -> str:
    # Find last non-whitespace character before obj_close
    j = obj_close - 1
    while j > obj_open and s[j] in " \t\r\n":
        j -= 1
    needs_comma = (j > obj_open) and (s[j] != ",")
    prefix = s[: j + 1] + ("," if needs_comma else "") + "\n"
    suffix = s[j + 1 :]
    if not suffix.startswith("\n"):
        entry = entry + "\n"
    return prefix + entry + suffix

changed = False
root_open = text.find("{")
root_close = find_matching_brace(text, root_open)

# Ensure languages.Mapal exists
langs = parsed.get("languages")
if not isinstance(langs, dict) or "Mapal" not in langs:
    lang_obj = find_key_object(text, root_open, root_close, "languages")
    mapal_block = (
        '    "Mapal": {\n'
        '      "formatter": "language_server",\n'
        '      "semantic_tokens": "combined",\n'
        '      "tab_size": 4\n'
        '    }'
    )
    if lang_obj is not None:
        text = insert_into_object(text, lang_obj[0], lang_obj[1], mapal_block)
    else:
        entry = '  "languages": {\n' + mapal_block + '\n  }'
        text = insert_into_object(text, root_open, root_close, entry)
    changed = True
    root_open = text.find("{")
    root_close = find_matching_brace(text, root_open)

# Set icon_theme only if the user has not already configured one.
if set_icon_theme and "icon_theme" not in parsed:
    icon_entry = (
        '  "icon_theme": {\n'
        '    "mode": "system",\n'
        '    "light": "Mapal Light",\n'
        '    "dark": "Mapal"\n'
        '  }'
    )
    text = insert_into_object(text, root_open, root_close, icon_entry)
    changed = True
    root_open = text.find("{")
    root_close = find_matching_brace(text, root_open)

# Optionally set lsp.mapal.binary.path when --mapal-bin is supplied
if mapal_bin:
    lsp = parsed.get("lsp")
    if not isinstance(lsp, dict) or "mapal" not in lsp:
        lsp_obj = find_key_object(text, root_open, root_close, "lsp")
        bin_json = json.dumps(mapal_bin)
        mapal_lsp_block = (
            '    "mapal": {\n'
            '      "binary": {\n'
            f'        "path": {bin_json},\n'
            '        "arguments": ["lsp"]\n'
            '      }\n'
            '    }'
        )
        if lsp_obj is not None:
            text = insert_into_object(text, lsp_obj[0], lsp_obj[1], mapal_lsp_block)
        else:
            entry = '  "lsp": {\n' + mapal_lsp_block + '\n  }'
            text = insert_into_object(text, root_open, root_close, entry)
        changed = True

# Sanity-check resulting JSONC parses cleanly before writing.
json.loads(strip_jsonc(text))

if changed:
    with open(settings_path, "w", encoding="utf-8") as f:
        f.write(text)
    print("    updated settings.json (preserved comments)")
else:
    print("    Mapal already configured in settings.json; no changes needed")
PY
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
build_grammar
build_extension_wasm

if [ "$BUILD_ONLY" -eq 1 ]; then
    echo "Done (--build-only)."
    exit 0
fi

install_extension

if [ "$UPDATE_SETTINGS" -eq 1 ]; then
    configure_settings
fi

echo
if [ -n "$MAPAL_BIN_OVERRIDE" ]; then
    echo "Using mapal binary: $MAPAL_BIN_OVERRIDE"
elif command -v mapal >/dev/null 2>&1; then
    echo "Found mapal on PATH: $(command -v mapal)"
else
    echo "NOTE: \`mapal\` is not on PATH yet. Install it so the language server and formatter work:"
    echo "  cargo install --path \"$REPO_ROOT/crates/mapal-cli\" --locked"
    echo "Or pin your build in Zed settings under lsp.mapal.binary.path."
fi

echo
echo "Mapal Zed extension installed. Restart Zed to load it."
