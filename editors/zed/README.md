# Mapal — Zed support

The Mapal language server (go to definition, references, hover, rename, completion, diagnostics,
semantic highlighting, formatting), Tree-sitter syntax highlighting, the **actual Mapal logo** on
`.mapal` files, outline, bracket matching, indentation, and comment toggling for `.mapal` files.

```text
extension.toml                          extension manifest, grammar and LSP registration
Cargo.toml                              standalone Rust crate (zed_extension_api 0.7.0)
src/lib.rs                              starts `mapal lsp` (honors lsp.mapal.binary settings)
grammar/                                Tree-sitter grammar for Mapal (grammar.js + parser.c + scanner.c)
languages/mapal/
  config.toml                           language metadata, .mapal suffix, // comments, 4-space tabs, brackets
  highlights.scm                        Tree-sitter syntax highlighting aligned with editors/test/classes.tsv
  brackets.scm                          bracket matching: (), [], {}, <>
  indents.scm                           auto-indentation for blocks, arrays, tuples, parameters
  outline.scm                           symbol outline for functions, types, and fields
  overrides.scm                         comment and string scope overrides
  semantic_token_rules.json             maps `mapal lsp` semantic tokens to Zed syntax captures
icon_themes/mapal.json                  Mapal icon theme (maps .mapal to icons/mapal.svg; inherits Zed Default)
icons/mapal.svg                         the mark, square variant (identical to assets/logo-icon.svg)
install.sh                              builds extension.wasm + grammars/mapal.wasm, installs into Zed, updates settings
test/run.sh                             checks manifests, icon theme, grammar, queries, WASM ABI, and `mapal lsp`
```

## Quick install

1. Install the `mapal` CLI on your `PATH` (provides both `mapal lsp` and `mapal fmt`):

```sh
cargo install --path crates/mapal-cli --locked
```

(Or build `cargo build --release -p mapal-cli` and copy `target/release/mapal` onto your `PATH`,
or pass `--mapal-bin /path/to/mapal` below.)

2. Build and install the Zed extension:

```sh
editors/zed/install.sh
```

3. **Restart Zed** so it picks up the newly installed extension and refreshes `extensions/index.json`.

### What `install.sh` does

- Compiles `grammar/src/parser.c` + `grammar/src/scanner.c` into `grammars/mapal.wasm` (using
  `WASI_SDK_PATH` if set, else system `clang` + `wasm-ld`, else `tree-sitter build --wasm`).
- Compiles `src/lib.rs` into `extension.wasm` targeting `wasm32-wasip2` (using your local
  `wasm32-wasip2` Rust target / `rustup` if present, or falling back to a `rust:slim` Docker
  container when no local `wasm32-wasip2` toolchain is installed).
- Installs the packaged extension (including `icon_themes/mapal.json` and `icons/mapal.svg`) into
  Zed's extensions directory:
  - Linux: `${XDG_DATA_HOME:-~/.local/share}/zed/extensions/installed/mapal`
  - macOS: `~/Library/Application Support/Zed/extensions/installed/mapal`
  and clears `extensions/index.json` so Zed rescans `installed/` on next startup.
- Adds `"Mapal"` to `~/.config/zed/settings.json` (preserving comments) to enable LSP formatting
  and combined Tree-sitter + LSP semantic highlighting, and selects the `"Mapal"` / `"Mapal Light"`
  icon theme if you have not already configured a custom `icon_theme`. Pass `--no-icon-theme` to
  leave `icon_theme` untouched, or `--no-settings` to skip editing `settings.json` altogether.

## Alternative: Install Dev Extension inside Zed

If you use `rustup` (so Zed can install `wasm32-wasip2` automatically) and allow Zed to download
`wasi-sdk` (or set `WASI_SDK_PATH`), you can also load `editors/zed` directly from Zed's UI:

1. Point `[grammars.mapal].repository` in `editors/zed/extension.toml` to a local `file://` URL if
   testing uncommitted grammar changes.
2. Open the command palette and run **`zed: install dev extension`**.
3. Select the `editors/zed` directory.

## File icon

Unlike VS Code (`contributes.languages[].icon`), Zed has no per-language icon field — file icons
always come from the single active **Icon Theme**, and Zed does not layer icons from multiple icon
themes.

`icon_themes/mapal.json` defines `Mapal` (dark) and `Mapal Light` (light) with only the `.mapal`
mapping (`icons/mapal.svg`). Zed merges those mappings on top of `Zed (Default)` and falls back to
`Zed (Default)` for every other file type, folder, and chevron, so `.mapal` files display the Mapal
mark while the rest of your project tree keeps Zed's default icons.

- If you have not configured an `icon_theme` in `~/.config/zed/settings.json`, `install.sh` adds:

  ```json
  {
    "icon_theme": {
      "mode": "system",
      "light": "Mapal Light",
      "dark": "Mapal"
    }
  }
  ```

- If you already use a third-party icon theme (for example Catppuccin or Material Icons),
  `install.sh` leaves your `icon_theme` unchanged — selecting `Mapal` would replace that theme.
  You can switch at any time via **`icon theme selector: toggle`** in the command palette.
- Note: if this extension is ever published to Zed's public extension registry, Zed requires icon
  themes to be split into a separate `-icon-theme` extension; local and dev installs load both
  from `editors/zed`.

## Language server

The extension runs `mapal lsp` — the compiler's own front end behind the Language Server Protocol
(crate [`mapal-lsp`](../../crates/mapal-lsp/)). Which `mapal` executable runs, in order:

1. `lsp.mapal.binary.path` in Zed `settings.json`, if set;
2. `mapal` on `PATH` (`worktree.which("mapal")`).

| Feature | What it does in Mapal |
| --- | --- |
| Go to Definition | functions, types, fields, top-level values, locals, parameters, size params |
| Go to Type Definition | the `type` of a value |
| Find All References | every use, the definition included; highlights occurrences under the cursor |
| Hover | signature / type, doc comment above it, builtin and primitive docs |
| Rename Symbol | all occurrences; refuses keywords and builtin names |
| Outline / Breadcrumbs | functions, types (with fields), top-level values |
| Completion | names in scope, builtins, keywords; `value.` lists fields |
| Diagnostics | the compiler's parse, lower, and check diagnostics |
| Format Document | the same formatter as `mapal fmt` |
| Semantic highlighting | calls vs bindings, parameters, fields, top-level values, sizes |

To point Zed at a specific build (for example, `target/release/mapal` while hacking on the
compiler), add to `~/.config/zed/settings.json` (or `.zed/settings.json` in a project):

```json
{
  "lsp": {
    "mapal": {
      "binary": {
        "path": "/path/to/mapal/target/release/mapal",
        "arguments": ["lsp"]
      }
    }
  }
}
```

## Formatting & Semantic Highlighting

Zed defaults `semantic_tokens` to `"off"` and `formatter` to `"auto"`. To layer `mapal lsp`'s
semantic tokens over Tree-sitter highlighting (matching Neovim and VS Code) and format through
`mapal lsp` (the same `mapal-syntax` formatter as `mapal fmt`), `install.sh` adds:

```json
{
  "languages": {
    "Mapal": {
      "formatter": "language_server",
      "semantic_tokens": "combined",
      "tab_size": 4
    }
  }
}
```

If you prefer formatting directly via the CLI (for example, without running the language server),
configure an external formatter instead:

```json
{
  "languages": {
    "Mapal": {
      "formatter": {
        "external": {
          "command": "mapal",
          "arguments": ["fmt", "-"]
        }
      }
    }
  }
}
```

Invalid syntax leaves the document unchanged without corrupting the buffer.

## Checking it works

1. Open any `.mapal` file (for example, `examples/softmax.mapal` or `editors/test/fixture.mapal`).
2. The language indicator in the bottom-right status bar should read **Mapal**, and `.mapal` files
   in the project panel and tab bar should display the teal Mapal mark (when the `Mapal` /
   `Mapal Light` icon theme is active).
3. Open **Language Server Logs** (`dev: open language server logs`) and select **mapal** to confirm
   `mapal lsp` started cleanly.
4. Run **Editor: Format** (`editor: format`) on an unformatted `.mapal` snippet to confirm four-space
   Mapal formatting.
5. Check `zed: open log` if the extension fails to load.

## Iterating on the grammar or extension

After editing `grammar/grammar.js`, regenerate `grammar/src/parser.c` (ABI 14 for broad Zed
compatibility) and reinstall:

```sh
(cd editors/zed/grammar && tree-sitter generate --abi 14)   # or: bunx tree-sitter-cli generate --abi 14
editors/zed/install.sh
```

Then restart Zed.

## Tests

```sh
editors/zed/test/run.sh
```

- Verifies `extension.toml`, `languages/mapal/config.toml`, `icon_themes/mapal.json` +
  `icons/mapal.svg`, `semantic_token_rules.json` (every LSP token in `editors/test/classes.tsv`
  is mapped), and that `highlights.scm`'s builtin, primitive, and keyword lists match the
  language's own lists.
- Parses `editors/test/fixture.mapal`, every valid `examples/*.mapal`, and
  `crates/mapal-lsp/tests/programs/*.mapal` with zero errors, and validates all `.scm` query files.
- Checks `grammars/mapal.wasm` exports `tree_sitter_mapal`, contains `dylink.0`, and imports zero
  libc functions.
- Exercises `mapal lsp` (`initialize`, `textDocument/formatting`, and
  `textDocument/semanticTokens/full`).
