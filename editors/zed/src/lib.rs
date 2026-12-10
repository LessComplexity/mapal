use zed_extension_api::{self as zed, settings::LspSettings, LanguageServerId, Result};

struct MapalExtension;

impl zed::Extension for MapalExtension {
    fn new() -> Self {
        Self
    }

    fn language_server_command(
        &mut self,
        language_server_id: &LanguageServerId,
        worktree: &zed::Worktree,
    ) -> Result<zed::Command> {
        let binary_settings = LspSettings::for_worktree(language_server_id.as_ref(), worktree)
            .ok()
            .and_then(|lsp_settings| lsp_settings.binary);

        let args = binary_settings
            .as_ref()
            .and_then(|binary| binary.arguments.clone())
            .unwrap_or_else(|| vec!["lsp".to_string()]);

        let env = binary_settings
            .as_ref()
            .and_then(|binary| binary.env.clone())
            .map(|env| env.into_iter().collect())
            .unwrap_or_else(|| worktree.shell_env());

        if let Some(path) = binary_settings.and_then(|binary| binary.path) {
            return Ok(zed::Command {
                command: path,
                args,
                env,
            });
        }

        if let Some(path) = worktree.which("mapal") {
            return Ok(zed::Command {
                command: path,
                args,
                env,
            });
        }

        Err("mapal executable not found on PATH. Install the CLI with \
             `cargo install --path crates/mapal-cli --locked` or set \
             `lsp.mapal.binary.path` in Zed settings."
            .to_string())
    }
}

zed::register_extension!(MapalExtension);
