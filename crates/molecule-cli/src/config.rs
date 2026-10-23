//! CLI configuration: a TOML file plus command-line flags, where a flag that
//! is present wins over the file. Loaded from `--config` or
//! `~/.config/molecule/config.toml` when that exists.

use std::path::{Path, PathBuf};

/// Model settings shared by the config file and the flags.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModelConfig {
    pub url: Option<String>,
    pub name: Option<String>,
    pub api: Option<Api>,
    pub api_key_env: Option<String>,
}

/// Subagent limits from the `[subagents]` table: how deep children may nest and
/// how many run at once. The defaults allow two levels and four concurrent children.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Subagents {
    pub max_depth: u32,
    pub max_concurrency: u32,
}

impl Default for Subagents {
    fn default() -> Self {
        Self {
            max_depth: 2,
            max_concurrency: 4,
        }
    }
}

/// The model dialect spoken at `url`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Api {
    /// OpenAI-compatible: `POST {url}/chat/completions`.
    #[default]
    Openai,
    /// Anthropic-compatible: `POST {url}/v1/messages`.
    Anthropic,
}

impl std::fmt::Display for Api {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Api::Openai => write!(f, "openai"),
            Api::Anthropic => write!(f, "anthropic"),
        }
    }
}

impl std::str::FromStr for Api {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "openai" => Ok(Api::Openai),
            "anthropic" => Ok(Api::Anthropic),
            other => Err(format!(
                "unknown api `{other}` (expected `openai` or `anthropic`)"
            )),
        }
    }
}

/// The `[model]` table of the config file; every field optional.
#[derive(Debug, Default, PartialEq, Eq, serde::Deserialize)]
struct ModelFile {
    url: Option<String>,
    name: Option<String>,
    api: Option<Api>,
    api_key_env: Option<String>,
}

/// The `[subagents]` table of the config file; every field optional.
#[derive(Debug, Default, PartialEq, Eq, serde::Deserialize)]
struct SubagentsFile {
    max_depth: Option<u32>,
    max_concurrency: Option<u32>,
}

/// The whole config file.
#[derive(Debug, Default, PartialEq, Eq, serde::Deserialize)]
struct ConfigFile {
    #[serde(default)]
    model: ModelFile,
    #[serde(default)]
    subagents: SubagentsFile,
}

impl ModelConfig {
    /// Reads the config file at `path`, or the user default when `path` is
    /// `None` and that file exists. A missing default file is an empty config;
    /// a missing explicit `--config` file is an error.
    pub fn load(path: Option<&Path>) -> anyhow::Result<Self> {
        let file = read_file(path)?;
        Ok(file
            .map(|file| Self {
                url: file.model.url,
                name: file.model.name,
                api: file.model.api,
                api_key_env: file.model.api_key_env,
            })
            .unwrap_or_default())
    }

    /// Applies the flag values over the file values: a flag that is present
    /// replaces the file's field.
    pub fn override_with(
        &mut self,
        url: Option<String>,
        name: Option<String>,
        api: Option<Api>,
        api_key_env: Option<String>,
    ) {
        if url.is_some() {
            self.url = url;
        }
        if name.is_some() {
            self.name = name;
        }
        if api.is_some() {
            self.api = api;
        }
        if api_key_env.is_some() {
            self.api_key_env = api_key_env;
        }
    }

    /// The required model endpoint, resolved after overrides.
    pub fn require_url(&self) -> anyhow::Result<&str> {
        self.url.as_deref().ok_or_else(|| {
            anyhow::anyhow!("no model url: pass --model or set [model] url in the config file")
        })
    }
}

impl Subagents {
    /// A missing default file or a table without those keys yields the
    /// defaults: two levels, four concurrent children.
    pub fn load(path: Option<&Path>) -> anyhow::Result<Self> {
        let file = read_file(path)?;
        let mut subagents = Self::default();
        if let Some(file) = file {
            if let Some(depth) = file.subagents.max_depth {
                subagents.max_depth = depth;
            }
            if let Some(concurrency) = file.subagents.max_concurrency {
                subagents.max_concurrency = concurrency;
            }
        }
        Ok(subagents)
    }
}

/// Parses the config file at `path`, or the user default when `path` is
/// `None` and that file exists. `None` means there is no file to apply.
fn read_file(path: Option<&Path>) -> anyhow::Result<Option<ConfigFile>> {
    let path = match path {
        Some(p) => p.to_path_buf(),
        None => match default_path() {
            Some(p) if p.exists() => p,
            _ => return Ok(None),
        },
    };
    let text = std::fs::read_to_string(&path)
        .map_err(|e| anyhow::anyhow!("cannot read config file {}: {e}", path.display()))?;
    let file: ConfigFile = toml::from_str(&text)
        .map_err(|e| anyhow::anyhow!("cannot parse config file {}: {e}", path.display()))?;
    Ok(Some(file))
}

fn default_path() -> Option<PathBuf> {
    dirs::home_dir().map(|home| home.join(".config/molecule/config.toml"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_config(dir: &Path, text: &str) -> PathBuf {
        let path = dir.join("config.toml");
        std::fs::write(&path, text).expect("write config");
        path
    }

    #[test]
    fn test_load_reads_the_model_table() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write_config(
            dir.path(),
            "[model]\nurl = \"http://localhost:1/v1\"\nname = \"gpt-x\"\napi = \"anthropic\"\napi_key_env = \"K\"\n",
        );
        let cfg = ModelConfig::load(Some(&path)).expect("load");
        assert_eq!(cfg.url.as_deref(), Some("http://localhost:1/v1"));
        assert_eq!(cfg.name.as_deref(), Some("gpt-x"));
        assert_eq!(cfg.api, Some(Api::Anthropic));
        assert_eq!(cfg.api_key_env.as_deref(), Some("K"));
    }

    #[test]
    fn test_a_missing_default_file_is_an_empty_config() {
        let cfg = ModelConfig::load(None).expect("default config without a file");
        assert_eq!(cfg, ModelConfig::default());
    }

    #[test]
    fn test_an_explicit_missing_file_is_an_error() {
        let dir = tempfile::tempdir().expect("tempdir");
        let err = ModelConfig::load(Some(&dir.path().join("nope.toml")))
            .expect_err("missing explicit file fails");
        assert!(
            format!("{err:#}").contains("cannot read config file"),
            "{err:#}"
        );
    }

    #[test]
    fn test_flags_override_the_file_field_by_field() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write_config(
            dir.path(),
            "[model]\nurl = \"http://file/v1\"\nname = \"file-name\"\napi = \"openai\"\napi_key_env = \"FILE_VAR\"\n",
        );
        let mut cfg = ModelConfig::load(Some(&path)).expect("load");
        cfg.override_with(
            Some("http://flag/v1".to_string()),
            None,
            Some(Api::Anthropic),
            None,
        );
        assert_eq!(cfg.url.as_deref(), Some("http://flag/v1"));
        assert_eq!(cfg.name.as_deref(), Some("file-name"));
        assert_eq!(cfg.api, Some(Api::Anthropic));
        assert_eq!(cfg.api_key_env.as_deref(), Some("FILE_VAR"));
    }

    #[test]
    fn test_a_missing_url_is_reported_as_such() {
        let err = ModelConfig::default()
            .require_url()
            .expect_err("no url fails");
        assert!(format!("{err:#}").contains("--model"), "{err:#}");
    }

    #[test]
    fn test_an_unknown_api_is_refused() {
        assert!("claude".parse::<Api>().is_err());
        assert_eq!(
            "OpenAI".parse::<Api>().err().as_deref(),
            Some("unknown api `OpenAI` (expected `openai` or `anthropic`)")
        );
    }

    #[test]
    fn test_subagents_table_is_read() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write_config(
            dir.path(),
            "[subagents]\nmax_depth = 3\nmax_concurrency = 1\n",
        );
        let subagents = Subagents::load(Some(&path)).expect("load subagents");
        assert_eq!(subagents.max_depth, 3);
        assert_eq!(subagents.max_concurrency, 1);
    }

    #[test]
    fn test_subagents_default_to_two_levels_and_four_children() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write_config(dir.path(), "[model]\nurl = \"http://localhost:1/v1\"\n");
        assert_eq!(
            Subagents::load(Some(&path)).expect("load subagents"),
            Subagents::default()
        );
        assert_eq!(
            Subagents::default(),
            Subagents {
                max_depth: 2,
                max_concurrency: 4,
            }
        );
    }

    #[test]
    fn test_a_missing_subagents_file_is_the_default() {
        assert_eq!(
            Subagents::load(None).expect("default subagents"),
            Subagents::default()
        );
    }
}
