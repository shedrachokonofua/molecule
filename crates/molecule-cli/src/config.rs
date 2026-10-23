//! CLI configuration: a TOML file plus command-line flags, where a flag that
//! is present wins over the file. Loaded from `--config` or
//! `~/.config/molecule/config.toml` when that exists.

use std::path::{Path, PathBuf};

use crate::git::GitRemotePolicy;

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

/// One `[[git.remotes]]` entry after the file has been read and its
/// `token_env` resolved. The secret itself never lives in the config file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GitRemotes {
    pub policies: Vec<GitRemotePolicy>,
}

impl Default for GitRemotes {
    fn default() -> Self {
        Self {
            policies: Vec::new(),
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

/// One `[[git.remotes]]` entry as written in the file. `token_env` names a
/// host environment variable; the file never contains the secret.
#[derive(Debug, PartialEq, Eq, serde::Deserialize)]
struct GitRemoteFile {
    url: String,
    #[serde(default)]
    token_env: Option<String>,
}

/// The `[git]` table: an explicit allowlist of remotes. Absent means no
/// remote is reachable.
#[derive(Debug, Default, PartialEq, Eq, serde::Deserialize)]
struct GitFile {
    #[serde(default)]
    remotes: Vec<GitRemoteFile>,
}

/// The whole config file.
#[derive(Debug, Default, PartialEq, Eq, serde::Deserialize)]
struct ConfigFile {
    #[serde(default)]
    model: ModelFile,
    #[serde(default)]
    subagents: SubagentsFile,
    #[serde(default)]
    git: GitFile,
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

impl GitRemotes {
    /// A missing file or a file without `[git]` yields an empty allowlist,
    /// which denies every connection. A `token_env` that is unset is an
    /// error: a configured credential that cannot be read must not silently
    /// fall back to an anonymous request.
    pub fn load(path: Option<&Path>) -> anyhow::Result<Self> {
        let Some(file) = read_file(path)? else {
            return Ok(Self::default());
        };
        let mut policies = Vec::with_capacity(file.git.remotes.len());
        for remote in file.git.remotes {
            validate_url_prefix(&remote.url)?;
            let token = match remote.token_env {
                Some(var) => Some(std::env::var(&var).map_err(|e| {
                    anyhow::anyhow!("git remote `{}` token_env {var}: {e}", remote.url)
                })?),
                None => None,
            };
            policies.push(GitRemotePolicy {
                url_prefix: remote.url,
                token,
            });
        }
        Ok(Self { policies })
    }
}

/// An allowlist prefix is a scheme, an authority and optionally a path.
/// Anything else (`git@host:path`, a bare host, a `git://` URL) is rejected
/// at load so a typo cannot widen what the hook will later match.
fn validate_url_prefix(prefix: &str) -> anyhow::Result<()> {
    let rest = prefix
        .strip_prefix("https://")
        .or_else(|| prefix.strip_prefix("http://"))
        .ok_or_else(|| anyhow::anyhow!("git remote url `{prefix}` must be an http(s) prefix"))?;
    let authority = rest.split('/').next().unwrap_or("");
    if authority.is_empty() || authority.contains('@') || authority.contains(' ') {
        anyhow::bail!("git remote url `{prefix}` must be an http(s) prefix without userinfo");
    }
    if prefix.contains('?') || prefix.contains('#') {
        anyhow::bail!("git remote url `{prefix}` must not contain a query or fragment");
    }
    Ok(())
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

    #[test]
    fn test_git_remotes_resolve_token_env_and_keep_the_prefix() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write_config(
            dir.path(),
            "[[git.remotes]]\nurl = \"https://git.example/org/\"\ntoken_env = \"MOLECULE_TEST_GIT_TOKEN\"\n",
        );
        // SAFETY: this test binary is single-threaded; no other test reads
        // the variable. The value is removed before returning.
        unsafe { std::env::set_var("MOLECULE_TEST_GIT_TOKEN", "s3cret") };
        let loaded = GitRemotes::load(Some(&path)).expect("load git remotes");
        unsafe { std::env::remove_var("MOLECULE_TEST_GIT_TOKEN") };
        assert_eq!(loaded.policies.len(), 1);
        assert_eq!(loaded.policies[0].url_prefix, "https://git.example/org/");
        assert_eq!(loaded.policies[0].token.as_deref(), Some("s3cret"));
    }

    #[test]
    fn test_a_missing_git_table_denies_every_remote() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write_config(dir.path(), "[model]\nurl = \"http://localhost:1/v1\"\n");
        let loaded = GitRemotes::load(Some(&path)).expect("load");
        assert!(loaded.policies.is_empty());
        assert!(GitRemotes::load(None).expect("default").policies.is_empty());
    }

    #[test]
    fn test_an_unset_token_env_is_an_error() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write_config(
            dir.path(),
            "[[git.remotes]]\nurl = \"https://git.example/org/\"\ntoken_env = \"MOLECULE_TEST_GIT_TOKEN_UNSET\"\n",
        );
        unsafe { std::env::remove_var("MOLECULE_TEST_GIT_TOKEN_UNSET") };
        let err = GitRemotes::load(Some(&path)).expect_err("unset token_env");
        assert!(format!("{err:#}").contains("token_env"), "{err:#}");
    }

    #[test]
    fn test_a_non_http_prefix_is_rejected() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write_config(
            dir.path(),
            "[[git.remotes]]\nurl = \"git@git.example:org/repo.git\"\n",
        );
        let err = GitRemotes::load(Some(&path)).expect_err("scp url");
        assert!(format!("{err:#}").contains("http(s)"), "{err:#}");
    }

    #[test]
    fn test_userinfo_in_a_prefix_is_rejected() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write_config(
            dir.path(),
            "[[git.remotes]]\nurl = \"https://user:secret@git.example/org/\"\n",
        );
        let err = GitRemotes::load(Some(&path)).expect_err("userinfo");
        assert!(format!("{err:#}").contains("userinfo"), "{err:#}");
    }
}
