//! CLI configuration: a TOML file plus command-line flags, where a flag that
//! is present wins over the file. Loaded from `--config` or
//! `$XDG_CONFIG_HOME/molecule/config.toml` (default
//! `~/.config/molecule/config.toml`) when that exists.

use std::path::{Path, PathBuf};

use molecule_mcp::{McpCredential, McpServerConfig};

use crate::git::GitRemotePolicy;

/// Model settings shared by the config file and the flags.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModelConfig {
    pub url: Option<String>,
    pub name: Option<String>,
    pub api: Option<Api>,
    pub api_key_env: Option<String>,
    /// A shell command whose stdout is the key; used when no `api_key_env`
    /// is set (Claude Code's `apiKeyHelper`, Codex's provider auth command).
    pub api_key_command: Option<String>,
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
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GitRemotes {
    pub policies: Vec<GitRemotePolicy>,
}

/// Resolved `[[mcp]]` servers from the config file.
#[derive(Debug, Clone, Default)]
pub struct McpServers {
    pub servers: Vec<McpServerConfig>,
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
    api_key_command: Option<String>,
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

/// One `[[mcp]]` Streamable HTTP MCP server entry as written in the config file.
/// Credentials are read from the host environment (`token_env`) and never stored
/// inline in the config file.
#[derive(Debug, PartialEq, Eq, serde::Deserialize)]
struct McpServerFile {
    name: String,
    url: String,
    #[serde(default)]
    token_env: Option<String>,
    #[serde(default)]
    header: Option<String>,
    #[serde(default)]
    prefix: Option<String>,
    #[serde(default)]
    tools: Option<Vec<String>>,
}

/// The whole config file. `components` and `action_space` sit at the top
/// level: they are about the run, not the model.
#[derive(Debug, Default, PartialEq, Eq, serde::Deserialize)]
struct ConfigFile {
    #[serde(default)]
    model: ModelFile,
    #[serde(default)]
    subagents: SubagentsFile,
    #[serde(default)]
    git: GitFile,
    #[serde(default)]
    mcp: Vec<McpServerFile>,
    components: Option<PathBuf>,
    action_space: Option<String>,
}

/// Run settings from the top of the config file.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RunSettings {
    /// Components directory, with a leading `~/` expanded.
    pub components: Option<PathBuf>,
    /// `tools` or `bash`, checked where the run resolves it.
    pub action_space: Option<String>,
}

impl RunSettings {
    /// A missing default file yields no settings.
    pub fn load(path: Option<&Path>) -> anyhow::Result<Self> {
        Ok(read_file(path)?
            .map(|file| Self {
                components: file.components.as_deref().map(crate::paths::expand_home),
                action_space: file.action_space,
            })
            .unwrap_or_default())
    }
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
                api_key_command: file.model.api_key_command,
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

    /// The API key: the `api_key_env` variable when one is named, else the
    /// trimmed stdout of `api_key_command` run through `sh -c`, else none. A
    /// named variable that is unset, or a command that fails or prints
    /// nothing, is an error rather than a request without a key.
    pub fn api_key(&self) -> anyhow::Result<Option<String>> {
        if let Some(var) = &self.api_key_env {
            return std::env::var(var)
                .map(Some)
                .map_err(|e| anyhow::anyhow!("api key environment variable {var}: {e}"));
        }
        let Some(command) = &self.api_key_command else {
            return Ok(None);
        };
        let output = std::process::Command::new("sh")
            .arg("-c")
            .arg(command)
            .stdin(std::process::Stdio::null())
            .stderr(std::process::Stdio::inherit())
            .output()
            .map_err(|e| anyhow::anyhow!("api_key_command: {e}"))?;
        anyhow::ensure!(
            output.status.success(),
            "api_key_command exited with {}",
            output.status
        );
        let key = String::from_utf8(output.stdout)
            .map_err(|_| anyhow::anyhow!("api_key_command printed a key that is not UTF-8"))?
            .trim()
            .to_string();
        anyhow::ensure!(!key.is_empty(), "api_key_command printed no key");
        Ok(Some(key))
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
/// Anything else (`git@host:path`, a bare host, a `git://` URL, userinfo, a
/// query) is rejected at load so a typo cannot widen what the hook will
/// later match. The parser is the same one the hook matches against.
fn validate_url_prefix(prefix: &str) -> anyhow::Result<()> {
    crate::git::parse_http_url(prefix)
        .map(|_| ())
        .map_err(|e| anyhow::anyhow!("git remote url `{prefix}` must be an http(s) prefix: {e:#}"))
}

/// Parses the config file at `path`, or the user default when `path` is
/// `None` and that file exists. `None` means there is no file to apply.
impl McpServers {
    /// Loads `[[mcp]]` Streamable HTTP MCP server entries from `path` (or the
    /// default config file). A configured `token_env` that is unset is an error
    /// rather than silently sending an unauthenticated request.
    pub fn load(path: Option<&Path>) -> anyhow::Result<Self> {
        let Some(file) = read_file(path)? else {
            return Ok(Self::default());
        };
        let mut servers = Vec::with_capacity(file.mcp.len());
        for entry in file.mcp {
            anyhow::ensure!(
                !entry.name.is_empty() && !entry.name.contains("__"),
                "mcp server name {:?} must be non-empty and must not contain `__`",
                entry.name
            );
            let upstream = url::Url::parse(&entry.url).map_err(|e| {
                anyhow::anyhow!("mcp server {:?} url {:?}: {e}", entry.name, entry.url)
            })?;
            anyhow::ensure!(
                matches!(upstream.scheme(), "http" | "https"),
                "mcp server {:?} url must use http or https",
                entry.name
            );
            let credential = match entry.token_env {
                Some(var) => {
                    let value = std::env::var(&var).map_err(|e| {
                        anyhow::anyhow!("mcp server {:?} token_env {var}: {e}", entry.name)
                    })?;
                    let header = entry.header.unwrap_or_else(|| "Authorization".to_owned());
                    let prefix = match entry.prefix {
                        Some(p) => p,
                        None if header.eq_ignore_ascii_case("authorization") => {
                            "Bearer ".to_owned()
                        }
                        None => String::new(),
                    };
                    Some(McpCredential {
                        header,
                        value: format!("{prefix}{value}"),
                    })
                }
                None => None,
            };
            servers.push(McpServerConfig {
                name: entry.name,
                upstream,
                credential,
                allowed_tools: entry.tools,
            });
        }
        Ok(Self { servers })
    }
}

fn read_file(path: Option<&Path>) -> anyhow::Result<Option<ConfigFile>> {
    let path = match path {
        Some(p) => p.to_path_buf(),
        None => match crate::paths::config_file() {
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

    fn with_key_command(command: &str) -> ModelConfig {
        ModelConfig {
            api_key_command: Some(command.to_string()),
            ..ModelConfig::default()
        }
    }

    #[test]
    fn test_api_key_command_output_is_the_key_trimmed() {
        let key = with_key_command("printf '  sk-local\\n'")
            .api_key()
            .unwrap();
        assert_eq!(key.as_deref(), Some("sk-local"));
    }

    #[test]
    fn test_a_named_env_var_wins_over_the_command() {
        let cfg = ModelConfig {
            api_key_env: Some("HOME".to_string()),
            ..with_key_command("exit 1")
        };
        assert_eq!(cfg.api_key().unwrap(), std::env::var("HOME").ok());
    }

    #[test]
    fn test_a_failing_or_silent_key_command_is_an_error() {
        let failed = with_key_command("exit 3").api_key().unwrap_err();
        assert!(format!("{failed:#}").contains("exited"), "{failed:#}");
        let silent = with_key_command("true").api_key().unwrap_err();
        assert!(format!("{silent:#}").contains("no key"), "{silent:#}");
    }

    #[test]
    fn test_no_key_settings_send_no_key() {
        assert_eq!(ModelConfig::default().api_key().unwrap(), None);
    }

    #[test]
    fn test_run_settings_read_components_and_action_space() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write_config(
            dir.path(),
            "components = \"~/comp\"\naction_space = \"tools\"\n[model]\nurl = \"http://x/v1\"\n",
        );
        let settings = RunSettings::load(Some(&path)).unwrap();
        assert_eq!(
            settings.components,
            Some(dirs::home_dir().unwrap().join("comp"))
        );
        assert_eq!(settings.action_space.as_deref(), Some("tools"));
    }

    #[test]
    fn test_mcp_servers_resolve_token_env_and_tools_allowlist() {
        let dir = tempfile::tempdir().expect("tempdir");
        let var = "MOLECULE_TEST_MCP_TOKEN_CFG";
        // SAFETY: unique test env var not read by other tests.
        unsafe { std::env::set_var(var, "secret-tok") };
        let path = write_config(
            dir.path(),
            r#"
[[mcp]]
name = "docs"
url = "https://mcp.example.com/mcp"
token_env = "MOLECULE_TEST_MCP_TOKEN_CFG"
tools = ["search_*", "get_doc"]
"#,
        );
        let loaded = McpServers::load(Some(&path)).unwrap();
        assert_eq!(loaded.servers.len(), 1);
        let s = &loaded.servers[0];
        assert_eq!(s.name, "docs");
        assert_eq!(s.upstream.as_str(), "https://mcp.example.com/mcp");
        assert_eq!(
            s.allowed_tools.as_deref(),
            Some(&["search_*".to_owned(), "get_doc".to_owned()][..])
        );
        let cred = s.credential.as_ref().expect("credential");
        assert_eq!(cred.header, "Authorization");
        assert_eq!(cred.value, "Bearer secret-tok");
        unsafe { std::env::remove_var(var) };
    }
}
