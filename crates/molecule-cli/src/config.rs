//! CLI configuration: a TOML file plus command-line flags, where a flag that
//! is present wins over the file. Loaded from `--config` or
//! `$XDG_CONFIG_HOME/molecule/config.toml` (default
//! `~/.config/molecule/config.toml`) when that exists.

use std::path::{Path, PathBuf};

use molecule_host::http::{DirectHostRule, HttpEgressPolicy, RouteRule};
use molecule_host::workspace::{ExtraMount, WorkspaceMode};
use molecule_mcp::{McpCredential, McpServerConfig};

use crate::git::GitRemotePolicy;

/// Model settings shared by the config file and the flags.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ModelConfig {
    pub url: Option<String>,
    pub name: Option<String>,
    pub api: Option<Api>,
    pub api_key_env: Option<String>,
    /// A shell command whose stdout is the key; used when no `api_key_env`
    /// is set (Claude Code's `apiKeyHelper`, Codex's provider auth command).
    pub api_key_command: Option<String>,
    /// Optional cost override in USD per 1M input tokens.
    pub input_cost_per_mtok: Option<f64>,
    /// Optional cost override in USD per 1M output tokens.
    pub output_cost_per_mtok: Option<f64>,
    pub cached_input_cost_per_mtok: Option<f64>,
    pub cache_write_cost_per_mtok: Option<f64>,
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

/// Execution confirmation mode (mini-swe-agent style).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RunMode {
    /// Prompt before executing tool calls (unless auto-approved by regex or read-only).
    Confirm,
    /// Execute every proposed tool call immediately without asking.
    #[default]
    Yolo,
}

impl std::fmt::Display for RunMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RunMode::Confirm => write!(f, "confirm"),
            RunMode::Yolo => write!(f, "yolo"),
        }
    }
}

impl std::str::FromStr for RunMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "confirm" | "c" => Ok(RunMode::Confirm),
            "yolo" | "y" => Ok(RunMode::Yolo),
            other => Err(format!(
                "unknown mode `{other}` (expected `confirm` or `yolo`)"
            )),
        }
    }
}

/// `[agent]` settings from the config file.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AgentSettings {
    pub mode: Option<RunMode>,
    pub system_prompt: Option<String>,
    pub system_prompt_file: Option<PathBuf>,
    pub plan: Option<bool>,
    pub shell_enabled: Option<bool>,
    pub reasoning_effort: Option<String>,
    /// Regex patterns auto-approved in `confirm` mode (matched against bash
    /// command strings or tool names).
    pub auto_approve: Vec<String>,
    /// Optional directory where trajectory JSON files are auto-saved.
    pub trajectory_dir: Option<PathBuf>,
}

/// `[limits]` settings from the config file (step, deadline, context, cost, memory).
#[derive(Debug, Clone, PartialEq)]
pub struct RunLimits {
    pub max_turns: u32,
    pub deadline_secs: u64,
    pub context_window: u32,
    pub cost_limit_usd: Option<f64>,
    pub memory_mb: u64,
}

impl Default for RunLimits {
    fn default() -> Self {
        Self {
            max_turns: 40,
            deadline_secs: 900,
            context_window: 200_000,
            cost_limit_usd: None,
            memory_mb: 1024,
        }
    }
}

/// Resolved `[http]` egress policy (`[[http.direct]]` + `[[http.routes]]`).
/// Empty by default (all guest HTTP egress denied).
#[derive(Debug, Clone, Default)]
pub struct HttpEgressConfig {
    pub policy: HttpEgressPolicy,
    /// Human-readable redacted descriptions for `molecule config show`.
    pub descriptions: Vec<String>,
}

impl HttpEgressConfig {
    pub fn is_empty(&self) -> bool {
        self.policy.routes.is_empty() && self.policy.direct_hosts.is_empty()
    }
}

/// One extra host mount (`[[mounts]]` or `--mount HOST:GUEST[:ro|rw]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MountSpec {
    pub host: PathBuf,
    pub guest: String,
    pub mode: WorkspaceMode,
}

impl MountSpec {
    /// Parses `HOST:GUEST` (default read-only) or `HOST:GUEST:ro|rw`.
    pub fn parse(raw: &str) -> anyhow::Result<Self> {
        let parts: Vec<&str> = raw.split(':').collect();
        let (host_str, guest_str, mode_str) = match parts.as_slice() {
            [h, g] => (*h, *g, "ro"),
            [h, g, m] => (*h, *g, *m),
            _ => anyhow::bail!("invalid mount `{raw}`: expected HOST:GUEST or HOST:GUEST:ro|rw"),
        };
        anyhow::ensure!(!host_str.is_empty(), "mount `{raw}` has empty host path");
        anyhow::ensure!(
            guest_str.starts_with('/') && guest_str.len() > 1,
            "mount `{raw}` guest path must be an absolute path like `/data`"
        );
        let mode = match mode_str.to_ascii_lowercase().as_str() {
            "ro" | "readonly" | "read-only" => WorkspaceMode::ReadOnly,
            "rw" | "readwrite" | "read-write" => WorkspaceMode::ReadWrite,
            other => {
                anyhow::bail!("invalid mount mode `{other}` in `{raw}` (expected `ro` or `rw`)")
            }
        };
        Ok(Self {
            host: crate::paths::expand_home(Path::new(host_str)),
            guest: guest_str.to_owned(),
            mode,
        })
    }

    pub fn to_extra_mount(&self) -> anyhow::Result<ExtraMount> {
        ExtraMount::new(self.guest.clone(), self.host.clone(), self.mode)
    }
}

/// Resolved `[[mounts]]` list from the config file.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExtraMounts {
    pub mounts: Vec<MountSpec>,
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
#[derive(Debug, Default, PartialEq, serde::Deserialize)]
struct ModelFile {
    url: Option<String>,
    name: Option<String>,
    api: Option<Api>,
    api_key_env: Option<String>,
    api_key_command: Option<String>,
    input_cost_per_mtok: Option<f64>,
    output_cost_per_mtok: Option<f64>,
    cached_input_cost_per_mtok: Option<f64>,
    cache_write_cost_per_mtok: Option<f64>,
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

#[derive(Debug, Default, PartialEq, Eq, serde::Deserialize)]
struct AgentFile {
    mode: Option<RunMode>,
    system_prompt: Option<String>,
    system_prompt_file: Option<PathBuf>,
    plan: Option<bool>,
    shell_enabled: Option<bool>,
    reasoning_effort: Option<String>,
    #[serde(default)]
    auto_approve: Vec<String>,
    trajectory_dir: Option<PathBuf>,
}

#[derive(Debug, Default, PartialEq, serde::Deserialize)]
struct LimitsFile {
    max_turns: Option<u32>,
    deadline_secs: Option<u64>,
    context_window: Option<u32>,
    cost_limit_usd: Option<f64>,
    memory_mb: Option<u64>,
}

#[derive(Debug, PartialEq, Eq, serde::Deserialize)]
struct HttpDirectFile {
    host: String,
    #[serde(default)]
    port: Option<u16>,
    #[serde(default)]
    allow_http: bool,
    #[serde(default)]
    methods: Vec<String>,
    #[serde(default)]
    path_prefixes: Vec<String>,
    #[serde(default)]
    allow_private_ip: bool,
}

#[derive(Debug, PartialEq, Eq, serde::Deserialize)]
struct HttpRouteFile {
    virtual_authority: String,
    #[serde(default)]
    virtual_path_prefix: Option<String>,
    upstream_base: String,
    #[serde(default)]
    methods: Vec<String>,
    #[serde(default)]
    path_prefixes: Vec<String>,
    #[serde(default)]
    token_env: Option<String>,
    #[serde(default)]
    header: Option<String>,
    #[serde(default)]
    prefix: Option<String>,
    #[serde(default)]
    allow_private_ip: bool,
}

#[derive(Debug, Default, PartialEq, Eq, serde::Deserialize)]
struct HttpFile {
    #[serde(default)]
    direct: Vec<HttpDirectFile>,
    #[serde(default)]
    routes: Vec<HttpRouteFile>,
}

#[derive(Debug, PartialEq, Eq, serde::Deserialize)]
struct MountFile {
    host: PathBuf,
    guest: String,
    #[serde(default)]
    mode: Option<String>,
}

/// The whole config file. `components` and `action_space` sit at the top
/// level: they are about the run, not the model.
#[derive(Debug, Default, PartialEq, serde::Deserialize)]
struct ConfigFile {
    #[serde(default)]
    model: ModelFile,
    #[serde(default)]
    agent: AgentFile,
    #[serde(default)]
    limits: LimitsFile,
    #[serde(default)]
    subagents: SubagentsFile,
    #[serde(default)]
    git: GitFile,
    #[serde(default)]
    http: HttpFile,
    #[serde(default)]
    mounts: Vec<MountFile>,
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
                input_cost_per_mtok: file.model.input_cost_per_mtok,
                output_cost_per_mtok: file.model.output_cost_per_mtok,
                cached_input_cost_per_mtok: file.model.cached_input_cost_per_mtok,
                cache_write_cost_per_mtok: file.model.cache_write_cost_per_mtok,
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

    /// Auto-detects a default provider from standard API key environment
    /// variables (`ANTHROPIC_API_KEY`, then `OPENAI_API_KEY`) when no model
    /// URL or key source was configured explicitly via flags or `config.toml`.
    pub fn apply_env_defaults(&mut self) {
        self.apply_env_defaults_with(|var| std::env::var(var).ok());
    }

    fn apply_env_defaults_with(&mut self, lookup: impl Fn(&str) -> Option<String>) {
        if self.url.is_some() || self.api_key_env.is_some() || self.api_key_command.is_some() {
            return;
        }
        if lookup("ANTHROPIC_API_KEY").is_some_and(|v| !v.trim().is_empty()) {
            self.url = Some("https://api.anthropic.com".to_owned());
            self.api.get_or_insert(Api::Anthropic);
            self.name
                .get_or_insert_with(|| "claude-sonnet-4-5".to_owned());
            self.api_key_env = Some("ANTHROPIC_API_KEY".to_owned());
        } else if lookup("OPENAI_API_KEY").is_some_and(|v| !v.trim().is_empty()) {
            self.url = Some("https://api.openai.com/v1".to_owned());
            self.api.get_or_insert(Api::Openai);
            self.name.get_or_insert_with(|| "gpt-4.1".to_owned());
            self.api_key_env = Some("OPENAI_API_KEY".to_owned());
        }
    }

    /// The required model endpoint, resolved after overrides.
    pub fn require_url(&self) -> anyhow::Result<&str> {
        self.url.as_deref().ok_or_else(|| {
            anyhow::anyhow!(
                "no model url: pass --model, set [model] url in ~/.config/molecule/config.toml,                  or export ANTHROPIC_API_KEY / OPENAI_API_KEY"
            )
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

impl AgentSettings {
    /// Loads `[agent]` settings from `path` (or the default config file).
    pub fn load(path: Option<&Path>) -> anyhow::Result<Self> {
        let Some(file) = read_file(path)? else {
            return Ok(Self::default());
        };
        Ok(Self {
            mode: file.agent.mode,
            system_prompt: file.agent.system_prompt,
            system_prompt_file: file
                .agent
                .system_prompt_file
                .as_deref()
                .map(crate::paths::expand_home),
            plan: file.agent.plan,
            shell_enabled: file.agent.shell_enabled,
            reasoning_effort: file.agent.reasoning_effort,
            auto_approve: file.agent.auto_approve,
            trajectory_dir: file
                .agent
                .trajectory_dir
                .as_deref()
                .map(crate::paths::expand_home),
        })
    }

    /// Resolves the effective system prompt: CLI `--system-prompt`, then CLI
    /// `--system-prompt-file`, then config `system_prompt`, then config
    /// `system_prompt_file`, else `default`.
    pub fn resolve_system_prompt(
        &self,
        cli_prompt: Option<&str>,
        cli_prompt_file: Option<&Path>,
        default: &str,
    ) -> anyhow::Result<String> {
        if let Some(text) = cli_prompt {
            return Ok(text.to_owned());
        }
        if let Some(path) = cli_prompt_file {
            return std::fs::read_to_string(path).map_err(|e| {
                anyhow::anyhow!("cannot read system prompt file {}: {e}", path.display())
            });
        }
        if let Some(text) = &self.system_prompt {
            return Ok(text.clone());
        }
        if let Some(path) = &self.system_prompt_file {
            return std::fs::read_to_string(path).map_err(|e| {
                anyhow::anyhow!("cannot read system prompt file {}: {e}", path.display())
            });
        }
        Ok(default.to_owned())
    }
}

impl RunLimits {
    /// Loads `[limits]` settings from `path` (or the default config file).
    pub fn load(path: Option<&Path>) -> anyhow::Result<Self> {
        let mut limits = Self::default();
        if let Some(file) = read_file(path)? {
            if let Some(v) = file.limits.max_turns {
                limits.max_turns = v;
            }
            if let Some(v) = file.limits.deadline_secs {
                limits.deadline_secs = v;
            }
            if let Some(v) = file.limits.context_window {
                limits.context_window = v;
            }
            if let Some(v) = file.limits.cost_limit_usd {
                limits.cost_limit_usd = Some(v);
            }
            if let Some(v) = file.limits.memory_mb {
                limits.memory_mb = v;
            }
        }
        Ok(limits)
    }

    /// Applies present CLI flags over config-file limits.
    pub fn override_with(
        &mut self,
        max_turns: Option<u32>,
        deadline_secs: Option<u64>,
        context_window: Option<u32>,
        cost_limit_usd: Option<f64>,
    ) {
        if let Some(v) = max_turns {
            self.max_turns = v;
        }
        if let Some(v) = deadline_secs {
            self.deadline_secs = v;
        }
        if let Some(v) = context_window {
            self.context_window = v;
        }
        if let Some(v) = cost_limit_usd {
            self.cost_limit_usd = Some(v);
        }
    }
}

impl HttpEgressConfig {
    /// Loads `[http]` (`[[http.direct]]` and `[[http.routes]]`) into a
    /// fail-closed [`HttpEgressPolicy`]. A route `token_env` that is unset is
    /// an error rather than silently forwarding unauthenticated requests.
    pub fn load(path: Option<&Path>) -> anyhow::Result<Self> {
        let Some(file) = read_file(path)? else {
            return Ok(Self::default());
        };
        let mut policy = HttpEgressPolicy::new();
        let mut descriptions = Vec::new();
        for d in file.http.direct {
            anyhow::ensure!(!d.host.is_empty(), "http.direct host must not be empty");
            let desc = format!(
                "direct {}{}{}",
                if d.allow_http {
                    "http(s)://"
                } else {
                    "https://"
                },
                d.host,
                d.port.map(|p| format!(":{p}")).unwrap_or_default()
            );
            descriptions.push(desc);
            policy = policy.with_direct_host(DirectHostRule {
                host: d.host,
                port: d.port,
                allow_http: d.allow_http,
                allowed_methods: d
                    .methods
                    .into_iter()
                    .map(|m| m.to_ascii_uppercase())
                    .collect(),
                allowed_path_prefixes: d.path_prefixes,
                allow_private_ip: d.allow_private_ip,
            });
        }
        for r in file.http.routes {
            anyhow::ensure!(
                !r.virtual_authority.is_empty(),
                "http.routes virtual_authority must not be empty"
            );
            let parsed_up = url::Url::parse(&r.upstream_base).map_err(|e| {
                anyhow::anyhow!(
                    "http.routes {:?} upstream_base {:?}: {e}",
                    r.virtual_authority,
                    r.upstream_base
                )
            })?;
            anyhow::ensure!(
                matches!(parsed_up.scheme(), "http" | "https"),
                "http.routes {:?} upstream_base must use http or https",
                r.virtual_authority
            );
            let mut inject_headers = Vec::new();
            let auth_desc = if let Some(var) = &r.token_env {
                let value = std::env::var(var).map_err(|e| {
                    anyhow::anyhow!("http.routes {:?} token_env {var}: {e}", r.virtual_authority)
                })?;
                let header = r.header.unwrap_or_else(|| "Authorization".to_owned());
                let prefix = match r.prefix {
                    Some(p) => p,
                    None if header.eq_ignore_ascii_case("authorization") => "Bearer ".to_owned(),
                    None => String::new(),
                };
                inject_headers.push((header.clone(), format!("{prefix}{value}")));
                format!(" [auth: {header} via ${var}]")
            } else {
                String::new()
            };
            descriptions.push(format!(
                "route {}{} -> {}{}",
                r.virtual_authority,
                r.virtual_path_prefix.as_deref().unwrap_or(""),
                r.upstream_base,
                auth_desc
            ));
            policy = policy.with_route(RouteRule {
                virtual_authority: r.virtual_authority,
                virtual_path_prefix: r.virtual_path_prefix,
                upstream_base: r.upstream_base,
                allowed_methods: r
                    .methods
                    .into_iter()
                    .map(|m| m.to_ascii_uppercase())
                    .collect(),
                allowed_path_prefixes: r.path_prefixes,
                strip_guest_auth: !inject_headers.is_empty(),
                inject_headers,
                allow_private_ip: r.allow_private_ip,
            });
        }
        Ok(Self {
            policy,
            descriptions,
        })
    }
}

impl ExtraMounts {
    /// Loads `[[mounts]]` entries from `path` (or the default config file).
    pub fn load(path: Option<&Path>) -> anyhow::Result<Self> {
        let Some(file) = read_file(path)? else {
            return Ok(Self::default());
        };
        let mut mounts = Vec::with_capacity(file.mounts.len());
        for entry in file.mounts {
            anyhow::ensure!(
                entry.guest.starts_with('/') && entry.guest.len() > 1,
                "mount guest path {:?} must be absolute (e.g. `/data`)",
                entry.guest
            );
            let mode = match entry
                .mode
                .as_deref()
                .unwrap_or("ro")
                .to_ascii_lowercase()
                .as_str()
            {
                "ro" | "readonly" | "read-only" => WorkspaceMode::ReadOnly,
                "rw" | "readwrite" | "read-write" => WorkspaceMode::ReadWrite,
                other => anyhow::bail!(
                    "mount {:?} invalid mode `{other}` (expected `ro` or `rw`)",
                    entry.guest
                ),
            };
            mounts.push(MountSpec {
                host: crate::paths::expand_home(&entry.host),
                guest: entry.guest,
                mode,
            });
        }
        Ok(Self { mounts })
    }
}

/// USD per million tokens. Match exact IDs so e.g. mini never inherits
/// flagship prices. Provider proxies with their own prices should override.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rates {
    pub input: f64,
    pub output: f64,
    pub cached: f64,
    pub write: f64,
}

impl Rates {
    pub fn cost(self, input: u64, output: u64, cached: u64, writes: u64) -> f64 {
        let ordinary = input.saturating_sub(cached).saturating_sub(writes);
        (ordinary as f64 * self.input
            + cached as f64 * self.cached
            + writes as f64 * self.write
            + output as f64 * self.output)
            / 1_000_000.
    }
}

pub fn pricing_for_model(model: &ModelConfig) -> anyhow::Result<Option<Rates>> {
    let id = model.name.as_deref().unwrap_or_default();
    let id = match id.split_once('/') {
        Some(("openai", name)) if !name.starts_with("claude-") => name,
        Some(("anthropic", name)) if name.starts_with("claude-") => name,
        _ => id,
    };
    let defaults = match id {
        "claude-sonnet-4-5" | "claude-sonnet-4-5-20250929" => Some((3., 15., 0.30, 3.75)),
        "claude-haiku-4-5" | "claude-haiku-4-5-20251001" => Some((1., 5., 0.10, 1.25)),
        "claude-opus-4-5" | "claude-opus-4-5-20251101" => Some((5., 25., 0.50, 6.25)),
        "gpt-5" => Some((1.25, 10., 0.125, 1.25)),
        "gpt-5-mini" => Some((0.25, 2., 0.025, 0.25)),
        "gpt-4.1" => Some((2., 8., 0.5, 2.)),
        "gpt-4.1-mini" => Some((0.4, 1.6, 0.1, 0.4)),
        "gpt-4o" => Some((2.5, 10., 1.25, 2.5)),
        "gpt-4o-mini" => Some((0.15, 0.6, 0.075, 0.15)),
        "o3-mini" | "o4-mini" => Some((1.1, 4.4, 0.55, 1.1)),
        _ => None,
    };
    for rate in [
        model.input_cost_per_mtok,
        model.output_cost_per_mtok,
        model.cached_input_cost_per_mtok,
        model.cache_write_cost_per_mtok,
    ]
    .into_iter()
    .flatten()
    {
        anyhow::ensure!(
            rate.is_finite() && rate >= 0.0,
            "rates must be finite and nonnegative"
        );
    }
    let Some(input) = model.input_cost_per_mtok.or(defaults.map(|d| d.0)) else {
        return Ok(None);
    };
    let Some(output) = model.output_cost_per_mtok.or(defaults.map(|d| d.1)) else {
        return Ok(None);
    };
    // An explicit input price also replaces the default cache schedule.
    Ok(Some(Rates {
        input,
        output,
        cached: model
            .cached_input_cost_per_mtok
            .or(model.input_cost_per_mtok)
            .or(defaults.map(|d| d.2))
            .unwrap_or(input),
        write: model
            .cache_write_cost_per_mtok
            .or(model.input_cost_per_mtok)
            .or(defaults.map(|d| d.3))
            .unwrap_or(input),
    }))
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
    fn test_env_defaults_detect_anthropic_and_openai_when_unset() {
        let mut anthropic = ModelConfig::default();
        anthropic.apply_env_defaults_with(|k| (k == "ANTHROPIC_API_KEY").then(|| "sk-ant".into()));
        assert_eq!(anthropic.url.as_deref(), Some("https://api.anthropic.com"));
        assert_eq!(anthropic.api, Some(Api::Anthropic));
        assert_eq!(anthropic.api_key_env.as_deref(), Some("ANTHROPIC_API_KEY"));
        assert!(anthropic.name.is_some());

        let mut openai = ModelConfig {
            name: Some("custom-model".into()),
            ..Default::default()
        };
        openai.apply_env_defaults_with(|k| (k == "OPENAI_API_KEY").then(|| "sk-oai".into()));
        assert_eq!(openai.url.as_deref(), Some("https://api.openai.com/v1"));
        assert_eq!(openai.api, Some(Api::Openai));
        assert_eq!(openai.name.as_deref(), Some("custom-model"));
        assert_eq!(openai.api_key_env.as_deref(), Some("OPENAI_API_KEY"));

        // Explicit URL is never overridden by env defaults.
        let mut explicit = ModelConfig {
            url: Some("http://localhost:11434/v1".into()),
            ..Default::default()
        };
        explicit.apply_env_defaults_with(|_| Some("sk-ignored".into()));
        assert_eq!(explicit.url.as_deref(), Some("http://localhost:11434/v1"));
        assert_eq!(explicit.api_key_env, None);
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

    #[test]
    fn unknown_rates_are_distinct_from_free_and_alias_substrings() {
        let mut cfg = ModelConfig {
            name: Some("provider/gpt-5-mini-private".into()),
            ..Default::default()
        };
        assert_eq!(pricing_for_model(&cfg).unwrap(), None);
        cfg.name = Some("openai/gpt-5-mini".into());
        assert_eq!(pricing_for_model(&cfg).unwrap().unwrap().input, 0.25);
        cfg.input_cost_per_mtok = Some(0.);
        cfg.output_cost_per_mtok = Some(0.);
        assert_eq!(pricing_for_model(&cfg).unwrap().unwrap().cached, 0.);
        cfg.cache_write_cost_per_mtok = Some(-1.);
        assert!(pricing_for_model(&cfg).is_err());
    }

    #[test]
    fn test_agent_limits_http_and_mounts_config() {
        let dir = tempfile::tempdir().expect("tempdir");
        let var = "MOLECULE_TEST_HTTP_ROUTE_KEY";
        // SAFETY: unique test env var not read by other tests.
        unsafe { std::env::set_var(var, "route-secret") };
        let path = write_config(
            dir.path(),
            r#"
[model]
name = "claude-sonnet-4-5"
input_cost_per_mtok = 3.5

[agent]
mode = "confirm"
system_prompt = "Be brief."
plan = true
reasoning_effort = "high"
auto_approve = ["^git status", "^ls"]

[limits]
max_turns = 12
deadline_secs = 120
context_window = 64000
cost_limit_usd = 1.5
memory_mb = 512

[[http.direct]]
host = "api.github.com"
methods = ["get"]
path_prefixes = ["/repos/"]

[[http.routes]]
virtual_authority = "internal.api"
upstream_base = "https://upstream.example.com/v1"
token_env = "MOLECULE_TEST_HTTP_ROUTE_KEY"

[[mounts]]
host = "/tmp"
guest = "/data"
mode = "ro"
"#,
        );
        let model = ModelConfig::load(Some(&path)).unwrap();
        let rates = pricing_for_model(&model).unwrap().unwrap();
        assert_eq!((rates.input, rates.output), (3.5, 15.0));

        let agent = AgentSettings::load(Some(&path)).unwrap();
        assert_eq!(agent.mode, Some(RunMode::Confirm));
        assert_eq!(agent.system_prompt.as_deref(), Some("Be brief."));
        assert_eq!(agent.plan, Some(true));
        assert_eq!(agent.reasoning_effort.as_deref(), Some("high"));
        assert_eq!(agent.auto_approve, vec!["^git status", "^ls"]);

        let limits = RunLimits::load(Some(&path)).unwrap();
        assert_eq!(limits.max_turns, 12);
        assert_eq!(limits.deadline_secs, 120);
        assert_eq!(limits.context_window, 64_000);
        assert_eq!(limits.cost_limit_usd, Some(1.5));
        assert_eq!(limits.memory_mb, 512);

        let http = HttpEgressConfig::load(Some(&path)).unwrap();
        assert!(!http.is_empty());
        assert_eq!(http.policy.direct_hosts.len(), 1);
        assert_eq!(http.policy.routes.len(), 1);
        assert!(
            http.descriptions
                .iter()
                .all(|d| !d.contains("route-secret"))
        );

        let mounts = ExtraMounts::load(Some(&path)).unwrap();
        assert_eq!(mounts.mounts.len(), 1);
        assert_eq!(mounts.mounts[0].guest, "/data");
        assert_eq!(mounts.mounts[0].mode, WorkspaceMode::ReadOnly);

        let parsed = MountSpec::parse("/tmp:/mnt/tmp:rw").unwrap();
        assert_eq!(parsed.guest, "/mnt/tmp");
        assert_eq!(parsed.mode, WorkspaceMode::ReadWrite);
        assert!(MountSpec::parse("bad-spec").is_err());

        unsafe { std::env::remove_var(var) };
    }
}
