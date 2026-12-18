//! `molecule`: the standalone CLI & reference embedder.
//!
//! - `molecule run <TASK>` executes a single agent turn (or continues a session
//!   with `-c` / `-r ID`), streaming events to stderr and printing the final
//!   answer (or `--json` summary) to stdout.
//! - `molecule chat [TASK]` starts an interactive `mini-swe-agent`-style REPL
//!   with live confirmation modes (`confirm` `/c`, `yolo` `/y`, sandboxed
//!   `human` shell `/u` or `!cmd`), cost/step limits, trajectory recording
//!   (`-o FILE`), session background jobs, MCP `2026-07-28` + Code Mode, and
//!   interactive MCP MRTR elicitation prompts.
//! - `molecule sessions` lists saved workspace sessions.
//! - `molecule components update` downloads verified `.wasm` components.
//! - `molecule config show` inspects the resolved configuration with secrets
//!   redacted.

use std::collections::HashMap;
use std::io::{IsTerminal as _, Write as _};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use clap::Parser;
use molecule_host::hooks::{
    ActionSpace, AgentConfig, AgentLimits, CommandCapabilities, ControlSource, EventSink,
    GitRemote, HostConfig, ModelProvider, PolicyHook, RunRequest, SessionStore, SpawnPolicy,
    Status,
};
use molecule_host::http::{DefaultHttpHandler, HttpHandler};
use molecule_host::jobs::SessionJobs;
use molecule_host::limits::Limits;
use molecule_host::registry::Registry;
use molecule_host::run::Host;
use molecule_host::workspace::{ExtraMount, Workspace, WorkspaceMode};
use molecule_mcp::{
    CodeModeContext, CommandMcpTools, McpScope, McpToolCache, McpToolProvider, PendingMrtr,
    SharedMcpTools, StaticServerSource,
};
use serde_json::json;

use crate::components::AGENT;
use crate::config::{
    AgentSettings, ExtraMounts, GitRemotes, HttpEgressConfig, McpServers, ModelConfig, MountSpec,
    RunLimits, RunMode, RunSettings, Subagents, pricing_for_model,
};
use crate::git::HttpGitRemote;
use crate::interactive::{
    CliControls, CostTracker, HumanSandbox, InteractivePolicy, Interrupt, ModeState, StdinRouter,
    prompt_mrtr_elicitation,
};
use crate::sessions::Sessions;
use crate::trajectory::{CliEventSink, OutputFormat, TrajectoryMeta};

/// The default prompt when the embedder configures none: the reference
/// embedder is a general agent over the workspace.
const DEFAULT_SYSTEM_PROMPT: &str = "You are a careful coding agent working in the workspace at /work. Use your tools to complete the task, verify your work, and answer concisely.";

/// `molecule`: standalone CLI for WebAssembly agents.
#[derive(Debug, Parser)]
#[command(name = "molecule", version, about = "Run WebAssembly AI agents")]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Debug, clap::Subcommand)]
pub enum Command {
    /// Run an agent on a single task in a workspace.
    Run(Args),
    /// Start an interactive REPL session (mini-swe-agent style confirm/yolo/human modes).
    Chat(ChatArgs),
    /// List the saved sessions of a workspace, the latest first.
    Sessions(SessionsArgs),
    /// Manage the components `molecule` loads.
    #[command(subcommand)]
    Components(ComponentsCommand),
    /// Inspect resolved CLI configuration (with secrets redacted).
    #[command(subcommand)]
    Config(ConfigCommand),
}

/// `molecule run`.
#[derive(Debug, clap::Args)]
pub struct Args {
    /// The task for the agent.
    pub task: String,

    /// Model endpoint base URL, e.g. `https://api.example.com/v1`.
    #[arg(long, value_name = "URL")]
    pub model: Option<String>,

    /// Model name sent to the endpoint.
    #[arg(long, value_name = "N")]
    pub model_name: Option<String>,

    /// Model API dialect: `openai` or `anthropic`.
    #[arg(long, value_name = "API")]
    pub api: Option<crate::config::Api>,

    /// Environment variable holding the API key.
    #[arg(long, value_name = "VAR")]
    pub api_key_env: Option<String>,

    /// Directory the agent works in, mounted at `/work` (default: the current
    /// directory).
    #[arg(short = 'C', long, value_name = "DIR")]
    pub workspace: Option<PathBuf>,

    /// Continue the latest session of this workspace.
    #[arg(short = 'c', long = "continue", conflicts_with_all = ["resume", "session"])]
    pub continue_latest: bool,

    /// Resume a saved session of this workspace (`molecule sessions` lists them).
    #[arg(short = 'r', long, value_name = "ID", conflicts_with = "session")]
    pub resume: Option<String>,

    /// Save no session for this run.
    #[arg(long, conflicts_with = "session")]
    pub ephemeral: bool,

    /// Session file to resume and write back, instead of the saved sessions.
    #[arg(long, value_name = "FILE")]
    pub session: Option<PathBuf>,

    /// Config file (default `$XDG_CONFIG_HOME/molecule/config.toml`, i.e.
    /// `~/.config/molecule/config.toml`, if present).
    #[arg(long, value_name = "FILE")]
    pub config: Option<PathBuf>,

    /// Components directory (default: `$MOLECULE_COMPONENTS`, the config
    /// file's `components`, else `~/.local/share/molecule/components`).
    #[arg(long, value_name = "DIR")]
    pub components: Option<PathBuf>,

    /// Skills directory mounted read-only at `/skills`.
    #[arg(long, value_name = "DIR")]
    pub skills: Option<PathBuf>,

    /// Action space the agent uses: `tools` or `bash` (default: the config
    /// file's `action_space`, else `bash`).
    #[arg(long, value_name = "SPACE")]
    pub action_space: Option<ActionSpaceArg>,

    /// Execution confirmation mode: `confirm` or `yolo`.
    #[arg(long, value_name = "MODE", conflicts_with_all = ["yolo", "confirm"])]
    pub mode: Option<RunMode>,

    /// Execute every proposed tool call immediately without confirmation.
    #[arg(short = 'y', long, conflicts_with_all = ["confirm", "mode"])]
    pub yolo: bool,

    /// Require confirmation before running mutating tool calls.
    #[arg(long, conflicts_with_all = ["yolo", "mode"])]
    pub confirm: bool,

    /// Maximum agent turns per run (default: config `[limits] max_turns`, else 40).
    #[arg(long, value_name = "N")]
    pub max_turns: Option<u32>,

    /// Hard timeout in seconds (default: config `[limits] deadline_secs`, else 900).
    #[arg(long, value_name = "SECS")]
    pub timeout: Option<u64>,

    /// Model context window in tokens (default: config `[limits] context_window`, else 200000).
    #[arg(long, value_name = "TOKENS")]
    pub context_window: Option<u32>,

    /// Maximum estimated USD spend before canceling the run.
    #[arg(long, value_name = "USD")]
    pub cost_limit: Option<f64>,

    /// Inline system prompt overriding the default and config prompt.
    #[arg(long, value_name = "TEXT", conflicts_with = "system_prompt_file")]
    pub system_prompt: Option<String>,

    /// File containing the system prompt.
    #[arg(long, value_name = "FILE", conflicts_with = "system_prompt")]
    pub system_prompt_file: Option<PathBuf>,

    /// Enable the agent's `update_plan` tool.
    #[arg(long)]
    pub plan: bool,

    /// Reasoning effort hint forwarded to the model (e.g. `low`, `medium`, `high`).
    #[arg(long, value_name = "LEVEL")]
    pub reasoning_effort: Option<String>,

    /// Extra host mount in `HOST:GUEST` (ro) or `HOST:GUEST:ro|rw` syntax (repeatable).
    #[arg(long = "mount", value_name = "HOST:GUEST[:MODE]")]
    pub mounts: Vec<String>,

    /// Write the structured run trajectory JSON to `FILE`.
    #[arg(short = 'o', long = "output", value_name = "FILE")]
    pub output: Option<PathBuf>,

    /// Emit NDJSON events to stderr and a structured JSON summary to stdout.
    #[arg(long, conflicts_with = "quiet")]
    pub json: bool,

    /// Suppress stderr trace output; print only the final answer to stdout.
    #[arg(short = 'q', long, conflicts_with = "json")]
    pub quiet: bool,
}

/// `molecule chat`: interactive multi-turn REPL.
#[derive(Debug, clap::Args)]
pub struct ChatArgs {
    /// Optional initial task to run immediately before entering the REPL prompt.
    pub task: Option<String>,

    /// Model endpoint base URL, e.g. `https://api.example.com/v1`.
    #[arg(long, value_name = "URL")]
    pub model: Option<String>,

    /// Model name sent to the endpoint.
    #[arg(long, value_name = "N")]
    pub model_name: Option<String>,

    /// Model API dialect: `openai` or `anthropic`.
    #[arg(long, value_name = "API")]
    pub api: Option<crate::config::Api>,

    /// Environment variable holding the API key.
    #[arg(long, value_name = "VAR")]
    pub api_key_env: Option<String>,

    /// Directory the agent works in, mounted at `/work` (default: current dir).
    #[arg(short = 'C', long, value_name = "DIR")]
    pub workspace: Option<PathBuf>,

    /// Continue the latest session of this workspace.
    #[arg(short = 'c', long = "continue", conflicts_with_all = ["resume", "session"])]
    pub continue_latest: bool,

    /// Resume a saved session of this workspace.
    #[arg(short = 'r', long, value_name = "ID", conflicts_with = "session")]
    pub resume: Option<String>,

    /// Save no session for this chat.
    #[arg(long, conflicts_with = "session")]
    pub ephemeral: bool,

    /// Session file to resume and write back.
    #[arg(long, value_name = "FILE")]
    pub session: Option<PathBuf>,

    /// Config file (default `$XDG_CONFIG_HOME/molecule/config.toml`).
    #[arg(long, value_name = "FILE")]
    pub config: Option<PathBuf>,

    /// Components directory.
    #[arg(long, value_name = "DIR")]
    pub components: Option<PathBuf>,

    /// Skills directory mounted read-only at `/skills`.
    #[arg(long, value_name = "DIR")]
    pub skills: Option<PathBuf>,

    /// Action space: `tools` or `bash`.
    #[arg(long, value_name = "SPACE")]
    pub action_space: Option<ActionSpaceArg>,

    /// Initial confirmation mode: `confirm` or `yolo` (default: `confirm` on TTY).
    #[arg(long, value_name = "MODE", conflicts_with_all = ["yolo", "confirm"])]
    pub mode: Option<RunMode>,

    /// Start directly in YOLO mode (execute all actions without asking).
    #[arg(short = 'y', long, conflicts_with_all = ["confirm", "mode"])]
    pub yolo: bool,

    /// Start in Confirm mode (ask before mutating tool calls).
    #[arg(long, conflicts_with_all = ["yolo", "mode"])]
    pub confirm: bool,

    /// Maximum agent turns per reply.
    #[arg(long, value_name = "N")]
    pub max_turns: Option<u32>,

    /// Timeout per reply in seconds.
    #[arg(long, value_name = "SECS")]
    pub timeout: Option<u64>,

    /// Model context window in tokens.
    #[arg(long, value_name = "TOKENS")]
    pub context_window: Option<u32>,

    /// Cumulative USD cost limit across the chat session.
    #[arg(long, value_name = "USD")]
    pub cost_limit: Option<f64>,

    /// Inline system prompt.
    #[arg(long, value_name = "TEXT", conflicts_with = "system_prompt_file")]
    pub system_prompt: Option<String>,

    /// File containing the system prompt.
    #[arg(long, value_name = "FILE", conflicts_with = "system_prompt")]
    pub system_prompt_file: Option<PathBuf>,

    /// Enable the agent's `update_plan` tool.
    #[arg(long)]
    pub plan: bool,

    /// Reasoning effort hint forwarded to the model.
    #[arg(long, value_name = "LEVEL")]
    pub reasoning_effort: Option<String>,

    /// Extra host mount in `HOST:GUEST[:ro|rw]` syntax (repeatable).
    #[arg(long = "mount", value_name = "HOST:GUEST[:MODE]")]
    pub mounts: Vec<String>,

    /// Write the session trajectory JSON to `FILE` on exit.
    #[arg(short = 'o', long = "output", value_name = "FILE")]
    pub output: Option<PathBuf>,

    /// Suppress stderr trace output; print only agent answers.
    #[arg(short = 'q', long)]
    pub quiet: bool,
}

/// `molecule sessions`.
#[derive(Debug, clap::Args)]
pub struct SessionsArgs {
    /// Workspace whose sessions to list (default: the current directory).
    #[arg(short = 'C', long, value_name = "DIR")]
    pub workspace: Option<PathBuf>,
}

/// `molecule components`.
#[derive(Debug, clap::Subcommand)]
pub enum ComponentsCommand {
    /// Download and verify prebuilt WASI components (agent, bash, python3, js, git, rg, jq, sqlite3, coreutils).
    Update(UpdateArgs),
}

/// `molecule components update`.
#[derive(Debug, clap::Args)]
pub struct UpdateArgs {
    /// Where to download from: a URL holding `SHA256SUMS` and the files it lists.
    #[arg(long, value_name = "URL", default_value = crate::components::DEFAULT_SOURCE)]
    pub from: String,

    /// Directory to install into (default: where `molecule run` looks).
    #[arg(long, value_name = "DIR")]
    pub dir: Option<PathBuf>,

    /// Config file whose `components` setting names the directory.
    #[arg(long, value_name = "FILE")]
    pub config: Option<PathBuf>,
}

/// `molecule config`.
#[derive(Debug, clap::Subcommand)]
pub enum ConfigCommand {
    /// Print the resolved configuration (credentials redacted).
    Show(ConfigShowArgs),
}

/// `molecule config show`.
#[derive(Debug, clap::Args)]
pub struct ConfigShowArgs {
    /// Config file (default `$XDG_CONFIG_HOME/molecule/config.toml`).
    #[arg(long, value_name = "FILE")]
    pub config: Option<PathBuf>,
}

/// `--action-space`, mirroring the WIT enum.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ActionSpaceArg {
    Tools,
    #[default]
    Bash,
}

impl std::str::FromStr for ActionSpaceArg {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "tools" => Ok(ActionSpaceArg::Tools),
            "bash" => Ok(ActionSpaceArg::Bash),
            other => Err(format!(
                "invalid value '{other}' for '--action-space <SPACE>': expected `tools` or `bash`"
            )),
        }
    }
}

impl std::fmt::Display for ActionSpaceArg {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ActionSpaceArg::Tools => write!(f, "tools"),
            ActionSpaceArg::Bash => write!(f, "bash"),
        }
    }
}

/// Entry point: parse `argv`, run the command, exit nonzero when a run did
/// not complete.
pub fn run() -> anyhow::Result<()> {
    let cli = Cli::parse();
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    match cli.command {
        Command::Run(args) => {
            let status = runtime.block_on(run_args(&args))?;
            if !matches!(status, Some(Status::Completed)) {
                std::process::exit(1);
            }
        }
        Command::Chat(args) => runtime.block_on(run_chat(&args))?,
        Command::Sessions(args) => list_sessions(&args)?,
        Command::Components(ComponentsCommand::Update(args)) => {
            runtime.block_on(update_components(&args))?;
        }
        Command::Config(ConfigCommand::Show(args)) => show_config(&args)?,
    }
    Ok(())
}

struct CommonOpts<'a> {
    model: Option<&'a str>,
    model_name: Option<&'a str>,
    api: Option<crate::config::Api>,
    api_key_env: Option<&'a str>,
    workspace: Option<&'a Path>,
    continue_latest: bool,
    resume: Option<&'a str>,
    ephemeral: bool,
    session: Option<&'a Path>,
    config: Option<&'a Path>,
    components: Option<&'a Path>,
    skills: Option<&'a Path>,
    action_space: Option<ActionSpaceArg>,
    mode: Option<RunMode>,
    yolo: bool,
    confirm: bool,
    max_turns: Option<u32>,
    timeout: Option<u64>,
    context_window: Option<u32>,
    cost_limit: Option<f64>,
    system_prompt: Option<&'a str>,
    system_prompt_file: Option<&'a Path>,
    plan: bool,
    reasoning_effort: Option<&'a str>,
    mounts: &'a [String],
    output: Option<&'a Path>,
    format: OutputFormat,
    is_chat: bool,
}

struct PreparedRuntime {
    host: Host,
    agent_bytes: Vec<u8>,
    workspace_dir: PathBuf,
    skills_dir: Option<PathBuf>,
    extra_mounts: Vec<ExtraMount>,
    agent_config: AgentConfig,
    session_plan: SessionPlan,
    mode: Arc<ModeState>,
    stdin: Arc<StdinRouter>,
    interrupt: Arc<Interrupt>,
    cost: Arc<CostTracker>,
    sink: Arc<CliEventSink>,
    human: Option<Arc<HumanSandbox>>,
    mcp: Option<Arc<McpToolProvider>>,
    pending_mrtr: Arc<Mutex<Option<PendingMrtr>>>,
    jobs: Option<SessionJobs>,
    model_name: Option<String>,
    action_space: ActionSpaceArg,
    trajectory_path: Option<PathBuf>,
}

fn configured_skill_router() -> anyhow::Result<Option<molecule_host::routing::SkillRouter>> {
    use molecule_host::routing::{GeminiDecision, Mode, SkillRouter};
    let mode = match std::env::var("MOLECULE_SKILL_ROUTING").as_deref() {
        Err(std::env::VarError::NotPresent) | Ok("off") => return Ok(None),
        Ok("shadow") => Mode::Shadow,
        Ok("activate") => Mode::Activate,
        _ => anyhow::bail!("MOLECULE_SKILL_ROUTING must be off, shadow or activate"),
    };
    let endpoint = std::env::var("MOLECULE_DECISIONS_URL")
        .map_err(|_| anyhow::anyhow!("skill routing requires MOLECULE_DECISIONS_URL"))?;
    let key = std::env::var("MOLECULE_DECISIONS_KEY")
        .map_err(|_| anyhow::anyhow!("skill routing requires MOLECULE_DECISIONS_KEY"))?;
    let provider = GeminiDecision::new(&endpoint, &key)?;
    Ok(Some(SkillRouter::new(Arc::new(provider), mode)))
}

fn prepare_runtime(opts: &CommonOpts<'_>) -> anyhow::Result<PreparedRuntime> {
    let workspace_dir = match opts.workspace {
        Some(dir) => dir.to_path_buf(),
        None => std::env::current_dir()?,
    };
    let mut model = ModelConfig::load(opts.config)?;
    let agent_settings = AgentSettings::load(opts.config)?;
    let mut run_limits = RunLimits::load(opts.config)?;
    let subagents = Subagents::load(opts.config)?;
    let git_remotes = GitRemotes::load(opts.config)?;
    let http_egress = HttpEgressConfig::load(opts.config)?;
    let mut mount_specs = ExtraMounts::load(opts.config)?.mounts;
    let mcp_servers = McpServers::load(opts.config)?;
    let settings = RunSettings::load(opts.config)?;

    model.override_with(
        opts.model.map(str::to_owned),
        opts.model_name.map(str::to_owned),
        opts.api,
        opts.api_key_env.map(str::to_owned),
    );
    run_limits.override_with(
        opts.max_turns,
        opts.timeout,
        opts.context_window,
        opts.cost_limit,
    );
    for raw_mount in opts.mounts {
        mount_specs.push(MountSpec::parse(raw_mount)?);
    }

    model.apply_env_defaults();
    let url = model.require_url()?.to_string();
    let provider: Arc<dyn ModelProvider> = Arc::new(
        crate::model::HttpModelProvider::new(
            crate::model::client()?,
            &url,
            model.api.unwrap_or_default(),
            model.name.clone(),
            model.api_key()?,
        )
        .with_max_retries(3),
    );
    let action_space = match opts.action_space {
        Some(space) => space,
        None => settings
            .action_space
            .as_deref()
            .map(str::parse::<ActionSpaceArg>)
            .transpose()
            .map_err(|e| anyhow::anyhow!("config action_space: {e}"))?
            .unwrap_or_default(),
    };
    let system_prompt = agent_settings.resolve_system_prompt(
        opts.system_prompt,
        opts.system_prompt_file,
        DEFAULT_SYSTEM_PROMPT,
    )?;
    let plan = opts.plan || agent_settings.plan.unwrap_or(false);
    let shell_enabled = agent_settings.shell_enabled.unwrap_or(true);
    let reasoning_effort = opts
        .reasoning_effort
        .map(str::to_owned)
        .or(agent_settings.reasoning_effort);

    let effective_mode = if opts.yolo {
        RunMode::Yolo
    } else if opts.confirm {
        RunMode::Confirm
    } else if let Some(m) = opts.mode {
        m
    } else if let Some(m) = agent_settings.mode {
        m
    } else if opts.is_chat && std::io::stdin().is_terminal() {
        RunMode::Confirm
    } else {
        RunMode::Yolo
    };

    // Before the components: a bad -c/-r or mount fails without the registry compile.
    let session_plan = SessionPlan::new(
        opts.session,
        opts.ephemeral,
        opts.continue_latest,
        opts.resume,
        &workspace_dir,
    )?;
    let mut extra_mounts = Vec::with_capacity(mount_specs.len());
    for spec in &mount_specs {
        extra_mounts.push(spec.to_extra_mount()?);
    }

    let components = crate::components::resolve(
        opts.components,
        settings.components.as_deref(),
        &workspace_dir,
    )?;
    let registry =
        Registry::load_cached(&components, crate::paths::compiled_cache_dir().as_deref())?;
    let agent_bytes = std::fs::read(components.join(AGENT))?;

    let mode = Arc::new(ModeState::new(effective_mode));
    let stdin = StdinRouter::new(mode.clone(), !opts.is_chat);
    stdin.spawn_stdin_reader();
    let interrupt = Arc::new(Interrupt::default());
    tokio::spawn(interrupt.clone().listen());

    let rates = pricing_for_model(&model)?;
    if let Some(limit) = run_limits.cost_limit_usd {
        anyhow::ensure!(limit.is_finite() && limit >= 0., "invalid cost limit");
        anyhow::ensure!(
            rates.is_some(),
            "cost limit requires known pricing. Configure input_cost_per_mtok and output_cost_per_mtok for this model"
        );
    }
    let cost = Arc::new(CostTracker::with_rates(rates, run_limits.cost_limit_usd));
    let trajectory_path = match opts.output {
        Some(p) => Some(p.to_path_buf()),
        None => agent_settings.trajectory_dir.map(|dir| {
            let id = session_plan
                .session_id()
                .map(str::to_owned)
                .unwrap_or_else(Sessions::new_id);
            dir.join(format!("{id}.traj.json"))
        }),
    };

    let sink = Arc::new(
        CliEventSink::new(opts.format, cost.clone())
            .retain_events(opts.is_chat || trajectory_path.is_some())
            .with_journal(trajectory_path.as_deref())?,
    );
    let control: Arc<dyn ControlSource> = Arc::new(CliControls {
        stdin: stdin.clone(),
        interrupt: interrupt.clone(),
        cost: cost.clone(),
    });

    let limits = Limits {
        epoch_deadline: Duration::from_secs(run_limits.deadline_secs),
        memory_bytes: (run_limits.memory_mb as usize).saturating_mul(1024 * 1024),
    };
    let git_remote: Arc<dyn GitRemote> = Arc::new(HttpGitRemote::new(
        crate::git::client()?,
        git_remotes.policies,
    ));
    let has_http = !http_egress.is_empty();
    let http_handler: Arc<dyn HttpHandler> = if has_http {
        Arc::new(http_egress.policy)
    } else {
        Arc::new(DefaultHttpHandler)
    };

    let has_mcp = !mcp_servers.servers.is_empty();
    // `js.wasm` statically imports `molecule:tools/call` and
    // `wasi:http/outgoing-handler`. Link both unconditionally in the CLI
    // embedder while keeping runtime access fail-closed (`DefaultHttpHandler`
    // denies all egress when `[[http]]` is omitted; `tool_provider: None`
    // exposes zero tools when `[[mcp]]` is omitted).
    let mut command_caps: HashMap<String, CommandCapabilities> = HashMap::new();
    for cmd in ["js", "bun", "node", "tool"] {
        command_caps.insert(
            cmd.to_owned(),
            CommandCapabilities {
                tools_call: true,
                http_outgoing: true,
                ..CommandCapabilities::default()
            },
        );
    }

    let pending_mrtr: Arc<Mutex<Option<PendingMrtr>>> = Arc::new(Mutex::new(None));
    let mcp = if has_mcp {
        Some(Arc::new(
            McpToolProvider::new(
                Arc::new(StaticServerSource::new(mcp_servers.servers)),
                McpScope::default(),
                Arc::new(McpToolCache::default()),
            )
            .with_skills_dir(opts.skills.map(Path::to_path_buf)),
        ))
    } else {
        None
    };

    let human = registry.get("bash").is_some().then(|| {
        Arc::new(HumanSandbox {
            registry: registry.clone(),
            work_dir: workspace_dir.clone(),
            extra_mounts: extra_mounts.clone(),
            skills_dir: opts.skills.map(Path::to_path_buf),
            limits,
            git_remote: git_remote.clone(),
            http_handler: http_handler.clone(),
            tool_provider: mcp.as_ref().map(|m| {
                Arc::new(CommandMcpTools(m.clone())) as Arc<dyn molecule_host::hooks::ToolProvider>
            }),
            command_capabilities: command_caps.clone(),
        })
    });

    let policy: Arc<dyn PolicyHook> = Arc::new(InteractivePolicy::new(
        mode.clone(),
        &agent_settings.auto_approve,
        stdin.clone(),
        interrupt.clone(),
        human.clone(),
    )?);

    let mut config = HostConfig::new(registry.clone())
        .limits(limits)
        .shell_enabled(shell_enabled)
        .model_provider(provider)
        .event_sink(sink.clone() as Arc<dyn EventSink>)
        .control_source(control.clone())
        .policy_hook(policy.clone())
        .spawn_policy(SpawnPolicy {
            max_depth: subagents.max_depth,
            max_concurrency: subagents.max_concurrency,
        })
        .git_remote(git_remote)
        .http_handler(http_handler.clone());

    if let Some(router) = configured_skill_router()? {
        config = config.skill_router(router);
    }

    for (cmd, caps) in &command_caps {
        config = config.command_capability(cmd.clone(), *caps);
    }

    if let Some(mcp_provider) = &mcp {
        let code_mode = registry.get("js").is_some().then(|| CodeModeContext {
            registry: registry.clone(),
            work_dir: workspace_dir.clone(),
            extra_mounts: extra_mounts.clone(),
            env: Vec::new(),
            limits,
            policy: policy.clone(),
            control: control.clone(),
            http_handler: http_handler.clone(),
            workspace_alias: false,
        });
        let quiet = opts.format == OutputFormat::Quiet;
        let progress_cb = Arc::new(move |ev: molecule_mcp::ProgressEvent| {
            if !quiet {
                eprintln!("[{}] {}", ev.source, ev.text);
            }
        });
        let mrtr_slot = pending_mrtr.clone();
        let elicit_cb = Arc::new(move |pending: PendingMrtr| {
            *mrtr_slot
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(pending);
        });
        mcp_provider.set_turn_context(Some(progress_cb), None, code_mode, Some(elicit_cb));
        config = config.tool_provider(Arc::new(SharedMcpTools(mcp_provider.clone())));
    }

    let jobs = if opts.is_chat {
        let j = SessionJobs::new();
        config = config
            .jobs(j.clone())
            .job_deadline(Instant::now() + Duration::from_secs(run_limits.deadline_secs * 4));
        Some(j)
    } else {
        None
    };

    let host = Host::new(config);
    let agent_config = AgentConfig {
        system_prompt,
        action_space: match action_space {
            ActionSpaceArg::Tools => ActionSpace::Tools,
            ActionSpaceArg::Bash => ActionSpace::Bash,
        },
        shell_enabled,
        limits: AgentLimits {
            max_turns: run_limits.max_turns,
            deadline_ms: run_limits.deadline_secs.saturating_mul(1_000),
            context_window: run_limits.context_window,
            spawn_depth_remaining: subagents.max_depth,
            spawn_max_concurrency: subagents.max_concurrency,
            child_max_turns: None,
        },
        answer_schema: None,
        plan,
        reasoning_effort,
        cache_key: None,
        answer_repair_attempts: None,
        max_identical_failures: None,
    };

    Ok(PreparedRuntime {
        host,
        agent_bytes,
        workspace_dir,
        skills_dir: opts.skills.map(Path::to_path_buf),
        extra_mounts,
        agent_config,
        session_plan,
        mode,
        stdin,
        interrupt,
        cost,
        sink,
        human,
        mcp,
        pending_mrtr,
        jobs,
        model_name: model.name,
        action_space,
        trajectory_path,
    })
}

impl PreparedRuntime {
    fn build_workspace(&self) -> Workspace {
        let mut ws = Workspace::new(self.workspace_dir.clone(), WorkspaceMode::ReadWrite)
            .with_skills_dir(self.skills_dir.clone());
        for m in &self.extra_mounts {
            ws = ws.with_mount(m.clone());
        }
        ws
    }

    async fn maybe_resume_mrtr(&self) -> Option<String> {
        let pending = self
            .pending_mrtr
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()?;
        let mcp = self.mcp.as_ref()?;
        let answer = prompt_mrtr_elicitation(&pending, &self.stdin).await?;
        match mcp.resume_pending_mrtr(&pending, &answer).await {
            Ok(out) => Some(format!(
                "[Resumed MCP tool {}/{} with user input]\n{}",
                pending.server, pending.tool, out.text
            )),
            Err(err) => Some(format!(
                "[Resuming MCP tool {}/{} failed: {err}]",
                pending.server, pending.tool
            )),
        }
    }
}

/// Runs `molecule run` and returns the agent status.
async fn run_args(args: &Args) -> anyhow::Result<Option<Status>> {
    let format = if args.json {
        OutputFormat::Json
    } else if args.quiet {
        OutputFormat::Quiet
    } else {
        OutputFormat::Pretty
    };
    let opts = CommonOpts {
        model: args.model.as_deref(),
        model_name: args.model_name.as_deref(),
        api: args.api,
        api_key_env: args.api_key_env.as_deref(),
        workspace: args.workspace.as_deref(),
        continue_latest: args.continue_latest,
        resume: args.resume.as_deref(),
        ephemeral: args.ephemeral,
        session: args.session.as_deref(),
        config: args.config.as_deref(),
        components: args.components.as_deref(),
        skills: args.skills.as_deref(),
        action_space: args.action_space,
        mode: args.mode,
        yolo: args.yolo,
        confirm: args.confirm,
        max_turns: args.max_turns,
        timeout: args.timeout,
        context_window: args.context_window,
        cost_limit: args.cost_limit,
        system_prompt: args.system_prompt.as_deref(),
        system_prompt_file: args.system_prompt_file.as_deref(),
        plan: args.plan,
        reasoning_effort: args.reasoning_effort.as_deref(),
        mounts: &args.mounts,
        output: args.output.as_deref(),
        format,
        is_chat: false,
    };

    let rt = prepare_runtime(&opts)?;
    let mut session_bytes = rt.session_plan.load()?;
    let mut input = args.task.clone();

    let outcome = loop {
        let request = RunRequest {
            input: input.clone(),
            config: rt.agent_config.clone(),
            session: session_bytes.clone(),
        };
        let handle = rt
            .host
            .run_agent(&rt.agent_bytes, rt.build_workspace(), request);
        let outcome = handle.join().await?;
        if !outcome.session.is_empty() {
            session_bytes = Some(outcome.session.clone());
        }
        // If an MCP tool paused for interactive MRTR elicitation and we have a
        // terminal/stdin to answer, collect it and continue seamlessly.
        if let Some(resumed) = rt.maybe_resume_mrtr().await {
            input = resumed;
            continue;
        }
        break outcome;
    };

    rt.session_plan.save(&args.task, &outcome.session)?;

    let meta = TrajectoryMeta {
        workspace: rt.workspace_dir.display().to_string(),
        model: rt.model_name.clone(),
        action_space: rt.action_space.to_string(),
        mode: rt.mode.get().to_string(),
        task: args.task.clone(),
        status: outcome.status,
        answer: outcome.answer.clone(),
        session_id: rt.session_plan.session_id().map(str::to_owned),
    };
    if let Some(traj_path) = &rt.trajectory_path {
        rt.sink.persist(traj_path, meta.clone(), true)?;
        if format == OutputFormat::Pretty {
            eprintln!("trajectory {}", traj_path.display());
        }
    }

    if format == OutputFormat::Json {
        let summary = json!({
            "status": status_text(&outcome.status),
            "answer": outcome.answer,
            "session_id": rt.session_plan.session_id(),
            "usage": rt.cost.snapshot(),
            "trajectory": rt.trajectory_path.as_ref().map(|p| p.display().to_string()),
        });
        let mut stdout = std::io::stdout().lock();
        writeln!(stdout, "{}", serde_json::to_string_pretty(&summary)?)?;
        stdout.flush()?;
    } else if matches!(outcome.status, Status::Completed) && !outcome.answer.is_empty() {
        let mut stdout = std::io::stdout().lock();
        writeln!(stdout, "{}", outcome.answer)?;
        stdout.flush()?;
    }

    if !matches!(outcome.status, Status::Completed) && format != OutputFormat::Json {
        eprintln!("run ended: {}", status_text(&outcome.status));
    }
    Ok(Some(outcome.status))
}

/// Interactive REPL (`molecule chat`): multi-turn conversation with live
/// `/c` confirm, `/y` yolo, `/u` human sandbox shell, `!<cmd>`, `/usage`,
/// `/save`, `/clear`, and interactive MCP MRTR elicitation prompts.
async fn run_chat(args: &ChatArgs) -> anyhow::Result<()> {
    let format = if args.quiet {
        OutputFormat::Quiet
    } else {
        OutputFormat::Pretty
    };
    let opts = CommonOpts {
        model: args.model.as_deref(),
        model_name: args.model_name.as_deref(),
        api: args.api,
        api_key_env: args.api_key_env.as_deref(),
        workspace: args.workspace.as_deref(),
        continue_latest: args.continue_latest,
        resume: args.resume.as_deref(),
        ephemeral: args.ephemeral,
        session: args.session.as_deref(),
        config: args.config.as_deref(),
        components: args.components.as_deref(),
        skills: args.skills.as_deref(),
        action_space: args.action_space,
        mode: args.mode,
        yolo: args.yolo,
        confirm: args.confirm,
        max_turns: args.max_turns,
        timeout: args.timeout,
        context_window: args.context_window,
        cost_limit: args.cost_limit,
        system_prompt: args.system_prompt.as_deref(),
        system_prompt_file: args.system_prompt_file.as_deref(),
        plan: args.plan,
        reasoning_effort: args.reasoning_effort.as_deref(),
        mounts: &args.mounts,
        output: args.output.as_deref(),
        format,
        is_chat: true,
    };

    let rt = prepare_runtime(&opts)?;
    let mut session_bytes = rt.session_plan.load()?;
    let mut first_task_label: Option<String> = None;
    let mut last_status = Status::Completed;
    let mut last_answer = String::new();
    let mut pending_input = args.task.clone();

    if format != OutputFormat::Quiet {
        eprintln!(
            "molecule chat — workspace: {} | mode: {} | /help for commands",
            rt.workspace_dir.display(),
            rt.mode.get()
        );
    }

    loop {
        let user_line = if let Some(initial) = pending_input.take() {
            initial
        } else {
            rt.stdin.set_route_to_steers(false);
            eprint!("\nmolecule [{}]> ", rt.mode.get());
            let _ = std::io::stderr().flush();
            let Some(line) = rt.stdin.read_line().await else {
                break;
            };
            line
        };

        let trimmed = user_line.trim();
        if trimmed.is_empty() {
            continue;
        }

        // Slash commands and `!cmd` sandbox shorthand
        if let Some(cmd) = trimmed.strip_prefix('!') {
            let cmd = cmd.trim();
            if !cmd.is_empty() {
                if let Some(human) = &rt.human {
                    match human.run_bash(cmd).await {
                        Ok((code, stdout, stderr)) => {
                            if !stdout.is_empty() {
                                print!("{stdout}");
                                if !stdout.ends_with('\n') {
                                    println!();
                                }
                            }
                            if !stderr.is_empty() {
                                eprint!("{stderr}");
                                if !stderr.ends_with('\n') {
                                    eprintln!();
                                }
                            }
                            if code != 0 {
                                eprintln!("[exit {code}]");
                            }
                        }
                        Err(err) => eprintln!("[sandbox error] {err:#}"),
                    }
                } else {
                    eprintln!("[human] bash component not available in this registry");
                }
            }
            continue;
        }

        match trimmed {
            "/exit" | "/quit" | "/q" => break,
            "/y" | "/yolo" => {
                rt.mode.set(RunMode::Yolo);
                eprintln!("[mode] switched to yolo");
                continue;
            }
            "/c" | "/confirm" => {
                rt.mode.set(RunMode::Confirm);
                eprintln!("[mode] switched to confirm");
                continue;
            }
            "/u" | "/human" => {
                if let Some(human) = &rt.human {
                    if let Some(new_mode) = human.interactive_loop(&rt.stdin).await {
                        rt.mode.set(new_mode);
                        eprintln!("[mode] switched to {new_mode}");
                    }
                } else {
                    eprintln!("[human] bash component not available in this registry");
                }
                continue;
            }
            "/mode" => {
                eprintln!("[mode] {}", rt.mode.get());
                continue;
            }
            "/usage" | "/cost" => {
                let snap = rt.cost.snapshot();
                let limit_str = snap
                    .cost_limit_usd
                    .map(|l| format!(" / ${l:.4} limit"))
                    .unwrap_or_default();
                eprintln!(
                    "[usage] {} turns | {} in, {} out | est. {}{limit_str}",
                    snap.turns,
                    snap.input_tokens,
                    snap.output_tokens,
                    snap.cost_usd
                        .map(|v| format!("${v:.4}"))
                        .unwrap_or_else(|| "unknown".into())
                );
                continue;
            }
            "/clear" => {
                session_bytes = None;
                eprintln!("[session] cleared conversation state");
                continue;
            }
            "/help" => {
                eprintln!(
                    "Commands:\n  /c, /confirm      ask before mutating tool calls\n  /y, /yolo         execute tool calls immediately\n  /u, /human        open sandboxed Wasm bash shell over /work\n  !<cmd>            run one sandboxed bash command over /work\n  /mode             show current execution mode\n  /usage, /cost     show token usage and estimated USD spend\n  /save [FILE]      save trajectory JSON\n  /clear            clear in-memory conversation history\n  /exit, /quit, /q  end chat session"
                );
                continue;
            }
            s if s == "/save" || s.starts_with("/save ") => {
                let arg = s.strip_prefix("/save").unwrap().trim();
                let dest = if !arg.is_empty() {
                    PathBuf::from(arg)
                } else if let Some(p) = &rt.trajectory_path {
                    p.clone()
                } else {
                    let id = rt
                        .session_plan
                        .session_id()
                        .map(str::to_owned)
                        .unwrap_or_else(Sessions::new_id);
                    crate::paths::trajectories_dir()
                        .unwrap_or_else(|| rt.workspace_dir.clone())
                        .join(format!("{id}.traj.json"))
                };
                let meta = TrajectoryMeta {
                    workspace: rt.workspace_dir.display().to_string(),
                    model: rt.model_name.clone(),
                    action_space: rt.action_space.to_string(),
                    mode: rt.mode.get().to_string(),
                    task: first_task_label.clone().unwrap_or_default(),
                    status: last_status,
                    answer: last_answer.clone(),
                    session_id: rt.session_plan.session_id().map(str::to_owned),
                };
                rt.sink.persist(&dest, meta, false)?;
                eprintln!("[trajectory] saved to {}", dest.display());
                continue;
            }
            _ => {}
        }

        if first_task_label.is_none() {
            first_task_label = Some(trimmed.to_owned());
        }

        rt.interrupt.reset_for_turn();
        rt.cost.reset_delivery();
        rt.stdin.set_route_to_steers(true);

        let mut turn_input = trimmed.to_owned();
        loop {
            let request = RunRequest {
                input: turn_input.clone(),
                config: rt.agent_config.clone(),
                session: session_bytes.clone(),
            };
            let handle = rt
                .host
                .run_agent(&rt.agent_bytes, rt.build_workspace(), request);
            let outcome = handle.join().await?;
            if let Some(jobs) = &rt.jobs {
                jobs.end_reply().await;
            }
            last_status = outcome.status;
            last_answer = outcome.answer.clone();
            if !outcome.session.is_empty() {
                session_bytes = Some(outcome.session.clone());
                rt.session_plan.save(
                    first_task_label.as_deref().unwrap_or(trimmed),
                    &outcome.session,
                )?;
            }
            if matches!(outcome.status, Status::Completed) && !outcome.answer.is_empty() {
                // On an interactive TTY in Pretty mode, the answer was already
                // streamed cleanly to the terminal; print to stdout when piped
                // or in --quiet mode.
                if format == OutputFormat::Quiet || !std::io::stdout().is_terminal() {
                    let mut stdout = std::io::stdout().lock();
                    writeln!(stdout, "{}", outcome.answer)?;
                    stdout.flush()?;
                }
            } else if !matches!(outcome.status, Status::Completed) {
                eprintln!("turn ended: {}", status_text(&outcome.status));
            }

            if let Some(resumed) = rt.maybe_resume_mrtr().await {
                turn_input = resumed;
                continue;
            }
            break;
        }
    }

    if let Some(jobs) = &rt.jobs {
        jobs.stop_session().await;
    }

    if let Some(traj_path) = &rt.trajectory_path {
        let meta = TrajectoryMeta {
            workspace: rt.workspace_dir.display().to_string(),
            model: rt.model_name.clone(),
            action_space: rt.action_space.to_string(),
            mode: rt.mode.get().to_string(),
            task: first_task_label.unwrap_or_default(),
            status: last_status,
            answer: last_answer,
            session_id: rt.session_plan.session_id().map(str::to_owned),
        };
        rt.sink.persist(traj_path, meta, true)?;
        if format != OutputFormat::Quiet {
            eprintln!("trajectory {}", traj_path.display());
        }
    }

    Ok(())
}

/// `molecule config show`: prints resolved configuration with every secret
/// redacted.
fn show_config(args: &ConfigShowArgs) -> anyhow::Result<()> {
    let config_path = match &args.config {
        Some(p) => Some(p.clone()),
        None => crate::paths::config_file().filter(|p| p.exists()),
    };
    let mut model = ModelConfig::load(args.config.as_deref())?;
    model.apply_env_defaults();
    let agent = AgentSettings::load(args.config.as_deref())?;
    let limits = RunLimits::load(args.config.as_deref())?;
    let subagents = Subagents::load(args.config.as_deref())?;
    let git = GitRemotes::load(args.config.as_deref())?;
    let http = HttpEgressConfig::load(args.config.as_deref())?;
    let mounts = ExtraMounts::load(args.config.as_deref())?;
    let mcp = McpServers::load(args.config.as_deref())?;
    let settings = RunSettings::load(args.config.as_deref())?;
    let rates = pricing_for_model(&model)?
        .map(|r| {
            format!(
                "${}/M in, ${}/M out, ${}/M cache read, ${}/M cache write",
                r.input, r.output, r.cached, r.write
            )
        })
        .unwrap_or_else(|| "unknown".into());
    let mut out = std::io::stdout().lock();
    writeln!(
        out,
        "config:       {}",
        config_path
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "<none (using defaults)>".to_owned())
    )?;
    writeln!(
        out,
        "components:   {}",
        settings
            .components
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "<auto>".to_owned())
    )?;
    writeln!(
        out,
        "action_space: {}",
        settings.action_space.as_deref().unwrap_or("bash")
    )?;
    writeln!(
        out,
        "model:        {} (name: {}, api: {}, key: {}, rates: {rates})",
        model.url.as_deref().unwrap_or("<unset>"),
        model.name.as_deref().unwrap_or("<default>"),
        model.api.unwrap_or_default(),
        if let Some(env) = &model.api_key_env {
            format!("env:{env} [redacted]")
        } else if model.api_key_command.is_some() {
            "command [redacted]".to_owned()
        } else {
            "<none>".to_owned()
        }
    )?;
    writeln!(
        out,
        "agent:        mode={}, plan={}, reasoning_effort={}, auto_approve={}",
        agent
            .mode
            .map(|m| m.to_string())
            .unwrap_or_else(|| "<default>".to_owned()),
        agent.plan.unwrap_or(false),
        agent.reasoning_effort.as_deref().unwrap_or("<none>"),
        agent.auto_approve.len()
    )?;
    writeln!(
        out,
        "limits:       max_turns={}, timeout={}s, context_window={}, cost_limit={}, memory={}MiB",
        limits.max_turns,
        limits.deadline_secs,
        limits.context_window,
        limits
            .cost_limit_usd
            .map(|c| format!("${c:.4}"))
            .unwrap_or_else(|| "<none>".to_owned()),
        limits.memory_mb
    )?;
    writeln!(
        out,
        "subagents:    max_depth={}, max_concurrency={}",
        subagents.max_depth, subagents.max_concurrency
    )?;
    writeln!(out, "git.remotes:  {} rule(s)", git.policies.len())?;
    for r in &git.policies {
        writeln!(
            out,
            "  - {} (auth: {})",
            r.url_prefix,
            if r.token.is_some() {
                "configured [redacted]"
            } else {
                "none"
            }
        )?;
    }
    writeln!(out, "http:         {} rule(s)", http.descriptions.len())?;
    for d in &http.descriptions {
        writeln!(out, "  - {d}")?;
    }
    writeln!(out, "mounts:       {} mount(s)", mounts.mounts.len())?;
    for m in &mounts.mounts {
        writeln!(
            out,
            "  - {} -> {} ({:?})",
            m.host.display(),
            m.guest,
            m.mode
        )?;
    }
    writeln!(out, "mcp:          {} server(s)", mcp.servers.len())?;
    for s in &mcp.servers {
        writeln!(
            out,
            "  - {} ({}, auth: {}, tools: {})",
            s.name,
            s.upstream,
            if s.credential.is_some() {
                "configured [redacted]"
            } else {
                "none"
            },
            s.allowed_tools
                .as_ref()
                .map(|t| t.join(", "))
                .unwrap_or_else(|| "*".to_owned())
        )?;
    }
    out.flush()?;
    Ok(())
}

/// Where a run's session comes from and goes to.
enum SessionPlan {
    /// `--session FILE`.
    File(FileSessionStore),
    /// A saved session of the workspace: a new one, or the one `-c`/`-r`
    /// picked. `--ephemeral` reads it but writes nothing back.
    Saved {
        sessions: Sessions,
        id: String,
        resumed: bool,
        persist: bool,
    },
    /// `--ephemeral` with nothing to resume.
    Fresh,
}

impl SessionPlan {
    fn new(
        session_file: Option<&Path>,
        ephemeral: bool,
        continue_latest: bool,
        resume: Option<&str>,
        workspace: &Path,
    ) -> anyhow::Result<Self> {
        if let Some(file) = session_file {
            return Ok(Self::File(FileSessionStore::new(Some(file.to_path_buf()))));
        }
        if ephemeral && !continue_latest && resume.is_none() {
            return Ok(Self::Fresh);
        }
        let sessions = Sessions::for_workspace(workspace)?;
        let (id, resumed) = if continue_latest {
            let id = sessions.latest()?.ok_or_else(|| {
                anyhow::anyhow!(
                    "no saved session for {}; run without -c to start one",
                    sessions.workspace().display()
                )
            })?;
            (id, true)
        } else if let Some(id) = resume {
            anyhow::ensure!(
                sessions.exists(id),
                "no session {id} for {}; `molecule sessions` lists them",
                sessions.workspace().display()
            );
            (id.to_owned(), true)
        } else {
            (Sessions::new_id(), false)
        };
        Ok(Self::Saved {
            sessions,
            id,
            resumed,
            persist: !ephemeral,
        })
    }

    fn session_id(&self) -> Option<&str> {
        match self {
            Self::Saved { id, .. } => Some(id),
            Self::File(_) | Self::Fresh => None,
        }
    }

    fn load(&self) -> anyhow::Result<Option<Vec<u8>>> {
        match self {
            Self::File(store) => Ok(store.load_latest()),
            Self::Saved {
                sessions,
                id,
                resumed: true,
                ..
            } => sessions.load(id).map(Some),
            Self::Saved { .. } | Self::Fresh => Ok(None),
        }
    }

    fn save(&self, task: &str, state: &[u8]) -> anyhow::Result<()> {
        match self {
            Self::File(store) => store.save_latest(state),
            Self::Saved {
                sessions,
                id,
                persist: true,
                ..
            } => {
                sessions.save(id, task, state)?;
                if !state.is_empty() {
                    eprintln!("session {id}");
                }
                Ok(())
            }
            Self::Saved { .. } | Self::Fresh => Ok(()),
        }
    }
}

/// `molecule sessions`: one line per session, `ID  UPDATED  TASK`.
fn list_sessions(args: &SessionsArgs) -> anyhow::Result<()> {
    let workspace = match &args.workspace {
        Some(dir) => dir.clone(),
        None => std::env::current_dir()?,
    };
    let sessions = Sessions::for_workspace(&workspace)?;
    let listed = sessions.list()?;
    if listed.is_empty() {
        eprintln!("no saved sessions for {}", sessions.workspace().display());
        return Ok(());
    }
    let mut stdout = std::io::stdout().lock();
    for info in listed {
        let task = info.task.lines().next().unwrap_or_default();
        let task: String = task.chars().take(80).collect();
        writeln!(
            stdout,
            "{}  updated {}  {task}",
            info.id,
            crate::sessions::utc_stamp(info.updated)
        )?;
    }
    Ok(())
}

/// `molecule components update`.
async fn update_components(args: &UpdateArgs) -> anyhow::Result<()> {
    let settings = RunSettings::load(args.config.as_deref())?;
    let dir = crate::components::dir(args.dir.as_deref(), settings.components.as_deref())?;
    let installed = crate::components::update(&crate::model::client()?, &args.from, &dir).await?;
    println!(
        "installed {} files into {} ({} changed)",
        installed.files.len(),
        installed.dir.display(),
        installed.changed.len()
    );
    for name in &installed.changed {
        println!("  updated {name}");
    }
    Ok(())
}

fn status_text(status: &Status) -> &'static str {
    match status {
        Status::Completed => "completed",
        Status::Canceled => "canceled",
        Status::Failed => "failed",
        Status::Stuck => "stuck",
        Status::MaxTurns => "max-turns",
        Status::Deadline => "deadline",
    }
}

/// Writes `bytes` to `path` via a sibling temp file, so a killed run cannot
/// leave a half-written session or trajectory blob behind.
pub(crate) fn atomic_write(path: &Path, bytes: &[u8]) -> anyhow::Result<()> {
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// The `--session` file, one file per conversation: without `--session` a run
/// starts fresh; with it the stored blob is resumed and the returned state is
/// written back through atomic replace.
#[derive(Debug, Clone, Default)]
pub struct FileSessionStore {
    path: Option<PathBuf>,
}

impl FileSessionStore {
    /// A store backed by `path`, or no file at all when `None`.
    pub fn new(path: Option<PathBuf>) -> Self {
        Self { path }
    }

    /// The blob stored by a previous run, if any.
    pub fn load_latest(&self) -> Option<Vec<u8>> {
        std::fs::read(self.path.as_ref()?).ok()
    }

    /// Stores the blob a run returned. An empty blob means the run produced no
    /// session; the old file is kept so a failed run cannot erase one.
    pub fn save_latest(&self, session: &[u8]) -> anyhow::Result<()> {
        let Some(path) = &self.path else {
            return Ok(());
        };
        if session.is_empty() {
            return Ok(());
        }
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        atomic_write(path, session)
    }
}

#[async_trait::async_trait]
impl SessionStore for FileSessionStore {
    async fn load(&self, _conversation_id: &str) -> anyhow::Result<Option<Vec<u8>>> {
        Ok(self.load_latest())
    }

    async fn save(&self, _conversation_id: &str, session: &[u8]) -> anyhow::Result<()> {
        self.save_latest(session)
    }
}
