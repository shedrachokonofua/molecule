//! `molecule`: the reference embedder.
//!
//! `molecule run` wires the flags and config file into a
//! [`molecule_host::Host`], prints the agent's deltas inline to stderr, feeds
//! stdin lines to the run as steers, and prints the answer to stdout. Every
//! run is saved as a session of its workspace unless `--ephemeral` or
//! `--session FILE` is given; `-c` continues the latest one, `-r ID` a chosen
//! one. `molecule sessions` lists them and `molecule components update`
//! installs the components a run loads.

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};

use clap::Parser;
use molecule_host::hooks::{
    ActionSpace, AgentConfig, AgentLimits, CommandCapabilities, Control, ControlSource, Event,
    HostConfig, PolicyHook, PolicyVerdict, RunRequest, SessionStore, SpawnPolicy, Status, ToolCall,
};
use molecule_host::http::DefaultHttpHandler;
use molecule_host::limits::Limits;
use molecule_host::registry::Registry;
use molecule_host::run::Host;
use molecule_host::workspace::{Workspace, WorkspaceMode};
use molecule_mcp::{
    CodeModeContext, McpScope, McpToolCache, McpToolProvider, SharedMcpTools, StaticServerSource,
};

use crate::components::AGENT;
use crate::config::{GitRemotes, McpServers, ModelConfig, RunSettings, Subagents};
use crate::git::HttpGitRemote;
use crate::sessions::Sessions;

/// The default prompt when the embedder configures none: the reference
/// embedder is a general agent over the workspace.
const DEFAULT_SYSTEM_PROMPT: &str = "You are a careful coding agent working in the workspace at /work. Use your tools to complete the task, verify your work, and answer concisely.";

/// `molecule`: a reference embedder for molecule agents.
#[derive(Debug, Parser)]
#[command(name = "molecule", version, about = "Run molecule agents")]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Debug, clap::Subcommand)]
pub enum Command {
    /// Run an agent on a task in a workspace.
    Run(Args),
    /// List the saved sessions of a workspace, the latest first.
    Sessions(SessionsArgs),
    /// Manage the components `molecule run` loads.
    #[command(subcommand)]
    Components(ComponentsCommand),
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
    /// Install the components molecule's CI built on `main`.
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
        Command::Sessions(args) => list_sessions(&args)?,
        Command::Components(ComponentsCommand::Update(args)) => {
            runtime.block_on(update_components(&args))?;
        }
    }
    Ok(())
}

/// Runs the parsed command and returns the agent status. `None` means the run
/// failed before the agent started; `Some` is how the agent's run ended.
async fn run_args(args: &Args) -> anyhow::Result<Option<Status>> {
    let workspace_dir = match &args.workspace {
        Some(dir) => dir.clone(),
        None => std::env::current_dir()?,
    };
    let mut model = ModelConfig::load(args.config.as_deref())?;
    let subagents = Subagents::load(args.config.as_deref())?;
    let git_remotes = GitRemotes::load(args.config.as_deref())?;
    let mcp_servers = McpServers::load(args.config.as_deref())?;
    let settings = RunSettings::load(args.config.as_deref())?;
    model.override_with(
        args.model.clone(),
        args.model_name.clone(),
        args.api,
        args.api_key_env.clone(),
    );
    let url = model.require_url()?.to_string();
    let provider = crate::model::provider_with_key(
        crate::model::client()?,
        &url,
        model.api.unwrap_or_default(),
        model.name.clone(),
        model.api_key()?,
    );
    let action_space = match args.action_space {
        Some(space) => space,
        None => settings
            .action_space
            .as_deref()
            .map(str::parse::<ActionSpaceArg>)
            .transpose()
            .map_err(|e| anyhow::anyhow!("config action_space: {e}"))?
            .unwrap_or_default(),
    };

    // Before the components: a bad -c/-r fails without the registry compile.
    let session = SessionPlan::new(args, &workspace_dir)?;

    let components = crate::components::resolve(
        args.components.as_deref(),
        settings.components.as_deref(),
        &workspace_dir,
    )?;
    let registry =
        Registry::load_cached(&components, crate::paths::compiled_cache_dir().as_deref())?;
    let agent_bytes = std::fs::read(components.join(AGENT))?;

    let steer = Arc::new(StdinSteer::default());
    steer.spawn_reader();
    let interrupt = Arc::new(Interrupt::default());
    tokio::spawn(interrupt.clone().listen());

    let control: Arc<dyn ControlSource> = Arc::new(Controls {
        steer: steer.clone(),
        interrupt: interrupt.clone(),
    });

    let limits = Limits {
        epoch_deadline: std::time::Duration::from_secs(900),
        memory_bytes: 1024 * 1024 * 1024,
    };
    let policy: Arc<dyn PolicyHook> = Arc::new(Allow);
    let mut config = HostConfig::new(registry.clone())
        .limits(limits)
        .model_provider(provider)
        .event_sink(Arc::new(StderrSink::default()))
        .control_source(control.clone())
        .policy_hook(policy.clone())
        .spawn_policy(SpawnPolicy {
            max_depth: subagents.max_depth,
            max_concurrency: subagents.max_concurrency,
        })
        .git_remote(Arc::new(HttpGitRemote::new(
            crate::git::client()?,
            git_remotes.policies,
        )));
    if !mcp_servers.servers.is_empty() {
        let mcp = Arc::new(
            McpToolProvider::new(
                Arc::new(StaticServerSource::new(mcp_servers.servers)),
                McpScope::default(),
                Arc::new(McpToolCache::default()),
            )
            .with_skills_dir(args.skills.clone()),
        );
        let code_mode = registry.get("js").is_some().then(|| CodeModeContext {
            registry: registry.clone(),
            work_dir: workspace_dir.clone(),
            extra_mounts: Vec::new(),
            env: Vec::new(),
            limits,
            policy: policy.clone(),
            control: control.clone(),
            http_handler: Arc::new(DefaultHttpHandler),
            workspace_alias: false,
        });
        let progress_cb = Arc::new(|ev: molecule_mcp::ProgressEvent| {
            eprintln!("[{}] {}", ev.source, ev.text);
        });
        mcp.set_turn_context(Some(progress_cb), None, code_mode, None);
        config = config.tool_provider(Arc::new(SharedMcpTools(mcp)));
        for cmd in ["js", "bun", "node", "tool"] {
            config = config.command_capability(
                cmd,
                CommandCapabilities {
                    tools_call: true,
                    ..CommandCapabilities::default()
                },
            );
        }
    }
    let host = Host::new(config);

    let workspace = match &args.skills {
        Some(dir) => Workspace::new(workspace_dir.clone(), WorkspaceMode::ReadWrite)
            .with_skills_dir(Some(dir.clone())),
        None => Workspace::new(workspace_dir.clone(), WorkspaceMode::ReadWrite),
    };

    let request = RunRequest {
        input: args.task.clone(),
        config: AgentConfig {
            system_prompt: DEFAULT_SYSTEM_PROMPT.to_string(),
            action_space: match action_space {
                ActionSpaceArg::Tools => ActionSpace::Tools,
                ActionSpaceArg::Bash => ActionSpace::Bash,
            },
            limits: AgentLimits {
                max_turns: 40,
                deadline_ms: 900_000,
                context_window: 200_000,
                spawn_depth_remaining: subagents.max_depth,
                spawn_max_concurrency: subagents.max_concurrency,
            },
            answer_schema: None,
            plan: false,
            reasoning_effort: None,
        },
        session: session.load()?,
    };

    let handle = host.run_agent(&agent_bytes, workspace, request);
    let outcome = handle.join().await?;
    if matches!(outcome.status, Status::Completed) && !outcome.answer.is_empty() {
        let mut stdout = std::io::stdout().lock();
        writeln!(stdout, "{}", outcome.answer)?;
        stdout.flush()?;
    }
    session.save(&args.task, &outcome.session)?;
    if !matches!(outcome.status, Status::Completed) {
        eprintln!("run ended: {}", status_text(&outcome.status));
    }
    Ok(Some(outcome.status))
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
    fn new(args: &Args, workspace: &Path) -> anyhow::Result<Self> {
        if let Some(file) = &args.session {
            return Ok(Self::File(FileSessionStore::new(Some(file.clone()))));
        }
        if args.ephemeral && !args.continue_latest && args.resume.is_none() {
            return Ok(Self::Fresh);
        }
        let sessions = Sessions::for_workspace(workspace)?;
        let (id, resumed) = if args.continue_latest {
            let id = sessions.latest()?.ok_or_else(|| {
                anyhow::anyhow!(
                    "no saved session for {}; run without -c to start one",
                    sessions.workspace().display()
                )
            })?;
            (id, true)
        } else if let Some(id) = &args.resume {
            anyhow::ensure!(
                sessions.exists(id),
                "no session {id} for {}; `molecule sessions` lists them",
                sessions.workspace().display()
            );
            (id.clone(), true)
        } else {
            (Sessions::new_id(), false)
        };
        Ok(Self::Saved {
            sessions,
            id,
            resumed,
            persist: !args.ephemeral,
        })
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
    }
}

/// Writes `bytes` to `path` via a sibling temp file, so a killed run cannot
/// leave a half-written session blob behind.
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

/// Tracks which delta block is being written inline, so a new block starts a
/// new stderr line.
#[derive(Default)]
struct StderrSink {
    open_block: AtomicI64,
}

impl StderrSink {
    fn write(&self, text: &str) {
        let mut stderr = std::io::stderr().lock();
        let _ = write!(stderr, "{text}");
        let _ = stderr.flush();
    }

    /// Ends an inline delta line before anything line-oriented.
    fn break_line(&self) {
        self.open_block.store(-1, Ordering::Relaxed);
        let mut stderr = std::io::stderr().lock();
        let _ = writeln!(stderr);
        let _ = stderr.flush();
    }
}

#[async_trait::async_trait]
impl molecule_host::hooks::EventSink for StderrSink {
    async fn emit(&self, _path: &str, event: Event) {
        match event {
            Event::Delta(d) => {
                let block = i64::from(d.block);
                if self.open_block.swap(block, Ordering::Relaxed) != block && block != -1 {
                    self.write("\n");
                }
                self.write(&d.text);
            }
            Event::Text(t) => {
                self.break_line();
                self.write(&format!("{}\n", t.text));
            }
            Event::Reasoning(t) => {
                self.break_line();
                self.write(&format!("reasoning: {}\n", t.text));
            }
            Event::ToolCall(c) => {
                self.break_line();
                self.write(&format!("tool call {} {}\n", c.name, c.args_json));
            }
            Event::ToolResult(r) => {
                self.break_line();
                self.write(&format!(
                    "tool result{} {}\n",
                    if r.is_error { " (error)" } else { "" },
                    r.output
                ));
            }
            Event::Plan(plan) => {
                self.break_line();
                self.write(&format!("plan:\n{plan}\n"));
            }
            Event::Usage(u) => {
                self.break_line();
                self.write(&format!(
                    "usage: {} in, {} out\n",
                    u.input_tokens, u.output_tokens
                ));
            }
            Event::Checkpoint(_) => {}
        }
    }
}

/// Policy hook that allows every tool call.
struct Allow;

#[async_trait::async_trait]
impl PolicyHook for Allow {
    async fn check(&self, _call: &ToolCall) -> anyhow::Result<PolicyVerdict> {
        Ok(PolicyVerdict::Allow)
    }
}

/// Stdin lines and the interrupt flag, handed to the run as one control source.
/// The agent polls control only between steps, so a cancel is applied at the
/// next step; the host's grace-period kill covers a step that never yields.
struct Controls {
    steer: Arc<StdinSteer>,
    interrupt: Arc<Interrupt>,
}

#[async_trait::async_trait]
impl ControlSource for Controls {
    async fn poll(&self) -> Vec<Control> {
        let mut out = self.steer.drain();
        if self.interrupt.take_cancel() {
            out.push(Control::Cancel("interrupted by user".to_string()));
        }
        out
    }
}

/// Every stdin line becomes a steer. The reader is a detached thread, not a
/// blocking task, so runtime shutdown never waits on a stdin that stays open.
#[derive(Default)]
struct StdinSteer {
    pending: std::sync::Mutex<Vec<String>>,
}

impl StdinSteer {
    fn spawn_reader(self: &Arc<Self>) {
        let steer = self.clone();
        std::thread::spawn(move || {
            use std::io::BufRead;
            for line in std::io::stdin().lock().lines() {
                let Ok(line) = line else { break };
                let line = line.trim().to_string();
                if !line.is_empty() {
                    steer.push(line);
                }
            }
        });
    }

    fn push(&self, line: String) {
        self.pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(line);
    }

    fn drain(&self) -> Vec<Control> {
        let mut pending = self
            .pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        std::mem::take(&mut *pending)
            .into_iter()
            .map(Control::Steer)
            .collect()
    }
}

/// Ctrl-C: the first press asks the run to cancel, delivered through control;
/// a second press kills the process, since a run stuck in a model stream has
/// no step boundary to reach.
#[derive(Default)]
struct Interrupt {
    presses: std::sync::atomic::AtomicU32,
    cancel_delivered: std::sync::atomic::AtomicBool,
}

impl Interrupt {
    async fn listen(self: Arc<Self>) {
        while tokio::signal::ctrl_c().await.is_ok() {
            if self.presses.fetch_add(1, Ordering::SeqCst) == 0 {
                eprintln!("interrupted: canceling (press Ctrl-C again to kill)");
            } else {
                eprintln!("killed");
                std::process::exit(130);
            }
        }
    }

    fn take_cancel(&self) -> bool {
        self.presses.load(Ordering::SeqCst) > 0
            && !self.cancel_delivered.swap(true, Ordering::SeqCst)
    }
}
