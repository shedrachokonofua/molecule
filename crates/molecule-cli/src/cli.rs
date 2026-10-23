//! `molecule run`: the reference embedder.
//!
//! Wires the flags and config file into a [`molecule_host::Host`], prints the
//! agent's deltas inline to stderr, feeds stdin lines to the run as steers,
//! and prints the answer to stdout. Sessions persist only through `--session`:
//! without it a run starts fresh and no session file is read or written.

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};

use clap::Parser;
use molecule_host::hooks::{
    ActionSpace, AgentConfig, AgentLimits, Control, ControlSource, Event, HostConfig, PolicyHook,
    PolicyVerdict, RunRequest, SessionStore, SpawnPolicy, Status, ToolCall,
};
use molecule_host::limits::Limits;
use molecule_host::registry::Registry;
use molecule_host::run::Host;
use molecule_host::workspace::{Workspace, WorkspaceMode};

use crate::config::{GitRemotes, ModelConfig, Subagents};
use crate::git::HttpGitRemote;

/// Components directory used when `--components` is not given, relative to the
/// process's working directory: the checkout's build output. It is never read
/// from `--workspace`, which the agent can write to.
const DEFAULT_COMPONENTS: &str = "target/components";

/// The agent component `--components` must provide.
const AGENT: &str = "molecule-agent.wasm";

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

    /// Directory the agent works in.
    #[arg(long, required = true, value_name = "DIR")]
    pub workspace: PathBuf,

    /// Session file: the run resumes from it and writes the returned state
    /// back. Without it the run starts fresh and nothing is stored.
    #[arg(long, value_name = "FILE")]
    pub session: Option<PathBuf>,

    /// Config file (default `~/.config/molecule/config.toml` if present).
    #[arg(long, value_name = "FILE")]
    pub config: Option<PathBuf>,

    /// Command components directory.
    #[arg(long, value_name = "DIR")]
    pub components: Option<PathBuf>,

    /// Skills directory mounted read-only at `/skills`.
    #[arg(long, value_name = "DIR")]
    pub skills: Option<PathBuf>,

    /// Action space the agent uses: `tools` or `bash`.
    #[arg(long, value_name = "SPACE", default_value = "bash")]
    pub action_space: ActionSpaceArg,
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

/// Entry point: parse `argv`, run, exit nonzero when the run did not complete.
pub fn run() -> anyhow::Result<()> {
    let Cli {
        command: Command::Run(args),
    } = Cli::parse();
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    let status = runtime.block_on(run_args(&args))?;
    if !matches!(status, Some(Status::Completed)) {
        std::process::exit(1);
    }
    Ok(())
}

/// Runs the parsed command and returns the agent status. `None` means the run
/// failed before the agent started; `Some` is how the agent's run ended.
async fn run_args(args: &Args) -> anyhow::Result<Option<Status>> {
    let mut model = ModelConfig::load(args.config.as_deref())?;
    let subagents = Subagents::load(args.config.as_deref())?;
    let git_remotes = GitRemotes::load(args.config.as_deref())?;
    model.override_with(
        args.model.clone(),
        args.model_name.clone(),
        args.api,
        args.api_key_env.clone(),
    );
    let url = model.require_url()?.to_string();
    let provider = crate::model::provider(
        crate::model::client()?,
        &url,
        model.api.unwrap_or_default(),
        model.name.clone(),
        model.api_key_env.as_deref(),
    )?;

    let components = args
        .components
        .clone()
        .unwrap_or_else(|| PathBuf::from(DEFAULT_COMPONENTS));
    let agent_path = components.join(AGENT);
    if !agent_path.is_file() {
        anyhow::bail!(
            "agent component {} not found; build it with agents/molecule-agent/build.sh",
            agent_path.display()
        );
    }
    let registry = Registry::load(&components)?;
    let agent_bytes = std::fs::read(&agent_path)?;

    let store = FileSessionStore {
        path: args.session.clone(),
    };

    let steer = Arc::new(StdinSteer::default());
    steer.spawn_reader();
    let interrupt = Arc::new(Interrupt::default());
    tokio::spawn(interrupt.clone().listen());

    let control: Arc<dyn ControlSource> = Arc::new(Controls {
        steer: steer.clone(),
        interrupt: interrupt.clone(),
    });

    let config = HostConfig::new(registry)
        .limits(Limits {
            epoch_deadline: std::time::Duration::from_secs(900),
            memory_bytes: 1024 * 1024 * 1024,
        })
        .model_provider(provider)
        .event_sink(Arc::new(StderrSink::default()))
        .control_source(control)
        .policy_hook(Arc::new(Allow))
        .spawn_policy(SpawnPolicy {
            max_depth: subagents.max_depth,
            max_concurrency: subagents.max_concurrency,
        })
        .git_remote(Arc::new(HttpGitRemote::new(
            crate::git::client()?,
            git_remotes.policies,
        )));
    let host = Host::new(config);

    let workspace = match &args.skills {
        Some(dir) => Workspace::new(args.workspace.clone(), WorkspaceMode::ReadWrite)
            .with_skills_dir(Some(dir.clone())),
        None => Workspace::new(args.workspace.clone(), WorkspaceMode::ReadWrite),
    };

    let request = RunRequest {
        input: args.task.clone(),
        config: AgentConfig {
            system_prompt: DEFAULT_SYSTEM_PROMPT.to_string(),
            action_space: match args.action_space {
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
        },
        // The one session rule: only `--session` reads or writes a file. The
        // stored blob is resumed when present; `None` starts fresh, and the
        // run's returned state is saved back through the same store.
        session: store.load_latest(),
    };

    let handle = host.run_agent(&agent_bytes, workspace, request);
    let outcome = handle.join().await?;
    if matches!(outcome.status, Status::Completed) && !outcome.answer.is_empty() {
        let mut stdout = std::io::stdout().lock();
        writeln!(stdout, "{}", outcome.answer)?;
        stdout.flush()?;
    }
    store.save_latest(&outcome.session)?;
    if !matches!(outcome.status, Status::Completed) {
        eprintln!("run ended: {}", status_text(&outcome.status));
    }
    Ok(Some(outcome.status))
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
fn atomic_write(path: &Path, bytes: &[u8]) -> anyhow::Result<()> {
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
