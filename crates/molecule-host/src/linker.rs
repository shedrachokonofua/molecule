use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;
use tracing::Instrument;
use wasmtime::component::{HasData, Linker, Resource, ResourceTable};
use wasmtime_wasi::WasiView;
use wasmtime_wasi::cli::{WasiCli, WasiCliView as _};
use wasmtime_wasi::clocks::{WasiClocks, WasiClocksView as _};
use wasmtime_wasi::filesystem::{WasiFilesystem, WasiFilesystemView as _};
use wasmtime_wasi::p2::bindings::{cli, clocks, filesystem, random};
use wasmtime_wasi::random::WasiRandom;

use crate::bindings;
use crate::hooks::{
    Control, ControlSource, DefaultGitRemote, DefaultPolicyHook, EmptyControlSource, EventSink,
    GitRemote, HostConfig, JobIdentity, MemorySessionStore, ModelCompletionStream, ModelProvider,
    NoopEventSink, PolicyHook, PolicyVerdict, SessionStore, SpawnPolicy, ToolCall, ToolProvider,
};
use crate::limits::{Limits, SharedMemoryBudget};
use crate::process::{ChildProcess, CommandSpec};
use crate::registry::Registry;
use crate::workspace::Workspace;

pub const DEFAULT_MAX_CHILDREN: usize = 16;
pub const DEFAULT_MAX_STREAMS: usize = 16;
/// Maximum total decoded image bytes resolved into a single `ChatRequest` (20 MiB).
pub const MAX_REQUEST_IMAGE_BYTES: usize = 20 * 1024 * 1024;
const MAX_POLICY_PERMITS: usize = 64;

static HOST_TOOL_CALL_SEQ: AtomicU64 = AtomicU64::new(1);

struct TracedModelStream {
    owner: std::sync::Weak<RunState>,
    finalized: bool,
    first_error: Option<anyhow::Error>,
    started: Instant,
    first_delta: bool,
    stream: Box<dyn ModelCompletionStream>,
    span: tracing::Span,
}

impl Drop for TracedModelStream {
    fn drop(&mut self) {
        if !self.finalized {
            self.span.record("molecule.outcome", "abandoned");
            if let Some(state) = self.owner.upgrade() {
                state.finish_usage(
                    &self.span,
                    self.stream.reported_usage(),
                    self.stream.cache_write_tokens(),
                );
            }
        }
    }
}

/// Internal storage for host-managed resources in a run.
#[derive(Default)]
struct RunResources {
    next_id: u32,
    /// Next `child-N` index. Counts every spawn this run accepts, so a dropped
    /// child does not reuse a sibling's path.
    next_child: u32,
    children: HashMap<u32, Arc<tokio::sync::Mutex<ChildProcess>>>,
    streams: HashMap<u32, Arc<tokio::sync::Mutex<TracedModelStream>>>,
    subagents: HashMap<u32, crate::spawn::ChildHandle>,
    jobs: HashMap<u32, String>,
    tool_spans: Vec<(String, String, tracing::Span)>,
    /// A pending `bash` call's command, truncated, by call id: recorded on its
    /// span only if the call fails.
    bash_commands: HashMap<String, String>,
    /// Single-use `(name, args_json)` permits granted when `policy/check`
    /// returns `Allow` or when a pending `Ask` is approved via `control/poll`.
    approved_tool_permits: VecDeque<ToolCall>,
    /// Pending `Ask(approval_id)` -> `(name, args_json)` awaiting approval.
    pending_approvals: HashMap<String, ToolCall>,
    /// Approval ids observed as `approved: true` in `control/poll` before
    /// `policy/check` returned `Ask(id)`.
    pre_approved_ids: VecDeque<String>,
    /// Controls polled during host-side approval waits that were meant for
    /// the guest loop (`Steer`, sibling `Approval`, `Cancel`).
    requeued_controls: VecDeque<Control>,
}

impl RunResources {
    fn alloc_id(&mut self) -> u32 {
        self.next_id = self.next_id.wrapping_add(1);
        if self.next_id == 0 {
            self.next_id = 1;
        }
        self.next_id
    }

    fn push_permit(&mut self, call: ToolCall) {
        if self.approved_tool_permits.len() >= MAX_POLICY_PERMITS {
            self.approved_tool_permits.pop_front();
        }
        self.approved_tool_permits.push_back(call);
    }

    fn take_permit(&mut self, name: &str, args_json: &str) -> Option<String> {
        let pos = self
            .approved_tool_permits
            .iter()
            .position(|call| call.name == name && call.args_json == args_json)?;
        self.approved_tool_permits.remove(pos).map(|call| call.id)
    }

    fn push_pre_approved(&mut self, id: String) {
        if self.pre_approved_ids.iter().any(|existing| existing == &id) {
            return;
        }
        if self.pre_approved_ids.len() >= MAX_POLICY_PERMITS {
            self.pre_approved_ids.pop_front();
        }
        self.pre_approved_ids.push_back(id);
    }

    fn take_pre_approved(&mut self, id: &str) -> bool {
        if let Some(pos) = self.pre_approved_ids.iter().position(|x| x == id) {
            self.pre_approved_ids.remove(pos);
            true
        } else {
            false
        }
    }

    fn record_pending_approval(&mut self, id: String, call: ToolCall) {
        if self.pending_approvals.len() >= MAX_POLICY_PERMITS
            && let Some(oldest) = self.pending_approvals.keys().next().cloned()
        {
            self.pending_approvals.remove(&oldest);
        }
        self.pending_approvals.insert(id, call);
    }
}

/// Host runtime state for an agent execution.
pub struct RunState {
    pub workspace: Workspace,
    pub registry: Registry,
    pub limits: Limits,
    pub event_path: String,
    is_subagent: bool,
    pub model_provider: Option<Arc<dyn ModelProvider>>,
    /// Optional model for summarization across the whole agent tree.
    pub compaction_provider: Option<Arc<dyn ModelProvider>>,
    /// Optional model for child work, including detached agent jobs.
    pub subagent_provider: Option<Arc<dyn ModelProvider>>,
    pub skill_router: Option<crate::routing::SkillRouter>,
    pub tool_provider: Option<Arc<dyn ToolProvider>>,
    /// The remote workspace this run's shell and file tools act on, scoped
    /// for this run. `None` keeps the local workspace.
    pub remote: Option<crate::remote::RemoteScope>,
    pub policy_hook: Arc<dyn PolicyHook>,
    pub control_source: Arc<dyn ControlSource>,
    pub event_sink: Arc<dyn EventSink>,
    pub git_remote: Arc<dyn GitRemote>,
    pub http_handler: Arc<dyn crate::http::HttpHandler>,
    pub command_capabilities: std::collections::HashMap<String, crate::hooks::CommandCapabilities>,
    pub session_store: Arc<dyn SessionStore>,
    pub spawn_policy: SpawnPolicy,
    pub max_children: usize,
    pub max_streams: usize,
    /// Subagent levels this run may still start; a child of this run gets one less.
    pub depth_remaining: u32,
    /// Resolved configuration inherited by children of this run.
    pub agent_config: Option<crate::hooks::AgentConfig>,
    /// Absolute deadline shared with the parent: a child never runs past it.
    pub deadline_at: std::time::Instant,
    /// The component this run executes, set before the guest starts. Children
    /// spawned without a named agent inherit it instead of the registry's.
    pub agent_component: std::sync::OnceLock<wasmtime::component::Component>,
    /// Bounds how many children of this run execute at once.
    pub concurrency: Arc<tokio::sync::Semaphore>,
    /// Model usage from this run and every descendant, charged as completions finish.
    pub usage: Arc<std::sync::Mutex<crate::hooks::Usage>>,
    pub(crate) usage_ancestors: Vec<Arc<std::sync::Mutex<crate::hooks::Usage>>>,
    /// Fires when this run is canceled, so a blocked subagent wait can wake at once.
    pub run_cancel: Arc<tokio::sync::Notify>,
    /// Set once the run has been canceled; a wait that starts later still sees it.
    pub cancel_called: Arc<std::sync::atomic::AtomicBool>,
    /// The store's epoch callback reads this and traps the run once it is set.
    pub cancel_flag: Arc<std::sync::atomic::AtomicBool>,
    /// `deadline_ms` given to each child this run spawned, in spawn order.
    pub child_deadlines: Arc<std::sync::Mutex<Vec<u64>>>,
    /// Environment the agent instance starts with (`HostConfig::agent_env`);
    /// its shell exports it to every command it spawns. Children inherit it.
    pub agent_env: Arc<[(String, String)]>,
    /// Session jobs. Absent on a task run: background launch is refused.
    pub jobs: Option<crate::jobs::SessionJobs>,
    /// Native id of the job that owns this run, when this run is itself a job.
    pub parent_native_id: Option<String>,
    /// Engine launch generation for this session's jobs, when the embedder
    /// supplied one. Paired with `parent_native_id` in policy checks.
    pub job_generation: Option<String>,
    /// This reply's cancel flag. It stops foreground jobs only.
    pub foreground_cancel: Arc<std::sync::atomic::AtomicBool>,
    /// Absolute deadline of this run's session jobs. A background child is
    /// bounded by this, not by `deadline_at`, which is this reply's budget.
    pub job_deadline: Option<std::time::Instant>,
    /// Bounded in-memory blob fallback for read-only workspaces.
    pub in_memory_blobs: Arc<std::sync::Mutex<crate::blobs::MemoryBlobStore>>,
    /// Whether shell command execution (`process::spawn`, `jobs`, `bash`) is permitted.
    pub shell_enabled: bool,
    /// Shared workload/runner memory ledger enforced across this run, its
    /// subagents, and all child commands.
    pub memory_budget: SharedMemoryBudget,
    resources: tokio::sync::Mutex<RunResources>,
}

impl RunState {
    pub fn new(
        workspace: Workspace,
        registry: Registry,
        limits: Limits,
        event_path: impl Into<String>,
    ) -> Self {
        let memory_budget = SharedMemoryBudget::new(limits.memory_bytes);
        Self {
            workspace,
            registry,
            limits,
            event_path: event_path.into(),
            is_subagent: false,
            model_provider: None,
            compaction_provider: None,
            subagent_provider: None,
            skill_router: None,
            tool_provider: None,
            remote: None,
            policy_hook: Arc::new(DefaultPolicyHook),
            control_source: Arc::new(EmptyControlSource),
            event_sink: Arc::new(NoopEventSink),
            git_remote: Arc::new(DefaultGitRemote),
            http_handler: Arc::new(crate::http::DefaultHttpHandler),
            command_capabilities: std::collections::HashMap::new(),
            session_store: Arc::new(MemorySessionStore::default()),
            spawn_policy: SpawnPolicy::default(),
            max_children: DEFAULT_MAX_CHILDREN,
            max_streams: DEFAULT_MAX_STREAMS,
            depth_remaining: 0,
            deadline_at: std::time::Instant::now() + limits.epoch_deadline,
            agent_component: std::sync::OnceLock::new(),
            agent_config: None,
            concurrency: Arc::new(tokio::sync::Semaphore::new(1)),
            usage: Arc::new(std::sync::Mutex::new(crate::hooks::Usage {
                input_tokens: 0,
                output_tokens: 0,
                cached_input_tokens: None,
            })),
            usage_ancestors: Vec::new(),
            run_cancel: Arc::new(tokio::sync::Notify::new()),
            cancel_called: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            cancel_flag: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            child_deadlines: Arc::new(std::sync::Mutex::new(Vec::new())),
            agent_env: Arc::from(Vec::new()),
            jobs: None,
            parent_native_id: None,
            job_generation: None,
            foreground_cancel: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            job_deadline: None,
            in_memory_blobs: Arc::new(std::sync::Mutex::new(
                crate::blobs::MemoryBlobStore::default(),
            )),
            shell_enabled: true,
            memory_budget,
            resources: tokio::sync::Mutex::new(RunResources::default()),
        }
    }

    pub fn from_config(
        config: &HostConfig,
        workspace: Workspace,
        event_path: impl Into<String>,
    ) -> Self {
        let ws = if let Some(skills) = &config.skills_dir {
            workspace.with_skills_dir(Some(skills.clone()))
        } else {
            workspace
        };

        let max_children = if config.spawn_policy.max_concurrency > 0 {
            config.spawn_policy.max_concurrency as usize
        } else {
            DEFAULT_MAX_CHILDREN
        };
        let memory_budget = config
            .memory_budget
            .clone()
            .unwrap_or_else(|| SharedMemoryBudget::new(config.limits.memory_bytes));

        Self {
            workspace: ws,
            registry: config.registry.clone(),
            limits: config.limits,
            event_path: event_path.into(),
            is_subagent: false,
            model_provider: config.model_provider.clone(),
            subagent_provider: config.subagent_provider.clone(),
            compaction_provider: config.compaction_provider.clone(),
            skill_router: config.skill_router.clone(),
            tool_provider: config.tool_provider.clone(),
            remote: config.remote_workspace.clone().map(|workspace| {
                crate::remote::RemoteScope::new(workspace, config.remote_exec_timeout)
            }),
            policy_hook: config.policy_hook.clone(),
            control_source: config.control_source.clone(),
            event_sink: config.event_sink.clone(),
            git_remote: config.git_remote.clone(),
            http_handler: config.http_handler.clone(),
            command_capabilities: config.command_capabilities.clone(),
            session_store: config.session_store.clone(),
            spawn_policy: config.spawn_policy,
            depth_remaining: config.spawn_policy.max_depth,
            deadline_at: std::time::Instant::now() + config.limits.epoch_deadline,
            agent_component: std::sync::OnceLock::new(),
            agent_config: None,
            concurrency: Arc::new(tokio::sync::Semaphore::new(max_children)),
            usage: Arc::new(std::sync::Mutex::new(crate::hooks::Usage {
                input_tokens: 0,
                output_tokens: 0,
                cached_input_tokens: None,
            })),
            usage_ancestors: Vec::new(),
            run_cancel: Arc::new(tokio::sync::Notify::new()),
            cancel_called: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            cancel_flag: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            child_deadlines: Arc::new(std::sync::Mutex::new(Vec::new())),
            agent_env: Arc::from(config.agent_env.clone()),
            jobs: config.jobs.clone(),
            parent_native_id: config.parent_native_id.clone(),
            job_generation: config.job_generation.clone(),
            foreground_cancel: config.foreground_cancel.clone(),
            job_deadline: config.job_deadline,
            max_children,
            max_streams: DEFAULT_MAX_STREAMS,
            in_memory_blobs: Arc::new(std::sync::Mutex::new(
                crate::blobs::MemoryBlobStore::default(),
            )),
            shell_enabled: config.shell_enabled,
            memory_budget,
            resources: tokio::sync::Mutex::new(RunResources::default()),
        }
    }

    /// Model usage this run and its descendants have consumed so far.
    pub fn metered_usage(&self) -> crate::hooks::Usage {
        *self.usage.lock().expect("usage lock")
    }

    /// Child meters include only their subtree; completed turns are charged to
    /// every ancestor immediately, including when execution is later aborted.
    pub fn child_state(
        &self,
        workspace: Workspace,
        depth_remaining: u32,
        event_path: impl Into<String>,
    ) -> Self {
        let mut child = Self::new(workspace, self.registry.clone(), self.limits, event_path);
        child.is_subagent = true;
        child.model_provider = self.model_provider.clone();
        child.subagent_provider = self.subagent_provider.clone();
        child.compaction_provider = self.compaction_provider.clone();
        child.skill_router = self.skill_router.clone();
        child.tool_provider = self.tool_provider.clone();
        child.remote = self.remote.clone();
        child.policy_hook = self.policy_hook.clone();
        child.control_source = self.control_source.clone();
        child.event_sink = self.event_sink.clone();
        child.git_remote = self.git_remote.clone();
        child.http_handler = self.http_handler.clone();
        child.command_capabilities = self.command_capabilities.clone();
        child.session_store = self.session_store.clone();
        child.spawn_policy = self.spawn_policy;
        child.max_children = self.max_children;
        child.max_streams = self.max_streams;
        child.depth_remaining = depth_remaining;
        child.deadline_at = self.deadline_at;
        child.usage_ancestors = self.usage_ancestors.clone();
        child.usage_ancestors.push(self.usage.clone());
        // Each run gates its own children, and a parent takes a permit only
        // while its child executes. Sharing one gate across the tree, or
        // holding a permit across the spawn call itself, deadlocks as soon as
        // a child waits on a child of its own.
        child.concurrency = Arc::new(tokio::sync::Semaphore::new(child.max_children));
        child.run_cancel = Arc::new(tokio::sync::Notify::new());
        child.cancel_called = Arc::new(std::sync::atomic::AtomicBool::new(false));
        child.cancel_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
        child.child_deadlines = Arc::new(std::sync::Mutex::new(Vec::new()));
        child.agent_env = self.agent_env.clone();
        child.jobs = self.jobs.clone();
        child.parent_native_id = self.parent_native_id.clone();
        child.job_generation = self.job_generation.clone();
        child.job_deadline = self.job_deadline;
        child.in_memory_blobs = self.in_memory_blobs.clone();
        child.shell_enabled = self.shell_enabled;
        child.memory_budget = self.memory_budget.clone();
        child
    }

    pub fn with_max_children(mut self, max: usize) -> Self {
        self.max_children = max;
        self
    }

    pub fn with_max_streams(mut self, max: usize) -> Self {
        self.max_streams = max;
        self
    }

    /// Terminate every child command this run spawned and wait until each has stopped.
    ///
    /// Children are detached from the resource table before any lock on a child is taken,
    /// so this cannot deadlock against a host call that is still holding one.
    pub(crate) async fn shutdown_children(&self) {
        let children: Vec<_> = self
            .resources
            .lock()
            .await
            .children
            .drain()
            .map(|(_, child)| child)
            .collect();
        for child in children {
            child.lock().await.terminate().await;
        }
    }
}

pub struct RunStateData;

impl HasData for RunStateData {
    type Data<'a> = Arc<RunState>;
}

// ---------------------------------------------------------------------------
// 1. molecule:agent/control
// ---------------------------------------------------------------------------
impl bindings::molecule::agent::control::Host for Arc<RunState> {
    async fn poll(&mut self) -> Vec<bindings::molecule::agent::control::ControlMsg> {
        let job = self.job_identity();
        let mut messages: Vec<Control> = {
            let mut res = self.resources.lock().await;
            res.requeued_controls.drain(..).collect()
        };
        messages.extend(self.control_source.poll_for_job(job).await);
        if self.cancel_flag.load(std::sync::atomic::Ordering::Relaxed)
            && !messages
                .iter()
                .any(|m| matches!(m, bindings::molecule::agent::control::ControlMsg::Cancel(_)))
        {
            messages.push(bindings::molecule::agent::control::ControlMsg::Cancel(
                "parent run canceled".to_string(),
            ));
        }
        // Track host-issued approval decisions so a subsequent legitimate
        // `tools/call::invoke` consumes the approved permit without double-asking.
        if messages.iter().any(|m| matches!(m, Control::Approval(_))) {
            let mut res = self.resources.lock().await;
            for msg in &messages {
                if let Control::Approval(approval) = msg {
                    if approval.approved {
                        if let Some(call) = res.pending_approvals.remove(&approval.id) {
                            res.push_permit(call);
                        } else {
                            res.push_pre_approved(approval.id.clone());
                        }
                    } else {
                        res.pending_approvals.remove(&approval.id);
                        res.take_pre_approved(&approval.id);
                    }
                }
            }
        }
        messages
    }
}

// ---------------------------------------------------------------------------
// 2. molecule:agent/events
// ---------------------------------------------------------------------------
impl bindings::molecule::agent::events::Host for Arc<RunState> {
    async fn emit(&mut self, e: bindings::molecule::agent::events::Event) {
        use bindings::molecule::agent::types::Event;
        match &e {
            Event::Checkpoint(bytes) => {
                tracing::info_span!("molecule.checkpoint",molecule.checkpoint_bytes=bytes.len(),molecule.agent.path=%self.event_path).in_scope(||{});
            }
            Event::ToolCall(call) => {
                let span = tracing::info_span!(
                    "gen_ai.tool",
                    gen_ai.operation.name = "execute_tool",
                    gen_ai.tool.name = %call.name,
                    gen_ai.tool.call.id = %call.id,
                    molecule.agent.path=%self.event_path,
                    molecule.outcome=tracing::field::Empty,
                    molecule.skill.id=tracing::field::Empty,
                    molecule.skill.activation=tracing::field::Empty,
                    molecule.skill.revision=tracing::field::Empty,
                    molecule.bash.command=tracing::field::Empty,
                    molecule.bash.exit_code=tracing::field::Empty,
                    molecule.bash.output=tracing::field::Empty,
                    otel.status_code=tracing::field::Empty,
                );
                if call.name == "load_skill" {
                    use sha2::{Digest, Sha256};
                    if let Ok(args) = serde_json::from_str::<serde_json::Value>(&call.args_json)
                        && let Some(name) = args["name"].as_str()
                    {
                        let id = Sha256::digest(name.as_bytes());
                        span.record("molecule.skill.id", format!("{id:x}"));
                    }
                    span.record(
                        "molecule.skill.activation",
                        if call.id.starts_with("auto_skill_") {
                            "automatic"
                        } else {
                            "manual"
                        },
                    );
                }
                let mut guard = self.resources.lock().await;
                if call.name == "bash"
                    && let Ok(args) = serde_json::from_str::<serde_json::Value>(&call.args_json)
                    && let Some(command) = args["command"].as_str()
                {
                    guard.bash_commands.insert(
                        call.id.clone(),
                        truncate_utf8(command, BASH_COMMAND_TRACE_BYTES).to_owned(),
                    );
                }
                guard
                    .tool_spans
                    .push((call.id.clone(), call.name.clone(), span));
            }
            Event::ToolResult(result) => {
                let mut guard = self.resources.lock().await;
                if let Some(pos) = guard
                    .tool_spans
                    .iter()
                    .rposition(|(id, _, _)| id == &result.id)
                {
                    let (_, name, span) = guard.tool_spans.remove(pos);
                    span.record(
                        "molecule.outcome",
                        if result.is_error { "error" } else { "success" },
                    );
                    if result.is_error {
                        span.record("otel.status_code", "ERROR");
                    }
                    let command = guard.bash_commands.remove(&result.id);
                    if let Some(command) = command.filter(|_| result.is_error) {
                        record_bash_failure(&span, &command, &result.output);
                    }
                    if matches!(name.as_str(), "load_skill" | "read_skill_file")
                        && !result.is_error
                        && let Ok(body) = serde_json::from_str::<serde_json::Value>(&result.output)
                        && let Some(rev) = body["revision"].as_str()
                        && rev.strip_prefix("sha256:").is_some_and(|hex| {
                            hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit())
                        })
                    {
                        span.record("molecule.skill.revision", rev);
                        tracing::info!(parent:&span,revision=rev,remote=body["server"].is_string(),"skill delivered");
                    }
                }
            }
            _ => {}
        }
        // A run executing as a job narrates into that job's output. Its text
        // is the job's, never the parent reply's: forwarding it would render
        // child progress as the parent's assistant text.
        if let Some(native_id) = self.parent_native_id.clone() {
            if let (Some(jobs), Some(text)) = (&self.jobs, job_progress_text(&e)) {
                jobs.append_output(&native_id, &text).await;
            }
            return;
        }
        self.event_sink.emit(&self.event_path, e).await;
    }
}

/// Bytes of a failed `bash` command kept on its tool span.
const BASH_COMMAND_TRACE_BYTES: usize = 512;
/// Bytes of a failed `bash` call's output kept on its tool span.
const BASH_OUTPUT_TRACE_BYTES: usize = 1024;

/// The longest prefix of `text` within `max` bytes that ends on a char boundary.
fn truncate_utf8(text: &str, max: usize) -> &str {
    if text.len() <= max {
        return text;
    }
    let mut end = max;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

/// Records why a `bash` call failed: its command, the exit code the SDK puts
/// on the observation's first line (`exit code N`), and the head of what the
/// command wrote (stdout then stderr, as the model saw it). Only the command
/// and its output: the environment is never recorded.
fn record_bash_failure(span: &tracing::Span, command: &str, observation: &str) {
    let (exit_code, output) = match observation
        .strip_prefix("exit code ")
        .and_then(|rest| rest.split_once('\n'))
        .and_then(|(code, output)| Some((code.parse::<i64>().ok()?, output)))
    {
        Some((code, output)) => (Some(code), output),
        None => (None, observation),
    };
    let output = truncate_utf8(output, BASH_OUTPUT_TRACE_BYTES);
    span.record("molecule.bash.command", command);
    if let Some(code) = exit_code {
        span.record("molecule.bash.exit_code", code);
    }
    span.record("molecule.bash.output", output);
    tracing::info!(parent: span, command, exit_code, output, "bash tool call failed");
}

/// The readable part of a job's own event, or `None` when it narrates nothing.
fn job_progress_text(e: &bindings::molecule::agent::events::Event) -> Option<String> {
    use bindings::molecule::agent::events::Event;
    let text = match e {
        Event::Text(t) => t.text.clone(),
        Event::Reasoning(t) => t.text.clone(),
        Event::Delta(d) => d.text.clone(),
        Event::ToolResult(r) => format!("{}\n", r.output),
        Event::ToolCall(_) | Event::Plan(_) | Event::Usage(_) | Event::Checkpoint(_) => {
            return None;
        }
    };
    (!text.is_empty()).then_some(text)
}

// ---------------------------------------------------------------------------
// 3. molecule:agent/spawn (subagents)
// ---------------------------------------------------------------------------
impl bindings::molecule::agent::spawn::HostSubagent for Arc<RunState> {
    async fn wait(
        &mut self,
        self_: Resource<bindings::molecule::agent::spawn::Subagent>,
    ) -> Result<bindings::molecule::agent::spawn::Outcome, String> {
        let handle = {
            let mut guard = self.resources.lock().await;
            guard.subagents.remove(&self_.rep())
        };
        match handle {
            Some(handle) => handle.wait().await,
            None => Err("subagent already waited or dropped".to_string()),
        }
    }

    async fn drop(
        &mut self,
        rep: Resource<bindings::molecule::agent::spawn::Subagent>,
    ) -> wasmtime::Result<()> {
        let handle = self.resources.lock().await.subagents.remove(&rep.rep());
        if let Some(handle) = handle {
            handle.abort();
        }
        Ok(())
    }
}

impl bindings::molecule::agent::spawn::Host for Arc<RunState> {
    async fn spawn(
        &mut self,
        req: bindings::molecule::agent::spawn::SpawnRequest,
    ) -> Result<Resource<bindings::molecule::agent::spawn::Subagent>, String> {
        if self.depth_remaining == 0 {
            return Err("spawn depth exhausted: this run may not start subagents".to_string());
        }
        if self.cancel_called.load(std::sync::atomic::Ordering::SeqCst) {
            return Err("parent run canceled".to_string());
        }
        let deadline = self.deadline_at;
        let child_index = {
            let mut guard = self.resources.lock().await;
            let index = guard.next_child;
            guard.next_child = guard.next_child.saturating_add(1);
            index
        };
        let handle = crate::spawn::spawn_child(self, req, deadline, child_index)
            .await
            .map_err(|e| e.to_string())?;
        let mut guard = self.resources.lock().await;
        let id = guard.alloc_id();
        guard.subagents.insert(id, handle);
        Ok(Resource::new_own(id))
    }
}

impl bindings::molecule::agent::jobs::HostJob for Arc<RunState> {
    async fn native_id(&mut self, self_: Resource<bindings::molecule::agent::jobs::Job>) -> String {
        self.resources
            .lock()
            .await
            .jobs
            .get(&self_.rep())
            .cloned()
            .unwrap_or_default()
    }

    async fn snapshot(
        &mut self,
        self_: Resource<bindings::molecule::agent::jobs::Job>,
    ) -> bindings::molecule::agent::types::JobSnapshot {
        let id = self.native_id(self_).await;
        match self.jobs.as_ref() {
            Some(jobs) => jobs.get(&id).await.unwrap_or_else(|| missing_snapshot(&id)),
            None => missing_snapshot(&id),
        }
    }

    async fn output(
        &mut self,
        self_: Resource<bindings::molecule::agent::jobs::Job>,
        cursor: u64,
        limit: u64,
    ) -> bindings::molecule::agent::types::JobOutput {
        let id = self.native_id(self_).await;
        if let Some(jobs) = &self.jobs
            && let Some(output) = jobs.output(&id, cursor, limit).await
        {
            return output;
        }
        bindings::molecule::agent::types::JobOutput {
            text: String::new(),
            cursor,
            next_cursor: cursor,
            eof: true,
            gap_from: None,
            gap_to: None,
        }
    }

    async fn stop(
        &mut self,
        self_: Resource<bindings::molecule::agent::jobs::Job>,
    ) -> bindings::molecule::agent::types::JobSnapshot {
        let id = self.native_id(self_).await;
        match self.jobs.as_ref() {
            Some(jobs) => jobs
                .stop(&id)
                .await
                .unwrap_or_else(|| missing_snapshot(&id)),
            None => missing_snapshot(&id),
        }
    }

    async fn wait(
        &mut self,
        self_: Resource<bindings::molecule::agent::jobs::Job>,
    ) -> Result<bindings::molecule::agent::types::JobSnapshot, String> {
        let id = self.native_id(self_).await;
        let Some(jobs) = &self.jobs else {
            return Err("session jobs are not enabled".to_string());
        };
        match jobs
            .wait_with_cancel(&id, Some(self.foreground_cancel.as_ref()))
            .await
        {
            Ok(snapshot) => Ok(snapshot),
            Err(crate::jobs::WaitAbort::ForegroundCanceled) => {
                Err("foreground reply canceled".to_string())
            }
            Err(crate::jobs::WaitAbort::Stopped) => Err("job stopped".to_string()),
        }
    }

    async fn wait_ready(
        &mut self,
        self_: Resource<bindings::molecule::agent::jobs::Job>,
    ) -> Result<bindings::molecule::agent::types::JobSnapshot, String> {
        let id = self.native_id(self_).await;
        let Some(jobs) = &self.jobs else {
            return Err("session jobs are not enabled".to_string());
        };
        match jobs
            .wait_ready_with_cancel(&id, Some(self.foreground_cancel.as_ref()))
            .await
        {
            Ok(snapshot) => Ok(snapshot),
            Err(crate::jobs::WaitAbort::ForegroundCanceled) => {
                Err("foreground reply canceled".to_string())
            }
            Err(crate::jobs::WaitAbort::Stopped) => Err("job stopped".to_string()),
        }
    }

    async fn drop(
        &mut self,
        _rep: Resource<bindings::molecule::agent::jobs::Job>,
    ) -> wasmtime::Result<()> {
        Ok(())
    }
}

fn missing_snapshot(native_id: &str) -> bindings::molecule::agent::types::JobSnapshot {
    use bindings::molecule::agent::types::{JobKind, JobSnapshot, JobState};
    JobSnapshot {
        native_id: native_id.to_string(),
        kind: JobKind::Command,
        state: JobState::Lost,
        label: String::new(),
        parent_tool_call_id: String::new(),
        parent_native_id: None,
        command: None,
        cwd: None,
        exit_code: None,
        summary: Some("job is not registered".to_string()),
        result_json: None,
        output_cursor: 0,
        output_snapshot: None,
        mode: bindings::molecule::agent::types::JobMode::Finite,
        name: String::new(),
        ready: false,
    }
}

impl bindings::molecule::agent::jobs::Host for Arc<RunState> {
    async fn enabled(&mut self) -> bool {
        self.shell_enabled && self.jobs.is_some()
    }

    async fn start_command(
        &mut self,
        script: String,
        cwd: String,
        env: Vec<(String, String)>,
        launch: bindings::molecule::agent::types::JobLaunch,
    ) -> Result<Resource<bindings::molecule::agent::jobs::Job>, String> {
        if !self.shell_enabled {
            return Err("shell execution is disabled for this run".to_string());
        }
        let jobs = self
            .jobs
            .clone()
            .ok_or_else(|| "session jobs are not enabled".to_string())?;
        if self.cancel_called.load(std::sync::atomic::Ordering::SeqCst) {
            return Err("parent run canceled".to_string());
        }
        let label = if launch.label.is_empty() {
            script.chars().take(80).collect()
        } else {
            launch.label.clone()
        };
        if let Some(scope) = self.remote.clone() {
            let env = self.remote_env(env);
            let (ctx, span) = self.remote_call(&launch.tool_call_id, "start_job").await;
            let native_id = jobs.allocate();
            let background = matches!(
                launch.disposition,
                bindings::molecule::agent::types::JobDisposition::Background
            );
            let started = scope
                .start_job(
                    &ctx,
                    native_id.clone(),
                    script.clone(),
                    &cwd,
                    env,
                    Vec::new(),
                    None,
                    background,
                    label.clone(),
                    if background {
                        self.job_deadline.unwrap_or(self.deadline_at)
                    } else {
                        self.deadline_at
                    },
                )
                .instrument(span.clone())
                .await?;
            record_remote_outcome(&span, true);
            let native_id = jobs
                .insert_remote_command_id(
                    native_id,
                    crate::jobs::CommandJob {
                        launch,
                        label,
                        command: script,
                        cwd,
                        parent_native_id: self.parent_native_id.clone(),
                    },
                    scope.workspace(),
                    started.id,
                    ctx,
                )
                .await?;
            return self.track_job(native_id).await;
        }
        let resolved = resolve_job_cwd(&self.workspace, &cwd)?;
        // Merge the shell's exported env snapshot with host `agent_env`,
        // keeping `agent_env` authoritative over any matching guest variable.
        let mut merged_env = env;
        for (k, v) in self.agent_env.iter() {
            merged_env.retain(|(ek, _)| ek != k);
            merged_env.push((k.clone(), v.clone()));
        }
        // A job's store outlives this reply, so its epoch budget is what
        // remains of the session, not what remains of the reply.
        let job_limits = crate::limits::Limits {
            epoch_deadline: self.job_budget(),
            ..self.limits
        };
        let child = crate::process::prepare_command_with_context(
            &self.registry,
            &self.workspace,
            &crate::jobs::bash_script_spec(&script, &resolved, merged_env),
            &job_limits,
            self.workspace.skills_dir(),
            self.command_host_context(),
        );
        let native_id = jobs.allocate();
        let native_id = jobs
            .insert_command_id(
                native_id,
                crate::jobs::CommandJob {
                    launch,
                    label,
                    command: script,
                    cwd: resolved,
                    parent_native_id: self.parent_native_id.clone(),
                },
                child,
            )
            .await?;
        self.track_job(native_id).await
    }

    async fn start_agent(
        &mut self,
        req: bindings::molecule::agent::spawn::SpawnRequest,
        launch: bindings::molecule::agent::types::JobLaunch,
    ) -> Result<Resource<bindings::molecule::agent::jobs::Job>, String> {
        if !self.shell_enabled {
            return Err("shell execution is disabled for this run".to_string());
        }
        let jobs = self
            .jobs
            .clone()
            .ok_or_else(|| "session jobs are not enabled".to_string())?;
        if self.depth_remaining == 0 {
            return Err("spawn depth exhausted: this run may not start subagents".to_string());
        }
        if self.cancel_called.load(std::sync::atomic::Ordering::SeqCst) {
            return Err("parent run canceled".to_string());
        }
        let child_index = {
            let mut guard = self.resources.lock().await;
            let index = guard.next_child;
            guard.next_child = guard.next_child.saturating_add(1);
            index
        };
        let native_id = jobs.allocate();
        let handle = crate::spawn::spawn_child_at(
            self,
            req,
            self.job_deadline.unwrap_or(self.deadline_at),
            child_index,
            Some(format!("{}/{}", self.event_path, native_id)),
            Some(native_id.clone()),
        )
        .await
        .map_err(|error| error.to_string())?;
        let label = if launch.label.is_empty() {
            "subagent".to_string()
        } else {
            launch.label.clone()
        };
        let native_id = jobs
            .insert_agent_id(
                native_id,
                launch,
                label,
                self.parent_native_id.clone(),
                handle,
            )
            .await?;
        let id = native_id.clone();
        let jobs_for_finish = jobs.clone();
        tokio::spawn(async move {
            finish_agent_job(jobs_for_finish, id).await;
        });
        self.track_job(native_id).await
    }

    async fn lookup(
        &mut self,
        native_id: String,
    ) -> Result<Resource<bindings::molecule::agent::jobs::Job>, String> {
        let Some(jobs) = &self.jobs else {
            return Err("session jobs are not enabled".to_string());
        };
        if jobs.get(&native_id).await.is_none() {
            return Err(format!("job {native_id} is not registered"));
        }
        self.track_job(native_id).await
    }

    async fn list(&mut self) -> Vec<bindings::molecule::agent::types::JobSnapshot> {
        match &self.jobs {
            Some(jobs) => jobs.list().await,
            None => Vec::new(),
        }
    }

    async fn deliver(
        &mut self,
        deliveries: Vec<bindings::molecule::agent::types::JobDelivery>,
        task_id: String,
    ) -> Result<Vec<String>, String> {
        let Some(jobs) = &self.jobs else {
            return Err("session jobs are not enabled".to_string());
        };
        jobs.deliver(&deliveries, &task_id).await
    }
}

impl RunState {
    pub(crate) fn job_identity(&self) -> Option<JobIdentity> {
        match (&self.job_generation, &self.parent_native_id) {
            (Some(generation), Some(native_id)) => Some(JobIdentity {
                generation: generation.clone(),
                native_id: native_id.clone(),
            }),
            _ => None,
        }
    }

    pub(crate) fn command_host_context(&self) -> crate::process::CommandHostContext {
        crate::process::CommandHostContext {
            git_remote: self.git_remote.clone(),
            http_handler: self.http_handler.clone(),
            tool_provider: self.tool_provider.clone(),
            policy_hook: self.policy_hook.clone(),
            control_source: self.control_source.clone(),
            job_identity: self.job_identity(),
            command_capabilities: self.command_capabilities.clone(),
            memory_budget: Some(self.memory_budget.clone()),
        }
    }

    async fn track_job(
        &self,
        native_id: String,
    ) -> Result<Resource<bindings::molecule::agent::jobs::Job>, String> {
        let mut guard = self.resources.lock().await;
        let id = guard.alloc_id();
        guard.jobs.insert(id, native_id);
        Ok(Resource::new_own(id))
    }

    /// Time a job started by this run may execute: the session remainder when
    /// the embedder set one, otherwise this reply's budget.
    fn job_budget(&self) -> std::time::Duration {
        match self.job_deadline {
            Some(deadline) => deadline.saturating_duration_since(std::time::Instant::now()),
            None => self.limits.epoch_deadline,
        }
    }
}

fn resolve_job_cwd(workspace: &Workspace, cwd: &str) -> Result<String, String> {
    workspace
        .resolve_job_cwd(cwd)
        .map_err(|error| error.to_string())
}

async fn finish_agent_job(jobs: crate::jobs::SessionJobs, native_id: String) {
    use bindings::molecule::agent::types::{JobState, Status};
    let outcome = jobs.wait_agent(&native_id).await;
    match outcome {
        Ok(outcome) => {
            let state = match outcome.status {
                Status::Completed => JobState::Succeeded,
                Status::Canceled => JobState::Canceled,
                Status::Failed | Status::Stuck | Status::MaxTurns | Status::Deadline => {
                    JobState::Failed
                }
            };
            let result = serde_json::json!({
                "status": match outcome.status {
                    Status::Completed => "completed",
                    Status::Canceled => "canceled",
                    Status::Failed => "failed",
                    Status::Stuck => "stuck",
                    Status::MaxTurns => "max-turns",
                    Status::Deadline => "deadline",
                },
                "answer": outcome.answer,
                "usage":{"input_tokens":outcome.usage.input_tokens,"output_tokens":outcome.usage.output_tokens,"cached_input_tokens":outcome.usage.cached_input_tokens},
            });
            jobs.finish_agent(
                &native_id,
                state,
                Some(outcome.answer),
                Some(result.to_string()),
            )
            .await;
        }
        Err(message) => {
            jobs.finish_agent(&native_id, JobState::Failed, Some(message), None)
                .await;
        }
    }
}

// ---------------------------------------------------------------------------
// 3b. molecule:agent/blobs
// ---------------------------------------------------------------------------
impl bindings::molecule::agent::blobs::Host for Arc<RunState> {
    async fn store_image(
        &mut self,
        mime_type: String,
        data: Vec<u8>,
    ) -> Result<bindings::molecule::agent::blobs::ImageRefBlock, String> {
        let workspace = self.workspace.clone();
        let mem = self.in_memory_blobs.clone();
        tokio::task::spawn_blocking(move || {
            crate::blobs::store_image_blob(&workspace, &mem, &mime_type, data)
        })
        .await
        .map_err(|e| format!("blob storage task failed: {e}"))?
    }
}

// ---------------------------------------------------------------------------
// 4. molecule:model/chat
// ---------------------------------------------------------------------------
fn model_error(message: impl ToString) -> bindings::molecule::model::chat::ModelError {
    bindings::molecule::model::chat::ModelError {
        kind: bindings::molecule::model::chat::ErrorKind::Other,
        message: message.to_string(),
        partial_text: None,
    }
}

fn provider_model_error(error: anyhow::Error) -> bindings::molecule::model::chat::ModelError {
    if let Some(failure) = error.downcast_ref::<crate::hooks::ModelFailure>() {
        bindings::molecule::model::chat::ModelError {
            kind: failure.kind,
            message: failure.message.clone(),
            partial_text: failure.partial_text.clone(),
        }
    } else {
        model_error(error)
    }
}

impl RunState {
    fn finish_usage(
        &self,
        span: &tracing::Span,
        usage: Option<crate::hooks::Usage>,
        writes: Option<u64>,
    ) {
        let Some(usage) = usage else {
            self.event_sink.model_usage_missing(&self.event_path);
            return;
        };
        if let Some(cost) = self.event_sink.estimate_cost(usage, writes) {
            span.record("molecule.estimated_cost_usd", cost);
        }
        if let Some(n) = writes {
            span.record("gen_ai.usage.cache_creation.input_tokens", n);
        }
        span.record("gen_ai.usage.input_tokens", usage.input_tokens);
        span.record("gen_ai.usage.output_tokens", usage.output_tokens);
        if let Some(n) = usage.cached_input_tokens {
            span.record("gen_ai.usage.cache_read.input_tokens", n);
        }
        for total in std::iter::once(&self.usage).chain(&self.usage_ancestors) {
            crate::spawn::add_usage(&mut total.lock().expect("usage lock"), &usage);
        }
        self.event_sink
            .model_usage_with_cache(&self.event_path, usage, writes);
    }
}

impl bindings::molecule::model::chat::HostCompletionStream for Arc<RunState> {
    async fn next(
        &mut self,
        self_: Resource<bindings::molecule::model::chat::CompletionStream>,
    ) -> Option<bindings::molecule::model::chat::ModelDelta> {
        let stream = {
            let guard = self.resources.lock().await;
            guard.streams.get(&self_.rep()).cloned()
        };
        if let Some(stream) = stream {
            let mut stream_guard = stream.lock().await;
            let span = stream_guard.span.clone();
            if stream_guard.first_error.is_some() {
                return None;
            }
            match stream_guard
                .stream
                .next_delta()
                .instrument(span.clone())
                .await
            {
                Ok(delta) => {
                    if delta.is_some() && !stream_guard.first_delta {
                        span.record(
                            "molecule.first_delta_ms",
                            stream_guard.started.elapsed().as_millis() as u64,
                        );
                        stream_guard.first_delta = true;
                    }
                    delta
                }
                Err(e) => {
                    stream_guard.first_error = Some(e);
                    None
                }
            }
        } else {
            None
        }
    }

    async fn finish(
        &mut self,
        self_: Resource<bindings::molecule::model::chat::CompletionStream>,
    ) -> Result<
        bindings::molecule::model::chat::Completion,
        bindings::molecule::model::chat::ModelError,
    > {
        // Consume the handle before awaiting the provider. A second finish cannot bill again.
        let stream = self
            .resources
            .lock()
            .await
            .streams
            .remove(&self_.rep())
            .ok_or_else(|| model_error("completion stream already finished or unknown"))?;
        let mut guard = stream.lock().await;
        let span = guard.span.clone();
        let result = match guard.first_error.take() {
            Some(e) => Err(e),
            None => guard.stream.finish().instrument(span.clone()).await,
        };
        let usage = result
            .as_ref()
            .ok()
            .filter(|_| guard.stream.usage_reported())
            .map(|c| c.usage)
            .or_else(|| guard.stream.reported_usage());
        span.record(
            "molecule.outcome",
            if result.is_ok() { "success" } else { "error" },
        );
        if result.is_err() {
            span.record("otel.status_code", "ERROR");
        }
        guard.finalized = true;
        self.finish_usage(&span, usage, guard.stream.cache_write_tokens());
        result.map_err(provider_model_error)
    }

    async fn drop(
        &mut self,
        rep: Resource<bindings::molecule::model::chat::CompletionStream>,
    ) -> wasmtime::Result<()> {
        let stream = self.resources.lock().await.streams.remove(&rep.rep());
        // Drop after releasing the resource lock, even on abandoned streams.
        drop(stream);
        Ok(())
    }
}

impl bindings::molecule::model::chat::Host for Arc<RunState> {
    async fn complete(
        &mut self,
        req: crate::hooks::ChatRequest,
    ) -> Result<
        Resource<bindings::molecule::model::chat::CompletionStream>,
        bindings::molecule::model::chat::ModelError,
    > {
        self.dispatch_chat(req, false).await
    }

    async fn compact(
        &mut self,
        req: crate::hooks::ChatRequest,
    ) -> Result<
        Resource<bindings::molecule::model::chat::CompletionStream>,
        bindings::molecule::model::chat::ModelError,
    > {
        self.dispatch_chat(req, true).await
    }
}

impl RunState {
    async fn dispatch_chat(
        self: &Arc<Self>,
        mut req: bindings::molecule::model::chat::ChatRequest,
        compact: bool,
    ) -> Result<
        Resource<bindings::molecule::model::chat::CompletionStream>,
        bindings::molecule::model::chat::ModelError,
    > {
        let (role, override_provider) = if compact {
            ("compaction", self.compaction_provider.as_ref())
        } else if self.is_subagent {
            ("subagent", self.subagent_provider.as_ref())
        } else {
            ("primary", None)
        };
        let provider = match override_provider.or(self.model_provider.as_ref()) {
            Some(p) => p.clone(),
            None => return Err(model_error("model provider not configured")),
        };

        {
            let guard = self.resources.lock().await;
            if guard.streams.len() >= self.max_streams {
                return Err(model_error(format!(
                    "maximum concurrent completion streams ({}) exceeded",
                    self.max_streams
                )));
            }
        }

        prepare_chat_request_images(&self.workspace, &self.in_memory_blobs, &mut req)
            .await
            .map_err(model_error)?;

        let span = tracing::info_span!(
            "gen_ai.model",
            gen_ai.operation.name = "chat",
            molecule.model.role = role,
            molecule.agent.path = %self.event_path,
            molecule.message_count=req.messages.len(),
            molecule.input_bytes=req.messages.iter().map(|m|m.content.len()).sum::<usize>(),
            molecule.schema_bytes=req.tools.iter().map(|t|t.parameters_json.len()+t.description.len()+t.name.len()).sum::<usize>(),
            molecule.skill_count=req.messages.iter().filter(|m|matches!(m.role,crate::hooks::Role::System) && m.content.starts_with("Available skills (")).map(|m|m.content.lines().filter(|s|s.starts_with("- ")).count()).sum::<usize>(),
            molecule.tool_count=req.tools.len(),
            molecule.first_delta_ms=tracing::field::Empty,
            molecule.outcome=tracing::field::Empty,
            otel.status_code=tracing::field::Empty,
            gen_ai.request.model = tracing::field::Empty,
            gen_ai.usage.input_tokens = tracing::field::Empty,
            gen_ai.usage.output_tokens = tracing::field::Empty,
            gen_ai.usage.cache_read.input_tokens = tracing::field::Empty,
            gen_ai.usage.cache_creation.input_tokens = tracing::field::Empty,
            molecule.estimated_cost_usd = tracing::field::Empty,
        );
        if let Some(model) = provider.model_name() {
            span.record("gen_ai.request.model", model);
        }
        let started = Instant::now();
        match provider.complete(req).instrument(span.clone()).await {
            Ok(stream) => {
                let mut guard = self.resources.lock().await;
                if guard.streams.len() >= self.max_streams {
                    span.record("molecule.outcome", "stream_limit");
                    span.record("otel.status_code", "ERROR");
                    return Err(model_error(format!(
                        "maximum concurrent completion streams ({}) exceeded",
                        self.max_streams
                    )));
                }
                let id = guard.alloc_id();
                guard.streams.insert(
                    id,
                    Arc::new(tokio::sync::Mutex::new(TracedModelStream {
                        owner: Arc::downgrade(self),
                        finalized: false,
                        stream,
                        span,
                        started,
                        first_delta: false,
                        first_error: None,
                    })),
                );
                Ok(Resource::new_own(id))
            }
            Err(e) => {
                span.record("molecule.outcome", "error");
                span.record("otel.status_code", "ERROR");
                Err(provider_model_error(e))
            }
        }
    }
}

/// Resolves `ContentBlock::ImageRef` entries into inline `ContentBlock::Image`
/// blocks right before calling the model provider, deduplicating blob reads by
/// SHA-256 digest within the request, normalizing oversized inline images, and
/// enforcing [`MAX_REQUEST_IMAGE_BYTES`] (prioritizing the newest images).
async fn prepare_chat_request_images(
    workspace: &Workspace,
    mem_store: &Arc<std::sync::Mutex<crate::blobs::MemoryBlobStore>>,
    req: &mut bindings::molecule::model::chat::ChatRequest,
) -> Result<(), String> {
    use crate::hooks::{ContentBlock, ImageBlock};
    use base64::Engine as _;

    let inline_b64_threshold = (crate::blobs::PASSTHROUGH_MAX_BYTES * 4) / 3;
    let mut inline_total_raw_est = 0usize;
    let mut needs_work = false;
    for m in &req.messages {
        for b in &m.blocks {
            match b {
                ContentBlock::ImageRef(_) => {
                    needs_work = true;
                }
                ContentBlock::Image(img) => {
                    inline_total_raw_est =
                        inline_total_raw_est.saturating_add((img.data_base64.len() * 3) / 4);
                    if img.data_base64.len() > inline_b64_threshold
                        || inline_total_raw_est > MAX_REQUEST_IMAGE_BYTES
                    {
                        needs_work = true;
                    }
                }
                _ => {}
            }
        }
    }
    if !needs_work {
        return Ok(());
    }

    let workspace = workspace.clone();
    let mem_store = mem_store.clone();
    let mut messages = std::mem::take(&mut req.messages);
    messages = tokio::task::spawn_blocking(move || {
        // Deduplicate blob disk reads & base64 encoding across repeated ImageRefs
        // within one request.
        let mut digest_cache: HashMap<String, Option<(usize, String)>> = HashMap::new();
        let mut total_image_bytes: usize = 0;

        // Allocate the per-request image byte budget from newest messages back
        // to oldest so the most recent screenshots/images stay intact.
        for msg in messages.iter_mut().rev() {
            for block in msg.blocks.iter_mut().rev() {
                match block {
                    ContentBlock::ImageRef(img_ref) => {
                        let cached =
                            digest_cache
                                .entry(img_ref.sha256.clone())
                                .or_insert_with(|| {
                                    crate::blobs::load_blob(&workspace, &mem_store, &img_ref.sha256)
                                        .ok()
                                        .flatten()
                                        .map(|bytes| {
                                            let len = bytes.len();
                                            let b64 = base64::engine::general_purpose::STANDARD
                                                .encode(&bytes);
                                            (len, b64)
                                        })
                                });
                        match cached {
                            Some((raw_len, data_base64)) => {
                                if total_image_bytes.saturating_add(*raw_len)
                                    <= MAX_REQUEST_IMAGE_BYTES
                                {
                                    total_image_bytes = total_image_bytes.saturating_add(*raw_len);
                                    *block = ContentBlock::Image(ImageBlock {
                                        mime_type: img_ref.mime_type.clone(),
                                        data_base64: data_base64.clone(),
                                    });
                                } else {
                                    *block = ContentBlock::Text(
                                        "[image omitted: request image budget exceeded]"
                                            .to_string(),
                                    );
                                }
                            }
                            None => {
                                let short = &img_ref.sha256[..img_ref.sha256.len().min(12)];
                                *block = ContentBlock::Text(format!(
                                    "[image unavailable: sha256:{short}]"
                                ));
                            }
                        }
                    }
                    ContentBlock::Image(img) => {
                        if img.data_base64.len() > inline_b64_threshold
                            && let Ok(raw) =
                                base64::engine::general_purpose::STANDARD.decode(&img.data_base64)
                        {
                            match crate::blobs::normalize_image(&img.mime_type, raw) {
                                Ok(norm) => {
                                    img.mime_type = norm.mime_type;
                                    img.data_base64 = base64::engine::general_purpose::STANDARD
                                        .encode(&norm.bytes);
                                }
                                Err(e) => {
                                    *block = ContentBlock::Text(format!("[image omitted: {e}]"));
                                    continue;
                                }
                            }
                        }
                        if let ContentBlock::Image(img) = block {
                            let est_raw = (img.data_base64.len() * 3) / 4;
                            if total_image_bytes.saturating_add(est_raw) <= MAX_REQUEST_IMAGE_BYTES
                            {
                                total_image_bytes = total_image_bytes.saturating_add(est_raw);
                            } else {
                                *block = ContentBlock::Text(
                                    "[image omitted: request image budget exceeded]".to_string(),
                                );
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        messages
    })
    .await
    .map_err(|e| format!("image preparation task failed: {e}"))?;
    req.messages = messages;
    Ok(())
}

// ---------------------------------------------------------------------------
// 5. molecule:process/spawn
// ---------------------------------------------------------------------------
impl bindings::molecule::process::spawn::HostChild for Arc<RunState> {
    async fn read(
        &mut self,
        self_: Resource<bindings::molecule::process::spawn::Child>,
    ) -> Option<bindings::molecule::process::spawn::OutputChunk> {
        let child = {
            let guard = self.resources.lock().await;
            guard.children.get(&self_.rep()).cloned()
        };
        if let Some(child) = child {
            let mut child_guard = child.lock().await;
            child_guard.read().await
        } else {
            None
        }
    }

    async fn wait(&mut self, self_: Resource<bindings::molecule::process::spawn::Child>) -> i32 {
        let child = {
            let guard = self.resources.lock().await;
            guard.children.get(&self_.rep()).cloned()
        };
        if let Some(child) = child {
            let mut child_guard = child.lock().await;
            child_guard.wait().await
        } else {
            -1
        }
    }

    async fn drop(
        &mut self,
        rep: Resource<bindings::molecule::process::spawn::Child>,
    ) -> wasmtime::Result<()> {
        let child = self.resources.lock().await.children.remove(&rep.rep());
        if let Some(child) = child {
            child.lock().await.terminate().await;
        }
        Ok(())
    }
}

impl bindings::molecule::process::spawn::Host for Arc<RunState> {
    async fn spawn(
        &mut self,
        req: bindings::molecule::process::spawn::SpawnRequest,
    ) -> Result<Resource<bindings::molecule::process::spawn::Child>, String> {
        if !self.shell_enabled {
            return Err("shell execution is disabled for this run".to_string());
        }
        let mut guard = self.resources.lock().await;
        if guard.children.len() >= self.max_children {
            return Err(format!(
                "maximum concurrent child processes ({}) exceeded",
                self.max_children
            ));
        }

        let spec = CommandSpec {
            name: req.name,
            args: req.args,
            env: req.env,
            cwd: req.cwd,
            stdin: req.stdin,
        };

        let child = crate::process::spawn_command_with_context(
            &self.registry,
            &self.workspace,
            &spec,
            &self.limits,
            self.workspace.skills_dir(),
            self.command_host_context(),
        );

        let id = guard.alloc_id();
        guard
            .children
            .insert(id, Arc::new(tokio::sync::Mutex::new(child)));
        Ok(Resource::new_own(id))
    }

    async fn commands(&mut self) -> Vec<String> {
        if !self.shell_enabled {
            return Vec::new();
        }
        crate::process::advertised_commands(&self.registry)
    }
}

// ---------------------------------------------------------------------------
// 6. molecule:tools/call
// ---------------------------------------------------------------------------
impl bindings::molecule::tools::call::Host for Arc<RunState> {
    async fn list(&mut self) -> Vec<bindings::molecule::tools::call::ToolSpec> {
        if let Some(provider) = &self.tool_provider {
            crate::workspace::TOOL_WORKSPACE
                .scope(self.workspace.clone(), provider.list())
                .await
                .unwrap_or_else(|_| {
                    tracing::warn!("tool discovery failed");
                    Vec::new()
                })
        } else {
            Vec::new()
        }
    }

    async fn instructions(&mut self) -> Vec<bindings::molecule::tools::call::ServerInstructions> {
        if let Some(provider) = &self.tool_provider {
            crate::workspace::TOOL_WORKSPACE
                .scope(self.workspace.clone(), provider.server_instructions())
                .await
        } else {
            Vec::new()
        }
    }

    async fn invoke(
        &mut self,
        name: String,
        args_json: String,
    ) -> Result<bindings::molecule::tools::call::ToolOutput, String> {
        let Some(provider) = &self.tool_provider else {
            return Err("tool provider not configured".to_string());
        };
        let job = self.job_identity();
        // Consume a single-use permit minted by a prior host `policy/check`
        // (and approved via `control/poll` if `Ask`). If no permit exists
        // (e.g. a custom component calling `tools/call::invoke` directly or
        // mutating args after `policy/check`), enforce `policy_hook` right here.
        let permit_id = self.resources.lock().await.take_permit(&name, &args_json);
        if permit_id.is_none() {
            let call_id = format!(
                "host-tool-{}",
                HOST_TOOL_CALL_SEQ.fetch_add(1, Ordering::Relaxed)
            );
            let call = ToolCall {
                id: call_id,
                name: name.clone(),
                args_json: args_json.clone(),
            };
            let verdict = self
                .policy_hook
                .check_for_job(&call, job.clone())
                .await
                .map_err(|e| e.to_string())?;
            match verdict {
                PolicyVerdict::Allow => {}
                PolicyVerdict::Deny(reason) => {
                    return Err(format!("policy denied tool `{name}`: {reason}"));
                }
                PolicyVerdict::Ask(approval_id) => {
                    let pre_approved = self.resources.lock().await.take_pre_approved(&approval_id);
                    if !pre_approved {
                        let mut deferred: Vec<Control> = Vec::new();
                        let decision = loop {
                            if Instant::now() >= self.deadline_at {
                                break Err(format!(
                                    "approval `{approval_id}` for tool `{name}` timed out"
                                ));
                            }
                            if self.cancel_flag.load(Ordering::Relaxed)
                                || self.cancel_called.load(Ordering::SeqCst)
                            {
                                break Err("canceled while awaiting approval".to_string());
                            }
                            let controls = self.control_source.poll_for_job(job.clone()).await;
                            let mut decided = None;
                            let mut canceled_reason = None;
                            for ctrl in controls {
                                match ctrl {
                                    Control::Approval(a)
                                        if a.id == approval_id && decided.is_none() =>
                                    {
                                        decided = Some(a.approved);
                                    }
                                    Control::Cancel(reason) => {
                                        if canceled_reason.is_none() {
                                            canceled_reason = Some(reason.clone());
                                        }
                                        deferred.push(Control::Cancel(reason));
                                    }
                                    other => deferred.push(other),
                                }
                            }
                            if let Some(reason) = canceled_reason {
                                break Err(format!("canceled while awaiting approval: {reason}"));
                            }
                            match decided {
                                Some(true) => break Ok(()),
                                Some(false) => {
                                    break Err(format!(
                                        "approval denied for tool `{name}` (id `{approval_id}`)"
                                    ));
                                }
                                None => {
                                    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                                }
                            }
                        };
                        if !deferred.is_empty()
                            && !self
                                .control_source
                                .requeue_for_job(job.clone(), deferred.clone())
                        {
                            self.resources
                                .lock()
                                .await
                                .requeued_controls
                                .extend(deferred);
                        }
                        decision?;
                    }
                }
            }
        }
        let active_span = {
            let guard = self.resources.lock().await;
            guard
                .tool_spans
                .iter()
                .rev()
                .find(|(id, _, _)| Some(id) == permit_id.as_ref())
                .map(|(_, _, span)| span.clone())
        };
        let execution = tracing::info_span!(parent:active_span.as_ref().and_then(tracing::Span::id).or_else(||tracing::Span::current().id()),"molecule.tool.dispatch",gen_ai.tool.name=%name);
        let invoke_fut = crate::workspace::TOOL_WORKSPACE.scope(
            self.workspace.clone(),
            provider.invoke_rich_for_job(name, args_json, job),
        );
        let mut output = invoke_fut
            .instrument(execution)
            .await
            .map_err(|e| format!("{e:#}"))?;
        externalize_tool_output_images(&self.workspace, &self.in_memory_blobs, &mut output.blocks)
            .await;
        Ok(output)
    }

    async fn invoke_batch(
        &mut self,
        calls: Vec<bindings::molecule::tools::call::ToolInvocation>,
    ) -> Vec<Result<bindings::molecule::tools::call::ToolOutput, String>> {
        let mut results = Vec::with_capacity(calls.len());
        for call in calls {
            results.push(self.invoke(call.name, call.args_json).await);
        }
        results
    }
}

/// Normalizes and stores any inline `ContentBlock::Image` returned by an
/// embedder/MCP tool into the content-addressed blob store, replacing it with
/// a compact `ContentBlock::ImageRef`.
async fn externalize_tool_output_images(
    workspace: &Workspace,
    mem_store: &Arc<std::sync::Mutex<crate::blobs::MemoryBlobStore>>,
    blocks: &mut Vec<crate::hooks::ContentBlock>,
) {
    use crate::hooks::ContentBlock;
    use base64::Engine as _;

    if !blocks.iter().any(|b| matches!(b, ContentBlock::Image(_))) {
        return;
    }

    let workspace = workspace.clone();
    let mem_store = mem_store.clone();
    let mut taken = std::mem::take(blocks);
    let max_b64 = (crate::blobs::MAX_OUTPUT_BYTES * 4) / 3;
    if let Ok(updated) = tokio::task::spawn_blocking(move || {
        for block in &mut taken {
            if let ContentBlock::Image(img) = block
                && let Ok(raw) = base64::engine::general_purpose::STANDARD.decode(&img.data_base64)
            {
                match crate::blobs::store_image_blob(&workspace, &mem_store, &img.mime_type, raw) {
                    Ok(img_ref) => *block = ContentBlock::ImageRef(img_ref),
                    Err(e) if img.data_base64.len() > max_b64 => {
                        *block = ContentBlock::Text(format!("[image omitted: {e}]"));
                    }
                    Err(_) => {}
                }
            }
        }
        taken
    })
    .await
    {
        *blocks = updated;
    }
}

// ---------------------------------------------------------------------------
// 7. molecule:policy/check
// ---------------------------------------------------------------------------
impl bindings::molecule::policy::check::Host for Arc<RunState> {
    async fn check(
        &mut self,
        call: bindings::molecule::policy::check::ToolCall,
    ) -> bindings::molecule::policy::check::Verdict {
        let job = self.job_identity();
        let policy = tracing::info_span!("molecule.policy",gen_ai.tool.call.id=%call.id,decision=tracing::field::Empty);
        let result = self
            .policy_hook
            .check_for_job(&call, job)
            .instrument(policy.clone())
            .await;
        policy.record(
            "decision",
            match &result {
                Ok(PolicyVerdict::Allow) => "allow",
                Ok(PolicyVerdict::Ask(_)) => "ask",
                Ok(PolicyVerdict::Deny(_)) => "deny",
                Err(_) => "error",
            },
        );
        match result {
            Ok(PolicyVerdict::Allow) => {
                self.resources.lock().await.push_permit(call);
                bindings::molecule::policy::check::Verdict::Allow
            }
            Ok(PolicyVerdict::Ask(id)) => {
                let mut res = self.resources.lock().await;
                if res.take_pre_approved(&id) {
                    res.push_permit(call);
                } else {
                    res.record_pending_approval(id.clone(), call);
                }
                bindings::molecule::policy::check::Verdict::Ask(id)
            }
            Ok(PolicyVerdict::Deny(reason)) => {
                bindings::molecule::policy::check::Verdict::Deny(reason)
            }
            Err(e) => bindings::molecule::policy::check::Verdict::Deny(e.to_string()),
        }
    }
}

// ---------------------------------------------------------------------------
// molecule:workspace/remote
// ---------------------------------------------------------------------------
impl RunState {
    /// The remote scope, or the error a call made without one returns.
    fn remote_scope(&self) -> Result<&crate::remote::RemoteScope, String> {
        self.remote
            .as_ref()
            .ok_or_else(|| "this run has no remote workspace".to_string())
    }

    /// Context and span for one remote call. The span is a child of the tool
    /// call's `gen_ai.tool` span and carries the same `gen_ai.*` attributes,
    /// so a remote call traces exactly like a local one.
    async fn remote_call(
        &self,
        call_id: &str,
        op: &'static str,
    ) -> (crate::hooks::RemoteCallContext, tracing::Span) {
        let (name, parent) = {
            let guard = self.resources.lock().await;
            guard
                .tool_spans
                .iter()
                .rev()
                .find(|(id, _, _)| id == call_id)
                .map(|(_, name, span)| (name.clone(), span.id()))
                .unwrap_or_default()
        };
        let span = tracing::info_span!(
            parent: parent.or_else(|| tracing::Span::current().id()),
            "molecule.workspace.remote",
            gen_ai.operation.name = "execute_tool",
            gen_ai.tool.name = %name,
            gen_ai.tool.call.id = %call_id,
            molecule.agent.path = %self.event_path,
            molecule.remote.op = op,
            molecule.outcome = tracing::field::Empty,
            molecule.remote.outcome = tracing::field::Empty,
            molecule.remote.exit_code = tracing::field::Empty,
            molecule.remote.signal = tracing::field::Empty,
            molecule.remote.queue_ms = tracing::field::Empty,
            molecule.remote.restore_ms = tracing::field::Empty,
            molecule.remote.exec_ms = tracing::field::Empty,
            molecule.remote.dropped_bytes = tracing::field::Empty,
            molecule.remote.timeout_clamped = tracing::field::Empty,
            otel.status_code = tracing::field::Empty,
        );
        let ctx = crate::hooks::RemoteCallContext {
            tool_call_id: call_id.to_string(),
            agent_path: self.event_path.clone(),
            job: self.job_identity(),
        };
        (ctx, span)
    }

    /// Merges `agent_env` onto a remote Linux container exec without leaking
    /// runner-local `TMPDIR=/work/tmp`; defaults `TMPDIR=/tmp`.
    fn remote_env(&self, mut env: Vec<(String, String)>) -> Vec<(String, String)> {
        let caller_tmpdir = env.iter().any(|(k, _)| k == "TMPDIR");
        for (k, v) in self.agent_env.iter() {
            if k == "TMPDIR" {
                continue;
            }
            env.retain(|(ek, _)| ek != k);
            env.push((k.clone(), v.clone()));
        }
        if !caller_tmpdir {
            env.push(("TMPDIR".to_string(), "/tmp".to_string()));
        }
        env
    }
}

fn record_remote_outcome(span: &tracing::Span, ok: bool) {
    span.record("molecule.outcome", if ok { "success" } else { "error" });
    if !ok {
        span.record("otel.status_code", "ERROR");
    }
}

fn record_remote_exec_outcome(
    span: &tracing::Span,
    result: &Result<crate::hooks::RemoteExecOutput, String>,
) {
    use crate::hooks::RemoteExecOutcome;
    match result {
        Ok(out) => {
            span.record("molecule.remote.outcome", out.outcome.as_str());
            span.record("molecule.remote.queue_ms", out.queue_ms);
            span.record("molecule.remote.restore_ms", out.restore_ms);
            span.record("molecule.remote.exec_ms", out.exec_ms);
            span.record("molecule.remote.dropped_bytes", out.dropped_bytes());
            span.record("molecule.remote.timeout_clamped", out.timeout_clamped);
            match &out.outcome {
                RemoteExecOutcome::Exited(0) => {
                    span.record("molecule.remote.exit_code", 0i64);
                    span.record("molecule.outcome", "success");
                }
                RemoteExecOutcome::Exited(code) => {
                    span.record("molecule.remote.exit_code", i64::from(*code));
                    span.record("molecule.outcome", "exit_nonzero");
                }
                RemoteExecOutcome::Signaled(sig) => {
                    span.record("molecule.remote.signal", i64::from(*sig));
                    span.record("molecule.outcome", "signaled");
                    span.record("otel.status_code", "ERROR");
                }
                RemoteExecOutcome::TimedOut => {
                    span.record("molecule.outcome", "timed_out");
                    span.record("otel.status_code", "ERROR");
                }
                RemoteExecOutcome::NotStarted(_) => {
                    span.record("molecule.outcome", "not_started");
                    span.record("otel.status_code", "ERROR");
                }
                RemoteExecOutcome::Lost(_) => {
                    span.record("molecule.outcome", "lost");
                    span.record("otel.status_code", "ERROR");
                }
            }
        }
        Err(_) => {
            span.record("molecule.remote.outcome", "rpc_error");
            span.record("molecule.outcome", "error");
            span.record("otel.status_code", "ERROR");
        }
    }
}

fn wit_exec_outcome(
    outcome: crate::hooks::RemoteExecOutcome,
) -> bindings::molecule::workspace::remote::ExecOutcome {
    use bindings::molecule::workspace::remote::ExecOutcome;
    match outcome {
        crate::hooks::RemoteExecOutcome::Exited(code) => ExecOutcome::Exited(code),
        crate::hooks::RemoteExecOutcome::Signaled(sig) => ExecOutcome::Signaled(sig),
        crate::hooks::RemoteExecOutcome::TimedOut => ExecOutcome::TimedOut,
        crate::hooks::RemoteExecOutcome::NotStarted(reason) => ExecOutcome::NotStarted(reason),
        crate::hooks::RemoteExecOutcome::Lost(reason) => ExecOutcome::Lost(reason),
    }
}

fn wit_remote_job_state(
    state: crate::hooks::RemoteJobState,
) -> bindings::molecule::workspace::remote::RemoteJobState {
    use bindings::molecule::workspace::remote::RemoteJobState as WitState;
    match state {
        crate::hooks::RemoteJobState::Running => WitState::Running,
        crate::hooks::RemoteJobState::Stopping => WitState::Stopping,
        crate::hooks::RemoteJobState::Finished => WitState::Finished,
    }
}

fn wit_fs_error(
    error: crate::hooks::RemoteFsError,
) -> bindings::molecule::workspace::remote::FsError {
    use bindings::molecule::workspace::remote::FsError;
    match error {
        crate::hooks::RemoteFsError::NotFound => FsError::NotFound,
        crate::hooks::RemoteFsError::Conflict => FsError::Conflict,
        crate::hooks::RemoteFsError::TooLarge(size) => FsError::TooLarge(size),
        crate::hooks::RemoteFsError::Failed(message) => FsError::Failed(message),
    }
}

impl bindings::molecule::workspace::remote::Host for Arc<RunState> {
    async fn describe(&mut self) -> Option<bindings::molecule::workspace::remote::Info> {
        let scope = self.remote.as_ref()?;
        let info = match scope.describe().await {
            Ok(info) => info,
            Err(error) => {
                // The workspace is still remote: falling back to the local
                // `/work` would silently act on the wrong tree.
                tracing::warn!(error = %format!("{error:#}"), "remote workspace describe failed");
                crate::hooks::RemoteWorkspaceInfo::default()
            }
        };
        Some(bindings::molecule::workspace::remote::Info {
            description: info.description,
            commands: info.commands,
            writable: scope.writable(),
        })
    }

    async fn exec(
        &mut self,
        call_id: String,
        req: bindings::molecule::workspace::remote::ExecRequest,
    ) -> Result<bindings::molecule::workspace::remote::ExecOutput, String> {
        if !self.shell_enabled {
            return Err("shell execution is disabled for this run".to_string());
        }
        let scope = self.remote_scope()?;
        let (ctx, span) = self.remote_call(&call_id, "exec").await;
        let env = self.remote_env(req.env);
        let result = scope
            .exec(
                &ctx,
                req.command,
                &req.cwd,
                env,
                req.stdin,
                req.timeout_ms,
                self.deadline_at,
            )
            .instrument(span.clone())
            .await;
        record_remote_exec_outcome(&span, &result);
        result.map(|out| bindings::molecule::workspace::remote::ExecOutput {
            outcome: wit_exec_outcome(out.outcome),
            stdout: out.stdout,
            stderr: out.stderr,
            stdout_dropped_bytes: out.stdout_dropped_bytes,
            stderr_dropped_bytes: out.stderr_dropped_bytes,
            queue_ms: out.queue_ms,
            restore_ms: out.restore_ms,
            exec_ms: out.exec_ms,
            timeout_clamped: out.timeout_clamped,
            effective_timeout_ms: out.effective_timeout_ms,
        })
    }

    async fn start_job(
        &mut self,
        call_id: String,
        req: bindings::molecule::workspace::remote::JobStartRequest,
    ) -> Result<bindings::molecule::workspace::remote::JobStartReply, String> {
        if !self.shell_enabled {
            return Err("shell execution is disabled for this run".to_string());
        }
        let scope = self.remote_scope()?;
        let (ctx, span) = self.remote_call(&call_id, "start_job").await;
        let env = self.remote_env(req.env);
        let deadline = if req.background {
            self.job_deadline.unwrap_or(self.deadline_at)
        } else {
            self.deadline_at
        };
        let result = scope
            .start_job(
                &ctx,
                req.id,
                req.command,
                &req.cwd,
                env,
                req.stdin,
                req.timeout_ms,
                req.background,
                req.label,
                deadline,
            )
            .instrument(span.clone())
            .await;
        record_remote_outcome(&span, result.is_ok());
        result.map(
            |reply| bindings::molecule::workspace::remote::JobStartReply {
                id: reply.id,
                state: wit_remote_job_state(reply.state),
                queue_ms: reply.queue_ms,
                restore_ms: reply.restore_ms,
                timeout_clamped: reply.timeout_clamped,
                effective_timeout_ms: reply.effective_timeout_ms,
            },
        )
    }

    async fn read_job(
        &mut self,
        call_id: String,
        id: String,
        cursor: u64,
        wait_ms: u64,
        max_bytes: u64,
    ) -> Result<bindings::molecule::workspace::remote::JobReadReply, String> {
        let scope = self.remote_scope()?;
        let (ctx, span) = self.remote_call(&call_id, "read_job").await;
        let wait = std::time::Duration::from_millis(wait_ms.min(30_000));
        let max_bytes = usize::try_from(max_bytes).unwrap_or(crate::jobs::OUTPUT_READ_LIMIT);
        let result = scope
            .read_job(&ctx, &id, cursor, wait, max_bytes)
            .instrument(span.clone())
            .await;
        record_remote_outcome(&span, result.is_ok());
        result.map(
            |reply| bindings::molecule::workspace::remote::JobReadReply {
                id: reply.id,
                bytes: reply.bytes,
                next_cursor: reply.next_cursor,
                state: wit_remote_job_state(reply.state),
                outcome: reply.outcome.map(wit_exec_outcome),
                exec_ms: reply.exec_ms,
                dropped_bytes: reply.dropped_bytes,
            },
        )
    }

    async fn stop_job(
        &mut self,
        call_id: String,
        id: String,
    ) -> Result<bindings::molecule::workspace::remote::JobReadReply, String> {
        let scope = self.remote_scope()?;
        let (ctx, span) = self.remote_call(&call_id, "stop_job").await;
        let result = scope.stop_job(&ctx, &id).instrument(span.clone()).await;
        record_remote_outcome(&span, result.is_ok());
        result.map(
            |reply| bindings::molecule::workspace::remote::JobReadReply {
                id: reply.id,
                bytes: reply.bytes,
                next_cursor: reply.next_cursor,
                state: wit_remote_job_state(reply.state),
                outcome: reply.outcome.map(wit_exec_outcome),
                exec_ms: reply.exec_ms,
                dropped_bytes: reply.dropped_bytes,
            },
        )
    }

    async fn read_file(
        &mut self,
        call_id: String,
        path: String,
        max_bytes: u64,
    ) -> Result<Vec<u8>, bindings::molecule::workspace::remote::FsError> {
        let scope = self
            .remote_scope()
            .map_err(bindings::molecule::workspace::remote::FsError::Failed)?;
        let (ctx, span) = self.remote_call(&call_id, "read_file").await;
        let result = scope
            .read_file(&ctx, &path, max_bytes)
            .instrument(span.clone())
            .await;
        record_remote_outcome(&span, result.is_ok());
        result.map_err(wit_fs_error)
    }

    async fn write_file(
        &mut self,
        call_id: String,
        path: String,
        content: Vec<u8>,
        expect: Option<Vec<u8>>,
    ) -> Result<(), bindings::molecule::workspace::remote::FsError> {
        let scope = self
            .remote_scope()
            .map_err(bindings::molecule::workspace::remote::FsError::Failed)?;
        let (ctx, span) = self.remote_call(&call_id, "write_file").await;
        let result = scope
            .write_file(&ctx, &path, content, expect)
            .instrument(span.clone())
            .await;
        record_remote_outcome(&span, result.is_ok());
        result.map_err(wit_fs_error)
    }

    async fn glob(&mut self, call_id: String, pattern: String) -> Result<Vec<String>, String> {
        let scope = self.remote_scope()?;
        let (ctx, span) = self.remote_call(&call_id, "glob").await;
        let result = scope.glob(&ctx, &pattern).instrument(span.clone()).await;
        record_remote_outcome(&span, result.is_ok());
        result
    }

    async fn grep(
        &mut self,
        call_id: String,
        pattern: String,
        path: String,
        max_matches: u32,
    ) -> Result<Vec<bindings::molecule::workspace::remote::GrepMatch>, String> {
        let scope = self.remote_scope()?;
        let (ctx, span) = self.remote_call(&call_id, "grep").await;
        let result = scope
            .grep(&ctx, &pattern, &path, max_matches as usize)
            .instrument(span.clone())
            .await;
        record_remote_outcome(&span, result.is_ok());
        result.map(|matches| {
            matches
                .into_iter()
                .map(|m| bindings::molecule::workspace::remote::GrepMatch {
                    path: m.path,
                    line: m.line,
                    text: m.text,
                })
                .collect()
        })
    }
}

// ---------------------------------------------------------------------------
// Linker registration functions
// ---------------------------------------------------------------------------

/// Link every molecule import into `linker`, generic over the store data `T`.
pub fn add_to_linker<T: Send + 'static>(
    linker: &mut Linker<T>,
    get: fn(&mut T) -> Arc<RunState>,
) -> anyhow::Result<()> {
    bindings::molecule::agent::control::add_to_linker::<T, RunStateData>(linker, get)?;
    bindings::molecule::agent::events::add_to_linker::<T, RunStateData>(linker, get)?;
    bindings::molecule::agent::spawn::add_to_linker::<T, RunStateData>(linker, get)?;
    bindings::molecule::agent::jobs::add_to_linker::<T, RunStateData>(linker, get)?;
    bindings::molecule::agent::skill_routing::add_to_linker::<T, RunStateData>(linker, get)?;
    bindings::molecule::agent::blobs::add_to_linker::<T, RunStateData>(linker, get)?;
    bindings::molecule::model::chat::add_to_linker::<T, RunStateData>(linker, get)?;
    bindings::molecule::process::spawn::add_to_linker::<T, RunStateData>(linker, get)?;
    bindings::molecule::tools::call::add_to_linker::<T, RunStateData>(linker, get)?;
    bindings::molecule::policy::check::add_to_linker::<T, RunStateData>(linker, get)?;
    bindings::molecule::workspace::remote::add_to_linker::<T, RunStateData>(linker, get)?;
    Ok(())
}

struct HasIo;

impl HasData for HasIo {
    type Data<'a> = &'a mut ResourceTable;
}

/// Link WASI p2 interfaces into `linker`: cli, clocks, filesystem, random, and io.
///
/// NOTE: `wasi:sockets` and `wasi:http` are NEVER linked.
pub fn add_wasi_to_linker<T: WasiView>(linker: &mut Linker<T>) -> anyhow::Result<()> {
    // 1. Clocks
    clocks::wall_clock::add_to_linker::<T, WasiClocks>(linker, T::clocks)?;
    clocks::monotonic_clock::add_to_linker::<T, WasiClocks>(linker, T::clocks)?;

    // 2. Filesystem
    filesystem::preopens::add_to_linker::<T, WasiFilesystem>(linker, T::filesystem)?;
    filesystem::types::add_to_linker::<T, WasiFilesystem>(linker, T::filesystem)?;

    // 3. Random
    random::random::add_to_linker::<T, WasiRandom>(linker, |t| t.ctx().ctx.random())?;
    random::insecure::add_to_linker::<T, WasiRandom>(linker, |t| t.ctx().ctx.random())?;
    random::insecure_seed::add_to_linker::<T, WasiRandom>(linker, |t| t.ctx().ctx.random())?;

    // 4. CLI
    cli::exit::add_to_linker::<T, WasiCli>(linker, T::cli)?;
    cli::environment::add_to_linker::<T, WasiCli>(linker, T::cli)?;
    cli::stdin::add_to_linker::<T, WasiCli>(linker, T::cli)?;
    cli::stdout::add_to_linker::<T, WasiCli>(linker, T::cli)?;
    cli::stderr::add_to_linker::<T, WasiCli>(linker, T::cli)?;
    cli::terminal_input::add_to_linker::<T, WasiCli>(linker, T::cli)?;
    cli::terminal_output::add_to_linker::<T, WasiCli>(linker, T::cli)?;
    cli::terminal_stdin::add_to_linker::<T, WasiCli>(linker, T::cli)?;
    cli::terminal_stdout::add_to_linker::<T, WasiCli>(linker, T::cli)?;
    cli::terminal_stderr::add_to_linker::<T, WasiCli>(linker, T::cli)?;

    // 5. IO
    wasmtime_wasi_io::bindings::wasi::io::error::add_to_linker::<T, HasIo>(linker, |t| {
        t.ctx().table
    })?;
    wasmtime_wasi_io::bindings::wasi::io::poll::add_to_linker::<T, HasIo>(linker, |t| {
        t.ctx().table
    })?;
    wasmtime_wasi_io::bindings::wasi::io::streams::add_to_linker::<T, HasIo>(linker, |t| {
        t.ctx().table
    })?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bindings::molecule::process::spawn::{Host as ProcessHost, HostChild, SpawnRequest};
    use crate::limits::Limits;
    use crate::process::test_support::{
        assert_progress_stops, progress_registry, wait_for_progress,
    };
    use crate::workspace::WorkspaceMode;
    use std::time::Duration;

    #[tokio::test]
    async fn stream_failure_is_preserved_and_charged_once() {
        use crate::bindings::molecule::model::chat::HostCompletionStream;
        struct Failed;
        #[async_trait::async_trait]
        impl ModelCompletionStream for Failed {
            fn reported_usage(&self) -> Option<crate::hooks::Usage> {
                Some(crate::hooks::Usage {
                    input_tokens: 13,
                    output_tokens: 5,
                    cached_input_tokens: Some(8),
                })
            }
            async fn next_delta(&mut self) -> anyhow::Result<Option<crate::hooks::ModelDelta>> {
                anyhow::bail!("stream failed")
            }
            async fn finish(&mut self) -> anyhow::Result<crate::hooks::Completion> {
                unreachable!()
            }
        }
        let work = tempfile::tempdir().unwrap();
        let mut state = progress_run_state(
            work.path(),
            Registry::new(Registry::default_engine().unwrap()).unwrap(),
        );
        let attempt = || {
            Arc::new(tokio::sync::Mutex::new(TracedModelStream {
                owner: Arc::downgrade(&state),
                finalized: false,
                stream: Box::new(Failed),
                span: tracing::Span::none(),
                started: Instant::now(),
                first_error: None,
                first_delta: false,
            }))
        };
        state.resources.lock().await.streams.insert(1, attempt());
        state.resources.lock().await.streams.insert(2, attempt());
        assert!(
            HostCompletionStream::next(&mut state, Resource::new_borrow(1))
                .await
                .is_none()
        );
        let error = HostCompletionStream::finish(&mut state, Resource::new_borrow(1))
            .await
            .unwrap_err();
        assert!(error.message.contains("stream failed"));
        assert!(
            HostCompletionStream::finish(&mut state, Resource::new_borrow(1))
                .await
                .is_err()
        );
        assert_eq!(state.metered_usage().input_tokens, 13);
        assert_eq!(state.metered_usage().cached_input_tokens, Some(8));
        HostCompletionStream::drop(&mut state, Resource::new_own(2))
            .await
            .unwrap();
        HostCompletionStream::drop(&mut state, Resource::new_own(2))
            .await
            .unwrap();
        assert_eq!(state.metered_usage().input_tokens, 26);
    }

    #[test]
    fn provider_errors_preserve_kind_and_partial_text() {
        let error = anyhow::Error::new(crate::hooks::ModelFailure {
            kind: crate::hooks::ErrorKind::Truncated,
            message: "output limit".into(),
            partial_text: Some("partial".into()),
        })
        .context("provider failed");
        let mapped = provider_model_error(error);
        assert_eq!(mapped.kind, crate::hooks::ErrorKind::Truncated);
        assert_eq!(mapped.message, "output limit");
        assert_eq!(mapped.partial_text.as_deref(), Some("partial"));
        assert_eq!(
            provider_model_error(anyhow::anyhow!("other")).kind,
            crate::hooks::ErrorKind::Other
        );
    }

    fn spawn_request() -> SpawnRequest {
        SpawnRequest {
            name: "progress".to_string(),
            args: vec![],
            env: vec![],
            cwd: "/work".to_string(),
            stdin: vec![],
        }
    }

    fn progress_run_state(work: &std::path::Path, registry: Registry) -> Arc<RunState> {
        let workspace = Workspace::new(work.to_path_buf(), WorkspaceMode::ReadWrite);
        Arc::new(RunState::new(
            workspace,
            registry,
            Limits::default(),
            "root",
        ))
    }

    #[tokio::test]
    async fn test_host_resource_drop_stops_child_writes() {
        let (_reg_temp, registry) = progress_registry();
        let work = tempfile::tempdir().expect("tempdir");
        let progress = work.path().join("progress");
        let mut state = progress_run_state(work.path(), registry);

        let child = ProcessHost::spawn(&mut state, spawn_request())
            .await
            .expect("spawn child");
        wait_for_progress(&progress).await;

        tokio::time::timeout(Duration::from_secs(2), HostChild::drop(&mut state, child))
            .await
            .expect("host resource drop must terminate the child promptly")
            .expect("drop child resource");
        assert_progress_stops(&progress).await;
    }

    #[tokio::test]
    async fn test_run_state_shutdown_stops_children_despite_retained_arc() {
        let (_reg_temp, registry) = progress_registry();
        let work = tempfile::tempdir().expect("tempdir");
        let progress = work.path().join("progress");
        let mut state = progress_run_state(work.path(), registry);

        let _child = ProcessHost::spawn(&mut state, spawn_request())
            .await
            .expect("spawn child");
        wait_for_progress(&progress).await;

        let retained = state.clone();
        tokio::time::timeout(Duration::from_secs(2), retained.shutdown_children())
            .await
            .expect("shutdown must terminate children promptly");
        assert_progress_stops(&progress).await;
    }

    #[tokio::test]
    async fn test_agent_env_reaches_root_and_child_runs() {
        let (_reg_temp, registry) = progress_registry();
        let work = tempfile::tempdir().expect("tempdir");
        let env = vec![("GIT_AUTHOR_NAME".to_string(), "daimyo-o-a".to_string())];
        let config = HostConfig::new(registry).agent_env(env.clone());
        let root = RunState::from_config(
            &config,
            Workspace::new(work.path().to_path_buf(), WorkspaceMode::ReadWrite),
            "root",
        );
        assert_eq!(&*root.agent_env, env.as_slice());
        let child = root.child_state(
            Workspace::new(work.path().to_path_buf(), WorkspaceMode::ReadOnly),
            0,
            "root/child-1",
        );
        assert_eq!(
            &*child.agent_env,
            env.as_slice(),
            "a subagent keeps the attribution"
        );
    }

    #[tokio::test]
    async fn test_tools_call_invoke_enforces_policy_hook_directly_and_avoids_double_prompt() {
        use crate::bindings::molecule::agent::control::Host as ControlHost;
        use crate::bindings::molecule::policy::check::Host as PolicyHost;
        use crate::bindings::molecule::tools::call::Host as ToolsHost;
        use crate::hooks::{
            ApprovalPayload, BufferedControlSource, Control, ControlSource, PolicyHook,
            PolicyVerdict, ToolOutput, ToolProvider, ToolSpec,
        };
        use std::sync::atomic::AtomicUsize;

        struct CountingProvider {
            calls: AtomicUsize,
        }
        #[async_trait::async_trait]
        impl ToolProvider for CountingProvider {
            async fn list(&self) -> anyhow::Result<Vec<ToolSpec>> {
                Ok(vec![])
            }
            async fn invoke(&self, _name: String, _args: String) -> anyhow::Result<String> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                Ok("ok".to_string())
            }
        }

        struct ScriptedPolicy {
            checks: AtomicUsize,
            verdict: std::sync::Mutex<PolicyVerdict>,
        }
        #[async_trait::async_trait]
        impl PolicyHook for ScriptedPolicy {
            async fn check(&self, _call: &ToolCall) -> anyhow::Result<PolicyVerdict> {
                self.checks.fetch_add(1, Ordering::SeqCst);
                Ok(self.verdict.lock().unwrap().clone())
            }
        }

        struct QueueControl {
            items: std::sync::Mutex<Vec<Control>>,
        }
        #[async_trait::async_trait]
        impl ControlSource for QueueControl {
            async fn poll(&self) -> Vec<Control> {
                std::mem::take(&mut *self.items.lock().unwrap())
            }
        }

        let engine = Registry::default_engine().expect("engine");
        let registry = Registry::new(engine).expect("registry");
        let work = tempfile::tempdir().expect("tempdir");

        // 1. Rogue direct invoke without calling `policy/check` is denied.
        let provider = Arc::new(CountingProvider {
            calls: AtomicUsize::new(0),
        });
        let policy = Arc::new(ScriptedPolicy {
            checks: AtomicUsize::new(0),
            verdict: std::sync::Mutex::new(PolicyVerdict::Deny("forbidden".to_string())),
        });
        let config = HostConfig::new(registry.clone())
            .tool_provider(provider.clone())
            .policy_hook(policy.clone());
        let mut state = Arc::new(RunState::from_config(
            &config,
            Workspace::new(work.path().to_path_buf(), WorkspaceMode::ReadWrite),
            "root",
        ));
        let err = ToolsHost::invoke(&mut state, "danger".into(), "{}".into())
            .await
            .unwrap_err();
        assert!(err.contains("policy denied"), "got: {err}");
        assert_eq!(provider.calls.load(Ordering::SeqCst), 0);
        assert_eq!(policy.checks.load(Ordering::SeqCst), 1);

        // 2. Direct invoke under `Ask` polls controls, re-queues unmatched Steer, and succeeds.
        *policy.verdict.lock().unwrap() = PolicyVerdict::Ask("req-1".to_string());
        let raw_ctrl = Arc::new(QueueControl {
            items: std::sync::Mutex::new(vec![
                Control::Steer("keep me".to_string()),
                Control::Approval(ApprovalPayload {
                    id: "req-1".to_string(),
                    approved: true,
                }),
            ]),
        });
        let buffered = Arc::new(BufferedControlSource::new(raw_ctrl.clone()));
        let config = HostConfig::new(registry.clone())
            .tool_provider(provider.clone())
            .policy_hook(policy.clone())
            .control_source(buffered.clone());
        let mut state = Arc::new(RunState::from_config(
            &config,
            Workspace::new(work.path().to_path_buf(), WorkspaceMode::ReadWrite),
            "root",
        ));
        let out: ToolOutput = ToolsHost::invoke(&mut state, "danger".into(), r#"{"a":1}"#.into())
            .await
            .expect("approved direct invoke");
        assert_eq!(out.text, "ok");
        assert_eq!(provider.calls.load(Ordering::SeqCst), 1);
        let remaining = buffered.poll().await;
        assert!(matches!(
            remaining.as_slice(),
            [Control::Steer(text)] if text == "keep me"
        ));

        // 3. Legitimate SDK flow (`policy/check` Ask -> `control/poll` approve -> `tools/call::invoke`)
        //    must NOT double-prompt `policy_hook`, AND permit must be single-use & arg-bound.
        policy.checks.store(0, Ordering::SeqCst);
        *policy.verdict.lock().unwrap() = PolicyVerdict::Ask("req-2".to_string());
        raw_ctrl
            .items
            .lock()
            .unwrap()
            .push(Control::Approval(ApprovalPayload {
                id: "req-2".to_string(),
                approved: true,
            }));
        let wit_call = bindings::molecule::model::types::ToolCall {
            id: "c1".into(),
            name: "danger".into(),
            args_json: r#"{"x":1}"#.into(),
        };
        let verdict = PolicyHost::check(&mut state, wit_call).await;
        assert!(matches!(
            verdict,
            bindings::molecule::policy::check::Verdict::Ask(ref id) if id == "req-2"
        ));
        let _polled = ControlHost::poll(&mut state).await;
        assert_eq!(policy.checks.load(Ordering::SeqCst), 1);

        // Tampered args must NOT consume the permit and must re-check policy (which now denies).
        *policy.verdict.lock().unwrap() = PolicyVerdict::Deny("tampered".to_string());
        let err = ToolsHost::invoke(&mut state, "danger".into(), r#"{"x":2}"#.into())
            .await
            .unwrap_err();
        assert!(err.contains("tampered"), "got: {err}");
        assert_eq!(policy.checks.load(Ordering::SeqCst), 2);

        // Matching args consume the single-use permit with ZERO extra policy checks.
        let out = ToolsHost::invoke(&mut state, "danger".into(), r#"{"x":1}"#.into())
            .await
            .expect("matching permit succeeds");
        assert_eq!(out.text, "ok");
        assert_eq!(policy.checks.load(Ordering::SeqCst), 2);

        // Replay of the same args after permit consumption re-evaluates policy and denies.
        let err = ToolsHost::invoke(&mut state, "danger".into(), r#"{"x":1}"#.into())
            .await
            .unwrap_err();
        assert!(err.contains("tampered"), "got: {err}");
        assert_eq!(policy.checks.load(Ordering::SeqCst), 3);
    }

    #[tokio::test]
    async fn test_shell_enabled_false_blocks_spawn_commands_and_jobs() {
        use crate::bindings::molecule::agent::jobs::Host as JobsHost;
        use crate::bindings::molecule::agent::types::{JobDisposition, JobLaunch, JobMode};
        use crate::jobs::SessionJobs;

        let engine = Registry::default_engine().expect("engine");
        let registry = Registry::new(engine).expect("registry");
        let work = tempfile::tempdir().expect("tempdir");
        let jobs = SessionJobs::new();
        let config = HostConfig::new(registry).shell_enabled(false).jobs(jobs);
        let mut root = Arc::new(RunState::from_config(
            &config,
            Workspace::new(work.path().to_path_buf(), WorkspaceMode::ReadWrite),
            "root",
        ));

        assert!(ProcessHost::commands(&mut root).await.is_empty());
        let spawn_err = ProcessHost::spawn(&mut root, spawn_request())
            .await
            .unwrap_err();
        assert!(
            spawn_err.contains("shell execution is disabled"),
            "{spawn_err}"
        );
        assert!(!JobsHost::enabled(&mut root).await);
        let launch = JobLaunch {
            disposition: JobDisposition::Background,
            tool_call_id: "c1".into(),
            label: "cmd".into(),
            mode: JobMode::Finite,
            name: String::new(),
            ready_log: String::new(),
        };
        let cmd_err = JobsHost::start_command(
            &mut root,
            "echo hi".into(),
            "/work".into(),
            vec![],
            launch.clone(),
        )
        .await
        .unwrap_err();
        assert!(cmd_err.contains("shell execution is disabled"), "{cmd_err}");
        let agent_err = JobsHost::start_agent(
            &mut root,
            bindings::molecule::agent::spawn::SpawnRequest {
                description: "bg".into(),
                prompt: "hi".into(),
                agent: None,
                workspace: None,
                subpath: None,
            },
            launch,
        )
        .await
        .unwrap_err();
        assert!(
            agent_err.contains("shell execution is disabled"),
            "{agent_err}"
        );

        let child = root.child_state(
            Workspace::new(work.path().to_path_buf(), WorkspaceMode::ReadOnly),
            0,
            "root/child-1",
        );
        assert!(!child.shell_enabled);
    }

    #[test]
    fn remote_env_never_leaks_runner_tmpdir_and_defaults_to_tmp() {
        let work = tempfile::tempdir().unwrap();
        let registry = Registry::new(Registry::default_engine().unwrap()).unwrap();
        let config = HostConfig::new(registry).agent_env(vec![
            ("TMPDIR".into(), "/work/tmp".into()),
            ("GIT_AUTHOR_NAME".into(), "bot".into()),
        ]);
        let state = RunState::from_config(
            &config,
            Workspace::new(work.path().to_path_buf(), WorkspaceMode::ReadWrite),
            "root",
        );
        let env = state.remote_env(vec![("FOO".into(), "bar".into())]);
        assert!(env.contains(&("TMPDIR".into(), "/tmp".into())), "{env:?}");
        assert!(
            !env.iter().any(|(k, v)| k == "TMPDIR" && v == "/work/tmp"),
            "{env:?}"
        );
        assert!(env.contains(&("GIT_AUTHOR_NAME".into(), "bot".into())));
        assert!(env.contains(&("FOO".into(), "bar".into())));

        let custom = state.remote_env(vec![("TMPDIR".into(), "/var/tmp".into())]);
        assert!(custom.contains(&("TMPDIR".into(), "/var/tmp".into())));
    }

    #[tokio::test]
    async fn test_prepare_chat_request_images_dedups_and_caps_total_bytes() {
        use crate::hooks::{ChatRequest, ContentBlock, ImageRefBlock, Message, Role, ToolChoice};

        let work = tempfile::tempdir().expect("tempdir");
        let ws = Workspace::new(work.path().to_path_buf(), WorkspaceMode::ReadWrite);
        let mem_blobs = Arc::new(std::sync::Mutex::new(
            crate::blobs::MemoryBlobStore::default(),
        ));

        // Insert a 5 MiB synthetic blob directly in the in-memory blob store
        // and reference it 5 times across messages (5 * 5 MiB = 25 MiB > 20 MiB cap).
        // Digest dedup reads & base64-encodes the blob once; the 4 newest refs
        // fit within the 20 MiB cap while the oldest ref is omitted.
        let five_mib = vec![0x42u8; 5 * 1024 * 1024];
        let sha = {
            use sha2::{Digest, Sha256};
            Sha256::digest(&five_mib)
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>()
        };
        mem_blobs.lock().unwrap().insert(sha.clone(), five_mib);
        let img_ref = ContentBlock::ImageRef(ImageRefBlock {
            mime_type: "image/png".into(),
            sha256: sha,
            bytes: (5 * 1024 * 1024) as u64,
        });

        let mut req = ChatRequest {
            messages: (0..5)
                .map(|i| Message {
                    role: Role::Tool,
                    content: format!("img-{i}"),
                    blocks: vec![img_ref.clone()],
                    reasoning: None,
                    reasoning_blocks_json: None,
                    tool_calls: vec![],
                    tool_call_id: Some(format!("c{i}")),
                    is_error: false,
                })
                .collect(),
            tools: vec![],
            max_tokens: None,
            tool_choice: ToolChoice::Auto,
            reasoning_effort: None,
            cache_key: None,
        };

        prepare_chat_request_images(&ws, &mem_blobs, &mut req)
            .await
            .expect("prepare images");

        // 4 newest images (messages[1..=4], 20 MiB total) stay resolved; oldest (messages[0])
        // exceeds the 20 MiB per-request cap and is replaced with a text omission marker.
        for i in 1..5 {
            assert!(
                matches!(req.messages[i].blocks[0], ContentBlock::Image(_)),
                "message {i} should stay resolved within 20 MiB budget"
            );
        }
        assert!(matches!(
            &req.messages[0].blocks[0],
            ContentBlock::Text(t) if t.contains("budget exceeded")
        ));
    }
}
