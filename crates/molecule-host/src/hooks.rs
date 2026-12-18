use crate::limits::{Limits, SharedMemoryBudget};
use crate::registry::Registry;
use async_trait::async_trait;
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

// Re-export WIT types used by hooks
pub use crate::bindings::molecule::agent::types::{
    ActionSpace, ApprovalPayload, Config as AgentConfig, Control, Delta, DeltaKind, Event,
    Limits as AgentLimits, Outcome, Request as RunRequest, SpawnRequest, Status, TextEvent,
    ToolResult, WorkspaceMode as AgentWorkspaceMode,
};
pub use crate::bindings::molecule::model::chat::{
    ChatRequest, Completion, ErrorKind, ModelDelta, ToolChoice,
};
pub use crate::bindings::molecule::model::types::{
    AudioBlock, ContentBlock, ImageBlock, ImageRefBlock, Message, ResourceLinkBlock, Role,
    ToolCall, ToolSpec, Usage,
};
pub use crate::bindings::molecule::policy::check::Verdict;
pub use crate::bindings::molecule::tools::call::ToolOutput;

/// A provider failure with a machine-readable kind and optional partial output.
#[derive(Debug, thiserror::Error)]
#[error("{message}")]
pub struct ModelFailure {
    pub kind: ErrorKind,
    pub message: String,
    pub partial_text: Option<String>,
}

/// Stream of model deltas plus the final completion.
#[async_trait]
pub trait ModelCompletionStream: Send + Sync {
    /// Last provider-reported counts, including usage received before an error.
    fn reported_usage(&self) -> Option<Usage> {
        None
    }

    /// Override when the wire format permits completions without token counts.
    fn usage_reported(&self) -> bool {
        true
    }

    /// Cache creation tokens included in total input, when reported.
    fn cache_write_tokens(&self) -> Option<u64> {
        None
    }

    async fn next_delta(&mut self) -> anyhow::Result<Option<ModelDelta>>;
    async fn finish(&mut self) -> anyhow::Result<Completion>;
}

/// Model provider trait.
#[async_trait]
pub trait ModelProvider: Send + Sync {
    /// The model identifier configured for requests, if known.
    fn model_name(&self) -> Option<&str> {
        None
    }

    async fn complete(
        &self,
        request: ChatRequest,
    ) -> anyhow::Result<Box<dyn ModelCompletionStream>>;
}

/// Tool provider trait (embedder-provided tools, e.g. MCP).
#[async_trait]
pub trait ToolProvider: Send + Sync {
    async fn list(&self) -> anyhow::Result<Vec<ToolSpec>>;
    async fn invoke(&self, name: String, args_json: String) -> anyhow::Result<String>;

    /// Rich invocation returning structured JSON, multimodal content blocks,
    /// metadata, and explicit error signaling. Embedders that only return text
    /// keep the default implementation delegating to [`ToolProvider::invoke`].
    async fn invoke_rich(&self, name: String, args_json: String) -> anyhow::Result<ToolOutput> {
        let text = self.invoke(name, args_json).await?;
        Ok(ToolOutput {
            text,
            blocks: Vec::new(),
            structured_json: None,
            meta_json: None,
            is_error: false,
        })
    }

    /// Rich invocation carrying the owning background job identity, when the
    /// tool call runs inside a session job. Defaults to [`ToolProvider::invoke_rich`].
    async fn invoke_rich_for_job(
        &self,
        name: String,
        args_json: String,
        _job: Option<JobIdentity>,
    ) -> anyhow::Result<ToolOutput> {
        self.invoke_rich(name, args_json).await
    }
}

/// Per-command host capability gating. Every capability defaults to `false` so
/// command components stay maximally isolated unless explicitly opted in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CommandCapabilities {
    /// Link `molecule:git/remote`.
    pub git_remote: bool,
    /// Link `molecule:process/spawn`.
    pub process_spawn: bool,
    /// Link policy-checked `molecule:tools/call`.
    pub tools_call: bool,
    /// Link host-mediated `wasi:http/outgoing-handler`.
    pub http_outgoing: bool,
}

impl CommandCapabilities {
    /// Default capabilities for stock Molecule commands (`git` gets
    /// `git_remote`, `bash` gets `process_spawn`; all other commands get none).
    pub fn default_for(command_name: &str) -> Self {
        match command_name {
            "git" => Self {
                git_remote: true,
                ..Self::default()
            },
            "bash" => Self {
                process_spawn: true,
                ..Self::default()
            },
            _ => Self::default(),
        }
    }
}

/// A background job's engine identity at the time one of its tool calls runs.
/// The host supplies it only when the call executes inside a session job, so
/// policy can park or audit work under the job that owns it.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct JobIdentity {
    pub generation: String,
    pub native_id: String,
}

/// Policy hook verdict enum or WIT Verdict re-use.
/// Spec: `PolicyHook (Allow | Deny(String) | Ask(String), default allow)`
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum PolicyVerdict {
    #[default]
    Allow,
    Deny(String),
    Ask(String),
}

impl From<PolicyVerdict> for Verdict {
    fn from(v: PolicyVerdict) -> Self {
        match v {
            PolicyVerdict::Allow => Verdict::Allow,
            PolicyVerdict::Deny(msg) => Verdict::Deny(msg),
            PolicyVerdict::Ask(msg) => Verdict::Ask(msg),
        }
    }
}

#[async_trait]
pub trait PolicyHook: Send + Sync {
    async fn check(&self, call: &ToolCall) -> anyhow::Result<PolicyVerdict> {
        let _ = call;
        Ok(PolicyVerdict::Allow)
    }

    /// Check a tool call with the owning background job, when there is one.
    /// A hook that does not distinguish background work keeps its `check`
    /// behavior.
    async fn check_for_job(
        &self,
        call: &ToolCall,
        job: Option<JobIdentity>,
    ) -> anyhow::Result<PolicyVerdict> {
        let _ = job;
        self.check(call).await
    }
}

/// Default policy hook that allows everything.
pub struct DefaultPolicyHook;
#[async_trait]
impl PolicyHook for DefaultPolicyHook {}

/// Control source trait (`async fn poll(&self) -> Vec<Control>`).
#[async_trait]
pub trait ControlSource: Send + Sync {
    async fn poll(&self) -> Vec<Control>;

    /// Poll only controls addressed to this session job, or the root reply
    /// when `job` is absent. Hosts with approval queues override this so one
    /// concurrent run cannot consume another run's approval.
    async fn poll_for_job(&self, job: Option<JobIdentity>) -> Vec<Control> {
        let _ = job;
        self.poll().await
    }

    /// Re-queue unmatched controls polled while awaiting a specific approval
    /// (such as `Control::Steer` or sibling `Control::Approval` messages) so
    /// the next poll receives them in order. Returns `true` if accepted.
    fn requeue_for_job(&self, _job: Option<JobIdentity>, _controls: Vec<Control>) -> bool {
        false
    }
}

/// Wrapper around any [`ControlSource`] that supports synchronous re-queuing
/// of unmatched control messages (keyed by [`JobIdentity`]).
pub struct BufferedControlSource {
    inner: Arc<dyn ControlSource>,
    requeued: Mutex<HashMap<Option<JobIdentity>, VecDeque<Control>>>,
}

impl BufferedControlSource {
    pub fn new(inner: Arc<dyn ControlSource>) -> Self {
        Self {
            inner,
            requeued: Mutex::new(HashMap::new()),
        }
    }

    fn drain_buffered(&self, job: &Option<JobIdentity>) -> Vec<Control> {
        let mut guard = self
            .requeued
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .remove(job)
            .map(|q| q.into_iter().collect())
            .unwrap_or_default()
    }
}

#[async_trait]
impl ControlSource for BufferedControlSource {
    async fn poll(&self) -> Vec<Control> {
        self.poll_for_job(None).await
    }

    async fn poll_for_job(&self, job: Option<JobIdentity>) -> Vec<Control> {
        let mut items = self.drain_buffered(&job);
        items.extend(self.inner.poll_for_job(job).await);
        items
    }

    fn requeue_for_job(&self, job: Option<JobIdentity>, controls: Vec<Control>) -> bool {
        if controls.is_empty() {
            return true;
        }
        let mut guard = self
            .requeued
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.entry(job).or_default().extend(controls);
        true
    }
}

/// Default control source returning empty vector.
pub struct EmptyControlSource;
#[async_trait]
impl ControlSource for EmptyControlSource {
    async fn poll(&self) -> Vec<Control> {
        Vec::new()
    }
}

/// Event sink trait (events tagged with a run path such as `root` or `root/child-2`).
#[async_trait]
pub trait EventSink: Send + Sync {
    /// Authoritative host usage, once per metered attempt, independent of guest events.
    fn model_usage(&self, _path: &str, _usage: Usage) {}

    fn model_usage_missing(&self, _path: &str) {}

    /// Optional estimate for one billable attempt. None means unpriced.
    fn estimate_cost(&self, _usage: Usage, _writes: Option<u64>) -> Option<f64> {
        None
    }

    fn model_usage_with_cache(&self, path: &str, usage: Usage, _writes: Option<u64>) {
        self.model_usage(path, usage);
    }

    async fn emit(&self, path: &str, event: Event);
}

/// Default no-op event sink.
pub struct NoopEventSink;
#[async_trait]
impl EventSink for NoopEventSink {
    async fn emit(&self, _path: &str, _event: Event) {}
}

/// Git remote service type matching WIT.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GitService {
    UploadPack,
    ReceivePack,
}

/// Git connection trait.
#[async_trait]
pub trait GitConnection: Send + Sync {
    async fn write(&mut self, data: Vec<u8>) -> anyhow::Result<()>;
    async fn read(&mut self) -> anyhow::Result<Option<Vec<u8>>>;
    async fn finish(&mut self) -> anyhow::Result<()>;
}

/// GitRemote trait: default denies.
#[async_trait]
pub trait GitRemote: Send + Sync {
    async fn connect(
        &self,
        url: &str,
        service: GitService,
    ) -> anyhow::Result<Box<dyn GitConnection>> {
        let _ = (url, service);
        anyhow::bail!("git remote access denied by default policy")
    }
}

/// Default git remote denying connections.
pub struct DefaultGitRemote;
#[async_trait]
impl GitRemote for DefaultGitRemote {}

/// Spawn policy: max_depth, max_concurrency; default 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SpawnPolicy {
    pub max_depth: u32,
    pub max_concurrency: u32,
}

/// Session store trait: load and save by conversation id.
#[async_trait]
pub trait SessionStore: Send + Sync {
    async fn load(&self, conversation_id: &str) -> anyhow::Result<Option<Vec<u8>>>;
    async fn save(&self, conversation_id: &str, session: &[u8]) -> anyhow::Result<()>;
}

/// Default in-memory session store.
pub struct MemorySessionStore {
    sessions: tokio::sync::RwLock<std::collections::HashMap<String, Vec<u8>>>,
}

impl Default for MemorySessionStore {
    fn default() -> Self {
        Self {
            sessions: tokio::sync::RwLock::new(std::collections::HashMap::new()),
        }
    }
}

#[async_trait]
impl SessionStore for MemorySessionStore {
    async fn load(&self, conversation_id: &str) -> anyhow::Result<Option<Vec<u8>>> {
        let guard = self.sessions.read().await;
        Ok(guard.get(conversation_id).cloned())
    }

    async fn save(&self, conversation_id: &str, session: &[u8]) -> anyhow::Result<()> {
        let mut guard = self.sessions.write().await;
        guard.insert(conversation_id.to_string(), session.to_vec());
        Ok(())
    }
}

/// HostConfig builder taking all hooks, plus Limits, Registry and a skills dir.
#[derive(Clone)]
pub struct HostConfig {
    pub limits: Limits,
    pub registry: Registry,
    pub skills_dir: Option<PathBuf>,
    pub model_provider: Option<Arc<dyn ModelProvider>>,
    /// Optional model for summarization across the whole agent tree.
    pub compaction_provider: Option<Arc<dyn ModelProvider>>,
    /// Optional model for child work, including detached agent jobs.
    pub subagent_provider: Option<Arc<dyn ModelProvider>>,
    pub skill_router: Option<crate::routing::SkillRouter>,
    pub tool_provider: Option<Arc<dyn ToolProvider>>,
    pub policy_hook: Arc<dyn PolicyHook>,
    pub control_source: Arc<dyn ControlSource>,
    pub event_sink: Arc<dyn EventSink>,
    pub git_remote: Arc<dyn GitRemote>,
    /// Host-mediated HTTP handler for commands granted `http_outgoing`.
    /// Defaults to [`crate::http::DefaultHttpHandler`] (denies all requests).
    pub http_handler: Arc<dyn crate::http::HttpHandler>,
    /// Per-command capability overrides (keyed by command name, e.g. `"js"`,
    /// `"bun"`, `"node"`, `"tool"`). Unlisted commands fall back to
    /// [`CommandCapabilities::default_for`].
    pub command_capabilities: std::collections::HashMap<String, CommandCapabilities>,
    pub spawn_policy: SpawnPolicy,
    pub session_store: Arc<dyn SessionStore>,
    /// Environment every agent instance starts with. The SDK's shell exports
    /// it to the commands it spawns, so an embedder can set, say, git commit
    /// attribution (`GIT_AUTHOR_NAME`, …) without the guest choosing it.
    /// Never put a credential here: the guest can read it.
    pub agent_env: Vec<(String, String)>,
    /// Session job registry. `None` refuses a background launch.
    pub jobs: Option<crate::jobs::SessionJobs>,
    /// Native id of the job executing this run, when it is itself a job.
    pub parent_native_id: Option<String>,
    /// Engine launch generation for this session's jobs. Paired with
    /// `parent_native_id` for the policy hook; `None` when the embedder has no
    /// engine identity to report.
    pub job_generation: Option<String>,
    /// Cancel flag of the foreground reply. Background jobs ignore it.
    pub foreground_cancel: Arc<std::sync::atomic::AtomicBool>,
    /// Absolute deadline of session jobs. A background child is bounded by
    /// the session, never by the reply that launched it: with no separate
    /// deadline it would inherit the turn's and could not outlive it.
    pub job_deadline: Option<std::time::Instant>,
    /// Whether shell command execution (`bash`, `molecule:process/spawn`,
    /// background jobs) is permitted for this run and its subagents.
    /// Defaults to `true`.
    pub shell_enabled: bool,
    /// Optional shared memory ledger bounding this workload (and optionally a
    /// parent runner-wide pool) across the root agent, subagents, and commands.
    pub memory_budget: Option<SharedMemoryBudget>,
}

impl HostConfig {
    pub fn new(registry: Registry) -> Self {
        Self {
            limits: Limits::default(),
            registry,
            skills_dir: None,
            model_provider: None,
            compaction_provider: None,
            subagent_provider: None,
            skill_router: None,
            tool_provider: None,
            policy_hook: Arc::new(DefaultPolicyHook),
            control_source: Arc::new(EmptyControlSource),
            event_sink: Arc::new(NoopEventSink),
            git_remote: Arc::new(DefaultGitRemote),
            http_handler: Arc::new(crate::http::DefaultHttpHandler),
            command_capabilities: std::collections::HashMap::new(),
            spawn_policy: SpawnPolicy::default(),
            session_store: Arc::new(MemorySessionStore::default()),
            agent_env: Vec::new(),
            jobs: None,
            parent_native_id: None,
            job_generation: None,
            foreground_cancel: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            job_deadline: None,
            shell_enabled: true,
            memory_budget: None,
        }
    }

    /// Sets the environment every agent instance starts with (see
    /// [`HostConfig::agent_env`]).
    pub fn agent_env(mut self, env: Vec<(String, String)>) -> Self {
        self.agent_env = env;
        self
    }

    pub fn limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }

    pub fn skills_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.skills_dir = Some(dir.into());
        self
    }

    pub fn model_provider(mut self, provider: Arc<dyn ModelProvider>) -> Self {
        self.model_provider = Some(provider);
        self
    }

    pub fn compaction_provider(mut self, provider: Arc<dyn ModelProvider>) -> Self {
        self.compaction_provider = Some(provider);
        self
    }

    pub fn subagent_provider(mut self, provider: Arc<dyn ModelProvider>) -> Self {
        self.subagent_provider = Some(provider);
        self
    }

    pub fn skill_router(mut self, router: crate::routing::SkillRouter) -> Self {
        self.skill_router = Some(router);
        self
    }

    pub fn tool_provider(mut self, provider: Arc<dyn ToolProvider>) -> Self {
        self.tool_provider = Some(provider);
        self
    }

    pub fn policy_hook(mut self, hook: Arc<dyn PolicyHook>) -> Self {
        self.policy_hook = hook;
        self
    }

    pub fn control_source(mut self, source: Arc<dyn ControlSource>) -> Self {
        self.control_source = source;
        self
    }

    pub fn event_sink(mut self, sink: Arc<dyn EventSink>) -> Self {
        self.event_sink = sink;
        self
    }

    /// Sets the GitRemote hook.
    ///
    /// The hook is propagated to every command a run spawns (directly or
    /// through a subagent); the default denies every connection.
    pub fn git_remote(mut self, remote: Arc<dyn GitRemote>) -> Self {
        self.git_remote = remote;
        self
    }

    /// Sets the host-mediated HTTP handler for commands granted
    /// [`CommandCapabilities::http_outgoing`].
    pub fn http_handler(mut self, handler: Arc<dyn crate::http::HttpHandler>) -> Self {
        self.http_handler = handler;
        self
    }

    /// Grants explicit capabilities to a named command component (e.g. `"js"`,
    /// `"bun"`, `"node"`, `"tool"`).
    pub fn command_capability(
        mut self,
        command: impl Into<String>,
        caps: CommandCapabilities,
    ) -> Self {
        self.command_capabilities.insert(command.into(), caps);
        self
    }

    /// Effective capabilities for `command`.
    pub fn capabilities_for(&self, command: &str) -> CommandCapabilities {
        self.command_capabilities
            .get(command)
            .copied()
            .unwrap_or_else(|| CommandCapabilities::default_for(command))
    }

    /// Sets the SpawnPolicy.
    ///
    /// `spawn_policy.max_concurrency` configures the maximum concurrent child processes;
    /// `max_depth` is reserved for future subagent hierarchy enforcement.
    pub fn spawn_policy(mut self, policy: SpawnPolicy) -> Self {
        self.spawn_policy = policy;
        self
    }

    /// Sets the SessionStore.
    ///
    /// Note: Reserved for future conversation/session persistence; currently stored in
    /// `RunState` but not read by current linker implementations.
    pub fn session_store(mut self, store: Arc<dyn SessionStore>) -> Self {
        self.session_store = store;
        self
    }

    /// Session jobs this run may start. The same registry outlives the turn.
    pub fn jobs(mut self, jobs: crate::jobs::SessionJobs) -> Self {
        self.jobs = Some(jobs);
        self
    }

    /// Names the job executing this run, so children record it as their parent.
    pub fn parent_native_id(mut self, native_id: impl Into<String>) -> Self {
        self.parent_native_id = Some(native_id.into());
        self
    }

    /// The engine generation this session's jobs are reported under. Policy
    /// receives it with the owning native id for a background tool call.
    pub fn job_generation(mut self, generation: impl Into<String>) -> Self {
        self.job_generation = Some(generation.into());
        self
    }

    /// The reply cancel flag. It ends foreground jobs and foreground waits only.
    pub fn foreground_cancel(mut self, cancel: Arc<std::sync::atomic::AtomicBool>) -> Self {
        self.foreground_cancel = cancel;
        self
    }

    /// The absolute deadline session jobs are bounded by. A background child
    /// must use this, not the reply deadline in [`HostConfig::limits`].
    pub fn job_deadline(mut self, deadline: std::time::Instant) -> Self {
        self.job_deadline = Some(deadline);
        self
    }

    /// Enables or disables shell execution (`bash`, `molecule:process/spawn`,
    /// background jobs) independently of the file tools action space.
    pub fn shell_enabled(mut self, enabled: bool) -> Self {
        self.shell_enabled = enabled;
        self
    }

    /// Sets a shared workload/runner memory ledger enforced across the root
    /// agent, subagents, and nested command components.
    pub fn memory_budget(mut self, budget: SharedMemoryBudget) -> Self {
        self.memory_budget = Some(budget);
        self
    }
}
