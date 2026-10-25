use std::collections::HashMap;
use std::sync::Arc;
use wasmtime::component::{HasData, Linker, Resource, ResourceTable};
use wasmtime_wasi::WasiView;
use wasmtime_wasi::cli::{WasiCli, WasiCliView as _};
use wasmtime_wasi::clocks::{WasiClocks, WasiClocksView as _};
use wasmtime_wasi::filesystem::{WasiFilesystem, WasiFilesystemView as _};
use wasmtime_wasi::p2::bindings::{cli, clocks, filesystem, random};
use wasmtime_wasi::random::WasiRandom;

use crate::bindings;
use crate::hooks::{
    ControlSource, DefaultGitRemote, DefaultPolicyHook, EmptyControlSource, EventSink, GitRemote,
    HostConfig, MemorySessionStore, ModelCompletionStream, ModelProvider, NoopEventSink,
    PolicyHook, SessionStore, SpawnPolicy, ToolProvider,
};
use crate::limits::Limits;
use crate::process::{ChildProcess, CommandSpec};
use crate::registry::Registry;
use crate::workspace::Workspace;

pub const DEFAULT_MAX_CHILDREN: usize = 16;
pub const DEFAULT_MAX_STREAMS: usize = 16;

/// Internal storage for host-managed resources in a run.
#[derive(Default)]
struct RunResources {
    next_id: u32,
    /// Next `child-N` index. Counts every spawn this run accepts, so a dropped
    /// child does not reuse a sibling's path.
    next_child: u32,
    children: HashMap<u32, Arc<tokio::sync::Mutex<ChildProcess>>>,
    streams: HashMap<u32, Arc<tokio::sync::Mutex<Box<dyn ModelCompletionStream>>>>,
    subagents: HashMap<u32, crate::spawn::ChildHandle>,
}

impl RunResources {
    fn alloc_id(&mut self) -> u32 {
        self.next_id = self.next_id.wrapping_add(1);
        if self.next_id == 0 {
            self.next_id = 1;
        }
        self.next_id
    }
}

/// Host runtime state for an agent execution.
pub struct RunState {
    pub workspace: Workspace,
    pub registry: Registry,
    pub limits: Limits,
    pub event_path: String,
    pub model_provider: Option<Arc<dyn ModelProvider>>,
    pub tool_provider: Option<Arc<dyn ToolProvider>>,
    pub policy_hook: Arc<dyn PolicyHook>,
    pub control_source: Arc<dyn ControlSource>,
    pub event_sink: Arc<dyn EventSink>,
    pub git_remote: Arc<dyn GitRemote>,
    pub session_store: Arc<dyn SessionStore>,
    pub spawn_policy: SpawnPolicy,
    pub max_children: usize,
    pub max_streams: usize,
    /// Subagent levels this run may still start; a child of this run gets one less.
    pub depth_remaining: u32,
    /// Absolute deadline shared with the parent: a child never runs past it.
    pub deadline_at: std::time::Instant,
    /// The component this run executes, set before the guest starts. Children
    /// spawned without a named agent inherit it instead of the registry's.
    pub agent_component: std::sync::OnceLock<wasmtime::component::Component>,
    /// Bounds how many children of this run execute at once.
    pub concurrency: Arc<tokio::sync::Semaphore>,
    /// Model usage from this run and every descendant, charged as completions finish.
    pub usage: Arc<std::sync::Mutex<crate::hooks::Usage>>,
    usage_ancestors: Vec<Arc<std::sync::Mutex<crate::hooks::Usage>>>,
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
    resources: tokio::sync::Mutex<RunResources>,
}

impl RunState {
    pub fn new(
        workspace: Workspace,
        registry: Registry,
        limits: Limits,
        event_path: impl Into<String>,
    ) -> Self {
        Self {
            workspace,
            registry,
            limits,
            event_path: event_path.into(),
            model_provider: None,
            tool_provider: None,
            policy_hook: Arc::new(DefaultPolicyHook),
            control_source: Arc::new(EmptyControlSource),
            event_sink: Arc::new(NoopEventSink),
            git_remote: Arc::new(DefaultGitRemote),
            session_store: Arc::new(MemorySessionStore::default()),
            spawn_policy: SpawnPolicy::default(),
            max_children: DEFAULT_MAX_CHILDREN,
            max_streams: DEFAULT_MAX_STREAMS,
            depth_remaining: 0,
            deadline_at: std::time::Instant::now() + limits.epoch_deadline,
            agent_component: std::sync::OnceLock::new(),
            concurrency: Arc::new(tokio::sync::Semaphore::new(1)),
            usage: Arc::new(std::sync::Mutex::new(crate::hooks::Usage {
                input_tokens: 0,
                output_tokens: 0,
            })),
            usage_ancestors: Vec::new(),
            run_cancel: Arc::new(tokio::sync::Notify::new()),
            cancel_called: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            cancel_flag: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            child_deadlines: Arc::new(std::sync::Mutex::new(Vec::new())),
            agent_env: Arc::from(Vec::new()),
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

        Self {
            workspace: ws,
            registry: config.registry.clone(),
            limits: config.limits,
            event_path: event_path.into(),
            model_provider: config.model_provider.clone(),
            tool_provider: config.tool_provider.clone(),
            policy_hook: config.policy_hook.clone(),
            control_source: config.control_source.clone(),
            event_sink: config.event_sink.clone(),
            git_remote: config.git_remote.clone(),
            session_store: config.session_store.clone(),
            spawn_policy: config.spawn_policy,
            depth_remaining: config.spawn_policy.max_depth,
            deadline_at: std::time::Instant::now() + config.limits.epoch_deadline,
            agent_component: std::sync::OnceLock::new(),
            concurrency: Arc::new(tokio::sync::Semaphore::new(max_children)),
            usage: Arc::new(std::sync::Mutex::new(crate::hooks::Usage {
                input_tokens: 0,
                output_tokens: 0,
            })),
            usage_ancestors: Vec::new(),
            run_cancel: Arc::new(tokio::sync::Notify::new()),
            cancel_called: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            cancel_flag: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            child_deadlines: Arc::new(std::sync::Mutex::new(Vec::new())),
            agent_env: Arc::from(config.agent_env.clone()),
            max_children,
            max_streams: DEFAULT_MAX_STREAMS,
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
        child.model_provider = self.model_provider.clone();
        child.tool_provider = self.tool_provider.clone();
        child.policy_hook = self.policy_hook.clone();
        child.control_source = self.control_source.clone();
        child.event_sink = self.event_sink.clone();
        child.git_remote = self.git_remote.clone();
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
        let mut messages = self.control_source.poll().await;
        if self.cancel_flag.load(std::sync::atomic::Ordering::Relaxed)
            && !messages
                .iter()
                .any(|m| matches!(m, bindings::molecule::agent::control::ControlMsg::Cancel(_)))
        {
            messages.push(bindings::molecule::agent::control::ControlMsg::Cancel(
                "parent run canceled".to_string(),
            ));
        }
        messages
    }
}

// ---------------------------------------------------------------------------
// 2. molecule:agent/events
// ---------------------------------------------------------------------------
impl bindings::molecule::agent::events::Host for Arc<RunState> {
    async fn emit(&mut self, e: bindings::molecule::agent::events::Event) {
        self.event_sink.emit(&self.event_path, e).await;
    }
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

// ---------------------------------------------------------------------------
// 4. molecule:model/chat
// ---------------------------------------------------------------------------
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
            stream_guard.next_delta().await.ok().flatten()
        } else {
            None
        }
    }

    async fn finish(
        &mut self,
        self_: Resource<bindings::molecule::model::chat::CompletionStream>,
    ) -> Result<bindings::molecule::model::chat::Completion, String> {
        let stream = {
            let guard = self.resources.lock().await;
            guard.streams.get(&self_.rep()).cloned()
        };
        if let Some(stream) = stream {
            let mut stream_guard = stream.lock().await;
            let completion = stream_guard.finish().await.map_err(|e| e.to_string())?;
            crate::spawn::add_usage(
                &mut self.usage.lock().expect("usage lock"),
                &completion.usage,
            );
            for ancestor in &self.usage_ancestors {
                crate::spawn::add_usage(
                    &mut ancestor.lock().expect("usage lock"),
                    &completion.usage,
                );
            }
            Ok(completion)
        } else {
            Err("completion stream not found".to_string())
        }
    }

    async fn drop(
        &mut self,
        rep: Resource<bindings::molecule::model::chat::CompletionStream>,
    ) -> wasmtime::Result<()> {
        let mut guard = self.resources.lock().await;
        guard.streams.remove(&rep.rep());
        Ok(())
    }
}

impl bindings::molecule::model::chat::Host for Arc<RunState> {
    async fn complete(
        &mut self,
        req: bindings::molecule::model::chat::ChatRequest,
    ) -> Result<Resource<bindings::molecule::model::chat::CompletionStream>, String> {
        let provider = match &self.model_provider {
            Some(p) => p.clone(),
            None => return Err("model provider not configured".to_string()),
        };

        {
            let guard = self.resources.lock().await;
            if guard.streams.len() >= self.max_streams {
                return Err(format!(
                    "maximum concurrent completion streams ({}) exceeded",
                    self.max_streams
                ));
            }
        }

        match provider.complete(req).await {
            Ok(stream) => {
                let mut guard = self.resources.lock().await;
                if guard.streams.len() >= self.max_streams {
                    return Err(format!(
                        "maximum concurrent completion streams ({}) exceeded",
                        self.max_streams
                    ));
                }
                let id = guard.alloc_id();
                guard
                    .streams
                    .insert(id, Arc::new(tokio::sync::Mutex::new(stream)));
                Ok(Resource::new_own(id))
            }
            Err(e) => Err(e.to_string()),
        }
    }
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

        let child = crate::process::spawn_command_with_git_remote(
            &self.registry,
            &self.workspace,
            &spec,
            &self.limits,
            self.workspace.skills_dir(),
            self.git_remote.clone(),
        );

        let id = guard.alloc_id();
        guard
            .children
            .insert(id, Arc::new(tokio::sync::Mutex::new(child)));
        Ok(Resource::new_own(id))
    }

    async fn commands(&mut self) -> Vec<String> {
        self.registry.names()
    }
}

// ---------------------------------------------------------------------------
// 6. molecule:tools/call
// ---------------------------------------------------------------------------
impl bindings::molecule::tools::call::Host for Arc<RunState> {
    async fn list(&mut self) -> Vec<bindings::molecule::tools::call::ToolSpec> {
        if let Some(provider) = &self.tool_provider {
            provider.list().await.unwrap_or_default()
        } else {
            Vec::new()
        }
    }

    async fn invoke(&mut self, name: String, args_json: String) -> Result<String, String> {
        if let Some(provider) = &self.tool_provider {
            provider
                .invoke(name, args_json)
                .await
                .map_err(|e| e.to_string())
        } else {
            Err("tool provider not configured".to_string())
        }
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
        self.policy_hook
            .check(&call)
            .await
            .map(Into::into)
            .unwrap_or_else(|e| bindings::molecule::policy::check::Verdict::Deny(e.to_string()))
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
    bindings::molecule::model::chat::add_to_linker::<T, RunStateData>(linker, get)?;
    bindings::molecule::process::spawn::add_to_linker::<T, RunStateData>(linker, get)?;
    bindings::molecule::tools::call::add_to_linker::<T, RunStateData>(linker, get)?;
    bindings::molecule::policy::check::add_to_linker::<T, RunStateData>(linker, get)?;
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
}
