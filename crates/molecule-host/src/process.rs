use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::Instant;
use tokio::io::AsyncWrite;
use wasmtime::Store;
use wasmtime::component::{Linker, Resource, ResourceTable};
use wasmtime_wasi::cli::{IsTerminal, StdoutStream};
use wasmtime_wasi::p2::pipe::MemoryInputPipe;
use wasmtime_wasi::{I32Exit, WasiCtx, WasiCtxBuilder, WasiCtxView, WasiView};

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::AtomicU64;
use std::time::Duration;
use wasmtime_wasi_http::{WasiHttpCtx, WasiHttpCtxView, WasiHttpView};

use crate::hooks::{
    CommandCapabilities, Control, ControlSource, DefaultGitRemote, DefaultPolicyHook,
    EmptyControlSource, GitRemote, JobIdentity, PolicyHook, PolicyVerdict, ToolCall, ToolOutput,
    ToolProvider, ToolSpec,
};
use crate::http::{DefaultHttpHandler, HttpHandler, WasiHttpBridge};
use crate::limits::{Limits, MemoryLimiter, SharedMemoryBudget};
use crate::registry::Registry;
use crate::workspace::Workspace;

mod git_bindings {
    wasmtime::component::bindgen!({
        path: "../../wit",
        inline: "package molecule:command-host; world git-imports { import molecule:git/remote@0.1.0; }",
        world: "git-imports",
        imports: { default: async },
        with: {
            "molecule:git/remote.connection": super::GitConnectionResource,
        },
    });
}

/// A command component importing `molecule:process/spawn` runs its child
/// commands the same way the host runs it: another instance of the same
/// registry, never an OS process. The background `bash` component uses this
/// to run every non-builtin name a script calls.
mod spawn_bindings {
    wasmtime::component::bindgen!({
        path: "../../wit",
        inline: "package molecule:command-host-spawn; world spawn-imports { import molecule:process/spawn@0.1.0; }",
        world: "spawn-imports",
        imports: { default: async },
        with: {
            "molecule:process/spawn.child": super::CommandChild,
        },
    });
}

/// One child command a command component started.
pub struct CommandChild {
    child: Arc<tokio::sync::Mutex<ChildProcess>>,
}

/// Most child commands one command component may hold at once.
const MAX_NESTED_CHILDREN: usize = 32;
/// Deepest nesting of command components. A script that runs itself is a
/// fork bomb without this; the session deadline alone does not bound it.
const MAX_NESTED_DEPTH: u32 = 8;

pub struct GitConnectionResource(Box<dyn crate::hooks::GitConnection>);

impl git_bindings::molecule::git::remote::Host for CommandStoreState {
    async fn connect(
        &mut self,
        url: String,
        service: git_bindings::molecule::git::remote::Service,
    ) -> Result<wasmtime::component::Resource<GitConnectionResource>, String> {
        use crate::hooks::GitService;
        use git_bindings::molecule::git::remote::Service;
        let service = match service {
            Service::UploadPack => GitService::UploadPack,
            Service::ReceivePack => GitService::ReceivePack,
        };
        let connection = self
            .context
            .git_remote
            .connect(&url, service)
            .await
            .map_err(|e| format!("{e:#}"))?;
        self.table
            .push(GitConnectionResource(connection))
            .map_err(|e| e.to_string())
    }
}

impl git_bindings::molecule::git::remote::HostConnection for CommandStoreState {
    async fn write(
        &mut self,
        connection: wasmtime::component::Resource<GitConnectionResource>,
        data: Vec<u8>,
    ) -> Result<(), String> {
        self.table
            .get_mut(&connection)
            .map_err(|e| e.to_string())?
            .0
            .write(data)
            .await
            .map_err(|e| e.to_string())
    }

    async fn read(
        &mut self,
        connection: wasmtime::component::Resource<GitConnectionResource>,
    ) -> Result<Option<Vec<u8>>, String> {
        self.table
            .get_mut(&connection)
            .map_err(|e| e.to_string())?
            .0
            .read()
            .await
            .map_err(|e| e.to_string())
    }

    async fn finish(
        &mut self,
        connection: wasmtime::component::Resource<GitConnectionResource>,
    ) -> Result<(), String> {
        self.table
            .get_mut(&connection)
            .map_err(|e| e.to_string())?
            .0
            .finish()
            .await
            .map_err(|e| e.to_string())
    }

    async fn drop(
        &mut self,
        connection: wasmtime::component::Resource<GitConnectionResource>,
    ) -> wasmtime::Result<()> {
        self.table.delete(connection)?;
        Ok(())
    }
}

impl wasmtime::component::HasData for CommandStoreState {
    type Data<'a> = &'a mut Self;
}

/// Host hooks and capability policy propagated to command components (and any
/// nested commands spawned by `bash`).
#[derive(Clone)]
pub struct CommandHostContext {
    pub git_remote: Arc<dyn GitRemote>,
    pub http_handler: Arc<dyn HttpHandler>,
    pub tool_provider: Option<Arc<dyn ToolProvider>>,
    pub policy_hook: Arc<dyn PolicyHook>,
    pub control_source: Arc<dyn ControlSource>,
    pub job_identity: Option<JobIdentity>,
    pub command_capabilities: HashMap<String, CommandCapabilities>,
    /// Optional shared workload/runner memory ledger charged by this command
    /// and every nested command it spawns.
    pub memory_budget: Option<SharedMemoryBudget>,
}

impl Default for CommandHostContext {
    fn default() -> Self {
        Self {
            git_remote: Arc::new(DefaultGitRemote),
            http_handler: Arc::new(DefaultHttpHandler),
            tool_provider: None,
            policy_hook: Arc::new(DefaultPolicyHook),
            control_source: Arc::new(EmptyControlSource),
            job_identity: None,
            command_capabilities: HashMap::new(),
            memory_budget: None,
        }
    }
}

impl CommandHostContext {
    pub fn capabilities_for(&self, command: &str) -> CommandCapabilities {
        self.command_capabilities
            .get(command)
            .copied()
            .unwrap_or_else(|| CommandCapabilities::default_for(command))
    }
}

fn add_command_imports(
    linker: &mut Linker<CommandStoreState>,
    caps: CommandCapabilities,
) -> anyhow::Result<()> {
    crate::linker::add_wasi_to_linker(linker)?;
    if caps.git_remote {
        git_bindings::molecule::git::remote::add_to_linker::<_, CommandStoreState>(linker, |s| s)?;
    }
    if caps.process_spawn {
        spawn_bindings::molecule::process::spawn::add_to_linker::<_, CommandStoreState>(
            linker,
            |s| s,
        )?;
    }
    if caps.tools_call {
        crate::bindings::molecule::tools::call::add_to_linker::<_, CommandStoreState>(
            linker,
            |s| s,
        )?;
    }
    if caps.http_outgoing {
        wasmtime_wasi_http::p2::add_only_http_to_linker_async(linker)?;
    }
    Ok(())
}

// Re-export WIT OutputChunk
pub use crate::bindings::molecule::process::spawn::OutputChunk;

/// Bytes each of stdout and stderr may buffer for the direct command entry points
/// (`run_command`, `run_command_with_limits`, `run_command_with_options`). The cap is per
/// stream. A guest write past it fails the command with exit code `-1`; the bytes up to
/// the cap are still returned in the `CommandOutput`.
pub const OUTPUT_CAP_BYTES: usize = 10 * 1024 * 1024;

/// Specification for a command execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandSpec {
    pub name: String,
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
    pub cwd: String,
    pub stdin: Vec<u8>,
}

impl CommandSpec {
    pub fn new(name: impl Into<String>, args: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self {
            name: name.into(),
            args: args.into_iter().map(Into::into).collect(),
            env: Vec::new(),
            cwd: "/work".to_string(),
            stdin: Vec::new(),
        }
    }
}

/// Output of a completed command execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandOutput {
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    pub code: i32,
}

static CMD_TOOL_CALL_SEQ: AtomicU64 = AtomicU64::new(1);

/// Host-built-in zero-FS command name that enforces a wall-clock deadline on a
/// child Wasm command and exits `124` on timeout.
pub const HOST_TIMEOUT_COMMAND: &str = "timeout";

/// Command names advertised to guests via `molecule:process/spawn::commands()`.
/// Includes every command in `registry` plus the zero-FS host `timeout` wrapper.
pub(crate) fn advertised_commands(registry: &Registry) -> Vec<String> {
    let mut names = registry.names();
    if !names.iter().any(|n| n == HOST_TIMEOUT_COMMAND) {
        names.push(HOST_TIMEOUT_COMMAND.to_string());
        names.sort();
    }
    names
}

fn limiter_for(limits: &Limits, context: &CommandHostContext) -> MemoryLimiter {
    match &context.memory_budget {
        Some(budget) => MemoryLimiter::with_limit_and_budget(limits.memory_bytes, budget.clone()),
        None => MemoryLimiter::new(limits.memory_bytes),
    }
}

struct ParsedTimeout {
    duration: Duration,
    inner: CommandSpec,
}

fn parse_timeout_duration(raw: &str) -> Result<Duration, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("timeout: invalid time interval ''".to_string());
    }
    let (num_str, multiplier) = if let Some(n) = trimmed.strip_suffix("ms") {
        (n, 0.001_f64)
    } else if let Some(n) = trimmed.strip_suffix('s') {
        (n, 1.0_f64)
    } else if let Some(n) = trimmed.strip_suffix('m') {
        (n, 60.0_f64)
    } else if let Some(n) = trimmed.strip_suffix('h') {
        (n, 3600.0_f64)
    } else if let Some(n) = trimmed.strip_suffix('d') {
        (n, 86400.0_f64)
    } else {
        (trimmed, 1.0_f64)
    };
    let value: f64 = num_str
        .parse()
        .map_err(|_| format!("timeout: invalid time interval '{raw}'"))?;
    if !value.is_finite() || value < 0.0 {
        return Err(format!("timeout: invalid time interval '{raw}'"));
    }
    let secs = value * multiplier;
    if !secs.is_finite() {
        return Err(format!("timeout: time interval too large '{raw}'"));
    }
    // Duration::try_from_secs_f64 caps at u64::MAX seconds.
    Duration::try_from_secs_f64(secs).map_err(|_| format!("timeout: invalid time interval '{raw}'"))
}

fn parse_timeout_spec(spec: &CommandSpec) -> Result<ParsedTimeout, String> {
    let mut idx = 0usize;
    while idx < spec.args.len() {
        let arg = &spec.args[idx];
        if arg == "--" {
            idx += 1;
            break;
        }
        if !arg.starts_with('-') || arg == "-" {
            break;
        }
        match arg.as_str() {
            "--preserve-status" | "--foreground" | "-v" | "--verbose" => {
                idx += 1;
            }
            "-s" | "--signal" => {
                idx += 1;
                if idx >= spec.args.len() {
                    return Err(format!("timeout: option '{arg}' requires an argument"));
                }
                idx += 1;
            }
            "-k" | "--kill-after" => {
                idx += 1;
                let Some(val) = spec.args.get(idx) else {
                    return Err(format!("timeout: option '{arg}' requires an argument"));
                };
                parse_timeout_duration(val)?;
                idx += 1;
            }
            other if other.starts_with("--signal=") || other.starts_with("-s") => {
                idx += 1;
            }
            other if let Some(val) = other.strip_prefix("--kill-after=") => {
                parse_timeout_duration(val)?;
                idx += 1;
            }
            other if let Some(val) = other.strip_prefix("-k") => {
                parse_timeout_duration(val)?;
                idx += 1;
            }
            other => {
                return Err(format!("timeout: unrecognized option '{other}'"));
            }
        }
    }

    let Some(dur_raw) = spec.args.get(idx) else {
        return Err("timeout: missing duration operand".to_string());
    };
    let duration = parse_timeout_duration(dur_raw)?;
    idx += 1;

    let Some(cmd_name) = spec.args.get(idx) else {
        return Err("timeout: missing command operand".to_string());
    };
    let inner_args = spec.args[idx + 1..].to_vec();
    Ok(ParsedTimeout {
        duration,
        inner: CommandSpec {
            name: cmd_name.clone(),
            args: inner_args,
            env: spec.env.clone(),
            cwd: spec.cwd.clone(),
            stdin: spec.stdin.clone(),
        },
    })
}

struct CommandStoreState {
    ctx: WasiCtx,
    http_ctx: WasiHttpCtx,
    http_bridge: WasiHttpBridge,
    table: ResourceTable,
    limiter: MemoryLimiter,
    context: CommandHostContext,
    /// Where a child command comes from: the same registry, workspace and
    /// skills preopen this command was given.
    registry: Registry,
    workspace: Workspace,
    skills_dir: Option<PathBuf>,
    /// This command's absolute deadline. Children share it, so a child can
    /// never outlive the command that started it.
    deadline_at: Instant,
    depth: u32,
    /// Child commands this component currently holds a handle to.
    children: usize,
    /// Fallback local queue for unmatched controls when `control_source` does
    /// not support `requeue_for_job`.
    pending_controls: VecDeque<Control>,
}

/// Trap a command once its absolute deadline passes, yielding to the executor at
/// every epoch tick so a looping command cannot starve other tasks on the runtime.
fn set_command_deadline(store: &mut Store<CommandStoreState>, limits: &Limits) {
    let deadline_at = std::time::Instant::now() + limits.epoch_deadline;
    store.set_epoch_deadline(1);
    store.epoch_deadline_callback(move |_| {
        if std::time::Instant::now() >= deadline_at {
            return Err(wasmtime::Error::msg("epoch deadline exceeded"));
        }
        // `yield_now` defers the waker until the runtime has polled its timer
        // driver; a plain `Yield` re-queues the command immediately, starving timers.
        Ok(wasmtime::UpdateDeadline::YieldCustom(
            1,
            Box::pin(tokio::task::yield_now()),
        ))
    });
}

impl WasiView for CommandStoreState {
    fn ctx(&mut self) -> WasiCtxView<'_> {
        WasiCtxView {
            ctx: &mut self.ctx,
            table: &mut self.table,
        }
    }
}

impl WasiHttpView for CommandStoreState {
    fn http(&mut self) -> WasiHttpCtxView<'_> {
        WasiHttpCtxView {
            ctx: &mut self.http_ctx,
            table: &mut self.table,
            hooks: &mut self.http_bridge,
        }
    }
}

impl crate::bindings::molecule::tools::call::Host for CommandStoreState {
    async fn list(&mut self) -> Vec<ToolSpec> {
        if let Some(provider) = &self.context.tool_provider {
            provider.list().await.unwrap_or_default()
        } else {
            Vec::new()
        }
    }

    async fn instructions(
        &mut self,
    ) -> Vec<crate::bindings::molecule::tools::call::ServerInstructions> {
        if let Some(provider) = &self.context.tool_provider {
            provider.server_instructions().await
        } else {
            Vec::new()
        }
    }

    async fn invoke(&mut self, name: String, args_json: String) -> Result<ToolOutput, String> {
        let Some(provider) = &self.context.tool_provider else {
            return Err("tool provider not configured".to_string());
        };
        let call_id = format!(
            "cmd-tool-{}",
            CMD_TOOL_CALL_SEQ.fetch_add(1, Ordering::Relaxed)
        );
        let call = ToolCall {
            id: call_id,
            name: name.clone(),
            args_json: args_json.clone(),
        };
        let verdict = self
            .context
            .policy_hook
            .check_for_job(&call, self.context.job_identity.clone())
            .await
            .map_err(|e| e.to_string())?;
        match verdict {
            PolicyVerdict::Allow => {}
            PolicyVerdict::Deny(reason) => {
                return Err(format!("policy denied tool `{name}`: {reason}"));
            }
            PolicyVerdict::Ask(approval_id) => {
                struct RequeueOnDrop<'a> {
                    control_source: &'a Arc<dyn ControlSource>,
                    job: Option<JobIdentity>,
                    deferred: Vec<Control>,
                }

                impl Drop for RequeueOnDrop<'_> {
                    fn drop(&mut self) {
                        if !self.deferred.is_empty() {
                            let items = std::mem::take(&mut self.deferred);
                            let _ = self.control_source.requeue_for_job(self.job.clone(), items);
                        }
                    }
                }

                let mut guard = RequeueOnDrop {
                    control_source: &self.context.control_source,
                    job: self.context.job_identity.clone(),
                    deferred: Vec::new(),
                };
                let decision = loop {
                    if Instant::now() >= self.deadline_at {
                        break Err(format!(
                            "approval `{approval_id}` for tool `{name}` timed out"
                        ));
                    }
                    let mut controls: Vec<Control> = self.pending_controls.drain(..).collect();
                    controls.extend(
                        self.context
                            .control_source
                            .poll_for_job(self.context.job_identity.clone())
                            .await,
                    );
                    let mut decided = None;
                    let mut canceled_reason = None;
                    for ctrl in controls {
                        match ctrl {
                            Control::Approval(a) if a.id == approval_id && decided.is_none() => {
                                decided = Some(a.approved);
                            }
                            Control::Cancel(reason) => {
                                if canceled_reason.is_none() {
                                    canceled_reason = Some(reason.clone());
                                }
                                guard.deferred.push(Control::Cancel(reason));
                            }
                            other => guard.deferred.push(other),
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
                        None => tokio::time::sleep(Duration::from_millis(50)).await,
                    }
                };
                let deferred = std::mem::take(&mut guard.deferred);
                drop(guard);
                if !deferred.is_empty()
                    && !self
                        .context
                        .control_source
                        .requeue_for_job(self.context.job_identity.clone(), deferred.clone())
                {
                    self.pending_controls.extend(deferred);
                }
                decision?;
            }
        }
        let remaining = self.deadline_at.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err("command deadline exceeded".to_string());
        }
        let invoke_fut = crate::workspace::TOOL_WORKSPACE.scope(
            self.workspace.clone(),
            provider.invoke_rich_for_job(name, args_json, self.context.job_identity.clone()),
        );
        match tokio::time::timeout(remaining, invoke_fut).await {
            Ok(res) => res.map_err(|e| format!("{e:#}")),
            Err(_) => Err("command deadline exceeded".to_string()),
        }
    }

    async fn invoke_batch(
        &mut self,
        calls: Vec<crate::bindings::molecule::tools::call::ToolInvocation>,
    ) -> Vec<Result<ToolOutput, String>> {
        if calls.is_empty() {
            return Vec::new();
        }
        let Some(provider) = self.context.tool_provider.clone() else {
            return calls
                .into_iter()
                .map(|_| Err("tool provider not configured".to_string()))
                .collect();
        };
        let total = calls.len();
        let mut final_results: Vec<Option<Result<ToolOutput, String>>> = vec![None; total];
        let mut authorized_indices: Vec<usize> = Vec::with_capacity(total);
        let mut authorized_calls: Vec<crate::bindings::molecule::tools::call::ToolInvocation> =
            Vec::with_capacity(total);

        // Enforce per-call policy & interactive approvals sequentially before
        // dispatching so approval prompts never race and denied calls never run.
        for (idx, call) in calls.into_iter().enumerate() {
            if Instant::now() >= self.deadline_at {
                final_results[idx] = Some(Err("command deadline exceeded".to_string()));
                continue;
            }
            let call_id = format!(
                "cmd-tool-{}",
                CMD_TOOL_CALL_SEQ.fetch_add(1, Ordering::Relaxed)
            );
            let tool_call = ToolCall {
                id: call_id,
                name: call.name.clone(),
                args_json: call.args_json.clone(),
            };
            let verdict = match self
                .context
                .policy_hook
                .check_for_job(&tool_call, self.context.job_identity.clone())
                .await
            {
                Ok(v) => v,
                Err(e) => {
                    final_results[idx] = Some(Err(e.to_string()));
                    continue;
                }
            };
            match verdict {
                PolicyVerdict::Allow => {
                    authorized_indices.push(idx);
                    authorized_calls.push(call);
                }
                PolicyVerdict::Deny(reason) => {
                    final_results[idx] =
                        Some(Err(format!("policy denied tool `{}`: {reason}", call.name)));
                }
                PolicyVerdict::Ask(approval_id) => {
                    let mut deferred: Vec<Control> = Vec::new();
                    let decision = loop {
                        if Instant::now() >= self.deadline_at {
                            break Err(format!(
                                "approval `{approval_id}` for tool `{}` timed out",
                                call.name
                            ));
                        }
                        let mut controls: Vec<Control> = self.pending_controls.drain(..).collect();
                        controls.extend(
                            self.context
                                .control_source
                                .poll_for_job(self.context.job_identity.clone())
                                .await,
                        );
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
                                    "approval denied for tool `{}` (id `{approval_id}`)",
                                    call.name
                                ));
                            }
                            None => tokio::time::sleep(Duration::from_millis(50)).await,
                        }
                    };
                    if !deferred.is_empty()
                        && !self
                            .context
                            .control_source
                            .requeue_for_job(self.context.job_identity.clone(), deferred.clone())
                    {
                        self.pending_controls.extend(deferred);
                    }
                    match decision {
                        Ok(()) => {
                            authorized_indices.push(idx);
                            authorized_calls.push(call);
                        }
                        Err(err) => {
                            final_results[idx] = Some(Err(err));
                        }
                    }
                }
            }
        }

        if !authorized_calls.is_empty() {
            let remaining = self.deadline_at.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                for idx in authorized_indices {
                    final_results[idx] = Some(Err("command deadline exceeded".to_string()));
                }
            } else {
                let batch_fut = crate::workspace::TOOL_WORKSPACE.scope(
                    self.workspace.clone(),
                    provider
                        .invoke_batch_for_job(authorized_calls, self.context.job_identity.clone()),
                );
                match tokio::time::timeout(remaining, batch_fut).await {
                    Ok(batch_results) => {
                        for (idx, res) in authorized_indices.into_iter().zip(batch_results) {
                            final_results[idx] = Some(res);
                        }
                    }
                    Err(_) => {
                        for idx in authorized_indices {
                            final_results[idx] = Some(Err("command deadline exceeded".to_string()));
                        }
                    }
                }
            }
        }

        final_results
            .into_iter()
            .map(|r| r.unwrap_or_else(|| Err("missing batch result".to_string())))
            .collect()
    }
}

impl spawn_bindings::molecule::process::spawn::Host for CommandStoreState {
    async fn spawn(
        &mut self,
        req: spawn_bindings::molecule::process::spawn::SpawnRequest,
    ) -> Result<Resource<CommandChild>, String> {
        if self.depth >= MAX_NESTED_DEPTH {
            return Err(format!(
                "nested command depth {MAX_NESTED_DEPTH} exceeded: a command may not start itself"
            ));
        }
        if self.children >= MAX_NESTED_CHILDREN {
            return Err(format!(
                "maximum concurrent child commands ({MAX_NESTED_CHILDREN}) exceeded"
            ));
        }
        let remaining = self.deadline_at.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err("command deadline exceeded".to_string());
        }
        let spec = CommandSpec {
            name: req.name,
            args: req.args,
            env: req.env,
            cwd: normalize_guest_cwd(&req.cwd),
            stdin: req.stdin,
        };
        let limits = Limits {
            epoch_deadline: remaining,
            memory_bytes: self.limiter.max_bytes,
        };
        let child = spawn_command_at_depth(
            &self.registry,
            &self.workspace,
            &spec,
            &limits,
            self.skills_dir.as_deref(),
            self.context.clone(),
            self.depth + 1,
        );
        let resource = self
            .table
            .push(CommandChild {
                child: Arc::new(tokio::sync::Mutex::new(child)),
            })
            .map_err(|error| error.to_string())?;
        self.children += 1;
        Ok(resource)
    }

    async fn commands(&mut self) -> Vec<String> {
        advertised_commands(&self.registry)
    }
}

impl spawn_bindings::molecule::process::spawn::HostChild for CommandStoreState {
    async fn read(
        &mut self,
        self_: Resource<CommandChild>,
    ) -> Option<spawn_bindings::molecule::process::spawn::OutputChunk> {
        let child = self.table.get(&self_).ok()?.child.clone();
        // The nested world generates its own `OutputChunk`; the shapes match.
        child.lock().await.read().await.map(|chunk| match chunk {
            OutputChunk::Stdout(bytes) => {
                spawn_bindings::molecule::process::spawn::OutputChunk::Stdout(bytes)
            }
            OutputChunk::Stderr(bytes) => {
                spawn_bindings::molecule::process::spawn::OutputChunk::Stderr(bytes)
            }
        })
    }

    async fn wait(&mut self, self_: Resource<CommandChild>) -> i32 {
        let child = match self.table.get(&self_) {
            Ok(child) => child.child.clone(),
            Err(_) => return -1,
        };
        child.lock().await.wait().await
    }

    async fn drop(&mut self, rep: Resource<CommandChild>) -> wasmtime::Result<()> {
        if let Ok(child) = self.table.delete(rep) {
            self.children = self.children.saturating_sub(1);
            child.child.lock().await.terminate().await;
        }
        Ok(())
    }
}

/// Run a command using default limits.
///
/// Each of stdout and stderr is capped at [`OUTPUT_CAP_BYTES`]. A command whose output
/// exceeds the cap exits with `-1`, and the bytes up to the cap are still returned.
pub async fn run_command(
    registry: &Registry,
    workspace: &Workspace,
    spec: &CommandSpec,
) -> anyhow::Result<CommandOutput> {
    run_command_with_limits(registry, workspace, spec, &Limits::default()).await
}

/// Run a command using explicit limits.
///
/// Each of stdout and stderr is capped at [`OUTPUT_CAP_BYTES`]. A command whose output
/// exceeds the cap exits with `-1`, and the bytes up to the cap are still returned.
pub async fn run_command_with_limits(
    registry: &Registry,
    workspace: &Workspace,
    spec: &CommandSpec,
    limits: &Limits,
) -> anyhow::Result<CommandOutput> {
    run_command_with_options(registry, workspace, spec, limits, workspace.skills_dir()).await
}

/// Run a command with explicit limits and optional skills dir preopen.
///
/// Each of stdout and stderr is capped at [`OUTPUT_CAP_BYTES`]. A command whose output
/// exceeds the cap exits with `-1`, and the bytes up to the cap are still returned.
pub async fn run_command_with_options(
    registry: &Registry,
    workspace: &Workspace,
    spec: &CommandSpec,
    limits: &Limits,
    skills_dir: Option<&Path>,
) -> anyhow::Result<CommandOutput> {
    run_command_with_output_cap(
        registry,
        workspace,
        spec,
        limits,
        skills_dir,
        OUTPUT_CAP_BYTES,
    )
    .await
}

/// Run a command with explicit limits, optional skills dir preopen, and a per-stream output cap.
///
/// `output_cap` replaces [`OUTPUT_CAP_BYTES`] for stdout and stderr separately. A command
/// whose output exceeds it exits with `-1`, and the bytes up to the cap are still returned.
pub async fn run_command_with_output_cap(
    registry: &Registry,
    workspace: &Workspace,
    spec: &CommandSpec,
    limits: &Limits,
    skills_dir: Option<&Path>,
    output_cap: usize,
) -> anyhow::Result<CommandOutput> {
    run_command_with_git_remote(
        registry,
        workspace,
        spec,
        limits,
        skills_dir,
        output_cap,
        Arc::new(crate::hooks::DefaultGitRemote),
    )
    .await
}

/// Run a command with an explicit [`crate::hooks::GitRemote`] hook.
///
/// The git command component reaches remotes only through this hook; the
/// default hook denies every connection. `run_command` and its variants use
/// that default, so embedders that configure a remote must call this entry
/// point (agent runs take the hook from `HostConfig::git_remote` instead).
#[allow(clippy::too_many_arguments)]
pub async fn run_command_with_git_remote(
    registry: &Registry,
    workspace: &Workspace,
    spec: &CommandSpec,
    limits: &Limits,
    skills_dir: Option<&Path>,
    output_cap: usize,
    git_remote: Arc<dyn crate::hooks::GitRemote>,
) -> anyhow::Result<CommandOutput> {
    let context = CommandHostContext {
        git_remote,
        ..CommandHostContext::default()
    };
    run_command_with_context(
        registry, workspace, spec, limits, skills_dir, output_cap, context,
    )
    .await
}

/// Run a command with an explicit [`CommandHostContext`] carrying hooks and
/// per-command capabilities.
#[allow(clippy::too_many_arguments)]
pub async fn run_command_with_context(
    registry: &Registry,
    workspace: &Workspace,
    spec: &CommandSpec,
    limits: &Limits,
    skills_dir: Option<&Path>,
    output_cap: usize,
    context: CommandHostContext,
) -> anyhow::Result<CommandOutput> {
    if spec.name == HOST_TIMEOUT_COMMAND {
        return run_host_timeout_captured(
            registry, workspace, spec, limits, skills_dir, output_cap, context,
        )
        .await;
    }

    let component = match registry.get(&spec.name) {
        Some(c) => c,
        None => {
            return Ok(CommandOutput {
                stdout: Vec::new(),
                stderr: format!("{}: command not found\n", spec.name).into_bytes(),
                code: 127,
            });
        }
    };

    let mut builder = WasiCtxBuilder::new();

    // Configure argv: [name, args..]
    let mut argv = vec![spec.name.clone()];
    argv.extend(spec.args.clone());
    builder.args(&argv);

    // Configure env
    builder.envs(&spec.env);

    // Configure cwd
    builder.initial_cwd(&spec.cwd);

    // Configure stdin
    builder.stdin(MemoryInputPipe::new(spec.stdin.clone()));

    // Configure stdout & stderr
    let stdout_pipe = CapturePipe::new(output_cap);
    let stderr_pipe = CapturePipe::new(output_cap);
    builder.stdout(stdout_pipe.clone());
    builder.stderr(stderr_pipe.clone());

    // Configure workspace preopens. `/work` is the workspace root; `.` is
    // spec.cwd so relative guest paths resolve there. wasi-libc ignores
    // initial-cwd, so the preopen is what makes the cwd real.
    let effective_skills = skills_dir.or_else(|| workspace.skills_dir());
    let effective_ws = workspace
        .clone()
        .with_skills_dir(effective_skills.map(Path::to_path_buf));
    effective_ws.apply_to_wasi(&mut builder)?;
    preopen_cwd(&effective_ws, &spec.cwd, &mut builder)?;

    let caps = context.capabilities_for(&spec.name);
    let wasi_ctx = builder.build();
    let http_bridge = WasiHttpBridge::new(context.http_handler.clone());
    let limiter = limiter_for(limits, &context);
    let state = CommandStoreState {
        ctx: wasi_ctx,
        http_ctx: WasiHttpCtx::new(),
        http_bridge,
        table: ResourceTable::new(),
        limiter,
        context,
        registry: registry.clone(),
        workspace: effective_ws.clone(),
        skills_dir: effective_skills.map(Path::to_path_buf),
        deadline_at: Instant::now() + limits.epoch_deadline,
        depth: 0,
        children: 0,
        pending_controls: VecDeque::new(),
    };

    let mut store = Store::new(registry.engine(), state);
    store.limiter(|s| &mut s.limiter);
    set_command_deadline(&mut store, limits);

    let mut linker = Linker::<CommandStoreState>::new(registry.engine());
    add_command_imports(&mut linker, caps)?;

    let command =
        wasmtime_wasi::p2::bindings::Command::instantiate_async(&mut store, component, &linker)
            .await?;
    let run_res = command.wasi_cli_run().call_run(&mut store).await;

    // Checked first: a guest may swallow a refused write and still exit 0 or I32Exit(0),
    // and a trap after the cap is also a truncated run. Neither may report success.
    let overflowed = stdout_pipe.refused() || stderr_pipe.refused();
    let code = match run_res {
        _ if overflowed => -1,
        Ok(Ok(())) => 0,
        Ok(Err(())) => 1,
        Err(err) => match err.downcast_ref::<I32Exit>() {
            Some(exit) => exit.0,
            None => return Err(err.into()),
        },
    };

    Ok(CommandOutput {
        stdout: stdout_pipe.contents(),
        stderr: stderr_pipe.contents(),
        code,
    })
}

/// Stdout or stderr of a direct command: keeps the first `cap` bytes and refuses the rest.
///
/// The refusal is recorded because a guest that ignores the error still exits normally,
/// and its truncated output must not be reported as a success.
#[derive(Clone)]
struct CapturePipe(Arc<CaptureBuffer>);

struct CaptureBuffer {
    cap: usize,
    bytes: Mutex<Vec<u8>>,
    refused: AtomicBool,
}

impl CapturePipe {
    fn new(cap: usize) -> Self {
        Self(Arc::new(CaptureBuffer {
            cap,
            bytes: Mutex::new(Vec::new()),
            refused: AtomicBool::new(false),
        }))
    }

    fn contents(&self) -> Vec<u8> {
        self.0.bytes.lock().expect("capture buffer lock").clone()
    }

    fn refused(&self) -> bool {
        self.0.refused.load(Ordering::Relaxed)
    }
}

impl AsyncWrite for CapturePipe {
    fn poll_write(
        self: Pin<&mut Self>,
        _cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<std::io::Result<usize>> {
        if buf.is_empty() {
            return Poll::Ready(Ok(0));
        }
        let mut bytes = self.0.bytes.lock().expect("capture buffer lock");
        let n = buf.len().min(self.0.cap - bytes.len());
        bytes.extend_from_slice(&buf[..n]);
        if n < buf.len() {
            self.0.refused.store(true, Ordering::Relaxed);
        }
        if n == 0 {
            return Poll::Ready(Err(std::io::Error::other("command output cap exceeded")));
        }
        Poll::Ready(Ok(n))
    }

    fn poll_flush(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Poll::Ready(Ok(()))
    }

    fn poll_shutdown(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Poll::Ready(Ok(()))
    }
}

impl IsTerminal for CapturePipe {
    fn is_terminal(&self) -> bool {
        false
    }
}

impl StdoutStream for CapturePipe {
    fn async_stream(&self) -> Box<dyn AsyncWrite + Send + Sync> {
        Box::new(self.clone())
    }
}

// ---------------------------------------------------------------------------
// Streaming Process / Child for molecule:process/spawn
// ---------------------------------------------------------------------------

type ChunkReservation = Pin<
    Box<
        dyn Future<
                Output = Result<
                    tokio::sync::mpsc::OwnedPermit<OutputChunk>,
                    tokio::sync::mpsc::error::SendError<()>,
                >,
            > + Send,
    >,
>;

struct ChunkWriter {
    sender: tokio::sync::mpsc::Sender<OutputChunk>,
    is_stderr: bool,
    output_failed: Arc<AtomicBool>,
    reservation: std::sync::Mutex<Option<ChunkReservation>>,
}

impl AsyncWrite for ChunkWriter {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<std::io::Result<usize>> {
        if buf.is_empty() {
            return Poll::Ready(Ok(0));
        }
        if self.output_failed.load(Ordering::Relaxed) {
            return Poll::Ready(Err(std::io::Error::other(
                "command output buffer full or closed",
            )));
        }
        let this = self.get_mut();
        let mut reservation = this.reservation.lock().unwrap();
        let future =
            reservation.get_or_insert_with(|| Box::pin(this.sender.clone().reserve_owned()));
        match future.as_mut().poll(cx) {
            Poll::Pending => Poll::Pending,
            Poll::Ready(Ok(permit)) => {
                *reservation = None;
                let n = buf.len().min(16 * 1024);
                let bytes = buf[..n].to_vec();
                permit.send(if this.is_stderr {
                    OutputChunk::Stderr(bytes)
                } else {
                    OutputChunk::Stdout(bytes)
                });
                Poll::Ready(Ok(n))
            }
            Poll::Ready(Err(_)) => {
                *reservation = None;
                this.output_failed.store(true, Ordering::Relaxed);
                Poll::Ready(Err(std::io::Error::other("command output closed")))
            }
        }
    }

    fn poll_flush(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Poll::Ready(Ok(()))
    }

    fn poll_shutdown(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Poll::Ready(Ok(()))
    }
}

struct StreamingPipe {
    sender: tokio::sync::mpsc::Sender<OutputChunk>,
    is_stderr: bool,
    output_failed: Arc<AtomicBool>,
}

impl IsTerminal for StreamingPipe {
    fn is_terminal(&self) -> bool {
        false
    }
}

impl StdoutStream for StreamingPipe {
    fn async_stream(&self) -> Box<dyn AsyncWrite + Send + Sync> {
        Box::new(ChunkWriter {
            sender: self.sender.clone(),
            is_stderr: self.is_stderr,
            output_failed: self.output_failed.clone(),
            reservation: std::sync::Mutex::new(None),
        })
    }
}

/// A running child command process providing streaming chunks and exit code.
pub struct ChildProcess {
    receiver: tokio::sync::mpsc::Receiver<OutputChunk>,
    pending: std::collections::VecDeque<OutputChunk>,
    join_handle: Option<tokio::task::JoinHandle<i32>>,
    exit_code: Option<i32>,
    /// The command task creates its store only after this notification. The
    /// session job host starts it once registration is accepted.
    start: Arc<tokio::sync::Notify>,
    /// Set once the child has been handed to the session job registry. Drop
    /// then leaves the task running; an explicit terminate still stops it.
    detach: bool,
}

impl ChildProcess {
    pub async fn read(&mut self) -> Option<OutputChunk> {
        match self.pending.pop_front() {
            Some(chunk) => Some(chunk),
            None => self.receiver.recv().await,
        }
    }

    /// Wait while retaining unread output up to the existing per-stream cap.
    pub async fn wait(&mut self) -> i32 {
        if let Some(code) = self.exit_code {
            return code;
        }
        let mut sizes = (0usize, 0usize);
        for chunk in &self.pending {
            match chunk {
                OutputChunk::Stdout(bytes) => sizes.0 += bytes.len(),
                OutputChunk::Stderr(bytes) => sizes.1 += bytes.len(),
            }
        }
        let mut closed = false;
        let mut overflow = false;
        let mut result = None;
        if let Some(handle) = self.join_handle.as_mut() {
            while !closed || result.is_none() {
                tokio::select! {
                    joined = &mut *handle, if result.is_none() => {
                        result = Some(joined.unwrap_or(-1));
                    }
                    chunk = self.receiver.recv(), if !closed => {
                        match chunk {
                            Some(chunk) if !overflow => {
                                let size = match &chunk {
                                    OutputChunk::Stdout(bytes) => { sizes.0 += bytes.len(); sizes.0 },
                                    OutputChunk::Stderr(bytes) => { sizes.1 += bytes.len(); sizes.1 },
                                };
                                if size > OUTPUT_CAP_BYTES {
                                    overflow = true;
                                    self.receiver.close();
                                } else {
                                    self.pending.push_back(chunk);
                                }
                            }
                            Some(_) => {},
                            None => closed = true,
                        }
                    }
                }
            }
            let code = if overflow { -1 } else { result.unwrap_or(-1) };
            self.join_handle = None;
            self.exit_code = Some(code);
            return code;
        }
        self.exit_code.unwrap_or(0)
    }
    pub fn exit_code(&self) -> i32 {
        self.exit_code.unwrap_or(-1)
    }

    /// Allow the prepared command task to build its store and execute.
    pub fn start(&mut self) {
        self.start.notify_one();
    }

    /// Hand the child to a session job. Later drops of this handle do not
    /// abort the task. `terminate` still does.
    pub fn detach(&mut self) {
        self.detach = true;
    }
    /// Stop the command and wait until its task has ended.
    ///
    /// Termination stops further guest execution and new WASI calls. It cannot retract
    /// filesystem operations the OS already accepted: blocking WASI I/O runs on blocking
    /// threads that abort cannot interrupt. Buffered output stays readable.
    pub(crate) async fn terminate(&mut self) {
        if let Some(handle) = self.join_handle.as_mut() {
            handle.abort();
            let _ = handle.await;
        }
        self.join_handle.take();
        self.exit_code = self.exit_code.or(Some(-1));
        self.receiver.close();
    }
    /// A child that has already ended. Tests use it where no wasm command is loaded.
    pub fn finished(code: i32) -> Self {
        let (sender, receiver) = tokio::sync::mpsc::channel(1);
        drop(sender);
        Self {
            receiver,
            pending: std::collections::VecDeque::new(),
            join_handle: None,
            exit_code: Some(code),
            start: Arc::new(tokio::sync::Notify::new()),
            detach: false,
        }
    }

    #[cfg(test)]
    pub(crate) fn from_channel_for_test(
        receiver: tokio::sync::mpsc::Receiver<OutputChunk>,
    ) -> Self {
        Self {
            receiver,
            pending: std::collections::VecDeque::new(),
            join_handle: None,
            exit_code: None,
            start: Arc::new(tokio::sync::Notify::new()),
            detach: false,
        }
    }

    /// A child that never reports exit and never produces output. Tests use
    /// it to hold a session job running without loading a command component.
    #[cfg(test)]
    pub(crate) fn still_running() -> Self {
        let (sender, receiver) = tokio::sync::mpsc::channel(1);
        Self {
            receiver,
            pending: std::collections::VecDeque::new(),
            join_handle: Some(tokio::spawn(async move {
                // The sender lives with the task so the job's reader parks
                // instead of reaching end-of-input and reporting an exit.
                let _keep_open = sender;
                std::future::pending::<i32>().await
            })),
            exit_code: None,
            start: Arc::new(tokio::sync::Notify::new()),
            detach: false,
        }
    }
}

// Dropping a Tokio JoinHandle detaches the task, which would keep the command writing
// to its preopened workspace after the owning run has released it.
impl Drop for ChildProcess {
    fn drop(&mut self) {
        if self.detach {
            return;
        }
        if let Some(handle) = &self.join_handle {
            handle.abort();
        }
    }
}

/// A command component names its child's working directory the way it sees
/// it: an absolute guest path (`/work/...`) or a path relative to `/work`.
/// Both forms normalize here and `preopen_cwd` still validates the result
/// against the held workspace, so neither can leave it.
fn normalize_guest_cwd(cwd: &str) -> String {
    match cwd {
        "" | "." => "/work".to_string(),
        path if path.starts_with('/') => path.to_string(),
        path => format!("/work/{path}"),
    }
}

/// Preopen `cwd` as `.` so relative guest paths resolve against it.
///
/// Matches `/work` (and `/workspace` when enabled), `/skills` (read-only), and
/// any mounted extra directories (`Workspace::extra_mounts`), preserving each
/// root's effective permissions. A cwd outside those roots is rejected. The
/// guest name is `.`: a `/`-named preopen, a second `/work/...` preopen, and
/// `PWD` injection were all tried and do not change resolution.
fn preopen_cwd(
    workspace: &Workspace,
    cwd: &str,
    builder: &mut WasiCtxBuilder,
) -> anyhow::Result<()> {
    workspace.preopen_cwd(cwd, builder)
}

/// Spawn a command streaming stdout and stderr chunks into a ChildProcess.
///
/// Remote access uses the default-deny [`crate::hooks::GitRemote`]; use
/// [`spawn_command_with_git_remote`] to configure one.
pub fn spawn_command(
    registry: &Registry,
    workspace: &Workspace,
    spec: &CommandSpec,
    limits: &Limits,
    skills_dir: Option<&Path>,
) -> ChildProcess {
    spawn_command_with_git_remote(
        registry,
        workspace,
        spec,
        limits,
        skills_dir,
        Arc::new(crate::hooks::DefaultGitRemote),
    )
}

/// Spawn a command with an explicit [`crate::hooks::GitRemote`] hook.
pub fn spawn_command_with_git_remote(
    registry: &Registry,
    workspace: &Workspace,
    spec: &CommandSpec,
    limits: &Limits,
    skills_dir: Option<&Path>,
    git_remote: Arc<dyn crate::hooks::GitRemote>,
) -> ChildProcess {
    let context = CommandHostContext {
        git_remote,
        ..CommandHostContext::default()
    };
    spawn_command_with_context(registry, workspace, spec, limits, skills_dir, context)
}

/// Spawn a command with an explicit [`CommandHostContext`].
pub fn spawn_command_with_context(
    registry: &Registry,
    workspace: &Workspace,
    spec: &CommandSpec,
    limits: &Limits,
    skills_dir: Option<&Path>,
    context: CommandHostContext,
) -> ChildProcess {
    spawn_command_at_depth(registry, workspace, spec, limits, skills_dir, context, 0)
}

/// Prepare a command without executing it until `ChildProcess::start`.
pub fn prepare_command_with_git_remote(
    registry: &Registry,
    workspace: &Workspace,
    spec: &CommandSpec,
    limits: &Limits,
    skills_dir: Option<&Path>,
    git_remote: Arc<dyn crate::hooks::GitRemote>,
) -> ChildProcess {
    let context = CommandHostContext {
        git_remote,
        ..CommandHostContext::default()
    };
    prepare_command_with_context(registry, workspace, spec, limits, skills_dir, context)
}

/// Prepare a command with an explicit [`CommandHostContext`] without executing
/// it until `ChildProcess::start`.
pub fn prepare_command_with_context(
    registry: &Registry,
    workspace: &Workspace,
    spec: &CommandSpec,
    limits: &Limits,
    skills_dir: Option<&Path>,
    context: CommandHostContext,
) -> ChildProcess {
    prepare_command_at_depth(registry, workspace, spec, limits, skills_dir, context, 0)
}

#[allow(clippy::too_many_arguments)]
fn spawn_command_at_depth(
    registry: &Registry,
    workspace: &Workspace,
    spec: &CommandSpec,
    limits: &Limits,
    skills_dir: Option<&Path>,
    context: CommandHostContext,
    depth: u32,
) -> ChildProcess {
    let mut child = prepare_command_at_depth(
        registry, workspace, spec, limits, skills_dir, context, depth,
    );
    child.start();
    child
}

#[allow(clippy::too_many_arguments)]
async fn run_host_timeout_captured(
    registry: &Registry,
    workspace: &Workspace,
    spec: &CommandSpec,
    limits: &Limits,
    skills_dir: Option<&Path>,
    output_cap: usize,
    context: CommandHostContext,
) -> anyhow::Result<CommandOutput> {
    let mut child =
        spawn_command_at_depth(registry, workspace, spec, limits, skills_dir, context, 0);
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let mut overflowed = false;
    while let Some(chunk) = child.read().await {
        match chunk {
            OutputChunk::Stdout(bytes) => {
                let take = bytes.len().min(output_cap.saturating_sub(stdout.len()));
                stdout.extend_from_slice(&bytes[..take]);
                if take < bytes.len() {
                    overflowed = true;
                    child.terminate().await;
                    break;
                }
            }
            OutputChunk::Stderr(bytes) => {
                let take = bytes.len().min(output_cap.saturating_sub(stderr.len()));
                stderr.extend_from_slice(&bytes[..take]);
                if take < bytes.len() {
                    overflowed = true;
                    child.terminate().await;
                    break;
                }
            }
        }
    }
    let code = if overflowed { -1 } else { child.wait().await };
    Ok(CommandOutput {
        stdout,
        stderr,
        code,
    })
}

/// Zero-FS host `timeout` implementation: parses duration & flags, spawns the
/// inner Wasm command under `min(limits.epoch_deadline, duration)`, forwards
/// stdout/stderr chunks live, and exits `124` if the user-specified timeout
/// expires before the inner command finishes.
#[allow(clippy::too_many_arguments)]
fn prepare_host_timeout_at_depth(
    registry: &Registry,
    workspace: &Workspace,
    spec: &CommandSpec,
    limits: &Limits,
    skills_dir: Option<&Path>,
    context: CommandHostContext,
    depth: u32,
) -> ChildProcess {
    let (sender, receiver) = tokio::sync::mpsc::channel(64);
    let start = Arc::new(tokio::sync::Notify::new());
    let start_task = start.clone();

    if depth >= MAX_NESTED_DEPTH {
        let _ = sender.try_send(OutputChunk::Stderr(
            format!("timeout: maximum nested command depth ({MAX_NESTED_DEPTH}) exceeded\n")
                .into_bytes(),
        ));
        drop(sender);
        return ChildProcess {
            receiver,
            pending: VecDeque::new(),
            join_handle: None,
            exit_code: Some(125),
            start,
            detach: false,
        };
    }

    let parsed = match parse_timeout_spec(spec) {
        Ok(parsed) => parsed,
        Err(err) => {
            let mut msg = format!("{err}\n").into_bytes();
            msg.truncate(16 * 1024);
            let _ = sender.try_send(OutputChunk::Stderr(msg));
            drop(sender);
            return ChildProcess {
                receiver,
                pending: VecDeque::new(),
                join_handle: None,
                exit_code: Some(125),
                start,
                detach: false,
            };
        }
    };

    let registry = registry.clone();
    let workspace = workspace.clone();
    let limits = *limits;
    let skills_dir = skills_dir.map(Path::to_path_buf);

    let join_handle = tokio::spawn(async move {
        start_task.notified().await;
        let has_timeout = !parsed.duration.is_zero();
        let inner_limits = Limits {
            epoch_deadline: if has_timeout {
                limits.epoch_deadline.min(parsed.duration)
            } else {
                limits.epoch_deadline
            },
            memory_bytes: limits.memory_bytes,
        };
        let started = Instant::now();
        let mut inner_child = spawn_command_at_depth(
            &registry,
            &workspace,
            &parsed.inner,
            &inner_limits,
            skills_dir.as_deref(),
            context,
            depth + 1,
        );

        let mut timed_out = false;
        if has_timeout {
            let sleep = tokio::time::sleep(parsed.duration);
            tokio::pin!(sleep);
            loop {
                tokio::select! {
                    biased;
                    _ = &mut sleep => {
                        timed_out = true;
                        inner_child.terminate().await;
                        break;
                    }
                    chunk = inner_child.read() => {
                        match chunk {
                            Some(chunk) => {
                                if sender.send(chunk).await.is_err() {
                                    inner_child.terminate().await;
                                    return -1;
                                }
                            }
                            None => break,
                        }
                    }
                }
            }
        } else {
            while let Some(chunk) = inner_child.read().await {
                if sender.send(chunk).await.is_err() {
                    inner_child.terminate().await;
                    return -1;
                }
            }
        }

        let code = inner_child.wait().await;
        drop(sender);

        // If the inner Wasm command trapped on its own epoch deadline right at
        // `parsed.duration` (and `parsed.duration` is within the outer limit),
        // treat that as a timeout exit (`124`) rather than a generic trap (`-1`).
        if timed_out
            || (has_timeout
                && parsed.duration <= limits.epoch_deadline
                && code == -1
                && started.elapsed() >= parsed.duration.saturating_sub(Duration::from_millis(25)))
        {
            124
        } else {
            code
        }
    });

    ChildProcess {
        receiver,
        pending: VecDeque::new(),
        join_handle: Some(join_handle),
        exit_code: None,
        start,
        detach: false,
    }
}

/// `depth` counts the command components above this one. A command that runs
/// other commands passes its own depth plus one, so a self-recursive script
/// stops at [`MAX_NESTED_DEPTH`] instead of consuming the runtime.
#[allow(clippy::too_many_arguments)]
fn prepare_command_at_depth(
    registry: &Registry,
    workspace: &Workspace,
    spec: &CommandSpec,
    limits: &Limits,
    skills_dir: Option<&Path>,
    context: CommandHostContext,
    depth: u32,
) -> ChildProcess {
    if spec.name == HOST_TIMEOUT_COMMAND {
        return prepare_host_timeout_at_depth(
            registry, workspace, spec, limits, skills_dir, context, depth,
        );
    }

    let (sender, receiver) = tokio::sync::mpsc::channel(64);
    let output_failed = Arc::new(AtomicBool::new(false));
    let start = Arc::new(tokio::sync::Notify::new());
    let start_task = start.clone();

    let component = match registry.get(&spec.name) {
        Some(c) => c.clone(),
        None => {
            let mut msg = format!("{}: command not found\n", spec.name).into_bytes();
            msg.truncate(16 * 1024);
            if sender.try_send(OutputChunk::Stderr(msg)).is_err() {
                output_failed.store(true, Ordering::Relaxed);
            }
            drop(sender);
            return ChildProcess {
                receiver,
                pending: std::collections::VecDeque::new(),
                join_handle: None,
                exit_code: Some(127),
                start,
                detach: false,
            };
        }
    };

    let engine = registry.engine().clone();
    let registry = registry.clone();
    let spec = spec.clone();
    let limits = *limits;
    let workspace = workspace.clone();
    let skills_dir = skills_dir.map(Path::to_path_buf);
    let task_output_failed = output_failed.clone();

    let join_handle = tokio::spawn(async move {
        start_task.notified().await;
        let mut builder = WasiCtxBuilder::new();

        let mut argv = vec![spec.name.clone()];
        argv.extend(spec.args.clone());
        builder.args(&argv);
        builder.envs(&spec.env);
        builder.initial_cwd(&spec.cwd);
        builder.stdin(MemoryInputPipe::new(spec.stdin));

        builder.stdout(StreamingPipe {
            sender: sender.clone(),
            is_stderr: false,
            output_failed: task_output_failed.clone(),
        });
        builder.stderr(StreamingPipe {
            sender: sender.clone(),
            is_stderr: true,
            output_failed: task_output_failed.clone(),
        });

        let effective_skills_dir =
            skills_dir.or_else(|| workspace.skills_dir().map(Path::to_path_buf));
        let effective_ws = workspace.with_skills_dir(effective_skills_dir.clone());
        if let Err(e) = effective_ws
            .apply_to_wasi(&mut builder)
            .and_then(|_| preopen_cwd(&effective_ws, &spec.cwd, &mut builder))
        {
            let mut msg = format!("wasi preopen error: {e}\n").into_bytes();
            msg.truncate(16 * 1024);
            if sender.try_send(OutputChunk::Stderr(msg)).is_err() {
                task_output_failed.store(true, Ordering::Relaxed);
            }
            return 1;
        }

        let caps = context.capabilities_for(&spec.name);
        let wasi_ctx = builder.build();
        let http_bridge = WasiHttpBridge::new(context.http_handler.clone());
        let limiter = limiter_for(&limits, &context);
        let state = CommandStoreState {
            ctx: wasi_ctx,
            http_ctx: WasiHttpCtx::new(),
            http_bridge,
            table: ResourceTable::new(),
            limiter,
            context,
            registry: registry.clone(),
            workspace: effective_ws.clone(),
            skills_dir: effective_skills_dir,
            deadline_at: Instant::now() + limits.epoch_deadline,
            depth,
            children: 0,
            pending_controls: VecDeque::new(),
        };

        let mut store = Store::new(&engine, state);
        store.limiter(|s| &mut s.limiter);
        set_command_deadline(&mut store, &limits);

        let mut linker = Linker::<CommandStoreState>::new(&engine);
        if let Err(e) = add_command_imports(&mut linker, caps) {
            let mut msg = format!("linker error: {e}\n").into_bytes();
            msg.truncate(16 * 1024);
            if sender.try_send(OutputChunk::Stderr(msg)).is_err() {
                task_output_failed.store(true, Ordering::Relaxed);
            }
            return 1;
        }

        let command = match wasmtime_wasi::p2::bindings::Command::instantiate_async(
            &mut store, &component, &linker,
        )
        .await
        {
            Ok(cmd) => cmd,
            Err(e) => {
                let mut msg = format!("instantiate error: {e}\n").into_bytes();
                msg.truncate(16 * 1024);
                if sender.try_send(OutputChunk::Stderr(msg)).is_err() {
                    task_output_failed.store(true, Ordering::Relaxed);
                }
                return 1;
            }
        };

        let run_res = command.wasi_cli_run().call_run(&mut store).await;
        // Drop store so sender inside streaming pipe drops
        drop(store);
        drop(sender);

        let code = match run_res {
            Ok(Ok(())) => 0,
            Ok(Err(())) => 1,
            Err(err) => {
                if let Some(exit) = err.downcast_ref::<I32Exit>() {
                    exit.0
                } else {
                    -1
                }
            }
        };

        if task_output_failed.load(Ordering::Relaxed) {
            -1
        } else {
            code
        }
    });

    ChildProcess {
        receiver,
        pending: std::collections::VecDeque::new(),
        join_handle: Some(join_handle),
        exit_code: None,
        start,
        detach: false,
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::{assert_progress_stops, progress_registry, wait_for_progress};
    use super::*;
    use std::time::Duration;
    use tokio::io::AsyncWriteExt;

    #[tokio::test]
    async fn test_chunk_writer_overflow() {
        let (sender, mut receiver) = tokio::sync::mpsc::channel(64);
        let output_failed = Arc::new(AtomicBool::new(false));
        let mut writer = ChunkWriter {
            sender,
            is_stderr: false,
            output_failed: output_failed.clone(),
            reservation: std::sync::Mutex::new(None),
        };

        let data = vec![1u8; 10];
        for i in 0..64 {
            let n = writer
                .write(&data)
                .await
                .expect("initial 64 writes succeed");
            assert_eq!(n, 10, "wrote 10 bytes on iteration {i}");
        }
        assert!(!output_failed.load(Ordering::Relaxed));

        let write = writer.write(&data);
        tokio::pin!(write);
        assert!(
            tokio::time::timeout(Duration::from_millis(10), &mut write)
                .await
                .is_err(),
            "a full queue must apply backpressure"
        );
        assert!(matches!(
            receiver.recv().await,
            Some(OutputChunk::Stdout(_))
        ));
        assert_eq!(write.await.unwrap(), 10);
        assert!(!output_failed.load(Ordering::Relaxed));
    }

    #[tokio::test]
    async fn test_wait_drains_backpressured_output_without_losing_it() {
        let (sender, receiver) = tokio::sync::mpsc::channel(1);
        let handle = tokio::spawn(async move {
            for _ in 0..3 {
                sender
                    .send(OutputChunk::Stdout(b"line\n".to_vec()))
                    .await
                    .unwrap();
            }
            0
        });
        let mut child = ChildProcess {
            receiver,
            pending: std::collections::VecDeque::new(),
            join_handle: Some(handle),
            exit_code: None,
            start: Arc::new(tokio::sync::Notify::new()),
            detach: false,
        };
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(1), child.wait())
                .await
                .unwrap(),
            0
        );
        let mut bytes = Vec::new();
        while let Some(chunk) = child.read().await {
            if let OutputChunk::Stdout(part) = chunk {
                bytes.extend(part);
            }
        }
        assert_eq!(bytes, b"line\nline\nline\n");
    }

    #[tokio::test]
    async fn test_wait_enforces_cap_after_child_has_exited() {
        let (sender, receiver) = tokio::sync::mpsc::channel(1);
        sender.send(OutputChunk::Stdout(vec![1])).await.unwrap();
        drop(sender);
        let handle = tokio::spawn(async { 0 });
        while !handle.is_finished() {
            tokio::task::yield_now().await;
        }
        let retained = OutputChunk::Stdout(vec![0; OUTPUT_CAP_BYTES]);
        let mut child = ChildProcess {
            receiver,
            pending: std::collections::VecDeque::from([retained]),
            join_handle: Some(handle),
            exit_code: None,
            start: Arc::new(tokio::sync::Notify::new()),
            detach: false,
        };
        assert_eq!(child.wait().await, -1);
        match child.read().await {
            Some(OutputChunk::Stdout(bytes)) => assert_eq!(bytes.len(), OUTPUT_CAP_BYTES),
            _ => panic!("expected retained stdout"),
        }
        assert!(child.read().await.is_none());
    }

    const LOOPING_COMMAND_WAT: &str = r#"
        (component
            (type $run-sig (func (result (result))))
            (core module $m
                (func (export "run") (result i32)
                    (loop (br 0))
                    (i32.const 0)
                )
            )
            (core instance $i (instantiate $m))
            (func $r (type $run-sig)
                (canon lift (core func $i "run"))
            )
            (instance $run_inst (export "run" (func $r)))
            (export "wasi:cli/run@0.2.12" (instance $run_inst))
        )
    "#;

    fn looping_registry() -> (tempfile::TempDir, Registry) {
        let temp = tempfile::tempdir().expect("tempdir");
        let bytes = wat::parse_str(LOOPING_COMMAND_WAT).expect("valid WAT");
        std::fs::write(temp.path().join("looper.wasm"), bytes).expect("write component");
        let registry = Registry::load(temp.path()).expect("load registry");
        (temp, registry)
    }

    /// Schedules a 30 ms tokio timer and reports how long it actually took to fire.
    /// Starvation shows up as a late fire, so the elapsed time is measured with std
    /// `Instant` rather than by a Tokio timeout that shares the starved executor.
    fn spawn_fire_timer() -> tokio::sync::oneshot::Receiver<Duration> {
        let (tx, rx) = tokio::sync::oneshot::channel();
        tokio::spawn(async move {
            let start = std::time::Instant::now();
            tokio::time::sleep(Duration::from_millis(30)).await;
            let _ = tx.send(start.elapsed());
        });
        rx
    }

    fn progress_workspace(dir: &std::path::Path) -> Workspace {
        Workspace::new(
            dir.to_path_buf(),
            crate::workspace::WorkspaceMode::ReadWrite,
        )
    }

    #[tokio::test]
    async fn test_dropping_child_aborts_its_task() {
        let (_reg_temp, registry) = progress_registry();
        let work = tempfile::tempdir().expect("tempdir");
        let workspace = progress_workspace(work.path());
        let spec = CommandSpec::new("progress", Vec::<String>::new());
        let progress = work.path().join("progress");

        let child = spawn_command(&registry, &workspace, &spec, &Limits::default(), None);
        wait_for_progress(&progress).await;
        let abort = child
            .join_handle
            .as_ref()
            .expect("running child")
            .abort_handle();
        drop(child);

        tokio::time::timeout(Duration::from_secs(2), async {
            while !abort.is_finished() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("dropping the child must abort its task");
        assert_progress_stops(&progress).await;
    }

    #[tokio::test]
    async fn test_terminate_stops_guest_and_keeps_output_readable() {
        let (_reg_temp, registry) = progress_registry();
        let work = tempfile::tempdir().expect("tempdir");
        let workspace = progress_workspace(work.path());
        let spec = CommandSpec::new("progress", Vec::<String>::new());
        let progress = work.path().join("progress");

        let mut child = spawn_command(&registry, &workspace, &spec, &Limits::default(), None);
        wait_for_progress(&progress).await;
        tokio::time::timeout(Duration::from_secs(2), child.terminate())
            .await
            .expect("terminate must finish without waiting for the guest deadline");

        assert!(
            child.join_handle.is_none(),
            "terminate must release the handle"
        );
        assert_eq!(child.wait().await, -1);
        match child.read().await {
            Some(OutputChunk::Stdout(bytes)) => assert_eq!(bytes, b"started\n"),
            other => panic!("expected buffered stdout after terminate, got {other:?}"),
        }
        assert_progress_stops(&progress).await;
    }

    #[tokio::test]
    async fn test_canceled_wait_leaves_child_owned_and_terminable() {
        let (_reg_temp, registry) = progress_registry();
        let work = tempfile::tempdir().expect("tempdir");
        let workspace = progress_workspace(work.path());
        let spec = CommandSpec::new("progress", Vec::<String>::new());
        let progress = work.path().join("progress");

        let mut child = spawn_command(&registry, &workspace, &spec, &Limits::default(), None);
        wait_for_progress(&progress).await;
        let canceled = tokio::time::timeout(Duration::from_millis(20), child.wait()).await;
        assert!(canceled.is_err(), "wait on a running command must time out");
        assert!(
            child.join_handle.is_some(),
            "a canceled wait must not detach the still-running task"
        );

        tokio::time::timeout(Duration::from_secs(2), child.terminate())
            .await
            .expect("terminate must finish after a canceled wait");
        assert_progress_stops(&progress).await;
    }

    fn flood_registry() -> (tempfile::TempDir, Registry) {
        let temp = tempfile::tempdir().expect("tempdir");
        let src = temp.path().join("flood.rs");
        let wasm = temp.path().join("flood.wasm");
        std::fs::write(
            &src,
            r#"
use std::io::Write;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let to_stderr = args.iter().any(|a| a == "stderr");
    let chunk_len: usize = args
        .iter()
        .find_map(|a| a.strip_prefix("chunk="))
        .map_or(64 * 1024, |n| n.parse().expect("chunk size"));
    let mut offset = 0usize;
    while offset < 11 * 1024 * 1024 {
        let chunk: Vec<u8> = (offset..offset + chunk_len).map(|i| i as u8).collect();
        // A refused write is ignored so the guest reaches the exit below.
        let _ = if to_stderr {
            std::io::stderr().write_all(&chunk)
        } else {
            std::io::stdout().write_all(&chunk)
        };
        offset += chunk_len;
    }
    if args.iter().any(|a| a == "exit") {
        std::process::exit(0);
    }
}
"#,
        )
        .expect("write guest source");
        let status = std::process::Command::new("rustc")
            .args(["--edition", "2021", "--target", "wasm32-wasip2", "-o"])
            .arg(&wasm)
            .arg(&src)
            .status()
            .expect("run rustc");
        assert!(
            status.success(),
            "failed to compile wasm32-wasip2 flood guest"
        );
        let reg_dir = tempfile::tempdir().expect("tempdir");
        std::fs::copy(&wasm, reg_dir.path().join("flood.wasm")).expect("copy guest");
        let registry = Registry::load(reg_dir.path()).expect("load registry");
        (temp, registry)
    }

    /// The flood guest writes byte `p as u8` at stream offset `p`, so a retained prefix is checkable.
    fn flood_prefix(len: usize) -> Vec<u8> {
        (0..len).map(|p| p as u8).collect()
    }

    fn flood_workspace(dir: &std::path::Path) -> Workspace {
        Workspace::new(
            dir.to_path_buf(),
            crate::workspace::WorkspaceMode::ReadWrite,
        )
    }

    #[tokio::test]
    async fn test_direct_command_keeps_output_past_cap() {
        let (_temp, registry) = flood_registry();
        let work = tempfile::tempdir().expect("tempdir");
        let workspace = flood_workspace(work.path());
        let spec = CommandSpec::new("flood", Vec::<String>::new());

        let output = run_command(&registry, &workspace, &spec)
            .await
            .expect("output past the cap must not fail the whole command");
        assert_eq!(output.code, -1, "output past the cap must fail the command");
        assert_eq!(output.stdout, flood_prefix(OUTPUT_CAP_BYTES));
        assert!(output.stderr.is_empty());
    }

    #[tokio::test]
    async fn test_direct_command_output_cap_is_caller_configurable() {
        let (_temp, registry) = flood_registry();
        let work = tempfile::tempdir().expect("tempdir");
        let workspace = flood_workspace(work.path());
        let spec = CommandSpec::new("flood", Vec::<String>::new());
        let cap = OUTPUT_CAP_BYTES + 2 * 1024 * 1024;

        let output = run_command_with_output_cap(
            &registry,
            &workspace,
            &spec,
            &Limits::default(),
            None,
            cap,
        )
        .await
        .expect("a raised cap must not fail the command");
        assert_eq!(
            output.code, 0,
            "output within the raised cap must not fail the command"
        );
        assert_eq!(output.stdout, flood_prefix(11 * 1024 * 1024));
    }

    #[tokio::test]
    async fn test_direct_command_straddling_write_keeps_fitting_prefix() {
        let (_temp, registry) = flood_registry();
        let work = tempfile::tempdir().expect("tempdir");
        let workspace = flood_workspace(work.path());
        // The fourth 300-byte write (900..1200) straddles the 1000-byte cap.
        let spec = CommandSpec::new("flood", ["chunk=300"]);

        let output = run_command_with_output_cap(
            &registry,
            &workspace,
            &spec,
            &Limits::default(),
            None,
            1000,
        )
        .await
        .expect("a straddling write past the cap must not fail the whole command");
        assert_eq!(output.code, -1);
        assert_eq!(output.stdout, flood_prefix(1000));
    }

    #[tokio::test]
    async fn test_direct_command_ignored_refusal_still_fails() {
        let (_temp, registry) = flood_registry();
        let work = tempfile::tempdir().expect("tempdir");
        let workspace = flood_workspace(work.path());
        // The guest swallows refused writes and exits 0, so only the overflow flag can fail it.
        let spec = CommandSpec::new("flood", ["chunk=300", "exit"]);

        let output = run_command_with_output_cap(
            &registry,
            &workspace,
            &spec,
            &Limits::default(),
            None,
            1000,
        )
        .await
        .expect("a refused write must not fail the whole command");
        assert_eq!(
            output.code, -1,
            "a silently truncated run must not report success"
        );
        assert_eq!(output.stdout, flood_prefix(1000));
    }

    #[tokio::test]
    async fn test_direct_command_stderr_overflow_fails() {
        let (_temp, registry) = flood_registry();
        let work = tempfile::tempdir().expect("tempdir");
        let workspace = flood_workspace(work.path());
        let spec = CommandSpec::new("flood", ["stderr"]);

        let output = run_command(&registry, &workspace, &spec)
            .await
            .expect("stderr past the cap must not fail the whole command");
        assert_eq!(output.code, -1);
        assert_eq!(output.stderr, flood_prefix(OUTPUT_CAP_BYTES));
        assert!(output.stdout.is_empty());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn test_looping_commands_yield() {
        let (_temp, registry) = looping_registry();
        let workspace = Workspace::new(
            tempfile::tempdir().expect("tempdir").path().to_path_buf(),
            crate::workspace::WorkspaceMode::ReadWrite,
        );
        let limits = Limits {
            epoch_deadline: Duration::from_secs(1),
            memory_bytes: 512 * 1024 * 1024,
        };
        let spec = CommandSpec::new("looper", Vec::<String>::new());

        // Direct path
        {
            let (reg, ws, sp) = (registry.clone(), workspace.clone(), spec.clone());
            let direct =
                tokio::spawn(async move { run_command_with_limits(&reg, &ws, &sp, &limits).await });

            let fired_after = spawn_fire_timer().await.expect("timer result");
            direct.abort();
            let _ = direct.await;

            assert!(
                fired_after < Duration::from_millis(300),
                "direct path: timer fired after {fired_after:?}"
            );
        }

        // Streaming path
        {
            let mut child = spawn_command(&registry, &workspace, &spec, &limits, None);

            let fired_after = spawn_fire_timer().await.expect("timer result");
            child.terminate().await;

            assert!(
                fired_after < Duration::from_millis(300),
                "streaming path: timer fired after {fired_after:?}"
            );
        }
    }

    #[test]
    fn test_advertised_commands_includes_timeout_and_parses_durations() {
        let engine = Registry::default_engine().expect("engine");
        let registry = Registry::new(engine).expect("registry");
        assert!(advertised_commands(&registry).contains(&"timeout".to_string()));

        assert_eq!(
            parse_timeout_duration("90").unwrap(),
            Duration::from_secs(90)
        );
        assert_eq!(
            parse_timeout_duration("90s").unwrap(),
            Duration::from_secs(90)
        );
        assert_eq!(
            parse_timeout_duration("2m").unwrap(),
            Duration::from_secs(120)
        );
        assert_eq!(
            parse_timeout_duration("1.5s").unwrap(),
            Duration::from_millis(1500)
        );
        assert_eq!(
            parse_timeout_duration("250ms").unwrap(),
            Duration::from_millis(250)
        );
        assert_eq!(parse_timeout_duration("0").unwrap(), Duration::ZERO);
        assert!(parse_timeout_duration("-1").is_err());
        assert!(parse_timeout_duration("abc").is_err());

        let parsed = parse_timeout_spec(&CommandSpec::new(
            "timeout",
            ["--signal=KILL", "-k", "2s", "0.5s", "echo", "hi"],
        ))
        .expect("parse timeout spec");
        assert_eq!(parsed.duration, Duration::from_millis(500));
        assert_eq!(parsed.inner.name, "echo");
        assert_eq!(parsed.inner.args, vec!["hi".to_string()]);
    }

    #[tokio::test]
    async fn test_host_timeout_kills_looping_wasm_with_exit_124_and_handles_invalid_args() {
        let (_temp, registry) = looping_registry();
        let work = tempfile::tempdir().expect("tempdir");
        let workspace = Workspace::new(
            work.path().to_path_buf(),
            crate::workspace::WorkspaceMode::ReadWrite,
        );
        let limits = Limits {
            epoch_deadline: Duration::from_secs(10),
            memory_bytes: 512 * 1024 * 1024,
        };

        // Looping command wrapped in `timeout 0.15 looper` exits 124 promptly.
        let started = Instant::now();
        let out = run_command_with_limits(
            &registry,
            &workspace,
            &CommandSpec::new("timeout", ["0.15", "looper"]),
            &limits,
        )
        .await
        .expect("timeout run");
        assert_eq!(out.code, 124);
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "timeout took too long: {:?}",
            started.elapsed()
        );

        // Missing command operand exits 125.
        let bad = run_command_with_limits(
            &registry,
            &workspace,
            &CommandSpec::new("timeout", ["5"]),
            &limits,
        )
        .await
        .expect("bad timeout run");
        assert_eq!(bad.code, 125);

        // Unknown inner command propagates exit 127.
        let missing = run_command_with_limits(
            &registry,
            &workspace,
            &CommandSpec::new("timeout", ["5", "nonexistent_cmd"]),
            &limits,
        )
        .await
        .expect("missing cmd run");
        assert_eq!(missing.code, 127);
    }

    #[tokio::test]
    async fn test_command_store_invoke_requeues_unmatched_controls_and_forwards_job_identity() {
        use crate::bindings::molecule::tools::call::Host as ToolsHost;
        use crate::hooks::{ApprovalPayload, BufferedControlSource};

        struct RecordingProvider {
            seen_jobs: std::sync::Mutex<Vec<Option<JobIdentity>>>,
        }
        #[async_trait::async_trait]
        impl ToolProvider for RecordingProvider {
            async fn list(&self) -> anyhow::Result<Vec<ToolSpec>> {
                Ok(vec![])
            }
            async fn invoke(&self, _name: String, _args: String) -> anyhow::Result<String> {
                Ok("ok".into())
            }
            async fn invoke_rich_for_job(
                &self,
                _name: String,
                _args: String,
                job: Option<JobIdentity>,
            ) -> anyhow::Result<ToolOutput> {
                self.seen_jobs.lock().unwrap().push(job);
                Ok(ToolOutput {
                    text: "ran".into(),
                    blocks: vec![],
                    structured_json: None,
                    meta_json: None,
                    is_error: false,
                })
            }
        }

        struct AskPolicy;
        #[async_trait::async_trait]
        impl PolicyHook for AskPolicy {
            async fn check(&self, _call: &ToolCall) -> anyhow::Result<PolicyVerdict> {
                Ok(PolicyVerdict::Ask("app-1".into()))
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

        let job_id = JobIdentity {
            generation: "gen-1".into(),
            native_id: "job-7".into(),
        };
        let raw_ctrl = Arc::new(QueueControl {
            items: std::sync::Mutex::new(vec![
                Control::Steer("do not lose me".into()),
                Control::Approval(ApprovalPayload {
                    id: "sibling-approval".into(),
                    approved: true,
                }),
                Control::Approval(ApprovalPayload {
                    id: "app-1".into(),
                    approved: true,
                }),
            ]),
        });
        let buffered = Arc::new(BufferedControlSource::new(raw_ctrl));
        let provider = Arc::new(RecordingProvider {
            seen_jobs: std::sync::Mutex::new(Vec::new()),
        });
        let engine = Registry::default_engine().expect("engine");
        let registry = Registry::new(engine).expect("registry");
        let work = tempfile::tempdir().expect("tempdir");
        let ws = Workspace::new(
            work.path().to_path_buf(),
            crate::workspace::WorkspaceMode::ReadWrite,
        );
        let context = CommandHostContext {
            tool_provider: Some(provider.clone()),
            policy_hook: Arc::new(AskPolicy),
            control_source: buffered.clone(),
            job_identity: Some(job_id.clone()),
            ..CommandHostContext::default()
        };
        let mut state = CommandStoreState {
            ctx: WasiCtxBuilder::new().build(),
            http_ctx: WasiHttpCtx::new(),
            http_bridge: WasiHttpBridge::new(Arc::new(DefaultHttpHandler)),
            table: ResourceTable::new(),
            limiter: MemoryLimiter::new(64 * 1024 * 1024),
            context,
            registry,
            workspace: ws,
            skills_dir: None,
            deadline_at: Instant::now() + Duration::from_secs(5),
            depth: 0,
            children: 0,
            pending_controls: VecDeque::new(),
        };

        let out = ToolsHost::invoke(&mut state, "mcp__s__t".into(), "{}".into())
            .await
            .expect("approved command tool invoke");
        assert_eq!(out.text, "ran");
        assert_eq!(
            *provider.seen_jobs.lock().unwrap(),
            vec![Some(job_id.clone())]
        );

        let remaining = buffered.poll_for_job(Some(job_id)).await;
        assert_eq!(remaining.len(), 2);
        assert!(matches!(&remaining[0], Control::Steer(s) if s == "do not lose me"));
        assert!(
            matches!(&remaining[1], Control::Approval(a) if a.id == "sibling-approval" && a.approved)
        );
    }

    #[tokio::test]
    async fn invoke_respects_command_deadline() {
        use crate::bindings::molecule::tools::call::Host as ToolsHost;

        struct HangingProvider;
        #[async_trait::async_trait]
        impl ToolProvider for HangingProvider {
            async fn list(&self) -> anyhow::Result<Vec<ToolSpec>> {
                Ok(vec![])
            }
            async fn invoke(&self, _name: String, _args: String) -> anyhow::Result<String> {
                std::future::pending().await
            }
            async fn invoke_rich_for_job(
                &self,
                _name: String,
                _args: String,
                _job: Option<JobIdentity>,
            ) -> anyhow::Result<ToolOutput> {
                std::future::pending().await
            }
        }

        let engine = Registry::default_engine().expect("engine");
        let registry = Registry::new(engine).expect("registry");
        let work = tempfile::tempdir().expect("tempdir");
        let ws = Workspace::new(
            work.path().to_path_buf(),
            crate::workspace::WorkspaceMode::ReadWrite,
        );
        let context = CommandHostContext {
            tool_provider: Some(Arc::new(HangingProvider)),
            ..CommandHostContext::default()
        };
        let mut state = CommandStoreState {
            ctx: WasiCtxBuilder::new().build(),
            http_ctx: WasiHttpCtx::new(),
            http_bridge: WasiHttpBridge::new(Arc::new(DefaultHttpHandler)),
            table: ResourceTable::new(),
            limiter: MemoryLimiter::new(64 * 1024 * 1024),
            context,
            registry,
            workspace: ws,
            skills_dir: None,
            deadline_at: Instant::now() + Duration::from_millis(50),
            depth: 0,
            children: 0,
            pending_controls: VecDeque::new(),
        };

        let started = Instant::now();
        let err = ToolsHost::invoke(&mut state, "mcp__s__hang".into(), "{}".into())
            .await
            .expect_err("hung tool call must abort at command deadline");
        assert!(
            err.contains("command deadline exceeded"),
            "unexpected error: {err}"
        );
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "invoke took {:?}, past deadline",
            started.elapsed()
        );
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    use crate::registry::Registry;
    use std::path::Path;
    use std::time::Duration;

    /// Registry holding a guest that prints `started` once, then appends a numbered record
    /// to `/work/progress` every 10 ms. The returned TempDir owns the guest source and must outlive the test.
    pub(crate) fn progress_registry() -> (tempfile::TempDir, Registry) {
        let temp = tempfile::tempdir().expect("tempdir");
        let src = temp.path().join("progress.rs");
        let wasm = temp.path().join("progress.wasm");
        std::fs::write(
            &src,
            r#"
use std::io::Write;

fn main() {
    println!("started");
    let mut n: u64 = 0;
    loop {
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open("/work/progress")
            .expect("open progress");
        writeln!(f, "{n}").expect("write progress");
        n += 1;
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}
"#,
        )
        .expect("write guest source");
        let status = std::process::Command::new("rustc")
            .args(["--edition", "2021", "--target", "wasm32-wasip2", "-o"])
            .arg(&wasm)
            .arg(&src)
            .status()
            .expect("run rustc");
        assert!(
            status.success(),
            "failed to compile wasm32-wasip2 progress guest"
        );
        let reg_dir = tempfile::tempdir().expect("tempdir");
        std::fs::copy(&wasm, reg_dir.path().join("progress.wasm")).expect("copy guest");
        let registry = Registry::load(reg_dir.path()).expect("load registry");
        (temp, registry)
    }

    /// Waits until the guest has written its first record.
    pub(crate) async fn wait_for_progress(path: &Path) {
        for _ in 0..500 {
            if std::fs::metadata(path).is_ok_and(|m| m.len() > 0) {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("guest never made progress");
    }

    /// Asserts the guest writes nothing across a 100 ms window.
    pub(crate) async fn assert_progress_stops(path: &Path) {
        let before = std::fs::metadata(path).expect("progress file").len();
        tokio::time::sleep(Duration::from_millis(100)).await;
        let after = std::fs::metadata(path).expect("progress file").len();
        assert_eq!(before, after, "child kept writing after teardown");
    }
}
