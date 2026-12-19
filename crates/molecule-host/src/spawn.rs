//! Subagent spawning: a parent run starts child agent runs and waits for their
//! outcomes. A child runs in a fresh store with its own limits, its usage is
//! charged to the parent, and its deadline never outlives the parent's.

use std::path::PathBuf;
use std::sync::Arc;
use tracing::Instrument;
use tracing::instrument::WithSubscriber;

use crate::bindings::molecule::agent::spawn::SpawnRequest;
use crate::bindings::molecule::agent::types::{
    Config, Limits as AgentLimits, Outcome, Request, Usage, WorkspaceMode as WitWorkspaceMode,
};
use crate::linker::RunState;
use crate::run::{AgentExecution, execute_agent};
use crate::workspace::{Workspace, WorkspaceMode};

/// A started child. `wait` yields its outcome once the child has ended, or aborts
/// the child and reports the cancel when the parent is canceled first.
pub struct ChildHandle {
    join: tokio::task::JoinHandle<anyhow::Result<Outcome>>,
    parent_cancel: Arc<tokio::sync::Notify>,
    parent_canceled: Arc<std::sync::atomic::AtomicBool>,
    /// The child's own cancel signal, so a canceled parent stops the child's children too.
    child_cancel: Arc<tokio::sync::Notify>,
    child_canceled: Arc<std::sync::atomic::AtomicBool>,
    /// The flag the child's store traps on, set before its task is dropped.
    child_flag: Arc<std::sync::atomic::AtomicBool>,
    /// The child waits for this notification before taking a concurrency slot
    /// or executing. The session job host starts it only after registration is
    /// accepted, so a refused spawn never runs and is not charged.
    start: Arc<tokio::sync::Notify>,
    /// Set once the child belongs to a session job. Drop then leaves the task
    /// running; `abort` still stops it.
    detach: bool,
}

/// A cloneable stop handle for a detached or waiting child task. It carries the
/// child's own cancel signals and task handle, so a session registry can abort
/// the work even while `wait_agent` owns the [`ChildHandle`].
#[derive(Clone)]
pub struct ChildAbort {
    join: tokio::task::AbortHandle,
    child_cancel: Arc<tokio::sync::Notify>,
    child_canceled: Arc<std::sync::atomic::AtomicBool>,
    child_flag: Arc<std::sync::atomic::AtomicBool>,
}

impl ChildAbort {
    /// Stop the child and the children it spawned. Dropping its task drops the
    /// child's store with it.
    pub fn abort(&self) {
        self.child_canceled
            .store(true, std::sync::atomic::Ordering::SeqCst);
        self.child_cancel.notify_waiters();
        self.child_flag
            .store(true, std::sync::atomic::Ordering::Relaxed);
        self.join.abort();
    }
}

impl ChildHandle {
    /// Stop the child and the children it spawned. Dropping its task drops the
    /// child's store with it.
    pub fn abort(&self) {
        self.abort_handle().abort();
    }

    /// A cloneable stop handle retained by the session registry.
    pub fn abort_handle(&self) -> ChildAbort {
        ChildAbort {
            join: self.join.abort_handle(),
            child_cancel: self.child_cancel.clone(),
            child_canceled: self.child_canceled.clone(),
            child_flag: self.child_flag.clone(),
        }
    }

    /// Allow the child task to take its concurrency slot and execute. Called
    /// once, after the session registry accepted the child's registration.
    pub fn start(&mut self) {
        self.start.notify_one();
    }

    /// Hand the child to a session job. A later drop does not abort it.
    pub fn detach(&mut self) {
        self.detach = true;
    }

    /// The child's own stop signal. A session job uses this instead of the
    /// spawning reply's cancel.
    pub fn child_notified(&self) -> tokio::sync::futures::Notified<'_> {
        self.child_cancel.notified()
    }

    /// Wait for the child task without also watching the spawning reply.
    /// The caller has detached the handle, so this does not abort on drop of
    /// a different owner.
    pub async fn wait_detached(mut self) -> Result<Outcome, String> {
        self.detach();
        match (&mut self.join).await {
            Ok(Ok(outcome)) => Ok(outcome),
            Ok(Err(error)) => Err(error.to_string()),
            Err(error) => Err(format!("subagent task failed: {error}")),
        }
    }
    /// Wait while the handle stays owned by a session job registry waiter.
    /// The job's own stop signal aborts it; no parent reply signal is read.
    pub async fn wait_job(&mut self) -> Result<Outcome, String> {
        let cancel = self.child_cancel.notified();
        tokio::pin!(cancel);
        tokio::select! {
            biased;
            _ = &mut cancel => {
                self.abort();
                Err("job stopped".to_string())
            }
            result = &mut self.join => match result {
                Ok(Ok(outcome)) => Ok(outcome),
                Ok(Err(error)) => Err(error.to_string()),
                Err(error) => Err(format!("subagent task failed: {error}")),
            },
        }
    }

    pub async fn wait(mut self) -> Result<Outcome, String> {
        // Subscribe before the flag check so a cancel that lands between the
        // two cannot be missed: `notify_waiters` only wakes an existing wait.
        let cancel = self.parent_cancel.notified();
        tokio::pin!(cancel);
        if self
            .parent_canceled
            .load(std::sync::atomic::Ordering::SeqCst)
        {
            self.abort();
            return Err("parent run canceled".to_string());
        }
        tokio::select! {
            biased;
            _ = &mut cancel => {
                self.abort();
                Err("parent run canceled".to_string())
            }
            result = &mut self.join => match result {
                Ok(Ok(outcome)) => Ok(outcome),
                Ok(Err(e)) => Err(e.to_string()),
                Err(e) => Err(format!("subagent task failed: {e}")),
            },
        }
    }
}

impl Drop for ChildHandle {
    fn drop(&mut self) {
        if self.detach {
            return;
        }
        self.abort();
    }
}

/// Map a WIT workspace request onto a child workspace. `Shared` reuses the
/// parent's directory, `ReadOnly` is the parallel default, and `Scratch` is an
/// empty temporary directory the caller keeps alive for the child's lifetime.
/// A subpath narrows any of them through `Workspace::subdir`, which rejects
/// anything that escapes the base.
pub fn child_workspace(
    parent: &Workspace,
    mode: WitWorkspaceMode,
    subpath: Option<&str>,
) -> anyhow::Result<(Workspace, Option<tempfile::TempDir>)> {
    let (base, scratch) = match mode {
        WitWorkspaceMode::Shared => (parent.clone(), None),
        WitWorkspaceMode::ReadOnly => (parent.with_mode(WorkspaceMode::ReadOnly), None),
        WitWorkspaceMode::Scratch => {
            let dir = tempfile::tempdir()?;
            let ws = Workspace::new(dir.path().to_path_buf(), WorkspaceMode::ReadWrite)
                .with_workspace_alias(parent.alias_workspace())
                .with_skills_dir(parent.skills_dir().map(std::path::Path::to_path_buf));
            let ws = ws.with_mounts(
                parent
                    .extra_mounts()
                    .iter()
                    .filter(|m| {
                        m.guest_path() == "/remote-skills" && parent.remote_skills_root().is_some()
                    })
                    .cloned(),
            );
            (ws, Some(dir))
        }
    };
    let workspace = match subpath {
        Some(rel) => base.subdir(rel)?,
        None => base,
    };
    Ok((workspace, scratch))
}

/// The request a child starts with: the spawn's prompt, one level less depth,
/// and the policy's concurrency for its own children. `deadline_ms` is the
/// parent's remaining budget, so the child's own loop stops no later than the
/// parent does.
fn child_request(
    req: &SpawnRequest,
    parent: &Config,
    depth_remaining: u32,
    max_concurrency: u32,
    deadline_ms: u64,
) -> Request {
    Request {
        input: req.prompt.clone(),
        config: Config {
            system_prompt: String::new(),
            action_space: parent.action_space,
            shell_enabled: parent.shell_enabled,
            limits: AgentLimits {
                max_turns: parent
                    .limits
                    .child_max_turns
                    .unwrap_or(parent.limits.max_turns),
                deadline_ms,
                context_window: parent.limits.context_window,
                spawn_depth_remaining: depth_remaining,
                spawn_max_concurrency: max_concurrency,
                child_max_turns: parent.limits.child_max_turns,
            },
            answer_schema: None,
            plan: false,
            reasoning_effort: None,
            cache_key: parent.cache_key.clone(),
            answer_repair_attempts: None,
            max_identical_failures: None,
        },
        session: None,
    }
}

/// Start a child run for `req` under `parent`. Depth is checked by the caller.
/// The concurrency permit is taken inside the child's task, so `spawn` returns
/// once the child is queued and a parent that is itself waiting on a child does
/// not hold the slot its descendant needs. `parent_deadline` is the parent's
/// absolute deadline: the child is capped at whatever of it remains, so a child
/// can never outlive the run that started it. `child_index` is this child's
/// place among its siblings and tags its events `parent/child-N`.
pub async fn spawn_child(
    parent: &Arc<RunState>,
    req: SpawnRequest,
    parent_deadline: std::time::Instant,
    child_index: u32,
) -> anyhow::Result<ChildHandle> {
    let mut child = spawn_child_at(parent, req, parent_deadline, child_index, None, None).await?;
    child.start();
    Ok(child)
}

/// `event_path`, when set, replaces `parent/child-N` so a session job can
/// recognize its own progress. `job` names the session job the child
/// executes as: its events are that job's output, never the parent reply's.
pub async fn spawn_child_at(
    parent: &Arc<RunState>,
    req: SpawnRequest,
    parent_deadline: std::time::Instant,
    child_index: u32,
    event_path: Option<String>,
    job: Option<String>,
) -> anyhow::Result<ChildHandle> {
    let mode = req.workspace.unwrap_or(WitWorkspaceMode::Shared);
    // A child of a remote-workspace run keeps the remote workspace (narrowed
    // by `subpath`) unless it asked for scratch. Its local directory then only
    // holds molecule's own files, so the subpath does not apply to it.
    let remote = match &parent.remote {
        Some(scope) => scope.child(mode, req.subpath.as_deref())?,
        None => None,
    };
    let local_subpath = if remote.is_some() {
        None
    } else {
        req.subpath.as_deref()
    };
    let (workspace, scratch) = child_workspace(&parent.workspace, mode, local_subpath)?;

    let component = match &req.agent {
        Some(name) => parent
            .registry
            .get(name)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("unknown agent `{name}`"))?,
        None => parent
            .agent_component
            .get()
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("parent agent component is not initialized"))?,
    };

    if parent
        .cancel_called
        .load(std::sync::atomic::Ordering::SeqCst)
    {
        return Err(anyhow::anyhow!("parent run canceled"));
    }
    // Measure from the moment the child is queued: the permit is taken by the
    // child's task, so a queued spawn still receives only the budget its parent
    // has left when it was accepted.
    let depth_remaining = parent.depth_remaining.saturating_sub(1);
    let deadline_ms = parent_deadline
        .saturating_duration_since(std::time::Instant::now())
        .as_millis()
        .min(u128::from(u64::MAX)) as u64;
    parent
        .child_deadlines
        .lock()
        .expect("child deadlines")
        .push(deadline_ms);
    let request = child_request(
        &req,
        parent
            .agent_config
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("parent agent configuration is not initialized"))?,
        depth_remaining,
        parent.spawn_policy.max_concurrency,
        deadline_ms,
    );
    let child_path =
        event_path.unwrap_or_else(|| format!("{}/child-{child_index}", parent.event_path));
    let child_deadline = parent_deadline;
    let mut child_state = parent.child_state(workspace.clone(), depth_remaining, child_path);
    child_state.remote = remote;
    child_state.agent_config = Some(request.config.clone());
    child_state.deadline_at = child_deadline;
    let is_job = job.is_some();
    if let Some(job) = job {
        child_state.parent_native_id = Some(job);
        child_state.usage_ancestors.clear();
    }
    let child_state = Arc::new(child_state);
    let child_cancel = child_state.run_cancel.clone();
    let child_canceled = child_state.cancel_called.clone();
    let child_flag = child_state.cancel_flag.clone();
    let handle_flag = child_flag.clone();
    let skills_dir: Option<PathBuf> = workspace.skills_dir().map(std::path::Path::to_path_buf);
    let limits = parent.limits;
    let engine = parent.registry.engine().clone();
    let child_usage = child_state.usage.clone();
    let start_gate = Arc::new(tokio::sync::Notify::new());
    let child_start = start_gate.clone();
    let concurrency = parent.concurrency.clone();
    let (parent_cancel_for_gate, parent_canceled_for_gate) = if is_job {
        (child_cancel.clone(), child_canceled.clone())
    } else {
        (parent.run_cancel.clone(), parent.cancel_called.clone())
    };

    let child_span = tracing::info_span!("gen_ai.agent",gen_ai.operation.name="invoke_agent",molecule.agent.path=%child_state.event_path,background=is_job,molecule.outcome=tracing::field::Empty);
    let join = tokio::spawn(
        async move {
            if parent_canceled_for_gate.load(std::sync::atomic::Ordering::SeqCst) {
                return Err(anyhow::anyhow!("parent run canceled"));
            }
            let canceled = parent_cancel_for_gate.notified();
            tokio::pin!(canceled);
            let started = child_start.notified();
            tokio::pin!(started);
            tokio::select! {
                biased;
                _ = &mut canceled => {
                    return Err(anyhow::anyhow!("parent run canceled"));
                }
                _ = &mut started => {}
            }
            if parent_canceled_for_gate.load(std::sync::atomic::Ordering::SeqCst) {
                return Err(anyhow::anyhow!("parent run canceled"));
            }
            let permit = tokio::select! {
                biased;
                _ = &mut canceled => {
                    return Err(anyhow::anyhow!("parent run canceled"));
                }
                _ = tokio::time::sleep_until(child_deadline.into()) => {
                    return Err(anyhow::anyhow!("child deadline exceeded"));
                }
                permit = concurrency.acquire_owned() => permit?,
            };
            let _permit = permit;
            let _scratch = scratch;
            let execution = execute_agent(
                &engine,
                &component,
                AgentExecution {
                    workspace,
                    skills_dir,
                    run_state: child_state,
                    limits,
                    request,
                    deadline_at: child_deadline,
                    cancel_flag: child_flag,
                },
            );
            tokio::pin!(execution);
            let joined = tokio::select! {
                biased;
                _ = tokio::time::sleep_until(child_deadline.into()) => {
                    return Err(anyhow::anyhow!("child deadline exceeded"));
                }
                result = &mut execution => result,
            };
            let used = *child_usage.lock().expect("usage lock");
            let mut outcome = joined?;
            tracing::Span::current()
                .record("molecule.outcome", tracing::field::debug(outcome.status));
            outcome.usage = used;
            Ok(outcome)
        }
        .instrument(child_span)
        .with_current_subscriber(),
    );
    Ok(ChildHandle {
        join,
        parent_cancel: parent.run_cancel.clone(),
        parent_canceled: parent.cancel_called.clone(),
        child_cancel,
        child_canceled,
        child_flag: handle_flag,
        start: start_gate,
        detach: false,
    })
}

/// Add a child's usage into a parent's running total.
pub fn add_usage(total: &mut Usage, child: &Usage) {
    total.input_tokens = total.input_tokens.saturating_add(child.input_tokens);
    total.output_tokens = total.output_tokens.saturating_add(child.output_tokens);
    if let Some(cached) = child.cached_input_tokens {
        total.cached_input_tokens = Some(
            total
                .cached_input_tokens
                .unwrap_or(0)
                .saturating_add(cached),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn child_request_inherits_resolved_policy() {
        let spawn = SpawnRequest {
            description: String::new(),
            prompt: "child".into(),
            agent: None,
            workspace: None,
            subpath: None,
        };
        let mut parent = Config {
            system_prompt: String::new(),
            action_space: crate::hooks::ActionSpace::Bash,
            shell_enabled: true,
            limits: AgentLimits {
                max_turns: 9,
                deadline_ms: 1000,
                child_max_turns: None,
                context_window: 32_768,
                spawn_depth_remaining: 2,
                spawn_max_concurrency: 3,
            },
            answer_schema: None,
            plan: false,
            reasoning_effort: None,
            cache_key: Some("session-key".into()),
            answer_repair_attempts: None,
            max_identical_failures: None,
        };
        let child = child_request(&spawn, &parent, 1, 3, 500);
        assert_eq!(child.config.action_space, crate::hooks::ActionSpace::Bash);
        assert_eq!(child.config.limits.context_window, 32_768);
        assert_eq!(child.config.limits.max_turns, 9);
        assert_eq!(child.config.cache_key.as_deref(), Some("session-key"));
        parent.limits.child_max_turns = Some(3);
        let child = child_request(&spawn, &parent, 1, 3, 500);
        assert_eq!(child.config.limits.max_turns, 3);
        assert_eq!(child.config.limits.child_max_turns, Some(3));
    }

    fn parent_in(dir: &std::path::Path) -> Workspace {
        Workspace::new(dir.to_path_buf(), WorkspaceMode::ReadWrite)
    }

    #[test]
    fn test_subpath_wider_than_the_parent_workspace_is_rejected() {
        let dir = tempfile::tempdir().expect("tempdir");
        let parent = parent_in(dir.path());
        for escape in ["../escape", "/etc", "a/../../escape"] {
            let result = child_workspace(&parent, WitWorkspaceMode::Shared, Some(escape));
            assert!(result.is_err(), "subpath `{escape}` must be refused");
        }
    }

    #[test]
    fn test_subpath_inside_the_parent_workspace_is_accepted() {
        let dir = tempfile::tempdir().expect("tempdir");
        let parent = parent_in(dir.path());
        let (child, _) = child_workspace(&parent, WitWorkspaceMode::Shared, Some("sub"))
            .expect("a subpath inside the workspace is allowed");
        assert!(child.root().starts_with(parent.root()));
    }

    #[test]
    fn test_workspace_mode_and_scratch_are_distinct_from_the_parent() {
        let dir = tempfile::tempdir().expect("tempdir");
        let parent = parent_in(dir.path());

        let (shared, none) = child_workspace(&parent, WitWorkspaceMode::Shared, None).unwrap();
        assert!(none.is_none());
        assert_eq!(shared.mode(), WorkspaceMode::ReadWrite);
        assert_eq!(shared.root(), parent.root());

        let (readonly, _) = child_workspace(&parent, WitWorkspaceMode::ReadOnly, None).unwrap();
        assert_eq!(readonly.mode(), WorkspaceMode::ReadOnly);
        assert_eq!(readonly.root(), parent.root());

        let (scratch, held) = child_workspace(&parent, WitWorkspaceMode::Scratch, None).unwrap();
        let held = held.expect("scratch keeps its temp dir alive");
        assert_eq!(scratch.mode(), WorkspaceMode::ReadWrite);
        assert_ne!(scratch.root(), parent.root());
        // Workspace roots are canonical; on macOS the temp dir is under the
        // /var -> /private/var link.
        assert!(
            scratch
                .root()
                .starts_with(held.path().canonicalize().unwrap())
        );

        assert!(
            child_workspace(&parent, WitWorkspaceMode::ReadOnly, Some("missing/deep")).is_err()
        );
        assert!(!dir.path().join("missing").exists());
        std::fs::create_dir(dir.path().join("nested")).expect("existing subdirectory");
        let (narrowed, _) =
            child_workspace(&parent, WitWorkspaceMode::ReadOnly, Some("nested")).unwrap();
        assert_eq!(narrowed.mode(), WorkspaceMode::ReadOnly);
        assert!(narrowed.root().starts_with(parent.root()));
        assert_ne!(narrowed.root(), parent.root());
    }
}
