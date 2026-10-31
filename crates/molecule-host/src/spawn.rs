//! Subagent spawning: a parent run starts child agent runs and waits for their
//! outcomes. A child runs in a fresh store with its own limits, its usage is
//! charged to the parent, and its deadline never outlives the parent's.

use std::path::PathBuf;
use std::sync::Arc;

use crate::bindings::molecule::agent::spawn::SpawnRequest;
use crate::bindings::molecule::agent::types::{
    ActionSpace, Config, Limits as AgentLimits, Outcome, Request, Usage,
    WorkspaceMode as WitWorkspaceMode,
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
}

impl ChildHandle {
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
        WitWorkspaceMode::ReadOnly => (
            Workspace::new(parent.root().to_path_buf(), WorkspaceMode::ReadOnly),
            None,
        ),
        WitWorkspaceMode::Scratch => {
            let dir = tempfile::tempdir()?;
            let ws = Workspace::new(dir.path().to_path_buf(), WorkspaceMode::ReadWrite);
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
    depth_remaining: u32,
    max_concurrency: u32,
    deadline_ms: u64,
) -> Request {
    Request {
        input: req.prompt.clone(),
        config: Config {
            system_prompt: String::new(),
            action_space: ActionSpace::Tools,
            limits: AgentLimits {
                max_turns: 40,
                deadline_ms,
                context_window: 200_000,
                spawn_depth_remaining: depth_remaining,
                spawn_max_concurrency: max_concurrency,
            },
            answer_schema: None,
            plan: false,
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
    let (workspace, scratch) = child_workspace(
        &parent.workspace,
        req.workspace.unwrap_or(WitWorkspaceMode::Shared),
        req.subpath.as_deref(),
    )?;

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
        depth_remaining,
        parent.spawn_policy.max_concurrency,
        deadline_ms,
    );
    let child_path = format!("{}/child-{child_index}", parent.event_path);
    let child_deadline = parent_deadline;
    let mut child_state = parent.child_state(workspace.clone(), depth_remaining, child_path);
    child_state.deadline_at = child_deadline;
    let child_state = Arc::new(child_state);
    let child_cancel = child_state.run_cancel.clone();
    let child_canceled = child_state.cancel_called.clone();
    let child_flag = child_state.cancel_flag.clone();
    let handle_flag = child_flag.clone();
    let skills_dir: Option<PathBuf> = workspace.skills_dir().map(std::path::Path::to_path_buf);
    let limits = parent.limits;
    let engine = parent.registry.engine().clone();
    let child_usage = child_state.usage.clone();
    let concurrency = parent.concurrency.clone();
    let parent_cancel_for_gate = parent.run_cancel.clone();
    let parent_canceled_for_gate = parent.cancel_called.clone();

    let join = tokio::spawn(async move {
        if parent_canceled_for_gate.load(std::sync::atomic::Ordering::SeqCst) {
            return Err(anyhow::anyhow!("parent run canceled"));
        }
        let canceled = parent_cancel_for_gate.notified();
        tokio::pin!(canceled);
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
        outcome.usage = used;
        Ok(outcome)
    });
    Ok(ChildHandle {
        join,
        parent_cancel: parent.run_cancel.clone(),
        parent_canceled: parent.cancel_called.clone(),
        child_cancel,
        child_canceled,
        child_flag: handle_flag,
    })
}

/// Add a child's usage into a parent's running total.
pub fn add_usage(total: &mut Usage, child: &Usage) {
    total.input_tokens = total.input_tokens.saturating_add(child.input_tokens);
    total.output_tokens = total.output_tokens.saturating_add(child.output_tokens);
}

#[cfg(test)]
mod tests {
    use super::*;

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
