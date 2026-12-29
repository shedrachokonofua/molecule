//! The host side of `molecule:workspace/remote`: confines paths, bounds
//! execs, and scopes a remote workspace for subagents before the embedder's
//! [`RemoteWorkspace`] sees a call.
//!
//! See `docs/specs/2026-12-19-remote-workspace.md`.

use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::bindings::molecule::agent::types::WorkspaceMode as WitWorkspaceMode;
use crate::hooks::{
    RemoteCallContext, RemoteExecOutcome, RemoteExecOutput, RemoteExecRequest, RemoteFsError,
    RemoteGrepMatch, RemoteJobReadReply, RemoteJobStartReply, RemoteJobStartRequest,
    RemoteWorkspace, RemoteWorkspaceInfo,
};

/// Default upper bound of one foreground remote `bash` call.
pub const DEFAULT_REMOTE_EXEC_TIMEOUT: Duration = Duration::from_secs(600);
/// Most bytes of each of stdout and stderr one remote exec returns (tail kept).
pub const REMOTE_MAX_OUTPUT_BYTES: usize = 1024 * 1024;
/// Upper bound on waiting for a remote file operation (including queue time).
pub const REMOTE_FS_WAIT_TIMEOUT: Duration = Duration::from_secs(300);

/// Keeps only the tail of `buf` up to `cap` bytes, returning how many leading
/// bytes were dropped.
pub fn cap_tail(buf: &mut Vec<u8>, cap: usize) -> u64 {
    if buf.len() <= cap {
        return 0;
    }
    let drop_n = buf.len() - cap;
    buf.drain(..drop_n);
    drop_n as u64
}

/// Appends `chunk` while keeping the last `cap` bytes and counting dropped
/// leading bytes.
pub fn push_tail_capped(buf: &mut Vec<u8>, chunk: &[u8], cap: usize, dropped: &mut u64) {
    if cap == 0 {
        *dropped = dropped.saturating_add(buf.len() as u64 + chunk.len() as u64);
        buf.clear();
        return;
    }
    if chunk.len() >= cap {
        let keep = &chunk[chunk.len() - cap..];
        let drop_n = buf.len() + (chunk.len() - cap);
        *dropped = dropped.saturating_add(drop_n as u64);
        buf.clear();
        buf.extend_from_slice(keep);
        return;
    }
    let total = buf.len() + chunk.len();
    if total > cap {
        let drop_n = total - cap;
        buf.drain(..drop_n);
        *dropped = dropped.saturating_add(drop_n as u64);
    }
    buf.extend_from_slice(chunk);
}

/// Normalizes a guest path into the root-relative form the embedder receives:
/// `/`-separated, no empty, `.` or `..` components, empty for the root.
/// Absolute paths, `..`, NUL and backslashes are refused.
pub fn confine_relative(path: &str) -> Result<String, String> {
    if path.contains('\0') || path.contains('\\') {
        return Err(format!("path `{path}` is not a plain relative path"));
    }
    if path.starts_with('/') {
        return Err(format!(
            "path `{path}` is absolute; remote workspace paths are relative to its root"
        ));
    }
    let mut parts = Vec::new();
    for part in path.split('/') {
        match part {
            "" | "." => {}
            ".." => return Err(format!("path `{path}` is outside the workspace")),
            other => parts.push(other),
        }
    }
    Ok(parts.join("/"))
}

fn join(base: &str, rel: &str) -> String {
    match (base.is_empty(), rel.is_empty()) {
        (true, _) => rel.to_string(),
        (_, true) => base.to_string(),
        _ => format!("{base}/{rel}"),
    }
}

/// Escapes glob metacharacters so `text` matches only itself.
fn escape_glob(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '*' | '?' | '[' | ']' => {
                out.push('[');
                out.push(c);
                out.push(']');
            }
            other => out.push(other),
        }
    }
    out
}

/// A run's view of a remote workspace: the embedder's implementation, the
/// subdirectory this run is confined to, and whether it may write.
#[derive(Clone)]
pub struct RemoteScope {
    workspace: Arc<dyn RemoteWorkspace>,
    base: String,
    writable: bool,
    exec_timeout: Duration,
    fs_timeout: Duration,
}

impl RemoteScope {
    pub fn new(workspace: Arc<dyn RemoteWorkspace>, exec_timeout: Duration) -> Self {
        Self {
            workspace,
            base: String::new(),
            writable: true,
            exec_timeout,
            fs_timeout: REMOTE_FS_WAIT_TIMEOUT,
        }
    }

    /// Upper bound on waiting for a remote file operation (including queue time).
    pub fn with_fs_timeout(mut self, timeout: Duration) -> Self {
        self.fs_timeout = timeout;
        self
    }

    /// Root-relative directory this scope is confined to (empty for the root).
    pub fn base(&self) -> &str {
        &self.base
    }

    pub fn writable(&self) -> bool {
        self.writable
    }

    pub fn workspace(&self) -> Arc<dyn RemoteWorkspace> {
        Arc::clone(&self.workspace)
    }

    /// The scope a subagent gets. `shared` keeps it, `read-only` keeps it
    /// without writes, and `scratch` has none: a scratch child works in an
    /// empty local directory. `subpath` narrows it.
    pub fn child(
        &self,
        mode: WitWorkspaceMode,
        subpath: Option<&str>,
    ) -> anyhow::Result<Option<Self>> {
        let mut scope = match mode {
            WitWorkspaceMode::Scratch => return Ok(None),
            WitWorkspaceMode::Shared => self.clone(),
            WitWorkspaceMode::ReadOnly => Self {
                writable: false,
                ..self.clone()
            },
        };
        if let Some(sub) = subpath {
            if sub.starts_with('/') {
                anyhow::bail!("workspace subdir path must be relative: {sub}");
            }
            let rel = confine_relative(sub).map_err(anyhow::Error::msg)?;
            scope.base = join(&self.base, &rel);
        }
        Ok(Some(scope))
    }

    /// The embedder-facing path for a guest's root-relative `path`.
    pub fn resolve(&self, path: &str) -> Result<String, String> {
        Ok(join(&self.base, &confine_relative(path)?))
    }

    /// Strips this scope's base from an embedder path, or `None` when it
    /// lies outside the scope.
    fn unscope(&self, path: &str) -> Option<String> {
        let path = confine_relative(path).ok()?;
        if self.base.is_empty() {
            return Some(path);
        }
        if path == self.base {
            return Some(String::new());
        }
        path.strip_prefix(&self.base)?
            .strip_prefix('/')
            .map(str::to_string)
    }

    pub async fn describe(&self) -> anyhow::Result<RemoteWorkspaceInfo> {
        self.workspace.describe().await
    }

    /// Runs one script. Queue/restore time is never charged against the exec
    /// timeout: the host races only against the run's overall `deadline`, and
    /// surfaces when the requested timeout was clamped to `exec_timeout`.
    /// Each stream keeps its tail up to [`REMOTE_MAX_OUTPUT_BYTES`], recording
    /// exact dropped byte counts.
    #[allow(clippy::too_many_arguments)]
    pub async fn exec(
        &self,
        ctx: &RemoteCallContext,
        command: String,
        cwd: &str,
        env: Vec<(String, String)>,
        stdin: Vec<u8>,
        timeout_ms: Option<u64>,
        deadline: Instant,
    ) -> Result<RemoteExecOutput, String> {
        let cwd = self.resolve(cwd)?;
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Ok(RemoteExecOutput {
                outcome: RemoteExecOutcome::NotStarted("the run's deadline has passed".to_string()),
                ..RemoteExecOutput::default()
            });
        }
        let requested = timeout_ms.map(Duration::from_millis);
        let mut timeout = self.exec_timeout.min(left);
        if let Some(req_timeout) = requested {
            timeout = timeout.min(req_timeout);
        }
        let timeout_clamped = requested.is_some_and(|req_timeout| req_timeout > timeout);
        let effective_timeout_ms = u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX);
        let req = RemoteExecRequest {
            command,
            cwd,
            env,
            stdin,
            timeout,
            max_output_bytes: REMOTE_MAX_OUTPUT_BYTES,
            read_only: !self.writable,
        };
        let call = self.workspace.exec(ctx, req);
        let mut out = match tokio::time::timeout(left, call).await {
            Ok(result) => result.map_err(|e| format!("{e:#}"))?,
            Err(_) => {
                return Ok(RemoteExecOutput {
                    outcome: RemoteExecOutcome::NotStarted(
                        "the run's deadline passed before remote execution completed".to_string(),
                    ),
                    timeout_clamped,
                    effective_timeout_ms: Some(effective_timeout_ms),
                    ..RemoteExecOutput::default()
                });
            }
        };
        out.stdout_dropped_bytes = out
            .stdout_dropped_bytes
            .saturating_add(cap_tail(&mut out.stdout, REMOTE_MAX_OUTPUT_BYTES));
        out.stderr_dropped_bytes = out
            .stderr_dropped_bytes
            .saturating_add(cap_tail(&mut out.stderr, REMOTE_MAX_OUTPUT_BYTES));
        out.timeout_clamped = out.timeout_clamped || timeout_clamped;
        out.effective_timeout_ms = out.effective_timeout_ms.or(Some(effective_timeout_ms));
        Ok(out)
    }

    /// Starts a supervised remote command job, idempotent by `id`.
    #[allow(clippy::too_many_arguments)]
    pub async fn start_job(
        &self,
        ctx: &RemoteCallContext,
        id: String,
        command: String,
        cwd: &str,
        env: Vec<(String, String)>,
        stdin: Vec<u8>,
        timeout_ms: Option<u64>,
        background: bool,
        label: String,
        deadline: Instant,
    ) -> Result<RemoteJobStartReply, String> {
        let cwd = self.resolve(cwd)?;
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err("not started: the run's deadline has passed".to_string());
        }
        let requested = timeout_ms.map(Duration::from_millis);
        // The caller already supplied the session deadline for a background
        // job. Only foreground commands share the single-call limit.
        let limit = if background {
            left
        } else {
            self.exec_timeout.min(left)
        };
        let timeout = requested.unwrap_or(limit).min(limit);
        let timeout_clamped = requested.is_some_and(|req_timeout| req_timeout > timeout);
        let effective_timeout_ms = u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX);
        let req = RemoteJobStartRequest {
            id,
            command,
            cwd,
            env,
            stdin,
            timeout,
            read_only: !self.writable,
            background,
            tool_call_id: ctx.tool_call_id.clone(),
            label,
        };
        let call = self.workspace.start_job(ctx, req);
        let mut reply = match tokio::time::timeout(left, call).await {
            Ok(result) => result.map_err(|e| format!("{e:#}"))?,
            Err(_) => {
                return Err("not started: the run's deadline passed while queued".to_string());
            }
        };
        reply.timeout_clamped = reply.timeout_clamped || timeout_clamped;
        reply.effective_timeout_ms = reply.effective_timeout_ms.or(Some(effective_timeout_ms));
        Ok(reply)
    }

    /// Reads bytes from a remote job's ordered log starting at `cursor`.
    pub async fn read_job(
        &self,
        ctx: &RemoteCallContext,
        id: &str,
        cursor: u64,
        wait: Duration,
        max_bytes: usize,
    ) -> Result<RemoteJobReadReply, String> {
        self.workspace
            .read_job(ctx, id, cursor, wait, max_bytes)
            .await
            .map_err(|e| format!("{e:#}"))
    }

    /// Stops a remote job (SIGTERM, then SIGKILL).
    pub async fn stop_job(
        &self,
        ctx: &RemoteCallContext,
        id: &str,
    ) -> Result<RemoteJobReadReply, String> {
        self.workspace
            .stop_job(ctx, id)
            .await
            .map_err(|e| format!("{e:#}"))
    }

    pub async fn read_file(
        &self,
        ctx: &RemoteCallContext,
        path: &str,
        max_bytes: u64,
    ) -> Result<Vec<u8>, RemoteFsError> {
        let path = self.resolve(path).map_err(RemoteFsError::Failed)?;
        match tokio::time::timeout(
            self.fs_timeout,
            self.workspace.read_file(ctx, &path, max_bytes),
        )
        .await
        {
            Ok(result) => result,
            Err(_) => Err(RemoteFsError::Failed(format!(
                "timed out waiting for remote workspace read_file after {}s",
                self.fs_timeout.as_secs()
            ))),
        }
    }

    pub async fn write_file(
        &self,
        ctx: &RemoteCallContext,
        path: &str,
        content: Vec<u8>,
        expect: Option<Vec<u8>>,
    ) -> Result<(), RemoteFsError> {
        if !self.writable {
            return Err(RemoteFsError::Failed(
                "the workspace is read-only for this run".to_string(),
            ));
        }
        let path = self.resolve(path).map_err(RemoteFsError::Failed)?;
        if path.is_empty() {
            return Err(RemoteFsError::Failed(
                "cannot write the workspace root".to_string(),
            ));
        }
        match tokio::time::timeout(
            self.fs_timeout,
            self.workspace.write_file(ctx, &path, content, expect),
        )
        .await
        {
            Ok(result) => result,
            Err(_) => Err(RemoteFsError::Failed(format!(
                "timed out waiting for remote workspace write_file after {}s",
                self.fs_timeout.as_secs()
            ))),
        }
    }

    /// Candidates for `pattern`, relative to this scope. The guest applies
    /// the exact match.
    pub async fn glob(
        &self,
        ctx: &RemoteCallContext,
        pattern: &str,
    ) -> Result<Vec<String>, String> {
        let scoped = if self.base.is_empty() {
            pattern.to_string()
        } else {
            format!("{}/{pattern}", escape_glob(&self.base))
        };
        let paths = self
            .workspace
            .glob(ctx, &scoped)
            .await
            .map_err(|e| format!("{e:#}"))?;
        Ok(paths.iter().filter_map(|p| self.unscope(p)).collect())
    }

    pub async fn grep(
        &self,
        ctx: &RemoteCallContext,
        pattern: &str,
        path: &str,
        max_matches: usize,
    ) -> Result<Vec<RemoteGrepMatch>, String> {
        let path = self.resolve(path)?;
        let matches = self
            .workspace
            .grep(ctx, pattern, &path, max_matches)
            .await
            .map_err(|e| format!("{e:#}"))?;
        Ok(matches
            .into_iter()
            .filter_map(|m| {
                Some(RemoteGrepMatch {
                    path: self.unscope(&m.path)?,
                    ..m
                })
            })
            .take(max_matches)
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relative_paths_are_normalized() {
        assert_eq!(confine_relative("").unwrap(), "");
        assert_eq!(confine_relative(".").unwrap(), "");
        assert_eq!(confine_relative("./src//lib.rs").unwrap(), "src/lib.rs");
        assert_eq!(confine_relative("a/./b/").unwrap(), "a/b");
    }

    #[test]
    fn escapes_are_refused() {
        for bad in [
            "..",
            "../x",
            "a/../../x",
            "a/..",
            "/etc/passwd",
            "/",
            "a\\..\\b",
            "a\0b",
        ] {
            assert!(confine_relative(bad).is_err(), "`{bad}` must be refused");
        }
    }

    #[test]
    fn glob_escape_matches_literally() {
        assert_eq!(escape_glob("a*b[1]?"), "a[*]b[[]1[]][?]");
    }
}
