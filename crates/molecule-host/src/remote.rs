//! The host side of `molecule:workspace/remote`: confines paths, bounds
//! execs, and scopes a remote workspace for subagents before the embedder's
//! [`RemoteWorkspace`] sees a call.
//!
//! See `docs/specs/2026-12-19-remote-workspace.md`.

use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::bindings::molecule::agent::types::WorkspaceMode as WitWorkspaceMode;
use crate::hooks::{
    RemoteCallContext, RemoteExecOutput, RemoteExecRequest, RemoteFsError, RemoteGrepMatch,
    RemoteWorkspace, RemoteWorkspaceInfo,
};

/// Default upper bound of one remote `bash` call.
pub const DEFAULT_REMOTE_EXEC_TIMEOUT: Duration = Duration::from_secs(600);
/// Most bytes of each of stdout and stderr one remote exec returns.
pub const REMOTE_MAX_OUTPUT_BYTES: usize = 1024 * 1024;
/// How long past its timeout the host waits for an exec before abandoning it.
pub const REMOTE_EXEC_GRACE: Duration = Duration::from_secs(5);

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
    exec_grace: Duration,
}

impl RemoteScope {
    pub fn new(workspace: Arc<dyn RemoteWorkspace>, exec_timeout: Duration) -> Self {
        Self {
            workspace,
            base: String::new(),
            writable: true,
            exec_timeout,
            exec_grace: REMOTE_EXEC_GRACE,
        }
    }

    /// How long past an exec's timeout the host waits before abandoning it
    /// (default [`REMOTE_EXEC_GRACE`]).
    pub fn with_exec_grace(mut self, grace: Duration) -> Self {
        self.exec_grace = grace;
        self
    }

    /// Root-relative directory this scope is confined to (empty for the root).
    pub fn base(&self) -> &str {
        &self.base
    }

    pub fn writable(&self) -> bool {
        self.writable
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

    /// Runs one script. The timeout is the smallest of the request's, this
    /// scope's maximum, and what is left before `deadline`. A call the
    /// embedder does not end within the grace period past it is
    /// abandoned and reported as timed out. Each stream is cut to
    /// [`REMOTE_MAX_OUTPUT_BYTES`].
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
        let mut timeout = self.exec_timeout.min(left);
        if let Some(ms) = timeout_ms {
            timeout = timeout.min(Duration::from_millis(ms));
        }
        if timeout.is_zero() {
            return Err("the run's deadline has passed".to_string());
        }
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
        let mut out = match tokio::time::timeout(timeout + self.exec_grace, call).await {
            Ok(result) => result.map_err(|e| format!("{e:#}"))?,
            Err(_) => RemoteExecOutput {
                exit_code: None,
                timed_out: true,
                ..RemoteExecOutput::default()
            },
        };
        for stream in [&mut out.stdout, &mut out.stderr] {
            if stream.len() > REMOTE_MAX_OUTPUT_BYTES {
                stream.truncate(REMOTE_MAX_OUTPUT_BYTES);
                out.truncated = true;
            }
        }
        Ok(out)
    }

    pub async fn read_file(
        &self,
        ctx: &RemoteCallContext,
        path: &str,
        max_bytes: u64,
    ) -> Result<Vec<u8>, RemoteFsError> {
        let path = self.resolve(path).map_err(RemoteFsError::Failed)?;
        self.workspace.read_file(ctx, &path, max_bytes).await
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
        self.workspace.write_file(ctx, &path, content, expect).await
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
