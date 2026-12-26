//! Remote workspace primitives for the built-in tools.
//!
//! When the host gives a run a remote workspace (`molecule:workspace/remote`),
//! the built-in tools keep all their logic here in the SDK (the read ledger,
//! exact-once edits, paging, images, scoped `AGENTS.md`, result formats) and
//! only their I/O goes to the host: a script for `bash`, bytes for the file
//! tools, candidate paths for `glob` and matches for `grep`. See
//! `docs/specs/2026-12-19-remote-workspace.md`.

use std::sync::Arc;

/// Most bytes a text read fetches from a remote workspace. Larger files are
/// refused with a hint to page them with `bash`.
pub const MAX_REMOTE_READ_BYTES: u64 = 16 * 1024 * 1024;

/// Directory, relative to the workspace root, that stays local in remote mode:
/// offloaded tool outputs are written there by the agent itself.
pub const LOCAL_OUTPUTS_DIR: &str = ".molecule/outputs";

/// What the host says about the remote workspace.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RemoteInfo {
    /// Free text about the environment, for tool descriptions.
    pub description: String,
    /// Native commands known to be available.
    pub commands: Vec<String>,
    /// Whether this run may change the workspace.
    pub writable: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RemoteFsError {
    NotFound,
    /// A conditional write found different content.
    Conflict,
    /// The file is this many bytes, over the requested maximum.
    TooLarge(u64),
    Failed(String),
}

/// One bash script to run remotely.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RemoteExec {
    pub command: String,
    /// Root-relative working directory; empty is the root.
    pub cwd: String,
    pub env: Vec<(String, String)>,
    pub stdin: Vec<u8>,
    pub timeout_ms: Option<u64>,
}

/// Exact terminal outcome of a remote command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RemoteExecOutcome {
    Exited(i32),
    Signaled(i32),
    TimedOut,
    NotStarted(String),
    Lost(String),
}

impl Default for RemoteExecOutcome {
    fn default() -> Self {
        Self::Exited(0)
    }
}

impl RemoteExecOutcome {
    pub fn exit_code(&self) -> Option<i32> {
        match self {
            Self::Exited(code) => Some(*code),
            _ => None,
        }
    }

    pub fn signal(&self) -> Option<i32> {
        match self {
            Self::Signaled(sig) => Some(*sig),
            _ => None,
        }
    }

    pub fn is_timed_out(&self) -> bool {
        matches!(self, Self::TimedOut)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RemoteJobState {
    Running,
    Stopping,
    Finished,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RemoteJobStart {
    pub id: String,
    pub command: String,
    pub cwd: String,
    pub env: Vec<(String, String)>,
    pub stdin: Vec<u8>,
    pub timeout_ms: Option<u64>,
    pub background: bool,
    pub label: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteJobStarted {
    pub id: String,
    pub state: RemoteJobState,
    pub queue_ms: u64,
    pub restore_ms: u64,
    pub timeout_clamped: bool,
    pub effective_timeout_ms: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteJobRead {
    pub id: String,
    pub bytes: Vec<u8>,
    pub next_cursor: u64,
    pub state: RemoteJobState,
    pub outcome: Option<RemoteExecOutcome>,
    pub exec_ms: u64,
    pub dropped_bytes: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RemoteExecOutput {
    pub outcome: RemoteExecOutcome,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    pub stdout_dropped_bytes: u64,
    pub stderr_dropped_bytes: u64,
    pub queue_ms: u64,
    pub restore_ms: u64,
    pub exec_ms: u64,
    pub timeout_clamped: bool,
    pub effective_timeout_ms: Option<u64>,
}

impl RemoteExecOutput {
    pub fn dropped_bytes(&self) -> u64 {
        self.stdout_dropped_bytes
            .saturating_add(self.stderr_dropped_bytes)
    }

    pub fn truncated(&self) -> bool {
        self.dropped_bytes() > 0
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteGrepMatch {
    pub path: String,
    pub line: u64,
    pub text: String,
}

/// The host's remote workspace. Paths are root-relative; `call_id` is the
/// tool call each operation serves.
pub trait RemoteHost: Send + Sync {
    fn info(&self) -> &RemoteInfo;
    fn exec(&self, call_id: &str, req: RemoteExec) -> Result<RemoteExecOutput, String>;
    fn start_job(&self, _call_id: &str, _req: RemoteJobStart) -> Result<RemoteJobStarted, String> {
        Err("remote jobs are not supported by this runtime".to_string())
    }
    fn read_job(
        &self,
        _call_id: &str,
        _id: &str,
        _cursor: u64,
        _wait_ms: u64,
        _max_bytes: u64,
    ) -> Result<RemoteJobRead, String> {
        Err("remote jobs are not supported by this runtime".to_string())
    }
    fn stop_job(&self, _call_id: &str, _id: &str) -> Result<RemoteJobRead, String> {
        Err("remote jobs are not supported by this runtime".to_string())
    }
    fn read(&self, call_id: &str, path: &str, max_bytes: u64) -> Result<Vec<u8>, RemoteFsError>;
    /// Writes `content`; with `expect`, only if the file holds exactly those bytes.
    fn write(
        &self,
        call_id: &str,
        path: &str,
        content: &[u8],
        expect: Option<&[u8]>,
    ) -> Result<(), RemoteFsError>;
    /// Candidate paths for `pattern`; may be a superset.
    fn glob(&self, call_id: &str, pattern: &str) -> Result<Vec<String>, String>;
    fn grep(
        &self,
        call_id: &str,
        pattern: &str,
        path: &str,
        max_matches: usize,
    ) -> Result<Vec<RemoteGrepMatch>, String>;
}

/// A shared [`RemoteHost`] with a `Debug` that names it only.
#[derive(Clone)]
pub struct RemoteHandle(pub Arc<dyn RemoteHost>);

impl std::fmt::Debug for RemoteHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("RemoteHandle").field(self.0.info()).finish()
    }
}

impl std::ops::Deref for RemoteHandle {
    type Target = dyn RemoteHost;
    fn deref(&self) -> &Self::Target {
        self.0.as_ref()
    }
}

/// Marker emitted when a remote command's output had leading bytes dropped
/// (tail kept).
pub const REMOTE_TRUNCATION_MARKER: &str = "earlier bytes dropped, tail kept";

/// The `bash` observation for a remote script: output, then the exact
/// outcome union (`exited`, `signaled`, `timed_out`, `not_started`, `lost`).
pub fn exec_observation(out: &RemoteExecOutput) -> Result<String, String> {
    let mut text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let dropped = out.dropped_bytes();
    if dropped > 0 {
        if !text.is_empty() && !text.ends_with('\n') {
            text.push('\n');
        }
        text.push_str(&format!(
            "[output truncated: {dropped} {REMOTE_TRUNCATION_MARKER}]"
        ));
    }
    if out.timeout_clamped {
        if !text.is_empty() && !text.ends_with('\n') {
            text.push('\n');
        }
        match out.effective_timeout_ms {
            Some(ms) => text.push_str(&format!(
                "[note: requested timeout was clamped to host limit {ms}ms]"
            )),
            None => text.push_str("[note: requested timeout was clamped to the host limit]"),
        }
    }
    match &out.outcome {
        RemoteExecOutcome::Exited(0) => Ok(text),
        RemoteExecOutcome::Exited(code) => Err(format!("exit code {code}\n{text}")),
        RemoteExecOutcome::Signaled(9) => Err(format!("killed by signal 9 (SIGKILL)\n{text}")),
        RemoteExecOutcome::Signaled(sig) => Err(format!("killed by signal {sig}\n{text}")),
        RemoteExecOutcome::TimedOut => match out.effective_timeout_ms {
            Some(ms) => Err(format!(
                "timed out after {ms}ms; the command was killed\n{text}"
            )),
            None => Err(format!("timed out; the command was killed\n{text}")),
        },
        RemoteExecOutcome::NotStarted(reason) => {
            let queue_note = if out.queue_ms > 0 {
                format!(" (queued {}ms)", out.queue_ms)
            } else {
                String::new()
            };
            Err(format!("not started{queue_note}: {reason}\n{text}"))
        }
        RemoteExecOutcome::Lost(reason) => Err(format!("lost: {reason}\n{text}")),
    }
}

/// Quotes `text` as one bash word.
pub fn shell_quote(text: &str) -> String {
    format!("'{}'", text.replace('\'', r"'\''"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn observation_matches_local_exit_shape_and_preserves_outcome_union() {
        let ok = RemoteExecOutput {
            outcome: RemoteExecOutcome::Exited(0),
            stdout: b"hi\n".to_vec(),
            ..Default::default()
        };
        assert_eq!(exec_observation(&ok).unwrap(), "hi\n");
        let failed = RemoteExecOutput {
            outcome: RemoteExecOutcome::Exited(2),
            stderr: b"boom\n".to_vec(),
            ..Default::default()
        };
        assert_eq!(
            exec_observation(&failed).unwrap_err(),
            "exit code 2\nboom\n"
        );
        let sig9 = RemoteExecOutput {
            outcome: RemoteExecOutcome::Signaled(9),
            stdout: b"partial\n".to_vec(),
            ..Default::default()
        };
        assert_eq!(
            exec_observation(&sig9).unwrap_err(),
            "killed by signal 9 (SIGKILL)\npartial\n"
        );
        let timed_out = RemoteExecOutput {
            outcome: RemoteExecOutcome::TimedOut,
            stderr: b"last error\n".to_vec(),
            effective_timeout_ms: Some(600_000),
            timeout_clamped: true,
            ..Default::default()
        };
        let err = exec_observation(&timed_out).unwrap_err();
        assert!(err.starts_with("timed out after 600000ms; the command was killed\n"));
        assert!(err.contains("last error"));
        assert!(err.contains("clamped to host limit 600000ms"));

        let not_started = RemoteExecOutput {
            outcome: RemoteExecOutcome::NotStarted("queue canceled".into()),
            queue_ms: 4200,
            ..Default::default()
        };
        let err = exec_observation(&not_started).unwrap_err();
        assert!(err.starts_with("not started (queued 4200ms): queue canceled"));
        assert!(
            !err.contains("killed"),
            "not_started must never say killed: {err}"
        );

        let lost = RemoteExecOutput {
            outcome: RemoteExecOutcome::Lost("pod terminated".into()),
            ..Default::default()
        };
        let err = exec_observation(&lost).unwrap_err();
        assert!(err.starts_with("lost: pod terminated"));
        assert!(!err.contains("killed"), "lost must never say killed: {err}");

        let truncated = RemoteExecOutput {
            outcome: RemoteExecOutcome::Exited(1),
            stdout: b"tail err\n".to_vec(),
            stdout_dropped_bytes: 2048,
            ..Default::default()
        };
        let err = exec_observation(&truncated).unwrap_err();
        assert!(err.contains("2048 earlier bytes dropped, tail kept"));
    }

    #[test]
    fn quotes_single_quotes() {
        assert_eq!(shell_quote("a'b c"), r"'a'\''b c'");
    }
}
