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

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RemoteExecOutput {
    pub exit_code: Option<i32>,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    pub truncated: bool,
    pub timed_out: bool,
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

/// The `bash` observation for a remote script: output, then the same
/// `exit code N` error shape the local shell uses.
pub fn exec_observation(out: &RemoteExecOutput) -> Result<String, String> {
    let mut text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    if out.truncated {
        if !text.is_empty() && !text.ends_with('\n') {
            text.push('\n');
        }
        text.push_str("[output truncated by the remote workspace]");
    }
    if out.timed_out {
        return Err(format!("timed out; the command was killed\n{text}"));
    }
    match out.exit_code {
        Some(0) => Ok(text),
        Some(code) => Err(format!("exit code {code}\n{text}")),
        None => Err(format!("killed by a signal\n{text}")),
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
    fn observation_matches_local_exit_shape() {
        let ok = RemoteExecOutput {
            exit_code: Some(0),
            stdout: b"hi\n".to_vec(),
            ..Default::default()
        };
        assert_eq!(exec_observation(&ok).unwrap(), "hi\n");
        let failed = RemoteExecOutput {
            exit_code: Some(2),
            stderr: b"boom\n".to_vec(),
            ..Default::default()
        };
        assert_eq!(
            exec_observation(&failed).unwrap_err(),
            "exit code 2\nboom\n"
        );
        let timed_out = RemoteExecOutput {
            timed_out: true,
            ..Default::default()
        };
        assert!(
            exec_observation(&timed_out)
                .unwrap_err()
                .starts_with("timed out")
        );
    }

    #[test]
    fn quotes_single_quotes() {
        assert_eq!(shell_quote("a'b c"), r"'a'\''b c'");
    }
}
