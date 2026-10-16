//! Tool dispatch for the ReAct loop: the built-in file tools, the action
//! spaces that select them, edit safety, and the result cap.
//!
//! Tool errors are observations, never exceptions: every `invoke` returns a
//! string the model sees, and only the caller decides whether a call is an error.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Results longer than this many characters are cut and a note is appended.
pub const RESULT_CAP_CHARS: usize = 24_000;

/// Read-only calls run in parallel up to this many per turn.
pub const MAX_PARALLEL_READ_ONLY: usize = 8;

/// Built-in tool names. `bash` is the shell; the rest are file tools.
pub const BASH: &str = "bash";
pub const READ_FILE: &str = "read_file";
pub const WRITE_FILE: &str = "write_file";
pub const EDIT_FILE: &str = "edit_file";
pub const GLOB: &str = "glob";
pub const GREP: &str = "grep";
pub const UPDATE_PLAN: &str = "update_plan";

/// Truncates `text` to at most `RESULT_CAP_CHARS` characters and appends a note
/// stating how much was dropped. Text within the cap is returned unchanged.
pub fn cap_result(text: &str) -> String {
    let total = text.chars().count();
    if total <= RESULT_CAP_CHARS {
        return text.to_string();
    }
    let kept: String = text.chars().take(RESULT_CAP_CHARS).collect();
    format!(
        "{kept}\n[output truncated: showing {RESULT_CAP_CHARS} of {total} characters]"
    )
}

/// Observation returned for a tool name that does not exist. It lists the
/// tools that do, so the model can recover on its next turn.
pub fn unknown_tool_observation(name: &str, available: &[String]) -> String {
    format!(
        "error: unknown tool `{name}`. Available tools: {}",
        available.join(", ")
    )
}

/// Records what the run has read so that writes can be checked against it.
///
/// A file is writable only if this run read it and its content has not changed
/// on disk since that read. The content hash is the change detector, so a file
/// edited by a concurrent process or a command is caught without relying on
/// modification times.
#[derive(Debug, Default)]
pub struct ReadLedger {
    hashes: HashMap<PathBuf, u64>,
}

impl ReadLedger {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record the content of `path` as read at this point in the run.
    pub fn record_read(&mut self, path: &Path, content: &str) {
        self.hashes.insert(path.to_path_buf(), hash_content(content));
    }

    /// Returns `Ok(())` when `path` may be written with its current `content`.
    /// Otherwise returns the reason the write is refused.
    pub fn check_writable(&self, path: &Path, content: &str) -> Result<(), String> {
        match self.hashes.get(path) {
            None => Err(format!(
                "refusing to write {}: it was not read in this run. Read it first.",
                path.display()
            )),
            Some(read_hash) if *read_hash != hash_content(content) => Err(format!(
                "refusing to write {}: it changed on disk since it was read. Read it again.",
                path.display()
            )),
            Some(_) => Ok(()),
        }
    }
}

/// FNV-1a over the bytes. Only equality matters here, and the content is local,
/// so a fast non-cryptographic hash is enough.
fn hash_content(content: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in content.as_bytes() {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Applies an exact-match replacement. The `old` text must occur exactly once so
/// that an ambiguous edit is refused instead of guessed at.
pub fn apply_exact_edit(content: &str, old: &str, new: &str) -> Result<String, String> {
    if old.is_empty() {
        return Err("edit_file: `old` must not be empty".to_string());
    }
    match content.matches(old).count() {
        0 => Err("edit_file: `old` text was not found in the file".to_string()),
        1 => Ok(content.replacen(old, new, 1)),
        n => Err(format!(
            "edit_file: `old` text matches {n} places; include more context so it matches once"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_result_within_cap_is_unchanged() {
        let text = "a".repeat(RESULT_CAP_CHARS);
        assert_eq!(cap_result(&text), text);
    }

    #[test]
    fn test_result_over_cap_is_cut_with_note() {
        let text = "a".repeat(RESULT_CAP_CHARS + 500);
        let capped = cap_result(&text);
        assert!(capped.starts_with(&"a".repeat(RESULT_CAP_CHARS)));
        assert!(capped.contains("output truncated"));
        assert!(capped.contains(&format!("of {}", RESULT_CAP_CHARS + 500)));
    }

    #[test]
    fn test_cap_counts_characters_not_bytes() {
        let text = "é".repeat(RESULT_CAP_CHARS + 1);
        let capped = cap_result(&text);
        assert!(capped.starts_with(&"é".repeat(RESULT_CAP_CHARS)));
        assert!(capped.contains("output truncated"));
    }

    #[test]
    fn test_unknown_tool_observation_lists_available_tools() {
        let available = vec![BASH.to_string(), READ_FILE.to_string()];
        let obs = unknown_tool_observation("run_tests", &available);
        assert!(obs.contains("unknown tool `run_tests`"));
        assert!(obs.contains("bash, read_file"));
    }

    #[test]
    fn test_edit_refused_when_file_never_read() {
        let ledger = ReadLedger::new();
        let err = ledger
            .check_writable(Path::new("/work/a.txt"), "content")
            .unwrap_err();
        assert!(err.contains("not read in this run"));
    }

    #[test]
    fn test_edit_allowed_when_content_matches_read() {
        let mut ledger = ReadLedger::new();
        ledger.record_read(Path::new("/work/a.txt"), "content");
        assert!(ledger.check_writable(Path::new("/work/a.txt"), "content").is_ok());
    }

    #[test]
    fn test_edit_refused_when_changed_on_disk_since_read() {
        let mut ledger = ReadLedger::new();
        ledger.record_read(Path::new("/work/a.txt"), "content");
        let err = ledger
            .check_writable(Path::new("/work/a.txt"), "content changed")
            .unwrap_err();
        assert!(err.contains("changed on disk"));
    }

    #[test]
    fn test_exact_edit_replaces_single_match() {
        let out = apply_exact_edit("fn a() {}\nfn b() {}\n", "fn b()", "fn c()").unwrap();
        assert_eq!(out, "fn a() {}\nfn c() {}\n");
    }

    #[test]
    fn test_exact_edit_refuses_missing_text() {
        let err = apply_exact_edit("hello", "absent", "x").unwrap_err();
        assert!(err.contains("not found"));
    }

    #[test]
    fn test_exact_edit_refuses_ambiguous_match() {
        let err = apply_exact_edit("x x", "x", "y").unwrap_err();
        assert!(err.contains("matches 2 places"));
    }
}
