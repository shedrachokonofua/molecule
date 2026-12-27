//! Tool dispatch for the ReAct loop: the built-in file tools, the action
//! spaces that select them, edit safety, and the result cap.
//!
//! Tool errors are observations, never exceptions: every `invoke` returns a
//! string the model sees, and only the caller decides whether a call is an error.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

/// Results longer than this many characters are cut and a note is appended.
pub const RESULT_CAP_CHARS: usize = 10_000;

/// Read-only calls run in parallel up to this many per turn.
pub const MAX_PARALLEL_READ_ONLY: usize = 8;

/// Default foreground timeout for local `bash` calls, matching the remote
/// workspace default (`600000 ms / 600s`).
pub const DEFAULT_BASH_TIMEOUT_MS: u64 = 600_000;

/// Maximum foreground timeout permitted for local `bash` calls; larger values
/// are clamped and noted in the observation.
pub const MAX_BASH_TIMEOUT_MS: u64 = 600_000;

/// Built-in tool names. `bash` is the shell; the rest are file tools.
pub const BASH: &str = "bash";
pub const READ_FILE: &str = "read_file";
pub const WRITE_FILE: &str = "write_file";
pub const EDIT_FILE: &str = "edit_file";
pub const GLOB: &str = "glob";
pub const GREP: &str = "grep";
pub const UPDATE_PLAN: &str = "update_plan";
pub const JOBS: &str = "jobs";

/// Command the host may list so that `grep` runs it instead of the in-process walk.
const RG: &str = "rg";

/// Command the host may list so that `read_file` in the bash space reads through
/// the shell's equivalent instead of in process.
const CAT: &str = "cat";

/// Built-in tool names for the `tools` action space, in the order the spec
/// lists them.
pub const TOOLS_ACTION_SPACE: &[&str] = &[BASH, READ_FILE, WRITE_FILE, EDIT_FILE, GLOB, GREP];

/// Built-in tool names when the shell capability is disabled (`shell_enabled = false`).
pub const FILES_ONLY_ACTION_SPACE: &[&str] = &[READ_FILE, WRITE_FILE, EDIT_FILE, GLOB, GREP];

/// Built-in tool names advertised to the model in the `bash` action space: the
/// shell only.
pub const BASH_ACTION_SPACE: &[&str] = &[BASH];

/// Built-in tool names the `bash` space runs when the model calls them anyway.
/// Reads and searches run as shell equivalents (`cat`, `rg`). Writes are not
/// accepted: they must pass the read ledger in `Workspace`, which a shell
/// command would bypass.
const BASH_ACCEPTED: &[&str] = &[BASH, READ_FILE, GREP];
const BASH_NO_SHELL_ACCEPTED: &[&str] = &[READ_FILE, GREP];

/// Built-in tool names visible to the model under an action space. `update_plan`
/// is added by the loop when the plan is enabled, not here.
pub fn builtin_names(bash_only: bool) -> &'static [&'static str] {
    builtin_names_for(bash_only, true)
}

/// Built-in tool names visible to the model under an action space and shell
/// capability setting. When `shell_enabled` is `false`, `bash` is omitted.
pub fn builtin_names_for(bash_only: bool, shell_enabled: bool) -> &'static [&'static str] {
    match (bash_only, shell_enabled) {
        (true, true) => BASH_ACTION_SPACE,
        (true, false) => &[],
        (false, true) => TOOLS_ACTION_SPACE,
        (false, false) => FILES_ONLY_ACTION_SPACE,
    }
}

/// The names advertised for an action space, plus the `task` tool when the run
/// may still spawn subagents (`spawn-depth-remaining > 0`). This is the single
/// gate for subagent availability: depth 0 means the model never sees the tool.
pub fn advertised_names(bash_only: bool, spawn_depth_remaining: u32) -> Vec<&'static str> {
    advertised_names_for(bash_only, true, spawn_depth_remaining)
}

/// The names advertised for an action space, shell capability, and remaining
/// subagent depth.
pub fn advertised_names_for(
    bash_only: bool,
    shell_enabled: bool,
    spawn_depth_remaining: u32,
) -> Vec<&'static str> {
    let mut names = builtin_names_for(bash_only, shell_enabled).to_vec();
    if crate::task::task_tool_spec(spawn_depth_remaining).is_some() {
        names.push(crate::task::TASK);
    }
    names
}

/// Built-in tool names the dispatcher runs under an action space. This is wider
/// than `builtin_names` for the `bash` space, where a call to `read_file` or
/// `grep` must run rather than be refused as an unknown tool.
pub fn accepted_names(bash_only: bool) -> &'static [&'static str] {
    accepted_names_for(bash_only, true)
}

/// Built-in tool names accepted by the dispatcher for the given action space
/// and shell capability. When `shell_enabled` is `false`, `bash` is refused.
pub fn accepted_names_for(bash_only: bool, shell_enabled: bool) -> &'static [&'static str] {
    match (bash_only, shell_enabled) {
        (true, true) => BASH_ACCEPTED,
        (true, false) => BASH_NO_SHELL_ACCEPTED,
        (false, true) => TOOLS_ACTION_SPACE,
        (false, false) => FILES_ONLY_ACTION_SPACE,
    }
}

/// Every built-in name the dispatcher accepts, including `jobs` when the run
/// has session jobs. `jobs` is never accepted without a job host.
pub fn accepted_names_with_jobs(bash_only: bool, has_jobs: bool) -> Vec<&'static str> {
    accepted_names_with_jobs_for(bash_only, true, has_jobs)
}

/// Every built-in name accepted for the given action space, shell capability,
/// and session job availability.
pub fn accepted_names_with_jobs_for(
    bash_only: bool,
    shell_enabled: bool,
    has_jobs: bool,
) -> Vec<&'static str> {
    let mut names = accepted_names_for(bash_only, shell_enabled).to_vec();
    if shell_enabled && has_jobs {
        names.push(JOBS);
    }
    names
}

/// Whether a built-in tool only reads. Read-only calls may run in parallel;
/// everything else runs serially. Embedder tools are never read-only here, so
/// they are always serial.
pub fn is_builtin_read_only(name: &str) -> bool {
    matches!(name, READ_FILE | GLOB | GREP)
}

/// Head and tail sizes kept inline when offloading a long tool output.
const OFFLOAD_HEAD_CHARS: usize = 4_000;
const OFFLOAD_TAIL_CHARS: usize = 4_000;

/// Sanitizes a tool call id into a safe single filename component.
pub(crate) fn sanitize_handle_id(call_id: &str) -> String {
    let mut out: String = call_id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .take(80)
        .collect();
    if out.is_empty() {
        out.push_str("output");
    }
    out
}

const UNTRUSTED_OPEN_PREFIX: &str = "<untrusted_tool_result";
const UNTRUSTED_CLOSE_TAG: &str = "</untrusted_tool_result>";

/// Splits a single outer `<untrusted_tool_result ...>...</untrusted_tool_result>`
/// wrapper into `(open_prefix, inner, close_suffix)` so structured JSON inside
/// fenced MCP/Code Mode tool results can still be compacted and shrunk in place
/// while preserving the exact security fence.
fn peel_untrusted_fence(s: &str) -> (&str, &str, &str) {
    if !s.starts_with(UNTRUSTED_OPEN_PREFIX) || !s.ends_with(UNTRUSTED_CLOSE_TAG) {
        return ("", s, "");
    }
    let Some(open_end) = s.find('>') else {
        return ("", s, "");
    };
    let close_start = s.len() - UNTRUSTED_CLOSE_TAG.len();
    if open_end >= close_start {
        return ("", s, "");
    }
    let body = &s[open_end + 1..close_start];
    if body.contains(UNTRUSTED_CLOSE_TAG) {
        return ("", s, "");
    }
    let (open_prefix, rest) = if let Some(after_nl) = body.strip_prefix('\n') {
        (&s[..open_end + 2], after_nl)
    } else {
        (&s[..open_end + 1], body)
    };
    let (inner, close_suffix) = if let Some(before_nl) = rest.strip_suffix('\n') {
        (before_nl, &s[close_start - 1..])
    } else {
        (rest, &s[close_start..])
    };
    (open_prefix, inner, close_suffix)
}

/// Bounds a tool result for the transcript. When `offload_dir` is `Some` and
/// `text` exceeds [`RESULT_CAP_CHARS`], the full output is written losslessly to
/// `<offload_dir>/<call_id>.txt`.
///
/// Structured JSON objects and arrays (including payloads wrapped in a single
/// `<untrusted_tool_result ...>...</untrusted_tool_result>` fence) are compacted
/// first (fitting losslessly when pretty-printing alone pushed them over the
/// cap) and otherwise shrunk structurally in place via
/// [`crate::json_truncate::shrink_json_value`] so the inline observation remains
/// valid JSON of the same shape plus the offload handle. Unstructured text keeps
/// head + tail plus the file handle.
pub fn cap_result_with_offload(text: &str, call_id: &str, offload_dir: Option<&Path>) -> String {
    let total = text.chars().count();
    if total <= RESULT_CAP_CHARS {
        return text.to_string();
    }
    let saved_path = offload_dir.and_then(|dir| {
        let full_path = dir.join(format!("{}.txt", sanitize_handle_id(call_id)));
        std::fs::create_dir_all(dir)
            .and_then(|_| std::fs::write(&full_path, text))
            .ok()
            .map(|_| full_path)
    });

    let trimmed = text.trim();
    let (open_fence, inner_raw, close_fence) = peel_untrusted_fence(trimmed);
    let inner = inner_raw.trim();
    if (inner.starts_with('{') || inner.starts_with('['))
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(inner)
        && (val.is_object() || val.is_array())
    {
        let fence_chars = open_fence.chars().count() + close_fence.chars().count();
        if let Ok(compact) = serde_json::to_string(&val)
            && compact.chars().count() + fence_chars <= RESULT_CAP_CHARS
        {
            // Removing pretty-print whitespace alone fit losslessly under the cap.
            return format!("{open_fence}{compact}{close_fence}");
        }
        let prior_truncated = text.contains(crate::remote::REMOTE_TRUNCATION_MARKER)
            || text.contains("[output truncated by the remote workspace]");
        let saved_label = if prior_truncated {
            "captured output (earlier bytes were dropped upstream)"
        } else {
            "full output"
        };
        let note = match &saved_path {
            Some(path) => format!(
                "{saved_label} ({} bytes) saved to {}; use read_file with path, offset and limit to inspect omitted entries",
                text.len(),
                path.display()
            ),
            None => format!("{saved_label} not saved"),
        };
        let footer = format!(
            "\n\n[... JSON structurally truncated from {} bytes; {note} ...]",
            text.len()
        );
        let budget = RESULT_CAP_CHARS
            .saturating_sub(fence_chars + footer.chars().count())
            .max(2);
        let (shrunk_json, _) = crate::json_truncate::shrink_json_value(val, budget);
        return format!("{open_fence}{shrunk_json}{footer}{close_fence}");
    }

    let head_end = text
        .char_indices()
        .nth(OFFLOAD_HEAD_CHARS)
        .map_or(text.len(), |(i, _)| i);
    let tail_skip = total.saturating_sub(OFFLOAD_TAIL_CHARS);
    let tail_start = text
        .char_indices()
        .nth(tail_skip)
        .map_or(text.len(), |(i, _)| i);
    let elided = total.saturating_sub(OFFLOAD_HEAD_CHARS + OFFLOAD_TAIL_CHARS);
    let lines = text.lines().count();
    let head_line = text[..head_end].bytes().filter(|b| *b == b'\n').count() + 1;
    let tail_line = text[..tail_start].bytes().filter(|b| *b == b'\n').count() + 1;
    let prior_truncated = text.contains(crate::remote::REMOTE_TRUNCATION_MARKER)
        || text.contains("[output truncated by the remote workspace]");
    let saved_label = if prior_truncated {
        "captured output (earlier bytes were dropped upstream)"
    } else {
        "full output"
    };
    let note = match saved_path {
        Some(path) => format!(
            "{saved_label} ({} bytes, {lines} lines) saved to {}; preview reaches line {head_line} and resumes at line {tail_line}; use read_file with path, offset and limit to page it, and column to continue a split line",
            text.len(),
            path.display()
        ),
        None => format!("{saved_label} not saved"),
    };
    format!(
        "{}\n\n[... {elided} chars elided; {note} ...]\n\n{}",
        &text[..head_end],
        &text[tail_start..]
    )
}

/// Truncates `text` to at most `RESULT_CAP_CHARS` characters and appends a note
/// stating how much was dropped. Text within the cap is returned unchanged.
pub fn cap_result(text: &str) -> String {
    let total = text.chars().count();
    if total <= RESULT_CAP_CHARS {
        return text.to_string();
    }
    let kept: String = text.chars().take(RESULT_CAP_CHARS).collect();
    format!("{kept}\n[output truncated: showing {RESULT_CAP_CHARS} of {total} characters]")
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
        self.hashes
            .insert(path.to_path_buf(), hash_content(content));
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

    /// Snapshot the recorded file hashes for durable session persistence.
    pub fn export_hashes(&self) -> BTreeMap<String, u64> {
        self.hashes
            .iter()
            .map(|(path, hash)| (path.to_string_lossy().into_owned(), *hash))
            .collect()
    }

    /// Restore previously recorded file hashes from a resumed session.
    pub fn import_hashes(&mut self, entries: &BTreeMap<String, u64>) {
        for (path, hash) in entries {
            self.hashes.insert(PathBuf::from(path), *hash);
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

/// The read-only checker command for a file, as `(command, leading args)`. The
/// file path is appended after the args. Only a command the host lists is run.
fn checker_for(path: &Path) -> Option<(&'static str, &'static [&'static str])> {
    match path.extension()?.to_str()? {
        "sh" | "bash" => Some(("bash", &["-n"])),
        "json" => Some(("jq", &["empty"])),
        _ => None,
    }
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

/// An extra preopened root (e.g. `/skills`, `/memory/main`, `/mnt/annas`)
/// accessible to the file tools alongside the primary workspace root.
#[derive(Debug, Clone)]
pub struct ExtraRoot {
    pub root: PathBuf,
    pub writable: bool,
}

/// File tools over one workspace root (plus optional alias & extra mounted
/// roots). Every path is resolved inside its owning root, and every read is
/// recorded so that later writes can be checked.
#[derive(Debug)]
pub struct Workspace {
    root: PathBuf,
    root_writable: bool,
    alias_root: Option<PathBuf>,
    extra_roots: Vec<ExtraRoot>,
    ledger: ReadLedger,
    seen_agents_md: std::collections::HashSet<PathBuf>,
    /// The remote workspace the primary root maps to, when the run has one.
    remote: Option<crate::remote::RemoteHandle>,
    /// Tool call the next remote operations serve.
    call_id: String,
    /// Scoped `AGENTS.md` candidates known to be absent remotely, so each
    /// read does not ask again. Not persisted: a later turn asks once more.
    remote_absent: std::collections::HashSet<PathBuf>,
}

/// Maximum raw byte size `read_file` will load for an image file (20 MiB).
pub const MAX_IMAGE_FILE_BYTES: usize = 20 * 1024 * 1024;
/// Maximum bytes read from any single scoped `AGENTS.md` file (512 KiB).
pub const MAX_SCOPED_AGENTS_MD_BYTES: usize = 512 * 1024;

fn image_extension(path: &Path) -> Option<&'static str> {
    let ext = path.extension()?.to_str()?;
    match ext.to_ascii_lowercase().as_str() {
        "png" => Some("png"),
        "jpg" => Some("jpg"),
        "jpeg" => Some("jpeg"),
        "gif" => Some("gif"),
        "webp" => Some("webp"),
        _ => None,
    }
}

/// Sniffs magic-byte image headers so a mislabeled file never poisons model
/// history as an invalid image block.
fn sniff_image_mime(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(&[0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]) {
        Some("image/png")
    } else if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
        Some("image/jpeg")
    } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        Some("image/gif")
    } else if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        Some("image/webp")
    } else {
        None
    }
}

/// Reads at most `max_bytes` from `path` as UTF-8, refusing symlinks and
/// non-regular files. Returns `(text, truncated)` where `truncated` is `true`
/// if the file exceeded `max_bytes` (trimmed cleanly to a UTF-8 char boundary).
fn read_capped_utf8(path: &Path, max_bytes: usize) -> Option<(String, bool)> {
    use std::io::Read as _;

    let meta = std::fs::symlink_metadata(path).ok()?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return None;
    }
    let file = std::fs::File::open(path).ok()?;
    let mut buf = Vec::new();
    file.take(max_bytes.saturating_add(1) as u64)
        .read_to_end(&mut buf)
        .ok()?;
    let truncated = buf.len() > max_bytes;
    if truncated {
        buf.truncate(max_bytes);
        if let Err(err) = std::str::from_utf8(&buf) {
            if err.error_len().is_none() {
                buf.truncate(err.valid_up_to());
            } else {
                return None;
            }
        }
    }
    let text = String::from_utf8(buf).ok()?;
    Some((text, truncated))
}

impl Workspace {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            root_writable: true,
            alias_root: None,
            extra_roots: Vec::new(),
            ledger: ReadLedger::new(),
            seen_agents_md: std::collections::HashSet::new(),
            remote: None,
            call_id: String::new(),
            remote_absent: std::collections::HashSet::new(),
        }
    }

    /// Maps the primary root (and its alias) onto `remote`: every file tool
    /// operation there goes to the host's remote workspace, except under
    /// [`crate::remote::LOCAL_OUTPUTS_DIR`]. Extra roots such as `/skills`
    /// stay local. Writability follows the remote's.
    pub fn with_remote(mut self, remote: std::sync::Arc<dyn crate::remote::RemoteHost>) -> Self {
        self.root_writable = remote.info().writable;
        self.remote = Some(crate::remote::RemoteHandle(remote));
        self
    }

    /// The remote workspace, when the primary root is remote.
    pub fn remote(&self) -> Option<&crate::remote::RemoteHandle> {
        self.remote.as_ref()
    }

    /// Names the tool call subsequent remote operations serve.
    pub fn set_call_id(&mut self, call_id: &str) {
        call_id.clone_into(&mut self.call_id);
    }

    /// The root-relative path of `full` when it lives in the remote workspace.
    fn remote_rel(&self, full: &Path) -> Option<String> {
        self.remote.as_ref()?;
        let rel = full.strip_prefix(&self.root).ok()?;
        if rel.starts_with(crate::remote::LOCAL_OUTPUTS_DIR) {
            return None;
        }
        Some(rel.to_string_lossy().into_owned())
    }

    fn remote_error(op: &str, full: &Path, error: crate::remote::RemoteFsError) -> String {
        use crate::remote::RemoteFsError;
        match error {
            RemoteFsError::NotFound => {
                format!("{op} {}: No such file or directory", full.display())
            }
            RemoteFsError::Conflict => format!(
                "refusing to write {}: it changed on disk since it was read. Read it again.",
                full.display()
            ),
            RemoteFsError::TooLarge(size) => format!(
                "{op} {}: file is {size} bytes, over the {}-byte limit for reading a remote file; page it with bash (sed -n, head, tail)",
                full.display(),
                crate::remote::MAX_REMOTE_READ_BYTES
            ),
            RemoteFsError::Failed(message) => format!("{op} {}: {message}", full.display()),
        }
    }

    /// The file's text, from the remote workspace or the local filesystem.
    fn load_text(&self, full: &Path, op: &str) -> Result<String, String> {
        match self.load_text_if_exists(full, op)? {
            Some(text) => Ok(text),
            None => Err(Self::remote_error(
                op,
                full,
                crate::remote::RemoteFsError::NotFound,
            )),
        }
    }

    /// Like [`Self::load_text`], with `None` for a missing remote file. A
    /// missing local file is an error, as `std::fs::read_to_string` reports it.
    fn load_text_if_exists(&self, full: &Path, op: &str) -> Result<Option<String>, String> {
        let Some(rel) = self.remote_rel(full) else {
            return std::fs::read_to_string(full)
                .map(Some)
                .map_err(|e| format!("{op} {}: {e}", full.display()));
        };
        let remote = self.remote.as_ref().expect("remote_rel implies remote");
        match remote.read(&self.call_id, &rel, crate::remote::MAX_REMOTE_READ_BYTES) {
            Ok(bytes) => String::from_utf8(bytes).map(Some).map_err(|_| {
                format!(
                    "{op} {}: stream did not contain valid UTF-8",
                    full.display()
                )
            }),
            Err(crate::remote::RemoteFsError::NotFound) => Ok(None),
            Err(e) => Err(Self::remote_error(op, full, e)),
        }
    }

    /// Writes a remote file; with `expect`, only over exactly that content.
    fn store_remote(
        &self,
        full: &Path,
        rel: &str,
        content: &str,
        expect: Option<&str>,
        op: &str,
    ) -> Result<(), String> {
        let remote = self.remote.as_ref().expect("remote_rel implies remote");
        remote
            .write(
                &self.call_id,
                rel,
                content.as_bytes(),
                expect.map(str::as_bytes),
            )
            .map_err(|e| Self::remote_error(op, full, e))
    }

    /// A scoped `AGENTS.md` candidate's text, capped like a local read.
    fn read_agents_md(&mut self, candidate: &Path) -> Option<(String, bool)> {
        let Some(rel) = self.remote_rel(candidate) else {
            return read_capped_utf8(candidate, MAX_SCOPED_AGENTS_MD_BYTES);
        };
        if self.remote_absent.contains(candidate) {
            return None;
        }
        let remote = self.remote.as_ref()?;
        match remote.read(&self.call_id, &rel, MAX_SCOPED_AGENTS_MD_BYTES as u64) {
            Ok(bytes) => String::from_utf8(bytes).ok().map(|text| (text, false)),
            Err(_) => {
                self.remote_absent.insert(candidate.to_path_buf());
                None
            }
        }
    }

    /// Sets whether the primary workspace root (and its alias) permits writes.
    pub fn with_writable(mut self, writable: bool) -> Self {
        self.root_writable = writable;
        self
    }

    /// Registers an absolute alias (such as `/workspace`) that maps onto `self.root`.
    pub fn with_alias(mut self, alias: impl Into<PathBuf>) -> Self {
        self.alias_root = Some(Self::normalize_lexical(&alias.into()));
        self
    }

    /// Registers an additional mounted root accessible via absolute paths.
    pub fn with_extra_root(mut self, root: impl Into<PathBuf>, writable: bool) -> Self {
        let normalized = Self::normalize_lexical(&root.into());
        if let Some(existing) = self.extra_roots.iter_mut().find(|r| r.root == normalized) {
            existing.writable = writable;
        } else {
            self.extra_roots.push(ExtraRoot {
                root: normalized,
                writable,
            });
        }
        self
    }

    /// Builds a `/work`-rooted workspace from the guest's WASI preopened
    /// directories (`(guest_path, writable)`).
    ///
    /// - `/work` configures the primary workspace root's writability.
    /// - `/workspace` is registered as the workspace alias onto `/work`.
    /// - Every other absolute preopen (e.g. `/skills`, `/memory/<store>`,
    ///   `/mnt/<name>`, `/data`) is registered as an extra root with its exact
    ///   WASI writability, without probing or hardcoding parent directories.
    /// - Relative `.`, empty paths, bare `/`, and any path containing `..` are
    ///   ignored.
    pub fn from_preopens(preopens: impl IntoIterator<Item = (String, bool)>) -> Self {
        let mut ws = Self::new("/work");
        for (raw_guest, writable) in preopens {
            let trimmed = raw_guest.trim();
            if trimmed.is_empty() || trimmed == "." || trimmed == "./" {
                continue;
            }
            let raw_path = Path::new(trimmed);
            if raw_path
                .components()
                .any(|c| matches!(c, std::path::Component::ParentDir))
            {
                continue;
            }
            let mut normalized = PathBuf::from("/");
            for component in raw_path.components() {
                if let std::path::Component::Normal(part) = component {
                    normalized.push(part);
                }
            }
            if normalized == Path::new("/") {
                continue;
            }
            if normalized == Path::new("/work") {
                ws = ws.with_writable(writable);
            } else if normalized == Path::new("/workspace") {
                ws = ws.with_alias("/workspace");
            } else {
                ws = ws.with_extra_root(normalized, writable);
            }
        }
        ws
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Export read-ledger file hashes for `SessionState` persistence.
    pub fn export_read_ledger(&self) -> BTreeMap<String, u64> {
        self.ledger.export_hashes()
    }

    /// Restore read-ledger file hashes from a resumed `SessionState`.
    pub fn import_read_ledger(&mut self, entries: &BTreeMap<String, u64>) {
        self.ledger.import_hashes(entries);
    }

    /// Export sorted paths of scoped `AGENTS.md` files already shown in this session.
    pub fn export_seen_agents_md(&self) -> Vec<String> {
        let mut paths: Vec<String> = self
            .seen_agents_md
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect();
        paths.sort();
        paths
    }

    /// Restore scoped `AGENTS.md` paths from a resumed `SessionState`.
    pub fn import_seen_agents_md(&mut self, paths: &[String]) {
        for path in paths {
            self.seen_agents_md.insert(PathBuf::from(path));
        }
    }

    /// Clear tracked scoped `AGENTS.md` paths (called after a compaction fold so
    /// directory instructions are re-injected when those directories are read again).
    pub fn clear_seen_agents_md(&mut self) {
        self.seen_agents_md.clear();
    }

    fn normalize_lexical(joined: &Path) -> PathBuf {
        let mut normalized = PathBuf::new();
        for component in joined.components() {
            match component {
                std::path::Component::ParentDir => {
                    normalized.pop();
                }
                std::path::Component::CurDir => {}
                other => normalized.push(other.as_os_str()),
            }
        }
        normalized
    }

    /// Resolves `path` under the primary workspace root, its alias (if set), or
    /// one of the configured extra roots. Returns `(resolved_path, owning_root, writable)`.
    fn resolve_with_root(&self, path: &str) -> Result<(PathBuf, &Path, bool), String> {
        let raw = Path::new(path);
        // Check workspace alias (e.g. `/workspace/foo` -> `/work/foo`).
        if let Some(alias) = &self.alias_root
            && raw.is_absolute()
        {
            let norm_raw = Self::normalize_lexical(raw);
            if let Ok(rel) = norm_raw.strip_prefix(alias) {
                let mapped = if rel.as_os_str().is_empty() {
                    self.root.clone()
                } else {
                    self.root.join(rel)
                };
                self.refuse_symlinks_below(&self.root, &mapped, path)?;
                return Ok((mapped, &self.root, self.root_writable));
            }
        }

        // Check extra mounted roots (e.g. `/memory/main`, `/mnt/annas`, `/skills`).
        // Pick the most specific matching mount when roots are nested.
        if raw.is_absolute() {
            let norm_raw = Self::normalize_lexical(raw);
            if let Some(extra) = self
                .extra_roots
                .iter()
                .filter(|extra| norm_raw.starts_with(&extra.root))
                .max_by_key(|extra| extra.root.components().count())
            {
                self.refuse_symlinks_below(&extra.root, &norm_raw, path)?;
                return Ok((norm_raw, &extra.root, extra.writable));
            }
        }

        let joined = crate::grep::resolve_path(&self.root, Some(path));
        let normalized = Self::normalize_lexical(&joined);
        if !normalized.starts_with(&self.root) {
            return Err(format!("path `{path}` is outside the workspace"));
        }
        self.refuse_symlinks_below(&self.root, &normalized, path)?;
        Ok((normalized, &self.root, self.root_writable))
    }

    /// Resolves `path` under the root (or an allowed alias / extra root).
    pub(crate) fn resolve(&self, path: &str) -> Result<PathBuf, String> {
        self.resolve_with_root(path).map(|(full, _, _)| full)
    }

    fn resolve_writable(&self, path: &str) -> Result<PathBuf, String> {
        let (full, root, writable) = self.resolve_with_root(path)?;
        if !writable {
            return Err(format!(
                "path `{path}` is inside read-only mount `{}`",
                root.display()
            ));
        }
        Ok(full)
    }

    /// Refuses `full` when any component between `base` and `full` is a
    /// symbolic link, including a dangling one.
    fn refuse_symlinks_below(&self, base: &Path, full: &Path, path: &str) -> Result<(), String> {
        // Only the remote side can see its tree; it confines paths itself.
        if self.remote_rel(full).is_some() {
            return Ok(());
        }
        let Ok(rel) = full.strip_prefix(base) else {
            return Ok(());
        };
        let mut current = base.to_path_buf();
        for component in rel.components() {
            current.push(component);
            if let Ok(meta) = std::fs::symlink_metadata(&current)
                && meta.file_type().is_symlink()
            {
                return Err(format!(
                    "path `{path}` goes through a symbolic link, which is not allowed in the workspace"
                ));
            }
        }
        Ok(())
    }

    /// Discovers unseen `AGENTS.md` files in subdirectories between `self.root`
    /// (exclusive) and `full.parent()` (inclusive), returning a concise footer
    /// note once per directory. Skips `candidate == full` so reading an
    /// `AGENTS.md` file directly does not duplicate its contents, and caps each
    /// read at [`MAX_SCOPED_AGENTS_MD_BYTES`].
    fn discover_scoped_agents_md(&mut self, full: &Path) -> Option<String> {
        // A local file under a remote root (offloaded output) has no
        // instructions of its own; its parents are remote.
        if self.remote.is_some() && self.remote_rel(full).is_none() {
            return None;
        }
        let parent = full.parent()?;
        let Ok(rel_dir) = parent.strip_prefix(&self.root) else {
            return None;
        };
        if rel_dir.as_os_str().is_empty() {
            return None;
        }
        let mut current = self.root.clone();
        let mut notes = Vec::new();
        for comp in rel_dir.components() {
            current.push(comp);
            let candidate = current.join("AGENTS.md");
            if candidate == full {
                self.seen_agents_md.insert(candidate);
                continue;
            }
            if self.seen_agents_md.contains(&candidate) {
                continue;
            }
            if let Some((text, truncated)) = self.read_agents_md(&candidate) {
                self.seen_agents_md.insert(candidate.clone());
                let trimmed = text.trim();
                if !trimmed.is_empty() {
                    let display = candidate
                        .strip_prefix(&self.root)
                        .unwrap_or(&candidate)
                        .display();
                    let note = if truncated {
                        format!(
                            "[Scoped instructions from {display}]\n{trimmed}\n[truncated at 512 KiB; read {display} for the rest]"
                        )
                    } else {
                        format!("[Scoped instructions from {display}]\n{trimmed}")
                    };
                    notes.push(note);
                }
            }
        }
        if notes.is_empty() {
            None
        } else {
            Some(notes.join("\n\n"))
        }
    }

    /// Returns the file's text and records its content as read in this run.
    pub fn read_file(&mut self, path: &str) -> Result<String, String> {
        let full = self.resolve(path)?;
        let content = self.load_text(&full, "read_file")?;
        self.ledger.record_read(&full, &content);
        if let Some(scoped) = self.discover_scoped_agents_md(&full) {
            Ok(format!(
                "{content}

{scoped}"
            ))
        } else {
            Ok(content)
        }
    }
    fn read_page(
        &mut self,
        path: &str,
        offset: usize,
        limit: usize,
        column: usize,
    ) -> Result<String, String> {
        use std::fmt::Write as _;
        let full = self.resolve(path)?;
        let content = self.load_text(&full, "read_file")?;
        self.ledger.record_read(&full, &content);
        let total = content.lines().count();
        let start = offset;
        let mut output = String::new();
        let mut chars = 0;
        let mut end = start.saturating_sub(1);
        let mut next = None;
        for (index, line) in content.lines().enumerate().skip(start - 1).take(limit) {
            let prefix = format!("{}: ", index + 1);
            let prefix_chars = prefix.chars().count();
            if chars + prefix_chars + 1 >= OFFLOAD_HEAD_CHARS {
                next = Some((index + 1, 1));
                break;
            }
            output.push_str(&prefix);
            chars += prefix_chars;
            let start_column = if index + 1 == start { column } else { 1 };
            let mut remaining = line.chars().skip(start_column - 1);
            let capacity = OFFLOAD_HEAD_CHARS - chars - 1;
            let mut count = 0;
            for character in remaining.by_ref().take(capacity) {
                output.push(character);
                count += 1;
            }
            chars += count + 1;
            output.push('\n');
            end = index + 1;
            if remaining.next().is_some() {
                next = Some((index + 1, start_column + count));
                break;
            }
        }
        let next = next.or_else(|| (end < total).then_some((end + 1, 1)));
        let _ = write!(output, "[lines {start}-{end} of {total}");
        if let Some((offset, column)) = next {
            let _ = write!(
                output,
                "; continue with read_file offset={offset}, column={column}"
            );
        }
        output.push(']');
        if let Some(scoped) = self.discover_scoped_agents_md(&full) {
            output.push_str("\n\n");
            output.extend(scoped.chars().take(OFFLOAD_TAIL_CHARS));
            if scoped.chars().count() > OFFLOAD_TAIL_CHARS {
                output.push_str(
                    "\n[scoped instructions truncated; read the AGENTS.md file for the rest]",
                );
            }
        }
        Ok(output)
    }

    fn image_result(
        &mut self,
        path: &str,
        full: &Path,
        mime_type: &'static str,
        bytes: &[u8],
        blob_store: Option<&dyn BlobStore>,
    ) -> Result<crate::react::ToolResultData, String> {
        use base64::Engine as _;

        let (summary_mime, summary_bytes, image_block) = if let Some(store) = blob_store {
            let stored = store
                .store_image(mime_type, bytes)
                .map_err(|e| format!("read_file {}: {e}", full.display()))?;
            (
                stored.mime_type.clone(),
                stored.bytes as usize,
                crate::react::ContentBlock::ImageRef {
                    mime_type: stored.mime_type,
                    sha256: stored.sha256,
                    bytes: stored.bytes,
                },
            )
        } else {
            let data_base64 = base64::engine::general_purpose::STANDARD.encode(bytes);
            (
                mime_type.to_owned(),
                bytes.len(),
                crate::react::ContentBlock::Image {
                    mime_type: mime_type.to_owned(),
                    data_base64,
                },
            )
        };
        let summary = format!("[image: {path} ({summary_mime}, {summary_bytes} bytes)]");
        let text = match self.discover_scoped_agents_md(full) {
            Some(scoped) => format!("{summary}\n\n{scoped}"),
            None => summary,
        };
        Ok(crate::react::ToolResultData {
            text: text.clone(),
            blocks: vec![crate::react::ContentBlock::Text(text), image_block],
            is_error: false,
        })
    }

    /// Reads a text or image file, returning a multimodal `ContentBlock::Image`
    /// for magic-byte-verified PNG/JPEG/GIF/WebP files and plain text (recorded
    /// in the read ledger) for UTF-8 files.
    pub fn read_file_rich(&mut self, path: &str) -> Result<crate::react::ToolResultData, String> {
        self.read_file_rich_with_blobs(path, None)
    }

    /// Reads a text or image file, storing image files via `blob_store` (emitting
    /// compact `ContentBlock::ImageRef` blocks) when provided, or falling back to
    /// inline `ContentBlock::Image` when `blob_store` is `None`.
    pub fn read_file_rich_with_blobs(
        &mut self,
        path: &str,
        blob_store: Option<&dyn BlobStore>,
    ) -> Result<crate::react::ToolResultData, String> {
        let full = self.resolve(path)?;
        if let Some(rel) = self.remote_rel(&full) {
            return self.read_remote_rich(path, &full, &rel, blob_store);
        }
        if let Some(ext) = image_extension(&full) {
            if let Ok(meta) = std::fs::metadata(&full)
                && meta.len() > MAX_IMAGE_FILE_BYTES as u64
            {
                return Err(format!(
                    "read_file {}: image is {} bytes, exceeding the {MAX_IMAGE_FILE_BYTES}-byte limit",
                    full.display(),
                    meta.len()
                ));
            }
            let bytes =
                std::fs::read(&full).map_err(|e| format!("read_file {}: {e}", full.display()))?;
            if bytes.len() > MAX_IMAGE_FILE_BYTES {
                return Err(format!(
                    "read_file {}: image is {} bytes, exceeding the {MAX_IMAGE_FILE_BYTES}-byte limit",
                    full.display(),
                    bytes.len()
                ));
            }
            let Some(mime_type) = sniff_image_mime(&bytes) else {
                return Err(format!(
                    "read_file {}: file has .{ext} extension ({} bytes) but its bytes are not a valid PNG, JPEG, GIF, or WebP image",
                    full.display(),
                    bytes.len()
                ));
            };
            return self.image_result(path, &full, mime_type, &bytes, blob_store);
        }

        match std::fs::read_to_string(&full) {
            Ok(content) => {
                self.ledger.record_read(&full, &content);
                let text = match self.discover_scoped_agents_md(&full) {
                    Some(scoped) => format!("{content}\n\n{scoped}"),
                    None => content,
                };
                Ok(crate::react::ToolResultData {
                    text,
                    blocks: Vec::new(),
                    is_error: false,
                })
            }
            Err(e) if e.kind() == std::io::ErrorKind::InvalidData => {
                if let Ok(meta) = std::fs::metadata(&full)
                    && meta.len() <= MAX_IMAGE_FILE_BYTES as u64
                    && let Ok(bytes) = std::fs::read(&full)
                    && bytes.len() <= MAX_IMAGE_FILE_BYTES
                    && let Some(mime_type) = sniff_image_mime(&bytes)
                {
                    return self.image_result(path, &full, mime_type, &bytes, blob_store);
                }
                Err(format!("read_file {}: {e}", full.display()))
            }
            Err(e) => Err(format!("read_file {}: {e}", full.display())),
        }
    }

    /// [`Self::read_file_rich_with_blobs`] for a file in the remote workspace:
    /// the same image detection, limits and messages over fetched bytes.
    fn read_remote_rich(
        &mut self,
        path: &str,
        full: &Path,
        rel: &str,
        blob_store: Option<&dyn BlobStore>,
    ) -> Result<crate::react::ToolResultData, String> {
        let remote = self.remote.clone().expect("remote_rel implies remote");
        let image_ext = image_extension(full);
        let max = if image_ext.is_some() {
            MAX_IMAGE_FILE_BYTES as u64
        } else {
            crate::remote::MAX_REMOTE_READ_BYTES
        };
        let bytes = match remote.read(&self.call_id, rel, max) {
            Ok(bytes) => bytes,
            Err(crate::remote::RemoteFsError::TooLarge(size)) if image_ext.is_some() => {
                return Err(format!(
                    "read_file {}: image is {size} bytes, exceeding the {MAX_IMAGE_FILE_BYTES}-byte limit",
                    full.display()
                ));
            }
            Err(e) => return Err(Self::remote_error("read_file", full, e)),
        };
        if let Some(ext) = image_ext {
            let Some(mime_type) = sniff_image_mime(&bytes) else {
                return Err(format!(
                    "read_file {}: file has .{ext} extension ({} bytes) but its bytes are not a valid PNG, JPEG, GIF, or WebP image",
                    full.display(),
                    bytes.len()
                ));
            };
            return self.image_result(path, full, mime_type, &bytes, blob_store);
        }
        match String::from_utf8(bytes) {
            Ok(content) => {
                self.ledger.record_read(full, &content);
                let text = match self.discover_scoped_agents_md(full) {
                    Some(scoped) => format!("{content}\n\n{scoped}"),
                    None => content,
                };
                Ok(crate::react::ToolResultData {
                    text,
                    blocks: Vec::new(),
                    is_error: false,
                })
            }
            Err(e) => {
                let bytes = e.into_bytes();
                if bytes.len() <= MAX_IMAGE_FILE_BYTES
                    && let Some(mime_type) = sniff_image_mime(&bytes)
                {
                    return self.image_result(path, full, mime_type, &bytes, blob_store);
                }
                Err(format!(
                    "read_file {}: stream did not contain valid UTF-8",
                    full.display()
                ))
            }
        }
    }

    /// Creates or overwrites a file, creating missing parent directories.
    /// Overwriting requires the file to have been read in this run and to be
    /// unchanged since.
    pub fn write_file(&mut self, path: &str, content: &str) -> Result<String, String> {
        let full = self.resolve_writable(path)?;
        if let Some(rel) = self.remote_rel(&full) {
            // The remote write is conditional on what the ledger approved, so
            // a change between this read and the write is refused too.
            let current = self.load_text_if_exists(&full, "write_file")?;
            if let Some(current) = &current {
                self.ledger.check_writable(&full, current)?;
            }
            self.store_remote(&full, &rel, content, current.as_deref(), "write_file")?;
        } else if let Some(parent) = full.parent()
            && !parent.is_dir()
        {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("write_file {}: {e}", full.display()))?;
        }
        if self.remote_rel(&full).is_none() {
            if full.exists() {
                let current = std::fs::read_to_string(&full)
                    .map_err(|e| format!("write_file {}: {e}", full.display()))?;
                self.ledger.check_writable(&full, &current)?;
            }
            std::fs::write(&full, content)
                .map_err(|e| format!("write_file {}: {e}", full.display()))?;
        }
        self.ledger.record_read(&full, content);
        let msg = format!("wrote {} bytes to {path}", content.len());
        if let Some(scoped) = self.discover_scoped_agents_md(&full) {
            Ok(format!(
                "{msg}

{scoped}"
            ))
        } else {
            Ok(msg)
        }
    }

    /// Replaces the single exact occurrence of `old` with `new`. The file must
    /// have been read in this run and be unchanged since. Returns the edit's
    /// observation without any checker output; the caller appends that.
    pub fn edit_file(&mut self, path: &str, old: &str, new: &str) -> Result<String, String> {
        let full = self.resolve_writable(path)?;
        let current = self.load_text(&full, "edit_file")?;
        self.ledger.check_writable(&full, &current)?;
        let updated = apply_exact_edit(&current, old, new)?;
        match self.remote_rel(&full) {
            Some(rel) => self.store_remote(&full, &rel, &updated, Some(&current), "edit_file")?,
            None => std::fs::write(&full, &updated)
                .map_err(|e| format!("edit_file {}: {e}", full.display()))?,
        }
        self.ledger.record_read(&full, &updated);
        let msg = format!("edited {path}");
        if let Some(scoped) = self.discover_scoped_agents_md(&full) {
            Ok(format!(
                "{msg}

{scoped}"
            ))
        } else {
            Ok(msg)
        }
    }

    /// Lists files under the root whose root-relative path matches `pattern`.
    pub fn glob(&self, pattern: &str) -> Result<String, String> {
        let matcher =
            glob::Pattern::new(pattern).map_err(|e| format!("glob: invalid pattern: {e}"))?;
        if let Some(remote) = &self.remote {
            // The remote may over-approximate; the match and order are ours.
            let mut hits: Vec<String> = remote
                .glob(&self.call_id, pattern)
                .map_err(|e| format!("glob: {e}"))?
                .into_iter()
                .filter(|rel| !rel.is_empty() && matcher.matches(rel))
                .collect();
            hits.sort();
            hits.dedup();
            return Ok(hits.join("\n"));
        }
        let mut hits = Vec::new();
        let mut dirs = vec![self.root.clone()];
        while let Some(dir) = dirs.pop() {
            let Ok(entries) = std::fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries.flatten() {
                let Ok(file_type) = entry.file_type() else {
                    continue;
                };
                if file_type.is_symlink() {
                    continue;
                }
                let path = entry.path();
                if file_type.is_dir() {
                    dirs.push(path);
                } else if let Ok(rel) = path.strip_prefix(&self.root) {
                    let rel = rel.to_string_lossy().into_owned();
                    if matcher.matches(&rel) {
                        hits.push(rel);
                    }
                }
            }
        }
        hits.sort();
        Ok(hits.join("\n"))
    }

    /// In-process grep over the workspace, as in `grep::grep_in_process`.
    pub fn grep(&self, pattern: &str, path: Option<&str>) -> Result<String, String> {
        let target = self.resolve(path.unwrap_or("."))?;
        if let Some(rel) = self.remote_rel(&target) {
            return self.grep_remote(pattern, &rel);
        }
        crate::grep::grep_in_process(pattern, &target, &self.root, true)
    }

    /// Remote grep in the in-process format: `path:line:text`, root-relative
    /// paths, and the same cap note.
    fn grep_remote(&self, pattern: &str, rel: &str) -> Result<String, String> {
        use crate::grep::MAX_GREP_MATCHES;
        regex::Regex::new(pattern)
            .map_err(|e| format!("invalid regex pattern '{pattern}': {e}"))?;
        let remote = self.remote.as_ref().expect("remote_rel implies remote");
        let matches = remote.grep(&self.call_id, pattern, rel, MAX_GREP_MATCHES)?;
        let mut output = String::new();
        for m in matches.iter().take(MAX_GREP_MATCHES) {
            output.push_str(&format!("{}:{}:{}\n", m.path, m.line, m.text));
        }
        if matches.len() >= MAX_GREP_MATCHES {
            output.push_str(&format!(
                "[grep stopped: showing first {MAX_GREP_MATCHES} matches]\n"
            ));
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_only_reads_and_searches_are_read_only() {
        assert!(is_builtin_read_only(READ_FILE));
        assert!(is_builtin_read_only(GLOB));
        assert!(is_builtin_read_only(GREP));
        assert!(!is_builtin_read_only(BASH));
        assert!(!is_builtin_read_only(WRITE_FILE));
        assert!(!is_builtin_read_only(EDIT_FILE));
        assert!(!is_builtin_read_only("embedder_tool"));
    }

    #[test]
    fn test_advertised_names_add_task_only_above_zero_depth() {
        assert_eq!(
            advertised_names(false, 0),
            builtin_names(false).to_vec(),
            "depth 0 hides the task tool"
        );
        let with_task = advertised_names(false, 2);
        assert_eq!(with_task.len(), builtin_names(false).len() + 1);
        assert!(with_task.contains(&crate::task::TASK));
        let bash_with_task = advertised_names(true, 2);
        assert!(
            bash_with_task.contains(&crate::task::TASK),
            "subagents work in every action space"
        );
    }

    #[test]
    fn test_bash_only_action_space_hides_file_tools() {
        assert_eq!(builtin_names(true), &["bash"]);
        assert_eq!(
            builtin_names(false),
            &[
                "bash",
                "read_file",
                "write_file",
                "edit_file",
                "glob",
                "grep"
            ],
        );
    }

    fn workspace_with(files: &[(&str, &str)]) -> (tempfile::TempDir, Workspace) {
        let dir = tempfile::tempdir().unwrap();
        for (name, content) in files {
            let path = dir.path().join(name);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, content).unwrap();
        }
        let ws = Workspace::new(dir.path());
        (dir, ws)
    }

    #[test]
    fn test_edit_after_read_applies_and_changes_disk() {
        let (dir, mut ws) = workspace_with(&[("src.sh", "greet() { echo hi; }\n")]);
        ws.read_file("src.sh").unwrap();
        ws.edit_file("src.sh", "echo hi", "echo hello").unwrap();
        let on_disk = std::fs::read_to_string(dir.path().join("src.sh")).unwrap();
        assert_eq!(on_disk, "greet() { echo hello; }\n");
    }

    #[test]
    fn test_edit_without_read_is_refused_and_leaves_file_untouched() {
        let (dir, mut ws) = workspace_with(&[("a.txt", "original")]);
        let err = ws.edit_file("a.txt", "original", "changed").unwrap_err();
        assert!(err.contains("not read in this run"));
        assert_eq!(
            std::fs::read_to_string(dir.path().join("a.txt")).unwrap(),
            "original"
        );
    }

    #[test]
    fn test_edit_refused_when_file_changed_after_read() {
        let (dir, mut ws) = workspace_with(&[("a.txt", "one")]);
        ws.read_file("a.txt").unwrap();
        std::fs::write(dir.path().join("a.txt"), "two").unwrap();
        let err = ws.edit_file("a.txt", "two", "three").unwrap_err();
        assert!(err.contains("changed on disk"));
    }

    #[test]
    fn test_write_creates_new_file_without_prior_read() {
        let (dir, mut ws) = workspace_with(&[]);
        ws.write_file("new.txt", "fresh").unwrap();
        assert_eq!(
            std::fs::read_to_string(dir.path().join("new.txt")).unwrap(),
            "fresh"
        );
    }

    #[test]
    fn test_write_over_existing_unread_file_is_refused() {
        let (_dir, mut ws) = workspace_with(&[("a.txt", "keep")]);
        let err = ws.write_file("a.txt", "clobber").unwrap_err();
        assert!(err.contains("not read in this run"));
    }

    #[test]
    fn test_glob_matches_root_relative_paths_recursively() {
        let (_dir, ws) = workspace_with(&[("a.rs", ""), ("sub/b.rs", ""), ("c.txt", "")]);
        let hits = ws.glob("**/*.rs").unwrap();
        assert_eq!(hits, "a.rs\nsub/b.rs");
    }

    #[test]
    fn test_grep_finds_matches_under_root() {
        let (_dir, ws) = workspace_with(&[("a.txt", "needle here\nnothing\n")]);
        let out = ws.grep("needle", None).unwrap();
        assert!(out.contains("a.txt:1:needle here"));
    }

    #[test]
    fn test_paths_are_confined_under_root() {
        let (_dir, ws) = workspace_with(&[]);
        assert_eq!(ws.resolve("/work/x.txt").unwrap(), ws.root().join("x.txt"));
        assert_eq!(
            ws.resolve("sub/y.txt").unwrap(),
            ws.root().join("sub/y.txt")
        );
    }

    #[test]
    fn test_paths_outside_root_are_refused() {
        let (_dir, mut ws) = workspace_with(&[]);
        assert!(ws.resolve("/etc/passwd").is_err());
        assert!(ws.resolve("../escape.txt").is_err());
        assert!(
            ws.read_file("/etc/passwd")
                .unwrap_err()
                .contains("outside the workspace")
        );
    }

    #[cfg(unix)]
    fn outside_secret(dir: &Path) -> PathBuf {
        let secret = dir.join("secret.txt");
        std::fs::write(&secret, "outside").unwrap();
        secret
    }

    #[cfg(unix)]
    #[test]
    fn test_read_through_symlinked_directory_is_refused() {
        let outside = tempfile::tempdir().unwrap();
        let secret = outside_secret(outside.path());
        let (dir, mut ws) = workspace_with(&[]);
        std::os::unix::fs::symlink(outside.path(), dir.path().join("dir")).unwrap();
        let err = ws.read_file("dir/secret.txt").unwrap_err();
        assert!(err.contains("symbolic link"), "got: {err}");
        assert!(secret.exists());
    }

    #[cfg(unix)]
    #[test]
    fn test_read_of_symlinked_file_is_refused() {
        let outside = tempfile::tempdir().unwrap();
        let secret = outside_secret(outside.path());
        let (dir, mut ws) = workspace_with(&[]);
        std::os::unix::fs::symlink(&secret, dir.path().join("link.txt")).unwrap();
        let err = ws.read_file("link.txt").unwrap_err();
        assert!(err.contains("symbolic link"), "got: {err}");
    }

    #[test]
    fn test_write_creates_missing_parent_directories() {
        let (dir, mut ws) = workspace_with(&[]);
        ws.write_file("pkg/sub/new.txt", "fresh").unwrap();
        assert_eq!(
            std::fs::read_to_string(dir.path().join("pkg/sub/new.txt")).unwrap(),
            "fresh"
        );
    }

    #[cfg(unix)]
    #[test]
    fn test_write_through_symlinked_file_leaves_target_untouched() {
        let outside = tempfile::tempdir().unwrap();
        let secret = outside_secret(outside.path());
        let (dir, mut ws) = workspace_with(&[]);
        std::os::unix::fs::symlink(&secret, dir.path().join("link.txt")).unwrap();
        let err = ws.write_file("link.txt", "clobbered").unwrap_err();
        assert!(err.contains("symbolic link"), "got: {err}");
        assert_eq!(std::fs::read_to_string(&secret).unwrap(), "outside");
    }

    #[cfg(unix)]
    #[test]
    fn test_write_to_dangling_symlink_is_refused_and_creates_nothing() {
        let outside = tempfile::tempdir().unwrap();
        let target = outside.path().join("created.txt");
        let (dir, mut ws) = workspace_with(&[]);
        std::os::unix::fs::symlink(&target, dir.path().join("dangling.txt")).unwrap();
        let err = ws.write_file("dangling.txt", "x").unwrap_err();
        assert!(err.contains("symbolic link"), "got: {err}");
        assert!(!target.exists(), "write must not follow a dangling link");
    }

    #[cfg(unix)]
    #[test]
    fn test_write_through_symlinked_directory_creates_nothing_outside() {
        let outside = tempfile::tempdir().unwrap();
        let (dir, mut ws) = workspace_with(&[]);
        std::os::unix::fs::symlink(outside.path(), dir.path().join("dir")).unwrap();
        let err = ws.write_file("dir/new.txt", "x").unwrap_err();
        assert!(err.contains("symbolic link"), "got: {err}");
        assert!(!outside.path().join("new.txt").exists());
    }

    #[cfg(unix)]
    #[test]
    fn test_edit_through_symlinked_directory_is_refused() {
        let outside = tempfile::tempdir().unwrap();
        let secret = outside_secret(outside.path());
        let (dir, mut ws) = workspace_with(&[]);
        std::os::unix::fs::symlink(outside.path(), dir.path().join("dir")).unwrap();
        let err = ws
            .edit_file("dir/secret.txt", "outside", "changed")
            .unwrap_err();
        assert!(err.contains("symbolic link"), "got: {err}");
        assert_eq!(std::fs::read_to_string(&secret).unwrap(), "outside");
    }

    #[cfg(unix)]
    #[test]
    fn test_glob_and_grep_do_not_follow_symlinks_out_of_root() {
        let outside = tempfile::tempdir().unwrap();
        outside_secret(outside.path());
        let (dir, ws) = workspace_with(&[("inside.txt", "needle\n")]);
        std::os::unix::fs::symlink(outside.path(), dir.path().join("dir")).unwrap();
        std::os::unix::fs::symlink(
            outside.path().join("secret.txt"),
            dir.path().join("file.txt"),
        )
        .unwrap();
        assert_eq!(ws.glob("**/*").unwrap(), "inside.txt");
        let hits = ws.grep("outside", None).unwrap();
        assert_eq!(hits, "");
    }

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
        assert!(
            ledger
                .check_writable(Path::new("/work/a.txt"), "content")
                .is_ok()
        );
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

/// Compact content-addressed reference returned by [`BlobStore::store_image`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredImageBlob {
    pub mime_type: String,
    pub sha256: String,
    pub bytes: u64,
}

/// Optional host-backed content-addressed image blob store.
///
/// When wired into [`Builtins`], image reads store bytes through the host
/// (allowing native normalization and deduplication on disk) and place only a
/// compact [`crate::react::ContentBlock::ImageRef`] in session history.
pub trait BlobStore: Send + Sync {
    fn store_image(&self, mime_type: &str, data: &[u8]) -> Result<StoredImageBlob, String>;
}

fn parse_bash_timeout(args: &serde_json::Value) -> Result<(std::time::Duration, bool), String> {
    match args.get("timeout") {
        None | Some(serde_json::Value::Null) => Ok((
            std::time::Duration::from_millis(DEFAULT_BASH_TIMEOUT_MS),
            false,
        )),
        Some(value) => {
            let ms = value.as_u64().filter(|n| *n > 0).ok_or_else(|| {
                "bash: `timeout` must be a positive integer (milliseconds)".to_string()
            })?;
            if ms > MAX_BASH_TIMEOUT_MS {
                Ok((std::time::Duration::from_millis(MAX_BASH_TIMEOUT_MS), true))
            } else {
                Ok((std::time::Duration::from_millis(ms), false))
            }
        }
    }
}

fn append_timeout_clamp_note(text: &mut String, clamped: bool, timeout_ms: u64) {
    if clamped {
        if !text.is_empty() && !text.ends_with('\n') {
            text.push('\n');
        }
        text.push_str(&format!(
            "[note: requested timeout was clamped to {timeout_ms}ms]"
        ));
    }
}

fn page_arguments(args: &serde_json::Value) -> Result<(usize, usize, usize), String> {
    let number = |name: &str, default: usize| -> Result<usize, String> {
        match args.get(name) {
            None => Ok(default),
            Some(value) => value
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .filter(|n| *n > 0)
                .ok_or_else(|| format!("read_file: `{name}` must be a positive integer")),
        }
    };
    Ok((
        number("offset", 1)?,
        number("limit", usize::MAX)?,
        number("column", 1)?,
    ))
}

/// Executes the built-in tools: the file tools against one `Workspace` and
/// `bash` against one shell session that keeps its cwd and env across calls.
pub struct Builtins {
    files: Workspace,
    host: std::sync::Arc<dyn crate::bash::CommandHost>,
    jobs: Option<std::sync::Arc<dyn crate::bash::BackgroundJobs>>,
    blobs: Option<std::sync::Arc<dyn BlobStore>>,
    shell: Option<crate::bash::BashSession>,
    runtime: tokio::runtime::Runtime,
    bash_only: bool,
    shell_enabled: bool,
}

impl Builtins {
    /// Dispatcher for the `tools` action space.
    pub fn new(files: Workspace, host: std::sync::Arc<dyn crate::bash::CommandHost>) -> Self {
        Self::with_space(files, host, false)
    }

    /// Dispatcher for the `bash` action space: `bash` is the only tool the model
    /// is offered, and `read_file` and `grep` are translated to shell equivalents.
    pub fn bash_only(files: Workspace, host: std::sync::Arc<dyn crate::bash::CommandHost>) -> Self {
        Self::with_space(files, host, true)
    }

    fn with_space(
        files: Workspace,
        host: std::sync::Arc<dyn crate::bash::CommandHost>,
        bash_only: bool,
    ) -> Self {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("current-thread runtime");
        Self {
            files,
            host,
            jobs: None,
            blobs: None,
            shell: None,
            runtime,
            bash_only,
            shell_enabled: true,
        }
    }

    pub fn is_bash_only(&self) -> bool {
        self.bash_only
    }

    pub fn is_shell_enabled(&self) -> bool {
        self.shell_enabled
    }

    /// Enables or disables shell execution (`bash`, background command jobs,
    /// and host command forwarding for `read_file`/`grep`/checkers).
    pub fn with_shell_enabled(mut self, enabled: bool) -> Self {
        self.shell_enabled = enabled;
        self
    }

    /// Export persisted `ReadLedger` hashes from the underlying workspace.
    pub fn export_read_ledger(&self) -> BTreeMap<String, u64> {
        self.files.export_read_ledger()
    }

    /// Export persisted `AGENTS.md` paths already injected in this session.
    pub fn export_seen_agents_md(&self) -> Vec<String> {
        self.files.export_seen_agents_md()
    }

    /// Restore `ReadLedger` and `seen_agents_md` from a resumed session.
    pub fn restore_session_state(
        &mut self,
        read_ledger: &BTreeMap<String, u64>,
        seen_agents_md: &[String],
    ) {
        self.files.import_read_ledger(read_ledger);
        self.files.import_seen_agents_md(seen_agents_md);
    }

    /// Clear tracked scoped `AGENTS.md` paths so subdirectory instructions
    /// re-inject on subsequent reads after a compaction fold.
    pub fn reset_seen_agents_md(&mut self) {
        self.files.clear_seen_agents_md();
    }

    /// Formats a deterministic note of any active/running session background jobs.
    pub fn active_jobs_note(&self) -> Option<String> {
        if !self.shell_enabled {
            return None;
        }
        let jobs = self.jobs.as_ref()?;
        let list = self.runtime.block_on(jobs.list()).ok()?;
        crate::compaction::format_active_jobs_note(&list)
    }

    /// Whole-script jobs. Absent means `run_in_background` is refused.
    pub fn with_jobs(mut self, jobs: std::sync::Arc<dyn crate::bash::BackgroundJobs>) -> Self {
        self.jobs = Some(jobs);
        self
    }

    /// Content-addressed image blob store. Absent falls back to inline base64.
    pub fn with_blob_store(mut self, blobs: std::sync::Arc<dyn BlobStore>) -> Self {
        self.blobs = Some(blobs);
        self
    }

    /// Whether `name` is a built-in tool this dispatcher runs.
    pub fn handles(&self, name: &str) -> bool {
        if name == JOBS {
            return self.shell_enabled && self.jobs.is_some();
        }
        accepted_names_for(self.bash_only, self.shell_enabled).contains(&name)
    }

    /// Invoke without a tool-call id (unit tests, embedder shims). Launches
    /// record an empty origin and are refused where an origin is required.
    pub fn invoke(&mut self, name: &str, args_json: &str) -> Result<String, String> {
        self.invoke_as("", name, args_json)
    }

    /// Runs built-in `name` with JSON `args_json`, returning multimodal content
    /// blocks when supported (e.g. `read_file` on image files).
    pub fn invoke_rich(
        &mut self,
        tool_call_id: &str,
        name: &str,
        args_json: &str,
    ) -> crate::react::ToolResultData {
        self.files.set_call_id(tool_call_id);
        if name == READ_FILE
            && self.handles(name)
            && (self.files.remote().is_some()
                || !(self.shell_enabled
                    && self.bash_only
                    && self.host.commands().iter().any(|c| c == CAT)))
        {
            let args: serde_json::Value = match serde_json::from_str(args_json) {
                Ok(v) => v,
                Err(e) => {
                    return crate::react::ToolResultData {
                        text: format!("{name}: arguments are not valid JSON: {e}"),
                        blocks: Vec::new(),
                        is_error: true,
                    };
                }
            };
            let Some(path) = args.get("path").and_then(serde_json::Value::as_str) else {
                return crate::react::ToolResultData {
                    text: format!("{name}: missing string argument `path`"),
                    blocks: Vec::new(),
                    is_error: true,
                };
            };
            if args.get("offset").is_some()
                || args.get("limit").is_some()
                || args.get("column").is_some()
            {
                return match page_arguments(&args).and_then(|(offset, limit, column)| {
                    self.files.read_page(path, offset, limit, column)
                }) {
                    Ok(text) => crate::react::ToolResultData {
                        text,
                        blocks: Vec::new(),
                        is_error: false,
                    },
                    Err(text) => crate::react::ToolResultData {
                        text,
                        blocks: Vec::new(),
                        is_error: true,
                    },
                };
            }
            return match self
                .files
                .read_file_rich_with_blobs(path, self.blobs.as_deref())
            {
                Ok(data) => data,
                Err(text) => crate::react::ToolResultData {
                    text,
                    blocks: Vec::new(),
                    is_error: true,
                },
            };
        }
        match self.invoke_as(tool_call_id, name, args_json) {
            Ok(text) => crate::react::ToolResultData {
                text,
                blocks: Vec::new(),
                is_error: false,
            },
            Err(text) => crate::react::ToolResultData {
                text,
                blocks: Vec::new(),
                is_error: true,
            },
        }
    }

    /// Runs built-in `name` with JSON `args_json`, launched by tool call
    /// `tool_call_id`. The `Ok` text is the observation; `Err` is an error
    /// observation the caller reports to the model.
    pub fn invoke_as(
        &mut self,
        tool_call_id: &str,
        name: &str,
        args_json: &str,
    ) -> Result<String, String> {
        if !self.handles(name) {
            return Err(format!("{name}: not a built-in tool in this action space"));
        }
        self.files.set_call_id(tool_call_id);
        let remote = self.files.remote().is_some();
        let args: serde_json::Value = serde_json::from_str(args_json)
            .map_err(|e| format!("{name}: arguments are not valid JSON: {e}"))?;
        let arg = |key: &str| -> Result<String, String> {
            args.get(key)
                .and_then(serde_json::Value::as_str)
                .map(str::to_string)
                .ok_or_else(|| format!("{name}: missing string argument `{key}`"))
        };
        match name {
            JOBS => self.run_jobs_call(&args),
            BASH => self.run_bash_call(&args, tool_call_id),
            READ_FILE => {
                let path = arg("path")?;
                if args.get("offset").is_some()
                    || args.get("limit").is_some()
                    || args.get("column").is_some()
                {
                    let (offset, limit, column) = page_arguments(&args)?;
                    return self.files.read_page(&path, offset, limit, column);
                }
                if !remote
                    && self.shell_enabled
                    && self.bash_only
                    && self.host.commands().iter().any(|c| c == CAT)
                {
                    self.run_cat(&path)
                } else {
                    self.files.read_file(&path)
                }
            }
            WRITE_FILE => self.files.write_file(&arg("path")?, &arg("content")?),
            EDIT_FILE => {
                let path = arg("path")?;
                let observation = self.files.edit_file(&path, &arg("old")?, &arg("new")?)?;
                match self.run_checker(&path) {
                    Some(output) => Ok(format!("{observation}\n{output}")),
                    None => Ok(observation),
                }
            }
            GLOB => self.files.glob(&arg("pattern")?),
            GREP => {
                let path = args.get("path").and_then(serde_json::Value::as_str);
                let pattern = arg("pattern")?;
                if !remote && self.shell_enabled && self.host.commands().iter().any(|c| c == RG) {
                    self.run_rg(&pattern, path)
                } else {
                    self.files.grep(&pattern, path)
                }
            }
            other => Err(format!("{other}: not a built-in tool")),
        }
    }

    /// Runs the read-only checker for `path`'s type when the host lists its
    /// command, and returns its output whatever the exit status: a failing lint
    /// is exactly what the model needs to see. Spawn failures are reported too.
    fn run_checker(&self, path: &str) -> Option<String> {
        if !self.shell_enabled {
            return None;
        }
        let (command, leading) = checker_for(Path::new(path))?;
        if let Some(remote) = self.files.remote() {
            return self.run_remote_checker(remote, command, leading, path);
        }
        if !self.host.commands().iter().any(|c| c == command) {
            return None;
        }
        let absolute = self.files.resolve(path).ok()?;
        let mut args: Vec<String> = leading.iter().map(|a| a.to_string()).collect();
        args.push(absolute.to_string_lossy().into_owned());
        let root = self.files.root().to_string_lossy().into_owned();
        match self
            .runtime
            .block_on(self.host.spawn(command, args, Vec::new(), root, Vec::new()))
        {
            Ok(out) => {
                let text = format!(
                    "{}{}",
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr)
                );
                Some(text)
            }
            Err(e) => Some(format!("checker {command} failed to run: {e}")),
        }
    }

    /// The post-edit checker, run natively in the remote workspace. `bash` is
    /// always there; any other checker only when the remote lists it.
    fn run_remote_checker(
        &self,
        remote: &crate::remote::RemoteHandle,
        command: &str,
        leading: &[&str],
        path: &str,
    ) -> Option<String> {
        if command != "bash" && !remote.info().commands.iter().any(|c| c == command) {
            return None;
        }
        let full = self.files.resolve(path).ok()?;
        let rel = full.strip_prefix(self.files.root()).ok()?;
        let mut script = String::from(command);
        for arg in leading {
            script.push(' ');
            script.push_str(arg);
        }
        script.push(' ');
        script.push_str(&crate::remote::shell_quote(&rel.to_string_lossy()));
        let req = crate::remote::RemoteExec {
            command: script,
            ..Default::default()
        };
        Some(match remote.exec(&self.files.call_id, req) {
            Ok(out) => format!(
                "{}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            ),
            Err(e) => format!("checker {command} failed to run: {e}"),
        })
    }

    /// `bash` in a remote workspace: the whole script runs natively, as a
    /// fresh process at the workspace root.
    fn run_remote_bash(&self, command: &str, timeout_ms: Option<u64>) -> Result<String, String> {
        let remote = self.files.remote().expect("caller checked remote");
        let req = crate::remote::RemoteExec {
            command: command.to_string(),
            timeout_ms,
            ..Default::default()
        };
        let out = remote
            .exec(&self.files.call_id, req)
            .map_err(|e| format!("bash: {e}"))?;
        crate::remote::exec_observation(&out)
    }

    /// Runs `cat` through the host on the confined path. Its stdout is the file's
    /// text, so a `read_file` call in the bash space returns what the shell would.
    fn run_cat(&self, path: &str) -> Result<String, String> {
        let root = self.files.root().to_string_lossy().into_owned();
        let target = self.files.resolve(path)?;
        let args = vec![target.to_string_lossy().into_owned()];
        let out =
            self.runtime
                .block_on(self.host.spawn(CAT, args, Vec::new(), root, Vec::new()))?;
        match out.exit_code {
            0 => Ok(String::from_utf8_lossy(&out.stdout).into_owned()),
            code => Err(format!(
                "cat failed with exit code {code}\n{}",
                String::from_utf8_lossy(&out.stderr)
            )),
        }
    }

    /// Runs `rg` through the host. Exit 1 means no match, which is an empty
    /// observation rather than an error; any other failure is reported.
    fn run_rg(&self, pattern: &str, path: Option<&str>) -> Result<String, String> {
        let root = self.files.root().to_string_lossy().into_owned();
        let target = self.files.resolve(path.unwrap_or("."))?;
        let args = vec![
            "--line-number".to_string(),
            "--no-heading".to_string(),
            "--with-filename".to_string(),
            "--".to_string(),
            pattern.to_string(),
            target.to_string_lossy().into_owned(),
        ];
        let out = self
            .runtime
            .block_on(self.host.spawn(RG, args, Vec::new(), root, Vec::new()))?;
        match out.exit_code {
            0 => Ok(String::from_utf8_lossy(&out.stdout).into_owned()),
            1 => Ok(String::new()),
            code => Err(format!(
                "rg failed with exit code {code}\n{}",
                String::from_utf8_lossy(&out.stderr)
            )),
        }
    }

    fn run_bash(
        &mut self,
        command: &str,
        timeout: std::time::Duration,
        clamped: bool,
    ) -> Result<String, String> {
        if !self.shell_enabled {
            return Err("bash: shell execution is disabled for this run".to_string());
        }
        if self.shell.is_none() {
            let root = self.files.root().to_path_buf();
            let host = self.host.clone();
            let session = self
                .runtime
                .block_on(crate::bash::BashSession::new(host, &root))?;
            self.shell = Some(session);
        }
        let timeout_ms = timeout.as_millis().min(u64::MAX as u128) as u64;
        let shell = self.shell.as_mut().expect("shell initialized above");
        let out = match self
            .runtime
            .block_on(shell.run_with_timeout(command, timeout))
        {
            Ok(out) => out,
            Err(mut err) => {
                append_timeout_clamp_note(&mut err, clamped, timeout_ms);
                return Err(err);
            }
        };
        let mut text = format!("{}{}", out.stdout, out.stderr);
        append_timeout_clamp_note(&mut text, clamped, timeout_ms);
        if out.exit_code == 0 {
            Ok(text)
        } else {
            Err(format!("exit code {}\n{text}", out.exit_code))
        }
    }

    /// Inspect or control retained session jobs. This is how a later reply
    /// reaches a job an earlier reply started: the ids are session-scoped.
    fn run_jobs_call(&mut self, args: &serde_json::Value) -> Result<String, String> {
        let Some(jobs) = self.jobs.clone() else {
            return Err("jobs: session jobs are not supported by this runtime".to_string());
        };
        let action = args
            .get("action")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("list");
        let native_id = args
            .get("job_id")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .to_string();
        let need_id = |action: &str| -> Result<&str, String> {
            if native_id.is_empty() {
                Err(format!("jobs: `{action}` needs a string argument `job_id`"))
            } else {
                Ok(native_id.as_str())
            }
        };
        match action {
            "list" => {
                let snapshots = self.runtime.block_on(jobs.list())?;
                if snapshots.is_empty() {
                    return Ok("no session jobs".to_string());
                }
                Ok(snapshots
                    .iter()
                    .map(crate::bash::render_job)
                    .collect::<Vec<_>>()
                    .join("\n"))
            }
            "status" => {
                let id = need_id(action)?;
                let snapshot = self.runtime.block_on(jobs.snapshot(id))?;
                Ok(crate::bash::render_job(&snapshot))
            }
            "output" => {
                let id = need_id(action)?;
                let cursor = args
                    .get("cursor")
                    .and_then(serde_json::Value::as_u64)
                    .unwrap_or(0);
                let limit = args
                    .get("limit")
                    .and_then(serde_json::Value::as_u64)
                    .unwrap_or(64 * 1024);
                let output = self.runtime.block_on(jobs.output(id, cursor, limit))?;
                Ok(crate::bash::render_job_output(&output))
            }
            "wait" => {
                let id = need_id(action)?;
                let snapshot = self.runtime.block_on(jobs.wait(id))?;
                Ok(crate::bash::render_job(&snapshot))
            }
            "stop" => {
                let id = need_id(action)?;
                let snapshot = self.runtime.block_on(jobs.stop(id))?;
                Ok(crate::bash::render_job(&snapshot))
            }
            other => Err(format!(
                "jobs: unknown action `{other}`: expected list, status, output, wait, or stop"
            )),
        }
    }

    fn run_bash_call(
        &mut self,
        args: &serde_json::Value,
        tool_call_id: &str,
    ) -> Result<String, String> {
        if !self.shell_enabled {
            return Err("bash: shell execution is disabled for this run".to_string());
        }
        let command = args
            .get("command")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| "bash: missing string argument `command`".to_string())?;
        let background = args
            .get("run_in_background")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        let is_remote = self.files.remote().is_some();
        if is_remote && !background {
            let timeout_ms = args.get("timeout").and_then(serde_json::Value::as_u64);
            return self.run_remote_bash(command, timeout_ms);
        }
        if !background {
            let (timeout, clamped) = parse_bash_timeout(args)?;
            return self.run_bash(command, timeout, clamped);
        }
        let Some(jobs) = self.jobs.clone() else {
            return Err("bash: run_in_background is not supported by this runtime".to_string());
        };
        let cwd = if is_remote {
            String::new()
        } else {
            self.shell
                .as_ref()
                .map(|session| session.working_dir())
                .unwrap_or_else(|| self.files.root().to_path_buf())
                .to_string_lossy()
                .into_owned()
        };
        let label = args
            .get("description")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .to_string();
        // A named service: readiness distinct from exit. `name` without a
        // `ready.log` pattern is refused rather than guessed at: the host
        // cannot invent what ready means for an arbitrary command.
        let name = args
            .get("name")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        let ready_log = args
            .get("ready")
            .and_then(|ready| ready.get("log"))
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .to_string();
        let service = if name.is_empty() {
            if !ready_log.is_empty() {
                return Err("bash: `ready.log` needs a service `name`".to_string());
            }
            None
        } else {
            if ready_log.is_empty() {
                return Err(
                    "bash: a named service needs `ready.log`, the stdout pattern that means ready"
                        .to_string(),
                );
            }
            Some(crate::bash::ServiceSpec {
                name: name.clone(),
                ready_log,
            })
        };
        let env = if is_remote {
            Vec::new()
        } else {
            self.shell
                .as_ref()
                .map(|session| session.exported_env())
                .unwrap_or_default()
        };
        let native_id = self
            .runtime
            .block_on(jobs.start(&crate::bash::BackgroundScript {
                script: command.to_string(),
                cwd,
                env,
                tool_call_id: tool_call_id.to_string(),
                label,
                disposition: crate::bash::ScriptDisposition::Background,
                service: service.clone(),
            }))?;
        let Some(service) = service else {
            return Ok(format!("background job {native_id} started"));
        };
        // The launching call returns readiness, not a fake completion: a
        // ready service keeps running under its job id.
        let snapshot = self.runtime.block_on(jobs.wait_ready(&native_id))?;
        if snapshot.ready {
            Ok(format!(
                "service {} ready (job {native_id}, still running)",
                service.name
            ))
        } else {
            Err(format!(
                "service {} exited before readiness: {}",
                service.name,
                crate::bash::render_job(&snapshot)
            ))
        }
    }
}

#[cfg(test)]
mod builtin_dispatch_tests {
    use super::*;
    use crate::bash::{CommandHost, SpawnOutput};
    use std::future::Future;
    use std::pin::Pin;
    use std::sync::Arc;

    struct NoCommands;

    impl CommandHost for NoCommands {
        fn commands(&self) -> Vec<String> {
            Vec::new()
        }

        fn spawn<'a>(
            &'a self,
            _name: &'a str,
            _args: Vec<String>,
            _env: Vec<(String, String)>,
            _cwd: String,
            _stdin: Vec<u8>,
        ) -> Pin<Box<dyn Future<Output = Result<SpawnOutput, String>> + Send + 'a>> {
            Box::pin(async { Ok(SpawnOutput::default()) })
        }
    }

    fn builtins_in(dir: &std::path::Path) -> Builtins {
        Builtins::new(Workspace::new(dir), Arc::new(NoCommands))
    }

    #[test]
    fn test_bash_runs_a_script_in_the_workspace() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("note.txt"), "hi\n").unwrap();
        let mut b = builtins_in(dir.path());
        let out = b.invoke(BASH, r#"{"command":"cat note.txt"}"#).unwrap();
        assert_eq!(out, "hi\n");
    }

    #[test]
    fn test_bash_nonzero_exit_is_an_error_observation_with_status() {
        let dir = tempfile::tempdir().unwrap();
        let mut b = builtins_in(dir.path());
        let err = b.invoke(BASH, r#"{"command":"exit 4"}"#).unwrap_err();
        assert!(err.contains("exit code 4"), "got: {err}");
    }

    #[test]
    fn test_bash_fast_command_works_with_explicit_timeout() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("note.txt"), "hi\n").unwrap();
        let mut b = builtins_in(dir.path());
        let out = b
            .invoke(BASH, r#"{"command":"cat note.txt","timeout":5000}"#)
            .unwrap();
        assert_eq!(out, "hi\n");
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn test_bash_honors_explicit_timeout_and_recovers() {
        let dir = tempfile::tempdir().unwrap();
        let mut b = builtins_in(dir.path());
        let started = std::time::Instant::now();
        let err = b
            .invoke(BASH, r#"{"command":"sleep 10","timeout":150}"#)
            .unwrap_err();
        assert!(
            started.elapsed() < std::time::Duration::from_secs(2),
            "bash timeout hung: {:?}",
            started.elapsed()
        );
        assert!(err.contains("exit code 124"), "got: {err}");
        assert!(err.contains("timed out after 150ms"), "got: {err}");

        let out = b.invoke(BASH, r#"{"command":"echo recovered"}"#).unwrap();
        assert_eq!(out, "recovered\n");
    }

    #[test]
    fn test_bash_applies_default_timeout_clamps_excess_and_validates() {
        let dir = tempfile::tempdir().unwrap();
        let host = FakeHost::listing(&["timeout", "tool"], "done\n", 0);
        let mut b = Builtins::new(Workspace::new(dir.path()), host.clone());

        // Omitted timeout applies DEFAULT_BASH_TIMEOUT_MS (600_000ms) with no clamp note.
        let out = b.invoke(BASH, r#"{"command":"tool"}"#).unwrap();
        assert_eq!(out, "done\n");
        let spawned = host.spawned();
        let args = host.spawned_args();
        assert_eq!(spawned, ["timeout"]);
        let default_ms: u64 = args[0][0]
            .strip_suffix("ms")
            .expect("ms suffix")
            .parse()
            .expect("numeric ms");
        assert!(
            (DEFAULT_BASH_TIMEOUT_MS - 1_000..=DEFAULT_BASH_TIMEOUT_MS).contains(&default_ms),
            "expected default ~{DEFAULT_BASH_TIMEOUT_MS}ms, got {default_ms}ms"
        );
        assert_eq!(args[0][1], "tool");

        // Oversized timeout clamps to MAX_BASH_TIMEOUT_MS and appends a note.
        let clamped = b
            .invoke(BASH, r#"{"command":"tool","timeout":999999999}"#)
            .unwrap();
        assert!(
            clamped.contains("[note: requested timeout was clamped to 600000ms]"),
            "got: {clamped}"
        );
        let args = host.spawned_args();
        let clamped_ms: u64 = args[1][0]
            .strip_suffix("ms")
            .expect("ms suffix")
            .parse()
            .expect("numeric ms");
        assert!(
            (MAX_BASH_TIMEOUT_MS - 1_000..=MAX_BASH_TIMEOUT_MS).contains(&clamped_ms),
            "expected clamped ~{MAX_BASH_TIMEOUT_MS}ms, got {clamped_ms}ms"
        );

        // Non-positive or non-integer timeouts fail fast.
        for bad in [
            r#"{"command":"tool","timeout":0}"#,
            r#"{"command":"tool","timeout":-5}"#,
            r#"{"command":"tool","timeout":"500"}"#,
        ] {
            let err = b.invoke(BASH, bad).unwrap_err();
            assert!(
                err.contains("positive integer"),
                "expected validation error for {bad}, got: {err}"
            );
        }
    }

    #[test]
    fn test_offloaded_output_pages_and_read_guard() {
        let dir = tempfile::tempdir().unwrap();
        let output = (1..=5000)
            .map(|n| format!("line {n}\n"))
            .collect::<String>();
        let offload = dir.path().join("outputs");
        let banner = cap_result_with_offload(&output, "child", Some(&offload));
        assert!(banner.contains("read_file"));
        let mut b = builtins_in(dir.path());
        let page = b
            .invoke(
                READ_FILE,
                r#"{"path":"outputs/child.txt","offset":2500,"limit":1}"#,
            )
            .unwrap();
        assert!(
            page.contains("2500") && page.contains("line 2500"),
            "{page}"
        );
        assert!(!page.contains("line 2499"), "{page}");
        std::fs::write(offload.join("child.txt"), "changed").unwrap();
        assert!(
            b.invoke(
                WRITE_FILE,
                r#"{"path":"outputs/child.txt","content":"bad"}"#
            )
            .is_err()
        );
    }

    #[test]
    fn test_read_page_recovers_long_line_by_column() {
        let dir = tempfile::tempdir().unwrap();
        let text = format!(
            "{}MIDDLE{}",
            "é".repeat(OFFLOAD_HEAD_CHARS),
            "z".repeat(OFFLOAD_HEAD_CHARS)
        );
        std::fs::write(dir.path().join("long.txt"), text).unwrap();
        let mut b = builtins_in(dir.path());
        let first = b
            .invoke(READ_FILE, r#"{"path":"long.txt","offset":1,"limit":1}"#)
            .unwrap();
        assert!(first.chars().count() <= RESULT_CAP_CHARS);
        assert!(first.contains(&format!("column={}", OFFLOAD_HEAD_CHARS - 3)));
        let args = format!(
            r#"{{"path":"long.txt","offset":1,"limit":1,"column":{}}}"#,
            OFFLOAD_HEAD_CHARS - 3
        );
        let second = b.invoke(READ_FILE, &args).unwrap();
        assert!(second.contains("MIDDLE"));
        assert!(second.chars().count() <= RESULT_CAP_CHARS);
    }

    #[test]
    fn test_failed_offload_keeps_tail_and_reports_not_saved() {
        let dir = tempfile::tempdir().unwrap();
        let blocker = dir.path().join("file");
        std::fs::write(&blocker, "x").unwrap();
        let text = format!("start{}end", "x".repeat(RESULT_CAP_CHARS));
        let result = cap_result_with_offload(&text, "id", Some(&blocker));
        assert!(result.contains("not saved"), "{result}");
        assert!(result.ends_with("end"));
    }

    #[test]
    fn test_read_file_routes_to_workspace() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.txt"), "content").unwrap();
        let mut b = builtins_in(dir.path());
        assert_eq!(
            b.invoke(READ_FILE, r#"{"path":"a.txt"}"#).unwrap(),
            "content"
        );
    }

    #[test]
    fn test_edit_file_after_read_routes_through_ledger() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.txt"), "old").unwrap();
        let mut b = builtins_in(dir.path());
        b.invoke(READ_FILE, r#"{"path":"a.txt"}"#).unwrap();
        b.invoke(EDIT_FILE, r#"{"path":"a.txt","old":"old","new":"new"}"#)
            .unwrap();
        assert_eq!(
            std::fs::read_to_string(dir.path().join("a.txt")).unwrap(),
            "new"
        );
    }

    /// A host that lists the given commands and answers every spawn with the same
    /// canned result, recording each spawned name. Output only the real command
    /// could produce is what proves which branch ran.
    struct FakeHost {
        listed: Vec<&'static str>,
        stdout: Vec<u8>,
        exit_code: i32,
        spawned: std::sync::Mutex<Vec<String>>,
        spawned_args: std::sync::Mutex<Vec<Vec<String>>>,
    }

    impl FakeHost {
        fn listing(listed: &[&'static str], stdout: &str, exit_code: i32) -> Arc<Self> {
            Arc::new(Self {
                listed: listed.to_vec(),
                stdout: stdout.as_bytes().to_vec(),
                exit_code,
                spawned: Default::default(),
                spawned_args: Default::default(),
            })
        }

        fn spawned(&self) -> Vec<String> {
            self.spawned.lock().unwrap().clone()
        }

        fn spawned_args(&self) -> Vec<Vec<String>> {
            self.spawned_args.lock().unwrap().clone()
        }
    }

    impl CommandHost for FakeHost {
        fn commands(&self) -> Vec<String> {
            self.listed.iter().map(|c| c.to_string()).collect()
        }

        fn spawn<'a>(
            &'a self,
            name: &'a str,
            args: Vec<String>,
            _env: Vec<(String, String)>,
            _cwd: String,
            _stdin: Vec<u8>,
        ) -> Pin<Box<dyn Future<Output = Result<SpawnOutput, String>> + Send + 'a>> {
            self.spawned.lock().unwrap().push(name.to_string());
            self.spawned_args.lock().unwrap().push(args);
            let out = SpawnOutput {
                stdout: self.stdout.clone(),
                stderr: Vec::new(),
                exit_code: self.exit_code,
            };
            Box::pin(async move { Ok(out) })
        }
    }

    #[test]
    fn test_grep_spawns_rg_when_host_lists_it() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.txt"), "needle here\n").unwrap();
        let host = FakeHost::listing(&["rg"], "a.txt:7:from rg\n", 0);
        let mut b = Builtins::new(Workspace::new(dir.path()), host.clone());
        let out = b.invoke(GREP, r#"{"pattern":"needle"}"#).unwrap();
        assert_eq!(out, "a.txt:7:from rg\n");
        assert_eq!(host.spawned(), ["rg"]);
    }

    #[test]
    fn test_edit_runs_checker_for_file_type_and_appends_its_output() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("run.sh"), "echo hi\n").unwrap();
        let host = FakeHost::listing(&["bash", "jq"], "syntax ok\n", 0);
        let mut b = Builtins::new(Workspace::new(dir.path()), host.clone());
        b.invoke(READ_FILE, r#"{"path":"run.sh"}"#).unwrap();
        let obs = b
            .invoke(EDIT_FILE, r#"{"path":"run.sh","old":"hi","new":"bye"}"#)
            .unwrap();
        assert!(obs.starts_with("edited run.sh"), "got: {obs}");
        assert!(obs.ends_with("syntax ok\n"), "got: {obs}");
        assert_eq!(host.spawned(), ["bash"]);
    }

    #[test]
    fn test_edit_skips_checker_when_host_does_not_list_one() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("notes.txt"), "a\n").unwrap();
        let host = FakeHost::listing(&["bash"], "should not run", 0);
        let mut b = Builtins::new(Workspace::new(dir.path()), host.clone());
        b.invoke(READ_FILE, r#"{"path":"notes.txt"}"#).unwrap();
        let obs = b
            .invoke(EDIT_FILE, r#"{"path":"notes.txt","old":"a","new":"b"}"#)
            .unwrap();
        assert_eq!(obs, "edited notes.txt");
        assert!(host.spawned().is_empty());
    }

    #[test]
    fn test_failing_checker_output_is_still_appended_to_edit() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("run.sh"), "if\n").unwrap();
        let host = FakeHost::listing(&["bash"], "run.sh: line 2: syntax error\n", 2);
        let mut b = Builtins::new(Workspace::new(dir.path()), host);
        b.invoke(READ_FILE, r#"{"path":"run.sh"}"#).unwrap();
        let obs = b
            .invoke(EDIT_FILE, r#"{"path":"run.sh","old":"if","new":"fi"}"#)
            .unwrap();
        assert!(obs.contains("syntax error"), "got: {obs}");
    }

    #[test]
    fn test_grep_runs_in_process_when_host_does_not_list_rg() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.txt"), "needle here\n").unwrap();
        let mut b = builtins_in(dir.path());
        let out = b.invoke(GREP, r#"{"pattern":"needle"}"#).unwrap();
        assert_eq!(out, "a.txt:1:needle here\n");
    }

    #[test]
    fn test_rg_searches_the_resolved_workspace_path_by_default_and_relative() {
        let dir = tempfile::tempdir().unwrap();
        let host = FakeHost::listing(&["rg"], "", 1);
        let mut b = Builtins::new(Workspace::new(dir.path()), host.clone());
        b.invoke(GREP, r#"{"pattern":"x"}"#).unwrap();
        b.invoke(GREP, r#"{"pattern":"x","path":"sub"}"#).unwrap();
        let targets: Vec<String> = host
            .spawned_args()
            .iter()
            .map(|args| args.last().unwrap().clone())
            .collect();
        assert_eq!(
            targets,
            [
                dir.path().to_string_lossy().into_owned(),
                dir.path().join("sub").to_string_lossy().into_owned(),
            ]
        );
    }

    #[test]
    fn test_rg_refuses_a_target_outside_the_workspace_without_spawning() {
        let dir = tempfile::tempdir().unwrap();
        let host = FakeHost::listing(&["rg"], "", 1);
        let mut b = Builtins::new(Workspace::new(dir.path()), host.clone());
        let err = b
            .invoke(GREP, r#"{"pattern":"x","path":"/etc"}"#)
            .unwrap_err();
        assert!(err.contains("outside the workspace"), "got: {err}");
        assert!(host.spawned().is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn test_rg_refuses_a_target_through_a_symlink_without_spawning() {
        let outside = tempfile::tempdir().unwrap();
        let dir = tempfile::tempdir().unwrap();
        std::os::unix::fs::symlink(outside.path(), dir.path().join("dir")).unwrap();
        let host = FakeHost::listing(&["rg"], "", 1);
        let mut b = Builtins::new(Workspace::new(dir.path()), host.clone());
        let err = b
            .invoke(GREP, r#"{"pattern":"x","path":"dir"}"#)
            .unwrap_err();
        assert!(err.contains("symbolic link"), "got: {err}");
        assert!(host.spawned().is_empty());
    }

    #[test]
    fn test_rg_no_match_exit_is_empty_output() {
        let dir = tempfile::tempdir().unwrap();
        let host = FakeHost::listing(&["rg"], "", 1);
        let mut b = Builtins::new(Workspace::new(dir.path()), host);
        assert_eq!(b.invoke(GREP, r#"{"pattern":"absent"}"#).unwrap(), "");
    }

    #[test]
    fn test_rg_error_exit_is_an_error_observation() {
        let dir = tempfile::tempdir().unwrap();
        let host = FakeHost::listing(&["rg"], "", 2);
        let mut b = Builtins::new(Workspace::new(dir.path()), host);
        let err = b.invoke(GREP, r#"{"pattern":"["}"#).unwrap_err();
        assert!(err.contains("rg failed"), "got: {err}");
    }

    #[test]
    fn test_unknown_name_is_not_a_builtin() {
        let dir = tempfile::tempdir().unwrap();
        let b = builtins_in(dir.path());
        assert!(!b.handles("run_tests"));
        assert!(b.handles(BASH));
        assert!(b.handles(GREP));
    }

    #[test]
    fn test_bash_only_space_accepts_file_reads_and_searches_but_not_writes() {
        let dir = tempfile::tempdir().unwrap();
        let b = Builtins::bash_only(Workspace::new(dir.path()), Arc::new(NoCommands));
        assert!(b.handles(BASH));
        assert!(b.handles(READ_FILE));
        assert!(b.handles(GREP));
        assert!(!b.handles(WRITE_FILE));
        assert!(!b.handles(EDIT_FILE));
    }

    #[test]
    fn test_bash_only_space_runs_shell_commands() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.txt"), "content\n").unwrap();
        let mut b = Builtins::bash_only(Workspace::new(dir.path()), Arc::new(NoCommands));
        let out = b.invoke(BASH, r#"{"command":"cat a.txt"}"#).unwrap();
        assert_eq!(out, "content\n");
    }

    #[test]
    fn test_bash_only_read_file_runs_cat_on_the_host_at_the_resolved_path() {
        let dir = tempfile::tempdir().unwrap();
        let host = FakeHost::listing(&["cat"], "content\n", 0);
        let mut b = Builtins::bash_only(Workspace::new(dir.path()), host.clone());
        let out = b.invoke(READ_FILE, r#"{"path":"a.txt"}"#).unwrap();
        assert_eq!(out, "content\n");
        assert_eq!(host.spawned(), ["cat"]);
        assert_eq!(
            host.spawned_args(),
            [vec![
                dir.path().join("a.txt").to_string_lossy().into_owned()
            ]]
        );
    }

    #[test]
    fn test_bash_only_read_file_reports_cat_failure_as_an_error_observation() {
        let dir = tempfile::tempdir().unwrap();
        let host = FakeHost::listing(&["cat"], "", 1);
        let mut b = Builtins::bash_only(Workspace::new(dir.path()), host);
        let err = b.invoke(READ_FILE, r#"{"path":"absent.txt"}"#).unwrap_err();
        assert!(err.contains("cat failed with exit code 1"), "got: {err}");
    }

    #[test]
    fn test_bash_only_read_file_refuses_a_path_outside_the_workspace_without_spawning() {
        let dir = tempfile::tempdir().unwrap();
        let host = FakeHost::listing(&["cat"], "secret", 0);
        let mut b = Builtins::bash_only(Workspace::new(dir.path()), host.clone());
        let err = b
            .invoke(READ_FILE, r#"{"path":"/etc/passwd"}"#)
            .unwrap_err();
        assert!(err.contains("outside the workspace"), "got: {err}");
        assert!(host.spawned().is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn test_bash_only_read_file_refuses_a_symlink_without_spawning() {
        let outside = tempfile::tempdir().unwrap();
        let secret = outside.path().join("secret.txt");
        std::fs::write(&secret, "outside").unwrap();
        let dir = tempfile::tempdir().unwrap();
        std::os::unix::fs::symlink(&secret, dir.path().join("link.txt")).unwrap();
        let host = FakeHost::listing(&["cat"], "outside", 0);
        let mut b = Builtins::bash_only(Workspace::new(dir.path()), host.clone());
        let err = b.invoke(READ_FILE, r#"{"path":"link.txt"}"#).unwrap_err();
        assert!(err.contains("symbolic link"), "got: {err}");
        assert!(host.spawned().is_empty());
    }

    #[test]
    fn test_bash_only_read_file_reads_in_process_when_host_lacks_cat() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.txt"), "content\n").unwrap();
        let mut b = Builtins::bash_only(Workspace::new(dir.path()), Arc::new(NoCommands));
        assert_eq!(
            b.invoke(READ_FILE, r#"{"path":"a.txt"}"#).unwrap(),
            "content\n"
        );
    }

    #[test]
    fn test_bash_only_grep_spawns_rg_when_host_lists_it() {
        let dir = tempfile::tempdir().unwrap();
        let host = FakeHost::listing(&["rg"], "a.txt:7:from rg\n", 0);
        let mut b = Builtins::bash_only(Workspace::new(dir.path()), host.clone());
        let out = b.invoke(GREP, r#"{"pattern":"needle"}"#).unwrap();
        assert_eq!(out, "a.txt:7:from rg\n");
        assert_eq!(host.spawned(), ["rg"]);
    }

    #[test]
    fn test_bash_only_grep_searches_in_process_when_host_lacks_rg() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.txt"), "needle here\n").unwrap();
        let mut b = Builtins::bash_only(Workspace::new(dir.path()), Arc::new(NoCommands));
        assert_eq!(
            b.invoke(GREP, r#"{"pattern":"needle"}"#).unwrap(),
            "a.txt:1:needle here\n"
        );
    }

    #[test]
    fn test_malformed_arguments_are_an_error_observation() {
        let dir = tempfile::tempdir().unwrap();
        let mut b = builtins_in(dir.path());
        let err = b.invoke(READ_FILE, "not json").unwrap_err();
        assert!(err.contains("read_file"), "got: {err}");
    }

    #[test]
    fn test_cap_result_with_offload_keeps_head_tail_and_handle() {
        let dir = tempfile::tempdir().unwrap();
        let offload = dir.path().join("outputs");
        let head_marker = "START_HEADER_LINE\n";
        let tail_marker = "\nFINAL_STACK_TRACE_ERROR";
        let big = format!(
            "{head_marker}{}{tail_marker}",
            "x".repeat(RESULT_CAP_CHARS + 5_000)
        );
        let capped = cap_result_with_offload(&big, "call/123", Some(&offload));
        assert!(capped.chars().count() <= 10_000);
        assert!(capped.starts_with(&big[..4_000]));
        assert!(capped.ends_with(&big[big.len() - 4_000..]));
        assert!(
            capped.contains("call_123.txt"),
            "must include offload path handle"
        );
        assert!(capped.contains("full output"));
        assert_eq!(
            std::fs::read_to_string(offload.join("call_123.txt")).unwrap(),
            big
        );
    }

    #[test]
    fn test_cap_result_with_offload_honest_when_remote_dropped_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let offload = dir.path().join("outputs");
        let big = format!(
            "{}\n[output truncated: 4096 {}]",
            "y".repeat(RESULT_CAP_CHARS + 5_000),
            crate::remote::REMOTE_TRUNCATION_MARKER
        );
        let capped = cap_result_with_offload(&big, "call/remote", Some(&offload));
        assert!(!capped.contains("full output"), "{capped}");
        assert!(
            capped.contains("captured output (earlier bytes were dropped upstream)"),
            "{capped}"
        );
    }

    #[test]
    fn test_cap_result_with_offload_compacts_pretty_json_losslessly() {
        let rows: Vec<serde_json::Value> = (0..200)
            .map(|i| serde_json::json!({"id": i, "ok": true, "ns": "prod"}))
            .collect();
        let pretty = serde_json::to_string_pretty(&rows).unwrap();
        assert!(pretty.chars().count() > RESULT_CAP_CHARS);
        let capped = cap_result_with_offload(&pretty, "pretty-1", None);
        assert!(capped.chars().count() <= RESULT_CAP_CHARS);
        assert!(!capped.contains("TRUNCATED"));
        let parsed: Vec<serde_json::Value> = serde_json::from_str(&capped).unwrap();
        assert_eq!(parsed, rows);
    }

    #[test]
    fn test_cap_result_with_offload_structurally_shrinks_oversized_json_with_handle() {
        let dir = tempfile::tempdir().unwrap();
        let offload = dir.path().join("outputs");
        let payload = serde_json::json!({
            "summary": {"total": 200, "ok": 199, "err": 1},
            "rows": (0..200).map(|i| serde_json::json!({
                "id": i,
                "message": format!("long log line {i} {}", "x".repeat(200))
            })).collect::<Vec<_>>()
        });
        let raw = serde_json::to_string(&payload).unwrap();
        assert!(raw.chars().count() > RESULT_CAP_CHARS);
        let capped = cap_result_with_offload(&raw, "json/42", Some(&offload));
        assert!(capped.chars().count() <= RESULT_CAP_CHARS);
        let (json_part, footer) = capped
            .split_once("\n\n[... JSON structurally truncated")
            .expect("must have structural truncation footer");
        assert!(footer.contains("json_42.txt"), "{footer}");
        let parsed: serde_json::Value =
            serde_json::from_str(json_part).expect("inline JSON must remain valid");
        assert_eq!(parsed["summary"]["total"], 200);
        assert_eq!(parsed["summary"]["err"], 1);
        assert!(
            parsed["rows"]
                .as_array()
                .unwrap()
                .last()
                .unwrap()
                .as_str()
                .unwrap()
                .contains(crate::json_truncate::TRUNCATION_MARKER)
        );
        assert_eq!(
            std::fs::read_to_string(offload.join("json_42.txt")).unwrap(),
            raw
        );
    }

    #[test]
    fn test_cap_result_with_offload_structurally_shrinks_fenced_untrusted_json() {
        let dir = tempfile::tempdir().unwrap();
        let offload = dir.path().join("outputs");
        let payload = serde_json::json!({
            "feed": "recent",
            "cards": (0..220).map(|i| serde_json::json!({
                "key": format!("card-{i}"),
                "body": "y".repeat(180)
            })).collect::<Vec<_>>()
        });
        let raw = format!(
            "<untrusted_tool_result source=\"mcp__home__feed_recent\">\n{}\n</untrusted_tool_result>",
            serde_json::to_string(&payload).unwrap()
        );
        assert!(raw.chars().count() > RESULT_CAP_CHARS);
        let capped = cap_result_with_offload(&raw, "fenced-1", Some(&offload));
        assert!(capped.chars().count() <= RESULT_CAP_CHARS);
        assert!(capped.starts_with("<untrusted_tool_result source=\"mcp__home__feed_recent\">\n"));
        assert!(capped.ends_with("\n</untrusted_tool_result>"));
        let (_, inner, _) = peel_untrusted_fence(&capped);
        let (json_part, footer) = inner
            .split_once("\n\n[... JSON structurally truncated")
            .expect("fenced JSON must use structural truncation");
        assert!(footer.contains("fenced-1.txt"), "{footer}");
        let parsed: serde_json::Value =
            serde_json::from_str(json_part).expect("fenced inline JSON must remain valid");
        assert_eq!(parsed["feed"], "recent");
        assert!(
            parsed["cards"]
                .as_array()
                .unwrap()
                .last()
                .unwrap()
                .as_str()
                .unwrap()
                .contains(crate::json_truncate::TRUNCATION_MARKER)
        );
        assert_eq!(
            std::fs::read_to_string(offload.join("fenced-1.txt")).unwrap(),
            raw
        );
    }

    #[test]
    fn test_workspace_alias_extra_mounts_and_scoped_agents_md() {
        let work_dir = tempfile::tempdir().unwrap();
        let ro_dir = tempfile::tempdir().unwrap();
        let rw_mem = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(work_dir.path().join("sub")).unwrap();
        std::fs::write(work_dir.path().join("sub/AGENTS.md"), "Always run lint.").unwrap();
        std::fs::write(work_dir.path().join("sub/code.txt"), "hello").unwrap();
        std::fs::write(ro_dir.path().join("book.txt"), "readonly-data").unwrap();
        std::fs::write(rw_mem.path().join("MEMORY.md"), "mem").unwrap();

        let alias = PathBuf::from("/virtual-workspace-alias");
        let mut ws = Workspace::new(work_dir.path())
            .with_alias(&alias)
            .with_extra_root(ro_dir.path(), false)
            .with_extra_root(rw_mem.path(), true);

        // Alias resolves into work_dir and injects scoped AGENTS.md once.
        let first = ws
            .read_file("/virtual-workspace-alias/sub/code.txt")
            .unwrap();
        assert!(first.contains("hello"));
        assert!(first.contains("Always run lint."));
        let second = ws.read_file("sub/code.txt").unwrap();
        assert_eq!(
            second, "hello",
            "scoped AGENTS.md must only be injected once"
        );

        // RO extra root allows read, refuses write.
        let ro_path = ro_dir.path().join("book.txt");
        assert_eq!(
            ws.read_file(ro_path.to_str().unwrap()).unwrap(),
            "readonly-data"
        );
        assert!(
            ws.write_file(ro_path.to_str().unwrap(), "nope")
                .unwrap_err()
                .contains("read-only")
        );

        // RW extra root allows read and write.
        let mem_path = rw_mem.path().join("MEMORY.md");
        assert_eq!(ws.read_file(mem_path.to_str().unwrap()).unwrap(), "mem");
        ws.write_file(mem_path.to_str().unwrap(), "updated")
            .unwrap();
        assert_eq!(std::fs::read_to_string(&mem_path).unwrap(), "updated");
    }

    #[test]
    fn test_from_preopens_discovers_nested_mounts_and_enforces_specificity() {
        let ws = Workspace::from_preopens([
            (".".to_owned(), true),
            ("/".to_owned(), true),
            ("../escape".to_owned(), true),
            ("/work".to_owned(), true),
            ("/workspace".to_owned(), true),
            ("/skills".to_owned(), false),
            ("/memory/personal-shdrch".to_owned(), true),
            ("/memory/personal-shdrch/readonly".to_owned(), false),
            ("/mnt/annas/".to_owned(), false),
            ("data".to_owned(), false),
        ]);

        // /work and /workspace resolve to /work and are writable.
        assert_eq!(
            ws.resolve_writable("/workspace/file.txt").unwrap(),
            PathBuf::from("/work/file.txt")
        );

        // Nested /memory/<store> works even though /memory itself is not preopened.
        assert_eq!(
            ws.resolve_writable("/memory/personal-shdrch/plans-2027.md")
                .unwrap(),
            PathBuf::from("/memory/personal-shdrch/plans-2027.md")
        );
        // More specific RO submount overrides outer RW mount.
        assert!(
            ws.resolve_writable("/memory/personal-shdrch/readonly/locked.md")
                .unwrap_err()
                .contains("read-only")
        );
        assert_eq!(
            ws.resolve("/memory/personal-shdrch/readonly/locked.md")
                .unwrap(),
            PathBuf::from("/memory/personal-shdrch/readonly/locked.md")
        );

        // Unpreopened parent, sibling prefix collision, and traversal escapes are refused.
        assert!(ws.resolve("/memory/other-store/secret.md").is_err());
        assert!(
            ws.resolve("/memory/personal-shdrch-evil/secret.md")
                .is_err()
        );
        assert!(
            ws.resolve("/memory/personal-shdrch/../other/secret.md")
                .is_err()
        );
        assert!(ws.resolve("/etc/passwd").is_err());

        // RO mounts (/mnt/annas, /skills, arbitrary /data) allow reads and refuse writes.
        assert_eq!(
            ws.resolve("/mnt/annas/book.epub").unwrap(),
            PathBuf::from("/mnt/annas/book.epub")
        );
        assert!(
            ws.resolve_writable("/mnt/annas/book.epub")
                .unwrap_err()
                .contains("read-only")
        );
        assert_eq!(
            ws.resolve("/data/ref.json").unwrap(),
            PathBuf::from("/data/ref.json")
        );
        assert!(
            ws.resolve_writable("/data/ref.json")
                .unwrap_err()
                .contains("read-only")
        );

        // A read-only /work preopen rejects writes via both /work and /workspace.
        let ro_ws = Workspace::from_preopens([
            ("/work".to_owned(), false),
            ("/workspace".to_owned(), false),
        ]);
        assert_eq!(
            ro_ws.resolve("/workspace/a.txt").unwrap(),
            PathBuf::from("/work/a.txt")
        );
        assert!(
            ro_ws
                .resolve_writable("/work/a.txt")
                .unwrap_err()
                .contains("read-only")
        );
        assert!(
            ro_ws
                .resolve_writable("/workspace/a.txt")
                .unwrap_err()
                .contains("read-only")
        );
    }

    #[test]
    fn test_read_file_rich_returns_multimodal_image_and_refuses_mislabeled_files() {
        let dir = tempfile::tempdir().unwrap();
        let png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01";
        let jpg = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01";
        let gif = b"GIF89a\x01\x00\x01\x00";
        let webp = b"RIFF\x12\x00\x00\x00WEBPVP8 ";

        std::fs::write(dir.path().join("photo.JPG"), jpg).unwrap();
        std::fs::write(dir.path().join("png_as_jpg.jpg"), png).unwrap();
        std::fs::write(dir.path().join("anim.gif"), gif).unwrap();
        std::fs::write(dir.path().join("pic.webp"), webp).unwrap();
        std::fs::write(
            dir.path().join("mislabeled.jpg"),
            "<html>not an image</html>",
        )
        .unwrap();
        std::fs::write(dir.path().join("extensionless"), png).unwrap();
        std::fs::write(dir.path().join("binary.bin"), [0xff, 0x00, 0xfe, 0x80]).unwrap();
        std::fs::write(dir.path().join("note.txt"), "hello world").unwrap();

        let mut ws = Workspace::new(dir.path());

        let jpg_res = ws.read_file_rich("photo.JPG").unwrap();
        assert!(!jpg_res.is_error);
        assert!(jpg_res.text.contains("image/jpeg"));
        assert!(matches!(
            jpg_res.blocks.as_slice(),
            [
                crate::react::ContentBlock::Text(_),
                crate::react::ContentBlock::Image { mime_type, data_base64 }
            ] if mime_type == "image/jpeg" && !data_base64.is_empty()
        ));

        // Magic bytes win over file extension.
        let misext = ws.read_file_rich("png_as_jpg.jpg").unwrap();
        assert!(matches!(
            misext.blocks.as_slice(),
            [
                crate::react::ContentBlock::Text(_),
                crate::react::ContentBlock::Image { mime_type, .. }
            ] if mime_type == "image/png"
        ));

        // GIF and WebP sniff accurately.
        let gif_res = ws.read_file_rich("anim.gif").unwrap();
        assert!(gif_res.text.contains("image/gif"));
        let webp_res = ws.read_file_rich("pic.webp").unwrap();
        assert!(webp_res.text.contains("image/webp"));

        // Mislabeled .jpg containing text must be refused rather than poisoning history.
        let err = ws.read_file_rich("mislabeled.jpg").unwrap_err();
        assert!(
            err.contains("not a valid PNG, JPEG, GIF, or WebP image"),
            "{err}"
        );

        // Extensionless valid PNG still resolves as an image via InvalidData fallback.
        let extless = ws.read_file_rich("extensionless").unwrap();
        assert!(extless.text.contains("image/png"));

        // Non-image binary file still errors cleanly.
        assert!(ws.read_file_rich("binary.bin").is_err());

        // Plain UTF-8 text still returns text-only with no blocks and records in ledger.
        let txt = ws.read_file_rich("note.txt").unwrap();
        assert_eq!(txt.text, "hello world");
        assert!(txt.blocks.is_empty());
        ws.edit_file("note.txt", "hello", "hi").unwrap();
    }

    #[test]
    fn test_read_file_rich_with_blob_store_returns_image_ref() {
        struct RecordingBlobs;
        impl BlobStore for RecordingBlobs {
            fn store_image(
                &self,
                _mime_type: &str,
                data: &[u8],
            ) -> Result<StoredImageBlob, String> {
                Ok(StoredImageBlob {
                    mime_type: "image/webp".to_string(),
                    sha256: "b".repeat(64),
                    bytes: data.len() as u64,
                })
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01";
        std::fs::write(dir.path().join("big.png"), png).unwrap();

        let mut ws = Workspace::new(dir.path());
        let res = ws
            .read_file_rich_with_blobs("big.png", Some(&RecordingBlobs))
            .unwrap();
        assert!(!res.is_error);
        assert!(res.text.contains("image/webp"));
        assert!(matches!(
            res.blocks.as_slice(),
            [
                crate::react::ContentBlock::Text(_),
                crate::react::ContentBlock::ImageRef { mime_type, sha256, bytes }
            ] if mime_type == "image/webp" && sha256 == &"b".repeat(64) && *bytes == png.len() as u64
        ));
    }

    #[test]
    fn test_shell_disabled_hides_and_refuses_bash_and_jobs_while_allowing_files() {
        assert_eq!(builtin_names_for(false, false), FILES_ONLY_ACTION_SPACE);
        assert!(builtin_names_for(true, false).is_empty());
        assert!(!advertised_names_for(false, false, 1).contains(&BASH));
        assert!(advertised_names_for(false, false, 1).contains(&crate::task::TASK));
        assert!(!accepted_names_with_jobs_for(false, false, true).contains(&BASH));
        assert!(!accepted_names_with_jobs_for(false, false, true).contains(&JOBS));

        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.txt"), "hello").unwrap();
        let mut b = Builtins::new(Workspace::new(dir.path()), Arc::new(NoCommands))
            .with_shell_enabled(false);
        assert!(!b.handles(BASH));
        assert!(!b.handles(JOBS));
        assert!(b.handles(READ_FILE));
        assert!(b.invoke(BASH, r#"{"command":"echo hi"}"#).is_err());
        assert_eq!(b.invoke(READ_FILE, r#"{"path":"a.txt"}"#).unwrap(), "hello");
    }

    #[test]
    fn test_background_script_snapshots_exported_shell_env() {
        struct RecordingJobs {
            started: std::sync::Mutex<Vec<crate::bash::BackgroundScript>>,
        }
        impl crate::bash::BackgroundJobs for RecordingJobs {
            fn start<'a>(
                &'a self,
                script: &'a crate::bash::BackgroundScript,
            ) -> Pin<Box<dyn Future<Output = Result<String, String>> + Send + 'a>> {
                self.started.lock().unwrap().push(script.clone());
                Box::pin(async { Ok("job-1".to_string()) })
            }
            fn list<'a>(
                &'a self,
            ) -> Pin<
                Box<dyn Future<Output = Result<Vec<crate::bash::JobSnapshot>, String>> + Send + 'a>,
            > {
                Box::pin(async { Ok(vec![]) })
            }
            fn snapshot<'a>(
                &'a self,
                _: &'a str,
            ) -> Pin<Box<dyn Future<Output = Result<crate::bash::JobSnapshot, String>> + Send + 'a>>
            {
                Box::pin(async { Err("unused".into()) })
            }
            fn output<'a>(
                &'a self,
                _: &'a str,
                _: u64,
                _: u64,
            ) -> Pin<Box<dyn Future<Output = Result<crate::bash::JobOutput, String>> + Send + 'a>>
            {
                Box::pin(async { Err("unused".into()) })
            }
            fn stop<'a>(
                &'a self,
                _: &'a str,
            ) -> Pin<Box<dyn Future<Output = Result<crate::bash::JobSnapshot, String>> + Send + 'a>>
            {
                Box::pin(async { Err("unused".into()) })
            }
            fn wait<'a>(
                &'a self,
                _: &'a str,
            ) -> Pin<Box<dyn Future<Output = Result<crate::bash::JobSnapshot, String>> + Send + 'a>>
            {
                Box::pin(async { Err("unused".into()) })
            }
            fn wait_ready<'a>(
                &'a self,
                _: &'a str,
            ) -> Pin<Box<dyn Future<Output = Result<crate::bash::JobSnapshot, String>> + Send + 'a>>
            {
                Box::pin(async { Err("unused".into()) })
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let jobs = Arc::new(RecordingJobs {
            started: std::sync::Mutex::new(Vec::new()),
        });
        let mut b =
            Builtins::new(Workspace::new(dir.path()), Arc::new(NoCommands)).with_jobs(jobs.clone());
        b.invoke(BASH, r#"{"command":"export BG_TOKEN=abc123"}"#)
            .unwrap();
        let msg = b
            .invoke_as(
                "call-bg",
                BASH,
                r#"{"command":"echo $BG_TOKEN","run_in_background":true}"#,
            )
            .unwrap();
        assert!(msg.contains("job-1"), "got: {msg}");
        let started = jobs.started.lock().unwrap();
        assert_eq!(started.len(), 1);
        assert!(
            started[0]
                .env
                .iter()
                .any(|(k, v)| k == "BG_TOKEN" && v == "abc123"),
            "expected exported env in background script: {:?}",
            started[0].env
        );
    }

    #[test]
    fn test_scoped_agents_md_skips_self_read_caps_at_512k_and_reinjects_after_clear() {
        let dir = tempfile::tempdir().unwrap();
        let sub = dir.path().join("pkg");
        let nested = sub.join("inner");
        std::fs::create_dir_all(&nested).unwrap();
        std::fs::write(sub.join("AGENTS.md"), "parent pkg rule").unwrap();
        std::fs::write(nested.join("AGENTS.md"), "inner pkg rule").unwrap();
        std::fs::write(sub.join("a.txt"), "hello a").unwrap();
        std::fs::write(sub.join("b.txt"), "hello b").unwrap();

        let mut ws = Workspace::new(dir.path());

        // 1. Direct read of `pkg/AGENTS.md` must NOT duplicate its own content as a scoped footer.
        let direct = ws.read_file("pkg/AGENTS.md").unwrap();
        assert_eq!(direct, "parent pkg rule");
        assert!(!direct.contains("[Scoped instructions from pkg/AGENTS.md]"));

        // 2. Direct read of `pkg/inner/AGENTS.md` skips itself, and since `pkg/AGENTS.md` was
        //    already marked seen on direct read, neither is duplicated.
        let direct_nested = ws.read_file("pkg/inner/AGENTS.md").unwrap();
        assert_eq!(direct_nested, "inner pkg rule");
        assert!(!direct_nested.contains("[Scoped instructions from pkg/inner/AGENTS.md]"));

        // 3. Clearing `seen_agents_md` (as on compaction fold) causes `pkg/AGENTS.md` to re-inject.
        ws.clear_seen_agents_md();
        let nested_after_clear = ws.read_file("pkg/inner/AGENTS.md").unwrap();
        assert!(
            nested_after_clear.contains("[Scoped instructions from pkg/AGENTS.md]"),
            "parent AGENTS.md should inject when reading child AGENTS.md: {nested_after_clear}"
        );
        assert!(
            !nested_after_clear.contains("[Scoped instructions from pkg/inner/AGENTS.md]"),
            "self AGENTS.md must never be duplicated: {nested_after_clear}"
        );

        // 4. Subsequent read in `pkg/` skips already-seen `pkg/AGENTS.md`, then clearing re-injects it.
        let read_a = ws.read_file("pkg/a.txt").unwrap();
        assert_eq!(read_a, "hello a");
        ws.clear_seen_agents_md();
        let read_b = ws.read_file("pkg/b.txt").unwrap();
        assert!(read_b.contains("[Scoped instructions from pkg/AGENTS.md]\nparent pkg rule"));

        // 5. Oversized `AGENTS.md` (> 512 KiB, with multi-byte UTF-8 across the boundary) is capped cleanly.
        let big_dir = dir.path().join("huge");
        std::fs::create_dir_all(&big_dir).unwrap();
        // Place a 3-byte UTF-8 character (`€`) right across the 512 KiB byte boundary.
        let mut oversized = "a".repeat(MAX_SCOPED_AGENTS_MD_BYTES - 1);
        oversized.push_str(&"€".repeat(100));
        std::fs::write(big_dir.join("AGENTS.md"), &oversized).unwrap();
        std::fs::write(big_dir.join("file.txt"), "body").unwrap();

        let big_read = ws.read_file("huge/file.txt").unwrap();
        assert!(big_read.contains("[Scoped instructions from huge/AGENTS.md]"));
        assert!(big_read.contains("truncated at 512 KiB"));
        assert!(
            big_read.len() <= MAX_SCOPED_AGENTS_MD_BYTES + 256,
            "scoped AGENTS.md read was not capped: {} bytes",
            big_read.len()
        );
    }
}
