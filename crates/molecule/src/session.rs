//! The session state a run leaves behind, so the next run resumes where the
//! conversation stood. It is a versioned JSON blob: a version the SDK does not
//! know, older or newer, is refused rather than guessed at. The state holds only
//! conversation data; it never holds credentials, since the agent has none.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::react::Message;

/// The only state version this build reads and writes.
pub const VERSION: u32 = 1;

/// Prefix of the compact assignment-state nudge restored after compaction.
pub const ASSIGNMENT_STATE_PREFIX: &str = "Current assignment state:\n";

const MAX_OBJECTIVE_RENDER_CHARS: usize = 1_024;
const MAX_ASSIGNMENT_ITEMS: usize = 12;
const MAX_ITEM_CHARS: usize = 240;
const MAX_REDIRECTS: usize = 5;

fn is_zero_u64(v: &u64) -> bool {
    *v == 0
}

pub(crate) fn truncate_chars(text: &str, max_chars: usize) -> String {
    match text.char_indices().nth(max_chars) {
        Some((idx, _)) => format!("{}...", &text[..idx]),
        None => text.to_string(),
    }
}

/// Compact, assignment-scoped objective and verified progress state persisted
/// outside compaction summaries so redirects and progress survive folds without
/// leaking stale plans across unrelated resumed assignments.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct AssignmentState {
    /// Active assignment objective (the trimmed task input that opened it).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub objective: String,
    /// Recent accepted mid-run steers/redirects scoped to this assignment.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub redirects: Vec<String>,
    /// Verified/completed progress items extracted from `update_plan` or set by an embedder.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub verified_progress: Vec<String>,
    /// Outstanding requirements or plan steps not yet completed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub remaining: Vec<String>,
    /// Concrete current blocker, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blocker: Option<String>,
}

impl AssignmentState {
    pub fn new(objective: &str) -> Self {
        Self {
            objective: objective.trim().to_string(),
            ..Self::default()
        }
    }

    /// Resolves `(plan, assignment)` for a resumed run.
    ///
    /// - Legacy blobs (`stored == None`) preserve `stored_plan` for backward
    ///   compatibility and scope a fresh `AssignmentState` to `input`.
    /// - Same-assignment resumptions (empty `input` or matching `objective`)
    ///   preserve both `stored_plan` and `stored`.
    /// - New assignments (non-empty `input` differing from `stored.objective`)
    ///   reset both `plan` and assignment state so stale work never leaks.
    pub fn resolve_for_run(
        stored_plan: Option<String>,
        stored: Option<Self>,
        input: &str,
    ) -> (Option<String>, Self) {
        let trimmed = input.trim();
        match stored {
            None => (stored_plan, Self::new(trimmed)),
            Some(prev) if trimmed.is_empty() || prev.objective == trimmed => (stored_plan, prev),
            Some(_) => (None, Self::new(trimmed)),
        }
    }

    /// Records an accepted mid-run steer/redirect so it survives compaction folds.
    pub fn record_redirect(&mut self, steer: &str) {
        let trimmed = steer.trim();
        if trimmed.is_empty() {
            return;
        }
        let item = truncate_chars(trimmed, MAX_ITEM_CHARS);
        if self.redirects.last().map(String::as_str) == Some(item.as_str()) {
            return;
        }
        self.redirects.push(item);
        let drop = self.redirects.len().saturating_sub(MAX_REDIRECTS);
        if drop > 0 {
            self.redirects.drain(..drop);
        }
    }

    /// Updates `verified_progress`, `remaining`, and `blocker` from an
    /// `update_plan` text snapshot while preserving `objective` and `redirects`.
    pub fn sync_from_plan(&mut self, plan: &str) {
        self.verified_progress.clear();
        self.remaining.clear();
        self.blocker = None;

        for raw in plan.lines() {
            let line = raw.trim();
            if line.is_empty() {
                continue;
            }
            let lower = line.to_ascii_lowercase();
            if let Some(rest) = lower
                .strip_prefix("blocker:")
                .or_else(|| lower.strip_prefix("blocked:"))
            {
                let start = line.len() - rest.len();
                let value = line[start..].trim();
                if !value.is_empty() && !value.eq_ignore_ascii_case("none") {
                    self.blocker = Some(truncate_chars(value, MAX_ITEM_CHARS));
                }
                continue;
            }
            if let Some(item) = line
                .strip_prefix("- [x] ")
                .or_else(|| line.strip_prefix("- [X] "))
                .or_else(|| line.strip_prefix("* [x] "))
                .or_else(|| line.strip_prefix("* [X] "))
            {
                push_capped(&mut self.verified_progress, item);
            } else if let Some(item) = line
                .strip_prefix("- [ ] ")
                .or_else(|| line.strip_prefix("* [ ] "))
            {
                push_capped(&mut self.remaining, item);
            } else if let Some(item) = strip_list_marker(line) {
                let item_lower = item.to_ascii_lowercase();
                if item_lower.ends_with("(done)")
                    || item_lower.ends_with("[done]")
                    || item_lower.ends_with("(verified)")
                    || item_lower.ends_with("[verified]")
                {
                    push_capped(&mut self.verified_progress, item);
                } else {
                    push_capped(&mut self.remaining, item);
                }
            }
        }
    }

    /// Renders this assignment state as a compact prompt note, or `None` if all
    /// fields are empty.
    pub fn render(&self) -> Option<String> {
        if self.objective.is_empty()
            && self.redirects.is_empty()
            && self.verified_progress.is_empty()
            && self.remaining.is_empty()
            && self.blocker.is_none()
        {
            return None;
        }
        let mut out = String::from(ASSIGNMENT_STATE_PREFIX);
        if !self.objective.is_empty() {
            out.push_str("Objective: ");
            out.push_str(&truncate_chars(&self.objective, MAX_OBJECTIVE_RENDER_CHARS));
            out.push('\n');
        }
        if !self.redirects.is_empty() {
            out.push_str("Redirects:\n");
            for item in &self.redirects {
                out.push_str("- ");
                out.push_str(item);
                out.push('\n');
            }
        }
        if !self.verified_progress.is_empty() {
            out.push_str("Verified progress:\n");
            for item in &self.verified_progress {
                out.push_str("- ");
                out.push_str(item);
                out.push('\n');
            }
        }
        if !self.remaining.is_empty() {
            out.push_str("Remaining:\n");
            for item in &self.remaining {
                out.push_str("- ");
                out.push_str(item);
                out.push('\n');
            }
        }
        if let Some(blocker) = &self.blocker {
            out.push_str("Blocker: ");
            out.push_str(blocker);
            out.push('\n');
        }
        Some(out.trim_end().to_string())
    }
}

fn push_capped(target: &mut Vec<String>, raw: &str) {
    let trimmed = raw.trim();
    if trimmed.is_empty() || target.len() >= MAX_ASSIGNMENT_ITEMS {
        return;
    }
    target.push(truncate_chars(trimmed, MAX_ITEM_CHARS));
}

fn strip_list_marker(line: &str) -> Option<&str> {
    if let Some(rest) = line.strip_prefix("- ").or_else(|| line.strip_prefix("* ")) {
        return Some(rest);
    }
    let digits_end = line.bytes().take_while(|b| b.is_ascii_digit()).count();
    if digits_end > 0 {
        let rest = &line[digits_end..];
        if let Some(after) = rest.strip_prefix(". ").or_else(|| rest.strip_prefix(") ")) {
            return Some(after);
        }
    }
    None
}

/// What survives between runs.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SessionState {
    /// The transcript as compaction left it, without deltas.
    pub history: Vec<Message>,
    /// The running summary of folded turns, empty until a fold happens.
    pub summary: String,
    /// The latest plan, if the run has one.
    pub plan: Option<String>,
    /// How many compaction passes have run over this conversation.
    pub stub_passes: u32,
    pub fold_passes: u32,
    /// Folds that dropped older messages after summary generation failed.
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub emergency_truncations: u64,
    /// Token threshold below which `Pressure::Stub` skips mutating the
    /// prompt prefix, persisted across resumed turns so hysteresis survives
    /// turn boundaries.
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub stub_cooldown_until_tokens: u64,
    /// Ids of tool calls issued but not yet answered when the run ended.
    pub pending_call_ids: Vec<String>,
    /// File path -> content hash recorded by `ReadLedger` so resumed turns
    /// can edit/overwrite unchanged files without re-reading them first.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub read_ledger: BTreeMap<String, u64>,
    /// Scoped `AGENTS.md` file paths already injected into conversation history
    /// so resumed turns do not re-inject them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub seen_agents_md: Vec<String>,
    /// MCP server instructions pinned at session start (server -> guidance text)
    /// so background server refreshes never mutate the cached system prefix
    /// mid-session while revoked servers are pruned on resume.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub pinned_mcp_instructions: BTreeMap<String, String>,
    /// Rendered skill catalog block pinned on the first non-empty discovery so
    /// skill additions, removals, or description edits across resumed turns do
    /// not mutate the cached system prompt prefix. Tool execution (`load_skill`,
    /// `read_skill_file`, `search_skills`) still checks the live catalog.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pinned_skills_catalog: Option<String>,
    /// Compact assignment-scoped objective and verified progress preserved
    /// outside compaction summaries. Reset when a resumed run starts a new
    /// assignment.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assignment: Option<AssignmentState>,
}

#[derive(Serialize, Deserialize)]
struct Envelope {
    version: u32,
    state: SessionState,
}

/// Why a session blob could not be read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionError {
    /// The blob is from another version; `found` is its version.
    UnsupportedVersion { found: u64 },
    /// The blob is not a session blob at all.
    Malformed(String),
}

impl std::fmt::Display for SessionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SessionError::UnsupportedVersion { found } => write!(
                f,
                "session state version {found} is not supported (this build reads version {VERSION})"
            ),
            SessionError::Malformed(e) => write!(f, "session state is malformed: {e}"),
        }
    }
}

impl SessionState {
    /// Serializes the state as a versioned blob.
    pub fn encode(&self) -> Vec<u8> {
        let envelope = Envelope {
            version: VERSION,
            state: self.clone(),
        };
        serde_json::to_vec(&envelope).expect("session state is always serializable")
    }

    /// Reads a blob written by [`SessionState::encode`]. The version is checked
    /// before the state is parsed, so a newer format is refused as a version
    /// error rather than as a parse error.
    pub fn decode(bytes: &[u8]) -> Result<Self, SessionError> {
        let raw: serde_json::Value =
            serde_json::from_slice(bytes).map_err(|e| SessionError::Malformed(e.to_string()))?;
        let found = raw
            .get("version")
            .and_then(serde_json::Value::as_u64)
            .ok_or_else(|| SessionError::Malformed("missing version".to_string()))?;
        if found != u64::from(VERSION) {
            return Err(SessionError::UnsupportedVersion { found });
        }
        let envelope: Envelope =
            serde_json::from_value(raw).map_err(|e| SessionError::Malformed(e.to_string()))?;
        Ok(envelope.state)
    }

    /// Migrates any legacy inline [`crate::react::ContentBlock::Image`] blocks
    /// in `history` into compact content-addressed [`crate::react::ContentBlock::ImageRef`]
    /// references using `blobs`, leaving blocks untouched if base64 decoding or
    /// host storage fails.
    pub fn externalize_inline_images(&mut self, blobs: &dyn crate::tools::BlobStore) {
        use base64::Engine as _;

        for msg in &mut self.history {
            let Message::Observation { blocks, .. } = msg else {
                continue;
            };
            for block in blocks.iter_mut() {
                if let crate::react::ContentBlock::Image {
                    mime_type,
                    data_base64,
                } = block
                    && let Ok(raw) = base64::engine::general_purpose::STANDARD.decode(&*data_base64)
                    && let Ok(stored) = blobs.store_image(mime_type, &raw)
                {
                    *block = crate::react::ContentBlock::ImageRef {
                        mime_type: stored.mime_type,
                        sha256: stored.sha256,
                        bytes: stored.bytes,
                    };
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> SessionState {
        SessionState {
            history: vec![
                Message::User("find the bug".to_string()),
                Message::Assistant {
                    text: "looking".to_string(),
                    reasoning: None,
                    reasoning_blocks_json: None,
                    tool_calls: Vec::new(),
                },
            ],
            summary: "earlier: read the readme".to_string(),
            plan: Some("1. read".to_string()),
            stub_passes: 1,
            fold_passes: 1,
            emergency_truncations: 1,
            stub_cooldown_until_tokens: 0,
            pending_call_ids: vec!["c1".to_string()],
            read_ledger: BTreeMap::new(),
            seen_agents_md: Vec::new(),
            pinned_mcp_instructions: BTreeMap::new(),
            pinned_skills_catalog: None,
            assignment: None,
        }
    }

    #[test]
    fn test_assignment_state_round_trips_and_defaults_for_legacy_blobs() {
        let mut state = sample();
        state.assignment = Some(AssignmentState {
            objective: "ship fix".to_string(),
            redirects: vec!["keep diff small".to_string()],
            verified_progress: vec!["reproduced bug".to_string()],
            remaining: vec!["run tests".to_string()],
            blocker: Some("waiting on CI".to_string()),
        });
        let encoded = state.encode();
        assert_eq!(SessionState::decode(&encoded), Ok(state));

        let mut legacy: serde_json::Value = serde_json::from_slice(&encoded).unwrap();
        legacy["state"]
            .as_object_mut()
            .unwrap()
            .remove("assignment");
        let decoded = SessionState::decode(&serde_json::to_vec(&legacy).unwrap()).unwrap();
        assert_eq!(decoded.assignment, None);

        let none_encoded = sample().encode();
        let none_json: serde_json::Value = serde_json::from_slice(&none_encoded).unwrap();
        assert!(none_json["state"].get("assignment").is_none());
    }

    #[test]
    fn test_assignment_state_resolve_scopes_and_resets_on_new_assignment() {
        let prev = AssignmentState {
            objective: "first task".to_string(),
            redirects: vec!["old redirect".to_string()],
            verified_progress: vec!["old done".to_string()],
            remaining: vec!["old todo".to_string()],
            blocker: Some("old blocker".to_string()),
        };

        // Empty input or exact objective resumes the same assignment and plan.
        let (plan_empty, same_empty) =
            AssignmentState::resolve_for_run(Some("p1".into()), Some(prev.clone()), "   ");
        assert_eq!(plan_empty.as_deref(), Some("p1"));
        assert_eq!(same_empty, prev);

        let (plan_same, same) =
            AssignmentState::resolve_for_run(Some("p1".into()), Some(prev.clone()), "first task");
        assert_eq!(plan_same.as_deref(), Some("p1"));
        assert_eq!(same, prev);

        // New assignment clears stale plan and assignment progress.
        let (plan_new, reset) =
            AssignmentState::resolve_for_run(Some("p1".into()), Some(prev), "second task");
        assert_eq!(plan_new, None);
        assert_eq!(reset, AssignmentState::new("second task"));

        // Legacy blob (assignment == None) preserves stored plan for backward compatibility.
        let (legacy_plan, legacy_assignment) =
            AssignmentState::resolve_for_run(Some("legacy plan".into()), None, "second task");
        assert_eq!(legacy_plan.as_deref(), Some("legacy plan"));
        assert_eq!(legacy_assignment, AssignmentState::new("second task"));
    }

    #[test]
    fn test_assignment_state_sync_from_plan_and_render_caps() {
        let mut assignment = AssignmentState::new("fix steer delivery");
        for i in 0..7 {
            assignment.record_redirect(&format!("redirect {i}"));
        }
        assert_eq!(
            assignment.redirects,
            vec![
                "redirect 2",
                "redirect 3",
                "redirect 4",
                "redirect 5",
                "redirect 6"
            ]
        );
        assignment.sync_from_plan(
            "- [x] read react.rs\n\
             - [ ] patch final exit\n\
             1. audit tests (done)\n\
             2. run clippy\n\
             Blocked: waiting on sandbox",
        );
        assert_eq!(
            assignment.verified_progress,
            vec!["read react.rs", "audit tests (done)"]
        );
        assert_eq!(assignment.remaining, vec!["patch final exit", "run clippy"]);
        assert_eq!(assignment.blocker.as_deref(), Some("waiting on sandbox"));

        let rendered = assignment.render().unwrap();
        assert!(rendered.starts_with(ASSIGNMENT_STATE_PREFIX));
        assert!(rendered.contains("Objective: fix steer delivery"));
        assert!(rendered.contains("- redirect 6"));
        assert!(rendered.contains("- read react.rs"));
        assert!(rendered.contains("- patch final exit"));
        assert!(rendered.contains("Blocker: waiting on sandbox"));

        // Updating plan with no blocker clears the resolved blocker.
        assignment.sync_from_plan("- [x] all done\nBlocker: none");
        assert_eq!(assignment.blocker, None);
        assert_eq!(assignment.verified_progress, vec!["all done"]);
        assert!(assignment.remaining.is_empty());
        // UTF-8 safe truncation.
        assert_eq!(truncate_chars("éééé", 2), "éé...");
    }

    #[test]
    fn test_pinned_skills_catalog_round_trips_and_defaults_for_legacy_blobs() {
        let mut state = sample();
        state.pinned_skills_catalog = Some("Available skills:\n- alpha: desc".to_string());
        let encoded = state.encode();
        assert_eq!(SessionState::decode(&encoded), Ok(state));

        let mut legacy: serde_json::Value = serde_json::from_slice(&encoded).unwrap();
        legacy["state"]
            .as_object_mut()
            .unwrap()
            .remove("pinned_skills_catalog");
        let decoded = SessionState::decode(&serde_json::to_vec(&legacy).unwrap()).unwrap();
        assert_eq!(decoded.pinned_skills_catalog, None);

        let none_encoded = sample().encode();
        let none_json: serde_json::Value = serde_json::from_slice(&none_encoded).unwrap();
        assert!(none_json["state"].get("pinned_skills_catalog").is_none());
    }

    #[test]
    fn test_state_round_trips_through_the_blob() {
        let state = sample();
        assert_eq!(SessionState::decode(&state.encode()), Ok(state));
    }

    #[test]
    fn test_stub_cooldown_round_trips_and_defaults_for_legacy_blobs() {
        let mut state = sample();
        state.stub_cooldown_until_tokens = 225_000;
        let encoded = state.encode();
        assert_eq!(SessionState::decode(&encoded), Ok(state));

        let mut legacy: serde_json::Value = serde_json::from_slice(&encoded).unwrap();
        legacy["state"]
            .as_object_mut()
            .unwrap()
            .remove("stub_cooldown_until_tokens");
        let decoded = SessionState::decode(&serde_json::to_vec(&legacy).unwrap()).unwrap();
        assert_eq!(decoded.stub_cooldown_until_tokens, 0);

        let zero_encoded = sample().encode();
        let zero_json: serde_json::Value = serde_json::from_slice(&zero_encoded).unwrap();
        assert!(
            zero_json["state"]
                .get("stub_cooldown_until_tokens")
                .is_none()
        );
    }

    #[test]
    fn test_blob_carries_the_version_at_the_top_level() {
        let blob: serde_json::Value = serde_json::from_slice(&sample().encode()).unwrap();
        assert_eq!(blob["version"], serde_json::json!(VERSION));
    }

    #[test]
    fn test_a_newer_version_is_refused_not_guessed() {
        let mut blob: serde_json::Value = serde_json::from_slice(&sample().encode()).unwrap();
        blob["version"] = serde_json::json!(VERSION + 1);
        let bytes = serde_json::to_vec(&blob).unwrap();
        assert_eq!(
            SessionState::decode(&bytes),
            Err(SessionError::UnsupportedVersion {
                found: u64::from(VERSION + 1)
            })
        );
    }

    #[test]
    fn test_an_older_version_is_refused() {
        let mut blob: serde_json::Value = serde_json::from_slice(&sample().encode()).unwrap();
        blob["version"] = serde_json::json!(0);
        let bytes = serde_json::to_vec(&blob).unwrap();
        assert_eq!(
            SessionState::decode(&bytes),
            Err(SessionError::UnsupportedVersion { found: 0 })
        );
    }

    #[test]
    fn test_a_version_exceeding_u32_preserves_the_found_version() {
        let mut blob: serde_json::Value = serde_json::from_slice(&sample().encode()).unwrap();
        blob["version"] = serde_json::json!(4_294_967_297u64);
        let bytes = serde_json::to_vec(&blob).unwrap();
        assert_eq!(
            SessionState::decode(&bytes),
            Err(SessionError::UnsupportedVersion {
                found: 4_294_967_297
            })
        );
        let err = SessionState::decode(&bytes).unwrap_err().to_string();
        assert!(
            err.contains("4294967297"),
            "the error message must contain the full version, got {err}"
        );
    }

    #[test]
    fn test_bytes_that_are_not_json_are_malformed() {
        assert!(matches!(
            SessionState::decode(b"not a session"),
            Err(SessionError::Malformed(_))
        ));
    }

    #[test]
    fn test_a_blob_without_a_version_is_malformed() {
        assert!(matches!(
            SessionState::decode(br#"{"state":{}}"#),
            Err(SessionError::Malformed(_))
        ));
    }

    #[test]
    fn test_externalize_inline_images_migrates_legacy_blocks() {
        use base64::Engine as _;

        struct FakeBlobs;
        impl crate::tools::BlobStore for FakeBlobs {
            fn store_image(
                &self,
                _mime_type: &str,
                data: &[u8],
            ) -> Result<crate::tools::StoredImageBlob, String> {
                Ok(crate::tools::StoredImageBlob {
                    mime_type: "image/webp".to_string(),
                    sha256: "a".repeat(64),
                    bytes: data.len() as u64,
                })
            }
        }

        let mut state = SessionState {
            history: vec![Message::Observation {
                call_id: "c1".to_string(),
                output: "[image]".to_string(),
                blocks: vec![
                    crate::react::ContentBlock::Text("caption".to_string()),
                    crate::react::ContentBlock::Image {
                        mime_type: "image/png".to_string(),
                        data_base64: base64::engine::general_purpose::STANDARD
                            .encode(b"\x89PNG\r\n\x1a\n1234"),
                    },
                ],
                is_error: false,
            }],
            ..SessionState::default()
        };

        state.externalize_inline_images(&FakeBlobs);

        assert_eq!(
            state.history,
            vec![Message::Observation {
                call_id: "c1".to_string(),
                output: "[image]".to_string(),
                blocks: vec![
                    crate::react::ContentBlock::Text("caption".to_string()),
                    crate::react::ContentBlock::ImageRef {
                        mime_type: "image/webp".to_string(),
                        sha256: "a".repeat(64),
                        bytes: 12,
                    },
                ],
                is_error: false,
            }]
        );
        // Round-trips cleanly through SessionState encode/decode.
        assert_eq!(SessionState::decode(&state.encode()), Ok(state));
    }
}
