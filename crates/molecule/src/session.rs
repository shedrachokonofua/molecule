//! The session state a run leaves behind, so the next run resumes where the
//! conversation stood. It is a versioned JSON blob: a version the SDK does not
//! know, older or newer, is refused rather than guessed at. The state holds only
//! conversation data; it never holds credentials, since the agent has none.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::react::Message;

/// The only state version this build reads and writes.
pub const VERSION: u32 = 1;

fn is_zero_u64(v: &u64) -> bool {
    *v == 0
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
            fold_passes: 0,
            stub_cooldown_until_tokens: 0,
            pending_call_ids: vec!["c1".to_string()],
            read_ledger: BTreeMap::new(),
            seen_agents_md: Vec::new(),
            pinned_mcp_instructions: BTreeMap::new(),
            pinned_skills_catalog: None,
        }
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
