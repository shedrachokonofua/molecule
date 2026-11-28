//! The session state a run leaves behind, so the next run resumes where the
//! conversation stood. It is a versioned JSON blob: a version the SDK does not
//! know, older or newer, is refused rather than guessed at. The state holds only
//! conversation data; it never holds credentials, since the agent has none.

use serde::{Deserialize, Serialize};

use crate::react::Message;

/// The only state version this build reads and writes.
pub const VERSION: u32 = 1;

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
    /// Ids of tool calls issued but not yet answered when the run ended.
    pub pending_call_ids: Vec<String>,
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
                    tool_calls: Vec::new(),
                },
            ],
            summary: "earlier: read the readme".to_string(),
            plan: Some("1. read".to_string()),
            stub_passes: 1,
            fold_passes: 0,
            pending_call_ids: vec!["c1".to_string()],
        }
    }

    #[test]
    fn test_state_round_trips_through_the_blob() {
        let state = sample();
        assert_eq!(SessionState::decode(&state.encode()), Ok(state));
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
}
