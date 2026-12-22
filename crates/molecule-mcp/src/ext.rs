//! MCP `2026-07-28` extensions, rich content conversion, and MRTR elicitation
//! state structures:
//!
//! - **SEP-3415 (`io.modelcontextprotocol/events`)**: typed `events/list`,
//!   `events/poll`, and host-held notification buffer ([`McpEventHub`]).
//! - **SEP-2640 (`io.modelcontextprotocol/skills`)**: safe skill
//!   materialization under `<skills_root>/mcp/<server>/<skill>/` that never
//!   shadows bundled skills.
//! - **SEP-2322 (`MRTR`)**: portable [`PendingMrtr`] / [`PendingElicitation`]
//!   structures and [`build_elicitation_response`].
//! - **Rich `ContentBlock` conversion**: [`rmcp_result_to_tool_output`] maps
//!   all MCP `ContentBlock` variants (`text`, `image`, `audio`,
//!   `resource_link`, embedded `resource`), `structuredContent`, and `_meta`
//!   onto [`molecule_host::hooks::ToolOutput`].

use std::collections::{BTreeMap, VecDeque};
use std::path::{Component, Path, PathBuf};
use std::sync::Mutex;

use molecule_host::hooks::{AudioBlock, ContentBlock, ImageBlock, ResourceLinkBlock, ToolOutput};
use rmcp::model::{CallToolResult, ContentBlock as McpContentBlock, ResourceContents};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Extension identifier for MCP Events (SEP-3415).
pub const EVENTS_EXTENSION_ID: &str = "io.modelcontextprotocol/events";

/// Extension identifier for MCP Tasks (SEP-2663).
pub const TASKS_EXTENSION_ID: &str = "io.modelcontextprotocol/tasks";

/// Extension identifier for server-side semantic/ranked tool search
/// (`tools/search` alongside normal `tools/list` + `tools/call`).
pub const TOOLS_SEARCH_EXTENSION_ID: &str = "io.modelcontextprotocol/tools-search";

/// One ranked tool hit returned by `tools/search`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolSearchHit {
    /// Server-scoped tool name as listed by `tools/list`.
    pub name: String,
}

/// Response payload of `tools/search`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolsSearchResult {
    /// Ranked matching tool references, best first.
    #[serde(default)]
    pub tools: Vec<ToolSearchHit>,
}

/// Maximum buffered events retained per [`McpEventHub`].
pub const MAX_BUFFERED_EVENTS: usize = 256;

// ---------------------------------------------------------------------------
// SEP-3415: io.modelcontextprotocol/events
// ---------------------------------------------------------------------------

/// One event channel advertised by `events/list`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EventChannel {
    /// Channel identifier.
    pub name: String,
    /// Human-readable description of the channel.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Optional JSON Schema of event payloads on this channel.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema: Option<Value>,
}

/// Response payload of `events/list`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EventsListResult {
    /// Advertised channels.
    #[serde(default)]
    pub channels: Vec<EventChannel>,
    /// Optional pagination cursor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_cursor: Option<String>,
}

/// One typed event delivered by `events/poll` or an `events/stream` notification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct McpEvent {
    /// Monotonic event identifier / cursor token.
    #[serde(default)]
    pub id: String,
    /// Channel the event belongs to.
    #[serde(default)]
    pub channel: String,
    /// Event payload.
    #[serde(default)]
    pub data: Value,
    /// Optional RFC-3339 timestamp.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timestamp: Option<String>,
}

/// Response payload of `events/poll`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EventsPollResult {
    /// Events since the caller's cursor.
    #[serde(default)]
    pub events: Vec<McpEvent>,
    /// Next cursor to pass on the following poll.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_cursor: Option<String>,
    /// Whether more events are immediately available.
    #[serde(default)]
    pub has_more: bool,
}

/// Bounded per-host FIFO buffer holding events pushed over MCP notifications.
#[derive(Default)]
pub struct McpEventHub {
    queue: Mutex<VecDeque<(String, McpEvent)>>,
}

impl McpEventHub {
    /// Creates an empty event hub.
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends one event from `server`, evicting the oldest if at capacity.
    pub fn push(&self, server: String, event: McpEvent) {
        let mut q = self
            .queue
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while q.len() >= MAX_BUFFERED_EVENTS {
            q.pop_front();
        }
        q.push_back((server, event));
    }

    /// Drains all buffered events matching optional `server` and `channel` filters.
    pub fn drain(&self, server: Option<&str>, channel: Option<&str>) -> Vec<(String, McpEvent)> {
        let mut q = self
            .queue
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut matched = Vec::new();
        let mut kept = VecDeque::new();
        while let Some((srv, ev)) = q.pop_front() {
            let ok_srv = server.is_none_or(|s| s == srv);
            let ok_ch = channel.is_none_or(|c| c == ev.channel);
            if ok_srv && ok_ch {
                matched.push((srv, ev));
            } else {
                kept.push_back((srv, ev));
            }
        }
        *q = kept;
        matched
    }

    /// Number of currently buffered events.
    pub fn len(&self) -> usize {
        self.queue
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Whether no events are queued.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

// ---------------------------------------------------------------------------
// SEP-2640: io.modelcontextprotocol/skills safe materialization
// ---------------------------------------------------------------------------

/// Materializes verified skill files under `<skills_root>/mcp/<server>/<skill>/`.
///
/// Refuses any skill name that would shadow a bundled skill already present at
/// `<skills_root>/<skill>`, and validates every relative path component.
pub fn materialize_mcp_skill(
    skills_root: &Path,
    server: &str,
    skill_name: &str,
    files: &[(String, Vec<u8>)],
) -> anyhow::Result<PathBuf> {
    validate_segment(server)?;
    validate_segment(skill_name)?;
    if skills_root.join(skill_name).exists() {
        anyhow::bail!(
            "MCP skill {skill_name:?} from {server:?} cannot shadow bundled skill /skills/{skill_name}"
        );
    }
    let dest = skills_root.join("mcp").join(server).join(skill_name);
    let parent = dest.parent().expect("skill parent");
    std::fs::create_dir_all(parent)?;
    let stage = tempfile::tempdir_in(parent)?;
    for (rel, bytes) in files {
        let path = safe_relative_join(stage.path(), rel)?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&path, bytes)?;
    }
    if let Err(e) = std::fs::rename(stage.path(), &dest) {
        // Concurrent publication of the exact same immutable version is idempotent.
        if !files
            .iter()
            .all(|(path, bytes)| std::fs::read(dest.join(path)).is_ok_and(|b| b == *bytes))
        {
            return Err(e.into());
        }
    }
    Ok(dest)
}

fn validate_segment(seg: &str) -> anyhow::Result<()> {
    anyhow::ensure!(
        !seg.is_empty() && seg != "." && seg != ".." && !seg.contains(['/', '\\', '\0']),
        "invalid skill path segment {seg:?}"
    );
    Ok(())
}

fn safe_relative_join(base: &Path, rel: &str) -> anyhow::Result<PathBuf> {
    let mut out = base.to_path_buf();
    let mut has_normal = false;
    for comp in Path::new(rel).components() {
        match comp {
            Component::Normal(part) => {
                out.push(part);
                has_normal = true;
            }
            Component::CurDir => {}
            _ => anyhow::bail!("skill file path {rel:?} escapes its directory"),
        }
    }
    anyhow::ensure!(has_normal, "skill file path {rel:?} is empty");
    Ok(out)
}

// ---------------------------------------------------------------------------
// SEP-2322: MRTR host-side pending elicitation state
// ---------------------------------------------------------------------------

/// One pending server elicitation (Form JSON Schema or URL mode) that paused
/// an MCP tool call or task awaiting human input.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PendingElicitation {
    /// Request key inside MRTR `inputRequests` (or task input requests).
    pub request_key: String,
    /// Human-facing prompt message from the server.
    pub message: String,
    /// Elicitation mode: `"form"` or `"url"`.
    pub mode: String,
    /// Form JSON Schema (when `mode == "form"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requested_schema: Option<Value>,
    /// Target URL (when `mode == "url"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    /// Optional server elicitation correlation id (URL mode).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elicitation_id: Option<String>,
}

/// Portable host-side state captured when an MCP tool call or task pauses
/// awaiting human elicitation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PendingMrtr {
    /// MCP server name.
    pub server: String,
    /// MCP tool name.
    pub tool: String,
    /// Original tool call arguments JSON object.
    pub arguments: Value,
    /// Opaque `requestState` echoed back on resume (SEP-2322).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_state: Option<Value>,
    /// Optional SEP-2663 task id when paused via task `input_required`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task_id: Option<String>,
    /// Responses already fulfilled automatically (e.g. `roots/list`).
    #[serde(default)]
    pub resolved_responses: BTreeMap<String, Value>,
    /// Human elicitations awaiting the next user turn.
    pub elicitations: Vec<PendingElicitation>,
}

/// Maps a user's reply value into an MCP `ElicitResult` JSON object
/// (`{action: "accept", content?: ...}` or `{action: "decline"}`).
pub fn build_elicitation_response(elicit: &PendingElicitation, user_input: &Value) -> Value {
    let prompt_text = user_input
        .get("prompt")
        .and_then(Value::as_str)
        .or_else(|| user_input.as_str())
        .map(str::trim);
    if let Some(text) = prompt_text {
        let lower = text.to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "cancel" | "decline" | "deny" | "no" | "abort"
        ) {
            return json!({ "action": "decline" });
        }
    }
    if elicit.mode == "url" {
        return json!({ "action": "accept" });
    }
    let content = if let Some(text) = prompt_text
        && let Ok(Value::Object(map)) = serde_json::from_str::<Value>(text)
    {
        Value::Object(map)
    } else if let Some(obj) = user_input.as_object()
        && !(obj.len() == 1 && obj.contains_key("prompt"))
    {
        Value::Object(obj.clone())
    } else {
        let answer = prompt_text
            .map(str::to_owned)
            .unwrap_or_else(|| user_input.to_string());
        let single_prop = elicit
            .requested_schema
            .as_ref()
            .and_then(|s| s.get("properties"))
            .and_then(Value::as_object)
            .filter(|props| props.len() == 1)
            .and_then(|props| props.keys().next().cloned());
        let key = single_prop.unwrap_or_else(|| "answer".to_owned());
        let mut map = serde_json::Map::new();
        map.insert(key, Value::String(answer));
        Value::Object(map)
    };
    json!({ "action": "accept", "content": content })
}

// ---------------------------------------------------------------------------
// Rich ContentBlock extraction
// ---------------------------------------------------------------------------

/// Converts an `rmcp` [`CallToolResult`] into Molecule's rich [`ToolOutput`],
/// preserving all MCP `ContentBlock` variants (`text`, `image`, `audio`,
/// `resource_link`, embedded `resource`), `structuredContent`, and `_meta`.
pub fn rmcp_result_to_tool_output(result: &CallToolResult) -> ToolOutput {
    let mut texts = Vec::new();
    let mut blocks = Vec::new();

    for item in &result.content {
        match item {
            McpContentBlock::Text(t) => {
                texts.push(t.text.clone());
                blocks.push(ContentBlock::Text(t.text.clone()));
            }
            McpContentBlock::Image(img) => {
                blocks.push(ContentBlock::Image(ImageBlock {
                    mime_type: img.mime_type.clone(),
                    data_base64: img.data.clone(),
                }));
            }
            McpContentBlock::Audio(aud) => {
                blocks.push(ContentBlock::Audio(AudioBlock {
                    mime_type: aud.mime_type.clone(),
                    data_base64: aud.data.clone(),
                }));
            }
            McpContentBlock::ResourceLink(link) => {
                let summary = match &link.description {
                    Some(desc) if !desc.is_empty() => {
                        format!("[resource {} ({}) — {}]", link.name, link.uri, desc)
                    }
                    _ => format!("[resource {} ({})]", link.name, link.uri),
                };
                texts.push(summary);
                blocks.push(ContentBlock::ResourceLink(ResourceLinkBlock {
                    uri: link.uri.clone(),
                    name: Some(link.name.clone()),
                    mime_type: link.mime_type.clone(),
                    description: link.description.clone(),
                }));
            }
            McpContentBlock::Resource(emb) => match &emb.resource {
                ResourceContents::TextResourceContents { text, uri, .. } => {
                    let rendered = format!("[resource {uri}]\n{text}");
                    texts.push(rendered.clone());
                    blocks.push(ContentBlock::Text(rendered));
                }
                ResourceContents::BlobResourceContents {
                    blob,
                    mime_type,
                    uri,
                    ..
                } => {
                    let mime = mime_type.as_deref().unwrap_or("application/octet-stream");
                    if mime.starts_with("image/") {
                        blocks.push(ContentBlock::Image(ImageBlock {
                            mime_type: mime.to_owned(),
                            data_base64: blob.clone(),
                        }));
                    } else if mime.starts_with("audio/") {
                        blocks.push(ContentBlock::Audio(AudioBlock {
                            mime_type: mime.to_owned(),
                            data_base64: blob.clone(),
                        }));
                    } else {
                        let summary = format!(
                            "[binary resource {uri} ({mime}, {} base64 chars)]",
                            blob.len()
                        );
                        texts.push(summary.clone());
                        blocks.push(ContentBlock::Text(summary));
                    }
                }
                _ => {}
            },
            _ => {
                if let Ok(v) = serde_json::to_value(item) {
                    let s = v.to_string();
                    texts.push(s.clone());
                    blocks.push(ContentBlock::Text(s));
                }
            }
        }
    }

    let structured_json = result.structured_content.as_ref().map(Value::to_string);
    let meta_json = result
        .meta
        .as_ref()
        .and_then(|m| serde_json::to_string(m).ok());

    let text = if !texts.is_empty() {
        texts.join("\n")
    } else if let Some(structured) = &structured_json {
        structured.clone()
    } else if !blocks.is_empty() {
        format!("[{} content block(s)]", blocks.len())
    } else {
        String::new()
    };

    ToolOutput {
        text,
        blocks,
        structured_json,
        meta_json,
        is_error: result.is_error.unwrap_or(false),
    }
}

/// Simple glob matcher supporting `*` (any sequence) and `?` (single char).
pub fn glob_matches(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star_p, mut star_t) = (None, 0usize);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_p = Some(pi);
            pi += 1;
            star_t = ti;
        } else if let Some(sp) = star_p {
            pi = sp + 1;
            star_t += 1;
            ti = star_t;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn event_hub_bounds_buffer_and_drains_filtered() {
        let hub = McpEventHub::new();
        for i in 0..300 {
            hub.push(
                if i % 2 == 0 { "a" } else { "b" }.to_owned(),
                McpEvent {
                    id: format!("e{i}"),
                    channel: "alerts".to_owned(),
                    data: json!({"n": i}),
                    timestamp: None,
                },
            );
        }
        assert_eq!(hub.len(), MAX_BUFFERED_EVENTS);
        let a = hub.drain(Some("a"), Some("alerts"));
        assert_eq!(a.len(), MAX_BUFFERED_EVENTS / 2);
        assert_eq!(hub.len(), MAX_BUFFERED_EVENTS / 2);
    }

    #[test]
    fn materialize_refuses_to_shadow_bundled_skill() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("bundled")).unwrap();
        assert!(
            materialize_mcp_skill(
                dir.path(),
                "srv",
                "bundled",
                &[("SKILL.md".into(), b"x".to_vec())]
            )
            .is_err()
        );
        let dest = materialize_mcp_skill(
            dir.path(),
            "srv",
            "remote",
            &[("SKILL.md".into(), b"hello".to_vec())],
        )
        .unwrap();
        assert_eq!(
            std::fs::read_to_string(dest.join("SKILL.md")).unwrap(),
            "hello"
        );
    }

    #[test]
    fn glob_matches_wildcards() {
        assert!(glob_matches("*", "anything"));
        assert!(glob_matches("search_*", "search_web"));
        assert!(!glob_matches("search_*", "get_web"));
        assert!(glob_matches("*_mutate", "hardcover_mutate"));
        assert!(glob_matches("a?c", "abc"));
        assert!(!glob_matches("a?c", "abbc"));
    }
}
