//! Model providers for the two dialects `--api` accepts, mapped to the host's
//! [`ModelProvider`] hook.
//!
//! Both providers POST a chat completion and read the reply as server-sent
//! events, so tokens surface as [`ModelDelta`]s while the model is still
//! generating. The wire formats differ in frame layout; the mapping to
//! `molecule:model` is shared.

use std::sync::Arc;

use futures::{StreamExt, stream};
use molecule_host::bindings::molecule::model::chat::{DeltaKind as ModelDeltaKind, ErrorKind};
use molecule_host::hooks::{
    ChatRequest, Completion, ContentBlock, Message, ModelCompletionStream, ModelDelta,
    ModelFailure, ModelProvider, Role, ToolCall, ToolSpec, Usage,
};

/// How long a request may take to connect. The stream itself has no total
/// deadline: generations run for minutes, so only the idle time between bytes
/// is bounded.
const CONNECT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);
/// How long the stream may stay silent before it is considered stalled.
const READ_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(300);
/// Anthropic requires `max_tokens` on every request; this is the stand-in when
/// the agent did not pick one.
const DEFAULT_MAX_TOKENS: u32 = 8192;

/// A client for the providers: rustls for TLS, generous idle time for long
/// generations.
pub fn client() -> anyhow::Result<reqwest::Client> {
    Ok(reqwest::Client::builder()
        .use_rustls_tls()
        .connect_timeout(CONNECT_TIMEOUT)
        .read_timeout(READ_TIMEOUT)
        .build()?)
}

/// Sent as the `model` field when no `--model-name` or config `name` is set;
/// endpoints that serve a single model accept any name here.
const DEFAULT_MODEL_NAME: &str = "default";

/// Builds the provider `config` describes: `api` picks the dialect and the
/// request shape, `api_key_env` names the environment variable holding the key.
pub fn provider(
    client: reqwest::Client,
    url: &str,
    api: crate::config::Api,
    model_name: Option<String>,
    api_key_env: Option<&str>,
) -> anyhow::Result<Arc<dyn ModelProvider>> {
    let api_key = match api_key_env {
        Some(var) => Some(
            std::env::var(var)
                .map_err(|e| anyhow::anyhow!("api key environment variable {var}: {e}"))?,
        ),
        None => None,
    };
    Ok(provider_with_key(client, url, api, model_name, api_key))
}

/// Builds a provider from a key the embedder already holds.
///
/// Embedders that serve many runs at once hold a credential per run (a
/// per-task virtual key, say), which a process-wide environment variable
/// cannot carry. The key is sent as a bearer token and never reaches the guest.
pub fn provider_with_key(
    client: reqwest::Client,
    url: &str,
    api: crate::config::Api,
    model_name: Option<String>,
    api_key: Option<String>,
) -> Arc<dyn ModelProvider> {
    let model_name = model_name.unwrap_or_else(|| DEFAULT_MODEL_NAME.to_string());
    let base = url.trim_end_matches('/');
    match api {
        crate::config::Api::Openai => Arc::new(OpenAi {
            endpoint: format!("{base}/chat/completions"),
            model_name,
            api_key,
            client,
        }),
        crate::config::Api::Anthropic => {
            let endpoint = if base.ends_with("/v1") {
                format!("{base}/messages")
            } else {
                format!("{base}/v1/messages")
            };
            Arc::new(Anthropic {
                endpoint,
                model_name,
                api_key,
                client,
            })
        }
    }
}

/// The OpenAI-compatible dialect: `POST {url}/chat/completions`.
#[derive(Clone)]
struct OpenAi {
    endpoint: String,
    model_name: String,
    api_key: Option<String>,
    client: reqwest::Client,
}

#[async_trait::async_trait]
impl ModelProvider for OpenAi {
    fn model_name(&self) -> Option<&str> {
        Some(&self.model_name)
    }

    async fn complete(
        &self,
        request: ChatRequest,
    ) -> anyhow::Result<Box<dyn ModelCompletionStream>> {
        let mut body = serde_json::json!({
            "model": self.model_name,
            "messages": openai_messages(&request.messages),
            "stream": true,
            "stream_options": { "include_usage": true },
        });
        if let Some(key) = &request.cache_key {
            body["prompt_cache_key"] = serde_json::Value::String(key.clone());
        }
        if !request.tools.is_empty() {
            body["tools"] = openai_tools(&request.tools);
        }
        if let Some(effort) = &request.reasoning_effort
            && !effort.is_empty()
        {
            body["reasoning_effort"] = serde_json::Value::String(effort.clone());
        }
        let mut req = self
            .client
            .post(&self.endpoint)
            .header("Accept", "text/event-stream")
            .json(&body);
        if let Some(key) = &self.api_key {
            req = req.bearer_auth(key);
        }
        let response = check_status(req.send().await.map_err(network_error)?).await?;
        Ok(Box::new(SseStream::new(
            response.bytes_stream(),
            OpenAiWire,
        )))
    }
}

/// The Anthropic-compatible dialect: `POST {url}/v1/messages`.
#[derive(Clone)]
struct Anthropic {
    endpoint: String,
    model_name: String,
    api_key: Option<String>,
    client: reqwest::Client,
}

#[async_trait::async_trait]
impl ModelProvider for Anthropic {
    fn model_name(&self) -> Option<&str> {
        Some(&self.model_name)
    }

    async fn complete(
        &self,
        request: ChatRequest,
    ) -> anyhow::Result<Box<dyn ModelCompletionStream>> {
        let (system, messages) = anthropic_messages(&request.messages);
        let mut body = serde_json::json!({
            "model": self.model_name,
            "messages": messages,
            "max_tokens": request.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS),
            "stream": true,
        });
        if let Some(system) = system {
            body["system"] = system;
        }
        if !request.tools.is_empty() {
            body["tools"] = anthropic_tools(&request.tools);
        }
        if let Some(effort) = &request.reasoning_effort
            && !effort.is_empty()
        {
            let budget = match effort.as_str() {
                "low" => 2_048,
                "medium" => 8_192,
                "high" => 16_384,
                "max" => 32_768,
                _ => 8_192,
            };
            body["thinking"] = serde_json::json!({
                "type": "enabled",
                "budget_tokens": budget,
            });
        }
        let mut req = self
            .client
            .post(&self.endpoint)
            .header("Accept", "text/event-stream")
            .header("anthropic-version", "2023-06-01")
            .json(&body);
        if let Some(key) = &self.api_key {
            req = req.header("x-api-key", key);
        }
        let response = check_status(req.send().await.map_err(network_error)?).await?;
        Ok(Box::new(SseStream::new(
            response.bytes_stream(),
            AnthropicWire,
        )))
    }
}

/// A non-success reply becomes an error carrying the endpoint's own message:
/// the body is the only place a provider says why a request was refused.
async fn check_status(response: reqwest::Response) -> anyhow::Result<reqwest::Response> {
    if response.status().is_success() {
        return Ok(response);
    }
    let status = response.status();
    let body = response.text().await.unwrap_or_default();
    let message = format!("model endpoint returned {status}: {}", body.trim());
    let lower = body.to_ascii_lowercase();
    let kind = if status.as_u16() == 429 {
        ErrorKind::Throttled
    } else if lower.contains("context_length")
        || lower.contains("context length")
        || lower.contains("prompt is too long")
    {
        ErrorKind::Overflow
    } else {
        ErrorKind::Other
    };
    Err(ModelFailure {
        kind,
        message,
        partial_text: None,
    }
    .into())
}

fn network_error(error: impl std::fmt::Display) -> anyhow::Error {
    ModelFailure {
        kind: ErrorKind::Network,
        message: error.to_string(),
        partial_text: None,
    }
    .into()
}

fn openai_tools(tools: &[ToolSpec]) -> serde_json::Value {
    serde_json::Value::Array(
        tools
            .iter()
            .map(|t| {
                serde_json::json!({
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": loose_json(&t.parameters_json),
                    },
                })
            })
            .collect(),
    )
}

fn anthropic_tools(tools: &[ToolSpec]) -> serde_json::Value {
    serde_json::Value::Array(
        tools
            .iter()
            .map(|t| {
                serde_json::json!({
                    "name": t.name,
                    "description": t.description,
                    "input_schema": loose_json(&t.parameters_json),
                })
            })
            .collect(),
    )
}

/// Embeds a schema string into a request as JSON. A schema that does not parse
/// rides as a string, so the model still sees the same text.
fn loose_json(text: &str) -> serde_json::Value {
    serde_json::from_str(text).unwrap_or_else(|_| serde_json::Value::String(text.to_string()))
}

fn openai_blocks_value(fallback_text: &str, blocks: &[ContentBlock]) -> serde_json::Value {
    let mut parts = Vec::with_capacity(blocks.len() + 1);
    if !fallback_text.is_empty() {
        parts.push(serde_json::json!({ "type": "text", "text": fallback_text }));
    }
    for block in blocks {
        match block {
            ContentBlock::Text(t) => {
                if !t.is_empty() && t != fallback_text {
                    parts.push(serde_json::json!({ "type": "text", "text": t }));
                }
            }
            ContentBlock::Image(img) => {
                parts.push(serde_json::json!({
                    "type": "image_url",
                    "image_url": {
                        "url": format!("data:{};base64,{}", img.mime_type, img.data_base64),
                    },
                }));
            }
            ContentBlock::ImageRef(img_ref) => {
                parts.push(serde_json::json!({
                    "type": "text",
                    "text": format!("[image unavailable: {} ({} bytes)]", img_ref.mime_type, img_ref.bytes),
                }));
            }
            ContentBlock::Audio(aud) => {
                let format = aud.mime_type.rsplit('/').next().unwrap_or("wav");
                parts.push(serde_json::json!({
                    "type": "input_audio",
                    "input_audio": {
                        "data": aud.data_base64,
                        "format": format,
                    },
                }));
            }
            ContentBlock::ResourceLink(res) => {
                parts.push(serde_json::json!({
                    "type": "text",
                    "text": format!("[resource: {} ({})]", res.name.as_deref().unwrap_or(&res.uri), res.uri),
                }));
            }
        }
    }
    serde_json::Value::Array(parts)
}

fn anthropic_blocks_value(fallback_text: &str, blocks: &[ContentBlock]) -> serde_json::Value {
    let mut parts = Vec::with_capacity(blocks.len() + 1);
    if !fallback_text.is_empty() {
        parts.push(serde_json::json!({ "type": "text", "text": fallback_text }));
    }
    for block in blocks {
        match block {
            ContentBlock::Text(t) => {
                if !t.is_empty() && t != fallback_text {
                    parts.push(serde_json::json!({ "type": "text", "text": t }));
                }
            }
            ContentBlock::Image(img) => {
                parts.push(serde_json::json!({
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": img.mime_type,
                        "data": img.data_base64,
                    },
                }));
            }
            ContentBlock::ImageRef(img_ref) => {
                parts.push(serde_json::json!({
                    "type": "text",
                    "text": format!("[image unavailable: {} ({} bytes)]", img_ref.mime_type, img_ref.bytes),
                }));
            }
            ContentBlock::Audio(aud) => {
                parts.push(serde_json::json!({
                    "type": "text",
                    "text": format!("[audio: {}, {} base64 bytes]", aud.mime_type, aud.data_base64.len()),
                }));
            }
            ContentBlock::ResourceLink(res) => {
                parts.push(serde_json::json!({
                    "type": "text",
                    "text": format!("[resource: {} ({})]", res.name.as_deref().unwrap_or(&res.uri), res.uri),
                }));
            }
        }
    }
    serde_json::Value::Array(parts)
}

fn openai_messages(messages: &[Message]) -> serde_json::Value {
    serde_json::Value::Array(
        messages
            .iter()
            .filter_map(|m| {
                match m.role {
                Role::System => Some(serde_json::json!({ "role": "system", "content": m.content })),
                Role::User => Some(serde_json::json!({ "role": "user", "content": m.content })),
                Role::Assistant => {
                    let mut msg = serde_json::json!({ "role": "assistant" });
                    if !m.content.is_empty() {
                        msg["content"] = serde_json::Value::String(m.content.clone());
                    }
                    if !m.tool_calls.is_empty() {
                        msg["tool_calls"] = serde_json::Value::Array(
                            m.tool_calls
                                .iter()
                                .map(|c| {
                                    serde_json::json!({
                                        "id": c.id,
                                        "type": "function",
                                        "function": {
                                            "name": c.name,
                                            "arguments": c.args_json,
                                        },
                                    })
                                })
                                .collect(),
                        );
                    }
                    Some(msg)
                }
                // A tool-role message without the call it answers cannot be
                // addressed; dropping it beats sending a request the provider
                // refuses wholesale.
                Role::Tool => m.tool_call_id.as_ref().map(|id| {
                    let content = if m.blocks.is_empty() {
                        serde_json::Value::String(m.content.clone())
                    } else {
                        openai_blocks_value(&m.content, &m.blocks)
                    };
                    serde_json::json!({ "role": "tool", "tool_call_id": id, "content": content })
                }),
            }
            })
            .collect(),
    )
}

/// Anthropic takes the system prompt out of band and has no `tool` role:
/// observations ride as `user` turns carrying the tool result they answer.
/// The API wants every result for one assistant turn in the single user
/// message that follows it, so consecutive tool messages share one turn.
fn anthropic_messages(messages: &[Message]) -> (Option<serde_json::Value>, serde_json::Value) {
    let is_tool = |m: &Message| matches!(m.role, Role::Tool);
    let mut system = None;
    let mut out = Vec::new();
    for group in messages.chunk_by(|a, b| is_tool(a) == is_tool(b)) {
        if is_tool(&group[0]) {
            let results: Vec<_> = group
                .iter()
                .map(|m| {
                    let content = if m.blocks.is_empty() {
                        serde_json::Value::String(m.content.clone())
                    } else {
                        anthropic_blocks_value(&m.content, &m.blocks)
                    };
                    serde_json::json!({
                        "type": "tool_result",
                        "tool_use_id": m.tool_call_id.clone().unwrap_or_default(),
                        "content": content,
                    })
                })
                .collect();
            out.push(serde_json::json!({ "role": "user", "content": results }));
            continue;
        }
        for m in group {
            match m.role {
                Role::System => system = Some(serde_json::Value::String(m.content.clone())),
                Role::User => out.push(serde_json::json!({
                    "role": "user",
                    "content": m.content,
                })),
                Role::Assistant => {
                    let mut content = Vec::new();
                    if !m.content.is_empty() {
                        content.push(serde_json::json!({ "type": "text", "text": m.content }));
                    }
                    for c in &m.tool_calls {
                        content.push(serde_json::json!({
                            "type": "tool_use",
                            "id": c.id,
                            "name": c.name,
                            "input": loose_json(&c.args_json),
                        }));
                    }
                    out.push(serde_json::json!({ "role": "assistant", "content": content }));
                }
                Role::Tool => unreachable!("tool messages are grouped above"),
            }
        }
    }
    (system, serde_json::Value::Array(out))
}

/// What one SSE event maps to on the way to the guest.
enum Mapped {
    Delta(ModelDelta),
    Deltas(Vec<ModelDelta>),
    Nothing,
    /// The stream ends after this event, with the carried result.
    End(anyhow::Result<()>),
}

/// The accumulated reply, built from the events seen so far.
#[derive(Default)]
struct Accumulated {
    text: String,
    reasoning: String,
    tool_calls: Vec<ToolCall>,
    input_tokens: u64,
    output_tokens: u64,
    cached_input_tokens: Option<u64>,
    truncated: bool,
    /// One still-open call per stream position: Chat Completions streams
    /// parallel calls by `tool_calls[].index` (later fragments of a call omit
    /// its id and name), and Anthropic numbers its content blocks the same way.
    open_tools: std::collections::BTreeMap<u32, ToolCall>,
}

impl Accumulated {
    fn push_args_at(&mut self, block: u32, id: &str, name: &str, args: &str) {
        let call = self.open_tools.entry(block).or_insert_with(|| ToolCall {
            id: String::new(),
            name: String::new(),
            args_json: String::new(),
        });
        if !id.is_empty() {
            call.id = id.to_string();
        }
        if !name.is_empty() {
            call.name = name.to_string();
        }
        call.args_json.push_str(args);
    }

    fn close_tools(&mut self) {
        for (_, mut call) in std::mem::take(&mut self.open_tools) {
            if call.name.is_empty() {
                call.name = "tool".to_string();
            }
            self.tool_calls.push(call);
        }
    }

    fn completion(&mut self) -> Completion {
        self.close_tools();
        Completion {
            id: String::new(),
            message: Message {
                role: Role::Assistant,
                content: std::mem::take(&mut self.text),
                blocks: Vec::new(),
                reasoning: (!self.reasoning.is_empty())
                    .then(|| std::mem::take(&mut self.reasoning)),
                tool_calls: std::mem::take(&mut self.tool_calls),
                tool_call_id: None,
            },
            usage: Usage {
                input_tokens: self.input_tokens,
                output_tokens: self.output_tokens,
                cached_input_tokens: self.cached_input_tokens,
            },
        }
    }
}

/// One dialect's event mapping. Stateless: the stream owns the accumulation.
trait Wire: Send + Sync {
    fn event(&self, event: &str, data: &serde_json::Value, acc: &mut Accumulated) -> Mapped;
}

/// OpenAI chunk mapping: `choices[0].delta` carries `content`,
/// `reasoning_content` (or `reasoning`), or appended `tool_calls` fragments;
/// `usage` arrives on its own final chunk.
struct OpenAiWire;

impl Wire for OpenAiWire {
    fn event(&self, event: &str, data: &serde_json::Value, acc: &mut Accumulated) -> Mapped {
        if event == "done" {
            return Mapped::End(Ok(()));
        }
        if let Some(err) = data.get("error") {
            return Mapped::End(Err(anyhow::anyhow!("model error: {err}")));
        }
        if let Some(usage) = data.get("usage").filter(|u| !u.is_null()) {
            acc.input_tokens = usage.get("prompt_tokens").and_then(as_u64).unwrap_or(0);
            acc.output_tokens = usage.get("completion_tokens").and_then(as_u64).unwrap_or(0);
            acc.cached_input_tokens = usage
                .pointer("/prompt_tokens_details/cached_tokens")
                .and_then(as_u64);
        }
        let Some(choice) = data.get("choices").and_then(|c| c.get(0)) else {
            return Mapped::Nothing;
        };
        if choice.get("finish_reason").and_then(|v| v.as_str()) == Some("length") {
            acc.truncated = true;
        }
        let block = choice.get("index").and_then(as_u32).unwrap_or(0);
        // The whole chunk is consumed before any delta is returned: the
        // tool_calls array is a list of per-call fragments and content can
        // ride beside them, so an early return would drop the rest.
        let mut deltas = Vec::new();
        if let Some(calls) = choice
            .pointer("/delta/tool_calls")
            .and_then(|c| c.as_array())
        {
            for call in calls {
                let id = call.get("id").and_then(|v| v.as_str()).unwrap_or_default();
                let name = call
                    .pointer("/function/name")
                    .and_then(|v| v.as_str())
                    .unwrap_or_default();
                let args = call
                    .pointer("/function/arguments")
                    .and_then(|v| v.as_str())
                    .unwrap_or_default();
                if id.is_empty() && name.is_empty() && args.is_empty() {
                    continue;
                }
                let position = call.get("index").and_then(as_u32).unwrap_or(0);
                acc.push_args_at(position, id, name, args);
                if !args.is_empty() {
                    deltas.push(ModelDelta {
                        block: position,
                        kind: ModelDeltaKind::ToolArgs,
                        text: args.to_string(),
                    });
                }
            }
        }
        let reasoning = choice
            .pointer("/delta/reasoning_content")
            .or_else(|| choice.pointer("/delta/reasoning"))
            .and_then(|v| v.as_str())
            .unwrap_or_default();
        if !reasoning.is_empty() {
            acc.reasoning.push_str(reasoning);
            deltas.push(ModelDelta {
                block,
                kind: ModelDeltaKind::Reasoning,
                text: reasoning.to_string(),
            });
        }
        let text = choice
            .pointer("/delta/content")
            .and_then(|v| v.as_str())
            .unwrap_or_default();
        if !text.is_empty() {
            acc.text.push_str(text);
            deltas.push(ModelDelta {
                block,
                kind: ModelDeltaKind::Text,
                text: text.to_string(),
            });
        }
        if !deltas.is_empty() {
            return Mapped::Deltas(deltas);
        }
        match choice.get("finish_reason").and_then(|v| v.as_str()) {
            // The stream itself ends at `[DONE]` or on close; usage can arrive
            // in chunks after `finish_reason`, so neither ends the mapping.
            Some("stop") | Some("tool_calls") | Some("length") | None => Mapped::Nothing,
            Some(other) => Mapped::End(Err(anyhow::anyhow!(
                "model stopped early: finish_reason {other}"
            ))),
        }
    }
}

/// Anthropic event mapping: `message_start` / `content_block_*` /
/// `message_delta` / `message_stop`.
struct AnthropicWire;

impl Wire for AnthropicWire {
    fn event(&self, event: &str, data: &serde_json::Value, acc: &mut Accumulated) -> Mapped {
        if event == "error" {
            return Mapped::End(Err(anyhow::anyhow!(
                "model error: {}",
                data.get("error").map(|e| e.to_string()).unwrap_or_default()
            )));
        }
        match data.get("type").and_then(|v| v.as_str()) {
            Some("message_start") => {
                acc.input_tokens = data
                    .pointer("/message/usage/input_tokens")
                    .and_then(as_u64)
                    .unwrap_or(0);
                acc.cached_input_tokens = data
                    .pointer("/message/usage/cache_read_input_tokens")
                    .and_then(as_u64);
                acc.input_tokens = acc
                    .input_tokens
                    .saturating_add(acc.cached_input_tokens.unwrap_or(0))
                    .saturating_add(
                        data.pointer("/message/usage/cache_creation_input_tokens")
                            .and_then(as_u64)
                            .unwrap_or(0),
                    );
                Mapped::Nothing
            }
            Some("message_delta") => {
                acc.output_tokens = data
                    .pointer("/usage/output_tokens")
                    .and_then(as_u64)
                    .unwrap_or(0);
                if data.pointer("/delta/stop_reason").and_then(|v| v.as_str()) == Some("max_tokens")
                {
                    acc.truncated = true;
                }
                Mapped::Nothing
            }
            Some("content_block_start") => {
                let block = data.get("index").and_then(as_u32).unwrap_or(0);
                match data.pointer("/content_block/type").and_then(|v| v.as_str()) {
                    Some("tool_use") => {
                        let id = data
                            .pointer("/content_block/id")
                            .and_then(|v| v.as_str())
                            .unwrap_or_default();
                        let name = data
                            .pointer("/content_block/name")
                            .and_then(|v| v.as_str())
                            .unwrap_or_default();
                        if !id.is_empty() || !name.is_empty() {
                            acc.push_args_at(block, id, name, "");
                        }
                        Mapped::Nothing
                    }
                    Some("thinking") => thinking_delta(
                        acc,
                        block,
                        data.pointer("/content_block/thinking")
                            .and_then(|v| v.as_str())
                            .unwrap_or_default(),
                    ),
                    _ => Mapped::Nothing,
                }
            }
            Some("content_block_delta") => {
                let block = data.get("index").and_then(as_u32).unwrap_or(0);
                match data.pointer("/delta/type").and_then(|v| v.as_str()) {
                    Some("text_delta") => text_delta(
                        block,
                        data.pointer("/delta/text")
                            .and_then(|v| v.as_str())
                            .unwrap_or_default(),
                        acc,
                    ),
                    Some("thinking_delta") => thinking_delta(
                        acc,
                        block,
                        data.pointer("/delta/thinking")
                            .and_then(|v| v.as_str())
                            .unwrap_or_default(),
                    ),
                    Some("input_json_delta") => {
                        let args = data
                            .pointer("/delta/partial_json")
                            .and_then(|v| v.as_str())
                            .unwrap_or_default();
                        if args.is_empty() {
                            return Mapped::Nothing;
                        }
                        acc.push_args_at(block, "", "", args);
                        Mapped::Delta(ModelDelta {
                            block,
                            kind: ModelDeltaKind::ToolArgs,
                            text: args.to_string(),
                        })
                    }
                    _ => Mapped::Nothing,
                }
            }
            Some("message_stop") => Mapped::End(Ok(())),
            Some("error") => Mapped::End(Err(anyhow::anyhow!("model error: {data}"))),
            _ => Mapped::Nothing,
        }
    }
}

fn text_delta(block: u32, text: &str, acc: &mut Accumulated) -> Mapped {
    if text.is_empty() {
        return Mapped::Nothing;
    }
    acc.text.push_str(text);
    Mapped::Delta(ModelDelta {
        block,
        kind: ModelDeltaKind::Text,
        text: text.to_string(),
    })
}

fn thinking_delta(acc: &mut Accumulated, block: u32, text: &str) -> Mapped {
    if text.is_empty() {
        return Mapped::Nothing;
    }
    acc.reasoning.push_str(text);
    Mapped::Delta(ModelDelta {
        block,
        kind: ModelDeltaKind::Reasoning,
        text: text.to_string(),
    })
}

fn as_u64(value: &serde_json::Value) -> Option<u64> {
    value.as_u64()
}

fn as_u32(value: &serde_json::Value) -> Option<u32> {
    value.as_u64().and_then(|v| u32::try_from(v).ok())
}

/// An SSE frame: its `event:` field (empty when the server sent none) and its
/// parsed `data:` payload.
struct SseEvent {
    event: String,
    data: serde_json::Value,
}

/// Incremental SSE frame splitter: bytes in, complete frames out. Bytes stay
/// raw until a frame ends, so a multibyte character split across network
/// chunks decodes intact.
#[derive(Default)]
struct SseParser {
    buf: Vec<u8>,
    queue: std::collections::VecDeque<SseEvent>,
}

impl SseParser {
    fn feed(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
        while let Some(end) = find_frame_end(&self.buf) {
            let frame: Vec<u8> = self.buf.drain(..end).collect();
            if let Some(event) = parse_frame(&String::from_utf8_lossy(&frame)) {
                self.queue.push_back(event);
            }
        }
    }

    /// Parses whatever is left when the server closed without a final blank
    /// line.
    fn flush(&mut self) {
        if !self.buf.is_empty() {
            let frame = std::mem::take(&mut self.buf);
            if let Some(event) = parse_frame(&String::from_utf8_lossy(&frame)) {
                self.queue.push_back(event);
            }
        }
    }

    fn pop(&mut self) -> Option<SseEvent> {
        self.queue.pop_front()
    }
}

/// Index just past the first blank line — two adjacent line terminators — or
/// `None` while the frame is still partial.
fn find_frame_end(buf: &[u8]) -> Option<usize> {
    let mut i = 0;
    let mut broke = false;
    while i < buf.len() {
        let next = match buf[i] {
            b'\r' if buf.get(i + 1) == Some(&b'\n') => i + 2,
            b'\r' | b'\n' => i + 1,
            _ => {
                broke = false;
                i += 1;
                continue;
            }
        };
        if broke {
            return Some(next);
        }
        broke = true;
        i = next;
    }
    None
}

fn parse_frame(frame: &str) -> Option<SseEvent> {
    let mut event = String::new();
    let mut data: Vec<&str> = Vec::new();
    for line in frame.lines() {
        if let Some(rest) = line.strip_prefix("data:") {
            data.push(rest.strip_prefix(' ').unwrap_or(rest));
        } else if let Some(rest) = line.strip_prefix("event:") {
            event = rest.trim().to_string();
        }
        // Comments (`:`), `id:`, `retry:` and unknown fields are ignored.
    }
    let text = data.join("\n");
    if text.is_empty() {
        return None;
    }
    if text == "[DONE]" {
        return Some(SseEvent {
            event: "done".to_string(),
            data: serde_json::Value::Null,
        });
    }
    // An event whose payload is not JSON carries nothing this layer maps;
    // comment-only keep-alives land here too.
    let data = serde_json::from_str(&text).unwrap_or(serde_json::Value::Null);
    Some(SseEvent { event, data })
}

/// Reads one provider stream: SSE frames in, mapped deltas and a completion
/// out. `finish` drains what is left, so a guest that never calls `next` still
/// gets a completion.
struct SseStream<W: Wire> {
    bytes: tokio::sync::Mutex<stream::BoxStream<'static, anyhow::Result<Vec<u8>>>>,
    parser: SseParser,
    wire: W,
    acc: Accumulated,
    done: bool,
    pending: std::collections::VecDeque<ModelDelta>,
    /// A failure that ended the stream early, from the server or the
    /// connection; re-raised by `finish`.
    error: Option<anyhow::Error>,
}

impl<W: Wire> SseStream<W> {
    fn new<E>(
        bytes: impl futures::Stream<Item = Result<bytes::Bytes, E>> + Send + 'static,
        wire: W,
    ) -> Self
    where
        E: std::error::Error + Send + Sync + 'static,
    {
        let bytes = bytes
            .map(|chunk| chunk.map(|b| b.to_vec()).map_err(network_error))
            .boxed();
        Self {
            bytes: tokio::sync::Mutex::new(bytes),
            parser: SseParser::default(),
            wire,
            acc: Accumulated::default(),
            done: false,
            pending: Default::default(),
            error: None,
        }
    }

    /// Next event, buffering bytes until one frame is complete. A transport
    /// failure ends the stream and is kept in `self.error`: the host reads a
    /// `next_delta` error as end-of-deltas, so `finish` must be the one to
    /// re-raise it.
    async fn next_event(&mut self) -> Option<SseEvent> {
        if let Some(event) = self.parser.pop() {
            return Some(event);
        }
        let bytes = self.bytes.get_mut();
        while let Some(chunk) = bytes.next().await {
            match chunk {
                Ok(chunk) => self.parser.feed(&chunk),
                Err(err) => {
                    self.error = Some(err);
                    return None;
                }
            }
            if let Some(event) = self.parser.pop() {
                return Some(event);
            }
        }
        self.parser.flush();
        self.parser.pop()
    }
}

#[async_trait::async_trait]
impl<W: Wire> ModelCompletionStream for SseStream<W> {
    async fn next_delta(&mut self) -> anyhow::Result<Option<ModelDelta>> {
        loop {
            if let Some(delta) = self.pending.pop_front() {
                return Ok(Some(delta));
            }
            if self.done {
                return Ok(None);
            }
            let Some(event) = self.next_event().await else {
                self.done = true;
                return Ok(None);
            };
            match self.wire.event(&event.event, &event.data, &mut self.acc) {
                Mapped::Delta(delta) => return Ok(Some(delta)),
                Mapped::Deltas(deltas) => self.pending.extend(deltas),
                Mapped::Nothing => continue,
                Mapped::End(result) => {
                    self.done = true;
                    if let Err(err) = result {
                        self.error = Some(err);
                        return Ok(None);
                    }
                }
            }
        }
    }

    async fn finish(&mut self) -> anyhow::Result<Completion> {
        if !self.done {
            self.done = true;
            while let Some(event) = self.next_event().await {
                match self.wire.event(&event.event, &event.data, &mut self.acc) {
                    Mapped::End(Ok(())) => break,
                    Mapped::End(Err(err)) => {
                        self.error = Some(err);
                        break;
                    }
                    _ => continue,
                }
            }
        }
        match self.error.take() {
            Some(err) => Err(err),
            None if self.acc.truncated => Err(ModelFailure {
                kind: ErrorKind::Truncated,
                message: "model stopped at its output limit".to_string(),
                partial_text: Some(std::mem::take(&mut self.acc.text)),
            }
            .into()),
            None => Ok(self.acc.completion()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feed(parser: &mut SseParser, text: &str) -> Vec<(String, serde_json::Value)> {
        parser.feed(text.as_bytes());
        let mut out = Vec::new();
        while let Some(event) = parser.pop() {
            out.push((event.event, event.data));
        }
        out
    }

    #[test]
    fn test_a_frame_split_across_chunks_reassembles_into_one_event() {
        let mut parser = SseParser::default();
        assert!(
            feed(&mut parser, "data: {\"a\"").is_empty(),
            "partial frame yields nothing"
        );
        let events = feed(&mut parser, ": 1}\n\ndata: {\"b\": 2}\n\n");
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].1, serde_json::json!({ "a": 1 }));
        assert_eq!(events[1].1, serde_json::json!({ "b": 2 }));
    }

    #[test]
    fn test_crlf_frames_and_event_fields() {
        let mut parser = SseParser::default();
        let events = feed(
            &mut parser,
            "event: content_block_delta\r\ndata: {\"x\":1}\r\n\r\n",
        );
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].0, "content_block_delta");
        assert_eq!(events[0].1, serde_json::json!({ "x": 1 }));
    }

    #[test]
    fn test_done_sentinel_and_comments() {
        let mut parser = SseParser::default();
        let events = feed(&mut parser, ": keep-alive\n\ndata: [DONE]\n\n");
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].0, "done");
    }

    #[test]
    fn test_flush_parses_a_trailing_frame_without_blank_line() {
        let mut parser = SseParser::default();
        assert!(feed(&mut parser, "data: {\"last\":true}\n").is_empty());
        parser.flush();
        assert_eq!(
            parser.pop().expect("trailing frame").data,
            serde_json::json!({ "last": true })
        );
    }

    /// Drives one wire mapping over raw SSE text, delivered in 7-byte chunks
    /// so frame-splitting logic is exercised too.
    async fn run_wire<W: Wire>(
        wire: W,
        text: &str,
    ) -> (Vec<ModelDelta>, anyhow::Result<Completion>) {
        let chunks: Vec<reqwest::Result<bytes::Bytes>> = text
            .as_bytes()
            .chunks(7)
            .map(|c| Ok(bytes::Bytes::copy_from_slice(c)))
            .collect();
        let mut stream = SseStream::new(futures::stream::iter(chunks), wire);
        let mut deltas = Vec::new();
        while let Some(delta) = stream.next_delta().await.expect("next delta") {
            deltas.push(delta);
        }
        let completion = stream.finish().await;
        (deltas, completion)
    }

    #[tokio::test]
    async fn provider_output_limits_return_partial_text() {
        let cases = [
            (
                true,
                concat!(
                    "data: {\"choices\":[{\"delta\":{\"content\":\"partial\"},\"finish_reason\":\"length\"}]}\n\n",
                    "data: [DONE]\n\n",
                ),
            ),
            (
                false,
                concat!(
                    "data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"partial\"}}\n\n",
                    "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"max_tokens\"}}\n\n",
                    "data: {\"type\":\"message_stop\"}\n\n",
                ),
            ),
        ];
        for (openai, sse) in cases {
            let (_, result) = if openai {
                run_wire(OpenAiWire, sse).await
            } else {
                run_wire(AnthropicWire, sse).await
            };
            let error = result.unwrap_err();
            let failure = error.downcast_ref::<ModelFailure>().unwrap();
            assert!(matches!(failure.kind, ErrorKind::Truncated));
            assert_eq!(failure.partial_text.as_deref(), Some("partial"));
        }
    }

    #[tokio::test]
    async fn provider_cached_input_usage_is_reported() {
        let (_, openai) = run_wire(OpenAiWire, "data: {\"usage\":{\"prompt_tokens\":20,\"prompt_tokens_details\":{\"cached_tokens\":12}}}\n\ndata: [DONE]\n\n").await;
        assert_eq!(openai.unwrap().usage.cached_input_tokens, Some(12));
        let (_, anthropic) = run_wire(AnthropicWire, "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":8,\"cache_read_input_tokens\":12}}}\n\ndata: {\"type\":\"message_stop\"}\n\n").await;
        assert_eq!(anthropic.unwrap().usage.cached_input_tokens, Some(12));
    }

    #[tokio::test]
    async fn test_openai_text_deltas_accumulate_into_the_completion() {
        let sse = concat!(
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hel\"}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"lo\"}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
            "data: {\"usage\":{\"prompt_tokens\":11,\"completion_tokens\":7}}\n\n",
            "data: [DONE]\n\n",
        );
        let (deltas, completion) = run_wire(OpenAiWire, sse).await;
        assert_eq!(deltas.len(), 2, "only content maps to deltas: {deltas:?}");
        assert_eq!(deltas[0].text, "Hel");
        assert_eq!(deltas[1].text, "lo");
        let completion = completion.expect("completion");
        assert_eq!(completion.message.content, "Hello");
        assert!(completion.message.tool_calls.is_empty());
        assert_eq!(completion.usage.input_tokens, 11);
        assert_eq!(completion.usage.output_tokens, 7);
    }

    #[tokio::test]
    async fn test_openai_tool_call_fragments_reassemble() {
        let sse = concat!(
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call-1\",\"function\":{\"name\":\"bash\",\"arguments\":\"\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"{\\\"command\\\":\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"ls\\\"}\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: [DONE]\n\n",
        );
        let (deltas, completion) = run_wire(OpenAiWire, sse).await;
        assert_eq!(
            deltas.iter().map(|d| d.text.as_str()).collect::<Vec<_>>(),
            vec!["{\"command\":", "\"ls\"}"]
        );
        let completion = completion.expect("completion");
        assert_eq!(completion.message.tool_calls.len(), 1);
        let call = &completion.message.tool_calls[0];
        assert_eq!(call.id, "call-1");
        assert_eq!(call.name, "bash");
        assert_eq!(call.args_json, "{\"command\":\"ls\"}");
    }

    /// Chat Completions streams parallel calls by `tool_calls[].index`:
    /// only the opening fragment carries `id` and `function.name`; every later
    /// fragment carries just its index and the next slice of arguments.
    #[tokio::test]
    async fn test_openai_parallel_tool_calls_reassemble_by_index() {
        let sse = concat!(
            // Call A opens on index 0.
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call-a\",\"type\":\"function\",\"function\":{\"name\":\"bash\",\"arguments\":\"\"}}]}}]}\n\n",
            // Call B opens on index 1 while A is still open.
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":1,\"id\":\"call-b\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"\"}}]}}]}\n\n",
            // Later fragments omit the id and name, and interleave.
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":1,\"function\":{\"arguments\":\"{\\\"path\\\":\\\"s\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"{\\\"command\\\":\\\"ls\\\"}\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":1,\"function\":{\"arguments\":\"rc\\\"}\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: [DONE]\n\n",
        );
        let (deltas, completion) = run_wire(OpenAiWire, sse).await;
        assert_eq!(
            deltas.iter().map(|d| d.text.as_str()).collect::<Vec<_>>(),
            vec!["{\"path\":\"s", "{\"command\":\"ls\"}", "rc\"}"],
            "every fragment surfaces: {deltas:?}"
        );
        let completion = completion.expect("completion");
        assert_eq!(
            completion.message.tool_calls.len(),
            2,
            "both parallel calls survive: {:?}",
            completion.message.tool_calls
        );
        let a = &completion.message.tool_calls[0];
        assert_eq!((a.id.as_str(), a.name.as_str()), ("call-a", "bash"));
        assert_eq!(a.args_json, "{\"command\":\"ls\"}");
        let b = &completion.message.tool_calls[1];
        assert_eq!((b.id.as_str(), b.name.as_str()), ("call-b", "read_file"));
        assert_eq!(b.args_json, "{\"path\":\"src\"}");
    }

    /// One schema-legal chunk may carry several tool_calls entries and content
    /// at once; every entry is accumulated and the text is not dropped.
    #[tokio::test]
    async fn test_openai_chunk_carrying_two_calls_and_content_finishes_all() {
        let sse = concat!(
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"calling\",\"tool_calls\":[",
            "{\"index\":0,\"id\":\"call-1\",\"type\":\"function\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"a\\\":1}\"}},",
            "{\"index\":1,\"id\":\"call-2\",\"type\":\"function\",\"function\":{\"name\":\"glob\",\"arguments\":\"{\\\"b\\\":2}\"}}",
            "]}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: [DONE]\n\n",
        );
        let (deltas, completion) = run_wire(OpenAiWire, sse).await;
        assert_eq!(
            deltas.iter().map(|d| d.kind).collect::<Vec<_>>(),
            vec![
                ModelDeltaKind::ToolArgs,
                ModelDeltaKind::ToolArgs,
                ModelDeltaKind::Text
            ],
            "the call ids surface before the text: {deltas:?}"
        );
        let completion = completion.expect("completion");
        assert_eq!(completion.message.content, "calling");
        let calls: Vec<_> = completion
            .message
            .tool_calls
            .iter()
            .map(|c| (c.id.as_str(), c.name.as_str(), c.args_json.as_str()))
            .collect();
        assert_eq!(
            calls,
            vec![
                ("call-1", "bash", "{\"a\":1}"),
                ("call-2", "glob", "{\"b\":2}"),
            ],
            "both entries in the chunk survive: {:?}",
            completion.message.tool_calls
        );
    }

    #[tokio::test]
    async fn test_openai_error_event_fails_the_completion() {
        let sse = "data: {\"error\":{\"message\":\"rate limited\"}}\n\n";
        let (deltas, completion) = run_wire(OpenAiWire, sse).await;
        assert!(deltas.is_empty());
        let err = completion.expect_err("error event must fail");
        assert!(format!("{err:#}").contains("rate limited"), "{err:#}");
    }

    #[tokio::test]
    async fn test_openai_reasoning_maps_to_reasoning_deltas() {
        let sse = concat!(
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"think\"}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"act\"}}]}\n\n",
            "data: [DONE]\n\n",
        );
        let (deltas, completion) = run_wire(OpenAiWire, sse).await;
        assert_eq!(
            deltas.iter().map(|d| d.kind).collect::<Vec<_>>(),
            vec![ModelDeltaKind::Reasoning, ModelDeltaKind::Text]
        );
        let completion = completion.expect("completion");
        assert_eq!(completion.message.reasoning.as_deref(), Some("think"));
        assert_eq!(completion.message.content, "act");
    }

    #[tokio::test]
    async fn test_anthropic_blocks_map_to_deltas_and_tool_calls() {
        let sse = r##"event: message_start
data: {"type":"message_start","message":{"id":"m1","usage":{"input_tokens":5}}}

event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"fixing"}}

event: content_block_start
data: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"tu-9","name":"bash"}}

event: content_block_delta
data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"command\": "}}

event: content_block_delta
data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"\"ls\"}"}}

event: content_block_stop
data: {"type":"content_block_stop","index":1}

event: message_delta
data: {"type":"message_delta","usage":{"output_tokens":3}}

event: message_stop
data: {"type":"message_stop"}
"##;
        let (deltas, completion) = run_wire(AnthropicWire, sse).await;
        assert_eq!(deltas.len(), 3, "text plus two arg fragments: {deltas:?}");
        assert_eq!(deltas[0].block, 0);
        assert_eq!(deltas[0].kind, ModelDeltaKind::Text);
        assert_eq!(deltas[1].block, 1);
        assert_eq!(deltas[1].kind, ModelDeltaKind::ToolArgs);
        let completion = completion.expect("completion");
        assert_eq!(completion.message.content, "fixing");
        assert_eq!(completion.message.tool_calls.len(), 1);
        let call = &completion.message.tool_calls[0];
        assert_eq!(call.id, "tu-9");
        assert_eq!(call.name, "bash");
        assert_eq!(call.args_json, "{\"command\": \"ls\"}");
        assert_eq!(completion.usage.input_tokens, 5);
        assert_eq!(completion.usage.output_tokens, 3);
    }

    #[tokio::test]
    async fn test_anthropic_thinking_maps_to_reasoning_deltas() {
        let sse = concat!(
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\"}}\n\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"hmm\"}}\n\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"so\"}}\n\n",
            "data: {\"type\":\"message_stop\"}\n\n",
        );
        let (deltas, completion) = run_wire(AnthropicWire, sse).await;
        assert_eq!(
            deltas.iter().map(|d| d.kind).collect::<Vec<_>>(),
            vec![ModelDeltaKind::Reasoning, ModelDeltaKind::Text]
        );
        let completion = completion.expect("completion");
        assert_eq!(completion.message.reasoning.as_deref(), Some("hmm"));
        assert_eq!(completion.message.content, "so");
    }

    #[tokio::test]
    async fn test_anthropic_error_event_fails_the_completion() {
        let sse =
            "event: error\ndata: {\"type\":\"error\",\"error\":{\"message\":\"overloaded\"}}\n\n";
        let (_, completion) = run_wire(AnthropicWire, sse).await;
        let err = completion.expect_err("error event must fail");
        assert!(format!("{err:#}").contains("overloaded"), "{err:#}");
    }

    /// A body cut off mid-generation must fail the completion. The host reads
    /// a `next_delta` error as end-of-deltas and the guest then calls `finish`,
    /// so the error has to resurface there; otherwise the partial tool call
    /// would run as if the turn had completed.
    #[tokio::test]
    async fn test_transport_error_mid_tool_call_fails_the_completion() {
        let chunks: Vec<Result<bytes::Bytes, std::io::Error>> = vec![
            Ok(bytes::Bytes::from_static(
                b"data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call-1\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\"}}]}}]}\n\n",
            )),
            Err(std::io::Error::other("connection reset mid-body")),
        ];
        let mut stream = SseStream::new(futures::stream::iter(chunks), OpenAiWire);
        while stream.next_delta().await.ok().flatten().is_some() {}
        let err = stream
            .finish()
            .await
            .expect_err("a cut-off body must fail the completion");
        assert!(
            format!("{err:#}").contains("connection reset mid-body"),
            "{err:#}"
        );
    }

    #[test]
    fn test_openai_request_messages_cover_every_role() {
        let messages = vec![
            Message {
                role: Role::System,
                content: "sys".to_string(),
                blocks: Vec::new(),
                reasoning: None,
                tool_calls: vec![],
                tool_call_id: None,
            },
            Message {
                role: Role::Assistant,
                content: "calling".to_string(),
                blocks: Vec::new(),
                reasoning: None,
                tool_calls: vec![ToolCall {
                    id: "c1".to_string(),
                    name: "bash".to_string(),
                    args_json: "{}".to_string(),
                }],
                tool_call_id: None,
            },
            Message {
                role: Role::Tool,
                content: "out".to_string(),
                blocks: Vec::new(),
                reasoning: None,
                tool_calls: vec![],
                tool_call_id: Some("c1".to_string()),
            },
        ];
        let body = openai_messages(&messages);
        assert_eq!(
            body,
            serde_json::json!([
                { "role": "system", "content": "sys" },
                { "role": "assistant", "content": "calling", "tool_calls": [{
                    "id": "c1", "type": "function",
                    "function": { "name": "bash", "arguments": "{}" }
                }] },
                { "role": "tool", "tool_call_id": "c1", "content": "out" },
            ])
        );
    }

    #[test]
    fn test_anthropic_request_messages_cover_every_role() {
        let messages = vec![
            Message {
                role: Role::System,
                content: "sys".to_string(),
                blocks: Vec::new(),
                reasoning: None,
                tool_calls: vec![],
                tool_call_id: None,
            },
            Message {
                role: Role::Assistant,
                content: "calling".to_string(),
                blocks: Vec::new(),
                reasoning: None,
                tool_calls: vec![ToolCall {
                    id: "c1".to_string(),
                    name: "bash".to_string(),
                    args_json: "{\"x\":1}".to_string(),
                }],
                tool_call_id: None,
            },
            Message {
                role: Role::Tool,
                content: "out".to_string(),
                blocks: Vec::new(),
                reasoning: None,
                tool_calls: vec![],
                tool_call_id: Some("c1".to_string()),
            },
        ];
        let (system, body) = anthropic_messages(&messages);
        assert_eq!(system, Some(serde_json::json!("sys")));
        assert_eq!(
            body,
            serde_json::json!([
                { "role": "assistant", "content": [
                    { "type": "text", "text": "calling" },
                    { "type": "tool_use", "id": "c1", "name": "bash", "input": { "x": 1 } }
                ] },
                { "role": "user", "content": [
                    { "type": "tool_result", "tool_use_id": "c1", "content": "out" }
                ] },
            ])
        );
    }

    #[test]
    fn test_anthropic_parallel_tool_results_share_one_user_turn() {
        let call = |id: &str, name: &str| ToolCall {
            id: id.to_string(),
            name: name.to_string(),
            args_json: "{}".to_string(),
        };
        let result = |id: &str, content: &str| Message {
            role: Role::Tool,
            content: content.to_string(),
            blocks: Vec::new(),
            reasoning: None,
            tool_calls: vec![],
            tool_call_id: Some(id.to_string()),
        };
        let messages = vec![
            Message {
                role: Role::Assistant,
                content: String::new(),
                blocks: Vec::new(),
                reasoning: None,
                tool_calls: vec![call("c1", "read_file"), call("c2", "glob")],
                tool_call_id: None,
            },
            result("c1", "one"),
            result("c2", "two"),
        ];
        let (_, body) = anthropic_messages(&messages);
        assert_eq!(
            body,
            serde_json::json!([
                { "role": "assistant", "content": [
                    { "type": "tool_use", "id": "c1", "name": "read_file", "input": {} },
                    { "type": "tool_use", "id": "c2", "name": "glob", "input": {} },
                ] },
                { "role": "user", "content": [
                    { "type": "tool_result", "tool_use_id": "c1", "content": "one" },
                    { "type": "tool_result", "tool_use_id": "c2", "content": "two" },
                ] },
            ])
        );
    }

    #[test]
    fn test_multimodal_tool_result_blocks_encode_for_openai_and_anthropic() {
        let msg = Message {
            role: Role::Tool,
            content: "screenshot captured".to_string(),
            blocks: vec![ContentBlock::Image(molecule_host::hooks::ImageBlock {
                mime_type: "image/png".to_string(),
                data_base64: "AAAA".to_string(),
            })],
            reasoning: None,
            tool_calls: vec![],
            tool_call_id: Some("t1".to_string()),
        };
        let oai = openai_messages(std::slice::from_ref(&msg));
        assert_eq!(
            oai[0]["content"][1]["image_url"]["url"],
            serde_json::json!("data:image/png;base64,AAAA")
        );
        let (_, anth) = anthropic_messages(&[msg]);
        assert_eq!(
            anth[0]["content"][0]["content"][1],
            serde_json::json!({
                "type": "image",
                "source": { "type": "base64", "media_type": "image/png", "data": "AAAA" }
            })
        );
    }
}
