//! Model providers for the two dialects `--api` accepts, mapped to the host's
//! [`ModelProvider`] hook.
//!
//! Both providers POST a chat completion and read the reply as server-sent
//! events, so tokens surface as [`ModelDelta`]s while the model is still
//! generating. The wire formats differ in frame layout; the mapping to
//! `molecule:model` is shared.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use futures::{StreamExt, stream};
use molecule_host::bindings::molecule::model::chat::{DeltaKind as ModelDeltaKind, ErrorKind};
use molecule_host::hooks::{
    ChatRequest, Completion, ContentBlock, Message, ModelCompletionStream, ModelDelta,
    ModelFailure, ModelProvider, Role, ToolCall, ToolChoice, ToolSpec, Usage,
};

/// How long a request may take to connect. The stream itself has no total
/// deadline: generations run for minutes, so only the idle time between bytes
/// is bounded.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(60);
/// How long the stream may stay silent before it is considered stalled.
const READ_TIMEOUT: Duration = Duration::from_secs(300);
/// Default base backoff delay when retries are explicitly enabled.
const DEFAULT_RETRY_BASE_DELAY: Duration = Duration::from_millis(250);
/// Upper bound on any single retry sleep (including `Retry-After`).
const MAX_RETRY_DELAY: Duration = Duration::from_secs(30);
/// Anthropic requires `max_tokens` on every request; this is the stand-in when
/// the agent did not pick one.
const DEFAULT_MAX_TOKENS: u32 = 8192;
/// Minimum Anthropic thinking `budget_tokens` allowed by the Messages API.
const ANTHROPIC_THINKING_MIN_BUDGET: u32 = 1_024;
/// Minimum `max_tokens` required to enable Anthropic thinking cleanly
/// (`budget_tokens >= 1024` and `budget_tokens <= max_tokens / 2`).
const ANTHROPIC_THINKING_MIN_MAX_TOKENS: u32 = 2_048;
/// Safe upper cap on auto-sized `max_tokens` for Anthropic thinking models
/// (fits 64k-output Claude models while leaving generous output headroom).
const ANTHROPIC_THINKING_MAX_TOKENS_CAP: u32 = 64_000;
/// Maximum length (in Unicode scalar values) for OpenAI `prompt_cache_key`.
const OPENAI_PROMPT_CACHE_KEY_MAX_CHARS: usize = 64;
/// Strict maximum number of `cache_control` breakpoints allowed by Anthropic.
const ANTHROPIC_MAX_CACHE_BREAKPOINTS: usize = 4;

/// A client for the providers: rustls for TLS, generous idle time for long
/// generations.
pub fn client() -> anyhow::Result<reqwest::Client> {
    client_with_user_agent(&format!("molecule-cli/{}", env!("CARGO_PKG_VERSION")))
}

/// Builds a model HTTP client with a custom `User-Agent` header for attribution
/// in proxy/gateway telemetry.
pub fn client_with_user_agent(user_agent: &str) -> anyhow::Result<reqwest::Client> {
    Ok(reqwest::Client::builder()
        .use_rustls_tls()
        .user_agent(user_agent)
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

/// Builds a provider from a key the embedder already holds, with `max_retries = 0`
/// so host wrappers (such as Daimyo) own retries and failovers in a single layer.
///
/// Use [`HttpModelProvider::new`] with [`HttpModelProvider::with_max_retries`]
/// when standalone CLI callers want built-in jittered retries before the first delta.
pub fn provider_with_key(
    client: reqwest::Client,
    url: &str,
    api: crate::config::Api,
    model_name: Option<String>,
    api_key: Option<String>,
) -> Arc<dyn ModelProvider> {
    Arc::new(HttpModelProvider::new(
        client, url, api, model_name, api_key,
    ))
}

/// Configurable HTTP SSE [`ModelProvider`] supporting OpenAI and Anthropic
/// dialects. Retries default to `0` so embedders can own retries in one layer;
/// standalone callers may opt in via [`HttpModelProvider::with_max_retries`].
#[derive(Clone)]
pub struct HttpModelProvider {
    api: crate::config::Api,
    endpoint: String,
    model_name: String,
    api_key: Option<String>,
    client: reqwest::Client,
    max_retries: u32,
    retry_base_delay: Duration,
    user_agent: Option<String>,
}

impl HttpModelProvider {
    pub fn new(
        client: reqwest::Client,
        url: &str,
        api: crate::config::Api,
        model_name: Option<String>,
        api_key: Option<String>,
    ) -> Self {
        let model_name = model_name.unwrap_or_else(|| DEFAULT_MODEL_NAME.to_string());
        let base = url.trim_end_matches('/');
        let endpoint = match api {
            crate::config::Api::Openai => format!("{base}/chat/completions"),
            crate::config::Api::Anthropic => {
                if base.ends_with("/v1") {
                    format!("{base}/messages")
                } else {
                    format!("{base}/v1/messages")
                }
            }
        };
        Self {
            api,
            endpoint,
            model_name,
            api_key,
            client,
            max_retries: 0,
            retry_base_delay: DEFAULT_RETRY_BASE_DELAY,
            user_agent: None,
        }
    }

    /// Configures how many pre-first-delta retries to perform on retryable
    /// failures (`Throttled`, `Network`, or HTTP 5xx). Defaults to `0`.
    pub fn with_max_retries(mut self, max_retries: u32) -> Self {
        self.max_retries = max_retries;
        self
    }

    /// Sets the base backoff delay used between retry attempts.
    pub fn with_retry_base_delay(mut self, delay: Duration) -> Self {
        self.retry_base_delay = delay;
        self
    }

    /// Sets an explicit `User-Agent` header on every request sent by this provider.
    pub fn with_user_agent(mut self, user_agent: impl Into<String>) -> Self {
        self.user_agent = Some(user_agent.into());
        self
    }

    fn build_request_body(&self, request: &ChatRequest) -> serde_json::Value {
        match self.api {
            crate::config::Api::Openai => {
                let mut body = serde_json::json!({
                    "model": self.model_name,
                    "messages": openai_messages(&request.messages),
                    "stream": true,
                    "stream_options": { "include_usage": true },
                });
                if let Some(max_tokens) = request.max_tokens {
                    // OpenAI reasoning models reject the legacy key. Compatible
                    // gateways may still require it.
                    let key = if self.endpoint.starts_with("https://api.openai.com/") {
                        "max_completion_tokens"
                    } else {
                        "max_tokens"
                    };
                    body[key] = serde_json::Value::from(max_tokens);
                }
                if let Some(key) = &request.cache_key {
                    let clamped = clamp_prompt_cache_key(key);
                    if !clamped.is_empty() {
                        body["prompt_cache_key"] = serde_json::Value::String(clamped);
                    }
                }
                if !request.tools.is_empty() {
                    body["tools"] = openai_tools(&request.tools);
                    if matches!(request.tool_choice, ToolChoice::None) {
                        body["tool_choice"] = serde_json::Value::String("none".to_string());
                    }
                } else if has_tool_history(&request.messages) {
                    // Explicit empty `tools` when transcript contains prior tool
                    // calls/results so Anthropic/Bedrock OpenAI-compat proxies do
                    // not reject tool messages with missing `tools`.
                    body["tools"] = serde_json::Value::Array(Vec::new());
                }
                if let Some(effort) = &request.reasoning_effort
                    && !effort.is_empty()
                {
                    body["reasoning_effort"] = serde_json::Value::String(effort.clone());
                }
                body
            }
            crate::config::Api::Anthropic => {
                let (system, messages) = anthropic_messages(&request.messages);
                let (max_tokens, thinking_budget) = anthropic_thinking_config(
                    request.max_tokens,
                    request.reasoning_effort.as_deref(),
                );
                let mut body = serde_json::json!({
                    "model": self.model_name,
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "stream": true,
                });
                if let Some(system) = system {
                    body["system"] = system;
                }
                if !request.tools.is_empty() {
                    body["tools"] = anthropic_tools(&request.tools);
                    if matches!(request.tool_choice, ToolChoice::None) {
                        body["tool_choice"] = serde_json::json!({ "type": "none" });
                    }
                }
                // Newer Claude models reject manual thinking budgets, including
                // when adaptive thinking is always on.
                let version = self
                    .model_name
                    .strip_prefix("claude-")
                    .or_else(|| self.model_name.strip_prefix("claude/"))
                    .and_then(|name| name.split_once('-'));
                if let Some(effort) = request
                    .reasoning_effort
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    && let Some((_, version)) = version
                    && (version == "5"
                        || version.starts_with("5-")
                        || matches!(version, "4-7" | "4-8"))
                {
                    body["thinking"] = serde_json::json!({ "type": "adaptive" });
                    body["output_config"] = serde_json::json!({ "effort": effort });
                } else if let Some(budget) = thinking_budget {
                    body["thinking"] = serde_json::json!({
                        "type": "enabled",
                        "budget_tokens": budget,
                    });
                }
                apply_anthropic_cache_breakpoints(&mut body);
                body
            }
        }
    }

    async fn send_once(
        &self,
        body: &serde_json::Value,
    ) -> Result<reqwest::Response, (anyhow::Error, Option<Duration>)> {
        let mut req = self
            .client
            .post(&self.endpoint)
            .header("Accept", "text/event-stream")
            .json(body);
        if let Some(ua) = &self.user_agent {
            req = req.header(reqwest::header::USER_AGENT, ua);
        }
        match self.api {
            crate::config::Api::Openai => {
                if let Some(key) = &self.api_key {
                    req = req.bearer_auth(key);
                }
            }
            crate::config::Api::Anthropic => {
                req = req.header("anthropic-version", "2023-06-01");
                if let Some(key) = &self.api_key {
                    req = req.header("x-api-key", key);
                }
            }
        }
        let response = req.send().await.map_err(|e| (network_error(e), None))?;
        check_status(response).await
    }
}

#[async_trait::async_trait]
impl ModelProvider for HttpModelProvider {
    fn model_name(&self) -> Option<&str> {
        Some(&self.model_name)
    }

    async fn complete(
        &self,
        request: ChatRequest,
    ) -> anyhow::Result<Box<dyn ModelCompletionStream>> {
        let body = self.build_request_body(&request);
        let mut attempt = 0u32;
        let response = loop {
            match self.send_once(&body).await {
                Ok(resp) => break resp,
                Err((err, retry_after)) => {
                    let retryable = is_retryable_failure(&err);
                    if !retryable || attempt >= self.max_retries {
                        return Err(err);
                    }
                    let delay = compute_retry_delay(self.retry_base_delay, attempt, retry_after);
                    attempt += 1;
                    tokio::time::sleep(delay).await;
                }
            }
        };
        match self.api {
            crate::config::Api::Openai => Ok(Box::new(SseStream::new(
                response.bytes_stream(),
                OpenAiWire,
            ))),
            crate::config::Api::Anthropic => Ok(Box::new(SseStream::new(
                response.bytes_stream(),
                AnthropicWire,
            ))),
        }
    }
}

fn is_retryable_failure(err: &anyhow::Error) -> bool {
    err.downcast_ref::<ModelFailure>()
        .is_some_and(|f| matches!(f.kind, ErrorKind::Throttled | ErrorKind::Network))
}

fn compute_retry_delay(base: Duration, attempt: u32, retry_after: Option<Duration>) -> Duration {
    if let Some(explicit) = retry_after {
        return explicit.min(MAX_RETRY_DELAY);
    }
    let exp_mult = 1u32.checked_shl(attempt.min(10)).unwrap_or(1024);
    let raw = base.saturating_mul(exp_mult).min(MAX_RETRY_DELAY);
    let raw_ms = raw.as_millis().min(u128::from(u64::MAX)) as u64;
    if raw_ms == 0 {
        return Duration::ZERO;
    }
    // Equal jitter in [0.5 * raw, raw] without external RNG dependencies.
    static JITTER_SEQ: AtomicU64 = AtomicU64::new(1);
    let seed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.subsec_nanos() as u64)
        .unwrap_or(0)
        ^ JITTER_SEQ
            .fetch_add(1, Ordering::Relaxed)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mixed = seed.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let half = raw_ms / 2;
    let jittered = half + (mixed % (raw_ms - half + 1));
    Duration::from_millis(jittered)
}

/// A non-success reply becomes an error carrying the endpoint's own message:
/// the body is the only place a provider says why a request was refused.
async fn check_status(
    response: reqwest::Response,
) -> Result<reqwest::Response, (anyhow::Error, Option<Duration>)> {
    if response.status().is_success() {
        return Ok(response);
    }
    let status = response.status();
    let retry_after = response
        .headers()
        .get(reqwest::header::RETRY_AFTER)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<u64>().ok())
        .map(Duration::from_secs);
    let body = response.text().await.unwrap_or_default();
    let message = format!("model endpoint returned {status}: {}", body.trim());
    let lower = body.to_ascii_lowercase();
    let kind = if status.as_u16() == 429 {
        ErrorKind::Throttled
    } else if status.is_server_error() {
        ErrorKind::Network
    } else if status.as_u16() == 413
        || lower.contains("context_length")
        || lower.contains("context length")
        || lower.contains("prompt is too long")
        || lower.contains("prompt too long")
        || lower.contains("prompt 超长")
        || lower.contains("configured input limit")
        || lower.contains("context window exceeded")
        || lower.contains("exceeds the context window")
        || lower.contains("input is too long")
    {
        ErrorKind::Overflow
    } else {
        ErrorKind::Other
    };
    Err((
        ModelFailure {
            kind,
            message,
            partial_text: None,
        }
        .into(),
        retry_after,
    ))
}

fn network_error(error: impl std::fmt::Display) -> anyhow::Error {
    ModelFailure {
        kind: ErrorKind::Network,
        message: error.to_string(),
        partial_text: None,
    }
    .into()
}

fn clamp_prompt_cache_key(key: &str) -> String {
    key.chars()
        .take(OPENAI_PROMPT_CACHE_KEY_MAX_CHARS)
        .collect()
}

fn has_tool_history(messages: &[Message]) -> bool {
    messages
        .iter()
        .any(|m| !m.tool_calls.is_empty() || matches!(m.role, Role::Tool))
}

/// Computes `(max_tokens, Option<budget_tokens>)` for Anthropic Messages so
/// `max_tokens > budget_tokens` always holds when thinking is enabled.
///
/// When `requested_max_tokens` is `None`, `max_tokens` scales generously above
/// the requested thinking budget (capped at [`ANTHROPIC_THINKING_MAX_TOKENS_CAP`]).
/// When `max_tokens < 2048`, thinking is disabled rather than sending an invalid
/// budget that triggers HTTP 400. Otherwise `budget_tokens` is clamped into
/// `[1024, max_tokens / 2]`.
fn anthropic_thinking_config(
    requested_max_tokens: Option<u32>,
    reasoning_effort: Option<&str>,
) -> (u32, Option<u32>) {
    let Some(effort) = reasoning_effort.filter(|e| !e.is_empty()) else {
        return (requested_max_tokens.unwrap_or(DEFAULT_MAX_TOKENS), None);
    };
    let desired_budget: u32 = match effort {
        "low" => 2_048,
        "medium" => 8_192,
        "high" => 16_384,
        "max" => 32_768,
        _ => 8_192,
    };
    let max_tokens = match requested_max_tokens {
        Some(explicit) => explicit,
        None => DEFAULT_MAX_TOKENS
            .max(desired_budget.saturating_mul(2))
            .min(ANTHROPIC_THINKING_MAX_TOKENS_CAP),
    };
    if max_tokens < ANTHROPIC_THINKING_MIN_MAX_TOKENS {
        return (max_tokens, None);
    }
    let budget = desired_budget
        .min(max_tokens / 2)
        .max(ANTHROPIC_THINKING_MIN_BUDGET);
    (max_tokens, Some(budget))
}

fn is_anthropic_cacheable_part(part: &serde_json::Value) -> bool {
    let Some(obj) = part.as_object() else {
        return false;
    };
    match obj.get("type").and_then(|v| v.as_str()) {
        Some("text") => obj
            .get("text")
            .and_then(|v| v.as_str())
            .is_some_and(|t| !t.is_empty()),
        Some("tool_result" | "tool_use" | "image" | "document") => true,
        _ => false,
    }
}

/// Applies budgeted Anthropic ephemeral prompt caching breakpoints (`<= 4`):
/// 1. Last tool definition (`tools[-1]["cache_control"]`)
/// 2. First and last `system` block (`system[0]` and `system[last]` if distinct)
/// 3. Last cacheable content part of the last message in `messages`
fn apply_anthropic_cache_breakpoints(body: &mut serde_json::Value) {
    let mut remaining = ANTHROPIC_MAX_CACHE_BREAKPOINTS;
    let marker = serde_json::json!({ "type": "ephemeral" });

    if remaining > 0
        && let Some(tools) = body
            .get_mut("tools")
            .and_then(serde_json::Value::as_array_mut)
        && let Some(last_tool) = tools.last_mut()
        && let Some(obj) = last_tool.as_object_mut()
    {
        obj.insert("cache_control".to_string(), marker.clone());
        remaining -= 1;
    }

    if remaining > 0
        && let Some(system) = body
            .get_mut("system")
            .and_then(serde_json::Value::as_array_mut)
        && !system.is_empty()
    {
        let last_idx = system.len() - 1;
        if let Some(first) = system
            .first_mut()
            .and_then(serde_json::Value::as_object_mut)
        {
            first.insert("cache_control".to_string(), marker.clone());
            remaining -= 1;
        }
        if last_idx > 0
            && remaining > 0
            && let Some(last) = system
                .get_mut(last_idx)
                .and_then(serde_json::Value::as_object_mut)
        {
            last.insert("cache_control".to_string(), marker.clone());
            remaining -= 1;
        }
    }

    if remaining > 0
        && let Some(messages) = body
            .get_mut("messages")
            .and_then(serde_json::Value::as_array_mut)
    {
        for msg in messages.iter_mut().rev() {
            let Some(content) = msg.get_mut("content") else {
                continue;
            };
            match content {
                serde_json::Value::String(text) if !text.is_empty() => {
                    let owned = std::mem::take(text);
                    *content = serde_json::json!([{
                        "type": "text",
                        "text": owned,
                        "cache_control": marker,
                    }]);
                    break;
                }
                serde_json::Value::Array(parts) => {
                    if let Some(part) = parts
                        .iter_mut()
                        .rev()
                        .find(|p| is_anthropic_cacheable_part(p))
                        && let Some(obj) = part.as_object_mut()
                    {
                        obj.insert("cache_control".to_string(), marker);
                        break;
                    }
                }
                _ => {}
            }
        }
    }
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

fn text_block_is_redundant(text: &str, fallback_text: &str) -> bool {
    text.is_empty()
        || text == fallback_text
        || (!fallback_text.is_empty() && fallback_text.contains(text))
}

fn blocks_are_all_redundant_text(fallback_text: &str, blocks: &[ContentBlock]) -> bool {
    !fallback_text.is_empty()
        && blocks.iter().all(|b| match b {
            ContentBlock::Text(t) => text_block_is_redundant(t, fallback_text),
            _ => false,
        })
}

fn openai_blocks_value(fallback_text: &str, blocks: &[ContentBlock]) -> serde_json::Value {
    let mut parts = Vec::with_capacity(blocks.len() + 1);
    if !fallback_text.is_empty() {
        parts.push(serde_json::json!({ "type": "text", "text": fallback_text }));
    }
    for block in blocks {
        match block {
            ContentBlock::Text(t) => {
                if !text_block_is_redundant(t, fallback_text) {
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
                if !text_block_is_redundant(t, fallback_text) {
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
                    let has_thinking_blocks =
                        if let Some(blocks) =
                            parse_reasoning_blocks(m.reasoning_blocks_json.as_deref())
                        {
                            msg["thinking_blocks"] = serde_json::Value::Array(blocks);
                            true
                        } else {
                            false
                        };
                    if !m.tool_calls.is_empty() {
                        if !has_thinking_blocks
                            && let Some(reasoning) = m.reasoning.as_deref()
                            && !reasoning.is_empty()
                        {
                            msg["reasoning_content"] =
                                serde_json::Value::String(reasoning.to_string());
                        }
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
                    let content = if m.blocks.is_empty()
                        || blocks_are_all_redundant_text(&m.content, &m.blocks)
                    {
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
    let mut system_blocks = Vec::new();
    let mut out = Vec::new();
    for group in messages.chunk_by(|a, b| is_tool(a) == is_tool(b)) {
        if is_tool(&group[0]) {
            let results: Vec<_> = group
                .iter()
                .map(|m| {
                    let content = if m.blocks.is_empty()
                        || blocks_are_all_redundant_text(&m.content, &m.blocks)
                    {
                        serde_json::Value::String(m.content.clone())
                    } else {
                        anthropic_blocks_value(&m.content, &m.blocks)
                    };
                    let mut result = serde_json::json!({
                        "type": "tool_result",
                        "tool_use_id": m.tool_call_id.clone().unwrap_or_default(),
                        "content": content,
                    });
                    if m.is_error {
                        result["is_error"] = serde_json::Value::Bool(true);
                    }
                    result
                })
                .collect();
            out.push(serde_json::json!({ "role": "user", "content": results }));
            continue;
        }
        for m in group {
            match m.role {
                Role::System => {
                    if !m.content.is_empty() {
                        system_blocks.push(serde_json::json!({
                            "type": "text",
                            "text": m.content,
                        }));
                    }
                }
                Role::User => out.push(serde_json::json!({
                    "role": "user",
                    "content": m.content,
                })),
                Role::Assistant => {
                    let mut content = Vec::new();
                    if let Some(blocks) = parse_reasoning_blocks(m.reasoning_blocks_json.as_deref())
                    {
                        content.extend(blocks);
                    }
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
    let system = (!system_blocks.is_empty()).then_some(serde_json::Value::Array(system_blocks));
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

fn parse_reasoning_blocks(raw: Option<&str>) -> Option<Vec<serde_json::Value>> {
    let raw = raw?.trim();
    if raw.is_empty() {
        return None;
    }
    let serde_json::Value::Array(blocks) = serde_json::from_str(raw).ok()? else {
        return None;
    };
    (!blocks.is_empty()).then_some(blocks)
}

/// One in-progress signed/redacted Anthropic thinking block accumulated across SSE deltas.
enum OpenThinkingBlock {
    Thinking { thinking: String, signature: String },
    Redacted { data: String },
}

/// The accumulated reply, built from the events seen so far.
#[derive(Default)]
struct Accumulated {
    usage_reported: bool,
    text: String,
    reasoning: String,
    open_thinking: std::collections::BTreeMap<u32, OpenThinkingBlock>,
    tool_calls: Vec<ToolCall>,
    input_tokens: u64,
    output_tokens: u64,
    cached_input_tokens: Option<u64>,
    cache_write_tokens: Option<u64>,
    truncated: bool,
    /// Whether the provider emitted an explicit terminal signal (`finish_reason`
    /// on OpenAI or `message_stop` on Anthropic). A clean TCP EOF without this
    /// signal is treated as a retryable network error rather than a valid reply.
    terminated: bool,
    /// One still-open call per stream position: Chat Completions streams
    /// parallel calls by `tool_calls[].index` (later fragments of a call omit
    /// its id and name), and Anthropic numbers its content blocks the same way.
    open_tools: std::collections::BTreeMap<u32, ToolCall>,
    /// Next fresh tool index when a provider omits `tool_calls[].index`.
    next_tool_index: u32,
    /// Most recently targeted tool index, used to attach pure argument deltas
    /// when a provider omits `tool_calls[].index`.
    last_tool_index: Option<u32>,
}

impl Accumulated {
    fn resolve_tool_index(
        &mut self,
        explicit: Option<u32>,
        id: &str,
        name: &str,
        batch_pos: usize,
        batch_len: usize,
    ) -> u32 {
        if let Some(idx) = explicit {
            self.next_tool_index = self.next_tool_index.max(idx.saturating_add(1));
            self.last_tool_index = Some(idx);
            return idx;
        }
        if !id.is_empty() {
            if let Some((&existing, _)) = self.open_tools.iter().find(|(_, tc)| tc.id == id) {
                self.last_tool_index = Some(existing);
                return existing;
            }
            let idx = self.next_tool_index;
            self.next_tool_index = idx.saturating_add(1);
            self.last_tool_index = Some(idx);
            return idx;
        }
        if !name.is_empty() {
            if let Some(last) = self.last_tool_index
                && self
                    .open_tools
                    .get(&last)
                    .is_some_and(|tc| tc.name.is_empty())
            {
                return last;
            }
            let idx = self.next_tool_index;
            self.next_tool_index = idx.saturating_add(1);
            self.last_tool_index = Some(idx);
            return idx;
        }
        // Pure argument continuation with no `index`, `id`, or `name`.
        if batch_len > 1
            && let Ok(candidate) = u32::try_from(batch_pos)
            && self.open_tools.contains_key(&candidate)
        {
            self.last_tool_index = Some(candidate);
            return candidate;
        }
        if let Some(last) = self.last_tool_index {
            return last;
        }
        let idx = self.next_tool_index;
        self.next_tool_index = idx.saturating_add(1);
        self.last_tool_index = Some(idx);
        idx
    }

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
        for (_, call) in std::mem::take(&mut self.open_tools) {
            // Never fabricate a placeholder name or emit nameless/incomplete
            // tool calls for execution.
            if call.name.trim().is_empty() {
                continue;
            }
            self.tool_calls.push(call);
        }
    }

    fn push_thinking_text(&mut self, index: u32, text: &str) {
        if text.is_empty() {
            return;
        }
        match self.open_thinking.entry(index) {
            std::collections::btree_map::Entry::Occupied(mut e) => {
                if let OpenThinkingBlock::Thinking { thinking, .. } = e.get_mut() {
                    thinking.push_str(text);
                } else {
                    e.insert(OpenThinkingBlock::Thinking {
                        thinking: text.to_string(),
                        signature: String::new(),
                    });
                }
            }
            std::collections::btree_map::Entry::Vacant(e) => {
                e.insert(OpenThinkingBlock::Thinking {
                    thinking: text.to_string(),
                    signature: String::new(),
                });
            }
        }
    }

    fn push_thinking_signature(&mut self, index: u32, sig: &str) {
        if sig.is_empty() {
            return;
        }
        match self.open_thinking.entry(index) {
            std::collections::btree_map::Entry::Occupied(mut e) => {
                if let OpenThinkingBlock::Thinking { signature, .. } = e.get_mut() {
                    signature.push_str(sig);
                } else {
                    e.insert(OpenThinkingBlock::Thinking {
                        thinking: String::new(),
                        signature: sig.to_string(),
                    });
                }
            }
            std::collections::btree_map::Entry::Vacant(e) => {
                e.insert(OpenThinkingBlock::Thinking {
                    thinking: String::new(),
                    signature: sig.to_string(),
                });
            }
        }
    }

    fn push_redacted_thinking(&mut self, index: u32, data: &str) {
        if data.is_empty() {
            return;
        }
        self.open_thinking.insert(
            index,
            OpenThinkingBlock::Redacted {
                data: data.to_string(),
            },
        );
    }

    fn push_openai_thinking_blocks(&mut self, blocks: &[serde_json::Value]) {
        for block in blocks {
            let idx = block.get("index").and_then(as_u32).unwrap_or(0);
            match block.get("type").and_then(|v| v.as_str()) {
                Some("thinking") => {
                    if let Some(t) = block.get("thinking").and_then(|v| v.as_str()) {
                        self.push_thinking_text(idx, t);
                    }
                    if let Some(sig) = block.get("signature").and_then(|v| v.as_str()) {
                        self.push_thinking_signature(idx, sig);
                    }
                }
                Some("redacted_thinking") => {
                    if let Some(data) = block.get("data").and_then(|v| v.as_str()) {
                        self.push_redacted_thinking(idx, data);
                    }
                }
                _ => {}
            }
        }
    }

    fn take_reasoning_blocks_json(&mut self) -> Option<String> {
        let mut finalized = Vec::new();
        for (_, block) in std::mem::take(&mut self.open_thinking) {
            match block {
                OpenThinkingBlock::Thinking {
                    thinking,
                    signature,
                } if !signature.is_empty() => {
                    finalized.push(serde_json::json!({
                        "type": "thinking",
                        "thinking": thinking,
                        "signature": signature,
                    }));
                }
                OpenThinkingBlock::Redacted { data } if !data.is_empty() => {
                    finalized.push(serde_json::json!({
                        "type": "redacted_thinking",
                        "data": data,
                    }));
                }
                _ => {}
            }
        }
        (!finalized.is_empty())
            .then(|| serde_json::to_string(&finalized).ok())
            .flatten()
    }

    fn completion(&mut self) -> Completion {
        self.close_tools();
        let reasoning_blocks_json = self.take_reasoning_blocks_json();
        Completion {
            id: String::new(),
            message: Message {
                role: Role::Assistant,
                content: std::mem::take(&mut self.text),
                blocks: Vec::new(),
                reasoning: (!self.reasoning.is_empty())
                    .then(|| std::mem::take(&mut self.reasoning)),
                reasoning_blocks_json,
                tool_calls: std::mem::take(&mut self.tool_calls),
                tool_call_id: None,
                is_error: false,
            },
            usage: Usage {
                input_tokens: self.input_tokens,
                output_tokens: self.output_tokens,
                cached_input_tokens: self.cached_input_tokens,
            },
        }
    }
}

fn record_openai_usage(usage: &serde_json::Value, acc: &mut Accumulated) {
    if let Some(prompt) = usage
        .get("prompt_tokens")
        .or_else(|| usage.get("input_tokens"))
        .and_then(as_u64)
    {
        acc.usage_reported = true;
        acc.input_tokens = prompt;
    }
    if let Some(completion) = usage
        .get("completion_tokens")
        .or_else(|| usage.get("output_tokens"))
        .and_then(as_u64)
    {
        acc.usage_reported = true;
        acc.output_tokens = completion;
    }
    if let Some(cached) = usage
        .pointer("/prompt_tokens_details/cached_tokens")
        .or_else(|| usage.pointer("/input_tokens_details/cached_tokens"))
        .or_else(|| usage.get("prompt_cache_hit_tokens"))
        .or_else(|| usage.get("cached_tokens"))
        .or_else(|| usage.get("cache_read_input_tokens"))
        .and_then(as_u64)
    {
        acc.usage_reported = true;
        acc.cached_input_tokens = Some(cached);
    }
}

/// One dialect's event mapping. Stateless: the stream owns the accumulation.
trait Wire: Send + Sync {
    fn event(&self, event: &str, data: &serde_json::Value, acc: &mut Accumulated) -> Mapped;
}

/// OpenAI chunk mapping: `choices[0].delta` carries `content`, `refusal`,
/// `reasoning_content` (or `reasoning`), or appended `tool_calls` fragments;
/// `usage` arrives on its own final chunk (or inside `choices[0].usage` on
/// providers such as Moonshot).
struct OpenAiWire;

impl Wire for OpenAiWire {
    fn event(&self, event: &str, data: &serde_json::Value, acc: &mut Accumulated) -> Mapped {
        if event == "done" {
            return Mapped::End(Ok(()));
        }
        if let Some(err) = data.get("error") {
            return Mapped::End(Err(anyhow::anyhow!("model error: {err}")));
        }
        let top_usage = data.get("usage").filter(|u| !u.is_null());
        let choice = data.get("choices").and_then(|c| c.get(0));
        let choice_usage = choice.and_then(|c| c.get("usage")).filter(|u| !u.is_null());
        if let Some(usage) = top_usage.or(choice_usage) {
            record_openai_usage(usage, acc);
        }
        let Some(choice) = choice else {
            return Mapped::Nothing;
        };
        let finish_reason = choice
            .get("finish_reason")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty());
        match finish_reason {
            Some("stop") | Some("tool_calls") => {
                acc.terminated = true;
            }
            Some("length") => {
                acc.truncated = true;
                acc.terminated = true;
            }
            Some(_) | None => {}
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
            let batch_len = calls.len();
            for (batch_pos, call) in calls.iter().enumerate() {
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
                let explicit_idx = call.get("index").and_then(as_u32);
                let position = acc.resolve_tool_index(explicit_idx, id, name, batch_pos, batch_len);
                acc.push_args_at(position, id, name, args);
                if !args.is_empty()
                    && acc
                        .open_tools
                        .get(&position)
                        .is_some_and(|tc| !tc.name.trim().is_empty())
                {
                    deltas.push(ModelDelta {
                        block: position,
                        kind: ModelDeltaKind::ToolArgs,
                        text: args.to_string(),
                    });
                }
            }
        }
        if let Some(blocks) = choice
            .pointer("/delta/thinking_blocks")
            .or_else(|| choice.pointer("/delta/provider_specific_fields/thinking_blocks"))
            .and_then(|v| v.as_array())
        {
            acc.push_openai_thinking_blocks(blocks);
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
        let refusal = choice
            .pointer("/delta/refusal")
            .and_then(|v| v.as_str())
            .unwrap_or_default();
        if !refusal.is_empty() {
            acc.text.push_str(refusal);
            deltas.push(ModelDelta {
                block,
                kind: ModelDeltaKind::Text,
                text: refusal.to_string(),
            });
        }
        if let Some(other) = finish_reason
            && !matches!(other, "stop" | "tool_calls" | "length")
        {
            let partial_text = (!acc.text.is_empty()).then(|| acc.text.clone());
            let err: anyhow::Error = match other {
                "network_error" => ModelFailure {
                    kind: ErrorKind::Network,
                    message: "model stopped early: finish_reason network_error".to_string(),
                    partial_text,
                }
                .into(),
                "error" => ModelFailure {
                    kind: ErrorKind::Other,
                    message: "model stopped early: finish_reason error".to_string(),
                    partial_text,
                }
                .into(),
                _ => anyhow::anyhow!("model stopped early: finish_reason {other}"),
            };
            return Mapped::End(Err(err));
        }
        if !deltas.is_empty() {
            return Mapped::Deltas(deltas);
        }
        // Usage can arrive in chunks after `finish_reason`, so `finish_reason`
        // records terminal evidence without terminating the stream early.
        Mapped::Nothing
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
                acc.usage_reported |= data
                    .pointer("/message/usage/input_tokens")
                    .and_then(as_u64)
                    .is_some();
                acc.input_tokens = data
                    .pointer("/message/usage/input_tokens")
                    .and_then(as_u64)
                    .unwrap_or(0);
                acc.cached_input_tokens = data
                    .pointer("/message/usage/cache_read_input_tokens")
                    .and_then(as_u64);
                acc.cache_write_tokens = data
                    .pointer("/message/usage/cache_creation_input_tokens")
                    .and_then(as_u64);
                acc.input_tokens = acc
                    .input_tokens
                    .saturating_add(acc.cached_input_tokens.unwrap_or(0))
                    .saturating_add(acc.cache_write_tokens.unwrap_or_default());
                Mapped::Nothing
            }
            Some("message_delta") => {
                if let Some(tokens) = data.pointer("/usage/output_tokens").and_then(as_u64) {
                    acc.usage_reported = true;
                    acc.output_tokens = tokens;
                }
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
                    Some("thinking") => {
                        let text = data
                            .pointer("/content_block/thinking")
                            .and_then(|v| v.as_str())
                            .unwrap_or_default();
                        let sig = data
                            .pointer("/content_block/signature")
                            .and_then(|v| v.as_str())
                            .unwrap_or_default();
                        acc.push_thinking_text(block, text);
                        acc.push_thinking_signature(block, sig);
                        thinking_delta(acc, block, text)
                    }
                    Some("redacted_thinking") => {
                        if let Some(d) =
                            data.pointer("/content_block/data").and_then(|v| v.as_str())
                        {
                            acc.push_redacted_thinking(block, d);
                        }
                        Mapped::Nothing
                    }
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
                    Some("thinking_delta") => {
                        let text = data
                            .pointer("/delta/thinking")
                            .and_then(|v| v.as_str())
                            .unwrap_or_default();
                        acc.push_thinking_text(block, text);
                        thinking_delta(acc, block, text)
                    }
                    Some("signature_delta") => {
                        if let Some(sig) = data.pointer("/delta/signature").and_then(|v| v.as_str())
                        {
                            acc.push_thinking_signature(block, sig);
                        }
                        Mapped::Nothing
                    }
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
            Some("message_stop") => {
                acc.terminated = true;
                Mapped::End(Ok(()))
            }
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
    fn usage_reported(&self) -> bool {
        self.acc.usage_reported
            || self.acc.cached_input_tokens.is_some()
            || self.acc.cache_write_tokens.is_some()
    }
    fn cache_write_tokens(&self) -> Option<u64> {
        self.acc.cache_write_tokens
    }

    fn reported_usage(&self) -> Option<Usage> {
        self.usage_reported().then_some(Usage {
            input_tokens: self.acc.input_tokens,
            output_tokens: self.acc.output_tokens,
            cached_input_tokens: self.acc.cached_input_tokens,
        })
    }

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
            None if !self.acc.terminated => Err(ModelFailure {
                kind: ErrorKind::Network,
                message: "model stream ended before terminal signal".to_string(),
                partial_text: (!self.acc.text.is_empty())
                    .then(|| std::mem::take(&mut self.acc.text)),
            }
            .into()),
            None => Ok(self.acc.completion()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Api;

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

    #[test]
    fn explicit_zero_and_absent_usage_differ_and_writes_are_inclusive() {
        let mut state = Accumulated::default();
        assert!(!state.usage_reported);
        record_openai_usage(
            &serde_json::json!({"prompt_tokens":0,"completion_tokens":0}),
            &mut state,
        );
        assert!(state.usage_reported);
        let mut state = Accumulated::default();
        let event = serde_json::json!({"type":"message_start","message":{"usage":{"input_tokens":10,"cache_read_input_tokens":20,"cache_creation_input_tokens":30}}});
        let _ = AnthropicWire.event("", &event, &mut state);
        assert_eq!(state.input_tokens, 60);
        assert_eq!(state.cached_input_tokens, Some(20));
        assert_eq!(state.cache_write_tokens, Some(30));
    }

    #[tokio::test]
    async fn provider_cached_input_usage_is_reported() {
        let (_, openai) = run_wire(
            OpenAiWire,
            concat!(
                "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
                "data: {\"usage\":{\"prompt_tokens\":20,\"prompt_tokens_details\":{\"cached_tokens\":12}}}\n\n",
                "data: [DONE]\n\n",
            ),
        )
        .await;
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
            "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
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
                reasoning_blocks_json: None,
                tool_calls: vec![],
                tool_call_id: None,
                is_error: false,
            },
            Message {
                role: Role::Assistant,
                content: "calling".to_string(),
                blocks: Vec::new(),
                reasoning: None,
                reasoning_blocks_json: None,
                tool_calls: vec![ToolCall {
                    id: "c1".to_string(),
                    name: "bash".to_string(),
                    args_json: "{}".to_string(),
                }],
                tool_call_id: None,
                is_error: false,
            },
            Message {
                role: Role::Tool,
                content: "out".to_string(),
                blocks: Vec::new(),
                reasoning: None,
                reasoning_blocks_json: None,
                tool_calls: vec![],
                tool_call_id: Some("c1".to_string()),
                is_error: false,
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
                reasoning_blocks_json: None,
                tool_calls: vec![],
                tool_call_id: None,
                is_error: false,
            },
            Message {
                role: Role::Assistant,
                content: "calling".to_string(),
                blocks: Vec::new(),
                reasoning: None,
                reasoning_blocks_json: None,
                tool_calls: vec![ToolCall {
                    id: "c1".to_string(),
                    name: "bash".to_string(),
                    args_json: "{\"x\":1}".to_string(),
                }],
                tool_call_id: None,
                is_error: false,
            },
            Message {
                role: Role::Tool,
                content: "out".to_string(),
                blocks: Vec::new(),
                reasoning: None,
                reasoning_blocks_json: None,
                tool_calls: vec![],
                tool_call_id: Some("c1".to_string()),
                is_error: false,
            },
        ];
        let (system, body) = anthropic_messages(&messages);
        assert_eq!(
            system,
            Some(serde_json::json!([{ "type": "text", "text": "sys" }]))
        );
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
            reasoning_blocks_json: None,
            tool_calls: vec![],
            tool_call_id: Some(id.to_string()),
            is_error: false,
        };
        let messages = vec![
            Message {
                role: Role::Assistant,
                content: String::new(),
                blocks: Vec::new(),
                reasoning: None,
                reasoning_blocks_json: None,
                tool_calls: vec![call("c1", "read_file"), call("c2", "glob")],
                tool_call_id: None,
                is_error: false,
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
            reasoning_blocks_json: None,
            tool_calls: vec![],
            tool_call_id: Some("t1".to_string()),
            is_error: false,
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

    #[tokio::test]
    async fn test_openai_clean_eof_without_finish_reason_fails_as_retryable_network() {
        let server = wiremock::MockServer::start().await;
        let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"partial text\"}}]}\n\n";
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/v1/chat/completions"))
            .respond_with(
                wiremock::ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&server)
            .await;

        let provider = provider_with_key(
            client().unwrap(),
            &format!("{}/v1", server.uri()),
            Api::Openai,
            Some("gpt-test".to_string()),
            None,
        );
        let mut stream = provider
            .complete(ChatRequest {
                messages: vec![Message {
                    role: Role::User,
                    content: "hi".to_string(),
                    blocks: vec![],
                    reasoning: None,
                    reasoning_blocks_json: None,
                    tool_calls: vec![],
                    tool_call_id: None,
                    is_error: false,
                }],
                tools: vec![],
                max_tokens: None,
                tool_choice: ToolChoice::Auto,
                reasoning_effort: None,
                cache_key: None,
            })
            .await
            .unwrap();
        while stream.next_delta().await.unwrap().is_some() {}
        let err = stream.finish().await.unwrap_err();
        let failure = err
            .downcast_ref::<ModelFailure>()
            .expect("expected ModelFailure");
        assert_eq!(failure.kind, ErrorKind::Network);
        assert!(failure.message.contains("terminal signal"));
        assert_eq!(failure.partial_text.as_deref(), Some("partial text"));
    }

    #[tokio::test]
    async fn test_openai_done_without_finish_reason_fails_and_trailing_usage_succeeds() {
        let server = wiremock::MockServer::start().await;
        // 1. `[DONE]` with no `finish_reason` must fail as retryable Network.
        let missing_finish = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"half\"}}]}\n\n",
            "data: [DONE]\n\n"
        );
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/bad/chat/completions"))
            .respond_with(
                wiremock::ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(missing_finish),
            )
            .mount(&server)
            .await;

        let bad = provider_with_key(
            client().unwrap(),
            &format!("{}/bad", server.uri()),
            Api::Openai,
            Some("gpt-test".to_string()),
            None,
        );
        let req = ChatRequest {
            messages: vec![Message {
                role: Role::User,
                content: "hi".to_string(),
                blocks: vec![],
                reasoning: None,
                reasoning_blocks_json: None,
                tool_calls: vec![],
                tool_call_id: None,
                is_error: false,
            }],
            tools: vec![],
            max_tokens: Some(4096),
            tool_choice: ToolChoice::Auto,
            reasoning_effort: None,
            cache_key: None,
        };
        let mut s = bad.complete(req.clone()).await.unwrap();
        while s.next_delta().await.unwrap().is_some() {}
        let err = s.finish().await.unwrap_err();
        assert_eq!(
            err.downcast_ref::<ModelFailure>().unwrap().kind,
            ErrorKind::Network
        );

        // 2. `finish_reason: "stop"` followed by a trailing usage-only frame + `[DONE]` succeeds
        //    and forwards `max_tokens` on the request body.
        let with_trailing_usage = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"done\"},\"finish_reason\":\"stop\"}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":4}}\n\n",
            "data: [DONE]\n\n"
        );
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/good/chat/completions"))
            .and(wiremock::matchers::body_partial_json(serde_json::json!({
                "max_tokens": 4096
            })))
            .respond_with(
                wiremock::ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(with_trailing_usage),
            )
            .mount(&server)
            .await;

        let good = provider_with_key(
            client().unwrap(),
            &format!("{}/good", server.uri()),
            Api::Openai,
            Some("gpt-test".to_string()),
            None,
        );
        let mut s = good.complete(req).await.unwrap();
        while s.next_delta().await.unwrap().is_some() {}
        let completion = s.finish().await.expect("trailing usage frame succeeds");
        assert_eq!(completion.message.content, "done");
        assert_eq!(completion.usage.input_tokens, 12);
        assert_eq!(completion.usage.output_tokens, 4);
    }

    #[tokio::test]
    async fn test_anthropic_clean_eof_without_message_stop_fails() {
        let server = wiremock::MockServer::start().await;
        let sse = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":5}}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"cut off\"}}\n\n"
        );
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/v1/messages"))
            .respond_with(
                wiremock::ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&server)
            .await;

        let provider = provider_with_key(
            client().unwrap(),
            &server.uri(),
            Api::Anthropic,
            Some("claude-test".to_string()),
            None,
        );
        let mut stream = provider
            .complete(ChatRequest {
                messages: vec![Message {
                    role: Role::User,
                    content: "hi".to_string(),
                    blocks: vec![],
                    reasoning: None,
                    reasoning_blocks_json: None,
                    tool_calls: vec![],
                    tool_call_id: None,
                    is_error: false,
                }],
                tools: vec![],
                max_tokens: None,
                tool_choice: ToolChoice::Auto,
                reasoning_effort: None,
                cache_key: None,
            })
            .await
            .unwrap();
        while stream.next_delta().await.unwrap().is_some() {}
        let err = stream.finish().await.unwrap_err();
        let failure = err.downcast_ref::<ModelFailure>().unwrap();
        assert_eq!(failure.kind, ErrorKind::Network);
        assert_eq!(failure.partial_text.as_deref(), Some("cut off"));
    }

    #[tokio::test]
    async fn test_configurable_retries_default_zero_and_retry_on_429() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let server = wiremock::MockServer::start().await;
        let attempts = Arc::new(AtomicUsize::new(0));
        let attempts_resp = attempts.clone();
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/v1/chat/completions"))
            .respond_with(move |_req: &wiremock::Request| {
                let n = attempts_resp.fetch_add(1, Ordering::SeqCst);
                if n == 0 || n == 1 {
                    wiremock::ResponseTemplate::new(429)
                        .insert_header("retry-after", "0")
                        .set_body_string("rate limited")
                } else {
                    wiremock::ResponseTemplate::new(200)
                        .insert_header("content-type", "text/event-stream")
                        .set_body_string(
                            "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
                        )
                }
            })
            .mount(&server)
            .await;

        let req = ChatRequest {
            messages: vec![Message {
                role: Role::User,
                content: "hi".to_string(),
                blocks: vec![],
                reasoning: None,
                reasoning_blocks_json: None,
                tool_calls: vec![],
                tool_call_id: None,
                is_error: false,
            }],
            tools: vec![],
            max_tokens: None,
            tool_choice: ToolChoice::Auto,
            reasoning_effort: None,
            cache_key: None,
        };

        // Default `provider_with_key` has `max_retries == 0` -> makes exactly 1 request.
        let zero = provider_with_key(
            client().unwrap(),
            &format!("{}/v1", server.uri()),
            Api::Openai,
            Some("gpt-test".to_string()),
            None,
        );
        let err = zero.complete(req.clone()).await.err().expect("429 error");
        assert_eq!(
            err.downcast_ref::<ModelFailure>().unwrap().kind,
            ErrorKind::Throttled
        );
        assert_eq!(attempts.load(Ordering::SeqCst), 1);

        // Explicit `.with_max_retries(2)` retries the second 429 and succeeds on attempt 3.
        let retrying = HttpModelProvider::new(
            client().unwrap(),
            &format!("{}/v1", server.uri()),
            Api::Openai,
            Some("gpt-test".to_string()),
            None,
        )
        .with_max_retries(2)
        .with_retry_base_delay(std::time::Duration::from_millis(1));
        let mut stream = retrying.complete(req).await.expect("retry succeeds");
        while stream.next_delta().await.unwrap().is_some() {}
        let completion = stream.finish().await.unwrap();
        assert_eq!(completion.message.content, "ok");
        assert_eq!(attempts.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn test_tool_result_text_blocks_do_not_duplicate_fallback_text() {
        let payload = "unique-mcp-payload-12345";
        let fenced = format!("<untrusted_tool_result>\n{payload}\n</untrusted_tool_result>");
        let msg = Message {
            role: Role::Tool,
            content: fenced.clone(),
            blocks: vec![ContentBlock::Text(payload.to_string())],
            reasoning: None,
            reasoning_blocks_json: None,
            tool_calls: vec![],
            tool_call_id: Some("t1".to_string()),
            is_error: false,
        };

        let oai = openai_messages(std::slice::from_ref(&msg));
        let oai_json = serde_json::to_string(&oai[0]).unwrap();
        assert_eq!(
            oai_json.matches(payload).count(),
            1,
            "OpenAI wire message must contain payload once: {oai_json}"
        );
        assert_eq!(oai[0]["content"], serde_json::json!(fenced));

        let (_, anth) = anthropic_messages(&[msg]);
        let anth_json = serde_json::to_string(&anth[0]).unwrap();
        assert_eq!(
            anth_json.matches(payload).count(),
            1,
            "Anthropic wire message must contain payload once: {anth_json}"
        );
    }

    fn make_msg(role: Role, content: &str) -> Message {
        Message {
            role,
            content: content.to_string(),
            blocks: Vec::new(),
            reasoning: None,
            reasoning_blocks_json: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            is_error: false,
        }
    }

    fn make_tool(name: &str) -> ToolSpec {
        ToolSpec {
            name: name.to_string(),
            title: None,
            description: format!("run {name}"),
            parameters_json: r#"{"type":"object","properties":{}}"#.to_string(),
            output_schema_json: None,
            annotations_json: None,
        }
    }

    fn count_cache_control(val: &serde_json::Value) -> usize {
        match val {
            serde_json::Value::Object(map) => {
                usize::from(map.contains_key("cache_control"))
                    + map.values().map(count_cache_control).sum::<usize>()
            }
            serde_json::Value::Array(arr) => arr.iter().map(count_cache_control).sum(),
            _ => 0,
        }
    }

    #[test]
    fn test_tool_choice_and_explicit_empty_tools_serialization() {
        let oai = HttpModelProvider::new(
            client().unwrap(),
            "https://example.invalid/v1",
            Api::Openai,
            Some("gpt-test".to_string()),
            None,
        );
        let anth = HttpModelProvider::new(
            client().unwrap(),
            "https://example.invalid",
            Api::Anthropic,
            Some("claude-test".to_string()),
            None,
        );

        // 1. With tools + ToolChoice::None -> emit wire tool_choice none on both dialects.
        let req_none = ChatRequest {
            messages: vec![make_msg(Role::User, "wrap up")],
            tools: vec![make_tool("bash")],
            max_tokens: None,
            tool_choice: ToolChoice::None,
            reasoning_effort: None,
            cache_key: None,
        };
        let oai_body = oai.build_request_body(&req_none);
        assert_eq!(oai_body["tool_choice"], serde_json::json!("none"));
        assert_eq!(oai_body["tools"].as_array().unwrap().len(), 1);

        let anth_body = anth.build_request_body(&req_none);
        assert_eq!(
            anth_body["tool_choice"],
            serde_json::json!({ "type": "none" })
        );
        assert_eq!(anth_body["tools"].as_array().unwrap().len(), 1);

        // 2. With tools + ToolChoice::Auto -> omit tool_choice.
        let req_auto = ChatRequest {
            tool_choice: ToolChoice::Auto,
            ..req_none.clone()
        };
        assert!(
            oai.build_request_body(&req_auto)
                .get("tool_choice")
                .is_none()
        );
        assert!(
            anth.build_request_body(&req_auto)
                .get("tool_choice")
                .is_none()
        );

        // 3. No tools + no tool history -> omit both `tools` and `tool_choice`.
        let req_plain = ChatRequest {
            messages: vec![make_msg(Role::User, "hi")],
            tools: Vec::new(),
            max_tokens: None,
            tool_choice: ToolChoice::None,
            reasoning_effort: None,
            cache_key: None,
        };
        let oai_plain = oai.build_request_body(&req_plain);
        assert!(oai_plain.get("tools").is_none());
        assert!(oai_plain.get("tool_choice").is_none());

        // 4. No tools + tool history -> OpenAI emits explicit `"tools": []` (Bedrock/Anthropic proxy guard).
        let req_with_history = ChatRequest {
            messages: vec![
                make_msg(Role::User, "hi"),
                Message {
                    role: Role::Assistant,
                    content: String::new(),
                    blocks: Vec::new(),
                    reasoning: None,
                    reasoning_blocks_json: None,
                    tool_calls: vec![ToolCall {
                        id: "c1".to_string(),
                        name: "bash".to_string(),
                        args_json: "{}".to_string(),
                    }],
                    tool_call_id: None,
                    is_error: false,
                },
                Message {
                    role: Role::Tool,
                    content: "ok".to_string(),
                    blocks: Vec::new(),
                    reasoning: None,
                    reasoning_blocks_json: None,
                    tool_calls: Vec::new(),
                    tool_call_id: Some("c1".to_string()),
                    is_error: false,
                },
            ],
            tools: Vec::new(),
            max_tokens: None,
            tool_choice: ToolChoice::None,
            reasoning_effort: None,
            cache_key: None,
        };
        let oai_hist = oai.build_request_body(&req_with_history);
        assert_eq!(oai_hist["tools"], serde_json::json!([]));
        assert!(oai_hist.get("tool_choice").is_none());
    }

    #[test]
    fn compaction_budget_and_low_effort_use_provider_wire_fields() {
        let request = ChatRequest {
            messages: vec![make_msg(Role::User, "summarize")],
            tools: vec![],
            max_tokens: Some(16_384),
            tool_choice: ToolChoice::None,
            reasoning_effort: Some("low".into()),
            cache_key: None,
        };
        let body = |api, url: &str, name: &str| {
            HttpModelProvider::new(client().unwrap(), url, api, Some(name.into()), None)
                .build_request_body(&request)
        };
        let openai = body(Api::Openai, "https://api.openai.com/v1", "gpt-5");
        assert_eq!(openai["max_completion_tokens"], 16_384);
        assert!(openai.get("max_tokens").is_none());
        assert_eq!(openai["reasoning_effort"], "low");
        let claude = body(
            Api::Anthropic,
            "https://example.invalid",
            "claude-sonnet-5-6",
        );
        assert_eq!(claude["max_tokens"], 16_384);
        assert_eq!(claude["output_config"]["effort"], "low");
        assert_eq!(claude["thinking"], serde_json::json!({"type": "adaptive"}));
    }

    #[test]
    fn test_anthropic_thinking_budget_always_strictly_below_max_tokens() {
        let anth = HttpModelProvider::new(
            client().unwrap(),
            "https://example.invalid",
            Api::Anthropic,
            Some("claude-test".to_string()),
            None,
        );

        // Unspecified max_tokens scales generously above budget_tokens for every effort level.
        for effort in ["low", "medium", "high", "max"] {
            let req = ChatRequest {
                messages: vec![make_msg(Role::User, "solve")],
                tools: Vec::new(),
                max_tokens: None,
                tool_choice: ToolChoice::Auto,
                reasoning_effort: Some(effort.to_string()),
                cache_key: None,
            };
            let body = anth.build_request_body(&req);
            let max_tokens = body["max_tokens"].as_u64().unwrap();
            let budget = body["thinking"]["budget_tokens"].as_u64().unwrap();
            assert!(
                max_tokens > budget,
                "effort={effort}: max_tokens ({max_tokens}) must exceed budget_tokens ({budget})"
            );
            assert!(budget >= 1_024);
            assert!(max_tokens <= u64::from(ANTHROPIC_THINKING_MAX_TOKENS_CAP));
        }

        // Explicit max_tokens=4096 with effort="high" clamps budget_tokens to max_tokens/2 (2048).
        let clamped_req = ChatRequest {
            messages: vec![make_msg(Role::User, "solve")],
            tools: Vec::new(),
            max_tokens: Some(4_096),
            tool_choice: ToolChoice::Auto,
            reasoning_effort: Some("high".to_string()),
            cache_key: None,
        };
        let clamped = anth.build_request_body(&clamped_req);
        assert_eq!(clamped["max_tokens"], serde_json::json!(4_096));
        assert_eq!(
            clamped["thinking"]["budget_tokens"],
            serde_json::json!(2_048)
        );

        // Explicit max_tokens < 2048 disables thinking cleanly instead of returning HTTP 400.
        let tiny_req = ChatRequest {
            max_tokens: Some(1_500),
            ..clamped_req.clone()
        };
        let tiny = anth.build_request_body(&tiny_req);
        assert_eq!(tiny["max_tokens"], serde_json::json!(1_500));
        assert!(tiny.get("thinking").is_none());

        // Boundary max_tokens=2048 enables minimum budget_tokens=1024.
        let boundary_req = ChatRequest {
            max_tokens: Some(2_048),
            ..clamped_req
        };
        let boundary = anth.build_request_body(&boundary_req);
        assert_eq!(
            boundary["thinking"]["budget_tokens"],
            serde_json::json!(1_024)
        );
    }

    #[test]
    fn test_anthropic_multi_block_system_and_four_breakpoint_cache_placement() {
        let anth = HttpModelProvider::new(
            client().unwrap(),
            "https://example.invalid",
            Api::Anthropic,
            Some("claude-test".to_string()),
            None,
        );

        // 1. 2 system blocks + 2 tools + string user tail -> exactly 4 breakpoints.
        let req = ChatRequest {
            messages: vec![
                make_msg(Role::System, "base system prompt"),
                make_msg(Role::System, "Skills available under /skills:\n- a: desc"),
                make_msg(Role::User, "hello"),
            ],
            tools: vec![make_tool("bash"), make_tool("read_file")],
            max_tokens: None,
            tool_choice: ToolChoice::Auto,
            reasoning_effort: None,
            cache_key: None,
        };
        let body = anth.build_request_body(&req);
        assert_eq!(count_cache_control(&body), 4);
        assert!(body["tools"][0].get("cache_control").is_none());
        assert_eq!(
            body["tools"][1]["cache_control"],
            serde_json::json!({ "type": "ephemeral" })
        );
        assert_eq!(
            body["system"][0]["cache_control"],
            serde_json::json!({ "type": "ephemeral" })
        );
        assert_eq!(
            body["system"][1]["cache_control"],
            serde_json::json!({ "type": "ephemeral" })
        );
        assert_eq!(
            body["messages"][0]["content"],
            serde_json::json!([{
                "type": "text",
                "text": "hello",
                "cache_control": { "type": "ephemeral" }
            }])
        );

        // 2. 3 system blocks + tools + tool_result tail -> still strictly capped at 4 breakpoints
        //    (system[0] and system[2], skipping system[1]; tail lands on last tool_result).
        let req3 = ChatRequest {
            messages: vec![
                make_msg(Role::System, "sys-0"),
                make_msg(Role::System, "sys-1"),
                make_msg(Role::System, "sys-2"),
                make_msg(Role::User, "run"),
                Message {
                    role: Role::Assistant,
                    content: String::new(),
                    blocks: Vec::new(),
                    reasoning: None,
                    reasoning_blocks_json: None,
                    tool_calls: vec![ToolCall {
                        id: "c1".to_string(),
                        name: "bash".to_string(),
                        args_json: "{}".to_string(),
                    }],
                    tool_call_id: None,
                    is_error: false,
                },
                Message {
                    role: Role::Tool,
                    content: "failed".to_string(),
                    blocks: Vec::new(),
                    reasoning: None,
                    reasoning_blocks_json: None,
                    tool_calls: Vec::new(),
                    tool_call_id: Some("c1".to_string()),
                    is_error: true,
                },
            ],
            tools: vec![make_tool("bash")],
            max_tokens: None,
            tool_choice: ToolChoice::Auto,
            reasoning_effort: None,
            cache_key: None,
        };
        let body3 = anth.build_request_body(&req3);
        assert_eq!(count_cache_control(&body3), 4);
        assert!(body3["system"][0].get("cache_control").is_some());
        assert!(body3["system"][1].get("cache_control").is_none());
        assert!(body3["system"][2].get("cache_control").is_some());
        let last_msg = body3["messages"].as_array().unwrap().last().unwrap();
        assert_eq!(
            last_msg["content"][0]["cache_control"],
            serde_json::json!({ "type": "ephemeral" })
        );
        assert_eq!(last_msg["content"][0]["is_error"], serde_json::json!(true));

        // 3. Single system block uses only 1 system breakpoint (total 3).
        let req1 = ChatRequest {
            messages: vec![
                make_msg(Role::System, "only-sys"),
                make_msg(Role::User, "hi"),
            ],
            tools: vec![make_tool("bash")],
            max_tokens: None,
            tool_choice: ToolChoice::Auto,
            reasoning_effort: None,
            cache_key: None,
        };
        let body1 = anth.build_request_body(&req1);
        assert_eq!(count_cache_control(&body1), 3);
    }

    #[test]
    fn test_openai_prompt_cache_key_clamps_to_64_unicode_scalars() {
        let oai = HttpModelProvider::new(
            client().unwrap(),
            "https://example.invalid/v1",
            Api::Openai,
            Some("gpt-test".to_string()),
            None,
        );
        // 70 multi-byte Unicode scalar values.
        let long_key = "λ".repeat(70);
        let req = ChatRequest {
            messages: vec![make_msg(Role::User, "hi")],
            tools: Vec::new(),
            max_tokens: None,
            tool_choice: ToolChoice::Auto,
            reasoning_effort: None,
            cache_key: Some(long_key),
        };
        let body = oai.build_request_body(&req);
        let key = body["prompt_cache_key"].as_str().unwrap();
        assert_eq!(key.chars().count(), 64);
        assert_eq!(key, "λ".repeat(64));

        // Short key passes through unchanged.
        let short_req = ChatRequest {
            cache_key: Some("session-123".to_string()),
            ..req
        };
        assert_eq!(
            oai.build_request_body(&short_req)["prompt_cache_key"],
            serde_json::json!("session-123")
        );
    }

    #[test]
    fn test_openai_assistant_reasoning_content_preserved_only_on_tool_call_turns() {
        let messages = vec![
            Message {
                role: Role::Assistant,
                content: String::new(),
                blocks: Vec::new(),
                reasoning: Some("plan tool call".to_string()),
                reasoning_blocks_json: None,
                tool_calls: vec![ToolCall {
                    id: "c1".to_string(),
                    name: "bash".to_string(),
                    args_json: "{}".to_string(),
                }],
                tool_call_id: None,
                is_error: false,
            },
            Message {
                role: Role::Assistant,
                content: "final answer".to_string(),
                blocks: Vec::new(),
                reasoning: Some("final thoughts".to_string()),
                reasoning_blocks_json: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
                is_error: false,
            },
        ];
        let body = openai_messages(&messages);
        assert_eq!(
            body[0]["reasoning_content"],
            serde_json::json!("plan tool call")
        );
        assert!(body[1].get("reasoning_content").is_none());
    }

    #[test]
    fn test_anthropic_tool_result_preserves_is_error_flag() {
        let messages = vec![
            Message {
                role: Role::Tool,
                content: "boom".to_string(),
                blocks: Vec::new(),
                reasoning: None,
                reasoning_blocks_json: None,
                tool_calls: Vec::new(),
                tool_call_id: Some("c1".to_string()),
                is_error: true,
            },
            Message {
                role: Role::Tool,
                content: "ok".to_string(),
                blocks: Vec::new(),
                reasoning: None,
                reasoning_blocks_json: None,
                tool_calls: Vec::new(),
                tool_call_id: Some("c2".to_string()),
                is_error: false,
            },
        ];
        let (_, body) = anthropic_messages(&messages);
        assert_eq!(body[0]["content"][0]["is_error"], serde_json::json!(true));
        assert!(body[0]["content"][1].get("is_error").is_none());
    }

    #[tokio::test]
    async fn test_openai_missing_tool_call_index_never_collides_and_nameless_dropped() {
        // Two parallel tool calls omitting `index`, plus a continuation matching by `id`,
        // plus a pure arg continuation for the most recent call, plus a stray nameless fragment.
        let sse = concat!(
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[",
            "{\"id\":\"call-a\",\"type\":\"function\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"cmd\\\":\"}},",
            "{\"id\":\"call-b\",\"type\":\"function\",\"function\":{\"name\":\"glob\",\"arguments\":\"{\\\"pat\\\":\"}}",
            "]}}]}\n\n",
            // Continuation matching call-a by `id` (still no `index`).
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[",
            "{\"id\":\"call-a\",\"function\":{\"arguments\":\"\\\"ls\\\"}\"}}",
            "]}}]}\n\n",
            // Continuation matching call-b by `id` (still no `index`).
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[",
            "{\"id\":\"call-b\",\"function\":{\"arguments\":\"\\\"*\\\"}\"}}",
            "]}}]}\n\n",
            // Stray nameless tool fragment at explicit index 5 must NOT become name="tool".
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[",
            "{\"index\":5,\"function\":{\"arguments\":\"{\\\"orphan\\\":true}\"}}",
            "]}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: [DONE]\n\n",
        );
        let (_, completion) = run_wire(OpenAiWire, sse).await;
        let completion = completion.expect("completion");
        let calls: Vec<_> = completion
            .message
            .tool_calls
            .iter()
            .map(|c| (c.id.as_str(), c.name.as_str(), c.args_json.as_str()))
            .collect();
        assert_eq!(
            calls,
            vec![
                ("call-a", "bash", "{\"cmd\":\"ls\"}"),
                ("call-b", "glob", "{\"pat\":\"*\"}"),
            ]
        );
    }

    #[tokio::test]
    async fn test_openai_finish_reason_error_network_error_and_delta_refusal() {
        // 1. finish_reason: "network_error" -> ModelFailure { kind: Network }.
        let sse_net = concat!(
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"partial\"},\"finish_reason\":\"\"}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"network_error\"}]}\n\n",
            "data: [DONE]\n\n",
        );
        let (_, res_net) = run_wire(OpenAiWire, sse_net).await;
        let err_net = res_net.unwrap_err();
        let failure_net = err_net.downcast_ref::<ModelFailure>().unwrap();
        assert_eq!(failure_net.kind, ErrorKind::Network);
        assert_eq!(failure_net.partial_text.as_deref(), Some("partial"));

        // 2. finish_reason: "error" -> ModelFailure { kind: Other }.
        let sse_err = concat!(
            "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"error\"}]}\n\n",
            "data: [DONE]\n\n",
        );
        let (_, res_err) = run_wire(OpenAiWire, sse_err).await;
        let err_other = res_err.unwrap_err();
        assert_eq!(
            err_other.downcast_ref::<ModelFailure>().unwrap().kind,
            ErrorKind::Other
        );

        // 3. delta.refusal is surfaced as text deltas and accumulated into content.
        let sse_refusal = concat!(
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"refusal\":\"I cannot \"}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"refusal\":\"assist with that.\"},\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n",
        );
        let (deltas, res_refusal) = run_wire(OpenAiWire, sse_refusal).await;
        assert_eq!(deltas.len(), 2);
        let comp = res_refusal.expect("refusal completes cleanly");
        assert_eq!(comp.message.content, "I cannot assist with that.");
    }

    #[tokio::test]
    async fn test_openai_multi_provider_cached_input_tokens_and_moonshot_choice_usage() {
        // DeepSeek `prompt_cache_hit_tokens`
        let (_, deepseek) = run_wire(
            OpenAiWire,
            concat!(
                "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
                "data: {\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":10,\"prompt_cache_hit_tokens\":80}}\n\n",
                "data: [DONE]\n\n",
            ),
        )
        .await;
        let ds = deepseek.unwrap();
        assert_eq!(ds.usage.input_tokens, 100);
        assert_eq!(ds.usage.cached_input_tokens, Some(80));

        // Z.AI `cached_tokens`
        let (_, zai) = run_wire(
            OpenAiWire,
            concat!(
                "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
                "data: {\"usage\":{\"prompt_tokens\":50,\"completion_tokens\":5,\"cached_tokens\":30}}\n\n",
                "data: [DONE]\n\n",
            ),
        )
        .await;
        assert_eq!(zai.unwrap().usage.cached_input_tokens, Some(30));

        // Anthropic-style proxy `cache_read_input_tokens`
        let (_, proxy) = run_wire(
            OpenAiWire,
            concat!(
                "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
                "data: {\"usage\":{\"prompt_tokens\":60,\"completion_tokens\":6,\"cache_read_input_tokens\":45}}\n\n",
                "data: [DONE]\n\n",
            ),
        )
        .await;
        assert_eq!(proxy.unwrap().usage.cached_input_tokens, Some(45));

        // Moonshot `choices[0].usage` fallback
        let (_, moonshot) = run_wire(
            OpenAiWire,
            concat!(
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"stop\",\"usage\":{\"prompt_tokens\":70,\"completion_tokens\":7,\"cached_tokens\":40}}]}\n\n",
                "data: [DONE]\n\n",
            ),
        )
        .await;
        let ms = moonshot.unwrap();
        assert_eq!(ms.usage.input_tokens, 70);
        assert_eq!(ms.usage.output_tokens, 7);
        assert_eq!(ms.usage.cached_input_tokens, Some(40));
    }

    #[tokio::test]
    async fn test_http_status_classification_separates_429_from_overflow() {
        let server = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::path("/throttle/chat/completions"))
            .respond_with(
                wiremock::ResponseTemplate::new(429).set_body_string("too many tokens per minute"),
            )
            .mount(&server)
            .await;
        wiremock::Mock::given(wiremock::matchers::path("/overflow/chat/completions"))
            .respond_with(
                wiremock::ResponseTemplate::new(400)
                    .set_body_string("Prompt 超长: exceeds configured input limit"),
            )
            .mount(&server)
            .await;

        let req = ChatRequest {
            messages: vec![make_msg(Role::User, "hi")],
            tools: Vec::new(),
            max_tokens: None,
            tool_choice: ToolChoice::Auto,
            reasoning_effort: None,
            cache_key: None,
        };

        let p_throttle = provider_with_key(
            client().unwrap(),
            &format!("{}/throttle", server.uri()),
            Api::Openai,
            Some("m".to_string()),
            None,
        );
        let err_t = p_throttle.complete(req.clone()).await.err().unwrap();
        assert_eq!(
            err_t.downcast_ref::<ModelFailure>().unwrap().kind,
            ErrorKind::Throttled
        );

        let p_overflow = provider_with_key(
            client().unwrap(),
            &format!("{}/overflow", server.uri()),
            Api::Openai,
            Some("m".to_string()),
            None,
        );
        let err_o = p_overflow.complete(req).await.err().unwrap();
        assert_eq!(
            err_o.downcast_ref::<ModelFailure>().unwrap().kind,
            ErrorKind::Overflow
        );
    }

    #[test]
    fn test_thinking_blocks_accumulate_and_replay_openai_and_anthropic() {
        // 1. OpenAI/LiteLLM SSE thinking_blocks (split thinking + signature + redacted + unsigned dropped).
        let mut oai_acc = Accumulated::default();
        let oai_wire = OpenAiWire;
        for chunk in [
            serde_json::json!({"choices":[{"index":0,"delta":{"reasoning_content":"a ","thinking_blocks":[{"type":"thinking","thinking":"a ","index":0}]}}]}),
            serde_json::json!({"choices":[{"index":0,"delta":{"reasoning_content":"b","thinking_blocks":[{"type":"thinking","thinking":"b","index":0}]}}]}),
            serde_json::json!({"choices":[{"index":0,"delta":{"reasoning_content":"","thinking_blocks":[{"type":"thinking","thinking":"","signature":"sig0","index":0}]}}]}),
            serde_json::json!({"choices":[{"index":0,"delta":{"thinking_blocks":[{"type":"redacted_thinking","data":"red1","index":1}]}}]}),
            serde_json::json!({"choices":[{"index":0,"delta":{"thinking_blocks":[{"type":"thinking","thinking":"no-sig","index":2}]}}]}),
            serde_json::json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"read","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}),
        ] {
            oai_wire.event("", &chunk, &mut oai_acc);
        }
        let oai_comp = oai_acc.completion();
        assert_eq!(oai_comp.message.reasoning.as_deref(), Some("a b"));
        let expected_blocks = serde_json::json!([
            {"type": "thinking", "thinking": "a b", "signature": "sig0"},
            {"type": "redacted_thinking", "data": "red1"}
        ]);
        let got_blocks: serde_json::Value =
            serde_json::from_str(oai_comp.message.reasoning_blocks_json.as_deref().unwrap())
                .unwrap();
        assert_eq!(got_blocks, expected_blocks);

        let oai_sent = openai_messages(std::slice::from_ref(&oai_comp.message));
        assert_eq!(oai_sent[0]["thinking_blocks"], expected_blocks);
        assert!(oai_sent[0].get("reasoning_content").is_none());

        // 2. Native Anthropic SSE thinking_delta + signature_delta + redacted_thinking + replay.
        let mut anth_acc = Accumulated::default();
        let anth_wire = AnthropicWire;
        for (ev, chunk) in [
            (
                "content_block_start",
                serde_json::json!({"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}),
            ),
            (
                "content_block_delta",
                serde_json::json!({"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"plan"}}),
            ),
            (
                "content_block_delta",
                serde_json::json!({"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig_anth"}}),
            ),
            (
                "content_block_start",
                serde_json::json!({"type":"content_block_start","index":1,"content_block":{"type":"redacted_thinking","data":"red_anth"}}),
            ),
            (
                "content_block_start",
                serde_json::json!({"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"t1","name":"read"}}),
            ),
            (
                "content_block_delta",
                serde_json::json!({"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{}"}}),
            ),
        ] {
            anth_wire.event(ev, &chunk, &mut anth_acc);
        }
        let anth_comp = anth_acc.completion();
        let (_, anth_sent) = anthropic_messages(&[anth_comp.message]);
        assert_eq!(
            anth_sent[0]["content"],
            serde_json::json!([
                {"type": "thinking", "thinking": "plan", "signature": "sig_anth"},
                {"type": "redacted_thinking", "data": "red_anth"},
                {"type": "tool_use", "id": "t1", "name": "read", "input": {}}
            ])
        );
    }
}
