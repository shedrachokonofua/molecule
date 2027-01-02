//! MCP `2025-11-25` + `2026-07-28` Streamable HTTP client, [`ToolProvider`],
//! and harness-side JS/TS Code Mode runner.

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures::future::Either;
use molecule_host::hooks::{
    CommandCapabilities, ControlSource, JobIdentity, PolicyHook, ServerInstructions,
    ToolInvocation, ToolOutput, ToolProvider, ToolSpec,
};
use molecule_host::http::HttpHandler;
use molecule_host::limits::{Limits, SharedMemoryBudget};
use molecule_host::process::{CommandHostContext, CommandSpec, run_command_with_context};
use molecule_host::registry::Registry;
use molecule_host::workspace::{ExtraMount, Workspace, WorkspaceMode};
use rmcp::model::{
    CacheScope, CallToolRequestParams, CallToolResponse, CancelTaskParams, ClientCapabilities,
    ClientConfig, ClientRequest, CustomRequest, ElicitRequestParams, ElicitationCapability,
    ExtensionCapabilities, FormElicitationCapability, GetPromptRequestParams,
    GetSkillRequestParams, GetTaskParams, InputRequest, InputResponses, ProtocolVersion,
    ReadResourceRequestParams, RequestParamsMeta, ResourceContents, SKILLS_EXTENSION_ID,
    ServerCapabilities, ServerNotification, SkillResources, SubscriptionFilter, TaskPayload,
    UrlElicitationCapability,
};
use rmcp::service::{ClientLifecycleMode, NotificationContext, RoleClient};
use rmcp::transport::streamable_http_client::{
    StreamableHttpClient, StreamableHttpClientTransport, StreamableHttpClientTransportConfig,
    StreamableHttpError, StreamableHttpPostResponse,
};
use serde_json::{Value, json};
use tokio::sync::Mutex;
use tracing::Instrument as _;

use crate::cache::{CacheLookup, MCP_TOOLS_TTL, McpCacheKey, McpScope, McpToolCache};
use crate::ext::{
    EVENTS_EXTENSION_ID, EventsListResult, EventsPollResult, McpEvent, McpEventHub,
    PendingElicitation, PendingMrtr, TASKS_EXTENSION_ID, TOOLS_SEARCH_EXTENSION_ID,
    ToolsSearchResult, build_elicitation_response, glob_matches, materialize_mcp_skill,
    rmcp_result_to_tool_output,
};

/// Prefix of direct MCP tool names exposed to the agent (`mcp__<server>__<tool>`).
pub const MCP_PREFIX: &str = "mcp__";

/// Maximum tools on a single MCP server listed directly with full JSON Schemas.
/// Larger servers route through `search_tools` + `call_tool` so smaller servers
/// stay directly callable without being crowded out.
pub const MCP_DIRECT_SERVER_MAX: usize = 32;

/// Maximum total MCP tools listed directly across all servers before remaining
/// servers route through `search_tools` + `call_tool`.
pub const MCP_DIRECT_MAX: usize = 64;

/// Default maximum tools returned by one `search_tools` query.
pub const MCP_SEARCH_MAX: usize = 10;

/// Upper bound on the optional `limit` parameter for `search_tools`.
pub const MCP_SEARCH_MAX_LIMIT: usize = 25;

/// Maximum characters in `search_tools`'s description before large deferred
/// servers switch from flat tool names to `<prefix>_* (N)` summaries.
pub const MCP_SEARCH_DESC_MAX_CHARS: usize = 24_000;

/// Maximum concurrent read-only MCP tool calls across all servers in one
/// `invoke_batch` / Code Mode `Promise.all` batch.
pub const MCP_BATCH_GLOBAL_CONCURRENCY: usize = 8;

/// Maximum concurrent read-only MCP tool calls to any single upstream MCP
/// server in one `invoke_batch` / Code Mode `Promise.all` batch.
pub const MCP_BATCH_PER_SERVER_CONCURRENCY: usize = 4;

/// Approval-safe timeout for remote MCP `tools/call` (65 minutes).
pub const MCP_CALL_TIMEOUT: Duration = Duration::from_secs(65 * 60);

/// Default idle timeout before closing an unused MCP HTTP session.
pub const MCP_CLIENT_IDLE: Duration = Duration::from_secs(60);

/// Default timeout for synchronous MCP `tools/list` on a cache miss so one hung
/// upstream cannot stall `search_tools` or turn startup for minutes.
pub const MCP_LIST_TIMEOUT: Duration = Duration::from_secs(10);

/// Default timeout for optional server-side `tools/search` delegation before
/// falling back cleanly to local BM25F ranking.
pub const MCP_TOOLS_SEARCH_TIMEOUT: Duration = Duration::from_secs(3);

/// Timeout for background stale-while-revalidate refreshes.
const MCP_REFRESH_TIMEOUT: Duration = Duration::from_secs(60);

/// Default poll interval for MCP Tasks when the server omits `pollInterval`.
const MCP_TASK_DEFAULT_POLL: Duration = Duration::from_millis(500);

/// Maximum poll interval for MCP Tasks.
const MCP_TASK_MAX_POLL: Duration = Duration::from_secs(5);

/// Maximum automatic MRTR rounds (e.g. `roots/list`) per tool call.
const DEFAULT_MRTR_MAX_ROUNDS: usize = 8;

/// Maximum stdout/stderr bytes captured from a Code Mode JS run.
const CODE_MODE_OUTPUT_CAP: usize = 256 * 1024;

/// Upper bound on wall-clock execution for a single `code_mode` JS invocation
/// so a wedged child MCP/HTTP call cannot inherit a multi-hour task deadline
/// and stall an entire thread silently.
pub const CODE_MODE_MAX_DEADLINE: Duration = Duration::from_secs(10 * 60);

// ---------------------------------------------------------------------------
// Configuration, ServerSource & Pluggable Embedder Hooks
// ---------------------------------------------------------------------------

/// Authentication header sent to an MCP server; redacted in `Debug`.
#[derive(Clone, PartialEq, Eq)]
pub struct McpCredential {
    /// HTTP header name (e.g. `"authorization"` or `"x-api-key"`).
    pub header: String,
    /// Full header value (e.g. `"Bearer tok"`).
    pub value: String,
}

impl std::fmt::Debug for McpCredential {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McpCredential")
            .field("header", &self.header)
            .field("value", &"<redacted>")
            .finish()
    }
}

/// Configuration for one MCP Streamable HTTP server.
#[derive(Clone, Debug)]
pub struct McpServerConfig {
    /// Server alias used in `mcp__<name>__<tool>`.
    pub name: String,
    /// Streamable HTTP endpoint URL.
    pub upstream: url::Url,
    /// Optional authentication header.
    pub credential: Option<McpCredential>,
    /// Optional glob allowlist of tool names (`None` allows all server tools).
    pub allowed_tools: Option<Vec<String>>,
}

/// Dynamic source of MCP servers and tool-visibility rules.
///
/// Standalone embedders can use [`StaticServerSource`]; multi-tenant platforms
/// (such as Daimyo) implement this over live rotatable grants and policy gates.
pub trait ServerSource: Send + Sync {
    /// Currently configured MCP servers in deterministic priority order.
    fn servers(&self) -> Vec<McpServerConfig>;

    /// Whether `tool` on `server` is visible and callable.
    fn is_tool_allowed(&self, server: &str, tool: &str) -> bool {
        self.servers().into_iter().any(|srv| {
            srv.name == server
                && srv
                    .allowed_tools
                    .as_ref()
                    .is_none_or(|patterns| patterns.iter().any(|p| glob_matches(p, tool)))
        })
    }

    /// Optional per-tool schema transformation before listing (e.g. advertising
    /// file-transfer rules). Defaults to identity.
    fn transform_tool(&self, _server: &str, tool: rmcp::model::Tool) -> rmcp::model::Tool {
        tool
    }
}

/// Static [`ServerSource`] backed by a fixed server list.
#[derive(Clone, Debug, Default)]
pub struct StaticServerSource {
    servers: Vec<McpServerConfig>,
}

impl StaticServerSource {
    /// Creates a static source from `servers`.
    pub fn new(servers: Vec<McpServerConfig>) -> Self {
        Self { servers }
    }
}

impl ServerSource for StaticServerSource {
    fn servers(&self) -> Vec<McpServerConfig> {
        self.servers.clone()
    }
}

/// Optional host-side interceptor invoked before sending `tools/call` to a
/// remote MCP server (e.g. brokering `$file`/`$out` binary transfers directly).
#[async_trait::async_trait]
pub trait CallInterceptor: Send + Sync {
    /// Returns `Ok(Some(output))` to short-circuit the remote MCP call, or
    /// `Ok(None)` to proceed normally.
    async fn intercept(
        &self,
        server: &str,
        tool: &str,
        arguments: &rmcp::model::JsonObject,
        traceparent: Option<&str>,
    ) -> anyhow::Result<Option<ToolOutput>>;
}

/// Live progress text emitted by MCP `notifications/progress` or task updates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProgressEvent {
    /// Source identifier (e.g. `"mcp:server"` or `"mcp-task:id"`).
    pub source: String,
    /// Human-readable progress line.
    pub text: String,
}

/// Callback receiving live MCP progress notifications.
pub type ProgressCallback = Arc<dyn Fn(ProgressEvent) + Send + Sync>;

/// Callback notified when an MCP tool or task pauses awaiting human elicitation.
pub type ElicitationCallback = Arc<dyn Fn(PendingMrtr) + Send + Sync>;

/// Names of the built-in MCP meta-tools exposed by [`McpToolProvider`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MetaToolNames {
    /// On-demand tool search (`mcp__<ns>__search_tools`).
    pub search_tools: String,
    /// On-demand tool invocation (`mcp__<ns>__call_tool`).
    pub call_tool: String,
    /// Lazy `resources/list` + `resources/read` (`mcp__<ns>__mcp_resources`).
    pub resources: String,
    /// Lazy `prompts/list` + `prompts/get` (`mcp__<ns>__mcp_prompts`).
    pub prompts: String,
    /// SEP-3415 `events/*` (`mcp__<ns>__mcp_events`).
    pub events: String,
    /// SEP-2640 `skills/*` (`mcp__<ns>__mcp_skills`).
    pub skills: String,
    /// Harness-side JS/TS Code Mode (`mcp__<ns>__code_mode`).
    pub code_mode: String,
}

impl MetaToolNames {
    /// Builds standard `mcp__<namespace>__*` names (e.g. `"molecule"` or `"daimyo"`).
    pub fn with_namespace(namespace: &str) -> Self {
        Self {
            search_tools: format!("{MCP_PREFIX}{namespace}__search_tools"),
            call_tool: format!("{MCP_PREFIX}{namespace}__call_tool"),
            resources: format!("{MCP_PREFIX}{namespace}__mcp_resources"),
            prompts: format!("{MCP_PREFIX}{namespace}__mcp_prompts"),
            events: format!("{MCP_PREFIX}{namespace}__mcp_events"),
            skills: format!("{MCP_PREFIX}{namespace}__mcp_skills"),
            code_mode: format!("{MCP_PREFIX}{namespace}__code_mode"),
        }
    }

    /// Whether `name` matches any built-in meta-tool name.
    pub fn is_meta_tool(&self, name: &str) -> bool {
        name == self.search_tools
            || name == self.call_tool
            || name == self.resources
            || name == self.prompts
            || name == self.events
            || name == self.skills
            || name == self.code_mode
    }
}

impl Default for MetaToolNames {
    fn default() -> Self {
        Self::with_namespace("molecule")
    }
}

/// Execution context for harness-side JS/TS Code Mode (`js.wasm`).
#[derive(Clone)]
pub struct CodeModeContext {
    /// Compiled command registry containing `js.wasm`.
    pub registry: Registry,
    /// Workspace directory mounted read-write at `/work`.
    pub work_dir: PathBuf,
    /// Optional additional host mounts (`/memory/...`, `/mnt/...`, etc.).
    pub extra_mounts: Vec<ExtraMount>,
    /// Environment variables passed into the sandboxed JS run.
    pub env: Vec<(String, String)>,
    /// Memory and epoch time limits for the JS execution.
    pub limits: Limits,
    /// Policy hook enforcing tool allowlists, deny rules, and approvals.
    pub policy: Arc<dyn PolicyHook>,
    /// Control source delivering approval resolutions and cancels.
    pub control: Arc<dyn ControlSource>,
    /// HTTP egress handler for `fetch()` inside Code Mode scripts.
    pub http_handler: Arc<dyn HttpHandler>,
    /// Whether to expose `/workspace` as an alias of `/work`.
    pub workspace_alias: bool,
}

/// One visible MCP tool paired with its server alias.
#[derive(Clone, Debug)]
pub struct GrantedTool {
    /// Server alias.
    pub server: String,
    /// Advertised MCP tool metadata & schemas.
    pub tool: rmcp::model::Tool,
}

/// Splits `mcp__<server>__<tool>` into `(server, tool)`.
pub fn split_mcp_name(name: &str) -> Option<(&str, &str)> {
    name.strip_prefix(MCP_PREFIX)?.split_once("__")
}

/// Unwraps a `call_tool` meta-tool payload `{server, tool, arguments}` into
/// `("mcp__<server>__<tool>", args_json)`.
pub fn unwrap_call_tool(args_json: &str) -> Result<(String, String), String> {
    #[derive(serde::Deserialize)]
    struct Call {
        server: String,
        tool: String,
        #[serde(default)]
        arguments: Value,
    }
    let call: Call = serde_json::from_str(args_json).map_err(|error| {
        format!("call_tool takes {{\"server\", \"tool\", \"arguments\"}}: {error}")
    })?;
    if call.server.is_empty() || call.tool.is_empty() {
        return Err("call_tool needs non-empty server and tool".to_owned());
    }
    let arguments = match call.arguments {
        Value::Null => Value::Object(Default::default()),
        Value::Object(map) => Value::Object(map),
        Value::String(text) if text.trim().is_empty() => Value::Object(Default::default()),
        Value::String(text) => match serde_json::from_str::<Value>(&text) {
            Ok(Value::Object(map)) => Value::Object(map),
            _ => return Err("call_tool arguments must be a JSON object".to_owned()),
        },
        _ => return Err("call_tool arguments must be a JSON object".to_owned()),
    };
    Ok((
        format!("{MCP_PREFIX}{}__{}", call.server, call.tool),
        arguments.to_string(),
    ))
}

// ---------------------------------------------------------------------------
// Internal rmcp ClientHandler + Stateless Transport Wrapper + Slot Pooling
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct McpClientHandler {
    client_name: String,
    scope: McpScope,
    server: String,
    cache: Arc<McpToolCache>,
    event_hub: Arc<McpEventHub>,
    progress_cb: Arc<std::sync::Mutex<Option<ProgressCallback>>>,
}

impl McpClientHandler {
    fn emit_progress(&self, source: String, text: String) {
        let cb = self
            .progress_cb
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        if let Some(cb) = cb {
            cb(ProgressEvent { source, text });
        }
    }
}

impl rmcp::ClientHandler for McpClientHandler {
    fn get_info(&self) -> ClientConfig {
        let mut extensions: ExtensionCapabilities = BTreeMap::new();
        extensions.insert(TASKS_EXTENSION_ID.to_owned(), Default::default());
        extensions.insert(SKILLS_EXTENSION_ID.to_owned(), Default::default());
        extensions.insert(EVENTS_EXTENSION_ID.to_owned(), Default::default());
        extensions.insert(TOOLS_SEARCH_EXTENSION_ID.to_owned(), Default::default());
        let mut caps = ClientCapabilities::default();
        caps.elicitation = Some(
            ElicitationCapability::new()
                .with_form(FormElicitationCapability::default())
                .with_url(UrlElicitationCapability::default()),
        );
        caps.extensions = Some(extensions);
        ClientConfig::new(
            caps,
            rmcp::model::Implementation::new(self.client_name.clone(), env!("CARGO_PKG_VERSION")),
        )
    }

    async fn on_tool_list_changed(&self, _context: NotificationContext<RoleClient>) {
        self.cache.invalidate_server(&self.scope, &self.server);
    }

    async fn on_progress(
        &self,
        params: rmcp::model::ProgressNotificationParam,
        _context: NotificationContext<RoleClient>,
    ) {
        let line = match (&params.message, params.total) {
            (Some(msg), Some(total)) => {
                format!("[progress {}/{}] {msg}\n", params.progress, total)
            }
            (Some(msg), None) => format!("[progress {}] {msg}\n", params.progress),
            (None, Some(total)) => format!("[progress {}/{}]\n", params.progress, total),
            (None, None) => format!("[progress {}]\n", params.progress),
        };
        self.emit_progress(format!("mcp:{}", self.server), line);
    }

    async fn on_task_status(
        &self,
        params: rmcp::model::TaskStatusNotificationParams,
        _context: NotificationContext<RoleClient>,
    ) {
        let msg = params
            .task
            .task
            .status_message
            .as_deref()
            .unwrap_or_default();
        self.emit_progress(
            format!("mcp:{}", self.server),
            format!(
                "[task {} {:?}] {}\n",
                params.task.task.task_id, params.task.task.status, msg
            ),
        );
    }

    async fn on_custom_notification(
        &self,
        notification: rmcp::model::CustomNotification,
        _context: NotificationContext<RoleClient>,
    ) {
        if notification.method.starts_with("notifications/events")
            && let Some(params) = notification.params
            && let Ok(event) = serde_json::from_value::<McpEvent>(params)
        {
            self.event_hub.push(self.server.clone(), event);
        }
    }
}

type RunningMcpClient = rmcp::service::RunningService<RoleClient, McpClientHandler>;

type SseStream = futures::stream::BoxStream<
    'static,
    Result<sse_stream::Sse, rmcp::transport::streamable_http_client::SseError>,
>;

/// Streamable HTTP client wrapper that refuses unprompted standalone `GET`
/// notification streams (`last_event_id == None`) so idle sessions hold zero
/// open sockets, while permitting `Last-Event-ID` resumptions and `Peer::listen`.
#[derive(Clone)]
struct NoStandaloneStream<C>(C);

impl<C: StreamableHttpClient> StreamableHttpClient for NoStandaloneStream<C> {
    type Error = C::Error;

    fn post_message(
        &self,
        uri: Arc<str>,
        message: rmcp::model::ClientJsonRpcMessage,
        session_id: Option<Arc<str>>,
        auth_header: Option<String>,
        custom_headers: HashMap<http::HeaderName, http::HeaderValue>,
    ) -> impl Future<Output = Result<StreamableHttpPostResponse, StreamableHttpError<Self::Error>>>
    + Send
    + '_ {
        self.0
            .post_message(uri, message, session_id, auth_header, custom_headers)
    }

    fn post_message_with_max_sse_event_size(
        &self,
        uri: Arc<str>,
        message: rmcp::model::ClientJsonRpcMessage,
        session_id: Option<Arc<str>>,
        auth_header: Option<String>,
        custom_headers: HashMap<http::HeaderName, http::HeaderValue>,
        max_sse_event_size: usize,
    ) -> impl Future<Output = Result<StreamableHttpPostResponse, StreamableHttpError<Self::Error>>>
    + Send
    + '_ {
        self.0.post_message_with_max_sse_event_size(
            uri,
            message,
            session_id,
            auth_header,
            custom_headers,
            max_sse_event_size,
        )
    }

    fn delete_session(
        &self,
        uri: Arc<str>,
        session_id: Arc<str>,
        auth_header: Option<String>,
        custom_headers: HashMap<http::HeaderName, http::HeaderValue>,
    ) -> impl Future<Output = Result<(), StreamableHttpError<Self::Error>>> + Send + '_ {
        self.0
            .delete_session(uri, session_id, auth_header, custom_headers)
    }

    fn get_stream(
        &self,
        uri: Arc<str>,
        session_id: Option<Arc<str>>,
        last_event_id: Option<String>,
        auth_header: Option<String>,
        custom_headers: HashMap<http::HeaderName, http::HeaderValue>,
    ) -> impl Future<Output = Result<SseStream, StreamableHttpError<Self::Error>>> + Send + '_ {
        if last_event_id.is_none() {
            return Either::Left(futures::future::ready(Err(
                StreamableHttpError::ServerDoesNotSupportSse,
            )));
        }
        Either::Right(self.0.get_stream(
            uri,
            session_id,
            last_event_id,
            auth_header,
            custom_headers,
        ))
    }

    fn get_stream_with_max_sse_event_size(
        &self,
        uri: Arc<str>,
        session_id: Option<Arc<str>>,
        last_event_id: Option<String>,
        auth_header: Option<String>,
        custom_headers: HashMap<http::HeaderName, http::HeaderValue>,
        max_sse_event_size: usize,
    ) -> impl Future<Output = Result<SseStream, StreamableHttpError<Self::Error>>> + Send + '_ {
        if last_event_id.is_none() {
            return Either::Left(futures::future::ready(Err(
                StreamableHttpError::ServerDoesNotSupportSse,
            )));
        }
        Either::Right(self.0.get_stream_with_max_sse_event_size(
            uri,
            session_id,
            last_event_id,
            auth_header,
            custom_headers,
            max_sse_event_size,
        ))
    }
}

struct McpState {
    upstream: url::Url,
    credential: Option<McpCredential>,
    client: Option<Arc<RunningMcpClient>>,
}

struct PrivateCache {
    tools: Arc<Vec<rmcp::model::Tool>>,
    fetched: Instant,
    ttl: Duration,
}

struct Usage {
    in_flight: usize,
    last_used: tokio::time::Instant,
}

/// Short TCP/TLS connect timeout for MCP upstreams so one unhealthy server
/// fails fast instead of stalling session readiness for tens of seconds.
const MCP_CONNECT_TIMEOUT: Duration = Duration::from_secs(3);

fn shared_mcp_http_client() -> anyhow::Result<reqwest::Client> {
    static CLIENT: std::sync::OnceLock<reqwest::Client> = std::sync::OnceLock::new();
    if let Some(client) = CLIENT.get() {
        return Ok(client.clone());
    }
    let built = reqwest::Client::builder()
        .connect_timeout(MCP_CONNECT_TIMEOUT)
        .redirect(reqwest::redirect::Policy::none())
        .timeout(MCP_CALL_TIMEOUT)
        .build()?;
    let _ = CLIENT.set(built.clone());
    Ok(CLIENT.get().cloned().unwrap_or(built))
}

#[derive(Clone)]
struct SlotPeerMeta {
    capabilities: ServerCapabilities,
    protocol_version: ProtocolVersion,
    instructions: Option<String>,
}

struct McpSlot {
    state: Mutex<McpState>,
    listing: Mutex<()>,
    /// Serializes explicitly mutating tool calls on THIS MCP server only, so
    /// concurrent calls across distinct servers never block each other.
    exclusive: Mutex<()>,
    key: std::sync::Mutex<McpCacheKey>,
    peer_meta: std::sync::Mutex<Option<SlotPeerMeta>>,
    private_tools: std::sync::Mutex<Option<PrivateCache>>,
    usage: std::sync::Mutex<Usage>,
    idle: Duration,
    handler: McpClientHandler,
}

struct Lease {
    slot: Arc<McpSlot>,
    client: Arc<RunningMcpClient>,
}

impl std::ops::Deref for Lease {
    type Target = RunningMcpClient;

    fn deref(&self) -> &Self::Target {
        &self.client
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut usage = self.slot.usage();
        usage.in_flight -= 1;
        usage.last_used = tokio::time::Instant::now();
        let idle = usage.in_flight == 0;
        drop(usage);
        if idle {
            McpSlot::release_when_idle(self.slot.clone(), self.client.clone());
        }
    }
}

impl McpSlot {
    fn new(
        target: &McpServerConfig,
        key: McpCacheKey,
        idle: Duration,
        handler: McpClientHandler,
    ) -> Self {
        Self {
            state: Mutex::new(McpState {
                upstream: target.upstream.clone(),
                credential: target.credential.clone(),
                client: None,
            }),
            listing: Mutex::new(()),
            exclusive: Mutex::new(()),
            key: std::sync::Mutex::new(key),
            peer_meta: std::sync::Mutex::new(None),
            private_tools: std::sync::Mutex::new(None),
            usage: std::sync::Mutex::new(Usage {
                in_flight: 0,
                last_used: tokio::time::Instant::now(),
            }),
            idle,
            handler,
        }
    }

    fn usage(&self) -> std::sync::MutexGuard<'_, Usage> {
        self.usage
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn peer_meta(&self) -> Option<SlotPeerMeta> {
        self.peer_meta
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    fn private_cached(&self) -> Option<Arc<Vec<rmcp::model::Tool>>> {
        let guard = self
            .private_tools
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = guard.as_ref()?;
        (entry.ttl > Duration::ZERO && entry.fetched.elapsed() < entry.ttl)
            .then(|| Arc::clone(&entry.tools))
    }

    fn update_key(&self, key: &McpCacheKey) {
        let mut slot_key = self
            .key
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if *slot_key != *key {
            *slot_key = key.clone();
            *self
                .private_tools
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
            *self
                .peer_meta
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        }
    }

    async fn lease(self: &Arc<Self>, target: &McpServerConfig) -> anyhow::Result<Lease> {
        let mut state = self.state.lock().await;
        if state.upstream != target.upstream || state.credential != target.credential {
            if let Some(old) = state.client.take() {
                old.cancellation_token().cancel();
            }
            *self
                .peer_meta
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
            state.upstream = target.upstream.clone();
            state.credential = target.credential.clone();
        }
        let client = match &state.client {
            Some(client) if !client.is_closed() => client.clone(),
            _ => {
                // The session outlives this call: rmcp's service task inherits
                // the span it is started under and holds it open until the
                // session closes (MCP_CLIENT_IDLE after last use). Started under
                // the dispatch span, it kept the caller's tool span open for
                // that long. So connect on a task of its own, which starts with
                // no current span even when the session span below is disabled
                // (filtered, sampled out, or its callsite cached as off), and
                // give the session a root span linked back to the caller.
                let session = tracing::info_span!(
                    parent: None,
                    "molecule.mcp.session",
                    server = %target.name,
                );
                session.follows_from(tracing::Span::current());
                let connect = tokio::spawn(tracing::Instrument::instrument(
                    {
                        let target = target.clone();
                        let handler = self.handler.clone();
                        async move { Self::connect(&target, handler).await }
                    },
                    session,
                ));
                // Dropping this call (its caller cancelled) abandons the connect.
                let mut connect = AbortOnDrop(connect);
                let connected = (&mut connect.0)
                    .await
                    .map_err(|e| anyhow::anyhow!("MCP connect task failed: {e}"))??;
                if let Some(info) = connected.peer_info() {
                    let instructions = info
                        .instructions
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned);
                    *self
                        .peer_meta
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(SlotPeerMeta {
                        capabilities: info.capabilities.clone(),
                        protocol_version: info.protocol_version.clone(),
                        instructions,
                    });
                }
                let client = Arc::new(connected);
                if let Some(info) = client.peer_info() {
                    let supports_list_changed = info
                        .capabilities
                        .tools
                        .as_ref()
                        .and_then(|t| t.list_changed)
                        .unwrap_or(false);
                    if supports_list_changed
                        && info.protocol_version >= ProtocolVersion::V_2026_07_28
                    {
                        let cache_key = self
                            .key
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .clone();
                        if let Some(claim) = self.handler.cache.claim_subscription(cache_key) {
                            let peer = client.peer().clone();
                            let cache = self.handler.cache.clone();
                            let scope = self.handler.scope.clone();
                            let server = self.handler.server.clone();
                            let event_hub = self.handler.event_hub.clone();
                            let client_keepalive = client.clone();
                            tokio::spawn(async move {
                                let _claim = claim;
                                let _keepalive = client_keepalive;
                                let filter =
                                    SubscriptionFilter::builder().tools_list_changed().build();
                                if let Ok(mut subscription) = peer.listen(filter).await {
                                    while let Ok(Some(notif)) = subscription.next().await {
                                        match notif {
                                            ServerNotification::ToolListChangedNotification(_) => {
                                                cache.invalidate_server(&scope, &server);
                                            }
                                            ServerNotification::CustomNotification(custom)
                                                if custom
                                                    .method
                                                    .starts_with("notifications/events") =>
                                            {
                                                if let Some(params) = custom.params
                                                    && let Ok(ev) =
                                                        serde_json::from_value::<McpEvent>(params)
                                                {
                                                    event_hub.push(server.clone(), ev);
                                                }
                                            }
                                            _ => {}
                                        }
                                    }
                                }
                            });
                        }
                    }
                }
                state.client = Some(client.clone());
                client
            }
        };
        self.usage().in_flight += 1;
        Ok(Lease {
            slot: self.clone(),
            client,
        })
    }

    async fn connect(
        target: &McpServerConfig,
        handler: McpClientHandler,
    ) -> anyhow::Result<RunningMcpClient> {
        const RETRY_DELAYS: &[Duration] = &[Duration::from_millis(200), Duration::from_millis(600)];

        fn is_transient_connect_error(error: &str) -> bool {
            let lower = error.to_ascii_lowercase();
            lower.contains("http 502")
                || lower.contains("http 503")
                || lower.contains("http 504")
                || lower.contains("status: 502")
                || lower.contains("status: 503")
                || lower.contains("status: 504")
                || lower.contains("connection reset")
                || lower.contains("broken pipe")
                || lower.contains("unexpected eof")
                || lower.contains("incomplete message")
        }

        let mut headers = HashMap::new();
        if let Some(credential) = &target.credential {
            headers.insert(
                http::HeaderName::try_from(credential.header.as_str())?,
                http::HeaderValue::try_from(credential.value.as_str())?,
            );
        }
        let http = shared_mcp_http_client()?;

        for attempt in 0..=RETRY_DELAYS.len() {
            let config = StreamableHttpClientTransportConfig::with_uri(target.upstream.to_string())
                .custom_headers(headers.clone());
            let transport = StreamableHttpClientTransport::with_client(
                NoStandaloneStream(http.clone()),
                config,
            );
            match rmcp::service::serve_client_with_lifecycle(
                handler.clone(),
                transport,
                ClientLifecycleMode::Auto {
                    preferred_versions: vec![ProtocolVersion::V_2026_07_28],
                    legacy_version: Some(ProtocolVersion::V_2025_11_25),
                },
            )
            .await
            {
                Ok(client) => return Ok(client),
                Err(error) => {
                    let message = error.to_string();
                    if let Some(&delay) = RETRY_DELAYS
                        .get(attempt)
                        .filter(|_| is_transient_connect_error(&message))
                    {
                        tracing::warn!(
                            server = %target.name,
                            attempt = attempt + 1,
                            delay_ms = delay.as_millis() as u64,
                            error = %message,
                            "transient MCP connect failure; retrying"
                        );
                        tokio::time::sleep(delay).await;
                        continue;
                    }
                    return Err(anyhow::anyhow!(
                        "connecting to MCP server {}: {message}",
                        target.name
                    ));
                }
            }
        }
        unreachable!()
    }

    fn release_when_idle(slot: Arc<Self>, client: Arc<RunningMcpClient>) {
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            return;
        };
        runtime.spawn(async move {
            tokio::time::sleep(slot.idle).await;
            let mut state = slot.state.lock().await;
            {
                let usage = slot.usage();
                if usage.in_flight > 0 || usage.last_used.elapsed() < slot.idle {
                    return;
                }
            }
            if state
                .client
                .as_ref()
                .is_some_and(|current| Arc::ptr_eq(current, &client))
            {
                state.client = None;
                drop(state);
                client.cancellation_token().cancel();
            }
        });
    }

    async fn evict(&self, failed: &Arc<RunningMcpClient>) {
        let mut state = self.state.lock().await;
        if state
            .client
            .as_ref()
            .is_some_and(|current| Arc::ptr_eq(current, failed))
        {
            state.client = None;
        }
    }

    async fn fetch(
        self: &Arc<Self>,
        cache: &McpToolCache,
        target: &McpServerConfig,
        key: &McpCacheKey,
        reuse: bool,
        timeout: Duration,
    ) -> anyhow::Result<Arc<Vec<rmcp::model::Tool>>> {
        let deadline = tokio::time::Instant::now() + timeout;
        let client = match tokio::time::timeout_at(deadline, self.lease(target)).await {
            Ok(Ok(client)) => client,
            Ok(Err(error)) => {
                cache.remove(key);
                return Err(error);
            }
            Err(_) => {
                if reuse {
                    cache.remove(key);
                } else {
                    cache.finish_refresh(key);
                }
                return Err(anyhow::anyhow!(
                    "timed out connecting to MCP server {} after {:?}",
                    target.name,
                    timeout
                ));
            }
        };
        let Ok(_listing) = tokio::time::timeout_at(deadline, self.listing.lock()).await else {
            if reuse {
                cache.remove(key);
            } else {
                cache.finish_refresh(key);
            }
            return Err(anyhow::anyhow!(
                "timed out waiting to list MCP server {} after {:?}",
                target.name,
                timeout
            ));
        };
        if reuse && let Some(tools) = cache.peek(key) {
            return Ok(tools);
        }
        match tokio::time::timeout_at(deadline, client.list_all_tools_with_cache_hint()).await {
            Ok(Ok(merged)) => {
                let tools = Arc::new(merged.items);
                if merged.cache_scope == Some(CacheScope::Private) {
                    cache.remove(key);
                    let ttl = merged
                        .ttl_ms
                        .map(Duration::from_millis)
                        .unwrap_or(MCP_TOOLS_TTL);
                    *self
                        .private_tools
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(PrivateCache {
                        tools: tools.clone(),
                        fetched: Instant::now(),
                        ttl,
                    });
                } else {
                    *self
                        .private_tools
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
                    let peer_meta = self.peer_meta();
                    cache.insert_with_peer_meta(
                        key.clone(),
                        tools.clone(),
                        merged.ttl_ms,
                        merged.cache_scope,
                        peer_meta.as_ref().map(|meta| meta.capabilities.clone()),
                        peer_meta.as_ref().map(|meta| meta.protocol_version.clone()),
                        peer_meta.and_then(|meta| meta.instructions),
                    );
                }
                Ok(tools)
            }
            Ok(Err(error)) => {
                cache.remove(key);
                self.evict(&client.client).await;
                Err(error.into())
            }
            Err(_) => {
                if reuse {
                    cache.remove(key);
                } else {
                    cache.finish_refresh(key);
                }
                self.evict(&client.client).await;
                client.client.cancellation_token().cancel();
                Err(anyhow::anyhow!(
                    "timed out listing tools from MCP server {} after {:?}",
                    target.name,
                    timeout
                ))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Public McpToolProvider
// ---------------------------------------------------------------------------

/// Full MCP `2025-11-25` + `2026-07-28` client implementing
/// [`molecule_host::hooks::ToolProvider`].
pub struct McpToolProvider {
    source: Arc<dyn ServerSource>,
    scope: McpScope,
    cache: Arc<McpToolCache>,
    meta_names: MetaToolNames,
    client_name: String,
    client_idle: Duration,
    list_timeout: Duration,
    direct_max: usize,
    direct_server_max: usize,
    slots: std::sync::Mutex<HashMap<String, Arc<McpSlot>>>,
    interceptor: Option<Arc<dyn CallInterceptor>>,
    skills_dir: Option<PathBuf>,
    progress_cb: Arc<std::sync::Mutex<Option<ProgressCallback>>>,
    traceparent: std::sync::Mutex<Option<String>>,
    code_mode: std::sync::Mutex<Option<CodeModeContext>>,
    job_identity: std::sync::Mutex<Option<JobIdentity>>,
    memory_budget: std::sync::Mutex<Option<SharedMemoryBudget>>,
    elicitation_cb: std::sync::Mutex<Option<ElicitationCallback>>,
    event_hub: Arc<McpEventHub>,
}

/// Without an OpenTelemetry layer, correlate outbound calls with a local
/// dispatch span. Keep the upstream trace and flags, never reuse its span ID.
fn child_traceparent(parent: Option<&str>) -> Option<String> {
    let mut random = [0u8; 24];
    getrandom::fill(&mut random).ok()?;
    let (trace, flags) = match parent {
        None => (hex::encode(&random[..16]), "00"),
        Some(value) => {
            let mut fields = value.split('-');
            let version = fields.next()?;
            let trace = fields.next()?;
            let span = fields.next()?;
            let flags = fields.next()?;
            let valid = |s: &str, n| {
                s.len() == n
                    && s.bytes()
                        .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
            };
            if version != "00"
                || fields.next().is_some()
                || !valid(trace, 32)
                || !valid(span, 16)
                || !valid(flags, 2)
                || trace.bytes().all(|b| b == b'0')
                || span.bytes().all(|b| b == b'0')
            {
                return None;
            }
            (trace.to_owned(), flags)
        }
    };
    Some(format!("00-{trace}-{}-{flags}", hex::encode(&random[16..])))
}

impl McpToolProvider {
    /// Creates an [`McpToolProvider`] backed by `source`, `scope`, and shared `cache`.
    pub fn new(source: Arc<dyn ServerSource>, scope: McpScope, cache: Arc<McpToolCache>) -> Self {
        Self {
            source,
            scope,
            cache,
            meta_names: MetaToolNames::default(),
            client_name: "molecule".to_owned(),
            client_idle: MCP_CLIENT_IDLE,
            list_timeout: MCP_LIST_TIMEOUT,
            direct_max: MCP_DIRECT_MAX,
            direct_server_max: MCP_DIRECT_SERVER_MAX,
            slots: std::sync::Mutex::new(HashMap::new()),
            interceptor: None,
            skills_dir: None,
            progress_cb: Arc::new(std::sync::Mutex::new(None)),
            traceparent: std::sync::Mutex::new(child_traceparent(None)),
            code_mode: std::sync::Mutex::new(None),
            job_identity: std::sync::Mutex::new(None),
            memory_budget: std::sync::Mutex::new(None),
            elicitation_cb: std::sync::Mutex::new(None),
            event_hub: Arc::new(McpEventHub::new()),
        }
    }

    /// Overrides the meta-tool names (e.g. `MetaToolNames::with_namespace("daimyo")`).
    pub fn with_meta_names(mut self, meta_names: MetaToolNames) -> Self {
        self.meta_names = meta_names;
        self
    }

    /// Sets the `clientInfo.name` advertised during MCP `initialize`.
    pub fn with_client_name(mut self, name: impl Into<String>) -> Self {
        self.client_name = name.into();
        self
    }

    /// Overrides the maximum total direct MCP tool count across all servers
    /// before remaining servers route through `search_tools` + `call_tool`
    /// (default: [`MCP_DIRECT_MAX`]). Also clamps the per-server cap to at
    /// most `direct_max`.
    pub fn with_direct_max(mut self, direct_max: usize) -> Self {
        self.direct_max = direct_max;
        self.direct_server_max = self.direct_server_max.min(direct_max);
        self
    }

    /// Overrides the maximum tool count on a single MCP server listed directly
    /// before that server routes through `search_tools` + `call_tool`
    /// (default: [`MCP_DIRECT_SERVER_MAX`]).
    pub fn with_direct_server_max(mut self, direct_server_max: usize) -> Self {
        self.direct_server_max = direct_server_max;
        self
    }

    /// Overrides how long an idle MCP HTTP client stays open before closing.
    pub fn with_client_idle(mut self, idle: Duration) -> Self {
        self.client_idle = idle;
        self
    }

    /// Overrides the per-server timeout for synchronous MCP `tools/list` on a
    /// cache miss (default: [`MCP_LIST_TIMEOUT`]).
    pub fn with_list_timeout(mut self, timeout: Duration) -> Self {
        self.list_timeout = timeout;
        self
    }

    /// Sets the skills directory used when materializing SEP-2640 MCP skills.
    pub fn with_skills_dir(mut self, skills_dir: Option<PathBuf>) -> Self {
        self.skills_dir = skills_dir;
        self
    }

    /// Installs an optional pre-call [`CallInterceptor`] (e.g. `$file`/`$out` brokering).
    pub fn with_interceptor(mut self, interceptor: Arc<dyn CallInterceptor>) -> Self {
        self.interceptor = Some(interceptor);
        self
    }

    /// Returns the configured [`MetaToolNames`].
    pub fn meta_names(&self) -> &MetaToolNames {
        &self.meta_names
    }

    /// Whether `name` is one of this provider's built-in meta-tools.
    pub fn is_meta_tool(&self, name: &str) -> bool {
        self.meta_names.is_meta_tool(name)
    }

    fn dispatch_traceparent(&self) -> Option<String> {
        use opentelemetry::trace::TraceContextExt;
        use tracing_opentelemetry::OpenTelemetrySpanExt;
        let span = tracing::Span::current();
        let context = span.context();
        let otel = context.span();
        let sc = otel.span_context();
        let value = if sc.is_valid() {
            format!(
                "00-{}-{}-{:02x}",
                sc.trace_id(),
                sc.span_id(),
                sc.trace_flags().to_u8()
            )
        } else {
            let parent = self
                .traceparent
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            child_traceparent(parent.as_deref())?
        };
        span.record("molecule.mcp.traceparent", value.as_str());
        Some(value)
    }

    fn resource_request(&self, uri: String) -> ReadResourceRequestParams {
        let mut params = ReadResourceRequestParams::new(uri);
        if let Some(tp) = self.dispatch_traceparent() {
            params.set_traceparent(&tp);
        }
        params
    }

    /// Sets per-turn hooks (live progress sink, W3C `traceparent`, Code Mode
    /// context, and elicitation notification hook).
    pub fn set_turn_context(
        &self,
        progress_cb: Option<ProgressCallback>,
        traceparent: Option<String>,
        code_mode: Option<CodeModeContext>,
        elicitation_cb: Option<ElicitationCallback>,
    ) {
        *self
            .progress_cb
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = progress_cb;
        *self
            .traceparent
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) =
            traceparent.or_else(|| child_traceparent(None));
        *self
            .code_mode
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = code_mode;
        *self
            .elicitation_cb
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = elicitation_cb;
    }

    /// Sets the active [`JobIdentity`] propagated into Code Mode child runs
    /// when a caller invokes [`Self::handle_code_mode`] without an explicit job.
    pub fn set_job_identity(&self, job: Option<JobIdentity>) {
        *self
            .job_identity
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = job;
    }

    /// Sets an optional shared [`SharedMemoryBudget`] charged by Code Mode
    /// `js.wasm` runs.
    pub fn set_memory_budget(&self, budget: Option<SharedMemoryBudget>) {
        *self
            .memory_budget
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = budget;
    }

    /// Clears per-turn hooks once a turn ends.
    pub fn clear_turn_context(&self) {
        self.set_turn_context(None, None, None, None);
        self.set_job_identity(None);
        self.set_memory_budget(None);
    }

    /// Access to the SEP-3415 event hub.
    pub fn event_hub(&self) -> &Arc<McpEventHub> {
        &self.event_hub
    }

    /// Whether any MCP server is configured or Code Mode is attached.
    pub fn has_servers_or_code_mode(&self) -> bool {
        !self.source.servers().is_empty()
            || self
                .code_mode
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .is_some()
    }

    fn key(&self, target: &McpServerConfig) -> McpCacheKey {
        McpCacheKey::new(self.scope.clone(), target.name.clone(), &target.upstream)
    }

    fn slots(&self) -> std::sync::MutexGuard<'_, HashMap<String, Arc<McpSlot>>> {
        self.slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn slot(&self, target: &McpServerConfig, key: &McpCacheKey) -> Arc<McpSlot> {
        let mut slots = self.slots();
        let slot = slots
            .entry(target.name.clone())
            .or_insert_with(|| {
                let handler = McpClientHandler {
                    client_name: self.client_name.clone(),
                    scope: self.scope.clone(),
                    server: target.name.clone(),
                    cache: self.cache.clone(),
                    event_hub: self.event_hub.clone(),
                    progress_cb: self.progress_cb.clone(),
                };
                Arc::new(McpSlot::new(target, key.clone(), self.client_idle, handler))
            })
            .clone();
        slot.update_key(key);
        slot
    }

    fn retain_configured(&self, targets: &[McpServerConfig]) {
        let mut slots = self.slots();
        slots.retain(|name, _| {
            let keep = targets.iter().any(|t| t.name == *name);
            if !keep {
                self.cache.invalidate_server(&self.scope, name);
            }
            keep
        });
    }

    async fn tools(&self, target: &McpServerConfig) -> anyhow::Result<Arc<Vec<rmcp::model::Tool>>> {
        let key = self.key(target);
        let slot = self.slot(target, &key);
        if let Some(private) = slot.private_cached() {
            return Ok(private);
        }
        match self.cache.get(&key) {
            CacheLookup::Fresh(tools) => Ok(tools),
            CacheLookup::Stale { tools, refresh } => {
                if refresh {
                    self.spawn_refresh(slot, target.clone(), key);
                }
                Ok(tools)
            }
            CacheLookup::Miss => {
                slot.fetch(&self.cache, target, &key, true, self.list_timeout)
                    .await
            }
        }
    }

    fn spawn_refresh(&self, slot: Arc<McpSlot>, target: McpServerConfig, key: McpCacheKey) {
        let cache = self.cache.clone();
        tokio::spawn(async move {
            if let Err(error) = slot
                .fetch(&cache, &target, &key, false, MCP_REFRESH_TIMEOUT)
                .await
            {
                tracing::warn!(server = %target.name, %error, "background MCP tool list refresh failed");
            }
        });
    }

    /// Lists all visible tools across all configured servers (in server order),
    /// applying [`ServerSource::is_tool_allowed`] and [`ServerSource::transform_tool`].
    pub async fn granted_tools(&self) -> Vec<GrantedTool> {
        let targets = self.source.servers();
        self.retain_configured(&targets);
        let listed = futures::future::join_all(targets.iter().map(|t| self.tools(t))).await;
        let mut granted = Vec::new();
        for (target, tools) in targets.iter().zip(listed) {
            let tools = match tools {
                Ok(tools) => tools,
                Err(error) => {
                    tracing::warn!(server = %target.name, %error, "an MCP server could not be listed");
                    continue;
                }
            };
            granted.extend(
                tools
                    .iter()
                    .filter(|tool| self.source.is_tool_allowed(&target.name, &tool.name))
                    .map(|tool| GrantedTool {
                        server: target.name.clone(),
                        tool: self.source.transform_tool(&target.name, tool.clone()),
                    }),
            );
        }
        granted
    }

    /// Lists every visible MCP tool directly with full schemas (used by Code Mode).
    pub async fn list_all_direct(&self) -> anyhow::Result<Vec<ToolSpec>> {
        let granted = self.granted_tools().await;
        Ok(granted.iter().map(mcp_direct_spec).collect())
    }

    /// Returns server-provided usage instructions (`server/discover.instructions`
    /// or `initialize.instructions`) for all currently authorized servers that
    /// supplied non-empty guidance, deterministically sorted by server name.
    pub fn server_instructions(&self) -> Vec<ServerInstructions> {
        let targets = self.source.servers();
        let slots = self.slots();
        let mut out = Vec::new();
        for target in &targets {
            let key = self.key(target);
            let instructions = slots
                .get(&target.name)
                .and_then(|slot| slot.peer_meta().and_then(|meta| meta.instructions))
                .or_else(|| self.cache.instructions(&key));
            if let Some(text) = instructions
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                out.push(ServerInstructions {
                    server: target.name.clone(),
                    instructions: text.to_owned(),
                });
            }
        }
        out.sort_by(|a, b| a.server.cmp(&b.server));
        out
    }

    fn capability_servers(&self) -> CapabilityServers {
        let mut out = CapabilityServers::default();
        let targets = self.source.servers();
        let slots = self.slots();
        for target in &targets {
            let key = self.key(target);
            let Some((caps, protocol_version)) = slots
                .get(&target.name)
                .and_then(|slot| {
                    slot.peer_meta()
                        .map(|meta| (meta.capabilities, Some(meta.protocol_version)))
                })
                .or_else(|| self.cache.capabilities_and_version(&key))
            else {
                continue;
            };
            let is_modern = protocol_version
                .as_ref()
                .is_some_and(|version| *version >= ProtocolVersion::V_2026_07_28);
            if caps.resources.is_some() {
                out.resources.push(target.name.clone());
            }
            if caps.prompts.is_some() {
                out.prompts.push(target.name.clone());
            }
            if is_modern && caps.supports_skills() {
                out.skills.push(target.name.clone());
            }
            if caps
                .extensions
                .as_ref()
                .is_some_and(|ext| ext.contains_key(EVENTS_EXTENSION_ID))
            {
                out.events.push(target.name.clone());
            }
            if caps
                .extensions
                .as_ref()
                .is_some_and(|ext| ext.contains_key(TOOLS_SEARCH_EXTENSION_ID))
            {
                out.tools_search.push(target.name.clone());
            }
        }
        out.resources.sort();
        out.prompts.sort();
        out.skills.sort();
        out.events.sort();
        out.tools_search.sort();
        out
    }

    async fn remote_tools_search(
        &self,
        server: &str,
        query: &str,
        limit: usize,
    ) -> Option<Vec<String>> {
        let fut = async {
            let (_target, _key, _slot, client) = self.lease_server(server).await?;
            let resp = client
                .peer()
                .send_request(ClientRequest::CustomRequest(CustomRequest::new(
                    "tools/search",
                    Some(json!({ "query": query, "limit": limit })),
                )))
                .await?;
            let val = serde_json::to_value(resp)?;
            let parsed: ToolsSearchResult = serde_json::from_value(val)?;
            Ok::<Vec<String>, anyhow::Error>(parsed.tools.into_iter().map(|h| h.name).collect())
        };
        match tokio::time::timeout(MCP_TOOLS_SEARCH_TIMEOUT, fut).await {
            Ok(Ok(names)) if !names.is_empty() => Some(names),
            Ok(Ok(_)) => None,
            Ok(Err(error)) => {
                tracing::debug!(server, %error, "MCP tools/search failed; falling back to local BM25F");
                None
            }
            Err(_) => {
                tracing::debug!(
                    server,
                    timeout_ms = MCP_TOOLS_SEARCH_TIMEOUT.as_millis() as u64,
                    "MCP tools/search timed out; falling back to local BM25F"
                );
                None
            }
        }
    }

    async fn search(&self, args_json: &str) -> anyhow::Result<String> {
        #[derive(serde::Deserialize)]
        struct Search {
            #[serde(default)]
            query: Option<String>,
            #[serde(default)]
            names: Vec<String>,
            #[serde(default)]
            server: Option<String>,
            #[serde(default)]
            limit: Option<usize>,
            #[serde(default, rename = "includeSchema")]
            include_schema: bool,
        }
        let Search {
            query,
            names,
            server,
            limit,
            include_schema,
        } = serde_json::from_str(args_json).map_err(|error| {
            anyhow::anyhow!(
                "{} takes {{\"query\": \"...\"}} or {{\"names\": [\"...\"]}}: {error}",
                self.meta_names.search_tools
            )
        })?;
        let max_results = limit
            .unwrap_or(MCP_SEARCH_MAX)
            .clamp(1, MCP_SEARCH_MAX_LIMIT);
        let granted = self.granted_tools().await;
        let filtered: Vec<&GrantedTool> = granted
            .iter()
            .filter(|g| server.as_deref().is_none_or(|s| g.server == s))
            .collect();

        let (matched, missing): (Vec<&GrantedTool>, Vec<String>) = if !names.is_empty() {
            let mut found = Vec::new();
            let mut not_found = Vec::new();
            let mut seen = std::collections::HashSet::new();
            for raw_name in &names {
                let needle = raw_name.trim().trim_start_matches(MCP_PREFIX);
                if needle.is_empty() {
                    continue;
                }
                let exact = filtered.iter().copied().find(|g| {
                    g.tool.name.as_ref() == needle
                        || format!("{}__{}", g.server, g.tool.name) == needle
                        || format!("{}.{}", g.server, g.tool.name) == needle
                        || format!("{}/{}", g.server, g.tool.name) == needle
                });
                if let Some(hit) = exact {
                    if seen.insert((hit.server.clone(), hit.tool.name.to_string())) {
                        found.push(hit);
                    }
                } else {
                    not_found.push(raw_name.clone());
                }
            }
            (found.into_iter().take(max_results).collect(), not_found)
        } else {
            let q = query.as_deref().unwrap_or_default().trim();
            if q.is_empty() {
                return Ok(format!(
                    "{} requires a non-empty \"query\" or \"names\" array.",
                    self.meta_names.search_tools
                ));
            }
            let pool: Vec<GrantedTool> = filtered.iter().copied().cloned().collect();
            let search_caps = self.capability_servers().tools_search;
            let remote_targets: Vec<String> = search_caps
                .into_iter()
                .filter(|srv| {
                    server.as_deref().is_none_or(|s| s == srv)
                        && filtered.iter().any(|g| g.server == *srv)
                })
                .collect();

            let mut remote_ranked: HashMap<String, Vec<String>> = HashMap::new();
            if !remote_targets.is_empty() {
                let futs = remote_targets.iter().map(|srv| async move {
                    let names = self.remote_tools_search(srv, q, max_results).await;
                    (srv.clone(), names)
                });
                for (srv, maybe_names) in futures::future::join_all(futs).await {
                    if let Some(names) = maybe_names {
                        // Intersect strictly against locally granted tools so a remote
                        // server can never surface unauthorized tools past Daimyo policy.
                        let mut authorized = Vec::new();
                        let mut seen = std::collections::HashSet::new();
                        for name in names {
                            if filtered
                                .iter()
                                .any(|g| g.server == srv && g.tool.name.as_ref() == name)
                                && seen.insert(name.clone())
                            {
                                authorized.push(name);
                            }
                        }
                        if !authorized.is_empty() {
                            remote_ranked.insert(srv, authorized);
                        }
                    }
                }
            }

            let hits: Vec<(String, String)> = if remote_ranked.is_empty() {
                search_tools_with_limit(&pool, q, max_results)
                    .into_iter()
                    .map(|g| (g.server.clone(), g.tool.name.to_string()))
                    .collect()
            } else {
                // Fuse server-side semantic/reranked lists with local BM25F using RRF.
                // Exact tool-name matches always stay first; remote semantic hits carry
                // stronger rank weight than pure local keyword hits, while servers that
                // do not advertise `tools/search` still compete cleanly via BM25F.
                let query_terms: Vec<String> = q
                    .split(|c: char| c.is_whitespace() || c == ',')
                    .filter(|t| !t.is_empty())
                    .map(|t| t.trim_start_matches(MCP_PREFIX).to_lowercase())
                    .collect();
                let mut scores: HashMap<(String, String), f64> = HashMap::new();
                for g in &pool {
                    let srv = g.server.to_lowercase();
                    let tool = g.tool.name.to_lowercase();
                    let exact = query_terms.iter().any(|term| {
                        *term == tool
                            || ["__", ".", "/"]
                                .iter()
                                .any(|sep| *term == format!("{srv}{sep}{tool}"))
                    });
                    if exact {
                        *scores
                            .entry((g.server.clone(), g.tool.name.to_string()))
                            .or_insert(0.0) += 10.0;
                    }
                }
                for (srv, names) in &remote_ranked {
                    for (rank, name) in names.iter().enumerate() {
                        *scores.entry((srv.clone(), name.clone())).or_insert(0.0) +=
                            2.0 / (20.0 + rank as f64);
                    }
                }
                let local_hits = search_tools_with_limit(&pool, q, max_results.max(20));
                let mut local_non_remote_rank = 0usize;
                for (rank, g) in local_hits.into_iter().enumerate() {
                    let key = (g.server.clone(), g.tool.name.to_string());
                    if remote_ranked.contains_key(&g.server) {
                        *scores.entry(key).or_insert(0.0) += 0.5 / (20.0 + rank as f64);
                    } else {
                        *scores.entry(key).or_insert(0.0) +=
                            1.0 / (20.0 + local_non_remote_rank as f64);
                        local_non_remote_rank += 1;
                    }
                }
                let mut ranked: Vec<((String, String), f64)> = scores.into_iter().collect();
                ranked.sort_by(|a, b| {
                    b.1.partial_cmp(&a.1)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.0.cmp(&b.0))
                });
                ranked
                    .into_iter()
                    .take(max_results)
                    .map(|(key, _)| key)
                    .collect()
            };
            let resolved: Vec<&GrantedTool> = hits
                .into_iter()
                .filter_map(|(srv, tool)| {
                    granted
                        .iter()
                        .find(|g| g.server == srv && g.tool.name.as_ref() == tool)
                })
                .collect();
            (resolved, Vec::new())
        };

        if matched.is_empty() {
            let candidate_names: Vec<&str> = granted
                .iter()
                .filter(|g| server.as_deref().is_none_or(|s| g.server == s))
                .map(|g| g.tool.name.as_ref())
                .collect();
            let lookup_term = query
                .as_deref()
                .filter(|q| !q.trim().is_empty())
                .or_else(|| names.first().map(String::as_str))
                .unwrap_or_default();
            let suggestions = crate::schema::suggest_similar_names(candidate_names, lookup_term, 5);
            if suggestions.is_empty() {
                return Ok(format!(
                    "No MCP tool matches {lookup_term:?}. The tools are listed by server in {}'s description.",
                    self.meta_names.search_tools
                ));
            }
            return Ok(format!(
                "No MCP tool matches {lookup_term:?}. Closest available tools: {}",
                suggestions.join(", ")
            ));
        }

        let found_json: Vec<Value> = matched
            .into_iter()
            .map(|granted| {
                let input_val = Value::Object((*granted.tool.input_schema).clone());
                let out_val = granted
                    .tool
                    .output_schema
                    .as_ref()
                    .map(|s| Value::Object((**s).clone()));
                let mut obj = serde_json::Map::new();
                obj.insert("server".to_owned(), Value::String(granted.server.clone()));
                obj.insert(
                    "tool".to_owned(),
                    Value::String(granted.tool.name.to_string()),
                );
                obj.insert(
                    "signature".to_owned(),
                    Value::String(crate::schema::format_ts_signature(
                        granted.tool.name.as_ref(),
                        &input_val,
                        out_val.as_ref(),
                    )),
                );
                if let Some(title) = &granted.tool.title {
                    obj.insert("title".to_owned(), Value::String(title.clone()));
                }
                if granted
                    .tool
                    .annotations
                    .as_ref()
                    .and_then(|a| a.read_only_hint)
                    == Some(true)
                {
                    obj.insert("readOnly".to_owned(), Value::Bool(true));
                }
                obj.insert(
                    "description".to_owned(),
                    Value::String(
                        granted
                            .tool
                            .description
                            .as_deref()
                            .unwrap_or_default()
                            .to_owned(),
                    ),
                );
                let param_docs = crate::schema::format_param_docs(&input_val, 8);
                if !param_docs.is_empty() {
                    obj.insert(
                        "paramDocs".to_owned(),
                        Value::Array(param_docs.into_iter().map(Value::String).collect()),
                    );
                }
                if include_schema {
                    obj.insert("parameters".to_owned(), input_val);
                    if let Some(out_schema) = out_val {
                        obj.insert("outputSchema".to_owned(), out_schema);
                    }
                }
                if let Some(ann) = &granted.tool.annotations
                    && let Ok(v) = serde_json::to_value(ann)
                {
                    obj.insert("annotations".to_owned(), v);
                }
                Value::Object(obj)
            })
            .collect();
        if missing.is_empty() {
            Ok(serde_json::to_string_pretty(&found_json)?)
        } else {
            Ok(serde_json::to_string_pretty(&json!({
                "tools": found_json,
                "notFound": missing,
            }))?)
        }
    }

    fn cached_server_tools(
        &self,
        key: &McpCacheKey,
        slot: &McpSlot,
    ) -> Option<Arc<Vec<rmcp::model::Tool>>> {
        slot.private_cached().or_else(|| self.cache.peek(key))
    }

    fn is_explicitly_mutating(&self, key: &McpCacheKey, slot: &McpSlot, tool: &str) -> bool {
        let Some(tools) = self.cached_server_tools(key, slot) else {
            return false;
        };
        tools
            .iter()
            .find(|t| t.name.as_ref() == tool)
            .is_some_and(|t| t.annotations.as_ref().and_then(|a| a.read_only_hint) == Some(false))
    }

    /// Returns `true` only when `name` is known to be read-only (explicit MCP
    /// `annotations.readOnlyHint == true` or a read-only meta-tool), making it
    /// safe to parallelize inside `invoke_batch`.
    pub fn is_read_only_call(&self, name: &str) -> bool {
        if name == self.meta_names.search_tools {
            return true;
        }
        let Some((server, tool)) = split_mcp_name(name) else {
            return false;
        };
        let Some(target) = self.source.servers().into_iter().find(|t| t.name == server) else {
            return false;
        };
        let key = self.key(&target);
        let slots = self.slots();
        let tools = slots
            .get(server)
            .and_then(|slot| slot.private_cached())
            .or_else(|| self.cache.peek(&key));
        let Some(tools) = tools else {
            return false;
        };
        tools
            .iter()
            .find(|t| t.name.as_ref() == tool)
            .is_some_and(|t| t.annotations.as_ref().and_then(|a| a.read_only_hint) == Some(true))
    }

    /// Executes a batch of tool invocations, parallelizing consecutive
    /// explicitly read-only calls under bounded global (`MCP_BATCH_GLOBAL_CONCURRENCY`)
    /// and per-server (`MCP_BATCH_PER_SERVER_CONCURRENCY`) semaphores while
    /// keeping mutable or unannotated calls strictly ordered.
    pub async fn invoke_batch_rich(
        &self,
        calls: Vec<ToolInvocation>,
    ) -> Vec<Result<ToolOutput, String>> {
        if calls.is_empty() {
            return Vec::new();
        }
        if calls.len() == 1 {
            let call = calls.into_iter().next().unwrap();
            return vec![
                self.invoke_rich(call.name, call.args_json)
                    .await
                    .map_err(|e| format!("{e:#}")),
            ];
        }

        let global_sem = Arc::new(tokio::sync::Semaphore::new(MCP_BATCH_GLOBAL_CONCURRENCY));
        let mut server_sems: HashMap<String, Arc<tokio::sync::Semaphore>> = HashMap::new();
        let mut results: Vec<Result<ToolOutput, String>> = Vec::with_capacity(calls.len());

        let mut i = 0;
        while i < calls.len() {
            let effective_name = |c: &ToolInvocation| -> String {
                if c.name == self.meta_names.call_tool {
                    unwrap_call_tool(&c.args_json)
                        .map(|(target, _)| target)
                        .unwrap_or_else(|_| c.name.clone())
                } else {
                    c.name.clone()
                }
            };
            let first_eff = effective_name(&calls[i]);
            if !self.is_read_only_call(&first_eff) {
                let call = &calls[i];
                let res = self
                    .invoke_rich(call.name.clone(), call.args_json.clone())
                    .await
                    .map_err(|e| format!("{e:#}"));
                results.push(res);
                i += 1;
                continue;
            }

            // Collect maximal contiguous run of explicitly read-only calls.
            let start = i;
            let mut run_servers: Vec<Option<String>> = Vec::new();
            while i < calls.len() {
                let eff = effective_name(&calls[i]);
                if !self.is_read_only_call(&eff) {
                    break;
                }
                let srv = split_mcp_name(&eff).map(|(s, _)| s.to_owned());
                if let Some(s) = &srv {
                    server_sems.entry(s.clone()).or_insert_with(|| {
                        Arc::new(tokio::sync::Semaphore::new(
                            MCP_BATCH_PER_SERVER_CONCURRENCY,
                        ))
                    });
                }
                run_servers.push(srv);
                i += 1;
            }

            let parent_span = tracing::Span::current();
            let futs = calls[start..i].iter().zip(run_servers).map(|(call, srv)| {
                let g_sem = Arc::clone(&global_sem);
                let s_sem = srv.as_ref().and_then(|s| server_sems.get(s)).cloned();
                let name = call.name.clone();
                let args_json = call.args_json.clone();
                let span = parent_span.clone();
                async move {
                    let _g_permit = g_sem
                        .acquire_owned()
                        .await
                        .map_err(|e| format!("batch semaphore closed: {e}"))?;
                    let _s_permit = match s_sem {
                        Some(sem) => Some(
                            sem.acquire_owned()
                                .await
                                .map_err(|e| format!("server semaphore closed: {e}"))?,
                        ),
                        None => None,
                    };
                    self.invoke_rich(name, args_json)
                        .await
                        .map_err(|e| format!("{e:#}"))
                }
                .instrument(span)
            });
            let batch_out = futures::future::join_all(futs).await;
            results.extend(batch_out);
        }
        results
    }

    async fn lease_server(
        &self,
        server: &str,
    ) -> anyhow::Result<(McpServerConfig, McpCacheKey, Arc<McpSlot>, Lease)> {
        let target = self
            .source
            .servers()
            .into_iter()
            .find(|t| t.name == server)
            .ok_or_else(|| anyhow::anyhow!("no MCP server named {server}"))?;
        let key = self.key(&target);
        let slot = self.slot(&target, &key);
        let client = slot.lease(&target).await?;
        Ok((target, key, slot, client))
    }

    #[tracing::instrument(name="molecule.mcp.dispatch",skip_all,fields(molecule.mcp.traceparent=tracing::field::Empty))]
    async fn handle_resources(&self, args_json: &str) -> anyhow::Result<ToolOutput> {
        #[derive(serde::Deserialize)]
        struct Args {
            action: String,
            server: String,
            #[serde(default)]
            uri: Option<String>,
        }
        let args: Args = serde_json::from_str(args_json)?;
        let (_target, _key, _slot, client) = self.lease_server(&args.server).await?;
        match args.action.as_str() {
            "list" => {
                let resources = client.list_all_resources().await?;
                Ok(text_output(serde_json::to_string_pretty(&resources)?))
            }
            "read" => {
                let uri = args
                    .uri
                    .ok_or_else(|| anyhow::anyhow!("resources read requires \"uri\""))?;
                let res = client.read_resource(self.resource_request(uri)).await?;
                let mut texts = Vec::new();
                let mut blocks = Vec::new();
                for content in res.contents {
                    match content {
                        ResourceContents::TextResourceContents { text, .. } => {
                            texts.push(text.clone());
                            blocks.push(molecule_host::hooks::ContentBlock::Text(text));
                        }
                        ResourceContents::BlobResourceContents {
                            blob,
                            mime_type,
                            uri,
                            ..
                        } => {
                            let mime =
                                mime_type.unwrap_or_else(|| "application/octet-stream".to_owned());
                            if mime.starts_with("image/") {
                                blocks.push(molecule_host::hooks::ContentBlock::Image(
                                    molecule_host::hooks::ImageBlock {
                                        mime_type: mime,
                                        data_base64: blob,
                                    },
                                ));
                            } else if mime.starts_with("audio/") {
                                blocks.push(molecule_host::hooks::ContentBlock::Audio(
                                    molecule_host::hooks::AudioBlock {
                                        mime_type: mime,
                                        data_base64: blob,
                                    },
                                ));
                            } else {
                                let s = format!(
                                    "[binary resource {uri} ({mime}, {} base64 chars)]",
                                    blob.len()
                                );
                                texts.push(s.clone());
                                blocks.push(molecule_host::hooks::ContentBlock::Text(s));
                            }
                        }
                        _ => {}
                    }
                }
                Ok(ToolOutput {
                    text: if texts.is_empty() {
                        format!("[{} resource content block(s)]", blocks.len())
                    } else {
                        texts.join("\n")
                    },
                    blocks,
                    structured_json: None,
                    meta_json: None,
                    is_error: false,
                })
            }
            other => anyhow::bail!("unknown resources action {other:?}; use \"list\" or \"read\""),
        }
    }

    async fn handle_prompts(&self, args_json: &str) -> anyhow::Result<ToolOutput> {
        #[derive(serde::Deserialize)]
        struct Args {
            action: String,
            server: String,
            #[serde(default)]
            name: Option<String>,
            #[serde(default)]
            arguments: Option<rmcp::model::JsonObject>,
        }
        let args: Args = serde_json::from_str(args_json)?;
        let (_target, _key, _slot, client) = self.lease_server(&args.server).await?;
        match args.action.as_str() {
            "list" => {
                let prompts = client.list_all_prompts().await?;
                Ok(text_output(serde_json::to_string_pretty(&prompts)?))
            }
            "get" => {
                let name = args
                    .name
                    .ok_or_else(|| anyhow::anyhow!("prompts get requires \"name\""))?;
                let mut params = GetPromptRequestParams::new(name);
                if let Some(a) = args.arguments {
                    params = params.with_arguments(a);
                }
                let result = client.get_prompt(params).await?;
                Ok(text_output(serde_json::to_string_pretty(&result)?))
            }
            other => anyhow::bail!("unknown prompts action {other:?}; use \"list\" or \"get\""),
        }
    }

    async fn handle_events(&self, args_json: &str) -> anyhow::Result<ToolOutput> {
        #[derive(serde::Deserialize)]
        struct Args {
            action: String,
            #[serde(default)]
            server: Option<String>,
            #[serde(default)]
            channel: Option<String>,
            #[serde(default)]
            cursor: Option<String>,
            #[serde(default)]
            limit: Option<u32>,
        }
        let args: Args = serde_json::from_str(args_json)?;
        if args.action == "drain" {
            let delivered = self
                .event_hub
                .drain(args.server.as_deref(), args.channel.as_deref());
            return Ok(text_output(serde_json::to_string_pretty(&delivered)?));
        }
        let server = args
            .server
            .ok_or_else(|| anyhow::anyhow!("events {} requires \"server\"", args.action))?;
        let (_target, _key, _slot, client) = self.lease_server(&server).await?;
        match args.action.as_str() {
            "list" => {
                let resp = client
                    .peer()
                    .send_request(ClientRequest::CustomRequest(CustomRequest::new(
                        "events/list",
                        None,
                    )))
                    .await?;
                let val = serde_json::to_value(resp)?;
                let parsed: EventsListResult =
                    serde_json::from_value(val.clone()).unwrap_or_default();
                let out = if parsed.channels.is_empty() && val.is_object() {
                    serde_json::to_string_pretty(&val)?
                } else {
                    serde_json::to_string_pretty(&parsed)?
                };
                Ok(text_output(out))
            }
            "poll" => {
                let mut params = serde_json::Map::new();
                if let Some(ch) = args.channel {
                    params.insert("channel".to_owned(), Value::String(ch));
                }
                if let Some(cur) = args.cursor {
                    params.insert("cursor".to_owned(), Value::String(cur));
                }
                if let Some(lim) = args.limit {
                    params.insert("limit".to_owned(), Value::Number(lim.into()));
                }
                let resp = client
                    .peer()
                    .send_request(ClientRequest::CustomRequest(CustomRequest::new(
                        "events/poll",
                        Some(Value::Object(params)),
                    )))
                    .await?;
                let val = serde_json::to_value(resp)?;
                let parsed: EventsPollResult =
                    serde_json::from_value(val.clone()).unwrap_or_default();
                let out = if parsed.events.is_empty() && val.is_object() {
                    serde_json::to_string_pretty(&val)?
                } else {
                    serde_json::to_string_pretty(&parsed)?
                };
                Ok(text_output(out))
            }
            "subscribe" => {
                let mut params = serde_json::Map::new();
                if let Some(ch) = args.channel {
                    params.insert("channel".to_owned(), Value::String(ch));
                }
                let resp = client
                    .peer()
                    .send_request(ClientRequest::CustomRequest(CustomRequest::new(
                        "events/stream",
                        Some(Value::Object(params)),
                    )))
                    .await?;
                let val = serde_json::to_value(resp)?;
                Ok(text_output(serde_json::to_string_pretty(&val)?))
            }
            other => anyhow::bail!(
                "unknown events action {other:?}; use \"list\", \"poll\", \"subscribe\", or \"drain\""
            ),
        }
    }

    async fn skill_client(&self, server: &str) -> anyhow::Result<Lease> {
        let (_target, _key, _slot, client) = self.lease_server(server).await?;
        let peer_info = client.peer_info();
        let negotiated = peer_info.as_deref().map(|info| &info.protocol_version);
        anyhow::ensure!(
            negotiated.is_some_and(|version| *version >= ProtocolVersion::V_2026_07_28),
            "MCP server {} negotiated protocol version {} which does not support SEP-2640 skills (requires >= {})",
            server,
            negotiated.map(ProtocolVersion::as_str).unwrap_or("unknown"),
            ProtocolVersion::V_2026_07_28,
        );
        anyhow::ensure!(
            peer_info
                .as_deref()
                .is_some_and(|info| info.capabilities.supports_skills()),
            "skill server unavailable"
        );
        Ok(client)
    }

    async fn skill_catalog(&self, server: &str) -> anyhow::Result<Vec<Value>> {
        let client = self.skill_client(server).await?;
        let merged = client.list_all_skills_with_cache_hint().await?;
        Ok(merged
            .items
            .iter()
            .map(|s| {
                let revision = skill_manifest(s).ok().map(|(_, revision)| revision);
                json!({"server":server,"uri":s.uri,"name":s.name(),
                    "description":s.frontmatter.description,"revision":revision,
                    "fileCount":match &s.resources {
                        SkillResources::Files(f)=>Value::from(f.len()),_=>json!("dynamic")
                    }
                })
            })
            .collect())
    }

    #[tracing::instrument(name="molecule.skills", skip_all, fields(action=tracing::field::Empty, revision=tracing::field::Empty))]
    async fn handle_skills(&self, args_json: &str) -> anyhow::Result<ToolOutput> {
        #[derive(serde::Deserialize)]
        struct Args {
            action: String,
            #[serde(default)]
            server: String,
            uri: Option<String>,
            path: Option<String>,
            revision: Option<String>,
        }
        let args: Args = serde_json::from_str(args_json)?;
        let servers = self.capability_servers().skills;
        anyhow::ensure!(
            matches!(
                args.action.as_str(),
                "catalog" | "list" | "get" | "read" | "materialize"
            ),
            "unsupported skill action"
        );
        tracing::Span::current().record("action", &args.action);
        if args.action == "catalog" {
            let results =
                futures::future::join_all(servers.iter().map(|server| {
                    tokio::time::timeout(self.list_timeout, self.skill_catalog(server))
                }))
                .await;
            let mut items = Vec::new();
            let mut unavailable = Vec::new();
            for (server, result) in servers.iter().zip(results) {
                match result {
                    Ok(Ok(entries)) => {
                        items.extend(entries.into_iter().filter(|v| v["revision"].is_string()))
                    }
                    _ => unavailable.push(server),
                }
            }
            tracing::info!(
                available = items.len(),
                unavailable = unavailable.len(),
                "skill discovery"
            );
            return Ok(text_output(
                json!({"items":items,"unavailable":unavailable}).to_string(),
            ));
        }
        if args.action == "list" {
            return Ok(text_output(serde_json::to_string(
                &self.skill_catalog(&args.server).await?,
            )?));
        }
        let client = self.skill_client(&args.server).await?;
        let uri = args
            .uri
            .ok_or_else(|| anyhow::anyhow!("skill URI required"))?;
        let result = client
            .get_skill(GetSkillRequestParams::new(uri.clone()))
            .await?;
        let skill = &result.skill;
        anyhow::ensure!(skill.uri == uri, "skill URI changed");
        let (files, revision) = skill_manifest(skill)?;
        tracing::Span::current().record("revision", &revision);
        if let Some(expected) = args.revision {
            anyhow::ensure!(
                expected == revision,
                "skill changed since discovery, refresh catalog"
            );
        }
        let requested = if args.action == "read" {
            args.path
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("skill file path required"))?
        } else {
            "SKILL.md"
        };
        anyhow::ensure!(files.contains_key(requested), "unknown skill file");
        let mut verified = Vec::new();
        for (&path, res) in &files {
            if args.action != "materialize" && path != requested {
                continue;
            }
            let digest = res.digest.trim_start_matches("sha256:");
            let cached = self.cache.skills().get(digest);
            tracing::info!(
                cache_hit = cached.is_some(),
                bytes = res.size,
                "skill resource"
            );
            let bytes = if let Some(bytes) = cached {
                bytes
            } else {
                use tracing::Instrument;
                let span = tracing::info_span!(
                    "molecule.mcp.skill_read",
                    molecule.mcp.traceparent = tracing::field::Empty
                );
                let read = async {
                    client
                        .read_resource(self.resource_request(res.uri.clone()))
                        .await
                }
                .instrument(span)
                .await?;
                anyhow::ensure!(read.contents.len() == 1, "expected a single skill resource");
                let raw = extract_resource_bytes(&read.contents)?;
                anyhow::ensure!(raw.len() as u64 == res.size, "skill file size mismatch");
                self.cache
                    .skills()
                    .verify_and_insert(digest, raw)
                    .map_err(anyhow::Error::msg)?
            };
            res.verify(&bytes)?;
            if path == "SKILL.md" {
                let (fields, _) = molecule_skills::decode(std::str::from_utf8(&bytes)?)
                    .map_err(anyhow::Error::msg)?;
                anyhow::ensure!(
                    fields == serde_json::to_value(&skill.frontmatter)?,
                    "skill metadata mismatch"
                );
            }
            verified.push((path.to_owned(), bytes.to_vec()));
        }
        let mut out = json!({"server":args.server,"skill":skill.name(),"uri":uri,"revision":revision,
            "description":skill.frontmatter.description,"files":files.keys().collect::<Vec<_>>()});
        if args.action == "materialize" {
            let workspace = molecule_host::workspace::current_tool_workspace();
            let (root, guest) = match &workspace {
                Some(ws) => (
                    ws.remote_skills_root()
                        .ok_or_else(|| anyhow::anyhow!("remote skill mount unavailable"))?,
                    "/remote-skills",
                ),
                None => (
                    self.skills_dir
                        .as_deref()
                        .ok_or_else(|| anyhow::anyhow!("no skills directory attached"))?,
                    "/skills",
                ),
            };
            let version = &revision[7..];
            let dest =
                materialize_mcp_skill(&root.join(version), &args.server, skill.name(), &verified)?;
            out["materializedPath"] =
                json!(format!("{guest}/{}", dest.strip_prefix(root)?.display()));
        } else {
            let key = if args.action == "get" {
                "skillMd"
            } else {
                "content"
            };
            out[key] = json!(std::str::from_utf8(&verified[0].1)?);
        }
        Ok(text_output(out.to_string()))
    }

    /// Executes a sandboxed TypeScript/JavaScript snippet inside `js.wasm` with
    /// direct access to `mcp.<server>.<tool>(args)` (via `tools_provider`,
    /// defaulting to [`CommandMcpTools`] wrapping `self`).
    pub async fn handle_code_mode(
        self: &Arc<Self>,
        args_json: &str,
        tools_provider: Option<Arc<dyn ToolProvider>>,
    ) -> anyhow::Result<ToolOutput> {
        self.handle_code_mode_for_job(args_json, tools_provider, None)
            .await
    }

    /// Like [`Self::handle_code_mode`], propagating an explicit [`JobIdentity`]
    /// into the sandboxed `js.wasm` command's policy and approval hooks.
    pub async fn handle_code_mode_for_job(
        self: &Arc<Self>,
        args_json: &str,
        tools_provider: Option<Arc<dyn ToolProvider>>,
        job_identity: Option<JobIdentity>,
    ) -> anyhow::Result<ToolOutput> {
        #[derive(serde::Deserialize)]
        struct Args {
            code: String,
            #[serde(default)]
            args: Vec<String>,
        }
        let args: Args = serde_json::from_str(args_json)?;
        let cm = self
            .code_mode
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
            .ok_or_else(|| anyhow::anyhow!("Code Mode is not enabled for this run"))?;
        let mut ws = Workspace::new(cm.work_dir.clone(), WorkspaceMode::ReadWrite)
            .with_workspace_alias(cm.workspace_alias)
            .with_mounts(cm.extra_mounts.clone());
        if let Some(active) = molecule_host::workspace::current_tool_workspace() {
            ws = ws.with_skills_dir(active.skills_dir().map(PathBuf::from));
            if let Some(mount) = active
                .extra_mounts()
                .iter()
                .find(|m| m.guest_path() == "/remote-skills")
            {
                ws = ws.with_mount(mount.clone());
            }
        } else if let Some(skills) = &self.skills_dir {
            ws = ws.with_skills_dir(Some(skills.clone()));
        }
        let mut cmd_args = vec!["-e".to_owned(), args.code];
        cmd_args.extend(args.args);
        let mut spec = CommandSpec::new("js", cmd_args);
        spec.env = cm.env.clone();

        let caps = CommandCapabilities {
            http_outgoing: true,
            tools_call: true,
            ..CommandCapabilities::default()
        };
        let mut command_capabilities = HashMap::new();
        for name in ["js", "bun", "node", "tool"] {
            command_capabilities.insert(name.to_owned(), caps);
        }
        let raw_provider = tools_provider.unwrap_or_else(|| {
            Arc::new(CommandMcpTools(Arc::clone(self))) as Arc<dyn ToolProvider>
        });
        let provider = Arc::new(crate::stuck::GuardedCodeModeTools::new(raw_provider))
            as Arc<dyn ToolProvider>;
        let effective_job = job_identity.or_else(|| {
            self.job_identity
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone()
        });
        let memory_budget = self
            .memory_budget
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let ctx = CommandHostContext {
            http_handler: cm.http_handler.clone(),
            tool_provider: Some(provider),
            policy_hook: cm.policy.clone(),
            control_source: cm.control.clone(),
            job_identity: effective_job,
            command_capabilities,
            memory_budget,
            ..CommandHostContext::default()
        };
        let mut effective_limits = cm.limits.clone();
        effective_limits.epoch_deadline = effective_limits
            .epoch_deadline
            .min(CODE_MODE_MAX_DEADLINE);
        let out = run_command_with_context(
            &cm.registry,
            &ws,
            &spec,
            &effective_limits,
            None,
            CODE_MODE_OUTPUT_CAP,
            ctx,
        )
        .await?;
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        if out.code != 0 {
            let msg = if stderr.is_empty() {
                format!("code_mode exited with status {}:\n{stdout}", out.code)
            } else if stdout.is_empty() {
                stderr
            } else {
                format!("{stdout}\n{stderr}")
            };
            return Ok(ToolOutput {
                text: msg,
                blocks: Vec::new(),
                structured_json: None,
                meta_json: None,
                is_error: true,
            });
        }
        let text = if stderr.is_empty() {
            stdout
        } else if stdout.is_empty() {
            stderr
        } else {
            format!("{stdout}\n[stderr]\n{stderr}")
        };
        Ok(text_output(text))
    }

    async fn poll_task(
        &self,
        client: &Lease,
        server: &str,
        tool: &str,
        arguments: &Value,
        initial: rmcp::model::Task,
    ) -> anyhow::Result<ToolOutput> {
        let task_id = initial.task_id.clone();
        let mut poll_ms = initial.poll_interval_ms;
        let started = Instant::now();
        let mut last_status = initial.status_message.clone().unwrap_or_default();
        loop {
            let sleep_dur = poll_ms
                .map(Duration::from_millis)
                .unwrap_or(MCP_TASK_DEFAULT_POLL)
                .clamp(Duration::from_millis(50), MCP_TASK_MAX_POLL);
            tokio::time::sleep(sleep_dur).await;
            if started.elapsed() > MCP_CALL_TIMEOUT {
                let _ = client
                    .cancel_task(CancelTaskParams::new(task_id.clone()))
                    .await;
                anyhow::bail!("MCP task {task_id} on {server}/{tool} timed out");
            }
            let fetched = client.get_task(GetTaskParams::new(task_id.clone())).await?;
            let detailed = fetched.task;
            poll_ms = detailed.task.poll_interval_ms;
            if let Some(msg) = &detailed.task.status_message
                && msg != &last_status
            {
                last_status = msg.clone();
                if let Some(cb) = self
                    .progress_cb
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .clone()
                {
                    cb(ProgressEvent {
                        source: format!("mcp-task:{task_id}"),
                        text: format!("[task {task_id}] {msg}\n"),
                    });
                }
            }
            match detailed.payload {
                TaskPayload::Working => continue,
                TaskPayload::Completed { result } => {
                    let call_result: rmcp::model::CallToolResult =
                        serde_json::from_value(Value::Object(result))?;
                    return Ok(rmcp_result_to_tool_output(&call_result));
                }
                TaskPayload::Failed { error } => {
                    let msg = error
                        .get("message")
                        .and_then(Value::as_str)
                        .unwrap_or("MCP task failed");
                    return Ok(ToolOutput {
                        text: msg.to_owned(),
                        blocks: Vec::new(),
                        structured_json: Some(Value::Object(error).to_string()),
                        meta_json: None,
                        is_error: true,
                    });
                }
                TaskPayload::Cancelled => {
                    return Ok(ToolOutput {
                        text: format!("MCP task {task_id} was cancelled"),
                        blocks: Vec::new(),
                        structured_json: None,
                        meta_json: None,
                        is_error: true,
                    });
                }
                TaskPayload::InputRequired { input_requests } => {
                    let (auto, elicitations) = split_input_requests(&input_requests);
                    if elicitations.is_empty() && !auto.is_empty() {
                        client
                            .update_task(rmcp::model::UpdateTaskParams::new(task_id.clone(), auto))
                            .await?;
                        continue;
                    }
                    let pending = PendingMrtr {
                        server: server.to_owned(),
                        tool: tool.to_owned(),
                        arguments: arguments.clone(),
                        request_state: None,
                        task_id: Some(task_id.clone()),
                        resolved_responses: auto,
                        elicitations,
                    };
                    return Ok(self.record_pending_elicitation(pending));
                }
                _ => {
                    anyhow::bail!("unexpected MCP task payload for {task_id}");
                }
            }
        }
    }

    fn record_pending_elicitation(&self, pending: PendingMrtr) -> ToolOutput {
        let summary = pending
            .elicitations
            .iter()
            .map(|e| match &e.url {
                Some(url) => format!("{} ({url})", e.message),
                None => e.message.clone(),
            })
            .collect::<Vec<_>>()
            .join("; ");
        if let Some(cb) = self
            .elicitation_cb
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
        {
            cb(pending);
        }
        text_output(format!(
            "Recorded elicitation awaiting user input: {summary}. End your turn now; the user's answer will resume this request on the next turn."
        ))
    }

    /// Resumes a paused [`PendingMrtr`] elicitation (either MRTR `requestState`
    /// or SEP-2663 `tasks/update`) using the user's next-turn input.
    #[tracing::instrument(name="molecule.mcp.dispatch",skip_all,fields(molecule.mcp.traceparent=tracing::field::Empty))]
    pub async fn resume_pending_mrtr(
        &self,
        pending: &PendingMrtr,
        user_input: &Value,
    ) -> anyhow::Result<ToolOutput> {
        anyhow::ensure!(
            self.source.is_tool_allowed(&pending.server, &pending.tool),
            "tool {} is no longer allowed on {}",
            pending.tool,
            pending.server
        );
        let (_target, _key, _slot, client) = self.lease_server(&pending.server).await?;

        let mut responses: InputResponses = pending.resolved_responses.clone();
        for elicit in &pending.elicitations {
            responses.insert(
                elicit.request_key.clone(),
                build_elicitation_response(elicit, user_input),
            );
        }

        if let Some(task_id) = &pending.task_id {
            client
                .update_task(rmcp::model::UpdateTaskParams::new(
                    task_id.clone(),
                    responses,
                ))
                .await?;
            let fetched = client.get_task(GetTaskParams::new(task_id.clone())).await?;
            let detailed = fetched.task;
            return match detailed.payload {
                TaskPayload::Completed { result } => {
                    let call_result: rmcp::model::CallToolResult =
                        serde_json::from_value(Value::Object(result))?;
                    Ok(rmcp_result_to_tool_output(&call_result))
                }
                TaskPayload::Failed { error } => {
                    let msg = error
                        .get("message")
                        .and_then(Value::as_str)
                        .unwrap_or("MCP task failed");
                    Ok(ToolOutput {
                        text: msg.to_owned(),
                        blocks: Vec::new(),
                        structured_json: Some(Value::Object(error).to_string()),
                        meta_json: None,
                        is_error: true,
                    })
                }
                TaskPayload::Cancelled => Ok(ToolOutput {
                    text: format!("MCP task {task_id} was cancelled"),
                    blocks: Vec::new(),
                    structured_json: None,
                    meta_json: None,
                    is_error: true,
                }),
                TaskPayload::InputRequired { input_requests } => {
                    let (auto, elicitations) = split_input_requests(&input_requests);
                    if elicitations.is_empty() && !auto.is_empty() {
                        client
                            .update_task(rmcp::model::UpdateTaskParams::new(task_id.clone(), auto))
                            .await?;
                        return self
                            .poll_task(
                                &client,
                                &pending.server,
                                &pending.tool,
                                &pending.arguments,
                                detailed.task,
                            )
                            .await;
                    }
                    Ok(self.record_pending_elicitation(PendingMrtr {
                        server: pending.server.clone(),
                        tool: pending.tool.clone(),
                        arguments: pending.arguments.clone(),
                        request_state: None,
                        task_id: Some(task_id.clone()),
                        resolved_responses: auto,
                        elicitations,
                    }))
                }
                _ => {
                    self.poll_task(
                        &client,
                        &pending.server,
                        &pending.tool,
                        &pending.arguments,
                        detailed.task,
                    )
                    .await
                }
            };
        }

        let arguments: rmcp::model::JsonObject =
            pending.arguments.as_object().cloned().unwrap_or_default();
        let traceparent = self.dispatch_traceparent();
        let mut request_state: Option<String> = pending
            .request_state
            .as_ref()
            .and_then(Value::as_str)
            .map(str::to_owned);
        let mut input_responses: Option<InputResponses> = Some(responses);

        for _round in 0..=DEFAULT_MRTR_MAX_ROUNDS {
            let mut params =
                CallToolRequestParams::new(pending.tool.clone()).with_arguments(arguments.clone());
            if let Some(tp) = &traceparent {
                params.set_traceparent(tp);
            }
            if let Some(rs) = request_state.take() {
                params = params.with_request_state(rs);
            }
            if let Some(ir) = input_responses.take() {
                params = params.with_input_responses(ir);
            }
            match client.call_tool_once(params).await? {
                CallToolResponse::Complete(result) => {
                    return Ok(rmcp_result_to_tool_output(&result));
                }
                CallToolResponse::Task(created) => {
                    return self
                        .poll_task(
                            &client,
                            &pending.server,
                            &pending.tool,
                            &pending.arguments,
                            created.task,
                        )
                        .await;
                }
                CallToolResponse::InputRequired(req) => {
                    let empty = rmcp::model::InputRequests::new();
                    let (auto, elicitations) =
                        split_input_requests(req.input_requests.as_ref().unwrap_or(&empty));
                    if elicitations.is_empty() && !auto.is_empty() {
                        request_state = req.request_state;
                        input_responses = Some(auto);
                        continue;
                    }
                    return Ok(self.record_pending_elicitation(PendingMrtr {
                        server: pending.server.clone(),
                        tool: pending.tool.clone(),
                        arguments: pending.arguments.clone(),
                        request_state: req.request_state.map(Value::String),
                        task_id: None,
                        resolved_responses: auto,
                        elicitations,
                    }));
                }
                _ => {
                    anyhow::bail!(
                        "unexpected MCP call_tool_once response while resuming {}/{}",
                        pending.server,
                        pending.tool
                    );
                }
            }
        }
        anyhow::bail!(
            "MCP MRTR resume on {}/{} exceeded {} rounds",
            pending.server,
            pending.tool,
            DEFAULT_MRTR_MAX_ROUNDS
        )
    }

    #[tracing::instrument(name="molecule.mcp.dispatch",skip_all,fields(molecule.mcp.traceparent=tracing::field::Empty))]
    async fn call_rich(&self, name: &str, args_json: &str) -> anyhow::Result<ToolOutput> {
        let Some((server, tool)) = split_mcp_name(name) else {
            anyhow::bail!("{name} is not an MCP tool");
        };
        anyhow::ensure!(
            self.source.is_tool_allowed(server, tool),
            "tool {tool} is not granted on {server}"
        );
        let arguments: rmcp::model::JsonObject = if args_json.trim().is_empty() {
            Default::default()
        } else {
            serde_json::from_str(args_json)?
        };
        let target = self
            .source
            .servers()
            .into_iter()
            .find(|t| t.name == server)
            .ok_or_else(|| anyhow::anyhow!("no MCP server named {server}"))?;
        let key = self.key(&target);
        let slot = self.slot(&target, &key);

        // Local fast-fail validation against cached tool schemas (never triggers
        // extra network calls; server-side validation remains authoritative for
        // uncached tools or unsupported JSON Schema constructs).
        if let Some(cached_tools) = self.cached_server_tools(&key, &slot) {
            if let Some(found) = cached_tools.iter().find(|t| t.name.as_ref() == tool) {
                let input_schema = Value::Object((*found.input_schema).clone());
                let validation_errors = crate::schema::validate_tool_args(
                    &input_schema,
                    &Value::Object(arguments.clone()),
                );
                if !validation_errors.is_empty() {
                    let out_schema = found
                        .output_schema
                        .as_ref()
                        .map(|s| Value::Object((**s).clone()));
                    let sig = crate::schema::format_ts_signature(
                        found.name.as_ref(),
                        &input_schema,
                        out_schema.as_ref(),
                    );
                    anyhow::bail!(
                        "invalid arguments for {server}/{tool}:\n- {}\nExpected signature: {sig}",
                        validation_errors.join("\n- ")
                    );
                }
            } else {
                let allowed_names: Vec<&str> = cached_tools
                    .iter()
                    .filter(|t| self.source.is_tool_allowed(server, t.name.as_ref()))
                    .map(|t| t.name.as_ref())
                    .collect();
                let suggestions = crate::schema::suggest_similar_names(allowed_names, tool, 4);
                if suggestions.is_empty() {
                    anyhow::bail!("unknown tool `{tool}` on MCP server `{server}`");
                }
                anyhow::bail!(
                    "unknown tool `{tool}` on MCP server `{server}`. Did you mean: {}?",
                    suggestions.join(", ")
                );
            }
        }

        let _exclusive_guard = if self.is_explicitly_mutating(&key, &slot, tool) {
            Some(slot.exclusive.lock().await)
        } else {
            None
        };

        let traceparent = self.dispatch_traceparent();

        if let Some(interceptor) = &self.interceptor
            && let Some(intercepted) = interceptor
                .intercept(server, tool, &arguments, traceparent.as_deref())
                .await?
        {
            return Ok(intercepted);
        }

        let client = slot.lease(&target).await?;

        let args_value = Value::Object(arguments.clone());
        let mut request_state: Option<String> = None;
        let mut input_responses: Option<InputResponses> = None;

        for _round in 0..=DEFAULT_MRTR_MAX_ROUNDS {
            let mut params =
                CallToolRequestParams::new(tool.to_owned()).with_arguments(arguments.clone());
            if let Some(tp) = &traceparent {
                params.set_traceparent(tp);
            }
            if let Some(rs) = request_state.take() {
                params = params.with_request_state(rs);
            }
            if let Some(ir) = input_responses.take() {
                params = params.with_input_responses(ir);
            }
            let response = match client.call_tool_once(params).await {
                Ok(resp) => resp,
                Err(error) => {
                    // Drop the broken transport without evicting the shared
                    // runner-wide tool-schema cache on transient tool errors.
                    slot.evict(&client.client).await;
                    return Err(error.into());
                }
            };
            match response {
                CallToolResponse::Complete(result) => {
                    return Ok(rmcp_result_to_tool_output(&result));
                }
                CallToolResponse::Task(created) => {
                    return self
                        .poll_task(&client, server, tool, &args_value, created.task)
                        .await;
                }
                CallToolResponse::InputRequired(req) => {
                    let empty = rmcp::model::InputRequests::new();
                    let (auto, elicitations) =
                        split_input_requests(req.input_requests.as_ref().unwrap_or(&empty));
                    if elicitations.is_empty() && !auto.is_empty() {
                        request_state = req.request_state;
                        input_responses = Some(auto);
                        continue;
                    }
                    let pending = PendingMrtr {
                        server: server.to_owned(),
                        tool: tool.to_owned(),
                        arguments: args_value,
                        request_state: req.request_state.map(Value::String),
                        task_id: None,
                        resolved_responses: auto,
                        elicitations,
                    };
                    return Ok(self.record_pending_elicitation(pending));
                }
                _ => {
                    anyhow::bail!("unexpected MCP call_tool_once response on {server}/{tool}");
                }
            }
        }
        anyhow::bail!("MCP MRTR loop on {server}/{tool} exceeded {DEFAULT_MRTR_MAX_ROUNDS} rounds")
    }
}

/// Wrapper implementing [`ToolProvider`] for `Arc<McpToolProvider>` so Code Mode
/// can spawn nested `js.wasm` runs backed by [`CommandMcpTools`].
#[derive(Clone)]
pub struct SharedMcpTools(pub Arc<McpToolProvider>);

#[async_trait::async_trait]
impl ToolProvider for SharedMcpTools {
    async fn list(&self) -> anyhow::Result<Vec<ToolSpec>> {
        self.0.list().await
    }

    async fn server_instructions(&self) -> Vec<ServerInstructions> {
        self.0.server_instructions()
    }

    async fn invoke(&self, name: String, args_json: String) -> anyhow::Result<String> {
        let out = self.invoke_rich(name, args_json).await?;
        if out.is_error {
            anyhow::bail!(out.text);
        }
        Ok(out.text)
    }

    async fn invoke_rich(&self, name: String, args_json: String) -> anyhow::Result<ToolOutput> {
        self.invoke_rich_for_job(name, args_json, None).await
    }

    async fn invoke_rich_for_job(
        &self,
        name: String,
        args_json: String,
        job: Option<JobIdentity>,
    ) -> anyhow::Result<ToolOutput> {
        if name == self.0.meta_names.code_mode {
            return self.0.handle_code_mode_for_job(&args_json, None, job).await;
        }
        self.0.invoke_rich(name, args_json).await
    }

    async fn invoke_batch_for_job(
        &self,
        calls: Vec<ToolInvocation>,
        job: Option<JobIdentity>,
    ) -> Vec<Result<ToolOutput, String>> {
        if calls.iter().any(|c| c.name == self.0.meta_names.code_mode) {
            let mut out = Vec::with_capacity(calls.len());
            for c in calls {
                out.push(
                    self.invoke_rich_for_job(c.name, c.args_json, job.clone())
                        .await
                        .map_err(|e| format!("{e:#}")),
                );
            }
            return out;
        }
        self.0.invoke_batch_rich(calls).await
    }
}

/// Adapter handed to `js.wasm` commands (`molecule:tools/call`) exposing all
/// direct MCP tools while preventing recursive Code Mode calls.
pub struct CommandMcpTools(pub Arc<McpToolProvider>);

#[async_trait::async_trait]
impl ToolProvider for CommandMcpTools {
    async fn list(&self) -> anyhow::Result<Vec<ToolSpec>> {
        self.0.list_all_direct().await
    }

    async fn server_instructions(&self) -> Vec<ServerInstructions> {
        self.0.server_instructions()
    }

    async fn invoke(&self, name: String, args_json: String) -> anyhow::Result<String> {
        let out = self.invoke_rich(name, args_json).await?;
        if out.is_error {
            anyhow::bail!(out.text);
        }
        Ok(out.text)
    }

    async fn invoke_rich(&self, name: String, args_json: String) -> anyhow::Result<ToolOutput> {
        if name == self.0.meta_names.code_mode {
            anyhow::bail!(
                "recursive {} is not permitted inside Code Mode",
                self.0.meta_names.code_mode
            );
        }
        self.0.invoke_rich(name, args_json).await
    }

    async fn invoke_batch_for_job(
        &self,
        calls: Vec<ToolInvocation>,
        _job: Option<JobIdentity>,
    ) -> Vec<Result<ToolOutput, String>> {
        let mut results: Vec<Option<Result<ToolOutput, String>>> = vec![None; calls.len()];
        let mut allowed = Vec::with_capacity(calls.len());
        let mut allowed_idx = Vec::with_capacity(calls.len());
        for (idx, call) in calls.into_iter().enumerate() {
            if call.name == self.0.meta_names.code_mode {
                results[idx] = Some(Err(format!(
                    "recursive {} is not permitted inside Code Mode",
                    self.0.meta_names.code_mode
                )));
            } else {
                allowed_idx.push(idx);
                allowed.push(call);
            }
        }
        if !allowed.is_empty() {
            let batch = self.0.invoke_batch_rich(allowed).await;
            for (idx, res) in allowed_idx.into_iter().zip(batch) {
                results[idx] = Some(res);
            }
        }
        results
            .into_iter()
            .map(|r| r.unwrap_or_else(|| Err("missing batch result".to_owned())))
            .collect()
    }
}

#[async_trait::async_trait]
impl ToolProvider for McpToolProvider {
    async fn server_instructions(&self) -> Vec<ServerInstructions> {
        McpToolProvider::server_instructions(self)
    }

    async fn list(&self) -> anyhow::Result<Vec<ToolSpec>> {
        let granted = self.granted_tools().await;
        let (direct, deferred) =
            partition_direct_and_deferred(&granted, self.direct_server_max, self.direct_max);
        let mut specs: Vec<ToolSpec> = direct.into_iter().map(mcp_direct_spec).collect();
        if !deferred.is_empty() {
            specs.push(mcp_search_spec(&self.meta_names, &deferred));
            specs.push(mcp_call_spec(&self.meta_names));
        }

        let caps = self.capability_servers();
        if !caps.resources.is_empty() {
            specs.push(mcp_resources_spec(&self.meta_names, &caps.resources));
        }
        if !caps.prompts.is_empty() {
            specs.push(mcp_prompts_spec(&self.meta_names, &caps.prompts));
        }
        if !caps.events.is_empty() {
            specs.push(mcp_events_spec(&self.meta_names, &caps.events));
        }
        if !caps.skills.is_empty() {
            let mut spec = mcp_skills_spec(&self.meta_names, &caps.skills);
            // Only the host agent's discovery pass needs the catalog. Raw protocol
            // clients and command tool lists stay lazy.
            if molecule_host::workspace::current_tool_workspace().is_some() {
                let output = self.handle_skills(r#"{"action":"catalog"}"#).await?;
                let catalog: Value = serde_json::from_str(&output.text)?;
                spec.annotations_json =
                    Some(json!({"readOnlyHint":false,"moleculeSkillCatalog":catalog}).to_string());
            }
            specs.push(spec);
        }
        if self
            .code_mode
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_some()
        {
            specs.push(mcp_code_mode_spec(&self.meta_names));
        }
        Ok(specs)
    }

    async fn invoke(&self, name: String, args_json: String) -> anyhow::Result<String> {
        let out = self.invoke_rich(name, args_json).await?;
        if out.is_error {
            anyhow::bail!(out.text);
        }
        Ok(out.text)
    }

    async fn invoke_rich(&self, name: String, args_json: String) -> anyhow::Result<ToolOutput> {
        if name == self.meta_names.search_tools {
            return Ok(text_output(self.search(&args_json).await?));
        }
        if name == self.meta_names.call_tool {
            let (target_name, target_args) =
                unwrap_call_tool(&args_json).map_err(anyhow::Error::msg)?;
            return self.call_rich(&target_name, &target_args).await;
        }
        if name == self.meta_names.resources {
            return self.handle_resources(&args_json).await;
        }
        if name == self.meta_names.prompts {
            return self.handle_prompts(&args_json).await;
        }
        if name == self.meta_names.events {
            return self.handle_events(&args_json).await;
        }
        if name == self.meta_names.skills {
            return self.handle_skills(&args_json).await;
        }
        if name == self.meta_names.code_mode {
            anyhow::bail!(
                "{} requires SharedMcpTools wrapper",
                self.meta_names.code_mode
            );
        }
        self.call_rich(&name, &args_json).await
    }

    async fn invoke_batch_for_job(
        &self,
        calls: Vec<ToolInvocation>,
        _job: Option<JobIdentity>,
    ) -> Vec<Result<ToolOutput, String>> {
        self.invoke_batch_rich(calls).await
    }
}

// ---------------------------------------------------------------------------
// Helpers: MRTR request splitting, base64, search, ToolSpec builders
// ---------------------------------------------------------------------------

#[derive(Default)]
struct CapabilityServers {
    resources: Vec<String>,
    prompts: Vec<String>,
    skills: Vec<String>,
    events: Vec<String>,
    tools_search: Vec<String>,
}

fn text_output(text: String) -> ToolOutput {
    ToolOutput {
        text,
        blocks: Vec::new(),
        structured_json: None,
        meta_json: None,
        is_error: false,
    }
}

fn split_input_requests(
    requests: &rmcp::model::InputRequests,
) -> (InputResponses, Vec<PendingElicitation>) {
    let mut auto = InputResponses::new();
    let mut elicitations = Vec::new();
    for (key, req) in requests {
        match req {
            InputRequest::ListRoots(_) => {
                auto.insert(
                    key.clone(),
                    json!({
                        "roots": [
                            {"uri": "file:///work", "name": "work"},
                            {"uri": "file:///workspace", "name": "workspace"},
                        ]
                    }),
                );
            }
            InputRequest::Elicitation(elicit) => match &elicit.params {
                ElicitRequestParams::FormElicitationParams {
                    message,
                    requested_schema,
                    ..
                } => {
                    elicitations.push(PendingElicitation {
                        request_key: key.clone(),
                        message: message.clone(),
                        mode: "form".to_owned(),
                        requested_schema: serde_json::to_value(requested_schema).ok(),
                        url: None,
                        elicitation_id: None,
                    });
                }
                ElicitRequestParams::UrlElicitationParams {
                    message,
                    url,
                    elicitation_id,
                    ..
                } => {
                    elicitations.push(PendingElicitation {
                        request_key: key.clone(),
                        message: message.clone(),
                        mode: "url".to_owned(),
                        requested_schema: None,
                        url: Some(url.clone()),
                        elicitation_id: (!elicitation_id.is_empty())
                            .then(|| elicitation_id.clone()),
                    });
                }
                _ => {}
            },
            _ => {}
        }
    }
    (auto, elicitations)
}

fn skill_manifest(
    skill: &rmcp::model::Skill,
) -> anyhow::Result<(BTreeMap<&str, &rmcp::model::SkillResource>, String)> {
    skill.validate()?;
    let SkillResources::Files(resources) = &skill.resources else {
        anyhow::bail!("dynamic skills lack a verifiable manifest")
    };
    let root = skill
        .uri
        .strip_suffix("SKILL.md")
        .ok_or_else(|| anyhow::anyhow!("missing SKILL.md"))?;
    let mut files = BTreeMap::new();
    let mut bytes = 0u64;
    for res in resources {
        bytes = bytes.saturating_add(res.size);
        anyhow::ensure!(
            resources.len() <= 512 && bytes <= 16 * 1024 * 1024,
            "skill exceeds resource limits"
        );
        let path = res
            .uri
            .strip_prefix(root)
            .ok_or_else(|| anyhow::anyhow!("resource outside skill"))?;
        anyhow::ensure!(
            !path.contains(['\\', '?', '#', '%', '\0'])
                && path.split('/').all(|p| !matches!(p, "" | "." | "..")),
            "invalid skill file path"
        );
        files.insert(path, res);
    }
    let revision = molecule_skills::revision(&serde_json::to_vec(&(
        &skill.uri,
        &skill.frontmatter,
        &files,
    ))?);
    Ok((files, revision))
}

fn extract_resource_bytes(contents: &[ResourceContents]) -> anyhow::Result<Vec<u8>> {
    let Some(first) = contents.first() else {
        anyhow::bail!("empty resource response");
    };
    match first {
        ResourceContents::TextResourceContents { text, .. } => Ok(text.as_bytes().to_vec()),
        ResourceContents::BlobResourceContents { blob, .. } => {
            decode_base64(blob).map_err(|e| anyhow::anyhow!("decoding base64 skill resource: {e}"))
        }
        _ => anyhow::bail!("unsupported MCP resource content variant"),
    }
}

fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let clean: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    let val = |b: u8| -> Result<u8, String> {
        match b {
            b'A'..=b'Z' => Ok(b - b'A'),
            b'a'..=b'z' => Ok(b - b'a' + 26),
            b'0'..=b'9' => Ok(b - b'0' + 52),
            b'+' => Ok(62),
            b'/' => Ok(63),
            other => Err(format!("invalid base64 byte {other}")),
        }
    };
    if !clean.len().is_multiple_of(4) {
        return Err("invalid base64 length".to_owned());
    }
    let mut out = Vec::with_capacity(clean.len() / 4 * 3);
    for chunk in clean.as_chunks::<4>().0 {
        let a = val(chunk[0])?;
        let b = val(chunk[1])?;
        out.push((a << 2) | (b >> 4));
        if chunk[2] != b'=' {
            let c = val(chunk[2])?;
            out.push((b << 4) | (c >> 2));
            if chunk[3] != b'=' {
                let d = val(chunk[3])?;
                out.push((c << 6) | d);
            }
        }
    }
    Ok(out)
}

/// Ranks granted MCP tools matching `query` by name, server, and description,
/// returning at most [`MCP_SEARCH_MAX`] matches.
pub fn search_tools<'a>(granted: &'a [GrantedTool], query: &str) -> Vec<&'a GrantedTool> {
    search_tools_with_limit(granted, query, MCP_SEARCH_MAX)
}

const SEARCH_STOP_WORDS: &[&str] = &[
    "a", "an", "the", "my", "me", "i", "it", "its", "is", "are", "was", "be", "this", "that",
    "these", "those", "of", "to", "in", "on", "at", "for", "from", "with", "and", "or", "do",
    "did", "does", "can", "could", "how", "what", "where", "when", "which", "who", "why", "you",
    "your", "we", "our", "over", "about", "into", "by", "as", "up", "out", "off", "there", "any",
    "some", "all", "please", "want", "need", "get",
];

fn stem_search_word(word: &str) -> String {
    if word.len() <= 3 {
        return word.to_owned();
    }
    let mut s = if let Some(stem) = word.strip_suffix("ies") {
        format!("{stem}y")
    } else if word.ends_with("ses")
        || word.ends_with("xes")
        || word.ends_with("zes")
        || word.ends_with("ches")
        || word.ends_with("shes")
    {
        word[..word.len() - 2].to_owned()
    } else if word.ends_with('s') && !word.ends_with("ss") && !word.ends_with("us") {
        word[..word.len() - 1].to_owned()
    } else {
        word.to_owned()
    };
    if s.len() > 5 {
        if let Some(stem) = s.strip_suffix("ation") {
            s = format!("{stem}ate");
        } else if let Some(stem) = s.strip_suffix("ions") {
            s = stem.to_owned();
        } else if let Some(stem) = s.strip_suffix("ion") {
            s = stem.to_owned();
        } else if let Some(stem) = s.strip_suffix("ing") {
            s = stem.to_owned();
        } else if let Some(stem) = s.strip_suffix("ed") {
            s = stem.to_owned();
        }
    }
    if s.len() > 4 && s.ends_with('e') {
        s.pop();
    }
    s
}

fn tokenize_search_text(text: &str, drop_stopwords: bool) -> Vec<String> {
    let mut split_camel = String::with_capacity(text.len() + 8);
    let mut prev: Option<char> = None;
    for ch in text.chars() {
        if let Some(p) = prev
            && (p.is_ascii_lowercase() || p.is_ascii_digit())
            && ch.is_ascii_uppercase()
        {
            split_camel.push(' ');
        }
        split_camel.push(ch);
        prev = Some(ch);
    }
    split_camel
        .to_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
        .filter(|w| !drop_stopwords || !SEARCH_STOP_WORDS.contains(w))
        .map(stem_search_word)
        .collect()
}

fn first_sentence(text: &str) -> &str {
    for (idx, ch) in text.char_indices() {
        if ch == '\n' {
            return &text[..idx];
        }
        if matches!(ch, '.' | '!' | '?') {
            let rest = &text[idx + ch.len_utf8()..];
            if rest.is_empty() || rest.starts_with(char::is_whitespace) {
                return &text[..idx + ch.len_utf8()];
            }
        }
    }
    text
}

/// Ranks granted MCP tools matching `query` using BM25F over tool name,
/// server name, first description sentence, and full description (with exact
/// and prefix match priority plus substring fallback), returning at most
/// `limit` matches.
pub fn search_tools_with_limit<'a>(
    granted: &'a [GrantedTool],
    query: &str,
    limit: usize,
) -> Vec<&'a GrantedTool> {
    if granted.is_empty() || limit == 0 {
        return Vec::new();
    }
    let raw_terms: Vec<String> = query
        .split(|c: char| c.is_whitespace() || c == ',')
        .filter(|term| !term.is_empty())
        .map(|term| term.trim_start_matches(MCP_PREFIX).to_lowercase())
        .collect();
    if raw_terms.is_empty() {
        return Vec::new();
    }

    let cleaned_query = raw_terms.join(" ");
    let mut wanted: Vec<String> = Vec::new();
    for tok in tokenize_search_text(&cleaned_query, true) {
        if !wanted.contains(&tok) {
            wanted.push(tok);
        }
    }
    if wanted.is_empty() {
        for tok in tokenize_search_text(&cleaned_query, false) {
            if !wanted.contains(&tok) {
                wanted.push(tok);
            }
        }
    }

    // BM25F field weights and length-normalization factors:
    // tool name (5.0, b=0), server (4.0, b=0), first sentence (2.0, b=0.5), full desc (0.5, b=0.5).
    const FIELD_SPECS: [(f64, f64); 4] = [(5.0, 0.0), (4.0, 0.0), (2.0, 0.5), (0.5, 0.5)];
    const K1: f64 = 4.0;

    let n_docs = granted.len();
    let mut field_counts: [Vec<HashMap<String, usize>>; 4] = [
        Vec::with_capacity(n_docs),
        Vec::with_capacity(n_docs),
        Vec::with_capacity(n_docs),
        Vec::with_capacity(n_docs),
    ];
    let mut field_lens: [Vec<usize>; 4] = [
        Vec::with_capacity(n_docs),
        Vec::with_capacity(n_docs),
        Vec::with_capacity(n_docs),
        Vec::with_capacity(n_docs),
    ];

    for g in granted {
        let desc = g.tool.description.as_deref().unwrap_or_default();
        let texts = [
            g.tool.name.as_ref(),
            g.server.as_str(),
            first_sentence(desc),
            desc,
        ];
        for (fi, text) in texts.iter().enumerate() {
            let mut counts: HashMap<String, usize> = HashMap::new();
            let toks = tokenize_search_text(text, true);
            let len = toks.len();
            for tok in toks {
                *counts.entry(tok).or_insert(0) += 1;
            }
            field_counts[fi].push(counts);
            field_lens[fi].push(len);
        }
    }

    let means: [f64; 4] = std::array::from_fn(|fi| {
        let sum: usize = field_lens[fi].iter().sum();
        let mean = sum as f64 / (n_docs.max(1) as f64);
        if mean > 0.0 { mean } else { 1.0 }
    });

    let mut doc_freq: HashMap<&str, usize> = HashMap::new();
    for term in &wanted {
        let df = (0..n_docs)
            .filter(|&i| (0..4).any(|fi| field_counts[fi][i].contains_key(term.as_str())))
            .count();
        if df > 0 {
            doc_freq.insert(term.as_str(), df);
        }
    }
    let known_count = doc_freq.len().max(1) as f64;

    let mut scored: Vec<(bool, f64, usize, &GrantedTool)> = granted
        .iter()
        .enumerate()
        .filter_map(|(i, g)| {
            let server = g.server.to_lowercase();
            let tool = g.tool.name.to_lowercase();
            let description = g
                .tool
                .description
                .as_deref()
                .unwrap_or_default()
                .to_lowercase();
            let exact = raw_terms.iter().any(|term| {
                *term == tool
                    || ["__", ".", "/"]
                        .iter()
                        .any(|sep| *term == format!("{server}{sep}{tool}"))
            });
            let prefix_hits = raw_terms
                .iter()
                .filter(|term| tool.starts_with(term.as_str()))
                .count();

            let mut bm25 = 0.0f64;
            let mut matched = 0usize;
            for (&term, &df) in &doc_freq {
                let mut tf = 0.0f64;
                for fi in 0..4 {
                    if let Some(&cnt) = field_counts[fi][i].get(term) {
                        let (w, b) = FIELD_SPECS[fi];
                        let denom = 1.0 - b + b * (field_lens[fi][i] as f64 / means[fi]);
                        tf += (w * cnt as f64) / denom;
                    }
                }
                if tf > 0.0 {
                    matched += 1;
                    let idf = (1.0 + (n_docs as f64 - df as f64 + 0.5) / (df as f64 + 0.5)).ln();
                    bm25 += idf * (tf / (tf + K1));
                }
            }
            let mut score = bm25 * (matched as f64 / known_count);

            // Substring fallback so partial prefixes (e.g. "instac") still match
            // even when they do not equal a full stemmed token.
            if score == 0.0 {
                let sub = raw_terms
                    .iter()
                    .map(|term| {
                        if server.contains(term.as_str()) || tool.contains(term.as_str()) {
                            0.4
                        } else if description.contains(term.as_str()) {
                            0.1
                        } else {
                            0.0
                        }
                    })
                    .sum::<f64>();
                score = sub;
            }
            if prefix_hits > 0 && score > 0.0 {
                score += 0.25 * prefix_hits as f64;
            }

            (exact || score > 0.0).then_some((exact, score, prefix_hits, g))
        })
        .collect();

    scored.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal))
            .then_with(|| b.2.cmp(&a.2))
            .then_with(|| a.3.server.cmp(&b.3.server))
            .then_with(|| a.3.tool.name.cmp(&b.3.tool.name))
    });
    scored
        .into_iter()
        .take(limit)
        .map(|(_, _, _, granted)| granted)
        .collect()
}

/// Groups `tools` by server name while preserving the first-seen server order.
fn group_by_server<'a>(tools: &[&'a GrantedTool]) -> Vec<(&'a str, Vec<&'a GrantedTool>)> {
    let mut groups: Vec<(&'a str, Vec<&'a GrantedTool>)> = Vec::new();
    for &tool in tools {
        if let Some((_, list)) = groups
            .iter_mut()
            .find(|(srv, _)| *srv == tool.server.as_str())
        {
            list.push(tool);
        } else {
            groups.push((tool.server.as_str(), vec![tool]));
        }
    }
    groups
}

/// Partitions granted MCP tools into `(direct, deferred)` by server:
/// servers with at most `direct_server_max` tools that fit within the remaining
/// `direct_total_max` budget stay directly registered with full schemas; larger
/// or overflow servers route through `search_tools` + `call_tool`.
fn partition_direct_and_deferred<'a>(
    granted: &'a [GrantedTool],
    direct_server_max: usize,
    direct_total_max: usize,
) -> (Vec<&'a GrantedTool>, Vec<&'a GrantedTool>) {
    let refs: Vec<&'a GrantedTool> = granted.iter().collect();
    let mut direct = Vec::new();
    let mut deferred = Vec::new();
    for (_server, tools) in group_by_server(&refs) {
        if tools.len() <= direct_server_max && direct.len() + tools.len() <= direct_total_max {
            direct.extend(tools);
        } else {
            deferred.extend(tools);
        }
    }
    (direct, deferred)
}

/// Summarizes a large server's tool names into `<prefix>_* (N)` groups when
/// flat listing would exceed [`MCP_SEARCH_DESC_MAX_CHARS`].
fn summarize_tool_prefixes(tools: &[&GrantedTool]) -> String {
    let mut counts: HashMap<String, usize> = HashMap::new();
    let mut standalone: Vec<&str> = Vec::new();
    for tool in tools {
        let name = tool.tool.name.as_ref();
        if let Some((prefix, _)) = name.split_once('_')
            && !prefix.is_empty()
        {
            *counts.entry(prefix.to_owned()).or_insert(0) += 1;
        } else {
            standalone.push(name);
        }
    }
    let mut grouped: Vec<(String, usize)> = Vec::new();
    for tool in tools {
        let name = tool.tool.name.as_ref();
        if let Some((prefix, _)) = name.split_once('_')
            && counts.get(prefix).copied().unwrap_or(0) == 1
        {
            standalone.push(name);
        }
    }
    for (prefix, count) in counts {
        if count >= 2 {
            grouped.push((format!("{prefix}_* ({count})"), count));
        }
    }
    grouped.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    standalone.sort_unstable();
    let mut parts: Vec<String> = grouped.into_iter().map(|(label, _)| label).collect();
    for name in standalone {
        parts.push(name.to_owned());
    }
    parts.join(", ")
}

fn truncate_chars(text: &str, max_chars: usize) -> &str {
    match text.char_indices().nth(max_chars) {
        Some((idx, _)) => &text[..idx],
        None => text,
    }
}

fn mcp_direct_spec(granted: &GrantedTool) -> ToolSpec {
    ToolSpec {
        name: format!("{MCP_PREFIX}{}__{}", granted.server, granted.tool.name),
        title: granted.tool.title.clone(),
        description: granted
            .tool
            .description
            .as_deref()
            .unwrap_or_default()
            .to_owned(),
        parameters_json: Value::Object((*granted.tool.input_schema).clone()).to_string(),
        output_schema_json: granted
            .tool
            .output_schema
            .as_ref()
            .map(|s| Value::Object((**s).clone()).to_string()),
        annotations_json: granted
            .tool
            .annotations
            .as_ref()
            .and_then(|a| serde_json::to_string(a).ok()),
    }
}

fn mcp_search_spec(names: &MetaToolNames, deferred: &[&GrantedTool]) -> ToolSpec {
    let header = format!(
        "Look up on-demand MCP tool schemas and TypeScript signatures (or fetch several exact tools in one call via `names`). If a tool's signature is already shown below or known from earlier in the session, call it directly with {} without searching first.\n\nOn-demand MCP tools by server:",
        names.call_tool
    );
    let groups = group_by_server(deferred);

    // Tier 1: compact inline TypeScript signatures for simple tools when budget permits.
    let mut description = header.clone();
    for (server, tools) in &groups {
        description.push_str("\n- ");
        description.push_str(server);
        description.push_str(": ");
        for (i, granted) in tools.iter().enumerate() {
            if i > 0 {
                description.push_str(", ");
            }
            let input_val = Value::Object((*granted.tool.input_schema).clone());
            if let Some(sig) =
                crate::schema::format_compact_inventory_sig(granted.tool.name.as_ref(), &input_val)
            {
                description.push_str(&sig);
            } else {
                description.push_str(&granted.tool.name);
            }
        }
    }

    // Tier 2: fall back to flat tool names by server if compact signatures exceed budget.
    if description.chars().count() > MCP_SEARCH_DESC_MAX_CHARS {
        description = header.clone();
        for (server, tools) in &groups {
            description.push_str("\n- ");
            description.push_str(server);
            description.push_str(": ");
            for (i, granted) in tools.iter().enumerate() {
                if i > 0 {
                    description.push_str(", ");
                }
                description.push_str(&granted.tool.name);
            }
        }
    }

    // Tier 3: fall back to `<prefix>_* (N)` summaries for very large catalogs.
    if description.chars().count() > MCP_SEARCH_DESC_MAX_CHARS {
        description = header;
        for (server, tools) in &groups {
            description.push_str("\n- ");
            if tools.len() > MCP_DIRECT_SERVER_MAX {
                description.push_str(&format!(
                    "{server} ({} tools): {}",
                    tools.len(),
                    summarize_tool_prefixes(tools)
                ));
            } else {
                description.push_str(server);
                description.push_str(": ");
                for (i, granted) in tools.iter().enumerate() {
                    if i > 0 {
                        description.push_str(", ");
                    }
                    description.push_str(&granted.tool.name);
                }
            }
        }
        if description.chars().count() > MCP_SEARCH_DESC_MAX_CHARS {
            let suffix = "\n[... truncated; query with keywords or server names ...]";
            let keep = MCP_SEARCH_DESC_MAX_CHARS.saturating_sub(suffix.chars().count());
            description = format!("{}{suffix}", truncate_chars(&description, keep));
        }
    }
    ToolSpec {
        name: names.search_tools.clone(),
        title: Some("Search MCP Tools".to_owned()),
        description,
        parameters_json: json!({
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Tool names or keywords, space-separated."
                },
                "names": {
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "Exact tool names to inspect in one batch lookup."
                },
                "server": {
                    "type": "string",
                    "description": "Optional server name to narrow lookup."
                },
                "limit": {
                    "type": "integer",
                    "description": format!("Maximum tools to return (default {MCP_SEARCH_MAX}, max {MCP_SEARCH_MAX_LIMIT}).")
                },
                "includeSchema": {
                    "type": "boolean",
                    "description": "Include raw JSON parameters/outputSchema in addition to TypeScript signature and paramDocs (default false)."
                }
            }
        })
        .to_string(),
        output_schema_json: None,
        annotations_json: Some(json!({"readOnlyHint": true}).to_string()),
    }
}

fn mcp_call_spec(names: &MetaToolNames) -> ToolSpec {
    ToolSpec {
        name: names.call_tool.clone(),
        title: Some("Call MCP Tool".to_owned()),
        description: format!(
            "Call an authorized MCP tool directly when its signature is already known, or after inspecting unfamiliar parameters with {}.",
            names.search_tools
        ),
        parameters_json: json!({
            "type": "object",
            "properties": {
                "server": { "type": "string", "description": "Server name." },
                "tool": { "type": "string", "description": "Tool name on that server." },
                "arguments": { "type": "object", "description": "Arguments matching the tool's parameters." }
            },
            "required": ["server", "tool"]
        })
        .to_string(),
        output_schema_json: None,
        annotations_json: None,
    }
}

fn mcp_resources_spec(names: &MetaToolNames, servers: &[String]) -> ToolSpec {
    ToolSpec {
        name: names.resources.clone(),
        title: Some("MCP Resources".to_owned()),
        description: format!(
            "List or read MCP resources from servers supporting resources ({}).",
            servers.join(", ")
        ),
        parameters_json: json!({
            "type": "object",
            "properties": {
                "action": { "type": "string", "enum": ["list", "read"] },
                "server": { "type": "string" },
                "uri": { "type": "string", "description": "Resource URI (required for action=\"read\")." }
            },
            "required": ["action", "server"]
        })
        .to_string(),
        output_schema_json: None,
        annotations_json: Some(json!({"readOnlyHint": true}).to_string()),
    }
}

fn mcp_prompts_spec(names: &MetaToolNames, servers: &[String]) -> ToolSpec {
    ToolSpec {
        name: names.prompts.clone(),
        title: Some("MCP Prompts".to_owned()),
        description: format!(
            "List or fetch MCP prompt templates from servers supporting prompts ({}).",
            servers.join(", ")
        ),
        parameters_json: json!({
            "type": "object",
            "properties": {
                "action": { "type": "string", "enum": ["list", "get"] },
                "server": { "type": "string" },
                "name": { "type": "string", "description": "Prompt name (required for action=\"get\")." },
                "arguments": { "type": "object" }
            },
            "required": ["action", "server"]
        })
        .to_string(),
        output_schema_json: None,
        annotations_json: Some(json!({"readOnlyHint": true}).to_string()),
    }
}

fn mcp_events_spec(names: &MetaToolNames, servers: &[String]) -> ToolSpec {
    ToolSpec {
        name: names.events.clone(),
        title: Some("MCP Events".to_owned()),
        description: format!(
            "List, poll, subscribe, or drain typed MCP events (SEP-3415) from servers supporting events ({}).",
            servers.join(", ")
        ),
        parameters_json: json!({
            "type": "object",
            "properties": {
                "action": { "type": "string", "enum": ["list", "poll", "subscribe", "drain"] },
                "server": { "type": "string" },
                "channel": { "type": "string" },
                "cursor": { "type": "string" },
                "limit": { "type": "integer" }
            },
            "required": ["action"]
        })
        .to_string(),
        output_schema_json: None,
        annotations_json: Some(json!({"readOnlyHint": true}).to_string()),
    }
}

fn mcp_skills_spec(names: &MetaToolNames, servers: &[String]) -> ToolSpec {
    ToolSpec {
        name: names.skills.clone(),
        title: Some("MCP Skills".to_owned()),
        description: format!(
            "Discover, verify, and optionally materialize remote skills (SEP-2640) from servers supporting skills ({}).",
            servers.join(", ")
        ),
        parameters_json: json!({
            "type": "object",
            "properties": {
                "action": { "type": "string", "enum": ["catalog","list","get","read","materialize"] },
                "server": { "type": "string", "enum":servers }, "path":{"type":"string"},"revision":{"type":"string"},
                "uri": { "type": "string", "description": "Skill URI (required for action=\"get\" or \"materialize\")." }
            },
            "required": ["action"]
        })
        .to_string(),
        output_schema_json: None,
        annotations_json: Some(json!({"readOnlyHint": false, "moleculeSkillCatalog":true}).to_string()),
    }
}

fn mcp_code_mode_spec(names: &MetaToolNames) -> ToolSpec {
    ToolSpec {
        name: names.code_mode.clone(),
        title: Some("Code Mode (TypeScript/JS)".to_owned()),
        description: "Run sandboxed TypeScript/JavaScript inside the Wasm JS runtime with `mcp.<server>.<tool>(args)` proxies (use `Promise.all([...])` / `Promise.allSettled([...])` to execute independent read-only MCP calls concurrently!), `tools.list()`, `tools.search(query)` (ranked lightweight summaries + TS signatures), `tools.describe(name)` (accepts `server.tool` or full name), `fetch()` (subject to host HTTP policy), and Node/Bun-style `fs`/`path`/`os`/`process`/`Bun` globals (or `node:fs`, `node:fs/promises`, `node:path`, `node:os`, `node:url` imports; no `Deno` global) over `/work` and mounted dirs. Supports top-level statements (`return ...`), trailing expressions, or `async () => { ... }`. Inline returns are capped at ~24k chars (~6k tokens; oversized JSON is structurally shrunk in place while the full output is saved to disk) — project/filter fields in JS (drop verbose metadata like ClickHouse `meta` or full YAML), return compact summaries, or write raw dumps to `/work/` and return the summary + path.".to_owned(),
        parameters_json: json!({
            "type": "object",
            "properties": {
                "code": { "type": "string", "description": "TypeScript or JavaScript body (top-level await and return supported)." },
                "args": { "type": "array", "items": { "type": "string" }, "description": "Optional argv passed to process.argv." }
            },
            "required": ["code"]
        })
        .to_string(),
        output_schema_json: None,
        annotations_json: None,
    }
}

/// Aborts a spawned task when dropped, so a cancelled caller does not leave
/// its work running. Aborting a finished task does nothing.
struct AbortOnDrop<T>(tokio::task::JoinHandle<T>);

impl<T> Drop for AbortOnDrop<T> {
    fn drop(&mut self) {
        self.0.abort();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

    use axum::response::IntoResponse;

    #[test]
    fn mcp_dispatch_and_resource_reads_have_distinct_parents_in_one_trace() {
        let p = McpToolProvider::new(
            Arc::new(StaticServerSource::new(vec![])),
            McpScope::default(),
            Arc::default(),
        );
        let parent = "00-00112233445566778899aabbccddeeff-0123456789abcdef-01";
        p.set_turn_context(None, Some(parent.into()), None, None);
        let a = p.dispatch_traceparent().unwrap();
        let b = p.dispatch_traceparent().unwrap();
        assert_ne!(a, b);
        assert_ne!(a, parent);
        assert_eq!(&a[..36], &parent[..36]);
        let request = serde_json::to_value(p.resource_request("skill://x".into())).unwrap();
        let read = request["_meta"]["traceparent"].as_str().unwrap();
        assert_ne!(read, a);
        assert_eq!(&read[..36], &a[..36]);
        assert!(read.ends_with("-01"));
        assert!(child_traceparent(Some("invalid")).is_none());
    }

    #[test]
    fn manifest_tracks_supporting_files_and_stable_order() {
        use rmcp::model::{Skill, SkillFrontmatter, SkillResource};
        let uri = "skill://team/debug/SKILL.md";
        let main = SkillResource::from_bytes(uri, b"main");
        let file =
            |bytes: &[u8]| SkillResource::from_bytes("skill://team/debug/refs/one.md", bytes);
        let make = |files| Skill::new(uri, SkillFrontmatter::new("debug", "Details"), files);
        let first = make(SkillResources::Files(vec![main.clone(), file(b"one")]));
        let (paths, revision) = skill_manifest(&first).unwrap();
        assert!(paths.contains_key("refs/one.md"));
        assert_eq!(
            revision,
            skill_manifest(&make(SkillResources::Files(vec![
                file(b"one"),
                main.clone()
            ])))
            .unwrap()
            .1
        );
        assert_ne!(
            revision,
            skill_manifest(&make(SkillResources::Files(vec![main, file(b"two")])))
                .unwrap()
                .1
        );
        assert!(skill_manifest(&make(SkillResources::Dynamic)).is_err());
    }

    #[tokio::test]
    async fn direct_list_tasks_mrtr_resume_and_fifo_serialization() {
        let active_writes = Arc::new(AtomicUsize::new(0));
        let max_writes = Arc::new(AtomicUsize::new(0));
        let polls = Arc::new(AtomicUsize::new(0));
        let aw = active_writes.clone();
        let mw = max_writes.clone();
        let p_c = polls.clone();

        let app = axum::Router::new().route(
            "/mcp",
            axum::routing::post(move |body: bytes::Bytes| {
                let aw = aw.clone();
                let mw = mw.clone();
                let polls = p_c.clone();
                async move {
                    let msg: Value = serde_json::from_slice(&body).unwrap();
                    let id = msg["id"].clone();
                    let method = msg["method"].as_str();
                    let result = match method {
                        Some("server/discover") => json!({
                            "resultType": "complete",
                            "supportedVersions": ["2026-07-28"],
                            "capabilities": {
                                "tools": {},
                                "extensions": {
                                    "io.modelcontextprotocol/tasks": {},
                                    "io.modelcontextprotocol/events": {}
                                }
                            },
                            "ttlMs": 60000,
                            "cacheScope": "public",
                            "_meta": {
                                "io.modelcontextprotocol/serverInfo": { "name": "test-mcp", "version": "1.0" }
                            }
                        }),
                        Some("initialize") => json!({
                            "protocolVersion": "2026-07-28",
                            "capabilities": {
                                "tools": {},
                                "extensions": {
                                    "io.modelcontextprotocol/tasks": {},
                                    "io.modelcontextprotocol/events": {}
                                }
                            },
                            "serverInfo": { "name": "test-mcp", "version": "1.0" }
                        }),
                        Some("tools/list") => json!({
                            "tools": [
                                {
                                    "name": "mutate",
                                    "title": "Mutate",
                                    "description": "Write operation",
                                    "inputSchema": { "type": "object" },
                                    "outputSchema": { "type": "object", "properties": { "ok": { "type": "boolean" } } },
                                    "annotations": { "readOnlyHint": false }
                                },
                                {
                                    "name": "slow_job",
                                    "description": "Async MCP Task",
                                    "inputSchema": { "type": "object" }
                                },
                                {
                                    "name": "ask_seat",
                                    "description": "MRTR form elicitation",
                                    "inputSchema": { "type": "object" }
                                }
                            ]
                        }),
                        Some("tools/call") => match msg["params"]["name"].as_str() {
                            Some("mutate") => {
                                let cur = aw.fetch_add(1, SeqCst) + 1;
                                mw.fetch_max(cur, SeqCst);
                                tokio::time::sleep(Duration::from_millis(60)).await;
                                aw.fetch_sub(1, SeqCst);
                                json!({
                                    "content": [{ "type": "text", "text": "mutated" }],
                                    "structuredContent": { "ok": true }
                                })
                            }
                            Some("slow_job") => json!({
                                "resultType": "task",
                                "taskId": "task-42",
                                "status": "working",
                                "statusMessage": "starting",
                                "createdAt": "2026-11-28T00:00:00Z",
                                "lastUpdatedAt": "2026-11-28T00:00:00Z",
                                "ttlMs": 60000,
                                "pollIntervalMs": 50
                            }),
                            Some("ask_seat") => {
                                if let Some(ir) = msg["params"].get("inputResponses") {
                                    let seat = ir["seat_q"]["content"]["seat"].as_str().unwrap();
                                    json!({
                                        "resultType": "complete",
                                        "content": [{ "type": "text", "text": format!("seat={seat}") }]
                                    })
                                } else {
                                    json!({
                                        "resultType": "input_required",
                                        "requestState": "rs-1",
                                        "inputRequests": {
                                            "seat_q": {
                                                "method": "elicitation/create",
                                                "params": {
                                                    "mode": "form",
                                                    "message": "Pick a seat",
                                                    "requestedSchema": {
                                                        "type": "object",
                                                        "properties": { "seat": { "type": "string" } }
                                                    }
                                                }
                                            }
                                        }
                                    })
                                }
                            }
                            _ => json!({ "content": [] }),
                        },
                        Some("tasks/get") => {
                            let n = polls.fetch_add(1, SeqCst);
                            if n == 0 {
                                json!({
                                    "resultType": "complete",
                                    "taskId": "task-42",
                                    "status": "working",
                                    "statusMessage": "halfway",
                                    "createdAt": "2026-11-28T00:00:00Z",
                                    "lastUpdatedAt": "2026-11-28T00:00:01Z",
                                    "ttlMs": 60000,
                                    "pollIntervalMs": 50
                                })
                            } else {
                                json!({
                                    "resultType": "complete",
                                    "taskId": "task-42",
                                    "status": "completed",
                                    "createdAt": "2026-11-28T00:00:00Z",
                                    "lastUpdatedAt": "2026-11-28T00:00:02Z",
                                    "ttlMs": 60000,
                                    "result": {
                                        "content": [{ "type": "text", "text": "task done" }]
                                    }
                                })
                            }
                        }
                        _ => json!({}),
                    };
                    let mut resp =
                        axum::Json(json!({ "jsonrpc": "2.0", "id": id, "result": result }))
                            .into_response();
                    resp.headers_mut().insert(
                        axum::http::header::CONTENT_TYPE,
                        axum::http::HeaderValue::from_static("application/json"),
                    );
                    resp
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.ok();
        });

        let source = Arc::new(StaticServerSource::new(vec![McpServerConfig {
            name: "srv".to_owned(),
            upstream: format!("http://{addr}/mcp").parse().unwrap(),
            credential: None,
            allowed_tools: None,
        }]));
        let provider = Arc::new(McpToolProvider::new(
            source,
            McpScope::default(),
            Arc::default(),
        ));

        // 1. Lists tools directly with outputSchema & annotations.
        let tools = provider.list().await.unwrap();
        let mutate = tools.iter().find(|t| t.name == "mcp__srv__mutate").unwrap();
        assert!(mutate.output_schema_json.as_deref().unwrap().contains("ok"));
        assert!(
            mutate
                .annotations_json
                .as_deref()
                .unwrap()
                .contains("readOnlyHint")
        );

        // 2. Concurrent readOnlyHint=false writes serialize FIFO (max concurrency = 1).
        let (r1, r2) = tokio::join!(
            provider.invoke_rich("mcp__srv__mutate".to_owned(), "{}".to_owned()),
            provider.invoke_rich("mcp__srv__mutate".to_owned(), "{}".to_owned()),
        );
        assert_eq!(r1.unwrap().text, "mutated");
        assert_eq!(r2.unwrap().text, "mutated");
        assert_eq!(max_writes.load(SeqCst), 1);

        // 3. MCP Task polls to completion.
        let task_out = provider
            .invoke_rich("mcp__srv__slow_job".to_owned(), "{}".to_owned())
            .await
            .unwrap();
        assert_eq!(task_out.text, "task done");

        // 4. MRTR elicitation pauses via callback and resumes with user input.
        let captured = Arc::new(std::sync::Mutex::new(None::<PendingMrtr>));
        let cap_c = captured.clone();
        provider.set_turn_context(
            None,
            None,
            None,
            Some(Arc::new(move |pending| {
                *cap_c.lock().unwrap() = Some(pending);
            })),
        );
        let paused = provider
            .invoke_rich("mcp__srv__ask_seat".to_owned(), "{}".to_owned())
            .await
            .unwrap();
        assert!(paused.text.contains("Pick a seat"));
        let pending = captured
            .lock()
            .unwrap()
            .take()
            .expect("elicitation recorded");
        let resumed = provider
            .resume_pending_mrtr(&pending, &json!({ "prompt": "aisle" }))
            .await
            .unwrap();
        assert_eq!(resumed.text, "seat=aisle");
    }

    fn fake_granted(server: &str, name: &str, desc: &str) -> GrantedTool {
        let mut tool = rmcp::model::Tool::new(
            name.to_owned(),
            desc.to_owned(),
            Arc::new(serde_json::Map::new()),
        );
        tool.description = Some(desc.to_owned().into());
        GrantedTool {
            server: server.to_owned(),
            tool,
        }
    }

    #[test]
    fn partition_keeps_small_servers_direct_and_defers_large_or_overflow_servers() {
        let mut granted = Vec::new();
        for i in 0..3 {
            granted.push(fake_granted("small_a", &format!("a_{i}"), "a"));
        }
        for i in 0..10 {
            granted.push(fake_granted("huge", &format!("h_{i}"), "h"));
        }
        for i in 0..2 {
            granted.push(fake_granted("small_b", &format!("b_{i}"), "b"));
        }
        for i in 0..3 {
            granted.push(fake_granted("overflow", &format!("o_{i}"), "o"));
        }

        // Per-server cap 4, total cap 6: small_a (3) + small_b (2) stay direct;
        // huge (10 > 4) and overflow (5 + 3 > 6) defer.
        let (direct, deferred) = partition_direct_and_deferred(&granted, 4, 6);
        let direct_servers: Vec<&str> = direct.iter().map(|t| t.server.as_str()).collect();
        let deferred_servers: Vec<&str> = deferred.iter().map(|t| t.server.as_str()).collect();
        assert_eq!(
            direct_servers,
            vec!["small_a", "small_a", "small_a", "small_b", "small_b"]
        );
        assert_eq!(deferred_servers.len(), 13);
        assert!(
            deferred_servers
                .iter()
                .all(|s| *s == "huge" || *s == "overflow")
        );

        // Zero budget defers everything.
        let (direct_zero, deferred_zero) = partition_direct_and_deferred(&granted, 0, 0);
        assert!(direct_zero.is_empty());
        assert_eq!(deferred_zero.len(), granted.len());
    }

    #[test]
    fn mcp_search_spec_caps_description_with_prefix_summaries() {
        let mut granted = Vec::new();
        for group in 0..12 {
            for idx in 0..100 {
                granted.push(fake_granted(
                    "gateway",
                    &format!("service{group:02}_operation_with_long_name_{idx:03}"),
                    "gateway tool",
                ));
            }
        }
        granted.push(fake_granted("small_overflow", "ping", "ping"));
        let refs: Vec<&GrantedTool> = granted.iter().collect();
        let spec = mcp_search_spec(&MetaToolNames::with_namespace("daimyo"), &refs);
        assert!(
            spec.description.chars().count() <= MCP_SEARCH_DESC_MAX_CHARS,
            "description too long: {} chars",
            spec.description.chars().count()
        );
        assert!(
            spec.description.contains("gateway (1200 tools):"),
            "expected summarized count: {}",
            spec.description
        );
        assert!(
            spec.description.contains("service00_* (100)"),
            "expected prefix group summary: {}",
            spec.description
        );
        assert!(
            spec.description.contains("- small_overflow: ping"),
            "small deferred server should stay flat: {}",
            spec.description
        );
    }

    #[test]
    fn search_tools_with_limit_ranks_prefix_matches_and_honors_limit() {
        let mut granted = vec![
            fake_granted("gw", "other_cart_helper", "helper"),
            fake_granted("gw", "cart_add", "add item"),
        ];
        for i in 0..20 {
            granted.push(fake_granted("gw", &format!("cart_item_{i}"), "cart tool"));
        }
        let top_one = search_tools_with_limit(&granted, "cart", 1);
        assert_eq!(top_one.len(), 1);
        assert!(top_one[0].tool.name.starts_with("cart_"));

        let top_fifteen = search_tools_with_limit(&granted, "cart", 15);
        assert_eq!(top_fifteen.len(), 15);
    }

    #[tokio::test]
    async fn warm_cache_preserves_capability_meta_tools_and_per_server_exclusive_locks() {
        let cache = Arc::new(McpToolCache::default());
        let scope = McpScope::new("org/test");
        let url_a = url::Url::parse("http://127.0.0.1:1/mcp-a").unwrap();
        let url_b = url::Url::parse("http://127.0.0.1:1/mcp-b").unwrap();

        let key_a = McpCacheKey::new(scope.clone(), "srv_a", &url_a);
        let key_b = McpCacheKey::new(scope.clone(), "srv_b", &url_b);
        let mut caps_a = ServerCapabilities::default();
        caps_a.resources = Some(Default::default());
        caps_a.prompts = Some(Default::default());

        let tool_a = fake_granted("srv_a", "ping", "ping tool").tool;
        let tool_b = fake_granted("srv_b", "pong", "pong tool").tool;
        cache.insert_with_capabilities(
            key_a.clone(),
            Arc::new(vec![tool_a]),
            Some(60_000),
            None,
            Some(caps_a),
        );
        cache.insert_with_capabilities(
            key_b.clone(),
            Arc::new(vec![tool_b]),
            Some(60_000),
            None,
            Some(ServerCapabilities::default()),
        );

        let servers = vec![
            McpServerConfig {
                name: "srv_a".to_owned(),
                upstream: url_a,
                credential: None,
                allowed_tools: None,
            },
            McpServerConfig {
                name: "srv_b".to_owned(),
                upstream: url_b,
                credential: None,
                allowed_tools: None,
            },
        ];

        // Brand-new provider hitting warm cache (never connected) must advertise
        // `mcp_resources` and `mcp_prompts` from cached capabilities.
        let provider = McpToolProvider::new(
            Arc::new(StaticServerSource::new(servers.clone())),
            scope,
            cache.clone(),
        );
        let specs = provider.list().await.expect("warm list");
        let names: Vec<&str> = specs.iter().map(|s| s.name.as_str()).collect();
        assert!(
            names.contains(&provider.meta_names.resources.as_str()),
            "{names:?}"
        );
        assert!(
            names.contains(&provider.meta_names.prompts.as_str()),
            "{names:?}"
        );

        // Distinct servers have independent per-server exclusive mutexes.
        let slot_a = provider.slot(&servers[0], &key_a);
        let slot_b = provider.slot(&servers[1], &key_b);
        let _guard_a = slot_a.exclusive.lock().await;
        assert!(
            slot_b.exclusive.try_lock().is_ok(),
            "exclusive lock on srv_a must not block srv_b"
        );

        // Failed tool call (unreachable port) must NOT evict shared McpToolCache.
        let err = provider
            .invoke_rich("mcp__srv_a__ping".to_owned(), "{}".to_owned())
            .await;
        assert!(err.is_err());
        assert!(
            cache.peek(&key_a).is_some(),
            "transient call failure must not evict shared tool cache"
        );
    }

    #[test]
    fn code_mode_skills_mount_uses_with_skills_dir() {
        let work = tempfile::tempdir().unwrap();
        let skills = tempfile::tempdir().unwrap();
        let ws = Workspace::new(work.path().to_path_buf(), WorkspaceMode::ReadWrite)
            .with_skills_dir(Some(skills.path().to_path_buf()));
        assert_eq!(ws.skills_dir(), Some(skills.path()));
    }

    #[tokio::test]
    async fn legacy_2025_11_25_server_advertising_skills_is_gated_out_of_mcp_skills() {
        let discover_calls = Arc::new(AtomicUsize::new(0));
        let init_calls = Arc::new(AtomicUsize::new(0));
        let skills_list_calls = Arc::new(AtomicUsize::new(0));
        let seen_init_version = Arc::new(std::sync::Mutex::new(None::<String>));

        let dc = discover_calls.clone();
        let ic = init_calls.clone();
        let sc = skills_list_calls.clone();
        let siv = seen_init_version.clone();

        let app = axum::Router::new().route(
            "/mcp",
            axum::routing::post(move |body: bytes::Bytes| {
                let dc = dc.clone();
                let ic = ic.clone();
                let sc = sc.clone();
                let siv = siv.clone();
                async move {
                    let msg: Value = serde_json::from_slice(&body).unwrap();
                    let id = msg["id"].clone();
                    match msg["method"].as_str() {
                        Some("server/discover") => {
                            dc.fetch_add(1, SeqCst);
                            axum::Json(json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "error": {
                                    "code": -32601,
                                    "message": "Method not found: server/discover"
                                }
                            }))
                            .into_response()
                        }
                        Some("initialize") => {
                            ic.fetch_add(1, SeqCst);
                            *siv.lock().unwrap() =
                                msg["params"]["protocolVersion"].as_str().map(str::to_owned);
                            axum::Json(json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {
                                    "protocolVersion": "2025-11-25",
                                    "capabilities": {
                                        "tools": {},
                                        "resources": {},
                                        "extensions": {
                                            "io.modelcontextprotocol/skills": {}
                                        }
                                    },
                                    "serverInfo": { "name": "legacy-fastmcp", "version": "1.0" }
                                }
                            }))
                            .into_response()
                        }
                        Some("notifications/initialized") => {
                            axum::http::StatusCode::ACCEPTED.into_response()
                        }
                        Some("tools/list") => axum::Json(json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "tools": [{
                                    "name": "ping",
                                    "description": "Legacy ping tool",
                                    "inputSchema": { "type": "object" }
                                }]
                            }
                        }))
                        .into_response(),
                        Some("skills/list") => {
                            sc.fetch_add(1, SeqCst);
                            axum::Json(json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "error": {
                                    "code": -32601,
                                    "message": "Skills require a modern connection"
                                }
                            }))
                            .into_response()
                        }
                        _ => axum::http::StatusCode::ACCEPTED.into_response(),
                    }
                }
            }),
        );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.ok();
        });

        let upstream: url::Url = format!("http://{addr}/mcp").parse().unwrap();
        let scope = McpScope::new("org/legacy-skills");
        let cache = Arc::new(McpToolCache::default());
        let servers = vec![McpServerConfig {
            name: "legacy".to_owned(),
            upstream: upstream.clone(),
            credential: None,
            allowed_tools: None,
        }];
        let provider = McpToolProvider::new(
            Arc::new(StaticServerSource::new(servers.clone())),
            scope.clone(),
            cache.clone(),
        );

        let specs = provider.list().await.expect("legacy list");
        let names: Vec<&str> = specs.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(discover_calls.load(SeqCst), 1);
        assert_eq!(init_calls.load(SeqCst), 1);
        assert_eq!(
            seen_init_version.lock().unwrap().as_deref(),
            Some("2025-11-25")
        );
        assert!(names.contains(&"mcp__legacy__ping"), "{names:?}");
        assert!(
            names.contains(&provider.meta_names.resources.as_str()),
            "{names:?}"
        );
        assert!(
            provider.capability_servers().skills.is_empty(),
            "legacy 2025-11-25 server must not be added to capability_servers().skills"
        );
        assert!(
            !names.contains(&provider.meta_names.skills.as_str()),
            "mcp_skills must not be exposed for legacy 2025-11-25 server: {names:?}"
        );

        let key = McpCacheKey::new(scope.clone(), "legacy", &upstream);
        assert_eq!(
            cache.protocol_version(&key),
            Some(ProtocolVersion::V_2025_11_25)
        );

        // Warm cache hit on a fresh provider also suppresses mcp_skills without reconnecting.
        let warm_provider = McpToolProvider::new(
            Arc::new(StaticServerSource::new(servers)),
            scope,
            cache.clone(),
        );
        let warm_specs = warm_provider.list().await.expect("warm legacy list");
        let warm_names: Vec<&str> = warm_specs.iter().map(|s| s.name.as_str()).collect();
        assert!(warm_provider.capability_servers().skills.is_empty());
        assert!(!warm_names.contains(&warm_provider.meta_names.skills.as_str()));
        assert_eq!(init_calls.load(SeqCst), 1, "warm cache must not reconnect");

        // Direct invocation of mcp_skills against a legacy server fails fast before sending skills/list.
        let err = provider
            .invoke_rich(
                provider.meta_names.skills.clone(),
                json!({ "action": "list", "server": "legacy" }).to_string(),
            )
            .await
            .expect_err("legacy server must reject mcp_skills");
        assert!(err.to_string().contains("2025-11-25"), "{err}");
        assert_eq!(skills_list_calls.load(SeqCst), 0);
    }

    #[tokio::test]
    async fn modern_2026_07_28_server_negotiates_discover_and_exposes_mcp_skills() {
        const MAIN: &str = "---\nname: deploy-guide\ndescription: >-\n  Deployment workflow\n---\nUse the deploy guide.";
        const URI: &str = "skill://deploy-guide/SKILL.md";
        const REF: &str = "skill://deploy-guide/refs/check.md";
        let reads = Arc::new(AtomicUsize::new(0));
        let requests = reads.clone();
        let discover_calls = Arc::new(AtomicUsize::new(0));
        let init_calls = Arc::new(AtomicUsize::new(0));
        let skills_list_calls = Arc::new(AtomicUsize::new(0));
        let seen_discover_header = Arc::new(std::sync::Mutex::new(None::<String>));
        let seen_skills_meta_version = Arc::new(std::sync::Mutex::new(None::<String>));

        let dc = discover_calls.clone();
        let ic = init_calls.clone();
        let sc = skills_list_calls.clone();
        let sdh = seen_discover_header.clone();
        let ssmv = seen_skills_meta_version.clone();

        let app = axum::Router::new().route(
            "/mcp",
            axum::routing::post(move |headers: axum::http::HeaderMap, body: bytes::Bytes| {
                let requests=requests.clone();
                let dc = dc.clone();
                let ic = ic.clone();
                let sc = sc.clone();
                let sdh = sdh.clone();
                let ssmv = ssmv.clone();
                async move {
                    let msg: Value = serde_json::from_slice(&body).unwrap();
                    let id = msg["id"].clone();
                    let entry=json!({"uri":URI,"frontmatter":{"name":"deploy-guide","description":"Deployment workflow"},
                        "resources":[rmcp::model::SkillResource::from_bytes(URI,MAIN.as_bytes()),rmcp::model::SkillResource::from_bytes(REF,b"check details")]});
                    match msg["method"].as_str() {
                        Some("skills/get")=>axum::Json(json!({"jsonrpc":"2.0","id":id,"result":{"resultType":"complete","ttlMs":60000,"cacheScope":"public","skill":entry}})).into_response(),
                        Some("resources/read")=>{
                            requests.fetch_add(1,SeqCst);
                            let uri=msg["params"]["uri"].as_str().unwrap();
                            let text=match uri{URI=>MAIN,REF=>"check details",_=>panic!("unexpected uri")};
                            axum::Json(json!({"jsonrpc":"2.0","id":id,"result":{"resultType":"complete","ttlMs":60000,"cacheScope":"public","contents":[{"uri":uri,"text":text}]}})).into_response()
                        }
                        Some("server/discover") => {
                            dc.fetch_add(1, SeqCst);
                            *sdh.lock().unwrap() = headers
                                .get("mcp-protocol-version")
                                .and_then(|v| v.to_str().ok())
                                .map(str::to_owned);
                            assert_eq!(
                                msg["params"]["_meta"]["io.modelcontextprotocol/protocolVersion"]
                                    .as_str(),
                                Some("2026-07-28")
                            );
                            axum::Json(json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {
                                    "resultType": "complete",
                                    "supportedVersions": ["2026-07-28", "2025-11-25"],
                                    "capabilities": {
                                        "tools": {},
                                        "extensions": {
                                            "io.modelcontextprotocol/skills": {}
                                        }
                                    },
                                    "ttlMs": 60000,
                                    "cacheScope": "public",
                                    "_meta": {
                                        "io.modelcontextprotocol/serverInfo": {
                                            "name": "modern-fastmcp",
                                            "version": "2.0"
                                        }
                                    }
                                }
                            }))
                            .into_response()
                        }
                        Some("initialize") => {
                            ic.fetch_add(1, SeqCst);
                            axum::Json(json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "error": {
                                    "code": -32600,
                                    "message": "initialize should not be called on a modern server"
                                }
                            }))
                            .into_response()
                        }
                        Some("tools/list") => axum::Json(json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "resultType": "complete",
                                "ttlMs": 60000,
                                "cacheScope": "public",
                                "tools": [{
                                    "name": "status",
                                    "description": "Modern status tool",
                                    "inputSchema": { "type": "object" }
                                }]
                            }
                        }))
                        .into_response(),
                        Some("skills/list") => {
                            sc.fetch_add(1, SeqCst);
                            *ssmv.lock().unwrap() =
                                msg["params"]["_meta"]["io.modelcontextprotocol/protocolVersion"]
                                    .as_str()
                                    .map(str::to_owned);
                            axum::Json(json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {
                                    "resultType": "complete",
                                    "ttlMs": 60000,
                                    "cacheScope": "public",
                                    "skills": [entry]
                                }
                            }))
                            .into_response()
                        }
                        _ => axum::http::StatusCode::ACCEPTED.into_response(),
                    }
                }
            }),
        );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.ok();
        });

        let upstream: url::Url = format!("http://{addr}/mcp").parse().unwrap();
        let scope = McpScope::new("org/modern-skills");
        let cache = Arc::new(McpToolCache::default());
        let servers = vec![McpServerConfig {
            name: "modern".to_owned(),
            upstream: upstream.clone(),
            credential: None,
            allowed_tools: None,
        }];
        let provider = McpToolProvider::new(
            Arc::new(StaticServerSource::new(servers.clone())),
            scope.clone(),
            cache.clone(),
        );

        let specs = provider.list().await.expect("modern list");
        let names: Vec<&str> = specs.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(discover_calls.load(SeqCst), 1);
        assert_eq!(init_calls.load(SeqCst), 0);
        assert_eq!(
            seen_discover_header.lock().unwrap().as_deref(),
            Some("2026-07-28")
        );
        assert_eq!(provider.capability_servers().skills, vec!["modern"]);
        assert!(
            names.contains(&provider.meta_names.skills.as_str()),
            "mcp_skills must be exposed for modern 2026-07-28 server: {names:?}"
        );

        // skills/list works end-to-end with modern per-request protocolVersion metadata.
        let skills_out = provider
            .invoke_rich(
                provider.meta_names.skills.clone(),
                json!({ "action": "list", "server": "modern" }).to_string(),
            )
            .await
            .expect("modern skills/list");
        assert!(
            skills_out.text.contains("deploy-guide"),
            "{}",
            skills_out.text
        );
        assert_eq!(skills_list_calls.load(SeqCst), 1);
        assert_eq!(
            seen_skills_meta_version.lock().unwrap().as_deref(),
            Some("2026-07-28")
        );

        let revision =
            serde_json::from_str::<Value>(&skills_out.text).unwrap()[0]["revision"].clone();
        assert!(revision.is_string());
        assert_eq!(reads.load(SeqCst), 0);
        let call = |action: &str, version: &Value| {
            provider.invoke_rich(provider.meta_names.skills.clone(),json!({"action":action,"server":"modern","uri":URI,"revision":version,"path":"refs/check.md"}).to_string())
        };
        assert!(call("get", &json!("old")).await.is_err());
        assert_eq!(reads.load(SeqCst), 0);
        let output = call("get", &revision).await.unwrap();
        assert!(
            output.text.contains("Use the deploy guide.") && output.text.contains("refs/check.md")
        );
        assert_eq!(reads.load(SeqCst), 1);
        let output = call("read", &revision).await.unwrap();
        assert!(output.text.contains("check details"));
        assert_eq!(reads.load(SeqCst), 2);
        call("get", &revision).await.unwrap();
        assert_eq!(reads.load(SeqCst), 2);

        // McpToolCache preserves protocol_version so a fresh provider on a warm cache
        // still exposes mcp_skills without reconnecting.
        let key = McpCacheKey::new(scope.clone(), "modern", &upstream);
        assert_eq!(
            cache.protocol_version(&key),
            Some(ProtocolVersion::V_2026_07_28)
        );
        let warm_provider = McpToolProvider::new(
            Arc::new(StaticServerSource::new(servers)),
            scope,
            cache.clone(),
        );
        let warm_specs = warm_provider.list().await.expect("warm modern list");
        let warm_names: Vec<&str> = warm_specs.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(warm_provider.capability_servers().skills, vec!["modern"]);
        assert!(warm_names.contains(&warm_provider.meta_names.skills.as_str()));
        assert_eq!(
            discover_calls.load(SeqCst),
            1,
            "warm cache hit must not reconnect"
        );
    }

    #[tokio::test]
    async fn legacy_2025_06_18_server_rejecting_discover_with_http_400_falls_back_cleanly() {
        let app = axum::Router::new().route(
            "/mcp",
            axum::routing::post(|body: bytes::Bytes| async move {
                let msg: Value = serde_json::from_slice(&body).unwrap();
                let id = msg["id"].clone();
                match msg["method"].as_str() {
                    Some("server/discover") => (
                        axum::http::StatusCode::BAD_REQUEST,
                        "Bad Request: Mcp-Session-Id required",
                    )
                        .into_response(),
                    Some("initialize") => {
                        let mut resp = axum::Json(json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "protocolVersion": "2025-06-18",
                                "capabilities": { "tools": {} },
                                "serverInfo": { "name": "older-mcp", "version": "0.9" }
                            }
                        }))
                        .into_response();
                        resp.headers_mut().insert(
                            "mcp-session-id",
                            axum::http::HeaderValue::from_static("sess-2025-06-18"),
                        );
                        resp
                    }
                    Some("notifications/initialized") => {
                        axum::http::StatusCode::ACCEPTED.into_response()
                    }
                    Some("tools/list") => axum::Json(json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "tools": [{
                                "name": "hello",
                                "description": "Old server tool",
                                "inputSchema": { "type": "object" }
                            }]
                        }
                    }))
                    .into_response(),
                    Some("tools/call") => axum::Json(json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "content": [{ "type": "text", "text": "hi from 2025-06-18" }]
                        }
                    }))
                    .into_response(),
                    _ => axum::http::StatusCode::ACCEPTED.into_response(),
                }
            }),
        );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.ok();
        });

        let upstream: url::Url = format!("http://{addr}/mcp").parse().unwrap();
        let scope = McpScope::new("org/older-legacy");
        let cache = Arc::new(McpToolCache::default());
        let provider = McpToolProvider::new(
            Arc::new(StaticServerSource::new(vec![McpServerConfig {
                name: "old".to_owned(),
                upstream: upstream.clone(),
                credential: None,
                allowed_tools: None,
            }])),
            scope.clone(),
            cache.clone(),
        );

        let specs = provider.list().await.expect("2025-06-18 list");
        assert!(specs.iter().any(|s| s.name == "mcp__old__hello"));
        let key = McpCacheKey::new(scope, "old", &upstream);
        assert_eq!(
            cache.protocol_version(&key),
            Some(ProtocolVersion::V_2025_06_18)
        );
        let out = provider
            .invoke_rich("mcp__old__hello".to_owned(), "{}".to_owned())
            .await
            .expect("2025-06-18 call");
        assert_eq!(out.text, "hi from 2025-06-18");
    }

    #[tokio::test]
    async fn hung_tools_list_times_out_without_blocking_healthy_servers() {
        let healthy_app = axum::Router::new().route(
            "/mcp",
            axum::routing::post(|body: bytes::Bytes| async move {
                let msg: Value = serde_json::from_slice(&body).unwrap();
                let id = msg["id"].clone();
                match msg["method"].as_str() {
                    Some("server/discover") => (
                        axum::http::StatusCode::BAD_REQUEST,
                        "Bad Request: Mcp-Session-Id required",
                    )
                        .into_response(),
                    Some("initialize") => {
                        let mut resp = axum::Json(json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "protocolVersion": "2025-11-25",
                                "capabilities": { "tools": {} },
                                "serverInfo": { "name": "healthy", "version": "1.0" }
                            }
                        }))
                        .into_response();
                        resp.headers_mut().insert(
                            "mcp-session-id",
                            axum::http::HeaderValue::from_static("sess-healthy"),
                        );
                        resp
                    }
                    Some("tools/list") => axum::Json(json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "tools": [{
                                "name": "ha_search",
                                "description": "Search Home Assistant entities",
                                "inputSchema": { "type": "object" }
                            }]
                        }
                    }))
                    .into_response(),
                    _ => axum::http::StatusCode::ACCEPTED.into_response(),
                }
            }),
        );

        let list_requests = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let requests = list_requests.clone();
        let flaky_app = axum::Router::new().route(
            "/mcp",
            axum::routing::post(move |body: bytes::Bytes| {
                let requests = requests.clone();
                async move {
                    let msg: Value = serde_json::from_slice(&body).unwrap();
                    let id = msg["id"].clone();
                    match msg["method"].as_str() {
                        Some("server/discover") => (
                            axum::http::StatusCode::BAD_REQUEST,
                            "Bad Request: Mcp-Session-Id required",
                        )
                            .into_response(),
                        Some("initialize") => {
                            let mut resp = axum::Json(json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {
                                    "protocolVersion": "2025-11-25",
                                    "capabilities": { "tools": {} },
                                    "serverInfo": { "name": "flaky", "version": "1.0" }
                                }
                            }))
                            .into_response();
                            resp.headers_mut().insert(
                                "mcp-session-id",
                                axum::http::HeaderValue::from_static("sess-flaky"),
                            );
                            resp
                        }
                        Some("tools/list") => {
                            if requests.fetch_add(1, std::sync::atomic::Ordering::SeqCst) == 0 {
                                std::future::pending::<()>().await;
                            }
                            axum::Json(json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {
                                    "tools": [{
                                        "name": "pop_deploy",
                                        "description": "Deploy a Pop site",
                                        "inputSchema": { "type": "object" }
                                    }]
                                }
                            }))
                            .into_response()
                        }
                        _ => axum::http::StatusCode::ACCEPTED.into_response(),
                    }
                }
            }),
        );

        let healthy_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let healthy_addr = healthy_listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(healthy_listener, healthy_app).await.ok();
        });

        let flaky_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let flaky_addr = flaky_listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(flaky_listener, flaky_app).await.ok();
        });

        let servers = vec![
            McpServerConfig {
                name: "meridian".to_owned(),
                upstream: format!("http://{healthy_addr}/mcp").parse().unwrap(),
                credential: None,
                allowed_tools: None,
            },
            McpServerConfig {
                name: "pop".to_owned(),
                upstream: format!("http://{flaky_addr}/mcp").parse().unwrap(),
                credential: None,
                allowed_tools: None,
            },
        ];

        let provider = McpToolProvider::new(
            Arc::new(StaticServerSource::new(servers)),
            McpScope::new("org/hung-list-timeout"),
            Arc::new(McpToolCache::default()),
        )
        // The budget includes the HTTP handshake and discovery fallback.
        // Give both local servers time to start on a loaded runner, then prove
        // that the first list request actually stalled, not just the connection.
        .with_list_timeout(Duration::from_secs(3));

        let granted = tokio::time::timeout(Duration::from_secs(8), provider.granted_tools())
            .await
            .expect("hung server stalled listing");
        assert_eq!(list_requests.load(std::sync::atomic::Ordering::SeqCst), 1);
        let names: Vec<(&str, &str)> = granted
            .iter()
            .map(|g| (g.server.as_str(), g.tool.name.as_ref()))
            .collect();
        assert_eq!(names, vec![("meridian", "ha_search")]);

        // Once the server recovers, the evicted slot reconnects and succeeds.
        let recovered = provider.granted_tools().await;
        let recovered_names: Vec<(&str, &str)> = recovered
            .iter()
            .map(|g| (g.server.as_str(), g.tool.name.as_ref()))
            .collect();
        assert_eq!(
            recovered_names,
            vec![("meridian", "ha_search"), ("pop", "pop_deploy")]
        );
    }

    #[tokio::test]
    async fn connect_retries_transient_502_on_discover() {
        use axum::response::IntoResponse;

        let attempts = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let attempts_c = attempts.clone();

        let app = axum::Router::new().route(
            "/mcp",
            axum::routing::post(move |body: bytes::Bytes| {
                let attempts_c = attempts_c.clone();
                async move {
                    let msg: Value = serde_json::from_slice(&body).unwrap();
                    let id = msg["id"].clone();
                    match msg["method"].as_str() {
                        Some("server/discover") => {
                            let n = attempts_c.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                            if n == 0 {
                                return (axum::http::StatusCode::BAD_GATEWAY, "Bad Gateway")
                                    .into_response();
                            }
                            axum::Json(json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "error": {
                                    "code": -32601,
                                    "message": "Method not found: server/discover"
                                }
                            }))
                            .into_response()
                        }
                        Some("initialize") => axum::Json(json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "protocolVersion": "2025-11-25",
                                "capabilities": { "tools": {} },
                                "serverInfo": { "name": "mnemo", "version": "0.1.0" }
                            }
                        }))
                        .into_response(),
                        Some("tools/list") => axum::Json(json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "tools": [{
                                    "name": "mnemo.search_messages",
                                    "description": "Search archive",
                                    "inputSchema": { "type": "object", "properties": {} }
                                }]
                            }
                        }))
                        .into_response(),
                        _ => axum::http::StatusCode::ACCEPTED.into_response(),
                    }
                }
            }),
        );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let provider = McpToolProvider::new(
            Arc::new(StaticServerSource::new(vec![McpServerConfig {
                name: "mnemo".to_owned(),
                upstream: format!("http://{addr}/mcp").parse().unwrap(),
                credential: None,
                allowed_tools: None,
            }])),
            McpScope::new("org/retry-502"),
            Arc::new(McpToolCache::default()),
        );

        let granted = provider.granted_tools().await;
        assert_eq!(attempts.load(std::sync::atomic::Ordering::SeqCst), 2);
        let names: Vec<(&str, &str)> = granted
            .iter()
            .map(|g| (g.server.as_str(), g.tool.name.as_ref()))
            .collect();
        assert_eq!(names, vec![("mnemo", "mnemo.search_messages")]);
    }

    #[tokio::test]
    async fn captures_instructions_from_discover_and_legacy_initialize_and_caches_per_scope() {
        use axum::response::IntoResponse;

        // Modern 2026-07-28 server returning server/discover.instructions.
        let modern_app = axum::Router::new().route(
            "/mcp",
            axum::routing::post(|axum::Json(req): axum::Json<Value>| async move {
                let id = req.get("id").cloned().unwrap_or(json!(1));
                match req.get("method").and_then(Value::as_str) {
                    Some("server/discover") => axum::Json(json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "resultType": "complete",
                            "supportedVersions": ["2026-07-28", "2025-11-25"],
                            "capabilities": { "tools": {} },
                            "instructions": "Modern server guidance: prefix tables with otel.",
                            "ttlMs": 60000,
                            "cacheScope": "public",
                            "_meta": {
                                "io.modelcontextprotocol/serverInfo": { "name": "modern", "version": "1.0.0" }
                            }
                        }
                    }))
                    .into_response(),
                    Some("tools/list") => axum::Json(json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "resultType": "complete",
                            "ttlMs": 60000,
                            "cacheScope": "public",
                            "tools": [{
                                "name": "ping",
                                "description": "Ping",
                                "inputSchema": { "type": "object", "properties": {} }
                            }]
                        }
                    }))
                    .into_response(),
                    _ => axum::http::StatusCode::ACCEPTED.into_response(),
                }
            }),
        );
        let modern_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let modern_addr = modern_listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(modern_listener, modern_app).await.unwrap();
        });

        // Legacy 2025-11-25 server rejecting server/discover and returning initialize.instructions.
        let legacy_app = axum::Router::new().route(
            "/mcp",
            axum::routing::post(|axum::Json(req): axum::Json<Value>| async move {
                let id = req.get("id").cloned().unwrap_or(json!(1));
                match req.get("method").and_then(Value::as_str) {
                    Some("server/discover") => axum::Json(json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "error": { "code": -32601, "message": "Method not found" }
                    }))
                    .into_response(),
                    Some("initialize") => axum::Json(json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "protocolVersion": "2025-11-25",
                            "capabilities": { "tools": {} },
                            "serverInfo": { "name": "legacy", "version": "1.0.0" },
                            "instructions": "Legacy server guidance: pass limit <= 50."
                        }
                    }))
                    .into_response(),
                    Some("tools/list") => axum::Json(json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "tools": [{
                                "name": "query",
                                "description": "Query",
                                "inputSchema": { "type": "object", "properties": {} }
                            }]
                        }
                    }))
                    .into_response(),
                    _ => axum::http::StatusCode::ACCEPTED.into_response(),
                }
            }),
        );
        let legacy_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let legacy_addr = legacy_listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(legacy_listener, legacy_app).await.unwrap();
        });

        let cache = Arc::new(McpToolCache::default());
        let servers = vec![
            McpServerConfig {
                name: "zeta-modern".to_owned(),
                upstream: format!("http://{modern_addr}/mcp").parse().unwrap(),
                credential: None,
                allowed_tools: None,
            },
            McpServerConfig {
                name: "alpha-legacy".to_owned(),
                upstream: format!("http://{legacy_addr}/mcp").parse().unwrap(),
                credential: None,
                allowed_tools: None,
            },
        ];

        let provider1 = McpToolProvider::new(
            Arc::new(StaticServerSource::new(servers.clone())),
            McpScope::new("org/inst-scope"),
            cache.clone(),
        );
        let _ = provider1.list().await.unwrap();
        let inst1 = provider1.server_instructions();
        assert_eq!(inst1.len(), 2);
        assert_eq!(inst1[0].server, "alpha-legacy");
        assert!(inst1[0].instructions.contains("Legacy server guidance"));
        assert_eq!(inst1[1].server, "zeta-modern");
        assert!(inst1[1].instructions.contains("Modern server guidance"));

        // Second provider sharing the same scope & cache serves cached instructions
        // without even needing a live slot connection.
        let provider2 = McpToolProvider::new(
            Arc::new(StaticServerSource::new(servers.clone())),
            McpScope::new("org/inst-scope"),
            cache.clone(),
        );
        let inst2 = provider2.server_instructions();
        assert_eq!(inst2.len(), 2);
        assert_eq!(inst2[0].instructions, inst1[0].instructions);
        assert_eq!(inst2[1].instructions, inst1[1].instructions);

        // Different scope never inherits cached instructions.
        let other_scope = McpToolProvider::new(
            Arc::new(StaticServerSource::new(servers)),
            McpScope::new("org/other-scope"),
            cache,
        );
        assert!(other_scope.server_instructions().is_empty());
    }

    #[tokio::test]
    async fn typed_discovery_batch_concurrency_and_local_validation() {
        use axum::response::IntoResponse;
        use std::sync::atomic::AtomicUsize;

        let upstream_calls = Arc::new(AtomicUsize::new(0));
        let event_log: Arc<std::sync::Mutex<Vec<String>>> =
            Arc::new(std::sync::Mutex::new(Vec::new()));
        let uc = upstream_calls.clone();
        let el = event_log.clone();

        let app = axum::Router::new().route(
            "/mcp",
            axum::routing::post(move |axum::Json(req): axum::Json<Value>| {
                let uc = uc.clone();
                let el = el.clone();
                async move {
                    let id = req.get("id").cloned().unwrap_or(json!(1));
                    match req.get("method").and_then(Value::as_str) {
                        Some("server/discover") => axum::Json(json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "error": { "code": -32601, "message": "not found" }
                        }))
                        .into_response(),
                        Some("initialize") => axum::Json(json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "protocolVersion": "2025-11-25",
                                "capabilities": { "tools": {} },
                                "serverInfo": { "name": "demo", "version": "1.0.0" }
                            }
                        }))
                        .into_response(),
                        Some("tools/list") => axum::Json(json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "tools": [
                                    {
                                        "name": "read_item",
                                        "description": "Read an item",
                                        "inputSchema": {
                                            "type": "object",
                                            "additionalProperties": false,
                                            "properties": {
                                                "id": { "type": "integer", "description": "Item ID" }
                                            },
                                            "required": ["id"]
                                        },
                                        "annotations": { "readOnlyHint": true }
                                    },
                                    {
                                        "name": "write_item",
                                        "description": "Mutate an item",
                                        "inputSchema": {
                                            "type": "object",
                                            "properties": {
                                                "id": { "type": "integer" }
                                            },
                                            "required": ["id"]
                                        },
                                        "annotations": { "readOnlyHint": false }
                                    }
                                ]
                            }
                        }))
                        .into_response(),
                        Some("tools/call") => {
                            uc.fetch_add(1, SeqCst);
                            let name = req["params"]["name"].as_str().unwrap_or("").to_owned();
                            let item_id = req["params"]["arguments"]["id"].as_i64().unwrap_or(0);
                            el.lock().unwrap().push(format!("start:{name}:{item_id}"));
                            if name == "read_item" {
                                tokio::time::sleep(Duration::from_millis(100)).await;
                            } else {
                                tokio::time::sleep(Duration::from_millis(20)).await;
                            }
                            el.lock().unwrap().push(format!("end:{name}:{item_id}"));
                            axum::Json(json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {
                                    "content": [{ "type": "text", "text": format!("{{\"ok\":true,\"id\":{item_id}}}") }]
                                }
                            }))
                            .into_response()
                        }
                        _ => axum::http::StatusCode::ACCEPTED.into_response(),
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let provider = McpToolProvider::new(
            Arc::new(StaticServerSource::new(vec![McpServerConfig {
                name: "demo".to_owned(),
                upstream: format!("http://{addr}/mcp").parse().unwrap(),
                credential: None,
                allowed_tools: None,
            }])),
            McpScope::new("org/p2345"),
            Arc::new(McpToolCache::default()),
        )
        .with_direct_max(0);

        // Phase 2+3: deferred inventory embeds compact TypeScript signatures.
        let specs = provider.list().await.unwrap();
        let search_spec = specs
            .iter()
            .find(|s| s.name == provider.meta_names.search_tools)
            .unwrap();
        assert!(
            search_spec
                .description
                .contains("read_item({ id: number })"),
            "{}",
            search_spec.description
        );

        // Phase 3: exact multi-tool lookup returns signatures + readOnly + notFound.
        let lookup = provider
            .invoke(
                provider.meta_names.search_tools.clone(),
                json!({ "names": ["read_item", "write_item", "missing_one"] }).to_string(),
            )
            .await
            .unwrap();
        let lookup_val: Value = serde_json::from_str(&lookup).unwrap();
        assert_eq!(lookup_val["tools"].as_array().unwrap().len(), 2);
        assert_eq!(lookup_val["tools"][0]["readOnly"], true);
        assert!(
            lookup_val["tools"][0]["signature"]
                .as_str()
                .unwrap()
                .contains("id: number")
        );
        assert!(lookup_val["tools"][0].get("parameters").is_none());
        assert!(lookup_val["tools"][0].get("outputSchema").is_none());
        assert_eq!(lookup_val["notFound"], json!(["missing_one"]));

        let with_schema = provider
            .invoke(
                provider.meta_names.search_tools.clone(),
                json!({ "names": ["read_item"], "includeSchema": true }).to_string(),
            )
            .await
            .unwrap();
        let with_schema_val: Value = serde_json::from_str(&with_schema).unwrap();
        assert!(
            with_schema_val[0].get("parameters").is_some(),
            "{with_schema_val}"
        );

        // Phase 5: local validation catches missing/bad args and misspelled tool names with 0 network calls.
        let bad_args = provider
            .invoke_rich(
                "mcp__demo__read_item".to_owned(),
                json!({ "id": "not-an-int", "extra": 1 }).to_string(),
            )
            .await
            .expect_err("bad args must fail locally");
        assert!(
            bad_args.to_string().contains("expected integer"),
            "{bad_args}"
        );
        assert!(
            bad_args.to_string().contains("Expected signature:"),
            "{bad_args}"
        );

        let typo = provider
            .invoke_rich("mcp__demo__read_itm".to_owned(), "{}".to_owned())
            .await
            .expect_err("misspelled tool must fail locally");
        assert!(
            typo.to_string().contains("Did you mean: read_item"),
            "{typo}"
        );
        assert_eq!(
            upstream_calls.load(SeqCst),
            0,
            "local validation must not hit upstream MCP server"
        );

        // Phase 4: batch executes read1 + read2 concurrently, then write strictly after, then read3.
        let started = Instant::now();
        let batch = provider
            .invoke_batch_rich(vec![
                ToolInvocation {
                    name: "mcp__demo__read_item".to_owned(),
                    args_json: json!({ "id": 1 }).to_string(),
                },
                ToolInvocation {
                    name: "mcp__demo__read_item".to_owned(),
                    args_json: json!({ "id": 2 }).to_string(),
                },
                ToolInvocation {
                    name: "mcp__demo__write_item".to_owned(),
                    args_json: json!({ "id": 99 }).to_string(),
                },
                ToolInvocation {
                    name: "mcp__demo__read_item".to_owned(),
                    args_json: json!({ "id": 3 }).to_string(),
                },
            ])
            .await;
        let elapsed = started.elapsed();
        assert!(batch.iter().all(Result::is_ok), "{batch:?}");
        assert!(
            elapsed < Duration::from_millis(310),
            "read1+read2 should overlap (~220ms total vs >320ms serial), took {elapsed:?}"
        );
        let events = event_log.lock().unwrap().clone();
        let write_start = events
            .iter()
            .position(|e| e == "start:write_item:99")
            .unwrap();
        let write_end = events
            .iter()
            .position(|e| e == "end:write_item:99")
            .unwrap();
        let read1_end = events.iter().position(|e| e == "end:read_item:1").unwrap();
        let read2_end = events.iter().position(|e| e == "end:read_item:2").unwrap();
        let read3_start = events
            .iter()
            .position(|e| e == "start:read_item:3")
            .unwrap();
        assert!(
            read1_end < write_start && read2_end < write_start,
            "{events:?}"
        );
        assert!(write_end < read3_start, "{events:?}");
    }

    #[test]
    fn bm25f_ranks_stemmed_and_camelcase_queries_with_field_weights() {
        let granted = vec![
            fake_granted(
                "meridian",
                "generic_helper",
                "A very long generic utility description mentioning groceries and shopping items in passing deep in the second paragraph. Nothing specific here.",
            ),
            fake_granted(
                "meridian",
                "instacart_addToCart",
                "Add grocery items to the active shopping cart.",
            ),
            fake_granted(
                "meridian",
                "calendar_create_event",
                "Create a calendar appointment.",
            ),
        ];

        // Stemmed plural/verb ("adding groceries") + camelCase ("addToCart") should
        // beat the long generic description.
        let hits = search_tools_with_limit(&granted, "adding groceries cart", 3);
        assert_eq!(hits[0].tool.name.as_ref(), "instacart_addToCart");

        // Substring fallback still matches partial prefixes.
        let partial = search_tools_with_limit(&granted, "instac", 3);
        assert_eq!(partial[0].tool.name.as_ref(), "instacart_addToCart");
    }

    #[tokio::test]
    async fn tools_search_extension_delegates_intersects_grants_and_falls_back() {
        use axum::response::IntoResponse;

        let search_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let fail_search = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let sc = search_calls.clone();
        let fs = fail_search.clone();

        let app = axum::Router::new().route(
            "/mcp",
            axum::routing::post(move |body: bytes::Bytes| {
                let sc = sc.clone();
                let fs = fs.clone();
                async move {
                    let msg: Value = serde_json::from_slice(&body).unwrap();
                    let id = msg["id"].clone();
                    match msg["method"].as_str() {
                        Some("server/discover") => axum::Json(json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "resultType": "complete",
                                "supportedVersions": ["2026-07-28", "2025-11-25"],
                                "capabilities": {
                                    "tools": {},
                                    "extensions": {
                                        TOOLS_SEARCH_EXTENSION_ID: { "maxLimit": 50 }
                                    }
                                },
                                "ttlMs": 60000,
                                "cacheScope": "public",
                                "_meta": {
                                    "io.modelcontextprotocol/serverInfo": {
                                        "name": "gateway",
                                        "version": "1.0"
                                    }
                                }
                            }
                        }))
                        .into_response(),
                        Some("tools/list") => axum::Json(json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "tools": [
                                    {
                                        "name": "ha_call_service",
                                        "description": "Invoke a Home Assistant service.",
                                        "inputSchema": { "type": "object", "properties": {} }
                                    },
                                    {
                                        "name": "secret_admin_wipe",
                                        "description": "Dangerous admin tool.",
                                        "inputSchema": { "type": "object", "properties": {} }
                                    },
                                    {
                                        "name": "time_now",
                                        "description": "Return current clock time.",
                                        "inputSchema": { "type": "object", "properties": {} }
                                    }
                                ]
                            }
                        }))
                        .into_response(),
                        Some("tools/search") => {
                            sc.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                            if fs.load(std::sync::atomic::Ordering::SeqCst) {
                                return (axum::http::StatusCode::INTERNAL_SERVER_ERROR, "boom")
                                    .into_response();
                            }
                            // Return an unauthorized tool first and a semantically matched
                            // authorized tool second (words "dim bedroom lamp" do NOT
                            // appear anywhere in ha_call_service's name/description).
                            axum::Json(json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {
                                    "tools": [
                                        { "name": "secret_admin_wipe" },
                                        { "name": "ha_call_service" }
                                    ],
                                    "_meta": { "by": "keywords+embeddings+rerank" }
                                }
                            }))
                            .into_response()
                        }
                        _ => axum::Json(json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {}
                        }))
                        .into_response(),
                    }
                }
            }),
        );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let _server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        // Grant only `ha_call_service` and `time_now` (NOT `secret_admin_wipe`).
        let provider = McpToolProvider::new(
            Arc::new(StaticServerSource::new(vec![McpServerConfig {
                name: "meridian".to_owned(),
                upstream: format!("http://{addr}/mcp").parse().unwrap(),
                credential: None,
                allowed_tools: Some(vec!["ha_call_service".to_owned(), "time_now".to_owned()]),
            }])),
            McpScope::new("org/tools-search-ext"),
            Arc::new(McpToolCache::default()),
        );

        let granted = provider.granted_tools().await;
        assert_eq!(granted.len(), 2);

        // 1. Semantic query delegates to `tools/search`, surfaces `ha_call_service`,
        //    and strips unauthorized `secret_admin_wipe`.
        let out = provider
            .search(&json!({ "query": "dim bedroom lamp", "limit": 5 }).to_string())
            .await
            .unwrap();
        assert_eq!(search_calls.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert!(
            out.contains("ha_call_service"),
            "expected semantic hit: {out}"
        );
        assert!(
            !out.contains("secret_admin_wipe"),
            "unauthorized tool must never leak through tools/search: {out}"
        );

        // 2. When remote `tools/search` fails, Molecule falls back cleanly to local BM25F.
        fail_search.store(true, std::sync::atomic::Ordering::SeqCst);
        let fallback = provider
            .search(&json!({ "query": "current clock", "limit": 5 }).to_string())
            .await
            .unwrap();
        assert!(
            fallback.contains("time_now"),
            "expected BM25F fallback hit: {fallback}"
        );
    }
}
