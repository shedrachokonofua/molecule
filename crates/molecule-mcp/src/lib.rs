//! Reusable MCP `2025-11-25` + `2026-07-28` client, runner-wide tool & skill
//! cache, protocol extensions (Tasks, MRTR/Elicitation, Events, Skills,
//! Resources, Prompts), and harness-side JS Code Mode [`molecule_host::hooks::ToolProvider`]
//! for Molecule embedders (`molecule-cli`, `daimyo-molecule`, or custom hosts).
#![warn(missing_docs)]

pub mod cache;
pub mod client;
pub mod ext;
pub mod schema;
pub mod stuck;

pub use rmcp;

pub use cache::{
    CacheLookup, MCP_SKILL_FILES_CAPACITY, MCP_SKILL_FILES_MAX_BYTES, MCP_TOOLS_CAPACITY,
    MCP_TOOLS_TTL, McpCacheKey, McpScope, McpSkillCache, McpToolCache, SubscriptionClaim,
};
pub use client::{
    CallInterceptor, CodeModeContext, CommandMcpTools, ElicitationCallback, GrantedTool,
    MCP_BATCH_GLOBAL_CONCURRENCY, MCP_BATCH_PER_SERVER_CONCURRENCY, MCP_CALL_TIMEOUT,
    MCP_CLIENT_IDLE, MCP_DIRECT_MAX, MCP_DIRECT_SERVER_MAX, MCP_LIST_TIMEOUT, MCP_PREFIX,
    MCP_SEARCH_DESC_MAX_CHARS, MCP_SEARCH_MAX, MCP_SEARCH_MAX_LIMIT, MCP_TOOLS_SEARCH_TIMEOUT,
    McpCredential, McpServerConfig, McpToolProvider, MetaToolNames, ProgressCallback,
    ProgressEvent, ServerSource, SharedMcpTools, StaticServerSource, search_tools,
    search_tools_with_limit, split_mcp_name, unwrap_call_tool,
};
pub use ext::{
    EVENTS_EXTENSION_ID, EventChannel, EventsListResult, EventsPollResult, MAX_BUFFERED_EVENTS,
    McpEvent, McpEventHub, PendingElicitation, PendingMrtr, TASKS_EXTENSION_ID,
    TOOLS_SEARCH_EXTENSION_ID, ToolSearchHit, ToolsSearchResult, build_elicitation_response,
    glob_matches, materialize_mcp_skill, rmcp_result_to_tool_output,
};
pub use schema::{
    format_compact_inventory_sig, format_param_docs, format_ts_signature, schema_to_ts,
    suggest_similar_names, validate_tool_args,
};
pub use stuck::{
    BreakerConfig, CodeModeBreaker, DEFAULT_CODE_MODE_MAX_TOOL_CALLS,
    DEFAULT_IDENTICAL_ERROR_LIMIT, DEFAULT_IDENTICAL_OK_LIMIT, DEFAULT_PING_PONG_CYCLES,
    DEFAULT_SAME_TOOL_ERROR_LIMIT, DEFAULT_STUCK_WINDOW, GuardedCodeModeTools, normalize_error_sig,
};
