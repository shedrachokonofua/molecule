//! The MCP session's span lifetime, in a process of its own.
//!
//! Tracing caches each callsite's interest process-wide. Unit tests in the
//! library run in parallel without a subscriber, and a cold connect there can
//! cache the session span's callsite as disabled before this test installs
//! its own, so this test lives in its own test binary.

use std::collections::HashMap;
use std::sync::Arc;

use axum::response::IntoResponse;
use molecule_host::hooks::ToolProvider;
use molecule_mcp::{McpScope, McpServerConfig, McpToolCache, McpToolProvider, StaticServerSource};
use serde_json::{Value, json};

/// A cold connect starts the session under its own root span. The rmcp
/// service task holds its span until the session closes (idle timeout), so
/// under the caller's span it kept the caller's tool span open that long.
#[tokio::test(flavor = "current_thread")]
async fn cold_connect_does_not_hold_the_callers_span_open() {
    use tracing_subscriber::layer::{Context, Layer, SubscriberExt};

    #[derive(Default)]
    struct Spans {
        names: HashMap<u64, &'static str>,
        parents: HashMap<u64, Option<u64>>,
        closed: Vec<&'static str>,
    }
    struct Record(Arc<std::sync::Mutex<Spans>>);
    impl<S> Layer<S> for Record
    where
        S: tracing::Subscriber + for<'a> tracing_subscriber::registry::LookupSpan<'a>,
    {
        fn on_new_span(
            &self,
            attrs: &tracing::span::Attributes<'_>,
            id: &tracing::span::Id,
            ctx: Context<'_, S>,
        ) {
            let parent = ctx
                .span(id)
                .and_then(|s| s.parent())
                .map(|p| p.id().into_u64());
            let mut spans = self.0.lock().unwrap();
            spans.names.insert(id.into_u64(), attrs.metadata().name());
            spans.parents.insert(id.into_u64(), parent);
        }
        fn on_close(&self, id: tracing::span::Id, _: Context<'_, S>) {
            let mut spans = self.0.lock().unwrap();
            let name = spans.names.get(&id.into_u64()).copied().unwrap_or("?");
            spans.closed.push(name);
        }
    }

    let app = axum::Router::new().route(
        "/mcp",
        axum::routing::post(|body: bytes::Bytes| async move {
            let msg: Value = serde_json::from_slice(&body).unwrap();
            let id = msg["id"].clone();
            let result = match msg["method"].as_str() {
                Some("server/discover") => {
                    return (
                        axum::http::StatusCode::BAD_REQUEST,
                        "Mcp-Session-Id required",
                    )
                        .into_response();
                }
                Some("initialize") => json!({
                    "protocolVersion": "2025-11-25",
                    "capabilities": { "tools": {} },
                    "serverInfo": { "name": "echo", "version": "1.0" }
                }),
                Some("tools/list") => json!({"tools": [{
                    "name": "ping",
                    "description": "Ping",
                    "inputSchema": { "type": "object" }
                }]}),
                Some("tools/call") => json!({"content": [{"type": "text", "text": "pong"}]}),
                _ => return axum::http::StatusCode::ACCEPTED.into_response(),
            };
            let mut resp =
                axum::Json(json!({"jsonrpc": "2.0", "id": id, "result": result})).into_response();
            resp.headers_mut().insert(
                "mcp-session-id",
                axum::http::HeaderValue::from_static("sess-echo"),
            );
            resp
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.ok();
    });
    let provider = McpToolProvider::new(
        Arc::new(StaticServerSource::new(vec![McpServerConfig {
            name: "echo".to_owned(),
            upstream: format!("http://{addr}/mcp").parse().unwrap(),
            credential: None,
            allowed_tools: None,
        }])),
        McpScope::new("org/span-lifetime"),
        Arc::new(McpToolCache::default()),
    );

    let spans = Arc::new(std::sync::Mutex::new(Spans::default()));
    let _default = tracing::subscriber::set_default(
        tracing_subscriber::registry().with(Record(spans.clone())),
    );
    let tool = tracing::info_span!("gen_ai.tool");
    let output = tracing::Instrument::instrument(
        provider.invoke_rich("mcp__echo__ping".to_owned(), "{}".to_owned()),
        tool,
    )
    .await
    .expect("tool call");
    assert!(output.text.contains("pong"), "{}", output.text);
    for _ in 0..10 {
        tokio::task::yield_now().await;
    }

    let spans = spans.lock().unwrap();
    assert!(
        spans.closed.contains(&"gen_ai.tool"),
        "the tool span must close when the call returns, not when the idle session does; closed: {:?}",
        spans.closed
    );
    let session = spans
        .names
        .iter()
        .find(|(_, name)| **name == "molecule.mcp.session")
        .map(|(id, _)| *id)
        .expect("a session span");
    assert_eq!(spans.parents[&session], None, "the session span is a root");
    assert!(
        !spans.closed.contains(&"molecule.mcp.session"),
        "the session is still open, idle"
    );
}
