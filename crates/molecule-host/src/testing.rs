use crate::workspace::{Workspace, WorkspaceMode};
use std::path::PathBuf;

/// Return the directory containing precompiled or stock components.
///
/// Reads `MOLECULE_COMPONENTS` (default `<workspace>/target/components`).
/// Returns `None` if the directory does not exist, and panics if
/// `MOLECULE_REQUIRE_COMPONENTS=1`.
pub fn components_dir() -> Option<PathBuf> {
    let dir = if let Ok(val) = std::env::var("MOLECULE_COMPONENTS") {
        PathBuf::from(val)
    } else {
        let manifest_dir = std::env::var("CARGO_MANIFEST_DIR").ok().map(PathBuf::from);
        manifest_dir
            .and_then(|m| {
                m.parent()
                    .and_then(|p| p.parent().map(|root| root.join("target/components")))
            })
            .unwrap_or_else(|| PathBuf::from("target/components"))
    };

    let require = std::env::var("MOLECULE_REQUIRE_COMPONENTS").as_deref() == Ok("1");

    if dir.is_dir() {
        Some(dir)
    } else if require {
        panic!(
            "MOLECULE_REQUIRE_COMPONENTS=1 but components directory {:?} does not exist",
            dir
        );
    } else {
        None
    }
}

/// Read a component binary by name from `components_dir()`.
///
/// Returns `None` if missing, or panics if `MOLECULE_REQUIRE_COMPONENTS=1`.
pub fn require_component(name: &str) -> Option<Vec<u8>> {
    let dir = components_dir()?;
    let candidate = if name.ends_with(".wasm") {
        dir.join(name)
    } else {
        let wasm_path = dir.join(format!("{name}.wasm"));
        if wasm_path.is_file() {
            wasm_path
        } else {
            dir.join(name)
        }
    };

    let require = std::env::var("MOLECULE_REQUIRE_COMPONENTS").as_deref() == Ok("1");

    if candidate.is_file() {
        match std::fs::read(&candidate) {
            Ok(bytes) => Some(bytes),
            Err(e) => {
                if require {
                    panic!("failed to read component at {:?}: {e}", candidate);
                } else {
                    None
                }
            }
        }
    } else if require {
        panic!(
            "MOLECULE_REQUIRE_COMPONENTS=1 but component {:?} not found at {:?}",
            name, candidate
        );
    } else {
        None
    }
}

/// Create a temporary directory and an associated `Workspace` in ReadWrite mode.
pub fn temp_workspace() -> (tempfile::TempDir, Workspace) {
    let temp_dir = tempfile::tempdir().expect("failed to create temporary directory");
    let ws = Workspace::new(temp_dir.path().to_path_buf(), WorkspaceMode::ReadWrite);
    (temp_dir, ws)
}

/// One scripted model turn: the deltas streamed, the tool calls made, the
/// final text, and the completion's usage. A turn with tool calls ends the
/// model's message with them.
#[derive(Debug, Clone)]
pub struct ScriptedTurn {
    pub deltas: Vec<crate::hooks::ModelDelta>,
    pub tool_calls: Vec<crate::hooks::ToolCall>,
    pub text: String,
    pub usage: crate::hooks::Usage,
}

// The WIT `Usage` type has no `Default`; a scripted turn starts with zeroed usage.
impl Default for ScriptedTurn {
    fn default() -> Self {
        Self {
            deltas: Vec::new(),
            tool_calls: Vec::new(),
            text: String::new(),
            usage: crate::hooks::Usage {
                input_tokens: 0,
                output_tokens: 0,
                cached_input_tokens: None,
            },
        }
    }
}

type ScriptedRoutes =
    std::sync::Arc<std::sync::Mutex<Vec<(String, std::collections::VecDeque<ScriptedTurn>)>>>;

/// A `ModelProvider` that replays `ScriptedTurn`s in order and records every
/// request it receives, so tests can assert on what the agent sent.
#[derive(Clone, Default)]
pub struct ScriptedModel {
    turns: std::sync::Arc<std::sync::Mutex<std::collections::VecDeque<ScriptedTurn>>>,
    routes: ScriptedRoutes,
    requests: std::sync::Arc<std::sync::Mutex<Vec<crate::hooks::ChatRequest>>>,
}

impl ScriptedModel {
    pub fn new(turns: Vec<ScriptedTurn>) -> Self {
        Self {
            turns: std::sync::Arc::new(std::sync::Mutex::new(turns.into())),
            routes: std::sync::Arc::default(),
            requests: std::sync::Arc::default(),
        }
    }

    /// A model whose requests are served by route: the first route whose key
    /// appears in the request's first user message wins, so parallel children
    /// get deterministic scripts regardless of call order. Unmatched requests
    /// fall back to the default script.
    pub fn routed(routes: Vec<(String, Vec<ScriptedTurn>)>) -> Self {
        Self::new(Vec::new()).routing(routes)
    }

    /// Add routes to this model. Unmatched requests fall back to the default
    /// script (the turns given to `new`), so combining them gives both a shared
    /// script and per-child overrides. A route with an empty key matches every
    /// request; place it last to serve as the default.
    pub fn routing(mut self, routes: Vec<(String, Vec<ScriptedTurn>)>) -> Self {
        self.routes = std::sync::Arc::new(std::sync::Mutex::new(
            routes
                .into_iter()
                .map(|(key, turns)| (key, turns.into()))
                .collect(),
        ));
        self
    }

    /// Every request received so far, in order.
    pub fn requests(&self) -> Vec<crate::hooks::ChatRequest> {
        self.requests.lock().expect("requests lock").clone()
    }

    /// Pull the next turn for `request`: the first route whose key appears in
    /// the first user message, otherwise the default script in order.
    fn pop_turn(&self, request: &crate::hooks::ChatRequest) -> anyhow::Result<ScriptedTurn> {
        let mut routes = self.routes.lock().expect("routes lock");
        if !routes.is_empty() {
            let first_user = first_user_message(request).unwrap_or_default();
            if let Some(index) = routes
                .iter()
                .position(|(key, _)| first_user.contains(key.as_str()))
            {
                return routes[index].1.pop_front().ok_or_else(|| {
                    anyhow::anyhow!("ScriptedModel route has no scripted turn left")
                });
            }
        }
        self.turns
            .lock()
            .expect("turns lock")
            .pop_front()
            .ok_or_else(|| anyhow::anyhow!("ScriptedModel has no scripted turn left"))
    }
}

fn first_user_message(request: &crate::hooks::ChatRequest) -> Option<&str> {
    request
        .messages
        .iter()
        .find(|m| m.role == crate::hooks::Role::User)
        .map(|m| m.content.as_str())
}

struct ScriptedStream {
    deltas: std::collections::VecDeque<crate::hooks::ModelDelta>,
    completion: crate::hooks::Completion,
}

#[async_trait::async_trait]
impl crate::hooks::ModelCompletionStream for ScriptedStream {
    async fn next_delta(&mut self) -> anyhow::Result<Option<crate::hooks::ModelDelta>> {
        Ok(self.deltas.pop_front())
    }

    async fn finish(&mut self) -> anyhow::Result<crate::hooks::Completion> {
        Ok(self.completion.clone())
    }
}

#[async_trait::async_trait]
impl crate::hooks::ModelProvider for ScriptedModel {
    async fn complete(
        &self,
        request: crate::hooks::ChatRequest,
    ) -> anyhow::Result<Box<dyn crate::hooks::ModelCompletionStream>> {
        let index = {
            let mut requests = self.requests.lock().expect("requests lock");
            requests.push(request.clone());
            requests.len()
        };
        let turn = self.pop_turn(&request)?;
        let completion = crate::hooks::Completion {
            id: format!("scripted-{index}"),
            message: crate::hooks::Message {
                role: crate::hooks::Role::Assistant,
                content: turn.text,
                blocks: Vec::new(),
                reasoning: None,
                tool_calls: turn.tool_calls,
                tool_call_id: None,
                is_error: false,
            },
            usage: turn.usage,
        };
        Ok(Box::new(ScriptedStream {
            deltas: turn.deltas.into(),
            completion,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hooks::{ChatRequest, ModelDelta, ModelProvider, ToolChoice};

    fn request() -> ChatRequest {
        ChatRequest {
            messages: Vec::new(),
            tools: Vec::new(),
            max_tokens: None,
            tool_choice: ToolChoice::Auto,
            reasoning_effort: None,
            cache_key: None,
        }
    }

    #[tokio::test]
    async fn test_scripted_turn_streams_deltas_then_finishes_with_text() {
        let model = ScriptedModel::new(vec![ScriptedTurn {
            deltas: vec![ModelDelta {
                block: 0,
                kind: crate::bindings::molecule::model::chat::DeltaKind::Text,
                text: "hel".into(),
            }],
            tool_calls: Vec::new(),
            text: "hello".into(),
            usage: crate::hooks::Usage {
                input_tokens: 0,
                output_tokens: 0,
                cached_input_tokens: None,
            },
        }]);
        let mut stream = model.complete(request()).await.unwrap();
        let first = stream.next_delta().await.unwrap().expect("one delta");
        assert_eq!(first.text, "hel");
        assert!(stream.next_delta().await.unwrap().is_none());
        assert_eq!(stream.finish().await.unwrap().message.content, "hello");
    }

    #[tokio::test]
    async fn test_scripted_model_records_each_request_in_order() {
        let model = ScriptedModel::new(vec![ScriptedTurn::default(), ScriptedTurn::default()]);
        model.complete(request()).await.unwrap();
        model.complete(request()).await.unwrap();
        assert_eq!(model.requests().len(), 2);
    }

    #[tokio::test]
    async fn test_exhausted_script_is_an_error() {
        let model = ScriptedModel::new(Vec::new());
        assert!(model.complete(request()).await.is_err());
    }

    fn user_request(text: &str) -> ChatRequest {
        let mut request = request();
        request.messages.push(crate::hooks::Message {
            role: crate::hooks::Role::User,
            content: text.to_string(),
            blocks: Vec::new(),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            is_error: false,
        });
        request
    }

    #[tokio::test]
    async fn test_routed_model_serves_each_request_by_first_matching_route() {
        let model = ScriptedModel::routed(vec![
            (
                "alpha".into(),
                vec![ScriptedTurn {
                    text: "from alpha".into(),
                    usage: crate::hooks::Usage {
                        input_tokens: 3,
                        output_tokens: 4,
                        cached_input_tokens: None,
                    },
                    ..Default::default()
                }],
            ),
            (
                "beta".into(),
                vec![ScriptedTurn {
                    text: "from beta".into(),
                    ..Default::default()
                }],
            ),
        ]);

        let mut first = model.complete(user_request("beta task one")).await.unwrap();
        let mut second = model
            .complete(user_request("alpha task two"))
            .await
            .unwrap();
        assert_eq!(first.finish().await.unwrap().message.content, "from beta");
        let second_completion = second.finish().await.unwrap();
        assert_eq!(second_completion.message.content, "from alpha");
        assert_eq!(second_completion.usage.input_tokens, 3);
        assert_eq!(second_completion.usage.output_tokens, 4);
    }

    #[tokio::test]
    async fn test_routed_model_falls_back_to_default_script_when_no_route_matches() {
        let model = ScriptedModel::new(vec![ScriptedTurn {
            text: "from default".into(),
            ..Default::default()
        }])
        .routing(vec![("alpha".into(), vec![ScriptedTurn::default()])]);

        let mut unmatched = model
            .complete(user_request("gamma task one"))
            .await
            .unwrap();
        assert_eq!(
            unmatched.finish().await.unwrap().message.content,
            "from default"
        );
        let mut first = model
            .complete(user_request("alpha task two"))
            .await
            .unwrap();
        assert_ne!(
            first.finish().await.unwrap().message.content,
            "from default"
        );
        assert_eq!(model.requests().len(), 2, "requests recorded across routes");
    }

    #[tokio::test]
    async fn test_routed_model_rejects_unmatched_request_without_default() {
        let model = ScriptedModel::routed(vec![("alpha".into(), vec![ScriptedTurn::default()])]);
        assert!(
            model
                .complete(user_request("gamma task one"))
                .await
                .is_err()
        );
        assert_eq!(model.requests().len(), 1, "request still recorded");
    }
}
