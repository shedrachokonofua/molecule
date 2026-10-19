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

/// One scripted model turn: the deltas streamed, the tool calls made, and the
/// final text. A turn with tool calls ends the model's message with them.
#[derive(Debug, Clone, Default)]
pub struct ScriptedTurn {
    pub deltas: Vec<crate::hooks::ModelDelta>,
    pub tool_calls: Vec<crate::hooks::ToolCall>,
    pub text: String,
}

/// A `ModelProvider` that replays `ScriptedTurn`s in order and records every
/// request it receives, so tests can assert on what the agent sent.
#[derive(Clone, Default)]
pub struct ScriptedModel {
    turns: std::sync::Arc<std::sync::Mutex<std::collections::VecDeque<ScriptedTurn>>>,
    requests: std::sync::Arc<std::sync::Mutex<Vec<crate::hooks::ChatRequest>>>,
}

impl ScriptedModel {
    pub fn new(turns: Vec<ScriptedTurn>) -> Self {
        Self {
            turns: std::sync::Arc::new(std::sync::Mutex::new(turns.into())),
            requests: std::sync::Arc::default(),
        }
    }

    /// Every request received so far, in order.
    pub fn requests(&self) -> Vec<crate::hooks::ChatRequest> {
        self.requests.lock().expect("requests lock").clone()
    }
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
            requests.push(request);
            requests.len()
        };
        let turn = self
            .turns
            .lock()
            .expect("turns lock")
            .pop_front()
            .ok_or_else(|| anyhow::anyhow!("ScriptedModel has no scripted turn left"))?;
        let completion = crate::hooks::Completion {
            id: format!("scripted-{index}"),
            message: crate::hooks::Message {
                role: crate::hooks::Role::Assistant,
                content: turn.text,
                reasoning: None,
                tool_calls: turn.tool_calls,
                tool_call_id: None,
            },
            usage: crate::hooks::Usage {
                input_tokens: 0,
                output_tokens: 0,
            },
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
}
