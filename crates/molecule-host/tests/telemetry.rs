use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use molecule_host::hooks::{
    ActionSpace, AgentConfig, AgentLimits, ChatRequest, HostConfig, ModelCompletionStream,
    ModelProvider, RunRequest, ToolCall,
};
use molecule_host::limits::Limits;
use molecule_host::registry::Registry;
use molecule_host::run::Host;
use molecule_host::testing::{ScriptedModel, ScriptedTurn, require_component};
use molecule_host::workspace::{Workspace, WorkspaceMode};
use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Subscriber, subscriber};
use tracing_subscriber::layer::{Context, Layer, SubscriberExt};

#[derive(Default)]
struct Fields(HashMap<String, String>);

impl Visit for Fields {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        self.0.insert(field.name().to_owned(), format!("{value:?}"));
    }
    fn record_str(&mut self, field: &Field, value: &str) {
        self.0.insert(field.name().to_owned(), value.to_owned());
    }
    fn record_u64(&mut self, field: &Field, value: u64) {
        self.0.insert(field.name().to_owned(), value.to_string());
    }
    fn record_i64(&mut self, field: &Field, value: i64) {
        self.0.insert(field.name().to_owned(), value.to_string());
    }
}

type Captured = Arc<Mutex<(HashMap<u64, usize>, Vec<(String, Fields)>)>>;
struct Capture(Captured);

impl<S: Subscriber> Layer<S> for Capture {
    fn on_new_span(&self, attrs: &Attributes<'_>, id: &Id, _: Context<'_, S>) {
        let mut fields = Fields::default();
        attrs.record(&mut fields);
        let mut captured = self.0.lock().unwrap();
        let index = captured.1.len();
        captured
            .1
            .push((attrs.metadata().name().to_owned(), fields));
        captured.0.insert(id.into_u64(), index);
    }
    fn on_record(&self, id: &Id, values: &Record<'_>, _: Context<'_, S>) {
        let mut captured = self.0.lock().unwrap();
        if let Some(&index) = captured.0.get(&id.into_u64()) {
            values.record(&mut captured.1[index].1);
        }
    }
}

struct NamedModel(ScriptedModel);
#[async_trait::async_trait]
impl ModelProvider for NamedModel {
    fn model_name(&self) -> Option<&str> {
        Some("test-model")
    }
    async fn complete(
        &self,
        request: ChatRequest,
    ) -> anyhow::Result<Box<dyn ModelCompletionStream>> {
        self.0.complete(request).await
    }
}

#[tokio::test]
async fn model_and_tool_spans_record_metadata_without_content() -> anyhow::Result<()> {
    let Some(bytes) = require_component("molecule-agent") else {
        return Ok(());
    };
    let components = molecule_host::testing::components_dir().unwrap();
    let model = ScriptedModel::new(vec![
        ScriptedTurn {
            tool_calls: vec![ToolCall {
                id: "call-1".into(),
                name: "unknown_tool".into(),
                args_json: "{\"secret\":\"private-args\"}".into(),
            }],
            usage: molecule_host::hooks::Usage {
                input_tokens: 23,
                output_tokens: 7,
                cached_input_tokens: Some(11),
            },
            ..Default::default()
        },
        ScriptedTurn {
            text: "private-answer".into(),
            ..Default::default()
        },
    ]);
    let host = Host::new(
        HostConfig::new(Registry::load(&components)?)
            .limits(Limits {
                epoch_deadline: Duration::from_secs(600),
                memory_bytes: 512 * 1024 * 1024,
            })
            .model_provider(Arc::new(NamedModel(model))),
    );
    let dir = tempfile::tempdir()?;
    let request = RunRequest {
        input: "private-prompt".into(),
        config: AgentConfig {
            system_prompt: String::new(),
            action_space: ActionSpace::Tools,
            shell_enabled: true,
            limits: AgentLimits {
                max_turns: 4,
                deadline_ms: 600_000,
                context_window: 100_000,
                spawn_depth_remaining: 0,
                spawn_max_concurrency: 0,
                child_max_turns: None,
            },
            answer_schema: None,
            plan: false,
            reasoning_effort: None,
            cache_key: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        },
        session: None,
    };
    let captured = Captured::default();
    let subscriber = tracing_subscriber::registry().with(Capture(captured.clone()));
    let handle = subscriber::with_default(subscriber, || {
        let span = tracing::info_span!("test_run");
        let _entered = span.enter();
        host.run_agent(
            &bytes,
            Workspace::new(dir.path().to_path_buf(), WorkspaceMode::ReadWrite),
            request,
        )
    });
    handle.join().await?;
    let spans = captured.lock().unwrap();
    let model = spans
        .1
        .iter()
        .find(|(name, fields)| {
            name == "gen_ai.model"
                && fields
                    .0
                    .get("gen_ai.usage.input_tokens")
                    .is_some_and(|v| v == "23")
        })
        .expect("model span");
    assert_eq!(
        model.1.0.get("gen_ai.operation.name").map(String::as_str),
        Some("chat")
    );
    assert_eq!(
        model.1.0.get("gen_ai.request.model").map(String::as_str),
        Some("test-model")
    );
    assert_eq!(
        model
            .1
            .0
            .get("gen_ai.usage.output_tokens")
            .map(String::as_str),
        Some("7")
    );
    assert_eq!(
        model
            .1
            .0
            .get("gen_ai.usage.cache_read.input_tokens")
            .map(String::as_str),
        Some("11")
    );
    let tool = spans
        .1
        .iter()
        .find(|(name, _)| name == "gen_ai.tool")
        .expect("tool span");
    assert_eq!(
        tool.1.0.get("gen_ai.operation.name").map(String::as_str),
        Some("execute_tool")
    );
    assert_eq!(
        tool.1.0.get("gen_ai.tool.name").map(String::as_str),
        Some("unknown_tool")
    );
    assert_eq!(
        tool.1.0.get("gen_ai.tool.call.id").map(String::as_str),
        Some("call-1")
    );
    assert_eq!(
        tool.1.0.get("molecule.outcome").map(String::as_str),
        Some("error")
    );
    assert_eq!(
        model.1.0.get("molecule.outcome").map(String::as_str),
        Some("success")
    );
    assert!(spans.1.iter().any(|(name, _)| name == "gen_ai.agent"));
    for (_, fields) in &spans.1 {
        for value in fields.0.values() {
            assert!(
                !value.contains("private-"),
                "content leaked into tracing span"
            );
        }
    }
    Ok(())
}

/// A failed `bash` call records its command, exit code and the head of its
/// output on the tool span, truncated; a successful one records none of them.
#[tokio::test]
async fn failed_bash_call_records_command_exit_code_and_output() -> anyhow::Result<()> {
    let Some(bytes) = require_component("molecule-agent") else {
        return Ok(());
    };
    let components = molecule_host::testing::components_dir().unwrap();
    let long = "x".repeat(2000);
    let failing = format!("sed -n 1p {long}");
    let model = ScriptedModel::new(vec![
        ScriptedTurn {
            tool_calls: vec![
                ToolCall {
                    id: "call-ok".into(),
                    name: "bash".into(),
                    args_json: serde_json::json!({"command": "echo fine"}).to_string(),
                },
                ToolCall {
                    id: "call-fail".into(),
                    name: "bash".into(),
                    args_json: serde_json::json!({"command": failing}).to_string(),
                },
            ],
            ..Default::default()
        },
        ScriptedTurn {
            text: "done".into(),
            ..Default::default()
        },
    ]);
    let host = Host::new(
        HostConfig::new(Registry::load(&components)?)
            .limits(Limits {
                epoch_deadline: Duration::from_secs(600),
                memory_bytes: 512 * 1024 * 1024,
            })
            .model_provider(Arc::new(NamedModel(model))),
    );
    let dir = tempfile::tempdir()?;
    let request = RunRequest {
        input: "run".into(),
        config: AgentConfig {
            system_prompt: String::new(),
            action_space: ActionSpace::Tools,
            shell_enabled: true,
            limits: AgentLimits {
                max_turns: 4,
                deadline_ms: 600_000,
                context_window: 100_000,
                spawn_depth_remaining: 0,
                spawn_max_concurrency: 0,
                child_max_turns: None,
            },
            answer_schema: None,
            plan: false,
            reasoning_effort: None,
            cache_key: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        },
        session: None,
    };
    let captured = Captured::default();
    let subscriber = tracing_subscriber::registry().with(Capture(captured.clone()));
    let handle = subscriber::with_default(subscriber, || {
        host.run_agent(
            &bytes,
            Workspace::new(dir.path().to_path_buf(), WorkspaceMode::ReadWrite),
            request,
        )
    });
    handle.join().await?;
    let spans = captured.lock().unwrap();
    let tool = |id: &str| {
        &spans
            .1
            .iter()
            .find(|(name, fields)| {
                name == "gen_ai.tool"
                    && fields.0.get("gen_ai.tool.call.id").map(String::as_str) == Some(id)
            })
            .unwrap_or_else(|| panic!("tool span {id}"))
            .1
            .0
    };
    let ok = tool("call-ok");
    assert!(!ok.contains_key("molecule.bash.command"), "{ok:?}");
    assert!(!ok.contains_key("molecule.bash.output"), "{ok:?}");
    let failed = tool("call-fail");
    assert_eq!(
        failed.get("molecule.bash.exit_code").map(String::as_str),
        Some("127")
    );
    let command = &failed["molecule.bash.command"];
    assert_eq!(command.len(), 512);
    assert!(command.starts_with("sed -n 1p xxx"), "{command}");
    let output = &failed["molecule.bash.output"];
    assert!(output.starts_with("sed: command not found\n"), "{output}");
    assert!(output.len() <= 1024, "{}", output.len());
    Ok(())
}
