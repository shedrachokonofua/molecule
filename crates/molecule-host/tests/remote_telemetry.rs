//! A remote workspace call traces like a local tool: a
//! `molecule.workspace.remote` span under the call's `gen_ai.tool` span, with
//! the same `gen_ai.*` attributes. Its own test binary, because scoped
//! `tracing` subscribers in parallel tests race on callsite interest.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use molecule_host::hooks::{
    ActionSpace, AgentConfig, AgentLimits, HostConfig, RunRequest, Status, ToolCall,
};
use molecule_host::limits::Limits;
use molecule_host::registry::Registry;
use molecule_host::run::Host;
use molecule_host::testing::{
    LocalRemoteWorkspace, ScriptedModel, ScriptedTurn, require_component,
};
use molecule_host::workspace::{Workspace, WorkspaceMode};
use tracing_subscriber::layer::SubscriberExt as _;

#[derive(Default)]
struct Fields(HashMap<String, String>);

impl tracing::field::Visit for Fields {
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        self.0.insert(field.name().to_owned(), format!("{value:?}"));
    }
    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
        self.0.insert(field.name().to_owned(), value.to_owned());
    }
}

/// Every span's name and fields, with the index of its parent span.
type Spans = Arc<Mutex<(HashMap<u64, usize>, Vec<(String, Fields, Option<usize>)>)>>;
struct Capture(Spans);

impl<S> tracing_subscriber::Layer<S> for Capture
where
    S: tracing::Subscriber + for<'a> tracing_subscriber::registry::LookupSpan<'a>,
{
    fn on_new_span(
        &self,
        attrs: &tracing::span::Attributes<'_>,
        id: &tracing::span::Id,
        ctx: tracing_subscriber::layer::Context<'_, S>,
    ) {
        let mut fields = Fields::default();
        attrs.record(&mut fields);
        let mut spans = self.0.lock().unwrap();
        let parent = attrs
            .parent()
            .cloned()
            .or_else(|| {
                attrs
                    .is_contextual()
                    .then(|| ctx.current_span().id().cloned())
                    .flatten()
            })
            .and_then(|p| spans.0.get(&p.into_u64()).copied());
        let index = spans.1.len();
        spans
            .1
            .push((attrs.metadata().name().to_owned(), fields, parent));
        spans.0.insert(id.into_u64(), index);
    }
}

fn call(id: &str, name: &str, args: serde_json::Value) -> ScriptedTurn {
    ScriptedTurn {
        tool_calls: vec![ToolCall {
            id: id.to_string(),
            name: name.to_string(),
            args_json: args.to_string(),
        }],
        ..Default::default()
    }
}

#[tokio::test]
async fn remote_calls_trace_under_their_tool_span() -> anyhow::Result<()> {
    let Some(bytes) = require_component("molecule-agent") else {
        return Ok(());
    };
    let local = tempfile::tempdir()?;
    let remote_dir = tempfile::tempdir()?;
    std::fs::write(remote_dir.path().join("seed.txt"), "seed\n")?;
    let model = ScriptedModel::new(vec![
        call(
            "c-read",
            "read_file",
            serde_json::json!({"path": "seed.txt"}),
        ),
        call(
            "c-edit",
            "edit_file",
            serde_json::json!({"path": "seed.txt", "old": "seed", "new": "grown"}),
        ),
        ScriptedTurn {
            text: "done".into(),
            ..Default::default()
        },
    ]);
    let host = Host::new(
        HostConfig::new(Registry::new(Registry::default_engine()?)?)
            .limits(Limits {
                epoch_deadline: Duration::from_secs(600),
                memory_bytes: 512 * 1024 * 1024,
            })
            .model_provider(Arc::new(model))
            .remote_workspace(Arc::new(LocalRemoteWorkspace::new(remote_dir.path()))),
    );
    let request = RunRequest {
        input: "edit".into(),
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
    let spans = Spans::default();
    let subscriber = tracing_subscriber::registry().with(Capture(spans.clone()));
    let handle = tracing::subscriber::with_default(subscriber, || {
        host.run_agent(
            &bytes,
            Workspace::new(local.path().to_path_buf(), WorkspaceMode::ReadWrite),
            request,
        )
    });
    let outcome = handle.join().await?;
    assert_eq!(outcome.status, Status::Completed, "{}", outcome.answer);

    let spans = spans.lock().unwrap();
    let (_, fields, parent) = spans
        .1
        .iter()
        .find(|(name, fields, _)| {
            name == "molecule.workspace.remote"
                && fields.0.get("gen_ai.tool.call.id").map(String::as_str) == Some("c-edit")
                && fields.0.get("molecule.remote.op").map(String::as_str) == Some("write_file")
        })
        .expect("a remote span for the edit's write");
    let field = |f: &Fields, key: &str| f.0.get(key).cloned();
    assert_eq!(
        field(fields, "gen_ai.tool.name").as_deref(),
        Some("edit_file")
    );
    assert_eq!(
        field(fields, "gen_ai.operation.name").as_deref(),
        Some("execute_tool")
    );
    let (parent_name, parent_fields, _) = &spans.1[parent.expect("remote span has a parent")];
    assert_eq!(parent_name, "gen_ai.tool");
    assert_eq!(
        field(parent_fields, "gen_ai.tool.call.id").as_deref(),
        Some("c-edit")
    );
    assert_eq!(
        field(parent_fields, "gen_ai.tool.name").as_deref(),
        Some("edit_file")
    );
    Ok(())
}
