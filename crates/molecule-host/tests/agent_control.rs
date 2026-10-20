//! Context management, sessions, steering, cancel, approvals and skills, run
//! end to end through the stock `molecule-agent` component.
//!
//! These skip when the components are not built. Set
//! `MOLECULE_REQUIRE_COMPONENTS=1` to make a missing component a failure.
//! Build them with `bash commands/coreutils/build.sh` and
//! `bash agents/molecule-agent/build.sh`.

use molecule_host::hooks::{
    ActionSpace, AgentConfig, AgentLimits, HostConfig, PolicyHook, PolicyVerdict, RunRequest,
    Status, ToolCall,
};
use molecule_host::limits::Limits;
use molecule_host::registry::Registry;
use molecule_host::run::Host;
use molecule_host::testing::{ScriptedModel, ScriptedTurn, require_component};
use molecule_host::workspace::{Workspace, WorkspaceMode};
use std::sync::Arc;
use std::time::Duration;

const AGENT: &str = "molecule-agent";

/// The agent component bytes, or `None` (skip) when they are not built.
fn agent_bytes() -> Option<Vec<u8>> {
    require_component(AGENT)
}

fn request(input: &str, context_window: u32, session: Option<Vec<u8>>) -> RunRequest {
    RunRequest {
        input: input.to_string(),
        config: AgentConfig {
            system_prompt: "You are a careful coding agent.".to_string(),
            action_space: ActionSpace::Tools,
            limits: AgentLimits {
                max_turns: 20,
                // The deadline also covers component compilation, and CI runs tests in parallel.
                deadline_ms: 600_000,
                context_window,
                spawn_depth_remaining: 0,
                spawn_max_concurrency: 0,
            },
            answer_schema: None,
            plan: false,
        },
        session,
    }
}

/// A host whose model is `model` and whose commands come from the coreutils
/// registry when it is built.
fn host_with(model: ScriptedModel) -> anyhow::Result<Host> {
    let components = molecule_host::testing::components_dir()
        .ok_or_else(|| anyhow::anyhow!("components directory missing"))?;
    let registry = Registry::load(&components)?;
    let config = HostConfig::new(registry)
        .limits(Limits {
            epoch_deadline: Duration::from_secs(600),
            memory_bytes: 512 * 1024 * 1024,
        })
        .model_provider(Arc::new(model));
    Ok(Host::new(config))
}

/// A host whose policy asks for approval of the call with the given `id`. The
/// ask id is the message the policy returns, so `approve(id, ..)` resolves it.
fn host_asking(model: ScriptedModel, ask_id: &str) -> anyhow::Result<Host> {
    let components = molecule_host::testing::components_dir()
        .ok_or_else(|| anyhow::anyhow!("components directory missing"))?;
    let registry = Registry::load(&components)?;
    let config = HostConfig::new(registry)
        .limits(Limits {
            epoch_deadline: Duration::from_secs(600),
            memory_bytes: 512 * 1024 * 1024,
        })
        .model_provider(Arc::new(model))
        .policy_hook(Arc::new(AskEvery(ask_id.to_string())));
    Ok(Host::new(config))
}

/// Asks before every tool call, with `.0` as the ask id.
struct AskEvery(String);

#[async_trait::async_trait]
impl PolicyHook for AskEvery {
    async fn check(&self, _call: &ToolCall) -> anyhow::Result<PolicyVerdict> {
        Ok(PolicyVerdict::Ask(self.0.clone()))
    }
}

fn workspace_in(dir: &std::path::Path) -> Workspace {
    Workspace::new(dir.to_path_buf(), WorkspaceMode::ReadWrite)
}

fn text_turn(text: &str) -> ScriptedTurn {
    ScriptedTurn {
        deltas: Vec::new(),
        tool_calls: Vec::new(),
        text: text.to_string(),
    }
}

fn call_turn(id: &str, name: &str, args_json: &str) -> ScriptedTurn {
    ScriptedTurn {
        deltas: Vec::new(),
        tool_calls: vec![ToolCall {
            id: id.to_string(),
            name: name.to_string(),
            args_json: args_json.to_string(),
        }],
        text: String::new(),
    }
}

/// The bytes of a session blob whose version is `version`, with the same shape
/// the SDK writes. Used to hand the agent a version it must refuse.
fn session_blob(version: u32) -> Vec<u8> {
    serde_json::to_vec(&serde_json::json!({
        "version": version,
        "state": {
            "history": [],
            "summary": "",
            "plan": null,
            "stub_passes": 0,
            "fold_passes": 0,
            "pending_call_ids": [],
        },
    }))
    .expect("session blob serializes")
}

#[tokio::test]
async fn test_a_two_turn_session_resumes_from_its_serialized_state() -> anyhow::Result<()> {
    let Some(bytes) = agent_bytes() else {
        return Ok(());
    };
    let model = ScriptedModel::new(vec![text_turn("first done"), text_turn("second done")]);
    let host = host_with(model.clone())?;
    let dir = tempfile::tempdir()?;

    let first = host
        .run_agent(
            &bytes,
            workspace_in(dir.path()),
            request("first task", 100_000, None),
        )
        .join()
        .await?;
    assert_eq!(first.status, Status::Completed);
    assert!(!first.session.is_empty(), "the outcome carries a session");

    let second = host
        .run_agent(
            &bytes,
            workspace_in(dir.path()),
            request("second task", 100_000, Some(first.session.clone())),
        )
        .join()
        .await?;
    assert_eq!(second.status, Status::Completed);
    assert_eq!(second.answer, "second done");

    let requests = model.requests();
    let second_turn = requests.last().expect("second run made a model call");
    let texts: Vec<String> = second_turn
        .messages
        .iter()
        .map(|m| m.content.clone())
        .collect();
    assert!(
        texts.iter().any(|t| t.contains("first task")),
        "the resumed run sees the first task: {texts:?}"
    );
    assert!(
        texts.iter().any(|t| t.contains("second task")),
        "the resumed run sees the new input: {texts:?}"
    );
    Ok(())
}

#[tokio::test]
async fn test_an_unknown_session_version_is_refused() -> anyhow::Result<()> {
    let Some(bytes) = agent_bytes() else {
        return Ok(());
    };
    let model = ScriptedModel::new(vec![text_turn("never reached")]);
    let host = host_with(model.clone())?;
    let dir = tempfile::tempdir()?;

    let outcome = host
        .run_agent(
            &bytes,
            workspace_in(dir.path()),
            request("task", 100_000, Some(session_blob(99))),
        )
        .join()
        .await;

    match outcome {
        Ok(out) => assert_eq!(
            out.status,
            Status::Failed,
            "a version this build does not read must fail the run"
        ),
        Err(e) => assert!(
            format!("{e:#}").contains("session"),
            "the refusal names the session: {e:#}"
        ),
    }
    assert!(
        model.requests().is_empty(),
        "a refused session must not reach the model"
    );
    Ok(())
}

#[tokio::test]
async fn test_compaction_stubs_the_middle_at_sixty_percent() -> anyhow::Result<()> {
    let Some(bytes) = agent_bytes() else {
        return Ok(());
    };
    let model = ScriptedModel::new(vec![
        call_turn("c0", "ls", r#"{"path":"/work"}"#),
        call_turn("c1", "ls", r#"{"path":"/work"}"#),
        text_turn("done"),
    ]);
    let host = host_with(model.clone())?;
    let dir = tempfile::tempdir()?;
    std::fs::write(dir.path().join("a.txt"), "x".repeat(4_000))?;

    let outcome = host
        .run_agent(
            &bytes,
            workspace_in(dir.path()),
            request("list twice", 4_000, None),
        )
        .join()
        .await?;

    assert_eq!(outcome.status, Status::Completed);
    let stubbed = model.requests().iter().any(|r| {
        r.messages
            .iter()
            .any(|m| m.content.contains("[output elided to save context]"))
    });
    assert!(stubbed, "the run crossed sixty percent, so the model sees a stub");
    Ok(())
}

#[tokio::test]
async fn test_steering_mid_run_appends_a_user_message_before_the_next_call() -> anyhow::Result<()>
{
    let Some(bytes) = agent_bytes() else {
        return Ok(());
    };
    let model = ScriptedModel::new(vec![call_turn("c0", "ls", r#"{"path":"/work"}"#), text_turn("ok")]);
    let host = host_with(model.clone())?;
    let dir = tempfile::tempdir()?;

    let handle = host.run_agent(
        &bytes,
        workspace_in(dir.path()),
        request("look around", 100_000, None),
    );
    handle.steer("prefer the README");
    let outcome = handle.join().await?;

    assert_eq!(outcome.status, Status::Completed);
    let requests = model.requests();
    let steered = requests
        .iter()
        .any(|r| r.messages.iter().any(|m| m.content.contains("prefer the README")));
    assert!(steered, "the steer reaches the model before the next call");
    Ok(())
}

#[tokio::test]
async fn test_cancel_stops_the_run_with_the_canceled_status() -> anyhow::Result<()> {
    let Some(bytes) = agent_bytes() else {
        return Ok(());
    };
    let model = ScriptedModel::new(vec![
        call_turn("c0", "ls", r#"{"path":"/work"}"#),
        text_turn("should not finish"),
    ]);
    let host = host_with(model.clone())?;
    let dir = tempfile::tempdir()?;

    let handle = host.run_agent(
        &bytes,
        workspace_in(dir.path()),
        request("look around", 100_000, None),
    );
    handle.cancel("enough");
    let outcome = handle.join().await?;

    assert_eq!(outcome.status, Status::Canceled);
    Ok(())
}

#[tokio::test]
async fn test_an_approved_ask_runs_the_tool() -> anyhow::Result<()> {
    let Some(bytes) = agent_bytes() else {
        return Ok(());
    };
    let model = ScriptedModel::new(vec![call_turn("c0", "ls", r#"{"path":"/work"}"#), text_turn("ok")]);
    let host = host_with(model.clone())?;
    let dir = tempfile::tempdir()?;
    let handle = host_asking(model.clone(), "c0")?.run_agent(
        &bytes,
        workspace_in(dir.path()),
        request("list", 100_000, None),
    );
    handle.approve("c0", true);
    let outcome = handle.join().await?;

    assert_eq!(outcome.status, Status::Completed);
    Ok(())
}

#[tokio::test]
async fn test_a_denied_ask_returns_the_refusal_to_the_model() -> anyhow::Result<()> {
    let Some(bytes) = agent_bytes() else {
        return Ok(());
    };
    let model = ScriptedModel::new(vec![call_turn("c0", "ls", r#"{"path":"/work"}"#), text_turn("ok")]);
    let host = host_with(model.clone())?;
    let dir = tempfile::tempdir()?;
    let handle = host_asking(model.clone(), "c0")?.run_agent(
        &bytes,
        workspace_in(dir.path()),
        request("list", 100_000, None),
    );
    handle.approve("c0", false);
    let outcome = handle.join().await?;

    assert_eq!(outcome.status, Status::Completed, "a denial does not end the run");
    let requests = model.requests();
    let refused = requests
        .last()
        .expect("the model is called after the denial")
        .messages
        .iter()
        .any(|m| m.content.contains("approval denied"));
    assert!(refused, "the model sees the denial as the tool result");
    Ok(())
}

#[tokio::test]
async fn test_skills_are_listed_in_the_system_prompt() -> anyhow::Result<()> {
    let Some(bytes) = agent_bytes() else {
        return Ok(());
    };
    let model = ScriptedModel::new(vec![text_turn("ok")]);
    let host = host_with(model.clone())?;
    let dir = tempfile::tempdir()?;
    let skills = tempfile::tempdir()?;
    let skill_dir = skills.path().join("pdf-tools");
    std::fs::create_dir_all(&skill_dir)?;
    std::fs::write(
        skill_dir.join("SKILL.md"),
        "---\nname: pdf-tools\ndescription: Extract text from PDFs.\n---\n# Body\n",
    )?;

    let outcome = host
        .run_agent(
            &bytes,
            workspace_in(dir.path()).with_skills_dir(Some(skills.path().to_path_buf())),
            request("task", 100_000, None),
        )
        .join()
        .await?;

    assert_eq!(outcome.status, Status::Completed);
    let system = &model.requests()[0].messages[0].content;
    assert!(
        system.contains("- pdf-tools: Extract text from PDFs."),
        "the skill is listed one line each in the system prompt: {system}"
    );
    Ok(())
}
