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
            shell_enabled: true,
            limits: AgentLimits {
                max_turns: 20,
                // The deadline also covers component compilation, and CI runs tests in parallel.
                deadline_ms: 600_000,
                context_window,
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

/// A host whose model is `model` and whose embedder tools come from `tools`.
fn host_with_tools(
    model: ScriptedModel,
    tools: Arc<dyn molecule_host::hooks::ToolProvider>,
) -> anyhow::Result<Host> {
    let components = molecule_host::testing::components_dir()
        .ok_or_else(|| anyhow::anyhow!("components directory missing"))?;
    let registry = Registry::load(&components)?;
    let config = HostConfig::new(registry)
        .limits(Limits {
            epoch_deadline: Duration::from_secs(600),
            memory_bytes: 512 * 1024 * 1024,
        })
        .model_provider(Arc::new(model))
        .tool_provider(tools);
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
        usage: molecule_host::hooks::Usage {
            input_tokens: 0,
            output_tokens: 0,
            cached_input_tokens: None,
        },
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
        usage: molecule_host::hooks::Usage {
            input_tokens: 0,
            output_tokens: 0,
            cached_input_tokens: None,
        },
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
    assert!(
        texts.iter().any(|t| t.contains("first done")),
        "the resumed run sees the first answer it refers to: {texts:?}"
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

/// A `read_file` turn that reads the bulky file, so each turn adds about 4,000 bytes
/// of observation to the history.
fn read_bulk_turn(id: &str) -> ScriptedTurn {
    call_turn(id, "read_file", r#"{"path":"/work/bulk.txt"}"#)
}

/// A `write_file` turn whose arguments carry 4,100 bytes. Stubbing replaces
/// only tool outputs, so this bulk stays in the history and reaches the fold threshold.
fn write_bulk_args_turn(id: &str, path: &str) -> ScriptedTurn {
    let args = serde_json::json!({ "path": path, "content": "x".repeat(4_100) }).to_string();
    call_turn(id, "write_file", &args)
}

/// Writes the 4,000-byte file the compaction tests read.
fn write_bulk(dir: &std::path::Path) -> std::io::Result<()> {
    std::fs::write(dir.join("bulk.txt"), "x".repeat(4_000))
}

#[tokio::test]
async fn test_compaction_stubs_the_middle_at_seventy_percent() -> anyhow::Result<()> {
    let Some(bytes) = agent_bytes() else {
        return Ok(());
    };
    // Ten reads cross 70% with enough old observations to save 24,000 bytes.
    let model = ScriptedModel::new(
        (0..10)
            .map(|i| read_bulk_turn(&format!("c{i}")))
            .chain([text_turn("done")])
            .collect(),
    );
    let host = host_with(model.clone())?;
    let dir = tempfile::tempdir()?;
    write_bulk(dir.path())?;

    let outcome = host
        .run_agent(
            &bytes,
            workspace_in(dir.path()),
            request("read repeatedly", 15_000, None),
        )
        .join()
        .await?;

    assert_protocol_valid_requests(&model.requests());
    assert_eq!(outcome.status, Status::Completed);
    let last = model
        .requests()
        .last()
        .expect("the model was called")
        .messages
        .clone();
    assert!(
        last.iter()
            .any(|m| m.content.starts_with("[output elided to save context")),
        "past seventy percent, the middle reads reach the model as stubs"
    );
    assert!(
        last.iter().any(|m| m.content.starts_with("xxxx")),
        "the recent reads stay verbatim"
    );
    Ok(())
}

#[tokio::test]
async fn test_compaction_folds_the_middle_into_a_summary_at_eighty_five_percent()
-> anyhow::Result<()> {
    let Some(bytes) = agent_bytes() else {
        return Ok(());
    };
    // 85% of 12,500 tokens is 42,500 bytes (10,625 tokens). With the tool
    // schemas, elapsed/turn status line, and the repeat-call nudge after c4,
    // nine writes sit around 10,200 tokens and the tenth crosses the mark cleanly
    // (leaving headroom against minor tool-description edits). The on-prefix
    // compaction fast path summarizes each fold in a single request preserving
    // the cached system prompt + tool schemas with `ToolChoice::None`. Six more
    // writes cross the mark again for a second fold, followed by the final answer.
    let model = ScriptedModel::new(
        (0..10)
            .map(|i| write_bulk_args_turn(&format!("c{i}"), "out.txt"))
            .chain([text_turn("earlier: wrote out.txt repeatedly")])
            .chain((10..16).map(|i| write_bulk_args_turn(&format!("c{i}"), "out.txt")))
            .chain([text_turn("earlier: wrote out.txt repeatedly, again")])
            .chain([text_turn("done")])
            .collect(),
    );
    let host = host_with(model.clone())?;
    let dir = tempfile::tempdir()?;
    write_bulk(dir.path())?;

    let outcome = host
        .run_agent(
            &bytes,
            workspace_in(dir.path()),
            request("read repeatedly", 12_500, None),
        )
        .join()
        .await?;

    let requests = model.requests();
    assert_protocol_valid_requests(&requests);
    assert_eq!(outcome.status, Status::Completed);
    assert_eq!(outcome.answer, "done");
    let first_tools = &requests[0].tools;
    let compaction_reqs: Vec<_> = requests
        .iter()
        .filter(|r| matches!(r.tool_choice, molecule_host::hooks::ToolChoice::None))
        .collect();
    assert_eq!(
        compaction_reqs.len(),
        2,
        "expected two single-call on-prefix compaction folds"
    );
    for compact_req in &compaction_reqs {
        assert_eq!(
            compact_req.tools.len(),
            first_tools.len(),
            "on-prefix compaction must preserve tool prefix"
        );
        assert_eq!(
            compact_req.messages[0].content, requests[0].messages[0].content,
            "on-prefix compaction must preserve system prompt"
        );
    }
    let after_fold = requests
        .last()
        .expect("the model was called")
        .messages
        .clone();
    assert!(
        after_fold.iter().any(|m| m
            .content
            .contains("Summary of earlier work: earlier: wrote out.txt repeatedly, again")),
        "past eighty-five percent, the middle is replaced by the latest summary"
    );
    Ok(())
}

/// An embedder tool that announces its start and then blocks until released, so a
/// test can steer while a tool step is in flight.
struct BlockingProbe {
    started: Arc<tokio::sync::Notify>,
    release: Arc<tokio::sync::Notify>,
}

#[async_trait::async_trait]
impl molecule_host::hooks::ToolProvider for BlockingProbe {
    async fn list(&self) -> anyhow::Result<Vec<molecule_host::hooks::ToolSpec>> {
        Ok(vec![molecule_host::hooks::ToolSpec {
            name: "probe".to_string(),
            title: None,
            description: "Reports that it ran.".to_string(),
            parameters_json: r#"{"type":"object","properties":{}}"#.to_string(),
            output_schema_json: None,
            annotations_json: None,
        }])
    }

    async fn invoke(&self, _name: String, _args_json: String) -> anyhow::Result<String> {
        self.started.notify_one();
        self.release.notified().await;
        Ok("probe done".to_string())
    }
}

/// An embedder tool that counts `list` calls, so a test can pin how many times
/// the agent asks the host for the tool set.
struct CountingLister {
    lists: Arc<std::sync::atomic::AtomicUsize>,
}

#[async_trait::async_trait]
impl molecule_host::hooks::ToolProvider for CountingLister {
    async fn list(&self) -> anyhow::Result<Vec<molecule_host::hooks::ToolSpec>> {
        self.lists.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(vec![molecule_host::hooks::ToolSpec {
            name: "probe".to_string(),
            title: None,
            description: "Reports that it ran.".to_string(),
            parameters_json: r#"{"type":"object","properties":{}}"#.to_string(),
            output_schema_json: None,
            annotations_json: None,
        }])
    }

    async fn invoke(&self, _name: String, _args_json: String) -> anyhow::Result<String> {
        Ok("probe done".to_string())
    }
}

#[tokio::test]
async fn test_a_run_lists_the_embedder_tools_once_across_turns() -> anyhow::Result<()> {
    let Some(bytes) = agent_bytes() else {
        return Ok(());
    };
    let model = ScriptedModel::new(vec![
        call_turn("c0", "probe", "{}"),
        call_turn("c1", "probe", "{}"),
        text_turn("ok"),
    ]);
    let lists = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let host = host_with_tools(
        model.clone(),
        Arc::new(CountingLister {
            lists: lists.clone(),
        }),
    )?;
    let dir = tempfile::tempdir()?;

    let outcome = host
        .run_agent(
            &bytes,
            workspace_in(dir.path()),
            request("run the probe twice", 100_000, None),
        )
        .join()
        .await?;

    assert_eq!(outcome.status, Status::Completed);
    assert_eq!(
        lists.load(std::sync::atomic::Ordering::SeqCst),
        1,
        "the agent must call molecule:tools/call.list exactly once per run"
    );
    // The single listing feeds both consumers: the model is offered the tool,
    // and the loop accepts and runs it (a name missing from the embedder set
    // would be refused as unknown).
    let first = model
        .requests()
        .first()
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("the run made no model call"))?;
    assert!(
        first.tools.iter().any(|t| t.name == "probe"),
        "the embedder tool must be advertised to the model"
    );
    let results = model
        .requests()
        .last()
        .map(|r| {
            r.messages
                .iter()
                .filter(|m| m.content.contains("probe done"))
                .count()
        })
        .unwrap_or(0);
    assert_eq!(results, 2, "both probe calls must run and report back");
    Ok(())
}

#[tokio::test]
async fn test_steering_mid_run_appends_a_user_message_before_the_next_call() -> anyhow::Result<()> {
    let Some(bytes) = agent_bytes() else {
        return Ok(());
    };
    let model = ScriptedModel::new(vec![call_turn("c0", "probe", "{}"), text_turn("ok")]);
    let started = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    let provider = BlockingProbe {
        started: started.clone(),
        release: release.clone(),
    };
    let host = host_with_tools(model.clone(), Arc::new(provider))?;
    let dir = tempfile::tempdir()?;

    let handle = host.run_agent(
        &bytes,
        workspace_in(dir.path()),
        request("run the probe", 100_000, None),
    );
    started.notified().await;
    handle.steer("prefer the README");
    release.notify_one();
    let outcome = handle.join().await?;

    assert_eq!(outcome.status, Status::Completed);
    let second_call = model
        .requests()
        .get(1)
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("the run made no second model call"))?;
    assert!(
        second_call.messages.iter().any(|m| {
            matches!(m.role, molecule_host::hooks::Role::User)
                && m.content.contains("prefer the README")
        }),
        "the steer sent during a tool step must reach the next model call as a user message: {:?}",
        second_call.messages
    );
    Ok(())
}

#[tokio::test]
async fn test_cancel_stops_the_run_with_the_canceled_status() -> anyhow::Result<()> {
    let Some(bytes) = agent_bytes() else {
        return Ok(());
    };
    let model = ScriptedModel::new(vec![
        call_turn("c0", "read_file", r#"{"path":"/work/a.txt"}"#),
        text_turn("should not finish"),
    ]);
    let host = host_with(model.clone())?;
    let dir = tempfile::tempdir()?;
    std::fs::write(dir.path().join("a.txt"), "hello")?;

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
    let model = ScriptedModel::new(vec![
        call_turn("c0", "read_file", r#"{"path":"/work/a.txt"}"#),
        text_turn("ok"),
    ]);
    let dir = tempfile::tempdir()?;
    std::fs::write(dir.path().join("a.txt"), "hello")?;
    let handle = host_asking(model.clone(), "c0")?.run_agent(
        &bytes,
        workspace_in(dir.path()),
        request("read", 100_000, None),
    );
    handle.approve("c0", true);
    let outcome = handle.join().await?;

    assert_eq!(outcome.status, Status::Completed);
    let ran = model
        .requests()
        .iter()
        .any(|r| r.messages.iter().any(|m| m.content.contains("hello")));
    assert!(
        ran,
        "the approved read ran and its content reached the model"
    );
    Ok(())
}

#[tokio::test]
async fn test_a_denied_ask_returns_the_refusal_to_the_model() -> anyhow::Result<()> {
    let Some(bytes) = agent_bytes() else {
        return Ok(());
    };
    let model = ScriptedModel::new(vec![
        call_turn("c0", "read_file", r#"{"path":"/work/a.txt"}"#),
        text_turn("ok"),
    ]);
    let dir = tempfile::tempdir()?;
    std::fs::write(dir.path().join("a.txt"), "hello")?;
    let handle = host_asking(model.clone(), "c0")?.run_agent(
        &bytes,
        workspace_in(dir.path()),
        request("read", 100_000, None),
    );
    handle.approve("c0", false);
    let outcome = handle.join().await?;

    assert_eq!(
        outcome.status,
        Status::Completed,
        "a denial does not end the run"
    );
    let requests = model.requests();
    let refused = requests.iter().any(|r| {
        r.messages
            .iter()
            .any(|m| m.content.contains("approval denied"))
    });
    assert!(refused, "the model sees the denial as the tool result");
    let ran = requests
        .iter()
        .any(|r| r.messages.iter().any(|m| m.content.contains("hello")));
    assert!(
        !ran,
        "a denied read must not run, so its content never reaches the model"
    );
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
    let msgs = &model.requests()[0].messages;
    assert_eq!(msgs[0].role, molecule_host::hooks::Role::System);
    assert_eq!(msgs[0].content, "You are a careful coding agent.");
    assert_eq!(msgs[1].role, molecule_host::hooks::Role::System);
    assert!(
        msgs[1]
            .content
            .contains("- pdf-tools: Extract text from PDFs."),
        "the skill catalog is emitted as a distinct second System message: {:?}",
        msgs[1]
    );
    assert_protocol_valid_requests(&model.requests());
    Ok(())
}

/// Validates that every model request conforms to protocol:
/// - Tool messages only appear after an Assistant message that requested them with a matching tool_call_id.
/// - All tool calls in an Assistant message are answered before subsequent turns.
/// - No orphan tool results or unanswered tool calls across chunks or requests.
fn assert_protocol_valid_requests(requests: &[molecule_host::hooks::ChatRequest]) {
    for (req_idx, req) in requests.iter().enumerate() {
        let mut pending_tool_calls: std::collections::HashSet<String> =
            std::collections::HashSet::new();
        for (msg_idx, msg) in req.messages.iter().enumerate() {
            match msg.role {
                molecule_host::hooks::Role::System => {
                    assert!(
                        pending_tool_calls.is_empty(),
                        "request {req_idx} msg {msg_idx}: system message while tool calls pending: {pending_tool_calls:?}"
                    );
                }
                molecule_host::hooks::Role::User => {
                    assert!(
                        pending_tool_calls.is_empty(),
                        "request {req_idx} msg {msg_idx}: user message while tool calls pending: {pending_tool_calls:?}"
                    );
                }
                molecule_host::hooks::Role::Assistant => {
                    assert!(
                        pending_tool_calls.is_empty(),
                        "request {req_idx} msg {msg_idx}: assistant message while earlier tool calls pending: {pending_tool_calls:?}"
                    );
                    for call in &msg.tool_calls {
                        pending_tool_calls.insert(call.id.clone());
                    }
                }
                molecule_host::hooks::Role::Tool => {
                    let call_id = msg
                        .tool_call_id
                        .as_ref()
                        .expect("tool message must have tool_call_id");
                    assert!(
                        pending_tool_calls.remove(call_id),
                        "request {req_idx} msg {msg_idx}: orphan tool result for call_id {call_id}; pending: {pending_tool_calls:?}"
                    );
                }
            }
        }
        assert!(
            pending_tool_calls.is_empty(),
            "request {req_idx} ended with unanswered tool calls: {pending_tool_calls:?}"
        );
    }
}

#[tokio::test]
async fn test_large_system_prompt_triggers_compaction_with_compactable_history()
-> anyhow::Result<()> {
    let Some(bytes) = agent_bytes() else {
        return Ok(());
    };
    // Ten reads alone stay below 70%. The system prompt pushes them
    // into the stub band with enough old observations to clear the floor.
    let model = ScriptedModel::new(
        (0..10)
            .map(|i| read_bulk_turn(&format!("c{i}")))
            .chain([text_turn("done")])
            .collect(),
    );
    let host = host_with(model.clone())?;
    let dir = tempfile::tempdir()?;
    write_bulk(dir.path())?;

    let mut req = request("read repeatedly", 21_000, None);
    req.config.system_prompt = "x".repeat(20_000);

    let outcome = host
        .run_agent(&bytes, workspace_in(dir.path()), req)
        .join()
        .await?;

    assert_eq!(outcome.status, Status::Completed);
    assert_protocol_valid_requests(&model.requests());
    let last = model
        .requests()
        .last()
        .expect("the model was called")
        .messages
        .clone();
    assert!(
        last.iter()
            .any(|m| m.content.starts_with("[output elided to save context")),
        "with large system prompt, compaction stubs middle reads that would otherwise fit without overhead"
    );
    Ok(())
}

#[tokio::test]
async fn test_wrap_up_preserves_tools_with_tool_choice_none() -> anyhow::Result<()> {
    let Some(bytes) = agent_bytes() else {
        return Ok(());
    };
    let model = ScriptedModel::new(vec![
        call_turn("c0", "read_file", r#"{"path":"/work/a.txt"}"#),
        text_turn("partial wrap-up answer"),
    ]);
    let host = host_with(model.clone())?;
    let dir = tempfile::tempdir()?;
    std::fs::write(dir.path().join("a.txt"), "hello")?;

    let mut req = request("read and wrap up", 100_000, None);
    req.config.limits.max_turns = 1;

    let outcome = host
        .run_agent(&bytes, workspace_in(dir.path()), req)
        .join()
        .await?;

    assert_eq!(outcome.status, Status::MaxTurns);
    assert_eq!(outcome.answer, "partial wrap-up answer");
    let requests = model.requests();
    assert_eq!(requests.len(), 2, "expected 1 normal turn + 1 wrap-up turn");
    assert_eq!(
        requests[0].tool_choice,
        molecule_host::hooks::ToolChoice::Auto
    );
    assert_eq!(
        requests[1].tool_choice,
        molecule_host::hooks::ToolChoice::None
    );
    assert!(!requests[1].tools.is_empty());
    let names = |r: &molecule_host::hooks::ChatRequest| -> Vec<String> {
        r.tools.iter().map(|t| t.name.clone()).collect()
    };
    assert_eq!(
        names(&requests[1]),
        names(&requests[0]),
        "wrap_up must keep identical tool prefix to preserve prompt caching"
    );
    Ok(())
}

#[tokio::test]
async fn test_embedder_tools_are_sorted_deterministically_and_tool_errors_preserve_is_error()
-> anyhow::Result<()> {
    let Some(bytes) = agent_bytes() else {
        return Ok(());
    };

    struct UnorderedTools;
    #[async_trait::async_trait]
    impl molecule_host::hooks::ToolProvider for UnorderedTools {
        async fn list(&self) -> anyhow::Result<Vec<molecule_host::hooks::ToolSpec>> {
            let spec = |name: &str| molecule_host::hooks::ToolSpec {
                name: name.to_string(),
                title: None,
                description: format!("tool {name}"),
                parameters_json: r#"{"type":"object","properties":{}}"#.to_string(),
                output_schema_json: None,
                annotations_json: None,
            };
            Ok(vec![spec("zeta"), spec("alpha"), spec("mid")])
        }

        async fn invoke(&self, _name: String, _args_json: String) -> anyhow::Result<String> {
            Ok("ok".to_string())
        }
    }

    let model = ScriptedModel::new(vec![
        call_turn("err-call", "read_file", r#"{"path":"/work/missing.txt"}"#),
        call_turn("ok-call", "alpha", "{}"),
        text_turn("done"),
    ]);
    let host = host_with_tools(model.clone(), Arc::new(UnorderedTools))?;
    let dir = tempfile::tempdir()?;

    let outcome = host
        .run_agent(
            &bytes,
            workspace_in(dir.path()),
            request("check tools and error flag", 100_000, None),
        )
        .join()
        .await?;

    assert_eq!(outcome.status, Status::Completed);
    let requests = model.requests();
    let embedder_tail: Vec<&str> = requests[0]
        .tools
        .iter()
        .rev()
        .take(3)
        .map(|t| t.name.as_str())
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    assert_eq!(
        embedder_tail,
        vec!["alpha", "mid", "zeta"],
        "embedder tool specs must be deterministically sorted by name"
    );

    let last_msgs = &requests.last().unwrap().messages;
    let err_obs = last_msgs
        .iter()
        .find(|m| m.tool_call_id.as_deref() == Some("err-call"))
        .expect("missing err-call observation");
    assert!(
        err_obs.is_error,
        "failing tool observation must carry is_error=true across WIT"
    );
    let ok_obs = last_msgs
        .iter()
        .find(|m| m.tool_call_id.as_deref() == Some("ok-call"))
        .expect("missing ok-call observation");
    assert!(
        !ok_obs.is_error,
        "succeeding tool observation must carry is_error=false across WIT"
    );
    Ok(())
}

#[tokio::test]
async fn role_provider_receives_only_compaction_calls() -> anyhow::Result<()> {
    let Some(bytes) = agent_bytes() else {
        return Ok(());
    };
    let model = ScriptedModel::new(
        (0..10)
            .map(|i| write_bulk_args_turn(&format!("c{i}"), "out.txt"))
            .chain([text_turn("done")])
            .collect(),
    );
    let summaries = ScriptedModel::new(vec![text_turn("earlier: wrote out.txt")]);
    let host = Host::new(
        host_with(model.clone())?
            .config()
            .clone()
            .compaction_provider(Arc::new(summaries.clone())),
    );
    let dir = tempfile::tempdir()?;
    write_bulk(dir.path())?;
    let outcome = host
        .run_agent(
            &bytes,
            workspace_in(dir.path()),
            request("read repeatedly", 12_000, None),
        )
        .join()
        .await?;
    assert_eq!(outcome.answer, "done");
    assert_eq!(summaries.requests().len(), 1);
    assert_eq!(model.requests().len(), 11);
    assert!(
        model
            .requests()
            .last()
            .unwrap()
            .messages
            .iter()
            .any(|m| m.content.contains("earlier: wrote out.txt"))
    );
    Ok(())
}

#[tokio::test]
async fn compaction_output_limit_validates_partial_text_and_recovers_in_complete_batches()
-> anyhow::Result<()> {
    use molecule_host::hooks::{
        ChatRequest, ErrorKind, ModelCompletionStream, ModelFailure, ModelProvider,
    };
    use std::sync::Mutex;

    let Some(bytes) = agent_bytes() else {
        return Ok(());
    };
    struct Truncated(Mutex<Vec<String>>);
    #[async_trait::async_trait]
    impl ModelProvider for Truncated {
        async fn complete(
            &self,
            req: ChatRequest,
        ) -> anyhow::Result<Box<dyn ModelCompletionStream>> {
            let mut replies = self.0.lock().unwrap();
            let partial_text = replies.pop().expect("unexpected extra summary request");
            assert_eq!(req.max_tokens, Some(16_384));
            assert_eq!(req.reasoning_effort.as_deref(), Some("low"));
            assert_eq!(req.tools.is_empty(), req.cache_key.is_none());
            assert_protocol_valid_requests(&[req]);
            Err(ModelFailure {
                kind: ErrorKind::Truncated,
                message: "output_limit".into(),
                partial_text: Some(partial_text),
            }
            .into())
        }
    }

    for (prefix, retry) in [
        ("x".repeat(20_000), None),
        ("ok".into(), Some("useful retry summary")),
        ("".into(), Some("N/A")),
    ] {
        // Twelve middle messages. The third is inside a three-call batch.
        let mut first = read_bulk_turn("a");
        first.tool_calls.extend(read_bulk_turn("b").tool_calls);
        first.tool_calls.extend(read_bulk_turn("c").tool_calls);
        let mut recent = read_bulk_turn("recent");
        recent.text = "r".repeat(200_000);
        let mut last = read_bulk_turn("last");
        last.usage.input_tokens = 136_000;
        let model = ScriptedModel::new(
            std::iter::once(first)
                .chain((0..4).map(|i| read_bulk_turn(&format!("keep{i}"))))
                .chain([recent, last, text_turn("done")])
                .collect(),
        );
        let summaries = Arc::new(Truncated(Mutex::new(
            retry
                .into_iter()
                .map(str::to_owned)
                .chain([prefix])
                .collect(),
        )));
        let host = Host::new(
            host_with(model.clone())?
                .config()
                .clone()
                .compaction_provider(summaries.clone()),
        );
        let dir = tempfile::tempdir()?;
        write_bulk(dir.path())?;
        let mut req = request("keep the goal", 1_000_000, None);
        req.config.cache_key = Some("session".into());
        let outcome = host
            .run_agent(&bytes, workspace_in(dir.path()), req)
            .join()
            .await?;
        assert_eq!(outcome.status, Status::Completed);
        assert_eq!(outcome.answer, "done");
        assert!(summaries.0.lock().unwrap().is_empty());
        let requests = model.requests();
        assert_protocol_valid_requests(&requests);
        let messages = &requests.last().unwrap().messages;
        assert_eq!(messages[0].content, requests[0].messages[0].content);
        assert!(messages.iter().any(|m| m.content == "keep the goal"));
        let session: serde_json::Value = serde_json::from_slice(&outcome.session)?;
        let summary = session["state"]["summary"].as_str().unwrap();
        match retry {
            None => assert_eq!(summary, "x".repeat(16_384)),
            Some("N/A") => {
                assert!(summary.is_empty());
                assert_eq!(session["state"]["emergency_truncations"], 1);
                let ids: Vec<_> = messages
                    .iter()
                    .filter_map(|m| m.tool_call_id.as_deref())
                    .collect();
                assert_eq!(ids, ["keep0", "keep1", "keep2", "keep3", "recent", "last"]);
            }
            Some(valid) => assert_eq!(summary, valid),
        }
    }
    Ok(())
}
