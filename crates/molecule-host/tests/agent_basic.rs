//! End-to-end runs of the stock `molecule-agent` component through the host.
//!
//! These skip when the components are not built. Set
//! `MOLECULE_REQUIRE_COMPONENTS=1` to make a missing component a failure.
//! Build them with `bash commands/coreutils/build.sh` and
//! `bash agents/molecule-agent/build.sh`.

use molecule_host::bindings::molecule::agent::types::Event;
use molecule_host::hooks::{
    ActionSpace, AgentConfig, AgentLimits, HostConfig, ModelDelta, RunRequest, Status, ToolCall,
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

fn request(input: &str, action_space: ActionSpace) -> RunRequest {
    request_with_schema(input, action_space, None)
}

fn request_with_schema(
    input: &str,
    action_space: ActionSpace,
    answer_schema: Option<&str>,
) -> RunRequest {
    RunRequest {
        input: input.to_string(),
        config: AgentConfig {
            system_prompt: "You are a careful coding agent.".to_string(),
            action_space,
            shell_enabled: true,
            limits: AgentLimits {
                max_turns: 12,
                // The deadline also covers component compilation, and CI runs tests in parallel (job 34006).
                deadline_ms: 600_000,
                context_window: 100_000,
                spawn_depth_remaining: 0,
                spawn_max_concurrency: 0,
                child_max_turns: None,
            },
            answer_schema: answer_schema.map(str::to_string),
            plan: false,
            reasoning_effort: None,
            cache_key: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        },
        session: None,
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

fn call_turn(name: &str, args_json: &str) -> ScriptedTurn {
    ScriptedTurn {
        deltas: Vec::new(),
        tool_calls: vec![ToolCall {
            id: format!("id-{name}"),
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

#[tokio::test]
async fn test_agent_completes_with_scripted_final_answer() -> anyhow::Result<()> {
    let Some(bytes) = agent_bytes() else {
        return Ok(());
    };
    let model = ScriptedModel::new(vec![text_turn("all done")]);
    let host = host_with(model.clone())?;
    let dir = tempfile::tempdir()?;

    let handle = host.run_agent(
        &bytes,
        workspace_in(dir.path()),
        request("say done", ActionSpace::Tools),
    );
    let outcome = handle.join().await?;

    assert_eq!(outcome.status, Status::Completed);
    assert_eq!(outcome.answer, "all done");
    assert_eq!(
        model.requests().len(),
        1,
        "one model call for one final turn"
    );
    Ok(())
}

#[tokio::test]
async fn test_unknown_tool_is_an_observation_and_the_run_recovers() -> anyhow::Result<()> {
    let Some(bytes) = agent_bytes() else {
        return Ok(());
    };
    let model = ScriptedModel::new(vec![call_turn("run_tests", "{}"), text_turn("recovered")]);
    let host = host_with(model.clone())?;
    let dir = tempfile::tempdir()?;

    let outcome = host
        .run_agent(
            &bytes,
            workspace_in(dir.path()),
            request("run the tests", ActionSpace::Tools),
        )
        .join()
        .await?;

    assert_eq!(outcome.status, Status::Completed);
    assert_eq!(outcome.answer, "recovered");
    let requests = model.requests();
    let second = requests
        .get(1)
        .expect("a second model call after the unknown tool");
    let observation = second
        .messages
        .iter()
        .find(|m| m.tool_call_id.as_deref() == Some("id-run_tests"))
        .expect("an observation for the unknown tool call");
    assert!(
        observation.content.contains("unknown tool `run_tests`"),
        "observation should name the unknown tool, got: {}",
        observation.content
    );
    Ok(())
}

#[tokio::test]
async fn test_repeated_failing_call_ends_the_run_stuck() -> anyhow::Result<()> {
    let Some(bytes) = agent_bytes() else {
        return Ok(());
    };
    let failing = r#"{"command":"false"}"#;
    let turns = (0..10).map(|_| call_turn("bash", failing)).collect();
    let model = ScriptedModel::new(turns);
    let host = host_with(model.clone())?;
    let dir = tempfile::tempdir()?;
    let mut req = request("keep failing", ActionSpace::Tools);
    req.config.max_identical_failures = Some(8);

    let outcome = host
        .run_agent(&bytes, workspace_in(dir.path()), req)
        .join()
        .await?;

    assert_eq!(outcome.status, Status::Stuck);
    let requests = model.requests();
    assert!(
        requests.len() < 10,
        "stuck detection should stop the run before the scripted turns are exhausted"
    );
    let observation = requests[1]
        .messages
        .iter()
        .find(|m| m.tool_call_id.as_deref() == Some("id-bash"))
        .expect("an observation for the failing bash call");
    assert!(
        observation.content.starts_with("exit code 1"),
        "bash must run `false` and report its exit code, got: {}",
        observation.content
    );
    Ok(())
}

#[tokio::test]
async fn test_structured_answer_mismatch_gets_a_retry_then_completes() -> anyhow::Result<()> {
    let Some(bytes) = agent_bytes() else {
        return Ok(());
    };
    let schema = r#"{"type":"object","required":["ok"]}"#;
    let model = ScriptedModel::new(vec![text_turn("not json"), text_turn(r#"{"ok":true}"#)]);
    let host = host_with(model.clone())?;
    let dir = tempfile::tempdir()?;

    let outcome = host
        .run_agent(
            &bytes,
            workspace_in(dir.path()),
            request_with_schema("answer as json", ActionSpace::Tools, Some(schema)),
        )
        .join()
        .await?;

    assert_eq!(outcome.status, Status::Completed);
    assert_eq!(outcome.answer, r#"{"ok":true}"#);
    let requests = model.requests();
    assert_eq!(requests.len(), 2, "one retry after the mismatched answer");
    let retry = requests[1]
        .messages
        .last()
        .expect("the retry request carries the schema message");
    assert!(
        retry
            .content
            .contains("did not match the required JSON schema"),
        "retry should name the schema mismatch, got: {}",
        retry.content
    );
    Ok(())
}

#[tokio::test]
async fn test_unknown_command_exits_127_as_an_observation() -> anyhow::Result<()> {
    let Some(bytes) = agent_bytes() else {
        return Ok(());
    };
    let model = ScriptedModel::new(vec![
        call_turn("bash", r#"{"command":"definitely_not_a_command_xyz"}"#),
        text_turn("saw it"),
    ]);
    let host = host_with(model.clone())?;
    let dir = tempfile::tempdir()?;

    let outcome = host
        .run_agent(
            &bytes,
            workspace_in(dir.path()),
            request("run it", ActionSpace::Tools),
        )
        .join()
        .await?;

    assert_eq!(outcome.status, Status::Completed);
    let requests = model.requests();
    let observation = requests[1]
        .messages
        .iter()
        .find(|m| m.tool_call_id.as_deref() == Some("id-bash"))
        .expect("an observation for the bash call");
    assert!(
        observation.content.contains("exit code 127"),
        "unknown command should exit 127, got: {}",
        observation.content
    );
    assert!(
        observation
            .content
            .contains("definitely_not_a_command_xyz: command not found"),
        "got: {}",
        observation.content
    );
    Ok(())
}

#[tokio::test]
async fn test_deltas_stream_and_are_delivered_before_the_run_finishes() -> anyhow::Result<()> {
    let Some(bytes) = agent_bytes() else {
        return Ok(());
    };
    let streamed = ScriptedTurn {
        deltas: vec![ModelDelta {
            block: 0,
            kind: molecule_host::bindings::molecule::model::chat::DeltaKind::Text,
            text: "streamed".into(),
        }],
        tool_calls: Vec::new(),
        text: "streamed".into(),
        usage: molecule_host::hooks::Usage {
            input_tokens: 0,
            output_tokens: 0,
            cached_input_tokens: None,
        },
    };
    let model = ScriptedModel::new(vec![streamed]);
    let host = host_with(model.clone())?;
    let dir = tempfile::tempdir()?;

    let handle = host.run_agent(
        &bytes,
        workspace_in(dir.path()),
        request("stream", ActionSpace::Tools),
    );
    let mut events = handle.events();
    let first_delta = loop {
        match events.next().await.map(|tagged| tagged.event) {
            Some(Event::Delta(d)) => break d,
            Some(_) => continue,
            None => anyhow::bail!("the event stream ended before any delta arrived"),
        }
    };
    assert_eq!(first_delta.text, "streamed");
    let outcome = handle.join().await?;
    assert_eq!(outcome.status, Status::Completed);
    Ok(())
}

#[tokio::test]
async fn test_concurrent_runs_do_not_see_each_others_files() -> anyhow::Result<()> {
    let Some(bytes) = agent_bytes() else {
        return Ok(());
    };
    let model_a = ScriptedModel::new(vec![
        call_turn(
            "bash",
            r#"{"command":"echo run-a > mine.txt && cat /work/mine.txt"}"#,
        ),
        text_turn("a done"),
    ]);
    let model_b = ScriptedModel::new(vec![
        call_turn("bash", r#"{"command":"cat /work/mine.txt || echo absent"}"#),
        text_turn("b done"),
    ]);
    let host_a = host_with(model_a.clone())?;
    let host_b = host_with(model_b.clone())?;
    let dir_a = tempfile::tempdir()?;
    let dir_b = tempfile::tempdir()?;

    let handle_a = host_a.run_agent(
        &bytes,
        workspace_in(dir_a.path()),
        request("a", ActionSpace::Tools),
    );
    let handle_b = host_b.run_agent(
        &bytes,
        workspace_in(dir_b.path()),
        request("b", ActionSpace::Tools),
    );
    let (out_a, out_b) = tokio::join!(handle_a.join(), handle_b.join());

    assert_eq!(out_a?.status, Status::Completed);
    assert_eq!(out_b?.status, Status::Completed);
    let own = model_a.requests()[1]
        .messages
        .iter()
        .find(|m| m.tool_call_id.as_deref() == Some("id-bash"))
        .expect("run a observed its bash call")
        .content
        .clone();
    assert!(
        own.contains("run-a"),
        "run a must read back its own file, got: {own}"
    );
    let observation = model_b.requests()[1]
        .messages
        .iter()
        .find(|m| m.tool_call_id.as_deref() == Some("id-bash"))
        .expect("run b observed its bash call")
        .content
        .clone();
    assert!(
        observation.contains("absent") && !observation.contains("run-a"),
        "run b must not see run a's file, got: {observation}"
    );
    Ok(())
}

fn advertised_tool_names(model: &ScriptedModel) -> Vec<String> {
    model.requests()[0]
        .tools
        .iter()
        .map(|t| t.name.clone())
        .collect()
}

#[tokio::test]
async fn test_update_plan_is_advertised_only_when_plan_is_enabled() -> anyhow::Result<()> {
    let Some(bytes) = agent_bytes() else {
        return Ok(());
    };
    let planned = ScriptedModel::new(vec![text_turn("done")]);
    let host = host_with(planned.clone())?;
    let dir = tempfile::tempdir()?;
    let mut req = request("plan", ActionSpace::Tools);
    req.config.plan = true;
    host.run_agent(&bytes, workspace_in(dir.path()), req)
        .join()
        .await?;
    let names = advertised_tool_names(&planned);
    assert!(
        names.iter().any(|n| n == "update_plan"),
        "plan enabled must advertise update_plan, got: {names:?}"
    );
    let plan_tool = planned.requests()[0]
        .tools
        .iter()
        .find(|t| t.name == "update_plan")
        .expect("update_plan spec")
        .parameters_json
        .clone();
    assert!(
        plan_tool.contains("\"plan\""),
        "update_plan must advertise its plan argument, got: {plan_tool}"
    );

    let unplanned = ScriptedModel::new(vec![text_turn("done")]);
    let host = host_with(unplanned.clone())?;
    let dir = tempfile::tempdir()?;
    host.run_agent(
        &bytes,
        workspace_in(dir.path()),
        request("no plan", ActionSpace::Tools),
    )
    .join()
    .await?;
    let names = advertised_tool_names(&unplanned);
    assert!(
        !names.iter().any(|n| n == "update_plan"),
        "plan disabled must not advertise update_plan, got: {names:?}"
    );
    Ok(())
}

#[tokio::test]
async fn test_bash_space_with_plan_emits_plan_and_runs_shell() -> anyhow::Result<()> {
    let Some(bytes) = agent_bytes() else {
        return Ok(());
    };
    let model = ScriptedModel::new(vec![
        call_turn("update_plan", r#"{"plan":"1. list files"}"#),
        call_turn("bash", r#"{"command":"echo wired"}"#),
        text_turn("done"),
    ]);
    let host = host_with(model.clone())?;
    let dir = tempfile::tempdir()?;
    let mut req = request("plan then run", ActionSpace::Bash);
    req.config.plan = true;

    let handle = host.run_agent(&bytes, workspace_in(dir.path()), req);
    let mut events = handle.events();
    let mut saw_plan = false;
    while let Some(event) = events.next().await.map(|tagged| tagged.event) {
        if matches!(&event, Event::Plan(p) if p == "1. list files") {
            saw_plan = true;
        }
    }
    let outcome = handle.join().await?;
    assert_eq!(outcome.status, Status::Completed);
    assert!(saw_plan, "update_plan must emit a plan event end to end");

    let observation = model.requests()[2]
        .messages
        .iter()
        .find(|m| m.tool_call_id.as_deref() == Some("id-bash"))
        .expect("the shell call produced an observation")
        .content
        .clone();
    assert!(
        observation.contains("wired"),
        "bash must run in the bash-only space, got: {observation}"
    );
    Ok(())
}

#[tokio::test]
async fn test_bash_space_read_file_runs_through_the_shell_reader() -> anyhow::Result<()> {
    let Some(bytes) = agent_bytes() else {
        return Ok(());
    };
    let model = ScriptedModel::new(vec![
        call_turn("read_file", r#"{"path":"note.txt"}"#),
        text_turn("read"),
    ]);
    let host = host_with(model.clone())?;
    let dir = tempfile::tempdir()?;
    std::fs::write(dir.path().join("note.txt"), "hello from note\n")?;

    let outcome = host
        .run_agent(
            &bytes,
            workspace_in(dir.path()),
            request("read the note", ActionSpace::Bash),
        )
        .join()
        .await?;

    assert_eq!(outcome.status, Status::Completed);
    let observation = model.requests()[1]
        .messages
        .iter()
        .find(|m| m.tool_call_id.as_deref() == Some("id-read_file"))
        .expect("an observation for the read_file call")
        .content
        .clone();
    assert!(
        observation == "hello from note\n"
            || observation.starts_with("hello from note\n\n\n[elapsed:"),
        "unexpected observation: {observation:?}"
    );
    Ok(())
}

#[tokio::test]
async fn test_repo_fix_edits_the_source_and_the_test_passes() -> anyhow::Result<()> {
    let Some(bytes) = agent_bytes() else {
        return Ok(());
    };
    let dir = tempfile::tempdir()?;
    std::fs::write(dir.path().join("src.sh"), "greet() {\n  echo hello\n}\n")?;
    std::fs::write(
        dir.path().join("test.sh"),
        "source ./src.sh\n[ \"$(greet)\" = \"hello world\" ] && echo PASS || echo FAIL\n",
    )?;
    let model = ScriptedModel::new(vec![
        call_turn("read_file", r#"{"path":"test.sh"}"#),
        call_turn("read_file", r#"{"path":"src.sh"}"#),
        call_turn(
            "edit_file",
            r#"{"path":"src.sh","old":"echo hello","new":"echo hello world"}"#,
        ),
        call_turn("bash", r#"{"command":"source ./test.sh"}"#),
        text_turn("fixed"),
    ]);
    let host = host_with(model.clone())?;

    let outcome = host
        .run_agent(
            &bytes,
            workspace_in(dir.path()),
            request("fix the greeting", ActionSpace::Tools),
        )
        .join()
        .await?;

    assert_eq!(outcome.status, Status::Completed);
    assert_eq!(outcome.answer, "fixed");
    let src = std::fs::read_to_string(dir.path().join("src.sh"))?;
    assert!(
        src.contains("echo hello world"),
        "src.sh was not edited: {src}"
    );
    let requests = model.requests();
    let test_run = requests[4]
        .messages
        .iter()
        .find(|m| m.tool_call_id.as_deref() == Some("id-bash"))
        .expect("an observation for the test run");
    assert!(
        test_run.content.contains("PASS"),
        "the test must pass after the edit, got: {}",
        test_run.content
    );
    Ok(())
}

#[tokio::test]
async fn test_bash_redirects_to_device_files_work_in_the_guest() -> anyhow::Result<()> {
    let Some(bytes) = agent_bytes() else {
        return Ok(());
    };
    let model = ScriptedModel::new(vec![
        call_turn(
            "bash",
            r#"{"command":"ls /missing 2>/dev/null; echo hidden > /dev/null; cat < /dev/null; echo done"}"#,
        ),
        call_turn("bash", r#"{"command":"echo to-stderr > /dev/stderr"}"#),
        text_turn("saw it"),
    ]);
    let host = host_with(model.clone())?;
    let dir = tempfile::tempdir()?;

    let outcome = host
        .run_agent(
            &bytes,
            workspace_in(dir.path()),
            request("run it", ActionSpace::Tools),
        )
        .join()
        .await?;

    assert_eq!(outcome.status, Status::Completed);
    let requests = model.requests();
    let observation = |turn: usize| {
        requests[turn]
            .messages
            .iter()
            .rev()
            .find(|m| m.tool_call_id.as_deref() == Some("id-bash"))
            .expect("an observation for the bash call")
            .content
            .clone()
    };
    let null = observation(1);
    assert!(null.contains("done"), "got: {null}");
    assert!(!null.contains("hidden"), "got: {null}");
    assert!(!null.contains("failed to redirect"), "got: {null}");
    assert!(!null.contains("No such file"), "got: {null}");
    let stderr = observation(2);
    assert!(stderr.contains("to-stderr"), "got: {stderr}");
    assert!(!stderr.contains("failed to redirect"), "got: {stderr}");
    Ok(())
}

#[tokio::test]
async fn test_bash_process_id_expands_instead_of_aborting_the_agent() -> anyhow::Result<()> {
    let Some(bytes) = agent_bytes() else {
        return Ok(());
    };
    let model = ScriptedModel::new(vec![
        call_turn("bash", r#"{"command":"echo \"pid=$$ again=$$\""}"#),
        text_turn("saw it"),
    ]);
    let host = host_with(model.clone())?;
    let dir = tempfile::tempdir()?;

    let outcome = host
        .run_agent(
            &bytes,
            workspace_in(dir.path()),
            request("run it", ActionSpace::Tools),
        )
        .join()
        .await?;

    assert_eq!(outcome.status, Status::Completed);
    let requests = model.requests();
    let observation = &requests[1]
        .messages
        .iter()
        .rev()
        .find(|m| m.tool_call_id.as_deref() == Some("id-bash"))
        .expect("an observation for the bash call")
        .content;
    let line = observation
        .lines()
        .find(|line| line.starts_with("pid="))
        .unwrap_or_else(|| panic!("no pid line in: {observation}"));
    let (pid, again) = line
        .trim_start_matches("pid=")
        .split_once(" again=")
        .expect("both expansions");
    assert!(pid.parse::<u32>().is_ok_and(|pid| pid > 0), "got: {line}");
    assert_eq!(pid, again, "$$ is fixed for the shell");
    Ok(())
}

#[tokio::test]
async fn test_bash_keeps_the_output_of_every_command_in_a_script() -> anyhow::Result<()> {
    let Some(bytes) = agent_bytes() else {
        return Ok(());
    };
    let model = ScriptedModel::new(vec![
        call_turn(
            "bash",
            r#"{"command":"echo first; echo second-line; echo oops >&2; echo third"}"#,
        ),
        text_turn("saw it"),
    ]);
    let host = host_with(model.clone())?;
    let dir = tempfile::tempdir()?;

    let outcome = host
        .run_agent(
            &bytes,
            workspace_in(dir.path()),
            request("run it", ActionSpace::Tools),
        )
        .join()
        .await?;

    assert_eq!(outcome.status, Status::Completed);
    let requests = model.requests();
    let observation = &requests[1]
        .messages
        .iter()
        .rev()
        .find(|m| m.tool_call_id.as_deref() == Some("id-bash"))
        .expect("an observation for the bash call")
        .content;
    assert!(
        observation.contains("first\nsecond-line\nthird\n"),
        "got: {observation}"
    );
    assert!(observation.contains("oops"), "got: {observation}");
    Ok(())
}

#[tokio::test]
async fn test_agent_file_tools_access_preopened_extra_mounts_with_wasi_perms() -> anyhow::Result<()>
{
    let Some(bytes) = agent_bytes() else {
        return Ok(());
    };
    let work = tempfile::tempdir()?;
    let memory = tempfile::tempdir()?;
    let mnt_books = tempfile::tempdir()?;
    let data = tempfile::tempdir()?;
    std::fs::write(work.path().join("hello.txt"), "work-content")?;
    std::fs::write(memory.path().join("plans-2027.md"), "phase one\n")?;
    std::fs::write(mnt_books.path().join("book.txt"), "readonly-book")?;
    std::fs::write(data.path().join("ref.txt"), "readonly-data")?;

    let ws = Workspace::new(work.path().to_path_buf(), WorkspaceMode::ReadWrite)
        .with_workspace_alias(true)
        .with_mount(molecule_host::workspace::ExtraMount::new(
            "/memory/personal-shdrch",
            memory.path().to_path_buf(),
            WorkspaceMode::ReadWrite,
        )?)
        .with_mount(molecule_host::workspace::ExtraMount::new(
            "/mnt/annas",
            mnt_books.path().to_path_buf(),
            WorkspaceMode::ReadOnly,
        )?)
        .with_mount(molecule_host::workspace::ExtraMount::new(
            "/data",
            data.path().to_path_buf(),
            WorkspaceMode::ReadOnly,
        )?);

    let turn_call = |id: &str, name: &str, args_json: &str| ScriptedTurn {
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
    };

    let model = ScriptedModel::new(vec![
        turn_call(
            "read-mem",
            "read_file",
            r#"{"path":"/memory/personal-shdrch/plans-2027.md"}"#,
        ),
        turn_call(
            "edit-mem",
            "edit_file",
            r#"{"path":"/memory/personal-shdrch/plans-2027.md","old":"phase one","new":"phase two"}"#,
        ),
        turn_call(
            "write-mem-nested",
            "write_file",
            r#"{"path":"/memory/personal-shdrch/journal/2026-11-30.md","content":"entry"}"#,
        ),
        turn_call(
            "grep-mem",
            "grep",
            r#"{"pattern":"phase two","path":"/memory/personal-shdrch"}"#,
        ),
        turn_call("read-mnt", "read_file", r#"{"path":"/mnt/annas/book.txt"}"#),
        turn_call(
            "write-mnt-ro",
            "write_file",
            r#"{"path":"/mnt/annas/blocked.txt","content":"nope"}"#,
        ),
        turn_call("read-data", "read_file", r#"{"path":"/data/ref.txt"}"#),
        turn_call(
            "write-data-ro",
            "write_file",
            r#"{"path":"/data/blocked.txt","content":"nope"}"#,
        ),
        turn_call(
            "read-alias",
            "read_file",
            r#"{"path":"/workspace/hello.txt"}"#,
        ),
        turn_call(
            "read-escape",
            "read_file",
            r#"{"path":"/memory/personal-shdrch/../other/secret.md"}"#,
        ),
        text_turn("done"),
    ]);
    let host = host_with(model.clone())?;

    let outcome = host
        .run_agent(&bytes, ws, request("exercise mounts", ActionSpace::Tools))
        .join()
        .await?;

    assert_eq!(outcome.status, Status::Completed);
    let requests = model.requests();
    let last_msgs = &requests.last().expect("final request").messages;
    let obs = |id: &str| -> &str {
        let raw = last_msgs
            .iter()
            .find(|m| m.tool_call_id.as_deref() == Some(id))
            .map(|m| m.content.as_str())
            .unwrap_or_else(|| panic!("missing observation for {id}"));
        raw.split_once("\n\n[elapsed:")
            .map_or(raw, |(head, _)| head)
    };

    assert_eq!(obs("read-mem"), "phase one\n");
    assert!(obs("edit-mem").contains("edited /memory/personal-shdrch/plans-2027.md"));
    assert!(obs("write-mem-nested").contains("wrote 5 bytes"));
    assert!(obs("grep-mem").contains("phase two"), "{}", obs("grep-mem"));
    assert_eq!(obs("read-mnt"), "readonly-book");
    assert!(
        obs("write-mnt-ro").contains("read-only"),
        "expected RO refusal, got: {}",
        obs("write-mnt-ro")
    );
    assert_eq!(obs("read-data"), "readonly-data");
    assert!(
        obs("write-data-ro").contains("read-only"),
        "expected RO refusal, got: {}",
        obs("write-data-ro")
    );
    assert_eq!(obs("read-alias"), "work-content");
    assert!(
        obs("read-escape").contains("outside the workspace"),
        "expected escape refusal, got: {}",
        obs("read-escape")
    );

    assert_eq!(
        std::fs::read_to_string(memory.path().join("plans-2027.md"))?,
        "phase two\n"
    );
    assert_eq!(
        std::fs::read_to_string(memory.path().join("journal/2026-11-30.md"))?,
        "entry"
    );
    assert!(!mnt_books.path().join("blocked.txt").exists());
    assert!(!data.path().join("blocked.txt").exists());
    Ok(())
}

#[tokio::test]
async fn test_agent_read_file_returns_multimodal_image_block_to_model() -> anyhow::Result<()> {
    let Some(bytes) = agent_bytes() else {
        return Ok(());
    };
    let work = tempfile::tempdir()?;
    std::fs::create_dir_all(work.path().join("inputs"))?;
    let jpeg = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00";
    std::fs::write(work.path().join("inputs/gem.jpg"), jpeg)?;
    std::fs::write(work.path().join("inputs/fake.jpg"), "<html>not jpeg</html>")?;

    let turn_call = |id: &str, path: &str| ScriptedTurn {
        deltas: Vec::new(),
        tool_calls: vec![ToolCall {
            id: id.to_string(),
            name: "read_file".to_string(),
            args_json: format!(r#"{{"path":"{path}"}}"#),
        }],
        text: String::new(),
        usage: molecule_host::hooks::Usage {
            input_tokens: 0,
            output_tokens: 0,
            cached_input_tokens: None,
        },
    };

    let model = ScriptedModel::new(vec![
        turn_call("read-gem", "inputs/gem.jpg"),
        turn_call("read-fake", "inputs/fake.jpg"),
        text_turn("saw the gem"),
    ]);
    let host = host_with(model.clone())?;

    let outcome = host
        .run_agent(
            &bytes,
            workspace_in(work.path()),
            request("inspect image", ActionSpace::Tools),
        )
        .join()
        .await?;

    assert_eq!(outcome.status, Status::Completed);
    let requests = model.requests();
    let final_msgs = &requests.last().expect("final request").messages;

    let gem_msg = final_msgs
        .iter()
        .find(|m| m.tool_call_id.as_deref() == Some("read-gem"))
        .expect("tool result message for gem.jpg");
    assert!(
        gem_msg.content.contains("image/jpeg"),
        "{}",
        gem_msg.content
    );
    assert!(
        gem_msg.blocks.iter().any(|b| matches!(
            b,
            molecule_host::hooks::ContentBlock::Image(img)
                if img.mime_type == "image/jpeg" && !img.data_base64.is_empty()
        )),
        "expected Image block for gem.jpg, got: {:?}",
        gem_msg.blocks
    );

    let fake_msg = final_msgs
        .iter()
        .find(|m| m.tool_call_id.as_deref() == Some("read-fake"))
        .expect("tool result message for fake.jpg");
    assert!(
        fake_msg
            .content
            .contains("not a valid PNG, JPEG, GIF, or WebP image"),
        "{}",
        fake_msg.content
    );
    assert!(
        fake_msg.blocks.is_empty(),
        "mislabeled image must not attach blocks: {:?}",
        fake_msg.blocks
    );
    Ok(())
}

#[tokio::test]
async fn test_agent_externalizes_and_downscales_large_images_across_turns() -> anyhow::Result<()> {
    let Some(bytes) = agent_bytes() else {
        return Ok(());
    };
    let work = tempfile::tempdir()?;
    std::fs::create_dir_all(work.path().join("inputs"))?;

    // Synthesize a 2400x1600 noisy PNG (~15 MiB) that requires downscale + WebP.
    let mut img = image::RgbaImage::new(2400, 1600);
    for y in 0..1600u32 {
        for x in 0..2400u32 {
            let v = x
                .wrapping_mul(2654435761)
                .wrapping_add(y.wrapping_mul(2246822519));
            img.put_pixel(
                x,
                y,
                image::Rgba([(v >> 16) as u8, (v >> 8) as u8, v as u8, 255]),
            );
        }
    }
    let mut png_bytes = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgba8(img).write_to(&mut png_bytes, image::ImageFormat::Png)?;
    let png_bytes = png_bytes.into_inner();
    assert!(png_bytes.len() > 1_000_000);
    std::fs::write(work.path().join("inputs/photo.png"), &png_bytes)?;

    // Turn 1: agent reads the large PNG and answers.
    let model1 = ScriptedModel::new(vec![
        ScriptedTurn {
            deltas: Vec::new(),
            tool_calls: vec![ToolCall {
                id: "read-photo".to_string(),
                name: "read_file".to_string(),
                args_json: r#"{"path":"inputs/photo.png"}"#.to_string(),
            }],
            text: String::new(),
            usage: molecule_host::hooks::Usage {
                input_tokens: 0,
                output_tokens: 0,
                cached_input_tokens: None,
            },
        },
        text_turn("looks like a colorful pattern"),
    ]);
    let host1 = host_with(model1.clone())?;
    let outcome1 = host1
        .run_agent(
            &bytes,
            workspace_in(work.path()),
            request("inspect photo", ActionSpace::Tools),
        )
        .join()
        .await?;
    assert_eq!(outcome1.status, Status::Completed);

    // Session state must store only the compact ImageRef, never raw base64.
    assert!(
        outcome1.session.len() < 4096,
        "expected compact session state without base64, got {} bytes",
        outcome1.session.len()
    );
    let session_text = String::from_utf8_lossy(&outcome1.session);
    assert!(
        session_text.contains("ImageRef"),
        "expected ImageRef in session state: {session_text}"
    );

    // Exactly one normalized blob exists under .molecule/blobs/.
    let blobs_dir = work.path().join(molecule_host::blobs::BLOB_DIR_REL);
    let blob_files: Vec<_> = std::fs::read_dir(&blobs_dir)?
        .filter_map(Result::ok)
        .collect();
    assert_eq!(blob_files.len(), 1, "expected 1 blob file");
    let blob_len = blob_files[0].metadata()?.len();
    assert!(
        blob_len < (png_bytes.len() as u64) / 2,
        "expected WebP blob to be much smaller than source PNG ({blob_len} vs {})",
        png_bytes.len()
    );

    // Model received a hydrated inline image/webp block on Turn 1.
    let reqs1 = model1.requests();
    let photo_msg1 = reqs1
        .last()
        .expect("final turn 1 request")
        .messages
        .iter()
        .find(|m| m.tool_call_id.as_deref() == Some("read-photo"))
        .expect("read-photo tool message");
    assert!(
        photo_msg1.blocks.iter().any(|b| matches!(
            b,
            molecule_host::hooks::ContentBlock::Image(img)
                if img.mime_type == "image/webp" && !img.data_base64.is_empty()
        )),
        "expected hydrated image/webp block on turn 1, got: {:?}",
        photo_msg1.blocks
    );

    // Turn 2: resume from compact session state — model still receives hydrated WebP!
    let model2 = ScriptedModel::new(vec![text_turn("still see the photo")]);
    let host2 = host_with(model2.clone())?;
    let mut req2 = request("follow up", ActionSpace::Tools);
    req2.session = Some(outcome1.session.clone());
    let outcome2 = host2
        .run_agent(&bytes, workspace_in(work.path()), req2)
        .join()
        .await?;
    assert_eq!(outcome2.status, Status::Completed);
    assert!(
        outcome2.session.len() < 4096,
        "turn 2 session must remain compact, got {} bytes",
        outcome2.session.len()
    );
    let reqs2 = model2.requests();
    let photo_msg2 = reqs2
        .first()
        .expect("turn 2 request")
        .messages
        .iter()
        .find(|m| m.tool_call_id.as_deref() == Some("read-photo"))
        .expect("read-photo tool message in turn 2");
    assert!(
        photo_msg2.blocks.iter().any(|b| matches!(
            b,
            molecule_host::hooks::ContentBlock::Image(img)
                if img.mime_type == "image/webp" && !img.data_base64.is_empty()
        )),
        "expected hydrated image/webp block on turn 2, got: {:?}",
        photo_msg2.blocks
    );
    Ok(())
}

#[tokio::test]
async fn shell_off_skill_activation_is_progressive() -> anyhow::Result<()> {
    let Some(bytes) = agent_bytes() else {
        return Ok(());
    };
    let work = tempfile::tempdir()?;
    let skills = tempfile::tempdir()?;
    let dir = skills.path().join("debug");
    std::fs::create_dir_all(dir.join("references"))?;
    std::fs::write(
        dir.join("SKILL.md"),
        "---\nname: debug\ndescription: >-\n  Diagnose failures\n  using evidence.\n---\nFirst reproduce the defect.",
    )?;
    std::fs::write(dir.join("references/example.md"), "private-fixture-content")?;
    let model = ScriptedModel::new(vec![
        call_turn("load_skill", r#"{"name":"debug"}"#),
        call_turn(
            "read_skill_file",
            r#"{"name":"debug","path":"references/example.md"}"#,
        ),
        text_turn("done"),
    ]);
    let mut req = request("debug", ActionSpace::Tools);
    req.config.shell_enabled = false;
    let ws = workspace_in(work.path()).with_skills_dir(Some(skills.path().to_owned()));
    host_with(model.clone())?
        .run_agent(&bytes, ws, req)
        .join()
        .await?;
    let reqs = model.requests();
    let seen = |i: usize, needle: &str| reqs[i].messages.iter().any(|m| m.content.contains(needle));
    assert!(seen(0, "Diagnose failures using evidence."));
    assert!(!seen(0, "First reproduce"));
    assert!(seen(1, "First reproduce"));
    assert!(!seen(1, "private-fixture-content"));
    assert!(seen(2, "private-fixture-content"));
    Ok(())
}

#[tokio::test]
async fn skill_router_uses_new_evidence_before_next_inference() -> anyhow::Result<()> {
    use molecule_host::routing::{Candidate, DecisionProvider, Mode, Scores, SkillRouter};
    struct Router;
    #[async_trait::async_trait]
    impl DecisionProvider for Router {
        fn model(&self) -> &str {
            "fixture"
        }
        async fn score(&self, context: &str, candidates: &[Candidate]) -> anyhow::Result<Scores> {
            assert!(!context.contains("private instructions"));
            let target = if context.contains("two writers") {
                "transactions"
            } else {
                "debug"
            };
            if target == "transactions" {
                assert_eq!(candidates.len(), 1);
            }
            Ok(Scores {
                probabilities: candidates
                    .iter()
                    .map(|s| if s.name == target { 0.99 } else { 0.0 })
                    .collect(),
                input_tokens: Some(12),
            })
        }
    }
    let Some(bytes) = agent_bytes() else {
        return Ok(());
    };
    let work = tempfile::tempdir()?;
    std::fs::write(work.path().join("log"), "two writers")?;
    let skills = tempfile::tempdir()?;
    for name in ["debug", "transactions"] {
        let dir = skills.path().join(name);
        std::fs::create_dir(&dir)?;
        std::fs::write(
            dir.join("SKILL.md"),
            format!(
                "---\nname: {name}\ndescription: {name} workflow\n---\n{name} private instructions"
            ),
        )?;
    }
    let model = ScriptedModel::new(vec![
        call_turn("read_file", r#"{"path":"log"}"#),
        text_turn("done"),
    ]);
    let host = host_with(model.clone())?;
    let config = host
        .config()
        .clone()
        .skill_router(SkillRouter::new(Arc::new(Router), Mode::Activate));
    let mut req = request("fix duplicate writes", ActionSpace::Tools);
    req.config.shell_enabled = false;
    let workspace = workspace_in(work.path()).with_skills_dir(Some(skills.path().to_owned()));
    Host::new(config)
        .run_agent(&bytes, workspace, req)
        .join()
        .await?;
    let requests = model.requests();
    assert_eq!(requests.len(), 2);
    let seen = |i: usize, needle: &str| {
        requests[i]
            .messages
            .iter()
            .filter(|m| m.content.contains(needle))
            .count()
    };
    assert_eq!(seen(0, "debug private instructions"), 1);
    assert_eq!(seen(0, "transactions private instructions"), 0);
    assert_eq!(seen(1, "debug private instructions"), 1);
    assert_eq!(seen(1, "transactions private instructions"), 1);
    Ok(())
}

/// The bash tool says what the sandbox has, and a missing command's error names
/// what to use instead.
#[tokio::test]
async fn test_bash_describes_the_sandbox_and_teaches_missing_commands() -> anyhow::Result<()> {
    let Some(bytes) = agent_bytes() else {
        return Ok(());
    };
    let model = ScriptedModel::new(vec![
        call_turn("bash", r#"{"command":"sed -n 1p f; find . -name f"}"#),
        text_turn("saw it"),
    ]);
    let host = host_with(model.clone())?;
    let dir = tempfile::tempdir()?;
    host.run_agent(
        &bytes,
        workspace_in(dir.path()),
        request("run it", ActionSpace::Tools),
    )
    .join()
    .await?;

    let requests = model.requests();
    let bash = requests[0]
        .tools
        .iter()
        .find(|t| t.name == "bash")
        .expect("bash spec");
    assert!(
        bash.description.contains("sandboxed WASI shell"),
        "{}",
        bash.description
    );
    assert!(
        bash.description.contains(" cat ") && !bash.description.contains(" sed "),
        "the command list comes from the registry: {}",
        bash.description
    );
    let observation = &requests[1]
        .messages
        .iter()
        .find(|m| m.tool_call_id.as_deref() == Some("id-bash"))
        .expect("an observation for the bash call")
        .content;
    assert!(
        observation.contains("sed: command not found\nhint:"),
        "got: {observation}"
    );
    assert!(
        observation.contains("find: command not found\nhint:"),
        "got: {observation}"
    );
    Ok(())
}
