//! Remote workspaces: the host's confinement, timeouts and output bounds
//! (`RemoteScope`), and end-to-end runs of the stock agent whose shell and
//! file tools act on a remote workspace when one is configured and on the
//! local `/work` when not.
//!
//! The end-to-end tests skip when the agent component is not built; set
//! `MOLECULE_REQUIRE_COMPONENTS=1` to make that a failure.

use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use molecule_host::bindings::molecule::agent::types::WorkspaceMode as WitWorkspaceMode;
use molecule_host::hooks::{
    ActionSpace, AgentConfig, AgentLimits, HostConfig, RemoteCallContext, RemoteExecOutput,
    RemoteExecRequest, RemoteFsError, RemoteGrepMatch, RemoteWorkspace, RemoteWorkspaceInfo,
    RunRequest, Status, ToolCall,
};
use molecule_host::limits::Limits;
use molecule_host::registry::Registry;
use molecule_host::remote::{REMOTE_MAX_OUTPUT_BYTES, RemoteScope};
use molecule_host::run::Host;
use molecule_host::testing::{
    LocalRemoteWorkspace, ScriptedModel, ScriptedTurn, require_component,
};
use molecule_host::workspace::{Workspace, WorkspaceMode};

fn ctx() -> RemoteCallContext {
    RemoteCallContext {
        tool_call_id: "call".into(),
        agent_path: "root".into(),
        job: None,
    }
}

fn far() -> Instant {
    Instant::now() + Duration::from_secs(600)
}

fn scope_over(dir: &Path) -> (Arc<LocalRemoteWorkspace>, RemoteScope) {
    let remote = Arc::new(LocalRemoteWorkspace::new(dir));
    let scope = RemoteScope::new(remote.clone(), Duration::from_secs(60));
    (remote, scope)
}

#[tokio::test]
async fn escaping_paths_never_reach_the_embedder() {
    let dir = tempfile::tempdir().unwrap();
    let (remote, scope) = scope_over(dir.path());
    for bad in ["../x", "/etc/passwd", "a/../../x", "a\\..\\x"] {
        assert!(scope.read_file(&ctx(), bad, 1024).await.is_err(), "{bad}");
        assert!(
            scope
                .write_file(&ctx(), bad, b"x".to_vec(), None)
                .await
                .is_err(),
            "{bad}"
        );
        assert!(scope.grep(&ctx(), "x", bad, 10).await.is_err(), "{bad}");
        assert!(
            scope
                .exec(&ctx(), "true".into(), bad, vec![], vec![], None, far())
                .await
                .is_err(),
            "{bad}"
        );
    }
    assert!(
        scope
            .child(WitWorkspaceMode::Shared, Some("../up"))
            .is_err()
    );
    assert!(scope.child(WitWorkspaceMode::Shared, Some("/abs")).is_err());
    assert!(remote.calls().is_empty(), "{:?}", remote.calls());
}

#[tokio::test]
async fn exec_is_killed_at_its_timeout() {
    let dir = tempfile::tempdir().unwrap();
    let (_, scope) = scope_over(dir.path());
    let started = Instant::now();
    let out = scope
        .exec(
            &ctx(),
            "sleep 5".into(),
            "",
            vec![],
            vec![],
            Some(200),
            far(),
        )
        .await
        .unwrap();
    assert!(out.timed_out);
    assert_eq!(out.exit_code, None);
    assert!(started.elapsed() < Duration::from_secs(3));
}

/// An embedder that ignores the timeout it is given.
struct Stalls;

#[async_trait::async_trait]
impl RemoteWorkspace for Stalls {
    async fn describe(&self) -> anyhow::Result<RemoteWorkspaceInfo> {
        Ok(RemoteWorkspaceInfo::default())
    }
    async fn exec(
        &self,
        _: &RemoteCallContext,
        _: RemoteExecRequest,
    ) -> anyhow::Result<RemoteExecOutput> {
        tokio::time::sleep(Duration::from_secs(60)).await;
        Ok(RemoteExecOutput::default())
    }
    async fn read_file(
        &self,
        _: &RemoteCallContext,
        _: &str,
        _: u64,
    ) -> Result<Vec<u8>, RemoteFsError> {
        Err(RemoteFsError::NotFound)
    }
    async fn write_file(
        &self,
        _: &RemoteCallContext,
        _: &str,
        _: Vec<u8>,
        _: Option<Vec<u8>>,
    ) -> Result<(), RemoteFsError> {
        Ok(())
    }
    async fn glob(&self, _: &RemoteCallContext, _: &str) -> anyhow::Result<Vec<String>> {
        Ok(vec![])
    }
    async fn grep(
        &self,
        _: &RemoteCallContext,
        _: &str,
        _: &str,
        _: usize,
    ) -> anyhow::Result<Vec<RemoteGrepMatch>> {
        Ok(vec![])
    }
}

#[tokio::test]
async fn host_abandons_an_exec_that_overruns_its_timeout() {
    let scope = RemoteScope::new(Arc::new(Stalls), Duration::from_millis(100))
        .with_exec_grace(Duration::from_millis(100));
    let started = Instant::now();
    let out = scope
        .exec(&ctx(), "anything".into(), "", vec![], vec![], None, far())
        .await
        .unwrap();
    assert!(out.timed_out);
    assert!(started.elapsed() < Duration::from_secs(5));
}

#[tokio::test]
async fn exec_timeout_never_outlives_the_run_deadline() {
    let scope = RemoteScope::new(Arc::new(Stalls), Duration::from_secs(600))
        .with_exec_grace(Duration::from_millis(50));
    let started = Instant::now();
    let deadline = Instant::now() + Duration::from_millis(150);
    let out = scope
        .exec(&ctx(), "x".into(), "", vec![], vec![], None, deadline)
        .await
        .unwrap();
    assert!(out.timed_out);
    assert!(started.elapsed() < Duration::from_secs(5));
    let late = scope
        .exec(&ctx(), "x".into(), "", vec![], vec![], None, Instant::now())
        .await;
    assert!(late.is_err());
}

#[tokio::test]
async fn large_output_is_bounded_and_marked() {
    let dir = tempfile::tempdir().unwrap();
    let (_, scope) = scope_over(dir.path());
    let out = scope
        .exec(
            &ctx(),
            "head -c 3000000 /dev/zero | tr '\\0' a".into(),
            "",
            vec![],
            vec![],
            None,
            far(),
        )
        .await
        .unwrap();
    assert_eq!(out.exit_code, Some(0));
    assert_eq!(out.stdout.len(), REMOTE_MAX_OUTPUT_BYTES);
    assert!(out.truncated);
}

/// An embedder that returns more output than it was asked for.
struct Floods;

#[async_trait::async_trait]
impl RemoteWorkspace for Floods {
    async fn describe(&self) -> anyhow::Result<RemoteWorkspaceInfo> {
        Ok(RemoteWorkspaceInfo::default())
    }
    async fn exec(
        &self,
        _: &RemoteCallContext,
        _: RemoteExecRequest,
    ) -> anyhow::Result<RemoteExecOutput> {
        Ok(RemoteExecOutput {
            exit_code: Some(0),
            stdout: vec![b'o'; 3 * REMOTE_MAX_OUTPUT_BYTES],
            stderr: vec![b'e'; 2 * REMOTE_MAX_OUTPUT_BYTES],
            ..Default::default()
        })
    }
    async fn read_file(
        &self,
        _: &RemoteCallContext,
        _: &str,
        _: u64,
    ) -> Result<Vec<u8>, RemoteFsError> {
        Err(RemoteFsError::NotFound)
    }
    async fn write_file(
        &self,
        _: &RemoteCallContext,
        _: &str,
        _: Vec<u8>,
        _: Option<Vec<u8>>,
    ) -> Result<(), RemoteFsError> {
        Ok(())
    }
    async fn glob(&self, _: &RemoteCallContext, _: &str) -> anyhow::Result<Vec<String>> {
        Ok(vec![])
    }
    async fn grep(
        &self,
        _: &RemoteCallContext,
        _: &str,
        _: &str,
        _: usize,
    ) -> anyhow::Result<Vec<RemoteGrepMatch>> {
        Ok(vec![])
    }
}

#[tokio::test]
async fn host_bounds_output_an_embedder_did_not() {
    let scope = RemoteScope::new(Arc::new(Floods), Duration::from_secs(10));
    let out = scope
        .exec(&ctx(), "x".into(), "", vec![], vec![], None, far())
        .await
        .unwrap();
    assert_eq!(out.stdout.len(), REMOTE_MAX_OUTPUT_BYTES);
    assert_eq!(out.stderr.len(), REMOTE_MAX_OUTPUT_BYTES);
    assert!(out.truncated);
}

#[tokio::test]
async fn subagent_scopes_narrow_and_restrict() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(dir.path().join("sub")).unwrap();
    std::fs::write(dir.path().join("top.txt"), "top").unwrap();
    std::fs::write(dir.path().join("sub/inner.txt"), "inner").unwrap();
    let (remote, scope) = scope_over(dir.path());

    let shared = scope
        .child(WitWorkspaceMode::Shared, Some("sub"))
        .unwrap()
        .unwrap();
    shared
        .write_file(&ctx(), "made.txt", b"m".to_vec(), None)
        .await
        .unwrap();
    assert_eq!(
        std::fs::read_to_string(dir.path().join("sub/made.txt")).unwrap(),
        "m"
    );
    let mut globbed = shared.glob(&ctx(), "*.txt").await.unwrap();
    globbed.sort();
    assert_eq!(globbed, vec!["inner.txt", "made.txt"]);
    let grep = shared.grep(&ctx(), "inner", "", 10).await.unwrap();
    assert_eq!(grep.len(), 1);
    assert_eq!(grep[0].path, "inner.txt");
    let out = shared
        .exec(&ctx(), "ls".into(), "", vec![], vec![], None, far())
        .await
        .unwrap();
    assert_eq!(
        String::from_utf8_lossy(&out.stdout),
        "inner.txt\nmade.txt\n"
    );

    let read_only = scope
        .child(WitWorkspaceMode::ReadOnly, None)
        .unwrap()
        .unwrap();
    assert!(!read_only.writable());
    assert!(
        read_only
            .write_file(&ctx(), "no.txt", b"x".to_vec(), None)
            .await
            .is_err()
    );
    assert!(!dir.path().join("no.txt").exists());
    // The read-only flag reaches the embedder, which here refuses the exec.
    assert!(
        read_only
            .exec(
                &ctx(),
                "touch no.txt".into(),
                "",
                vec![],
                vec![],
                None,
                far()
            )
            .await
            .is_err()
    );
    assert!(!dir.path().join("no.txt").exists());
    assert_eq!(
        read_only.read_file(&ctx(), "top.txt", 100).await.unwrap(),
        b"top"
    );

    assert!(
        scope
            .child(WitWorkspaceMode::Scratch, None)
            .unwrap()
            .is_none()
    );
    assert!(
        remote
            .calls()
            .contains(&"write_file sub/made.txt".to_string())
    );
}

// ---------------------------------------------------------------------------
// End to end through the stock agent component
// ---------------------------------------------------------------------------

fn request(input: &str) -> RunRequest {
    RunRequest {
        input: input.to_string(),
        config: AgentConfig {
            system_prompt: "You are a careful coding agent.".to_string(),
            action_space: ActionSpace::Tools,
            shell_enabled: true,
            limits: AgentLimits {
                max_turns: 16,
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

fn done() -> ScriptedTurn {
    ScriptedTurn {
        text: "done".into(),
        ..Default::default()
    }
}

/// One call of every routed tool, then a final answer.
fn script(bash: &str) -> Vec<ScriptedTurn> {
    vec![
        call(
            "c-write",
            "write_file",
            serde_json::json!({"path": "notes/new.txt", "content": "fresh\n"}),
        ),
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
        call("c-glob", "glob", serde_json::json!({"pattern": "**/*.txt"})),
        call("c-grep", "grep", serde_json::json!({"pattern": "grown"})),
        call("c-bash", "bash", serde_json::json!({"command": bash})),
        done(),
    ]
}

fn host(model: ScriptedModel, remote: Option<Arc<LocalRemoteWorkspace>>) -> Host {
    let registry = Registry::new(Registry::default_engine().unwrap()).unwrap();
    let mut config = HostConfig::new(registry)
        .limits(Limits {
            epoch_deadline: Duration::from_secs(600),
            memory_bytes: 512 * 1024 * 1024,
        })
        .model_provider(Arc::new(model));
    if let Some(remote) = remote {
        config = config.remote_workspace(remote);
    }
    Host::new(config)
}

/// The observation the model saw for `call_id`.
fn observation(model: &ScriptedModel, call_id: &str) -> String {
    let raw = model
        .requests()
        .iter()
        .flat_map(|r| r.messages.iter())
        .find(|m| m.tool_call_id.as_deref() == Some(call_id))
        .map(|m| m.content.clone())
        .unwrap_or_else(|| panic!("no observation for {call_id}"));
    raw.split_once("\n\n[elapsed:")
        .map_or(raw.as_str(), |(head, _)| head)
        .to_owned()
}

#[tokio::test]
async fn every_tool_acts_on_the_remote_workspace_when_configured() -> anyhow::Result<()> {
    let Some(bytes) = require_component("molecule-agent") else {
        return Ok(());
    };
    let local = tempfile::tempdir()?;
    let remote_dir = tempfile::tempdir()?;
    std::fs::write(remote_dir.path().join("seed.txt"), "seed\n")?;
    let remote = Arc::new(LocalRemoteWorkspace::new(remote_dir.path()).with_info(
        RemoteWorkspaceInfo {
            description: "rust 1.99 via flake".into(),
            commands: vec!["bash".into(), "cargo".into()],
        },
    ));
    let model = ScriptedModel::new(script(
        "echo $((40+2)) > from_bash.txt && cat from_bash.txt && pwd",
    ));
    let host = host(model.clone(), Some(remote.clone()));

    let outcome = host
        .run_agent(
            &bytes,
            Workspace::new(local.path().to_path_buf(), WorkspaceMode::ReadWrite),
            request("work remotely"),
        )
        .join()
        .await?;
    assert_eq!(outcome.status, Status::Completed, "{}", outcome.answer);

    // Every effect landed in the remote tree and none in the local one.
    let read = |p: &str| std::fs::read_to_string(remote_dir.path().join(p)).ok();
    assert_eq!(read("notes/new.txt").as_deref(), Some("fresh\n"));
    assert_eq!(read("seed.txt").as_deref(), Some("grown\n"));
    assert_eq!(read("from_bash.txt").as_deref(), Some("42\n"));
    for p in ["notes", "seed.txt", "from_bash.txt"] {
        assert!(!local.path().join(p).exists(), "{p} leaked into /work");
    }

    assert_eq!(observation(&model, "c-read"), "seed\n");
    assert!(observation(&model, "c-edit").starts_with("edited seed.txt"));
    assert_eq!(observation(&model, "c-glob"), "notes/new.txt\nseed.txt");
    assert_eq!(observation(&model, "c-grep"), "seed.txt:1:grown\n");
    let bash = observation(&model, "c-bash");
    assert!(
        bash.starts_with("42\n") && bash.contains(&remote.root().to_string_lossy().to_string()),
        "{bash}"
    );

    // Each remote operation names the tool call it served.
    let by_call: Vec<(String, String)> = remote
        .contexts()
        .into_iter()
        .zip(remote.calls())
        .map(|(c, op)| (c.tool_call_id, op))
        .collect();
    for (id, op) in [
        ("c-write", "write_file notes/new.txt"),
        ("c-read", "read_file seed.txt"),
        ("c-edit", "write_file seed.txt"),
        ("c-glob", "glob **/*.txt"),
        ("c-grep", "grep grown "),
    ] {
        assert!(
            by_call.iter().any(|(c, o)| c == id && o == op),
            "{id} {op} missing from {by_call:?}"
        );
    }
    assert!(
        by_call
            .iter()
            .any(|(c, o)| c == "c-bash" && o.starts_with("exec echo"))
    );

    // The model saw remote-mode descriptions and no background jobs.
    let tools = &model.requests()[0].tools;
    let bash_spec = tools.iter().find(|t| t.name == "bash").unwrap();
    assert!(bash_spec.description.contains("native Linux environment"));
    assert!(bash_spec.description.contains("rust 1.99 via flake"));
    assert!(bash_spec.description.contains("cargo"));
    assert!(!bash_spec.parameters_json.contains("run_in_background"));
    assert!(tools.iter().all(|t| t.name != "jobs"));

    Ok(())
}

#[tokio::test]
async fn tools_stay_local_without_a_remote_workspace() -> anyhow::Result<()> {
    let Some(bytes) = require_component("molecule-agent") else {
        return Ok(());
    };
    let local = tempfile::tempdir()?;
    std::fs::write(local.path().join("seed.txt"), "seed\n")?;
    let model = ScriptedModel::new(script("echo local"));
    let host = host(model.clone(), None);
    let outcome = host
        .run_agent(
            &bytes,
            Workspace::new(local.path().to_path_buf(), WorkspaceMode::ReadWrite),
            request("work locally"),
        )
        .join()
        .await?;
    assert_eq!(outcome.status, Status::Completed, "{}", outcome.answer);
    let read = |p: &str| std::fs::read_to_string(local.path().join(p)).ok();
    assert_eq!(read("notes/new.txt").as_deref(), Some("fresh\n"));
    assert_eq!(read("seed.txt").as_deref(), Some("grown\n"));
    assert_eq!(observation(&model, "c-grep"), "seed.txt:1:grown\n");
    assert_eq!(observation(&model, "c-bash"), "local\n");
    let tools = &model.requests()[0].tools;
    let bash_spec = tools.iter().find(|t| t.name == "bash").unwrap();
    assert!(!bash_spec.description.contains("native Linux environment"));
    Ok(())
}
