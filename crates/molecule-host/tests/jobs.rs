//! Session jobs across two parent turns: a whole bash script and a subagent
//! started with `run_in_background` in turn one are listed, read, waited on
//! and stopped from turn two, after the first turn's Wasmtime store is gone.
//!
//! These skip when the components are not built. Set
//! `MOLECULE_REQUIRE_COMPONENTS=1` to make a missing component a failure.
//! Build them with `bash commands/coreutils/build.sh`,
//! `bash commands/bash/build.sh` and `bash agents/molecule-agent/build.sh`.

use molecule_host::hooks::{
    ActionSpace, AgentConfig, AgentLimits, HostConfig, RunRequest, SpawnPolicy, Status, ToolCall,
    Usage,
};
use molecule_host::jobs::{JobOrigin, SessionJobs};
use molecule_host::limits::Limits;
use molecule_host::registry::Registry;
use molecule_host::run::Host;
use molecule_host::testing::{ScriptedModel, ScriptedTurn, require_component};
use molecule_host::workspace::{Workspace, WorkspaceMode};
use std::sync::Arc;
use std::time::Duration;

const AGENT: &str = "molecule-agent";

fn agent_bytes() -> Option<Vec<u8>> {
    require_component(AGENT)
}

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
                spawn_depth_remaining: 2,
                spawn_max_concurrency: 4,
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

fn shared_registry() -> anyhow::Result<Registry> {
    static REGISTRY: std::sync::LazyLock<anyhow::Result<Registry>> =
        std::sync::LazyLock::new(|| {
            let components = molecule_host::testing::components_dir()
                .ok_or_else(|| anyhow::anyhow!("components directory missing"))?;
            let registry = Registry::load(&components)?;
            if let Ok(bytes) = std::fs::read(components.join(format!("{AGENT}.wasm"))) {
                registry.component_from_bytes(&bytes)?;
            }
            Ok(registry)
        });
    REGISTRY
        .as_ref()
        .map(Clone::clone)
        .map_err(|e| anyhow::anyhow!("{e}"))
}

fn host_with<M>(model: M, jobs: SessionJobs) -> anyhow::Result<Host>
where
    M: molecule_host::hooks::ModelProvider + 'static,
{
    let registry = shared_registry()?;
    let foreground = Arc::new(std::sync::atomic::AtomicBool::new(false));
    jobs.begin_reply(
        foreground.clone(),
        JobOrigin {
            task: "task-1".to_string(),
            turn: 1,
        },
    );
    let config = HostConfig::new(registry)
        .limits(Limits {
            epoch_deadline: Duration::from_secs(600),
            memory_bytes: 512 * 1024 * 1024,
        })
        .model_provider(Arc::new(model))
        .spawn_policy(SpawnPolicy {
            max_depth: 2,
            max_concurrency: 4,
        })
        .jobs(jobs)
        .foreground_cancel(foreground);
    Ok(Host::new(config))
}

fn usage(input_tokens: u64, output_tokens: u64) -> Usage {
    Usage {
        input_tokens,
        output_tokens,
        cached_input_tokens: None,
    }
}

fn text_turn(text: &str) -> ScriptedTurn {
    ScriptedTurn {
        deltas: Vec::new(),
        tool_calls: Vec::new(),
        text: text.to_string(),
        usage: usage(1, 1),
    }
}

fn tool_turn(calls: Vec<ToolCall>) -> ScriptedTurn {
    ScriptedTurn {
        deltas: Vec::new(),
        tool_calls: calls,
        text: String::new(),
        usage: usage(0, 0),
    }
}

fn call(id: &str, name: &str, args: serde_json::Value) -> ToolCall {
    ToolCall {
        id: id.to_string(),
        name: name.to_string(),
        args_json: args.to_string(),
    }
}

fn saw(model: &ScriptedModel, needle: &str) -> bool {
    model.requests().iter().any(|request| {
        request
            .messages
            .iter()
            .any(|message| message.content.contains(needle))
    })
}

/// Host-side gate the two-turn probe shares with the scripted model.
///
/// Both background jobs block on it deterministically: the command polls for
/// a release file in the workspace, and the child's model provider waits for
/// the same flag before answering. Nothing is released by a timer, so the
/// first reply can only return while both jobs are genuinely still running.
struct Gate {
    released: Arc<std::sync::atomic::AtomicBool>,
}

impl Gate {
    fn new() -> Self {
        Self {
            released: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        }
    }

    fn release(&self) {
        self.released
            .store(true, std::sync::atomic::Ordering::SeqCst);
    }
}

/// A model provider that holds the gated child's first completion until the
/// test releases the gate, then serves the child's scripted answer.
struct GatedChildModel {
    gate: Arc<std::sync::atomic::AtomicBool>,
}

#[async_trait::async_trait]
impl molecule_host::hooks::ModelProvider for GatedChildModel {
    async fn complete(
        &self,
        request: molecule_host::hooks::ChatRequest,
    ) -> anyhow::Result<Box<dyn molecule_host::hooks::ModelCompletionStream>> {
        let prompt = request
            .messages
            .iter()
            .map(|message| message.content.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        if prompt.contains("gated-child-work") {
            while !self.gate.load(std::sync::atomic::Ordering::SeqCst) {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        }
        struct OneShot(Option<molecule_host::hooks::Completion>);
        #[async_trait::async_trait]
        impl molecule_host::hooks::ModelCompletionStream for OneShot {
            async fn next_delta(
                &mut self,
            ) -> anyhow::Result<Option<molecule_host::hooks::ModelDelta>> {
                Ok(None)
            }

            async fn finish(&mut self) -> anyhow::Result<molecule_host::hooks::Completion> {
                Ok(self.0.take().expect("finish called once"))
            }
        }
        Ok(Box::new(OneShot(Some(molecule_host::hooks::Completion {
            id: "gated-child".to_string(),
            message: molecule_host::hooks::Message {
                role: molecule_host::hooks::Role::Assistant,
                content: "gated child answer".to_string(),
                blocks: Vec::new(),
                reasoning: None,
                reasoning_blocks_json: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
                is_error: false,
            },
            usage: usage(1, 1),
        }))))
    }
}

fn is_running(job: &molecule_host::bindings::molecule::agent::types::JobSnapshot) -> bool {
    matches!(
        job.state,
        molecule_host::bindings::molecule::agent::types::JobState::Running
    )
}

#[tokio::test]
async fn background_jobs_survive_the_turn_that_started_them() {
    let Some(bytes) = agent_bytes() else {
        eprintln!("skipping: molecule-agent component not built");
        return;
    };
    if require_component("coreutils").is_none() {
        eprintln!("skipping: coreutils components not built");
        return;
    }
    if require_component("bash").is_none() {
        eprintln!("skipping: bash component not built");
        return;
    }
    let jobs = SessionJobs::new();
    let dir = tempfile::tempdir().expect("tempdir");
    let workspace = Workspace::new(dir.path().to_path_buf(), WorkspaceMode::ReadWrite);
    let gate = Gate::new();

    // The script still composes a real external component (`cat` from
    // coreutils) and then blocks on the release file, so it cannot finish
    // before the test opens the gate. The child blocks in its model call.
    let script = "cat note.txt; while [ ! -f release.txt ]; do sleep 1; done; echo cmd-released";
    let model1 = ScriptedModel::new(vec![
        tool_turn(vec![
            call(
                "bash-1",
                "bash",
                serde_json::json!({
                    "command": script,
                    "description": "gated command",
                    "run_in_background": true
                }),
            ),
            call(
                "task-1",
                "task",
                serde_json::json!({
                    "description": "gated child",
                    "prompt": "gated-child-work",
                    "run_in_background": true
                }),
            ),
        ]),
        text_turn("turn one done"),
    ]);
    let observer1 = model1.clone();
    std::fs::write(dir.path().join("note.txt"), "note-body\n").expect("seed file");
    let host1 = {
        let registry = shared_registry().expect("registry");
        let foreground = Arc::new(std::sync::atomic::AtomicBool::new(false));
        jobs.begin_reply(
            foreground.clone(),
            JobOrigin {
                task: "task-1".to_string(),
                turn: 1,
            },
        );
        let gated = GatedChildModel {
            gate: gate.released.clone(),
        };
        let model = RoutingModel {
            parent: model1,
            child: gated,
        };
        let config = HostConfig::new(registry)
            .limits(Limits {
                epoch_deadline: Duration::from_secs(600),
                memory_bytes: 512 * 1024 * 1024,
            })
            .model_provider(Arc::new(model))
            .spawn_policy(SpawnPolicy {
                max_depth: 2,
                max_concurrency: 4,
            })
            .jobs(jobs.clone())
            .foreground_cancel(foreground);
        Host::new(config)
    };
    let outcome1 = host1
        .run_agent(&bytes, workspace.clone(), request("start jobs"))
        .join()
        .await
        .expect("first run");
    assert_eq!(outcome1.status, Status::Completed);
    jobs.end_reply().await;

    // The first reply returned while both jobs were still running: the gate
    // was never opened, so neither could have finished.
    let started = jobs.list().await;
    assert_eq!(started.len(), 2, "both jobs registered: {started:?}");
    let command_id = started
        .iter()
        .find(|job| {
            matches!(
                job.kind,
                molecule_host::bindings::molecule::agent::types::JobKind::Command
            )
        })
        .map(|job| job.native_id.clone())
        .expect("command job");
    let agent_id = started
        .iter()
        .find(|job| {
            matches!(
                job.kind,
                molecule_host::bindings::molecule::agent::types::JobKind::Agent
            )
        })
        .map(|job| job.native_id.clone())
        .expect("agent job");
    assert!(
        is_running(by_snapshot(&started, &command_id)),
        "command still running after reply one"
    );
    assert!(
        is_running(by_snapshot(&started, &agent_id)),
        "child still running after reply one"
    );
    assert!(
        saw(&observer1, "background job"),
        "model told a job started"
    );

    // A second human reply runs while both jobs are still gated: it lists
    // them and still sees both running, proving the session kept them with
    // no parent turn active in between.
    let model2 = ScriptedModel::new(vec![
        tool_turn(vec![call(
            "jobs-1",
            "jobs",
            serde_json::json!({"action": "list"}),
        )]),
        text_turn("turn two done"),
    ]);
    let observer2 = model2.clone();
    let host2 = host_with(model2, jobs.clone()).expect("host two");
    let outcome2 = host2
        .run_agent(&bytes, workspace.clone(), request("inspect jobs"))
        .join()
        .await
        .expect("second run");
    assert_eq!(outcome2.status, Status::Completed);
    jobs.end_reply().await;
    let during = jobs.list().await;
    assert!(
        is_running(by_snapshot(&during, &command_id)),
        "command still running after reply two"
    );
    assert!(
        is_running(by_snapshot(&during, &agent_id)),
        "child still running after reply two"
    );
    assert!(
        saw(&observer2, &command_id),
        "second reply listed the command job"
    );
    assert!(
        saw(&observer2, &agent_id),
        "second reply listed the agent job"
    );

    // Release both, then a third reply waits for each and reads the command
    // output: terminal delivery with no job-origin parent turn in between.
    std::fs::write(dir.path().join("release.txt"), "go\n").expect("release file");
    gate.release();
    let model3 = ScriptedModel::new(vec![
        tool_turn(vec![
            call(
                "jobs-2",
                "jobs",
                serde_json::json!({"action": "wait", "job_id": command_id.clone()}),
            ),
            call(
                "jobs-3",
                "jobs",
                serde_json::json!({"action": "wait", "job_id": agent_id.clone()}),
            ),
        ]),
        tool_turn(vec![call(
            "jobs-4",
            "jobs",
            serde_json::json!({"action": "output", "job_id": command_id.clone(), "cursor": 0}),
        )]),
        text_turn("turn three done"),
    ]);
    let observer3 = model3.clone();
    let host3 = host_with(model3, jobs.clone()).expect("host three");
    let outcome3 = host3
        .run_agent(&bytes, workspace.clone(), request("collect jobs"))
        .join()
        .await
        .expect("third run");
    assert_eq!(outcome3.status, Status::Completed);
    jobs.end_reply().await;
    let readback = jobs
        .output(&command_id, 0, 65536)
        .await
        .expect("retained output");
    let command_snapshot = jobs.get(&command_id).await.expect("command job");
    assert!(
        saw(&observer3, "note-body"),
        "command output read back; tail: {:?} state: {:?} exit: {:?} summary: {:?} cursor: {}",
        readback.text,
        command_snapshot.state,
        command_snapshot.exit_code,
        command_snapshot.summary,
        command_snapshot.output_cursor
    );
    assert!(
        saw(&observer3, "gated child answer"),
        "agent job result delivered via wait"
    );
    let finished = jobs.list().await;
    for job in &finished {
        assert!(
            matches!(
                job.state,
                molecule_host::bindings::molecule::agent::types::JobState::Succeeded
            ),
            "job {} terminal: {:?}",
            job.native_id,
            job.state
        );
    }
    jobs.stop_session().await;
}

/// Routes the gated child's completions to a provider that blocks on the
/// gate and everything else to the parent's scripted model. Child runs are
/// separate stores but share this provider through `child_state`.
struct RoutingModel {
    parent: ScriptedModel,
    child: GatedChildModel,
}

#[async_trait::async_trait]
impl molecule_host::hooks::ModelProvider for RoutingModel {
    async fn complete(
        &self,
        request: molecule_host::hooks::ChatRequest,
    ) -> anyhow::Result<Box<dyn molecule_host::hooks::ModelCompletionStream>> {
        let prompt = request
            .messages
            .iter()
            .map(|message| message.content.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        if prompt.contains("gated-child-work") {
            return self.child.complete(request).await;
        }
        self.parent.complete(request).await
    }
}

fn by_snapshot<'a>(
    jobs: &'a [molecule_host::bindings::molecule::agent::types::JobSnapshot],
    native_id: &str,
) -> &'a molecule_host::bindings::molecule::agent::types::JobSnapshot {
    jobs.iter()
        .find(|job| job.native_id == native_id)
        .expect("job listed")
}

#[tokio::test]
async fn stopping_one_job_leaves_the_other_running() {
    let Some(bytes) = agent_bytes() else {
        eprintln!("skipping: molecule-agent component not built");
        return;
    };
    if require_component("bash").is_none() {
        eprintln!("skipping: bash component not built");
        return;
    }
    let jobs = SessionJobs::new();
    let dir = tempfile::tempdir().expect("tempdir");
    let workspace = Workspace::new(dir.path().to_path_buf(), WorkspaceMode::ReadWrite);

    // Two long jobs; the script loops on a builtin so no component command
    // needs to stay alive. Turn 2 stops only the first.
    let long_script = "while true; do echo tick; sleep 1; done";
    let model1 = ScriptedModel::new(vec![
        tool_turn(vec![
            call(
                "bash-a",
                "bash",
                serde_json::json!({"command": long_script, "description": "a", "run_in_background": true}),
            ),
            call(
                "bash-b",
                "bash",
                serde_json::json!({"command": long_script, "description": "b", "run_in_background": true}),
            ),
        ]),
        text_turn("started"),
    ]);
    let host1 = host_with(model1, jobs.clone()).expect("host one");
    let outcome1 = host1
        .run_agent(&bytes, workspace.clone(), request("start two"))
        .join()
        .await
        .expect("first run");
    assert_eq!(outcome1.status, Status::Completed);
    jobs.end_reply().await;

    let started = jobs.list().await;
    assert_eq!(started.len(), 2, "two jobs: {started:?}");
    let first = started[0].native_id.clone();
    let second = started[1].native_id.clone();

    let model2 = ScriptedModel::new(vec![
        tool_turn(vec![call(
            "jobs-stop",
            "jobs",
            serde_json::json!({"action": "stop", "job_id": first}),
        )]),
        text_turn("stopped one"),
    ]);
    let host2 = host_with(model2, jobs.clone()).expect("host two");
    let outcome2 = host2
        .run_agent(&bytes, workspace.clone(), request("stop one"))
        .join()
        .await
        .expect("second run");
    assert_eq!(outcome2.status, Status::Completed);
    jobs.end_reply().await;

    // Give the stopped job's driver a moment to observe termination.
    tokio::time::sleep(Duration::from_millis(500)).await;
    for job in jobs.list().await {
        let out = jobs.output(&job.native_id, 0, 1024).await;
        eprintln!(
            "AFTER STOP {} state={:?} summary={:?} out={:?}",
            job.native_id,
            job.state,
            job.summary,
            out.map(|o| o.text)
        );
    }
    let after = jobs.list().await;
    let first_state = &after
        .iter()
        .find(|j| j.native_id == first)
        .expect("first")
        .state;
    let second_state = &after
        .iter()
        .find(|j| j.native_id == second)
        .expect("second")
        .state;
    assert!(
        !matches!(
            first_state,
            molecule_host::bindings::molecule::agent::types::JobState::Running
        ),
        "stopped job must leave running, got {first_state:?}"
    );
    assert!(
        matches!(
            second_state,
            molecule_host::bindings::molecule::agent::types::JobState::Running
        ),
        "other job must keep running, got {second_state:?}"
    );
    jobs.stop_session().await;
}

#[tokio::test]
async fn wait_interruption_leaves_the_background_job_running() {
    let Some(bytes) = agent_bytes() else {
        eprintln!("skipping: molecule-agent component not built");
        return;
    };
    if require_component("bash").is_none() {
        eprintln!("skipping: bash component not built");
        return;
    }
    let jobs = SessionJobs::new();
    let dir = tempfile::tempdir().expect("tempdir");
    let workspace = Workspace::new(dir.path().to_path_buf(), WorkspaceMode::ReadWrite);

    // Turn 1 starts one long command job.
    let model1 = ScriptedModel::new(vec![
        tool_turn(vec![call(
            "bash-long",
            "bash",
            serde_json::json!({
                "command": "while true; do echo tick; sleep 1; done",
                "description": "long",
                "run_in_background": true
            }),
        )]),
        text_turn("started"),
    ]);
    let host1 = host_with(model1, jobs.clone()).expect("host one");
    let outcome1 = host1
        .run_agent(&bytes, workspace.clone(), request("start long"))
        .join()
        .await
        .expect("first run");
    assert_eq!(outcome1.status, Status::Completed);
    jobs.end_reply().await;
    let job_id = jobs.list().await[0].native_id.clone();

    // Turn 2 waits on the job; cancel the reply mid-wait through the shared
    // foreground flag (the runner sets the same flag on interrupt). The wait
    // observation must report the interruption, and the job must survive.
    let foreground = Arc::new(std::sync::atomic::AtomicBool::new(false));
    jobs.begin_reply(
        foreground.clone(),
        JobOrigin {
            task: "task-1".to_string(),
            turn: 1,
        },
    );
    let model2 = ScriptedModel::new(vec![
        tool_turn(vec![call(
            "jobs-wait",
            "jobs",
            serde_json::json!({"action": "wait", "job_id": job_id}),
        )]),
        text_turn("wait interrupted"),
    ]);
    let observer2 = model2.clone();
    let registry = shared_registry().expect("registry");
    let config = HostConfig::new(registry)
        .limits(Limits {
            epoch_deadline: Duration::from_secs(600),
            memory_bytes: 512 * 1024 * 1024,
        })
        .model_provider(Arc::new(model2))
        .spawn_policy(SpawnPolicy {
            max_depth: 2,
            max_concurrency: 4,
        })
        .jobs(jobs.clone())
        .foreground_cancel(foreground.clone());
    let host2 = Host::new(config);
    let flag = foreground.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(1500)).await;
        flag.store(true, std::sync::atomic::Ordering::SeqCst);
    });
    let outcome2 = host2
        .run_agent(&bytes, workspace.clone(), request("wait on it"))
        .join()
        .await
        .expect("second run");
    jobs.end_reply().await;
    assert_eq!(outcome2.status, Status::Completed);
    assert!(
        saw(&observer2, "foreground") || saw(&observer2, "cancel"),
        "wait interruption must surface to the model: {:?}",
        observer2.requests()
    );
    let snapshot = jobs.get(&job_id).await.expect("job retained");
    assert!(
        matches!(
            snapshot.state,
            molecule_host::bindings::molecule::agent::types::JobState::Running
        ),
        "background job must survive wait interruption, got {:?}",
        snapshot.state
    );
    jobs.stop_session().await;
}

#[tokio::test]
async fn named_service_reports_readiness_and_keeps_running() {
    let Some(bytes) = agent_bytes() else {
        eprintln!("skipping: molecule-agent component not built");
        return;
    };
    if require_component("bash").is_none() {
        eprintln!("skipping: bash component not built");
        return;
    }
    let jobs = SessionJobs::new();
    let dir = tempfile::tempdir().expect("tempdir");
    let workspace = Workspace::new(dir.path().to_path_buf(), WorkspaceMode::ReadWrite);

    // Turn 1 starts a named service: it prints its ready line, then serves
    // forever. The launching call must return readiness, not an exit.
    let script = "echo listening on 8080; while true; do echo serving; sleep 1; done";
    let model1 = ScriptedModel::new(vec![
        tool_turn(vec![call(
            "bash-serve",
            "bash",
            serde_json::json!({
                "command": script,
                "description": "serve",
                "run_in_background": true,
                "name": "web",
                "ready": {"log": "listening on"}
            }),
        )]),
        text_turn("serving"),
    ]);
    let observer1 = model1.clone();
    let host1 = host_with(model1, jobs.clone()).expect("host one");
    let outcome1 = host1
        .run_agent(&bytes, workspace.clone(), request("start the service"))
        .join()
        .await
        .expect("first run");
    assert_eq!(outcome1.status, Status::Completed);
    assert!(
        saw(&observer1, "service web ready"),
        "the launching call must return readiness: {:?}",
        observer1.requests()
    );
    jobs.end_reply().await;

    // Across the reply boundary the service is still running, ready, and
    // has no exit code: readiness was distinct from exit.
    let listed = jobs.list().await;
    assert_eq!(listed.len(), 1, "one service: {listed:?}");
    let service = &listed[0];
    assert_eq!(
        service.mode,
        molecule_host::bindings::molecule::agent::types::JobMode::Service
    );
    assert_eq!(service.name, "web");
    assert!(service.ready, "readiness pattern matched: {service:?}");
    assert!(matches!(
        service.state,
        molecule_host::bindings::molecule::agent::types::JobState::Running
    ));
    assert_eq!(service.exit_code, None);
    let job_id = service.native_id.clone();

    // Turn 2 stops only the service; its exit is then terminal.
    let model2 = ScriptedModel::new(vec![
        tool_turn(vec![call(
            "jobs-stop",
            "jobs",
            serde_json::json!({"action": "stop", "job_id": job_id}),
        )]),
        text_turn("stopped"),
    ]);
    let host2 = host_with(model2, jobs.clone()).expect("host two");
    let outcome2 = host2
        .run_agent(&bytes, workspace.clone(), request("stop the service"))
        .join()
        .await
        .expect("second run");
    assert_eq!(outcome2.status, Status::Completed);
    jobs.end_reply().await;
    tokio::time::sleep(Duration::from_millis(500)).await;
    let after = jobs.get(&job_id).await.expect("service listed");
    assert!(
        !matches!(
            after.state,
            molecule_host::bindings::molecule::agent::types::JobState::Running
        ),
        "stopped service must leave running, got {:?}",
        after.state
    );
    jobs.stop_session().await;
}

/// A background script that calls another command component exercises the
/// component's own `molecule:process/spawn` import: the outer job's `bash`
/// instance starts a second, nested `bash` instance inside the same session
/// deadline. Nothing here becomes an OS process, and the nested instance's
/// output is the outer job's output.
#[tokio::test]
async fn background_script_runs_another_command_component() {
    let Some(bytes) = agent_bytes() else {
        eprintln!("skipping: molecule-agent component not built");
        return;
    };
    if require_component("bash").is_none() {
        eprintln!("skipping: bash component not built");
        return;
    }
    let jobs = SessionJobs::new();
    let dir = tempfile::tempdir().expect("tempdir");
    let workspace = Workspace::new(dir.path().to_path_buf(), WorkspaceMode::ReadWrite);

    // `bash` is the registry's only command component here, so calling it from
    // the script is the nested spawn path, quoted exactly as a shell would.
    let script = "bash -c 'printf nested-ok'";
    let model1 = ScriptedModel::new(vec![
        tool_turn(vec![call(
            "bash-nested",
            "bash",
            serde_json::json!({
                "command": script,
                "description": "nested",
                "run_in_background": true
            }),
        )]),
        text_turn("started"),
    ]);
    let host1 = host_with(model1, jobs.clone()).expect("host");
    let outcome1 = host1
        .run_agent(&bytes, workspace.clone(), request("start a nested command"))
        .join()
        .await
        .expect("first run");
    assert_eq!(outcome1.status, Status::Completed);
    jobs.end_reply().await;

    let listed = jobs.list().await;
    assert_eq!(listed.len(), 1, "one command job: {listed:?}");
    let native_id = listed[0].native_id.clone();
    let snapshot = jobs.wait(&native_id).await.expect("wait");
    assert_eq!(
        snapshot.exit_code,
        Some(0),
        "nested command must succeed: {snapshot:?}"
    );
    assert!(matches!(
        snapshot.state,
        molecule_host::bindings::molecule::agent::types::JobState::Succeeded
    ));
    let output = jobs
        .output(&native_id, 0, 4096)
        .await
        .expect("retained output");
    assert!(
        output.text.contains("nested-ok"),
        "nested instance output belongs to the outer job: {:?}",
        output.text
    );

    // The snapshot's only output field is the retained tail with its absolute
    // base cursor and monotone eof; a small output starts at cursor zero.
    let tail = snapshot.output_snapshot.expect("retained tail");
    assert_eq!(tail.base_cursor, 0);
    assert!(tail.text.contains("nested-ok"), "{:?}", tail.text);
    assert!(tail.eof, "a terminal job's tail is eof");

    jobs.stop_session().await;
}
