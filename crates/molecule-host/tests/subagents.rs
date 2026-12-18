//! Subagent runs through the host: the `task` tool spawns child agents, and the
//! parent's outcome carries what the children used.
//!
//! These skip when the components are not built. Set
//! `MOLECULE_REQUIRE_COMPONENTS=1` to make a missing component a failure.
//! Build them with `bash commands/coreutils/build.sh` and
//! `bash agents/molecule-agent/build.sh`.

use molecule_host::hooks::{
    ActionSpace, AgentConfig, AgentLimits, HostConfig, RunRequest, SpawnPolicy, Status, ToolCall,
    Usage,
};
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

fn request(input: &str, spawn_depth_remaining: u32) -> RunRequest {
    RunRequest {
        input: input.to_string(),
        config: AgentConfig {
            system_prompt: "You are a careful coding agent.".to_string(),
            action_space: ActionSpace::Tools,
            shell_enabled: true,
            limits: AgentLimits {
                max_turns: 12,
                deadline_ms: 600_000,
                context_window: 100_000,
                spawn_depth_remaining,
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

/// One component registry (and wasmtime engine) for the whole test binary.
///
/// Components are immutable, so the tests share them. Without this each test
/// recompiles every component, and compiling the 6.7 MB agent alone takes
/// roughly 20 seconds on a cold build -- inside the run a test is timing.
fn shared_registry() -> anyhow::Result<Registry> {
    static REGISTRY: std::sync::LazyLock<anyhow::Result<Registry>> =
        std::sync::LazyLock::new(|| {
            let components = molecule_host::testing::components_dir()
                .ok_or_else(|| anyhow::anyhow!("components directory missing"))?;
            let registry = Registry::load(&components)?;
            // Warm the agent compile here, before any test starts its timeout.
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

fn host_with<M>(model: M, policy: SpawnPolicy) -> anyhow::Result<Host>
where
    M: molecule_host::hooks::ModelProvider + 'static,
{
    let registry = shared_registry()?;
    let config = HostConfig::new(registry)
        .limits(Limits {
            epoch_deadline: Duration::from_secs(600),
            memory_bytes: 512 * 1024 * 1024,
        })
        .model_provider(Arc::new(model))
        .spawn_policy(policy);
    Ok(Host::new(config))
}

fn workspace_in(dir: &std::path::Path) -> Workspace {
    Workspace::new(dir.to_path_buf(), WorkspaceMode::ReadWrite)
}

fn usage(input_tokens: u64, output_tokens: u64) -> Usage {
    Usage {
        input_tokens,
        output_tokens,
        cached_input_tokens: None,
    }
}

fn text_turn(text: &str, tokens: Usage) -> ScriptedTurn {
    ScriptedTurn {
        deltas: Vec::new(),
        tool_calls: Vec::new(),
        text: text.to_string(),
        usage: tokens,
    }
}

fn task_call(id: &str, prompt: &str, workspace: Option<&str>) -> ToolCall {
    let args = match workspace {
        Some(mode) => {
            serde_json::json!({"description": prompt, "prompt": prompt, "workspace": mode})
        }
        None => serde_json::json!({"description": prompt, "prompt": prompt}),
    };
    ToolCall {
        id: id.to_string(),
        name: "task".to_string(),
        args_json: args.to_string(),
    }
}

fn task_turn(calls: Vec<ToolCall>) -> ScriptedTurn {
    ScriptedTurn {
        deltas: Vec::new(),
        tool_calls: calls,
        text: String::new(),
        usage: usage(0, 0),
    }
}

fn task_call_agent(id: &str, prompt: &str, agent: &str) -> ToolCall {
    ToolCall {
        id: id.to_string(),
        name: "task".to_string(),
        args_json: serde_json::json!({
            "description": prompt,
            "prompt": prompt,
            "agent": agent,
        })
        .to_string(),
    }
}

/// A host whose registry contains the built components plus `alias` pointing at
/// the same binary as `molecule-agent`.
fn host_with_alias<M>(model: M, policy: SpawnPolicy, alias: &str) -> anyhow::Result<Host>
where
    M: molecule_host::hooks::ModelProvider + 'static,
{
    let mut registry = shared_registry()?;
    let bytes = agent_bytes().ok_or_else(|| anyhow::anyhow!("molecule-agent component missing"))?;
    let component = registry.component_from_bytes(&bytes)?;
    registry.insert(alias.to_string(), component);
    let config = HostConfig::new(registry)
        .limits(Limits {
            epoch_deadline: Duration::from_secs(600),
            memory_bytes: 512 * 1024 * 1024,
        })
        .model_provider(Arc::new(model))
        .spawn_policy(policy);
    Ok(Host::new(config))
}

#[tokio::test]
async fn test_parent_outcome_charges_the_child_usage() {
    let Some(bytes) = agent_bytes() else {
        eprintln!("skipping: molecule-agent component not built");
        return;
    };
    let model = ScriptedModel::new(vec![
        task_turn(vec![task_call("t1", "child-work", None)]),
        text_turn("parent done", usage(10, 2)),
    ])
    .routing(vec![(
        "child-work".to_string(),
        vec![text_turn("child done", usage(7, 3))],
    )]);
    let observer = model.clone();
    let host = host_with(
        model,
        SpawnPolicy {
            max_depth: 2,
            max_concurrency: 4,
        },
    )
    .expect("host");
    let dir = tempfile::tempdir().expect("tempdir");
    let outcome = host
        .run_agent(&bytes, workspace_in(dir.path()), request("parent-task", 2))
        .join()
        .await
        .expect("parent run");

    assert_eq!(outcome.status, Status::Completed);
    assert_eq!(outcome.usage.input_tokens, 17, "parent 10 + child 7");
    assert_eq!(outcome.usage.output_tokens, 5, "parent 2 + child 3");

    // The task tool's observation carries the child's own subtree usage, not
    // zeros and not the parent's running total.
    let parent_saw = observer.requests().iter().any(|r| {
        r.messages.iter().any(|m| {
            m.content.contains("child done")
                && m.content.contains("usage: 7 input tokens, 3 output tokens")
        })
    });
    assert!(parent_saw, "the parent must see the child's usage");
}

#[tokio::test]
async fn test_task_tool_is_advertised_only_above_zero_depth() {
    let Some(bytes) = agent_bytes() else {
        eprintln!("skipping: molecule-agent component not built");
        return;
    };
    let model = ScriptedModel::new(vec![text_turn("done", usage(1, 1))]);
    let observer = model.clone();
    let host = host_with(
        model,
        SpawnPolicy {
            max_depth: 2,
            max_concurrency: 4,
        },
    )
    .expect("host");
    let dir = tempfile::tempdir().expect("tempdir");
    host.run_agent(&bytes, workspace_in(dir.path()), request("advertise", 2))
        .join()
        .await
        .expect("run");

    let sent = observer.requests();
    let names: Vec<&str> = sent[0].tools.iter().map(|t| t.name.as_str()).collect();
    assert!(
        names.contains(&"task"),
        "depth 2 must advertise task: {names:?}"
    );
}

/// Counts `molecule:tools/call.list` calls across a parent and its children.
struct CountingLister {
    lists: Arc<std::sync::atomic::AtomicUsize>,
}

#[async_trait::async_trait]
impl molecule_host::hooks::ToolProvider for CountingLister {
    async fn list(&self) -> anyhow::Result<Vec<molecule_host::hooks::ToolSpec>> {
        self.lists.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(Vec::new())
    }

    async fn invoke(&self, _name: String, _args_json: String) -> anyhow::Result<String> {
        Err(anyhow::anyhow!("no embedder tools"))
    }
}

#[tokio::test]
async fn test_each_run_lists_the_embedder_tools_once_and_a_child_is_its_own_run() {
    let Some(bytes) = agent_bytes() else {
        eprintln!("skipping: molecule-agent component not built");
        return;
    };
    // Parent turn 1 spawns two children; each child answers once; the parent
    // then finishes. Three runs, so exactly three listings.
    let model = ScriptedModel::new(vec![
        task_turn(vec![
            task_call("t1", "child-a", None),
            task_call("t2", "child-b", None),
        ]),
        text_turn("parent done", usage(0, 0)),
    ])
    .routing(vec![
        (
            "child-a".to_string(),
            vec![text_turn("a done", usage(0, 0))],
        ),
        (
            "child-b".to_string(),
            vec![text_turn("b done", usage(0, 0))],
        ),
    ]);
    let lists = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let registry = shared_registry().expect("registry");
    let config = HostConfig::new(registry)
        .limits(Limits {
            epoch_deadline: Duration::from_secs(600),
            memory_bytes: 512 * 1024 * 1024,
        })
        .model_provider(Arc::new(model))
        .tool_provider(Arc::new(CountingLister {
            lists: lists.clone(),
        }))
        .spawn_policy(SpawnPolicy {
            max_depth: 2,
            max_concurrency: 4,
        });
    let dir = tempfile::tempdir().expect("tempdir");
    let outcome = Host::new(config)
        .run_agent(&bytes, workspace_in(dir.path()), request("parent-task", 2))
        .join()
        .await
        .expect("run");

    assert_eq!(outcome.status, Status::Completed);
    assert_eq!(
        lists.load(std::sync::atomic::Ordering::SeqCst),
        3,
        "one molecule:tools/call.list per run: the parent and each of its two children"
    );
}

#[tokio::test]
async fn test_task_tool_is_absent_at_zero_depth() {
    let Some(bytes) = agent_bytes() else {
        eprintln!("skipping: molecule-agent component not built");
        return;
    };
    let model = ScriptedModel::new(vec![text_turn("done", usage(1, 1))]);
    let observer = model.clone();
    let host = host_with(model, SpawnPolicy::default()).expect("host");
    let dir = tempfile::tempdir().expect("tempdir");
    host.run_agent(&bytes, workspace_in(dir.path()), request("no-depth", 0))
        .join()
        .await
        .expect("run");

    let sent = observer.requests();
    assert!(
        sent.iter()
            .all(|r| r.tools.iter().all(|t| t.name != "task")),
        "a run at depth 0 must never offer task"
    );
}

#[tokio::test]
async fn test_fan_out_of_three_runs_every_child_and_sums_their_usage() {
    let Some(bytes) = agent_bytes() else {
        eprintln!("skipping: molecule-agent component not built");
        return;
    };
    let model = ScriptedModel::new(vec![
        task_turn(vec![
            task_call("t1", "child-a", None),
            task_call("t2", "child-b", None),
            task_call("t3", "child-c", None),
        ]),
        text_turn("parent done", usage(10, 2)),
    ])
    .routing(vec![
        (
            "child-a".to_string(),
            vec![text_turn("answer a", usage(1, 1))],
        ),
        (
            "child-b".to_string(),
            vec![text_turn("answer b", usage(1, 1))],
        ),
        (
            "child-c".to_string(),
            vec![text_turn("answer c", usage(1, 1))],
        ),
    ]);
    let observer = model.clone();
    let host = host_with(
        model,
        SpawnPolicy {
            max_depth: 2,
            max_concurrency: 4,
        },
    )
    .expect("host");
    let dir = tempfile::tempdir().expect("tempdir");
    let outcome = host
        .run_agent(&bytes, workspace_in(dir.path()), request("fan-out", 2))
        .join()
        .await
        .expect("parent run");

    assert_eq!(outcome.status, Status::Completed);
    assert_eq!(
        outcome.usage.input_tokens, 13,
        "parent 10 + three children of 1"
    );
    assert_eq!(
        outcome.usage.output_tokens, 5,
        "parent 2 + three children of 1"
    );

    let firsts: Vec<String> = observer
        .requests()
        .iter()
        .filter_map(|r| {
            r.messages
                .iter()
                .find(|m| m.role == molecule_host::hooks::Role::User)
                .map(|m| m.content.clone())
        })
        .collect();
    for child in ["child-a", "child-b", "child-c"] {
        assert!(
            firsts.iter().any(|f| f == child),
            "every fan-out child must run: {firsts:?}"
        );
    }
}

/// Holds the first child's model turn open and records whether a second child
/// reaches the model. With a concurrency limit of one the second must stay
/// queued until the first completes.
struct GateFirstChild {
    inner: ScriptedModel,
    first_started: Arc<tokio::sync::Notify>,
    second_started: Arc<tokio::sync::Notify>,
    release_first: Arc<tokio::sync::Notify>,
}

#[async_trait::async_trait]
impl molecule_host::hooks::ModelProvider for GateFirstChild {
    async fn complete(
        &self,
        request: molecule_host::hooks::ChatRequest,
    ) -> anyhow::Result<Box<dyn molecule_host::hooks::ModelCompletionStream>> {
        let prompt = request
            .messages
            .iter()
            .find(|m| m.role == molecule_host::hooks::Role::User)
            .map(|m| m.content.clone())
            .unwrap_or_default();
        if prompt == "child-a" {
            self.first_started.notify_one();
            self.release_first.notified().await;
        } else if prompt == "child-b" {
            self.second_started.notify_one();
        }
        self.inner.complete(request).await
    }
}

#[tokio::test]
async fn test_concurrency_limit_of_one_still_completes_every_queued_child() {
    let Some(bytes) = agent_bytes() else {
        eprintln!("skipping: molecule-agent component not built");
        return;
    };
    let model = ScriptedModel::new(vec![
        task_turn(vec![
            task_call("t1", "child-a", None),
            task_call("t2", "child-b", None),
            task_call("t3", "child-c", None),
        ]),
        text_turn("parent done", usage(10, 2)),
    ])
    .routing(vec![
        (
            "child-a".to_string(),
            vec![text_turn("answer a", usage(1, 1))],
        ),
        (
            "child-b".to_string(),
            vec![text_turn("answer b", usage(1, 1))],
        ),
        (
            "child-c".to_string(),
            vec![text_turn("answer c", usage(1, 1))],
        ),
    ]);
    let first_started = Arc::new(tokio::sync::Notify::new());
    let second_started = Arc::new(tokio::sync::Notify::new());
    let release_first = Arc::new(tokio::sync::Notify::new());
    let model = GateFirstChild {
        inner: model,
        first_started: first_started.clone(),
        second_started: second_started.clone(),
        release_first: release_first.clone(),
    };
    let host = host_with(
        model,
        SpawnPolicy {
            max_depth: 2,
            max_concurrency: 1,
        },
    )
    .expect("host");
    let dir = tempfile::tempdir().expect("tempdir");
    let handle = host.run_agent(&bytes, workspace_in(dir.path()), request("queued", 2));
    tokio::time::timeout(Duration::from_secs(30), first_started.notified())
        .await
        .expect("the admitted child must reach the model");
    assert!(
        tokio::time::timeout(Duration::from_secs(1), second_started.notified())
            .await
            .is_err(),
        "a second child must stay queued while the only permit is held"
    );
    release_first.notify_one();
    let outcome = tokio::time::timeout(Duration::from_secs(30), handle.join())
        .await
        .expect("queued children must not deadlock")
        .expect("parent run");

    assert_eq!(outcome.status, Status::Completed);
    assert_eq!(
        outcome.usage.input_tokens, 13,
        "queued children must still all run to completion under a limit of one"
    );
}

#[tokio::test]
async fn test_a_child_spawns_a_child_under_a_concurrency_limit_of_one() {
    let Some(bytes) = agent_bytes() else {
        eprintln!("skipping: molecule-agent component not built");
        return;
    };
    let model = ScriptedModel::new(vec![
        task_turn(vec![task_call("t1", "mid-nested", None)]),
        text_turn("root done", usage(10, 2)),
    ])
    .routing(vec![
        (
            "mid-nested".to_string(),
            vec![
                task_turn(vec![task_call("t2", "leaf-nested", None)]),
                text_turn("mid done", usage(4, 1)),
            ],
        ),
        (
            "leaf-nested".to_string(),
            vec![text_turn("leaf answer", usage(2, 1))],
        ),
    ]);
    let observer = model.clone();
    let host = host_with(
        model,
        SpawnPolicy {
            max_depth: 3,
            max_concurrency: 1,
        },
    )
    .expect("host");
    let dir = tempfile::tempdir().expect("tempdir");
    let outcome = tokio::time::timeout(
        Duration::from_secs(120),
        host.run_agent(&bytes, workspace_in(dir.path()), request("nested", 3))
            .join(),
    )
    .await
    .expect("nested spawns must not deadlock while a parent waits on its child")
    .expect("root run");

    assert_eq!(outcome.status, Status::Completed);
    assert_eq!(outcome.usage.input_tokens, 16, "root 10 + mid 4 + leaf 2");
    assert_eq!(outcome.usage.output_tokens, 4, "root 2 + mid 1 + leaf 1");
    let sent = observer.requests();
    assert!(
        sent.iter()
            .any(|r| r.messages.iter().any(|m| m.content.contains("leaf answer"))),
        "the grandchild's answer must reach its parent's transcript"
    );
}

#[tokio::test]
async fn test_deepest_child_does_not_see_the_task_tool() {
    let Some(bytes) = agent_bytes() else {
        eprintln!("skipping: molecule-agent component not built");
        return;
    };
    let model = ScriptedModel::new(vec![
        task_turn(vec![task_call("t1", "child-deep", None)]),
        text_turn("parent done", usage(1, 1)),
    ])
    .routing(vec![(
        "child-deep".to_string(),
        vec![text_turn("child done", usage(1, 1))],
    )]);
    let observer = model.clone();
    let host = host_with(
        model,
        SpawnPolicy {
            max_depth: 1,
            max_concurrency: 4,
        },
    )
    .expect("host");
    let dir = tempfile::tempdir().expect("tempdir");
    host.run_agent(&bytes, workspace_in(dir.path()), request("depth-one", 1))
        .join()
        .await
        .expect("parent run");

    let requests = observer.requests();
    let child_request = requests
        .iter()
        .find(|r| {
            r.messages
                .iter()
                .find(|m| m.role == molecule_host::hooks::Role::User)
                .is_some_and(|m| m.content == "child-deep")
        })
        .expect("the child must send a model request");
    assert!(
        child_request.tools.iter().all(|t| t.name != "task"),
        "a child at zero remaining depth must not be offered task"
    );
    let parent_request = requests
        .iter()
        .find(|r| {
            r.messages
                .iter()
                .find(|m| m.role == molecule_host::hooks::Role::User)
                .is_some_and(|m| m.content == "depth-one")
        })
        .expect("the parent must send a model request");
    assert!(
        parent_request.tools.iter().any(|t| t.name == "task"),
        "the parent at depth 1 must still be offered task"
    );
}

#[tokio::test]
async fn test_read_only_child_cannot_write_to_the_workspace() {
    let Some(bytes) = agent_bytes() else {
        eprintln!("skipping: molecule-agent component not built");
        return;
    };
    let write_call = ToolCall {
        id: "w1".to_string(),
        name: "write_file".to_string(),
        args_json: serde_json::json!({"path": "child-wrote.txt", "content": "nope"}).to_string(),
    };
    let model = ScriptedModel::new(vec![
        task_turn(vec![task_call("t1", "child-writer", Some("read-only"))]),
        text_turn("parent done", usage(1, 1)),
    ])
    .routing(vec![(
        "child-writer".to_string(),
        vec![
            ScriptedTurn {
                deltas: Vec::new(),
                tool_calls: vec![write_call],
                text: String::new(),
                usage: usage(1, 1),
            },
            text_turn("child done", usage(1, 1)),
        ],
    )]);
    let host = host_with(
        model,
        SpawnPolicy {
            max_depth: 2,
            max_concurrency: 4,
        },
    )
    .expect("host");
    let dir = tempfile::tempdir().expect("tempdir");
    host.run_agent(&bytes, workspace_in(dir.path()), request("parent-ro", 2))
        .join()
        .await
        .expect("parent run");

    assert!(
        !dir.path().join("child-wrote.txt").exists(),
        "a read-only child must not create files in the parent's workspace"
    );
}

#[tokio::test]
async fn test_an_explicit_shared_child_can_write_the_parent_workspace() {
    let Some(bytes) = agent_bytes() else {
        eprintln!("skipping: molecule-agent component not built");
        return;
    };
    let write_call = ToolCall {
        id: "w1".to_string(),
        name: "write_file".to_string(),
        args_json: serde_json::json!({"path": "child-wrote.txt", "content": "yes"}).to_string(),
    };
    let model = ScriptedModel::new(vec![
        task_turn(vec![
            task_call("t1", "child-writer", Some("shared")),
            task_call("t2", "child-reader", Some("shared")),
        ]),
        text_turn("parent done", usage(1, 1)),
    ])
    .routing(vec![
        (
            "child-writer".to_string(),
            vec![
                ScriptedTurn {
                    deltas: Vec::new(),
                    tool_calls: vec![write_call],
                    text: String::new(),
                    usage: usage(1, 1),
                },
                text_turn("child wrote", usage(1, 1)),
            ],
        ),
        (
            "child-reader".to_string(),
            vec![text_turn("child read", usage(1, 1))],
        ),
    ]);
    let host = host_with(
        model,
        SpawnPolicy {
            max_depth: 2,
            max_concurrency: 4,
        },
    )
    .expect("host");
    let dir = tempfile::tempdir().expect("tempdir");
    host.run_agent(
        &bytes,
        workspace_in(dir.path()),
        request("parent-shared", 2),
    )
    .join()
    .await
    .expect("parent run");

    assert_eq!(
        std::fs::read_to_string(dir.path().join("child-wrote.txt"))
            .ok()
            .as_deref(),
        Some("yes"),
        "an explicit shared workspace must not be rewritten to read-only"
    );
}

/// A model that holds a named child's turn open until released, so a test can
/// cancel the parent while that child is provably in flight.
struct HoldChildModel {
    inner: ScriptedModel,
    child_key: String,
    started: Arc<tokio::sync::Notify>,
    release: Arc<tokio::sync::Notify>,
    /// Fires only if the held child actually resumes after release.
    resumed: Arc<tokio::sync::Notify>,
}

#[async_trait::async_trait]
impl molecule_host::hooks::ModelProvider for HoldChildModel {
    async fn complete(
        &self,
        request: molecule_host::hooks::ChatRequest,
    ) -> anyhow::Result<Box<dyn molecule_host::hooks::ModelCompletionStream>> {
        let is_child = request
            .messages
            .iter()
            .find(|m| m.role == molecule_host::hooks::Role::User)
            .is_some_and(|m| m.content == self.child_key);
        let stream = self.inner.complete(request).await?;
        if is_child {
            self.started.notify_one();
            self.release.notified().await;
            self.resumed.notify_one();
        }
        Ok(stream)
    }
}

#[tokio::test]
async fn test_cancelling_the_parent_stops_a_child_in_flight() {
    let Some(bytes) = agent_bytes() else {
        eprintln!("skipping: molecule-agent component not built");
        return;
    };
    let model = ScriptedModel::new(vec![
        task_turn(vec![task_call("t1", "child-mid", None)]),
        text_turn("parent done", usage(1, 1)),
    ])
    .routing(vec![
        (
            "child-mid".to_string(),
            vec![
                ScriptedTurn {
                    usage: usage(7, 3),
                    ..task_turn(vec![task_call("t2", "child-slow", None)])
                },
                text_turn("mid done", usage(1, 1)),
            ],
        ),
        (
            "child-slow".to_string(),
            vec![text_turn("grandchild done", usage(1, 1))],
        ),
    ]);
    let started = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    let resumed = Arc::new(tokio::sync::Notify::new());
    let holding = HoldChildModel {
        inner: model,
        child_key: "child-slow".to_string(),
        started: started.clone(),
        release: release.clone(),
        resumed: resumed.clone(),
    };
    let host = host_with(
        holding,
        SpawnPolicy {
            max_depth: 3,
            max_concurrency: 4,
        },
    )
    .expect("host");
    let dir = tempfile::tempdir().expect("tempdir");

    let handle = host.run_agent(
        &bytes,
        workspace_in(dir.path()),
        request("parent-cancel", 3),
    );
    started.notified().await;
    handle.cancel("stop now");
    let outcome = tokio::time::timeout(Duration::from_secs(30), handle.join())
        .await
        .expect("a canceled parent must not wait out a grandchild")
        .expect("parent run");
    assert_eq!(
        outcome.usage.input_tokens, 7,
        "retain the aborted child's billed turn"
    );
    assert_eq!(outcome.usage.output_tokens, 3);
    // The held child is aborted with the parent, so releasing it now must not
    // resume it: only a still-live task could wake and reach this notify.
    release.notify_one();
    assert_ne!(
        outcome.status,
        Status::Completed,
        "a parent canceled while a grandchild is in flight must not complete"
    );
    assert!(
        tokio::time::timeout(Duration::from_millis(500), resumed.notified())
            .await
            .is_err(),
        "canceling the parent must abort the grandchild, not just its parent"
    );
}

#[tokio::test]
async fn test_child_events_are_tagged_with_their_path() {
    let Some(bytes) = agent_bytes() else {
        eprintln!("skipping: molecule-agent component not built");
        return;
    };
    // A text-only turn emits nothing: the agent forwards streamed deltas and
    // plan updates, not the finished message. Each child must stream a delta
    // for its path to be observable.
    let streamed = |text: &str| ScriptedTurn {
        deltas: vec![molecule_host::hooks::ModelDelta {
            block: 0,
            kind: molecule_host::bindings::molecule::model::chat::DeltaKind::Text,
            text: text.to_string(),
        }],
        tool_calls: Vec::new(),
        text: text.to_string(),
        usage: usage(1, 1),
    };
    let model = ScriptedModel::new(vec![
        task_turn(vec![
            task_call("t1", "child-a", None),
            task_call("t2", "child-b", None),
        ]),
        text_turn("parent done", usage(1, 1)),
    ])
    .routing(vec![
        ("child-a".to_string(), vec![streamed("answer a")]),
        ("child-b".to_string(), vec![streamed("answer b")]),
    ]);
    let host = host_with(
        model,
        SpawnPolicy {
            max_depth: 2,
            max_concurrency: 4,
        },
    )
    .expect("host");
    let dir = tempfile::tempdir().expect("tempdir");
    let handle = host.run_agent(
        &bytes,
        workspace_in(dir.path()),
        request("parent-events", 2),
    );
    let mut events = handle.events();
    let mut child_paths = Vec::new();
    while let Some(tagged) = events.next().await {
        if tagged.path != "root" {
            child_paths.push(tagged.path);
        }
    }
    handle.join().await.expect("parent run");

    assert!(
        child_paths.iter().any(|p| p == "root/child-0"),
        "the first child must emit under root/child-0: {child_paths:?}"
    );
    assert!(
        child_paths.iter().any(|p| p == "root/child-1"),
        "the second child must emit under root/child-1: {child_paths:?}"
    );
}

#[tokio::test]
async fn test_a_subpath_outside_the_parent_workspace_is_rejected() {
    let Some(bytes) = agent_bytes() else {
        eprintln!("skipping: molecule-agent component not built");
        return;
    };
    let widening = ToolCall {
        id: "t1".to_string(),
        name: "task".to_string(),
        args_json: serde_json::json!({
            "description": "escape",
            "prompt": "child-wide",
            "subpath": "../escape",
        })
        .to_string(),
    };
    let model = ScriptedModel::new(vec![
        task_turn(vec![widening]),
        text_turn("parent done", usage(1, 1)),
    ])
    .routing(vec![(
        "child-wide".to_string(),
        vec![text_turn("should not run", usage(9, 9))],
    )]);
    let observer = model.clone();
    let host = host_with(
        model,
        SpawnPolicy {
            max_depth: 2,
            max_concurrency: 4,
        },
    )
    .expect("host");
    let dir = tempfile::tempdir().expect("tempdir");
    let outcome = host
        .run_agent(&bytes, workspace_in(dir.path()), request("parent-wide", 2))
        .join()
        .await
        .expect("parent run");

    assert_eq!(
        (outcome.usage.input_tokens, outcome.usage.output_tokens),
        (1, 1),
        "a refused spawn must not charge a child that never started"
    );
    assert!(
        observer.requests().iter().all(|r| {
            r.messages
                .iter()
                .find(|m| m.role == molecule_host::hooks::Role::User)
                .is_none_or(|m| m.content != "child-wide")
        }),
        "a child whose subpath escapes the workspace must never start"
    );
    let parent_saw = observer
        .requests()
        .iter()
        .flat_map(|r| r.messages.iter())
        .any(|m| m.content.contains("subpath") || m.content.contains("escape"));
    assert!(
        parent_saw,
        "the parent must see the widening refusal as the task observation"
    );
}

#[tokio::test]
async fn test_child_deadline_is_capped_at_the_parent_remaining() {
    let Some(bytes) = agent_bytes() else {
        eprintln!("skipping: molecule-agent component not built");
        return;
    };
    let model = ScriptedModel::new(vec![
        task_turn(vec![task_call("t1", "child-deadline", None)]),
        text_turn("parent done", usage(1, 1)),
    ])
    .routing(vec![(
        "child-deadline".to_string(),
        vec![text_turn("child done", usage(1, 1))],
    )]);
    let host = host_with(
        model,
        SpawnPolicy {
            max_depth: 2,
            max_concurrency: 4,
        },
    )
    .expect("host");
    let dir = tempfile::tempdir().expect("tempdir");
    let mut req = request("parent-deadline", 2);
    req.config.limits.deadline_ms = 30_000;
    let handle = host.run_agent(&bytes, workspace_in(dir.path()), req);
    // The parent pushes the child's deadline when it spawns, before the child
    // task starts; wait for that spawn rather than racing the join.
    let deadlines = tokio::time::timeout(Duration::from_secs(60), async {
        loop {
            let deadlines = handle.child_deadlines();
            if !deadlines.is_empty() {
                break deadlines;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("the parent must spawn a child");
    handle.join().await.expect("parent run");

    // The host epoch is 600s; the parent's own budget is 30s. The child inherits
    // the parent's remaining budget, never the host epoch.
    assert_eq!(deadlines.len(), 1, "the parent spawned exactly one child");
    assert!(
        deadlines[0] <= 30_000,
        "child deadline {}ms must not exceed the parent's 30000ms",
        deadlines[0]
    );
}

#[tokio::test]
async fn test_a_named_agent_runs_and_an_unknown_one_is_refused() {
    let Some(bytes) = agent_bytes() else {
        eprintln!("skipping: molecule-agent component not built");
        return;
    };
    let model = ScriptedModel::new(vec![
        task_turn(vec![
            task_call_agent("t1", "child-named", "alias-agent"),
            task_call_agent("t2", "child-missing", "no-such-agent"),
        ]),
        text_turn("parent done", usage(1, 1)),
    ])
    .routing(vec![(
        "child-named".to_string(),
        vec![text_turn("named answer", usage(3, 2))],
    )]);
    let observer = model.clone();
    let host = host_with_alias(
        model,
        SpawnPolicy {
            max_depth: 2,
            max_concurrency: 4,
        },
        "alias-agent",
    )
    .expect("host");
    let dir = tempfile::tempdir().expect("tempdir");
    let outcome = host
        .run_agent(&bytes, workspace_in(dir.path()), request("parent-named", 2))
        .join()
        .await
        .expect("parent run");

    assert_eq!(outcome.status, Status::Completed);
    assert_eq!(
        (outcome.usage.input_tokens, outcome.usage.output_tokens),
        (4, 3),
        "the named child's usage is charged and the unknown agent never runs"
    );
    assert!(
        observer
            .requests()
            .iter()
            .any(|r| r.messages.iter().any(|m| m.content == "child-named")),
        "the registered agent must run"
    );
    assert!(
        observer
            .requests()
            .iter()
            .all(|r| r.messages.iter().all(|m| m.content != "child-missing")),
        "an unknown agent must be refused before it starts"
    );
    let parent_saw = observer
        .requests()
        .iter()
        .flat_map(|r| r.messages.iter())
        .any(|m| m.content.contains("unknown agent"));
    assert!(
        parent_saw,
        "the parent must see the unknown-agent refusal as the task observation"
    );
}

#[tokio::test]
async fn test_a_scratch_child_writes_its_own_directory_not_the_parents() {
    let Some(bytes) = agent_bytes() else {
        eprintln!("skipping: molecule-agent component not built");
        return;
    };
    let write_call = ToolCall {
        id: "w1".to_string(),
        name: "write_file".to_string(),
        args_json: serde_json::json!({"path": "scratch-note.txt", "content": "mine"}).to_string(),
    };
    let model = ScriptedModel::new(vec![
        task_turn(vec![task_call("t1", "child-scratch", Some("scratch"))]),
        text_turn("parent done", usage(1, 1)),
    ])
    .routing(vec![(
        "child-scratch".to_string(),
        vec![
            ScriptedTurn {
                deltas: Vec::new(),
                tool_calls: vec![write_call],
                text: String::new(),
                usage: usage(1, 1),
            },
            text_turn("child done", usage(1, 1)),
        ],
    )]);
    let observer = model.clone();
    let host = host_with(
        model,
        SpawnPolicy {
            max_depth: 2,
            max_concurrency: 4,
        },
    )
    .expect("host");
    let dir = tempfile::tempdir().expect("tempdir");
    let outcome = host
        .run_agent(
            &bytes,
            workspace_in(dir.path()),
            request("parent-scratch", 2),
        )
        .join()
        .await
        .expect("parent run");

    assert_eq!(outcome.status, Status::Completed);
    assert!(
        !dir.path().join("scratch-note.txt").exists(),
        "a scratch child must not write into the parent's workspace"
    );
    let parent_saw = observer.requests().iter().any(|r| {
        r.messages
            .iter()
            .any(|m| m.content.contains("wrote") && m.content.contains("scratch-note.txt"))
    });
    assert!(
        parent_saw,
        "the scratch child's write must succeed inside its own directory"
    );
}

#[tokio::test]
async fn test_child_deadline_drops_stalled_import_and_releases_permit() {
    let Some(bytes) = agent_bytes() else { return };
    let registry = shared_registry().expect("registry");
    let started = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    let resumed = Arc::new(tokio::sync::Notify::new());
    let model = HoldChildModel {
        inner: ScriptedModel::new(vec![text_turn("never returned", usage(1, 1))]),
        child_key: "stalled".to_string(),
        started: started.clone(),
        release: release.clone(),
        resumed: resumed.clone(),
    };
    let dir = tempfile::tempdir().expect("tempdir");
    let config = HostConfig::new(registry.clone())
        .model_provider(Arc::new(model))
        .spawn_policy(SpawnPolicy {
            max_depth: 2,
            max_concurrency: 1,
        });
    let mut parent_state =
        molecule_host::linker::RunState::from_config(&config, workspace_in(dir.path()), "root");
    parent_state.agent_config = Some(request("parent", 2).config);
    let parent = Arc::new(parent_state);
    parent
        .agent_component
        .set(registry.component_from_bytes(&bytes).expect("component"))
        .expect("parent component");
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    let child = molecule_host::spawn::spawn_child(
        &parent,
        molecule_host::bindings::molecule::agent::spawn::SpawnRequest {
            description: "stalled import".to_string(),
            prompt: "stalled".to_string(),
            agent: None,
            workspace: None,
            subpath: None,
        },
        deadline,
        1,
    )
    .await
    .expect("spawn");
    tokio::time::timeout(Duration::from_secs(4), started.notified())
        .await
        .expect("child reached host import before deadline");
    assert_eq!(parent.concurrency.available_permits(), 0);
    let error = tokio::time::timeout(Duration::from_secs(8), child.wait())
        .await
        .expect("child must stop without reaching the parent's host deadline")
        .expect_err("stalled child must expire");
    assert!(error.contains("deadline"), "{error}");
    assert_eq!(parent.concurrency.available_permits(), 1);
    release.notify_one();
    assert!(
        tokio::time::timeout(Duration::from_millis(100), resumed.notified())
            .await
            .is_err()
    );
}

#[tokio::test]
async fn child_inherits_action_space_cache_key_and_turn_cap() {
    let Some(bytes) = agent_bytes() else { return };
    for (child_cap, expected_turns) in [(None, 3), (Some(2), 2)] {
        let mut child_turns = Vec::new();
        for i in 0..5 {
            child_turns.push(ScriptedTurn {
                tool_calls: vec![ToolCall {
                    id: format!("child-{i}"),
                    name: format!("missing_{i}"),
                    args_json: "{}".into(),
                }],
                ..Default::default()
            });
        }
        child_turns.push(text_turn("child final", usage(0, 0)));
        let model = ScriptedModel::new(vec![
            task_turn(vec![task_call("task-1", "child-inherit", None)]),
            text_turn("parent final", usage(0, 0)),
        ])
        .routing(vec![("child-inherit".into(), child_turns)]);
        let observer = model.clone();
        let host = host_with(
            model,
            SpawnPolicy {
                max_depth: 1,
                max_concurrency: 1,
            },
        )
        .expect("host");
        let dir = tempfile::tempdir().expect("tempdir");
        let mut req = request("parent-inherit", 1);
        req.config.action_space = ActionSpace::Bash;
        req.config.limits.max_turns = 3;
        req.config.limits.child_max_turns = child_cap;
        req.config.limits.context_window = 32_768;
        req.config.cache_key = Some("shared-cache-key".into());
        host.run_agent(&bytes, workspace_in(dir.path()), req)
            .join()
            .await
            .expect("run");
        let requests = observer.requests();
        let child: Vec<_> = requests
            .iter()
            .filter(|r| {
                r.messages.iter().any(|m| {
                    m.role == molecule_host::hooks::Role::User
                        && m.content.contains("child-inherit")
                })
            })
            .collect();
        assert!(!child.is_empty());
        assert!(
            child
                .iter()
                .all(|r| r.cache_key.as_deref() == Some("shared-cache-key"))
        );
        assert!(child[0].tools.iter().any(|t| t.name == "bash"));
        assert!(!child[0].tools.iter().any(|t| t.name == "read_file"));
        let ordinary = child
            .iter()
            .filter(|r| matches!(r.tool_choice, molecule_host::hooks::ToolChoice::Auto))
            .count();
        assert_eq!(ordinary, expected_turns, "child max turns: {child_cap:?}");
    }
}

#[tokio::test]
async fn role_provider_isolates_child_and_preserves_accounting() -> anyhow::Result<()> {
    let Some(bytes) = agent_bytes() else {
        return Ok(());
    };
    let parent = ScriptedModel::new(vec![
        task_turn(vec![task_call("t1", "child-work", None)]),
        text_turn("parent done", usage(10, 2)),
    ]);
    let child = ScriptedModel::new(vec![text_turn("child done", usage(7, 3))]);
    let host = host_with(
        parent.clone(),
        SpawnPolicy {
            max_depth: 2,
            max_concurrency: 4,
        },
    )?;
    let host = Host::new(
        host.config()
            .clone()
            .subagent_provider(Arc::new(child.clone())),
    );
    let dir = tempfile::tempdir()?;
    let outcome = host
        .run_agent(&bytes, workspace_in(dir.path()), request("parent-task", 2))
        .join()
        .await?;
    assert_eq!(outcome.answer, "parent done");
    assert_eq!(parent.requests().len(), 2);
    assert_eq!(child.requests().len(), 1);
    assert_eq!(outcome.usage.input_tokens, 17);
    Ok(())
}
