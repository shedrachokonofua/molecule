//! The stock agent running through an in-process wash-runtime host.
//! Missing components skip unless `MOLECULE_REQUIRE_COMPONENTS=1`.
use molecule_host::hooks::{
    ActionSpace, AgentConfig, AgentLimits, HostConfig, RunRequest, Status, ToolCall,
};
use molecule_host::limits::Limits;
use molecule_host::registry::Registry;
use molecule_host::testing::{ScriptedModel, ScriptedTurn, require_component};
use molecule_host::workspace::{Workspace, WorkspaceMode};
use molecule_wasmcloud::MoleculePlugin;
use std::sync::Arc;
use wash_runtime::host::HostApi;
use wash_runtime::types::{
    HostPathVolume, LocalResources, Volume, VolumeMount, VolumeType, Workload,
    WorkloadStartRequest, WorkloadState,
};
use wash_runtime::wit::WitInterface;
use wasmtime::component::Component;

fn turn(name: &str, args: &str) -> ScriptedTurn {
    ScriptedTurn {
        deltas: Vec::new(),
        tool_calls: vec![ToolCall {
            id: format!("id-{name}"),
            name: name.into(),
            args_json: args.into(),
        }],
        text: String::new(),
        usage: molecule_host::hooks::Usage {
            input_tokens: 0,
            output_tokens: 0,
            cached_input_tokens: None,
        },
    }
}
fn text(text: &str) -> ScriptedTurn {
    ScriptedTurn {
        deltas: Vec::new(),
        tool_calls: Vec::new(),
        text: text.into(),
        usage: molecule_host::hooks::Usage {
            input_tokens: 0,
            output_tokens: 0,
            cached_input_tokens: None,
        },
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn wash_runtime_runs_the_agent_through_one_work_directory() -> anyhow::Result<()> {
    let Some(bytes) = require_component("molecule-agent") else {
        return Ok(());
    };
    let inspection = wasmtime::Engine::new(wasmtime::Config::new().epoch_interruption(true))?;
    let component = Component::from_binary(&inspection, &bytes)?;
    let ty = component.component_type();
    let interfaces = ty
        .imports(&inspection)
        .chain(ty.exports(&inspection))
        .map(|(name, _)| name.to_owned())
        .collect::<Vec<_>>();
    let imports = ty
        .imports(&inspection)
        .map(|(name, _)| name.to_owned())
        .collect::<Vec<_>>();
    assert!(
        interfaces
            .iter()
            .any(|name| name.starts_with("molecule:agent/run")),
        "{interfaces:?}"
    );
    assert!(
        imports
            .iter()
            .all(|name| !name.contains("wasi:sockets") && !name.contains("wasi:http")),
        "{imports:?}"
    );

    let root = tempfile::tempdir()?;
    std::fs::write(root.path().join("before.txt"), "old")?;
    let plugin = Arc::new(MoleculePlugin::new(
        HostConfig::new(Registry::load(
            &molecule_host::testing::components_dir().unwrap(),
        )?)
        .limits(Limits {
            epoch_deadline: std::time::Duration::from_secs(600),
            memory_bytes: 512 * 1024 * 1024,
        })
        .model_provider(Arc::new(ScriptedModel::new(vec![
            turn("read_file", r#"{"path":"before.txt"}"#),
            turn(
                "edit_file",
                r#"{"path":"before.txt","old":"old","new":"new"}"#,
            ),
            text("fixed"),
        ]))),
    ));
    let host = wash_runtime::host::Host::builder()
        .with_engine(wash_runtime::engine::Engine::builder().build()?)
        .with_plugin(plugin.clone())?
        .build()?;
    let workload_id = "agent-1";
    let host_interfaces = interfaces
        .iter()
        .map(|name| WitInterface::from(name.as_str()))
        .collect();
    let started = host
        .workload_start(WorkloadStartRequest {
            workload_id: workload_id.into(),
            workload: Workload {
                namespace: "molecule".into(),
                name: "agent".into(),
                annotations: Default::default(),
                service: None,
                components: vec![wash_runtime::types::Component {
                    name: "molecule-agent".into(),
                    bytes: bytes.into(),
                    local_resources: LocalResources {
                        volume_mounts: vec![VolumeMount {
                            name: "work".into(),
                            mount_path: "/work".into(),
                            read_only: false,
                        }],
                        ..Default::default()
                    },
                    ..Default::default()
                }],
                host_interfaces,
                volumes: vec![Volume {
                    name: "work".into(),
                    volume_type: VolumeType::HostPath(HostPathVolume {
                        local_path: root.path().to_str().unwrap().into(),
                    }),
                }],
            },
        })
        .await?;
    anyhow::ensure!(
        started.workload_status.workload_state == WorkloadState::Running,
        "workload did not start: {}",
        started.workload_status.message
    );
    let outcome = plugin
        .run(
            workload_id,
            Workspace::new(root.path().to_path_buf(), WorkspaceMode::ReadWrite),
            RunRequest {
                input: "fix the file".into(),
                config: AgentConfig {
                    system_prompt: "edit carefully".into(),
                    action_space: ActionSpace::Tools,
                    shell_enabled: true,
                    limits: AgentLimits {
                        max_turns: 12,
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
            },
            Arc::new(molecule_host::hooks::EmptyControlSource),
        )
        .await?;
    assert_eq!(outcome.status, Status::Completed);
    assert_eq!(outcome.answer, "fixed");
    assert_eq!(
        std::fs::read_to_string(root.path().join("before.txt"))?,
        "new"
    );
    let other = tempfile::tempdir()?;
    let error = plugin
        .run(
            workload_id,
            Workspace::new(other.path().to_path_buf(), WorkspaceMode::ReadWrite),
            RunRequest {
                input: "again".into(),
                config: AgentConfig {
                    system_prompt: "edit carefully".into(),
                    action_space: ActionSpace::Tools,
                    shell_enabled: true,
                    limits: AgentLimits {
                        max_turns: 12,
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
            },
            Arc::new(molecule_host::hooks::EmptyControlSource),
        )
        .await
        .unwrap_err();
    assert!(error.to_string().contains("does not match"), "{error:#}");
    Ok(())
}
