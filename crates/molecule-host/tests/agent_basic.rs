//! End-to-end runs of the stock `molecule-agent` component through the host.
//!
//! These skip when the components are not built. Set
//! `MOLECULE_REQUIRE_COMPONENTS=1` to make a missing component a failure.
//! Build them with `bash commands/coreutils/build.sh` and
//! `bash agents/molecule-agent/build.sh`.

use molecule_host::hooks::{
    ActionSpace, AgentConfig, AgentLimits, HostConfig, RunRequest, Status,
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
    RunRequest {
        input: input.to_string(),
        config: AgentConfig {
            system_prompt: "You are a careful coding agent.".to_string(),
            action_space,
            limits: AgentLimits {
                max_turns: 12,
                deadline_ms: 60_000,
                context_window: 100_000,
                spawn_depth_remaining: 0,
                spawn_max_concurrency: 0,
            },
            answer_schema: None,
            plan: false,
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
            epoch_deadline: Duration::from_secs(60),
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

    let handle = host.run_agent(&bytes, workspace_in(dir.path()), request("say done", ActionSpace::Tools));
    let outcome = handle.join().await?;

    assert_eq!(outcome.status, Status::Completed);
    assert_eq!(outcome.answer, "all done");
    assert_eq!(model.requests().len(), 1, "one model call for one final turn");
    Ok(())
}
