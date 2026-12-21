//! Measures host VmRSS across 0, 1, 10, 50, 100, 250, 500, and 1,000
//! concurrently active `molecule-agent.wasm` instances parked mid-turn
//! awaiting a mock model (zero LLM API calls / zero token cost).

use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use molecule_host::hooks::{
    ActionSpace, AgentConfig, AgentLimits, ChatRequest, Completion, HostConfig, Message,
    ModelCompletionStream, ModelDelta, ModelProvider, Role, RunRequest, Usage,
};
use molecule_host::limits::Limits;
use molecule_host::registry::Registry;
use molecule_host::run::Host;
use molecule_host::testing::components_dir;
use molecule_host::workspace::{Workspace, WorkspaceMode};
use tokio::sync::watch;

struct BarrierModel {
    entered_tx: watch::Sender<usize>,
    release_rx: watch::Receiver<bool>,
}

struct BarrierStream {
    release_rx: watch::Receiver<bool>,
}

#[async_trait]
impl ModelProvider for BarrierModel {
    async fn complete(
        &self,
        _request: ChatRequest,
    ) -> anyhow::Result<Box<dyn ModelCompletionStream>> {
        self.entered_tx.send_modify(|n| *n += 1);
        Ok(Box::new(BarrierStream {
            release_rx: self.release_rx.clone(),
        }))
    }
}

#[async_trait]
impl ModelCompletionStream for BarrierStream {
    async fn next_delta(&mut self) -> anyhow::Result<Option<ModelDelta>> {
        let _ = self.release_rx.wait_for(|&released| released).await;
        Ok(None)
    }

    async fn finish(&mut self) -> anyhow::Result<Completion> {
        Ok(Completion {
            id: "mock".to_owned(),
            message: Message {
                role: Role::Assistant,
                content: "ok".to_owned(),
                blocks: Vec::new(),
                reasoning: None,
                reasoning_blocks_json: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
                is_error: false,
            },
            usage: Usage {
                input_tokens: 1,
                output_tokens: 1,
                cached_input_tokens: None,
            },
        })
    }
}

fn rss_mib() -> f64 {
    let status = std::fs::read_to_string("/proc/self/status").expect("read /proc/self/status");
    let line = status
        .lines()
        .find(|line| line.starts_with("VmRSS:"))
        .expect("VmRSS in /proc/self/status");
    let kib: f64 = line
        .trim_start_matches("VmRSS:")
        .trim()
        .trim_end_matches("kB")
        .trim()
        .parse()
        .expect("parse VmRSS");
    kib / 1024.0
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let dir = components_dir().ok_or_else(|| anyhow::anyhow!("components directory missing"))?;
    let agent_bytes = Arc::new(std::fs::read(dir.join("molecule-agent.wasm"))?);
    let registry = Registry::load(&dir)?;
    let idle_rss = rss_mib();
    println!("idle_host_mib={idle_rss:.2}");

    let tmp = tempfile::tempdir()?;
    for n in [1usize, 10, 50, 100, 250, 500, 1000] {
        let (entered_tx, mut entered_rx) = watch::channel(0usize);
        let (release_tx, release_rx) = watch::channel(false);
        let model = Arc::new(BarrierModel {
            entered_tx,
            release_rx,
        });
        let host = Host::new(
            HostConfig::new(registry.clone())
                .limits(Limits {
                    epoch_deadline: Duration::from_secs(60),
                    memory_bytes: 512 * 1024 * 1024,
                })
                .model_provider(model),
        );

        let t0 = Instant::now();
        let mut handles = Vec::with_capacity(n);
        for i in 0..n {
            let ws_dir = tmp.path().join(format!("ws-{n}-{i}"));
            std::fs::create_dir_all(&ws_dir)?;
            let ws = Workspace::new(ws_dir, WorkspaceMode::ReadWrite);
            let req = RunRequest {
                input: format!("task {i}"),
                config: AgentConfig {
                    system_prompt: "You are a helpful assistant.".to_owned(),
                    action_space: ActionSpace::Tools,
                    shell_enabled: true,
                    limits: AgentLimits {
                        max_turns: 4,
                        deadline_ms: 60_000,
                        context_window: 200_000,
                        spawn_depth_remaining: 0,
                        spawn_max_concurrency: 1,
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
            handles.push(host.run_agent(&agent_bytes, ws, req));
        }

        entered_rx.wait_for(|&c| c == n).await?;
        let ready_ms = t0.elapsed().as_millis();
        let active_rss = rss_mib();
        let delta = active_rss - idle_rss;
        let per_agent = delta / n as f64;
        println!(
            "concurrent={n:>4}  ready_ms={ready_ms:>5}  total_rss_mib={active_rss:>7.2}  delta_mib={delta:>7.2}  per_agent_mib={per_agent:.2}"
        );

        let _ = release_tx.send(true);
        for h in handles {
            let out = h.join().await?;
            assert_eq!(out.answer, "ok");
        }
        drop(host);
    }

    let after_rss = rss_mib();
    println!("after_drop_mib={after_rss:.2}");
    Ok(())
}
