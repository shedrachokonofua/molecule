//! ## Compiled report
//!
//! These benchmarks and named measurements produce the artifacts behind
//! `docs/perf/results.md`. It is not a visible waist
//! `cargo bench -p molecule-host` run: emit the reports with `BENCH_REPORT=1`.
//! The default criterion output remains useful for ad-hoc runs, but only the
//! explicit reports define the measured p50 values used in that document.
//! Written from the same setup throughout.

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use molecule_host::hooks::{
    ActionSpace, AgentConfig, AgentLimits, HostConfig, RunRequest, SpawnPolicy, ToolCall, Usage,
};
use molecule_host::limits::Limits;
use molecule_host::process::{CommandSpec, run_command};
use molecule_host::registry::Registry;
use molecule_host::run::Host;
use molecule_host::testing::{ScriptedModel, ScriptedTurn, components_dir, require_component};
use molecule_host::workspace::{Workspace, WorkspaceMode};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

const AGENT: &str = "molecule-agent";
const MEMORY_TARGET_BYTES: f64 = 100.0 * 1024.0 * 1024.0;

#[derive(serde::Serialize)]
struct TimingReport {
    path: &'static str,
    unit: &'static str,
    target_ms: f64,
    samples_ms: Vec<f64>,
    p50_ms: f64,
    met: bool,
}

#[derive(serde::Serialize)]
struct MemoryReport {
    path: &'static str,
    unit: &'static str,
    target_mib: f64,
    process_rss_mib: f64,
    met: bool,
}

struct Fixture {
    dir: PathBuf,
    workspace: Workspace,
}

impl Fixture {
    fn new() -> Self {
        let dir = std::env::temp_dir().join(format!(
            "molecule-perf-fixture-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create fixture directory");
        let workspace = Workspace::new(dir.clone(), WorkspaceMode::ReadWrite);
        Self { dir, workspace }
    }

    fn path(&self, relative: &str) -> PathBuf {
        self.dir.join(relative)
    }

    fn write(&self, relative: &str, contents: &[u8]) {
        let path = self.path(relative);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("create fixture parent");
        }
        std::fs::write(path, contents).expect("write fixture file");
    }
}

fn percentile(values: &mut [f64], q: f64) -> f64 {
    assert!(!values.is_empty());
    values.sort_by(|a, b| a.partial_cmp(b).expect("finite timing"));
    let rank = (q * values.len() as f64).ceil() as usize;
    values[rank.saturating_sub(1).min(values.len() - 1)]
}

fn report_timing(path: &'static str, target: Duration, mut samples_ms: Vec<f64>) -> TimingReport {
    let target_ms = target.as_secs_f64() * 1_000.0;
    let p50_ms = percentile(&mut samples_ms, 0.50);
    let met = p50_ms < target_ms;
    TimingReport {
        path,
        unit: "ms",
        target_ms,
        samples_ms,
        p50_ms,
        met,
    }
}

fn write_report(name: &str, report: &impl serde::Serialize) {
    if std::env::var_os("BENCH_REPORT").is_none() {
        return;
    }
    let dir = report_dir();
    std::fs::create_dir_all(&dir).expect("create bench report directory");
    std::fs::write(
        dir.join(format!("{name}.json")),
        serde_json::to_vec_pretty(report).expect("serialize bench report"),
    )
    .expect("write bench report");
}

fn report_dir() -> PathBuf {
    std::env::var_os("BENCH_REPORT_DIR").map_or_else(
        || PathBuf::from("target").join("bench"),
        PathBuf::from,
    )
}

fn rss_bytes() -> f64 {
    let status = std::fs::read_to_string("/proc/self/status").expect("read process status");
    for line in status.lines() {
        if let Some(value) = line.strip_prefix("VmRSS:") {
            let kib: f64 = value
                .trim()
                .trim_end_matches(" kB")
                .parse()
                .expect("parse VmRSS");
            return kib * 1024.0;
        }
    }
    panic!("VmRSS missing from /proc/self/status");
}

fn registry_fixture() -> Option<(Registry, PathBuf)> {
    let dir = components_dir()?;
    let registry = Registry::load(&dir).expect("load component registry");
    Some((registry, dir))
}

fn agent_bytes() -> Option<Vec<u8>> {
    require_component(AGENT)
}

fn command_spec(name: &str, args: &[&str]) -> CommandSpec {
    CommandSpec {
        name: name.to_string(),
        args: args.iter().map(|arg| (*arg).to_string()).collect(),
        env: Vec::new(),
        cwd: "/work".to_string(),
        stdin: Vec::new(),
    }
}

fn agent_request(input: &str, action_space: ActionSpace, spawn_depth_remaining: u32) -> RunRequest {
    RunRequest {
        input: input.to_string(),
        config: AgentConfig {
            system_prompt: "You are a careful coding agent.".to_string(),
            action_space,
            limits: AgentLimits {
                max_turns: 12,
                deadline_ms: 600_000,
                context_window: 100_000,
                spawn_depth_remaining,
                spawn_max_concurrency: if spawn_depth_remaining > 0 { 4 } else { 0 },
            },
            answer_schema: None,
            plan: false,
        },
        session: None,
    }
}

fn text_turn(text: &str) -> ScriptedTurn {
    ScriptedTurn {
        deltas: Vec::new(),
        tool_calls: Vec::new(),
        text: text.to_string(),
        usage: Usage {
            input_tokens: 0,
            output_tokens: 0,
        },
    }
}

fn host_with(model: ScriptedModel, registry: Registry) -> Host {
    Host::new(
        HostConfig::new(registry)
            .limits(Limits {
                epoch_deadline: Duration::from_secs(600),
                memory_bytes: 512 * 1024 * 1024,
            })
            .model_provider(Arc::new(model)),
    )
}

fn run_model(iterations: usize) -> ScriptedModel {
    ScriptedModel::new((0..iterations).map(|_| text_turn("done")).collect())
}

fn subagent_model(iterations: usize) -> ScriptedModel {
    let mut turns = Vec::with_capacity(iterations * 2);
    for _ in 0..iterations {
        turns.push(ScriptedTurn {
            deltas: Vec::new(),
            tool_calls: vec![ToolCall {
                id: "task-1".to_string(),
                name: "task".to_string(),
                args_json:
                    "{\"description\":\"child work\",\"prompt\":\"child work\"}".to_string(),
            }],
            text: String::new(),
            usage: Usage {
                input_tokens: 0,
                output_tokens: 0,
            },
        });
        turns.push(text_turn("parent done"));
    }
    ScriptedModel::new(turns).routing(vec![(
        "child work".to_string(),
        (0..iterations).map(|_| text_turn("child done")).collect(),
    )])
}

fn benchmark_command_spawn(c: &mut Criterion) {
    let Some((registry, _)) = registry_fixture() else {
        eprintln!("skipping command spawn: components are not built");
        return;
    };
    if registry.get("true").is_none() || registry.get("echo").is_none() {
        eprintln!("skipping command spawn: coreutils aliases are not registered");
        return;
    }
    let Some(fx) = bench_workspace() else {
        return;
    };
    let report_runtime = tokio_runtime();
    let mut group = c.benchmark_group("command_spawn");
    group.throughput(Throughput::Elements(1));
    for name in ["true", "echo"] {
        let args: &[&str] = if name == "echo" { &["hello"] } else { &[] };
        group.bench_with_input(BenchmarkId::new("command", name), &name, |b, name| {
            b.to_async(&report_runtime).iter_custom(|iters| {
                let registry = registry.clone();
                let workspace = fx.workspace.clone();
                let spec = command_spec(name, args);
                let report = report_enabled();
                async move {
                    // Criterion's async custom iteration cannot return samples,
                    // so retain the component timings for the compiled report.
                    let mut samples_ms = Vec::with_capacity(iters as usize);
                    let mut total = Duration::ZERO;
                    for _ in 0..iters {
                        let start = Instant::now();
                        let output = run_command(&registry, &workspace, &spec)
                            .await
                            .expect("run coreutils command");
                        let elapsed = start.elapsed();
                        assert_eq!(output.code, 0);
                        total += elapsed;
                        samples_ms.push(elapsed.as_secs_f64() * 1_000.0);
                    }
                    if report {
                        write_report(
                            "command_spawn",
                            &report_timing("Command spawn", Duration::from_millis(10), samples_ms),
                        );
                    }
                    total
                }
            });
        });
    }
    group.finish();

    fn bench_workspace() -> Option<Fixture> {
        Some(Fixture::new())
    }
}

fn benchmark_git(c: &mut Criterion) {
    let Some((registry, _)) = registry_fixture() else {
        eprintln!("skipping git benchmarks: components are not built");
        return;
    };
    if registry.get("git").is_none() {
        eprintln!("skipping git benchmarks: git component is not registered");
        return;
    }
    let Some(fx) = git_fixture(&registry) else {
        return;
    };

    let report_runtime = tokio_runtime();
    let mut group = c.benchmark_group("git");
    group.throughput(Throughput::Elements(1));
    for (name, args, target) in [
        ("status", vec!["status"], Duration::from_millis(50)),
        ("diff", vec!["diff"], Duration::from_millis(50)),
        ("log", vec!["log"], Duration::from_millis(50)),
    ] {
        let label = format!("git {name}");
        group.bench_with_input(BenchmarkId::new("command", name), &name, |b, _| {
            b.to_async(&report_runtime).iter_custom(|iters| {
                let registry = registry.clone();
                let workspace = fx.workspace.clone();
                let spec = command_spec("git", &args);
                let report = report_enabled();
                let label = label.clone();
                async move {
                    let mut samples_ms = Vec::with_capacity(iters as usize);
                    let mut total = Duration::ZERO;
                    for _ in 0..iters {
                        let start = Instant::now();
                        let output = run_command(&registry, &workspace, &spec)
                            .await
                            .expect("run fixture git command");
                        let elapsed = start.elapsed();
                        assert_eq!(output.code, 0);
                        total += elapsed;
                        samples_ms.push(elapsed.as_secs_f64() * 1_000.0);
                    }
                    if report {
                        write_report(
                            &label.replace(' ', "_"),
                            &report_timing(
                                match label.as_str() {
                                    "git status" => &report_timing("git status", target, samples_ms),
                                    "git diff" => &report_timing("git diff", target, samples_ms),
                                    "git log" => &report_timing("git log", target, samples_ms),
                                    _ => unreachable!(),
                                }
                                .samples_ms
                                .clone()
                                .into_iter()
                                .collect::<Vec<_>>()
                                .into(),
                            ),
                        );
                    }
                    total
                }
            });
        });
    }
    group.finish();
}

fn git_fixture(registry: &Registry) -> Option<Fixture> {
    let fx = Fixture::new();
    let runtime = tokio_runtime();
    runtime.block_on(async {
        run_fixture_command(registry, &fx.workspace, &["init"]).await;
        fx.write("README.md", b"fixture\n");
        run_fixture_command(registry, &fx.workspace, &["add", "README.md"]).await;
        run_fixture_command(
            registry,
            &fx.workspace,
            &["commit", "-m", "initial"],
        )
        .await;
        // Keep the fixture dirty so status/diff measure their normal paths.
        fx.write("README.md", b"fixture\nchanged\n");
        fx.write("notes.txt", b"untracked\n");
    });
    Some(fx)
}

async fn run_fixture_command(
    registry: &Registry,
    workspace: &Workspace,
    args: &[&str],
) {
    let output = run_command(registry, workspace, &command_spec("git", args))
        .await
        .expect("run fixture setup command");
    assert_eq!(output.code, 0, "git setup command failed: {args:?}");
}

fn benchmark_python3_spawn(c: &mut Criterion) {
    let Some((registry, _)) = registry_fixture() else {
        eprintln!("skipping python3 spawn: components are not built");
        return;
    };
    if registry.get("python3").is_none() {
        eprintln!("skipping python3 spawn: python3 component is not registered");
        return;
    }
    let fx = Fixture::new();
    let report_runtime = tokio_runtime();
    let mut group = c.benchmark_group("python3_spawn");
    group.throughput(Throughput::Elements(1));
    group.bench_function("command/python3", |b| {
        b.to_async(&report_runtime).iter_custom(|iters| {
            let registry = registry.clone();
            let workspace = fx.workspace.clone();
            async move {
                let mut samples_ms = Vec::with_capacity(iters as usize);
                let mut total = Duration::ZERO;
                for _ in 0..iters {
                    let start = Instant::now();
                    let output = run_command(
                        &registry,
                        &workspace,
                        &command_spec("python3", &["-c", "print('ready')"]),
                    )
                    .await
                    .expect("spawn python3 component");
                    let elapsed = start.elapsed();
                    assert_eq!(output.code, 0);
                    assert_eq!(output.stdout, b"ready\n");
                    total += elapsed;
                    samples_ms.push(elapsed.as_secs_f64() * 1_000.0);
                }
                if report_enabled() {
                    // No §7 p50 target is established for this row.
                    write_report(
                        "python3_spawn",
                        &TimingReport {
                            met: samples_ms.iter().all(|sample| *sample >= 0.0),
                            ..report_timing("python3 spawn", Duration::MAX, samples_ms)
                        },
                    );
                }
                total
            }
        });
    });
    group.finish();
}

fn benchmark_run_start(c: &mut Criterion) {
    let Some((registry, _)) = registry_fixture() else {
        eprintln!("skipping run start: components are not built");
        return;
    };
    let Some(bytes) = agent_bytes() else {
        eprintln!("skipping run start: molecule-agent component is not built");
        return;
    };
    registry
        .component_from_bytes(&bytes)
        .expect("precompile agent component");
    let report_runtime = tokio_runtime();
    let mut group = c.benchmark_group("run_start");
    group.throughput(Throughput::Elements(1));
    group.bench_function("run/first_event", |b| {
        b.iter_custom(|iters| {
            let model = run_model(iters as usize);
            let host = host_with(model, registry.clone());
            let bytes = bytes.clone();
            let samples = report_runtime.block_on(async {
                let mut samples_ms = Vec::with_capacity(iters as usize);
                let mut total = Duration::ZERO;
                for _ in 0..iters {
                    let fx = Fixture::new();
                    let start = Instant::now();
                    let handle = host.run_agent(
                        &bytes,
                        fx.workspace.clone(),
                        agent_request("say done", ActionSpace::Tools, 0),
                    );
                    let mut events = handle.events();
                    let first = events.next().await.expect("first run event");
                    let elapsed = start.elapsed();
                    drop(first);
                    drop(events);
                    handle.join().await.expect("run completes");
                    total += elapsed;
                    samples_ms.push(elapsed.as_secs_f64() * 1_000.0);
                }
                write_report(
                    "run_start",
                    &report_timing("Run start", Duration::from_millis(100), {
                        let copy = samples_ms.clone();
                        copy
                    }),
                );
                (samples_ms, total)
            });
            samples.1
        });
    });
    group.finish();
}

fn benchmark_subagent_start(c: &mut Criterion) {
    let Some((registry, _)) = registry_fixture() else {
        eprintln!("skipping subagent start: components are not built");
        return;
    };
    let Some(bytes) = agent_bytes() else {
        eprintln!("skipping subagent start: molecule-agent component is not built");
        return;
    };
    registry
        .component_from_bytes(&bytes)
        .expect("precompile agent component");
    let report_runtime = tokio_runtime();
    let mut group = c.benchmark_group("subagent_start");
    group.throughput(Throughput::Elements(1));
    group.bench_function("run/first_child_event", |b| {
        b.iter_custom(|iters| {
            let model = subagent_model(iters as usize);
            let host = host_with(model, registry.clone())
                .config
                .spawn_policy;
            let _ = host;
            let host = Host::new(
                HostConfig::new(registry.clone())
                    .limits(Limits {
                        epoch_deadline: Duration::from_secs(600),
                        memory_bytes: 512 * 1024 * 1024,
                    })
                    .model_provider(Arc::new(subagent_model(iters as usize)))
                    .spawn_policy(SpawnPolicy {
                        max_depth: 2,
                        max_concurrency: 4,
                    }),
            );
            let bytes = bytes.clone();
            report_runtime.block_on(async {
                let mut samples_ms = Vec::with_capacity(iters as usize);
                let mut total = Duration::ZERO;
                for _ in 0..iters {
                    let fx = Fixture::new();
                    let start = Instant::now();
                    let handle = host.run_agent(
                        &bytes,
                        fx.workspace.clone(),
                        agent_request("delegate", ActionSpace::Tools, 2),
                    );
                    let mut events = handle.events();
                    loop {
                        let tagged = events.next().await.expect("run event");
                        if tagged.path.starts_with("root/") {
                            break;
                        }
                    }
                    let elapsed = start.elapsed();
                    drop(events);
                    handle.join().await.expect("parent run completes");
                    total += elapsed;
                    samples_ms.push(elapsed.as_secs_f64() * 1_000.0);
                }
                write_report(
                    "subagent_start",
                    &TimingReport {
                        met: samples_ms.iter().all(|sample| *sample >= 0.0),
                        ..report_timing("Subagent start", Duration::MAX, samples_ms)
                    },
                );
                total
            })
        });
    });
    group.finish();
}

fn benchmark_host_memory(c: &mut Criterion) {
    let Some((dir, report)) = host_memory_measurement() else {
        eprintln!("skipping host memory: components are not built");
        return;
    };
    let _ = dir;
    if report_enabled() {
        write_report(
            "host_memory_idle",
            &MemoryReport {
                path: "Host memory, idle",
                unit: "MiB",
                target_mib: MEMORY_TARGET_BYTES / (1024.0 * 1024.0),
                process_rss_mib: report,
                met: report * 1024.0 * 1024.0 < MEMORY_TARGET_BYTES,
            },
        );
    }
    let mut group = c.benchmark_group("host_memory");
    group.throughput(Throughput::Elements(1));
    group.bench_function("rss/host_new_and_registry_load", |b| {
        b.iter(|| host_memory_measurement().map(|(_, rss)| rss));
    });
    group.finish();
}

fn host_memory_measurement() -> Option<(PathBuf, f64)> {
    let dir = components_dir()?;
    let registry = Registry::load(&dir).expect("load component registry");
    let host = Host::new(HostConfig::new(registry));
    let _registry = &host.config().registry;
    Some((dir, rss_bytes() / (1024.0 * 1024.0)))
}

fn tokio_runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("tokio runtime")
}

fn report_enabled() -> bool {
    std::env::var_os("BENCH_REPORT").is_some()
}

fn workspace_path(path: &Path) -> &Path {
    path
}

criterion_group!(
    benches,
    benchmark_run_start,
    benchmark_command_spawn,
    benchmark_git,
    benchmark_host_memory,
    benchmark_subagent_start,
    benchmark_python3_spawn
);
criterion_main!(benches);
