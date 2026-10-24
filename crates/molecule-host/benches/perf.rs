//! Performance benchmarks for `molecule-host`.
//!
//! `cargo bench -p molecule-host` exercises the paths in spec §7 with
//! criterion. Paths whose components are not built are skipped.
//!
//! With `BENCH_REPORT=1` each path is additionally sampled a fixed number of
//! times and summarized in `target/bench/*.json` (override the directory with
//! `BENCH_REPORT_DIR`); those files are the source of `docs/perf/results.md`.
//! `p50_ms` is the nearest-rank median over `samples_ms`.

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use molecule_host::bindings::molecule::model::chat::DeltaKind;
use molecule_host::hooks::{
    ActionSpace, AgentConfig, AgentLimits, HostConfig, ModelDelta, RunRequest, SpawnPolicy, Status,
    ToolCall, Usage,
};
use molecule_host::limits::Limits;
use molecule_host::process::{CommandSpec, run_command};
use molecule_host::registry::Registry;
use molecule_host::run::Host;
use molecule_host::testing::{ScriptedModel, ScriptedTurn, components_dir, require_component};
use molecule_host::workspace::{Workspace, WorkspaceMode};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock};
use std::time::{Duration, Instant};
use tokio::runtime::Runtime;

const AGENT: &str = "molecule-agent";

/// Spec §7 targets.
const RUN_START_TARGET: Duration = Duration::from_millis(100);
const COMMAND_SPAWN_TARGET: Duration = Duration::from_millis(10);
const GIT_TARGET: Duration = Duration::from_millis(50);
const HOST_MEMORY_TARGET_MIB: f64 = 100.0;

/// Samples behind the compiled report, one per path.
const RUN_START_SAMPLES: u64 = 100;
const COMMAND_SPAWN_SAMPLES: u64 = 100;
const GIT_SAMPLES: u64 = 100;
const SUBAGENT_SAMPLES: u64 = 50;
const PYTHON3_SAMPLES: u64 = 10;

#[derive(serde::Serialize)]
struct TimingReport {
    path: &'static str,
    unit: &'static str,
    target_ms: Option<f64>,
    samples_ms: Vec<f64>,
    p50_ms: f64,
    met: Option<bool>,
}

#[derive(serde::Serialize)]
struct MemoryReport {
    path: &'static str,
    unit: &'static str,
    target_mib: f64,
    rss_mib: f64,
    met: bool,
}

/// The components directory and the agent bytes, shared by every benchmark.
///
/// One registry means one wasmtime engine and one compile per component. The
/// agent binary is compiled by [`warm_agent`], so the idle-memory measurement
/// stays what spec §7 describes: `Registry::load` plus `Host::new`.
struct Shared {
    registry: Registry,
    agent: Option<Vec<u8>>,
}

fn shared() -> Option<&'static Shared> {
    static SHARED: LazyLock<Option<Shared>> = LazyLock::new(|| {
        let dir = components_dir()?;
        let registry = Registry::load(&dir).expect("load component registry");
        let agent = require_component(AGENT);
        Some(Shared { registry, agent })
    });
    SHARED.as_ref()
}

/// Compile the agent component once and keep it in the registry cache.
fn warm_agent(shared: &'static Shared) -> Option<&'static [u8]> {
    let bytes = shared.agent.as_deref()?;
    shared
        .registry
        .component_from_bytes(bytes)
        .expect("precompile molecule-agent");
    Some(bytes)
}

fn runtime() -> Runtime {
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("tokio runtime")
}

fn report_enabled() -> bool {
    std::env::var_os("BENCH_REPORT").is_some()
}

fn record(name: &str, report: &impl serde::Serialize) {
    let dir = std::env::var_os("BENCH_REPORT_DIR").map_or_else(
        || PathBuf::from("target").join("bench"),
        PathBuf::from,
    );
    std::fs::create_dir_all(&dir).expect("create bench report directory");
    let path = dir.join(format!("{name}.json"));
    let bytes = serde_json::to_vec_pretty(report).expect("serialize bench report");
    std::fs::write(&path, bytes).unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
    println!("report: {}", path.display());
}

fn ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1_000.0
}

fn p50(samples: &[f64]) -> f64 {
    assert!(!samples.is_empty(), "no samples");
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let rank = (sorted.len() as f64 * 0.5).ceil() as usize;
    sorted[rank.saturating_sub(1).min(sorted.len() - 1)]
}

fn timing_report(path: &'static str, target: Option<Duration>, samples: Vec<f64>) -> TimingReport {
    let p50_ms = p50(&samples);
    let target_ms = target.map(ms);
    TimingReport {
        path,
        unit: "ms",
        target_ms,
        samples_ms: samples,
        p50_ms,
        met: target_ms.map(|target| p50_ms < target),
    }
}

fn print_timing(report: &TimingReport) {
    match (report.target_ms, report.met) {
        (Some(target), Some(true)) => println!(
            "{}: p50 {:.2} ms < {target:.0} ms target (met)",
            report.path, report.p50_ms
        ),
        (Some(target), Some(false)) => println!(
            "{}: p50 {:.2} ms >= {target:.0} ms target (missed)",
            report.path, report.p50_ms
        ),
        _ => println!("{}: p50 {:.2} ms (no target)", report.path, report.p50_ms),
    }
}

/// A scratch directory for one benchmark iteration.
struct Fixture {
    dir: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "molecule-perf-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::remove_dir_all(&dir).ok();
        std::fs::create_dir_all(&dir).expect("create fixture directory");
        Self { dir }
    }

    fn workspace(&self) -> Workspace {
        Workspace::new(self.dir.clone(), WorkspaceMode::ReadWrite)
    }

    fn write(&self, relative: &str, contents: &[u8]) {
        let path = self.dir.join(relative);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("create fixture parent");
        }
        std::fs::write(path, contents).expect("write fixture file");
    }
}

fn agent_request(input: &str, spawn_depth_remaining: u32) -> RunRequest {
    RunRequest {
        input: input.to_string(),
        config: AgentConfig {
            system_prompt: "You are a careful coding agent.".to_string(),
            action_space: ActionSpace::Tools,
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
        // The first delta of a block is emitted at once, so the run's first
        // event does not wait for a coalescing timeout.
        deltas: vec![ModelDelta {
            block: 0,
            kind: DeltaKind::Text,
            text: text.to_string(),
        }],
        tool_calls: Vec::new(),
        text: text.to_string(),
        usage: Usage {
            input_tokens: 0,
            output_tokens: 0,
        },
    }
}

fn task_turn(prompt: &str) -> ScriptedTurn {
    ScriptedTurn {
        deltas: Vec::new(),
        tool_calls: vec![ToolCall {
            id: "task-1".to_string(),
            name: "task".to_string(),
            args_json: serde_json::json!({
                "description": prompt,
                "prompt": prompt,
            })
            .to_string(),
        }],
        text: String::new(),
        usage: Usage {
            input_tokens: 0,
            output_tokens: 0,
        },
    }
}

fn host_with(registry: Registry, model: ScriptedModel, spawn: SpawnPolicy) -> Host {
    Host::new(
        HostConfig::new(registry)
            .limits(Limits {
                epoch_deadline: Duration::from_secs(600),
                memory_bytes: 512 * 1024 * 1024,
            })
            .model_provider(Arc::new(model))
            .spawn_policy(spawn),
    )
}

fn git_identity() -> Vec<(String, String)> {
    [
        ("GIT_AUTHOR_NAME", "molecule bench"),
        ("GIT_AUTHOR_EMAIL", "bench@molecule.invalid"),
        ("GIT_COMMITTER_NAME", "molecule bench"),
        ("GIT_COMMITTER_EMAIL", "bench@molecule.invalid"),
    ]
    .into_iter()
    .map(|(name, value)| (name.to_string(), value.to_string()))
    .collect()
}

fn git_spec(args: &[&str], env: &[(String, String)]) -> CommandSpec {
    CommandSpec {
        env: env.to_vec(),
        ..CommandSpec::new("git", args.iter().copied())
    }
}

async fn setup_git(
    registry: &Registry,
    workspace: &Workspace,
    args: &[&str],
    env: &[(String, String)],
) {
    let output = run_command(registry, workspace, &git_spec(args, env))
        .await
        .expect("run git fixture command");
    assert_eq!(
        output.code,
        0,
        "git {args:?} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// A repository with one commit and a dirty worktree, built with the git
/// component so the benchmark does not depend on a native git binary.
fn git_fixture(shared: &Shared, runtime: &Runtime) -> Option<Fixture> {
    if shared.registry.get("git").is_none() {
        eprintln!("skipping git benchmarks: the git component is not built");
        return None;
    }
    let fixture = Fixture::new();
    let workspace = fixture.workspace();
    let identity = git_identity();
    runtime.block_on(async {
        setup_git(&shared.registry, &workspace, &["init"], &identity).await;
        fixture.write("README.md", b"fixture\n");
        setup_git(&shared.registry, &workspace, &["add", "README.md"], &identity).await;
        setup_git(
            &shared.registry,
            &workspace,
            &["commit", "-m", "initial"],
            &identity,
        )
        .await;
        fixture.write("README.md", b"fixture\nchanged\n");
        fixture.write("notes.txt", b"untracked\n");
    });
    Some(fixture)
}

async fn command_batch(
    registry: &Registry,
    workspace: &Workspace,
    spec: &CommandSpec,
    iterations: u64,
) -> (Vec<f64>, Duration) {
    let mut samples = Vec::with_capacity(iterations as usize);
    let mut total = Duration::ZERO;
    for _ in 0..iterations {
        let start = Instant::now();
        let output = run_command(registry, workspace, spec)
            .await
            .unwrap_or_else(|e| panic!("run {}: {e}", spec.name));
        let elapsed = start.elapsed();
        assert_eq!(
            output.code,
            0,
            "{} failed: {}",
            spec.name,
            String::from_utf8_lossy(&output.stderr)
        );
        total += elapsed;
        samples.push(ms(elapsed));
    }
    (samples, total)
}

fn run_start_batch(
    shared: &Shared,
    bytes: &[u8],
    runtime: &Runtime,
    iterations: u64,
) -> (Vec<f64>, Duration) {
    let model = ScriptedModel::new((0..iterations).map(|_| text_turn("done")).collect());
    let host = host_with(shared.registry.clone(), model, SpawnPolicy::default());
    runtime.block_on(async {
        let mut samples = Vec::with_capacity(iterations as usize);
        let mut total = Duration::ZERO;
        for _ in 0..iterations {
            let fixture = Fixture::new();
            let start = Instant::now();
            let handle = host.run_agent(
                bytes,
                fixture.workspace(),
                agent_request("say done", 0),
            );
            let mut events = handle.events();
            let first = events.next().await.expect("first run event");
            let elapsed = start.elapsed();
            drop(first);
            drop(events);
            let outcome = handle.join().await.expect("run completes");
            assert_eq!(outcome.status, Status::Completed);
            total += elapsed;
            samples.push(ms(elapsed));
        }
        (samples, total)
    })
}

fn subagent_batch(
    shared: &Shared,
    bytes: &[u8],
    runtime: &Runtime,
    iterations: u64,
) -> (Vec<f64>, Duration) {
    let mut turns = Vec::with_capacity(iterations as usize * 2);
    for _ in 0..iterations {
        turns.push(task_turn("child work"));
        turns.push(text_turn("parent done"));
    }
    let model = ScriptedModel::new(turns).routing(vec![(
        "child work".to_string(),
        (0..iterations).map(|_| text_turn("child done")).collect(),
    )]);
    let host = host_with(
        shared.registry.clone(),
        model,
        SpawnPolicy {
            max_depth: 2,
            max_concurrency: 4,
        },
    );
    runtime.block_on(async {
        let mut samples = Vec::with_capacity(iterations as usize);
        let mut total = Duration::ZERO;
        for _ in 0..iterations {
            let fixture = Fixture::new();
            let start = Instant::now();
            let handle = host.run_agent(
                bytes,
                fixture.workspace(),
                agent_request("delegate", 2),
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
            let outcome = handle.join().await.expect("parent run completes");
            assert_eq!(outcome.status, Status::Completed);
            total += elapsed;
            samples.push(ms(elapsed));
        }
        (samples, total)
    })
}

fn host_memory(_c: &mut Criterion) {
    let Some(shared) = shared() else {
        eprintln!("skipping host memory: components are not built");
        return;
    };
    // The agent is deliberately not compiled here: this is `Registry::load`
    // over the command components plus `Host::new`, as spec §7 states.
    let host = Host::new(HostConfig::new(shared.registry.clone()));
    let rss_mib = rss_mib();
    drop(host);
    let met = rss_mib < HOST_MEMORY_TARGET_MIB;
    println!(
        "Host memory, idle: {rss_mib:.1} MiB RSS < {HOST_MEMORY_TARGET_MIB:.0} MiB target ({})",
        if met { "met" } else { "missed" }
    );
    if report_enabled() {
        record(
            "host_memory_idle",
            &MemoryReport {
                path: "Host memory, idle",
                unit: "MiB",
                target_mib: HOST_MEMORY_TARGET_MIB,
                rss_mib,
                met,
            },
        );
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

fn run_start(c: &mut Criterion) {
    let Some(shared) = shared() else {
        eprintln!("skipping run start: components are not built");
        return;
    };
    let Some(bytes) = warm_agent(shared) else {
        eprintln!("skipping run start: {AGENT} is not built");
        return;
    };
    let runtime = runtime();
    if report_enabled() {
        let (samples, _) = run_start_batch(shared, bytes, &runtime, RUN_START_SAMPLES);
        let report = timing_report("Run start", Some(RUN_START_TARGET), samples);
        print_timing(&report);
        record("run_start", &report);
    }
    let mut group = c.benchmark_group("run_start");
    group.throughput(Throughput::Elements(1));
    group.bench_function("first_event", |b| {
        b.iter_custom(|iterations| run_start_batch(shared, bytes, &runtime, iterations).1);
    });
    group.finish();
}

fn command_spawn(c: &mut Criterion) {
    let Some(shared) = shared() else {
        eprintln!("skipping command spawn: components are not built");
        return;
    };
    if shared.registry.get("true").is_none() || shared.registry.get("echo").is_none() {
        eprintln!("skipping command spawn: coreutils is not built");
        return;
    }
    let runtime = runtime();
    let fixture = Fixture::new();
    let workspace = fixture.workspace();
    let specs: [(&str, CommandSpec); 2] = [
        ("true", CommandSpec::new("true", Vec::<&str>::new())),
        ("echo", CommandSpec::new("echo", ["hello"])),
    ];
    if report_enabled() {
        let mut pooled = Vec::new();
        for (_, spec) in &specs {
            let (samples, _) = runtime.block_on(command_batch(
                &shared.registry,
                &workspace,
                spec,
                COMMAND_SPAWN_SAMPLES,
            ));
            pooled.extend(samples);
        }
        let report = timing_report("Command spawn", Some(COMMAND_SPAWN_TARGET), pooled);
        print_timing(&report);
        record("command_spawn", &report);
    }
    let mut group = c.benchmark_group("command_spawn");
    group.throughput(Throughput::Elements(1));
    for (name, spec) in &specs {
        group.bench_function(*name, |b| {
            b.iter_custom(|iterations| {
                runtime
                    .block_on(command_batch(
                        &shared.registry,
                        &workspace,
                        spec,
                        iterations,
                    ))
                    .1
            });
        });
    }
    group.finish();
}

fn git(c: &mut Criterion) {
    let Some(shared) = shared() else {
        eprintln!("skipping git: components are not built");
        return;
    };
    let runtime = runtime();
    let Some(fixture) = git_fixture(shared, &runtime) else {
        return;
    };
    let workspace = fixture.workspace();
    let identity = git_identity();
    let specs: [(&'static str, &'static str, CommandSpec); 3] = [
        ("status", "git status", git_spec(&["status"], &identity)),
        ("diff", "git diff", git_spec(&["diff"], &identity)),
        ("log", "git log", git_spec(&["log"], &identity)),
    ];
    if report_enabled() {
        for (_, label, spec) in &specs {
            let (samples, _) = runtime.block_on(command_batch(
                &shared.registry,
                &workspace,
                spec,
                GIT_SAMPLES,
            ));
            let report = timing_report(label, Some(GIT_TARGET), samples);
            print_timing(&report);
            record(&label.replace(' ', "_"), &report);
        }
    }
    let mut group = c.benchmark_group("git");
    group.throughput(Throughput::Elements(1));
    for (name, _, spec) in &specs {
        group.bench_function(*name, |b| {
            b.iter_custom(|iterations| {
                runtime
                    .block_on(command_batch(
                        &shared.registry,
                        &workspace,
                        spec,
                        iterations,
                    ))
                    .1
            });
        });
    }
    group.finish();
}

fn subagent_start(c: &mut Criterion) {
    let Some(shared) = shared() else {
        eprintln!("skipping subagent start: components are not built");
        return;
    };
    let Some(bytes) = warm_agent(shared) else {
        eprintln!("skipping subagent start: {AGENT} is not built");
        return;
    };
    let runtime = runtime();
    if report_enabled() {
        let (samples, _) = subagent_batch(shared, bytes, &runtime, SUBAGENT_SAMPLES);
        // Spec §2.4 calls subagent spawn cheap but sets no p50 target.
        let report = timing_report("Subagent start", None, samples);
        print_timing(&report);
        record("subagent_start", &report);
    }
    let mut group = c.benchmark_group("subagent_start");
    group.throughput(Throughput::Elements(1));
    group.bench_function("first_child_event", |b| {
        b.iter_custom(|iterations| subagent_batch(shared, bytes, &runtime, iterations).1);
    });
    group.finish();
}

fn python3_spawn(c: &mut Criterion) {
    let Some(shared) = shared() else {
        eprintln!("skipping python3 spawn: components are not built");
        return;
    };
    if shared.registry.get("python3").is_none() {
        eprintln!("skipping python3 spawn: python3 is not built");
        return;
    }
    let runtime = runtime();
    let fixture = Fixture::new();
    let workspace = fixture.workspace();
    let spec = CommandSpec::new("python3", ["-c", "print('ready')"]);
    if report_enabled() {
        let (samples, _) = runtime.block_on(command_batch(
            &shared.registry,
            &workspace,
            &spec,
            PYTHON3_SAMPLES,
        ));
        // Spec §7 sets no p50 target for this row.
        let report = timing_report("python3 spawn", None, samples);
        print_timing(&report);
        record("python3_spawn", &report);
    }
    let mut group = c.benchmark_group("python3_spawn");
    group.sample_size(10);
    group.throughput(Throughput::Elements(1));
    group.bench_function("spawn", |b| {
        b.iter_custom(|iterations| {
            runtime
                .block_on(command_batch(
                    &shared.registry,
                    &workspace,
                    &spec,
                    iterations,
                ))
                .1
        });
    });
    group.finish();
}

criterion_group!(
    benches,
    // Idle memory first: later benchmarks leave their own allocations in the
    // process RSS this measurement reports.
    host_memory,
    run_start,
    command_spawn,
    git,
    subagent_start,
    python3_spawn
);
criterion_main!(benches);
