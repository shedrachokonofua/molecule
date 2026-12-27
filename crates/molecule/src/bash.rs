//! Brush-based shell execution for the molecule agent.
//!
//! Builtins run in-process. Every other command name the host reports via
//! `process.commands()` is registered as a forwarding builtin that spawns
//! through `molecule:process/spawn` with brush's tracked cwd and exported env.
//! Output is captured through brush's open-file table, never shell
//! redirection, because WASI has no dup2 and no chdir.

use std::cell::RefCell;

use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use brush_core::builtins::Registration;
use brush_core::error::{Error, ErrorKind};
use brush_core::extensions::{ErrorFormatter, ShellExtensionsImpl};
use brush_core::{ExecutionParameters, ExecutionResult, Shell, SourceInfo};

type ShellExt = ShellExtensionsImpl<CommandErrorFormatter>;

/// Renders unknown commands as `<name>: command not found` (the shell's
/// convention) instead of brush's default `error: command not found: <name>`,
/// followed by a hint naming the sandbox's nearest alternative.
#[derive(Clone, Default)]
pub struct CommandErrorFormatter;

impl ErrorFormatter for CommandErrorFormatter {
    fn format_error(
        &self,
        error: &Error,
        shell: &Shell<impl brush_core::extensions::ShellExtensions>,
    ) -> String {
        match error.kind() {
            ErrorKind::CommandNotFound(name) => {
                // A host command whose spawn failed is reported as
                // `<command>: <error>`: it exists, so no hint applies.
                let command = name.split(':').next().unwrap_or(name);
                if shell.builtins().get(command).is_some() {
                    return format!("{name}: command not found\n");
                }
                let available = |n: &str| shell.builtins().get(n).is_some();
                format!(
                    "{name}: command not found\n{}",
                    crate::shell_guide::command_not_found_hint(name, &available)
                )
            }
            _ => format!("error: {error:#}\n"),
        }
    }
}

/// One incremental output chunk from a spawned child command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamChunk<'a> {
    Stdout(&'a [u8]),
    Stderr(&'a [u8]),
}

/// Host side of `molecule:process`. The agent binds this to WIT imports; tests
/// bind it to an in-memory fake.
pub trait CommandHost: Send + Sync {
    /// Names the host can spawn (`process.commands()`).
    fn commands(&self) -> Vec<String>;

    /// Run `name` with `args` in `cwd` and wait for it. Returns its stdout,
    /// stderr and exit code. Piped stdin is passed in full.
    fn spawn<'a>(
        &'a self,
        name: &'a str,
        args: Vec<String>,
        env: Vec<(String, String)>,
        cwd: String,
        stdin: Vec<u8>,
    ) -> Pin<Box<dyn Future<Output = Result<SpawnOutput, String>> + Send + 'a>>;

    /// Run `name` with `args` in `cwd`, delivering stdout and stderr chunks to
    /// `on_chunk` as they arrive and returning the exit code.
    ///
    /// The default implementation delegates to [`CommandHost::spawn`] and emits
    /// the buffered output once the command completes. Streaming hosts (such as
    /// the WASI `molecule:process/spawn` bridge) override this to forward
    /// chunks live while the child is still running.
    fn spawn_streamed<'a>(
        &'a self,
        name: &'a str,
        args: Vec<String>,
        env: Vec<(String, String)>,
        cwd: String,
        stdin: Vec<u8>,
        on_chunk: &'a mut (dyn FnMut(StreamChunk<'_>) + Send),
    ) -> Pin<Box<dyn Future<Output = Result<i32, String>> + Send + 'a>> {
        Box::pin(async move {
            let output = self.spawn(name, args, env, cwd, stdin).await?;
            if !output.stdout.is_empty() {
                on_chunk(StreamChunk::Stdout(&output.stdout));
            }
            if !output.stderr.is_empty() {
                on_chunk(StreamChunk::Stderr(&output.stderr));
            }
            Ok(output.exit_code)
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SpawnOutput {
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    pub exit_code: i32,
}

/// Whether a bash script ends with the spawning reply or belongs to the session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ScriptDisposition {
    #[default]
    Foreground,
    Background,
}

/// A script the session should run as its own job.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackgroundScript {
    pub script: String,
    pub cwd: String,
    /// Snapshot of exported shell variables at the moment the background job
    /// was launched, so variables exported earlier in the foreground shell
    /// remain visible inside the background script.
    pub env: Vec<(String, String)>,
    pub tool_call_id: String,
    pub label: String,
    pub disposition: ScriptDisposition,
    /// A named long-running service, when `name` is set. Readiness is the
    /// first retained stdout line matching `ready_log`; it never ends the
    /// job. `None` is a finite command that reports its exit once.
    pub service: Option<ServiceSpec>,
}

/// A named service: readiness distinct from exit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServiceSpec {
    pub name: String,
    /// Regex matched against retained stdout lines. Empty never matches.
    pub ready_log: String,
}

/// Starts a whole script outside the foreground shell. The SDK does not run it.
pub trait BackgroundJobs: Send + Sync {
    fn start<'a>(
        &'a self,
        script: &'a BackgroundScript,
    ) -> Pin<Box<dyn Future<Output = Result<String, String>> + Send + 'a>>;

    /// Jobs retained by this session, including jobs from earlier replies.
    fn list<'a>(
        &'a self,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<JobSnapshot>, String>> + Send + 'a>>;

    /// One retained job, re-acquired by its native id.
    fn snapshot<'a>(
        &'a self,
        native_id: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<JobSnapshot, String>> + Send + 'a>>;

    /// Retained output for one job from `cursor`.
    fn output<'a>(
        &'a self,
        native_id: &'a str,
        cursor: u64,
        limit: u64,
    ) -> Pin<Box<dyn Future<Output = Result<JobOutput, String>> + Send + 'a>>;

    /// Stop one retained job without stopping any other job.
    fn stop<'a>(
        &'a self,
        native_id: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<JobSnapshot, String>> + Send + 'a>>;

    /// Wait for one retained job. A foreground reply cancel aborts the wait
    /// and leaves a background job running.
    fn wait<'a>(
        &'a self,
        native_id: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<JobSnapshot, String>> + Send + 'a>>;

    /// Wait until a service is ready or ends. Readiness is not an exit: a
    /// ready service keeps running and its snapshot stays `running`.
    fn wait_ready<'a>(
        &'a self,
        native_id: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<JobSnapshot, String>> + Send + 'a>>;
}

/// Native state of a retained job.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobState {
    Running,
    Stopping,
    Succeeded,
    Failed,
    Canceled,
    Lost,
}

impl JobState {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Stopping => "stopping",
            Self::Succeeded => "succeeded",
            Self::Failed => "failed",
            Self::Canceled => "canceled",
            Self::Lost => "lost",
        }
    }
}

/// Native kind of a retained job.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobKind {
    Agent,
    Command,
}

impl JobKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Agent => "agent",
            Self::Command => "command",
        }
    }
}

/// Whether a command job is finite or a named service.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobMode {
    Finite,
    Service,
}

impl JobMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Finite => "finite",
            Self::Service => "service",
        }
    }
}

/// Snapshot of one session job.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JobSnapshot {
    pub native_id: String,
    pub kind: JobKind,
    pub state: JobState,
    pub label: String,
    pub parent_tool_call_id: String,
    pub parent_native_id: Option<String>,
    pub command: Option<String>,
    pub cwd: Option<String>,
    pub exit_code: Option<i32>,
    pub summary: Option<String>,
    pub result_json: Option<String>,
    pub output_cursor: u64,
    pub mode: JobMode,
    /// The service name, for a service. Empty otherwise.
    pub name: String,
    /// A service whose readiness pattern matched its retained stdout.
    pub ready: bool,
}

/// One retained output read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JobOutput {
    pub text: String,
    pub cursor: u64,
    pub next_cursor: u64,
    pub eof: bool,
    pub gap_from: Option<u64>,
    pub gap_to: Option<u64>,
}

/// Render one job snapshot for a model observation.
pub fn render_job(snapshot: &JobSnapshot) -> String {
    let mut text = format!(
        "job {} kind={} state={} label={:?} outputCursor={}",
        snapshot.native_id,
        snapshot.kind.as_str(),
        snapshot.state.as_str(),
        snapshot.label,
        snapshot.output_cursor
    );
    if let Some(parent) = &snapshot.parent_native_id {
        text.push_str(&format!(" parent={parent}"));
    }
    if !snapshot.parent_tool_call_id.is_empty() {
        text.push_str(&format!(" toolCall={}", snapshot.parent_tool_call_id));
    }
    if let Some(command) = &snapshot.command {
        text.push_str(&format!(" command={command:?}"));
    }
    if let Some(cwd) = &snapshot.cwd {
        text.push_str(&format!(" cwd={cwd}"));
    }
    if let Some(code) = snapshot.exit_code {
        text.push_str(&format!(" exitCode={code}"));
    }
    if let Some(summary) = &snapshot.summary {
        text.push_str(&format!(" summary={summary:?}"));
    }
    if let Some(result) = &snapshot.result_json {
        text.push_str(&format!(" result={result}"));
    }
    if snapshot.mode == JobMode::Service {
        text.push_str(&format!(
            " mode=service name={:?} ready={}",
            snapshot.name, snapshot.ready
        ));
    }
    text
}

/// Render one retained output read for a model observation.
pub fn render_job_output(output: &JobOutput) -> String {
    let gap = match (output.gap_from, output.gap_to) {
        (Some(from), Some(to)) => format!(" gap={from}..{to}"),
        _ => String::new(),
    };
    format!(
        "cursor={} nextCursor={} eof={}{}
{}",
        output.cursor, output.next_cursor, output.eof, gap, output.text
    )
}

/// Result of running one script in a shell session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScriptOutput {
    pub exit_code: u8,
    pub stdout: String,
    pub stderr: String,
}

/// Host-built-in zero-FS timeout wrapper advertised by `molecule-host`.
const HOST_TIMEOUT_COMMAND: &str = "timeout";

#[derive(Clone)]
struct ActiveDeadline {
    deadline_at: Instant,
    timeout_ms: u64,
    use_host_timeout: bool,
    timed_out: Arc<AtomicBool>,
}

thread_local! {
    /// The host for the `run_string` call in progress on this thread. Brush
    /// builtins are plain fn pointers and cannot capture state, so forwarding
    /// builtins read the host from here. Set and cleared by `BashSession::run`.
    static ACTIVE_HOST: RefCell<Option<Arc<dyn CommandHost>>> = const { RefCell::new(None) };
    /// Optional execution deadline for the active `run_with_timeout` call on
    /// this thread. Forwarding builtins check it before spawning and wrap host
    /// commands with the host `timeout` command when available so single-threaded
    /// Wasm guests are still preempted by the host's epoch interruption.
    static ACTIVE_DEADLINE: RefCell<Option<ActiveDeadline>> = const { RefCell::new(None) };
}

struct ActiveHostGuard(Option<Arc<dyn CommandHost>>);

impl Drop for ActiveHostGuard {
    fn drop(&mut self) {
        let prev = self.0.take();
        ACTIVE_HOST.with(|h| *h.borrow_mut() = prev);
    }
}

struct ActiveDeadlineGuard(Option<ActiveDeadline>);

impl Drop for ActiveDeadlineGuard {
    fn drop(&mut self) {
        let prev = self.0.take();
        ACTIVE_DEADLINE.with(|d| *d.borrow_mut() = prev);
    }
}

fn format_timeout_error(timeout_ms: u64, stdout: &str, stderr: &str) -> String {
    let text = format!("{stdout}{stderr}");
    let mut msg = format!("exit code 124\ntimed out after {timeout_ms}ms; the command was killed");
    if !text.is_empty() {
        msg.push('\n');
        msg.push_str(&text);
    }
    msg
}

fn duration_ms_u64(duration: Duration) -> u64 {
    duration.as_millis().min(u64::MAX as u128) as u64
}

/// A brush shell whose working dir and exported env persist across `run` calls.
pub struct BashSession {
    shell: Shell<ShellExt>,
    host: Arc<dyn CommandHost>,
    has_host_timeout: bool,
}

impl BashSession {
    /// Build a shell rooted at `working_dir`, with every host command
    /// registered as a forwarding builtin.
    pub async fn new(host: Arc<dyn CommandHost>, working_dir: &Path) -> Result<Self, String> {
        Self::new_with_args(host, working_dir, None, Vec::new()).await
    }

    /// Build a shell rooted at `working_dir` with explicit `$0` (`shell_name`)
    /// and positional parameters (`$1`, `$2`, ...).
    pub async fn new_with_args(
        host: Arc<dyn CommandHost>,
        working_dir: &Path,
        shell_name: Option<String>,
        shell_args: Vec<String>,
    ) -> Result<Self, String> {
        let mut builtins =
            brush_builtins::default_builtins::<ShellExt>(brush_builtins::BuiltinSet::BashMode);
        let mut has_host_timeout = false;
        for name in host.commands() {
            if name == HOST_TIMEOUT_COMMAND {
                has_host_timeout = true;
            }
            if is_reserved(&name) || builtins.contains_key(&name) {
                continue;
            }
            builtins.insert(name, forwarding_registration());
        }
        let shell = Shell::builder_with_extensions::<ShellExt>()
            .builtins(builtins)
            .working_dir(working_dir.to_path_buf())
            .maybe_shell_name(shell_name)
            .maybe_shell_args((!shell_args.is_empty()).then_some(shell_args))
            .build()
            .await
            .map_err(|e| format!("failed to build shell: {e}"))?;
        Ok(Self {
            shell,
            host,
            has_host_timeout,
        })
    }

    /// Run `script` (bash semantics) and capture its stdout and stderr.
    pub async fn run(&mut self, script: &str) -> Result<ScriptOutput, String> {
        self.execute(script, None, None).await
    }

    /// Run `script` bounded by `timeout`, capturing its stdout and stderr.
    ///
    /// When the host advertises `timeout`, every forwarded host command is
    /// wrapped in `timeout <remaining_ms>ms <cmd> ...` so single-threaded Wasm
    /// guests are still preempted by the host's epoch interruption (for example
    /// on catastrophic regex backtracking in `python3.wasm`). Native async
    /// execution is additionally bounded by `tokio::time::timeout`.
    ///
    /// Limitation: pure in-process brush loops that never yield or invoke a
    /// host command cannot be preempted by guest-side timers on single-threaded
    /// `wasm32-wasip2`; only the host agent's epoch deadline stops them.
    pub async fn run_with_timeout(
        &mut self,
        script: &str,
        timeout: Duration,
    ) -> Result<ScriptOutput, String> {
        if timeout.is_zero() {
            return Err(format_timeout_error(0, "", ""));
        }
        self.execute(script, None, Some(timeout)).await
    }

    /// Run `script`, forwarding every byte it writes to stdout and stderr to
    /// this component's own stdout and stderr while it runs. A session job
    /// therefore sees output, and a service's ready line, without waiting for
    /// the script to exit. The returned streams keep the last
    /// [`STREAM_CAPTURE_LIMIT`] bytes: the host owns the durable job output,
    /// and a long-lived service must not grow the guest's memory without end.
    pub async fn run_streamed(&mut self, script: &str) -> Result<ScriptOutput, String> {
        self.execute(script, Some(STREAM_CAPTURE_LIMIT), None).await
    }

    /// `forward` is the per-stream capture bound: `None` captures everything
    /// and writes nothing out, `Some(limit)` also forwards live and keeps a
    /// bounded tail.
    async fn execute(
        &mut self,
        script: &str,
        forward: Option<usize>,
        timeout: Option<Duration>,
    ) -> Result<ScriptOutput, String> {
        #[cfg(not(target_family = "wasm"))]
        let dir = self.shell.working_dir().to_path_buf();
        #[cfg(target_family = "wasm")]
        let (stdout, stderr) = (
            Sink::capture(SinkKind::Stdout, forward),
            Sink::capture(SinkKind::Stderr, forward),
        );
        #[cfg(not(target_family = "wasm"))]
        let (stdout, stderr) = (
            NativeCapture::new(&dir, "stdout"),
            NativeCapture::new(&dir, "stderr"),
        );
        let mut params = ExecutionParameters::default();
        #[cfg(target_family = "wasm")]
        {
            params.set_fd(brush_core::openfiles::OpenFiles::STDIN_FD, null_stdin());
            params.set_fd(
                brush_core::openfiles::OpenFiles::STDOUT_FD,
                brush_core::openfiles::OpenFile::Stream(Box::new(stdout.clone())),
            );
            params.set_fd(
                brush_core::openfiles::OpenFiles::STDERR_FD,
                brush_core::openfiles::OpenFile::Stream(Box::new(stderr.clone())),
            );
        }
        #[cfg(not(target_family = "wasm"))]
        {
            let _ = forward;
            let stdin = NativeCapture::new(&dir, "stdin");
            params.set_fd(
                brush_core::openfiles::OpenFiles::STDIN_FD,
                stdin.open()?.into(),
            );
            params.set_fd(
                brush_core::openfiles::OpenFiles::STDOUT_FD,
                stdout.open()?.into(),
            );
            params.set_fd(
                brush_core::openfiles::OpenFiles::STDERR_FD,
                stderr.open()?.into(),
            );
        }

        let prev_host = ACTIVE_HOST.with(|h| h.borrow_mut().replace(self.host.clone()));
        let _host_guard = ActiveHostGuard(prev_host);
        let deadline = timeout.map(|duration| ActiveDeadline {
            deadline_at: Instant::now() + duration,
            timeout_ms: duration_ms_u64(duration),
            use_host_timeout: self.has_host_timeout,
            timed_out: Arc::new(AtomicBool::new(false)),
        });
        let prev_deadline = ACTIVE_DEADLINE.with(|d| {
            let prev = d.borrow().clone();
            *d.borrow_mut() = deadline.clone();
            prev
        });
        let _deadline_guard = ActiveDeadlineGuard(prev_deadline);
        let source = SourceInfo::default();
        let run_future = self.shell.run_string(script.to_string(), &source, &params);
        let result = match timeout {
            Some(duration) => match tokio::time::timeout(duration, run_future).await {
                Ok(res) => res,
                Err(_elapsed) => {
                    drop(_deadline_guard);
                    drop(_host_guard);
                    let timeout_ms = deadline
                        .as_ref()
                        .map(|d| d.timeout_ms)
                        .unwrap_or_else(|| duration_ms_u64(duration));
                    return Err(format_timeout_error(
                        timeout_ms,
                        &stdout.text(),
                        &stderr.text(),
                    ));
                }
            },
            None => run_future.await,
        };
        drop(_deadline_guard);
        drop(_host_guard);

        if let Some(d) = deadline
            && d.timed_out.load(Ordering::Relaxed)
        {
            return Err(format_timeout_error(
                d.timeout_ms,
                &stdout.text(),
                &stderr.text(),
            ));
        }

        let (exit_code, stderr_extra) = match result {
            Ok(r) => (u8::from(r.exit_code), String::new()),
            Err(e) => (1, format!("{e}\n")),
        };
        // A failed script's reason is part of what a job must show.
        if !stderr_extra.is_empty() && forward.is_some() {
            use std::io::Write;
            let _ = std::io::stderr().write_all(stderr_extra.as_bytes());
            let _ = std::io::stderr().flush();
        }
        Ok(ScriptOutput {
            exit_code,
            stdout: stdout.text(),
            stderr: format!("{}{stderr_extra}", stderr.text()),
        })
    }

    pub fn working_dir(&self) -> PathBuf {
        self.shell.working_dir().to_path_buf()
    }

    /// Snapshot of user-exported environment variables currently set in this
    /// shell session (excluding shell-internal/read-only variables).
    pub fn exported_env(&self) -> Vec<(String, String)> {
        self.shell
            .env()
            .iter_exported()
            .filter(|(k, _)| !is_internal_shell_var(k))
            .map(|(k, v)| (k.clone(), v.value().to_cow_str(&self.shell).into_owned()))
            .collect()
    }

    /// Parse `script` without executing it (`bash -n` semantics).
    pub fn check_syntax(&self, script: &str) -> Result<(), String> {
        self.shell
            .parse_string(script.to_string())
            .map(|_| ())
            .map_err(|e| format!("{e}"))
    }

    /// Apply shell runtime options parsed from `bash` CLI flags (`-e`, `-u`,
    /// `-x`, `-n`, `-o pipefail`).
    pub fn apply_options(&mut self, options: &BashOptions) {
        let rt = self.shell.options_mut();
        rt.exit_on_nonzero_command_exit = options.errexit;
        rt.treat_unset_variables_as_error = options.nounset;
        rt.print_commands_and_arguments = options.xtrace;
        rt.do_not_execute_commands = options.noexec;
        rt.return_last_failure_from_pipeline = options.pipefail;
    }
}

/// Shell runtime options parsed from `bash` CLI flags.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BashOptions {
    pub errexit: bool,
    pub nounset: bool,
    pub xtrace: bool,
    pub noexec: bool,
    pub pipefail: bool,
}

/// Execution mode parsed from `bash` CLI arguments.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BashMode {
    /// `bash [flags] -c <script> [arg0 [args...]]`
    Command {
        script: String,
        arg0: Option<String>,
        args: Vec<String>,
    },
    /// `bash [flags] <script_file> [args...]`
    File { path: String, args: Vec<String> },
    /// `bash [flags] [-s] [args...]` reading script from stdin.
    Stdin { args: Vec<String> },
}

/// Parsed `bash` command-line invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BashInvocation {
    pub options: BashOptions,
    pub mode: BashMode,
}

/// Parse standard `bash` CLI arguments (`-c`, `-n`, `-e`, `-u`, `-x`,
/// `-o pipefail`, script files, positional args, and stdin fallback).
pub fn parse_bash_invocation(argv: &[String]) -> Result<BashInvocation, String> {
    let mut options = BashOptions::default();
    let mut saw_c = false;
    let mut saw_s = false;
    let mut idx = 1usize;

    let set_named_opt =
        |options: &mut BashOptions, name: &str, value: bool| -> Result<(), String> {
            match name {
                "errexit" => options.errexit = value,
                "nounset" => options.nounset = value,
                "xtrace" => options.xtrace = value,
                "noexec" => options.noexec = value,
                "pipefail" => options.pipefail = value,
                "posix" => {}
                other => return Err(format!("invalid option name `{other}`")),
            }
            Ok(())
        };

    while idx < argv.len() {
        let arg = &argv[idx];
        if arg == "--" {
            idx += 1;
            break;
        }
        if arg == "-" || (!arg.starts_with('-') && !arg.starts_with('+')) {
            break;
        }
        if arg.starts_with("--") {
            match arg.as_str() {
                "--errexit" => options.errexit = true,
                "--nounset" => options.nounset = true,
                "--noexec" => options.noexec = true,
                "--xtrace" => options.xtrace = true,
                "--posix" | "--noprofile" | "--norc" => {}
                other => return Err(format!("unsupported option `{other}`")),
            }
            idx += 1;
            continue;
        }

        let enable = arg.starts_with('-');
        let mut chars = arg[1..].chars();
        while let Some(ch) = chars.next() {
            match ch {
                'e' => options.errexit = enable,
                'u' => options.nounset = enable,
                'x' => options.xtrace = enable,
                'n' => options.noexec = enable,
                'c' if enable => saw_c = true,
                's' if enable => saw_s = true,
                'l' | 'i' | 'r' if enable => {}
                'o' => {
                    let rest: String = chars.by_ref().collect();
                    let opt_name = if !rest.is_empty() {
                        rest
                    } else {
                        idx += 1;
                        argv.get(idx)
                            .cloned()
                            .ok_or_else(|| "option `-o` requires an option name".to_string())?
                    };
                    set_named_opt(&mut options, &opt_name, enable)?;
                    break;
                }
                other => {
                    let prefix = if enable { '-' } else { '+' };
                    return Err(format!("unsupported option `{prefix}{other}`"));
                }
            }
        }
        idx += 1;
    }

    let rest = &argv[idx..];
    let mode = if saw_c {
        let Some(script) = rest.first() else {
            return Err("option `-c` requires a script argument".to_string());
        };
        let arg0 = rest.get(1).cloned();
        let args = rest.get(2..).map(|s| s.to_vec()).unwrap_or_default();
        BashMode::Command {
            script: script.clone(),
            arg0,
            args,
        }
    } else if saw_s || rest.is_empty() || rest[0] == "-" {
        let args = if rest.first().is_some_and(|s| s == "-") {
            rest[1..].to_vec()
        } else {
            rest.to_vec()
        };
        BashMode::Stdin { args }
    } else {
        BashMode::File {
            path: rest[0].clone(),
            args: rest[1..].to_vec(),
        }
    };

    Ok(BashInvocation { options, mode })
}

fn is_internal_shell_var(name: &str) -> bool {
    matches!(
        name,
        "PWD"
            | "OLDPWD"
            | "SHLVL"
            | "_"
            | "UID"
            | "EUID"
            | "PPID"
            | "PIPESTATUS"
            | "BASHOPTS"
            | "SHELLOPTS"
            | "BASH_SUBSHELL"
            | "FUNCNAME"
            | "LINENO"
            | "GROUPS"
            | "RANDOM"
            | "SECONDS"
            | "BASH_VERSINFO"
            | "BASH_VERSION"
    )
}

/// Stdin for scripts: an immediate end-of-file. Without a replacement a
/// forwarded command inherits the host process's stdin and may block on it;
/// `/dev/null` is not reachable from the guest, which sees only its preopened
/// workspace. Native uses an empty capture file instead.
#[cfg(target_family = "wasm")]
fn null_stdin() -> brush_core::openfiles::OpenFile {
    brush_core::openfiles::OpenFile::Stream(Box::new(Sink::null()))
}

/// Names brush itself owns; a host command with one of these names must not
/// shadow shell syntax. `bash` and `sh` are not syntax: the runtime registers
/// the shell component under `bash`, so a script may forward `bash -c ...` to
/// another shell instance instead of failing as an unknown command.
fn is_reserved(name: &str) -> bool {
    matches!(name, "source" | ".")
}

fn forwarding_registration() -> Registration<ShellExt> {
    Registration::of::<ForwardedCommand>()
}

struct ForwardedCommand {
    args: Vec<String>,
}

impl brush_core::builtins::ParseArgs for ForwardedCommand {
    fn parse(
        invocation: brush_core::builtins::Invocation<'_>,
    ) -> Result<Self, brush_core::builtins::UsageError> {
        Ok(Self {
            args: invocation
                .into_args()
                .into_iter()
                .map(String::from)
                .collect(),
        })
    }

    fn content(
        name: &str,
        _content_type: brush_core::builtins::ContentType,
        _options: &brush_core::builtins::ContentOptions,
    ) -> Result<String, brush_core::Error> {
        Ok(format!("{name} - molecule host command"))
    }
}

impl brush_core::builtins::Builtin<ShellExt> for ForwardedCommand {
    type Error = brush_core::Error;

    async fn execute(
        self,
        context: brush_core::commands::ExecutionContext<'_, ShellExt>,
    ) -> Result<ExecutionResult, Self::Error> {
        let name = context.command_name.clone();
        let cwd = context.shell.working_dir().to_string_lossy().into_owned();
        let env: Vec<(String, String)> = context
            .shell
            .env()
            .iter_exported()
            .map(|(k, v)| (k.clone(), v.value().to_cow_str(context.shell).into_owned()))
            .collect();

        let stdin = read_all(context.stdin()).await;
        let host = ACTIVE_HOST.with(|h| h.borrow().clone()).ok_or_else(|| {
            brush_core::error::Error::from(brush_core::ErrorKind::CommandNotFound(name.clone()))
        })?;
        let deadline = ACTIVE_DEADLINE.with(|d| d.borrow().clone());
        let (spawn_name, spawn_args, remaining) = if let Some(ref d) = deadline {
            if d.timed_out.load(Ordering::Relaxed) {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::TimedOut,
                    format!("timed out after {}ms", d.timeout_ms),
                )
                .into());
            }
            let remaining = d.deadline_at.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                d.timed_out.store(true, Ordering::Relaxed);
                return Err(std::io::Error::new(
                    std::io::ErrorKind::TimedOut,
                    format!("timed out after {}ms", d.timeout_ms),
                )
                .into());
            }
            if d.use_host_timeout {
                // Clamp to at least 1ms because host `timeout 0ms` disables the deadline.
                let remaining_ms = duration_ms_u64(remaining).max(1);
                let mut wrapped = Vec::with_capacity(self.args.len() + 2);
                wrapped.push(format!("{remaining_ms}ms"));
                wrapped.push(name.clone());
                wrapped.extend(self.args);
                (HOST_TIMEOUT_COMMAND.to_string(), wrapped, Some(remaining))
            } else {
                (name.clone(), self.args, Some(remaining))
            }
        } else {
            (name.clone(), self.args, None)
        };
        let mut out = context.stdout();
        let mut err = context.stderr();
        let mut write_err: Option<std::io::Error> = None;
        let mut on_chunk = |chunk: StreamChunk<'_>| {
            if write_err.is_some() {
                return;
            }
            let res = match chunk {
                StreamChunk::Stdout(bytes) => std::io::Write::write_all(&mut out, bytes)
                    .and_then(|()| std::io::Write::flush(&mut out)),
                StreamChunk::Stderr(bytes) => std::io::Write::write_all(&mut err, bytes)
                    .and_then(|()| std::io::Write::flush(&mut err)),
            };
            if let Err(io_err) = res {
                write_err = Some(io_err);
            }
        };
        let spawn_result = match remaining {
            Some(rem) => match tokio::time::timeout(
                rem,
                host.spawn_streamed(&spawn_name, spawn_args, env, cwd, stdin, &mut on_chunk),
            )
            .await
            {
                Ok(res) => res,
                Err(_elapsed) => {
                    if let Some(ref d) = deadline {
                        d.timed_out.store(true, Ordering::Relaxed);
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::TimedOut,
                            format!("timed out after {}ms", d.timeout_ms),
                        )
                        .into());
                    }
                    unreachable!("remaining is Some only when deadline is Some");
                }
            },
            None => {
                host.spawn_streamed(&spawn_name, spawn_args, env, cwd, stdin, &mut on_chunk)
                    .await
            }
        };
        let exit_code = spawn_result.map_err(|e| {
            brush_core::error::Error::from(brush_core::ErrorKind::CommandNotFound(format!(
                "{name}: {e}"
            )))
        })?;
        if let (Some(d), Some(rem)) = (&deadline, remaining)
            && d.use_host_timeout
            && exit_code == 124
        {
            // Distinguish our wrapper firing near the deadline (with 25ms epoch slack
            // matching molecule-host's `timeout` wrapper) from an immediate `exit 124`.
            let grace = Duration::from_millis(25).min(rem / 2);
            if d.deadline_at.saturating_duration_since(Instant::now()) <= grace {
                d.timed_out.store(true, Ordering::Relaxed);
            }
        }
        if let Some(io_err) = write_err {
            return Err(io_err.into());
        }
        Ok(ExecutionResult::new(exit_code.clamp(0, 255) as u8))
    }
}

async fn read_all(mut reader: impl std::io::Read) -> Vec<u8> {
    let mut buf = Vec::new();
    loop {
        match std::io::Read::read_to_end(&mut reader, &mut buf) {
            Ok(_) => break,
            Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                tokio::task::yield_now().await;
            }
            Err(_) => break,
        }
    }
    buf
}

/// Bound on the tail `run_streamed` returns per stream. The host owns the
/// durable job output, so the guest keeps only a recent window: a long-lived
/// service must never grow the wasm instance's memory without end.
const STREAM_CAPTURE_LIMIT: usize = 64 * 1024;

#[cfg(target_family = "wasm")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum SinkKind {
    Stdout,
    Stderr,
}

/// What one stream retained. `limit` bounds the tail; exceeding it drops the
/// oldest bytes, which are already forwarded to the host in streaming mode.
#[cfg(target_family = "wasm")]
struct Captured {
    bytes: Vec<u8>,
    limit: Option<usize>,
}

#[cfg(target_family = "wasm")]
impl Captured {
    fn push(&mut self, data: &[u8]) {
        self.bytes.extend_from_slice(data);
        if let Some(limit) = self.limit
            && self.bytes.len() > limit
        {
            let excess = self.bytes.len() - limit;
            self.bytes.drain(..excess);
        }
    }
}

/// A brush stream over an in-memory capture. This is the guest's stream: WASI
/// has no descriptor to hand a spawned process, so the shell reads the child's
/// pipes and writes the bytes here. With `forwarded` set, every write is also
/// written straight to this component's own stdout or stderr as the script
/// produces it, so a host session job sees output and a service's ready line
/// without waiting for the script to exit. Without it, output is captured only
/// and the capture is unbounded, matching [`BashSession::run`].
#[cfg(target_family = "wasm")]
#[derive(Clone)]
struct Sink {
    forwarded: Option<SinkKind>,
    captured: Arc<std::sync::Mutex<Captured>>,
}

#[cfg(target_family = "wasm")]
impl Sink {
    fn capture(kind: SinkKind, limit: Option<usize>) -> Self {
        Self {
            forwarded: limit.map(|_| kind),
            captured: Arc::new(std::sync::Mutex::new(Captured {
                bytes: Vec::new(),
                limit,
            })),
        }
    }

    /// A stream that is always at end-of-file and discards writes.
    fn null() -> Self {
        Self {
            forwarded: None,
            captured: Arc::new(std::sync::Mutex::new(Captured {
                bytes: Vec::new(),
                limit: Some(0),
            })),
        }
    }

    fn text(&self) -> String {
        let captured = self
            .captured
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        String::from_utf8_lossy(&captured.bytes).into_owned()
    }
}

#[cfg(target_family = "wasm")]
impl brush_core::openfiles::Stream for Sink {
    fn clone_box(&self) -> Box<dyn brush_core::openfiles::Stream> {
        Box::new(self.clone())
    }

    #[cfg(unix)]
    fn try_clone_to_owned(&self) -> Result<std::os::fd::OwnedFd, Error> {
        Err(ErrorKind::CannotConvertToNativeFd.into())
    }

    #[cfg(unix)]
    fn try_borrow_as_fd(&self) -> Result<std::os::fd::BorrowedFd<'_>, Error> {
        Err(ErrorKind::CannotConvertToNativeFd.into())
    }
}

#[cfg(target_family = "wasm")]
impl std::io::Read for Sink {
    fn read(&mut self, _buf: &mut [u8]) -> std::io::Result<usize> {
        Ok(0)
    }
}

#[cfg(target_family = "wasm")]
impl std::io::Write for Sink {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.captured
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(buf);
        match self.forwarded {
            Some(kind) => {
                let forwarded = match kind {
                    SinkKind::Stdout => {
                        let mut out = std::io::stdout().lock();
                        out.write_all(buf).and_then(|()| out.flush())
                    }
                    SinkKind::Stderr => {
                        let mut err = std::io::stderr().lock();
                        err.write_all(buf).and_then(|()| err.flush())
                    }
                };
                forwarded.map(|()| buf.len())
            }
            None => Ok(buf.len()),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match self.forwarded {
            Some(SinkKind::Stdout) => std::io::stdout().flush(),
            Some(SinkKind::Stderr) => std::io::stderr().flush(),
            None => Ok(()),
        }
    }
}

/// A native capture file: brush hands a spawned process the descriptor, so
/// the shell's output only reaches the file. Native is the trusted development
/// path, not the shipped guest; it cannot forward bytes live.
#[cfg(not(target_family = "wasm"))]
struct NativeCapture {
    path: PathBuf,
}

#[cfg(not(target_family = "wasm"))]
impl NativeCapture {
    fn new(dir: &Path, what: &str) -> Self {
        Self {
            path: dir.join(format!(".molecule-{what}-{}", next_capture_id())),
        }
    }

    /// The open file brush and its children write to. Every call truncates,
    /// so the descriptor one stream uses is the only one.
    fn open(&self) -> Result<std::fs::File, String> {
        std::fs::File::create(&self.path).map_err(|e| format!("capture file: {e}"))
    }

    fn text(&self) -> String {
        let bytes = std::fs::read(&self.path).unwrap_or_default();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

#[cfg(not(target_family = "wasm"))]
impl Drop for NativeCapture {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Names the native capture files; WASI has no process id and the guest-local
/// counter alone keeps them distinct.
#[cfg(not(target_family = "wasm"))]
fn next_capture_id() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    NEXT.fetch_add(1, Ordering::Relaxed)
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::sync::Mutex;

    /// In-memory host: `commands` lists names, `spawn` records calls and
    /// answers from a canned table.
    #[derive(Default)]
    struct FakeHost {
        commands: Vec<String>,
        replies: HashMap<String, SpawnOutput>,
        calls: Mutex<Vec<(String, Vec<String>, String)>>,
    }

    impl CommandHost for FakeHost {
        fn commands(&self) -> Vec<String> {
            self.commands.clone()
        }

        fn spawn<'a>(
            &'a self,
            name: &'a str,
            args: Vec<String>,
            _env: Vec<(String, String)>,
            cwd: String,
            _stdin: Vec<u8>,
        ) -> Pin<Box<dyn Future<Output = Result<SpawnOutput, String>> + Send + 'a>> {
            self.calls
                .lock()
                .unwrap()
                .push((name.to_string(), args, cwd));
            let reply = self.replies.get(name).cloned().unwrap_or_default();
            Box::pin(async move { Ok(reply) })
        }
    }

    fn rt() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
    }

    #[test]
    fn test_builtin_echo_is_captured_without_host() {
        rt().block_on(async {
            let host: Arc<dyn CommandHost> = Arc::new(FakeHost::default());
            let mut session = BashSession::new(host, Path::new("/tmp")).await.unwrap();
            let out = session.run("echo hello").await.unwrap();
            assert_eq!(out.exit_code, 0);
            assert_eq!(out.stdout, "hello\n");
        });
    }

    #[test]
    fn test_host_command_is_forwarded_with_tracked_cwd() {
        rt().block_on(async {
            let host = Arc::new(FakeHost {
                commands: vec!["tool".into()],
                replies: HashMap::from([(
                    "tool".to_string(),
                    SpawnOutput {
                        stdout: b"from tool\n".to_vec(),
                        stderr: Vec::new(),
                        exit_code: 3,
                    },
                )]),
                ..Default::default()
            });
            let mut session = BashSession::new(host.clone(), Path::new("/tmp"))
                .await
                .unwrap();
            let out = session.run("cd /var && tool a b").await.unwrap();
            assert_eq!(out.stdout, "from tool\n");
            assert_eq!(out.exit_code, 3);
            let calls = host.calls.lock().unwrap();
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0].0, "tool");
            assert_eq!(calls[0].1, vec!["a".to_string(), "b".to_string()]);
            assert_eq!(calls[0].2, "/var");
        });
    }

    /// Native builds are trusted-only: brush's external spawn hook exists only on
    /// the wasm stub, so a PATH binary the host never registered still runs. This
    /// pins that, so the boundary is stated by a test rather than assumed.
    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn test_native_runs_unregistered_path_binaries_because_native_is_trusted() {
        rt().block_on(async {
            let fake = Arc::new(FakeHost::default());
            let host: Arc<dyn CommandHost> = fake.clone();
            let mut session = BashSession::new(host, Path::new("/tmp")).await.unwrap();
            let out = session.run("sh -c 'echo native'").await.unwrap();
            assert_eq!(out.stdout, "native\n");
            assert!(
                fake.calls.lock().unwrap().is_empty(),
                "the host was not asked"
            );
        });
    }

    #[test]
    fn test_unknown_command_is_127_with_message() {
        rt().block_on(async {
            let host: Arc<dyn CommandHost> = Arc::new(FakeHost::default());
            let mut session = BashSession::new(host, Path::new("/tmp")).await.unwrap();
            let out = session.run("definitely_not_a_command_xyz").await.unwrap();
            assert_eq!(out.exit_code, 127);
            assert!(
                out.stderr
                    .contains("definitely_not_a_command_xyz: command not found")
            );
        });
    }

    /// Natively `sed` and `find` are on PATH, so the formatter is asked
    /// directly, as brush asks it when a wasm shell cannot find a command.
    #[test]
    fn test_command_not_found_names_the_sandbox_alternative() {
        rt().block_on(async {
            let host: Arc<dyn CommandHost> = Arc::new(FakeHost {
                commands: vec!["python3".into(), "rg".into()],
                ..Default::default()
            });
            let session = BashSession::new(host, Path::new("/tmp")).await.unwrap();
            let render = |name: &str| {
                CommandErrorFormatter.format_error(
                    &Error::from(ErrorKind::CommandNotFound(name.to_string())),
                    &session.shell,
                )
            };
            let sed = render("sed");
            assert!(sed.starts_with("sed: command not found\n"), "{sed}");
            assert!(sed.contains("use python3."), "{sed}");
            assert!(sed.contains("lists the available commands"), "{sed}");
            let find = render("find");
            assert!(find.contains("use `rg --files` (-g GLOB)."), "{find}");
            let failed_spawn = render("rg: host refused");
            assert_eq!(failed_spawn, "rg: host refused: command not found\n");
        });
    }

    #[test]
    fn test_forwarded_command_streams_chunks_incrementally_via_spawn_streamed() {
        struct StreamingHost {
            streamed_calls: Mutex<usize>,
        }
        impl CommandHost for StreamingHost {
            fn commands(&self) -> Vec<String> {
                vec!["streamer".to_string()]
            }
            fn spawn<'a>(
                &'a self,
                _name: &'a str,
                _args: Vec<String>,
                _env: Vec<(String, String)>,
                _cwd: String,
                _stdin: Vec<u8>,
            ) -> Pin<Box<dyn Future<Output = Result<SpawnOutput, String>> + Send + 'a>>
            {
                panic!("ForwardedCommand should use spawn_streamed");
            }
            fn spawn_streamed<'a>(
                &'a self,
                _name: &'a str,
                _args: Vec<String>,
                _env: Vec<(String, String)>,
                _cwd: String,
                _stdin: Vec<u8>,
                on_chunk: &'a mut (dyn FnMut(StreamChunk<'_>) + Send),
            ) -> Pin<Box<dyn Future<Output = Result<i32, String>> + Send + 'a>> {
                *self.streamed_calls.lock().unwrap() += 1;
                Box::pin(async move {
                    on_chunk(StreamChunk::Stdout(b"part1-"));
                    tokio::task::yield_now().await;
                    on_chunk(StreamChunk::Stderr(b"warn\n"));
                    on_chunk(StreamChunk::Stdout(b"part2\n"));
                    Ok(0)
                })
            }
        }

        rt().block_on(async {
            let host = Arc::new(StreamingHost {
                streamed_calls: Mutex::new(0),
            });
            let mut session = BashSession::new(host.clone(), Path::new("/tmp"))
                .await
                .unwrap();
            let out = session.run("streamer").await.unwrap();
            assert_eq!(out.exit_code, 0);
            assert_eq!(out.stdout, "part1-part2\n");
            assert_eq!(out.stderr, "warn\n");
            assert_eq!(*host.streamed_calls.lock().unwrap(), 1);
        });
    }

    #[test]
    fn test_parse_bash_invocation_supports_dash_n_script_files_and_flags() {
        let s = |xs: &[&str]| xs.iter().map(|v| (*v).to_string()).collect::<Vec<_>>();

        let c = parse_bash_invocation(&s(&[
            "bash", "-euo", "pipefail", "-c", "echo $1", "my0", "a",
        ]))
        .expect("-euo pipefail -c");
        assert!(c.options.errexit && c.options.nounset && c.options.pipefail);
        assert_eq!(
            c.mode,
            BashMode::Command {
                script: "echo $1".into(),
                arg0: Some("my0".into()),
                args: vec!["a".into()],
            }
        );

        let n = parse_bash_invocation(&s(&["bash", "-n", "/work/check.sh"])).expect("-n file");
        assert!(n.options.noexec);
        assert_eq!(
            n.mode,
            BashMode::File {
                path: "/work/check.sh".into(),
                args: vec![],
            }
        );

        let file = parse_bash_invocation(&s(&["bash", "run.sh", "x", "y"])).expect("script file");
        assert_eq!(
            file.mode,
            BashMode::File {
                path: "run.sh".into(),
                args: vec!["x".into(), "y".into()],
            }
        );

        let stdin = parse_bash_invocation(&s(&["bash", "-e"])).expect("stdin");
        assert!(stdin.options.errexit);
        assert_eq!(stdin.mode, BashMode::Stdin { args: vec![] });

        assert!(parse_bash_invocation(&s(&["bash", "-c"])).is_err());
        assert!(parse_bash_invocation(&s(&["bash", "-Z", "-c", "true"])).is_err());
    }

    #[test]
    fn test_bash_session_check_syntax_options_and_exported_env() {
        rt().block_on(async {
            let host: Arc<dyn CommandHost> = Arc::new(FakeHost::default());
            let mut session = BashSession::new(host, Path::new("/tmp")).await.unwrap();
            assert!(session.check_syntax("if true; then echo ok; fi").is_ok());
            assert!(session.check_syntax("if true; then").is_err());

            session
                .run("export MY_CUSTOM_VAR=hello_world")
                .await
                .unwrap();
            let env = session.exported_env();
            assert!(
                env.iter()
                    .any(|(k, v)| k == "MY_CUSTOM_VAR" && v == "hello_world"),
                "exported var missing: {env:?}"
            );
            assert!(
                !env.iter().any(|(k, _)| k == "PWD" || k == "SHLVL"),
                "internal vars should be filtered: {env:?}"
            );

            session.apply_options(&BashOptions {
                errexit: true,
                nounset: true,
                ..BashOptions::default()
            });
            let out = session.run("false\necho should_not_print").await.unwrap();
            assert_ne!(out.exit_code, 0);
            assert!(!out.stdout.contains("should_not_print"));
        });
    }

    #[test]
    fn test_run_with_timeout_wraps_host_commands_when_host_advertises_timeout() {
        rt().block_on(async {
            let host = Arc::new(FakeHost {
                commands: vec!["timeout".into(), "python3".into()],
                replies: HashMap::from([(
                    "timeout".to_string(),
                    SpawnOutput {
                        stdout: b"ok\n".to_vec(),
                        stderr: Vec::new(),
                        exit_code: 0,
                    },
                )]),
                ..Default::default()
            });
            let mut session = BashSession::new(host.clone(), Path::new("/tmp"))
                .await
                .unwrap();
            let out = session
                .run_with_timeout("python3 -c 'print(1)'", Duration::from_secs(2))
                .await
                .unwrap();
            assert_eq!(out.exit_code, 0);
            assert_eq!(out.stdout, "ok\n");
            let calls = host.calls.lock().unwrap();
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0].0, "timeout");
            let ms: u64 = calls[0].1[0]
                .strip_suffix("ms")
                .expect("ms suffix")
                .parse()
                .expect("numeric ms");
            assert!((1..=2000).contains(&ms), "unexpected timeout arg: {ms}ms");
            assert_eq!(calls[0].1[1..], ["python3", "-c", "print(1)"]);
        });
    }

    #[test]
    fn test_run_with_timeout_detects_host_timeout_and_skips_subsequent_commands() {
        struct TimedOutHost {
            calls: Mutex<Vec<(String, Vec<String>)>>,
        }
        impl CommandHost for TimedOutHost {
            fn commands(&self) -> Vec<String> {
                vec!["timeout".into(), "python3".into(), "second".into()]
            }
            fn spawn<'a>(
                &'a self,
                _name: &'a str,
                _args: Vec<String>,
                _env: Vec<(String, String)>,
                _cwd: String,
                _stdin: Vec<u8>,
            ) -> Pin<Box<dyn Future<Output = Result<SpawnOutput, String>> + Send + 'a>>
            {
                panic!("should use spawn_streamed");
            }
            fn spawn_streamed<'a>(
                &'a self,
                name: &'a str,
                args: Vec<String>,
                _env: Vec<(String, String)>,
                _cwd: String,
                _stdin: Vec<u8>,
                on_chunk: &'a mut (dyn FnMut(StreamChunk<'_>) + Send),
            ) -> Pin<Box<dyn Future<Output = Result<i32, String>> + Send + 'a>> {
                self.calls.lock().unwrap().push((name.to_string(), args));
                Box::pin(async move {
                    on_chunk(StreamChunk::Stdout(b"partial\n"));
                    tokio::time::sleep(Duration::from_millis(120)).await;
                    Ok(124)
                })
            }
        }

        rt().block_on(async {
            let host = Arc::new(TimedOutHost {
                calls: Mutex::new(Vec::new()),
            });
            let mut session = BashSession::new(host.clone(), Path::new("/tmp"))
                .await
                .unwrap();
            let err = session
                .run_with_timeout("python3 -c hang; second", Duration::from_millis(100))
                .await
                .unwrap_err();
            assert!(err.contains("exit code 124"), "got: {err}");
            assert!(err.contains("timed out after 100ms"), "got: {err}");
            assert!(err.contains("partial"), "got: {err}");
            let calls = host.calls.lock().unwrap();
            assert_eq!(
                calls.len(),
                1,
                "subsequent command must not spawn: {calls:?}"
            );
            assert_eq!(calls[0].0, "timeout");
            assert_eq!(calls[0].1[1], "python3");
        });
    }

    #[test]
    fn test_run_with_timeout_preserves_immediate_exit_124_as_normal_exit() {
        rt().block_on(async {
            let host = Arc::new(FakeHost {
                commands: vec!["timeout".into(), "python3".into()],
                replies: HashMap::from([(
                    "timeout".to_string(),
                    SpawnOutput {
                        stdout: Vec::new(),
                        stderr: b"user exit 124\n".to_vec(),
                        exit_code: 124,
                    },
                )]),
                ..Default::default()
            });
            let mut session = BashSession::new(host, Path::new("/tmp")).await.unwrap();
            let out = session
                .run_with_timeout("python3 -c 'raise SystemExit(124)'", Duration::from_secs(5))
                .await
                .expect("early exit 124 should not be rewritten as timeout");
            assert_eq!(out.exit_code, 124);
            assert_eq!(out.stderr, "user exit 124\n");
        });
    }

    #[test]
    fn test_run_with_timeout_cancels_slow_async_host_without_host_timeout() {
        struct SlowHost;
        impl CommandHost for SlowHost {
            fn commands(&self) -> Vec<String> {
                vec!["slow".into()]
            }
            fn spawn<'a>(
                &'a self,
                _name: &'a str,
                _args: Vec<String>,
                _env: Vec<(String, String)>,
                _cwd: String,
                _stdin: Vec<u8>,
            ) -> Pin<Box<dyn Future<Output = Result<SpawnOutput, String>> + Send + 'a>>
            {
                Box::pin(async {
                    tokio::time::sleep(Duration::from_secs(5)).await;
                    Ok(SpawnOutput::default())
                })
            }
        }

        rt().block_on(async {
            let mut session = BashSession::new(Arc::new(SlowHost), Path::new("/tmp"))
                .await
                .unwrap();
            let started = Instant::now();
            let err = session
                .run_with_timeout("slow", Duration::from_millis(120))
                .await
                .unwrap_err();
            assert!(
                started.elapsed() < Duration::from_secs(2),
                "timeout did not abort promptly: {:?}",
                started.elapsed()
            );
            assert!(err.contains("exit code 124"), "got: {err}");
            assert!(err.contains("timed out after 120ms"), "got: {err}");

            let recovered = session
                .run_with_timeout("echo ok", Duration::from_secs(2))
                .await
                .unwrap();
            assert_eq!(recovered.exit_code, 0);
            assert_eq!(recovered.stdout, "ok\n");
        });
    }

    #[test]
    fn test_run_with_timeout_zero_returns_timeout_error_without_spawning() {
        rt().block_on(async {
            let host = Arc::new(FakeHost {
                commands: vec!["tool".into()],
                ..Default::default()
            });
            let mut session = BashSession::new(host.clone(), Path::new("/tmp"))
                .await
                .unwrap();
            let err = session
                .run_with_timeout("tool", Duration::ZERO)
                .await
                .unwrap_err();
            assert!(err.contains("exit code 124"), "got: {err}");
            assert!(err.contains("timed out after 0ms"), "got: {err}");
            assert!(host.calls.lock().unwrap().is_empty());
        });
    }
}
