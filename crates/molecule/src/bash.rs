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

use brush_core::builtins::Registration;
use brush_core::error::{Error, ErrorKind};
use brush_core::extensions::{ErrorFormatter, ShellExtensionsImpl};
use brush_core::{ExecutionParameters, ExecutionResult, Shell, SourceInfo};

type ShellExt = ShellExtensionsImpl<CommandErrorFormatter>;

/// Renders unknown commands as `<name>: command not found` (the shell's
/// convention) instead of brush's default `error: command not found: <name>`.
#[derive(Clone, Default)]
pub struct CommandErrorFormatter;

impl ErrorFormatter for CommandErrorFormatter {
    fn format_error(
        &self,
        error: &Error,
        shell: &Shell<impl brush_core::extensions::ShellExtensions>,
    ) -> String {
        let _ = shell;
        match error.kind() {
            ErrorKind::CommandNotFound(name) => format!("{name}: command not found\n"),
            _ => format!("error: {error:#}\n"),
        }
    }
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

thread_local! {
    /// The host for the `run_string` call in progress on this thread. Brush
    /// builtins are plain fn pointers and cannot capture state, so forwarding
    /// builtins read the host from here. Set and cleared by `BashSession::run`.
    static ACTIVE_HOST: RefCell<Option<Arc<dyn CommandHost>>> = const { RefCell::new(None) };
}

struct ActiveHostGuard;

impl Drop for ActiveHostGuard {
    fn drop(&mut self) {
        ACTIVE_HOST.with(|h| h.borrow_mut().take());
    }
}

#[cfg(target_family = "wasm")]
struct NotFoundChild {
    stderr: Vec<u8>,
    offset: usize,
}

#[cfg(target_family = "wasm")]
impl brush_core::sys::process::ExternalChild for NotFoundChild {
    fn write_stdin(&mut self, data: &[u8]) -> std::io::Result<usize> {
        Ok(data.len())
    }

    fn close_stdin(&mut self) {}

    fn read_stdout(&mut self, _buf: &mut [u8]) -> std::io::Result<usize> {
        Ok(0)
    }

    fn read_stderr(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let rest = &self.stderr[self.offset..];
        let n = rest.len().min(buf.len());
        buf[..n].copy_from_slice(&rest[..n]);
        self.offset += n;
        Ok(n)
    }

    fn wait(&mut self) -> std::io::Result<i32> {
        Ok(127)
    }
}

#[cfg(target_family = "wasm")]
fn not_found_spawn(
    name: &str,
    _args: &[String],
    _env: Vec<(String, String)>,
    _cwd: &str,
) -> brush_core::sys::process::SpawnResult {
    if name.contains(['/', '\\']) {
        return Err(brush_core::sys::process::SpawnError::NotFound(name.into()));
    }
    Ok(Box::new(NotFoundChild {
        stderr: format!("{name}: command not found\n").into_bytes(),
        offset: 0,
    }))
}

#[cfg(target_family = "wasm")]
fn install_not_found_spawn_handler() {
    thread_local! {
        static INSTALLED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    if INSTALLED.with(|installed| installed.replace(true)) {
        return;
    }
    brush_core::sys::process::set_spawn_handler(Box::new(not_found_spawn));
}

/// A brush shell whose working dir and exported env persist across `run` calls.
pub struct BashSession {
    shell: Shell<ShellExt>,
    host: Arc<dyn CommandHost>,
}

impl BashSession {
    /// Build a shell rooted at `working_dir`, with every host command
    /// registered as a forwarding builtin.
    pub async fn new(host: Arc<dyn CommandHost>, working_dir: &Path) -> Result<Self, String> {
        let mut builtins =
            brush_builtins::default_builtins::<ShellExt>(brush_builtins::BuiltinSet::BashMode);
        for name in host.commands() {
            if is_reserved(&name) || builtins.contains_key(&name) {
                continue;
            }
            builtins.insert(name, forwarding_registration());
        }
        let shell = Shell::builder_with_extensions::<ShellExt>()
            .builtins(builtins)
            .working_dir(working_dir.to_path_buf())
            .build()
            .await
            .map_err(|e| format!("failed to build shell: {e}"))?;
        // The wasm stub of brush's executable check accepts any bare name, so an
        // unregistered name would fail with 126 instead of 127. Brush consults the
        // spawn handler before its PATH search, so it answers those names first.
        // Native brush has no such hook, so native shells run PATH binaries too:
        // native is a trusted development path, not a sandbox.
        #[cfg(target_family = "wasm")]
        install_not_found_spawn_handler();
        Ok(Self { shell, host })
    }

    /// Run `script` (bash semantics) and capture its stdout and stderr.
    pub async fn run(&mut self, script: &str) -> Result<ScriptOutput, String> {
        self.execute(script, None).await
    }

    /// Run `script`, forwarding every byte it writes to stdout and stderr to
    /// this component's own stdout and stderr while it runs. A session job
    /// therefore sees output, and a service's ready line, without waiting for
    /// the script to exit. The returned streams keep the last
    /// [`STREAM_CAPTURE_LIMIT`] bytes: the host owns the durable job output,
    /// and a long-lived service must not grow the guest's memory without end.
    pub async fn run_streamed(&mut self, script: &str) -> Result<ScriptOutput, String> {
        self.execute(script, Some(STREAM_CAPTURE_LIMIT)).await
    }

    /// `forward` is the per-stream capture bound: `None` captures everything
    /// and writes nothing out, `Some(limit)` also forwards live and keeps a
    /// bounded tail.
    async fn execute(
        &mut self,
        script: &str,
        forward: Option<usize>,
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

        ACTIVE_HOST.with(|h| *h.borrow_mut() = Some(self.host.clone()));
        let _guard = ActiveHostGuard;
        let source = SourceInfo::default();
        let result = self
            .shell
            .run_string(script.to_string(), &source, &params)
            .await;
        drop(_guard);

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
    Registration {
        execute_func: forward_command,
        content_func: forward_content,
        disabled: false,
        special_builtin: false,
        declaration_builtin: false,
    }
}

fn forward_content(
    name: &str,
    _content_type: brush_core::builtins::ContentType,
    _options: &brush_core::builtins::ContentOptions,
) -> Result<String, brush_core::Error> {
    Ok(format!("{name} - molecule host command"))
}

fn forward_command(
    context: brush_core::commands::ExecutionContext<'_, ShellExt>,
    args: Vec<brush_core::CommandArg>,
) -> Pin<Box<dyn Future<Output = Result<ExecutionResult, brush_core::Error>> + Send + '_>> {
    Box::pin(async move {
        let name = context.command_name.clone();
        let argv: Vec<String> = args.iter().skip(1).map(|a| a.to_string()).collect();
        let cwd = context.shell.working_dir().to_string_lossy().into_owned();
        let env: Vec<(String, String)> = context
            .shell
            .env()
            .iter_exported()
            .map(|(k, v)| (k.clone(), v.value().to_cow_str(context.shell).into_owned()))
            .collect();

        let stdin = read_all(context.stdin());
        let host = ACTIVE_HOST.with(|h| h.borrow().clone()).ok_or_else(|| {
            brush_core::error::Error::from(brush_core::ErrorKind::CommandNotFound(name.clone()))
        })?;
        let output = host
            .spawn(&name, argv, env, cwd, stdin)
            .await
            .map_err(|e| {
                brush_core::error::Error::from(brush_core::ErrorKind::CommandNotFound(format!(
                    "{name}: {e}"
                )))
            })?;

        let mut out = context.stdout();
        std::io::Write::write_all(&mut out, &output.stdout)?;
        let mut err = context.stderr();
        std::io::Write::write_all(&mut err, &output.stderr)?;
        Ok(ExecutionResult::new(output.exit_code.clamp(0, 255) as u8))
    })
}

fn read_all(mut reader: impl std::io::Read) -> Vec<u8> {
    let mut buf = Vec::new();
    let _ = std::io::Read::read_to_end(&mut reader, &mut buf);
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
        if let Some(limit) = self.limit {
            if self.bytes.len() > limit {
                let excess = self.bytes.len() - limit;
                self.bytes.drain(..excess);
            }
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
}
