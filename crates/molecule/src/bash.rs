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
        let dir = self.shell.working_dir().to_path_buf();
        let stdout = Capture::new(&dir);
        let stderr = Capture::new(&dir);
        let mut params = ExecutionParameters::default();
        params.set_fd(
            brush_core::openfiles::OpenFiles::STDIN_FD,
            empty_stdin(&dir)?,
        );
        params.set_fd(brush_core::openfiles::OpenFiles::STDOUT_FD, stdout.open()?);
        params.set_fd(brush_core::openfiles::OpenFiles::STDERR_FD, stderr.open()?);

        ACTIVE_HOST.with(|h| *h.borrow_mut() = Some(self.host.clone()));
        let _guard = ActiveHostGuard;
        let result = self
            .shell
            .run_string(script.to_string(), &SourceInfo::default(), &params)
            .await;
        drop(_guard);

        let (exit_code, stderr_extra) = match result {
            Ok(r) => (u8::from(r.exit_code), String::new()),
            Err(e) => (1, format!("{e}\n")),
        };
        Ok(ScriptOutput {
            exit_code,
            stdout: stdout.read()?,
            stderr: format!("{}{stderr_extra}", stderr.read()?),
        })
    }

    pub fn working_dir(&self) -> PathBuf {
        self.shell.working_dir().to_path_buf()
    }
}

/// Stdin for scripts: an empty file. Without it a forwarded command inherits
/// the host process's stdin and blocks on it. `/dev/null` is not reachable from
/// the guest, which sees only its preopened workspace.
fn empty_stdin(dir: &Path) -> Result<brush_core::openfiles::OpenFile, String> {
    let path = dir.join(format!(".molecule-stdin-{}", next_capture_id()));
    let file = std::fs::File::create(&path).map_err(|e| format!("stdin: {e}"))?;
    drop(file);
    let file = std::fs::File::open(&path).map_err(|e| format!("stdin: {e}"))?;
    std::fs::remove_file(&path).map_err(|e| format!("stdin: {e}"))?;
    Ok(file.into())
}

/// Names brush itself owns; a host command with one of these names must not
/// shadow shell syntax or special builtins.
fn is_reserved(name: &str) -> bool {
    matches!(name, "bash" | "sh" | "source" | ".")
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

/// Where a script's stdout or stderr goes until the script finishes.
///
/// Every command a script runs writes through its own clone of the target.
/// brush's WASI file clones each keep their own seek position, so with a
/// capture file each command overwrote the output of the ones before it. The
/// guest keeps the bytes in memory instead. Native commands need a real file
/// descriptor, so native keeps the temp file.
#[cfg(target_family = "wasm")]
#[derive(Clone, Default)]
struct Capture(Arc<std::sync::Mutex<Vec<u8>>>);

#[cfg(target_family = "wasm")]
impl Capture {
    fn new(_dir: &Path) -> Self {
        Self::default()
    }

    fn open(&self) -> Result<brush_core::openfiles::OpenFile, String> {
        Ok(brush_core::openfiles::OpenFile::Stream(Box::new(
            self.clone(),
        )))
    }

    fn read(&self) -> Result<String, String> {
        let bytes = self
            .0
            .lock()
            .map_err(|_| "capture: a writer panicked".to_string())?;
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
}

#[cfg(target_family = "wasm")]
impl std::io::Read for Capture {
    fn read(&mut self, _buf: &mut [u8]) -> std::io::Result<usize> {
        Ok(0)
    }
}

#[cfg(target_family = "wasm")]
impl std::io::Write for Capture {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0
            .lock()
            .map_err(|_| std::io::Error::other("capture: a writer panicked"))?
            .extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[cfg(target_family = "wasm")]
impl brush_core::openfiles::Stream for Capture {
    fn clone_box(&self) -> Box<dyn brush_core::openfiles::Stream> {
        Box::new(self.clone())
    }
}

#[cfg(not(target_family = "wasm"))]
type Capture = CaptureFile;

/// A brush-writable capture target backed by a temp file, read back after the
/// script finishes.
#[cfg(not(target_family = "wasm"))]
struct CaptureFile {
    path: PathBuf,
}

#[cfg(not(target_family = "wasm"))]
impl CaptureFile {
    /// Lives under `dir` (the shell's working dir).
    fn new(dir: &Path) -> Self {
        let path = dir.join(format!(".molecule-capture-{}", next_capture_id()));
        Self { path }
    }

    fn open(&self) -> Result<brush_core::openfiles::OpenFile, String> {
        std::fs::File::create(&self.path)
            .map(Into::into)
            .map_err(|e| format!("capture file: {e}"))
    }

    fn read(&self) -> Result<String, String> {
        let bytes = std::fs::read(&self.path).unwrap_or_default();
        let _ = std::fs::remove_file(&self.path);
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
}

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
