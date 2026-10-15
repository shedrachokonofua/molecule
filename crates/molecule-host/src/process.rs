use std::path::Path;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::task::{Context, Poll};
use tokio::io::AsyncWrite;
use wasmtime::Store;
use wasmtime::component::{Linker, ResourceTable};
use wasmtime_wasi::cli::{IsTerminal, StdoutStream};
use wasmtime_wasi::p2::pipe::{MemoryInputPipe, MemoryOutputPipe};
use wasmtime_wasi::{I32Exit, WasiCtx, WasiCtxBuilder, WasiCtxView, WasiView};

use crate::limits::{Limits, MemoryLimiter};
use crate::registry::Registry;
use crate::workspace::Workspace;

// Re-export WIT OutputChunk
pub use crate::bindings::molecule::process::spawn::OutputChunk;

/// Specification for a command execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandSpec {
    pub name: String,
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
    pub cwd: String,
    pub stdin: Vec<u8>,
}

impl CommandSpec {
    pub fn new(name: impl Into<String>, args: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self {
            name: name.into(),
            args: args.into_iter().map(Into::into).collect(),
            env: Vec::new(),
            cwd: "/work".to_string(),
            stdin: Vec::new(),
        }
    }
}

/// Output of a completed command execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandOutput {
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    pub code: i32,
}

struct CommandStoreState {
    ctx: WasiCtx,
    table: ResourceTable,
    limiter: MemoryLimiter,
}

/// Trap a command once its absolute deadline passes, yielding to the executor at
/// every epoch tick so a looping command cannot starve other tasks on the runtime.
fn set_command_deadline(store: &mut Store<CommandStoreState>, limits: &Limits) {
    let deadline_at = std::time::Instant::now() + limits.epoch_deadline;
    store.set_epoch_deadline(1);
    store.epoch_deadline_callback(move |_| {
        if std::time::Instant::now() >= deadline_at {
            return Err(wasmtime::Error::msg("epoch deadline exceeded"));
        }
        Ok(wasmtime::UpdateDeadline::Yield(1))
    });
}

impl WasiView for CommandStoreState {
    fn ctx(&mut self) -> WasiCtxView<'_> {
        WasiCtxView {
            ctx: &mut self.ctx,
            table: &mut self.table,
        }
    }
}

/// Run a command using default limits.
pub async fn run_command(
    registry: &Registry,
    workspace: &Workspace,
    spec: &CommandSpec,
) -> anyhow::Result<CommandOutput> {
    run_command_with_limits(registry, workspace, spec, &Limits::default()).await
}

/// Run a command using explicit limits.
pub async fn run_command_with_limits(
    registry: &Registry,
    workspace: &Workspace,
    spec: &CommandSpec,
    limits: &Limits,
) -> anyhow::Result<CommandOutput> {
    run_command_with_options(registry, workspace, spec, limits, workspace.skills_dir()).await
}

/// Run a command with explicit limits and optional skills dir preopen.
pub async fn run_command_with_options(
    registry: &Registry,
    workspace: &Workspace,
    spec: &CommandSpec,
    limits: &Limits,
    skills_dir: Option<&Path>,
) -> anyhow::Result<CommandOutput> {
    let component = match registry.get(&spec.name) {
        Some(c) => c,
        None => {
            return Ok(CommandOutput {
                stdout: Vec::new(),
                stderr: format!("{}: command not found\n", spec.name).into_bytes(),
                code: 127,
            });
        }
    };

    let mut builder = WasiCtxBuilder::new();

    // Configure argv: [name, args..]
    let mut argv = vec![spec.name.clone()];
    argv.extend(spec.args.clone());
    builder.args(&argv);

    // Configure env
    builder.envs(&spec.env);

    // Configure cwd
    builder.initial_cwd(&spec.cwd);

    // Configure stdin
    builder.stdin(MemoryInputPipe::new(spec.stdin.clone()));

    // Configure stdout & stderr
    let stdout_pipe = MemoryOutputPipe::new(10 * 1024 * 1024);
    let stderr_pipe = MemoryOutputPipe::new(10 * 1024 * 1024);
    builder.stdout(stdout_pipe.clone());
    builder.stderr(stderr_pipe.clone());

    // Configure workspace preopens
    let effective_skills = skills_dir.or_else(|| workspace.skills_dir());
    let effective_ws = workspace
        .clone()
        .with_skills_dir(effective_skills.map(Path::to_path_buf));
    effective_ws.apply_to_wasi(&mut builder)?;

    let wasi_ctx = builder.build();
    let state = CommandStoreState {
        ctx: wasi_ctx,
        table: ResourceTable::new(),
        limiter: MemoryLimiter::new(limits.memory_bytes),
    };

    let mut store = Store::new(registry.engine(), state);
    store.limiter(|s| &mut s.limiter);
    set_command_deadline(&mut store, limits);

    let mut linker = Linker::<CommandStoreState>::new(registry.engine());
    crate::linker::add_wasi_to_linker(&mut linker)?;

    let command =
        wasmtime_wasi::p2::bindings::Command::instantiate_async(&mut store, component, &linker)
            .await?;
    let run_res = command.wasi_cli_run().call_run(&mut store).await;

    let code = match run_res {
        Ok(Ok(())) => 0,
        Ok(Err(())) => 1,
        Err(err) => {
            if let Some(exit) = err.downcast_ref::<I32Exit>() {
                exit.0
            } else {
                return Err(err.into());
            }
        }
    };

    Ok(CommandOutput {
        stdout: stdout_pipe.contents().to_vec(),
        stderr: stderr_pipe.contents().to_vec(),
        code,
    })
}

// ---------------------------------------------------------------------------
// Streaming Process / Child for molecule:process/spawn
// ---------------------------------------------------------------------------

struct ChunkWriter {
    sender: tokio::sync::mpsc::Sender<OutputChunk>,
    is_stderr: bool,
    output_failed: Arc<AtomicBool>,
}

impl AsyncWrite for ChunkWriter {
    fn poll_write(
        self: Pin<&mut Self>,
        _cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<std::io::Result<usize>> {
        if buf.is_empty() {
            return Poll::Ready(Ok(0));
        }
        if self.output_failed.load(Ordering::Relaxed) {
            return Poll::Ready(Err(std::io::Error::other(
                "command output buffer full or closed",
            )));
        }
        match self.sender.try_reserve() {
            Ok(permit) => {
                let n = buf.len().min(16 * 1024);
                let bytes = buf[..n].to_vec();
                permit.send(if self.is_stderr {
                    OutputChunk::Stderr(bytes)
                } else {
                    OutputChunk::Stdout(bytes)
                });
                Poll::Ready(Ok(n))
            }
            Err(_) => {
                self.output_failed.store(true, Ordering::Relaxed);
                Poll::Ready(Err(std::io::Error::other(
                    "command output buffer full or closed",
                )))
            }
        }
    }

    fn poll_flush(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Poll::Ready(Ok(()))
    }

    fn poll_shutdown(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Poll::Ready(Ok(()))
    }
}

struct StreamingPipe {
    sender: tokio::sync::mpsc::Sender<OutputChunk>,
    is_stderr: bool,
    output_failed: Arc<AtomicBool>,
}

impl IsTerminal for StreamingPipe {
    fn is_terminal(&self) -> bool {
        false
    }
}

impl StdoutStream for StreamingPipe {
    fn async_stream(&self) -> Box<dyn AsyncWrite + Send + Sync> {
        Box::new(ChunkWriter {
            sender: self.sender.clone(),
            is_stderr: self.is_stderr,
            output_failed: self.output_failed.clone(),
        })
    }
}

/// A running child command process providing streaming chunks and exit code.
pub struct ChildProcess {
    receiver: tokio::sync::mpsc::Receiver<OutputChunk>,
    join_handle: Option<tokio::task::JoinHandle<i32>>,
    exit_code: Option<i32>,
}

impl ChildProcess {
    pub async fn read(&mut self) -> Option<OutputChunk> {
        self.receiver.recv().await
    }

    /// Wait for the child process to complete and return its exit code.
    ///
    /// Wait-before-read never blocks on a full channel; overflow is a command failure,
    /// and buffered chunks remain readable. No output loss is reported as successful execution.
    pub async fn wait(&mut self) -> i32 {
        if let Some(code) = self.exit_code {
            return code;
        }
        if let Some(handle) = self.join_handle.as_mut() {
            let code = handle.await.unwrap_or(-1);
            self.join_handle = None;
            self.exit_code = Some(code);
            return code;
        }
        self.exit_code.unwrap_or(0)
    }
}

/// Spawn a command streaming stdout and stderr chunks into a ChildProcess.
pub fn spawn_command(
    registry: &Registry,
    workspace: &Workspace,
    spec: &CommandSpec,
    limits: &Limits,
    skills_dir: Option<&Path>,
) -> ChildProcess {
    let (sender, receiver) = tokio::sync::mpsc::channel(64);
    let output_failed = Arc::new(AtomicBool::new(false));

    let component = match registry.get(&spec.name) {
        Some(c) => c.clone(),
        None => {
            let mut msg = format!("{}: command not found\n", spec.name).into_bytes();
            msg.truncate(16 * 1024);
            if sender.try_send(OutputChunk::Stderr(msg)).is_err() {
                output_failed.store(true, Ordering::Relaxed);
            }
            drop(sender);
            return ChildProcess {
                receiver,
                join_handle: None,
                exit_code: Some(127),
            };
        }
    };

    let engine = registry.engine().clone();
    let spec = spec.clone();
    let limits = *limits;
    let workspace = workspace.clone();
    let skills_dir = skills_dir.map(Path::to_path_buf);
    let task_output_failed = output_failed.clone();

    let join_handle = tokio::spawn(async move {
        let mut builder = WasiCtxBuilder::new();

        let mut argv = vec![spec.name.clone()];
        argv.extend(spec.args.clone());
        builder.args(&argv);
        builder.envs(&spec.env);
        builder.initial_cwd(&spec.cwd);
        builder.stdin(MemoryInputPipe::new(spec.stdin));

        builder.stdout(StreamingPipe {
            sender: sender.clone(),
            is_stderr: false,
            output_failed: task_output_failed.clone(),
        });
        builder.stderr(StreamingPipe {
            sender: sender.clone(),
            is_stderr: true,
            output_failed: task_output_failed.clone(),
        });

        let effective_skills = skills_dir.or_else(|| workspace.skills_dir().map(Path::to_path_buf));
        let effective_ws = workspace.with_skills_dir(effective_skills);
        if let Err(e) = effective_ws.apply_to_wasi(&mut builder) {
            let mut msg = format!("wasi preopen error: {e}\n").into_bytes();
            msg.truncate(16 * 1024);
            if sender.try_send(OutputChunk::Stderr(msg)).is_err() {
                task_output_failed.store(true, Ordering::Relaxed);
            }
            return 1;
        }

        let wasi_ctx = builder.build();
        let state = CommandStoreState {
            ctx: wasi_ctx,
            table: ResourceTable::new(),
            limiter: MemoryLimiter::new(limits.memory_bytes),
        };

        let mut store = Store::new(&engine, state);
        store.limiter(|s| &mut s.limiter);
        set_command_deadline(&mut store, &limits);

        let mut linker = Linker::<CommandStoreState>::new(&engine);
        if let Err(e) = crate::linker::add_wasi_to_linker(&mut linker) {
            let mut msg = format!("linker error: {e}\n").into_bytes();
            msg.truncate(16 * 1024);
            if sender.try_send(OutputChunk::Stderr(msg)).is_err() {
                task_output_failed.store(true, Ordering::Relaxed);
            }
            return 1;
        }

        let command = match wasmtime_wasi::p2::bindings::Command::instantiate_async(
            &mut store, &component, &linker,
        )
        .await
        {
            Ok(cmd) => cmd,
            Err(e) => {
                let mut msg = format!("instantiate error: {e}\n").into_bytes();
                msg.truncate(16 * 1024);
                if sender.try_send(OutputChunk::Stderr(msg)).is_err() {
                    task_output_failed.store(true, Ordering::Relaxed);
                }
                return 1;
            }
        };

        let run_res = command.wasi_cli_run().call_run(&mut store).await;
        // Drop store so sender inside streaming pipe drops
        drop(store);
        drop(sender);

        let code = match run_res {
            Ok(Ok(())) => 0,
            Ok(Err(())) => 1,
            Err(err) => {
                if let Some(exit) = err.downcast_ref::<I32Exit>() {
                    exit.0
                } else {
                    -1
                }
            }
        };

        if task_output_failed.load(Ordering::Relaxed) {
            -1
        } else {
            code
        }
    });

    ChildProcess {
        receiver,
        join_handle: Some(join_handle),
        exit_code: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use tokio::io::AsyncWriteExt;

    #[tokio::test]
    async fn test_chunk_writer_overflow() {
        let (sender, mut receiver) = tokio::sync::mpsc::channel(64);
        let output_failed = Arc::new(AtomicBool::new(false));
        let mut writer = ChunkWriter {
            sender,
            is_stderr: false,
            output_failed: output_failed.clone(),
        };

        let data = vec![1u8; 10];
        for i in 0..64 {
            let n = writer
                .write(&data)
                .await
                .expect("initial 64 writes succeed");
            assert_eq!(n, 10, "wrote 10 bytes on iteration {i}");
        }
        assert!(!output_failed.load(Ordering::Relaxed));

        // 65th write should fail
        let res = writer.write(&data).await;
        assert!(res.is_err(), "65th write must error due to full buffer");
        assert!(output_failed.load(Ordering::Relaxed));

        // Enqueued items should be exactly 64
        let mut count = 0;
        while let Ok(chunk) = receiver.try_recv() {
            match chunk {
                OutputChunk::Stdout(b) => assert_eq!(b.len(), 10),
                _ => panic!("expected stdout chunk"),
            }
            count += 1;
        }
        assert_eq!(count, 64, "expected exactly 64 enqueued chunks");
    }

    const LOOPING_COMMAND_WAT: &str = r#"
        (component
            (type $run-sig (func (result (result))))
            (core module $m
                (func (export "run") (result i32)
                    (loop (br 0))
                    (i32.const 0)
                )
            )
            (core instance $i (instantiate $m))
            (func $r (type $run-sig)
                (canon lift (core func $i "run"))
            )
            (instance $run_inst (export "run" (func $r)))
            (export "wasi:cli/run@0.2.12" (instance $run_inst))
        )
    "#;

    fn looping_registry() -> (tempfile::TempDir, Registry) {
        let temp = tempfile::tempdir().expect("tempdir");
        let bytes = wat::parse_str(LOOPING_COMMAND_WAT).expect("valid WAT");
        std::fs::write(temp.path().join("looper.wasm"), bytes).expect("write component");
        let registry = Registry::load(temp.path()).expect("load registry");
        (temp, registry)
    }

    #[tokio::test(flavor = "current_thread")]
    async fn test_looping_commands_yield() {
        let (_temp, registry) = looping_registry();
        let workspace = Workspace::new(
            tempfile::tempdir().expect("tempdir").path().to_path_buf(),
            crate::workspace::WorkspaceMode::ReadWrite,
        );
        let limits = Limits {
            epoch_deadline: Duration::from_secs(1),
            memory_bytes: 512 * 1024 * 1024,
        };
        let spec = CommandSpec::new("looper", Vec::<String>::new());

        // Subcase 1: Direct path
        {
            let reg = registry.clone();
            let ws = workspace.clone();
            let sp = spec.clone();
            let direct_handle = tokio::spawn(async move {
                run_command_with_limits(&reg, &ws, &sp, &limits).await
            });

            let (tx, rx) = tokio::sync::oneshot::channel();
            let timer_handle = tokio::spawn(async move {
                let timer_start = std::time::Instant::now();
                while timer_start.elapsed() < Duration::from_millis(30) {
                    let mut yielded = false;
                    std::future::poll_fn(|cx| {
                        if yielded {
                            std::task::Poll::Ready(())
                        } else {
                            yielded = true;
                            cx.waker().wake_by_ref();
                            std::task::Poll::Pending
                        }
                    })
                    .await;
                }
                let _ = tx.send((true, timer_start.elapsed()));
            });

            let (progress, timer_elapsed) = rx.await.expect("receive timer result");
            direct_handle.abort();
            let _ = direct_handle.await;
            timer_handle.await.expect("join timer task");

            assert!(progress, "timer must record progress");
            assert!(
                timer_elapsed < Duration::from_millis(300),
                "direct path: timer fired after {timer_elapsed:?}"
            );
        }

        // Subcase 2: Streaming path
        {
            let mut child = spawn_command(&registry, &workspace, &spec, &limits, None);

            let (tx, rx) = tokio::sync::oneshot::channel();
            let timer_handle = tokio::spawn(async move {
                let timer_start = std::time::Instant::now();
                while timer_start.elapsed() < Duration::from_millis(30) {
                    let mut yielded = false;
                    std::future::poll_fn(|cx| {
                        if yielded {
                            std::task::Poll::Ready(())
                        } else {
                            yielded = true;
                            cx.waker().wake_by_ref();
                            std::task::Poll::Pending
                        }
                    })
                    .await;
                }
                let _ = tx.send((true, timer_start.elapsed()));
            });

            let (progress, timer_elapsed) = rx.await.expect("receive timer result");
            child.join_handle.as_ref().unwrap().abort();
            let _ = child.wait().await;
            timer_handle.await.expect("join timer task");

            assert!(progress, "timer must record progress");
            assert!(
                timer_elapsed < Duration::from_millis(300),
                "streaming path: timer fired after {timer_elapsed:?}"
            );
        }
    }
}
