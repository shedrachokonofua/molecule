use std::path::Path;
use std::pin::Pin;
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
    store.set_epoch_deadline(limits.deadline_ticks());
    store.epoch_deadline_trap();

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
    sender: tokio::sync::mpsc::UnboundedSender<OutputChunk>,
    is_stderr: bool,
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
        let chunk = if self.is_stderr {
            OutputChunk::Stderr(buf.to_vec())
        } else {
            OutputChunk::Stdout(buf.to_vec())
        };
        let _ = self.sender.send(chunk);
        Poll::Ready(Ok(buf.len()))
    }

    fn poll_flush(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Poll::Ready(Ok(()))
    }

    fn poll_shutdown(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Poll::Ready(Ok(()))
    }
}

struct StreamingPipe {
    sender: tokio::sync::mpsc::UnboundedSender<OutputChunk>,
    is_stderr: bool,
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
        })
    }
}

/// A running child command process providing streaming chunks and exit code.
pub struct ChildProcess {
    receiver: tokio::sync::mpsc::UnboundedReceiver<OutputChunk>,
    join_handle: Option<tokio::task::JoinHandle<i32>>,
    exit_code: Option<i32>,
}

impl ChildProcess {
    pub async fn read(&mut self) -> Option<OutputChunk> {
        self.receiver.recv().await
    }

    pub async fn wait(&mut self) -> i32 {
        if let Some(code) = self.exit_code {
            return code;
        }
        if let Some(handle) = self.join_handle.take() {
            let code = handle.await.unwrap_or(-1);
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
    let (sender, receiver) = tokio::sync::mpsc::unbounded_channel();

    let component = match registry.get(&spec.name) {
        Some(c) => c.clone(),
        None => {
            let _ = sender.send(OutputChunk::Stderr(
                format!("{}: command not found\n", spec.name).into_bytes(),
            ));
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
        });
        builder.stderr(StreamingPipe {
            sender: sender.clone(),
            is_stderr: true,
        });

        let effective_skills = skills_dir.or_else(|| workspace.skills_dir().map(Path::to_path_buf));
        let effective_ws = workspace.with_skills_dir(effective_skills);
        if let Err(e) = effective_ws.apply_to_wasi(&mut builder) {
            let _ = sender.send(OutputChunk::Stderr(
                format!("wasi preopen error: {e}\n").into_bytes(),
            ));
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
        store.set_epoch_deadline(limits.deadline_ticks());
        store.epoch_deadline_trap();

        let mut linker = Linker::<CommandStoreState>::new(&engine);
        if let Err(e) = crate::linker::add_wasi_to_linker(&mut linker) {
            let _ = sender.send(OutputChunk::Stderr(
                format!("linker error: {e}\n").into_bytes(),
            ));
            return 1;
        }

        let command = match wasmtime_wasi::p2::bindings::Command::instantiate_async(
            &mut store, &component, &linker,
        )
        .await
        {
            Ok(cmd) => cmd,
            Err(e) => {
                let _ = sender.send(OutputChunk::Stderr(
                    format!("instantiate error: {e}\n").into_bytes(),
                ));
                return 1;
            }
        };

        let run_res = command.wasi_cli_run().call_run(&mut store).await;
        // Drop store so sender inside streaming pipe drops
        drop(store);
        drop(sender);

        match run_res {
            Ok(Ok(())) => 0,
            Ok(Err(())) => 1,
            Err(err) => {
                if let Some(exit) = err.downcast_ref::<I32Exit>() {
                    exit.0
                } else {
                    -1
                }
            }
        }
    });

    ChildProcess {
        receiver,
        join_handle: Some(join_handle),
        exit_code: None,
    }
}
