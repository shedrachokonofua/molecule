//! The `bash` command component: runs one whole shell script with the SDK's
//! brush shell. The host spawns it as `bash -c <script>` for a session job;
//! every non-builtin name the script calls is forwarded to the host's
//! `molecule:process/spawn`, so a script composes the other command
//! components. It is a wasm component, never an OS process.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

wit_bindgen::generate!({
    path: "../../wit",
    world: "bash",
    generate_all,
});

use ::molecule::bash::{
    parse_bash_invocation, BashMode, BashSession, CommandHost, SpawnOutput, StreamChunk,
};

struct WitCommandHost;

impl CommandHost for WitCommandHost {
    fn commands(&self) -> Vec<String> {
        molecule::process::spawn::commands()
    }

    fn spawn<'a>(
        &'a self,
        name: &'a str,
        args: Vec<String>,
        env: Vec<(String, String)>,
        cwd: String,
        stdin: Vec<u8>,
    ) -> Pin<Box<dyn Future<Output = Result<SpawnOutput, String>> + Send + 'a>> {
        Box::pin(async move {
            let mut out = SpawnOutput::default();
            let mut on_chunk = |chunk: StreamChunk<'_>| match chunk {
                StreamChunk::Stdout(bytes) => out.stdout.extend_from_slice(bytes),
                StreamChunk::Stderr(bytes) => out.stderr.extend_from_slice(bytes),
            };
            out.exit_code = self
                .spawn_streamed(name, args, env, cwd, stdin, &mut on_chunk)
                .await?;
            Ok(out)
        })
    }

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
            let child = molecule::process::spawn::spawn(&molecule::process::spawn::SpawnRequest {
                name: name.to_string(),
                args,
                env,
                cwd,
                stdin,
            })?;
            while let Some(chunk) = child.read() {
                match chunk {
                    molecule::process::spawn::OutputChunk::Stdout(bytes) => {
                        on_chunk(StreamChunk::Stdout(&bytes));
                    }
                    molecule::process::spawn::OutputChunk::Stderr(bytes) => {
                        on_chunk(StreamChunk::Stderr(&bytes));
                    }
                }
            }
            Ok(child.wait())
        })
    }
}

struct BashCommand;

export!(BashCommand);

impl exports::wasi::cli::run::Guest for BashCommand {
    fn run() -> Result<(), ()> {
        if let Some(cwd) = wasi::cli::environment::initial_cwd() {
            let _ = std::env::set_current_dir(cwd);
        }
        let code = execute();
        if code == 0 {
            Ok(())
        } else {
            // `exit_with_code` preserves codes other than 0/1; it diverges,
            // so the Err arm below is only for the type checker.
            wasi::cli::exit::exit_with_code(code);
            Err(())
        }
    }
}

fn execute() -> u8 {
    let argv: Vec<String> = std::env::args().collect();
    let invocation = match parse_bash_invocation(&argv) {
        Ok(inv) => inv,
        Err(err) => {
            eprintln!("bash: {err}");
            return 2;
        }
    };
    let (script, arg0, positional_args) = match invocation.mode {
        BashMode::Command { script, arg0, args } => (script, arg0, args),
        BashMode::File { path, args } => match std::fs::read_to_string(&path) {
            Ok(script) => (script, Some(path), args),
            Err(err) => {
                eprintln!("bash: {path}: {err}");
                return if err.kind() == std::io::ErrorKind::NotFound {
                    127
                } else {
                    126
                };
            }
        },
        BashMode::Stdin { args } => {
            use std::io::Read;
            let mut script = String::new();
            if let Err(err) = std::io::stdin().read_to_string(&mut script) {
                eprintln!("bash: stdin: {err}");
                return 1;
            }
            (script, None, args)
        }
    };
    let working_dir = std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("/"));
    let runtime = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            eprintln!("bash: runtime: {error}");
            return 1;
        }
    };
    let host: Arc<dyn CommandHost> = Arc::new(WitCommandHost);
    let output = runtime.block_on(async {
        let mut session =
            BashSession::new_with_args(host, &working_dir, arg0, positional_args).await?;
        session.apply_options(&invocation.options);
        if invocation.options.noexec {
            return match session.check_syntax(&script) {
                Ok(()) => Ok(::molecule::bash::ScriptOutput {
                    exit_code: 0,
                    stdout: String::new(),
                    stderr: String::new(),
                }),
                Err(err) => {
                    eprintln!("bash: syntax error: {err}");
                    Ok(::molecule::bash::ScriptOutput {
                        exit_code: 2,
                        stdout: String::new(),
                        stderr: err,
                    })
                }
            };
        }
        // Forward the script's stdout and stderr to this component's own
        // streams as it writes them, so a session job sees output and a
        // service's ready line while the script is still running.
        session.run_streamed(&script).await
    });
    match output {
        Ok(out) => out.exit_code,
        Err(message) => {
            eprintln!("bash: {message}");
            1
        }
    }
}
