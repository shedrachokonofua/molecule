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

use ::molecule::bash::{BashSession, CommandHost, SpawnOutput};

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
            let child = molecule::process::spawn::spawn(&molecule::process::spawn::SpawnRequest {
                name: name.to_string(),
                args,
                env,
                cwd,
                stdin,
            })?;
            let mut out = SpawnOutput::default();
            while let Some(chunk) = child.read() {
                match chunk {
                    molecule::process::spawn::OutputChunk::Stdout(bytes) => {
                        out.stdout.extend(bytes)
                    }
                    molecule::process::spawn::OutputChunk::Stderr(bytes) => {
                        out.stderr.extend(bytes)
                    }
                }
            }
            out.exit_code = child.wait();
            Ok(out)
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
    // Host argv is [bash, -c, script]. Anything else is a misuse of the
    // component; say so on stderr and exit nonzero rather than guessing.
    let script = match argv.as_slice() {
        [_, flag, script] if flag == "-c" => script.clone(),
        _ => {
            eprintln!("bash: expected invocation `bash -c <script>`");
            return 2;
        }
    };
    let working_dir = std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("/"));
    let runtime = match tokio::runtime::Builder::new_current_thread().enable_all().build() {
        Ok(runtime) => runtime,
        Err(error) => {
            eprintln!("bash: runtime: {error}");
            return 1;
        }
    };
    let host: Arc<dyn CommandHost> = Arc::new(WitCommandHost);
    let output = runtime.block_on(async {
        let mut session = BashSession::new(host, &working_dir).await?;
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
