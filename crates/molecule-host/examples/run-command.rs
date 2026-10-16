use molecule_host::process::{CommandSpec, run_command};
use molecule_host::registry::Registry;
use molecule_host::workspace::{Workspace, WorkspaceMode};
use std::io::Write;
use std::path::PathBuf;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("Usage: {} <components-dir> <name> [args..]", args[0]);
        std::process::exit(2);
    }

    let components_dir = PathBuf::from(&args[1]);
    let command_name = &args[2];
    let cmd_args = &args[3..];

    let registry = Registry::load(&components_dir)?;
    let cwd = std::env::current_dir()?;
    let workspace = Workspace::new(cwd, WorkspaceMode::ReadWrite);

    let spec = CommandSpec::new(command_name, cmd_args);
    let output = run_command(&registry, &workspace, &spec).await?;

    std::io::stdout().write_all(&output.stdout)?;
    std::io::stderr().write_all(&output.stderr)?;

    std::process::exit(output.code);
}
