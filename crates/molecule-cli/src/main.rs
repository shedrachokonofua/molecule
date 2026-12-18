mod telemetry;

fn main() -> anyhow::Result<()> {
    if let Some(path) = std::env::var_os("MOLECULE_TRACE_FILE") {
        telemetry::install(path)?;
    }
    molecule_cli::run()
}
