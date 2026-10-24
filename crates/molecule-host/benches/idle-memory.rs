//! RSS of a process that does nothing but `Registry::load` and `Host::new`.
//!
//! The criterion bench binary links criterion and its plotting backend, which
//! dominate its RSS, so the idle-host figure for `docs/perf/results.md` is
//! measured here instead. Prints the JSON report to stdout.

use molecule_host::hooks::HostConfig;
use molecule_host::registry::Registry;
use molecule_host::run::Host;
use molecule_host::testing::components_dir;

fn main() -> anyhow::Result<()> {
    let dir = components_dir().ok_or_else(|| anyhow::anyhow!("components directory missing"))?;
    let registry = Registry::load(&dir)?;
    let host = Host::new(HostConfig::new(registry));
    // Keep the host alive past the measurement so its allocations count.
    let rss_mib = rss_mib();
    drop(host);

    let report = serde_json::json!({
        "path": "Host memory, idle",
        "unit": "MiB",
        "target_mib": 100.0,
        "rss_mib": rss_mib,
        "met": rss_mib < 100.0,
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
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
