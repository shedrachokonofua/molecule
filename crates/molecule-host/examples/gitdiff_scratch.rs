// SCRATCH: differential harness, deleted before the branch is pushed.
use molecule_host::process::{CommandSpec, run_command};
use molecule_host::registry::Registry;
use molecule_host::workspace::{Workspace, WorkspaceMode};
use std::io::Write;
use std::path::PathBuf;
use std::process::Command as Std;

const ENV: &[(&str, &str)] = &[
    ("GIT_AUTHOR_NAME", "Molecule Test"),
    ("GIT_AUTHOR_EMAIL", "test@molecule.invalid"),
    ("GIT_AUTHOR_DATE", "2024-01-02T03:04:05+00:00"),
    ("GIT_COMMITTER_NAME", "Molecule Committer"),
    ("GIT_COMMITTER_EMAIL", "committer@molecule.invalid"),
    ("GIT_COMMITTER_DATE", "2024-01-02T03:05:06+00:00"),
];

// Usage: gitdiff_scratch <components-dir> <script-file>
// Script: one step per line. `$ <args>` runs git; `> <path> <text>` writes a file;
// `@<dir>` changes the working subdirectory for following steps (rel to repo root).
#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let argv: Vec<String> = std::env::args().collect();
    let registry = Registry::load(&PathBuf::from(&argv[1]))?;
    let script = std::fs::read_to_string(&argv[2])?;
    let comp_ws_dir = tempfile::tempdir()?;
    let nat_dir = tempfile::tempdir()?;
    let home = tempfile::tempdir()?;
    let comp_ws = Workspace::new(comp_ws_dir.path().to_path_buf(), WorkspaceMode::ReadWrite);
    let mut sub = String::new();
    let mut extra: Vec<(String, String)> = Vec::new();
    let mut ok = true;
    for line in script.lines() {
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(rest) = line.strip_prefix("> ") {
            let (path, text) = rest.split_once(' ').unwrap_or((rest, ""));
            let text = text.replace("\\n", "\n").replace("\\0", "\0");
            for root in [comp_ws_dir.path(), nat_dir.path()] {
                let f = root.join(&sub).join(path);
                if let Some(p) = f.parent() {
                    std::fs::create_dir_all(p)?;
                }
                std::fs::write(f, text.as_bytes())?;
            }
            continue;
        }
        if let Some(p) = line.strip_prefix("rm ") {
            for root in [comp_ws_dir.path(), nat_dir.path()] {
                std::fs::remove_file(root.join(&sub).join(p.trim()))?;
            }
            continue;
        }
        if let Some(kv) = line.strip_prefix("env ") {
            let (k, v) = kv.split_once('=').expect("env K=V");
            extra.retain(|(ek, _)| ek != k);
            extra.push((k.to_string(), v.to_string()));
            continue;
        }
        if let Some(d) = line.strip_prefix('@') {
            sub = d.trim().to_string();
            std::fs::create_dir_all(nat_dir.path().join(&sub))?;
            std::fs::create_dir_all(comp_ws_dir.path().join(&sub))?;
            continue;
        }
        let args_src = line.strip_prefix("$ ").unwrap_or(line);
        let args: Vec<String> = shell_words(args_src);
        let cwd = if sub.is_empty() {
            "/work".to_string()
        } else {
            format!("/work/{sub}")
        };
        let mut env: Vec<(String, String)> = ENV
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        for (k, v) in &extra {
            env.retain(|(ek, _)| ek != k);
            env.push((k.clone(), v.clone()));
        }
        let spec = CommandSpec {
            name: "git".into(),
            args: args.clone(),
            env,
            cwd,
            stdin: vec![],
        };
        let comp = run_command(&registry, &comp_ws, &spec).await?;
        let nat = Std::new("git")
            .current_dir(nat_dir.path().join(&sub))
            .args(["-c", "init.defaultBranch=master"])
            .args(&args)
            .env_clear()
            .env("PATH", std::env::var("PATH").unwrap_or_default())
            .env("HOME", home.path())
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .envs(ENV.iter().copied())
            .envs(extra.iter().map(|(k, v)| (k.as_str(), v.as_str())))
            .output()?;
        let nat_code = nat.status.code().unwrap_or(-1);
        let norm = |b: &[u8], d: &str| {
            String::from_utf8_lossy(b)
                .replace(d, "<REPO>")
                .replace("/.git/", "/.git")
        };
        let cs = norm(&comp.stdout, "/work");
        let ns = norm(&nat.stdout, &nat_dir.path().display().to_string());
        let ce = norm(&comp.stderr, "/work");
        let ne = norm(&nat.stderr, &nat_dir.path().display().to_string());
        let same = cs == ns && ce == ne && comp.code == nat_code;
        ok &= same;
        println!("=== {} {}", if same { "SAME" } else { "DIFF" }, args_src);
        if !same {
            println!("--- comp exit={} stdout:\n{cs}--- comp stderr:\n{ce}", comp.code);
            println!("--- nat  exit={} stdout:\n{ns}--- nat  stderr:\n{ne}", nat_code);
        }
        std::io::stdout().flush()?;
    }
    println!("ALL_SAME={ok}");
    Ok(())
}

fn shell_words(s: &str) -> Vec<String> {
    s.split_whitespace().map(str::to_string).collect()
}
