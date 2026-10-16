use std::path::Path;
use std::process::Command as StdCommand;

use molecule_host::process::{CommandOutput, CommandSpec, run_command};
use molecule_host::registry::Registry;
use molecule_host::testing::{components_dir, require_component, temp_workspace};
use molecule_host::workspace::Workspace;

const AUTHOR_DATE: &str = "2024-01-02T03:04:05+00:00";
const COMMITTER_DATE: &str = "2024-01-02T03:05:06+00:00";

/// One scripted step, run through the component and through native git in twin
/// directories. `Git` runs from the repository root, or from `sub` when `in_sub` is set.
enum Step {
    Git {
        args: &'static [&'static str],
        in_sub: bool,
    },
    Edit {
        path: &'static str,
        contents: &'static str,
    },
}

const fn git(args: &'static [&'static str]) -> Step {
    Step::Git {
        args,
        in_sub: false,
    }
}

const SCRIPT: &[Step] = &[
    git(&["init"]),
    Step::Edit {
        path: "a.txt",
        contents: "one\n",
    },
    git(&["add", "a.txt"]),
    git(&["commit", "-m", "first"]),
    git(&["branch", "feature"]),
    git(&["checkout", "-b", "topic"]),
    Step::Edit {
        path: "a.txt",
        contents: "one\ntwo\n",
    },
    Step::Edit {
        path: "c.txt",
        contents: "new\n",
    },
    git(&["status", "--porcelain"]),
    git(&["status"]),
    git(&["diff"]),
    git(&["add", "a.txt"]),
    git(&["diff", "--cached"]),
    git(&["log"]),
    git(&["log", "--oneline"]),
    git(&["log", "-n", "1"]),
    git(&["show", "HEAD"]),
    Step::Edit {
        path: "sub/d.txt",
        contents: "deep\n",
    },
    Step::Git {
        args: &["status", "--porcelain"],
        in_sub: true,
    },
    git(&["commit", "-m", "second"]),
    git(&["commit", "-m", ""]),
    git(&["commit", "-m", "nothing new"]),
    git(&["checkout", "feature"]),
    git(&["checkout", "topic"]),
    Step::Edit {
        path: "a.txt",
        contents: "dirty\n",
    },
    git(&["checkout", "feature"]),
    git(&["status", "--porcelain"]),
];

fn identity() -> Vec<(String, String)> {
    [
        ("GIT_AUTHOR_NAME", "Molecule Test"),
        ("GIT_AUTHOR_EMAIL", "test@molecule.invalid"),
        ("GIT_AUTHOR_DATE", AUTHOR_DATE),
        ("GIT_COMMITTER_NAME", "Molecule Committer"),
        ("GIT_COMMITTER_EMAIL", "committer@molecule.invalid"),
        ("GIT_COMMITTER_DATE", COMMITTER_DATE),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v.to_string()))
    .collect()
}

fn run_native(dir: &Path, home: &Path, args: &[&str]) -> CommandOutput {
    let out = StdCommand::new("git")
        .current_dir(dir)
        .args(["-c", "init.defaultBranch=master"])
        .args(args)
        .env_clear()
        .env("PATH", std::env::var("PATH").unwrap_or_default())
        .env("HOME", home)
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .envs(identity())
        .output()
        .expect("run native git");
    CommandOutput {
        stdout: out.stdout,
        stderr: out.stderr,
        code: out.status.code().unwrap_or(-1),
    }
}

async fn run_component(
    registry: &Registry,
    workspace: &Workspace,
    cwd: &str,
    args: &[&str],
) -> CommandOutput {
    let spec = CommandSpec {
        name: "git".into(),
        args: args.iter().map(|s| s.to_string()).collect(),
        env: identity(),
        cwd: cwd.into(),
        stdin: vec![],
    };
    run_command(registry, workspace, &spec)
        .await
        .expect("run git component")
}

/// The init message names the absolute repository path, which differs between the twin
/// directories (the component sees its guest `/work`, native git the host temp dir).
/// Both spellings map to one token, and native's trailing slash is dropped.
fn normalise(bytes: &[u8], repo_dir: &str) -> String {
    String::from_utf8_lossy(bytes)
        .replace("/.git/", "/.git")
        .replace(repo_dir, "<REPO>")
}

#[tokio::test]
async fn git_component_matches_native_git_byte_for_byte() -> anyhow::Result<()> {
    if StdCommand::new("git").arg("--version").output().is_err() {
        eprintln!("skipping: native git is not installed");
        return Ok(());
    }
    if require_component("git").is_none() {
        eprintln!("skipping: git component is not built");
        return Ok(());
    }
    let registry = Registry::load(&components_dir().expect("components dir"))?;

    let (_comp_root, comp_ws) = temp_workspace();
    let (_native_root, native_ws) = temp_workspace();
    let native_dir = native_ws.root().to_path_buf();
    let native_home = tempfile::tempdir()?;

    for step in SCRIPT {
        match step {
            Step::Edit { path, contents } => {
                let comp_path = comp_ws.root().join(path);
                let native_path = native_dir.join(path);
                for file in [comp_path, native_path] {
                    if let Some(parent) = file.parent() {
                        std::fs::create_dir_all(parent)?;
                    }
                    std::fs::write(file, contents)?;
                }
            }
            Step::Git { args, in_sub } => {
                let (comp_cwd, native_cwd) = if *in_sub {
                    std::fs::create_dir_all(native_dir.join("sub"))?;
                    ("/work/sub".to_string(), native_dir.join("sub"))
                } else {
                    ("/work".to_string(), native_dir.clone())
                };
                let comp = run_component(&registry, &comp_ws, &comp_cwd, args).await;
                let native = run_native(&native_cwd, native_home.path(), args);
                assert_eq!(
                    normalise(&comp.stdout, "/work"),
                    normalise(&native.stdout, &native_dir.display().to_string()),
                    "stdout diverged for {args:?}"
                );
                assert_eq!(
                    normalise(&comp.stderr, "/work"),
                    normalise(&native.stderr, &native_dir.display().to_string()),
                    "stderr diverged for {args:?}"
                );
                assert_eq!(comp.code, native.code, "exit code diverged for {args:?}");
            }
        }
    }
    Ok(())
}
