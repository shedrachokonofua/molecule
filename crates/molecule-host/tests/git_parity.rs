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
    Remove {
        path: &'static str,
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
    git(&["checkout", "-q", "feature"]),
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
    git(&["log", "-n1", "--oneline"]),
    git(&["log", "-1", "--oneline"]),
    git(&["log", "-n", "-1", "--oneline"]),
    git(&["log", "--max-count=1", "--oneline"]),
    git(&["log", "-n", "1", "-n", "2", "--oneline"]),
    git(&["log", "-n"]),
    git(&["show", "HEAD"]),
    Step::Edit {
        path: "sub/d.txt",
        contents: "deep\n",
    },
    Step::Git {
        args: &["status", "--porcelain"],
        in_sub: true,
    },
    Step::Remove { path: "c.txt" },
    Step::Edit {
        path: "d.txt",
        contents: "new\n",
    },
    git(&["add", "c.txt", "d.txt"]),
    git(&["status"]),
    git(&["status", "--porcelain"]),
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
    git(&["checkout", "-qb", "bundled"]),
    git(&["status", "--porcelain"]),
    git(&["commit", "-qm", "-qm"]),
    git(&["log", "--oneline", "-n", "1"]),
];

fn identity(author_date: &str, committer_date: &str) -> Vec<(String, String)> {
    [
        ("GIT_AUTHOR_NAME", "Molecule Test"),
        ("GIT_AUTHOR_EMAIL", "test@molecule.invalid"),
        ("GIT_AUTHOR_DATE", author_date),
        ("GIT_COMMITTER_NAME", "Molecule Committer"),
        ("GIT_COMMITTER_EMAIL", "committer@molecule.invalid"),
        ("GIT_COMMITTER_DATE", committer_date),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v.to_string()))
    .collect()
}

fn run_native(dir: &Path, home: &Path, args: &[&str], dates: (&str, &str)) -> CommandOutput {
    run_native_with_env(dir, home, args, &identity(dates.0, dates.1))
}

fn run_native_with_env(
    dir: &Path,
    home: &Path,
    args: &[&str],
    env: &[(String, String)],
) -> CommandOutput {
    let out = StdCommand::new("git")
        .current_dir(dir)
        .args(["-c", "init.defaultBranch=master"])
        .args(args)
        .env_clear()
        .env("PATH", std::env::var("PATH").unwrap_or_default())
        .env("HOME", home)
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .envs(env.iter().cloned())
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
    dates: (&str, &str),
) -> CommandOutput {
    let spec = CommandSpec {
        name: "git".into(),
        args: args.iter().map(|s| s.to_string()).collect(),
        env: identity(dates.0, dates.1),
        cwd: cwd.into(),
        stdin: vec![],
    };
    run_command(registry, workspace, &spec)
        .await
        .expect("run git component")
}

/// The init message names the absolute repository path, which differs between the twin
/// directories (the component sees its guest `/work`, native git the host temp dir), so
/// that path becomes one token. Everything else, including the trailing slash, is compared.
fn normalise(bytes: &[u8], repo_dir: &str) -> String {
    String::from_utf8_lossy(bytes).replace(repo_dir, "<REPO>")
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
            Step::Remove { path } => {
                std::fs::remove_file(comp_ws.root().join(path))?;
                std::fs::remove_file(native_dir.join(path))?;
            }
            Step::Git { args, in_sub } => {
                let (comp_cwd, native_cwd) = if *in_sub {
                    std::fs::create_dir_all(native_dir.join("sub"))?;
                    ("/work/sub".to_string(), native_dir.join("sub"))
                } else {
                    ("/work".to_string(), native_dir.clone())
                };
                let dates = (AUTHOR_DATE, COMMITTER_DATE);
                let comp = run_component(&registry, &comp_ws, &comp_cwd, args, dates).await;
                let native = run_native(&native_cwd, native_home.path(), args, dates);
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

/// Every `GIT_*_DATE` form native git accepts must yield the same commit hash as native.
const DATE_FORMS: &[&str] = &[
    "2024-01-02T03:04:05+00:00",
    "2024-01-02T03:04:05Z",
    "2024-01-02 03:04:05 +0000",
    "2024-01-02 03:04:05 +0530",
    "2024-01-02T03:04:05-0700",
    "1704164645 +0000",
    "@1704164645 -0130",
    "1704164645",
];

#[tokio::test]
async fn git_component_commit_hashes_match_native_for_each_date_form() -> anyhow::Result<()> {
    if StdCommand::new("git").arg("--version").output().is_err() {
        eprintln!("skipping: native git is not installed");
        return Ok(());
    }
    if require_component("git").is_none() {
        eprintln!("skipping: git component is not built");
        return Ok(());
    }
    let registry = Registry::load(&components_dir().expect("components dir"))?;
    let native_home = tempfile::tempdir()?;

    for date in DATE_FORMS {
        let dates = (*date, *date);
        let (_comp_root, comp_ws) = temp_workspace();
        let (_native_root, native_ws) = temp_workspace();
        let native_dir = native_ws.root().to_path_buf();
        std::fs::write(comp_ws.root().join("a.txt"), "one\n")?;
        std::fs::write(native_dir.join("a.txt"), "one\n")?;

        for args in [&["init"][..], &["add", "a.txt"], &["commit", "-m", "dated"]] {
            let comp = run_component(&registry, &comp_ws, "/work", args, dates).await;
            let native = run_native(&native_dir, native_home.path(), args, dates);
            assert_eq!(
                normalise(&comp.stdout, "/work"),
                normalise(&native.stdout, &native_dir.display().to_string()),
                "stdout diverged for {args:?} with date {date:?}"
            );
            assert_eq!(
                comp.code, native.code,
                "exit code diverged for {args:?} with date {date:?}"
            );
        }
    }
    Ok(())
}

/// `init <dir>` creates the repository inside `<dir>` and prints its banner, and a second
/// init of the same directory reports the re-initialisation. Only the init output is
/// compared: a later status would list the nested repository, which libgit2 does not
/// report the way native git does.
#[tokio::test]
async fn git_component_init_honours_directory_and_reinit_like_native() -> anyhow::Result<()> {
    if StdCommand::new("git").arg("--version").output().is_err() {
        eprintln!("skipping: native git is not installed");
        return Ok(());
    }
    if require_component("git").is_none() {
        eprintln!("skipping: git component is not built");
        return Ok(());
    }
    let registry = Registry::load(&components_dir().expect("components dir"))?;
    let native_home = tempfile::tempdir()?;
    let (_comp_root, comp_ws) = temp_workspace();
    let (_native_root, native_ws) = temp_workspace();
    let native_dir = native_ws.root().to_path_buf();
    let dates = (AUTHOR_DATE, COMMITTER_DATE);

    for args in [
        &["init", "proj"][..],
        &["init", "proj"],
        &["init", "-q", "quiet"],
    ] {
        let comp = run_component(&registry, &comp_ws, "/work", args, dates).await;
        let native = run_native(&native_dir, native_home.path(), args, dates);
        assert_eq!(
            normalise(&comp.stdout, "/work"),
            normalise(&native.stdout, &native_dir.display().to_string()),
            "stdout diverged for {args:?}"
        );
        assert_eq!(comp.code, native.code, "exit code diverged for {args:?}");
    }
    assert!(comp_ws.root().join("proj/.git").is_dir());
    assert!(comp_ws.root().join("quiet/.git").is_dir());
    Ok(())
}

/// Each state native git reports differently from a naive port: an unborn branch, a
/// staged rename, identical author and committer, and the log count spellings. Every
/// step compares stdout, stderr and the exit code.
const EDGE_SCRIPT: &[Step] = &[
    git(&["init"]),
    Step::Edit {
        path: "a.txt",
        contents: "one\n",
    },
    git(&["status"]),
    git(&["commit", "-m", "x"]),
    git(&["add", "a.txt"]),
    git(&["commit", "-m", "first"]),
    Step::Edit {
        path: "old.txt",
        contents: "two\n",
    },
    git(&["add", "old.txt"]),
    git(&["commit", "-m", "second"]),
    Step::Remove { path: "old.txt" },
    Step::Edit {
        path: "new.txt",
        contents: "two\n",
    },
    git(&["add", "old.txt", "new.txt"]),
    git(&["diff", "--cached"]),
    git(&["status", "--porcelain"]),
    git(&["commit", "-m", "renamed"]),
    Step::Edit {
        path: "empty.txt",
        contents: "",
    },
    git(&["add", "empty.txt"]),
    git(&["commit", "-m", "same-ident"]),
    git(&["log", "--max-count", "2", "--oneline"]),
    git(&["log", "-n", "-1", "--oneline"]),
    Step::Edit {
        path: ".gitignore",
        contents: "*.log\n",
    },
    Step::Edit {
        path: "ignored.log",
        contents: "noise\n",
    },
    git(&["status", "--porcelain"]),
    git(&["status"]),
    git(&["add", ".gitignore"]),
    git(&["commit", "-m", "ignore"]),
    git(&["status"]),
];

/// The committer ident matches the author for this commit, so native omits the `Author:`
/// line from the commit output; every other commit uses the distinct test identities.
fn same_ident_identity(date: &str) -> Vec<(String, String)> {
    let mut env = identity(date, date);
    for (k, v) in &mut env {
        match k.as_str() {
            "GIT_COMMITTER_NAME" => *v = "Molecule Test".into(),
            "GIT_COMMITTER_EMAIL" => *v = "test@molecule.invalid".into(),
            _ => {}
        }
    }
    env
}

#[tokio::test]
async fn git_component_edge_states_match_native_git() -> anyhow::Result<()> {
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
    let mut commits = 0;

    for step in EDGE_SCRIPT {
        match step {
            Step::Edit { path, contents } => {
                for file in [comp_ws.root().join(path), native_dir.join(path)] {
                    if let Some(parent) = file.parent() {
                        std::fs::create_dir_all(parent)?;
                    }
                    std::fs::write(file, contents)?;
                }
            }
            Step::Remove { path } => {
                std::fs::remove_file(comp_ws.root().join(path))?;
                std::fs::remove_file(native_dir.join(path))?;
            }
            Step::Git { args, .. } => {
                let same = args.first() == Some(&"commit") && args.get(2) == Some(&"same-ident");
                if args.first() == Some(&"commit") {
                    commits += 1;
                }
                let date = format!("2024-01-0{commits} 03:00:00 +0000");
                let env = if same {
                    same_ident_identity(&date)
                } else {
                    identity(&date, &date)
                };
                let spec = CommandSpec {
                    name: "git".into(),
                    args: args.iter().map(|s| s.to_string()).collect(),
                    env: env.clone(),
                    cwd: "/work".into(),
                    stdin: vec![],
                };
                let comp = run_command(&registry, &comp_ws, &spec)
                    .await
                    .expect("run git component");
                let native = run_native_with_env(&native_dir, native_home.path(), args, &env);
                let repo = native_dir.display().to_string();
                assert_eq!(
                    normalise(&comp.stdout, "/work"),
                    normalise(&native.stdout, &repo),
                    "stdout diverged for {args:?}"
                );
                assert_eq!(
                    normalise(&comp.stderr, "/work"),
                    normalise(&native.stderr, &repo),
                    "stderr diverged for {args:?}"
                );
                assert_eq!(comp.code, native.code, "exit code diverged for {args:?}");
            }
        }
    }
    Ok(())
}

/// `checkout -b` on an unborn branch succeeds like native git: it names the branch in HEAD
/// without a commit, and status and branch report it the same way.
#[tokio::test]
async fn git_component_checkout_b_on_unborn_branch_matches_native_git() -> anyhow::Result<()> {
    if StdCommand::new("git").arg("--version").output().is_err() {
        eprintln!("skipping: native git is not installed");
        return Ok(());
    }
    if require_component("git").is_none() {
        eprintln!("skipping: git component is not built");
        return Ok(());
    }
    let registry = Registry::load(&components_dir().expect("components dir"))?;
    let native_home = tempfile::tempdir()?;
    let (_comp_root, comp_ws) = temp_workspace();
    let (_native_root, native_ws) = temp_workspace();
    let native_dir = native_ws.root().to_path_buf();
    let dates = (AUTHOR_DATE, COMMITTER_DATE);

    for args in [
        &["init"][..],
        &["checkout", "-b", "topic"],
        &["status"],
        &["branch"],
    ] {
        let comp = run_component(&registry, &comp_ws, "/work", args, dates).await;
        let native = run_native(&native_dir, native_home.path(), args, dates);
        let repo = native_dir.display().to_string();
        assert_eq!(
            normalise(&comp.stdout, "/work"),
            normalise(&native.stdout, &repo),
            "stdout diverged for {args:?}"
        );
        assert_eq!(
            normalise(&comp.stderr, "/work"),
            normalise(&native.stderr, &repo),
            "stderr diverged for {args:?}"
        );
        assert_eq!(comp.code, native.code, "exit code diverged for {args:?}");
    }
    Ok(())
}

/// Native git changed these count spellings in 2.44; pinned to CI's git 2.47.3, not the sandbox's 2.39.5.
#[tokio::test]
async fn git_component_log_count_spellings_match_pinned_git_2_47() -> anyhow::Result<()> {
    if require_component("git").is_none() {
        eprintln!("skipping: git component is not built");
        return Ok(());
    }
    let registry = Registry::load(&components_dir().expect("components dir"))?;
    let (_comp_root, comp_ws) = temp_workspace();
    let dates = (AUTHOR_DATE, COMMITTER_DATE);
    std::fs::write(comp_ws.root().join("a.txt"), "one\n")?;
    for args in [&["init"][..], &["add", "a.txt"], &["commit", "-m", "first"]] {
        let setup = run_component(&registry, &comp_ws, "/work", args, dates).await;
        assert_eq!(setup.code, 0, "setup {args:?} failed");
    }

    let pinned: [(&[&str], &str); 4] = [
        (&["log", "-n", "foo"][..], "fatal: 'foo': not an integer\n"),
        (
            &["log", "-n=1", "--oneline"][..],
            "fatal: '=1': not an integer\n",
        ),
        (
            &["log", "--max-count=foo"][..],
            "fatal: 'foo': not an integer\n",
        ),
        (&["log", "-2n"][..], "fatal: '2n': not an integer\n"),
    ];
    for (args, stderr) in pinned {
        let comp = run_component(&registry, &comp_ws, "/work", args, dates).await;
        assert_eq!(
            String::from_utf8_lossy(&comp.stdout),
            "",
            "stdout for {args:?}"
        );
        assert_eq!(
            String::from_utf8_lossy(&comp.stderr),
            stderr,
            "stderr for {args:?}"
        );
        assert_eq!(comp.code, 128, "exit code for {args:?}");
    }
    Ok(())
}

/// Global options before the subcommand behave like native git's: `-c` sets the
/// initial branch, `-C` picks the repository, and keys whose effect the component
/// already has (no signing, colour or pager) are accepted.
#[tokio::test]
async fn git_component_global_options_match_native_git() -> anyhow::Result<()> {
    if StdCommand::new("git").arg("--version").output().is_err() {
        eprintln!("skipping: native git is not installed");
        return Ok(());
    }
    if require_component("git").is_none() {
        eprintln!("skipping: git component is not built");
        return Ok(());
    }
    let registry = Registry::load(&components_dir().expect("components dir"))?;
    let native_home = tempfile::tempdir()?;
    let (_comp_root, comp_ws) = temp_workspace();
    let (_native_root, native_ws) = temp_workspace();
    let native_dir = native_ws.root().to_path_buf();
    let dates = (AUTHOR_DATE, COMMITTER_DATE);

    for args in [
        &["-c", "init.defaultBranch=main", "init", "-q", "proj"][..],
        &["-C", "proj", "status"],
        &[
            "--no-pager",
            "-c",
            "color.ui=false",
            "-c",
            "commit.gpgsign=false",
            "-C",
            "proj",
            "status",
        ],
    ] {
        let comp = run_component(&registry, &comp_ws, "/work", args, dates).await;
        let native = run_native(&native_dir, native_home.path(), args, dates);
        assert_eq!(
            String::from_utf8_lossy(&comp.stdout),
            String::from_utf8_lossy(&native.stdout),
            "stdout diverged for {args:?}"
        );
        assert_eq!(comp.code, native.code, "exit code diverged for {args:?}");
    }

    for args in [&["--version"][..], &["version"]] {
        let comp = run_component(&registry, &comp_ws, "/work", args, dates).await;
        assert_eq!(comp.code, 0);
        assert!(String::from_utf8_lossy(&comp.stdout).starts_with("git version 2.39"));
    }

    // A key the component cannot honour is refused, not silently ignored.
    let comp = run_component(
        &registry,
        &comp_ws,
        "/work",
        &["-c", "core.autocrlf=true", "-C", "proj", "status"],
        dates,
    )
    .await;
    assert_eq!(comp.code, 128);
    assert!(
        String::from_utf8_lossy(&comp.stderr).contains("unsupported configuration 'core.autocrlf'")
    );
    Ok(())
}

/// An unsupported subcommand is refused with the list a model can use instead.
#[tokio::test]
async fn git_component_lists_supported_subcommands_when_refusing_one() -> anyhow::Result<()> {
    if require_component("git").is_none() {
        eprintln!("skipping: git component is not built");
        return Ok(());
    }
    let registry = Registry::load(&components_dir().expect("components dir"))?;
    let (_root, ws) = temp_workspace();
    let out = run_component(
        &registry,
        &ws,
        "/work",
        &["rev-parse", "HEAD"],
        (AUTHOR_DATE, COMMITTER_DATE),
    )
    .await;
    assert_eq!(out.code, 128);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("fatal: unsupported subcommand 'rev-parse' (supported: version, init, add, status, diff, log, commit, branch, checkout, show, clone, fetch, pull, push)"),
        "got: {stderr}"
    );
    Ok(())
}
