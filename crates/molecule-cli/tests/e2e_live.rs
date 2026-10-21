//! Live end-to-end test for `molecule run` against a real model endpoint.
//!
//! Opt-in: skipped unless `MOLECULE_E2E_MODEL_URL` is set, so `cargo test`
//! never talks to a network by default. When set, `MOLECULE_E2E_MODEL_KEY`
//! names the environment variable holding the API key and
//! `MOLECULE_E2E_MODEL` overrides the model name; both fall back to
//! unset/`default`. `MOLECULE_E2E_COMPONENTS` optionally points at the
//! components directory.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use tempfile::TempDir;

const KEY_VAR: &str = "MOLECULE_E2E_MODEL_KEY";

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/fix-repo")
}

/// Copies the fixture into `into`, so the run edits a copy, never the checkout.
fn copy_fixture(into: &Path) {
    for name in ["src.sh", "test.sh", "check.sh"] {
        std::fs::copy(fixture_dir().join(name), into.join(name)).unwrap();
    }
}

fn stdout(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn stderr(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

/// Builds the `molecule run` command for the live endpoint. `--api-key-env`
/// names `KEY_VAR`; the caller forwards the secret under that name, so the key
/// never appears on the command line.
fn live_run(url: &str, model: Option<&str>) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_molecule"));
    cmd.current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))
        .arg("run")
        .arg("--model")
        .arg(url)
        .arg("--api-key-env")
        .arg(KEY_VAR);
    if let Some(model) = model {
        cmd.arg("--model-name").arg(model);
    }
    if let Ok(components) = std::env::var("MOLECULE_E2E_COMPONENTS") {
        cmd.arg("--components").arg(components);
    }
    cmd
}

/// The fixture's native check, run the way the harness runs it.
fn check(repo: &Path) -> Output {
    Command::new("bash")
        .arg(fixture_dir().join("check.sh"))
        .arg(repo)
        .output()
        .unwrap()
}

#[test]
#[ignore = "hits the live model at MOLECULE_E2E_MODEL_URL; run with: cargo test -p molecule-cli --test e2e_live -- --ignored"]
fn live_endpoint_fixes_and_resumes() {
    let Some(url) = std::env::var("MOLECULE_E2E_MODEL_URL")
        .ok()
        .filter(|u| !u.is_empty())
    else {
        eprintln!("skipping: MOLECULE_E2E_MODEL_URL is not set");
        return;
    };
    let key = std::env::var(KEY_VAR).ok().filter(|k| !k.is_empty());
    let model = std::env::var("MOLECULE_E2E_MODEL")
        .ok()
        .filter(|m| !m.is_empty());

    let repo = TempDir::new().unwrap();
    copy_fixture(repo.path());
    let home = TempDir::new().unwrap();
    let session_dir = TempDir::new().unwrap();
    let session = session_dir.path().join("session.bin");

    // Turn 1: fix the bug in the copy, in one conversation.
    let out = live_run(&url, model.as_deref())
        .env_clear()
        .env("HOME", home.path())
        .env("PATH", std::env::var("PATH").unwrap_or_default())
        .envs(key.as_deref().map(|k| (KEY_VAR, k)))
        .args(["--workspace"])
        .arg(repo.path())
        .arg("--session")
        .arg(&session)
        .arg(
            "add 2 3 must print 5 in this repo and it does not. \
             Run `source /work/test.sh` to see the failure, fix the bug in \
             /work/src.sh, run `source /work/test.sh` again to verify, and \
             answer with what the bug was.",
        )
        .output()
        .unwrap();
    assert!(out.status.success(), "turn 1 failed: {}", stderr(&out));
    let first_answer = stdout(&out);
    assert!(
        first_answer.contains("add"),
        "turn 1 answer should name the bug: {first_answer}"
    );
    assert!(
        check(repo.path()).status.success(),
        "check.sh must pass after turn 1"
    );
    assert!(session.is_file(), "the run's state is written to --session");

    // Turn 2: the same session file must resume the conversation, so the
    // answer refers to the prior fix rather than starting over.
    let out = live_run(&url, model.as_deref())
        .env_clear()
        .env("HOME", home.path())
        .env("PATH", std::env::var("PATH").unwrap_or_default())
        .envs(key.as_deref().map(|k| (KEY_VAR, k)))
        .args(["--workspace"])
        .arg(repo.path())
        .arg("--session")
        .arg(&session)
        .arg(
            "In one sentence, what did you change earlier in this \
              conversation, and why?",
        )
        .output()
        .unwrap();
    assert!(out.status.success(), "turn 2 failed: {}", stderr(&out));
    let second_answer = stdout(&out);
    assert!(
        second_answer.contains("add"),
        "resumed answer should refer to the prior fix: {second_answer}"
    );
}
