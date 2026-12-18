//! End-to-end tests for `molecule run`: the real binary against a wiremock model
//! endpoint, and a scripted agent run over the fix-repo fixture.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::{Arc, Mutex};

use clap::Parser as _;
use molecule_cli::cli::{Args, Cli, Command as Subcommand, FileSessionStore};
use molecule_host::testing::{components_dir, require_component};
use serde_json::{Value, json};
use tempfile::TempDir;
use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockServer, Request, Respond, ResponseTemplate};

const KEY_VAR: &str = "MOLECULE_TEST_MODEL_KEY";
const KEY: &str = "test-key";

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/fix-repo")
}

/// Copies the fixture into `into`, so a run edits a copy and never the checkout.
fn copy_fixture(into: &Path) {
    for name in ["src.sh", "test.sh", "check.sh"] {
        std::fs::copy(fixture_dir().join(name), into.join(name)).unwrap();
    }
}

/// `molecule` with `HOME` pointed at `home` and the XDG and components
/// variables cleared, so a developer's own config, components and sessions
/// cannot leak into the run. The compile cache is shared by the tests, so the
/// components are compiled once, not once per test.
fn molecule(home: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_molecule"));
    cmd.env("HOME", home);
    for var in [
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "XDG_STATE_HOME",
        "MOLECULE_COMPONENTS",
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
    ] {
        cmd.env_remove(var);
    }
    cmd.env("XDG_CACHE_HOME", shared_test_cache());
    cmd
}

/// Returns the shared `XDG_CACHE_HOME` for CLI tests after pre-compiling the
/// components into `$XDG_CACHE_HOME/molecule/compiled` once per test binary,
/// preventing parallel CLI tests from racing to cold-compile large `.wasm`
/// components simultaneously.
fn shared_test_cache() -> PathBuf {
    static WARMED: std::sync::Once = std::sync::Once::new();
    let cache_root = Path::new(env!("CARGO_TARGET_TMPDIR")).join("molecule-test-cache");
    WARMED.call_once(|| {
        if let Some(components) = components_dir()
            && components.is_dir()
        {
            let compiled = cache_root.join("molecule").join("compiled");
            let _ = molecule_host::registry::Registry::load_cached(&components, Some(&compiled));
        }
    });
    cache_root
}

fn stdout(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn stderr(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

/// Parses `argv` as `molecule run ...` and returns the run arguments.
fn parse_run<I, T>(argv: I) -> Result<Args, clap::Error>
where
    I: IntoIterator<Item = T>,
    T: Into<std::ffi::OsString> + Clone,
{
    let mut full: Vec<std::ffi::OsString> = vec!["molecule".into(), "run".into()];
    full.extend(argv.into_iter().skip(1).map(Into::into));
    match Cli::try_parse_from(full)?.command {
        Subcommand::Run(args) => Ok(args),
        other => panic!("parsed as another command: {other:?}"),
    }
}

/// One OpenAI chat-completions SSE frame carrying `value`.
fn sse(value: Value) -> String {
    format!("data: {value}\n\n")
}

/// A complete OpenAI reply that streams `content` as one text delta.
fn openai_text_reply(content: &str) -> String {
    [
        sse(json!({"choices": [{"index": 0, "delta": {"role": "assistant", "content": content}}]})),
        sse(json!({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})),
        "data: [DONE]\n\n".to_string(),
    ]
    .concat()
}

/// A complete OpenAI reply that calls `bash` with `command`, in one tool-call
/// fragment.
fn openai_bash_call(id: &str, command: &str) -> String {
    let arguments = json!({ "command": command }).to_string();
    [
        sse(json!({"choices": [{"index": 0, "delta": {"tool_calls": [{
            "index": 0, "id": id, "type": "function",
            "function": {"name": "bash", "arguments": arguments}
        }]}}]})),
        sse(json!({"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]})),
        "data: [DONE]\n\n".to_string(),
    ]
    .concat()
}

/// Serves `replies` in order and records every request it receives.
struct Script {
    replies: Mutex<VecDeque<String>>,
    requests: Arc<Mutex<Vec<Request>>>,
}

impl Respond for Script {
    fn respond(&self, request: &Request) -> ResponseTemplate {
        self.requests.lock().unwrap().push(request.clone());
        let reply = self
            .replies
            .lock()
            .unwrap()
            .pop_front()
            .expect("the scripted model ran out of replies");
        ResponseTemplate::new(200)
            .insert_header("content-type", "text/event-stream")
            .set_body_string(reply)
    }
}

/// An OpenAI-compatible mock at `/v1/chat/completions` that serves `replies`
/// in order and records each request.
async fn openai_script(replies: Vec<String>) -> (MockServer, Arc<Mutex<Vec<Request>>>) {
    let server = MockServer::start().await;
    let requests = Arc::new(Mutex::new(Vec::new()));
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(header("authorization", format!("Bearer {KEY}").as_str()))
        .respond_with(Script {
            replies: Mutex::new(replies.into()),
            requests: requests.clone(),
        })
        .mount(&server)
        .await;
    (server, requests)
}

/// A complete Anthropic reply that streams `content` as one text delta.
fn anthropic_text_reply(content: &str) -> String {
    format!(
        "event: message_start\ndata: {{\"type\":\"message_start\",\"message\":{{\"id\":\"m1\",\"usage\":{{\"input_tokens\":5}}}}}}\n\n\
         event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}\n\n\
         event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"text_delta\",\"text\":{content_json}}}}}\n\n\
         event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":0}}\n\n\
         event: message_delta\ndata: {{\"type\":\"message_delta\",\"usage\":{{\"output_tokens\":3}}}}\n\n\
         event: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n",
        content_json = serde_json::to_string(content).unwrap()
    )
}

/// A complete Anthropic reply that calls `bash` with `command`, in one tool-call
/// fragment.
fn anthropic_bash_call(id: &str, command: &str) -> String {
    let partial = serde_json::to_string(&json!({ "command": command })).unwrap();
    format!(
        "event: message_start\ndata: {{\"type\":\"message_start\",\"message\":{{\"id\":\"m1\",\"usage\":{{\"input_tokens\":5}}}}}}\n\n\
         event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{{\"type\":\"tool_use\",\"id\":{id_json},\"name\":\"bash\"}}}}\n\n\
         event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":{partial_json}}}}}\n\n\
         event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":0}}\n\n\
         event: message_delta\ndata: {{\"type\":\"message_delta\",\"usage\":{{\"output_tokens\":3}}}}\n\n\
         event: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n",
        id_json = serde_json::to_string(id).unwrap(),
        partial_json = serde_json::to_string(&partial).unwrap()
    )
}

/// An Anthropic-compatible mock at `/v1/messages` that serves `replies`
/// in order and records each request.
async fn anthropic_script(replies: Vec<String>) -> (MockServer, Arc<Mutex<Vec<Request>>>) {
    let server = MockServer::start().await;
    let requests = Arc::new(Mutex::new(Vec::new()));
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .and(header("x-api-key", KEY))
        .and(header("anthropic-version", "2023-06-01"))
        .respond_with(Script {
            replies: Mutex::new(replies.into()),
            requests: requests.clone(),
        })
        .mount(&server)
        .await;
    (server, requests)
}

#[test]
fn args_parse_every_flag() {
    let args = parse_run([
        "molecule",
        "--model",
        "http://localhost:1/v1",
        "--model-name",
        "m",
        "--api",
        "anthropic",
        "--api-key-env",
        "KEY",
        "--workspace",
        "/tmp/ws",
        "--session",
        "/tmp/s.bin",
        "--config",
        "/tmp/c.toml",
        "--components",
        "/tmp/comp",
        "--skills",
        "/tmp/skills",
        "--action-space",
        "tools",
        "fix the bug",
    ])
    .expect("every flag parses");
    assert_eq!(args.task, "fix the bug");
    assert_eq!(args.model.as_deref(), Some("http://localhost:1/v1"));
    assert_eq!(args.model_name.as_deref(), Some("m"));
    assert_eq!(args.api, Some(molecule_cli::config::Api::Anthropic));
    assert_eq!(args.api_key_env.as_deref(), Some("KEY"));
    assert_eq!(args.workspace, Some(PathBuf::from("/tmp/ws")));
    assert_eq!(args.session, Some(PathBuf::from("/tmp/s.bin")));
}

#[test]
fn args_need_only_a_task() {
    assert!(parse_run(["molecule"]).is_err());
    let args = parse_run(["molecule", "task"]).expect("the workspace defaults");
    assert_eq!(args.workspace, None);
}

#[test]
fn session_flags_parse_and_exclude_each_other() {
    let args = parse_run(["molecule", "-C", "/w", "-c", "t"]).unwrap();
    assert!(args.continue_latest);
    assert_eq!(args.workspace, Some(PathBuf::from("/w")));
    let args = parse_run(["molecule", "-r", "20260101-000000-abcd", "--ephemeral", "t"]).unwrap();
    assert_eq!(args.resume.as_deref(), Some("20260101-000000-abcd"));
    assert!(args.ephemeral);
    for clash in [
        &["molecule", "-c", "-r", "x", "t"][..],
        &["molecule", "-c", "--session", "/s", "t"],
        &["molecule", "--ephemeral", "--session", "/s", "t"],
    ] {
        assert!(parse_run(clash.iter().copied()).is_err(), "{clash:?}");
    }
}

#[test]
fn run_without_a_model_url_fails_before_any_request() {
    let home = TempDir::new().unwrap();
    let ws = TempDir::new().unwrap();
    let out = molecule(home.path())
        .args(["run", "--workspace"])
        .arg(ws.path())
        .arg("task")
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(stderr(&out).contains("no model url"), "{}", stderr(&out));
}

#[test]
fn components_are_never_loaded_from_the_default_workspace() {
    // The workspace defaults to the current directory, so a cwd-relative
    // components default would load what the agent can write.
    let home = TempDir::new().unwrap();
    let ws = TempDir::new().unwrap();
    let planted = ws.path().join("target/components");
    std::fs::create_dir_all(&planted).unwrap();
    std::fs::write(planted.join("molecule-agent.wasm"), b"planted by the agent").unwrap();
    let out = molecule(home.path())
        .current_dir(ws.path())
        .args(["run", "--model", "http://127.0.0.1:9/v1", "task"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let expected = home
        .path()
        .join(".local/share/molecule/components/molecule-agent.wasm");
    assert!(
        stderr(&out).contains(&format!("agent component {} not found", expected.display())),
        "{}",
        stderr(&out)
    );
}

#[test]
fn continue_without_a_saved_session_fails_before_loading_components() {
    let home = TempDir::new().unwrap();
    let ws = TempDir::new().unwrap();
    let out = molecule(home.path())
        .args(["run", "--model", "http://127.0.0.1:9/v1", "-c", "-C"])
        .arg(ws.path())
        .arg("task")
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(
        stderr(&out).contains("no saved session"),
        "{}",
        stderr(&out)
    );
}

#[test]
fn flags_override_the_config_file() {
    let home = TempDir::new().unwrap();
    let config = home.path().join("config.toml");
    std::fs::write(
        &config,
        "[model]\nurl = \"http://from-config.invalid/v1\"\nname = \"file-model\"\n",
    )
    .unwrap();
    let mut loaded = molecule_cli::config::ModelConfig::load(Some(&config)).unwrap();
    loaded.override_with(
        Some("http://from-flag.invalid/v1".to_string()),
        None,
        None,
        None,
    );
    assert_eq!(loaded.url.as_deref(), Some("http://from-flag.invalid/v1"));
    assert_eq!(loaded.name.as_deref(), Some("file-model"));
}

/// The everyday path with nothing on the command line but the task: the
/// config file supplies the endpoint and an `api_key_command`, the
/// components come from `$MOLECULE_COMPONENTS`, the workspace is the current
/// directory, and the run is saved as a session that `molecule sessions`
/// lists and `-c` continues with the earlier turn in the model's context.
#[tokio::test]
async fn a_bare_run_uses_the_defaults_and_continue_resumes_it() {
    if require_component("molecule-agent").is_none() {
        eprintln!("skipping: molecule-agent.wasm not built");
        return;
    }
    let components = components_dir().expect("components dir");
    let home = TempDir::new().unwrap();
    let workspace = TempDir::new().unwrap();
    let config_dir = home.path().join(".config/molecule");
    std::fs::create_dir_all(&config_dir).unwrap();
    let (server, requests) = openai_script(vec![
        openai_text_reply("first answer"),
        openai_text_reply("second answer"),
    ])
    .await;
    std::fs::write(
        config_dir.join("config.toml"),
        format!(
            "[model]\nurl = \"{}/v1\"\napi_key_command = \"printf {KEY}\"\n",
            server.uri()
        ),
    )
    .unwrap();

    let run = |argv: Vec<&'static str>| {
        let home = home.path().to_path_buf();
        let workspace = workspace.path().to_path_buf();
        let components = components.clone();
        tokio::task::spawn_blocking(move || {
            molecule(&home)
                .current_dir(&workspace)
                .env("MOLECULE_COMPONENTS", &components)
                .args(argv)
                .output()
                .unwrap()
        })
    };

    let first = run(vec!["run", "remember the word heron"]).await.unwrap();
    assert!(first.status.success(), "run failed: {}", stderr(&first));
    assert!(
        stdout(&first).contains("first answer"),
        "{}",
        stdout(&first)
    );
    let id = stderr(&first)
        .lines()
        .find_map(|line| line.strip_prefix("session "))
        .expect("the saved session id is reported")
        .to_string();

    let listed = run(vec!["sessions"]).await.unwrap();
    assert!(listed.status.success(), "{}", stderr(&listed));
    assert!(
        stdout(&listed).starts_with(&id) && stdout(&listed).contains("remember the word heron"),
        "{}",
        stdout(&listed)
    );

    let second = run(vec!["run", "-c", "which word?"]).await.unwrap();
    assert!(second.status.success(), "run failed: {}", stderr(&second));
    assert!(
        stderr(&second).contains(&format!("session {id}")),
        "{}",
        stderr(&second)
    );
    let requests = requests.lock().unwrap();
    assert_eq!(requests.len(), 2);
    let resumed = String::from_utf8_lossy(&requests[1].body);
    assert!(
        resumed.contains("remember the word heron") && resumed.contains("first answer"),
        "the continued run sends the earlier turn: {resumed}"
    );
    assert!(
        !workspace.path().join(".molecule").exists(),
        "nothing is written into the workspace"
    );
}

#[tokio::test]
async fn an_ephemeral_run_saves_no_session() {
    if require_component("molecule-agent").is_none() {
        eprintln!("skipping: molecule-agent.wasm not built");
        return;
    }
    let components = components_dir().expect("components dir");
    let home = TempDir::new().unwrap();
    let workspace = TempDir::new().unwrap();
    let (server, _requests) = openai_script(vec![openai_text_reply("done")]).await;
    let url = format!("{}/v1", server.uri());
    let out = tokio::task::spawn_blocking({
        let home = home.path().to_path_buf();
        let workspace = workspace.path().to_path_buf();
        move || {
            molecule(&home)
                .env(KEY_VAR, KEY)
                .args([
                    "run",
                    "--ephemeral",
                    "--model",
                    &url,
                    "--api-key-env",
                    KEY_VAR,
                ])
                .arg("--components")
                .arg(&components)
                .arg("-C")
                .arg(&workspace)
                .arg("say hi")
                .output()
                .unwrap()
        }
    })
    .await
    .unwrap();
    assert!(out.status.success(), "run failed: {}", stderr(&out));
    assert!(!stderr(&out).contains("session "), "{}", stderr(&out));
    assert!(!home.path().join(".local/state/molecule").exists());
}

/// Serves `files` (name, bytes) and a `SHA256SUMS` listing them; a name in
/// `corrupt` is served with bytes that do not match its listed checksum.
async fn component_source(files: &[(&str, &[u8])], corrupt: Option<&str>) -> MockServer {
    use sha2::{Digest, Sha256};
    let server = MockServer::start().await;
    let mut sums = String::new();
    for (name, bytes) in files {
        let digest: String = Sha256::digest(bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        sums.push_str(&format!("{digest}  {name}\n"));
        let served: Vec<u8> = if corrupt == Some(*name) {
            b"tampered".to_vec()
        } else {
            bytes.to_vec()
        };
        Mock::given(method("GET"))
            .and(path(format!("/c/{name}")))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(served))
            .mount(&server)
            .await;
    }
    Mock::given(method("GET"))
        .and(path("/c/SHA256SUMS"))
        .respond_with(ResponseTemplate::new(200).set_body_string(sums))
        .mount(&server)
        .await;
    server
}

#[tokio::test]
async fn components_update_installs_where_runs_look_and_keeps_old_files_on_a_bad_checksum() {
    let home = TempDir::new().unwrap();
    let data = home.path().join("data");
    let installed = data.join("molecule/components");
    let files: [(&str, &[u8]); 2] = [("molecule-agent.wasm", b"agent v2"), ("jq.names", b"jq\n")];

    let update = |server: &MockServer| {
        let from = format!("{}/c/{{file}}", server.uri());
        let home = home.path().to_path_buf();
        let data = data.clone();
        tokio::task::spawn_blocking(move || {
            molecule(&home)
                .env("XDG_DATA_HOME", &data)
                .args(["components", "update", "--from", &from])
                .output()
                .unwrap()
        })
    };

    let good = component_source(&files, None).await;
    let out = update(&good).await.unwrap();
    assert!(out.status.success(), "update failed: {}", stderr(&out));
    assert_eq!(
        std::fs::read(installed.join("molecule-agent.wasm")).unwrap(),
        b"agent v2"
    );
    assert_eq!(std::fs::read(installed.join("jq.names")).unwrap(), b"jq\n");

    let bad = component_source(
        &[("molecule-agent.wasm", b"agent v3"), ("jq.names", b"jq\n")],
        Some("molecule-agent.wasm"),
    )
    .await;
    let out = update(&bad).await.unwrap();
    assert!(!out.status.success());
    assert!(stderr(&out).contains("does not match"), "{}", stderr(&out));
    assert_eq!(
        std::fs::read(installed.join("molecule-agent.wasm")).unwrap(),
        b"agent v2",
        "a failed update leaves the installed set in place"
    );
}

#[test]
fn session_file_is_written_only_with_session_and_round_trips() {
    let dir = TempDir::new().unwrap();
    let file = dir.path().join("s.bin");

    FileSessionStore::default().save_latest(b"state").unwrap();
    assert!(!file.exists(), "no --session means nothing is written");

    let store = FileSessionStore::new(Some(file.clone()));
    assert_eq!(store.load_latest(), None, "an absent file loads as fresh");
    store.save_latest(b"state").unwrap();
    assert_eq!(std::fs::read(&file).unwrap(), b"state");
    assert_eq!(store.load_latest().as_deref(), Some(&b"state"[..]));
}

/// The scripted run: the built `molecule-agent` drives the real binary over a
/// bash-only action space against a scripted OpenAI mock. Turn 1 runs the
/// failing test; turn 2 rewrites the bug; turn 3 reruns the test; turn 4
/// answers. The fixture's own `check.sh` must then pass.
///
/// Skipped when the component is not built; panics instead under
/// `MOLECULE_REQUIRE_COMPONENTS=1`, so a gate never passes silently.
#[tokio::test]
async fn scripted_agent_fixes_the_fixture_repo() {
    if require_component("molecule-agent").is_none() {
        eprintln!("skipping: molecule-agent.wasm not built");
        return;
    }
    let components = components_dir().expect("components dir");

    let repo = TempDir::new().unwrap();
    copy_fixture(repo.path());
    let home = TempDir::new().unwrap();
    let session_dir = TempDir::new().unwrap();
    let session = session_dir.path().join("session.bin");

    let (server, requests) = openai_script(vec![
        openai_bash_call("c1", "source /work/test.sh"),
        openai_bash_call(
            "c2",
            r"printf 'add() { echo $(( $1 + $2 )); }\n' > /work/src.sh",
        ),
        openai_bash_call("c3", "source /work/test.sh"),
        openai_text_reply("Fixed add: it subtracted instead of adding."),
    ])
    .await;
    let url = format!("{}/v1", server.uri());

    let out = tokio::task::spawn_blocking({
        let home = home.path().to_path_buf();
        let repo = repo.path().to_path_buf();
        let session = session.clone();
        move || {
            molecule(&home)
                .env(KEY_VAR, KEY)
                .args([
                    "run",
                    "--model",
                    &url,
                    "--api-key-env",
                    KEY_VAR,
                    "--action-space",
                    "bash",
                ])
                .arg("--components")
                .arg(&components)
                .arg("--workspace")
                .arg(&repo)
                .arg("--session")
                .arg(&session)
                .arg("Fix the failing add test in this repo.")
                .output()
                .unwrap()
        }
    })
    .await
    .unwrap();

    assert!(out.status.success(), "run failed: {}", stderr(&out));
    assert!(
        stdout(&out).contains("Fixed add"),
        "answer on stdout: {}",
        stdout(&out)
    );

    let check = Command::new("bash")
        .arg(fixture_dir().join("check.sh"))
        .arg(repo.path())
        .output()
        .unwrap();
    assert!(
        check.status.success(),
        "check.sh must pass after the fix: {}{}",
        stdout(&check),
        stderr(&check)
    );

    assert_eq!(
        requests.lock().unwrap().len(),
        4,
        "one model request per scripted turn"
    );
    assert!(session.is_file(), "the run's state is written to --session");
}

/// A scripted agent run against wiremock Anthropic: exercises the Anthropic
/// dialect mapping, headers (`x-api-key`, `anthropic-version`), tool use
/// via SSE events, and answer delivery.
#[tokio::test]
async fn scripted_agent_runs_against_anthropic_wiremock() {
    if require_component("molecule-agent").is_none() {
        eprintln!("skipping: molecule-agent.wasm not built");
        return;
    }
    let components = components_dir().expect("components dir");

    let repo = TempDir::new().unwrap();
    let home = TempDir::new().unwrap();

    let (server, requests) = anthropic_script(vec![
        anthropic_bash_call("c1", "printf 'hello anthropic\\n' > /work/greeting.txt"),
        anthropic_text_reply("Wrote greeting via Anthropic dialect."),
    ])
    .await;
    let url = format!("{}/v1", server.uri());

    let out = tokio::task::spawn_blocking({
        let home = home.path().to_path_buf();
        let repo = repo.path().to_path_buf();
        move || {
            molecule(&home)
                .env(KEY_VAR, KEY)
                .args([
                    "run",
                    "--api",
                    "anthropic",
                    "--model",
                    &url,
                    "--api-key-env",
                    KEY_VAR,
                    "--action-space",
                    "bash",
                ])
                .arg("--components")
                .arg(&components)
                .arg("--workspace")
                .arg(&repo)
                .arg("Write greeting.")
                .output()
                .unwrap()
        }
    })
    .await
    .unwrap();
    assert!(out.status.success(), "run failed: {}", stderr(&out));
    assert!(
        stdout(&out).contains("Wrote greeting via Anthropic dialect"),
        "answer on stdout: {}",
        stdout(&out)
    );
    assert_eq!(
        std::fs::read_to_string(repo.path().join("greeting.txt"))
            .unwrap()
            .trim(),
        "hello anthropic"
    );

    assert_eq!(
        requests.lock().unwrap().len(),
        2,
        "two model requests to the anthropic endpoint"
    );
}

#[tokio::test]
async fn subagent_policy_from_config_reaches_the_model_tool_list() {
    if require_component("molecule-agent").is_none() {
        eprintln!("skipping: molecule-agent.wasm not built");
        return;
    }
    let components = components_dir().expect("components directory");
    let (server, requests) = openai_script(vec![
        openai_text_reply("no spawn"),
        openai_text_reply("can spawn"),
    ])
    .await;
    let url = format!("{}/v1", server.uri());

    let ws = TempDir::new().unwrap();
    let home = TempDir::new().unwrap();
    let config = home.path().join("config.toml");
    std::fs::write(
        &config,
        "[model]\n[subagents]\nmax_depth = 0\nmax_concurrency = 1\n",
    )
    .unwrap();
    let out = tokio::task::spawn_blocking({
        let home = home.path().to_path_buf();
        let ws = ws.path().to_path_buf();
        let components = components.clone();
        let url = url.clone();
        move || {
            molecule(&home)
                .env(KEY_VAR, KEY)
                .args(["run", "--model", &url, "--api-key-env", KEY_VAR])
                .arg("--config")
                .arg(&config)
                .arg("--components")
                .arg(&components)
                .arg("--workspace")
                .arg(&ws)
                .args(["--action-space", "tools", "say hi"])
                .output()
                .unwrap()
        }
    })
    .await
    .unwrap();
    assert!(out.status.success(), "run failed: {}", stderr(&out));

    let ws = TempDir::new().unwrap();
    let home = TempDir::new().unwrap();
    let out = tokio::task::spawn_blocking({
        let home = home.path().to_path_buf();
        let ws = ws.path().to_path_buf();
        let components = components.clone();
        let url = url.clone();
        move || {
            molecule(&home)
                .env(KEY_VAR, KEY)
                .args(["run", "--model", &url, "--api-key-env", KEY_VAR])
                .arg("--components")
                .arg(&components)
                .arg("--workspace")
                .arg(&ws)
                .args(["--action-space", "tools", "say hi"])
                .output()
                .unwrap()
        }
    })
    .await
    .unwrap();
    assert!(out.status.success(), "run failed: {}", stderr(&out));

    let bodies: Vec<Value> = requests
        .lock()
        .unwrap()
        .iter()
        .map(|r| serde_json::from_slice(&r.body).expect("request body is JSON"))
        .collect();
    assert_eq!(bodies.len(), 2, "one model request per run");
    let names = |body: &Value| -> Vec<String> {
        body["tools"]
            .as_array()
            .map(|tools| {
                tools
                    .iter()
                    .filter_map(|t| t["function"]["name"].as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default()
    };
    let disabled = names(&bodies[0]);
    assert!(
        !disabled.iter().any(|n| n == "task"),
        "max_depth = 0 must leave task out of the model's tools: {disabled:?}"
    );
    let defaulted = names(&bodies[1]);
    assert!(
        defaulted.iter().any(|n| n == "task"),
        "the default max_depth = 2 must offer task: {defaulted:?}"
    );
}

#[test]
fn new_mini_swe_flags_parse_and_exclude_conflicting_modes() {
    let args = parse_run([
        "molecule",
        "-y",
        "--max-turns",
        "12",
        "--timeout",
        "120",
        "--context-window",
        "64000",
        "--cost-limit",
        "2.5",
        "--system-prompt",
        "custom",
        "--plan",
        "--reasoning-effort",
        "high",
        "--mount",
        "/tmp:/data:ro",
        "-o",
        "/tmp/out.traj.json",
        "--json",
        "fix it",
    ])
    .expect("new flags parse");
    assert!(args.yolo);
    assert_eq!(args.max_turns, Some(12));
    assert_eq!(args.timeout, Some(120));
    assert_eq!(args.context_window, Some(64_000));
    assert_eq!(args.cost_limit, Some(2.5));
    assert_eq!(args.system_prompt.as_deref(), Some("custom"));
    assert!(args.plan);
    assert_eq!(args.reasoning_effort.as_deref(), Some("high"));
    assert_eq!(args.mounts, vec!["/tmp:/data:ro"]);
    assert_eq!(args.output, Some(PathBuf::from("/tmp/out.traj.json")));
    assert!(args.json);

    // Conflicts are rejected.
    for clash in [
        &["molecule", "-y", "--confirm", "t"][..],
        &["molecule", "-y", "--mode", "confirm", "t"],
        &["molecule", "--json", "-q", "t"],
        &[
            "molecule",
            "--system-prompt",
            "a",
            "--system-prompt-file",
            "/tmp/p",
            "t",
        ],
    ] {
        assert!(parse_run(clash.iter().copied()).is_err(), "{clash:?}");
    }

    // `molecule chat` takes an optional task; `molecule config show` parses cleanly.
    let chat = Cli::try_parse_from(["molecule", "chat", "-y"]).unwrap();
    assert!(matches!(chat.command, Subcommand::Chat(ref c) if c.task.is_none() && c.yolo));
    let cfg = Cli::try_parse_from(["molecule", "config", "show"]).unwrap();
    assert!(matches!(cfg.command, Subcommand::Config(_)));
}

#[test]
fn config_show_redacts_secrets_and_displays_sections() {
    let home = TempDir::new().unwrap();
    let cfg_path = home.path().join("config.toml");
    std::fs::write(
        &cfg_path,
        r#"
[model]
url = "https://api.example.com/v1"
name = "claude-sonnet-4-5"
api_key_env = "MOL_SHOW_MODEL_KEY"

[agent]
mode = "confirm"
plan = true
auto_approve = ["^git status$"]

[limits]
max_turns = 25
cost_limit_usd = 3.0

[[http.routes]]
virtual_authority = "api.internal"
upstream_base = "https://upstream.example.com/v1"
token_env = "MOL_SHOW_HTTP_KEY"

[[mcp]]
name = "docs"
url = "https://mcp.example.com/mcp"
token_env = "MOL_SHOW_MCP_KEY"
tools = ["search_*"]
"#,
    )
    .unwrap();

    let out = molecule(home.path())
        .env("MOL_SHOW_MODEL_KEY", "SUPER-SECRET-MODEL")
        .env("MOL_SHOW_HTTP_KEY", "SUPER-SECRET-HTTP")
        .env("MOL_SHOW_MCP_KEY", "SUPER-SECRET-MCP")
        .args(["config", "show", "--config"])
        .arg(&cfg_path)
        .output()
        .unwrap();
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let text = stdout(&out);
    assert!(text.contains("claude-sonnet-4-5"), "{text}");
    assert!(text.contains("mode=confirm"), "{text}");
    assert!(text.contains("cost_limit=$3.0000"), "{text}");
    assert!(text.contains("api.internal"), "{text}");
    assert!(text.contains("docs"), "{text}");
    for secret in [
        "SUPER-SECRET-MODEL",
        "SUPER-SECRET-HTTP",
        "SUPER-SECRET-MCP",
    ] {
        assert!(!text.contains(secret), "secret leaked in stdout: {text}");
        assert!(
            !stderr(&out).contains(secret),
            "secret leaked in stderr: {}",
            stderr(&out)
        );
    }
}

#[tokio::test]
async fn run_with_json_trajectory_plan_and_custom_system_prompt() {
    if require_component("molecule-agent").is_none() {
        return;
    }
    let components = components_dir().expect("components directory");
    let usage = sse(
        json!({"usage":{"prompt_tokens":1000,"prompt_tokens_details":{"cached_tokens":600},"completion_tokens":100}}),
    );
    let response =
        openai_text_reply("all good").replace("data: [DONE]", &format!("{usage}data: [DONE]"));
    let (server, requests) = openai_script(vec![response]).await;
    let url = format!("{}/v1", server.uri());
    let home = TempDir::new().unwrap();
    let ws = TempDir::new().unwrap();
    let extra = TempDir::new().unwrap();
    std::fs::write(extra.path().join("note.txt"), "hello extra").unwrap();
    std::fs::write(home.path().join("billing.toml"),"[model]\ninput_cost_per_mtok=3.0\noutput_cost_per_mtok=15.0\ncached_input_cost_per_mtok=0.30\n").unwrap();
    let traj = home.path().join("out/run.traj.json");

    let out = tokio::task::spawn_blocking({
        let home = home.path().to_path_buf();
        let ws = ws.path().to_path_buf();
        let extra = extra.path().to_path_buf();
        let traj = traj.clone();
        let components = components.clone();
        let url = url.clone();
        move || {
            molecule(&home)
                .env(KEY_VAR, KEY)
                .env("MOLECULE_TRACE_FILE", home.join("trace.ndjson"))
                .args(["run", "--model", &url, "--api-key-env", KEY_VAR])
                .arg("--config")
                .arg(home.join("billing.toml"))
                .arg("--components")
                .arg(&components)
                .arg("--workspace")
                .arg(&ws)
                .args([
                    "--system-prompt",
                    "Custom persona prompt",
                    "--plan",
                    "--max-turns",
                    "5",
                    "--json",
                    "--mount",
                ])
                .arg(format!("{}:/extra:ro", extra.display()))
                .arg("-o")
                .arg(&traj)
                .arg("say ok")
                .output()
                .unwrap()
        }
    })
    .await
    .unwrap();
    assert!(out.status.success(), "stderr: {}", stderr(&out));

    // Stdout is structured JSON summary.
    let summary: Value = serde_json::from_str(&stdout(&out)).expect("stdout is JSON");
    assert_eq!(summary["status"], "completed");
    assert_eq!(summary["answer"], "all good");

    // Trajectory file written atomically.
    let traj_val: Value =
        serde_json::from_str(&std::fs::read_to_string(&traj).unwrap()).expect("traj JSON");
    assert_eq!(traj_val["schema_version"], 1);
    assert_eq!(traj_val["status"], "completed");
    assert_eq!(traj_val["answer"], "all good");
    assert!(!traj_val["events"].as_array().unwrap().is_empty());

    let trace = std::fs::read_to_string(home.path().join("trace.ndjson")).unwrap();
    assert!(!trace.contains("Custom persona prompt") && !trace.contains("all good"));
    let models: Vec<_> = trace
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .filter(|v| v["name"] == "gen_ai.model")
        .collect();
    assert_eq!(models.len(), 1);
    let cost = &models[0]["fields"]["molecule.estimated_cost_usd"];
    assert_eq!(cost, &json!(0.00288));
    assert_eq!(cost, &summary["usage"]["cost_usd"]);
    assert_eq!(cost, &traj_val["usage"]["cost_usd"]);
    assert_eq!(summary["usage"]["turns"], 1);
    assert_eq!(summary["usage"]["cached_input_tokens"], 600);
    assert!(
        traj_val["events"]
            .as_array()
            .unwrap()
            .iter()
            .any(|e| e["kind"] == "delta" && e["data"]["msg"].is_string())
    );
    // Request carried custom system prompt and update_plan tool.
    let body: Value = serde_json::from_slice(&requests.lock().unwrap()[0].body).expect("req JSON");
    let sys = body["messages"][0]["content"].as_str().unwrap_or_default();
    assert!(sys.contains("Custom persona prompt"), "sys={sys}");
    let tool_names: Vec<&str> = body["tools"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|t| t["function"]["name"].as_str())
        .collect();
    assert!(tool_names.contains(&"update_plan"), "{tool_names:?}");
}

#[tokio::test]
async fn confirm_mode_rejects_with_feedback_then_switches_to_yolo() {
    if require_component("molecule-agent").is_none() {
        return;
    }
    let components = components_dir().expect("components directory");
    let (server, requests) = openai_script(vec![
        openai_bash_call("call_1", "echo first-try"),
        openai_bash_call("call_2", "echo second-try > /work/confirmed.txt"),
        openai_text_reply("done after confirm"),
    ])
    .await;
    let url = format!("{}/v1", server.uri());
    let home = TempDir::new().unwrap();
    let ws = TempDir::new().unwrap();

    let out = tokio::task::spawn_blocking({
        let home = home.path().to_path_buf();
        let ws = ws.path().to_path_buf();
        let components = components.clone();
        let url = url.clone();
        move || {
            use std::io::Write as _;
            use std::process::Stdio;
            let mut child = molecule(&home)
                .env(KEY_VAR, KEY)
                .args([
                    "run",
                    "--confirm",
                    "--model",
                    &url,
                    "--api-key-env",
                    KEY_VAR,
                ])
                .arg("--components")
                .arg(&components)
                .arg("--workspace")
                .arg(&ws)
                .arg("write confirmed file")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap();
            {
                let mut stdin = child.stdin.take().unwrap();
                writeln!(stdin, "please write to /work/confirmed.txt instead").unwrap();
                writeln!(stdin, "/y").unwrap();
            }
            child.wait_with_output().unwrap()
        }
    })
    .await
    .unwrap();
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    assert_eq!(stdout(&out).trim(), "done after confirm");
    assert_eq!(
        std::fs::read_to_string(ws.path().join("confirmed.txt"))
            .unwrap()
            .trim(),
        "second-try"
    );
    // Second model request received the user's rejection feedback.
    let req2 = String::from_utf8_lossy(&requests.lock().unwrap()[1].body).into_owned();
    assert!(
        req2.contains("please write to /work/confirmed.txt instead"),
        "{req2}"
    );
}

#[tokio::test]
async fn chat_repl_runs_human_sandbox_slash_commands_and_multi_turn_session() {
    if require_component("molecule-agent").is_none() {
        return;
    }
    let components = components_dir().expect("components directory");
    if require_component("bash").is_none() {
        return;
    }
    let (server, requests) = openai_script(vec![
        openai_text_reply("reply one"),
        openai_text_reply("reply two"),
    ])
    .await;
    let url = format!("{}/v1", server.uri());
    let home = TempDir::new().unwrap();
    let ws = TempDir::new().unwrap();
    let traj = home.path().join("chat.traj.json");

    let out = tokio::task::spawn_blocking({
        let home = home.path().to_path_buf();
        let ws = ws.path().to_path_buf();
        let traj = traj.clone();
        let components = components.clone();
        let url = url.clone();
        move || {
            use std::io::Write as _;
            use std::process::Stdio;
            let mut child = molecule(&home)
                .env(KEY_VAR, KEY)
                .args(["chat", "-y", "--model", &url, "--api-key-env", KEY_VAR])
                .arg("--components")
                .arg(&components)
                .arg("--workspace")
                .arg(&ws)
                .arg("-o")
                .arg(&traj)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap();
            {
                let mut stdin = child.stdin.take().unwrap();
                writeln!(stdin, "/mode").unwrap();
                writeln!(stdin, "!echo from-human > /work/human.txt").unwrap();
                writeln!(stdin, "turn one").unwrap();
                writeln!(stdin, "/usage").unwrap();
                writeln!(stdin, "turn two").unwrap();
                writeln!(stdin, "/exit").unwrap();
            }
            child.wait_with_output().unwrap()
        }
    })
    .await
    .unwrap();
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let out_text = stdout(&out);
    assert!(out_text.contains("reply one"), "{out_text}");
    assert!(out_text.contains("reply two"), "{out_text}");
    assert_eq!(
        std::fs::read_to_string(ws.path().join("human.txt"))
            .unwrap()
            .trim(),
        "from-human"
    );
    // Second model request includes turn one's conversation history.
    let reqs = requests.lock().unwrap();
    assert_eq!(reqs.len(), 2);
    let req2 = String::from_utf8_lossy(&reqs[1].body);
    assert!(req2.contains("turn one"), "{req2}");
    assert!(req2.contains("reply one"), "{req2}");
    assert!(traj.exists(), "chat trajectory should be saved on exit");
}
