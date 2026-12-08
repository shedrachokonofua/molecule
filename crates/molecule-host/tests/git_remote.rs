//! `molecule:git/remote` through command execution: clone, fetch, commit and
//! push against a native `git --stateless-rpc` backend, plus default denial,
//! rejected push, fast-forward-only pull (dirty worktree and divergent
//! history), streaming spawn, agent and subagent propagation, and the git
//! component's import surface.
//!
//! The remote hook is the backend: each `git` action opens an independent
//! connection, whose first read is the advertisement and whose first write is
//! posted to a native `git upload-pack|receive-pack --stateless-rpc`.
//!
//! These tests skip when the components are not built. Set
//! `MOLECULE_REQUIRE_COMPONENTS=1` to make a missing component a failure.
//! Build them with `bash commands/git/build.sh` and
//! `bash agents/molecule-agent/build.sh`.

use std::collections::HashSet;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command as StdCommand, Stdio};
use std::sync::{Arc, LazyLock, Mutex};

use molecule_host::hooks::{
    ActionSpace, AgentConfig, AgentLimits, GitConnection, GitRemote, GitService, HostConfig,
    RunRequest, SpawnPolicy, Status, ToolCall,
};
use molecule_host::limits::Limits;
use molecule_host::process::{
    CommandOutput, CommandSpec, OUTPUT_CAP_BYTES, OutputChunk, run_command,
    run_command_with_git_remote, spawn_command_with_git_remote,
};
use molecule_host::registry::Registry;
use molecule_host::run::Host;
use molecule_host::testing::{
    ScriptedModel, ScriptedTurn, components_dir, require_component, temp_workspace,
};
use molecule_host::workspace::{Workspace, WorkspaceMode};

const AGENT: &str = "molecule-agent";
/// Every action reaches the hook under this URL; the backend resolves it to a
/// local bare repository. libgit2 only routes http/https/git URLs through the
/// component's smart subtransport, so a filesystem path would bypass the hook.
const REMOTE_URL: &str = "http://git.invalid/upstream.git";

/// One registry (and wasmtime engine) for the whole test binary: compiling the
/// components per test would dominate the run.
static REGISTRY: LazyLock<Result<Registry, String>> = LazyLock::new(|| {
    let dir = components_dir().ok_or("components directory missing")?;
    require_component("git").ok_or("git component is not built")?;
    Registry::load(&dir).map_err(|e| format!("{e}"))
});

fn registry() -> anyhow::Result<Registry> {
    REGISTRY
        .as_ref()
        .map(Clone::clone)
        .map_err(|e| anyhow::anyhow!("{e}"))
}

// ---------------------------------------------------------------------------
// Native git helpers
// ---------------------------------------------------------------------------

fn git_env() -> Vec<(String, String)> {
    [
        ("GIT_AUTHOR_NAME", "Molecule Test"),
        ("GIT_AUTHOR_EMAIL", "test@molecule.invalid"),
        ("GIT_COMMITTER_NAME", "Molecule Committer"),
        ("GIT_COMMITTER_EMAIL", "committer@molecule.invalid"),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v.to_string()))
    .collect()
}

fn native_command(dir: &Path, args: &[&str]) -> StdCommand {
    let mut cmd = StdCommand::new("git");
    cmd.current_dir(dir)
        .args(["-c", "init.defaultBranch=master"])
        .args(args)
        .env_clear()
        .env("PATH", std::env::var("PATH").unwrap_or_default())
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .envs(git_env());
    cmd
}

/// Run native git and return its stdout, failing on a non-zero exit.
fn native_ok(dir: &Path, args: &[&str]) -> String {
    let out = native_command(dir, args)
        .output()
        .expect("spawn native git");
    assert!(
        out.status.success(),
        "native git {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// Run native git with `stdin` and return its stdout, failing on a non-zero exit.
fn native_ok_stdin(dir: &Path, args: &[&str], stdin: &[u8]) -> Vec<u8> {
    let mut child = native_command(dir, args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn native git");
    child
        .stdin
        .take()
        .expect("piped stdin")
        .write_all(stdin)
        .expect("write request");
    let out = child.wait_with_output().expect("native git output");
    assert!(
        out.status.success(),
        "native git {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
}

/// A seed worktree plus the bare upstream it publishes to.
struct Upstream {
    _dir: tempfile::TempDir,
    bare: PathBuf,
    seed: PathBuf,
}

impl Upstream {
    /// `commits` commits on `master` (each adding one line), and a `side`
    /// branch one commit behind its tip, so a clone holds two distinct tips
    /// and a later fetch negotiates with more than one `have`.
    fn new(commits: usize) -> anyhow::Result<Self> {
        let dir = tempfile::tempdir()?;
        let seed = dir.path().join("seed");
        let bare = dir.path().join("upstream.git");
        std::fs::create_dir_all(&seed)?;
        native_ok(&seed, &["init", "-q"]);
        for i in 1..=commits {
            append_commit(&seed, &format!("commit {i}"))?;
        }
        native_ok(&seed, &["branch", "side", "HEAD~1"]);
        native_ok(
            &seed,
            &["clone", "-q", "--bare", ".", bare.to_str().expect("utf-8")],
        );
        Ok(Self {
            _dir: dir,
            bare,
            seed,
        })
    }

    /// Advance the seed's `master` by one commit and publish it.
    fn advance(&self, message: &str) -> anyhow::Result<String> {
        native_ok(
            &self.seed,
            &["fetch", "-q", self.bare.to_str().expect("utf-8"), "master"],
        );
        native_ok(&self.seed, &["merge", "--ff-only", "FETCH_HEAD"]);
        append_commit(&self.seed, message)?;
        native_ok(
            &self.seed,
            &["push", "-q", self.bare.to_str().expect("utf-8"), "master"],
        );
        Ok(native_ok(&self.seed, &["rev-parse", "HEAD"])
            .trim()
            .to_string())
    }
}

fn append_commit(repo: &Path, message: &str) -> anyhow::Result<()> {
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(repo.join("file.txt"))?;
    writeln!(file, "{message}")?;
    drop(file);
    native_ok(repo, &["add", "file.txt"]);
    native_ok(repo, &["commit", "-qm", message]);
    Ok(())
}

fn native_log(dir: &Path) -> String {
    native_ok(dir, &["log", "--format=%s"])
}

fn native_fsck(dir: &Path) {
    let out = native_ok(dir, &["fsck", "--strict"]);
    assert!(!out.contains("error"), "fsck reported: {out}");
}

fn native_git_available() -> bool {
    StdCommand::new("git")
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

fn require_git() -> bool {
    if !native_git_available() {
        eprintln!("skipping: native git is not installed");
        return false;
    }
    if require_component("git").is_none() {
        eprintln!("skipping: git component is not built");
        return false;
    }
    true
}

// ---------------------------------------------------------------------------
// Stateless-rpc GitRemote backend
// ---------------------------------------------------------------------------

/// What one hook connection did, so tests can assert the action split.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ConnectionRecord {
    service: GitService,
    /// The advertisement was the connection's first read.
    advertised: bool,
    /// Stateless POSTs sent on this connection.
    posts: usize,
    haves: HashSet<String>,
    wants: HashSet<String>,
}

struct Backend {
    repo: PathBuf,
    records: Mutex<Vec<ConnectionRecord>>,
}

#[derive(Clone)]
struct NativeGitRemote {
    backend: Arc<Backend>,
}

impl NativeGitRemote {
    fn new(repo: PathBuf) -> Self {
        Self {
            backend: Arc::new(Backend {
                repo,
                records: Mutex::new(Vec::new()),
            }),
        }
    }

    fn records(&self) -> Vec<ConnectionRecord> {
        self.backend.records.lock().expect("records lock").clone()
    }
}

struct NativeConnection {
    backend: Arc<Backend>,
    service: &'static str,
    record_index: usize,
    /// The advertisement has been served; a stateless connection gets one.
    advertisement_served: bool,
    request: Vec<u8>,
    response: Option<Vec<u8>>,
}

impl NativeConnection {
    fn record(&self) -> std::sync::MutexGuard<'_, Vec<ConnectionRecord>> {
        self.backend.records.lock().expect("records lock")
    }
}

#[async_trait::async_trait]
impl GitConnection for NativeConnection {
    async fn write(&mut self, data: Vec<u8>) -> anyhow::Result<()> {
        self.request.extend_from_slice(&data);
        Ok(())
    }

    async fn read(&mut self) -> anyhow::Result<Option<Vec<u8>>> {
        // libgit2's stateless client reads the HTTP smart-protocol
        // advertisement first: the `# service=` line, its flush, then the
        // native `--advertise-refs` pkt-lines and their flush. It is
        // delivered exactly once.
        if !self.advertisement_served && self.request.is_empty() {
            self.advertisement_served = true;
            self.record()[self.record_index].advertised = true;
            let refs = native_ok_stdin(
                &self.backend.repo,
                &[self.service, "--stateless-rpc", "--advertise-refs", "."],
                &[],
            );
            let header = format!("# service=git-{}\n", self.service);
            let mut advertisement = format!("{:04x}{header}", header.len() + 4).into_bytes();
            advertisement.extend_from_slice(b"0000");
            advertisement.extend_from_slice(&refs);
            return Ok(Some(advertisement));
        }
        if let Some(response) = self.response.take() {
            return Ok(Some(response));
        }
        if self.request.is_empty() {
            return Ok(None);
        }
        // The bytes written before this read are one stateless POST. Native
        // `git <svc> --stateless-rpc` answers it on this same stream.
        let request = std::mem::take(&mut self.request);
        let (haves, wants) = parse_request(&request);
        let response = native_ok_stdin(
            &self.backend.repo,
            &[self.service, "--stateless-rpc", "."],
            &request,
        );
        {
            let mut records = self.record();
            let record = &mut records[self.record_index];
            record.posts += 1;
            record.haves.extend(haves);
            record.wants.extend(wants);
        }
        Ok(Some(response))
    }

    async fn finish(&mut self) -> anyhow::Result<()> {
        Ok(())
    }
}

/// Extract `have`/`want` object ids from pkt-line payloads.
fn parse_request(request: &[u8]) -> (HashSet<String>, HashSet<String>) {
    let mut haves = HashSet::new();
    let mut wants = HashSet::new();
    let mut rest = request;
    while rest.len() >= 4 {
        let len = match std::str::from_utf8(&rest[..4])
            .ok()
            .and_then(|s| usize::from_str_radix(s, 16).ok())
        {
            // A flush ends a section; negotiation posts wants, a flush,
            // then haves, another flush and `done` in one request.
            Some(0) => {
                rest = &rest[4..];
                continue;
            }
            Some(n) if n >= 4 && n <= rest.len() => n,
            _ => break,
        };
        let payload = String::from_utf8_lossy(&rest[4..len]).into_owned();
        if let Some(oids) = payload.strip_prefix("have ")
            && let Some(oid) = oids.split_whitespace().next()
        {
            haves.insert(oid.to_string());
        }
        if let Some(oids) = payload.strip_prefix("want ")
            && let Some(oid) = oids.split_whitespace().next()
        {
            wants.insert(oid.to_string());
        }
        rest = &rest[len..];
    }
    (haves, wants)
}

#[async_trait::async_trait]
impl GitRemote for NativeGitRemote {
    async fn connect(
        &self,
        url: &str,
        service: GitService,
    ) -> anyhow::Result<Box<dyn GitConnection>> {
        anyhow::ensure!(
            url == REMOTE_URL,
            "unexpected remote url {url:?}, expected {REMOTE_URL:?}"
        );
        let service_name = match service {
            GitService::UploadPack => "upload-pack",
            GitService::ReceivePack => "receive-pack",
        };
        // Every action gets an independent connection and its own record.
        let record_index = {
            let mut records = self.backend.records.lock().expect("records lock");
            records.push(ConnectionRecord {
                service,
                advertised: false,
                posts: 0,
                haves: HashSet::new(),
                wants: HashSet::new(),
            });
            records.len() - 1
        };
        Ok(Box::new(NativeConnection {
            backend: self.backend.clone(),
            service: service_name,
            record_index,
            advertisement_served: false,
            request: Vec::new(),
            response: None,
        }))
    }
}

// ---------------------------------------------------------------------------
// Component helpers
// ---------------------------------------------------------------------------

fn git_spec(args: &[&str], cwd: &str) -> CommandSpec {
    CommandSpec {
        name: "git".to_string(),
        args: args.iter().map(|s| s.to_string()).collect(),
        env: git_env(),
        cwd: cwd.to_string(),
        stdin: Vec::new(),
    }
}

async fn run_git(
    registry: &Registry,
    workspace: &Workspace,
    cwd: &str,
    args: &[&str],
    remote: Arc<dyn GitRemote>,
) -> CommandOutput {
    run_command_with_git_remote(
        registry,
        workspace,
        &git_spec(args, cwd),
        &Limits::default(),
        None,
        OUTPUT_CAP_BYTES,
        remote,
    )
    .await
    .expect("run git component")
}

fn describe(out: &CommandOutput) -> String {
    format!(
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

async fn git_ok(
    registry: &Registry,
    workspace: &Workspace,
    cwd: &str,
    args: &[&str],
    remote: Arc<dyn GitRemote>,
) -> CommandOutput {
    let out = run_git(registry, workspace, cwd, args, remote).await;
    assert_eq!(out.code, 0, "git {args:?} failed: {}", describe(&out));
    out
}

/// Clone the upstream into `repo` under `/work` and return the workspace path.
async fn clone_repo(
    registry: &Registry,
    workspace: &Workspace,
    remote: Arc<dyn GitRemote>,
) -> PathBuf {
    git_ok(
        registry,
        workspace,
        "/work",
        &["clone", "-q", REMOTE_URL, "repo"],
        remote,
    )
    .await;
    workspace.root().join("repo")
}

/// Write `name` into `repo_rel` under the workspace and commit it.
async fn commit_file(
    registry: &Registry,
    workspace: &Workspace,
    repo_rel: &str,
    name: &str,
    message: &str,
    remote: Arc<dyn GitRemote>,
) {
    let repo = workspace.root().join(repo_rel);
    std::fs::write(repo.join(name), format!("{name}\n")).expect("write file");
    let cwd = format!("/work/{repo_rel}");
    git_ok(registry, workspace, &cwd, &["add", name], remote.clone()).await;
    git_ok(
        registry,
        workspace,
        &cwd,
        &["commit", "-qm", message],
        remote,
    )
    .await;
}

// ---------------------------------------------------------------------------
// Direct command execution
// ---------------------------------------------------------------------------

#[test]
fn git_component_imports_no_sockets_or_http() {
    if require_component("git").is_none() {
        eprintln!("skipping: git component is not built");
        return;
    }
    let registry = registry().expect("registry");
    let component = registry.get("git").expect("git is registered");
    let offending: Vec<String> = component
        .component_type()
        .imports(registry.engine())
        .map(|(name, _)| name.to_string())
        .filter(|name| name.starts_with("wasi:sockets") || name.starts_with("wasi:http"))
        .collect();
    assert!(
        offending.is_empty(),
        "git must not import sockets or http, found {offending:?}"
    );
}

#[tokio::test]
async fn default_denies_every_connection() {
    if !require_git() {
        return;
    }
    let registry = registry().expect("registry");
    let (_dir, workspace) = temp_workspace();
    // No configured hook: run_command installs the default-deny policy.
    let out = run_command(
        &registry,
        &workspace,
        &git_spec(&["clone", "-q", REMOTE_URL, "repo"], "/work"),
    )
    .await
    .expect("run git component");
    assert_ne!(
        out.code,
        0,
        "default policy must deny clone: {}",
        describe(&out)
    );
    let repo = workspace.root().join("repo");
    let commits = StdCommand::new("git")
        .args(["-C", repo.to_str().expect("utf-8"), "rev-list", "--all"])
        .output()
        .expect("inspect denied clone");
    assert!(
        !commits.status.success() || commits.stdout.is_empty(),
        "a denied clone must not create commits"
    );
}

#[tokio::test]
async fn clone_fetch_commit_push_against_native_stateless_rpc() -> anyhow::Result<()> {
    if !require_git() {
        return Ok(());
    }
    let registry = registry()?;
    let upstream = Upstream::new(3)?;
    let remote = NativeGitRemote::new(upstream.bare.clone());
    let hook = Arc::new(remote.clone()) as Arc<dyn GitRemote>;
    let (_dir, workspace) = temp_workspace();

    // Clone an existing multi-commit history.
    let repo = clone_repo(&registry, &workspace, hook.clone()).await;
    assert_eq!(
        native_log(&repo).lines().count(),
        3,
        "clone must fetch the whole history: {}",
        native_log(&repo)
    );
    assert!(native_log(&repo).contains("commit 1"));
    native_fsck(&repo);

    // Each action was its own connection: one read the advertisement, the
    // other sent exactly one stateless POST with a want.
    let cloned = remote.records();
    let advert = cloned
        .iter()
        .find(|r| r.advertised)
        .expect("clone reads an advertisement");
    assert_eq!(advert.service, GitService::UploadPack);
    assert_eq!(
        advert.posts, 0,
        "the advertisement connection sends no POST"
    );
    let upload = cloned
        .iter()
        .find(|r| r.service == GitService::UploadPack && r.posts > 0)
        .expect("clone POSTs its wants");
    assert!(!upload.advertised, "a POST connection has no advertisement");
    assert_eq!(upload.posts, 1, "one stateless POST per fetch action");
    assert!(!upload.wants.is_empty(), "the fetch request wants objects");
    assert!(
        upload.haves.is_empty(),
        "an empty clone has nothing to negotiate: {upload:?}"
    );

    // Commit inside the component and push it to the native upstream.
    commit_file(
        &registry,
        &workspace,
        "repo",
        "new.txt",
        "component commit",
        hook.clone(),
    )
    .await;
    git_ok(
        &registry,
        &workspace,
        "/work/repo",
        &[
            "push",
            "-q",
            "origin",
            "refs/heads/master:refs/heads/master",
        ],
        hook.clone(),
    )
    .await;
    assert!(
        remote
            .records()
            .iter()
            .any(|r| r.service == GitService::ReceivePack && r.posts > 0),
        "push connects to receive-pack and POSTs the pack"
    );
    let upstream_log = native_log(&upstream.bare);
    assert!(
        upstream_log.contains("component commit"),
        "native log on the upstream must show the pushed commit: {upstream_log}"
    );
    native_fsck(&upstream.bare);

    // Fetch with multiple haves: the clone holds two distinct tips, the
    // upstream gained a commit, so negotiation must send several haves.
    upstream.advance("upstream four")?;
    let before = remote.records().len();
    git_ok(
        &registry,
        &workspace,
        "/work/repo",
        &["fetch", "-q", "origin"],
        hook.clone(),
    )
    .await;
    let fetched = &remote.records()[before..];
    let post = fetched
        .iter()
        .find(|r| r.posts > 0)
        .expect("fetch POSTs a negotiation request");
    assert!(
        post.haves.len() >= 2,
        "fetch must negotiate with multiple haves, got {:?}",
        post.haves
    );
    assert!(!post.wants.is_empty(), "fetch wants the new commits");
    let tracking = native_ok(&repo, &["log", "--format=%s", "origin/master"]);
    assert!(
        tracking.contains("upstream four"),
        "fetch must advance origin/master: {tracking}"
    );

    upstream.advance("upstream five")?;
    git_ok(
        &registry,
        &workspace,
        "/work/repo",
        &["fetch", "-q", "origin"],
        hook.clone(),
    )
    .await;
    let tracking = native_ok(&repo, &["log", "--format=%s", "origin/master"]);
    assert!(
        tracking.contains("upstream five"),
        "second fetch: {tracking}"
    );
    native_fsck(&repo);
    Ok(())
}

#[tokio::test]
async fn rejected_push_fails_and_leaves_upstream_unchanged() -> anyhow::Result<()> {
    if !require_git() {
        return Ok(());
    }
    let registry = registry()?;
    let upstream = Upstream::new(2)?;
    let hook_path = upstream.bare.join("hooks/pre-receive");
    std::fs::write(&hook_path, "#!/bin/sh\nexit 1\n")?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&hook_path, std::fs::Permissions::from_mode(0o755))?;
    }
    let remote = NativeGitRemote::new(upstream.bare.clone());
    let hook = Arc::new(remote) as Arc<dyn GitRemote>;
    let (_dir, workspace) = temp_workspace();
    clone_repo(&registry, &workspace, hook.clone()).await;

    commit_file(
        &registry,
        &workspace,
        "repo",
        "x.txt",
        "rejected",
        hook.clone(),
    )
    .await;
    let before = native_ok(&upstream.bare, &["rev-parse", "master"]);
    let out = run_git(
        &registry,
        &workspace,
        "/work/repo",
        &["push", "origin", "refs/heads/master:refs/heads/master"],
        hook,
    )
    .await;
    assert_ne!(out.code, 0, "a rejected push must fail: {}", describe(&out));
    let after = native_ok(&upstream.bare, &["rev-parse", "master"]);
    assert_eq!(before, after, "a rejected push must not move the upstream");
    Ok(())
}

#[tokio::test]
async fn pull_is_ff_only_and_preserves_dirty_worktree() -> anyhow::Result<()> {
    if !require_git() {
        return Ok(());
    }
    let registry = registry()?;
    let upstream = Upstream::new(2)?;
    let remote = NativeGitRemote::new(upstream.bare.clone());
    let hook = Arc::new(remote) as Arc<dyn GitRemote>;
    let (_dir, workspace) = temp_workspace();
    let repo = clone_repo(&registry, &workspace, hook.clone()).await;

    // An unrelated dirty file survives a fast-forward pull.
    std::fs::write(repo.join("dirty.txt"), "keep me\n")?;
    upstream.advance("upstream three")?;
    git_ok(
        &registry,
        &workspace,
        "/work/repo",
        &["pull", "-q", "--ff-only"],
        hook.clone(),
    )
    .await;
    assert_eq!(
        std::fs::read_to_string(repo.join("dirty.txt"))?,
        "keep me\n",
        "pull must preserve unrelated dirty files"
    );
    assert!(
        native_log(&repo).contains("upstream three"),
        "pull must fast-forward: {}",
        native_log(&repo)
    );

    // Divergent history: a local commit and a different upstream commit.
    commit_file(
        &registry,
        &workspace,
        "repo",
        "local.txt",
        "local divergent",
        hook.clone(),
    )
    .await;
    let local_tip = native_ok(&repo, &["rev-parse", "HEAD"]);
    upstream.advance("upstream divergent")?;
    let out = run_git(
        &registry,
        &workspace,
        "/work/repo",
        &["pull", "-q", "--ff-only"],
        hook,
    )
    .await;
    assert_ne!(
        out.code,
        0,
        "a divergent pull must fail: {}",
        describe(&out)
    );
    assert_eq!(
        native_ok(&repo, &["rev-parse", "HEAD"]),
        local_tip,
        "a refused pull must not move HEAD"
    );
    assert_eq!(
        std::fs::read_to_string(repo.join("dirty.txt"))?,
        "keep me\n",
        "a refused pull must preserve the dirty worktree"
    );
    Ok(())
}

#[tokio::test]
async fn streaming_spawn_uses_configured_remote() -> anyhow::Result<()> {
    if !require_git() {
        return Ok(());
    }
    let registry = registry()?;
    let upstream = Upstream::new(2)?;
    let remote = NativeGitRemote::new(upstream.bare.clone());
    let (_dir, workspace) = temp_workspace();
    let mut child = spawn_command_with_git_remote(
        &registry,
        &workspace,
        &git_spec(&["clone", "-q", REMOTE_URL, "repo"], "/work"),
        &Limits::default(),
        None,
        Arc::new(remote),
    );
    let mut stderr = Vec::new();
    while let Some(chunk) = child.read().await {
        if let OutputChunk::Stderr(bytes) = chunk {
            stderr.extend(bytes);
        }
    }
    assert_eq!(
        child.wait().await,
        0,
        "streaming clone stderr: {}",
        String::from_utf8_lossy(&stderr)
    );
    assert_eq!(
        native_log(&workspace.root().join("repo")).lines().count(),
        2,
        "the streaming path must clone the whole history"
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// Agent and subagent propagation
// ---------------------------------------------------------------------------

fn scripted_host(remote: Arc<dyn GitRemote>, model: ScriptedModel) -> anyhow::Result<Host> {
    let config = HostConfig::new(registry()?)
        .limits(Limits {
            epoch_deadline: std::time::Duration::from_secs(600),
            memory_bytes: 512 * 1024 * 1024,
        })
        .model_provider(Arc::new(model))
        .git_remote(remote)
        .spawn_policy(SpawnPolicy {
            max_depth: 2,
            max_concurrency: 4,
        });
    Ok(Host::new(config))
}

fn agent_request(input: &str) -> RunRequest {
    RunRequest {
        input: input.to_string(),
        config: AgentConfig {
            system_prompt: "You are a careful coding agent.".to_string(),
            action_space: ActionSpace::Tools,
            shell_enabled: true,
            limits: AgentLimits {
                max_turns: 12,
                deadline_ms: 600_000,
                context_window: 100_000,
                spawn_depth_remaining: 2,
                spawn_max_concurrency: 4,
                child_max_turns: None,
            },
            answer_schema: None,
            plan: false,
            reasoning_effort: None,
            cache_key: None,
            answer_repair_attempts: None,
            max_identical_failures: None,
        },
        session: None,
    }
}

fn bash_turn(id: &str, command: String) -> ScriptedTurn {
    ScriptedTurn {
        tool_calls: vec![ToolCall {
            id: id.to_string(),
            name: "bash".to_string(),
            args_json: serde_json::json!({ "command": command }).to_string(),
        }],
        ..ScriptedTurn::default()
    }
}

fn task_turn(id: &str, prompt: &str) -> ScriptedTurn {
    ScriptedTurn {
        tool_calls: vec![ToolCall {
            id: id.to_string(),
            name: "task".to_string(),
            args_json: serde_json::json!({
                "description": prompt,
                "prompt": prompt,
                "workspace": "shared",
            })
            .to_string(),
        }],
        ..ScriptedTurn::default()
    }
}

fn final_turn(text: &str) -> ScriptedTurn {
    ScriptedTurn {
        text: text.to_string(),
        ..ScriptedTurn::default()
    }
}

#[tokio::test]
async fn agent_command_spawn_uses_configured_remote() -> anyhow::Result<()> {
    let Some(bytes) = require_component(AGENT) else {
        eprintln!("skipping: agent component is not built");
        return Ok(());
    };
    if !require_git() {
        return Ok(());
    }
    let upstream = Upstream::new(2)?;
    let remote = NativeGitRemote::new(upstream.bare.clone());
    let model = ScriptedModel::new(vec![
        bash_turn("b1", format!("git clone -q {REMOTE_URL} agent-repo")),
        final_turn("cloned"),
    ]);
    let host = scripted_host(Arc::new(remote.clone()), model)?;
    let dir = tempfile::tempdir()?;
    let workspace = Workspace::new(dir.path().to_path_buf(), WorkspaceMode::ReadWrite);
    let outcome = host
        .run_agent(&bytes, workspace, agent_request("clone it"))
        .join()
        .await?;
    assert_eq!(outcome.status, Status::Completed, "{outcome:?}");
    let repo = dir.path().join("agent-repo");
    assert!(
        repo.join(".git").exists(),
        "an agent-spawned clone must reach the configured remote"
    );
    assert_eq!(native_log(&repo).lines().count(), 2);
    assert!(
        remote
            .records()
            .iter()
            .any(|r| r.service == GitService::UploadPack && r.posts > 0),
        "the agent path must call the configured hook: {:?}",
        remote.records()
    );
    Ok(())
}

#[tokio::test]
async fn subagent_command_spawn_uses_configured_remote() -> anyhow::Result<()> {
    let Some(bytes) = require_component(AGENT) else {
        eprintln!("skipping: agent component is not built");
        return Ok(());
    };
    if !require_git() {
        return Ok(());
    }
    let upstream = Upstream::new(2)?;
    let remote = NativeGitRemote::new(upstream.bare.clone());
    // The parent delegates; the child clones in the shared workspace.
    let model = ScriptedModel::new(vec![
        task_turn("t1", "child-clone"),
        final_turn("parent done"),
    ])
    .routing(vec![(
        "child-clone".to_string(),
        vec![
            bash_turn("b1", format!("git clone -q {REMOTE_URL} child-repo")),
            final_turn("child done"),
        ],
    )]);
    let host = scripted_host(Arc::new(remote.clone()), model)?;
    let dir = tempfile::tempdir()?;
    let workspace = Workspace::new(dir.path().to_path_buf(), WorkspaceMode::ReadWrite);
    let outcome = host
        .run_agent(&bytes, workspace, agent_request("delegate"))
        .join()
        .await?;
    assert_eq!(outcome.status, Status::Completed, "{outcome:?}");
    let repo = dir.path().join("child-repo");
    assert!(
        repo.join(".git").exists(),
        "a subagent-spawned clone must reach the configured remote"
    );
    assert_eq!(native_log(&repo).lines().count(), 2);
    Ok(())
}
