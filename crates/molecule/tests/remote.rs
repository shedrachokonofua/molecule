//! Built-in tools over a remote workspace: the SDK keeps the tool semantics
//! and only its I/O goes to the [`RemoteHost`]. The fake host here is a
//! second temporary directory with `bash` for exec, so a file that reaches it
//! provably did not touch the local root.

use molecule::bash::{CommandHost, SpawnOutput};
use molecule::remote::{
    RemoteExec, RemoteExecOutput, RemoteFsError, RemoteGrepMatch, RemoteHost, RemoteInfo,
};
use molecule::tools::{Builtins, Workspace};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, Mutex};

struct NoCommands;

impl CommandHost for NoCommands {
    fn commands(&self) -> Vec<String> {
        Vec::new()
    }

    fn spawn<'a>(
        &'a self,
        name: &'a str,
        _args: Vec<String>,
        _env: Vec<(String, String)>,
        _cwd: String,
        _stdin: Vec<u8>,
    ) -> Pin<Box<dyn Future<Output = Result<SpawnOutput, String>> + Send + 'a>> {
        Box::pin(async move { Err(format!("no local command `{name}` in remote mode")) })
    }
}

/// Runs against the target path just before a write.
type WriteHook = Box<dyn FnOnce(&Path) + Send>;

/// A remote workspace over a directory. `before_write` runs right before a
/// write, to simulate another writer racing the tool.
struct DirRemote {
    root: PathBuf,
    info: RemoteInfo,
    calls: Mutex<Vec<String>>,
    before_write: Mutex<Option<WriteHook>>,
}

impl DirRemote {
    fn new(root: &Path) -> Arc<Self> {
        Arc::new(Self {
            root: root.to_path_buf(),
            info: RemoteInfo {
                description: "test".into(),
                commands: vec!["bash".into()],
                writable: true,
            },
            calls: Mutex::new(Vec::new()),
            before_write: Mutex::new(None),
        })
    }

    fn calls(&self) -> Vec<String> {
        self.calls.lock().unwrap().clone()
    }

    fn log(&self, call_id: &str, op: String) {
        self.calls.lock().unwrap().push(format!("{call_id} {op}"));
    }

    fn files(&self, dir: &Path, out: &mut Vec<String>) {
        for entry in std::fs::read_dir(dir).unwrap().flatten() {
            let path = entry.path();
            if path.is_dir() {
                self.files(&path, out);
            } else {
                out.push(
                    path.strip_prefix(&self.root)
                        .unwrap()
                        .to_string_lossy()
                        .into_owned(),
                );
            }
        }
    }
}

impl RemoteHost for DirRemote {
    fn info(&self) -> &RemoteInfo {
        &self.info
    }

    fn exec(&self, call_id: &str, req: RemoteExec) -> Result<RemoteExecOutput, String> {
        self.log(call_id, format!("exec {}", req.command));
        let out = std::process::Command::new("bash")
            .arg("-c")
            .arg(&req.command)
            .current_dir(self.root.join(&req.cwd))
            .output()
            .map_err(|e| e.to_string())?;
        Ok(RemoteExecOutput {
            outcome: match out.status.code() {
                Some(code) => molecule::remote::RemoteExecOutcome::Exited(code),
                None => molecule::remote::RemoteExecOutcome::Signaled(0),
            },
            stdout: out.stdout,
            stderr: out.stderr,
            ..Default::default()
        })
    }

    fn read(&self, call_id: &str, path: &str, max_bytes: u64) -> Result<Vec<u8>, RemoteFsError> {
        self.log(call_id, format!("read {path}"));
        let full = self.root.join(path);
        let meta = std::fs::metadata(&full).map_err(|_| RemoteFsError::NotFound)?;
        if meta.len() > max_bytes {
            return Err(RemoteFsError::TooLarge(meta.len()));
        }
        std::fs::read(full).map_err(|e| RemoteFsError::Failed(e.to_string()))
    }

    fn write(
        &self,
        call_id: &str,
        path: &str,
        content: &[u8],
        expect: Option<&[u8]>,
    ) -> Result<(), RemoteFsError> {
        self.log(call_id, format!("write {path}"));
        let full = self.root.join(path);
        if let Some(hook) = self.before_write.lock().unwrap().take() {
            hook(&full);
        }
        if let Some(expect) = expect
            && std::fs::read(&full).ok().as_deref() != Some(expect)
        {
            return Err(RemoteFsError::Conflict);
        }
        std::fs::create_dir_all(full.parent().unwrap()).unwrap();
        std::fs::write(full, content).map_err(|e| RemoteFsError::Failed(e.to_string()))
    }

    fn glob(&self, call_id: &str, pattern: &str) -> Result<Vec<String>, String> {
        self.log(call_id, format!("glob {pattern}"));
        let mut out = Vec::new();
        self.files(&self.root, &mut out);
        Ok(out)
    }

    fn grep(
        &self,
        call_id: &str,
        pattern: &str,
        path: &str,
        max_matches: usize,
    ) -> Result<Vec<RemoteGrepMatch>, String> {
        self.log(call_id, format!("grep {pattern} {path}"));
        let re = regex::Regex::new(pattern).map_err(|e| e.to_string())?;
        let mut files = Vec::new();
        let target = self.root.join(path);
        if target.is_file() {
            files.push(path.to_string());
        } else {
            self.files(&target, &mut files);
        }
        files.sort();
        let mut out = Vec::new();
        for file in files {
            let text = std::fs::read_to_string(self.root.join(&file)).unwrap_or_default();
            for (i, line) in text.lines().enumerate() {
                if re.is_match(line) && out.len() < max_matches {
                    out.push(RemoteGrepMatch {
                        path: file.clone(),
                        line: i as u64 + 1,
                        text: line.to_string(),
                    });
                }
            }
        }
        Ok(out)
    }
}

/// A local root, a remote root, and builtins whose `/work` maps to the remote.
struct Fixture {
    local: tempfile::TempDir,
    remote_dir: tempfile::TempDir,
    remote: Arc<DirRemote>,
    builtins: Builtins,
}

fn fixture(remote_files: &[(&str, &str)]) -> Fixture {
    let local = tempfile::tempdir().unwrap();
    let remote_dir = tempfile::tempdir().unwrap();
    for (path, content) in remote_files {
        let full = remote_dir.path().join(path);
        std::fs::create_dir_all(full.parent().unwrap()).unwrap();
        std::fs::write(full, content).unwrap();
    }
    let remote = DirRemote::new(remote_dir.path());
    let files = Workspace::new(local.path()).with_remote(remote.clone());
    let builtins = Builtins::new(files, Arc::new(NoCommands));
    Fixture {
        local,
        remote_dir,
        remote,
        builtins,
    }
}

impl Fixture {
    fn call(&mut self, id: &str, name: &str, args: serde_json::Value) -> Result<String, String> {
        self.builtins.invoke_as(id, name, &args.to_string())
    }

    fn remote_file(&self, path: &str) -> Option<String> {
        std::fs::read_to_string(self.remote_dir.path().join(path)).ok()
    }

    fn local_is_empty(&self) -> bool {
        std::fs::read_dir(self.local.path())
            .unwrap()
            .next()
            .is_none()
    }
}

#[test]
fn read_file_reads_the_remote_tree_with_the_call_id() {
    let mut f = fixture(&[("src/lib.rs", "fn a() {}\n")]);
    let out = f.call("c1", "read_file", serde_json::json!({"path": "src/lib.rs"}));
    assert_eq!(out.unwrap(), "fn a() {}\n");
    // `/work/...` maps to the same remote root.
    let local_root = f.local.path().to_string_lossy().into_owned();
    let out = f.call(
        "c2",
        "read_file",
        serde_json::json!({"path": format!("{local_root}/src/lib.rs")}),
    );
    assert_eq!(out.unwrap(), "fn a() {}\n");
    // The first read also looks for a scoped `src/AGENTS.md`, once.
    assert_eq!(
        f.remote.calls(),
        vec![
            "c1 read src/lib.rs",
            "c1 read src/AGENTS.md",
            "c2 read src/lib.rs"
        ]
    );
}

#[test]
fn read_file_pages_like_a_local_read() {
    let mut f = fixture(&[("a.txt", "one\ntwo\nthree\n")]);
    let out = f
        .call(
            "c",
            "read_file",
            serde_json::json!({"path": "a.txt", "offset": 2, "limit": 1}),
        )
        .unwrap();
    assert_eq!(
        out,
        "2: two\n[lines 2-2 of 3; continue with read_file offset=3, column=1]"
    );
}

#[test]
fn read_file_returns_remote_images_as_image_blocks() {
    let mut png = vec![0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
    png.extend_from_slice(b"rest");
    let f = fixture(&[]);
    std::fs::write(f.remote_dir.path().join("pic.png"), &png).unwrap();
    let mut f = f;
    let data = f
        .builtins
        .invoke_rich("c", "read_file", r#"{"path":"pic.png"}"#);
    assert!(!data.is_error, "{}", data.text);
    assert!(
        data.text
            .starts_with("[image: pic.png (image/png, 12 bytes)]")
    );
    assert!(matches!(
        data.blocks.last(),
        Some(molecule::react::ContentBlock::Image { .. })
    ));
}

#[test]
fn write_file_creates_remote_files_and_refuses_unread_overwrites() {
    let mut f = fixture(&[("old.txt", "keep\n")]);
    let out = f.call(
        "w",
        "write_file",
        serde_json::json!({"path": "new/dir/file.txt", "content": "hello"}),
    );
    assert_eq!(out.unwrap(), "wrote 5 bytes to new/dir/file.txt");
    assert_eq!(f.remote_file("new/dir/file.txt").as_deref(), Some("hello"));
    let refused = f
        .call(
            "w2",
            "write_file",
            serde_json::json!({"path": "old.txt", "content": "clobber"}),
        )
        .unwrap_err();
    assert!(refused.contains("it was not read in this run"), "{refused}");
    assert_eq!(f.remote_file("old.txt").as_deref(), Some("keep\n"));
    assert!(f.local_is_empty(), "nothing may be written locally");
}

#[test]
fn edit_file_keeps_exact_once_semantics_remotely() {
    let mut f = fixture(&[("m.rs", "fn a() {}\nfn b() {}\nfn b() {}\n")]);
    let unread = f
        .call(
            "e0",
            "edit_file",
            serde_json::json!({"path": "m.rs", "old": "fn a()", "new": "fn z()"}),
        )
        .unwrap_err();
    assert!(unread.contains("not read in this run"), "{unread}");

    f.call("r", "read_file", serde_json::json!({"path": "m.rs"}))
        .unwrap();
    let ambiguous = f
        .call(
            "e1",
            "edit_file",
            serde_json::json!({"path": "m.rs", "old": "fn b()", "new": "fn c()"}),
        )
        .unwrap_err();
    assert!(ambiguous.contains("matches 2 places"), "{ambiguous}");
    let missing = f
        .call(
            "e2",
            "edit_file",
            serde_json::json!({"path": "m.rs", "old": "fn q()", "new": "fn c()"}),
        )
        .unwrap_err();
    assert!(missing.contains("was not found"), "{missing}");
    assert_eq!(
        f.remote_file("m.rs").as_deref(),
        Some("fn a() {}\nfn b() {}\nfn b() {}\n")
    );

    let out = f.call(
        "e3",
        "edit_file",
        serde_json::json!({"path": "m.rs", "old": "fn a()", "new": "fn z()"}),
    );
    assert!(out.unwrap().starts_with("edited m.rs"));
    assert_eq!(
        f.remote_file("m.rs").as_deref(),
        Some("fn z() {}\nfn b() {}\nfn b() {}\n")
    );
}

#[test]
fn edit_file_refuses_a_remote_change_since_the_read() {
    let mut f = fixture(&[("x.txt", "alpha\n")]);
    f.call("r", "read_file", serde_json::json!({"path": "x.txt"}))
        .unwrap();
    std::fs::write(f.remote_dir.path().join("x.txt"), "beta\n").unwrap();
    let err = f
        .call(
            "e",
            "edit_file",
            serde_json::json!({"path": "x.txt", "old": "beta", "new": "gamma"}),
        )
        .unwrap_err();
    assert!(err.contains("changed on disk since it was read"), "{err}");
    assert_eq!(f.remote_file("x.txt").as_deref(), Some("beta\n"));
}

#[test]
fn edit_file_write_is_conditional_on_the_content_it_edited() {
    let mut f = fixture(&[("x.txt", "alpha\n")]);
    f.call("r", "read_file", serde_json::json!({"path": "x.txt"}))
        .unwrap();
    // Another writer changes the file between the edit's read and its write.
    *f.remote.before_write.lock().unwrap() = Some(Box::new(|full: &Path| {
        std::fs::write(full, "raced\n").unwrap();
    }));
    let err = f
        .call(
            "e",
            "edit_file",
            serde_json::json!({"path": "x.txt", "old": "alpha", "new": "omega"}),
        )
        .unwrap_err();
    assert!(err.contains("changed on disk since it was read"), "{err}");
    assert_eq!(f.remote_file("x.txt").as_deref(), Some("raced\n"));
}

#[test]
fn glob_filters_and_sorts_the_remote_superset() {
    let mut f = fixture(&[("b.rs", ""), ("a.rs", ""), ("src/c.rs", ""), ("d.txt", "")]);
    let out = f
        .call("g", "glob", serde_json::json!({"pattern": "*.rs"}))
        .unwrap();
    assert_eq!(out, "a.rs\nb.rs\nsrc/c.rs");
    assert_eq!(f.remote.calls(), vec!["g glob *.rs"]);
}

#[test]
fn grep_uses_the_in_process_format() {
    let mut f = fixture(&[
        ("src/a.rs", "let x = 1;\nfn main() {}\n"),
        ("b.txt", "fn\n"),
    ]);
    let out = f
        .call(
            "g",
            "grep",
            serde_json::json!({"pattern": "fn main", "path": "src"}),
        )
        .unwrap();
    assert_eq!(out, "src/a.rs:2:fn main() {}\n");
    let bad = f
        .call("g2", "grep", serde_json::json!({"pattern": "("}))
        .unwrap_err();
    assert!(bad.starts_with("invalid regex pattern '('"), "{bad}");
    assert_eq!(f.remote.calls(), vec!["g grep fn main src"]);
}

#[test]
fn bash_runs_natively_in_the_remote_root() {
    let mut f = fixture(&[("marker", "")]);
    let out = f
        .call("b", "bash", serde_json::json!({"command": "ls; echo out"}))
        .unwrap();
    assert_eq!(out, "marker\nout\n");
    let failed = f
        .call(
            "b2",
            "bash",
            serde_json::json!({"command": "echo nope >&2; exit 3"}),
        )
        .unwrap_err();
    assert_eq!(failed, "exit code 3\nnope\n");
    let background = f
        .call(
            "b3",
            "bash",
            serde_json::json!({"command": "sleep 1", "run_in_background": true}),
        )
        .unwrap_err();
    assert!(
        background.contains("not supported by this runtime"),
        "{background}"
    );
    assert!(!f.builtins.handles("jobs"));
}

#[test]
fn edit_runs_the_checker_remotely() {
    let mut f = fixture(&[("s.sh", "echo hi\n")]);
    f.call("r", "read_file", serde_json::json!({"path": "s.sh"}))
        .unwrap();
    let out = f
        .call(
            "e",
            "edit_file",
            serde_json::json!({"path": "s.sh", "old": "echo hi", "new": "if then"}),
        )
        .unwrap();
    assert!(out.starts_with("edited s.sh\n"), "{out}");
    assert!(
        out.contains("syntax error"),
        "checker output expected: {out}"
    );
    assert!(
        f.remote
            .calls()
            .contains(&"e exec bash -n 's.sh'".to_string())
    );
}

#[test]
fn escapes_are_refused_before_reaching_the_remote() {
    let mut f = fixture(&[]);
    for path in ["../outside", "/etc/passwd", "a/../../x"] {
        let err = f
            .call("x", "read_file", serde_json::json!({"path": path}))
            .unwrap_err();
        assert!(err.contains("outside the workspace"), "{path}: {err}");
        let err = f
            .call(
                "x",
                "write_file",
                serde_json::json!({"path": path, "content": "x"}),
            )
            .unwrap_err();
        assert!(err.contains("outside the workspace"), "{path}: {err}");
    }
    assert!(f.remote.calls().is_empty(), "{:?}", f.remote.calls());
}

#[test]
fn scoped_agents_md_is_discovered_remotely() {
    let mut f = fixture(&[("pkg/AGENTS.md", "use tabs\n"), ("pkg/x.rs", "x\n")]);
    let out = f
        .call("r", "read_file", serde_json::json!({"path": "pkg/x.rs"}))
        .unwrap();
    assert_eq!(
        out,
        "x\n\n\n[Scoped instructions from pkg/AGENTS.md]\nuse tabs"
    );
}

#[test]
fn offloaded_outputs_stay_local() {
    let mut f = fixture(&[]);
    let dir = f.local.path().join(".molecule/outputs");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("call.txt"), "saved\n").unwrap();
    let out = f
        .call(
            "r",
            "read_file",
            serde_json::json!({"path": ".molecule/outputs/call.txt"}),
        )
        .unwrap();
    assert_eq!(out, "saved\n");
    assert!(f.remote.calls().is_empty());
}

#[test]
fn without_a_remote_the_tools_stay_local() {
    let local = tempfile::tempdir().unwrap();
    std::fs::write(local.path().join("a.txt"), "local\n").unwrap();
    let mut builtins = Builtins::new(Workspace::new(local.path()), Arc::new(NoCommands));
    let out = builtins
        .invoke_as("r", "read_file", r#"{"path":"a.txt"}"#)
        .unwrap();
    assert_eq!(out, "local\n");
    builtins
        .invoke_as(
            "e",
            "edit_file",
            r#"{"path":"a.txt","old":"local","new":"edited"}"#,
        )
        .unwrap();
    assert_eq!(
        std::fs::read_to_string(local.path().join("a.txt")).unwrap(),
        "edited\n"
    );
}
