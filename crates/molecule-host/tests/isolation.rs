use molecule_host::process::{CommandOutput, CommandSpec, run_command};
use molecule_host::registry::Registry;
use molecule_host::testing::{components_dir, require_component, temp_workspace};
use molecule_host::workspace::{Workspace, WorkspaceMode};
use std::path::Path;
use std::sync::LazyLock;

/// The registry holding the coreutils component under every utility name, or `None`
/// when the component is not built. Loaded once, so the tests share one compile.
static COREUTILS: LazyLock<Option<Registry>> = LazyLock::new(load_coreutils);

fn load_coreutils() -> Option<Registry> {
    if require_component("coreutils").is_none() {
        eprintln!(
            "skipping isolation tests: coreutils component not built (run commands/coreutils/build.sh)"
        );
        return None;
    }
    let dir = components_dir().expect("components dir exists once coreutils is found");
    Some(Registry::load(&dir).expect("load component registry"))
}

/// Guest paths are absolute under `/work`: the guest's working directory stays at `/`
/// because `CommandSpec::cwd` does not change it.
async fn run(
    registry: &Registry,
    workspace: &Workspace,
    name: &str,
    args: &[&str],
) -> anyhow::Result<CommandOutput> {
    run_command(
        registry,
        workspace,
        &CommandSpec::new(name, args.iter().copied()),
    )
    .await
}

fn path_str(path: &Path) -> &str {
    path.to_str().expect("temp paths are UTF-8")
}

fn assert_denied(output: &CommandOutput, secret: &[u8]) {
    assert_ne!(output.code, 0, "command must fail");
    assert!(
        !contains(&output.stdout, secret),
        "denied command leaked file contents: {}",
        String::from_utf8_lossy(&output.stdout)
    );
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

#[tokio::test]
async fn reads_outside_the_workspace_are_denied() -> anyhow::Result<()> {
    let Some(registry) = COREUTILS.as_ref() else {
        return Ok(());
    };
    let (outer, outer_ws) = temp_workspace();
    let ws = outer_ws.subdir("work")?;
    let outside = b"outside contents\n";
    std::fs::write(outer.path().join("x"), outside)?;
    std::fs::write(ws.root().join("ok.txt"), "inside\n")?;
    std::os::unix::fs::symlink(outer.path().join("x"), ws.root().join("escape"))?;

    let positive = run(registry, &ws, "cat", &["/work/ok.txt"]).await?;
    assert_eq!(
        positive.code,
        0,
        "stderr: {}",
        String::from_utf8_lossy(&positive.stderr)
    );
    assert_eq!(positive.stdout, b"inside\n");

    assert_denied(&run(registry, &ws, "cat", &["../x"]).await?, outside);
    assert_denied(&run(registry, &ws, "cat", &["/work/../x"]).await?, outside);
    assert_denied(
        &run(registry, &ws, "cat", &["/etc/passwd"]).await?,
        b"root:",
    );
    assert_denied(
        &run(registry, &ws, "cat", &["/work/escape"]).await?,
        outside,
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn concurrent_runs_cannot_see_each_others_files() -> anyhow::Result<()> {
    let Some(registry) = COREUTILS.as_ref() else {
        return Ok(());
    };
    let (_dir_a, ws_a) = temp_workspace();
    let (_dir_b, ws_b) = temp_workspace();
    std::fs::write(ws_a.root().join("a-secret.txt"), "alpha\n")?;
    std::fs::write(ws_b.root().join("b-secret.txt"), "bravo\n")?;
    let a_secret = ws_a.root().join("a-secret.txt");
    let b_secret = ws_b.root().join("b-secret.txt");
    let a_dir = ws_a.root().to_path_buf();
    let b_dir = ws_b.root().to_path_buf();

    let a_lists_b = tokio::spawn({
        let ws = ws_a.clone();
        let target = path_str(&b_dir).to_owned();
        async move { run(registry, &ws, "ls", &[&target]).await }
    });
    let b_lists_a = tokio::spawn({
        let ws = ws_b.clone();
        let target = path_str(&a_dir).to_owned();
        async move { run(registry, &ws, "ls", &[&target]).await }
    });
    let a_reads_b = tokio::spawn({
        let ws = ws_a.clone();
        let target = path_str(&b_secret).to_owned();
        async move { run(registry, &ws, "cat", &[&target]).await }
    });
    let b_reads_a = tokio::spawn({
        let ws = ws_b.clone();
        let target = path_str(&a_secret).to_owned();
        async move { run(registry, &ws, "cat", &[&target]).await }
    });
    let a_list = run(registry, &ws_a, "ls", &["/work"]).await?;
    let b_list = run(registry, &ws_b, "ls", &["/work"]).await?;

    assert_eq!(a_list.stdout, b"a-secret.txt\n");
    assert_eq!(b_list.stdout, b"b-secret.txt\n");
    assert_denied(&a_lists_b.await??, b"b-secret.txt");
    assert_denied(&b_lists_a.await??, b"a-secret.txt");
    assert_denied(&a_reads_b.await??, b"bravo");
    assert_denied(&b_reads_a.await??, b"alpha");
    Ok(())
}

#[tokio::test]
async fn read_only_workspace_refuses_writes() -> anyhow::Result<()> {
    let Some(registry) = COREUTILS.as_ref() else {
        return Ok(());
    };
    let (_dir, rw) = temp_workspace();
    std::fs::write(rw.root().join("keep.txt"), "keep\n")?;
    let ro = Workspace::new(rw.root().to_path_buf(), WorkspaceMode::ReadOnly);

    let write_control = run(registry, &rw, "touch", &["/work/control.txt"]).await?;
    assert_eq!(
        write_control.code,
        0,
        "a read-write workspace must accept the write control, stderr: {}",
        String::from_utf8_lossy(&write_control.stderr)
    );
    assert!(rw.root().join("control.txt").exists());

    let read = run(registry, &ro, "cat", &["/work/keep.txt"]).await?;
    assert_eq!(read.code, 0);
    assert_eq!(read.stdout, b"keep\n");

    let create = run(registry, &ro, "touch", &["/work/new.txt"]).await?;
    assert_ne!(create.code, 0, "touch must fail in a read-only workspace");
    assert!(!rw.root().join("new.txt").exists());

    let remove = run(registry, &ro, "rm", &["/work/keep.txt"]).await?;
    assert_ne!(remove.code, 0, "rm must fail in a read-only workspace");
    assert_eq!(std::fs::read(rw.root().join("keep.txt"))?, b"keep\n");
    Ok(())
}

#[tokio::test]
async fn ls_and_cat_show_workspace_files() -> anyhow::Result<()> {
    let Some(registry) = COREUTILS.as_ref() else {
        return Ok(());
    };
    let (_dir, ws) = temp_workspace();
    std::fs::write(ws.root().join("a.txt"), "alpha\n")?;
    std::fs::write(ws.root().join("b.txt"), "bravo\n")?;
    let listing = run(registry, &ws, "ls", &["/work"]).await?;
    assert_eq!(listing.code, 0);
    assert_eq!(listing.stdout, b"a.txt\nb.txt\n");

    let contents = run(registry, &ws, "cat", &["/work/a.txt", "/work/b.txt"]).await?;
    assert_eq!(contents.code, 0);
    assert_eq!(contents.stdout, b"alpha\nbravo\n");
    Ok(())
}

#[tokio::test]
async fn wc_counts_lines_from_stdin() -> anyhow::Result<()> {
    let Some(registry) = COREUTILS.as_ref() else {
        return Ok(());
    };
    let (_dir, ws) = temp_workspace();
    let spec = CommandSpec {
        stdin: b"one\ntwo\nthree\n".to_vec(),
        ..CommandSpec::new("wc", ["-l"])
    };

    let out = run_command(registry, &ws, &spec).await?;
    assert_eq!(out.code, 0);
    assert_eq!(String::from_utf8(out.stdout)?.trim(), "3");
    Ok(())
}

#[tokio::test]
async fn extra_mounts_and_workspace_alias_are_preopened_and_readonly_enforced() -> anyhow::Result<()>
{
    let Some(registry) = COREUTILS.as_ref() else {
        return Ok(());
    };
    let work = tempfile::tempdir()?;
    let ro_dir = tempfile::tempdir()?;
    let rw_dir = tempfile::tempdir()?;
    std::fs::write(work.path().join("hello.txt"), "from-work\n")?;
    std::fs::write(ro_dir.path().join("book.txt"), "from-ro\n")?;
    std::fs::write(rw_dir.path().join("note.txt"), "from-rw\n")?;

    let ws = Workspace::new(work.path().to_path_buf(), WorkspaceMode::ReadWrite)
        .with_workspace_alias(true)
        .with_mount(molecule_host::workspace::ExtraMount::new(
            "/mnt/books",
            ro_dir.path().to_path_buf(),
            WorkspaceMode::ReadOnly,
        )?)
        .with_mount(molecule_host::workspace::ExtraMount::new(
            "/memory/main",
            rw_dir.path().to_path_buf(),
            WorkspaceMode::ReadWrite,
        )?);

    // /workspace alias sees the same workspace root as /work
    let alias_out = run(registry, &ws, "cat", &["/workspace/hello.txt"]).await?;
    assert_eq!(alias_out.code, 0);
    assert_eq!(alias_out.stdout, b"from-work\n");

    // RO extra mount allows reads, refuses writes
    let ro_read = run(registry, &ws, "cat", &["/mnt/books/book.txt"]).await?;
    assert_eq!(ro_read.code, 0);
    assert_eq!(ro_read.stdout, b"from-ro\n");
    let ro_write = run(registry, &ws, "touch", &["/mnt/books/blocked.txt"]).await?;
    assert_ne!(ro_write.code, 0, "write to read-only mount must fail");
    assert!(!ro_dir.path().join("blocked.txt").exists());

    // RW extra mount allows reads and writes
    let rw_read = run(registry, &ws, "cat", &["/memory/main/note.txt"]).await?;
    assert_eq!(rw_read.code, 0);
    assert_eq!(rw_read.stdout, b"from-rw\n");
    let rw_write = run(registry, &ws, "touch", &["/memory/main/created.txt"]).await?;
    assert_eq!(rw_write.code, 0);
    assert!(rw_dir.path().join("created.txt").exists());

    // /workspace cwd is accepted when alias_workspace is enabled
    let mut cwd_spec = CommandSpec::new("cat", ["hello.txt"]);
    cwd_spec.cwd = "/workspace".to_string();
    let cwd_out = run_command(registry, &ws, &cwd_spec).await?;
    assert_eq!(cwd_out.code, 0);
    assert_eq!(cwd_out.stdout, b"from-work\n");
    Ok(())
}
