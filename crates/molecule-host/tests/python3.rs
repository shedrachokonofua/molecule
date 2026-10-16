use molecule_host::process::{CommandSpec, run_command};
use molecule_host::registry::Registry;
use molecule_host::testing::{components_dir, require_component, temp_workspace};
use std::sync::LazyLock;

/// Shared across tests: precompiling the 40 MB CPython component dominates a single
/// test, so the registry is loaded once per test binary from the components directory.
static PYTHON3: LazyLock<Option<Registry>> = LazyLock::new(|| {
    let dir = components_dir()?;
    require_component("python3")?;
    Some(Registry::load(&dir).expect("load registry"))
});

fn python3(args: &[&str]) -> CommandSpec {
    CommandSpec::new("python3", args.iter().copied())
}

#[test]
fn python3_component_imports_no_sockets_or_http() {
    let Some(registry) = PYTHON3.as_ref() else {
        return;
    };
    let component = registry.get("python3").expect("python3 is registered");

    let offending: Vec<String> = component
        .component_type()
        .imports(registry.engine())
        .map(|(name, _)| name.to_string())
        .filter(|name| name.starts_with("wasi:sockets") || name.starts_with("wasi:http"))
        .collect();
    assert!(
        offending.is_empty(),
        "python3 must not import sockets or http, found {offending:?}"
    );
}

#[tokio::test]
async fn python3_component_instantiates_under_host() -> anyhow::Result<()> {
    let Some(registry) = PYTHON3.as_ref() else {
        return Ok(());
    };
    let (_ws_dir, workspace) = temp_workspace();

    let out = run_command(registry, &workspace, &python3(&["-c", "print('ready')"])).await?;

    assert_eq!(
        out.code,
        0,
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(out.stdout, b"ready\n");
    Ok(())
}

#[tokio::test]
async fn python3_runs_zlib_json_and_workspace_file_io() -> anyhow::Result<()> {
    let Some(registry) = PYTHON3.as_ref() else {
        return Ok(());
    };
    let (_ws_dir, workspace) = temp_workspace();

    let script = r#"
import json, zlib
data = b"molecule " * 64
packed = zlib.compress(data)
assert zlib.decompress(packed) == data
with open("/work/note.txt", "w") as f:
    f.write(json.dumps({"ok": True, "size": len(packed) < len(data)}))
with open("/work/note.txt") as f:
    print(json.loads(f.read())["ok"])
"#;
    let out = run_command(registry, &workspace, &python3(&["-c", script])).await?;

    assert_eq!(
        out.code,
        0,
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(out.stdout, b"True\n");
    Ok(())
}

#[tokio::test]
async fn python3_propagates_system_exit_code() -> anyhow::Result<()> {
    let Some(registry) = PYTHON3.as_ref() else {
        return Ok(());
    };
    let (_ws_dir, workspace) = temp_workspace();

    let out = run_command(
        registry,
        &workspace,
        &python3(&["-c", "import sys; sys.exit(7)"]),
    )
    .await?;

    assert_eq!(out.code, 7);
    Ok(())
}

#[tokio::test]
async fn python3_maps_string_system_exit_to_stderr_and_code_one() -> anyhow::Result<()> {
    let Some(registry) = PYTHON3.as_ref() else {
        return Ok(());
    };
    let (_ws_dir, workspace) = temp_workspace();

    let out = run_command(
        registry,
        &workspace,
        &python3(&["-c", "import sys; sys.exit('boom')"]),
    )
    .await?;

    assert_eq!(out.code, 1);
    assert_eq!(String::from_utf8_lossy(&out.stderr), "boom\n");
    Ok(())
}

#[tokio::test]
async fn python3_dash_c_without_code_fails() -> anyhow::Result<()> {
    let Some(registry) = PYTHON3.as_ref() else {
        return Ok(());
    };
    let (_ws_dir, workspace) = temp_workspace();

    let out = run_command(registry, &workspace, &python3(&["-c"])).await?;

    assert_ne!(out.code, 0);
    assert!(out.stdout.is_empty());
    Ok(())
}

#[tokio::test]
async fn python3_rejects_unsupported_flags_with_nonzero_code() -> anyhow::Result<()> {
    let Some(registry) = PYTHON3.as_ref() else {
        return Ok(());
    };
    let (_ws_dir, workspace) = temp_workspace();

    for flag in ["-m", "--"] {
        let out = run_command(registry, &workspace, &python3(&[flag, "json.tool"])).await?;

        assert_ne!(out.code, 0, "`python3 {flag}` must not succeed silently");
        assert!(out.stdout.is_empty(), "`python3 {flag}` wrote stdout");
    }
    Ok(())
}

#[tokio::test]
async fn python3_runs_script_path_from_workspace() -> anyhow::Result<()> {
    let Some(registry) = PYTHON3.as_ref() else {
        return Ok(());
    };
    let (ws_dir, workspace) = temp_workspace();
    std::fs::write(
        ws_dir.path().join("hello.py"),
        "import sys\nprint('script', sys.argv[1:])\nsys.exit(3)\n",
    )?;

    let out = run_command(registry, &workspace, &python3(&["/work/hello.py", "alpha"])).await?;

    assert_eq!(out.code, 3);
    assert_eq!(out.stdout, b"script ['alpha']\n");
    Ok(())
}

#[tokio::test]
async fn python3_runs_script_from_stdin() -> anyhow::Result<()> {
    let Some(registry) = PYTHON3.as_ref() else {
        return Ok(());
    };
    let (_ws_dir, workspace) = temp_workspace();

    let mut spec = python3(&[]);
    spec.stdin = b"print(sum(range(5)))\n".to_vec();
    let out = run_command(registry, &workspace, &spec).await?;

    assert_eq!(
        out.code,
        0,
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(out.stdout, b"10\n");
    Ok(())
}
