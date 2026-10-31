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
async fn python3_rejects_unsupported_flags_with_usage_code() -> anyhow::Result<()> {
    let Some(registry) = PYTHON3.as_ref() else {
        return Ok(());
    };
    let (_ws_dir, workspace) = temp_workspace();

    for args in [&["-i", "-c", "print(1)"][..], &["-m"][..]] {
        let out = run_command(registry, &workspace, &python3(args)).await?;

        assert_eq!(out.code, 2, "`python3 {args:?}` must fail as a usage error");
        assert!(out.stdout.is_empty(), "`python3 {args:?}` wrote stdout");
    }

    let out = run_command(registry, &workspace, &python3(&["-m", "no_such_module"])).await?;
    assert_eq!(out.code, 1);
    assert!(out.stdout.is_empty());
    assert!(String::from_utf8_lossy(&out.stderr).contains("No module named no_such_module"));
    Ok(())
}

#[tokio::test]
async fn python3_reports_its_version() -> anyhow::Result<()> {
    let Some(registry) = PYTHON3.as_ref() else {
        return Ok(());
    };
    let (_ws_dir, workspace) = temp_workspace();

    for flag in ["-V", "--version"] {
        let out = run_command(registry, &workspace, &python3(&[flag])).await?;

        assert_eq!(out.code, 0);
        assert!(
            String::from_utf8_lossy(&out.stdout).starts_with("Python 3."),
            "`python3 {flag}` printed {:?}",
            String::from_utf8_lossy(&out.stdout)
        );
    }
    Ok(())
}

#[tokio::test]
async fn python3_runs_relative_paths_and_imports_from_the_command_cwd() -> anyhow::Result<()> {
    let Some(registry) = PYTHON3.as_ref() else {
        return Ok(());
    };
    let (ws_dir, workspace) = temp_workspace();
    let project = ws_dir.path().join("proj");
    std::fs::create_dir(&project)?;
    std::fs::write(project.join("helper.py"), "VALUE = 'sibling'\n")?;
    std::fs::write(
        project.join("main.py"),
        "import os, helper\nprint(os.getcwd(), helper.VALUE, open('helper.py').read().strip())\n",
    )?;

    let mut script = python3(&["main.py"]);
    script.cwd = "/work/proj".to_string();
    let out = run_command(registry, &workspace, &script).await?;
    assert_eq!(
        out.code,
        0,
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(out.stdout, b"/work/proj sibling VALUE = 'sibling'\n");

    // `-c` imports from the cwd, as CPython puts '' first on sys.path.
    let mut inline = python3(&["-c", "import helper; print(helper.VALUE)"]);
    inline.cwd = "/work/proj".to_string();
    let out = run_command(registry, &workspace, &inline).await?;
    assert_eq!(
        out.code,
        0,
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(out.stdout, b"sibling\n");
    Ok(())
}

#[tokio::test]
async fn python3_dash_m_runs_stdlib_entry_points() -> anyhow::Result<()> {
    let Some(registry) = PYTHON3.as_ref() else {
        return Ok(());
    };
    let (ws_dir, workspace) = temp_workspace();

    let out = run_command(
        registry,
        &workspace,
        &python3(&["-m", "calendar", "2026", "2"]),
    )
    .await?;
    assert_eq!(
        out.code,
        0,
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        String::from_utf8_lossy(&out.stdout).contains("February 2026"),
        "stdout: {}",
        String::from_utf8_lossy(&out.stdout)
    );

    // `-m unittest` discovers the tests in the cwd and fails when one does.
    std::fs::write(
        ws_dir.path().join("test_sample.py"),
        "import unittest\n\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertEqual(1, 1)\n\n    def test_bad(self):\n        self.assertEqual(1, 2)\n",
    )?;
    let out = run_command(registry, &workspace, &python3(&["-m", "unittest", "-v"])).await?;
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.code, 1, "stderr: {stderr}");
    assert!(stderr.contains("Ran 2 tests"), "stderr: {stderr}");
    assert!(stderr.contains("FAILED (failures=1)"), "stderr: {stderr}");
    Ok(())
}

#[tokio::test]
async fn python3_dash_m_prefers_a_module_in_the_cwd() -> anyhow::Result<()> {
    let Some(registry) = PYTHON3.as_ref() else {
        return Ok(());
    };
    let (ws_dir, workspace) = temp_workspace();
    let package = ws_dir.path().join("tool");
    std::fs::create_dir(&package)?;
    std::fs::write(package.join("__init__.py"), "")?;
    std::fs::write(
        package.join("__main__.py"),
        "import sys\nprint('tool', sys.argv[1:])\n",
    )?;

    let out = run_command(registry, &workspace, &python3(&["-m", "tool", "x"])).await?;

    assert_eq!(
        out.code,
        0,
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(out.stdout, b"tool ['x']\n");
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
