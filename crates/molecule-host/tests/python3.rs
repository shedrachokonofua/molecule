use molecule_host::process::{CommandSpec, run_command};
use molecule_host::registry::Registry;
use molecule_host::testing::{require_component, temp_workspace};
use wasmtime::component::Component;
use wasmtime::{Config, Engine};

fn python3_registry(wasm: &[u8]) -> (tempfile::TempDir, Registry) {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(dir.path().join("python3.wasm"), wasm).expect("write python3.wasm");
    let registry = Registry::load(dir.path()).expect("load registry");
    (dir, registry)
}

fn python3_component_bytes() -> Option<Vec<u8>> {
    require_component("python3")
}

fn command(args: &[&str]) -> CommandSpec {
    CommandSpec {
        name: "python3".to_string(),
        args: args.iter().map(|s| s.to_string()).collect(),
        env: Vec::new(),
        cwd: "/work".to_string(),
        stdin: Vec::new(),
    }
}

#[test]
fn python3_component_imports_no_sockets_or_http() {
    let Some(wasm) = python3_component_bytes() else {
        return;
    };
    let mut config = Config::new();
    config.wasm_component_model(true);
    let engine = Engine::new(&config).expect("engine");
    let component = Component::from_binary(&engine, &wasm).expect("component");

    let offending: Vec<String> = component
        .component_type()
        .imports(&engine)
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
    let Some(wasm) = python3_component_bytes() else {
        return Ok(());
    };
    let (_reg_dir, registry) = python3_registry(&wasm);
    let (_ws_dir, workspace) = temp_workspace();

    let out = run_command(&registry, &workspace, &command(&["-c", "print('ready')"])).await?;

    assert_eq!(out.code, 0, "stderr: {}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(out.stdout, b"ready\n");
    Ok(())
}

#[tokio::test]
async fn python3_runs_zlib_json_and_workspace_file_io() -> anyhow::Result<()> {
    let Some(wasm) = python3_component_bytes() else {
        return Ok(());
    };
    let (_reg_dir, registry) = python3_registry(&wasm);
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
    let out = run_command(&registry, &workspace, &command(&["-c", script])).await?;

    assert_eq!(out.code, 0, "stderr: {}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(out.stdout, b"True\n");
    Ok(())
}

#[tokio::test]
async fn python3_runs_script_from_stdin() -> anyhow::Result<()> {
    let Some(wasm) = python3_component_bytes() else {
        return Ok(());
    };
    let (_reg_dir, registry) = python3_registry(&wasm);
    let (_ws_dir, workspace) = temp_workspace();

    let mut spec = command(&[]);
    spec.stdin = b"print(sum(range(5)))\n".to_vec();
    let out = run_command(&registry, &workspace, &spec).await?;

    assert_eq!(out.code, 0, "stderr: {}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(out.stdout, b"10\n");
    Ok(())
}
