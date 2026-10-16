use molecule_host::process::{CommandSpec, run_command};
use molecule_host::registry::Registry;
use molecule_host::testing::{components_dir, require_component, temp_workspace};

/// Loads the command registry if `component` is present, or returns None when absent so the test skips.
fn load_registry(component: &str) -> anyhow::Result<Option<Registry>> {
    if require_component(component).is_none() {
        return Ok(None);
    }
    let dir = components_dir().expect("components directory exists when component is present");
    Ok(Some(Registry::load(&dir)?))
}

#[tokio::test]
async fn test_rg_searches_files_in_work() -> anyhow::Result<()> {
    let Some(registry) = load_registry("rg")? else {
        return Ok(());
    };
    let (_temp, workspace) = temp_workspace();
    std::fs::write(
        workspace.root().join("notes.txt"),
        "alpha\nneedle here\nomega\n",
    )?;

    let spec = CommandSpec {
        name: "rg".into(),
        args: vec!["-n".into(), "needle".into(), "/work".into()],
        env: Vec::new(),
        cwd: "/work".into(),
        stdin: Vec::new(),
    };
    let out = run_command(&registry, &workspace, &spec).await?;

    assert_eq!(
        out.code,
        0,
        "rg failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&out.stdout),
        "/work/notes.txt:2:needle here\n"
    );
    Ok(())
}

#[tokio::test]
async fn test_jq_selects_field_from_stdin() -> anyhow::Result<()> {
    let Some(registry) = load_registry("jq")? else {
        return Ok(());
    };
    let (_temp, workspace) = temp_workspace();

    let spec = CommandSpec {
        name: "jq".into(),
        args: vec![".a".into()],
        env: Vec::new(),
        cwd: "/work".into(),
        stdin: br#"{"a":1,"b":2}"#.to_vec(),
    };
    let out = run_command(&registry, &workspace, &spec).await?;

    assert_eq!(
        out.code,
        0,
        "jq failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout), "1\n");
    Ok(())
}

#[tokio::test]
async fn test_jaq_alias_resolves_and_runs() -> anyhow::Result<()> {
    let Some(registry) = load_registry("jq")? else {
        return Ok(());
    };
    assert!(
        registry.get("jaq").is_some(),
        "jaq alias must be registered from jq.names"
    );

    let (_temp, workspace) = temp_workspace();

    let spec = CommandSpec {
        name: "jaq".into(),
        args: vec![".b".into()],
        env: Vec::new(),
        cwd: "/work".into(),
        stdin: br#"{"a":1,"b":2}"#.to_vec(),
    };
    let out = run_command(&registry, &workspace, &spec).await?;

    assert_eq!(
        out.code,
        0,
        "jaq failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout), "2\n");
    Ok(())
}
