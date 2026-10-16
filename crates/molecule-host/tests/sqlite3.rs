use molecule_host::process::{CommandSpec, run_command};
use molecule_host::registry::Registry;
use molecule_host::testing::{components_dir, require_component, temp_workspace};

#[tokio::test]
async fn sqlite3_creates_database_and_runs_sql_from_stdin() -> anyhow::Result<()> {
    if require_component("sqlite3").is_none() {
        eprintln!("skipping: sqlite3 component not built; run commands/sqlite3/build.sh");
        return Ok(());
    }
    let dir = components_dir().expect("components dir exists once sqlite3 is found");
    let registry = Registry::load(&dir)?;
    let (workspace_dir, workspace) = temp_workspace();

    let spec = CommandSpec {
        name: "sqlite3".to_string(),
        args: vec!["/work/test.db".to_string()],
        env: Vec::new(),
        cwd: "/work".to_string(),
        stdin: b"CREATE TABLE notes(id INTEGER PRIMARY KEY, body TEXT);\n\
                 INSERT INTO notes(body) VALUES ('first'), ('second');\n\
                 SELECT id, body FROM notes ORDER BY id;\n"
            .to_vec(),
    };

    let out = run_command(&registry, &workspace, &spec).await?;

    assert_eq!(
        out.code,
        0,
        "sqlite3 failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout), "1|first\n2|second\n");
    assert!(
        workspace_dir.path().join("test.db").is_file(),
        "database file must be created in /work"
    );
    Ok(())
}
