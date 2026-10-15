use std::path::PathBuf;
use crate::workspace::{Workspace, WorkspaceMode};

/// Return the directory containing precompiled or stock components.
///
/// Reads `MOLECULE_COMPONENTS` (default `<workspace>/target/components`).
/// Returns `None` if the directory does not exist, and panics if
/// `MOLECULE_REQUIRE_COMPONENTS=1`.
pub fn components_dir() -> Option<PathBuf> {
    let dir = if let Ok(val) = std::env::var("MOLECULE_COMPONENTS") {
        PathBuf::from(val)
    } else {
        let manifest_dir = std::env::var("CARGO_MANIFEST_DIR").ok().map(PathBuf::from);
        manifest_dir
            .and_then(|m| {
                m.parent()
                    .and_then(|p| p.parent().map(|root| root.join("target/components")))
            })
            .unwrap_or_else(|| PathBuf::from("target/components"))
    };

    let require = std::env::var("MOLECULE_REQUIRE_COMPONENTS").as_deref() == Ok("1");

    if dir.is_dir() {
        Some(dir)
    } else if require {
        panic!(
            "MOLECULE_REQUIRE_COMPONENTS=1 but components directory {:?} does not exist",
            dir
        );
    } else {
        None
    }
}

/// Read a component binary by name from `components_dir()`.
///
/// Returns `None` if missing, or panics if `MOLECULE_REQUIRE_COMPONENTS=1`.
pub fn require_component(name: &str) -> Option<Vec<u8>> {
    let dir = components_dir()?;
    let candidate = if name.ends_with(".wasm") {
        dir.join(name)
    } else {
        let wasm_path = dir.join(format!("{name}.wasm"));
        if wasm_path.is_file() {
            wasm_path
        } else {
            dir.join(name)
        }
    };

    let require = std::env::var("MOLECULE_REQUIRE_COMPONENTS").as_deref() == Ok("1");

    if candidate.is_file() {
        match std::fs::read(&candidate) {
            Ok(bytes) => Some(bytes),
            Err(e) => {
                if require {
                    panic!("failed to read component at {:?}: {e}", candidate);
                } else {
                    None
                }
            }
        }
    } else if require {
        panic!(
            "MOLECULE_REQUIRE_COMPONENTS=1 but component {:?} not found at {:?}",
            name, candidate
        );
    } else {
        None
    }
}

/// Create a temporary directory and an associated `Workspace` in ReadWrite mode.
pub fn temp_workspace() -> (tempfile::TempDir, Workspace) {
    let temp_dir = tempfile::tempdir().expect("failed to create temporary directory");
    let ws = Workspace::new(temp_dir.path().to_path_buf(), WorkspaceMode::ReadWrite);
    (temp_dir, ws)
}
