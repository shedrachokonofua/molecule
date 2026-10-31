use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn check_no_secrets_and_no_tokens(val: &serde_yaml::Value) {
    match val {
        serde_yaml::Value::Mapping(map) => {
            for (k, v) in map {
                if let serde_yaml::Value::String(s) = k {
                    assert_ne!(s, "secrets", "found 'secrets' key in yaml mapping");
                    assert!(
                        !s.contains("CI_JOB_TOKEN"),
                        "found CI_JOB_TOKEN in key: {}",
                        s
                    );
                }
                check_no_secrets_and_no_tokens(v);
            }
        }
        serde_yaml::Value::Sequence(seq) => {
            for item in seq {
                check_no_secrets_and_no_tokens(item);
            }
        }
        serde_yaml::Value::String(s) => {
            assert!(
                !s.contains("CI_JOB_TOKEN"),
                "found CI_JOB_TOKEN in string: {}",
                s
            );
        }
        _ => {}
    }
}

fn parse_env_file(path: &Path) -> HashMap<String, String> {
    let content = fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("failed to read {}: {}", path.display(), e));
    let mut map = HashMap::new();
    for line in content.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = line.split_once('=') {
            map.insert(k.trim().to_string(), v.trim().to_string());
        }
    }
    map
}

fn verify_pins_file(path: &Path) -> HashMap<String, String> {
    let pins = parse_env_file(path);
    for k in pins.keys() {
        if let Some(prefix) = k.strip_suffix("_URL") {
            let sha_key = format!("{}_SHA256", prefix);
            let sha_val = pins
                .get(&sha_key)
                .unwrap_or_else(|| panic!("missing {} in {}", sha_key, path.display()));
            assert_eq!(
                sha_val.len(),
                64,
                "expected 64 hex digits for {}, got {}",
                sha_key,
                sha_val
            );
            assert!(
                sha_val.chars().all(|c| c.is_ascii_hexdigit()),
                "{} is not hex digits: {}",
                sha_key,
                sha_val
            );
        }
    }
    pins
}

#[test]
fn test_spine() {
    let root = repo_root();

    // 1. .gitlab-ci.yml
    let gitlab_ci_path = root.join(".gitlab-ci.yml");
    let gitlab_ci_content = fs::read_to_string(&gitlab_ci_path).expect("missing .gitlab-ci.yml");

    // Must not contain CI_JOB_TOKEN or protected-variable references
    assert!(
        !gitlab_ci_content.contains("CI_JOB_TOKEN"),
        ".gitlab-ci.yml must not reference CI_JOB_TOKEN"
    );

    let gitlab_ci_val: serde_yaml::Value =
        serde_yaml::from_str(&gitlab_ci_content).expect("failed to parse .gitlab-ci.yml");

    check_no_secrets_and_no_tokens(&gitlab_ci_val);

    let gitlab_map = gitlab_ci_val
        .as_mapping()
        .expect(".gitlab-ci.yml must be a YAML mapping");

    // Check image
    let image_val = gitlab_map
        .get("image")
        .expect("missing top-level 'image' in .gitlab-ci.yml")
        .as_str()
        .expect("'image' must be a string");

    let image_prefix = "rust:1.99.0-bookworm@sha256:";
    assert!(
        image_val.starts_with(image_prefix),
        "image must start with {}, got {}",
        image_prefix,
        image_val
    );
    let digest = &image_val[image_prefix.len()..];
    assert_eq!(
        digest.len(),
        64,
        "image digest must be 64 hex digits, got {}",
        digest
    );
    assert!(
        digest
            .chars()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
        "image digest must be 64 lowercase hex digits, got {}",
        digest
    );

    // Jobs fmt, clippy, test, components
    let expected_jobs = [
        ("fmt", vec!["cargo fmt --all -- --check"]),
        (
            "clippy",
            vec!["cargo clippy --workspace --all-targets -- -D warnings"],
        ),
        ("test", vec!["cargo test --workspace"]),
        (
            "components",
            vec![
                "bash tools/fetch-tool.sh wasi-sdk",
                "bash tools/fetch-tool.sh cmake",
                "scripts/build-components.sh",
                "(cd target/components && sha256sum *.wasm *.names > SHA256SUMS)",
                "MOLECULE_REQUIRE_COMPONENTS=1 cargo test --workspace",
            ],
        ),
    ];

    for (job_name, expected_scripts) in expected_jobs {
        let job_val = gitlab_map
            .get(job_name)
            .unwrap_or_else(|| panic!("missing job '{}' in .gitlab-ci.yml", job_name));
        let job_map = job_val
            .as_mapping()
            .unwrap_or_else(|| panic!("job '{}' must be a mapping", job_name));
        let script_val = job_map
            .get("script")
            .unwrap_or_else(|| panic!("missing 'script' in job '{}'", job_name));
        let scripts: Vec<&str> = script_val
            .as_sequence()
            .unwrap_or_else(|| panic!("job '{}' script must be a list", job_name))
            .iter()
            .map(|s| s.as_str().expect("script line must be string"))
            .collect();
        assert_eq!(
            scripts, expected_scripts,
            "mismatch in scripts for job '{}'",
            job_name
        );
    }

    // 2. colony.gate.yaml
    let gate_path = root.join("colony.gate.yaml");
    let gate_content = fs::read_to_string(&gate_path).expect("missing colony.gate.yaml");
    let gate_val: serde_yaml::Value =
        serde_yaml::from_str(&gate_content).expect("failed to parse colony.gate.yaml");
    let gate_map = gate_val
        .as_mapping()
        .expect("colony.gate.yaml must be a mapping");

    let timeout = gate_map
        .get("timeout_seconds")
        .expect("missing timeout_seconds in colony.gate.yaml")
        .as_u64()
        .expect("timeout_seconds must be an integer");
    assert_eq!(timeout, 3600);

    let gate_commands: Vec<&str> = gate_map
        .get("commands")
        .expect("missing commands in colony.gate.yaml")
        .as_sequence()
        .expect("commands must be a sequence")
        .iter()
        .map(|c| c.as_str().expect("command must be a string"))
        .collect();

    let expected_gate_commands = vec![
        "cargo fmt --all -- --check",
        "cargo clippy --workspace --all-targets -- -D warnings",
        "cargo test --workspace",
    ];
    assert_eq!(gate_commands, expected_gate_commands);

    // 3. rust-toolchain.toml
    let toolchain_path = root.join("rust-toolchain.toml");
    let toolchain_content =
        fs::read_to_string(&toolchain_path).expect("missing rust-toolchain.toml");
    let toolchain_toml: toml::Value =
        toml::from_str(&toolchain_content).expect("failed to parse rust-toolchain.toml");
    let toolchain_table = toolchain_toml
        .get("toolchain")
        .expect("missing [toolchain] in rust-toolchain.toml");

    let channel = toolchain_table
        .get("channel")
        .expect("missing channel in rust-toolchain.toml")
        .as_str()
        .expect("channel must be string");
    assert_eq!(channel, "1.99.0");

    let targets: Vec<&str> = toolchain_table
        .get("targets")
        .expect("missing targets in rust-toolchain.toml")
        .as_array()
        .expect("targets must be array")
        .iter()
        .map(|t| t.as_str().expect("target must be string"))
        .collect();
    assert!(
        targets.contains(&"wasm32-wasip2"),
        "targets must contain wasm32-wasip2"
    );
    assert!(
        targets.contains(&"wasm32-wasip1"),
        "targets must contain wasm32-wasip1"
    );

    // 4. tools/pins.env and every commands/*/pins.env
    let tools_pins_path = root.join("tools/pins.env");
    let tools_pins = verify_pins_file(&tools_pins_path);

    let commands_dir = root.join("commands");
    if let Ok(entries) = fs::read_dir(&commands_dir) {
        for entry in entries.flatten() {
            let cmd_pins = entry.path().join("pins.env");
            if cmd_pins.is_file() {
                verify_pins_file(&cmd_pins);
            }
        }
    }

    // 5. The root Cargo.toml pins wasmtime, wasmtime-wasi and wasmtime-wasi-io to `=48.0.3`
    let root_cargo_path = root.join("Cargo.toml");
    let root_cargo_content = fs::read_to_string(&root_cargo_path).expect("missing root Cargo.toml");
    let root_cargo_toml: toml::Value =
        toml::from_str(&root_cargo_content).expect("failed to parse root Cargo.toml");

    let ws_deps = root_cargo_toml
        .get("workspace")
        .and_then(|w| w.get("dependencies"))
        .expect("missing [workspace.dependencies] in root Cargo.toml");

    let check_dep_version = |name: &str| {
        let dep = ws_deps
            .get(name)
            .unwrap_or_else(|| panic!("missing {} in [workspace.dependencies]", name));
        let ver = match dep {
            toml::Value::String(s) => s.as_str(),
            toml::Value::Table(t) => t
                .get("version")
                .and_then(|v| v.as_str())
                .unwrap_or_else(|| panic!("missing version in {} dependency table", name)),
            other => panic!("unexpected dep shape for {}: {:?}", name, other),
        };
        assert_eq!(
            ver, "=48.0.3",
            "expected {} to be pinned to '=48.0.3', got '{}'",
            name, ver
        );
    };

    check_dep_version("wasmtime");
    check_dep_version("wasmtime-wasi");
    check_dep_version("wasmtime-wasi-io");

    // 6. If crates/molecule-wasmcloud/Cargo.toml exists, the rev of wash-runtime equals WASH_RUNTIME_REV
    let wash_runtime_rev = tools_pins
        .get("WASH_RUNTIME_REV")
        .expect("missing WASH_RUNTIME_REV in tools/pins.env");

    let wasmcloud_cargo_path = root.join("crates/molecule-wasmcloud/Cargo.toml");
    if wasmcloud_cargo_path.is_file() {
        let wasmcloud_content = fs::read_to_string(&wasmcloud_cargo_path).unwrap();
        let wasmcloud_toml: toml::Value = toml::from_str(&wasmcloud_content).unwrap();
        let wash_runtime = wasmcloud_toml
            .get("dependencies")
            .and_then(|d| d.get("wash-runtime"))
            .expect("missing wash-runtime dependency in molecule-wasmcloud");
        let rev = wash_runtime
            .get("rev")
            .and_then(|r| r.as_str())
            .expect("missing rev for wash-runtime");
        assert_eq!(rev, wash_runtime_rev);
    }
}
