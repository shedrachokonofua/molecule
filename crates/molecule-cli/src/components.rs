//! Where `molecule run` finds its components, and `molecule components
//! update`, which installs the ones molecule's CI built on `main`.

use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

/// The agent component a components directory must hold.
pub const AGENT: &str = "molecule-agent.wasm";

/// Where `components update` downloads from by default: the latest GitHub
/// Release asset bundle for Molecule. `{file}` stands for each file's name;
/// a source without it gets `/<file>` appended.
pub const DEFAULT_SOURCE: &str =
    "https://github.com/shedrachokonofua/molecule/releases/latest/download/{file}";

/// The checksum list the CI job publishes next to the components, in
/// `sha256sum` format: it names every file to install.
pub const MANIFEST: &str = "SHA256SUMS";

/// Environment variable naming a components directory.
pub const ENV: &str = "MOLECULE_COMPONENTS";

/// The components directory: `--components`, then `$MOLECULE_COMPONENTS`, then
/// the config file's `components`, then `$XDG_DATA_HOME/molecule/components`,
/// where `components update` installs by default. `molecule run` and
/// `components update` use the same order, so an update lands where runs look.
pub fn dir(flag: Option<&Path>, config: Option<&Path>) -> anyhow::Result<PathBuf> {
    let env = std::env::var_os(ENV)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from);
    flag.map(Path::to_path_buf)
        .or(env)
        .or_else(|| config.map(Path::to_path_buf))
        .or_else(crate::paths::components_dir)
        .ok_or_else(|| anyhow::anyhow!("no home directory: pass --components"))
}

/// The components directory for a run in `workspace` (see [`dir`]), which
/// must hold the agent.
///
/// A directory inside the workspace is refused: the agent can write there, so
/// it could replace the components a later run executes.
pub fn resolve(
    flag: Option<&Path>,
    config: Option<&Path>,
    workspace: &Path,
) -> anyhow::Result<PathBuf> {
    let dir = dir(flag, config)?;
    let agent = dir.join(AGENT);
    if !agent.is_file() {
        anyhow::bail!(
            "agent component {} not found; run `molecule components update` or pass --components",
            agent.display()
        );
    }
    let (canonical, workspace) = (dir.canonicalize()?, workspace.canonicalize()?);
    if canonical.starts_with(&workspace) {
        anyhow::bail!(
            "components directory {} is inside the workspace {}, where the agent could change it; \
             install components elsewhere (`molecule components update`) or run in another workspace",
            dir.display(),
            workspace.display()
        );
    }
    Ok(dir)
}

/// What `update` installed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Installed {
    pub dir: PathBuf,
    pub files: Vec<String>,
    /// Files whose content differs from what was installed before.
    pub changed: Vec<String>,
}

/// Downloads every file the manifest at `source` names, checks each against
/// its SHA-256, and only then replaces `dir` with them. A failed download or
/// checksum leaves `dir` untouched.
pub async fn update(
    client: &reqwest::Client,
    source: &str,
    dir: &Path,
) -> anyhow::Result<Installed> {
    let manifest = fetch(client, &file_url(source, MANIFEST)).await?;
    let manifest = String::from_utf8(manifest.to_vec())
        .map_err(|_| anyhow::anyhow!("{MANIFEST} is not UTF-8"))?;
    let entries = parse_manifest(&manifest)?;
    anyhow::ensure!(
        entries.iter().any(|(_, name)| name == AGENT),
        "{MANIFEST} at {source} does not list {AGENT}"
    );

    let parent = dir
        .parent()
        .ok_or_else(|| anyhow::anyhow!("components directory {} has no parent", dir.display()))?;
    std::fs::create_dir_all(parent)?;
    let staging = tempfile::Builder::new()
        .prefix(".components-")
        .tempdir_in(parent)?;
    let mut changed = Vec::new();
    let total = entries.len();
    for (idx, (digest, name)) in entries.iter().enumerate() {
        let existing = std::fs::read(dir.join(name)).ok();
        if let Some(prev) = existing.as_deref()
            && hex(&Sha256::digest(prev)) == *digest
        {
            std::fs::write(staging.path().join(name), prev)?;
            continue;
        }
        eprintln!("downloading {name} ({}/{total})...", idx + 1);
        let bytes = fetch(client, &file_url(source, name)).await?;
        let actual = hex(&Sha256::digest(&bytes));
        anyhow::ensure!(
            &actual == digest,
            "{name}: SHA-256 {actual} does not match {MANIFEST} ({digest})"
        );
        if existing.as_deref() != Some(&bytes[..]) {
            changed.push(name.clone());
        }
        std::fs::write(staging.path().join(name), &bytes)?;
    }

    // Swap the verified set in: the old directory moves aside first, so a
    // failure here leaves one complete set in place.
    let staged = staging.keep();
    let old = parent.join(format!(".components-old-{}", std::process::id()));
    if dir.exists() {
        std::fs::rename(dir, &old)?;
    }
    if let Err(e) = std::fs::rename(&staged, dir) {
        if old.exists() {
            let _ = std::fs::rename(&old, dir);
        }
        return Err(e.into());
    }
    if old.exists() {
        std::fs::remove_dir_all(&old)?;
    }
    Ok(Installed {
        dir: dir.to_path_buf(),
        files: entries.into_iter().map(|(_, name)| name).collect(),
        changed,
    })
}

/// The URL of `file` under `source`: `{file}` replaced, or `/<file>` appended.
fn file_url(source: &str, file: &str) -> String {
    if source.contains("{file}") {
        source.replace("{file}", file)
    } else {
        format!("{}/{file}", source.trim_end_matches('/'))
    }
}

async fn fetch(client: &reqwest::Client, url: &str) -> anyhow::Result<bytes::Bytes> {
    let response = client
        .get(url)
        .send()
        .await
        .map_err(|e| anyhow::anyhow!("GET {url}: {e}"))?;
    let status = response.status();
    anyhow::ensure!(status.is_success(), "GET {url}: {status}");
    Ok(response.bytes().await?)
}

/// `sha256sum` lines: a 64-digit hex digest, whitespace (and `*` in binary
/// mode), a plain file name. Names that could leave the directory, and
/// anything but `.wasm` and `.names` files, are refused.
fn parse_manifest(text: &str) -> anyhow::Result<Vec<(String, String)>> {
    let mut entries = Vec::new();
    for line in text.lines().filter(|line| !line.trim().is_empty()) {
        let (digest, name) = line
            .split_once(char::is_whitespace)
            .ok_or_else(|| anyhow::anyhow!("{MANIFEST}: malformed line `{line}`"))?;
        let name = name.trim_start().trim_start_matches('*');
        anyhow::ensure!(
            digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_hexdigit()),
            "{MANIFEST}: bad digest in `{line}`"
        );
        anyhow::ensure!(
            !name.is_empty()
                && !name.starts_with('.')
                && name
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
                && (name.ends_with(".wasm") || name.ends_with(".names")),
            "{MANIFEST}: refusing file name `{name}`"
        );
        entries.push((digest.to_ascii_lowercase(), name.to_string()));
    }
    anyhow::ensure!(!entries.is_empty(), "{MANIFEST} lists no files");
    Ok(entries)
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const DIGEST: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    #[test]
    fn test_manifest_lines_parse_in_text_and_binary_mode() {
        let entries = parse_manifest(&format!(
            "{DIGEST}  molecule-agent.wasm\n{DIGEST} *jq.names\n"
        ))
        .unwrap();
        assert_eq!(entries[0].1, "molecule-agent.wasm");
        assert_eq!(entries[1].1, "jq.names");
    }

    #[test]
    fn test_manifest_names_that_escape_or_are_not_components_are_refused() {
        for name in [
            "../evil.wasm",
            "a/b.wasm",
            ".hidden.wasm",
            "run.sh",
            "x.cwasm",
        ] {
            let err = parse_manifest(&format!("{DIGEST}  {name}\n")).unwrap_err();
            assert!(format!("{err:#}").contains("refusing"), "{name}: {err:#}");
        }
    }

    #[test]
    fn test_a_short_digest_is_refused() {
        assert!(parse_manifest("abcd  molecule-agent.wasm\n").is_err());
    }

    fn components_with_agent(dir: &Path) {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join(AGENT), b"agent").unwrap();
    }

    #[test]
    fn test_the_flag_wins_and_a_directory_inside_the_workspace_is_refused() {
        let outside = tempfile::tempdir().unwrap();
        let workspace = tempfile::tempdir().unwrap();
        components_with_agent(outside.path());
        let inside = workspace.path().join("target/components");
        components_with_agent(&inside);

        let chosen = resolve(Some(outside.path()), Some(&inside), workspace.path()).unwrap();
        assert_eq!(chosen, outside.path());

        let err = resolve(Some(&inside), None, workspace.path()).unwrap_err();
        assert!(
            format!("{err:#}").contains("inside the workspace"),
            "{err:#}"
        );
    }

    #[test]
    fn test_a_directory_without_the_agent_points_at_update() {
        let empty = tempfile::tempdir().unwrap();
        let workspace = tempfile::tempdir().unwrap();
        let err = resolve(Some(empty.path()), None, workspace.path()).unwrap_err();
        assert!(
            format!("{err:#}").contains("molecule components update"),
            "{err:#}"
        );
    }
}
