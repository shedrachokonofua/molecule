use std::fs;
use std::path::{Component, Path, PathBuf};
use wasmtime_wasi::WasiCtxBuilder;
use wasmtime_wasi::filesystem::FsPerms;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkspaceMode {
    ReadWrite,
    ReadOnly,
}

#[derive(Debug, Clone)]
pub struct Workspace {
    root: PathBuf,
    mode: WorkspaceMode,
    skills_dir: Option<PathBuf>,
}

impl Workspace {
    pub fn new(root: PathBuf, mode: WorkspaceMode) -> Self {
        Self {
            root,
            mode,
            skills_dir: None,
        }
    }

    pub fn with_skills_dir(mut self, skills_dir: Option<PathBuf>) -> Self {
        self.skills_dir = skills_dir;
        self
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn mode(&self) -> WorkspaceMode {
        self.mode
    }

    pub fn skills_dir(&self) -> Option<&Path> {
        self.skills_dir.as_deref()
    }

    /// Returns a new `Workspace` rooted at `rel` subpath.
    /// Canonicalises and rejects `..`, absolute paths and symlinks leading outside the root.
    pub fn subdir(&self, rel: &str) -> anyhow::Result<Workspace> {
        let rel_path = Path::new(rel);

        // Reject absolute paths
        if rel_path.is_absolute() {
            anyhow::bail!("workspace subdir path must be relative: {}", rel);
        }

        // Reject paths containing `..` components
        for c in rel_path.components() {
            match c {
                Component::ParentDir => {
                    anyhow::bail!("workspace subdir path cannot contain '..': {}", rel);
                }
                Component::RootDir | Component::Prefix(_) => {
                    anyhow::bail!(
                        "workspace subdir path cannot contain root or prefix: {}",
                        rel
                    );
                }
                _ => {}
            }
        }

        // Canonicalise canonical root
        let canonical_root = self
            .root
            .canonicalize()
            .unwrap_or_else(|_| self.root.clone());
        let candidate = canonical_root.join(rel_path);

        // Ensure candidate exists or parent exists, canonicalise if possible
        let canonical_candidate = if candidate.exists() {
            candidate.canonicalize()?
        } else {
            // For a path that doesn't exist yet, check the nearest existing parent
            let mut existing = candidate.clone();
            while !existing.exists() {
                if let Some(parent) = existing.parent() {
                    existing = parent.to_path_buf();
                } else {
                    break;
                }
            }
            let canonical_parent = existing.canonicalize()?;
            if !canonical_parent.starts_with(&canonical_root) {
                anyhow::bail!(
                    "workspace subdir {} escapes workspace root {}",
                    rel,
                    canonical_root.display()
                );
            }
            candidate
        };

        // Reject symlinks leading outside canonical_root
        if !canonical_candidate.starts_with(&canonical_root) {
            anyhow::bail!(
                "workspace subdir {} escapes workspace root {}",
                rel,
                canonical_root.display()
            );
        }

        Ok(Workspace {
            root: canonical_candidate,
            mode: self.mode,
            skills_dir: self.skills_dir.clone(),
        })
    }

    /// Preopen directories into WasiCtxBuilder.
    /// Only the root is preopened, as /work; ReadOnly gets read-only perms.
    /// An optional skills dir is preopened read-only as /skills.
    pub fn apply_to_wasi(&self, builder: &mut WasiCtxBuilder) -> anyhow::Result<()> {
        let perms = match self.mode {
            WorkspaceMode::ReadWrite => FsPerms::ReadWrite,
            WorkspaceMode::ReadOnly => FsPerms::ReadOnly,
        };

        // Ensure root directory exists on host
        if !self.root.exists() {
            fs::create_dir_all(&self.root)?;
        }

        builder.preopened_dir(&self.root, "/work", perms)?;

        if let Some(skills) = &self.skills_dir
            && skills.exists()
        {
            builder.preopened_dir(skills, "/skills", FsPerms::ReadOnly)?;
        }

        Ok(())
    }
}
