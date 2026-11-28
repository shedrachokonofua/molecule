use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use wasmtime_wasi::WasiCtxBuilder;
use wasmtime_wasi::filesystem::FsPerms;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkspaceMode {
    ReadWrite,
    ReadOnly,
}

/// An additional host directory preopened into the guest outside `/work`
/// (for example `/memory/main` or `/mnt/annas`).
#[derive(Debug, Clone)]
pub struct ExtraMount {
    guest_path: String,
    host_path: PathBuf,
    mode: WorkspaceMode,
    dir: Arc<std::io::Result<fs::File>>,
}

impl ExtraMount {
    /// Open `host_path` and hold its descriptor for race-free preopening at
    /// `guest_path` (e.g. `/memory/main`, `/mnt/annas`).
    pub fn new(
        guest_path: impl Into<String>,
        host_path: PathBuf,
        mode: WorkspaceMode,
    ) -> anyhow::Result<Self> {
        let guest_path = normalize_mount_guest_path(&guest_path.into())?;
        let dir_res = if !host_path.exists() && mode == WorkspaceMode::ReadWrite {
            match fs::create_dir_all(&host_path) {
                Ok(()) => fs::File::open(&host_path),
                Err(e) => Err(e),
            }
        } else {
            fs::File::open(&host_path)
        };
        let canonical = host_path
            .canonicalize()
            .unwrap_or_else(|_| host_path.clone());
        Ok(Self {
            guest_path,
            host_path: canonical,
            mode,
            dir: Arc::new(dir_res),
        })
    }

    pub fn guest_path(&self) -> &str {
        &self.guest_path
    }

    pub fn host_path(&self) -> &Path {
        &self.host_path
    }

    pub fn mode(&self) -> WorkspaceMode {
        self.mode
    }

    fn downgraded_to_read_only(&self) -> Self {
        Self {
            guest_path: self.guest_path.clone(),
            host_path: self.host_path.clone(),
            mode: WorkspaceMode::ReadOnly,
            dir: self.dir.clone(),
        }
    }
}

fn normalize_mount_guest_path(raw: &str) -> anyhow::Result<String> {
    let trimmed = raw.trim_end_matches('/');
    anyhow::ensure!(
        trimmed.starts_with('/') && trimmed.len() > 1,
        "mount guest path must be an absolute non-root path: `{raw}`"
    );
    let path = Path::new(trimmed);
    for c in path.components() {
        match c {
            Component::ParentDir | Component::CurDir => {
                anyhow::bail!("mount guest path cannot contain `.` or `..`: `{raw}`");
            }
            _ => {}
        }
    }
    anyhow::ensure!(
        !matches!(trimmed, "/work" | "/workspace" | "/skills"),
        "mount guest path `{trimmed}` conflicts with a reserved preopen"
    );
    Ok(trimmed.to_string())
}

#[derive(Debug, Clone)]
pub struct Workspace {
    root: PathBuf,
    mode: WorkspaceMode,
    alias_workspace: bool,
    skills_dir: Option<PathBuf>,
    skills_file: Option<Arc<std::io::Result<fs::File>>>,
    extra_mounts: Vec<ExtraMount>,
    dir: Arc<std::io::Result<fs::File>>,
}

impl Workspace {
    pub fn new(root: PathBuf, mode: WorkspaceMode) -> Self {
        let dir_res = if !root.exists() {
            match fs::create_dir_all(&root) {
                Ok(()) => fs::File::open(&root),
                Err(e) => Err(e),
            }
        } else {
            fs::File::open(&root)
        };
        let canonical_root = root.canonicalize().unwrap_or_else(|_| root.clone());

        Self {
            root: canonical_root,
            mode,
            alias_workspace: false,
            skills_dir: None,
            skills_file: None,
            extra_mounts: Vec::new(),
            dir: Arc::new(dir_res),
        }
    }

    pub fn with_skills_dir(mut self, skills_dir: Option<PathBuf>) -> Self {
        self.skills_file = skills_dir.as_ref().map(|p| Arc::new(fs::File::open(p)));
        self.skills_dir = skills_dir;
        self
    }

    /// Also preopen the workspace root at `/workspace` alongside `/work` so
    /// scripts and prompts written against `/workspace/...` work without edits.
    pub fn with_workspace_alias(mut self, enabled: bool) -> Self {
        self.alias_workspace = enabled;
        self
    }

    /// Attach an additional preopened directory mount (e.g. `/memory/main`,
    /// `/mnt/annas`). If this workspace is `ReadOnly`, the mount is downgraded
    /// to `ReadOnly` as well.
    pub fn with_mount(mut self, mount: ExtraMount) -> Self {
        let mount = if self.mode == WorkspaceMode::ReadOnly {
            mount.downgraded_to_read_only()
        } else {
            mount
        };
        self.extra_mounts
            .retain(|m| m.guest_path != mount.guest_path);
        self.extra_mounts.push(mount);
        self
    }

    /// Attach several extra mounts in order.
    pub fn with_mounts(mut self, mounts: impl IntoIterator<Item = ExtraMount>) -> Self {
        for mount in mounts {
            self = self.with_mount(mount);
        }
        self
    }

    /// Return a copy of this workspace with `mode` applied (downgrading any
    /// extra mounts to `ReadOnly` when `mode` is `ReadOnly`).
    pub fn with_mode(&self, mode: WorkspaceMode) -> Self {
        let extra_mounts = if mode == WorkspaceMode::ReadOnly {
            self.extra_mounts
                .iter()
                .map(ExtraMount::downgraded_to_read_only)
                .collect()
        } else {
            self.extra_mounts.clone()
        };
        Self {
            root: self.root.clone(),
            mode,
            alias_workspace: self.alias_workspace,
            skills_dir: self.skills_dir.clone(),
            skills_file: self.skills_file.clone(),
            extra_mounts,
            dir: self.dir.clone(),
        }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn mode(&self) -> WorkspaceMode {
        self.mode
    }

    pub fn alias_workspace(&self) -> bool {
        self.alias_workspace
    }

    pub fn skills_dir(&self) -> Option<&Path> {
        self.skills_dir.as_deref()
    }

    pub fn extra_mounts(&self) -> &[ExtraMount] {
        &self.extra_mounts
    }

    fn directory(&self) -> anyhow::Result<&fs::File> {
        match self.dir.as_ref() {
            Ok(file) => Ok(file),
            Err(e) => anyhow::bail!("workspace directory open failed: {e}"),
        }
    }

    /// Returns a new `Workspace` rooted at `rel` subpath.
    /// Canonicalises and rejects `..`, absolute paths and symlinks leading outside the root.
    pub fn subdir(&self, rel: &str) -> anyhow::Result<Workspace> {
        let rel_path = Path::new(rel);

        // Reject absolute paths
        if rel_path.is_absolute() {
            anyhow::bail!("workspace subdir path must be relative: {}", rel);
        }

        // Reject paths containing `..` or root / prefix components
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

        let parent = self.directory()?;
        let child_file = match cap_primitives::fs::open_dir(parent, rel_path) {
            Ok(file) => file,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                if self.mode == WorkspaceMode::ReadOnly {
                    anyhow::bail!("cannot create subdirectory in read-only workspace: {rel}");
                }
                let mut prefix = PathBuf::new();
                for c in rel_path.components() {
                    if let Component::Normal(name) = c {
                        prefix.push(name);
                        match cap_primitives::fs::create_dir(
                            parent,
                            &prefix,
                            &cap_primitives::fs::DirOptions::new(),
                        ) {
                            Ok(()) => {}
                            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
                            Err(e) => return Err(e.into()),
                        }
                    }
                }
                cap_primitives::fs::open_dir(parent, rel_path)?
            }
            Err(e) => return Err(e.into()),
        };

        let candidate = self.root.join(rel_path);
        let canonical_candidate = candidate
            .canonicalize()
            .unwrap_or_else(|_| candidate.clone());

        if !canonical_candidate.starts_with(&self.root) {
            anyhow::bail!(
                "workspace subdir escapes workspace root: {} -> {}",
                rel,
                canonical_candidate.display()
            );
        }

        Ok(Workspace {
            root: canonical_candidate,
            mode: self.mode,
            alias_workspace: self.alias_workspace,
            skills_dir: self.skills_dir.clone(),
            skills_file: self.skills_file.clone(),
            extra_mounts: self.extra_mounts.clone(),
            dir: Arc::new(Ok(child_file)),
        })
    }

    /// Preopen directories into WasiCtxBuilder.
    /// The root is preopened as `/work` (and `/workspace` when enabled); ReadOnly
    /// gets read-only perms. An optional skills dir is preopened read-only as `/skills`,
    /// followed by any configured extra mounts.
    pub fn apply_to_wasi(&self, builder: &mut WasiCtxBuilder) -> anyhow::Result<()> {
        self.preopen_as(builder, "/work")?;
        if self.alias_workspace {
            self.preopen_as(builder, "/workspace")?;
        }
        self.preopen_skills(builder)?;
        self.preopen_extra_mounts(builder)
    }

    /// Preopen this workspace under `guest` from the held directory.
    fn preopen_as(&self, builder: &mut WasiCtxBuilder, guest: &str) -> anyhow::Result<()> {
        let perms = match self.mode {
            WorkspaceMode::ReadWrite => FsPerms::ReadWrite,
            WorkspaceMode::ReadOnly => FsPerms::ReadOnly,
        };
        let dir = self.directory()?;
        preopen_held(builder, dir, &self.root, guest, perms)
    }

    /// Preopen this directory as `.`, the guest's relative-path root.
    pub(crate) fn preopen_dot(&self, builder: &mut WasiCtxBuilder) -> anyhow::Result<()> {
        self.preopen_as(builder, ".")
    }

    fn preopen_skills(&self, builder: &mut WasiCtxBuilder) -> anyhow::Result<()> {
        let Some(skills_file_arc) = &self.skills_file else {
            return Ok(());
        };
        let skills_file = match skills_file_arc.as_ref() {
            Ok(file) => file,
            Err(e) => anyhow::bail!("skills dir open failed: {e}"),
        };
        let fallback = self.skills_dir.clone().unwrap_or_default();
        preopen_held(
            builder,
            skills_file,
            &fallback,
            "/skills",
            FsPerms::ReadOnly,
        )
    }

    fn preopen_extra_mounts(&self, builder: &mut WasiCtxBuilder) -> anyhow::Result<()> {
        for mount in &self.extra_mounts {
            let dir = match mount.dir.as_ref() {
                Ok(file) => file,
                Err(e) => anyhow::bail!("extra mount `{}` open failed: {e}", mount.guest_path),
            };
            let effective_mode = if self.mode == WorkspaceMode::ReadOnly {
                WorkspaceMode::ReadOnly
            } else {
                mount.mode
            };
            let perms = match effective_mode {
                WorkspaceMode::ReadWrite => FsPerms::ReadWrite,
                WorkspaceMode::ReadOnly => FsPerms::ReadOnly,
            };
            preopen_held(builder, dir, &mount.host_path, &mount.guest_path, perms)?;
        }
        Ok(())
    }
}

/// Map a held directory into the guest. Linux goes through the open file
/// descriptor, macOS through its checked current path; other platforms fall
/// back to the ambient pathname.
fn preopen_held(
    builder: &mut WasiCtxBuilder,
    dir: &fs::File,
    fallback: &Path,
    guest: &str,
    perms: FsPerms,
) -> anyhow::Result<()> {
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    let _ = fallback;
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        let proc_fd_path = format!("/proc/self/fd/{}", dir.as_raw_fd());
        builder.preopened_dir(&proc_fd_path, guest, perms)?;
    }
    #[cfg(target_os = "macos")]
    {
        let path = held_dir_path(dir)?;
        builder.preopened_dir(&path, guest, perms)?;
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        let _ = dir;
        builder.preopened_dir(fallback, guest, perms)?;
    }
    Ok(())
}

/// The current path of the held directory `dir` (`F_GETPATH`), checked to
/// still name the same directory.
#[cfg(target_os = "macos")]
fn held_dir_path(dir: &fs::File) -> anyhow::Result<PathBuf> {
    use std::ffi::{CStr, OsStr};
    use std::os::fd::AsRawFd;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::MetadataExt;

    let mut buf = [0u8; libc::MAXPATHLEN as usize];
    // SAFETY: F_GETPATH writes a NUL-terminated path of at most MAXPATHLEN
    // bytes into `buf`, which is that long, and `dir` keeps the fd open.
    let rc = unsafe { libc::fcntl(dir.as_raw_fd(), libc::F_GETPATH, buf.as_mut_ptr()) };
    if rc == -1 {
        return Err(std::io::Error::last_os_error().into());
    }
    let path = PathBuf::from(OsStr::from_bytes(
        CStr::from_bytes_until_nul(&buf)?.to_bytes(),
    ));
    let held = dir.metadata()?;
    let named = fs::metadata(&path)?;
    anyhow::ensure!(
        held.dev() == named.dev() && held.ino() == named.ino(),
        "workspace directory {} moved while it was being mapped",
        path.display()
    );
    Ok(path)
}
