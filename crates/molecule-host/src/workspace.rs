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

#[derive(Debug, Clone)]
pub struct Workspace {
    root: PathBuf,
    mode: WorkspaceMode,
    skills_dir: Option<PathBuf>,
    skills_file: Option<Arc<std::io::Result<fs::File>>>,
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
            skills_dir: None,
            skills_file: None,
            dir: Arc::new(dir_res),
        }
    }

    pub fn with_skills_dir(mut self, skills_dir: Option<PathBuf>) -> Self {
        self.skills_file = skills_dir.as_ref().map(|p| Arc::new(fs::File::open(p)));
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
        let canonical_candidate = candidate.canonicalize().unwrap_or(candidate);

        Ok(Workspace {
            root: canonical_candidate,
            mode: self.mode,
            skills_dir: self.skills_dir.clone(),
            skills_file: self.skills_file.clone(),
            dir: Arc::new(Ok(child_file)),
        })
    }

    /// Preopen directories into WasiCtxBuilder.
    /// Only the root is preopened, as /work; ReadOnly gets read-only perms.
    /// An optional skills dir is preopened read-only as /skills.
    ///
    /// On Linux, /work is preopened via the held file descriptor
    /// (`/proc/self/fd/N`), providing rename-race resistance. macOS preopens
    /// the held directory's current path after checking it still names that
    /// directory, which narrows the race but cannot close it. Other platforms
    /// fall back to ambient pathname preopening.
    pub fn apply_to_wasi(&self, builder: &mut WasiCtxBuilder) -> anyhow::Result<()> {
        self.preopen_as(builder, "/work")?;
        self.preopen_skills(builder)
    }

    /// Preopen this workspace under `guest` from the held directory (see
    /// [`Workspace::apply_to_wasi`] for what each platform guarantees).
    fn preopen_as(&self, builder: &mut WasiCtxBuilder, guest: &str) -> anyhow::Result<()> {
        let perms = match self.mode {
            WorkspaceMode::ReadWrite => FsPerms::ReadWrite,
            WorkspaceMode::ReadOnly => FsPerms::ReadOnly,
        };
        let dir = self.directory()?;
        preopen_held(builder, dir, &self.root, guest, perms)
    }

    /// Preopen this directory as `.`, the guest's relative-path root.
    ///
    /// wasi-libc does not honor `wasi:cli/environment.initial-cwd`, so a `.`
    /// preopen is what makes `CommandSpec.cwd` affect relative opens. ReadOnly
    /// workspaces stay read-only.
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
        // macOS refuses O_DIRECTORY on /dev/fd/N (ENOTDIR), and wasmtime opens
        // preopens with it, so the held directory is preopened by the path it
        // has now, once that path is checked to name the same directory. A
        // rename between the check and wasmtime's open can still win; Linux
        // has no such window.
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
