//! Where the CLI keeps its files: the XDG base directories, on macOS too.
//!
//! Config is `$XDG_CONFIG_HOME/molecule` (default `~/.config/molecule`),
//! downloaded components are data (`~/.local/share/molecule`), sessions are
//! state (`~/.local/state/molecule`) and compiled components are cache
//! (`~/.cache/molecule`), so clearing the cache never loses a session or a
//! component. A relative `XDG_*` value is ignored, as the spec requires.

use std::path::{Path, PathBuf};

const APP: &str = "molecule";

/// `$XDG_CONFIG_HOME/molecule/config.toml`.
pub fn config_file() -> Option<PathBuf> {
    base("XDG_CONFIG_HOME", ".config").map(|dir| dir.join(APP).join("config.toml"))
}

/// `$XDG_DATA_HOME/molecule/components`: where `molecule components update`
/// installs and where `molecule run` looks last.
pub fn components_dir() -> Option<PathBuf> {
    base("XDG_DATA_HOME", ".local/share").map(|dir| dir.join(APP).join("components"))
}

/// `$XDG_STATE_HOME/molecule/sessions`: one directory per workspace.
pub fn sessions_dir() -> Option<PathBuf> {
    base("XDG_STATE_HOME", ".local/state").map(|dir| dir.join(APP).join("sessions"))
}

/// `$XDG_STATE_HOME/molecule/trajectories`: saved run trajectory JSON files.
pub fn trajectories_dir() -> Option<PathBuf> {
    base("XDG_STATE_HOME", ".local/state").map(|dir| dir.join(APP).join("trajectories"))
}

/// `$XDG_CACHE_HOME/molecule/compiled`: precompiled components.
pub fn compiled_cache_dir() -> Option<PathBuf> {
    base("XDG_CACHE_HOME", ".cache").map(|dir| dir.join(APP).join("compiled"))
}

/// Expands a leading `~/` against the home directory; other paths pass through.
pub fn expand_home(path: &Path) -> PathBuf {
    match (path.strip_prefix("~"), dirs::home_dir()) {
        (Ok(rest), Some(home)) => home.join(rest),
        _ => path.to_path_buf(),
    }
}

fn base(var: &str, fallback: &str) -> Option<PathBuf> {
    match std::env::var_os(var).map(PathBuf::from) {
        Some(dir) if dir.is_absolute() => Some(dir),
        _ => dirs::home_dir().map(|home| home.join(fallback)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_expand_home_only_rewrites_a_leading_tilde() {
        let home = dirs::home_dir().expect("home");
        assert_eq!(expand_home(Path::new("~/x/y")), home.join("x/y"));
        assert_eq!(
            expand_home(Path::new("/abs/~/x")),
            PathBuf::from("/abs/~/x")
        );
        assert_eq!(expand_home(Path::new("rel/x")), PathBuf::from("rel/x"));
    }
}
