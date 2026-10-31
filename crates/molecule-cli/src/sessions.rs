//! Sessions saved per workspace, so `molecule run -c` continues the latest
//! one and `-r ID` a chosen one (Claude Code and OpenCode scope `-c` to the
//! directory the same way).
//!
//! Layout under `$XDG_STATE_HOME/molecule/sessions` (a session is state, not
//! data or cache): one directory per workspace, named by the first 16 hex
//! digits of the SHA-256 of its canonical path, holding a `workspace` file
//! with that path and, per session, `<id>.session` (the agent's state blob)
//! and `<id>.task` (the task that started it). Nothing is written inside the
//! workspace, which the agent can read and change.

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use sha2::{Digest, Sha256};

/// The saved sessions of one workspace.
#[derive(Debug, Clone)]
pub struct Sessions {
    dir: PathBuf,
    workspace: PathBuf,
}

/// One saved session, as `molecule sessions` lists it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionInfo {
    pub id: String,
    /// When the session last changed: its state file's modification time.
    pub updated: SystemTime,
    /// The task that started it.
    pub task: String,
}

impl Sessions {
    /// The sessions of `workspace` under the user's state directory.
    pub fn for_workspace(workspace: &Path) -> anyhow::Result<Self> {
        let root = crate::paths::sessions_dir()
            .ok_or_else(|| anyhow::anyhow!("no home directory to keep sessions in"))?;
        Self::in_root(&root, workspace)
    }

    /// The sessions of `workspace` under `root`.
    pub fn in_root(root: &Path, workspace: &Path) -> anyhow::Result<Self> {
        let workspace = workspace
            .canonicalize()
            .map_err(|e| anyhow::anyhow!("workspace {}: {e}", workspace.display()))?;
        let digest = Sha256::digest(workspace.as_os_str().as_encoded_bytes());
        let key: String = digest[..8].iter().map(|b| format!("{b:02x}")).collect();
        Ok(Self {
            dir: root.join(key),
            workspace,
        })
    }

    /// The canonical workspace these sessions belong to.
    pub fn workspace(&self) -> &Path {
        &self.workspace
    }

    /// A new session id: the UTC start time plus 16 random bits, so ids sort
    /// by creation and two runs started in the same second do not collide.
    pub fn new_id() -> String {
        use std::hash::{BuildHasher, Hasher};
        let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
        hasher.write_u128(nanos_since_epoch());
        format!(
            "{}-{:04x}",
            utc_stamp(SystemTime::now()),
            hasher.finish() & 0xffff
        )
    }

    /// The session that changed last, if any.
    pub fn latest(&self) -> anyhow::Result<Option<String>> {
        Ok(self.list()?.into_iter().next().map(|info| info.id))
    }

    /// Whether `id` is a saved session of this workspace.
    pub fn exists(&self, id: &str) -> bool {
        valid_id(id) && self.state_path(id).is_file()
    }

    /// The saved state of `id`.
    pub fn load(&self, id: &str) -> anyhow::Result<Vec<u8>> {
        anyhow::ensure!(valid_id(id), "invalid session id `{id}`");
        let path = self.state_path(id);
        std::fs::read(&path).map_err(|e| anyhow::anyhow!("session {id}: {e}"))
    }

    /// Saves `state` as `id`, recording `task` when the session is new. An
    /// empty state means the run produced none; the saved one is kept.
    pub fn save(&self, id: &str, task: &str, state: &[u8]) -> anyhow::Result<()> {
        anyhow::ensure!(valid_id(id), "invalid session id `{id}`");
        if state.is_empty() {
            return Ok(());
        }
        std::fs::create_dir_all(&self.dir)?;
        let marker = self.dir.join("workspace");
        if !marker.exists() {
            std::fs::write(&marker, self.workspace.as_os_str().as_encoded_bytes())?;
        }
        let task_path = self.dir.join(format!("{id}.task"));
        if !task_path.exists() {
            std::fs::write(&task_path, task)?;
        }
        crate::cli::atomic_write(&self.state_path(id), state)
    }

    /// Every saved session of this workspace, the latest first.
    pub fn list(&self) -> anyhow::Result<Vec<SessionInfo>> {
        let entries = match std::fs::read_dir(&self.dir) {
            Ok(entries) => entries,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(e.into()),
        };
        let mut sessions = Vec::new();
        for entry in entries {
            let path = entry?.path();
            let Some(id) = path
                .file_name()
                .and_then(|name| name.to_str())
                .and_then(|name| name.strip_suffix(".session"))
            else {
                continue;
            };
            if !valid_id(id) {
                continue;
            }
            let updated = std::fs::metadata(&path)?.modified()?;
            let task =
                std::fs::read_to_string(self.dir.join(format!("{id}.task"))).unwrap_or_default();
            sessions.push(SessionInfo {
                id: id.to_string(),
                updated,
                task,
            });
        }
        sessions.sort_by(|a, b| b.updated.cmp(&a.updated).then_with(|| b.id.cmp(&a.id)));
        Ok(sessions)
    }

    fn state_path(&self, id: &str) -> PathBuf {
        self.dir.join(format!("{id}.session"))
    }
}

/// Ids are generated, never paths: letters, digits and `-` only.
fn valid_id(id: &str) -> bool {
    !id.is_empty() && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
}

fn nanos_since_epoch() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or_default()
}

/// `YYYYMMDD-HHMMSS` in UTC.
pub fn utc_stamp(time: SystemTime) -> String {
    let secs = time
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or_default();
    let (year, month, day) = civil_from_days((secs / 86_400) as i64);
    let rem = secs % 86_400;
    format!(
        "{year:04}{month:02}{day:02}-{:02}{:02}{:02}",
        rem / 3_600,
        rem / 60 % 60,
        rem % 60
    )
}

/// Days since 1970-01-01 to a proleptic Gregorian date (Howard Hinnant's
/// `civil_from_days`).
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let year = yoe + era * 400 + i64::from(month <= 2);
    (year, month, day)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn sessions() -> (tempfile::TempDir, tempfile::TempDir, Sessions) {
        let state = tempfile::tempdir().unwrap();
        let workspace = tempfile::tempdir().unwrap();
        let sessions = Sessions::in_root(state.path(), workspace.path()).unwrap();
        (state, workspace, sessions)
    }

    #[test]
    fn test_utc_stamp_formats_known_instants() {
        assert_eq!(utc_stamp(UNIX_EPOCH), "19700101-000000");
        let leap = UNIX_EPOCH + Duration::from_secs(951_782_400 + 3_661);
        assert_eq!(utc_stamp(leap), "20000229-010101");
    }

    #[test]
    fn test_saved_sessions_round_trip_and_the_latest_wins() {
        let (_state, _ws, sessions) = sessions();
        assert_eq!(sessions.latest().unwrap(), None);

        sessions
            .save("20260101-000000-aaaa", "first task", b"one")
            .unwrap();
        sessions
            .save("20260101-000000-bbbb", "second task", b"two")
            .unwrap();
        let older = std::fs::File::options()
            .write(true)
            .open(sessions.state_path("20260101-000000-aaaa"))
            .unwrap();
        older
            .set_modified(SystemTime::now() - Duration::from_secs(60))
            .unwrap();

        assert_eq!(
            sessions.latest().unwrap().as_deref(),
            Some("20260101-000000-bbbb")
        );
        assert_eq!(sessions.load("20260101-000000-aaaa").unwrap(), b"one");
        let listed = sessions.list().unwrap();
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[1].task, "first task");
    }

    #[test]
    fn test_continuing_keeps_the_first_task_and_updates_the_state() {
        let (_state, _ws, sessions) = sessions();
        let id = Sessions::new_id();
        sessions.save(&id, "start", b"one").unwrap();
        sessions.save(&id, "follow-up", b"two").unwrap();
        assert_eq!(sessions.load(&id).unwrap(), b"two");
        assert_eq!(sessions.list().unwrap()[0].task, "start");
    }

    #[test]
    fn test_an_empty_state_saves_nothing() {
        let (_state, _ws, sessions) = sessions();
        sessions.save("20260101-000000-aaaa", "t", b"").unwrap();
        assert!(!sessions.exists("20260101-000000-aaaa"));
        assert!(sessions.list().unwrap().is_empty());
    }

    #[test]
    fn test_workspaces_do_not_share_sessions() {
        let state = tempfile::tempdir().unwrap();
        let a = tempfile::tempdir().unwrap();
        let b = tempfile::tempdir().unwrap();
        let in_a = Sessions::in_root(state.path(), a.path()).unwrap();
        let in_b = Sessions::in_root(state.path(), b.path()).unwrap();
        in_a.save("20260101-000000-aaaa", "t", b"a").unwrap();
        assert_eq!(in_b.latest().unwrap(), None);
        assert!(!in_b.exists("20260101-000000-aaaa"));
    }

    #[test]
    fn test_ids_that_could_name_a_path_are_refused() {
        let (_state, _ws, sessions) = sessions();
        assert!(!sessions.exists("../x"));
        assert!(sessions.load("../../etc/passwd").is_err());
        assert!(sessions.save("a/b", "t", b"x").is_err());
    }

    #[test]
    fn test_new_ids_are_valid_and_distinct() {
        let a = Sessions::new_id();
        let b = Sessions::new_id();
        assert!(valid_id(&a), "{a}");
        assert_ne!(a, b);
    }
}
