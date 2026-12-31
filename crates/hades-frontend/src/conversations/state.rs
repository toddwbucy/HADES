//! What this computer knows about the conversations it has sent (g16): a file in the
//! identity folder.
//!
//! It holds hashes, ids of messages, folders and file paths, and pieces of clean text
//! that name a path. It never holds a value of a secret file. With it a second run sends
//! nothing, and a folder that becomes private later takes its conversations out, also
//! when the session file is gone.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

use anyhow::Context;
use rustix::fs::{FlockOperation, flock};
use serde::{Deserialize, Serialize};

use crate::mcp_client::{check_folder, check_owner, effective_user, read_checked};

const NAME: &str = "conversations.json";
const LOCK: &str = "conversations.lock";
/// The version of this shape. Another one is refused and not guessed.
const VERSION: u32 = 1;
/// The most that is read of the file.
const MAX_BYTES: u64 = 1024 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct State {
    version: u32,
    /// The database that the rest is about.
    pub(crate) database: String,
    /// Whether what the database held before this file was made has been looked at.
    pub(crate) swept: bool,
    /// By the key of the conversation.
    pub(crate) conversations: BTreeMap<String, Known>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Known {
    /// The name of its file.
    pub(crate) session: String,
    /// Every folder it was held in.
    pub(crate) cwd: BTreeSet<String>,
    /// The messages that belong to it, and to no other conversation.
    pub(crate) uuids: BTreeSet<String>,
    pub(crate) parts: BTreeMap<String, KnownPart>,
    /// The files it links to, by the place that it names: the key on the map, by the time
    /// of the first message that means this file. A renamed file keeps its key, and
    /// another file can be at its old place since.
    pub(crate) files: BTreeMap<String, BTreeMap<String, String>>,
    /// The person took it out, and it stays out.
    #[serde(default)]
    pub(crate) forgotten: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct KnownPart {
    /// Empty as long as no answer says that the part is stored.
    pub(crate) sha256: String,
    /// See [`Finds::folders`](super::clean::Finds::folders).
    pub(crate) folders: BTreeSet<String>,
    /// The last try to send it failed.
    #[serde(default)]
    pub(crate) failed: bool,
}

impl State {
    pub(crate) fn new(database: &str) -> Self {
        Self {
            version: VERSION,
            database: database.into(),
            swept: false,
            conversations: BTreeMap::new(),
        }
    }
}

/// The place of the file. One run at a time writes it.
pub(crate) struct StateFile {
    folder: PathBuf,
    /// Held until the run ends.
    _lock: File,
}

impl StateFile {
    /// Take the lock. What was read of the file before is read again under it.
    pub(crate) fn lock(folder: &Path) -> anyhow::Result<Self> {
        check_folder(folder, effective_user())?;
        let path = folder.join(LOCK);
        let lock = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(&path)
            .with_context(|| format!("{} cannot be opened", path.display()))?;
        flock(&lock, FlockOperation::NonBlockingLockExclusive)
            .map_err(|_| anyhow::anyhow!("another run of `conversations` is under way"))?;
        Ok(Self {
            folder: folder.into(),
            _lock: lock,
        })
    }

    /// Replace the file by a rename, so that a run which is killed here leaves the old
    /// one or the new one.
    pub(crate) fn write(&self, state: &State) -> anyhow::Result<()> {
        let path = self.folder.join(NAME);
        let new = self.folder.join(format!("{NAME}.new"));
        let write = || -> anyhow::Result<()> {
            // Left by a run that was killed. Under the lock nobody else writes it.
            match std::fs::remove_file(&new) {
                Err(error) if error.kind() != std::io::ErrorKind::NotFound => {
                    return Err(error.into());
                }
                _ => {}
            }
            let mut file = OpenOptions::new()
                .create_new(true)
                .write(true)
                .mode(0o600)
                .open(&new)?;
            file.write_all(&serde_json::to_vec(state)?)?;
            file.sync_all()?;
            std::fs::rename(&new, &path)?;
            File::open(&self.folder)?.sync_all()?;
            Ok(())
        };
        write().with_context(|| format!("{} cannot be written", path.display()))
    }
}

/// The state for this database, or an empty one when there is no file.
///
/// A file of another database is refused: taken as this one's, it would say that parts
/// are stored which are not. So is one that does not parse, because a new one would have
/// forgotten what the person took out.
pub(crate) fn read(folder: &Path, database: &str) -> anyhow::Result<State> {
    let state = read_any(folder)?;
    if state.database.is_empty() {
        return Ok(State::new(database));
    }
    anyhow::ensure!(
        state.database == database,
        "{} is about another database than the one of this login. An identity folder is for \
         one login",
        folder.join(NAME).display()
    );
    Ok(state)
}

/// The state of whichever database, for a caller that asks none. Without a file its
/// database has no name.
pub(crate) fn read_any(folder: &Path) -> anyhow::Result<State> {
    let path = folder.join(NAME);
    let at = path.display();
    let user = effective_user();
    let bytes = read_checked(&path, MAX_BYTES, |meta| {
        check_owner(&path, meta.uid(), user)?;
        anyhow::ensure!(
            meta.mode() & 0o077 == 0,
            "{at} is open to other users, and the mode it needs is 0600"
        );
        Ok(())
    })?;
    let Some(bytes) = bytes else {
        return Ok(State::new(""));
    };
    let state: Option<State> = serde_json::from_slice(&bytes).ok();
    // The parser's own error can repeat what is in the file.
    state
        .filter(|state| state.version == VERSION)
        .with_context(|| format!("{at} is not a file that this version wrote"))
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::PermissionsExt;

    use super::*;

    pub(crate) fn folder() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        std::fs::set_permissions(dir.path(), PermissionsExt::from_mode(0o700)).unwrap();
        dir
    }

    fn some() -> State {
        let mut state = State::new("laptop_kb");
        let known = Known {
            session: "s".into(),
            parts: [("t0001".to_string(), KnownPart::default())].into(),
            ..Known::default()
        };
        state.conversations.insert("k".into(), known);
        state
    }

    #[test]
    fn the_file_is_private_and_comes_back_as_it_was() {
        let dir = folder();
        assert_eq!(
            read(dir.path(), "laptop_kb").unwrap(),
            State::new("laptop_kb")
        );
        let file = StateFile::lock(dir.path()).unwrap();
        // Of a run that was killed.
        std::fs::write(dir.path().join("conversations.json.new"), "half").unwrap();
        file.write(&some()).unwrap();
        file.write(&some()).unwrap();
        assert_eq!(read(dir.path(), "laptop_kb").unwrap(), some());
        let meta = dir.path().join(NAME).metadata().unwrap();
        assert_eq!(meta.mode() & 0o777, 0o600);
        assert!(!dir.path().join("conversations.json.new").exists());
    }

    #[test]
    fn a_state_of_another_database_is_refused() {
        let dir = folder();
        StateFile::lock(dir.path()).unwrap().write(&some()).unwrap();
        let error = read(dir.path(), "reader_kb").unwrap_err().to_string();
        assert!(error.contains("another database"), "{error}");
    }

    #[test]
    fn a_broken_or_open_file_is_refused_and_not_repeated() {
        let dir = folder();
        let path = dir.path().join(NAME);
        for text in ["planted", r#"{"planted": 1}"#, ""] {
            std::fs::write(&path, text).unwrap();
            std::fs::set_permissions(&path, PermissionsExt::from_mode(0o600)).unwrap();
            let error = format!("{:#}", read(dir.path(), "laptop_kb").unwrap_err());
            assert!(!error.contains("planted"), "{error}");
        }
        std::fs::set_permissions(&path, PermissionsExt::from_mode(0o644)).unwrap();
        let error = read(dir.path(), "laptop_kb").unwrap_err().to_string();
        assert!(error.contains("0600"), "{error}");
    }

    #[test]
    fn two_runs_at_once_are_refused() {
        let dir = folder();
        let first = StateFile::lock(dir.path()).unwrap();
        assert!(StateFile::lock(dir.path()).is_err());
        drop(first);
        StateFile::lock(dir.path()).unwrap();
    }
}
