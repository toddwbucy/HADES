//! The files `hades user` keeps (s35): the users folder, with its lock, its
//! password files and its setup records, and the token file the operator names.
//!
//! A file that is replaced is written whole beside its path and renamed into
//! place, so a reader sees the old file or the new one and never a part. Every
//! mode is set by chmod after the file is made: a mode given at creation loses
//! the bits the operator's umask names. No message here carries a password or
//! a token.

// The crate is a binary, so an item that nothing calls is dead code, and the
// first caller is `hades user add`. s35 Task 4 adds it and removes this line.
#![allow(dead_code)]

use std::fs::{File, OpenOptions, Permissions, TryLockError};
use std::io::{ErrorKind, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt, fchown};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use hades_core::config::Password;
use serde::{Deserialize, Serialize};

use super::mcp_clients::ClientTier;
use super::user_secrets::{random_hex, sha256_hex};

/// The steps of `user add`, in the order they run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AddStep {
    Account,
    PasswordFile,
    Database,
    Schema,
    Mark,
    Grants,
    Client,
    Done,
}

/// What one unfinished `user add` has made so far. It holds no secret.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SetupRecord {
    /// [`RECORD_FORMAT`]. Any other value is refused on read.
    pub format: String,
    pub name: String,
    /// `None`: a user made without a database.
    pub database: Option<String>,
    pub tier: ClientTier,
    pub schema_sha256: Option<String>,
    /// `random_hex(16)`, also written into the mark.
    pub setup_id: String,
    /// The first step that is not acknowledged.
    pub next: AddStep,
    /// The request of `next` was sent, or is about to be.
    pub in_flight: bool,
    pub token_sha256: Option<String>,
}

pub const RECORD_FORMAT: &str = "hades-user-setup-v1";

const RECORD_SUFFIX: &str = ".setup.json";
const LOCK_FILE: &str = ".lock";

/// The folder of password files, checked, and locked when it was opened to be
/// changed.
#[derive(Debug)]
pub struct UsersDir {
    dir: PathBuf,
    gid: u32,
    lock: Option<File>,
}

impl UsersDir {
    /// Check the folder and take the lock on `<dir>/.lock`.
    pub fn open(dir: &Path) -> Result<Self> {
        let mut users = Self::read_only(dir)?;
        users.lock = Some(take_lock(&users.dir)?);
        Ok(users)
    }

    /// Check the folder and take no lock. For `user list`.
    pub fn read_only(dir: &Path) -> Result<Self> {
        // Rebuilt from its components to drop a trailing slash, which would
        // make the check below follow a link.
        let dir: PathBuf = dir.components().collect();
        let at = || format!("users folder {}", dir.display());
        let meta = match std::fs::symlink_metadata(&dir) {
            Ok(meta) => meta,
            // Never made here: its owner and group are the operator's choice.
            Err(e) if e.kind() == ErrorKind::NotFound => anyhow::bail!(
                "{} is missing: make it root-owned, group hades, mode 0750 \
                 (deploy/systemd/README.md)",
                at()
            ),
            Err(e) => return Err(e).with_context(|| format!("{} cannot be read", at())),
        };
        anyhow::ensure!(
            meta.is_dir(),
            "{} is not a directory (a link to one is refused)",
            at()
        );
        anyhow::ensure!(
            meta.permissions().mode() & 0o007 == 0,
            "{} is open to others: remove every permission for others (mode 0750)",
            at()
        );
        let gid = meta.gid();
        Ok(Self {
            dir,
            gid,
            lock: None,
        })
    }

    pub fn path(&self) -> &Path {
        &self.dir
    }

    /// The folder's group, which the daemon reads the password files through.
    pub fn gid(&self) -> u32 {
        self.gid
    }

    /// The path `AccountSet::load` reads for `account`.
    pub fn password_path(&self, account: &str) -> PathBuf {
        self.dir.join(format!("{account}.password"))
    }

    pub fn write_password(&self, account: &str, password: &Password) -> Result<()> {
        let content = format!("{}\n", password.expose());
        write_atomic(
            &self.password_path(account),
            content.as_bytes(),
            0o640,
            None,
            Some(self.gid),
        )
    }

    /// True when there was a password file to remove.
    pub fn remove_password(&self, account: &str) -> Result<bool> {
        remove_file(&self.password_path(account))
    }

    pub fn record(&self, name: &str) -> Result<Option<SetupRecord>> {
        read_record(&self.record_path(name))
    }

    pub fn save_record(&self, record: &SetupRecord) -> Result<()> {
        let mut content = serde_json::to_vec_pretty(record)?;
        content.push(b'\n');
        write_atomic(&self.record_path(&record.name), &content, 0o600, None, None)
    }

    /// True when there was a record to remove.
    pub fn remove_record(&self, name: &str) -> Result<bool> {
        remove_file(&self.record_path(name))
    }

    /// Every setup record in the folder, in the order of their file names.
    pub fn records(&self) -> Result<Vec<SetupRecord>> {
        let cannot = || format!("users folder {} cannot be listed", self.dir.display());
        let mut paths = Vec::new();
        for entry in std::fs::read_dir(&self.dir).with_context(cannot)? {
            let entry = entry.with_context(cannot)?;
            if entry
                .file_name()
                .to_str()
                .is_some_and(|name| name.ends_with(RECORD_SUFFIX))
            {
                paths.push(entry.path());
            }
        }
        paths.sort();
        // `user list` takes no lock, so a record may go between the listing and
        // the read. That one is finished, not an error.
        paths
            .iter()
            .filter_map(|path| read_record(path).transpose())
            .collect()
    }

    fn record_path(&self, name: &str) -> PathBuf {
        self.dir.join(format!("{name}{RECORD_SUFFIX}"))
    }
}

impl Drop for UsersDir {
    /// Closing the file is not enough: a child process that is starting on
    /// another thread holds a copy of it for a moment, and the lock with it.
    fn drop(&mut self) {
        if let Some(lock) = &self.lock
            && let Err(e) = lock.unlock()
        {
            tracing::warn!(dir = %self.dir.display(), error = %e, "users folder lock not released");
        }
    }
}

/// The lock file is made once and never removed: a command that removed it
/// would let the next two lock two different files.
fn take_lock(dir: &Path) -> Result<File> {
    let path = dir.join(LOCK_FILE);
    let cannot = || format!("lock file {} cannot be opened", path.display());
    let file = match new_private_file(&path) {
        Ok(file) => file,
        Err(e) if e.kind() == ErrorKind::AlreadyExists => OpenOptions::new()
            .write(true)
            .open(&path)
            .with_context(cannot)?,
        Err(e) => return Err(e).with_context(cannot),
    };
    match file.try_lock() {
        Ok(()) => Ok(file),
        Err(TryLockError::WouldBlock) => anyhow::bail!(
            "another hades user command holds the lock on {}",
            dir.display()
        ),
        Err(TryLockError::Error(e)) => {
            Err(e).with_context(|| format!("lock file {} cannot be locked", path.display()))
        }
    }
}

/// The record in `path`, or `None` when there is no file.
fn read_record(path: &Path) -> Result<Option<SetupRecord>> {
    let at = || format!("setup record {}", path.display());
    let raw = match std::fs::read_to_string(path) {
        Ok(raw) => raw,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e).with_context(|| format!("{} cannot be read", at())),
    };
    let invalid = || format!("{} is not valid", at());
    // The format is checked before the fields: a record of another version may
    // have other fields, and the version is what the operator must hear about.
    let value: serde_json::Value = serde_json::from_str(&raw).with_context(invalid)?;
    let format = value.get("format").and_then(|f| f.as_str());
    anyhow::ensure!(
        format == Some(RECORD_FORMAT),
        "{} does not have the format {RECORD_FORMAT}, the only one this version reads",
        at()
    );
    serde_json::from_value(value)
        .map(Some)
        .with_context(invalid)
}

/// A new file, mode 0600, holding the token and one newline.
///
/// The path is the operator's, so nothing that is there is written over or
/// written through. A write that fails removes the file it made, or a second
/// run would be refused because of it.
pub fn write_token_file(path: &Path, token: &Password) -> Result<()> {
    let at = || format!("token file {}", path.display());
    let mut file = match new_private_file(path) {
        Ok(file) => file,
        Err(e) if e.kind() == ErrorKind::AlreadyExists => {
            anyhow::bail!("{} already exists, and it is never overwritten", at())
        }
        Err(e) => return Err(e).with_context(|| format!("{} cannot be made", at())),
    };
    let content = format!("{}\n", token.expose());
    file.write_all(content.as_bytes())
        .and_then(|()| file.sync_all())
        .and_then(|()| sync_folder_of(path))
        .with_context(|| format!("{} cannot be written", at()))
        .map_err(|e| discard(path, e))
}

/// The `token_sha256` of the token in `path`, or `None` when there is no file.
pub fn token_file_hash(path: &Path) -> Result<Option<String>> {
    let at = || format!("token file {}", path.display());
    let raw = match std::fs::read_to_string(path) {
        Ok(raw) => raw,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e).with_context(|| format!("{} cannot be read", at())),
    };
    let token = raw.strip_suffix('\n').unwrap_or(&raw);
    // The hash of nothing is a valid hash, and a client entry that held it
    // would accept an empty token.
    anyhow::ensure!(!token.is_empty(), "{} is empty", at());
    Ok(Some(sha256_hex(&Password::new(token))))
}

/// Write through a new file beside `path`, then rename. The mode, and the
/// owner and group when given, are set by chmod and chown before the rename.
/// `check` sees the new file first. If it fails, the new file is removed and
/// `path` is untouched. File and folder are synced.
pub(crate) fn write_atomic_checked(
    path: &Path,
    content: &[u8],
    mode: u32,
    uid: Option<u32>,
    gid: Option<u32>,
    check: impl FnOnce(&Path) -> Result<()>,
) -> Result<()> {
    let name = path
        .file_name()
        .with_context(|| format!("{} does not name a file", path.display()))?;
    // Hidden, and with an ending no reader of the folder looks for.
    let new = path.with_file_name(format!(
        ".{}.{}.new",
        name.to_string_lossy(),
        random_hex(8)?
    ));
    let cannot = || format!("{} cannot be written", path.display());
    // Private until the owner and group are right. They come before the mode,
    // so the mode never opens the file to the wrong group.
    let mut file = new_private_file(&new).with_context(cannot)?;
    file.write_all(content)
        .and_then(|()| fchown(&file, uid, gid))
        .and_then(|()| file.set_permissions(Permissions::from_mode(mode)))
        .and_then(|()| file.sync_all())
        .with_context(cannot)
        .and_then(|()| check(&new))
        .and_then(|()| std::fs::rename(&new, path).with_context(cannot))
        .map_err(|e| discard(&new, e))?;
    sync_folder_of(path).with_context(|| {
        format!(
            "{} is written, but its folder cannot be synced, so a power loss may undo it",
            path.display()
        )
    })
}

/// `write_atomic_checked` with a check that accepts everything.
pub(crate) fn write_atomic(
    path: &Path,
    content: &[u8],
    mode: u32,
    uid: Option<u32>,
    gid: Option<u32>,
) -> Result<()> {
    write_atomic_checked(path, content, mode, uid, gid, |_| Ok(()))
}

/// A file that did not exist, mode exactly 0600. `create_new` refuses a link
/// too, so nothing is written through one.
fn new_private_file(path: &Path) -> std::io::Result<File> {
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)?;
    if let Err(e) = file.set_permissions(Permissions::from_mode(0o600)) {
        // Empty, and never handed out.
        let _ = std::fs::remove_file(path);
        return Err(e);
    }
    Ok(file)
}

/// Remove the unfinished file `path` after `error`. When that fails too, the
/// error names the file, because it may hold a secret.
fn discard(path: &Path, error: anyhow::Error) -> anyhow::Error {
    match std::fs::remove_file(path) {
        Ok(()) => error,
        Err(e) => error.context(format!(
            "{} is unfinished and could not be removed ({e}): remove it by hand",
            path.display()
        )),
    }
}

/// True when there was a file to remove. The folder is synced, so the file does
/// not come back after a power loss.
fn remove_file(path: &Path) -> Result<bool> {
    match std::fs::remove_file(path) {
        Ok(()) => {}
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(e).with_context(|| format!("{} cannot be removed", path.display())),
    }
    sync_folder_of(path).with_context(|| {
        format!(
            "{} is removed, but its folder cannot be synced",
            path.display()
        )
    })?;
    Ok(true)
}

/// A rename, a new name or a removal lasts only once the folder is synced.
fn sync_folder_of(path: &Path) -> std::io::Result<()> {
    let folder = match path.parent() {
        // A bare file name has the empty path as its parent.
        Some(parent) if parent != Path::new("") => parent,
        _ => Path::new("."),
    };
    File::open(folder)?.sync_all()
}

#[cfg(test)]
mod tests {
    use std::fs::Permissions;

    use super::*;
    use crate::commands::mcp_accounts::AccountSet;
    use crate::commands::mcp_clients::ClientSet;

    fn users_folder(mode: u32) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        // Set explicitly: the mode a new folder gets is tempfile's choice.
        std::fs::set_permissions(dir.path(), Permissions::from_mode(mode)).unwrap();
        dir
    }

    fn mode_of(path: &Path) -> u32 {
        std::fs::metadata(path).unwrap().permissions().mode() & 0o7777
    }

    fn names_in(dir: &Path) -> Vec<String> {
        let mut names: Vec<_> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        names
    }

    /// The message of a folder that must be refused, by both ways in.
    fn refusal(dir: &Path) -> String {
        let open = format!("{:#}", UsersDir::open(dir).err().unwrap());
        let read_only = format!("{:#}", UsersDir::read_only(dir).err().unwrap());
        assert_eq!(open, read_only);
        open
    }

    #[test]
    fn the_daemon_reads_the_password_file_the_command_writes() {
        let dir = users_folder(0o750);
        let users = UsersDir::open(dir.path()).unwrap();
        users
            .write_password("laptop", &Password::new("first-s3cret"))
            .unwrap();
        users
            .write_password("laptop", &Password::new("second-s3cret"))
            .unwrap();
        let path = users.password_path("laptop");
        // Review Focus 1: chmod ignores the umask, so this holds under any umask.
        assert_eq!(mode_of(&path), 0o640);
        assert_eq!(std::fs::metadata(&path).unwrap().gid(), users.gid());
        let clients =
            ClientSet::from_entries(vec![("laptop".into(), ClientTier::Read, "t".into())])
                .with_account("laptop", "laptop");
        let set = AccountSet::load(&clients, Some(dir.path()), true).unwrap();
        assert_eq!(
            set.for_client("laptop").unwrap().password.expose(),
            "second-s3cret"
        );
        // No temporary file is left behind.
        assert_eq!(names_in(dir.path()), [".lock", "laptop.password"]);
        assert!(users.remove_password("laptop").unwrap());
        assert!(!users.remove_password("laptop").unwrap());
        assert_eq!(names_in(dir.path()), [".lock"]);
    }

    #[test]
    fn a_second_command_cannot_take_the_lock() {
        let dir = users_folder(0o750);
        let first = UsersDir::open(dir.path()).unwrap();
        assert_eq!(mode_of(&dir.path().join(".lock")), 0o600);
        let m = format!("{:#}", UsersDir::open(dir.path()).err().unwrap());
        assert_eq!(
            m,
            format!(
                "another hades user command holds the lock on {}",
                dir.path().display()
            )
        );
        UsersDir::read_only(dir.path()).unwrap();
        // A child process that is starting holds a copy of the lock file for a
        // moment. It must not keep the lock once the command has let go.
        let copy = first.lock.as_ref().unwrap().try_clone().unwrap();
        drop(first);
        UsersDir::open(dir.path()).unwrap();
        drop(copy);
        // The lock file stays: removing it would let two commands lock two files.
        assert_eq!(names_in(dir.path()), [".lock"]);
    }

    #[test]
    fn a_users_folder_that_is_missing_linked_or_open_to_others_is_refused() {
        let root = tempfile::tempdir().unwrap();
        let missing = root.path().join("absent");
        assert_eq!(
            refusal(&missing),
            format!(
                "users folder {} is missing: make it root-owned, group hades, mode 0750 \
                 (deploy/systemd/README.md)",
                missing.display()
            )
        );
        assert!(!missing.exists(), "the command never makes the folder");

        // The target alone would pass, so only the link is at fault.
        let good = users_folder(0o750);
        UsersDir::read_only(good.path()).unwrap();
        let link = root.path().join("linked");
        std::os::unix::fs::symlink(good.path(), &link).unwrap();
        // A trailing slash makes lstat follow the link, so it is tried too.
        for path in [link.clone(), PathBuf::from(format!("{}/", link.display()))] {
            let m = refusal(&path);
            assert!(m.contains(link.to_str().unwrap()), "{m}");
            assert!(m.contains("not a directory"), "{m}");
        }

        let open = users_folder(0o755);
        let m = refusal(open.path());
        assert!(m.contains(open.path().to_str().unwrap()), "{m}");
        assert!(m.contains("others"), "{m}");
        // A refused folder is left as it was, with no lock file in it.
        assert!(names_in(open.path()).is_empty());
        assert!(names_in(good.path()).is_empty());
    }

    #[test]
    fn a_token_file_is_new_private_and_never_overwritten() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("laptop.token");
        let token = Password::new("first-t0ken");
        assert_eq!(token_file_hash(&path).unwrap(), None);
        write_token_file(&path, &token).unwrap();
        assert_eq!(mode_of(&path), 0o600);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "first-t0ken\n");
        assert_eq!(token_file_hash(&path).unwrap(), Some(sha256_hex(&token)));

        let second = Password::new("second-t0ken");
        let m = format!("{:#}", write_token_file(&path, &second).unwrap_err());
        assert!(m.contains(path.to_str().unwrap()), "{m}");
        assert!(!m.contains("t0ken"), "{m}");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "first-t0ken\n");

        // Through a link, to a file that exists and to one that does not.
        let absent = dir.path().join("absent");
        for target in [&path, &absent] {
            let link = dir.path().join("link");
            std::os::unix::fs::symlink(target, &link).unwrap();
            assert!(write_token_file(&link, &second).is_err());
            std::fs::remove_file(&link).unwrap();
        }
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "first-t0ken\n");
        assert!(!absent.exists());

        // An empty token would hash to a value that an empty bearer matches.
        std::fs::write(&path, "\n").unwrap();
        assert!(token_file_hash(&path).is_err());
    }

    #[test]
    fn a_setup_record_round_trips_and_holds_no_secret() {
        let dir = users_folder(0o750);
        let users = UsersDir::open(dir.path()).unwrap();
        let record = SetupRecord {
            format: RECORD_FORMAT.into(),
            name: "laptop".into(),
            database: Some("laptop_kb".into()),
            tier: ClientTier::Read,
            schema_sha256: None,
            setup_id: "00ff".into(),
            next: AddStep::PasswordFile,
            in_flight: true,
            token_sha256: Some(sha256_hex(&Password::new("fake-t0ken"))),
        };
        assert_eq!(users.record("laptop").unwrap(), None);
        users.save_record(&record).unwrap();
        assert_eq!(users.record("laptop").unwrap(), Some(record.clone()));
        let path = dir.path().join("laptop.setup.json");
        assert_eq!(mode_of(&path), 0o600);

        // Every field there is, so a new one that holds a secret is noticed.
        let raw = std::fs::read_to_string(&path).unwrap();
        assert!(!raw.contains("fake-t0ken"), "{raw}");
        let json: serde_json::Value = serde_json::from_str(&raw).unwrap();
        let mut fields: Vec<_> = json.as_object().unwrap().keys().cloned().collect();
        fields.sort();
        assert_eq!(
            fields,
            [
                "database",
                "format",
                "in_flight",
                "name",
                "next",
                "schema_sha256",
                "setup_id",
                "tier",
                "token_sha256"
            ]
        );
        assert_eq!(json["next"], "password_file");

        // The password file beside it is not a record.
        users
            .write_password("laptop", &Password::new("fake-s3cret"))
            .unwrap();
        assert_eq!(users.records().unwrap(), std::slice::from_ref(&record));

        let other = raw.replace(RECORD_FORMAT, "x");
        std::fs::write(dir.path().join("reader.setup.json"), other).unwrap();
        for m in [
            format!("{:#}", users.record("reader").unwrap_err()),
            format!("{:#}", users.records().unwrap_err()),
        ] {
            assert!(
                m.contains("reader.setup.json") && m.contains(RECORD_FORMAT),
                "{m}"
            );
        }

        assert!(users.remove_record("laptop").unwrap());
        assert!(!users.remove_record("laptop").unwrap());
        assert_eq!(users.record("laptop").unwrap(), None);
    }

    #[test]
    fn a_file_mode_is_set_and_never_left_to_the_umask() {
        // Review Focus 1. A mode given only when the file is made loses the bits
        // the umask names, so 0666 survives only a chmod.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("file");
        write_atomic(&path, b"x", 0o666, None, None).unwrap();
        assert_eq!(mode_of(&path), 0o666);
        assert_eq!(names_in(dir.path()), ["file"]);
    }

    #[test]
    fn a_failed_check_leaves_the_old_file_and_no_new_one() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("file");
        write_atomic(&path, b"old", 0o640, None, None).unwrap();
        let err = write_atomic_checked(&path, b"new", 0o600, None, None, |new| {
            // The check sees the finished file: its content and its mode.
            assert_eq!(new.parent(), path.parent());
            assert_eq!(std::fs::read(new).unwrap(), b"new");
            assert_eq!(mode_of(new), 0o600);
            anyhow::bail!("the check said no")
        })
        .unwrap_err();
        assert!(format!("{err:#}").contains("the check said no"), "{err:#}");
        assert_eq!(std::fs::read(&path).unwrap(), b"old");
        assert_eq!(mode_of(&path), 0o640);
        assert_eq!(names_in(dir.path()), ["file"]);
    }
}
