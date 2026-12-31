//! The files `hades user` keeps (s35): the users folder, with its lock, its
//! password files, its setup and rotation records and its records of databases
//! that have no owner, and the token file the operator names.
//!
//! A file that is replaced is written whole beside its path and renamed into
//! place, so a reader sees the old file or the new one and never a part. Every
//! mode is set by chmod after the file is made: a mode given at creation loses
//! the bits the operator's umask names. No message here carries a password or
//! a token.

use std::fs::{File, Metadata, OpenOptions, Permissions, TryLockError};
use std::io::{ErrorKind, Read, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt, fchown};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow};
use hades_core::config::{Password, open_password_file};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use super::mcp_clients::{ClientTier, valid_name};
use super::mcp_server::is_valid_db_name;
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
    /// ArangoDB's id of the database that this setup made, there from the step
    /// after [`AddStep::Database`] on. One that was dropped and made again under
    /// the name has another, and until the mark is written nothing else tells
    /// the two apart (s35).
    #[serde(default)]
    pub database_id: Option<String>,
    pub tier: ClientTier,
    pub schema_sha256: Option<String>,
    /// The shared account that this setup shuts out of the database. A second
    /// run under another one would leave the database open to that one.
    pub service_account: String,
    /// `random_hex(16)`, also written into the mark.
    pub setup_id: String,
    /// The first step that is not acknowledged.
    pub next: AddStep,
    /// The request of `next` was sent, or is about to be.
    pub in_flight: bool,
    pub token_sha256: Option<String>,
    /// The certificate that was made with that token, and its stated end date
    /// (g9). They change with the token, in one save, or the entry could get two
    /// halves that do not work together. Absent in a record from before g9.
    #[serde(default)]
    pub cert_sha256: Option<String>,
    #[serde(default)]
    pub cert_not_after: Option<String>,
}

pub const RECORD_FORMAT: &str = "hades-user-setup-v1";

const RECORD_SUFFIX: &str = ".setup.json";

/// A database whose user was removed. It is the only file that still names the
/// database, and `user transfer` opens none that no file names (s35).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LeftDatabase {
    /// [`LEFT_FORMAT`]. Any other value is refused on read.
    pub format: String,
    pub database: String,
    /// The mark's, so that a database made later under the name is told apart.
    pub setup_id: String,
    pub removed_user: String,
    pub removed_at: String,
}

pub const LEFT_FORMAT: &str = "hades-user-left-v1";

const LEFT_SUFFIX: &str = ".left.json";

/// The certificate and token that `user rotate --identity-dir` made, saved
/// before their folder is written and removed after the clients file is (g9).
///
/// Without it, the folder of a rotation that stopped looks like the folder of a
/// pair that was rotated out, and that one must never come back into force. It
/// holds no secret.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RotationRecord {
    /// [`ROTATION_FORMAT`]. Any other value is refused on read.
    pub format: String,
    pub name: String,
    /// The `token_sha256` of the entry when the pair was made. Once the entry
    /// holds another token, the pair is out of date for good: it was in force
    /// and replaced, or something newer took its place.
    pub replaces_token_sha256: String,
    pub token_sha256: String,
    pub cert_sha256: String,
    pub cert_not_after: String,
}

pub const ROTATION_FORMAT: &str = "hades-user-rotation-v1";

const ROTATION_SUFFIX: &str = ".rotate.json";
const LOCK_FILE: &str = ".lock";
/// The ending of the new file a write makes beside its target.
const NEW_SUFFIX: &str = ".new";
/// The random bytes in that file's name.
const NEW_ID_BYTES: usize = 8;

/// The folder of password files, checked, and locked when it was opened to be
/// changed.
#[derive(Debug)]
pub struct UsersDir {
    dir: PathBuf,
    gid: u32,
    /// The user this command runs as. It owns the folder and every record.
    me: u32,
    lock: Option<File>,
}

impl UsersDir {
    /// Check the folder and take the lock on `<dir>/.lock`. Then remove the new
    /// files that a killed command left, which may hold a password.
    pub fn open(dir: &Path) -> Result<Self> {
        let mut users = Self::read_only(dir)?;
        users.lock = Some(take_lock(&users.dir)?);
        // Only under the lock: without it, such a file may be one that another
        // command is about to rename.
        remove_leftovers(&users.dir)?;
        Ok(users)
    }

    /// Check the folder and take no lock. For `user list`.
    ///
    /// Only for `hades user`, whose user owns the folder. The daemon reads the
    /// password files as another user, and never comes through here.
    pub fn read_only(dir: &Path) -> Result<Self> {
        Self::read_only_as(dir, effective_uid()?)
    }

    /// [`Self::read_only`] for a command that runs as user `me`.
    fn read_only_as(dir: &Path, me: u32) -> Result<Self> {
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
        // The folder's group is the daemon's. Whoever can write here can plant a
        // setup record, the proof that `user add` made an account. That is the
        // folder's owner too, so it must be the user who runs this command.
        check_writers(
            &at(),
            meta.uid(),
            meta.mode(),
            me,
            "make it root-owned, group hades, mode 0750 (deploy/systemd/README.md)",
        )?;
        let gid = meta.gid();
        Ok(Self {
            dir,
            gid,
            me,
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

    /// The path `AccountSet::load` reads for `account`. It only builds the path
    /// and does not check the name: the methods that touch the file do.
    pub fn password_path(&self, account: &str) -> PathBuf {
        self.dir.join(format!("{account}.password"))
    }

    pub fn write_password(&self, account: &str, password: &Password) -> Result<()> {
        check_name(account)?;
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
        check_name(account)?;
        remove_file(&self.password_path(account))
    }

    /// The setup record of `name`, or `None` when there is none. A record that
    /// names another user is refused: a copied file would have `user add`
    /// continue a setup that is not this user's.
    pub fn record(&self, name: &str) -> Result<Option<SetupRecord>> {
        check_name(name)?;
        let path = self.record_path(name);
        let record: Option<SetupRecord> =
            read_record("setup record", &path, RECORD_FORMAT, self.me)?;
        if let Some(record) = &record {
            anyhow::ensure!(
                record.name == name,
                "setup record {} names another user, not '{name}'",
                path.display()
            );
        }
        Ok(record)
    }

    pub fn save_record(&self, record: &SetupRecord) -> Result<()> {
        // The name may come from a file's content, not only from the operator.
        check_name(&record.name)?;
        let mut content = serde_json::to_vec_pretty(record)?;
        content.push(b'\n');
        write_atomic(&self.record_path(&record.name), &content, 0o600, None, None)
    }

    /// True when there was a record to remove.
    pub fn remove_record(&self, name: &str) -> Result<bool> {
        check_name(name)?;
        remove_file(&self.record_path(name))
    }

    /// The rotation record of `name`, or `None` when there is none. As with a
    /// setup record, one that names another user is refused.
    pub fn rotation_record(&self, name: &str) -> Result<Option<RotationRecord>> {
        check_name(name)?;
        let path = self.rotation_path(name);
        // Every rotation of the user reads it, so a damaged one blocks them all.
        let record: Option<RotationRecord> =
            read_record("rotation record", &path, ROTATION_FORMAT, self.me).with_context(|| {
                format!(
                    "the rotation record {} cannot be used. If it is damaged, remove it by hand. \
                     The folder of a rotation that stopped is then not used",
                    path.display()
                )
            })?;
        if let Some(record) = &record {
            anyhow::ensure!(
                record.name == name,
                "rotation record {} names another user, not '{name}'",
                path.display()
            );
        }
        Ok(record)
    }

    pub fn save_rotation_record(&self, record: &RotationRecord) -> Result<()> {
        check_name(&record.name)?;
        let mut content = serde_json::to_vec_pretty(record)?;
        content.push(b'\n');
        let path = self.rotation_path(&record.name);
        write_atomic(&path, &content, 0o600, None, None)
    }

    /// True when there was a record to remove.
    pub fn remove_rotation_record(&self, name: &str) -> Result<bool> {
        check_name(name)?;
        remove_file(&self.rotation_path(name))
    }

    /// Every setup record in the folder, in the order of their names.
    ///
    /// One that cannot be used is an error in its place, not skipped: skipping
    /// it would hide a setup that stopped part way, with an account nobody
    /// finished. The outermost message of that error names the file and repeats
    /// nothing that is in it.
    pub fn records(&self) -> Result<Vec<Result<SetupRecord>>> {
        self.every(RECORD_SUFFIX, |name| {
            check_name(name)
                .map_err(|e| anyhow!("setup record {}: {e}", self.record_path(name).display()))?;
            self.record(name)
        })
    }

    /// Every left-database record in the folder, as [`Self::records`] gives the
    /// setup records.
    pub fn left_databases(&self) -> Result<Vec<Result<LeftDatabase>>> {
        self.every(LEFT_SUFFIX, |database| {
            check_database_name(database).map_err(|e| {
                let path = self.left_path(database);
                anyhow!("left-database record {}: {e}", path.display())
            })?;
            self.left_database(database)
        })
    }

    /// `read` for each file whose name ends in `suffix`, given the name without
    /// it.
    fn every<T>(
        &self,
        suffix: &str,
        read: impl Fn(&str) -> Result<Option<T>>,
    ) -> Result<Vec<Result<T>>> {
        let cannot = || format!("users folder {} cannot be listed", self.dir.display());
        let mut names = Vec::new();
        for entry in std::fs::read_dir(&self.dir).with_context(cannot)? {
            // Lossy, so that `read` refuses a name that is not UTF-8.
            let file = entry.with_context(cannot)?.file_name();
            if let Some(name) = file.to_string_lossy().strip_suffix(suffix) {
                names.push(name.to_string());
            }
        }
        names.sort();
        // `user list` takes no lock, so a record may go between the listing and
        // the read. That one is finished, not an error.
        Ok(names
            .iter()
            .filter_map(|name| read(name).transpose())
            .collect())
    }

    /// The record of `database`, or `None` when there is none. As with a setup
    /// record, one that names another database is refused.
    pub fn left_database(&self, database: &str) -> Result<Option<LeftDatabase>> {
        check_database_name(database)?;
        let path = self.left_path(database);
        let left: Option<LeftDatabase> =
            read_record("left-database record", &path, LEFT_FORMAT, self.me)?;
        if let Some(left) = &left {
            anyhow::ensure!(
                left.database == database,
                "left-database record {} names another database, not '{database}'",
                path.display()
            );
        }
        Ok(left)
    }

    /// One for each database: a newer one replaces it.
    pub fn save_left_database(&self, left: &LeftDatabase) -> Result<()> {
        check_database_name(&left.database)?;
        let mut content = serde_json::to_vec_pretty(left)?;
        content.push(b'\n');
        write_atomic(&self.left_path(&left.database), &content, 0o600, None, None)
    }

    /// True when there was a record to remove.
    pub fn remove_left_database(&self, database: &str) -> Result<bool> {
        check_database_name(database)?;
        remove_file(&self.left_path(database))
    }

    fn record_path(&self, name: &str) -> PathBuf {
        self.dir.join(format!("{name}{RECORD_SUFFIX}"))
    }

    fn rotation_path(&self, name: &str) -> PathBuf {
        self.dir.join(format!("{name}{ROTATION_SUFFIX}"))
    }

    fn left_path(&self, database: &str) -> PathBuf {
        self.dir.join(format!("{database}{LEFT_SUFFIX}"))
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

/// Refuse `what`, a file or folder that `hades user` trusts, when anyone but
/// user `me`, who runs the command, could have written it (s35). `fix` says what
/// to do about it.
///
/// The owner is checked and not only the mode, because an owner writes whatever
/// the mode says: it can change the mode. The numbers are parameters so that a
/// test needs no file of another user, which only root can make.
pub(crate) fn check_writers(what: &str, owner: u32, mode: u32, me: u32, fix: &str) -> Result<()> {
    // What root owns has the owner it should have. Most likely the operator left
    // out `sudo`, and `fix` would have them change a file that is right.
    let advice = if owner == 0 {
        "run this command as root"
    } else {
        fix
    };
    anyhow::ensure!(
        owner == me,
        "{what} is owned by user id {owner}, and this command, which is meant to run as root, \
         runs as user id {me}: {advice}"
    );
    anyhow::ensure!(
        mode & 0o022 == 0,
        "{what} can be written by more than its owner: {fix}"
    );
    Ok(())
}

/// The user this command runs as.
///
/// From `/proc`, because the standard library has no call for it, and `libc`,
/// which has one, is only a dev-dependency of this crate (s35).
pub(crate) fn effective_uid() -> Result<u32> {
    const STATUS: &str = "/proc/self/status";
    let status =
        std::fs::read_to_string(STATUS).with_context(|| format!("{STATUS} cannot be read"))?;
    effective_uid_in(&status).with_context(|| format!("{STATUS} does not name the effective user"))
}

/// The `Uid:` line holds the real, effective, saved and file system user.
fn effective_uid_in(status: &str) -> Option<u32> {
    let uids = status.lines().find_map(|line| line.strip_prefix("Uid:"))?;
    uids.split_whitespace().nth(1)?.parse().ok()
}

/// Refuse a name that is not a user name, before a path is built from it: `../x`
/// or `/x` would have root write, read or remove a file outside the folder. The
/// value is not repeated, since a secret may have been pasted in its place.
pub(crate) fn check_name(name: &str) -> Result<()> {
    anyhow::ensure!(
        valid_name(name),
        "that is not a user name: a name is 1 to 32 characters of a-z, 0-9, '-' and '_', \
         starting with a letter or digit"
    );
    Ok(())
}

/// Refuse a name that `user add` would not give a database: before a path is
/// built from it, as [`check_name`] does, and before a system database is
/// touched. Stricter than the clients file: a leading '_' is a system database.
pub(crate) fn check_database_name(database: &str) -> Result<()> {
    anyhow::ensure!(
        is_valid_db_name(database) && database.starts_with(|c: char| c.is_ascii_alphabetic()),
        "that is not a name for a user database: it is 1 to 64 characters of A-Z, a-z, 0-9, '-' \
         and '_', starting with a letter"
    );
    Ok(())
}

/// Remove the new files that killed writes left in `dir`. One that cannot be
/// removed is an error that names it, because it may hold a password.
fn remove_leftovers(dir: &Path) -> Result<()> {
    let cannot = || format!("users folder {} cannot be listed", dir.display());
    for entry in std::fs::read_dir(dir).with_context(cannot)? {
        let entry = entry.with_context(cannot)?;
        let name = entry.file_name();
        // Neither this type nor the removal follows a link.
        let kind = entry.file_type().with_context(cannot)?;
        if !(kind.is_file() || kind.is_symlink()) || !name.to_str().is_some_and(is_temporary_name) {
            continue;
        }
        remove_file(&entry.path())
            .context("a stopped command left a file that may hold a password")?;
        tracing::warn!(file = %entry.path().display(), "removed a file that a stopped command left");
    }
    Ok(())
}

/// The name of the new file that a write to `target` makes: hidden, and with an
/// ending no reader of the folder looks for.
pub(crate) fn temporary_name(target: &str) -> Result<String> {
    Ok(format!(
        ".{target}.{}{NEW_SUFFIX}",
        random_hex(NEW_ID_BYTES)?
    ))
}

/// True for exactly the names [`temporary_name`] makes.
fn is_temporary_name(name: &str) -> bool {
    name.strip_prefix('.')
        .and_then(|rest| rest.strip_suffix(NEW_SUFFIX))
        .and_then(|rest| rest.rsplit_once('.'))
        .is_some_and(|(target, id)| {
            !target.is_empty()
                && id.len() == 2 * NEW_ID_BYTES
                && id
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        })
}

/// The lock file is made once and never removed: a command that removed it
/// would let the next two lock two different files.
///
/// One that is there is opened like a password file, which follows no link and
/// waits on no FIFO, and its kind is checked on that handle (s35). It is opened
/// to be read: the lock does not need more, and nothing is written into it.
fn take_lock(dir: &Path) -> Result<File> {
    let path = dir.join(LOCK_FILE);
    let cannot = || format!("lock file {} cannot be opened", path.display());
    let file = match new_private_file(&path) {
        Ok(file) => file,
        Err(e) if e.kind() == ErrorKind::AlreadyExists => {
            match open_password_file(&path).with_context(cannot)? {
                Some(file) if file.metadata().with_context(cannot)?.is_file() => file,
                _ => anyhow::bail!(
                    "lock file {} is not a regular file: if no `hades user` command is running, \
                     remove what has that name by hand",
                    path.display()
                ),
            }
        }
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

/// The record in `path`, or `None` when there is no file. `what` names its kind.
///
/// One that user `me` did not write is refused. The folder's own check says who
/// can put a record there now, and not who could before the operator changed the
/// owner of the folder (s35).
fn read_record<T: DeserializeOwned>(
    what: &str,
    path: &Path,
    want: &str,
    me: u32,
) -> Result<Option<T>> {
    let at = || format!("{what} {}", path.display());
    let Some((raw, meta)) = read_regular(what, path)? else {
        return Ok(None);
    };
    // No chown is offered: that would make a planted record this command's own.
    check_writers(
        &at(),
        meta.uid(),
        meta.mode(),
        me,
        "do not trust what it says. Find out who wrote it, then remove it by hand",
    )?;
    let invalid = || format!("{} is not valid", at());
    // The format is checked before the fields: a record of another version may
    // have other fields, and the version is what the operator must hear about.
    let value: serde_json::Value = serde_json::from_str(&raw).with_context(invalid)?;
    let format = value.get("format").and_then(|f| f.as_str());
    anyhow::ensure!(
        format == Some(want),
        "{} does not have the format {want}, the only one this version reads",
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

/// The text of the regular file `path` and its metadata, or `None` when nothing
/// is there. `what` names its kind.
///
/// Checked and read through one handle that follows no link and waits on no
/// FIFO, like a password file: root reads the path that an operator typed (s35).
pub(crate) fn read_regular(what: &str, path: &Path) -> Result<Option<(String, Metadata)>> {
    let at = || format!("{what} {}", path.display());
    let cannot = || format!("{} cannot be read", at());
    let opened = match open_password_file(path) {
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        opened => opened.with_context(cannot)?,
    };
    if let Some(mut file) = opened {
        let meta = file.metadata().with_context(cannot)?;
        if meta.is_file() {
            let mut raw = String::new();
            file.read_to_string(&mut raw).with_context(cannot)?;
            return Ok(Some((raw, meta)));
        }
    }
    anyhow::bail!("{} is not a regular file", at())
}

/// The `token_sha256` of the token in `path`, or `None` when there is no file.
pub fn token_file_hash(path: &Path) -> Result<Option<String>> {
    // Its owner is not checked: a token counts only when its hash is the one in
    // the setup record, and another user cannot make a file that has it (s35).
    let Some((raw, _)) = read_regular("token file", path)? else {
        return Ok(None);
    };
    let token = raw.strip_suffix('\n').unwrap_or(&raw);
    // The hash of nothing is a valid hash, and a client entry that held it
    // would accept an empty token.
    anyhow::ensure!(!token.is_empty(), "token file {} is empty", path.display());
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
    let new = path.with_file_name(temporary_name(&name.to_string_lossy())?);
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
pub(crate) fn new_private_file(path: &Path) -> std::io::Result<File> {
    private_file_with(path, mode_of_open)
}

/// [`new_private_file`], with the way its mode is read back.
fn private_file_with(
    path: &Path,
    read_mode: impl FnOnce(&File) -> std::io::Result<u32>,
) -> std::io::Result<File> {
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)?;
    let kept = file
        .set_permissions(Permissions::from_mode(0o600))
        .and_then(|()| read_mode(&file))
        .and_then(|kept| check_mode(kept, 0o600, path));
    if let Err(e) = kept {
        // Empty, and never handed out.
        let _ = std::fs::remove_file(path);
        return Err(e);
    }
    Ok(file)
}

/// Give the open `file` at `path` exactly `mode`, or fail.
pub(crate) fn set_mode(file: &File, path: &Path, mode: u32) -> std::io::Result<()> {
    file.set_permissions(Permissions::from_mode(mode))?;
    check_mode(mode_of_open(file)?, mode, path)
}

fn mode_of_open(file: &File) -> std::io::Result<u32> {
    Ok(file.metadata()?.mode())
}

/// Whether the mode that was set is there. Some filesystems, vfat among them,
/// answer the change with success and keep the mode of the mount, which can let
/// every local user read the file (g9).
fn check_mode(kept: u32, want: u32, path: &Path) -> std::io::Result<()> {
    let kept = kept & 0o7777;
    if kept == want {
        return Ok(());
    }
    Err(std::io::Error::other(format!(
        "the filesystem does not keep file modes: {} has mode {kept:04o} and not {want:04o}. \
         Name a path on another filesystem",
        path.display()
    )))
}

/// Remove the unfinished file `path` after `error`. When that fails too, the
/// error names the file, because it may hold a secret.
pub(crate) fn discard(path: &Path, error: anyhow::Error) -> anyhow::Error {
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
pub(crate) fn sync_folder_of(path: &Path) -> std::io::Result<()> {
    File::open(folder_of(path))?.sync_all()
}

/// The folder that holds `path`.
pub(crate) fn folder_of(path: &Path) -> &Path {
    match path.parent() {
        // A bare file name has the empty path as its parent.
        Some(parent) if parent != Path::new("") => parent,
        _ => Path::new("."),
    }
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

    fn record_of(name: &str) -> SetupRecord {
        SetupRecord {
            format: RECORD_FORMAT.into(),
            name: name.into(),
            database: Some("laptop_kb".into()),
            database_id: Some("4711".into()),
            tier: ClientTier::Read,
            schema_sha256: None,
            service_account: "hades".into(),
            setup_id: "00ff".into(),
            next: AddStep::PasswordFile,
            in_flight: true,
            token_sha256: Some(sha256_hex(&Password::new("fake-t0ken"))),
            cert_sha256: Some("c".repeat(64)),
            cert_not_after: Some("2029-03-28".into()),
        }
    }

    /// A setup that stopped before the update that added the certificate must
    /// still be finished after it (g9). The text is what that version wrote.
    #[test]
    fn a_record_from_before_the_certificates_still_reads() {
        let dir = users_folder(0o750);
        let users = UsersDir::open(dir.path()).unwrap();
        let path = dir.path().join("laptop.setup.json");
        let old = r#"{
  "format": "hades-user-setup-v1",
  "name": "laptop",
  "database": "laptop_kb",
  "database_id": "4711",
  "tier": "read",
  "schema_sha256": null,
  "service_account": "hades",
  "setup_id": "00ff",
  "next": "password_file",
  "in_flight": true,
  "token_sha256": null
}
"#;
        std::fs::write(&path, old).unwrap();
        std::fs::set_permissions(&path, Permissions::from_mode(0o600)).unwrap();
        let want = SetupRecord {
            token_sha256: None,
            cert_sha256: None,
            cert_not_after: None,
            ..record_of("laptop")
        };
        assert_eq!(users.record("laptop").unwrap(), Some(want));
    }

    /// The setup records, or the first error among them.
    fn all_records(users: &UsersDir) -> Result<Vec<SetupRecord>> {
        users.records()?.into_iter().collect()
    }

    /// True when the tests run as root, whom no file mode stops.
    fn is_root(dir: &Path) -> bool {
        std::fs::metadata(dir).unwrap().uid() == 0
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

    /// On a thread, so a version that waits for a reader of the FIFO fails this
    /// test instead of stopping the run (s35).
    #[test]
    fn a_lock_that_is_not_a_regular_file_is_refused() {
        for kind in ["fifo", "link", "dangling", "folder"] {
            let (dir, elsewhere) = (users_folder(0o750), tempfile::tempdir().unwrap());
            let (lock, target) = (dir.path().join(".lock"), elsewhere.path().join("target"));
            match kind {
                "link" => {
                    std::fs::write(&target, "").unwrap();
                    std::os::unix::fs::symlink(&target, &lock).unwrap();
                }
                "dangling" => std::os::unix::fs::symlink(&target, &lock).unwrap(),
                "fifo" => {
                    let c_path = std::ffi::CString::new(lock.to_str().unwrap()).unwrap();
                    // SAFETY: `c_path` is a valid NUL-terminated string for the
                    // whole call.
                    assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);
                }
                _ => std::fs::create_dir(&lock).unwrap(),
            }
            let (send, receive) = std::sync::mpsc::channel();
            let path = dir.path().to_path_buf();
            std::thread::spawn(move || {
                let _ = send.send(UsersDir::open(&path).err().map(|e| format!("{e:#}")));
            });
            let refused = receive
                .recv_timeout(std::time::Duration::from_secs(10))
                .unwrap_or_else(|_| panic!("{kind}: the open of the lock file waited"));
            let want = format!(
                "lock file {} is not a regular file: if no `hades user` command is running, \
                 remove what has that name by hand",
                lock.display()
            );
            assert_eq!(refused.as_deref(), Some(want.as_str()), "{kind}");
            // Nothing is removed, and nothing is made where the link points.
            assert!(std::fs::symlink_metadata(&lock).is_ok(), "{kind}");
            assert_eq!(target.exists(), kind == "link", "{kind}");
        }
    }

    #[test]
    fn a_lock_file_that_is_there_is_kept_and_locked() {
        let dir = users_folder(0o750);
        let lock = dir.path().join(".lock");
        std::fs::write(&lock, "").unwrap();
        let before = std::fs::metadata(&lock).unwrap().ino();
        let first = UsersDir::open(dir.path()).unwrap();
        // The same file, so two commands cannot lock two of them.
        assert_eq!(std::fs::metadata(&lock).unwrap().ino(), before);
        let m = format!("{:#}", UsersDir::open(dir.path()).err().unwrap());
        assert!(
            m.contains("another hades user command holds the lock"),
            "{m}"
        );
        drop(first);
        UsersDir::open(dir.path()).unwrap();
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

    /// Some filesystems answer a change of the mode with success and keep their
    /// own, which lets every local user read the file (g9). None is mounted for
    /// a test, so the mode that is read back is made up here.
    #[test]
    fn a_file_whose_mode_is_not_kept_is_removed_before_it_holds_anything() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("laptop.token");
        for kept in [0o755, 0o644, 0o700, 0o4600] {
            let file = private_file_with(&path, |_| Ok(0o100_000 | kept));
            let m = file.unwrap_err().to_string();
            assert!(m.contains("the filesystem does not keep file modes"), "{m}");
            assert!(m.contains(path.to_str().unwrap()), "{m}");
            assert!(names_in(dir.path()).is_empty());
        }
        new_private_file(&path).unwrap();
        assert_eq!(mode_of(&path), 0o600);

        let folder = std::fs::File::open(dir.path()).unwrap();
        set_mode(&folder, dir.path(), 0o700).unwrap();
        assert_eq!(mode_of(dir.path()), 0o700);
        assert!(check_mode(0o40_755, 0o700, dir.path()).is_err());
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

    /// On a thread, so a version that waits for a writer fails this test
    /// instead of stopping the run (s35).
    #[test]
    fn a_token_path_that_is_not_a_regular_file_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let [target, link, dangling, fifo] =
            ["target", "link", "dangling", "fifo"].map(|name| dir.path().join(name));
        std::fs::write(&target, "linked-t0ken\n").unwrap();
        std::os::unix::fs::symlink(&target, &link).unwrap();
        std::os::unix::fs::symlink(dir.path().join("absent"), &dangling).unwrap();
        let c_path = std::ffi::CString::new(fifo.to_str().unwrap()).unwrap();
        // SAFETY: `c_path` is a valid NUL-terminated string for the whole call.
        assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);
        for path in [link, dangling, fifo, dir.path().to_path_buf()] {
            let shown = path.display().to_string();
            let (send, receive) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                let _ = send.send(token_file_hash(&path).map_err(|e| format!("{e:#}")));
            });
            let answer = receive
                .recv_timeout(std::time::Duration::from_secs(10))
                .unwrap_or_else(|_| panic!("the read of {shown} waited"));
            assert_eq!(
                answer.unwrap_err(),
                format!("token file {shown} is not a regular file")
            );
        }
    }

    #[test]
    fn a_rotation_record_round_trips_and_is_held_to_the_rules_of_the_others() {
        let dir = users_folder(0o750);
        let users = UsersDir::open(dir.path()).unwrap();
        let record = RotationRecord {
            format: ROTATION_FORMAT.into(),
            name: "laptop".into(),
            replaces_token_sha256: "a".repeat(64),
            token_sha256: "b".repeat(64),
            cert_sha256: "c".repeat(64),
            cert_not_after: "2029-03-28".into(),
        };
        assert_eq!(users.rotation_record("laptop").unwrap(), None);
        assert!(!users.remove_rotation_record("laptop").unwrap());
        users.save_rotation_record(&record).unwrap();
        assert_eq!(
            users.rotation_record("laptop").unwrap(),
            Some(record.clone())
        );
        let path = dir.path().join("laptop.rotate.json");
        assert_eq!(mode_of(&path), 0o600);
        // It is neither of the other two kinds.
        assert!(users.records().unwrap().is_empty());
        assert!(users.left_databases().unwrap().is_empty());

        // Every field there is, so a new one that holds a secret is noticed.
        let raw = std::fs::read_to_string(&path).unwrap();
        let json: serde_json::Value = serde_json::from_str(&raw).unwrap();
        let mut fields: Vec<_> = json.as_object().unwrap().keys().cloned().collect();
        fields.sort();
        assert_eq!(
            fields,
            [
                "cert_not_after",
                "cert_sha256",
                "format",
                "name",
                "replaces_token_sha256",
                "token_sha256"
            ]
        );

        // Copies, for the mode.
        let reader = dir.path().join("reader.rotate.json");
        std::fs::copy(&path, &reader).unwrap();
        let m = format!("{:#}", users.rotation_record("reader").unwrap_err());
        assert!(m.contains("names another user, not 'reader'"), "{m}");
        for (from, to, want) in [
            (ROTATION_FORMAT, "x", ROTATION_FORMAT),
            ("\"name\"", "\"x\": 1, \"name\"", "is not valid"),
        ] {
            std::fs::write(&path, raw.replace(from, to)).unwrap();
            let m = format!("{:#}", users.rotation_record("laptop").unwrap_err());
            assert!(m.contains("laptop.rotate.json") && m.contains(want), "{m}");
            // The record blocks every rotation of the user, so the way out is said.
            assert!(m.contains("remove it by hand"), "{m}");
        }
        std::fs::write(&path, &raw).unwrap();
        std::fs::set_permissions(&path, Permissions::from_mode(0o660)).unwrap();
        let m = format!("{:#}", users.rotation_record("laptop").unwrap_err());
        assert!(m.contains("can be written by more than its owner"), "{m}");
        assert!(users.remove_rotation_record("laptop").unwrap());

        for name in ["../laptop", "Laptop", ""] {
            let bad = RotationRecord {
                name: name.into(),
                ..record.clone()
            };
            users.save_rotation_record(&bad).unwrap_err();
            users.rotation_record(name).unwrap_err();
            users.remove_rotation_record(name).unwrap_err();
        }
    }

    #[test]
    fn a_setup_record_round_trips_and_holds_no_secret() {
        let dir = users_folder(0o750);
        let users = UsersDir::open(dir.path()).unwrap();
        let record = record_of("laptop");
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
                "cert_not_after",
                "cert_sha256",
                "database",
                "database_id",
                "format",
                "in_flight",
                "name",
                "next",
                "schema_sha256",
                "service_account",
                "setup_id",
                "tier",
                "token_sha256"
            ]
        );
        assert_eq!(json["next"], "password_file");
        assert_eq!(json["service_account"], "hades");

        // The password file beside it is not a record.
        users
            .write_password("laptop", &Password::new("fake-s3cret"))
            .unwrap();
        assert_eq!(all_records(&users).unwrap(), std::slice::from_ref(&record));

        let other = raw.replace(RECORD_FORMAT, "x");
        // A copy first, for its mode: with some umasks a new file is writable by
        // its group, and that is refused before the format is read.
        let reader = dir.path().join("reader.setup.json");
        std::fs::copy(&path, &reader).unwrap();
        std::fs::write(&reader, other).unwrap();
        for m in [
            format!("{:#}", users.record("reader").unwrap_err()),
            format!("{:#}", all_records(&users).unwrap_err()),
        ] {
            assert!(
                m.contains("reader.setup.json") && m.contains(RECORD_FORMAT),
                "{m}"
            );
        }

        // One without the id still loads. `add` decides what it proves.
        let mut older = json.clone();
        older.as_object_mut().unwrap().remove("database_id");
        std::fs::write(&path, older.to_string()).unwrap();
        let read = users.record("laptop").unwrap().unwrap();
        assert_eq!(read.database_id, None);

        // Without the shared account the record is unusable: a default would
        // be a guess about which account the database is closed to.
        let mut without = json.clone();
        without.as_object_mut().unwrap().remove("service_account");
        std::fs::write(&path, without.to_string()).unwrap();
        let m = format!("{:#}", users.record("laptop").unwrap_err());
        assert!(
            m.contains("laptop.setup.json") && m.contains("service_account"),
            "{m}"
        );

        assert!(users.remove_record("laptop").unwrap());
        assert!(!users.remove_record("laptop").unwrap());
        assert_eq!(users.record("laptop").unwrap(), None);
    }

    fn left_of(database: &str) -> LeftDatabase {
        LeftDatabase {
            format: LEFT_FORMAT.into(),
            database: database.into(),
            setup_id: "00ff".into(),
            removed_user: "laptop".into(),
            removed_at: "2026-12-24T00:00:00Z".into(),
        }
    }

    #[test]
    fn a_left_database_record_round_trips() {
        let dir = users_folder(0o750);
        let users = UsersDir::open(dir.path()).unwrap();
        assert_eq!(users.left_database("Laptop_kb").unwrap(), None);
        let left = left_of("Laptop_kb");
        // Twice, as a second `user remove` does.
        users.save_left_database(&left).unwrap();
        users.save_left_database(&left).unwrap();
        assert_eq!(users.left_database("Laptop_kb").unwrap(), Some(left));
        let path = dir.path().join("Laptop_kb.left.json");
        assert_eq!(mode_of(&path), 0o600);
        // It is not a setup record.
        assert!(users.records().unwrap().is_empty());
        let all = users.left_databases().unwrap();
        assert_eq!(all.len(), 1);
        assert_eq!(all[0].as_ref().unwrap(), &left_of("Laptop_kb"));

        // A copy names another database, and another format is not read.
        std::fs::copy(&path, dir.path().join("other_kb.left.json")).unwrap();
        let m = format!("{:#}", users.left_database("other_kb").unwrap_err());
        assert!(
            m.contains("other_kb.left.json") && m.contains("another database"),
            "{m}"
        );
        let raw = std::fs::read_to_string(&path).unwrap();
        std::fs::write(&path, raw.replace(LEFT_FORMAT, "x")).unwrap();
        let m = format!("{:#}", users.left_database("Laptop_kb").unwrap_err());
        assert!(
            m.contains("Laptop_kb.left.json") && m.contains(LEFT_FORMAT),
            "{m}"
        );

        assert!(users.remove_left_database("Laptop_kb").unwrap());
        assert!(!users.remove_left_database("Laptop_kb").unwrap());
        assert_eq!(names_in(dir.path()), [".lock", "other_kb.left.json"]);
    }

    #[test]
    fn a_name_that_is_not_a_user_database_touches_nothing() {
        let root = tempfile::tempdir().unwrap();
        let folder = root.path().join("users");
        std::fs::create_dir(&folder).unwrap();
        std::fs::set_permissions(&folder, Permissions::from_mode(0o750)).unwrap();
        let users = UsersDir::open(&folder).unwrap();
        let long = "a".repeat(65);
        let bad_names = ["../x", "", "_system", "1db", "has space", long.as_str()];
        // A file at every path such a name would reach.
        for name in bad_names {
            let content = serde_json::to_vec(&left_of(name)).unwrap();
            std::fs::write(folder.join(format!("{name}.left.json")), content).unwrap();
        }
        let before = (names_in(&folder), names_in(root.path()));
        for name in bad_names {
            for error in [
                users.left_database(name).err(),
                users.save_left_database(&left_of(name)).err(),
                users.remove_left_database(name).err(),
            ] {
                let m = format!("{:#}", error.unwrap_or_else(|| panic!("accepted {name:?}")));
                assert!(m.contains("1 to 64 characters"), "{name:?}: {m}");
            }
        }
        assert_eq!((names_in(&folder), names_in(root.path())), before);
        users.save_left_database(&left_of(&"a".repeat(64))).unwrap();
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
        write_atomic(&path, b"old", 0o600, None, None).unwrap();
        let err = write_atomic_checked(&path, b"new", 0o640, None, None, |new| {
            // The check sees the finished file: its content and its mode, which
            // is not the 0600 the file is made with.
            assert_eq!(new.parent(), path.parent());
            assert_eq!(std::fs::read(new).unwrap(), b"new");
            assert_eq!(mode_of(new), 0o640);
            anyhow::bail!("the check said no")
        })
        .unwrap_err();
        assert!(format!("{err:#}").contains("the check said no"), "{err:#}");
        assert_eq!(std::fs::read(&path).unwrap(), b"old");
        assert_eq!(mode_of(&path), 0o600);
        assert_eq!(names_in(dir.path()), ["file"]);
    }

    #[test]
    fn a_password_file_gets_the_group_of_the_folder() {
        // A group the test process is not in. With the folder's real one, a
        // file that was never given a group would pass too.
        let dir = users_folder(0o750);
        let users = UsersDir {
            dir: dir.path().to_path_buf(),
            gid: 54321,
            me: effective_uid().unwrap(),
            lock: None,
        };
        let written = users.write_password("laptop", &Password::new("fake-s3cret"));
        if is_root(dir.path()) {
            written.unwrap();
            let meta = std::fs::metadata(users.password_path("laptop")).unwrap();
            assert_eq!(meta.gid(), 54321);
        } else {
            let m = format!("{:#}", written.expect_err("the group was not set"));
            assert!(
                m.contains("laptop.password") && !m.contains("s3cret"),
                "{m}"
            );
            // Neither the password file nor the new file that failed.
            assert!(names_in(dir.path()).is_empty());
        }
    }

    #[test]
    fn a_folder_its_group_can_write_is_refused() {
        for mode in [0o770, 0o730] {
            let dir = users_folder(mode);
            let m = refusal(dir.path());
            assert!(m.contains(dir.path().to_str().unwrap()), "{mode:o}: {m}");
            assert!(m.contains("group hades, mode 0750"), "{mode:o}: {m}");
            assert!(names_in(dir.path()).is_empty());
        }
        for mode in [0o750, 0o700] {
            UsersDir::open(users_folder(mode).path()).unwrap();
        }
    }

    #[test]
    fn what_another_user_could_write_is_refused() {
        // Numbers, because only root can give a file to another user.
        check_writers("the thing", 0, 0o750, 0, "fix it").unwrap();
        check_writers("the thing", 1000, 0o640, 1000, "fix it").unwrap();
        // A mode that shuts everyone else out says nothing about the owner. What
        // root owns is as it should be, so there only the command is at fault.
        for (owner, me, advice) in [
            (990, 0, "fix it"),
            (990, 1000, "fix it"),
            (0, 1000, "run this command as root"),
        ] {
            let refused = check_writers("the thing", owner, 0o700, me, "fix it");
            assert_eq!(
                refused.unwrap_err().to_string(),
                format!(
                    "the thing is owned by user id {owner}, and this command, which is meant \
                     to run as root, runs as user id {me}: {advice}"
                )
            );
        }
        for mode in [0o720, 0o702, 0o722] {
            let refused = check_writers("the thing", 0, mode, 0, "fix it");
            assert_eq!(
                refused.unwrap_err().to_string(),
                "the thing can be written by more than its owner: fix it"
            );
        }
    }

    #[test]
    fn a_users_folder_that_another_user_owns_is_refused() {
        let dir = users_folder(0o750);
        let owner = std::fs::metadata(dir.path()).unwrap().uid();
        // Its owner is the user of this test, so both ways in accept it.
        UsersDir::read_only(dir.path()).unwrap();
        drop(UsersDir::open(dir.path()).unwrap());
        assert_eq!(effective_uid().unwrap(), owner);

        // The same folder, for a command that runs as someone else.
        let m = format!(
            "{:#}",
            UsersDir::read_only_as(dir.path(), owner + 1).unwrap_err()
        );
        assert!(m.contains(dir.path().to_str().unwrap()), "{m}");
        assert!(m.contains(&format!("owned by user id {owner},")), "{m}");
        // When root runs the tests, the folder is root's.
        let advice = if owner == 0 {
            "run this command as root"
        } else {
            "root-owned, group hades, mode 0750"
        };
        assert!(m.contains(advice), "{m}");
    }

    /// Through the public function, so that the user it compares with is the one
    /// the command runs as. `/root` passes every check of the mode.
    #[test]
    fn a_users_folder_of_root_is_refused_when_root_does_not_run_the_command() {
        if effective_uid().unwrap() == 0 {
            // Root owns `/root`, so there is nothing to refuse.
            return;
        }
        let m = format!("{:#}", UsersDir::read_only(Path::new("/root")).unwrap_err());
        assert!(
            m.starts_with("users folder /root is owned by user id 0,"),
            "{m}"
        );
        assert!(m.ends_with(": run this command as root"), "{m}");
    }

    #[test]
    fn a_record_that_another_user_could_have_written_is_refused() {
        let dir = users_folder(0o750);
        let mut users = UsersDir::open(dir.path()).unwrap();
        users.save_record(&record_of("laptop")).unwrap();
        users.save_left_database(&left_of("laptop_kb")).unwrap();
        let files = ["laptop.setup.json", "laptop_kb.left.json"];
        let refusals = |users: &UsersDir| {
            let all = [
                (files[0], users.record("laptop").map(drop)),
                (files[0], all_records(users).map(drop)),
                (files[1], users.left_database("laptop_kb").map(drop)),
            ];
            all.map(|(file, result)| {
                let m = format!("{:#}", result.unwrap_err());
                assert!(m.contains(file), "{m}");
                m
            })
        };

        for file in files {
            let path = dir.path().join(file);
            std::fs::set_permissions(&path, Permissions::from_mode(0o620)).unwrap();
        }
        for m in refusals(&users) {
            assert!(m.contains("written by more than its owner"), "{m}");
            assert!(m.contains("remove it by hand"), "{m}");
        }
        for file in files {
            let path = dir.path().join(file);
            std::fs::set_permissions(&path, Permissions::from_mode(0o600)).unwrap();
        }
        assert!(users.record("laptop").unwrap().is_some());

        // A folder that was the daemon's and is now root's still holds the files
        // that the daemon made there. Here the command is the one that changes.
        // When root runs the tests, the records are root's, and stay.
        let advice = if users.me == 0 {
            "run this command as root"
        } else {
            "remove it by hand"
        };
        users.me += 1;
        for m in refusals(&users) {
            assert!(m.contains("is owned by user id"), "{m}");
            assert!(m.contains(advice), "{m}");
        }
    }

    #[test]
    fn the_effective_user_is_the_second_number_of_the_uid_line() {
        // Real, effective, saved and file system user. A setuid program has a
        // real user that is not the one its files are made by.
        let status = "Name:\thades\nUid:\t1000\t7\t8\t9\nGid:\t1\t2\t3\t4\n";
        assert_eq!(effective_uid_in(status), Some(7));
        assert_eq!(effective_uid_in("Name:\tUid:\n"), None);
        assert_eq!(effective_uid_in("Uid:\t1000\n"), None);
    }

    #[test]
    fn a_name_that_is_not_a_user_name_touches_nothing() {
        let root = tempfile::tempdir().unwrap();
        let folder = root.path().join("users");
        for dir in [&folder, &folder.join("sub"), &root.path().join("abs")] {
            std::fs::create_dir(dir).unwrap();
        }
        std::fs::set_permissions(&folder, Permissions::from_mode(0o750)).unwrap();
        let users = UsersDir::open(&folder).unwrap();
        let absolute = format!("{}/abs/x", root.path().display());
        let bad_names = ["../x", absolute.as_str(), "", "sub/x"];
        // Put a file at every path such a name would reach, so that a read, a
        // write or a removal that gets there succeeds and is seen.
        let mut planted = Vec::new();
        for name in bad_names {
            let record = serde_json::to_vec(&record_of(name)).unwrap();
            for (ending, content) in [(".password", b"old".to_vec()), (".setup.json", record)] {
                let path = folder.join(format!("{name}{ending}"));
                std::fs::write(&path, &content).unwrap();
                planted.push((path, content));
            }
        }
        for name in bad_names {
            let refused = [
                (
                    "write_password",
                    users.write_password(name, &Password::new("new")).err(),
                ),
                ("record", users.record(name).err()),
                ("save_record", users.save_record(&record_of(name)).err()),
                ("remove_password", users.remove_password(name).err()),
                ("remove_record", users.remove_record(name).err()),
            ];
            for (method, error) in refused {
                let error = error.unwrap_or_else(|| panic!("{method} accepted {name:?}"));
                let m = format!("{error:#}");
                assert!(m.contains("1 to 32 characters"), "{method} {name:?}: {m}");
            }
        }
        for (path, content) in &planted {
            assert_eq!(&std::fs::read(path).unwrap(), content, "{}", path.display());
        }
        assert_eq!(
            names_in(&folder),
            [".lock", ".password", ".setup.json", "sub"]
        );
        assert_eq!(names_in(&folder.join("sub")).len(), 2);
        assert_eq!(names_in(&root.path().join("abs")).len(), 2);
        assert_eq!(
            names_in(root.path()),
            ["abs", "users", "x.password", "x.setup.json"]
        );
    }

    #[test]
    fn a_record_that_names_another_user_is_refused() {
        let dir = users_folder(0o750);
        let users = UsersDir::open(dir.path()).unwrap();
        users.save_record(&record_of("laptop")).unwrap();
        std::fs::copy(
            dir.path().join("laptop.setup.json"),
            dir.path().join("reader.setup.json"),
        )
        .unwrap();
        for refused in [
            users.record("reader").map(|_| ()),
            all_records(&users).map(|_| ()),
        ] {
            let m = format!("{:#}", refused.unwrap_err());
            assert!(m.contains("reader.setup.json"), "{m}");
            assert!(m.contains("another user"), "{m}");
        }
        assert!(users.record("laptop").unwrap().is_some());

        // A file whose own name is no user name is not skipped either.
        std::fs::rename(
            dir.path().join("reader.setup.json"),
            dir.path().join("Reader.setup.json"),
        )
        .unwrap();
        let m = format!("{:#}", all_records(&users).unwrap_err());
        assert!(m.contains("Reader.setup.json"), "{m}");
    }

    #[test]
    fn taking_the_lock_clears_what_a_killed_command_left() {
        let dir = users_folder(0o750);
        let outside = tempfile::tempdir().unwrap();
        let target = outside.path().join("target");
        std::fs::write(&target, "keep").unwrap();
        let left = ".laptop.password.0123456789abcdef.new";
        let left_link = ".laptop.setup.json.0123456789abcdef.new";
        let near_misses = [
            ".laptop.password.0123456789ABCDEF.new",
            ".laptop.password.0123456789abcde.new",
            ".laptop.password.0123456789abcdef.new.bak",
            ".laptop.password.new",
            "keep.new",
            "laptop.password.0123456789abcdef.new",
        ];
        // The pattern, but a folder: not something a write leaves.
        let folder = ".folder.0123456789abcdef.new";
        let plant = || {
            std::fs::write(dir.path().join(left), "fake-s3cret").unwrap();
            std::os::unix::fs::symlink(&target, dir.path().join(left_link)).unwrap();
        };
        plant();
        for name in near_misses {
            std::fs::write(dir.path().join(name), "keep").unwrap();
        }
        std::fs::create_dir(dir.path().join(folder)).unwrap();
        std::fs::write(dir.path().join(folder).join("inside"), "keep").unwrap();
        let before = names_in(dir.path());

        // Without the lock, the file may be one another command is writing.
        UsersDir::read_only(dir.path()).unwrap();
        assert_eq!(names_in(dir.path()), before);

        let users = UsersDir::open(dir.path()).unwrap();
        let mut kept = near_misses.to_vec();
        kept.extend([folder, ".lock"]);
        kept.sort();
        assert_eq!(names_in(dir.path()), kept);
        assert_eq!(names_in(&dir.path().join(folder)), ["inside"]);
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "keep");

        // The same when the lock is held: the command that waits clears nothing.
        plant();
        assert!(UsersDir::open(dir.path()).is_err());
        assert!(dir.path().join(left).exists());
        drop(users);

        // One that cannot be removed is named, because it may hold a password.
        if !is_root(dir.path()) {
            std::fs::remove_file(dir.path().join(left_link)).unwrap();
            std::fs::set_permissions(dir.path(), Permissions::from_mode(0o500)).unwrap();
            let refused = UsersDir::open(dir.path()).map(|_| ());
            std::fs::set_permissions(dir.path(), Permissions::from_mode(0o750)).unwrap();
            let m = format!("{:#}", refused.unwrap_err());
            assert!(m.contains(left) && !m.contains("s3cret"), "{m}");
        }
    }

    #[test]
    fn the_name_a_write_uses_is_one_the_next_command_clears() {
        let dir = tempfile::tempdir().unwrap();
        write_atomic_checked(
            &dir.path().join("laptop.password"),
            b"x",
            0o600,
            None,
            None,
            |new| {
                let name = new.file_name().unwrap().to_str().unwrap();
                assert!(is_temporary_name(name), "{name}");
                Ok(())
            },
        )
        .unwrap();
    }
}
