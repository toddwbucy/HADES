//! One user's folder of kept copies on the backend's disk (g13 step 2).
//!
//! ```text
//! <files dir>/       the operator makes it
//!   <database>/      one user
//!     lock           held by whoever works in the folder
//!     home/
//!       <key>        one kept copy
//!       <key>.part   an upload under way
//! ```
//!
//! This module and [`view`](super::view), which gives a read the copies under their
//! names, are the only code that opens, writes, renames or removes anything in
//! there. Three things keep one user's files from everybody else:
//!
//! - No text of a client becomes a path. The database comes from the client's
//!   entry in the operator's file, and a file has a [`MapKey`] for its name.
//! - Every call works relative to a folder that is already open, and follows no
//!   link. So nothing that is planted in the folder leads out of it.
//! - A [`Refusal`] says nothing of the path. The path is in the log, at `warn`.
//!
//! The calls block. An async caller opens the folder with
//! [`UserFiles::open_in_turn`] and works in it with [`OpenHome::run`], which moves
//! the [`OpenHome`] to a blocking thread and back.
//!
//! What one call holds in memory: the part, which the caller owns (at most
//! [`PART_BYTES`]), and one buffer of [`BUFFER_BYTES`]. No file is ever held
//! whole. Only [`OpenHome::keys`] holds more, and says how much.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs::File;
use std::io;
use std::os::fd::OwnedFd;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant, SystemTime};

use rustix::fs::{AtFlags, Dir, FileType, FlockOperation, Mode, OFlags, Stat};
use rustix::io::Errno;
use rustix::path::Arg;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::sync::{OwnedMutexGuard, Semaphore};
use tokio::task::{JoinError, spawn_blocking};

use super::rules::valid_key;
use super::view::OtherNames;
use crate::db::keys::hex_digest;
use crate::workspace_setup::owned;

/// The most bytes of a file that one call brings.
pub const PART_BYTES: usize = 8 * 1024 * 1024;
/// The largest file that is kept, when the operator names no other.
pub const DEFAULT_MAX_FILE_MIB: u64 = 256;
/// The most the setting accepts: the last part reads and hashes the whole file,
/// and with 512 MiB that still fits a request's 60 seconds on a slow disk.
pub const LARGEST_MAX_FILE_MIB: u64 = 512;
/// How long a call waits for another one that works in the same folder.
pub const LOCK_WAIT: Duration = Duration::from_secs(10);
/// The most that one user's copies hold, when the operator names no other.
pub const DEFAULT_MAX_USER_MIB: u64 = 20 * 1024;
/// The most files held for one user. A full home map has about 42,000.
///
/// This bounds what [`OpenHome::keys`] gives back: the quota in bytes alone would
/// let millions of tiny files through.
pub const MAX_COPIES: usize = 250_000;
/// What is kept free on the disk, when the operator names no other.
pub const DEFAULT_RESERVE_MIB: u64 = 10 * 1024;

/// How many calls of one user wait for their folder. A waiting call holds one of
/// the call slots that all users share, so the next one is refused at once.
const CALLS_THAT_WAIT: usize = 2;
/// How often a call that waits for the lock tries again.
const LOCK_RETRY: Duration = Duration::from_millis(50);
/// What is read at a time to hash or copy a file.
const BUFFER_BYTES: usize = 64 * 1024;
/// The least that a file counts toward the quota: many tiny files take room too.
const LEAST_COUNTED: u64 = 4 * 1024;
/// What an unfinished upload has behind its key.
const UNFINISHED: &str = ".part";
const OWNER_ONLY: Mode = Mode::RUSR.union(Mode::WUSR);

/// What each folder holds, so that a part does not list the folder.
///
/// An entry is right only for the holder of that folder's lock. An operation
/// takes the entry out ([`OpenHome::held`]) and puts it back when it knows the
/// new sum ([`OpenHome::remember`]). So every other way out, such as an error
/// half way or a panic, leaves no entry, and the next use counts again.
///
/// One small entry for each folder: it grows with the users, not with files.
static HELD: Mutex<BTreeMap<PathBuf, Held>> = Mutex::new(BTreeMap::new());

struct Held {
    mark: Mark,
    sum: Sum,
}

/// Files, and the bytes they count toward the quota. It never wraps around.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Sum {
    bytes: u64,
    files: u64,
}

impl Sum {
    fn with(self, other: Self) -> Self {
        Self {
            bytes: self.bytes.saturating_add(other.bytes),
            files: self.files.saturating_add(other.files),
        }
    }

    fn without(self, other: Self) -> Self {
        Self {
            bytes: self.bytes.saturating_sub(other.bytes),
            files: self.files.saturating_sub(other.files),
        }
    }
}

/// Which folder was counted, and when a name in it last changed. A copy that the
/// operator removes by hand between two operations, or a folder that is made
/// anew, changes this.
///
/// Two changes by hand are not noticed until the next [`OpenHome::keys`]: a file
/// that is rewritten in place, and any change during an operation, because the
/// mark is taken when the operation ends.
#[derive(PartialEq, Eq)]
struct Mark {
    device: u64,
    inode: u64,
    changed: (i64, i64),
}

fn held_table() -> MutexGuard<'static, BTreeMap<PathBuf, Held>> {
    // Each use is one insert or one remove, so a panic elsewhere cannot leave
    // the table half changed.
    HELD.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Who may wait for the lock of a folder, and work in it: one call at a time.
///
/// The wait for the lock itself takes a blocking thread, and all users share
/// those. Without this, the parallel calls of one user could take every thread
/// and stop the others.
///
/// One small entry for each folder: it grows with the users, not with files.
static TURNS: Mutex<BTreeMap<PathBuf, Arc<Turn>>> = Mutex::new(BTreeMap::new());

struct Turn {
    /// Held by the call that works in the folder.
    works: Arc<tokio::sync::Mutex<()>>,
    /// The places of the calls that wait for it.
    waits: Semaphore,
}

impl Default for Turn {
    fn default() -> Self {
        Self {
            works: Arc::default(),
            waits: Semaphore::new(CALLS_THAT_WAIT),
        }
    }
}

/// A name a copy may have. The only way to make one is `parse`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MapKey(String);

impl MapKey {
    pub fn parse(text: &str) -> Option<Self> {
        valid_key(text).then(|| Self(text.to_owned()))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// The name of this file's upload while it is under way.
    fn unfinished(&self) -> String {
        format!("{}{UNFINISHED}", self.0)
    }
}

/// What a user's folder may hold, in bytes.
///
/// `max_file` is for the caller, which knows the file's size before it opens the
/// folder. This module holds to the other two.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileLimits {
    pub max_file: u64,
    pub max_user: u64,
    pub reserve: u64,
}

/// One user's folder. The fields are private: the transport makes it from a
/// client entry.
///
/// It is written and read as text for one purpose, the sealed snapshot of a read's
/// child (g13 step 3). Every request type skips its field of this type.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UserFiles {
    files_dir: PathBuf,
    database: String,
    limits: FileLimits,
    /// [`MAX_COPIES`], except in a test that must reach it with few files.
    max_copies: usize,
}

/// Without the path: what holds this is printed with the parameters of a call.
impl fmt::Debug for UserFiles {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UserFiles")
            .field("limits", &self.limits)
            .finish_non_exhaustive()
    }
}

/// Why a call on the folder was refused. It never names the folder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Refusal {
    pub reason: &'static str,
    pub detail: String,
}

/// Log why a folder cannot be used, and refuse without the reason: the path and
/// the cause are the operator's to read.
fn unusable(folder: &Path, doing: &str, error: io::Error) -> Refusal {
    tracing::warn!(folder = %folder.display(), %error, "a user's folder is not usable: {doing}");
    Refusal {
        reason: "unavailable",
        detail: "this user's folder on the backend is not usable".into(),
    }
}

fn busy() -> Refusal {
    Refusal {
        reason: "busy",
        detail: "another upload of this user is being written".into(),
    }
}

/// The refusal when the work on a blocking thread did not end, by a panic or
/// because the daemon stops.
fn stopped(folder: &Path, error: JoinError) -> Refusal {
    unusable(folder, "working in it", io::Error::other(error))
}

fn no_space() -> Refusal {
    Refusal {
        reason: "no_space",
        detail: "the backend's disk is at the reserve it keeps free".into(),
    }
}

impl UserFiles {
    /// The folder of the user whose database is `database`, or `None` when the
    /// name could not be one folder below `files_dir`.
    ///
    /// The transport has checked the name already. It is checked again so that
    /// a wrong caller cannot make an unsafe folder.
    pub fn for_database(files_dir: &Path, database: &str, limits: FileLimits) -> Option<Self> {
        let safe = (1..=64).contains(&database.len())
            && !database.starts_with('_')
            && database
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'));
        safe.then(|| Self {
            files_dir: files_dir.to_owned(),
            database: database.to_owned(),
            limits,
            max_copies: MAX_COPIES,
        })
    }

    /// `<files dir>/<database>/home`. It may not exist yet.
    pub fn home(&self) -> PathBuf {
        self.files_dir.join(&self.database).join("home")
    }

    pub fn limits(&self) -> FileLimits {
        self.limits
    }

    /// Whether this is the folder of the user whose database is `database`.
    pub(crate) fn belongs_to(&self, database: &str) -> bool {
        self.database == database
    }

    /// Remove unfinished uploads, and say how many. For daemon start, when the
    /// endpoint has its address and serves nothing yet, so that none of its own
    /// can be running. It makes no folder when there is none.
    ///
    /// It blocks, and waits up to [`LOCK_WAIT`] for another process that has the
    /// folder locked.
    pub fn clear_unfinished(&self) -> io::Result<u64> {
        let text = |refusal: Refusal| io::Error::other(refusal.detail);
        match self.open_existing().map_err(text)? {
            Some(home) => home.clear_unfinished(Duration::ZERO).map_err(text),
            None => Ok(0),
        }
    }

    /// Open and lock the folder from async code, waiting for at most `wait`. With
    /// `make` a folder that is not there is made, and without it the answer is
    /// `None`. Behind [`CALLS_THAT_WAIT`] others it is refused without a wait.
    ///
    /// A caller that is dropped leaves the queue. When its turn had come already,
    /// the blocking thread ends its work first, and then lets go of the folder.
    pub(crate) async fn open_in_turn(
        &self,
        make: bool,
        wait: Duration,
    ) -> Result<Option<OpenHome>, Refusal> {
        let start = Instant::now();
        let folder = self.home();
        let turn = TURNS
            .lock()
            // Each use is one insert at most, so a panic leaves nothing half done.
            .unwrap_or_else(PoisonError::into_inner)
            .entry(folder.clone())
            .or_default()
            .clone();
        let works = turn.works.clone();
        let turn = match works.clone().try_lock_owned() {
            Ok(works) => works,
            Err(_) => {
                let _place = turn.waits.try_acquire().map_err(|_| busy())?;
                tokio::time::timeout(wait, works.lock_owned())
                    .await
                    .map_err(|_| busy())?
            }
        };
        let files = self.clone();
        let opened = spawn_blocking(move || {
            // Only another process can hold the lock now. The turn goes along, so
            // that this wait is never two threads for one user.
            let opened = files.open_within(make, wait.saturating_sub(start.elapsed()))?;
            Ok(opened.map(|home| OpenHome {
                _turn: Some(turn),
                ..home
            }))
        });
        opened
            .await
            .unwrap_or_else(|error| Err(stopped(&folder, error)))
    }

    /// Open and lock the folder, and make it when there is none.
    #[cfg(test)]
    pub(crate) fn open(&self) -> Result<OpenHome, Refusal> {
        self.open_within(true, LOCK_WAIT)?.ok_or_else(|| {
            // Only when somebody removes the folder in the same moment.
            unusable(&self.home(), "opening", Errno::NOENT.into())
        })
    }

    /// Open and lock the folder, or `None` when there is none.
    pub(crate) fn open_existing(&self) -> Result<Option<OpenHome>, Refusal> {
        self.open_within(false, LOCK_WAIT)
    }

    /// `wait` is a parameter so that a test need not wait for [`LOCK_WAIT`].
    fn open_within(&self, make: bool, wait: Duration) -> Result<Option<OpenHome>, Refusal> {
        let folder = self.home();
        let unusable = |error| unusable(&folder, "opening", error);
        let Some((user, home, lock)) = self.folders(make).map_err(unusable)? else {
            return Ok(None);
        };

        let start = Instant::now();
        loop {
            match rustix::fs::flock(&lock, FlockOperation::NonBlockingLockExclusive) {
                Ok(()) => break,
                Err(Errno::INTR) => {}
                Err(Errno::WOULDBLOCK) if start.elapsed() < wait => {
                    std::thread::sleep(LOCK_RETRY);
                }
                Err(Errno::WOULDBLOCK) => {
                    return Err(busy());
                }
                Err(error) => return Err(unusable(error.into())),
            }
        }
        Ok(Some(OpenHome {
            home,
            user,
            others: OnceLock::new(),
            _lock: lock,
            folder,
            limits: self.limits,
            max_copies: self.max_copies,
            _turn: None,
        }))
    }

    /// `<files dir>/<database>`, open, or `None` when it is not there.
    pub(super) fn user_folder(&self, make: bool) -> io::Result<Option<File>> {
        // A link is allowed in the operator's own setting, and nowhere below it.
        let files_dir = File::from(rustix::fs::open(
            &self.files_dir,
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
            Mode::empty(),
        )?);
        // Who may only list it learns the names of the databases and reaches no
        // file. Who may write in it could swap the folders of two users, and
        // both would still pass the check below.
        closed_to_others(&files_dir, 0o022)?;
        enter(&files_dir, &self.database, make)
    }

    /// The path of [`user_folder`](Self::user_folder), for a program that is given
    /// one. This module and `view.rs` open nothing by it.
    pub(crate) fn user_path(&self) -> PathBuf {
        self.files_dir.join(&self.database)
    }

    /// The open folder of the user, the open `home` folder in it, and the open lock
    /// file, not yet locked.
    fn folders(&self, make: bool) -> io::Result<Option<(File, File, OwnedFd)>> {
        let Some(user) = self.user_folder(make)? else {
            return Ok(None);
        };
        let Some(home) = enter(&user, "home", make)? else {
            return Ok(None);
        };
        let lock = rustix::fs::openat(
            &user,
            "lock",
            OFlags::RDWR | OFlags::CREATE | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            OWNER_ONLY,
        )?;
        Ok(Some((user, home, lock)))
    }
}

/// Open the folder `name` in `parent`, or give `None` when it is not there.
pub(super) fn enter(parent: &File, name: &str, make: bool) -> io::Result<Option<File>> {
    if make {
        match rustix::fs::mkdirat(parent, name, Mode::RWXU) {
            // So that a power loss does not take the new folder, and with it a
            // copy that was reported as kept. This does not hold when the
            // process dies between the two calls: the next call finds the folder
            // there and does not flush the parent.
            Ok(()) => parent.sync_all()?,
            Err(Errno::EXIST) => {}
            Err(error) => return Err(error.into()),
        }
    }
    let opened = rustix::fs::openat(
        parent,
        name,
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::empty(),
    );
    match opened {
        Ok(folder) => {
            let folder = File::from(folder);
            closed_to_others(&folder, 0o077)?;
            Ok(Some(folder))
        }
        Err(Errno::NOENT) => Ok(None),
        Err(error) => Err(error.into()),
    }
}

/// The Unix user that this process acts as on the disk, for the startup check of
/// the operator's folder. The transport's crate has no call of its own for it.
pub fn daemon_uid() -> u32 {
    // SAFETY: geteuid takes no arguments and has no memory ownership requirements.
    unsafe { libc::geteuid() }
}

/// Refuse a folder of another Unix user, and one whose mode has any bit of
/// `denied`.
fn closed_to_others(folder: &File, denied: u32) -> io::Result<()> {
    let info = folder.metadata()?;
    if !owned(&info) {
        return Err(io::Error::other(
            "the folder does not belong to the daemon's user",
        ));
    }
    if info.mode() & denied != 0 {
        return Err(io::Error::other("the folder is open to other users"));
    }
    Ok(())
}

/// The folder, open and locked. Every call is relative to the open folder.
/// Dropping it frees the lock, and so does the end of the process.
pub(crate) struct OpenHome {
    pub(super) home: File,
    /// The folder that holds `home`, the lock and the named trees.
    pub(super) user: File,
    /// The other names that copies have, looked up when the first copy with more
    /// than one name is met. They are made and removed under the lock.
    others: OnceLock<OtherNames>,
    _lock: OwnedFd,
    /// For the log and as the name in [`HELD`]. Nothing is opened by it.
    folder: PathBuf,
    limits: FileLimits,
    max_copies: usize,
    /// Behind the lock, because fields are dropped in their order: whose turn is
    /// next then finds the lock free.
    _turn: Option<OwnedMutexGuard<()>>,
}

/// How far an upload has come.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Progress {
    /// The bytes that lie in the unfinished file.
    Received(u64),
    /// The whole file is there, under its key.
    Kept,
}

/// What a new file takes and gives back, for [`OpenHome::room`].
struct Room {
    /// What is held without the unfinished file.
    others: Sum,
    /// What the unfinished file counts at present.
    unfinished: Sum,
    /// What the copy that is replaced counts.
    old: Sum,
    /// What the new file is counted as.
    new: Sum,
    /// The bytes that are written now.
    written: u64,
}

impl OpenHome {
    /// Run blocking `work` in the folder, and give the folder back with what it
    /// returned. When the caller is dropped the work goes on, and the folder stays
    /// locked until it has ended.
    pub async fn run<T: Send + 'static>(
        self,
        work: impl FnOnce(&Self) -> T + Send + 'static,
    ) -> Result<(Self, T), Refusal> {
        let folder = self.folder.clone();
        spawn_blocking(move || {
            let done = work(&self);
            (self, done)
        })
        .await
        .map_err(|error| stopped(&folder, error))
    }

    /// Write one part of the file `key`, whose whole size is `size`. The last
    /// part checks the hash and puts the file in place of the old copy.
    ///
    /// `size` and `offset` are a client's numbers and can be anything.
    pub fn write_part(
        &self,
        key: &MapKey,
        offset: u64,
        bytes: &[u8],
        size: u64,
        sha256: &str,
    ) -> Result<Progress, Refusal> {
        let written = bytes.len() as u64;
        let end = offset.saturating_add(written);
        if end > size || end - offset != written {
            return Err(Refusal {
                reason: "out_of_order",
                detail: format!(
                    "the part ends at {end} and file {} is named with {size} bytes",
                    key.as_str()
                ),
            });
        }

        let unfinished = key.unfinished();
        let (file, others, lies) = if offset == 0 {
            let (file, others) = self.start(&unfinished)?;
            (file, others, Sum::default())
        } else {
            let file = self.go_on(key, offset)?;
            // The sum counts the unfinished file as well.
            let others = self.held()?.without(counted(offset));
            (file, others, counted(offset))
        };

        let old = self.counted_at(key.as_str())?;
        let room = self.room(Room {
            others,
            unfinished: lies,
            old,
            // The whole file at the first part, so that an upload which cannot
            // end is refused before its bytes are sent.
            new: counted(if offset == 0 { size } else { end }),
            written,
        });
        if let Err(refusal) = room {
            // A later part can be sent again when there is room, so what came
            // before it stays. At the first part there is nothing to keep.
            if offset == 0 {
                self.discard(&unfinished, others);
            } else {
                self.remember(others.with(lies));
            }
            return Err(refusal);
        }

        if let Err(error) = file.write_all_at(bytes, offset) {
            // Some of the bytes may lie there. Without them the same part can be
            // sent again.
            if offset == 0 || file.set_len(offset).is_err() {
                self.discard(&unfinished, others);
            }
            return Err(self.failed("writing a part", error));
        }
        // After a failed flush the disk may lack bytes that a read still shows,
        // so the hash would prove nothing. The upload has to start over.
        if let Err(error) = file.sync_data() {
            self.discard(&unfinished, others);
            return Err(self.failed("flushing a part", error));
        }
        if end < size {
            self.remember(others.with(counted(end)));
            return Ok(Progress::Received(end));
        }

        // The parts came in several calls, so only the file itself has them all.
        let received = match hash_of(&file, |_, _| Ok(())) {
            Ok((hash, _)) => hash,
            Err(error) => {
                self.discard(&unfinished, others);
                return Err(self.failed("reading an upload back", error));
            }
        };
        if received != sha256 {
            self.discard(&unfinished, others);
            return Err(Refusal {
                reason: "hash_mismatch",
                detail: format!(
                    "the bytes received for file {} do not hash to the value named, \
                     so they are not taken as its copy",
                    key.as_str()
                ),
            });
        }
        self.land(&file, key, others)?;
        self.remember(others.without(old).with(counted(end)));
        Ok(Progress::Kept)
    }

    /// Whether the copy under `key` is there with `size` bytes that hash to
    /// `sha256`. It reads the whole file, but not one of another size, which most
    /// changed files have. What is not a plain file of its own is no copy.
    pub fn holds(&self, key: &MapKey, size: u64, sha256: &str) -> Result<bool, Refusal> {
        let held = || -> io::Result<bool> {
            let Some(file) = self.open_copy(key)? else {
                return Ok(false);
            };
            Ok(file.metadata()?.len() == size && hash_of(&file, |_, _| Ok(()))?.0 == sha256)
        };
        held().map_err(|error| self.failed("reading a copy", error))
    }

    /// Whether anything lies under the name of the copy `key`.
    pub fn has(&self, key: &MapKey) -> Result<bool, Refusal> {
        let found = self.stat(key.as_str());
        found
            .map(|stat| stat.is_some())
            .map_err(|error| self.failed("looking at a file", error))
    }

    /// Whether a copy of this size lies under `key`. It reads no content. What
    /// [`holds`](Self::holds) would not take as a copy is none here either.
    pub fn has_copy(&self, key: &MapKey, size: u64) -> Result<bool, Refusal> {
        let has = || -> io::Result<bool> {
            let Some(stat) = self.stat(key.as_str())? else {
                return Ok(false);
            };
            Ok(kind(&stat).is_file()
                && u64::try_from(stat.st_size) == Ok(size)
                && (stat.st_nlink == 1 || self.names_are_ours(key)?))
        };
        has().map_err(|error| self.failed("looking at a copy", error))
    }

    /// Whether every name that the copy `key` has is in this user's folder: its own
    /// and those that a running read or a picture gave it (g13 step 3). Another name
    /// is one by which the bytes could be changed from outside.
    fn names_are_ours(&self, key: &MapKey) -> io::Result<bool> {
        let others = self.others()?;
        // Looked at after the names were counted: a picture's name can go at any
        // time, and then there are fewer than were counted.
        let Some(stat) = self.stat(key.as_str())? else {
            return Ok(false);
        };
        Ok(stat.st_nlink <= 1 + others.count(&stat))
    }

    fn others(&self) -> io::Result<&OtherNames> {
        if let Some(others) = self.others.get() {
            return Ok(others);
        }
        let found = OtherNames::read(&self.user)?;
        Ok(self.others.get_or_init(|| found))
    }

    /// Give the copy `key` one more name, in an open folder of this user. `false`
    /// when there is no copy that is this user's alone.
    pub(super) fn link(&self, key: &MapKey, folder: &File, name: &str) -> io::Result<bool> {
        if self.open_copy(key)?.is_none() {
            return Ok(false);
        }
        // Without `SYMLINK_FOLLOW`: a link that took the place of the copy just now
        // is not followed. It would be linked itself, so what is there is looked at.
        match rustix::fs::linkat(&self.home, key.as_str(), folder, name, AtFlags::empty()) {
            Ok(()) => {}
            Err(Errno::NOENT) => return Ok(false),
            Err(error) => return Err(error.into()),
        }
        let made = rustix::fs::statat(folder, name, AtFlags::SYMLINK_NOFOLLOW)?;
        if !kind(&made).is_file() {
            rustix::fs::unlinkat(folder, name, AtFlags::empty())?;
            return Ok(false);
        }
        Ok(true)
    }

    /// Make the copy `key` from the copy `from`, when that still hashes to
    /// `sha256`. Otherwise `false`, and nothing is left.
    pub fn copy_from(&self, from: &MapKey, key: &MapKey, sha256: &str) -> Result<bool, Refusal> {
        let source = self
            .open_copy(from)
            .and_then(|file| {
                file.map(|file| Ok((file.metadata()?.len(), file)))
                    .transpose()
            })
            .map_err(|error| self.failed("opening a copy", error))?;
        let Some((size, source)) = source else {
            return Ok(false);
        };

        let unfinished = key.unfinished();
        let (file, others) = self.start(&unfinished)?;
        let old = self.counted_at(key.as_str())?;
        let room = self.room(Room {
            others,
            unfinished: Sum::default(),
            old,
            new: counted(size),
            written: size,
        });
        if let Err(refusal) = room {
            self.discard(&unfinished, others);
            return Err(refusal);
        }

        // Hashed as it is copied, so what is compared is what was written.
        let copied = hash_of(&source, |bytes, at| file.write_all_at(bytes, at));
        let (hash, length) = match copied {
            Ok(copied) => copied,
            Err(error) => {
                self.discard(&unfinished, others);
                return Err(self.failed("copying a file", error));
            }
        };
        if hash != sha256 {
            self.discard(&unfinished, others);
            return Ok(false);
        }
        self.land(&file, key, others)?;
        self.remember(others.without(old).with(counted(length)));
        Ok(true)
    }

    /// Remove the copy under `key`, and say whether there was one. A link there
    /// is removed itself, and never what it points to.
    ///
    /// An unfinished upload of the same file goes too. Its folder can have become
    /// private after a part was sent, and that part must not stay.
    ///
    /// So do the names that a running read or a picture gave the copy (g13 step 3).
    /// Only a code file that was sent again while a read had the old bytes keeps
    /// those, until the end of that read.
    ///
    /// The folder is not flushed: a copy that a power loss brings back is one
    /// that the next sweep removes again.
    pub fn remove(&self, key: &MapKey) -> Result<bool, Refusal> {
        self.remove_other_names(key)
            .map_err(|error| self.failed("removing the names of a copy", error))?;
        let held = self.held()?;
        let unfinished = key.unfinished();
        let (old, part) = (
            self.counted_at(key.as_str())?,
            self.counted_at(&unfinished)?,
        );
        let removed = self
            .unlink(key.as_str())
            .map_err(|error| self.failed("removing a copy", error))?;
        self.unlink(&unfinished)
            .map_err(|error| self.failed("removing an unfinished upload", error))?;
        self.remember(held.without(old).without(part));
        Ok(removed)
    }

    fn remove_other_names(&self, key: &MapKey) -> io::Result<()> {
        if let Some(stat) = self.stat(key.as_str())?
            && kind(&stat).is_file()
            && stat.st_nlink > 1
        {
            self.others()?.remove(&self.user, &stat)?;
        }
        super::view::remove_document(&self.user, key)
    }

    /// The keys of the copies and of the unfinished uploads, sorted, and at most
    /// [`MAX_COPIES`] of them. This also counts the folder again.
    ///
    /// The unfinished ones are among them, so that a sweep takes one away as soon
    /// as no choice covers its file, however fresh it is.
    ///
    /// A link under a key is listed, because [`remove`](Self::remove) can take
    /// it away. A folder there is not, because it cannot.
    ///
    /// More copies than that are there only when somebody put them there by hand.
    /// The reading stops at the limit then, and a later sweep finds the rest when
    /// this one has removed some.
    ///
    /// The largest list is 250,000 keys, each with 24 bytes in the set, 24 in the
    /// list and 48 on the heap. With the space that a set leaves free that is under
    /// 40 MB.
    pub fn keys(&self) -> Result<Vec<MapKey>, Refusal> {
        // A file can have both, and is then one key of the limit.
        let mut keys = BTreeSet::new();
        self.walk(|name, stat| {
            if !kind(stat).is_dir()
                && let Some(key) = MapKey::parse(name.strip_suffix(UNFINISHED).unwrap_or(name))
            {
                if keys.len() >= self.max_copies && !keys.contains(&key) {
                    return Ok(Next::Stop);
                }
                keys.insert(key);
            }
            Ok(Next::Stays)
        })?;
        Ok(keys.into_iter().collect())
    }

    /// Remove the unfinished uploads that were last written `older_than` ago or
    /// before, and say how many.
    pub fn clear_unfinished(&self, older_than: Duration) -> Result<u64, Refusal> {
        let now = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .map_or(0, |now| i64::try_from(now.as_secs()).unwrap_or(i64::MAX));
        let mut removed = 0;
        self.walk(|name, stat| {
            let unfinished = name.strip_suffix(UNFINISHED).is_some_and(valid_key);
            // A time that lies ahead, after the clock was set back, is no age.
            let age = u64::try_from(now.saturating_sub(stat.st_mtime)).unwrap_or(0);
            if !unfinished || kind(stat).is_dir() || Duration::from_secs(age) < older_than {
                return Ok(Next::Stays);
            }
            removed += u64::from(self.unlink(name)?);
            Ok(Next::Gone)
        })?;
        Ok(removed)
    }

    /// Take away what lies at the unfinished name and make an empty file there.
    /// Gives the file, and what is held without it.
    fn start(&self, unfinished: &str) -> Result<(File, Sum), Refusal> {
        let held = self.held()?;
        let left = self.counted_at(unfinished)?;
        let made = || -> io::Result<File> {
            self.unlink(unfinished)?;
            // `EXCL` takes no link and no file that is there already.
            let file = rustix::fs::openat(
                &self.home,
                unfinished,
                OFlags::RDWR | OFlags::CREATE | OFlags::EXCL | OFlags::NOFOLLOW | OFlags::CLOEXEC,
                OWNER_ONLY,
            )?;
            Ok(File::from(file))
        };
        let file = made().map_err(|error| self.failed("starting an upload", error))?;
        Ok((file, held.without(left)))
    }

    /// Open the unfinished file of `key` for the part at `offset`.
    fn go_on(&self, key: &MapKey, offset: u64) -> Result<File, Refusal> {
        let opened = rustix::fs::openat(
            &self.home,
            key.unfinished(),
            OFlags::RDWR | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::empty(),
        );
        let opened = match opened {
            Ok(file) => {
                let file = File::from(file);
                file.metadata().map(|info| Some((file, info)))
            }
            Err(Errno::NOENT) => Ok(None),
            Err(error) => Err(error.into()),
        };
        let opened = opened.map_err(|error| self.failed("opening an upload", error))?;
        if let Some((_, info)) = &opened
            && (!info.is_file() || info.nlink() != 1)
        {
            let error = io::Error::other("the unfinished file is not a plain file of its own");
            return Err(self.failed("opening an upload", error));
        }
        let holds = opened.as_ref().map_or(0, |(_, info)| info.len());
        match opened {
            Some((file, _)) if holds == offset => Ok(file),
            _ => Err(Refusal {
                reason: "out_of_order",
                detail: format!(
                    "this upload holds {holds} bytes of file {} and the part starts at {offset}",
                    key.as_str()
                ),
            }),
        }
    }

    /// Whether the quota and the disk have room for a file.
    fn room(&self, room: Room) -> Result<(), Refusal> {
        let now = room.others.with(room.unfinished);
        // Only a new key can add a file, so a replacement is never held to the
        // number. Every unfinished file is in the sum, so an upload that is never
        // ended takes a place as well.
        let most = self.max_copies as u64;
        if room.old.files == 0 && room.others.with(room.new).files > most {
            return Err(Refusal {
                reason: "quota",
                detail: format!(
                    "this user's copies are {} files, and the most held for one user is {most}",
                    now.files
                ),
            });
        }
        let max = self.limits.max_user;
        if room.others.without(room.old).with(room.new).bytes > max {
            return Err(Refusal {
                reason: "quota",
                detail: format!(
                    "this user's copies hold {} bytes, and the most held for one user is {max}",
                    now.bytes
                ),
            });
        }
        let disk = rustix::fs::fstatvfs(&self.home)
            .map_err(|error| self.failed("asking for the free space", error.into()))?;
        let free = disk.f_bavail.saturating_mul(disk.f_frsize);
        if !leaves_reserve(free, room.written, self.limits.reserve) {
            // Only the operator can make room.
            tracing::warn!(
                free,
                reserve = self.limits.reserve,
                "an upload was refused, because the disk of the users' files is at its reserve"
            );
            return Err(no_space());
        }
        Ok(())
    }

    /// Put the finished file in place of the copy under `key`, in one step.
    fn land(&self, file: &File, key: &MapKey, others: Sum) -> Result<(), Refusal> {
        let unfinished = key.unfinished();
        let placed = file.sync_all().and_then(|()| {
            rustix::fs::renameat(&self.home, &unfinished, &self.home, key.as_str())
                .map_err(io::Error::from)
        });
        if let Err(error) = placed {
            self.discard(&unfinished, others);
            return Err(self.failed("putting a copy in place", error));
        }
        // When only this fails, the new copy is in place and whole, but a power
        // loss could still bring the old one back. The call is refused, so that
        // no stamp names a copy that may not last. The copy stays: the old one
        // is gone already, and the next question for this hash finds it.
        self.home
            .sync_all()
            .map_err(|error| self.failed("flushing the folder", error))
    }

    /// Open a copy to read it, or give `None` when what lies there is no copy:
    /// nothing, a link, something other than a file, or a file with a name outside
    /// this user's folder, by which it could be changed.
    fn open_copy(&self, key: &MapKey) -> io::Result<Option<File>> {
        let opened = rustix::fs::openat(
            &self.home,
            key.as_str(),
            // `NONBLOCK`: opening a planted pipe would wait for a writer.
            OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
            Mode::empty(),
        );
        let file = match opened {
            Ok(file) => File::from(file),
            // `NXIO` is a socket, which cannot be opened at all.
            Err(Errno::NOENT | Errno::LOOP | Errno::NXIO) => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        let info = file.metadata()?;
        let ours = info.is_file() && (info.nlink() == 1 || self.names_are_ours(key)?);
        Ok(ours.then_some(file))
    }

    /// Remove a name, and say whether it was there. A link goes itself, and
    /// never its target.
    fn unlink(&self, name: &str) -> io::Result<bool> {
        match rustix::fs::unlinkat(&self.home, name, AtFlags::empty()) {
            Ok(()) => Ok(true),
            Err(Errno::NOENT) => Ok(false),
            Err(error) => Err(error.into()),
        }
    }

    /// Remove an unfinished file that is given up, after which the folder holds
    /// `others`. When it cannot be removed the folder is counted again, and a
    /// later sweep or the next upload of the same file takes it away.
    fn discard(&self, unfinished: &str, others: Sum) {
        match self.unlink(unfinished) {
            Ok(_) => self.remember(others),
            Err(error) => {
                tracing::debug!(%error, "an unfinished upload could not be removed");
            }
        }
    }

    /// What this folder holds, taken out of the table. The caller gives the new
    /// sum to [`remember`](Self::remember).
    fn held(&self) -> Result<Sum, Refusal> {
        let known = held_table().remove(&self.folder);
        match known {
            Some(held) if self.mark().is_ok_and(|mark| mark == held.mark) => Ok(held.sum),
            _ => self.walk(|_, _| Ok(Next::Stays)),
        }
    }

    /// Put the sum of the folder in the table. Called after the last change.
    fn remember(&self, sum: Sum) {
        match self.mark() {
            Ok(mark) => held_table().insert(self.folder.clone(), Held { mark, sum }),
            Err(_) => held_table().remove(&self.folder),
        };
    }

    fn mark(&self) -> io::Result<Mark> {
        let info = self.home.metadata()?;
        Ok(Mark {
            device: info.dev(),
            inode: info.ino(),
            changed: (info.mtime(), info.mtime_nsec()),
        })
    }

    /// Show the entries to `visit`, which says how to go on. Gives the sum of what
    /// is left, and puts it in the table when every entry was seen.
    ///
    /// A foreign name is not shown when it is no UTF-8, and a foreign file is
    /// counted: it takes the same room on the disk. Folders, links and the like
    /// count nothing.
    fn walk(&self, mut visit: impl FnMut(&str, &Stat) -> io::Result<Next>) -> Result<Sum, Refusal> {
        // An error half way must not leave the old sum.
        held_table().remove(&self.folder);
        let mut count = || -> io::Result<(Sum, bool)> {
            let mut sum = Sum::default();
            for entry in Dir::read_from(&self.home)? {
                let entry = entry?;
                let name = entry.file_name();
                if name == c"." || name == c".." {
                    continue;
                }
                let Some(stat) = self.stat(name)? else {
                    continue;
                };
                let next = match name.to_str() {
                    Ok(name) => visit(name, &stat)?,
                    Err(_) => Next::Stays,
                };
                match next {
                    Next::Stays => sum = sum.with(counted_stat(&stat)),
                    Next::Gone => {}
                    Next::Stop => return Ok((sum, false)),
                }
            }
            Ok((sum, true))
        };
        let (sum, whole) = count().map_err(|error| self.failed("listing", error))?;
        if whole {
            self.remember(sum);
        }
        Ok(sum)
    }

    /// What lies at a name, or `None` for nothing. A link is not followed.
    fn stat(&self, name: impl Arg) -> io::Result<Option<Stat>> {
        match rustix::fs::statat(&self.home, name, AtFlags::SYMLINK_NOFOLLOW) {
            Ok(stat) => Ok(Some(stat)),
            Err(Errno::NOENT) => Ok(None),
            Err(error) => Err(error.into()),
        }
    }

    /// What the file at `name` counts toward the quota.
    fn counted_at(&self, name: &str) -> Result<Sum, Refusal> {
        match self.stat(name) {
            Ok(stat) => Ok(stat.as_ref().map_or(Sum::default(), counted_stat)),
            Err(error) => Err(self.failed("looking at a file", error)),
        }
    }

    /// The refusal for an error of the disk. A disk that filled up in spite of
    /// the check, or a quota of the file system, is told as what it is.
    fn failed(&self, doing: &str, error: io::Error) -> Refusal {
        match error.kind() {
            io::ErrorKind::StorageFull | io::ErrorKind::QuotaExceeded => {
                // The user is told, and only the operator can make room. No path:
                // the disk is what is full, not this folder.
                tracing::warn!(%error, "the disk of the users' files is full: {doing}");
                no_space()
            }
            _ => unusable(&self.folder, doing, error),
        }
    }
}

/// How [`OpenHome::walk`] goes on after an entry.
enum Next {
    /// The entry stays, and is counted.
    Stays,
    /// The entry was removed.
    Gone,
    /// Read no further. What was counted is not the whole folder.
    Stop,
}

/// Whether a disk with `free` bytes still has `reserve` of them after `written`.
fn leaves_reserve(free: u64, written: u64, reserve: u64) -> bool {
    free.checked_sub(written)
        .is_some_and(|left| left >= reserve)
}

pub(super) fn kind(stat: &Stat) -> FileType {
    FileType::from_raw_mode(stat.st_mode)
}

/// What a file of `size` bytes counts toward the quota.
fn counted(size: u64) -> Sum {
    Sum {
        bytes: size.max(LEAST_COUNTED),
        files: 1,
    }
}

fn counted_stat(stat: &Stat) -> Sum {
    if kind(stat).is_file() {
        counted(u64::try_from(stat.st_size).unwrap_or(0))
    } else {
        Sum::default()
    }
}

/// The SHA-256 of a whole file and its length, read through one buffer. `also`
/// gets each piece and where it starts.
fn hash_of(
    file: &File,
    mut also: impl FnMut(&[u8], u64) -> io::Result<()>,
) -> io::Result<(String, u64)> {
    let mut hasher = Sha256::new();
    let mut buffer = vec![0; BUFFER_BYTES];
    let mut at = 0;
    loop {
        let read = match file.read_at(&mut buffer, at) {
            Ok(0) => return Ok((hex_digest(&hasher.finalize()), at)),
            Ok(read) => read,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        };
        hasher.update(&buffer[..read]);
        also(&buffer[..read], at)?;
        at += read as u64;
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::os::unix::fs::{PermissionsExt, symlink};
    use std::thread;
    use std::time::Instant;

    use tempfile::TempDir;

    use super::*;

    const KEY: &str = "1111111111111111111111111111111a";
    const OTHER: &str = "2222222222222222222222222222222b";
    const THIRD: &str = "3333333333333333333333333333333c";
    const DATABASE: &str = "laptop_kb";
    const LIMITS: FileLimits = FileLimits {
        max_file: 1 << 20,
        max_user: 1 << 20,
        reserve: 0,
    };

    fn key(text: &str) -> MapKey {
        MapKey::parse(text).unwrap()
    }

    fn sha(bytes: &[u8]) -> String {
        hex_digest(&Sha256::digest(bytes))
    }

    /// A temporary folder with the mode that the operator gives the files dir.
    /// Without it the mode would hang on the umask of whoever runs the test.
    fn files_dir() -> TempDir {
        let dir = tempfile::tempdir().unwrap();
        fs::set_permissions(dir.path(), PermissionsExt::from_mode(0o700)).unwrap();
        dir
    }

    fn user(dir: &TempDir, limits: FileLimits) -> UserFiles {
        UserFiles::for_database(dir.path(), DATABASE, limits).unwrap()
    }

    /// A folder of files, and one user's folder in it, open.
    fn opened(limits: FileLimits) -> (TempDir, UserFiles, OpenHome) {
        let dir = files_dir();
        let files = user(&dir, limits);
        let home = files.open().unwrap();
        (dir, files, home)
    }

    /// Upload `bytes` under `text` in one part.
    fn send(home: &OpenHome, text: &str, bytes: &[u8]) -> Result<Progress, Refusal> {
        home.write_part(&key(text), 0, bytes, bytes.len() as u64, &sha(bytes))
    }

    fn names(folder: &Path) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(folder)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        names
    }

    fn mode(path: &Path) -> u32 {
        fs::metadata(path).unwrap().permissions().mode() & 0o7777
    }

    fn part(text: &str) -> String {
        format!("{text}.part")
    }

    /// Open without the long wait, for a folder that is refused or taken.
    fn refused(files: &UserFiles) -> Refusal {
        files
            .open_within(true, Duration::from_millis(120))
            .err()
            .expect("the folder is refused")
    }

    #[test]
    fn a_map_key_is_the_only_name_a_copy_can_have() {
        assert_eq!(MapKey::parse(KEY).unwrap().as_str(), KEY);
        let short = &KEY[1..];
        let long = format!("{KEY}a");
        let upper = KEY.to_uppercase();
        let unfinished = part(KEY);
        for text in [
            "",
            "..",
            "a/b",
            "root",
            short,
            long.as_str(),
            upper.as_str(),
            unfinished.as_str(),
        ] {
            assert_eq!(MapKey::parse(text), None, "{text:?}");
        }

        // Of the right length, so that only the rule on characters refuses them.
        let hex = &KEY[..26];
        let dangerous = [
            format!("../../{hex}"),
            format!("/{hex}aaaaa"),
            format!("{hex}/../aa"),
            format!("{hex}aaaa.."),
            format!("{hex}aaaaa\0"),
            format!("{hex}aaaaa\n"),
            format!("{hex}aaaaag"),
            // Two bytes, which make 32 with the others.
            format!("{hex}aaaa\u{e9}"),
        ];
        for text in &dangerous {
            assert_eq!(text.len(), KEY.len(), "{text:?}");
        }
        let accepted: Vec<_> = dangerous
            .iter()
            .filter(|text| MapKey::parse(text).is_some())
            .collect();
        assert!(accepted.is_empty(), "{accepted:?}");
    }

    #[test]
    fn a_folder_is_made_only_for_a_database_name() {
        let dir = files_dir();
        let long = "x".repeat(65);
        for name in ["", ".", "..", "a/b", "_system", "a\0b", long.as_str()] {
            assert_eq!(
                UserFiles::for_database(dir.path(), name, LIMITS),
                None,
                "{name:?}"
            );
        }
        let files = user(&dir, LIMITS);
        assert_eq!(files.home(), dir.path().join(DATABASE).join("home"));
        assert_eq!(files.limits(), LIMITS);
        // Naming the folder makes nothing, and neither does looking for it.
        assert!(files.open_existing().unwrap().is_none());
        assert!(names(dir.path()).is_empty());
    }

    #[test]
    fn a_file_in_three_parts_lands_with_its_hash_and_mode() {
        let (dir, files, home) = opened(LIMITS);
        // Longer than the read buffer, so the hash is made over several reads.
        let source: Vec<u8> = (0..BUFFER_BYTES + 5_000).map(|i| (i % 251) as u8).collect();
        let (size, hash) = (source.len() as u64, sha(&source));
        let (one, two) = (30_000, 60_000);

        let step = |from: usize, to: usize| {
            home.write_part(&key(KEY), from as u64, &source[from..to], size, &hash)
        };
        assert_eq!(step(0, one), Ok(Progress::Received(one as u64)));
        assert_eq!(step(one, two), Ok(Progress::Received(two as u64)));
        assert_eq!(step(two, source.len()), Ok(Progress::Kept));

        assert_eq!(fs::read(files.home().join(KEY)).unwrap(), source);
        assert_eq!(mode(&files.home().join(KEY)), 0o600);
        assert_eq!(mode(&files.home()), 0o700);
        assert_eq!(mode(&dir.path().join(DATABASE)), 0o700);
        assert_eq!(names(&files.home()), [KEY]);
        assert_eq!(home.holds(&key(KEY), size, &hash), Ok(true));
        assert_eq!(home.holds(&key(KEY), size, &sha(b"other")), Ok(false));
        assert_eq!(home.holds(&key(OTHER), size, &hash), Ok(false));
    }

    #[test]
    fn an_empty_file_is_kept() {
        let (_dir, files, home) = opened(LIMITS);
        assert_eq!(send(&home, KEY, b""), Ok(Progress::Kept));
        assert_eq!(fs::read(files.home().join(KEY)).unwrap(), b"");
    }

    #[test]
    fn nothing_shows_under_the_key_before_the_last_part() {
        let (_dir, files, home) = opened(LIMITS);
        let hash = sha(b"abcdef");
        home.write_part(&key(KEY), 0, b"abc", 6, &hash).unwrap();
        assert_eq!(names(&files.home()), [part(KEY)]);
        home.write_part(&key(KEY), 3, b"def", 6, &hash).unwrap();
        assert_eq!(home.keys(), Ok(vec![key(KEY)]));
    }

    #[test]
    fn a_wrong_hash_leaves_no_file_and_keeps_the_old_copy() {
        let (_dir, files, home) = opened(LIMITS);
        let refusal = home
            .write_part(&key(KEY), 0, b"new", 3, &sha(b"named"))
            .unwrap_err();
        assert_eq!(refusal.reason, "hash_mismatch");
        assert_eq!(
            refusal.detail,
            format!(
                "the bytes received for file {KEY} do not hash to the value named, \
                 so they are not taken as its copy"
            )
        );
        assert!(names(&files.home()).is_empty());

        send(&home, KEY, b"old").unwrap();
        home.write_part(&key(KEY), 0, b"new", 3, &sha(b"named"))
            .unwrap_err();
        assert_eq!(names(&files.home()), [KEY]);
        assert_eq!(fs::read(files.home().join(KEY)).unwrap(), b"old");
    }

    #[test]
    fn a_second_upload_replaces_the_copy() {
        let (_dir, files, home) = opened(LIMITS);
        send(&home, KEY, b"the first content").unwrap();
        assert_eq!(send(&home, KEY, b"second"), Ok(Progress::Kept));
        assert_eq!(fs::read(files.home().join(KEY)).unwrap(), b"second");
        assert_eq!(names(&files.home()), [KEY]);
    }

    #[test]
    fn a_part_at_the_wrong_offset_is_refused_and_the_upload_can_go_on() {
        let (_dir, files, home) = opened(LIMITS);
        let hash = sha(b"abcdef");
        let k = key(KEY);
        // No upload was begun at all.
        let refusal = home.write_part(&k, 3, b"def", 6, &hash).unwrap_err();
        assert_eq!(refusal.reason, "out_of_order");

        home.write_part(&k, 0, b"abc", 6, &hash).unwrap();
        for offset in [2, 4] {
            let refusal = home.write_part(&k, offset, b"d", 6, &hash).unwrap_err();
            assert_eq!(refusal.reason, "out_of_order");
            assert_eq!(
                refusal.detail,
                format!("this upload holds 3 bytes of file {KEY} and the part starts at {offset}")
            );
        }
        // A part that ends behind the file's own end, or behind every number.
        for (offset, size) in [(3, 5), (u64::MAX, u64::MAX)] {
            let refusal = home
                .write_part(&k, offset, b"def", size, &hash)
                .unwrap_err();
            assert_eq!(refusal.reason, "out_of_order");
        }
        assert_eq!(home.write_part(&k, 3, b"def", 6, &hash), Ok(Progress::Kept));
        assert_eq!(fs::read(files.home().join(KEY)).unwrap(), b"abcdef");
    }

    #[test]
    fn an_upload_at_offset_zero_starts_over() {
        let (_dir, files, home) = opened(LIMITS);
        home.write_part(&key(KEY), 0, b"abandoned", 20, &sha(b"x"))
            .unwrap();
        assert_eq!(send(&home, KEY, b"whole"), Ok(Progress::Kept));
        assert_eq!(fs::read(files.home().join(KEY)).unwrap(), b"whole");
        assert_eq!(names(&files.home()), [KEY]);
    }

    #[test]
    fn a_planted_link_at_the_unfinished_name_is_not_followed() {
        let (dir, files, home) = opened(LIMITS);
        let outside = dir.path().join("outside");
        fs::write(&outside, b"abc").unwrap();
        let planted = files.home().join(part(KEY));

        // The outside file has the length the later part expects, so only the
        // refusal to follow the link stands in the way.
        symlink(&outside, &planted).unwrap();
        let refusal = home
            .write_part(&key(KEY), 3, b"def", 6, &sha(b"abcdef"))
            .unwrap_err();
        assert_eq!(refusal.reason, "unavailable");
        assert_eq!(fs::read(&outside).unwrap(), b"abc");

        assert_eq!(send(&home, KEY, b"whole"), Ok(Progress::Kept));
        assert_eq!(fs::read(&outside).unwrap(), b"abc");
        assert_eq!(names(&files.home()), [KEY]);

        // A second name of an outside file is no link to follow, and is refused
        // for having two names.
        fs::hard_link(&outside, &planted).unwrap();
        let refusal = home
            .write_part(&key(KEY), 3, b"def", 6, &sha(b"abcdef"))
            .unwrap_err();
        assert_eq!(refusal.reason, "unavailable");
        assert_eq!(fs::read(&outside).unwrap(), b"abc");
    }

    #[test]
    fn a_planted_link_at_the_key_is_replaced_and_not_followed() {
        let (dir, files, home) = opened(LIMITS);
        let outside = dir.path().join("outside");
        fs::write(&outside, b"outside").unwrap();
        let planted = files.home().join(KEY);
        symlink(&outside, &planted).unwrap();

        // The hash is right and the file is not the user's copy.
        assert_eq!(home.holds(&key(KEY), 7, &sha(b"outside")), Ok(false));
        assert_eq!(
            home.copy_from(&key(KEY), &key(OTHER), &sha(b"outside")),
            Ok(false)
        );

        assert_eq!(send(&home, KEY, b"copy"), Ok(Progress::Kept));
        assert!(fs::symlink_metadata(&planted).unwrap().is_file());
        assert_eq!(fs::read(&planted).unwrap(), b"copy");
        assert_eq!(fs::read(&outside).unwrap(), b"outside");
    }

    #[test]
    fn a_planted_link_in_place_of_the_folder_is_refused() {
        let elsewhere = files_dir();

        let dir = files_dir();
        symlink(elsewhere.path(), dir.path().join(DATABASE)).unwrap();
        assert_eq!(refused(&user(&dir, LIMITS)).reason, "unavailable");

        let dir = files_dir();
        fs::create_dir(dir.path().join(DATABASE)).unwrap();
        fs::set_permissions(dir.path().join(DATABASE), PermissionsExt::from_mode(0o700)).unwrap();
        symlink(elsewhere.path(), dir.path().join(DATABASE).join("home")).unwrap();
        assert_eq!(refused(&user(&dir, LIMITS)).reason, "unavailable");

        assert!(names(elsewhere.path()).is_empty());
    }

    #[test]
    fn a_planted_folder_at_the_key_is_refused() {
        let (_dir, files, home) = opened(LIMITS);
        fs::create_dir(files.home().join(KEY)).unwrap();
        assert_eq!(send(&home, KEY, b"copy").unwrap_err().reason, "unavailable");
        assert_eq!(names(&files.home()), [KEY]);
        assert_eq!(home.holds(&key(KEY), 0, &sha(b"")), Ok(false));
        assert_eq!(home.remove(&key(KEY)).unwrap_err().reason, "unavailable");
        assert_eq!(home.keys(), Ok(vec![]));
    }

    #[test]
    fn a_folder_others_can_read_is_refused() {
        let (dir, files, home) = opened(LIMITS);
        drop(home);
        for (folder, open) in [
            (files.home(), 0o750),
            (dir.path().join(DATABASE), 0o750),
            // The folder the operator made may be listed, and not written.
            (dir.path().to_path_buf(), 0o770),
        ] {
            fs::set_permissions(&folder, PermissionsExt::from_mode(open)).unwrap();
            assert_eq!(refused(&files).reason, "unavailable");
            assert!(files.open_existing().is_err());
            fs::set_permissions(&folder, PermissionsExt::from_mode(0o700)).unwrap();
        }
        assert!(files.open().is_ok());
    }

    #[test]
    fn a_part_past_the_quota_is_refused_and_the_old_copy_stays() {
        let (_dir, files, home) = opened(FileLimits {
            max_user: 20_000,
            ..LIMITS
        });
        send(&home, KEY, &[1; 8_192]).unwrap();
        assert_eq!(send(&home, OTHER, &[2; 11_808]), Ok(Progress::Kept));

        let refusal = send(&home, KEY, &[3; 8_193]).unwrap_err();
        assert_eq!(refusal.reason, "quota");
        assert_eq!(
            refusal.detail,
            "this user's copies hold 20000 bytes, and the most held for one user is 20000"
        );
        assert_eq!(fs::read(files.home().join(KEY)).unwrap(), [1; 8_192]);
        assert_eq!(names(&files.home()), [KEY, OTHER]);

        // The whole size is counted at the first part, whatever number it is.
        let refusal = home
            .write_part(&key(KEY), 0, b"x", u64::MAX, &sha(b""))
            .unwrap_err();
        assert_eq!(refusal.reason, "quota");
    }

    #[test]
    fn a_later_part_past_the_quota_waits_for_room() {
        let (_dir, files, home) = opened(FileLimits {
            max_user: 20_000,
            ..LIMITS
        });
        let whole = [7; 16_000];
        let hash = sha(&whole);
        home.write_part(&key(KEY), 0, &whole[..8_000], 16_000, &hash)
            .unwrap();
        // The part that lies there counts, and the rest of its file does not.
        send(&home, OTHER, &[1; 12_000]).unwrap();
        let refusal = home
            .write_part(&key(KEY), 8_000, &whole[8_000..], 16_000, &hash)
            .unwrap_err();
        assert_eq!(refusal.reason, "quota");
        assert_eq!(names(&files.home()), [part(KEY), OTHER.to_string()]);

        assert_eq!(home.remove(&key(OTHER)), Ok(true));
        assert_eq!(home.remove(&key(OTHER)), Ok(false));
        assert_eq!(
            home.write_part(&key(KEY), 8_000, &whole[8_000..], 16_000, &hash),
            Ok(Progress::Kept)
        );
    }

    /// The file's folder became private while its parts were sent. The next map run
    /// takes the row off, and what arrived goes with it.
    #[test]
    fn removing_a_copy_takes_its_unfinished_upload_too() {
        let (_dir, files, home) = opened(FileLimits {
            max_user: 16_000,
            ..LIMITS
        });
        let hash = sha(&[7; 16_000]);
        home.write_part(&key(KEY), 0, &[7; 8_000], 16_000, &hash)
            .unwrap();
        assert_eq!(home.remove(&key(KEY)), Ok(false), "there was no copy");
        assert!(names(&files.home()).is_empty());
        // Its room is free again.
        assert_eq!(send(&home, OTHER, &[1; 16_000]), Ok(Progress::Kept));

        home.remove(&key(OTHER)).unwrap();
        send(&home, KEY, b"old").unwrap();
        home.write_part(&key(KEY), 0, &[7; 8_000], 16_000, &hash)
            .unwrap();
        assert_eq!(home.remove(&key(KEY)), Ok(true));
        assert!(names(&files.home()).is_empty());
    }

    #[test]
    fn replacing_a_file_at_the_quota_is_accepted() {
        let (_dir, files, home) = opened(FileLimits {
            max_user: 10_000,
            ..LIMITS
        });
        send(&home, KEY, &[1; 10_000]).unwrap();
        // Over and over, so an old copy counted twice would show.
        for round in 2..5 {
            assert_eq!(send(&home, KEY, &[round; 10_000]), Ok(Progress::Kept));
        }
        assert_eq!(fs::read(files.home().join(KEY)).unwrap(), [4; 10_000]);
    }

    #[test]
    fn tiny_files_count_four_kib_each() {
        let (_dir, _files, home) = opened(FileLimits {
            max_user: 3 * 4_096 - 1,
            ..LIMITS
        });
        send(&home, KEY, b"").unwrap();
        send(&home, OTHER, b"b").unwrap();
        assert_eq!(send(&home, THIRD, b"c").unwrap_err().reason, "quota");
    }

    /// Like `opened`, for a user who may have only `most` files.
    fn opened_for(most: usize) -> (TempDir, UserFiles, OpenHome) {
        let dir = files_dir();
        let mut files = user(&dir, LIMITS);
        assert_eq!(files.max_copies, MAX_COPIES);
        files.max_copies = most;
        let home = files.open().unwrap();
        (dir, files, home)
    }

    #[test]
    fn a_new_key_past_the_number_of_files_is_refused() {
        let (_dir, files, home) = opened_for(2);
        send(&home, KEY, b"a").unwrap();
        // Exactly at the limit.
        assert_eq!(send(&home, OTHER, b"b"), Ok(Progress::Kept));

        let full = Refusal {
            reason: "quota",
            detail: "this user's copies are 2 files, and the most held for one user is 2".into(),
        };
        assert_eq!(send(&home, THIRD, b"c"), Err(full.clone()));
        assert_eq!(
            home.copy_from(&key(KEY), &key(THIRD), &sha(b"a")),
            Err(full.clone())
        );
        assert_eq!(names(&files.home()), [KEY, OTHER]);

        // A replacement adds no file, in one part or in several.
        assert_eq!(send(&home, KEY, b"new"), Ok(Progress::Kept));
        let hash = sha(b"abcdef");
        home.write_part(&key(KEY), 0, b"abc", 6, &hash).unwrap();
        assert_eq!(
            home.write_part(&key(KEY), 3, b"def", 6, &hash),
            Ok(Progress::Kept)
        );
        assert_eq!(home.copy_from(&key(KEY), &key(OTHER), &hash), Ok(true));
        assert_eq!(send(&home, THIRD, b"c"), Err(full));

        // A place that is given back can be taken, also when all is counted anew.
        home.remove(&key(OTHER)).unwrap();
        assert_eq!(send(&home, THIRD, b"c"), Ok(Progress::Kept));
        home.keys().unwrap();
        assert_eq!(send(&home, OTHER, b"b").unwrap_err().reason, "quota");
    }

    #[test]
    fn unfinished_files_take_a_place_each() {
        let (_dir, files, home) = opened_for(2);
        let hash = sha(b"abcdef");
        for text in [KEY, OTHER] {
            home.write_part(&key(text), 0, b"abc", 6, &hash).unwrap();
        }
        let refusal = home
            .write_part(&key(THIRD), 0, b"abc", 6, &hash)
            .unwrap_err();
        assert_eq!(refusal.reason, "quota");
        assert_eq!(names(&files.home()), [part(KEY), part(OTHER)]);
        // Those that have a place can go on, and start over.
        assert_eq!(
            home.write_part(&key(KEY), 3, b"def", 6, &hash),
            Ok(Progress::Kept)
        );
        assert_eq!(send(&home, OTHER, b"b"), Ok(Progress::Kept));
    }

    #[test]
    fn keys_stops_at_the_number_of_files() {
        let (_dir, files, home) = opened_for(2);
        for text in [KEY, OTHER] {
            fs::write(files.home().join(text), b"by hand").unwrap();
        }
        assert_eq!(home.keys(), Ok(vec![key(KEY), key(OTHER)]));
        // An unfinished upload is listed by its key, and a key once.
        fs::rename(files.home().join(OTHER), files.home().join(part(OTHER))).unwrap();
        assert_eq!(home.keys(), Ok(vec![key(KEY), key(OTHER)]));
        fs::rename(files.home().join(KEY), files.home().join(OTHER)).unwrap();
        assert_eq!(home.keys(), Ok(vec![key(OTHER)]));
        fs::write(files.home().join(KEY), b"by hand").unwrap();
        fs::remove_file(files.home().join(part(OTHER))).unwrap();
        fs::write(files.home().join(THIRD), b"by hand").unwrap();
        assert_eq!(home.keys().unwrap().len(), 2);
        // The count is of the whole folder all the same.
        let refusal = send(&home, &KEY.replace('1', "4"), b"d").unwrap_err();
        assert_eq!(
            refusal.detail,
            "this user's copies are 3 files, and the most held for one user is 2"
        );
    }

    #[test]
    fn a_copy_and_its_unfinished_replacement_are_one_key_of_the_limit() {
        let (_dir, files, home) = opened_for(20);
        let all: Vec<_> = (10..30).map(|n| key(&format!("{n:032x}"))).collect();
        for one in &all {
            fs::write(files.home().join(one.as_str()), b"copy").unwrap();
            fs::write(files.home().join(one.unfinished()), b"part").unwrap();
        }
        // None is missed, in whatever order the folder gives its names.
        assert_eq!(home.keys(), Ok(all));
    }

    #[test]
    fn a_change_made_by_hand_is_counted_again() {
        let (_dir, files, home) = opened(FileLimits {
            max_user: 10_000,
            ..LIMITS
        });
        send(&home, KEY, &[1; 10_000]).unwrap();
        assert_eq!(send(&home, OTHER, b"b").unwrap_err().reason, "quota");
        // Past the tick of the clock that stamps a folder.
        thread::sleep(Duration::from_millis(30));
        fs::remove_file(files.home().join(KEY)).unwrap();
        assert_eq!(send(&home, OTHER, b"b"), Ok(Progress::Kept));

        // A file with a foreign name takes room, and is no key.
        thread::sleep(Duration::from_millis(30));
        fs::write(files.home().join("notes.txt"), [1; 9_000]).unwrap();
        assert_eq!(send(&home, KEY, b"a").unwrap_err().reason, "quota");
        assert_eq!(home.keys(), Ok(vec![key(OTHER)]));
    }

    #[test]
    fn the_reserve_is_kept_to_the_byte() {
        assert!(leaves_reserve(1_000, 100, 900));
        assert!(!leaves_reserve(999, 100, 900));
        // More than is free, also when nothing is held back.
        assert!(!leaves_reserve(99, 100, 0));
        assert!(leaves_reserve(100, 100, 0));
        assert!(!leaves_reserve(0, u64::MAX, u64::MAX));
    }

    #[test]
    fn a_socket_or_a_pipe_at_the_key_is_no_copy_and_is_replaced() {
        let (dir, files, home) = opened(LIMITS);
        // Bound under a short name, because a socket's path has a small limit.
        let bound = dir.path().join("s");
        let _socket = std::os::unix::net::UnixListener::bind(&bound).unwrap();
        fs::rename(&bound, files.home().join(KEY)).unwrap();
        rustix::fs::mkfifoat(&home.home, OTHER, OWNER_ONLY).unwrap();

        for text in [KEY, OTHER] {
            assert_eq!(home.holds(&key(text), 0, &sha(b"")), Ok(false));
            assert_eq!(
                home.copy_from(&key(text), &key(THIRD), &sha(b"")),
                Ok(false)
            );
            assert_eq!(send(&home, text, b"copy"), Ok(Progress::Kept));
            assert_eq!(home.holds(&key(text), 4, &sha(b"copy")), Ok(true));
        }
        assert_eq!(names(&files.home()), [KEY, OTHER]);
    }

    #[test]
    fn a_part_past_the_reserve_is_refused() {
        let (_dir, files, home) = opened(FileLimits {
            reserve: u64::MAX,
            ..LIMITS
        });
        let refusal = send(&home, KEY, b"copy").unwrap_err();
        assert_eq!(refusal.reason, "no_space");
        assert_eq!(
            refusal.detail,
            "the backend's disk is at the reserve it keeps free"
        );
        assert!(names(&files.home()).is_empty());
        // A full disk says the same, and another error does not.
        let full = home.failed("writing", io::Error::from_raw_os_error(libc::ENOSPC));
        assert_eq!(full, refusal);
        let broken = home.failed("writing", io::Error::from_raw_os_error(libc::EIO));
        assert_eq!(broken.reason, "unavailable");
    }

    #[test]
    fn two_openers_of_one_folder_wait_for_each_other() {
        fn can_move_to_a_thread<T: Send>(_: &T) {}

        let (dir, files, home) = opened(LIMITS);
        can_move_to_a_thread(&home);
        let refusal = refused(&files);
        assert_eq!(refusal.reason, "busy");
        assert_eq!(
            refusal.detail,
            "another upload of this user is being written"
        );

        // Another user is not held up.
        let other = UserFiles::for_database(dir.path(), "reader_kb", LIMITS).unwrap();
        let start = Instant::now();
        let _other = other.open().unwrap();
        assert!(start.elapsed() < Duration::from_secs(1));

        // One that waits gets the folder when the first lets go.
        let waiting = thread::spawn(move || files.open().is_ok());
        thread::sleep(Duration::from_millis(100));
        assert!(!waiting.is_finished());
        drop(home);
        assert!(waiting.join().unwrap());
    }

    #[test]
    fn the_calls_of_one_user_never_wait_on_two_threads() {
        // Two blocking threads for everybody, and three calls of one user whose
        // folder is taken.
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .max_blocking_threads(2)
            .build()
            .unwrap();
        let (dir, files, home) = opened(LIMITS);
        let other = UserFiles::for_database(dir.path(), "reader_kb", LIMITS).unwrap();
        runtime.block_on(async {
            let long = Duration::from_secs(20);
            let calls: Vec<_> = (0..3)
                .map(|_| {
                    let files = files.clone();
                    tokio::spawn(async move { files.open_in_turn(true, long).await.is_ok() })
                })
                .collect();
            tokio::time::sleep(Duration::from_millis(100)).await;
            let opened = tokio::time::timeout(
                Duration::from_secs(5),
                other.open_in_turn(true, Duration::from_secs(5)),
            );
            assert!(opened.await.expect("another user waits").unwrap().is_some());

            // A call that cannot have its turn in time says what one says that
            // waits for the lock itself.
            let short = Duration::from_millis(20);
            assert_eq!(files.open_in_turn(true, short).await.err(), Some(busy()));
            assert_eq!(refused(&files), busy());

            // Each of them comes to its turn, one after the other.
            drop(home);
            for call in calls {
                assert!(call.await.unwrap());
            }
        });
    }

    #[test]
    fn an_open_folder_keeps_its_turn() {
        // One blocking thread for everybody. The folder is open and idle, as it is
        // while the database is asked, and a second call of its user waits.
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .max_blocking_threads(1)
            .build()
            .unwrap();
        let dir = files_dir();
        let files = user(&dir, LIMITS);
        let other = UserFiles::for_database(dir.path(), "reader_kb", LIMITS).unwrap();
        runtime.block_on(async {
            let home = files.open_in_turn(true, LOCK_WAIT).await.unwrap().unwrap();
            let waiting = tokio::spawn({
                let files = files.clone();
                async move { files.open_in_turn(true, LOCK_WAIT).await.is_ok() }
            });
            tokio::time::sleep(Duration::from_millis(100)).await;
            let opened = other.open_in_turn(true, Duration::from_secs(5));
            let opened = tokio::time::timeout(Duration::from_secs(5), opened).await;
            assert!(opened.expect("another user waits").unwrap().is_some());
            drop(home);
            assert!(waiting.await.unwrap());
        });
    }

    /// One user's calls would otherwise take every call slot of the endpoint, each
    /// for as long as it waits.
    #[tokio::test]
    async fn a_call_behind_two_that_wait_is_refused_at_once() {
        let dir = files_dir();
        let files = user(&dir, LIMITS);
        let home = files.open_in_turn(true, LOCK_WAIT).await.unwrap().unwrap();
        let wait = |files: &UserFiles| {
            let files = files.clone();
            tokio::spawn(async move { files.open_in_turn(true, LOCK_WAIT).await.map(drop) })
        };
        let gives_up = wait(&files);
        let waits = wait(&files);
        tokio::time::sleep(Duration::from_millis(50)).await;
        let start = Instant::now();
        assert_eq!(wait(&files).await.unwrap(), Err(busy()));
        assert!(start.elapsed() < Duration::from_secs(1));
        // Another user is not counted with them.
        let other = UserFiles::for_database(dir.path(), "reader_kb", LIMITS).unwrap();
        assert_eq!(wait(&other).await.unwrap(), Ok(()));

        // One that gives up leaves its place to the next.
        gives_up.abort();
        assert!(gives_up.await.is_err());
        let next = wait(&files);
        tokio::time::sleep(Duration::from_millis(50)).await;
        drop(home);
        assert_eq!(waits.await.unwrap(), Ok(()));
        assert_eq!(next.await.unwrap(), Ok(()));
    }

    #[tokio::test]
    async fn work_whose_caller_is_gone_keeps_the_folder_until_it_ends() {
        let (_dir, files, home) = opened(LIMITS);
        drop(home);
        let short = Duration::from_millis(20);
        let home = files.open_in_turn(true, short).await.unwrap().unwrap();
        let (go, wait) = std::sync::mpsc::channel::<()>();
        let work = tokio::spawn(home.run(move |home| {
            wait.recv().unwrap();
            send(home, KEY, b"copy").unwrap();
        }));
        tokio::time::sleep(short).await;
        work.abort();
        assert!(work.await.is_err());
        assert_eq!(files.open_in_turn(true, short).await.err(), Some(busy()));
        go.send(()).unwrap();
        let home = files.open_in_turn(true, LOCK_WAIT).await.unwrap().unwrap();
        assert_eq!(home.keys(), Ok(vec![key(KEY)]));
    }

    #[test]
    fn copy_from_checks_the_source() {
        let (_dir, files, home) = opened(FileLimits {
            max_user: 20_000,
            ..LIMITS
        });
        let bytes = [5; 9_000];
        let hash = sha(&bytes);
        assert_eq!(home.copy_from(&key(KEY), &key(OTHER), &hash), Ok(false));

        send(&home, KEY, &bytes).unwrap();
        assert_eq!(home.copy_from(&key(KEY), &key(OTHER), &hash), Ok(true));
        assert_eq!(fs::read(files.home().join(OTHER)).unwrap(), bytes);
        assert_eq!(mode(&files.home().join(OTHER)), 0o600);
        // The same quota as an upload.
        let refusal = home.copy_from(&key(KEY), &key(THIRD), &hash).unwrap_err();
        assert_eq!(refusal.reason, "quota");
        assert_eq!(names(&files.home()), [KEY, OTHER]);

        home.remove(&key(OTHER)).unwrap();
        fs::write(files.home().join(KEY), [6; 9_000]).unwrap();
        assert_eq!(home.copy_from(&key(KEY), &key(OTHER), &hash), Ok(false));
        assert_eq!(names(&files.home()), [KEY]);
    }

    #[test]
    fn clear_unfinished_removes_parts_and_no_copy() {
        let (_dir, files, home) = opened(LIMITS);
        send(&home, KEY, b"copy").unwrap();
        for text in [KEY, OTHER] {
            home.write_part(&key(text), 0, b"abc", 6, &sha(b""))
                .unwrap();
        }
        fs::write(files.home().join("notes.part"), b"foreign").unwrap();
        assert_eq!(home.clear_unfinished(Duration::from_secs(3_600)), Ok(0));
        let old = std::time::SystemTime::now() - Duration::from_secs(7_200);
        fs::File::options()
            .write(true)
            .open(files.home().join(part(OTHER)))
            .unwrap()
            .set_modified(old)
            .unwrap();
        assert_eq!(home.clear_unfinished(Duration::from_secs(3_600)), Ok(1));
        assert_eq!(
            names(&files.home()),
            [KEY.to_string(), part(KEY), "notes.part".into()]
        );
        drop(home);
        assert_eq!(files.clear_unfinished().unwrap(), 1);
        assert_eq!(names(&files.home()), [KEY, "notes.part"]);

        // Daemon start makes no folder for a user who never uploaded.
        let empty = files_dir();
        assert_eq!(user(&empty, LIMITS).clear_unfinished().unwrap(), 0);
        assert!(names(empty.path()).is_empty());
    }

    #[test]
    fn a_refusal_never_names_the_folder() {
        let (dir, files, home) = opened(FileLimits {
            max_user: 10_000,
            ..LIMITS
        });
        let mut refusals = vec![
            refused(&files),
            home.write_part(&key(KEY), 3, b"d", 6, "").unwrap_err(),
            home.write_part(&key(KEY), 3, b"d", 1, "").unwrap_err(),
            home.write_part(&key(KEY), 0, b"d", 1, "").unwrap_err(),
            send(&home, KEY, &[1; 10_001]).unwrap_err(),
            home.failed("writing", io::Error::from_raw_os_error(libc::ENOSPC)),
        ];
        fs::create_dir(files.home().join(KEY)).unwrap();
        refusals.push(send(&home, KEY, b"copy").unwrap_err());
        refusals.push(home.remove(&key(KEY)).unwrap_err());
        drop(home);
        fs::set_permissions(files.home(), PermissionsExt::from_mode(0o750)).unwrap();
        refusals.push(refused(&files));
        let start_error = files.clear_unfinished().unwrap_err().to_string();

        let mut reasons: Vec<_> = refusals.iter().map(|r| r.reason).collect();
        reasons.sort();
        reasons.dedup();
        assert_eq!(
            reasons,
            [
                "busy",
                "hash_mismatch",
                "no_space",
                "out_of_order",
                "quota",
                "unavailable"
            ]
        );
        let folder = dir.path().to_str().unwrap();
        for text in refusals
            .iter()
            .map(|r| format!("{r:?}"))
            .chain([start_error, format!("{files:?}")])
        {
            assert!(!text.contains(folder), "{text}");
            assert!(!text.contains(DATABASE), "{text}");
        }
    }
}
