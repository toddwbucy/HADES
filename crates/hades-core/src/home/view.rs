//! The kept copies under names, for one read or one picture (g13 step 3).
//!
//! A copy has its map key for its name, and the pipelines need more: the extension
//! says what a file is, and imports are resolved over the places of files. So a
//! read gets a tree of hard links:
//!
//! ```text
//! <files dir>/<database>/
//!   read.lock                       held for a whole read, never removed
//!   view-<job id>/                  for one job
//!     documents/<file key>/<name>
//!     code/<root key>/<names...>    the place below the code root
//!   figure-<32 hex characters>/file.<ext>    for one picture
//! ```
//!
//! Here names from the map do become names on the disk. Each is one name by
//! [`name_refusal`], is made in a folder that is open already, and is never
//! followed when it is a link. A hard link takes no space, and it keeps the bytes
//! it was made with when an upload puts a new file into the place of the copy.
//!
//! Names are made and trees are removed under the folder lock of `files.rs`, which
//! counts them there: a copy with a name that is not one of these is no copy.
//!
//! The calls block, as those of `files.rs` do. No error text of them that a client
//! sees may hold their paths.

use std::collections::HashMap;
use std::ffi::CString;
use std::fs::File;
use std::io;
use std::os::fd::OwnedFd;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use rustix::fs::{AtFlags, Dir, FlockOperation, Mode, OFlags, Stat};
use rustix::io::Errno;
use rustix::path::Arg;

use super::files::{MapKey, OpenHome, UserFiles, enter, kind};
use super::rules::name_refusal;
use super::{ROOT_KEY, VIEW_MAX_DEPTH, VIEW_MAX_PATH};

const READ_LOCK: &str = "read.lock";
const VIEW: &str = "view-";
const FIGURE: &str = "figure-";
const DOCUMENTS: &str = "documents";
const CODE: &str = "code";
/// Links that are made while the folder is locked, so an upload waits for one such
/// group at most.
const LINKS_AT_ONCE: usize = 2_000;
/// The deepest folder of a tree that this module makes, and a little more. Each
/// level is one open folder while a tree is walked.
const DEEPEST: usize = VIEW_MAX_DEPTH + 4;
/// How often a call that waits for the read lock tries again.
const LOCK_RETRY: Duration = Duration::from_millis(50);

/// Held for a whole read. The kernel frees it when the process ends, so a read that
/// died never blocks the next one.
#[derive(Debug)]
pub struct ReadLock(OwnedFd);

/// A process that is being started has a copy of each open file until it runs its own
/// program. So the lock is given back by name, and not only with the last copy.
impl Drop for ReadLock {
    fn drop(&mut self) {
        let _ = rustix::fs::flock(&self.0, FlockOperation::Unlock);
    }
}

/// One file that a tree is to have, at its place.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Wanted {
    /// In a folder of its own, so two documents with one name never meet.
    Document { key: MapKey, name: String },
    Code {
        root: CodeBase,
        names: Vec<String>,
        key: MapKey,
    },
}

/// The key of a code root: a folder's, or that of the home folder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodeBase(String);

impl CodeBase {
    pub fn parse(text: &str) -> Option<Self> {
        (text == ROOT_KEY || MapKey::parse(text).is_some()).then(|| Self(text.to_owned()))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Linked {
    Yes(PathBuf),
    /// Why the file is not in the tree: `name`, `too_deep`, `taken` or `no_copy`.
    No(&'static str),
}

/// The tree of one job.
pub struct View {
    files: UserFiles,
    folder: File,
    path: PathBuf,
}

/// One copy under a short-lived name. Dropping it removes the name.
#[derive(Debug)]
pub struct NamedCopy {
    user: File,
    folder: String,
    file: String,
    path: PathBuf,
}

impl NamedCopy {
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for NamedCopy {
    fn drop(&mut self) {
        // What stays after an error goes at the next start of the daemon.
        if let Err(error) = remove_tree(&self.user, &self.folder) {
            tracing::debug!(%error, "the name of a picture could not be removed");
        }
    }
}

fn unusable(refusal: super::files::Refusal) -> io::Error {
    io::Error::other(refusal.detail)
}

fn view_name(job: &str) -> io::Result<String> {
    let safe = (1..=64).contains(&job.len())
        && job
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'));
    if safe {
        Ok(format!("{VIEW}{job}"))
    } else {
        Err(io::Error::other("a job id does not name a folder"))
    }
}

impl UserFiles {
    /// Begin a read. `None` while another process reads for this user. It makes the
    /// user's folder if needed.
    pub fn read_lock(&self) -> io::Result<Option<ReadLock>> {
        self.read_lock_within(Duration::ZERO)
    }

    /// [`read_lock`](Self::read_lock), waiting for as long as `wait`: the lock is
    /// also taken for a moment by whoever only cleans up.
    pub fn read_lock_within(&self, wait: Duration) -> io::Result<Option<ReadLock>> {
        let user = self
            .user_folder(true)?
            .ok_or_else(|| io::Error::from(Errno::NOENT))?;
        lock(&user, wait)
    }

    /// Make the empty tree of one job.
    pub fn open_view(&self, job: &str) -> io::Result<View> {
        let name = view_name(job)?;
        let home = self.open_existing().map_err(unusable)?;
        let user = match &home {
            Some(home) => home.user.try_clone()?,
            None => self
                .user_folder(true)?
                .ok_or_else(|| io::Error::from(Errno::NOENT))?,
        };
        remove_tree(&user, &name)?;
        let folder = make_folder(&user, &name)?;
        make_folder(&folder, DOCUMENTS)?;
        make_folder(&folder, CODE)?;
        Ok(View {
            files: self.clone(),
            folder,
            path: self.user_path().join(name),
        })
    }

    /// Remove one job's tree. A missing tree is no error.
    pub fn remove_view(&self, job: &str) -> io::Result<()> {
        let name = view_name(job)?;
        // For the lock. Without a `home` folder nothing can have been linked.
        match self.open_existing().map_err(unusable)? {
            Some(home) => remove_tree(&home.user, &name),
            None => match self.user_folder(false)? {
                Some(user) => remove_tree(&user, &name),
                None => Ok(()),
            },
        }
    }

    /// Remove every tree and every picture's name that no running read owns, and
    /// give their number. For the start of the daemon, and for a read that begins
    /// and holds the lock itself, which `held` says.
    pub fn clear_views(&self, held: Option<&ReadLock>) -> io::Result<u64> {
        let Some(user) = self.user_folder(false)? else {
            return Ok(0);
        };
        let taken;
        if held.is_none() {
            taken = lock(&user, Duration::ZERO)?;
            if taken.is_none() {
                return Ok(0);
            }
        }
        let _home = self.open_existing().map_err(unusable)?;
        let mut removed = 0;
        for name in made_names(&user)? {
            // A picture's name lives for one call, and a read that begins may meet
            // one. Only a start of the daemon knows that no call runs.
            if held.is_some() && name.starts_with(FIGURE) {
                continue;
            }
            remove_tree(&user, &name)?;
            removed += 1;
        }
        Ok(removed)
    }

    /// The copy `key` under a short-lived name with the extension `ext`, or `None`
    /// when there is no copy. An `ext` that is not 1 to 16 of `a-z 0-9` is left out.
    pub fn named_copy(&self, key: &MapKey, ext: &str) -> io::Result<Option<NamedCopy>> {
        let Some(home) = self.open_existing().map_err(unusable)? else {
            return Ok(None);
        };
        let plain = |b: u8| b.is_ascii_lowercase() || b.is_ascii_digit();
        let file = if (1..=16).contains(&ext.len()) && ext.bytes().all(plain) {
            format!("file.{ext}")
        } else {
            "file".into()
        };
        let folder = format!("{FIGURE}{:032x}", rand::random::<u128>());
        // Made first, so that every way out from here removes the folder.
        let copy = NamedCopy {
            user: home.user.try_clone()?,
            path: self.user_path().join(&folder).join(&file),
            folder,
            file,
        };
        let made = make_folder(&copy.user, &copy.folder)?;
        Ok(home.link(key, &made, &copy.file)?.then_some(copy))
    }
}

fn lock(user: &File, wait: Duration) -> io::Result<Option<ReadLock>> {
    let lock = rustix::fs::openat(
        user,
        READ_LOCK,
        OFlags::RDWR | OFlags::CREATE | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::RUSR | Mode::WUSR,
    )?;
    let start = Instant::now();
    loop {
        match rustix::fs::flock(&lock, FlockOperation::NonBlockingLockExclusive) {
            Ok(()) => return Ok(Some(ReadLock(lock))),
            Err(Errno::INTR) => {}
            Err(Errno::WOULDBLOCK) if start.elapsed() < wait => std::thread::sleep(LOCK_RETRY),
            Err(Errno::WOULDBLOCK) => return Ok(None),
            Err(error) => return Err(error.into()),
        }
    }
}

impl View {
    /// Where the tree of a code root starts. It may not exist.
    pub fn code_base(&self, root: &CodeBase) -> PathBuf {
        self.path.join(CODE).join(&root.0)
    }

    /// Give each of these files its place in the tree. The answers have the order of
    /// the files. An error is one of the folder itself, and ends the read.
    pub fn link(&self, wanted: &[Wanted]) -> io::Result<Vec<Linked>> {
        let mut linked = Vec::with_capacity(wanted.len());
        for group in wanted.chunks(LINKS_AT_ONCE) {
            let home = self.files.open_existing().map_err(unusable)?;
            for one in group {
                linked.push(match &home {
                    Some(home) => self.link_one(home, one)?,
                    None => Linked::No("no_copy"),
                });
            }
        }
        Ok(linked)
    }

    fn link_one(&self, home: &OpenHome, wanted: &Wanted) -> io::Result<Linked> {
        let (top, names, key): (_, &[String], _) = match wanted {
            Wanted::Document { key, name } => {
                ([DOCUMENTS, key.as_str()], std::slice::from_ref(name), key)
            }
            Wanted::Code { root, names, key } => ([CODE, &root.0], names, key),
        };
        let Some((name, folders)) = names.split_last() else {
            return Ok(Linked::No("name"));
        };
        // Before the first folder is made.
        if names.iter().any(|name| name_refusal(name).is_some()) {
            return Ok(Linked::No("name"));
        }
        let length = names.iter().map(|name| name.len() + 1).sum::<usize>() - 1;
        if folders.len() > VIEW_MAX_DEPTH || length > VIEW_MAX_PATH {
            return Ok(Linked::No("too_deep"));
        }

        let mut folder = self.folder.try_clone()?;
        let mut path = self.path.clone();
        for name in top.into_iter().chain(folders.iter().map(String::as_str)) {
            folder = match make_folder(&folder, name) {
                Ok(folder) => folder,
                Err(error) if is_no_folder(&error) => return Ok(Linked::No("taken")),
                Err(error) => return Err(error),
            };
            path.push(name);
        }
        path.push(name);
        match home.link(key, &folder, name) {
            Ok(true) => Ok(Linked::Yes(path)),
            Ok(false) => Ok(Linked::No("no_copy")),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => Ok(Linked::No("taken")),
            Err(error) => Err(error),
        }
    }
}

/// Whether opening a folder failed because a file or a link has its name.
fn is_no_folder(error: &io::Error) -> bool {
    error
        .raw_os_error()
        .is_some_and(|raw| [Errno::NOTDIR, Errno::LOOP].contains(&Errno::from_raw_os_error(raw)))
}

/// Open the folder `name` in `parent`, and make it when it is not there.
///
/// Unlike `files::enter` it flushes nothing: a tree means nothing after a power cut,
/// and a read makes up to 20,000 folders.
fn make_folder(parent: &File, name: &str) -> io::Result<File> {
    match rustix::fs::mkdirat(parent, name, Mode::RWXU) {
        Ok(()) | Err(Errno::EXIST) => {}
        Err(error) => return Err(error.into()),
    }
    enter(parent, name, false)?.ok_or_else(|| Errno::NOENT.into())
}

/// Open a folder to walk it, `None` when it is none, or a link, or not there.
fn walked(parent: &File, name: impl Arg) -> io::Result<Option<File>> {
    let opened = rustix::fs::openat(
        parent,
        name,
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::empty(),
    );
    match opened {
        Ok(folder) => Ok(Some(folder.into())),
        Err(Errno::NOENT | Errno::NOTDIR | Errno::LOOP) => Ok(None),
        Err(error) => Err(error.into()),
    }
}

/// The names in a folder, without `.` and `..`.
fn names_in(folder: &File) -> io::Result<Vec<CString>> {
    let mut names = Vec::new();
    for entry in Dir::read_from(folder)? {
        let name = entry?.file_name().to_owned();
        if name.as_c_str() != c"." && name.as_c_str() != c".." {
            names.push(name);
        }
    }
    Ok(names)
}

/// The names of the trees and the pictures in a user's folder.
fn made_names(user: &File) -> io::Result<Vec<String>> {
    let names = names_in(user)?.into_iter();
    let names = names.filter_map(|name| name.into_string().ok());
    Ok(names
        .filter(|name| name.starts_with(VIEW) || name.starts_with(FIGURE))
        .collect())
}

/// Remove `name` and all that is in it. A link goes itself, and never its target.
fn remove_tree(parent: &File, name: &str) -> io::Result<()> {
    let name = CString::new(name).map_err(io::Error::other)?;
    remove_below(parent, &name, 0)
}

fn remove_below(parent: &File, name: &CString, depth: usize) -> io::Result<()> {
    if depth > DEEPEST {
        return Err(io::Error::other(
            "a named tree is deeper than one can be made",
        ));
    }
    let flags = match walked(parent, name.as_c_str())? {
        Some(folder) => {
            for name in names_in(&folder)? {
                remove_below(&folder, &name, depth + 1)?;
            }
            AtFlags::REMOVEDIR
        }
        None => AtFlags::empty(),
    };
    match rustix::fs::unlinkat(parent, name.as_c_str(), flags) {
        Ok(()) | Err(Errno::NOENT) => Ok(()),
        Err(error) => Err(error.into()),
    }
}

/// Take a document out of every tree, also when its copy was replaced since.
pub(super) fn remove_document(user: &File, key: &MapKey) -> io::Result<()> {
    for name in made_names(user)? {
        let Some(view) = walked(user, name.as_str())? else {
            continue;
        };
        if let Some(documents) = walked(&view, DOCUMENTS)? {
            remove_tree(&documents, key.as_str())?;
        }
    }
    Ok(())
}

/// The names that copies have in the trees and as pictures of one user.
///
/// A tree holds at most 20,000 files. For each it keeps a name and a number, and
/// for each folder the same, so a few MiB.
#[derive(Debug, Default)]
pub(super) struct OtherNames {
    /// Each folder that was walked: the one it is in, and its name there.
    folders: Vec<(Option<usize>, CString)>,
    /// By device and inode, the names a file has, each with its folder.
    files: HashMap<(u64, u64), Vec<(usize, CString)>>,
}

impl OtherNames {
    pub fn read(user: &File) -> io::Result<Self> {
        let mut found = Self::default();
        for name in made_names(user)? {
            let name = CString::new(name).map_err(io::Error::other)?;
            found.walk(user, None, name, 0)?;
        }
        Ok(found)
    }

    fn walk(
        &mut self,
        parent: &File,
        within: Option<usize>,
        name: CString,
        depth: usize,
    ) -> io::Result<()> {
        let Some(folder) = walked(parent, name.as_c_str())? else {
            return Ok(());
        };
        let here = self.folders.len();
        self.folders.push((within, name));
        for name in names_in(&folder)? {
            let stat = match rustix::fs::statat(&folder, &name, AtFlags::SYMLINK_NOFOLLOW) {
                Ok(stat) => stat,
                // A picture's name can go at any time.
                Err(Errno::NOENT) => continue,
                Err(error) => return Err(error.into()),
            };
            if kind(&stat).is_dir() {
                // What is deeper was not made here, so its names do not count.
                if depth < DEEPEST {
                    self.walk(&folder, Some(here), name, depth + 1)?;
                }
            } else if kind(&stat).is_file() {
                let file = (stat.st_dev, stat.st_ino);
                self.files.entry(file).or_default().push((here, name));
            }
        }
        Ok(())
    }

    fn of(&self, file: &Stat) -> &[(usize, CString)] {
        let names = self.files.get(&(file.st_dev, file.st_ino));
        names.map_or(&[], Vec::as_slice)
    }

    /// How many of these names the file has.
    pub fn count(&self, file: &Stat) -> u64 {
        self.of(file).len() as u64
    }

    /// Remove all of them. Each folder is opened from the user's folder down.
    pub fn remove(&self, user: &File, file: &Stat) -> io::Result<()> {
        'names: for (folder, name) in self.of(file) {
            let mut way = Vec::new();
            let mut at = Some(*folder);
            while let Some(folder) = at {
                let (within, name) = &self.folders[folder];
                way.push(name);
                at = *within;
            }
            let mut folder = user.try_clone()?;
            for name in way.into_iter().rev() {
                match walked(&folder, name.as_c_str())? {
                    Some(next) => folder = next,
                    None => continue 'names,
                }
            }
            // Only the file that was counted, not another that has its name now.
            match rustix::fs::statat(&folder, name, AtFlags::SYMLINK_NOFOLLOW) {
                Ok(now) if (now.st_dev, now.st_ino) == (file.st_dev, file.st_ino) => {}
                Ok(_) | Err(Errno::NOENT) => continue,
                Err(error) => return Err(error.into()),
            }
            match rustix::fs::unlinkat(&folder, name, AtFlags::empty()) {
                Ok(()) | Err(Errno::NOENT) => {}
                Err(error) => return Err(error.into()),
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::os::unix::fs::{MetadataExt, PermissionsExt, symlink};
    use std::process::{Command, Stdio};

    use sha2::{Digest, Sha256};
    use tempfile::TempDir;

    use super::super::files::{FileLimits, Progress};
    use super::*;
    use crate::db::keys::hex_digest;

    const DATABASE: &str = "laptop_kb";
    const LIMITS: FileLimits = FileLimits {
        max_file: 1 << 20,
        max_user: 1 << 20,
        reserve: 0,
    };

    fn key(n: u32) -> MapKey {
        MapKey::parse(&format!("{n:032x}")).unwrap()
    }

    fn root() -> CodeBase {
        CodeBase::parse(key(100).as_str()).unwrap()
    }

    /// A user's folder with the copies 1 to 3, each holding its number as text.
    fn user() -> (TempDir, UserFiles) {
        let dir = tempfile::tempdir().unwrap();
        fs::set_permissions(dir.path(), PermissionsExt::from_mode(0o700)).unwrap();
        let files = UserFiles::for_database(dir.path(), DATABASE, LIMITS).unwrap();
        for n in 1..=3 {
            send(&files, n, n.to_string().as_bytes());
        }
        (dir, files)
    }

    fn send(files: &UserFiles, n: u32, bytes: &[u8]) {
        let sha = hex_digest(&Sha256::digest(bytes));
        let home = files.open().unwrap();
        let sent = home.write_part(&key(n), 0, bytes, bytes.len() as u64, &sha);
        assert_eq!(sent.unwrap(), Progress::Kept);
    }

    fn document(n: u32, name: &str) -> Wanted {
        Wanted::Document {
            key: key(n),
            name: name.into(),
        }
    }

    fn code(n: u32, names: &[&str]) -> Wanted {
        Wanted::Code {
            root: root(),
            names: names.iter().map(|name| name.to_string()).collect(),
            key: key(n),
        }
    }

    fn one(view: &View, wanted: Wanted) -> Linked {
        view.link(&[wanted]).unwrap().pop().unwrap()
    }

    fn read(linked: &Linked) -> String {
        let Linked::Yes(path) = linked else {
            panic!("not linked: {linked:?}")
        };
        fs::read_to_string(path).unwrap()
    }

    fn user_dir(files: &UserFiles) -> PathBuf {
        files.home().parent().unwrap().to_owned()
    }

    fn names(folder: &Path) -> Vec<String> {
        let entries = fs::read_dir(folder).unwrap();
        let mut names: Vec<String> = entries
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        names
    }

    #[test]
    fn two_documents_with_one_name_are_both_linked() {
        let (_dir, files) = user();
        let view = files.open_view("j").unwrap();
        let linked = view.link(&[document(1, "notes.md"), document(2, "notes.md")]);
        let linked = linked.unwrap();
        assert_eq!(
            (read(&linked[0]), read(&linked[1])),
            ("1".into(), "2".into())
        );
        // Under names of a read a copy is still a copy.
        let home = files.open().unwrap();
        assert!(home.has_copy(&key(1), 1).unwrap());
        assert!(
            home.holds(&key(1), 1, &hex_digest(&Sha256::digest(b"1")))
                .unwrap()
        );
    }

    #[test]
    fn a_code_file_sits_at_its_place_below_the_root() {
        let (_dir, files) = user();
        let view = files.open_view("j").unwrap();
        let linked = one(&view, code(1, &["src", "a b", "lib.rs"]));
        assert_eq!(read(&linked), "1");
        let path = view.code_base(&root()).join("src/a b/lib.rs");
        assert_eq!(linked, Linked::Yes(path));
        // A file where the next one needs a folder, and the same place twice.
        assert_eq!(
            one(&view, code(2, &["src", "a b", "lib.rs", "x"])),
            Linked::No("taken")
        );
        assert_eq!(
            one(&view, code(2, &["src", "a b", "lib.rs"])),
            Linked::No("taken")
        );
        assert!(CodeBase::parse("../x").is_none() && CodeBase::parse(ROOT_KEY).is_some());
    }

    #[test]
    fn a_name_that_is_no_name_is_not_linked() {
        let (dir, files) = user();
        let view = files.open_view("j").unwrap();
        let tree = names(&view.path);
        for name in ["..", ".", "a/b", "", "/etc", "a\0b"] {
            assert_eq!(
                one(&view, document(1, name)),
                Linked::No("name"),
                "{name:?}"
            );
            let places = [vec![name, "a.py"], vec!["src", name]];
            for names in places {
                assert_eq!(one(&view, code(1, &names)), Linked::No("name"), "{name:?}");
            }
        }
        assert_eq!(one(&view, code(1, &[])), Linked::No("name"));
        assert_eq!(names(&view.path), tree);
        assert!(names(&view.path.join(DOCUMENTS)).is_empty());
        assert!(names(&view.path.join(CODE)).is_empty());
        assert_eq!(names(dir.path()), [DATABASE]);
        for job in ["", "..", "a/b", &"j".repeat(65)] {
            assert!(files.open_view(job).is_err() && files.remove_view(job).is_err());
        }
    }

    #[test]
    fn a_planted_link_on_the_way_is_not_followed() {
        let (_dir, files) = user();
        let outside = tempfile::tempdir().unwrap();
        // `code/<root>`, a folder below it, and the folder of a document.
        for (place, wanted) in [
            (format!("{CODE}/{}", root().0), code(1, &["src", "a.py"])),
            (
                format!("{CODE}/{}/src", root().0),
                code(1, &["src", "a.py"]),
            ),
            (
                format!("{DOCUMENTS}/{}", key(1).as_str()),
                document(1, "a.md"),
            ),
        ] {
            let view = files.open_view("j").unwrap();
            let place = view.path.join(place);
            fs::create_dir_all(place.parent().unwrap()).unwrap();
            fs::set_permissions(place.parent().unwrap(), PermissionsExt::from_mode(0o700)).unwrap();
            symlink(outside.path(), &place).unwrap();
            assert_eq!(
                one(&view, wanted),
                Linked::No("taken"),
                "{}",
                place.display()
            );
            assert!(names(outside.path()).is_empty());
        }
        // The tree itself.
        let tree = user_dir(&files).join("view-k");
        symlink(outside.path(), &tree).unwrap();
        files.open_view("k").unwrap();
        assert!(fs::symlink_metadata(&tree).unwrap().is_dir());
        assert!(names(outside.path()).is_empty());
    }

    #[test]
    fn a_planted_link_at_the_key_is_not_opened() {
        let (_dir, files) = user();
        let outside = tempfile::tempdir().unwrap();
        let secret = outside.path().join("secret");
        fs::write(&secret, "secret").unwrap();
        symlink(&secret, files.home().join(key(4).as_str())).unwrap();
        fs::hard_link(&secret, files.home().join(key(5).as_str())).unwrap();
        let view = files.open_view("j").unwrap();
        for n in [4, 5, 6] {
            assert_eq!(
                one(&view, document(n, "a.md")),
                Linked::No("no_copy"),
                "{n}"
            );
            assert!(files.named_copy(&key(n), "png").unwrap().is_none());
        }
        assert_eq!(names(&user_dir(&files)), ["home", "lock", "view-j"]);
    }

    #[test]
    fn the_65th_level_is_refused_and_the_64th_is_not() {
        let (_dir, files) = user();
        let view = files.open_view("j").unwrap();
        let place = |folders: usize| {
            let mut names = vec!["d"; folders];
            names.push("a.py");
            names
        };
        assert_eq!(one(&view, code(1, &place(65))), Linked::No("too_deep"));
        assert!(names(&view.path.join(CODE)).is_empty());
        assert_eq!(read(&one(&view, code(1, &place(64)))), "1");

        // 11 names of 255 bytes with their slashes, and one of the rest.
        let long = "d".repeat(255);
        let place = |bytes: usize| {
            let mut names = vec![long.clone(); 11];
            names.push("e".repeat(bytes - 11 * 256));
            names
        };
        let wanted = |bytes| Wanted::Code {
            root: root(),
            names: place(bytes),
            key: key(2),
        };
        assert_eq!(one(&view, wanted(3_001)), Linked::No("too_deep"));
        assert!(matches!(one(&view, wanted(3_000)), Linked::Yes(_)));
        // The deepest tree there can be is removed whole.
        files.remove_view("j").unwrap();
        assert_eq!(names(&user_dir(&files)), ["home", "lock"]);
    }

    #[test]
    fn a_new_upload_does_not_change_the_linked_bytes() {
        let (_dir, files) = user();
        let view = files.open_view("j").unwrap();
        let linked = one(&view, document(1, "a.md"));
        send(&files, 1, b"new");
        assert_eq!(read(&linked), "1");
        assert_eq!(
            fs::read(files.home().join(key(1).as_str())).unwrap(),
            b"new"
        );
    }

    #[test]
    fn a_removed_copy_has_no_name_left() {
        let (_dir, files) = user();
        let view = files.open_view("j").unwrap();
        let linked = view.link(&[
            document(1, "a.md"),
            code(1, &["src", "a.py"]),
            document(2, "b.md"),
            code(3, &["src", "c.py"]),
        ]);
        let linked = linked.unwrap();
        // A document goes also when other bytes were sent since.
        send(&files, 2, b"new");
        let home = files.open().unwrap();
        for n in [1, 2] {
            assert!(home.remove(&key(n)).unwrap());
        }
        for gone in &linked[..3] {
            let Linked::Yes(path) = gone else { panic!() };
            assert!(!path.exists(), "{}", path.display());
        }
        assert_eq!(read(&linked[3]), "3");
        assert!(home.has_copy(&key(3), 1).unwrap());
    }

    #[test]
    fn removing_a_tree_leaves_the_copies_and_follows_no_link() {
        let (_dir, files) = user();
        let outside = tempfile::tempdir().unwrap();
        fs::write(outside.path().join("kept"), "x").unwrap();
        let view = files.open_view("j").unwrap();
        view.link(&[document(1, "a.md"), code(2, &["a.py"])])
            .unwrap();
        symlink(outside.path(), view.path.join("out")).unwrap();
        files.remove_view("j").unwrap();
        files.remove_view("j").unwrap();
        assert_eq!(names(&user_dir(&files)), ["home", "lock"]);
        assert_eq!(names(outside.path()), ["kept"]);
        assert_eq!(names(&files.home()).len(), 3);
        let copy = files.home().join(key(1).as_str());
        assert_eq!(fs::metadata(copy).unwrap().nlink(), 1);
    }

    /// Not a test of its own: the process that `a_second_reader...` starts and kills.
    #[test]
    fn hold_the_read_lock_for_another_test() {
        let Some(dir) = std::env::var_os("HADES_TEST_READ_LOCK") else {
            return;
        };
        let files = UserFiles::for_database(Path::new(&dir), DATABASE, LIMITS).unwrap();
        let _lock = files.read_lock().unwrap().expect("a free lock");
        fs::write(Path::new(&dir).join("held"), "").unwrap();
        std::thread::sleep(Duration::from_secs(60));
    }

    #[test]
    fn a_second_reader_gets_no_lock_and_a_dead_one_frees_it() {
        let (dir, files) = user();
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "home::view::tests::hold_the_read_lock_for_another_test",
            ])
            .env("HADES_TEST_READ_LOCK", dir.path())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let start = Instant::now();
        while !dir.path().join("held").exists() {
            assert!(
                start.elapsed() < Duration::from_secs(30),
                "no lock was taken"
            );
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(files.read_lock().unwrap().is_none());
        // Nor is the tree of that read touched.
        files.open_view("theirs").unwrap();
        assert_eq!(files.clear_views(None).unwrap(), 0);
        child.kill().unwrap();
        child.wait().unwrap();
        let lock = files.read_lock().unwrap();
        assert!(lock.is_some());
        assert_eq!(files.clear_views(lock.as_ref()).unwrap(), 1);
    }

    #[test]
    fn a_lock_is_free_at_once_when_another_process_has_a_copy_of_it() {
        let (_dir, files) = user();
        let lock = files.read_lock().unwrap().unwrap();
        let copy = lock.0.try_clone().unwrap();
        assert!(files.read_lock().unwrap().is_none());
        drop(lock);
        assert!(files.read_lock().unwrap().is_some());
        drop(copy);
    }

    #[test]
    fn clear_views_leaves_the_tree_of_a_running_read() {
        let (_dir, files) = user();
        files.open_view("a").unwrap();
        let picture = files.named_copy(&key(1), "png").unwrap().unwrap();
        let lock = files.read_lock().unwrap().unwrap();
        assert_eq!(files.clear_views(None).unwrap(), 0);
        // A read that begins leaves the pictures of calls that run.
        assert_eq!(files.clear_views(Some(&lock)).unwrap(), 1);
        assert!(picture.path().exists());
        drop(lock);
        files.open_view("b").unwrap();
        assert_eq!(files.clear_views(None).unwrap(), 2);
        assert_eq!(names(&user_dir(&files)), ["home", "lock", READ_LOCK]);
        // Without a folder nothing is made.
        let dir = tempfile::tempdir().unwrap();
        fs::set_permissions(dir.path(), PermissionsExt::from_mode(0o700)).unwrap();
        // One that never had a copy: a dead read's tree goes and the lock stays.
        let bare = UserFiles::for_database(dir.path(), "bare_kb", LIMITS).unwrap();
        bare.open_view("dead").unwrap();
        drop(bare.read_lock().unwrap().unwrap());
        bare.remove_view("dead").unwrap();
        assert_eq!(names(&user_dir(&bare)), [READ_LOCK]);
        fs::remove_dir_all(user_dir(&bare)).unwrap();
        let none = UserFiles::for_database(dir.path(), DATABASE, LIMITS).unwrap();
        assert_eq!(none.clear_views(None).unwrap(), 0);
        none.remove_view("j").unwrap();
        assert!(names(dir.path()).is_empty());
    }

    #[test]
    fn a_named_copy_goes_when_it_is_dropped() {
        let (_dir, files) = user();
        for (ext, name) in [
            ("png", "file.png"),
            ("", "file"),
            ("PNG", "file"),
            ("../x", "file"),
            ("aaaaaaaaaaaaaaaaa", "file"),
        ] {
            let copy = files.named_copy(&key(1), ext).unwrap().unwrap();
            assert_eq!(copy.path().file_name().unwrap(), name);
            assert_eq!(fs::read(copy.path()).unwrap(), b"1");
            drop(copy);
            assert_eq!(names(&user_dir(&files)), ["home", "lock"], "{ext}");
        }
    }
}
