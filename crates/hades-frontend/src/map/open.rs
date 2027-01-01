//! Opening the files that are uploaded, and no other file (g13 step 2).
//!
//! What leaves the machine is decided here, at the moment that a file is read and
//! again before each part of it is sent: by the settings as they are then, and by
//! what the walk recorded.

use std::cell::RefCell;
use std::fs::File;
use std::os::fd::{AsFd, OwnedFd};
use std::path::{Path, PathBuf};

use anyhow::Context;
use rustix::fs::{CWD, Mode, OFlags, openat};
use rustix::io::Errno;

use super::settings::{KeyWay, Marked, Place, Settings, identity};
use super::walk::{Kind, Verdict, Walk, goes_only_on, join, stamp, verdict};

/// Why a file was not opened.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NotOpened {
    /// It is not what the walk recorded any more, or it is not there.
    Changed,
    /// The system does not let this user read it, or cannot.
    Unreadable,
    /// The settings keep it on this machine now.
    Withheld,
}

/// The indexes of the folders above an entry and of the entry, without the root.
fn way_to(walk: &Walk, entry: usize) -> Vec<usize> {
    let above = |at: &usize| walk.entries[*at].parent;
    let mut way: Vec<usize> = std::iter::successors(Some(entry), above).collect();
    way.pop();
    way.reverse();
    way
}

/// The path of an entry below the root, with `/`.
pub(crate) fn path_of(walk: &Walk, entry: usize) -> String {
    let way = way_to(walk, entry);
    way.iter()
        .fold(String::new(), |rel, at| join(&rel, &walk.entries[*at].name))
}

fn open_flags() -> OFlags {
    OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::CLOEXEC
}

const ROOT_UNREAD: &str = "the mapped folder cannot be read";

/// The mapped folder, for [`open_entry`]. `root` is its real path.
pub(crate) fn open_root(root: &Path) -> anyhow::Result<OwnedFd> {
    let flags = open_flags() | OFlags::DIRECTORY;
    openat(CWD, root, flags, Mode::empty()).context(ROOT_UNREAD)
}

/// Open the file that the walk recorded, and no other.
///
/// It goes down from the open root one name at a time and takes no link, so
/// nothing that was put on the way since can lead it elsewhere. NONBLOCK: a pipe
/// in the place of the file opens at once, and is then refused.
pub(crate) fn open_entry(root: &OwnedFd, walk: &Walk, entry: usize) -> Result<File, NotOpened> {
    let Kind::File {
        size,
        mtime,
        link: false,
    } = &walk.entries[entry].kind
    else {
        return Err(NotOpened::Changed);
    };
    let not_opened = |error: Errno| match error {
        Errno::NOENT | Errno::NOTDIR | Errno::LOOP | Errno::NXIO | Errno::NODEV => {
            NotOpened::Changed
        }
        _ => NotOpened::Unreadable,
    };
    let mut at: Option<File> = None;
    for index in way_to(walk, entry) {
        let seen = &walk.entries[index];
        let kind = match seen.kind {
            Kind::Folder { .. } => OFlags::DIRECTORY,
            Kind::File { .. } => OFlags::NONBLOCK | OFlags::NOCTTY,
        };
        let above = at.as_ref().map_or(root.as_fd(), AsFd::as_fd);
        let next = openat(
            above,
            seen.name.as_str(),
            open_flags() | kind,
            Mode::empty(),
        )
        .map_err(not_opened)?;
        let next = File::from(next);
        let meta = next.metadata().map_err(|_| NotOpened::Unreadable)?;
        if identity(&meta) != (seen.dev, seen.ino) {
            return Err(NotOpened::Changed);
        }
        at = Some(next);
    }
    let file = at.ok_or(NotOpened::Changed)?;
    let meta = file.metadata().map_err(|_| NotOpened::Unreadable)?;
    let time = meta.modified().map_err(|_| NotOpened::Unreadable)?;
    let same = meta.is_file() && meta.len() == *size && stamp(time) == *mtime;
    same.then_some(file).ok_or(NotOpened::Changed)
}

/// Whether these settings let the walk's entry leave the machine: the rules by
/// which a walk would record it, but for the ignore files, which promise nothing.
fn may_leave(walk: &Walk, entry: usize, settings: &Settings, marked: &Marked) -> bool {
    let settings = &*settings.with_marked(marked);
    let mut above_dev = walk.entries[0].dev;
    let mut rel = String::new();
    let mut only_the_way = false;
    // What the marks say of the folder that holds the file.
    let mut inside = settings.place("");
    let mut keys = KeyWay::default();
    for index in way_to(walk, entry) {
        let seen = &walk.entries[index];
        rel = join(&rel, &seen.name);
        if !matches!(seen.kind, Kind::Folder { .. }) {
            // Not one that is only the way to a mark either.
            if settings.place(&rel) != Place::On {
                return false;
            }
            break;
        }
        let known = (seen.dev, seen.ino);
        if marked.private.contains(&known)
            || marked.closed.contains(&known)
            || (marked.not_mapped.contains(&known) && settings.place(&rel) != Place::Way)
            || verdict(&seen.name, &rel, seen.dev, above_dev, settings) != Verdict::Open
        {
            return false;
        }
        let allowed;
        (keys, allowed) = keys.enter(&marked.keys, &marked.claude, Some(known), &seen.name);
        if allowed == Place::Off {
            return false;
        }
        above_dev = seen.dev;
        only_the_way = goes_only_on(only_the_way, &seen.name, &rel, settings);
        inside = match allowed {
            Place::On => settings.place(&rel),
            other => other,
        };
    }
    !only_the_way && inside == Place::On
}

/// The one door through which a file leaves the machine.
pub(crate) struct Gate<'a> {
    root: PathBuf,
    folder: OwnedFd,
    walk: &'a Walk,
    /// Reads the settings file again.
    settings: &'a dyn Fn() -> anyhow::Result<Settings>,
    /// What the last reading gave, `None` before the first one and when they were in
    /// doubt.
    last: RefCell<Option<(Settings, Marked)>>,
}

impl<'a> Gate<'a> {
    pub(crate) fn new(
        root: &Path,
        walk: &'a Walk,
        settings: &'a dyn Fn() -> anyhow::Result<Settings>,
    ) -> anyhow::Result<Self> {
        // As in the walk: a link at the root itself is followed.
        let root = root.canonicalize().context(ROOT_UNREAD)?;
        let folder = open_root(&root)?;
        Ok(Self {
            root,
            folder,
            walk,
            settings,
            last: RefCell::new(None),
        })
    }

    /// The file of an entry, when the settings as they are now let it go and it is
    /// still the one that the walk recorded, with the same size and time.
    ///
    /// Settings in doubt are an error, and the run stops.
    pub(crate) fn open(&self, entry: usize) -> anyhow::Result<Result<File, NotOpened>> {
        self.read_settings()?;
        if !self.may_be_named(entry) {
            return Ok(Err(NotOpened::Withheld));
        }
        Ok(open_entry(&self.folder, self.walk, entry))
    }

    /// Reads the settings again, for [`Gate::may_be_named`].
    pub(crate) fn read_settings(&self) -> anyhow::Result<()> {
        // An error on the way leaves the settings in doubt.
        self.last.replace(None);
        let changed = "the settings, which are read again as the run goes on";
        let settings = (self.settings)().context(changed)?;
        let marked = settings.check_folders(&self.root).context(changed)?;
        self.last.replace(Some((settings, marked)));
        Ok(())
    }

    /// Whether the settings as they were last read let this entry leave the machine.
    /// Only then is its name written anywhere.
    pub(crate) fn may_be_named(&self, entry: usize) -> bool {
        let last = self.last.borrow();
        let settings = last.as_ref();
        settings.is_some_and(|(settings, marked)| may_leave(self.walk, entry, settings, marked))
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::io::Read;
    use std::os::unix::fs::{MetadataExt as _, symlink};

    use super::super::testing::{Locked, in_time, is_superuser, make_pipe, put};
    use super::super::walk::walk_for_tests;
    use super::*;

    fn walked(root: &Path) -> Walk {
        walk_for_tests(root, &Settings::default()).unwrap()
    }

    fn entry(walk: &Walk, path: &str) -> usize {
        (1..walk.entries.len())
            .find(|at| path_of(walk, *at) == path)
            .unwrap()
    }

    fn open(root: &Path, walk: &Walk, path: &str) -> Result<File, NotOpened> {
        let folder = File::open(root).unwrap().into();
        open_entry(&folder, walk, entry(walk, path))
    }

    #[test]
    fn the_recorded_file_is_opened() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "a b/c/x.md", "the text");
        put(dir.path(), "top.md", "top");
        let walk = walked(dir.path());
        for (path, text) in [("a b/c/x.md", "the text"), ("top.md", "top")] {
            let mut held = String::new();
            open(dir.path(), &walk, path)
                .unwrap()
                .read_to_string(&mut held)
                .unwrap();
            assert_eq!(held, text);
        }
    }

    #[test]
    fn a_file_swapped_for_a_link_is_not_opened() {
        let dir = tempfile::tempdir().unwrap();
        let at = |path: &str| dir.path().join(path);
        put(dir.path(), "a/x.md", "same");
        symlink("x.md", at("a/link.md")).unwrap();
        let walk = walked(dir.path());
        // The link leads to the very file that was recorded.
        fs::rename(at("a/x.md"), at("a/y.md")).unwrap();
        symlink("y.md", at("a/x.md")).unwrap();
        for path in ["a/x.md", "a/link.md"] {
            let refused = open(dir.path(), &walk, path).unwrap_err();
            assert_eq!(refused, NotOpened::Changed, "{path}");
        }
    }

    #[test]
    fn a_folder_on_the_way_swapped_for_a_link_is_not_followed() {
        let dir = tempfile::tempdir().unwrap();
        let at = |path: &str| dir.path().join(path);
        put(dir.path(), "a/b/x.md", "same");
        let walk = walked(dir.path());
        fs::rename(at("a"), at("moved")).unwrap();
        assert_eq!(
            open(dir.path(), &walk, "a/b/x.md").unwrap_err(),
            NotOpened::Changed
        );
        symlink("moved", at("a")).unwrap();
        assert_eq!(
            open(dir.path(), &walk, "a/b/x.md").unwrap_err(),
            NotOpened::Changed
        );
        // Another real folder that holds the same file is another place.
        fs::remove_file(at("a")).unwrap();
        fs::create_dir_all(at("a/b")).unwrap();
        fs::hard_link(at("moved/b/x.md"), at("a/b/x.md")).unwrap();
        assert_eq!(
            open(dir.path(), &walk, "a/b/x.md").unwrap_err(),
            NotOpened::Changed
        );
    }

    #[test]
    fn a_pipe_in_place_of_the_file_does_not_block() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "x.md", "");
        let walk = walked(dir.path());
        fs::remove_file(dir.path().join("x.md")).unwrap();
        make_pipe(&dir.path().join("x.md"));
        let root = dir.path().to_owned();
        let refused = in_time(move || open(&root, &walk, "x.md").err());
        assert_eq!(refused, Some(NotOpened::Changed));
    }

    #[test]
    fn a_file_that_changed_since_the_walk_is_not_sent() {
        let dir = tempfile::tempdir().unwrap();
        let at = |path: &str| dir.path().join(path);
        for name in ["size", "time", "inode"] {
            put(dir.path(), name, "text");
        }
        let walk = walked(dir.path());
        let time = fs::metadata(at("size")).unwrap().modified().unwrap();
        let set_time = |name: &str, time| {
            let file = File::options().write(true).open(at(name)).unwrap();
            file.set_modified(time).unwrap();
        };
        fs::write(at("size"), "longer text").unwrap();
        set_time("size", time);
        set_time("time", time + std::time::Duration::from_secs(1));
        let time = fs::metadata(at("inode")).unwrap().modified().unwrap();
        fs::write(at("new"), "text").unwrap();
        set_time("new", time);
        fs::rename(at("new"), at("inode")).unwrap();
        for name in ["size", "time", "inode"] {
            let refused = open(dir.path(), &walk, name).unwrap_err();
            assert_eq!(refused, NotOpened::Changed, "{name}");
        }
    }

    #[test]
    fn a_file_that_may_not_be_read_is_told_apart() {
        if is_superuser() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "a/x.md", "text");
        let walk = walked(dir.path());
        let _locked = Locked::new(dir.path().join("a/x.md"));
        assert_eq!(
            open(dir.path(), &walk, "a/x.md").unwrap_err(),
            NotOpened::Unreadable
        );
    }

    /// The settings are those of the moment, whatever they were at the walk.
    #[test]
    fn the_settings_of_the_moment_decide() {
        let dir = tempfile::tempdir().unwrap();
        for path in ["a/b/x.md", "ab/x.md", ".config/app/x.md"] {
            put(dir.path(), path, "text");
        }
        let list = |entries: &[&str]| entries.iter().map(|e| e.to_string()).collect();
        let with = |private: &[&str], closed: &[&str], open: &[&str]| Settings {
            private: list(private),
            closed: list(closed),
            open: list(open),
            ..Settings::default()
        };
        let walk = walk_for_tests(dir.path(), &with(&[], &[], &[".config/app"])).unwrap();
        let ask = |path: &str, now: Settings| {
            let now = std::cell::Cell::new(Some(now));
            let read = || Ok(now.take().unwrap());
            let gate = Gate::new(dir.path(), &walk, &read).unwrap();
            gate.open(entry(&walk, path)).map(|file| file.err())
        };
        const OUT: Option<NotOpened> = Some(NotOpened::Withheld);
        for (path, now, refused) in [
            ("a/b/x.md", with(&[], &[], &[]), None),
            ("a/b/x.md", with(&["a"], &[], &[]), OUT),
            ("a/b/x.md", with(&["a/b"], &[], &[]), OUT),
            ("a/b/x.md", with(&[], &["a"], &[]), OUT),
            ("a/b/x.md", with(&[], &["a/b"], &[]), OUT),
            ("a/b/x.md", with(&["ab"], &[], &[]), None),
            (".config/app/x.md", with(&[], &[], &[".config/app"]), None),
            (".config/app/x.md", with(&[], &[], &[]), OUT),
            // Now only the way down to another opened folder.
            (
                ".config/app/x.md",
                with(&[], &[], &[".config/app/deep"]),
                OUT,
            ),
        ] {
            assert_eq!(ask(path, now).unwrap(), refused, "{path}");
        }
        // An entry that names no folder is in doubt, and the run stops.
        let error = format!("{:#}", ask("a/b/x.md", with(&["A"], &[], &[])).unwrap_err());
        assert!(error.contains("entry 1 of private"), "{error}");
    }

    /// A bind mount or another letter case gives a folder a second name, and the
    /// settings then know it by its identity.
    #[test]
    fn a_folder_that_the_settings_know_by_identity_stays_here() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "a/b/x.md", "text");
        let walk = walked(dir.path());
        let folder = &walk.entries[entry(&walk, "a")];
        let known = vec![(folder.dev, folder.ino)];
        let settings = Settings::default();
        let file = entry(&walk, "a/b/x.md");
        assert!(may_leave(&walk, file, &settings, &Marked::default()));
        for marked in [
            Marked {
                private: known.clone(),
                ..Marked::default()
            },
            Marked {
                closed: known,
                ..Marked::default()
            },
        ] {
            assert!(!may_leave(&walk, file, &settings, &marked));
        }
    }

    /// A disk that `open` names goes, and only as long as it is named. A disk that is
    /// mounted deeper down does not go with it.
    #[test]
    fn a_file_on_another_disk_goes_when_the_settings_open_it() {
        let dir = tempfile::tempdir().unwrap();
        for path in ["disk/code/x.md", "disk/deep/x.md"] {
            put(dir.path(), path, "text");
        }
        let mut walk = walked(dir.path());
        for (path, dev) in [("disk", 2), ("disk/code", 2), ("disk/deep", 3)] {
            let at = entry(&walk, path);
            walk.entries[at].dev = walk.entries[0].dev + dev;
        }
        let may = |path: &str, open: &[&str]| {
            let settings = Settings {
                open: open.iter().map(|e| e.to_string()).collect(),
                ..Settings::default()
            };
            may_leave(&walk, entry(&walk, path), &settings, &Marked::default())
        };
        assert!(may("disk/code/x.md", &["disk"]));
        assert!(!may("disk/code/x.md", &[]));
        assert!(!may("disk/deep/x.md", &["disk"]));
        assert!(may("disk/deep/x.md", &["disk", "disk/deep"]));
    }

    /// The settings of the moment, as for a private folder.
    #[test]
    fn a_file_of_a_folder_that_lost_its_mark_is_withheld() {
        let dir = tempfile::tempdir().unwrap();
        for path in ["a/b/x.md", "a/y.md"] {
            put(dir.path(), path, "text");
        }
        let list = |entries: &[&str]| entries.iter().map(|e| e.to_string()).collect::<Vec<_>>();
        let with = |mapped: &[&str], not_mapped: &[&str]| Settings {
            mapped: Some(list(mapped)),
            not_mapped: list(not_mapped),
            ..Settings::default()
        };
        let walk = walk_for_tests(dir.path(), &with(&["a"], &[])).unwrap();
        for (path, now, refused) in [
            ("a/b/x.md", with(&["a"], &[]), false),
            ("a/b/x.md", with(&[], &[]), true),
            ("a/b/x.md", with(&["a"], &["a/b"]), true),
            ("a/y.md", with(&["a"], &["a/b"]), false),
            // Now only the way down to a marked folder.
            ("a/y.md", with(&["a/b"], &[]), true),
            ("a/b/x.md", with(&["a/b"], &[]), false),
        ] {
            let marked = now.check_folders(dir.path()).unwrap();
            let may = may_leave(&walk, entry(&walk, path), &now, &marked);
            assert_eq!(!may, refused, "{path}");
        }
        // By its identity, under another name.
        let folder = &walk.entries[entry(&walk, "a/b")];
        let marked = Marked {
            not_mapped: vec![(folder.dev, folder.ino)],
            ..Marked::default()
        };
        let file = entry(&walk, "a/b/x.md");
        assert!(!may_leave(&walk, file, &with(&["a"], &[]), &marked));
    }

    /// The settings are read again before each file.
    #[test]
    fn a_not_mapped_folder_that_goes_away_stops_the_gate() {
        let dir = tempfile::tempdir().unwrap();
        for path in ["a/b/x.md", "a/y.md"] {
            put(dir.path(), path, "text");
        }
        let now = || {
            Ok(Settings {
                mapped: Some(vec!["a".into()]),
                not_mapped: vec!["a/b".into()],
                ..Settings::default()
            })
        };
        let walk = walk_for_tests(dir.path(), &now().unwrap()).unwrap();
        let gate = Gate::new(dir.path(), &walk, &now).unwrap();
        let file = entry(&walk, "a/y.md");
        assert!(gate.open(file).unwrap().is_ok());
        fs::rename(dir.path().join("a/b"), dir.path().join("a/c")).unwrap();
        let error = format!("{:#}", gate.open(file).unwrap_err());
        assert!(error.contains("entry 1 of not_mapped"), "{error}");
        assert!(!gate.may_be_named(file));
    }

    /// An entry of `mapped` that names a file does not open the folder that holds it.
    #[test]
    fn a_named_file_in_a_folder_on_the_way_is_withheld() {
        let dir = tempfile::tempdir().unwrap();
        for path in ["a/b/x.md", "a/named.md"] {
            put(dir.path(), path, "text");
        }
        let with = |mapped: &[&str]| Settings {
            mapped: Some(mapped.iter().map(|e| e.to_string()).collect()),
            ..Settings::default()
        };
        let walk = walk_for_tests(dir.path(), &with(&["a"])).unwrap();
        let now = || Ok(with(&["a/b", "a/named.md"]));
        let gate = Gate::new(dir.path(), &walk, &now).unwrap();
        let named = gate.open(entry(&walk, "a/named.md")).unwrap();
        assert_eq!(named.err(), Some(NotOpened::Withheld));
        assert!(gate.open(entry(&walk, "a/b/x.md")).unwrap().is_ok());
    }

    #[test]
    fn a_disk_that_became_the_way_keeps_its_files() {
        let dir = tempfile::tempdir().unwrap();
        for path in ["a/disk/file.md", "a/disk/sub/x.md"] {
            put(dir.path(), path, "text");
        }
        let walk = walked(dir.path());
        let settings = Settings {
            mapped: Some(vec!["a".into(), "a/disk/sub".into()]),
            ..Settings::default()
        };
        let marked = Marked {
            apart: vec!["a/disk".into()],
            ..Marked::default()
        };
        let may = |path: &str| may_leave(&walk, entry(&walk, path), &settings, &marked);
        assert!(!may("a/disk/file.md"));
        assert!(may("a/disk/sub/x.md"));
    }

    #[test]
    fn a_not_mapped_folder_that_becomes_a_link_stops_the_gate() {
        let dir = tempfile::tempdir().unwrap();
        for path in ["a/b/x.md", "a/y.md"] {
            put(dir.path(), path, "text");
        }
        let now = || {
            Ok(Settings {
                mapped: Some(vec!["a".into()]),
                not_mapped: vec!["a/b".into()],
                ..Settings::default()
            })
        };
        let walk = walk_for_tests(dir.path(), &now().unwrap()).unwrap();
        let gate = Gate::new(dir.path(), &walk, &now).unwrap();
        fs::rename(dir.path().join("a/b"), dir.path().join("a/c")).unwrap();
        std::os::unix::fs::symlink("c", dir.path().join("a/b")).unwrap();
        let error = format!("{:#}", gate.open(entry(&walk, "a/y.md")).unwrap_err());
        assert!(error.contains("is a link"), "{error}");
    }

    /// A key folder can get its second name while the run goes on: by a link, and by
    /// a bind mount, which only its identity tells.
    #[test]
    fn a_folder_that_became_a_key_folder_is_withheld() {
        let dir = tempfile::tempdir().unwrap();
        for path in ["d/ssh/id", "d/claude/todos/x", "d/claude/plans/p"] {
            put(dir.path(), path, "text");
        }
        let walk = walked(dir.path());
        let of = |path: &str| {
            let meta = fs::metadata(dir.path().join(path)).unwrap();
            (meta.dev(), meta.ino())
        };
        let settings = Settings {
            mapped: Some(vec!["d".into()]),
            ..Settings::default()
        };
        let marked = Marked {
            keys: vec![of("d/ssh")],
            claude: vec![of("d/claude")],
            ..Marked::default()
        };
        let may = |path: &str| may_leave(&walk, entry(&walk, path), &settings, &marked);
        assert!(!may("d/ssh/id"));
        assert!(!may("d/claude/todos/x"));
        assert!(may("d/claude/plans/p"));

        let now = || Ok(settings.clone());
        let gate = Gate::new(dir.path(), &walk, &now).unwrap();
        symlink("d/ssh", dir.path().join(".ssh")).unwrap();
        let told = gate.open(entry(&walk, "d/ssh/id")).unwrap();
        assert_eq!(told.err(), Some(NotOpened::Withheld));
    }

    #[test]
    fn a_folder_that_the_identity_of_not_mapped_knows_stays_here() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "a/b/x.md", "text");
        let walk = walked(dir.path());
        let meta = fs::metadata(dir.path().join("a/b")).unwrap();
        let settings = Settings {
            mapped: Some(vec!["a".into()]),
            ..Settings::default()
        };
        let may = |marked: &Marked| may_leave(&walk, entry(&walk, "a/b/x.md"), &settings, marked);
        assert!(may(&Marked::default()));
        assert!(!may(&Marked {
            not_mapped: vec![(meta.dev(), meta.ino())],
            ..Marked::default()
        }));
    }

    /// `not_mapped` leaves the file out, and a mark below it makes it only the way.
    #[test]
    fn a_file_that_became_the_way_is_withheld() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "a/s.md", "text");
        let with = |mapped: &[&str], not_mapped: &[&str]| {
            let list = |entries: &[&str]| entries.iter().map(|e| e.to_string()).collect();
            Settings {
                mapped: Some(list(mapped)),
                not_mapped: list(not_mapped),
                ..Settings::default()
            }
        };
        let walk = walk_for_tests(dir.path(), &with(&["a"], &[])).unwrap();
        let now = || Ok(with(&["a", "a/s.md/child"], &["a/s.md"]));
        let gate = Gate::new(dir.path(), &walk, &now).unwrap();
        let file = gate.open(entry(&walk, "a/s.md")).unwrap();
        assert_eq!(file.err(), Some(NotOpened::Withheld));
    }
}
