//! The walk of the home folder (g13 step 1).
//!
//! It is the mapper's own loop and not `ignore::WalkBuilder`, which opens the
//! ignore files of every folder above the root and of every folder it skips
//! (`ignore` 0.4.25, `dir.rs:178` and `walk.rs:1142`). The design says that
//! nothing inside a closed folder is read. The crate still parses and matches
//! the rules.
//!
//! No link is followed: every entry is looked at with `symlink_metadata`, and
//! only a real folder is entered.

use std::env;
use std::fs::{File, Metadata, OpenOptions};
use std::io::{self, ErrorKind};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::Context;
use chrono::{DateTime, SecondsFormat, Utc};
use ignore::gitignore::Gitignore;

use super::rules::{Dialect, Global, Level, global_rules, ignored, in_repo, parse_rules};
use super::settings::{
    GIT_FOLDER, Identity, KeyWay, Marked, Place, Settings, identity, may_be_there, starts_disk,
};
use super::{SKIP_DIRS, read_capped};

/// The longest name the map takes, in bytes.
const MAX_NAME: usize = 255;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Kind {
    Folder {
        /// Why the walk did not look inside. `None` for an open folder.
        closed: Option<&'static str>,
        /// Whether it holds a `.git` entry. False for a closed folder, because
        /// nothing looked, and for one that is only the way down to an opened
        /// hidden folder, because it shows nothing but the way.
        repo: bool,
    },
    File {
        size: u64,
        mtime: String,
        /// A link is a file entry with the link's own size and time.
        link: bool,
    },
}

/// One folder or file. It holds no full path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    /// An index into [`Walk::entries`]. `None` for the root.
    pub parent: Option<usize>,
    /// Empty for the root, whose name can be the login name.
    pub name: String,
    pub dev: u64,
    pub ino: u64,
    pub btime: Option<String>,
    pub kind: Kind,
}

/// What the walk met and did not record. Numbers only, so that a name which
/// cannot be sent is not logged either.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Skipped {
    pub not_utf8: u64,
    pub special: u64,
    pub vanished: u64,
    pub name_too_long: u64,
}

impl Skipped {
    fn add(&mut self, other: &Skipped) {
        self.not_utf8 += other.not_utf8;
        self.special += other.special;
        self.vanished += other.vanished;
        self.name_too_long += other.name_too_long;
    }
}

#[derive(Debug)]
pub struct Walk {
    /// The walked folder. It stays on this machine: a file of the walk is found
    /// again from here, and no request holds a path.
    pub(super) root: PathBuf,
    /// The root is first, and a parent comes before what it holds. The entries
    /// of one folder are in the order of their names' bytes.
    pub entries: Vec<Entry>,
    pub skipped: Skipped,
    /// How many lines of git's files and of `.ignore` were not taken for a
    /// rule, because it is not certain what they hide. Git may read such a
    /// line. The lines of a folder that was closed are not counted. The user
    /// is told before anything is sent, because the line can have been meant
    /// to hide something.
    pub rules_left_out: u64,
    /// What the person must know about their rule files, at most
    /// [`MAX_NOTICES`]. It never leaves the machine: `report.rs` prints it on the
    /// person's own screen before anything is sent, and never puts it in a
    /// request.
    pub notices: Vec<Notice>,
    /// How many notices there were beyond those. For the same screen only.
    pub notices_left_out: u64,
    /// The folder and the name of each entry that its folder listed and that was
    /// gone, or another one, when the walk came to it. Whether that matters is
    /// for the comparison to say: most are temporary and on no map.
    pub(super) went_away: Vec<(usize, String)>,
    /// The identities of the private and closed folders of the settings, and of
    /// those in `not_mapped`.
    pub(crate) marked: Marked,
}

/// The most notices that are kept, so that a large tree cannot make the list
/// grow without end.
pub const MAX_NOTICES: usize = 100;

/// One thing to tell the person about a rule file, on their own screen and
/// never in a request. It holds no text of a line, and no name of or in a
/// private folder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Notice {
    /// The path of the file below the root, with `/`. For a git config file
    /// and git's global ignore file, its full path.
    pub place: String,
    /// The number of the line, where it is about one.
    pub line: Option<u64>,
    pub kind: NoticeKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NoticeKind {
    /// A line was not taken for a rule, and the other lines count.
    LineLeftOut,
    /// The folder that holds the file was closed because of it.
    FolderClosed(Why),
    /// A `.gitignore` in no repository. It was not opened and hides nothing.
    GitignoreOutsideRepository,
    /// A git config file includes others. They are not read, so an
    /// `excludesFile` that is set in one of them is not seen.
    IncludeNotFollowed,
    /// An entry that this user may not look at, such as another user's mount.
    /// The folder that holds it was closed, because a map without the entry
    /// would report it as gone.
    EntryRefused,
}

/// Why a rule file closed its folder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Why {
    Link,
    /// A folder, a pipe, a socket or a device.
    NotAFile,
    TooLarge,
    CannotBeRead,
    /// A line of `.hadesignore` that can hide nothing or is in doubt.
    LineNotParsed,
}

/// What the walk has to tell. It becomes the fields of [`Walk`].
#[derive(Default)]
struct Told {
    rules_left_out: u64,
    notices: Vec<Notice>,
    notices_left_out: u64,
}

impl Told {
    fn add(&mut self, place: &str, line: Option<u64>, kind: NoticeKind) {
        if self.notices.len() == MAX_NOTICES {
            self.notices_left_out += 1;
            return;
        }
        self.notices.push(Notice {
            place: place.to_owned(),
            line,
            kind,
        });
    }

    fn add_lines(&mut self, place: &str, lines: &[u64]) {
        for line in lines {
            self.rules_left_out += 1;
            self.add(place, Some(*line), NoticeKind::LineLeftOut);
        }
    }
}

/// Walks the folder tree at `root`.
///
/// A folder that may not be read becomes a closed entry and the walk goes on.
/// What stops the run, so that nothing is sent:
/// - a root that cannot be read,
/// - a settings entry that names no folder, or another one at the end of the
///   walk than at its start,
/// - git's global ignore file in doubt (see [`global_rules`]),
/// - an error of the system on a folder, such as a dead mount. A map without
///   that folder would report as gone what is still there.
pub fn walk(root: &Path, settings: &Settings) -> anyhow::Result<Walk> {
    walk_under(root, settings, Git::Machine)
}

/// Whose global ignore file a walk follows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Git {
    /// The one of the user who runs the program.
    Machine,
    /// None, so that a test reads no file of the machine it runs on.
    #[cfg(test)]
    Nothing,
}

impl Git {
    fn global(self) -> anyhow::Result<Global> {
        #[cfg(test)]
        if self == Self::Nothing {
            return Ok(Global::none());
        }
        // The only reads outside the root: the user's git config and global ignore
        // file, found through these variables. No test runs these lines, because
        // no test may read the real HOME. The reviewer reads them instead.
        let [home, xdg, config] = ["HOME", "XDG_CONFIG_HOME", "GIT_CONFIG_GLOBAL"].map(env::var_os);
        global_rules(home.as_deref(), xdg.as_deref(), config.as_deref())
    }
}

/// [`walk()`] with the git configuration that the caller names.
pub(crate) fn walk_under(root: &Path, settings: &Settings, git: Git) -> anyhow::Result<Walk> {
    let global = git.global()?;
    let mark = &mut |root: &Path| settings.check_folders(root);
    walk_with(root, settings, global, &mut open_ignore_file, mark)
}

/// [`walk()`] without git's configuration, which a test must not read from the
/// machine it runs on.
#[cfg(test)]
pub(super) fn walk_for_tests(root: &Path, settings: &Settings) -> anyhow::Result<Walk> {
    let mark = &mut |root: &Path| settings.check_folders(root);
    walk_with(root, settings, Global::none(), &mut open_ignore_file, mark)
}

/// Opens one ignore file. A parameter of the walk, so that a test sees every
/// open.
/// [`walk_under`] that ends with an error, at the next file or folder, once `stop`
/// says so.
pub(crate) fn walk_until(
    root: &Path,
    settings: &Settings,
    git: Git,
    stop: &dyn Fn() -> bool,
) -> anyhow::Result<Walk> {
    let global = git.global()?;
    let mark = &mut |root: &Path| settings.check_folders(root);
    let look = &mut |path: &Path| match stop() {
        true => Err(io::Error::other("the walk was stopped")),
        false => path.symlink_metadata(),
    };
    walk_through(root, settings, global, &mut open_ignore_file, mark, look)
}

type Open<'a> = &'a mut dyn FnMut(&Path) -> io::Result<File>;

/// Gives the identities of the private and closed folders below a root. A
/// parameter of the walk, so that a test gives a folder the identity it has
/// under another name: no file system here ignores letter case.
type Mark<'a> = &'a mut dyn FnMut(&Path) -> anyhow::Result<Marked>;

/// Looks at one entry of a folder. A parameter of the walk, so that a test
/// refuses one: only another user's mount does that on a real system.
type Look<'a> = &'a mut dyn FnMut(&Path) -> io::Result<Metadata>;

fn walk_with(
    root: &Path,
    settings: &Settings,
    global: Global,
    open: Open<'_>,
    mark: Mark<'_>,
) -> anyhow::Result<Walk> {
    let look = &mut |path: &Path| path.symlink_metadata();
    walk_through(root, settings, global, open, mark, look)
}

fn walk_through(
    root: &Path,
    settings: &Settings,
    global: Global,
    open: Open<'_>,
    mark: Mark<'_>,
    look: Look<'_>,
) -> anyhow::Result<Walk> {
    let named = root;
    // The user named the root, so a link there is followed. Nothing below it is.
    let root = root
        .canonicalize()
        .context("the folder to map cannot be read")?;
    let meta = root
        .symlink_metadata()
        .context("the folder to map cannot be read")?;
    anyhow::ensure!(meta.is_dir(), "the folder to map is not a folder");
    let marked = mark(&root)?;
    let settings = &*settings.with_marked(&marked);

    let mut told = Told::default();
    for config in &global.includes {
        let place = outside_place(config, "git's configuration", &marked, &root, settings);
        told.add(&place, None, NoticeKind::IncludeNotFollowed);
    }
    if !global.left_out.is_empty() {
        let what = "git's global ignore file";
        let place = outside_place(&global.place, what, &marked, &root, settings);
        told.add_lines(&place, &global.left_out);
    }

    let roots = rule_roots(named, &root);
    let mut walker = Walker {
        root,
        roots,
        settings,
        marked,
        global: global.matcher,
        open,
        look,
    };
    let mut entries: Vec<Entry> = Vec::new();
    // Folders on another disk of which the walk left no trace.
    let mut disks = Vec::new();
    let mut skipped = Skipped::default();
    let mut went_away = Vec::new();
    // A stack of its own, so a deep tree cannot overflow the call stack.
    let mut stack = vec![Pending {
        entry: new_entry(None, "", &meta, OPEN_FOLDER),
        enter: Some(Folder {
            rel: String::new(),
            rules: None,
            way: false,
            keys: KeyWay::default(),
            only_names: false,
        }),
    }];
    while let Some(Pending { mut entry, enter }) = stack.pop() {
        let Some(folder) = enter else {
            entries.push(entry);
            continue;
        };
        match walker.list(&entry, &folder, entries.len()) {
            Ok(listing) => {
                disks.extend(listing.disks);
                entry.kind = Kind::Folder {
                    closed: None,
                    repo: listing.repo,
                };
                skipped.add(&listing.skipped);
                let index = entries.len();
                went_away.extend(listing.went_away.into_iter().map(|name| (index, name)));
                for (place, lines) in &listing.left_out {
                    told.add_lines(place, lines);
                }
                if let Some(place) = &listing.stray {
                    told.add(place, None, NoticeKind::GitignoreOutsideRepository);
                }
                stack.extend(listing.children.into_iter().rev());
            }
            Err(Stop::Failed(error)) => {
                let folder = match folder.rel.as_str() {
                    "" => "the folder to map".to_owned(),
                    rel => format!("the folder '{rel}'"),
                };
                return Err(error.context(format!(
                    "{folder} cannot be read to its end, and a map without it would \
                     report as gone what is still there"
                )));
            }
            // Without its root there is no map, and an empty one would tell
            // the backend that everything is gone.
            Err(Stop::Vanished) if entries.is_empty() => {
                anyhow::bail!("the folder to map went away while it was read")
            }
            Err(Stop::Settings(error)) => return Err(error),
            Err(Stop::Unreadable { error, because }) if entries.is_empty() => {
                // The folder itself can be read, and the error names the entry.
                let refused = because.is_some_and(|b| b.kind == NoticeKind::EntryRefused);
                return Err(error.context(if refused {
                    "the folder to map cannot be mapped whole"
                } else {
                    "the folder to map cannot be read"
                }));
            }
            Err(Stop::Vanished) => {
                skipped.vanished += 1;
                went_away.extend(entry.parent.map(|parent| (parent, entry.name)));
                continue;
            }
            Err(Stop::Unreadable { because, .. }) => {
                if let Some(Because { place, line, kind }) = because {
                    told.add(&place, line, kind);
                }
                entry.kind = Kind::Folder {
                    closed: Some("unreadable"),
                    repo: false,
                };
            }
        }
        entries.push(entry);
    }

    // A private folder that was moved or replaced meanwhile can have been
    // walked under a name that no entry holds.
    let marked = mark(&walker.root)
        .context("the private, closed and not mapped folders changed while the map was made")?;
    anyhow::ensure!(
        marked == walker.marked,
        "a private, closed or not mapped folder of the settings was replaced while the map was \
         made. Start it again"
    );
    // The comparison asks the settings about stored rows below them, too.
    let mut marked = marked;
    marked.apart.extend(disks);
    marked.apart.sort();
    marked.apart.dedup();
    Ok(Walk {
        root: walker.root,
        entries,
        skipped,
        rules_left_out: told.rules_left_out,
        notices: told.notices,
        notices_left_out: told.notices_left_out,
        went_away,
        marked,
    })
}

/// The paths of a root for [`parse_rules`]: as it was named and as it is, because a
/// rule can hold either. The root of the file system would be the start of every
/// anchored rule.
fn rule_roots(named: &Path, root: &Path) -> Vec<String> {
    [named, root]
        .into_iter()
        .filter_map(|path| path.to_str())
        .map(|path| path.trim_end_matches('/'))
        .filter(|path| path.starts_with('/'))
        .map(str::to_owned)
        .collect()
}

/// What one folder holds, for a screen that shows it. Nothing in it goes anywhere.
#[derive(Debug, Default)]
pub(crate) struct Looked {
    /// The folders in it, in the order of their names' bytes.
    pub folders: Vec<Child>,
    /// The loose files that a walk would record: not hidden and not ignored.
    pub files: u64,
    /// Folders whose names the map cannot take.
    pub left_out: u64,
}

#[derive(Debug)]
pub(crate) struct Child {
    pub name: String,
    pub other_disk: bool,
    /// An ignore rule matches it.
    pub ignored: bool,
}

/// Lists the folder `rel` below `root` with the rules that a walk would have there.
/// It asks nothing of the lists of marks, because a person looks here to set them.
pub(crate) fn look_into(
    root: &Path,
    settings: &Settings,
    git: Git,
    rel: &str,
) -> anyhow::Result<Looked> {
    let global = git.global()?;
    let named = root;
    let root = root
        .canonicalize()
        .context("the home folder cannot be read")?;
    let mut marked = settings.check_private_and_closed(&root)?;
    settings.mark_keys(&root, &mut marked)?;
    let mut walker = Walker {
        roots: rule_roots(named, &root),
        marked,
        root,
        settings,
        global: global.matcher,
        open: &mut open_ignore_file,
        look: &mut |path: &Path| path.symlink_metadata(),
    };
    let mut folder = Folder {
        rel: String::new(),
        rules: None,
        way: false,
        keys: KeyWay::default(),
        only_names: false,
    };
    let mut parts = rel.split('/').filter(|part| !part.is_empty());
    let unread = "the folder cannot be read";
    let (path, rules) = loop {
        let path = walker.root.join(&folder.rel);
        let listed = walker.rules_of(&path, &folder, &mut LeftOut::new());
        let (rules, _) = listed.map_err(|_| anyhow::anyhow!(unread))?;
        let Some(name) = parts.next() else {
            break (path, rules);
        };
        folder = Folder {
            rel: join(&folder.rel, name),
            rules,
            way: false,
            keys: KeyWay::default(),
            only_names: false,
        };
    };
    let dev = path.symlink_metadata().context(unread)?.dev();
    let mut looked = Looked::default();
    for item in std::fs::read_dir(&path).context(unread)? {
        let name = item.context(unread)?.file_name();
        // One that went away meanwhile, or may not be looked at.
        let Ok(meta) = path.join(&name).symlink_metadata() else {
            continue;
        };
        let is_dir = meta.is_dir();
        let Some(name) = name.to_str().filter(|name| name.len() <= MAX_NAME) else {
            looked.left_out += u64::from(is_dir);
            continue;
        };
        let rel = join(&folder.rel, name);
        let ignored = ignored(&walker.global, rules.as_deref(), &rel, is_dir);
        if is_dir {
            looked.folders.push(Child {
                name: name.to_owned(),
                other_disk: starts_disk(&path.join(name), meta.dev(), dev),
                ignored,
            });
        } else if !ignored && !name.starts_with('.') && (meta.is_file() || meta.is_symlink()) {
            looked.files += 1;
        }
    }
    looked.folders.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(looked)
}

/// How a notice names a file of git's that can lie anywhere: by its path, but
/// without one when it is inside a private folder, or a folder of the home folder
/// `root` that has no mark.
fn outside_place(
    path: &Path,
    what: &str,
    marked: &Marked,
    root: &Path,
    settings: &Settings,
) -> String {
    let unmarked = |path: &Path| {
        let folder = path.strip_prefix(root).ok().and_then(Path::parent);
        folder.is_some_and(|folder| {
            let off = |rel: &str| !rel.is_empty() && settings.place(rel) == Place::Off;
            settings.mapped.is_some() && folder.to_str().is_none_or(off)
        })
    };
    let private = |path: &Path| {
        path.ancestors()
            .filter_map(|above| above.metadata().ok())
            .map(|meta| identity(&meta))
            .any(|found| marked.private.contains(&found) || marked.keys.contains(&found))
    };
    // The path as it is written, and where its links lead.
    if private(path) || path.canonicalize().is_ok_and(|path| private(&path)) {
        format!("{what}, in a private folder")
    } else if unmarked(path) || path.canonicalize().is_ok_and(|path| unmarked(&path)) {
        format!("{what}, in a folder without a mark")
    } else {
        path.display().to_string()
    }
}

const OPEN_FOLDER: Kind = Kind::Folder {
    closed: None,
    repo: false,
};

/// An entry that waits for its turn, and what is needed to go inside it.
struct Pending {
    entry: Entry,
    enter: Option<Folder>,
}

struct Folder {
    /// The path below the root, `""` for the root itself.
    rel: String,
    /// The rules of the folders above it.
    rules: Option<Rc<Level>>,
    /// Whether it is open only as the way down to an opened hidden folder.
    way: bool,
    /// Where it stands as to the key folders, and whether only names go here.
    keys: KeyWay,
    only_names: bool,
}

/// What one open folder holds.
struct Listing {
    repo: bool,
    children: Vec<Pending>,
    /// Counted here first, so a folder that fails halfway adds nothing.
    skipped: Skipped,
    /// The names that were gone when they were looked at.
    went_away: Vec<String>,
    left_out: LeftOut,
    /// The path of a `.gitignore` that no repository holds.
    stray: Option<String>,
    /// The folders on another disk that were left out whole.
    disks: Vec<String>,
}

/// The path of each rule file of a folder with the lines that were left out.
type LeftOut = Vec<(String, Vec<u64>)>;

/// Why a folder could not be listed.
enum Stop {
    Vanished,
    /// The folder is closed, and the walk goes on.
    Unreadable {
        error: anyhow::Error,
        /// The rule file or the entry that closed it, if one did.
        because: Option<Because>,
    },
    /// The run stops, because the settings and the folder do not agree. The
    /// error says all of it.
    Settings(anyhow::Error),
    /// The run stops.
    Failed(anyhow::Error),
}

struct Because {
    place: String,
    line: Option<u64>,
    kind: NoticeKind,
}

impl Because {
    fn stop(place: String, line: Option<u64>, why: Why, error: anyhow::Error) -> Stop {
        let kind = NoticeKind::FolderClosed(why);
        Stop::Unreadable {
            error: error.context(place.clone()),
            because: Some(Self { place, line, kind }),
        }
    }
}

/// Only what is gone counts as vanished. Any error that is neither that nor a
/// missing right, such as a dead mount, says nothing about what is there.
impl From<io::Error> for Stop {
    fn from(error: io::Error) -> Self {
        match error.kind() {
            ErrorKind::NotFound | ErrorKind::NotADirectory => Self::Vanished,
            ErrorKind::PermissionDenied => Self::Unreadable {
                error: error.into(),
                because: None,
            },
            _ => Self::Failed(error.into()),
        }
    }
}

struct Walker<'a> {
    root: PathBuf,
    /// The paths of the root, for [`parse_rules`].
    roots: Vec<String>,
    settings: &'a Settings,
    marked: Marked,
    global: Gitignore,
    open: Open<'a>,
    look: Look<'a>,
}

impl Walker<'_> {
    /// Lists one folder. `index` is the place its own entry will take.
    fn list(&mut self, entry: &Entry, folder: &Folder, index: usize) -> Result<Listing, Stop> {
        let path = if folder.rel.is_empty() {
            self.root.clone()
        } else {
            self.root.join(&folder.rel)
        };
        recheck(&path, entry.dev, entry.ino)?;
        // Whether the files in it go. In a folder that is only the way to a marked
        // one, and in the home folder, they do not once `mapped` is written.
        let marked_here = self.settings.place(&folder.rel) == Place::On && !folder.only_names;
        let mut left_out = LeftOut::new();
        let (rules, repo) = self.rules_of(&path, folder, &mut left_out)?;

        // All names first, so the handle is closed before the walk goes on.
        let mut names = std::fs::read_dir(&path)?
            .map(|item| item.map(|item| item.file_name()))
            .collect::<io::Result<Vec<_>>>()?;
        names.sort_unstable();

        let mut skipped = Skipped::default();
        let mut went_away = Vec::new();
        let mut children = Vec::new();
        let mut disks = Vec::new();
        for name in &names {
            let rel = name.to_str().map(|name| join(&folder.rel, name));
            if folder.way
                && !rel
                    .as_ref()
                    .is_some_and(|rel| on_the_way(rel, self.settings))
            {
                continue;
            }
            // Before anything else, so a private folder is not even counted, and
            // neither is what has no mark.
            if rel.as_ref().is_some_and(|rel| {
                self.settings.private.contains(rel) || self.settings.place(rel) == Place::Off
            }) || (rel.is_none() && !marked_here)
            {
                continue;
            }
            let meta = match read_metadata((self.look)(&path.join(name)), &mut skipped) {
                Ok(Some(meta)) => meta,
                Ok(None) => {
                    went_away.extend(name.to_str().map(str::to_owned));
                    continue;
                }
                Err(Stop::Failed(error)) => {
                    let name = name.display();
                    return Err(Stop::Failed(
                        error.context(format!("'{name}' in it cannot be read")),
                    ));
                }
                Err(Stop::Unreadable { error, .. }) => {
                    let name = name.to_string_lossy();
                    let because = Because {
                        place: join(&folder.rel, &name),
                        line: None,
                        kind: NoticeKind::EntryRefused,
                    };
                    return Err(Stop::Unreadable {
                        error: error.context(format!(
                            "'{name}' in it may not be looked at. A mount of another \
                             user is like that. To map the rest, list it under private \
                             in the settings"
                        )),
                        because: Some(because),
                    });
                }
                Err(stop) => return Err(stop),
            };
            let is_dir = meta.is_dir();
            // The same folder under another name. See [`Marked`].
            if is_dir && is_marked(&self.marked.private, &meta) {
                continue;
            }
            // A file goes only where it is on itself, in a folder that is: an entry
            // that names no folder below a file leaves the file only the way.
            let on = |rel: &String| self.settings.place(rel) == Place::On;
            if !is_dir && !(marked_here && rel.as_ref().is_none_or(on)) {
                continue;
            }
            // Nothing of a folder that holds keys goes, under whatever name.
            let (keys, allowed) = match (is_dir, name.to_str()) {
                (true, Some(name)) => folder.keys.enter(
                    &self.marked.keys,
                    &self.marked.claude,
                    Some(identity(&meta)),
                    name,
                ),
                _ => (KeyWay::default(), Place::On),
            };
            if allowed == Place::Off {
                continue;
            }
            // The same for one that is not mapped, but for the way to a mark below it.
            if is_dir
                && is_marked(&self.marked.not_mapped, &meta)
                && rel
                    .as_ref()
                    .is_none_or(|rel| self.settings.place(rel) != Place::Way)
            {
                continue;
            }
            let (Some(name), Some(rel)) = (name.to_str(), rel) else {
                skipped.not_utf8 += 1;
                continue;
            };
            // With `mapped`, a folder on another disk without an entry, and with no
            // mark below it, leaves no trace, as a hidden one. A closed one keeps
            // the name that its entry asks for.
            if is_dir
                && self.settings.mapped.is_some()
                && starts_disk(&path.join(name), meta.dev(), entry.dev)
                && !self.settings.names_as_mapped(&rel)
                && self.settings.place(&rel) != Place::Way
                && !is_marked(&self.marked.closed, &meta)
            {
                disks.push(rel);
                continue;
            }
            let ignored = ignored(&self.global, rules.as_deref(), &rel, is_dir);
            if !is_dir && (ignored || folder.way || name.starts_with('.')) {
                continue;
            }
            if !name_fits(name, &mut skipped) {
                continue;
            }
            if is_dir && self.leads_nowhere(&rel)? {
                continue;
            }
            if !is_dir {
                let link = meta.is_symlink();
                if !link && !meta.is_file() {
                    skipped.special += 1;
                    continue;
                }
                let kind = Kind::File {
                    size: meta.len(),
                    mtime: stamp(meta.modified()?),
                    link,
                };
                children.push(Pending {
                    entry: new_entry(Some(index), name, &meta, kind),
                    enter: None,
                });
                continue;
            }
            // A hidden folder can be ignored too. That reason comes first.
            let verdict = if ignored {
                Verdict::Closed("ignored")
            } else if is_marked(&self.marked.closed, &meta) {
                Verdict::Closed("settings")
            } else {
                let other = starts_disk(&path.join(name), meta.dev(), entry.dev);
                verdict(name, &rel, u64::from(other), 0, self.settings)
            };
            let (kind, enter) = match verdict {
                Verdict::Private => continue,
                Verdict::Closed(reason) => {
                    let closed = Some(reason);
                    (
                        Kind::Folder {
                            closed,
                            repo: false,
                        },
                        None,
                    )
                }
                Verdict::Open => {
                    let way = goes_only_on(folder.way, name, &rel, self.settings);
                    let rules = rules.clone();
                    let only_names = allowed == Place::Way;
                    let folder = Folder {
                        rel,
                        rules,
                        way,
                        keys,
                        only_names,
                    };
                    (OPEN_FOLDER, Some(folder))
                }
            };
            children.push(Pending {
                entry: new_entry(Some(index), name, &meta, kind),
                enter,
            });
        }
        // Looked at and not opened. A folder with this name is no rule file.
        let stray = !in_repo(rules.as_deref())
            && names.iter().any(|name| name == ".gitignore")
            && path
                .join(".gitignore")
                .symlink_metadata()
                .is_ok_and(|meta| !meta.is_dir());
        Ok(Listing {
            repo: repo && !folder.way && marked_here,
            children,
            skipped,
            went_away,
            left_out,
            disks,
            stray: stray.then(|| join(&folder.rel, ".gitignore")),
        })
    }

    /// Whether the folder `rel` is only the way to marks that name no folder. Such a
    /// mark maps nothing, so the names on its way stay here.
    fn leads_nowhere(&self, rel: &str) -> Result<bool, Stop> {
        if self.settings.place(rel) != Place::Way {
            return Ok(false);
        }
        for mark in self.settings.marks_below(rel) {
            let found = may_be_there(&self.root, mark);
            if found.map_err(|error| Stop::Failed(error.into()))? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// The rules that hold inside an open folder, and whether it is a
    /// repository.
    ///
    /// An ignore file that is there and cannot be read closes the folder. It
    /// decides what leaves the machine, so without it nothing below leaves.
    fn rules_of(
        &mut self,
        path: &Path,
        folder: &Folder,
        left_out: &mut LeftOut,
    ) -> Result<(Option<Rc<Level>>, bool), Stop> {
        let rel = folder.rel.as_str();
        let mut read = |name, dialect| self.read_rules(path, rel, name, dialect, left_out);
        let hadesignore = read(".hadesignore", Dialect::Hadesignore)?;
        let ignore = read(".ignore", Dialect::Ignore)?;

        let git = match path.join(".git").symlink_metadata() {
            Ok(meta) => Some(meta),
            Err(error) if error.kind() == ErrorKind::NotFound => None,
            Err(error) => return Err(error.into()),
        };
        // The settings refuse an entry for a `.git` by its text. One that is a
        // private or closed folder all the same, by a bind mount or in other letters, is
        // refused here for the same reason.
        let check = |marked: &Marked, meta: &Metadata| {
            if !is_marked(&marked.private, meta) && !is_marked(&marked.closed, meta) {
                return Ok(());
            }
            let folder = match rel {
                "" => "the folder to map".to_owned(),
                rel => format!("the folder '{rel}'"),
            };
            Err(Stop::Settings(anyhow::anyhow!(
                "the settings make the .git of {folder} private or closed under another name: \
                 {GIT_FOLDER}"
            )))
        };
        if let Some(git) = &git {
            check(&self.marked, git)?;
        }

        let mut gitignore = Gitignore::empty();
        let mut exclude = Gitignore::empty();
        if git.is_some() || in_repo(folder.rules.as_deref()) {
            gitignore = self.read_rules(path, rel, ".gitignore", Dialect::Git, left_out)?;
        }
        // A worktree's `.git` is a file that points at another folder, which
        // can be outside the root. It is neither opened nor followed.
        if git.as_ref().is_some_and(Metadata::is_dir) {
            match path.join(".git/info").symlink_metadata() {
                Ok(info) if info.is_dir() => {
                    check(&self.marked, &info)?;
                    let name = ".git/info/exclude";
                    exclude = self.read_rules(path, rel, name, Dialect::Git, left_out)?;
                }
                Ok(info) => {
                    let why = if info.is_symlink() {
                        Why::Link
                    } else {
                        Why::NotAFile
                    };
                    let error = anyhow::anyhow!("it is not a folder");
                    return Err(Because::stop(join(rel, ".git/info"), None, why, error));
                }
                Err(error) if error.kind() == ErrorKind::NotFound => {}
                Err(error) => return Err(error.into()),
            }
        }

        let repo = git.is_some();
        let border = match &git {
            Some(git) => is_border(path, git)?,
            None => false,
        };
        let files = [&hadesignore, &ignore, &gitignore, &exclude];
        let rules = if repo || files.iter().any(|rules| !rules.is_empty()) {
            Some(Rc::new(Level {
                above: folder.rules.clone(),
                start: join(rel, "").len(),
                repo,
                border,
                hadesignore,
                ignore,
                gitignore,
                exclude,
            }))
        } else {
            folder.rules.clone()
        };
        Ok((rules, repo))
    }

    /// The rules of the ignore file `name` in the folder `path`, which is `rel`
    /// below the root. Empty when there is none.
    fn read_rules(
        &mut self,
        path: &Path,
        rel: &str,
        name: &str,
        dialect: Dialect,
        left_out: &mut LeftOut,
    ) -> Result<Gitignore, Stop> {
        let place = join(rel, name);
        let path = path.join(name);
        let bytes = match (self.open)(&path).and_then(read_capped) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(Gitignore::empty()),
            Err(error) => {
                return Err(match why(&error, &path) {
                    Some(why) => Because::stop(place, None, why, error.into()),
                    None => error.into(),
                });
            }
        };
        // The only error here is a set of rules too large to be built.
        let rules = parse_rules(&bytes, dialect, &self.roots)
            .map_err(|error| Because::stop(place.clone(), None, Why::TooLarge, error))?;
        // This file is there only to keep names in. A line of it that means
        // nothing is a doubt about what leaves, so the folder is closed.
        if let (Dialect::Hadesignore, Some(line)) = (dialect, rules.left_out.first()) {
            let error = anyhow::anyhow!("it is not certain what line {line} hides");
            return Err(Because::stop(place, Some(*line), Why::LineNotParsed, error));
        }
        if !rules.left_out.is_empty() {
            left_out.push((place, rules.left_out));
        }
        Ok(rules.matcher)
    }
}

/// Why the rule file at `path` closes its folder, or `None` when the error is
/// not about the file.
fn why(error: &io::Error, path: &Path) -> Option<Why> {
    match (error.raw_os_error(), error.kind()) {
        (Some(libc::ELOOP), _) => Some(Why::Link),
        // The two refusals of [`read_capped`], and an open of a socket or of a
        // device that has no driver.
        (None, ErrorKind::InvalidInput) | (Some(libc::ENXIO | libc::ENODEV), _) => {
            Some(Why::NotAFile)
        }
        (None, ErrorKind::FileTooLarge) => Some(Why::TooLarge),
        // Without a right on the folder, nobody knows that the file is there.
        (_, ErrorKind::PermissionDenied) if path.symlink_metadata().is_ok() => {
            Some(Why::CannotBeRead)
        }
        _ => None,
    }
}

/// Whether git's rules from above end at a folder with this `.git`: a file, as
/// a worktree has it, or a real folder with a `HEAD`, as every repository has.
///
/// Anything else is not taken for one, because then a downloaded folder with
/// an empty `.git` would switch off the rules around it.
fn is_border(folder: &Path, git: &Metadata) -> io::Result<bool> {
    if git.is_file() {
        return Ok(true);
    }
    if !git.is_dir() {
        return Ok(false);
    }
    match folder.join(".git/HEAD").symlink_metadata() {
        Ok(_) => Ok(true),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error),
    }
}

/// Whether the settings name this folder, under whatever name it was met.
fn is_marked(marked: &[Identity], meta: &Metadata) -> bool {
    marked.contains(&identity(meta))
}

/// O_NOFOLLOW: a link can point outside the root. O_NONBLOCK: a pipe opens at
/// once instead of waiting for a writer, and [`read_capped`] then refuses it.
fn open_ignore_file(path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)
}

/// Makes sure that a folder is still the one that was seen in its parent.
///
/// This narrows the time in which it could be swapped for a link, and does not
/// close it. On Linux it could be closed: open the folder with
/// `O_DIRECTORY | O_NOFOLLOW`, compare on the handle, and list it through
/// `/proc/self/fd`. That is not built in this step, and it is a stated limit.
/// Only a process that already runs as this user can use the gap.
fn recheck(path: &Path, dev: u64, ino: u64) -> Result<(), Stop> {
    match path.symlink_metadata() {
        Ok(meta) if meta.is_dir() && identity(&meta) == (dev, ino) => Ok(()),
        Ok(_) => Err(Stop::Vanished),
        Err(error) if matches!(error.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory) => {
            Err(Stop::Vanished)
        }
        Err(error) => Err(error.into()),
    }
}

/// The metadata of an entry itself, never of a link's target. An entry that is
/// gone is counted and gives `None`. Any other error is about the folder that
/// is listed.
fn read_metadata(
    looked: io::Result<Metadata>,
    skipped: &mut Skipped,
) -> Result<Option<Metadata>, Stop> {
    match looked.map_err(Stop::from) {
        Ok(meta) => Ok(Some(meta)),
        Err(Stop::Vanished) => {
            skipped.vanished += 1;
            Ok(None)
        }
        Err(stop) => Err(stop),
    }
}

fn name_fits(name: &str, skipped: &mut Skipped) -> bool {
    let fits = name.len() <= MAX_NAME;
    if !fits {
        skipped.name_too_long += 1;
    }
    fits
}

fn new_entry(parent: Option<usize>, name: &str, meta: &Metadata, kind: Kind) -> Entry {
    Entry {
        parent,
        name: name.to_owned(),
        dev: meta.dev(),
        ino: meta.ino(),
        // Not every file system keeps a birth time.
        btime: meta.created().ok().map(stamp),
        kind,
    }
}

pub(crate) fn join(rel: &str, name: &str) -> String {
    if rel.is_empty() {
        name.to_owned()
    } else {
        format!("{rel}/{name}")
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    Open,
    Closed(&'static str),
    Private,
}

/// What the settings and the default skips say of one folder. The first rule
/// that holds decides.
///
/// `above_dev` is the device of the folder that holds it. An entry of `open` opens a
/// folder on another device (s74), and below it the walk stays on that device: a disk
/// that is mounted deeper down needs an entry of its own.
///
/// With `mapped`, a folder without a mark is as a private one. A mark opens a hidden
/// folder and one on another device as an entry of `open` does, and so is the way to a
/// mark open.
pub(crate) fn verdict(
    name: &str,
    rel: &str,
    dev: u64,
    above_dev: u64,
    settings: &Settings,
) -> Verdict {
    let named = |list: &[String]| list.iter().any(|path| path == rel);
    let place = settings.place(rel);
    let only_marked = settings.mapped.is_some();
    if named(&settings.private) || place == Place::Off {
        Verdict::Private
    } else if named(&settings.closed) {
        Verdict::Closed("settings")
    } else if SKIP_DIRS.contains(&name) {
        Verdict::Closed("skip_dir")
    } else if dev != above_dev
        && !named(&settings.open)
        && !settings.names_as_mapped(rel)
        && place != Place::Way
    {
        Verdict::Closed("other_filesystem")
    // With `mapped`, a hidden folder that comes this far has its own mark, or is the
    // way to one.
    } else if !only_marked
        && name.starts_with('.')
        && !named(&settings.open)
        && !leads_to_open(rel, settings)
    {
        Verdict::Closed("hidden")
    } else {
        Verdict::Open
    }
}

/// Whether the settings open this folder or one below it.
pub(super) fn on_the_way(rel: &str, settings: &Settings) -> bool {
    settings.open.iter().any(|open| open == rel) || leads_to_open(rel, settings)
}

/// Whether an open folder is only the way down to an opened one ([`Folder::way`]).
/// `above` says it of the folder that holds it.
///
/// With `mapped` there is none: [`Settings::place`] says what is only a way.
pub(super) fn goes_only_on(above: bool, name: &str, rel: &str, settings: &Settings) -> bool {
    settings.mapped.is_none()
        && (above || name.starts_with('.'))
        && !settings.open.iter().any(|open| open == rel)
}

/// Whether a folder below this one is opened in the settings.
fn leads_to_open(rel: &str, settings: &Settings) -> bool {
    let below = |open: &String| {
        open.strip_prefix(rel)
            .is_some_and(|rest| rest.starts_with('/'))
    };
    settings.open.iter().any(below)
}

/// A time in the one shape the backend takes: `2026-12-24T10:11:12.123456789Z`.
///
/// A broken clock or file system can give a year of more than four digits,
/// which has no such shape. It is moved to the nearest time that has one.
pub(crate) fn stamp(time: SystemTime) -> String {
    // 0001-01-01T00:00:00Z and 9999-12-31T23:59:59Z.
    const FIRST: i64 = -62_135_596_800;
    const LAST: i64 = 253_402_300_799;
    // Not `DateTime::from(time)`, which panics on a time chrono cannot hold.
    let (seconds, nanos) = match time.duration_since(UNIX_EPOCH) {
        Ok(after) => (
            i64::try_from(after.as_secs()).unwrap_or(i64::MAX),
            after.subsec_nanos(),
        ),
        Err(error) => {
            let before = error.duration();
            let seconds = i64::try_from(before.as_secs()).map_or(i64::MIN, |seconds| -seconds);
            match before.subsec_nanos() {
                0 => (seconds, 0),
                nanos => (seconds.saturating_sub(1), 1_000_000_000 - nanos),
            }
        }
    };
    let (seconds, nanos) = match seconds {
        ..FIRST => (FIRST, 0),
        FIRST..=LAST => (seconds, nanos),
        _ => (LAST, 999_999_999),
    };
    DateTime::<Utc>::from_timestamp(seconds, nanos)
        .expect("a time between the years 1 and 9999")
        .to_rfc3339_opts(SecondsFormat::Nanos, true)
}

#[cfg(test)]
mod tests {
    use super::super::MAX_READ;
    use super::super::testing::{Locked, in_time, is_superuser, make_pipe, put};
    use super::*;
    use std::ffi::OsStr;
    use std::fs;
    use std::os::fd::AsRawFd;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::symlink;
    use std::os::unix::net::UnixListener;
    use std::time::Duration;

    /// Every test walks through here or calls `walk_with` itself, with the
    /// global git ignore file left out. So no test reads `HOME` or a file
    /// outside its temporary folder.
    fn try_map(root: &Path, settings: &Settings) -> anyhow::Result<Walk> {
        walk_for_tests(root, settings)
    }

    fn walk_from(root: &Path, settings: &Settings, global: Global) -> anyhow::Result<Walk> {
        let mark = &mut |root: &Path| settings.check_folders(root);
        walk_with(root, settings, global, &mut open_ignore_file, mark)
    }

    /// The walk when the settings' check gives these identities.
    fn map_marked(root: &Path, marked: &Marked) -> Walk {
        let mark = &mut |_: &Path| Ok(marked.clone());
        let settings = Settings::default();
        walk_with(root, &settings, Global::none(), &mut open_ignore_file, mark).unwrap()
    }

    fn identity_of(path: &Path) -> Identity {
        identity(&fs::symlink_metadata(path).unwrap())
    }

    fn notice(place: &str, line: Option<u64>, kind: NoticeKind) -> Notice {
        Notice {
            place: place.to_owned(),
            line,
            kind,
        }
    }

    /// The walk with `text` as git's global ignore file.
    fn map_with_global(root: &Path, text: &str) -> Walk {
        let rules = parse_rules(text.as_bytes(), Dialect::Git, &[]).unwrap();
        let global = Global {
            matcher: rules.matcher,
            place: "/elsewhere/ignore".into(),
            left_out: rules.left_out,
            includes: Vec::new(),
        };
        walk_from(root, &Settings::default(), global).unwrap()
    }

    /// The message with which the walk stops.
    fn refusal(root: &Path, settings: &Settings) -> String {
        format!("{:#}", try_map(root, settings).unwrap_err())
    }

    fn map(root: &Path) -> Walk {
        try_map(root, &Settings::default()).unwrap()
    }

    /// The walk, and the path below the root of each ignore file it opened.
    fn map_and_opened(root: &Path, settings: &Settings) -> (Walk, Vec<String>) {
        let mut opened = Vec::new();
        let open = &mut |path: &Path| {
            let file = open_ignore_file(path)?;
            opened.push(path.to_path_buf());
            Ok(file)
        };
        let mark = &mut |root: &Path| settings.check_folders(root);
        let walk = walk_with(root, settings, Global::none(), open, mark).unwrap();
        let root = root.canonicalize().unwrap();
        let mut opened: Vec<String> = opened
            .iter()
            .map(|path| path.strip_prefix(&root).expect("a path above the root"))
            .map(|path| path.to_str().unwrap().to_owned())
            .collect();
        opened.sort_unstable();
        (walk, opened)
    }

    fn list(items: &[&str]) -> Vec<String> {
        items.iter().map(|item| item.to_string()).collect()
    }

    /// The path of each entry below the root, in the order of the walk.
    fn paths(walk: &Walk) -> Vec<String> {
        let mut paths: Vec<String> = Vec::new();
        for (index, entry) in walk.entries.iter().enumerate() {
            let Some(parent) = entry.parent else {
                assert_eq!(index, 0, "only the root has no parent");
                paths.push(String::new());
                continue;
            };
            assert!(parent < index, "a parent comes before its children");
            paths.push(if parent == 0 {
                entry.name.clone()
            } else {
                format!("{}/{}", paths[parent], entry.name)
            });
        }
        paths.remove(0);
        paths
    }

    fn kind<'a>(walk: &'a Walk, path: &str) -> &'a Kind {
        let index = paths(walk).iter().position(|p| p == path);
        &walk.entries[index.unwrap_or_else(|| panic!("no entry {path}")) + 1].kind
    }

    fn closed(walk: &Walk, path: &str) -> Option<&'static str> {
        match kind(walk, path) {
            Kind::Folder { closed, .. } => *closed,
            Kind::File { .. } => panic!("{path} is a file"),
        }
    }

    fn is_repo(walk: &Walk, path: &str) -> bool {
        matches!(kind(walk, path), Kind::Folder { repo: true, .. })
    }

    /// Binds a socket in `folder`. The limit on a socket's path is short, so
    /// the folder is named through its descriptor.
    fn socket(folder: &Path, name: &str) -> UnixListener {
        let handle = fs::File::open(folder).unwrap();
        let fd = handle.as_raw_fd();
        UnixListener::bind(format!("/proc/self/fd/{fd}/{name}")).unwrap()
    }

    #[test]
    fn a_small_tree_gives_one_entry_for_each_folder_and_file() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        put(root, "b/inner/deep.txt", "12345");
        put(root, "a.txt", "123");
        fs::create_dir(root.join("c")).unwrap();
        let time = UNIX_EPOCH + Duration::new(1_700_000_000, 123_456_789);
        let file = fs::File::options()
            .write(true)
            .open(root.join("a.txt"))
            .unwrap();
        file.set_modified(time).unwrap();

        let walk = map(root);
        assert_eq!(
            paths(&walk),
            ["a.txt", "b", "b/inner", "b/inner/deep.txt", "c"]
        );
        assert_eq!(walk.entries[0].name, "", "the root's own name stays here");
        assert_eq!(walk.skipped, Skipped::default());
        assert_eq!(
            *kind(&walk, "a.txt"),
            Kind::File {
                size: 3,
                mtime: "2023-11-14T22:13:20.123456789Z".into(),
                link: false
            }
        );
        assert!(matches!(
            kind(&walk, "b/inner/deep.txt"),
            Kind::File { size: 5, .. }
        ));
        let meta = fs::metadata(root.join("a.txt")).unwrap();
        assert_eq!(walk.entries[1].dev, meta.dev());
        assert_eq!(walk.entries[1].ino, meta.ino());
        assert_eq!(walk.entries[1].btime, meta.created().ok().map(stamp));
    }

    #[test]
    fn two_walks_of_one_tree_are_the_same() {
        let dir = tempfile::tempdir().unwrap();
        for name in ["z", "B", "a", "m/2", "m/10", "\u{e9}"] {
            put(dir.path(), name, "");
        }
        let walk = map(dir.path());
        assert_eq!(paths(&walk), ["B", "a", "m", "m/10", "m/2", "z", "\u{e9}"]);
        assert_eq!(walk.entries, map(dir.path()).entries);
    }

    #[test]
    fn names_with_a_space_an_ampersand_and_letters_outside_ascii_are_whole() {
        let dir = tempfile::tempdir().unwrap();
        let names = ["R&D.txt", "my notes.md", "na\u{ef}ve caf\u{e9}.pdf"];
        for name in names {
            put(dir.path(), name, "");
        }
        assert_eq!(paths(&map(dir.path())), names);
    }

    #[test]
    fn a_hidden_folder_is_one_closed_row_and_nothing_inside_is_read() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), ".secret/key.txt", "");
        let walk = map(dir.path());
        assert_eq!(paths(&walk), [".secret"]);
        assert_eq!(closed(&walk, ".secret"), Some("hidden"));
    }

    #[test]
    fn a_hidden_file_is_not_recorded() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), ".profile", "");
        put(dir.path(), "seen", "");
        assert_eq!(paths(&map(dir.path())), ["seen"]);
    }

    #[test]
    fn a_skip_dir_is_closed_with_its_reason() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "node_modules/pkg/index.js", "");
        let walk = map(dir.path());
        assert_eq!(paths(&walk), ["node_modules"]);
        assert_eq!(closed(&walk, "node_modules"), Some("skip_dir"));
    }

    #[test]
    fn an_ignored_folder_is_closed_and_an_ignored_file_is_not_recorded() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        put(root, ".hadesignore", "/media/\n*.iso\nproj/sub/gone/\n");
        put(root, "media/film.mp4", "");
        put(root, "proj/sub/gone/file", "");
        put(root, "disk.iso", "");
        fs::create_dir_all(root.join("proj/.git")).unwrap();
        put(root, "proj/.gitignore", "out/\n*.o\n");
        put(root, "proj/out/a", "");
        put(root, "proj/main.o", "");
        put(root, "proj/main.c", "");
        // The rule is rooted at the home folder, so it does not reach this one.
        put(root, "proj/media/kept", "");

        let walk = map(root);
        assert_eq!(
            paths(&walk),
            [
                "media",
                "proj",
                "proj/.git",
                "proj/main.c",
                "proj/media",
                "proj/media/kept",
                "proj/out",
                "proj/sub",
                "proj/sub/gone"
            ]
        );
        assert_eq!(closed(&walk, "media"), Some("ignored"));
        assert_eq!(closed(&walk, "proj/out"), Some("ignored"));
    }

    #[test]
    fn an_ignore_file_above_the_root_decides_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let outer = dir.path();
        fs::create_dir(outer.join(".git")).unwrap();
        put(outer, ".gitignore", "*.a\n");
        put(outer, ".hadesignore", "*.b\n");
        // No repository from the root down, so this one is not applied either.
        put(outer, "root/.gitignore", "*.c\n");
        for name in ["x.a", "x.b", "x.c"] {
            put(&outer.join("root"), name, "");
        }
        assert_eq!(paths(&map(&outer.join("root"))), ["x.a", "x.b", "x.c"]);
    }

    #[test]
    fn a_deeper_gitignore_wins_over_a_higher_one() {
        let dir = tempfile::tempdir().unwrap();
        fs::create_dir(dir.path().join(".git")).unwrap();
        put(dir.path(), ".gitignore", "*.log\n");
        put(dir.path(), "in/.gitignore", "!keep.log\n");
        put(dir.path(), "in/keep.log", "");
        put(dir.path(), "in/drop.log", "");
        put(dir.path(), "keep.log", "");
        assert_eq!(paths(&map(dir.path())), [".git", "in", "in/keep.log"]);
    }

    #[test]
    fn a_rule_takes_a_file_back_but_not_from_below_an_excluded_folder() {
        let dir = tempfile::tempdir().unwrap();
        fs::create_dir(dir.path().join(".git")).unwrap();
        let rules = "out/\n!out/keep.txt\n*.txt\n!back.txt\n";
        put(dir.path(), ".gitignore", rules);
        put(dir.path(), "out/keep.txt", "");
        put(dir.path(), "back.txt", "");
        put(dir.path(), "drop.txt", "");
        let walk = map(dir.path());
        assert_eq!(paths(&walk), [".git", "back.txt", "out"]);
        assert_eq!(closed(&walk, "out"), Some("ignored"));
    }

    #[test]
    fn a_repository_inside_another_starts_its_own_git_rules() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        fs::create_dir(root.join(".git")).unwrap();
        put(root, ".gitignore", "*.tmp\nshut/\n");
        put(root, ".hadesignore", "*.bak\n");
        for folder in ["inner", "shut"] {
            put(root, &format!("{folder}/.git/HEAD"), "");
            put(root, &format!("{folder}/a.tmp"), "");
            put(root, &format!("{folder}/a.bak"), "");
        }
        put(root, "a.tmp", "");
        let walk = map(root);
        assert_eq!(
            paths(&walk),
            [".git", "inner", "inner/.git", "inner/a.tmp", "shut"]
        );
        // The folder of a repository is still judged by the rules around it.
        assert_eq!(closed(&walk, "shut"), Some("ignored"));
    }

    #[test]
    fn a_git_file_makes_a_repository_and_is_not_opened() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        // As a worktree or a submodule has it, with a target that exists.
        put(root, "elsewhere/commondir", ".\n");
        put(root, "elsewhere/info/exclude", "*.x\n");
        let target = root.join("elsewhere");
        put(
            root,
            "tree/.git",
            &format!("gitdir: {}\n", target.display()),
        );
        put(root, "tree/.gitignore", "*.o\n");
        put(root, "tree/a.o", "");
        put(root, "tree/a.x", "");
        let (walk, opened) = map_and_opened(&root.join("tree"), &Settings::default());
        assert_eq!(paths(&walk), ["a.x"]);
        assert!(matches!(
            walk.entries[0].kind,
            Kind::Folder { repo: true, .. }
        ));
        assert_eq!(opened, [".gitignore"]);
    }

    #[test]
    fn info_exclude_counts_when_git_is_a_real_folder() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "real/.git/info/exclude", "*.x\n");
        put(dir.path(), "real/a.x", "");
        put(dir.path(), "linked/a.x", "");
        symlink("../real/.git", dir.path().join("linked/.git")).unwrap();
        let (walk, opened) = map_and_opened(dir.path(), &Settings::default());
        assert_eq!(paths(&walk), ["linked", "linked/a.x", "real", "real/.git"]);
        assert!(is_repo(&walk, "real"));
        assert!(is_repo(&walk, "linked"));
        assert_eq!(opened, ["real/.git/info/exclude"]);
    }

    /// Git's files have git's order among them. A `!` in one kind of file takes
    /// back nothing that another kind hides, so `1` and `2` stay hidden.
    #[test]
    fn a_kind_of_ignore_file_takes_back_only_its_own_rules() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        // Each file lets back in what the next one in the order ignores.
        put(root, ".hadesignore", "!1\n!7\n");
        put(root, ".ignore", "1\n!2\n!7\n");
        put(root, ".gitignore", "2\n!3\n");
        put(root, ".git/info/exclude", "3\n!4\n5\n");
        for name in ["1", "2", "3", "4", "5", "6", "7", "8"] {
            put(root, name, "");
        }
        let walk = map_with_global(root, "4\n6\n7\n");
        assert_eq!(paths(&walk), [".git", "3", "4", "8"]);
    }

    /// Inside one kind the deeper file still wins, for each kind.
    #[test]
    fn a_deeper_file_of_one_kind_wins_over_a_higher_one() {
        for name in [".hadesignore", ".ignore", ".gitignore"] {
            let dir = tempfile::tempdir().unwrap();
            fs::create_dir(dir.path().join(".git")).unwrap();
            put(dir.path(), name, "*.x\n");
            put(dir.path(), &format!("sub/{name}"), "!keep.x\n");
            put(dir.path(), "sub/keep.x", "");
            put(dir.path(), "sub/other.x", "");
            let walk = map(dir.path());
            assert_eq!(paths(&walk), [".git", "sub", "sub/keep.x"], "{name}");
        }
    }

    /// Anything can be named `.git`. Only what a repository surely has ends
    /// the rules around it, and all of it makes git's rules count.
    #[test]
    fn a_git_entry_that_is_no_repository_switches_off_no_rule() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        fs::create_dir(root.join(".git")).unwrap();
        put(root, ".gitignore", "*.tmp\n");
        put(root, ".git/info/exclude", "*.x\n");
        fs::create_dir_all(root.join("empty/.git")).unwrap();
        put(root, "real/.git/HEAD", "");
        put(root, "file/.git", "");
        fs::create_dir(root.join("link")).unwrap();
        symlink("../real/.git", root.join("link/.git")).unwrap();
        fs::create_dir(root.join("pipe")).unwrap();
        make_pipe(&root.join("pipe/.git"));
        for folder in ["empty", "real", "file", "link", "pipe"] {
            for name in ["a.tmp", "a.x", "a.global"] {
                put(root, &format!("{folder}/{name}"), "");
            }
        }
        let walk = map_with_global(root, "*.global\n");
        assert_eq!(
            paths(&walk),
            [
                ".git",
                "empty",
                "empty/.git",
                "file",
                "file/a.tmp",
                "file/a.x",
                "link",
                "pipe",
                "real",
                "real/.git",
                "real/a.tmp",
                "real/a.x"
            ]
        );
        for folder in ["empty", "real", "file", "link", "pipe"] {
            assert!(is_repo(&walk, folder), "{folder}");
        }
    }

    /// The rule counts from the top of the repository, which an empty `.git`
    /// below it does not move.
    #[test]
    fn an_empty_git_folder_does_not_move_an_anchored_global_rule() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "repo/.git/HEAD", "");
        fs::create_dir_all(dir.path().join("repo/sub/.git")).unwrap();
        put(dir.path(), "repo/sub/out/file", "");
        put(dir.path(), "repo/sub/top/file", "");
        let walk = map_with_global(dir.path(), "/sub/out\n/top\n");
        assert_eq!(closed(&walk, "repo/sub/out"), Some("ignored"));
        assert_eq!(closed(&walk, "repo/sub/top"), Some("ignored"));
    }

    /// The path a rule is matched on starts at the folder of its file.
    #[test]
    fn a_rule_in_a_folder_below_the_root_counts_from_there() {
        for name in [".hadesignore", ".ignore", ".gitignore"] {
            let dir = tempfile::tempdir().unwrap();
            let root = dir.path();
            fs::create_dir(root.join(".git")).unwrap();
            put(root, &format!("p/q/{name}"), "/x\na/b\nf/\n");
            for path in ["x", "p/q/x", "p/q/r/x", "a/b", "p/q/a/b", "p/q/r/a/b"] {
                put(root, path, "");
            }
            // `f/` is about folders only.
            put(root, "p/q/f", "");
            put(root, "p/q/r/f/file", "");
            let walk = map(root);
            assert_eq!(
                paths(&walk),
                [
                    ".git",
                    "a",
                    "a/b",
                    "p",
                    "p/q",
                    "p/q/a",
                    "p/q/f",
                    "p/q/r",
                    "p/q/r/a",
                    "p/q/r/a/b",
                    "p/q/r/f",
                    "p/q/r/x",
                    "x"
                ],
                "{name}"
            );
            assert_eq!(closed(&walk, "p/q/r/f"), Some("ignored"));
        }
    }

    #[test]
    fn the_ignore_files_of_a_folder_that_is_only_the_way_count_below_it() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), ".config/.hadesignore", "*.key\n/app/out/\n");
        put(dir.path(), ".config/app/a.key", "");
        put(dir.path(), ".config/app/out/file", "");
        let settings = Settings {
            open: list(&[".config/app"]),
            ..Settings::default()
        };
        let walk = try_map(dir.path(), &settings).unwrap();
        assert_eq!(paths(&walk), [".config", ".config/app", ".config/app/out"]);
        assert_eq!(closed(&walk, ".config/app/out"), Some("ignored"));
    }

    #[test]
    fn a_folder_that_is_only_the_way_does_not_tell_that_it_is_a_repository() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), ".config/.git/HEAD", "");
        put(dir.path(), ".config/app/.git/HEAD", "");
        let settings = Settings {
            open: list(&[".config/app"]),
            ..Settings::default()
        };
        let walk = try_map(dir.path(), &settings).unwrap();
        assert!(!is_repo(&walk, ".config"));
        assert!(is_repo(&walk, ".config/app"));
    }

    #[test]
    fn the_global_rules_count_only_inside_a_repository() {
        let dir = tempfile::tempdir().unwrap();
        fs::create_dir_all(dir.path().join("repo/.git")).unwrap();
        put(dir.path(), "repo/x.tmp", "");
        put(dir.path(), "repo/sub/deep/x.tmp", "");
        put(dir.path(), "x.tmp", "");
        let walk = map_with_global(dir.path(), "*.tmp\n");
        assert_eq!(
            paths(&walk),
            ["repo", "repo/.git", "repo/sub", "repo/sub/deep", "x.tmp"]
        );
    }

    /// `out` and not `build`, which is a skip folder everywhere.
    #[test]
    fn an_anchored_global_rule_counts_from_the_top_of_each_repository() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        put(root, "repo/.git/HEAD", "");
        put(root, "repo/nested/.git/HEAD", "");
        for folder in [
            "repo",
            "repo/sub",
            "repo/nested",
            "repo/nested/sub",
            "plain",
        ] {
            put(root, &format!("{folder}/out/file"), "");
        }
        let walk = map_with_global(root, "/out\n");
        for (path, reason) in [
            ("repo/out", Some("ignored")),
            ("repo/nested/out", Some("ignored")),
            ("repo/sub/out", None),
            ("repo/nested/sub/out", None),
            ("plain/out", None),
        ] {
            assert_eq!(closed(&walk, path), reason, "{path}");
        }
    }

    #[test]
    fn a_line_that_does_not_parse_leaves_the_other_rules_standing() {
        let dir = tempfile::tempdir().unwrap();
        fs::create_dir(dir.path().join(".git")).unwrap();
        // A byte order mark, a line that is not UTF-8, a bad glob, and a line
        // that ends as Windows ends it.
        let rules = b"\xef\xbb\xbfone\n\xff\xfe\n[z-a]\ntwo\r\n";
        fs::write(dir.path().join(".gitignore"), rules).unwrap();
        put(dir.path(), ".ignore", "a{b\n");
        for name in ["one", "two", "three"] {
            put(dir.path(), name, "");
        }
        let walk = map_with_global(dir.path(), "# mine\n[z-a]\n");
        assert_eq!(paths(&walk), [".git", "three"]);
        assert_eq!(walk.rules_left_out, 4);
        assert_eq!(
            walk.notices,
            [
                notice("/elsewhere/ignore", Some(2), NoticeKind::LineLeftOut),
                notice(".ignore", Some(1), NoticeKind::LineLeftOut),
                notice(".gitignore", Some(2), NoticeKind::LineLeftOut),
                notice(".gitignore", Some(3), NoticeKind::LineLeftOut),
            ]
        );
    }

    #[test]
    fn a_notice_says_which_rule_file_closed_a_folder_and_why() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        symlink("nowhere", {
            fs::create_dir(root.join("a")).unwrap();
            root.join("a/.ignore")
        })
        .unwrap();
        fs::create_dir_all(root.join("b/.hadesignore")).unwrap();
        put(root, "c/.ignore", &"#".repeat(MAX_READ as usize + 1));
        // The lines of `.ignore` are not told, because the folder is closed.
        put(root, "d/.ignore", "a{b\n");
        put(root, "d/.hadesignore", "fine\n./Secret\n~/Secret\n");
        put(root, "e/.git/info", "");
        put(root, "f/.ignore", "x\n");
        let _locked = (!is_superuser()).then(|| Locked::new(root.join("f/.ignore")));
        let walk = map(root);
        let closed_by = |place, line, why| notice(place, line, NoticeKind::FolderClosed(why));
        let mut expected = vec![
            closed_by("a/.ignore", None, Why::Link),
            closed_by("b/.hadesignore", None, Why::NotAFile),
            closed_by("c/.ignore", None, Why::TooLarge),
            closed_by("d/.hadesignore", Some(2), Why::LineNotParsed),
            closed_by("e/.git/info", None, Why::NotAFile),
        ];
        if !is_superuser() {
            expected.push(closed_by("f/.ignore", None, Why::CannotBeRead));
        }
        assert_eq!(walk.notices, expected);
        assert_eq!(walk.rules_left_out, 0);
        let text = format!("{:?}", walk.notices);
        assert!(!text.contains("Secret"), "{text}");
        // At the root the message says the same.
        let error = refusal(&root.join("d"), &Settings::default());
        assert!(error.contains(".hadesignore") && error.contains("line 2"));
        assert!(!error.contains("Secret"), "{error}");
    }

    #[test]
    fn a_gitignore_that_no_repository_holds_is_told_and_not_opened() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "plain/.gitignore", "a{b\n");
        put(dir.path(), ".way/.gitignore", "");
        fs::create_dir_all(dir.path().join(".way/on")).unwrap();
        put(dir.path(), "repo/.gitignore", "");
        fs::create_dir(dir.path().join("repo/.git")).unwrap();
        fs::create_dir_all(dir.path().join("folder/.gitignore")).unwrap();
        let settings = Settings {
            open: list(&[".way/on"]),
            ..Settings::default()
        };
        let (walk, opened) = map_and_opened(dir.path(), &settings);
        let stray = |place| notice(place, None, NoticeKind::GitignoreOutsideRepository);
        assert_eq!(
            walk.notices,
            [stray(".way/.gitignore"), stray("plain/.gitignore")]
        );
        assert_eq!(opened, ["repo/.gitignore"]);
        assert_eq!(closed(&walk, "folder/.gitignore"), Some("hidden"));
    }

    #[test]
    fn the_notices_have_a_limit_and_the_rest_is_counted() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), ".ignore", &"a{b\n".repeat(MAX_NOTICES + 5));
        put(dir.path(), "sub/.gitignore", "");
        let walk = map(dir.path());
        assert_eq!(walk.notices.len(), MAX_NOTICES);
        assert_eq!(walk.notices_left_out, 6);
        assert_eq!(walk.rules_left_out, 105);
    }

    /// Nothing in a private folder is read, whether the folder is met under
    /// the name in the settings or under another one.
    #[test]
    fn no_notice_is_about_a_private_folder() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        put(root, "diary/.hadesignore", "./x\n");
        put(root, "diary/.ignore", "a{b\n");
        put(root, "diary/.gitignore", "");
        put(root, "diary/git/config", "[include]\n");
        let settings = Settings {
            private: list(&["diary"]),
            ..Settings::default()
        };
        let global = || Global {
            place: root.join("diary/git/ignore"),
            left_out: vec![3],
            includes: vec![root.join("diary/git/config")],
            ..Global::none()
        };
        // Git's own files are read there. The notice says so without a path.
        let walk = walk_from(root, &settings, global()).unwrap();
        assert_eq!(walk.notices.len(), 2);
        assert_eq!(walk.notices[0].kind, NoticeKind::IncludeNotFollowed);
        assert_eq!(walk.notices[1].line, Some(3));
        let text = format!("{:?}", walk.notices);
        assert!(!text.contains("diary"), "{text}");
        assert!(paths(&walk).is_empty());

        let marked = Marked {
            private: vec![identity_of(&root.join("diary"))],
            ..Marked::default()
        };
        assert!(map_marked(root, &marked).notices.is_empty());
        // Outside a private folder the path is told.
        let walk = walk_from(root, &Settings::default(), global()).unwrap();
        let config = root.join("diary/git/config");
        assert_eq!(walk.notices[0].place, config.to_str().unwrap());
    }

    /// As a file system does that ignores letter case, or a bind mount: the
    /// settings' check finds the folder, and the walk meets another name.
    #[test]
    fn a_private_or_closed_folder_is_known_under_another_name() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        put(root, "Secret/file", "");
        put(root, "Big/file", "");
        put(root, "other/file", "");
        let odd = root.join(OsStr::from_bytes(b"odd\xff"));
        fs::create_dir(&odd).unwrap();
        let marked = Marked {
            private: vec![identity_of(&root.join("Secret")), identity_of(&odd)],
            closed: vec![identity_of(&root.join("Big"))],
            ..Marked::default()
        };
        // A rule does not turn the private folder into a closed row.
        put(root, ".hadesignore", "Secret\n");
        let walk = map_marked(root, &marked);
        assert_eq!(paths(&walk), ["Big", "other", "other/file"]);
        assert_eq!(closed(&walk, "Big"), Some("settings"));
        assert_eq!(walk.skipped, Skipped::default());
    }

    /// The settings refuse `repo/.git` by its text. A file system that ignores
    /// letter case, or a bind mount, brings one in under another name.
    #[test]
    fn a_git_folder_that_is_private_or_closed_under_another_name_stops_the_run() {
        for hidden in ["repo/.git", "repo/.git/info"] {
            let dir = tempfile::tempdir().unwrap();
            put(dir.path(), "repo/.git/info/exclude", "*.x\n");
            put(dir.path(), "repo/a.x", "");
            let folder = vec![identity_of(&dir.path().join(hidden))];
            let private = Marked {
                private: folder.clone(),
                closed: Vec::new(),
                ..Marked::default()
            };
            let closed = Marked {
                private: Vec::new(),
                closed: folder,
                ..Marked::default()
            };
            for marked in [private, closed] {
                let mark = &mut |_: &Path| Ok(marked.clone());
                let settings = Settings::default();
                let global = Global::none();
                let walk = walk_with(dir.path(), &settings, global, &mut open_ignore_file, mark);
                let error = format!("{:#}", walk.expect_err(hidden));
                assert!(error.contains("the folder that holds it"), "{error}");
                assert!(error.contains("'repo' private or closed"), "{error}");
            }
        }
    }

    /// The walk when the system refuses to show the entry `refused`, as it does
    /// for a mount of another user. No test here can make such a mount.
    fn walk_refused(root: &Path, settings: &Settings, refused: &str) -> anyhow::Result<Walk> {
        let refused = root.canonicalize().unwrap().join(refused);
        let look = &mut |path: &Path| {
            if path == refused {
                return Err(io::Error::from_raw_os_error(libc::EACCES));
            }
            path.symlink_metadata()
        };
        let mark = &mut |_: &Path| Ok(Marked::default());
        let open = &mut open_ignore_file;
        walk_through(root, settings, Global::none(), open, mark, look)
    }

    #[test]
    fn an_entry_that_may_not_be_looked_at_closes_its_folder_and_is_named() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "a/mount/x", "");
        put(dir.path(), "a/file", "");
        put(dir.path(), "b", "");
        let walk = walk_refused(dir.path(), &Settings::default(), "a/mount").unwrap();
        assert_eq!(paths(&walk), ["a", "b"]);
        assert_eq!(closed(&walk, "a"), Some("unreadable"));
        let expected = [notice("a/mount", None, NoticeKind::EntryRefused)];
        assert_eq!(walk.notices, expected);
    }

    #[test]
    fn a_refused_entry_directly_in_the_home_folder_stops_the_run_and_is_named() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "mount/x", "");
        put(dir.path(), "b", "");
        let settings = Settings::default();
        let error = walk_refused(dir.path(), &settings, "mount").unwrap_err();
        let error = format!("{error:#}");
        assert!(
            error.contains("'mount' in it may not be looked at"),
            "{error}"
        );
        assert!(error.contains("private"), "it says what to do: {error}");
        assert!(!error.contains("cannot be read:"), "{error}");
        // What the message says to do works.
        let settings = Settings {
            private: list(&["mount"]),
            ..Settings::default()
        };
        let walk = walk_refused(dir.path(), &settings, "mount").unwrap();
        assert_eq!(paths(&walk), ["b"]);
        assert!(walk.notices.is_empty());
    }

    #[test]
    fn a_private_folder_that_changes_during_the_walk_stops_the_run() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "diary/file", "");
        let settings = Settings::default();
        let run = |after: anyhow::Result<Marked>| {
            let mut answers = vec![after, Ok(Marked::default())];
            let mark = &mut |_: &Path| answers.pop().expect("two checks");
            let global = Global::none();
            walk_with(dir.path(), &settings, global, &mut open_ignore_file, mark)
        };
        assert!(run(Ok(Marked::default())).is_ok());
        let replaced = Marked {
            private: vec![(1, 2)],
            ..Marked::default()
        };
        let error = format!("{:#}", run(Ok(replaced)).unwrap_err());
        assert!(error.contains("was replaced"), "{error}");
        let error = format!("{:#}", run(Err(anyhow::anyhow!("gone"))).unwrap_err());
        assert!(error.contains("changed while") && error.contains("gone"));
    }

    #[test]
    fn only_what_is_gone_counts_as_vanished() {
        let of = |number| Stop::from(io::Error::from_raw_os_error(number));
        for number in [libc::ENOENT, libc::ENOTDIR] {
            assert!(matches!(of(number), Stop::Vanished), "{number}");
        }
        for number in [libc::EACCES, libc::EPERM] {
            let stop = of(number);
            assert!(matches!(stop, Stop::Unreadable { because: None, .. }));
        }
        for number in [
            libc::EIO,
            libc::ESTALE,
            libc::ENOTCONN,
            libc::ENAMETOOLONG,
            libc::ELOOP,
        ] {
            assert!(matches!(of(number), Stop::Failed(_)), "{number}");
        }
    }

    /// A path longer than the system takes is a real error of that sort.
    #[test]
    fn an_error_of_the_system_on_a_folder_stops_the_run() {
        let dir = tempfile::tempdir().unwrap();
        let name = "d".repeat(250);
        // Each folder is made through the handle of the one above it, because
        // the whole path is too long to be used.
        let mut above = fs::File::open(dir.path()).unwrap();
        for _ in 0..17 {
            let path = format!("/proc/self/fd/{}/{name}", above.as_raw_fd());
            fs::create_dir(&path).unwrap();
            above = fs::File::open(&path).unwrap();
        }
        let error = refusal(dir.path(), &Settings::default());
        let folder = format!("the folder '{name}/{name}");
        assert!(error.starts_with(&folder), "{error}");
        assert!(error.contains("report as gone"), "{error}");
    }

    #[test]
    fn an_error_on_the_metadata_of_an_entry_stops_the_run() {
        let mut skipped = Skipped::default();
        let long = PathBuf::from("/").join("d".repeat(300));
        let result = read_metadata(long.symlink_metadata(), &mut skipped);
        assert!(matches!(result, Err(Stop::Failed(_))));
        assert_eq!(skipped, Skipped::default());
    }

    #[test]
    fn a_device_or_a_folder_as_an_ignore_file_closes_its_folder() {
        for name in [".hadesignore", ".ignore", ".gitignore"] {
            let dir = tempfile::tempdir().unwrap();
            fs::create_dir_all(dir.path().join("sub/.git")).unwrap();
            fs::create_dir(dir.path().join("sub").join(name)).unwrap();
            let walk = map(dir.path());
            assert_eq!(paths(&walk), ["sub"]);
            assert_eq!(closed(&walk, "sub"), Some("unreadable"), "{name}");

            // Only root can make a device, so the open gives one.
            let settings = Settings::default();
            let open = &mut |path: &Path| match path.ends_with(Path::new("sub").join(name)) {
                true => open_ignore_file(Path::new("/dev/null")),
                false => open_ignore_file(path),
            };
            let mark = &mut |_: &Path| Ok(Marked::default());
            let walk = walk_with(dir.path(), &settings, Global::none(), open, mark).unwrap();
            assert_eq!(closed(&walk, "sub"), Some("unreadable"), "{name}");
        }
    }

    #[test]
    fn a_hadesignore_with_the_path_of_the_root_closes_its_folder() {
        let dir = tempfile::tempdir().unwrap();
        let real = dir.path().join("real");
        let link = dir.path().join("link");
        put(&real, "sub/file", "");
        symlink("real", &link).unwrap();
        for path in [&real, &link] {
            let rule = format!("{}/sub/file\n", path.display());
            put(&real, "sub/.hadesignore", &rule);
            assert_eq!(paths(&map(&link)), ["sub"], "{rule}");
        }
    }

    #[test]
    fn a_folder_with_braces_in_its_name_is_ignored_by_git_rules() {
        let dir = tempfile::tempdir().unwrap();
        fs::create_dir(dir.path().join(".git")).unwrap();
        put(dir.path(), ".gitignore", "{old}\n");
        put(dir.path(), ".git/info/exclude", "a{b\n");
        for name in ["{old}", "old", "a{b", "{global}"] {
            put(dir.path(), name, "");
        }
        let walk = map_with_global(dir.path(), "{global}\n");
        assert_eq!(paths(&walk), [".git", "old"]);
        assert_eq!(walk.rules_left_out, 0);
    }

    #[test]
    fn one_bad_line_of_a_gitignore_is_counted_once() {
        let dir = tempfile::tempdir().unwrap();
        fs::create_dir_all(dir.path().join("proj/.git")).unwrap();
        put(dir.path(), "proj/.gitignore", "[z-a]\n*.o\n");
        put(dir.path(), "proj/sub/x.o", "");
        let walk = map(dir.path());
        assert_eq!(paths(&walk), ["proj", "proj/.git", "proj/sub"]);
        assert_eq!(walk.rules_left_out, 1);
    }

    #[test]
    fn a_bad_line_in_a_hadesignore_closes_its_folder() {
        for bad in [b"fine\na{b\n".as_slice(), b"fine\n\xff\n"] {
            let dir = tempfile::tempdir().unwrap();
            put(dir.path(), "sub/file", "");
            fs::write(dir.path().join("sub/.hadesignore"), bad).unwrap();
            let walk = map(dir.path());
            assert_eq!(paths(&walk), ["sub"]);
            assert_eq!(closed(&walk, "sub"), Some("unreadable"));
            let error = refusal(&dir.path().join("sub"), &Settings::default());
            assert!(error.contains(".hadesignore"), "{error}");
        }
    }

    #[test]
    fn a_private_or_closed_entry_must_name_a_real_folder() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        put(root, "real/inner/file", "");
        symlink("real", root.join("link")).unwrap();
        let on = |list: &str, entry: &str| {
            let entries = vec!["real".to_owned(), entry.to_owned()];
            let mut settings = Settings::default();
            match list {
                "private" => settings.private = entries,
                _ => settings.closed = entries,
            }
            settings
        };
        for list in ["private", "closed"] {
            assert!(try_map(root, &on(list, "real/inner")).is_ok());
            for (entry, why) in [
                ("missing", "is not there"),
                ("real/missing/deeper", "is not there"),
                ("link", "is a link"),
                ("link/inner", "is a link"),
                ("real/inner/file", "is not a folder"),
                ("real/inner/file/deeper", "is not a folder"),
            ] {
                let error = refusal(root, &on(list, entry));
                let place = format!("entry 2 of {list}: ");
                assert!(error.contains(&place) && error.contains(why), "{error}");
                // A closed folder can lie in a private one, so neither is named.
                assert!(!error.contains('\''), "{error}");
            }
        }
        // An open entry that names nothing opens nothing.
        let settings = Settings {
            open: list(&[".config/missing"]),
            ..Settings::default()
        };
        assert!(try_map(root, &settings).is_ok());
    }

    /// Two spellings of one name are two names to the file system.
    #[test]
    fn a_private_entry_in_another_unicode_form_stops_the_run() {
        let (composed, decomposed) = ("caf\u{e9}", "cafe\u{301}");
        for (disk, entry) in [(composed, decomposed), (decomposed, composed)] {
            let dir = tempfile::tempdir().unwrap();
            fs::create_dir(dir.path().join(disk)).unwrap();
            let settings = |entry| Settings {
                private: list(&[entry]),
                ..Settings::default()
            };
            assert!(try_map(dir.path(), &settings(entry)).is_err());
            let walk = try_map(dir.path(), &settings(disk)).unwrap();
            assert!(paths(&walk).is_empty());
        }
    }

    #[test]
    fn an_escaped_entry_hides_the_folder_with_that_name() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "home/[old]/file", "");
        put(dir.path(), "map.yaml", r"private: ['\[old\]']");
        let settings =
            super::super::settings::load_settings(Some(&dir.path().join("map.yaml"))).unwrap();
        let walk = try_map(&dir.path().join("home"), &settings).unwrap();
        assert!(paths(&walk).is_empty());
    }

    #[test]
    fn an_ignore_file_that_is_a_link_closes_its_folder() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "rules", "none\n");
        put(dir.path(), "sub/file", "");
        symlink("../rules", dir.path().join("sub/.hadesignore")).unwrap();
        let walk = map(dir.path());
        assert_eq!(paths(&walk), ["rules", "sub"]);
        assert_eq!(closed(&walk, "sub"), Some("unreadable"));
        // At the root the same link stops the run.
        assert!(try_map(&dir.path().join("sub"), &Settings::default()).is_err());
    }

    #[test]
    fn an_info_exclude_reached_through_a_link_closes_its_folder() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "info/exclude", "*.x\n");
        for (folder, link, target) in [
            ("a", "a/.git/info", "../../info"),
            ("b", "b/.git/info/exclude", "../../../info/exclude"),
        ] {
            put(dir.path(), &format!("{folder}/file"), "");
            let link = dir.path().join(link);
            fs::create_dir_all(link.parent().unwrap()).unwrap();
            symlink(target, link).unwrap();
        }
        let walk = map(dir.path());
        assert_eq!(paths(&walk), ["a", "b", "info", "info/exclude"]);
        assert_eq!(closed(&walk, "a"), Some("unreadable"));
        assert_eq!(closed(&walk, "b"), Some("unreadable"));
    }

    #[test]
    fn an_ignore_file_that_cannot_be_opened_closes_its_folder() {
        if is_superuser() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "sub/file", "");
        put(dir.path(), "sub/.ignore", "x\n");
        let _locked = Locked::new(dir.path().join("sub/.ignore"));
        let walk = map(dir.path());
        assert_eq!(paths(&walk), ["sub"]);
        assert_eq!(closed(&walk, "sub"), Some("unreadable"));
        assert!(try_map(&dir.path().join("sub"), &Settings::default()).is_err());
    }

    #[test]
    fn an_ignore_file_over_its_limit_closes_its_folder() {
        let dir = tempfile::tempdir().unwrap();
        for (folder, over) in [("at", 0), ("over", 1)] {
            put(dir.path(), &format!("{folder}/file"), "");
            let path = dir.path().join(folder).join(".hadesignore");
            // One long comment.
            let length = usize::try_from(MAX_READ).unwrap() + over;
            fs::write(path, "#".repeat(length)).unwrap();
        }
        let walk = map(dir.path());
        assert_eq!(paths(&walk), ["at", "at/file", "over"]);
        assert_eq!(closed(&walk, "over"), Some("unreadable"));
    }

    #[test]
    fn a_pipe_named_as_an_ignore_file_closes_its_folder_and_does_not_hang() {
        let dir = tempfile::tempdir().unwrap();
        fs::create_dir_all(dir.path().join("pipe/.git")).unwrap();
        put(dir.path(), "pipe/file", "");
        make_pipe(&dir.path().join("pipe/.gitignore"));
        put(dir.path(), "socket/file", "");
        let _socket = socket(&dir.path().join("socket"), ".ignore");

        let root = dir.path().to_path_buf();
        let walk = in_time(move || map(&root));
        assert_eq!(paths(&walk), ["pipe", "socket"]);
        assert_eq!(closed(&walk, "pipe"), Some("unreadable"));
        assert_eq!(closed(&walk, "socket"), Some("unreadable"));
    }

    #[test]
    fn only_ignore_files_of_open_folders_are_opened() {
        let dir = tempfile::tempdir().unwrap();
        let outer = dir.path();
        let root = outer.join("root");
        put(outer, ".hadesignore", "");
        fs::create_dir(outer.join(".git")).unwrap();
        put(&root, ".hadesignore", "ignored/\n");
        for folder in ["open", ".hidden", "target", "shut", "ignored", "mine"] {
            for name in [".hadesignore", ".ignore", ".gitignore", ".git/info/exclude"] {
                put(&root, &format!("{folder}/{name}"), "");
            }
            put(&root, &format!("{folder}/content.txt"), "");
        }
        put(&root, "plain/.gitignore", "");
        symlink("open", root.join("to-open")).unwrap();
        put(&root, "linked/file", "");
        symlink("../open/.ignore", root.join("linked/.ignore")).unwrap();
        let settings = Settings {
            closed: list(&["shut"]),
            private: list(&["mine"]),
            ..Settings::default()
        };
        let (_, opened) = map_and_opened(&root, &settings);
        assert_eq!(
            opened,
            [
                ".hadesignore",
                "open/.git/info/exclude",
                "open/.gitignore",
                "open/.hadesignore",
                "open/.ignore"
            ]
        );
    }

    #[test]
    fn a_folder_with_a_git_entry_is_a_repo() {
        let dir = tempfile::tempdir().unwrap();
        fs::create_dir_all(dir.path().join("proj/.git")).unwrap();
        put(dir.path(), "proj/src/main.c", "");
        let walk = map(dir.path());
        assert!(is_repo(&walk, "proj"));
        assert!(!is_repo(&walk, "proj/src"));
        assert_eq!(closed(&walk, "proj/.git"), Some("hidden"));
    }

    #[test]
    fn a_folder_on_another_device_is_closed() {
        let settings = Settings::default();
        assert_eq!(
            verdict("disk", "disk", 2, 1, &settings),
            Verdict::Closed("other_filesystem")
        );
        assert_eq!(verdict("disk", "disk", 1, 1, &settings), Verdict::Open);
    }

    #[test]
    fn the_settings_open_a_folder_on_another_device() {
        let mut settings = Settings {
            open: list(&["disk"]),
            ..Settings::default()
        };
        let of =
            |name, rel, dev, above, settings: &Settings| verdict(name, rel, dev, above, settings);
        assert_eq!(of("disk", "disk", 2, 1, &settings), Verdict::Open);
        // Below it the walk stays on that device.
        assert_eq!(of("code", "disk/code", 2, 2, &settings), Verdict::Open);
        let other = Verdict::Closed("other_filesystem");
        assert_eq!(of("deep", "disk/deep", 3, 2, &settings), other);
        assert_eq!(of("back", "disk/back", 1, 2, &settings), other);
        // The entry names one folder, and not one of the same name elsewhere.
        assert_eq!(of("disk", "a/disk", 2, 1, &settings), other);
        // It is no way past the other lists.
        settings.private = list(&["disk/mine"]);
        assert_eq!(of("mine", "disk/mine", 2, 2, &settings), Verdict::Private);
        settings.closed = list(&["disk"]);
        assert_eq!(
            of("disk", "disk", 2, 1, &settings),
            Verdict::Closed("settings")
        );
        settings.private = list(&["disk"]);
        assert_eq!(of("disk", "disk", 2, 1, &settings), Verdict::Private);
        // An entry for a folder on the device does not open the device above it.
        settings = Settings {
            open: list(&["disk/code"]),
            ..Settings::default()
        };
        assert_eq!(of("disk", "disk", 2, 1, &settings), other);
    }

    #[test]
    fn the_reasons_to_close_a_folder_have_one_order() {
        let all = list(&[".x", "dist"]);
        let mut settings = Settings {
            open: all.clone(),
            closed: all.clone(),
            private: all,
            ..Settings::default()
        };
        let of = |name, dev, settings: &Settings| verdict(name, name, dev, 1, settings);
        assert_eq!(of("dist", 2, &settings), Verdict::Private);
        settings.private.clear();
        assert_eq!(of("dist", 2, &settings), Verdict::Closed("settings"));
        settings.closed.clear();
        assert_eq!(of("dist", 2, &settings), Verdict::Closed("skip_dir"));
        assert_eq!(of(".x", 2, &settings), Verdict::Open);
        assert_eq!(of(".x", 1, &settings), Verdict::Open);
        settings.open.clear();
        assert_eq!(of(".x", 2, &settings), Verdict::Closed("other_filesystem"));
        assert_eq!(of(".x", 1, &settings), Verdict::Closed("hidden"));
    }

    #[test]
    fn an_unreadable_folder_is_closed_with_its_reason() {
        if is_superuser() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "locked/file", "");
        put(dir.path(), "z", "");
        let _locked = Locked::new(dir.path().join("locked"));
        let walk = map(dir.path());
        assert_eq!(paths(&walk), ["locked", "z"], "the run goes on");
        assert_eq!(closed(&walk, "locked"), Some("unreadable"));
    }

    #[test]
    fn a_root_that_cannot_be_listed_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let settings = Settings::default();
        assert!(try_map(&dir.path().join("missing"), &settings).is_err());
        put(dir.path(), "file", "");
        assert!(try_map(&dir.path().join("file"), &settings).is_err());
    }

    #[test]
    fn a_link_is_one_row_and_is_never_followed() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("root");
        put(dir.path(), "outside/secret", "");
        put(&root, "sub/file", "a longer text than any link target here");
        symlink("sub/file", root.join("to-file")).unwrap();
        symlink("sub", root.join("to-folder")).unwrap();
        symlink("..", root.join("sub/to-parent")).unwrap();
        symlink("../outside", root.join("to-outside")).unwrap();
        symlink("nowhere", root.join("to-nothing")).unwrap();

        let walk = map(&root);
        assert_eq!(
            paths(&walk),
            [
                "sub",
                "sub/file",
                "sub/to-parent",
                "to-file",
                "to-folder",
                "to-nothing",
                "to-outside"
            ]
        );
        // The size of a link is the length of its target's name.
        for (path, length) in [
            ("sub/to-parent", 2),
            ("to-file", 8),
            ("to-folder", 3),
            ("to-nothing", 7),
            ("to-outside", 10),
        ] {
            assert!(
                matches!(kind(&walk, path), Kind::File { size, link: true, .. } if *size == length),
                "{path}"
            );
        }
        assert!(matches!(
            kind(&walk, "sub/file"),
            Kind::File { link: false, .. }
        ));
    }

    #[test]
    fn a_root_named_through_a_link_is_walked() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "real/file", "");
        symlink("real", dir.path().join("home")).unwrap();
        assert_eq!(paths(&map(&dir.path().join("home"))), ["file"]);
    }

    #[test]
    fn a_folder_swapped_since_it_was_seen_counts_as_vanished() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "sub/file", "");
        put(dir.path(), "other/file", "");
        symlink("sub", dir.path().join("link")).unwrap();
        let meta = fs::symlink_metadata(dir.path().join("sub")).unwrap();
        let check = |name: &str| recheck(&dir.path().join(name), meta.dev(), meta.ino());
        assert!(check("sub").is_ok());
        for name in ["other", "missing", "link"] {
            assert!(matches!(check(name), Err(Stop::Vanished)), "{name}");
        }
    }

    #[test]
    fn a_name_that_is_not_utf8_is_counted_and_not_sent() {
        let dir = tempfile::tempdir().unwrap();
        let folder = dir.path().join(OsStr::from_bytes(b"folder\xff"));
        fs::create_dir(&folder).unwrap();
        fs::write(folder.join("inside"), "").unwrap();
        fs::write(dir.path().join(OsStr::from_bytes(b"file\xff")), "").unwrap();
        put(dir.path(), "plain", "");
        let walk = map(dir.path());
        assert_eq!(paths(&walk), ["plain"]);
        let expected = Skipped {
            not_utf8: 2,
            ..Skipped::default()
        };
        assert_eq!(walk.skipped, expected);
    }

    #[test]
    fn a_special_file_is_counted_and_not_mapped() {
        let dir = tempfile::tempdir().unwrap();
        let _socket = socket(dir.path(), "socket");
        let walk = map(dir.path());
        assert!(paths(&walk).is_empty());
        let expected = Skipped {
            special: 1,
            ..Skipped::default()
        };
        assert_eq!(walk.skipped, expected);
    }

    /// `a` is listed, and is gone when the walk comes to it. `b` is gone before
    /// it is looked at.
    #[test]
    fn what_went_away_during_the_walk_is_told_to_the_comparison() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        for file in ["a/x", "b/x", "c/x"] {
            put(&root, file, "");
        }
        let look = &mut |path: &Path| {
            if path.ends_with("b") {
                fs::remove_dir_all(root.join("a")).unwrap();
                fs::remove_dir_all(root.join("b")).unwrap();
            }
            path.symlink_metadata()
        };
        let (settings, open) = (Settings::default(), &mut open_ignore_file);
        let mark = &mut |_: &Path| Ok(Marked::default());
        let walk = walk_through(&root, &settings, Global::none(), open, mark, look).unwrap();
        assert_eq!(paths(&walk), ["c", "c/x"]);
        assert_eq!(walk.skipped.vanished, 2);
        let mut went_away = walk.went_away;
        went_away.sort();
        assert_eq!(went_away, [(0, "a".to_owned()), (0, "b".to_owned())]);
    }

    #[test]
    fn a_file_that_vanished_is_counted_and_skipped() {
        let dir = tempfile::tempdir().unwrap();
        let mut skipped = Skipped::default();
        let result = read_metadata(dir.path().join("gone").symlink_metadata(), &mut skipped);
        assert!(matches!(result, Ok(None)));
        let expected = Skipped {
            vanished: 1,
            ..Skipped::default()
        };
        assert_eq!(skipped, expected);
    }

    /// Linux file systems refuse a name this long, so no tree can hold one.
    #[test]
    fn a_name_over_255_bytes_is_counted() {
        let mut skipped = Skipped::default();
        assert!(name_fits(&"a".repeat(255), &mut skipped));
        assert_eq!(skipped, Skipped::default());
        assert!(!name_fits(&"\u{e9}".repeat(128), &mut skipped));
        assert_eq!(skipped.name_too_long, 1);
    }

    #[test]
    fn a_private_folder_leaves_no_trace() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "a/diary/today.txt", "");
        put(dir.path(), "a/file", "");
        // A rule that names it does not turn it into a closed row.
        put(dir.path(), ".hadesignore", "diary/\n");
        let settings = Settings {
            private: list(&["a/diary"]),
            closed: list(&["a/diary"]),
            ..Settings::default()
        };
        let walk = try_map(dir.path(), &settings).unwrap();
        assert_eq!(paths(&walk), ["a", "a/file"]);
        assert_eq!(walk.skipped, Skipped::default());
    }

    /// It would switch off `info/exclude`, so the names there would be sent.
    #[test]
    fn a_private_or_closed_git_folder_stops_the_run() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "proj/.git/info/exclude", "*.x\n");
        put(dir.path(), "proj/a.x", "");
        let entries = list(&["proj/.git"]);
        for settings in [
            Settings {
                private: entries.clone(),
                ..Settings::default()
            },
            Settings {
                closed: entries,
                ..Settings::default()
            },
        ] {
            let error = refusal(dir.path(), &settings);
            assert!(error.contains("the folder that holds it"), "{error}");
        }
    }

    #[test]
    fn a_private_folder_below_an_opened_one_leaves_no_trace() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), ".config/app/keys/file", "");
        put(dir.path(), ".config/app/file", "");
        let settings = Settings {
            open: list(&[".config/app"]),
            private: list(&[".config/app/keys"]),
            ..Settings::default()
        };
        let walk = try_map(dir.path(), &settings).unwrap();
        assert_eq!(paths(&walk), [".config", ".config/app", ".config/app/file"]);
    }

    /// Names are bytes on this file system. On one that ignores letter case
    /// the entry finds the folder, and its identity hides it.
    #[test]
    fn a_private_entry_in_other_letters_than_the_disk_stops_the_run() {
        let dir = tempfile::tempdir().unwrap();
        fs::create_dir(dir.path().join("Secret")).unwrap();
        let settings = Settings {
            private: list(&["secret"]),
            ..Settings::default()
        };
        let error = refusal(dir.path(), &settings);
        assert!(error.contains("part 1 of its path is not there"), "{error}");
    }

    #[test]
    fn a_folder_closed_in_the_settings_is_one_closed_row() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "a/big/data", "");
        put(dir.path(), "big/data", "");
        let settings = Settings {
            closed: list(&["a/big"]),
            ..Settings::default()
        };
        let walk = try_map(dir.path(), &settings).unwrap();
        assert_eq!(paths(&walk), ["a", "a/big", "big", "big/data"]);
        assert_eq!(closed(&walk, "a/big"), Some("settings"));
    }

    #[test]
    fn an_opened_hidden_folder_is_mapped_and_its_hidden_parent_shows_only_the_way() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        put(root, ".config/app/settings.toml", "");
        put(root, ".config/app/.cache/file", "");
        put(root, ".config/deep/app/file", "");
        put(root, ".config/deep/note", "");
        put(root, ".config/other/file", "");
        put(root, ".config/application/file", "");
        put(root, ".config/note", "");
        let odd = OsStr::from_bytes(b"odd\xff");
        fs::create_dir(root.join(".config").join(odd)).unwrap();
        let settings = Settings {
            open: list(&[".config/app", ".config/deep/app"]),
            ..Settings::default()
        };
        let walk = try_map(root, &settings).unwrap();
        assert_eq!(
            paths(&walk),
            [
                ".config",
                ".config/app",
                ".config/app/.cache",
                ".config/app/settings.toml",
                ".config/deep",
                ".config/deep/app",
                ".config/deep/app/file"
            ]
        );
        assert_eq!(closed(&walk, ".config"), None);
        assert_eq!(closed(&walk, ".config/app/.cache"), Some("hidden"));
        assert_eq!(walk.skipped, Skipped::default());
    }

    #[test]
    fn an_ignore_file_cannot_open_a_hidden_folder() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), ".hadesignore", "!.secret\n");
        put(dir.path(), ".secret/key.txt", "");
        let walk = map(dir.path());
        assert_eq!(paths(&walk), [".secret"]);
        assert_eq!(closed(&walk, ".secret"), Some("hidden"));
    }

    #[test]
    fn a_time_far_outside_the_calendar_is_moved_to_its_edge() {
        let far = Duration::from_secs(400_000_000_000_000);
        assert_eq!(stamp(UNIX_EPOCH + far), "9999-12-31T23:59:59.999999999Z");
        assert_eq!(stamp(UNIX_EPOCH - far), "0001-01-01T00:00:00.000000000Z");
        assert_eq!(stamp(UNIX_EPOCH), "1970-01-01T00:00:00.000000000Z");
        let just_before = UNIX_EPOCH - Duration::from_nanos(1);
        assert_eq!(stamp(just_before), "1969-12-31T23:59:59.999999999Z");
    }

    fn marks(mapped: &[&str], not_mapped: &[&str]) -> Settings {
        Settings {
            mapped: Some(list(mapped)),
            not_mapped: list(not_mapped),
            ..Settings::default()
        }
    }

    /// A made-up home with a folder of each kind.
    fn a_home() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        for path in [
            "top.md",
            ".profile",
            "Docs/a.md",
            "Docs/.env",
            "Docs/.cache/x",
            "Docs/.git/HEAD",
            "Docs/letters/b.md",
            "Docs/node_modules/x",
            "Docs/skip.log/x",
            "Docs/big/x",
            "Docs/big-private/x",
            "Other/c.md",
            "Deep/near.md",
            "Deep/side/s.md",
            "Deep/er/mine/d.md",
            "Deep/er/other/e.md",
            ".config/app/f.md",
            ".config/note",
        ] {
            put(dir.path(), path, "text");
        }
        put(dir.path(), "Docs/.hadesignore", "skip.log\n");
        dir
    }

    #[test]
    fn with_mapped_only_what_is_marked_is_walked() {
        let dir = a_home();
        let settings = marks(&["Docs"], &["Docs/letters"]);
        let walk = try_map(dir.path(), &settings).unwrap();
        assert_eq!(
            paths(&walk),
            [
                "Docs",
                "Docs/a.md",
                "Docs/big",
                "Docs/big/x",
                "Docs/big-private",
                "Docs/big-private/x",
                "Docs/node_modules",
                "Docs/skip.log",
            ]
        );
        assert_eq!(walk.skipped, Skipped::default());
    }

    #[test]
    fn skipped_ignored_and_closed_folders_stay_closed_rows() {
        let dir = a_home();
        let settings = Settings {
            closed: list(&["Docs/big", "Other"]),
            private: list(&["Docs/big-private", "Docs/letters"]),
            ..marks(&["Docs"], &[])
        };
        let walk = try_map(dir.path(), &settings).unwrap();
        assert_eq!(
            paths(&walk),
            [
                "Docs",
                "Docs/a.md",
                "Docs/big",
                "Docs/node_modules",
                "Docs/skip.log"
            ]
        );
        assert_eq!(closed(&walk, "Docs/big"), Some("settings"));
        assert_eq!(closed(&walk, "Docs/node_modules"), Some("skip_dir"));
        assert_eq!(closed(&walk, "Docs/skip.log"), Some("ignored"));
    }

    #[test]
    fn a_way_folder_shows_only_what_goes_further_down() {
        let dir = a_home();
        put(dir.path(), "Deep/.git/HEAD", "text");
        let walk = try_map(dir.path(), &marks(&["Deep/er/mine"], &[])).unwrap();
        assert_eq!(
            paths(&walk),
            ["Deep", "Deep/er", "Deep/er/mine", "Deep/er/mine/d.md"]
        );
        assert!(!is_repo(&walk, "Deep"));
        assert_eq!(closed(&walk, "Deep"), None);
    }

    #[test]
    fn a_mark_opens_a_hidden_folder_and_a_hidden_one_below_needs_its_own() {
        let dir = a_home();
        put(dir.path(), ".config/app/.in/x", "text");
        let walk = try_map(dir.path(), &marks(&[".config/app"], &[])).unwrap();
        assert_eq!(paths(&walk), [".config", ".config/app", ".config/app/f.md"]);
        let walk = try_map(dir.path(), &marks(&["Docs", "Docs/.cache"], &[])).unwrap();
        assert!(paths(&walk).contains(&"Docs/.cache/x".to_owned()));
        assert!(!paths(&walk).contains(&"Docs/.git".to_owned()));
        // `open` is no mark.
        let settings = Settings {
            open: list(&["Docs/.git"]),
            ..marks(&["Docs"], &[])
        };
        let walk = try_map(dir.path(), &settings).unwrap();
        assert!(!paths(&walk).contains(&"Docs/.git".to_owned()));
    }

    /// As an entry of `open`: the folder that is named, and one on the way to a mark.
    #[test]
    fn a_mark_opens_a_folder_on_another_disk() {
        let of =
            |name, rel, dev, above, settings: &Settings| verdict(name, rel, dev, above, settings);
        let other = Verdict::Closed("other_filesystem");
        let settings = marks(&["a", "disk", "way/code"], &[]);
        assert_eq!(of("disk", "disk", 2, 1, &settings), Verdict::Open);
        assert_eq!(of("way", "way", 2, 1, &settings), Verdict::Open);
        assert_eq!(of("code", "way/code", 2, 2, &settings), Verdict::Open);
        // A mark that comes from above opens no disk.
        assert_eq!(of("usb", "a/usb", 2, 1, &settings), other);
        // Without a mark there is not even a closed row.
        assert_eq!(of("disk", "z", 2, 1, &settings), Verdict::Private);
        assert_eq!(of("dist", "dist", 1, 1, &settings), Verdict::Private);
    }

    #[test]
    fn a_mapped_entry_that_names_no_folder_maps_nothing_and_stops_nothing() {
        let dir = a_home();
        std::os::unix::fs::symlink("er", dir.path().join("Deep/link")).unwrap();
        for entry in [
            "Gone",
            "Deep/gone",
            "Deep/er/gone/more",
            "Deep/near.md",
            "Deep/link/mine",
            "Deep/Er/mine",
        ] {
            let walk = try_map(dir.path(), &marks(&[entry], &[])).unwrap();
            assert_eq!(paths(&walk), Vec::<String>::new(), "{entry}");
        }
        let settings = marks(&["Other"], &["Gone"]);
        let walk = try_map(dir.path(), &settings).unwrap();
        assert_eq!(paths(&walk), ["Other", "Other/c.md"]);
        // An entry that names a file names no folder and stops nothing. The file stays
        // here, which is the safe side of the doubt.
        let settings = marks(&["Other"], &["Other/c.md"]);
        let walk = try_map(dir.path(), &settings).unwrap();
        assert_eq!(paths(&walk), ["Other"]);
    }

    /// A bind mount or another letter case gives a folder a second name.
    #[test]
    fn a_folder_that_is_not_mapped_is_known_by_its_identity() {
        let dir = a_home();
        let settings = marks(&["Docs"], &["Docs/letters"]);
        let marked = settings.check_folders(dir.path()).unwrap();
        assert_eq!(
            marked.not_mapped,
            [identity_of(&dir.path().join("Docs/letters"))]
        );
        // As if `big` were that same folder under another name.
        let mark = &mut |_: &Path| {
            Ok(Marked {
                not_mapped: vec![identity_of(&dir.path().join("Docs/big"))],
                ..Marked::default()
            })
        };
        let walk = walk_with(
            dir.path(),
            &settings,
            Global::none(),
            &mut open_ignore_file,
            mark,
        )
        .unwrap();
        assert!(
            !paths(&walk)
                .iter()
                .any(|path| path.starts_with("Docs/big/"))
        );
        assert!(!paths(&walk).contains(&"Docs/big".to_owned()));
        // With a mark further down it is still the way to it, under its own name.
        put(dir.path(), "Docs/letters/kept/k.md", "text");
        let settings = marks(&["Docs", "Docs/letters/kept"], &["Docs/letters"]);
        let walk = try_map(dir.path(), &settings).unwrap();
        assert!(paths(&walk).contains(&"Docs/letters/kept/k.md".to_owned()));
        assert!(!paths(&walk).contains(&"Docs/letters/b.md".to_owned()));
    }

    #[test]
    fn a_git_ignore_file_in_a_folder_without_a_mark_is_not_named() {
        let dir = a_home();
        let rules = parse_rules(b"[z-a]\n", Dialect::Git, &[]).unwrap();
        let global = Global {
            matcher: rules.matcher,
            place: dir.path().canonicalize().unwrap().join("Other/c.md"),
            left_out: rules.left_out,
            includes: Vec::new(),
        };
        let walk = walk_from(dir.path(), &marks(&["Docs"], &[]), global).unwrap();
        assert!(!walk.notices.is_empty());
        for notice in &walk.notices {
            assert!(!notice.place.contains("Other"), "{}", notice.place);
        }
    }

    #[test]
    fn a_file_without_mapped_gives_the_walk_of_before() {
        let dir = a_home();
        let file = tempfile::tempdir().unwrap();
        put(file.path(), "map.yaml", "private: []\n");
        let path = file.path().join("map.yaml");
        let settings = super::super::settings::load_settings(Some(&path)).unwrap();
        assert_eq!(settings.mapped, None);
        let walk = try_map(dir.path(), &settings).unwrap();
        assert_eq!(walk.entries, map(dir.path()).entries);
        for path in [
            "top.md",
            "Docs/.cache",
            "Docs/.git",
            ".config",
            "Other/c.md",
        ] {
            assert!(paths(&walk).contains(&path.to_owned()), "{path}");
        }
    }

    /// Renamed, the folder would go on the map under its marked parent. So does one
    /// that is renamed while the walk is under way.
    #[test]
    fn a_folder_of_not_mapped_that_is_gone_stops_the_walk() {
        let dir = a_home();
        let settings = marks(&["Docs"], &["Docs/letters"]);
        let rename = || {
            fs::rename(
                dir.path().join("Docs/letters"),
                dir.path().join("Docs/post"),
            )
        };
        let mut calls = 0;
        let mark = &mut |root: &Path| {
            calls += 1;
            if calls == 2 {
                rename().unwrap();
            }
            settings.check_folders(root)
        };
        let open = &mut open_ignore_file;
        let walked = walk_with(dir.path(), &settings, Global::none(), open, mark);
        let error = format!("{:#}", walked.unwrap_err());
        assert!(error.contains("entry 1 of not_mapped"), "{error}");
        let error = refusal(dir.path(), &settings);
        assert!(error.contains("entry 1 of not_mapped"), "{error}");
        assert!(!error.contains("letters"), "{error}");
    }

    /// Marking more below a disk must not close it: the way to the mark is open, and a
    /// disk takes no mark from above.
    #[test]
    fn a_disk_on_the_way_to_a_mark_shows_only_the_way() {
        let dir = tempfile::tempdir().unwrap();
        for file in [
            "a/disk/sub/x.md",
            "a/disk/file.md",
            "a/disk/other/y.md",
            "a/z.md",
        ] {
            put(dir.path(), file, "text");
        }
        let settings = marks(&["a", "a/disk/sub"], &[]);
        // As the settings' check gives it where `a/disk` starts another disk.
        let mark = &mut |_: &Path| {
            Ok(Marked {
                apart: vec!["a/disk".into()],
                ..Marked::default()
            })
        };
        let open = &mut open_ignore_file;
        let walk = walk_with(dir.path(), &settings, Global::none(), open, mark).unwrap();
        assert_eq!(
            paths(&walk),
            ["a", "a/disk", "a/disk/sub", "a/disk/sub/x.md", "a/z.md"]
        );
        let other = marks(&["a", "a/disk/sub"], &[]);
        let other = Settings {
            apart: vec!["a/disk".into()],
            ..other
        };
        assert_eq!(verdict("disk", "a/disk", 2, 1, &other), Verdict::Open);
    }

    /// A folder that cannot be looked into now may still hold the mark.
    #[test]
    fn a_way_through_a_folder_that_cannot_be_read_is_not_dropped() {
        if is_superuser() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "a/b/c/x.md", "text");
        let settings = marks(&["a/b/c"], &[]);
        let _locked = Locked::new(dir.path().join("a/b"));
        let walk = try_map(dir.path(), &settings).unwrap();
        assert_eq!(paths(&walk), ["a", "a/b"]);
        assert_eq!(closed(&walk, "a/b"), Some("unreadable"));
    }

    #[test]
    fn a_mark_above_a_key_folder_does_not_reach_it() {
        let dir = tempfile::tempdir().unwrap();
        for file in [
            ".config/hades/map.yaml",
            ".config/fish/a",
            ".config/Hades2/b",
        ] {
            put(dir.path(), file, "x");
        }
        let walk = try_map(dir.path(), &marks(&[".config"], &[])).unwrap();
        let found = paths(&walk);
        assert!(!found.iter().any(|path| path.starts_with(".config/hades/")));
        assert!(!found.contains(&".config/hades".to_owned()), "{found:?}");
        assert!(found.contains(&".config/fish/a".to_owned()), "{found:?}");
    }

    /// A key folder that is a link is hidden where it really is.
    #[test]
    fn a_key_folder_behind_a_link_does_not_go() {
        let dir = tempfile::tempdir().unwrap();
        let at = |path: &str| dir.path().join(path);
        for file in ["d/ssh/id", "d/config/hades/map.yaml", "d/config/fish/a"] {
            put(dir.path(), file, "x");
        }
        std::os::unix::fs::symlink("d/ssh", at(".ssh")).unwrap();
        std::os::unix::fs::symlink("d/config", at(".config")).unwrap();
        let walk = try_map(dir.path(), &marks(&["d"], &[])).unwrap();
        assert_eq!(
            paths(&walk),
            ["d", "d/config", "d/config/fish", "d/config/fish/a"]
        );
        // The way to a mark does not open it either.
        let walk = try_map(dir.path(), &marks(&["d/ssh/sub", "d/config"], &[])).unwrap();
        assert!(!paths(&walk).iter().any(|path| path.starts_with("d/ssh")));
    }

    #[test]
    fn behind_a_link_claude_gives_only_its_plans_and_memory() {
        let dir = tempfile::tempdir().unwrap();
        for file in [
            "d/claude/settings",
            "d/claude/todos/x",
            "d/claude/plans/p.md",
            "d/claude/projects/n/memory/m.md",
            "d/claude/projects/n/t",
        ] {
            put(dir.path(), file, "x");
        }
        std::os::unix::fs::symlink("d/claude", dir.path().join(".claude")).unwrap();
        let walk = try_map(dir.path(), &marks(&["d"], &[])).unwrap();
        assert_eq!(
            paths(&walk),
            [
                "d",
                "d/claude",
                "d/claude/plans",
                "d/claude/plans/p.md",
                "d/claude/projects",
                "d/claude/projects/n",
                "d/claude/projects/n/memory",
                "d/claude/projects/n/memory/m.md"
            ]
        );
    }

    /// A second name of a key folder, as a bind mount gives it: only the identity
    /// tells it, and it counts also where the folder is the way to a mark.
    #[test]
    fn a_key_folder_under_a_second_name_does_not_go() {
        let dir = tempfile::tempdir().unwrap();
        for file in [
            "d/keys/sub/x",
            "d/claude/todos/t",
            "d/claude/plans/p",
            "d/a",
        ] {
            put(dir.path(), file, "x");
        }
        let of = |path: &str| {
            let meta = fs::metadata(dir.path().join(path)).unwrap();
            identity(&meta)
        };
        let marked = Marked {
            keys: vec![of("d/keys")],
            claude: vec![of("d/claude")],
            ..Marked::default()
        };
        let mark = &mut |_: &Path| Ok(marked.clone());
        let settings = marks(&["d", "d/keys/sub"], &[]);
        let open = &mut open_ignore_file;
        let walk = walk_with(dir.path(), &settings, Global::none(), open, mark).unwrap();
        assert_eq!(
            paths(&walk),
            ["d", "d/a", "d/claude", "d/claude/plans", "d/claude/plans/p"]
        );
    }

    /// A mark that names no folder, below a file, makes the file only the way.
    #[test]
    fn a_file_that_is_only_the_way_is_not_walked() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "a/s.md", "text");
        put(dir.path(), "a/x.md", "text");
        let settings = marks(&["a", "a/s.md/child"], &["a/s.md"]);
        let walk = try_map(dir.path(), &settings).unwrap();
        assert_eq!(paths(&walk), ["a", "a/x.md"]);
    }
}
