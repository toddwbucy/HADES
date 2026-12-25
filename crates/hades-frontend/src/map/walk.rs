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
use std::ffi::OsStr;
use std::fs::{File, Metadata, OpenOptions};
use std::io::{self, ErrorKind};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::Context;
use chrono::{DateTime, SecondsFormat, Utc};
use ignore::Match;
use ignore::gitignore::{Gitignore, GitignoreBuilder};

use super::settings::Settings;
use super::{SKIP_DIRS, read_capped, read_configured};

const HADESIGNORE: &str = ".hadesignore";

/// The longest name the map takes, in bytes.
const MAX_NAME: usize = 255;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Kind {
    Folder {
        /// Why the walk did not look inside. `None` for an open folder.
        closed: Option<&'static str>,
        /// Whether it holds a `.git` entry. False for a closed folder, because
        /// nothing looked.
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
    /// The root is first, and a parent comes before what it holds. The entries
    /// of one folder are in the order of their names' bytes.
    pub entries: Vec<Entry>,
    pub skipped: Skipped,
    /// Lines of git's files and of `.ignore` that did not parse. Git leaves
    /// such a line out, and so does the walk. The user is told before anything
    /// is sent, because the line can have been meant to hide something.
    pub rules_left_out: u64,
}

/// Walks the folder tree at `root`.
///
/// A folder that cannot be read becomes a closed entry and the walk goes on.
/// A root that cannot be read is an error. So is a settings entry that names
/// no folder, and a global ignore file of git that cannot be read.
pub fn walk(root: &Path, settings: &Settings) -> anyhow::Result<Walk> {
    // The only reads outside the root: the user's git config and global ignore
    // file, found through HOME. No test runs these lines, because no test may
    // read the real HOME. The reviewer reads them instead.
    let (home, xdg) = (env::var_os("HOME"), env::var_os("XDG_CONFIG_HOME"));
    let global = global_rules(home.as_deref(), xdg.as_deref())?;
    walk_with(root, settings, global, &mut open_ignore_file)
}

/// The rules of one ignore file.
struct Rules {
    matcher: Gitignore,
    /// How many of its lines did not parse.
    left_out: u64,
}

impl Rules {
    fn none() -> Self {
        Self {
            matcher: Gitignore::empty(),
            left_out: 0,
        }
    }
}

/// The rules of git's global ignore file, found from the values of `HOME` and
/// `XDG_CONFIG_HOME`.
///
/// The lookup is the one of `ignore` 0.4.25 (`gitignore.rs:570`,
/// `gitconfig_excludes_path`): the file that `$HOME/.gitconfig` names, or else
/// the one that `$XDG_CONFIG_HOME/git/config` names, or else
/// `$XDG_CONFIG_HOME/git/ignore`. The crate leaves out a file that it cannot
/// read without a word. Here that stops the run, because the file decides what
/// leaves the machine. So does a config file that cannot be read: without it
/// nobody knows which ignore file git uses.
///
/// With no `HOME`, the crate asks the system for the home folder. Git does
/// not, and neither does this.
fn global_rules(home: Option<&OsStr>, xdg: Option<&OsStr>) -> anyhow::Result<Rules> {
    let set = |value: Option<&OsStr>| value.filter(|value| !value.is_empty()).map(PathBuf::from);
    let home = set(home);
    let config = set(xdg).or_else(|| home.as_ref().map(|home| home.join(".config")));

    let mut found = None;
    let of_home = home.as_ref().map(|home| home.join(".gitconfig"));
    let of_xdg = config.as_ref().map(|config| config.join("git/config"));
    for path in [of_home, of_xdg].into_iter().flatten() {
        let text = read_configured(&path).context("git's configuration")?;
        found = text.and_then(|text| excludes_file(&text, home.as_deref()));
        if found.is_some() {
            break;
        }
    }
    let Some(path) = found.or_else(|| config.map(|config| config.join("git/ignore"))) else {
        return Ok(Rules::none());
    };
    match read_configured(&path).context("git's global ignore file")? {
        Some(text) => parse_rules(&text)
            .with_context(|| format!("git's global ignore file {}", path.display())),
        None => Ok(Rules::none()),
    }
}

/// The value of `excludesFile` in the text of a git config file.
///
/// It takes the lines that the crate takes (`gitignore.rs:628`,
/// `parse_excludes_file`): the first one with that key in any section, whose
/// value holds no space. A `~` stands for the home folder.
fn excludes_file(text: &[u8], home: Option<&Path>) -> Option<PathBuf> {
    let value = text
        .split(|byte| *byte == b'\n')
        .find_map(excludes_file_value)?;
    let value = std::str::from_utf8(value).ok()?;
    Some(match home {
        Some(home) => value.replace('~', &home.to_string_lossy()).into(),
        None => value.into(),
    })
}

fn excludes_file_value(line: &[u8]) -> Option<&[u8]> {
    const KEY: &[u8] = b"excludesfile";
    let (key, value) = line.trim_ascii().split_at_checked(KEY.len())?;
    if !key.eq_ignore_ascii_case(KEY) {
        return None;
    }
    let value = value.trim_ascii_start().strip_prefix(b"=")?.trim_ascii();
    let value = value.strip_prefix(b"\"").unwrap_or(value);
    let value = value.strip_suffix(b"\"").unwrap_or(value).trim_ascii();
    (!value.is_empty() && !value.iter().any(u8::is_ascii_whitespace)).then_some(value)
}

/// Opens one ignore file. A parameter of the walk, so that a test sees every
/// open.
type Open<'a> = &'a mut dyn FnMut(&Path) -> io::Result<File>;

fn walk_with(
    root: &Path,
    settings: &Settings,
    global: Rules,
    open: Open<'_>,
) -> anyhow::Result<Walk> {
    // The user named the root, so a link there is followed. Nothing below it is.
    let root = root
        .canonicalize()
        .context("the folder to map cannot be read")?;
    let meta = root
        .symlink_metadata()
        .context("the folder to map cannot be read")?;
    anyhow::ensure!(meta.is_dir(), "the folder to map is not a folder");
    settings.check_folders(&root)?;

    let mut walker = Walker {
        root_dev: meta.dev(),
        root,
        settings,
        global: global.matcher,
        open,
        rules_left_out: global.left_out,
    };
    let mut entries: Vec<Entry> = Vec::new();
    let mut skipped = Skipped::default();
    // A stack of its own, so a deep tree cannot overflow the call stack.
    let mut stack = vec![Pending {
        entry: new_entry(None, "", &meta, OPEN_FOLDER),
        enter: Some(Folder {
            rel: String::new(),
            rules: None,
            way: false,
        }),
    }];
    while let Some(Pending { mut entry, enter }) = stack.pop() {
        let Some(folder) = enter else {
            entries.push(entry);
            continue;
        };
        match walker.list(&entry, &folder, entries.len()) {
            Ok(listing) => {
                entry.kind = Kind::Folder {
                    closed: None,
                    repo: listing.repo,
                };
                skipped.add(&listing.skipped);
                stack.extend(listing.children.into_iter().rev());
            }
            // Without its root there is no map, and an empty one would tell
            // the backend that everything is gone.
            Err(Stop::Vanished) if entries.is_empty() => {
                anyhow::bail!("the folder to map went away while it was read")
            }
            Err(Stop::Unreadable(error)) if entries.is_empty() => {
                return Err(error.context("the folder to map cannot be read"));
            }
            Err(Stop::Vanished) => {
                skipped.vanished += 1;
                continue;
            }
            Err(Stop::Unreadable(_)) => {
                entry.kind = Kind::Folder {
                    closed: Some("unreadable"),
                    repo: false,
                };
            }
        }
        entries.push(entry);
    }
    Ok(Walk {
        entries,
        skipped,
        rules_left_out: walker.rules_left_out,
    })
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
}

/// What one open folder holds.
struct Listing {
    repo: bool,
    children: Vec<Pending>,
    /// Counted here first, so a folder that fails halfway adds nothing.
    skipped: Skipped,
}

/// Why a folder could not be listed.
enum Stop {
    Vanished,
    Unreadable(anyhow::Error),
}

impl From<io::Error> for Stop {
    fn from(error: io::Error) -> Self {
        Self::Unreadable(error.into())
    }
}

/// The ignore rules one folder adds to those above it.
struct Level {
    above: Option<Rc<Level>>,
    /// Where the part of a path that these rules match starts.
    start: usize,
    /// Whether the folder is a repository. Git's rules from above end here.
    repo: bool,
    hadesignore: Gitignore,
    ignore: Gitignore,
    gitignore: Gitignore,
    exclude: Gitignore,
}

struct Walker<'a> {
    root: PathBuf,
    root_dev: u64,
    settings: &'a Settings,
    global: Gitignore,
    open: Open<'a>,
    rules_left_out: u64,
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
        let (rules, repo) = self.rules_of(&path, folder)?;

        // All names first, so the handle is closed before the walk goes on.
        let mut names = std::fs::read_dir(&path)?
            .map(|item| item.map(|item| item.file_name()))
            .collect::<io::Result<Vec<_>>>()?;
        names.sort_unstable();

        let mut skipped = Skipped::default();
        let mut children = Vec::new();
        for name in &names {
            let name = name.to_str();
            if folder.way && !name.is_some_and(|name| self.on_the_way(&join(&folder.rel, name))) {
                continue;
            }
            let Some(name) = name else {
                skipped.not_utf8 += 1;
                continue;
            };
            let rel = join(&folder.rel, name);
            // Before anything else, so a private folder is not even counted.
            if self.settings.private.contains(&rel) {
                continue;
            }
            let Some(meta) = read_metadata(&path.join(name), &mut skipped) else {
                continue;
            };
            let is_dir = meta.is_dir();
            let ignored = self.ignored(rules.as_deref(), &rel, is_dir);
            if !is_dir && (ignored || folder.way || name.starts_with('.')) {
                continue;
            }
            if !name_fits(name, &mut skipped) {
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
            } else {
                verdict(name, &rel, meta.dev(), self.root_dev, self.settings)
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
                    let way =
                        (folder.way || name.starts_with('.')) && !self.settings.open.contains(&rel);
                    let rules = rules.clone();
                    (OPEN_FOLDER, Some(Folder { rel, rules, way }))
                }
            };
            children.push(Pending {
                entry: new_entry(Some(index), name, &meta, kind),
                enter,
            });
        }
        Ok(Listing {
            repo,
            children,
            skipped,
        })
    }

    /// Whether the settings open this folder or one below it.
    fn on_the_way(&self, rel: &str) -> bool {
        self.settings.open.iter().any(|open| open == rel) || leads_to_open(rel, self.settings)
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
    ) -> Result<(Option<Rc<Level>>, bool), Stop> {
        let hadesignore = self.read_rules(path, HADESIGNORE)?;
        let ignore = self.read_rules(path, ".ignore")?;

        let git = match path.join(".git").symlink_metadata() {
            Ok(meta) => Some(meta),
            Err(error) if error.kind() == ErrorKind::NotFound => None,
            Err(error) => return Err(error.into()),
        };
        // A private `.git` leaves no trace: the folder is not marked as a
        // repository and nothing in it is read. The `.gitignore` beside it
        // still holds, because more would leave the machine without it.
        let git_rel = join(&folder.rel, ".git");
        let private = self.settings.private.contains(&git_rel);

        let mut gitignore = Gitignore::empty();
        let mut exclude = Gitignore::empty();
        if git.is_some() || in_repo(folder.rules.as_deref()) {
            gitignore = self.read_rules(path, ".gitignore")?;
        }
        // A worktree's `.git` is a file that points at another folder, which
        // can be outside the root. It is neither opened nor followed.
        if !private && git.as_ref().is_some_and(Metadata::is_dir) {
            match path.join(".git/info").symlink_metadata() {
                Ok(info) if info.is_dir() => {
                    exclude = self.read_rules(path, ".git/info/exclude")?;
                }
                Ok(_) => {
                    let error = anyhow::anyhow!(".git/info is not a folder");
                    return Err(Stop::Unreadable(error));
                }
                Err(error) if error.kind() == ErrorKind::NotFound => {}
                Err(error) => return Err(error.into()),
            }
        }

        let repo = git.is_some();
        let files = [&hadesignore, &ignore, &gitignore, &exclude];
        let rules = if repo || files.iter().any(|rules| !rules.is_empty()) {
            Some(Rc::new(Level {
                above: folder.rules.clone(),
                start: join(&folder.rel, "").len(),
                repo,
                hadesignore,
                ignore,
                gitignore,
                exclude,
            }))
        } else {
            folder.rules.clone()
        };
        Ok((rules, repo && !private))
    }

    /// The rules of one ignore file, empty when there is none.
    fn read_rules(&mut self, folder: &Path, name: &str) -> Result<Gitignore, Stop> {
        let unreadable = |error: anyhow::Error| Stop::Unreadable(error.context(name.to_owned()));
        let file = match (self.open)(&folder.join(name)) {
            Ok(file) => file,
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(Gitignore::empty()),
            Err(error) => return Err(unreadable(error.into())),
        };
        let bytes = read_capped(file).map_err(unreadable)?;
        let rules = parse_rules(&bytes).map_err(unreadable)?;
        // This file is there only to keep names in. A line of it that means
        // nothing is a doubt about what leaves, so the folder is closed.
        if name == HADESIGNORE && rules.left_out > 0 {
            let error = anyhow::anyhow!("a line does not parse");
            return Err(unreadable(error));
        }
        self.rules_left_out += rules.left_out;
        Ok(rules.matcher)
    }

    /// Whether an ignore rule matches. The order is the one of `ignore`
    /// 0.4.25, `matched_ignore` (`dir.rs:430`): the first kind of file that
    /// decides, and in each kind the deepest folder that decides.
    fn ignored(&self, rules: Option<&Level>, rel: &str, is_dir: bool) -> bool {
        let mut decided = [None; 4];
        // Where the path below the nearest repository starts, once it is found.
        let mut repo = None;
        let mut next = rules;
        while let Some(level) = next {
            let below = &rel[level.start..];
            let [hadesignore, ignore, gitignore, exclude] = &mut decided;
            *hadesignore = hadesignore.or_else(|| decide(&level.hadesignore, below, is_dir));
            *ignore = ignore.or_else(|| decide(&level.ignore, below, is_dir));
            if repo.is_none() {
                *gitignore = gitignore.or_else(|| decide(&level.gitignore, below, is_dir));
                *exclude = exclude.or_else(|| decide(&level.exclude, below, is_dir));
            }
            if level.repo && repo.is_none() {
                repo = Some(level.start);
            }
            next = level.above.as_deref();
        }
        decided
            .into_iter()
            .flatten()
            .next()
            // The global file is git's, so it counts only in a repository, and
            // from the top of it. The crate matches it from the working
            // directory (`dir.rs:541`), where an anchored rule hides nothing.
            .or_else(|| decide(&self.global, &rel[repo?..], is_dir))
            .unwrap_or(false)
    }
}

/// Whether a repository holds the folder with these rules.
fn in_repo(rules: Option<&Level>) -> bool {
    std::iter::successors(rules, |level| level.above.as_deref()).any(|level| level.repo)
}

/// The rules in the text of one ignore file. A line that does not parse is
/// counted, and the others stand.
///
/// The crate gets the lines and not the path. It would open the path a second
/// time, follow a link there, and wait on a pipe.
fn parse_rules(bytes: &[u8]) -> anyhow::Result<Rules> {
    // Paths are matched below the folder, so the matcher needs no root.
    let mut builder = GitignoreBuilder::new("");
    let mut left_out = 0;
    let text = bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(bytes);
    for line in text.split(|byte| *byte == b'\n') {
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        let parsed =
            std::str::from_utf8(line).is_ok_and(|line| builder.add_line(None, line).is_ok());
        if !parsed {
            left_out += 1;
        }
    }
    Ok(Rules {
        matcher: builder.build()?,
        left_out,
    })
}

/// What one set of rules says: ignore, let back in, or nothing.
fn decide(rules: &Gitignore, path: impl AsRef<Path>, is_dir: bool) -> Option<bool> {
    match rules.matched(path, is_dir) {
        Match::None => None,
        Match::Ignore(_) => Some(true),
        Match::Whitelist(_) => Some(false),
    }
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
/// This narrows the time in which it could be swapped for a link. It does not
/// close it: the standard library cannot list a folder without following a
/// link that took its place.
fn recheck(path: &Path, dev: u64, ino: u64) -> Result<(), Stop> {
    match path.symlink_metadata() {
        Ok(meta) if meta.is_dir() && meta.dev() == dev && meta.ino() == ino => Ok(()),
        Ok(_) => Err(Stop::Vanished),
        Err(error) if matches!(error.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory) => {
            Err(Stop::Vanished)
        }
        Err(error) => Err(error.into()),
    }
}

/// The metadata of an entry itself, never of a link's target.
///
/// An entry that is gone is counted. So is one whose metadata cannot be read
/// for another reason: without a device and inode there is no entry to make.
fn read_metadata(path: &Path, skipped: &mut Skipped) -> Option<Metadata> {
    let meta = path.symlink_metadata().ok();
    if meta.is_none() {
        skipped.vanished += 1;
    }
    meta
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

fn join(rel: &str, name: &str) -> String {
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
pub(crate) fn verdict(
    name: &str,
    rel: &str,
    dev: u64,
    root_dev: u64,
    settings: &Settings,
) -> Verdict {
    let named = |list: &[String]| list.iter().any(|path| path == rel);
    if named(&settings.private) {
        Verdict::Private
    } else if named(&settings.closed) {
        Verdict::Closed("settings")
    } else if SKIP_DIRS.contains(&name) {
        Verdict::Closed("skip_dir")
    } else if dev != root_dev {
        Verdict::Closed("other_filesystem")
    } else if name.starts_with('.') && !named(&settings.open) && !leads_to_open(rel, settings) {
        Verdict::Closed("hidden")
    } else {
        Verdict::Open
    }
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
    use super::super::testing::{Locked, in_time, is_superuser, make_pipe};
    use super::*;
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
        walk_with(root, settings, Rules::none(), &mut open_ignore_file)
    }

    /// The walk with `text` as git's global ignore file.
    fn map_with_global(root: &Path, text: &str) -> Walk {
        let global = parse_rules(text.as_bytes()).unwrap();
        walk_with(root, &Settings::default(), global, &mut open_ignore_file).unwrap()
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
        let walk = walk_with(root, settings, Rules::none(), &mut |path| {
            let file = open_ignore_file(path)?;
            opened.push(path.to_path_buf());
            Ok(file)
        })
        .unwrap();
        let root = root.canonicalize().unwrap();
        let mut opened: Vec<String> = opened
            .iter()
            .map(|path| path.strip_prefix(&root).expect("a path above the root"))
            .map(|path| path.to_str().unwrap().to_owned())
            .collect();
        opened.sort_unstable();
        (walk, opened)
    }

    fn put(root: &Path, rel: &str, text: &str) {
        let path = root.join(rel);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, text).unwrap();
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
            fs::create_dir_all(root.join(folder).join(".git")).unwrap();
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

    /// The order of `ignore` 0.4.25, `dir.rs`, `matched_ignore`.
    #[test]
    fn the_kinds_of_ignore_file_have_one_order() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        // Each file lets back in what the next one in the order ignores.
        put(root, ".hadesignore", "!1\n");
        put(root, ".ignore", "1\n!2\n");
        put(root, ".gitignore", "2\n!3\n");
        put(root, ".git/info/exclude", "3\n!4\n5\n");
        for name in ["1", "2", "3", "4", "5", "6"] {
            put(root, name, "");
        }
        let walk = map_with_global(root, "4\n6\n");
        assert_eq!(paths(&walk), [".git", "1", "2", "3", "4"]);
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
        fs::create_dir_all(root.join("repo/.git")).unwrap();
        fs::create_dir_all(root.join("repo/nested/.git")).unwrap();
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

    /// Whether git's global rules, looked up from these two folders, ignore a
    /// file named `x.tmp`.
    fn global_ignores(home: Option<&Path>, xdg: Option<&Path>) -> anyhow::Result<bool> {
        let rules = global_rules(home.map(Path::as_os_str), xdg.map(Path::as_os_str))?;
        Ok(decide(&rules.matcher, "x.tmp", false) == Some(true))
    }

    #[test]
    fn the_global_file_is_the_one_git_config_names() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path().join("home");
        put(&home, "mine", "*.tmp\n");
        let mine = home.join("mine");
        for config in [
            "[core]\n\texcludesFile = ~/mine\n".to_owned(),
            "[user]\nname = x\n[core]\nEXCLUDESFILE=\"~/mine\"\r\n".to_owned(),
            format!("[core]\n  excludesfile = {}  \n", mine.display()),
        ] {
            put(&home, ".gitconfig", &config);
            assert!(global_ignores(Some(&home), None).unwrap(), "{config}");
        }
        // The file in the home folder decides before the other one is read.
        let xdg = dir.path().join("xdg");
        put(&xdg, "git/config", "excludesfile = /nowhere/at/all\n");
        assert!(global_ignores(Some(&home), Some(&xdg)).unwrap());
        fs::remove_file(home.join(".gitconfig")).unwrap();
        assert!(!global_ignores(Some(&home), Some(&xdg)).unwrap());
        put(&home, ".config/git/config", "excludesfile = ~/mine\n");
        assert!(global_ignores(Some(&home), None).unwrap());
    }

    #[test]
    fn the_global_file_has_a_default_place() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path().join("home");
        let xdg = dir.path().join("xdg");
        put(&home, ".gitconfig", "[user]\n\tname = x\n");
        put(&home, ".config/git/ignore", "*.tmp\n");
        put(&xdg, "git/ignore", "*.bak\n");
        assert!(global_ignores(Some(&home), None).unwrap());
        assert!(global_ignores(Some(&home), Some(Path::new(""))).unwrap());
        assert!(!global_ignores(Some(&home), Some(&xdg)).unwrap());
    }

    #[test]
    fn no_global_file_gives_no_rules() {
        let dir = tempfile::tempdir().unwrap();
        assert!(!global_ignores(Some(dir.path()), None).unwrap());
        assert!(!global_ignores(None, None).unwrap());
        put(dir.path(), ".gitconfig", "excludesfile = ~/missing\n");
        assert!(!global_ignores(Some(dir.path()), None).unwrap());
    }

    #[test]
    fn a_global_file_that_cannot_be_read_stops_the_run() {
        for name in [".gitconfig", ".config/git/config", ".config/git/ignore"] {
            let dir = tempfile::tempdir().unwrap();
            let home = dir.path();
            let path = home.join(name);
            let check = |why: &str| {
                let error = global_ignores(Some(home), None).expect_err(why);
                let error = format!("{error:#}");
                assert!(error.contains(path.to_str().unwrap()), "{error}");
            };
            fs::create_dir_all(&path).unwrap();
            check("a folder");
            fs::remove_dir(&path).unwrap();

            let file = fs::File::create(&path).unwrap();
            // Sparse: the length counts and no block is written.
            file.set_len(MAX_READ + 1).unwrap();
            check("over the limit");
            file.set_len(0).unwrap();
            assert!(!global_ignores(Some(home), None).unwrap());

            if !is_superuser() {
                let _locked = Locked::new(path.clone());
                check("mode 000");
            }
        }
    }

    #[test]
    fn a_line_that_does_not_parse_leaves_the_other_rules_standing() {
        let dir = tempfile::tempdir().unwrap();
        fs::create_dir(dir.path().join(".git")).unwrap();
        // A byte order mark, a line that is not UTF-8, a bad glob, and a line
        // that ends as Windows ends it.
        let rules = b"\xef\xbb\xbfone\n\xff\xfe\na{b\ntwo\r\n";
        fs::write(dir.path().join(".gitignore"), rules).unwrap();
        put(dir.path(), ".ignore", "a{b\n");
        for name in ["one", "two", "three"] {
            put(dir.path(), name, "");
        }
        let walk = map_with_global(dir.path(), "a{b\n");
        assert_eq!(paths(&walk), [".git", "three"]);
        assert_eq!(walk.rules_left_out, 4);
    }

    #[test]
    fn one_bad_line_of_a_gitignore_is_counted_once() {
        let dir = tempfile::tempdir().unwrap();
        fs::create_dir_all(dir.path().join("proj/.git")).unwrap();
        put(dir.path(), "proj/.gitignore", "a{b\n*.o\n");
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
                let place = format!("entry 2 of {list} ('{entry}')");
                assert!(error.contains(&place) && error.contains(why), "{error}");
            }
        }
        // The message shows the entry as the file must write it.
        let error = refusal(root, &on("private", "[old]"));
        assert!(error.contains(r"'\[old\]'"), "{error}");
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
    fn the_reasons_to_close_a_folder_have_one_order() {
        let all = list(&[".x", "dist"]);
        let mut settings = Settings {
            open: all.clone(),
            closed: all.clone(),
            private: all,
        };
        let of = |name, dev, settings: &Settings| verdict(name, name, dev, 1, settings);
        assert_eq!(of("dist", 2, &settings), Verdict::Private);
        settings.private.clear();
        assert_eq!(of("dist", 2, &settings), Verdict::Closed("settings"));
        settings.closed.clear();
        assert_eq!(of("dist", 2, &settings), Verdict::Closed("skip_dir"));
        assert_eq!(of(".x", 2, &settings), Verdict::Closed("other_filesystem"));
        assert_eq!(of(".x", 1, &settings), Verdict::Open);
        settings.open.clear();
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

    #[test]
    fn a_file_that_vanished_is_counted_and_skipped() {
        let dir = tempfile::tempdir().unwrap();
        let mut skipped = Skipped::default();
        assert!(read_metadata(&dir.path().join("gone"), &mut skipped).is_none());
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

    #[test]
    fn a_private_git_folder_leaves_no_trace_and_the_rules_beside_it_hold() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "proj/.git/info/exclude", "*.x\n");
        put(dir.path(), "proj/.gitignore", "*.o\n");
        put(dir.path(), "proj/a.o", "");
        put(dir.path(), "proj/a.x", "");
        let settings = Settings {
            private: list(&["proj/.git"]),
            ..Settings::default()
        };
        let (walk, opened) = map_and_opened(dir.path(), &settings);
        assert_eq!(paths(&walk), ["proj", "proj/a.x"]);
        assert!(!is_repo(&walk, "proj"));
        assert_eq!(opened, ["proj/.gitignore"]);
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
}
