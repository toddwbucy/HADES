//! The user's settings for the map (g13 step 1). They stay on the machine,
//! because they decide what leaves it.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::fs::Metadata;
use std::io::{self, ErrorKind};
use std::os::unix::fs::MetadataExt;
use std::path::Path;

use anyhow::Context;
use serde::Deserialize;

use super::read_configured;
use super::walk::stamp;
use crate::mcp_client::{check_not_writable, check_owner, effective_user};

/// Folders by their path below the home folder, with `/` between the parts.
///
/// `private` wins over `closed`, and `closed` wins over `open`. All three win over
/// `mapped` and `not_mapped` ([`Settings::place`]).
///
/// In the file an entry is a literal path, not a pattern, and nothing in it is
/// expanded:
/// - A name that holds one of `* ? [ ] { }` is written with a backslash before
///   that character, as in `\[old\]`. So is a `$` at the start, and a first
///   part that is only `~`. A backslash itself is written as `\\`.
/// - The same characters without the backslash stop the run, so `~/Secret`,
///   `$HOME/Secret` and `Secret*` do. A backslash before any other character
///   does too.
/// - Each entry of `private` and `closed` must name a folder that is there, by
///   its real path and in the exact letters it has on disk. If not, the run
///   stops. An entry for a folder that was deleted must be taken out. The one
///   exception is a `private` folder that this user may not look at, such as
///   another user's mount: it is known by its name alone.
/// - An entry of `mapped` that names no folder stops nothing: it maps nothing. The
///   folder screen writes them, and a folder can be deleted or renamed since.
///   `not_mapped` stands only beside `mapped`.
/// - An entry of `not_mapped` below a folder of `mapped` that is there must name
///   something that is there, and not a link. If not, the run stops, as for
///   `private`: a renamed or moved folder would go on the map under a marked
///   parent. Any entry of `mapped` above it counts. One that names a file keeps
///   that file here.
/// - With `mapped`, no mark reaches a folder that holds keys ([`holds_keys`]).
/// - A `.git` folder is not taken in `private` or `closed`, and neither is its
///   `info`. The folder that holds the `.git` is.
/// - A comment stands on a line of its own, or after a value in quotes. A name
///   with a space and `#` in it is written in quotes. So is one that begins with
///   `!` or `&`, which YAML reads as a mark and not as a part of the name.
///
/// The fields hold the paths with those backslashes taken out.
#[derive(Debug, Default, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Settings {
    /// Hidden folders, and folders on another file system, to map all the same.
    pub open: Vec<String>,
    /// Folders to record as closed, with nothing from inside.
    pub closed: Vec<String>,
    /// Folders that leave no trace, not even their name.
    pub private: Vec<String>,
    /// With this list the map is "only what is named" (g13, the folder screen): each
    /// of these folders goes on it with all that is inside, and the rest stays out.
    /// `None` is the map of all but the lists above.
    pub mapped: Option<Vec<String>>,
    /// Folders inside a mapped one that leave no trace on the map. It does not touch
    /// the reader of conversations, which `private` does.
    pub not_mapped: Vec<String>,
    /// Files that hold secrets, one on each line (g16). Their values are taken out of
    /// a conversation before it is sent. The map does not use them.
    ///
    /// Such an entry may also begin with `~/` or `/`: it names a file to read and
    /// hides no folder, and one that is not there stops the run.
    pub secrets: Vec<String>,
    /// The folder of Claude Code's sessions, when it is not `.claude/projects`. It is
    /// written as an entry of `secrets` is.
    pub conversations: Option<String>,
    /// Not of the file: the places that [`Marked::apart`] found, once a caller has put
    /// them here.
    #[serde(skip)]
    pub(crate) apart: Vec<String>,
    /// Not of the file: [`Marked::keys`] and [`Marked::claude`], for
    /// [`Settings::key_place`].
    #[serde(skip)]
    pub(crate) keys: Vec<Identity>,
    #[serde(skip)]
    pub(crate) claude: Vec<Identity>,
}

/// Reads the settings file, or gives the empty settings when none is named.
///
/// Every doubt is an error, so the run stops before anything is sent: a file
/// read wrongly could send the name of a folder that the user marked private.
///
/// An error names an entry by its number alone: a timer's screen is a log, and a
/// private name goes in none. An entry of another list can lie in a private
/// folder.
///
/// A file that lists nothing is refused, and so is a list without a value. It can
/// have been cut short, and the run would send every name.
pub fn load_settings(path: Option<&Path>) -> anyhow::Result<Settings> {
    let Some(path) = path else {
        return Ok(Settings::default());
    };
    let at = path.display();
    // Whoever can write the file decides what is private.
    let user = effective_user();
    let check = |meta: &Metadata| {
        check_owner(path, meta.uid(), user)?;
        check_not_writable(path, meta, 0o644)
    };
    let bytes = read_configured(path, check)
        .context("the settings file")?
        .with_context(|| format!("the settings file {at} is missing"))?;
    let text = String::from_utf8(bytes)
        .ok()
        .with_context(|| format!("the settings file {at} is not UTF-8 text"))?;
    parse_settings(&text, path)
}

/// [`load_settings`] of a text that is not in a file yet. `path` is the file that
/// it is, or will be, for the messages.
pub(crate) fn parse_settings(text: &str, path: &Path) -> anyhow::Result<Settings> {
    let at = path.display();
    match doubtful_line(text) {
        Some((line, Doubt::Comment)) => anyhow::bail!(
            "the settings file {at}: line {line} holds a space and # after a value. A \
             comment goes on a line of its own, and a name with ' #' in it is written \
             in quotes"
        ),
        Some((line, Doubt::Mark(mark))) => anyhow::bail!(
            "the settings file {at}: line {line} has a {mark} where a value begins, and \
             YAML would take the word behind it off the name. A name that begins with \
             {mark} is written in quotes{}",
            if mark == '*' {
                ", with a backslash before it"
            } else {
                ""
            }
        ),
        Some((line, Doubt::GoesOn)) => anyhow::bail!(
            "the settings file {at}: line {line} goes on from the line before it. Each \
             folder stands on one line"
        ),
        None => {}
    }
    // First what the three lists below would not tell. A text of another shape is
    // refused by them. An `Option`, because a file with only comments is a `null`.
    if let Ok(lists) = serde_yaml::from_str::<Option<BTreeMap<String, serde_yaml::Value>>>(text) {
        let lists = lists.unwrap_or_default();
        anyhow::ensure!(
            !lists.is_empty(),
            "the settings file {at} lists nothing. If no folder is private, write private: [] \
             in it"
        );
        // Another word is not repeated. It can be a private name in the wrong place.
        anyhow::ensure!(
            !lists.contains_key("not_mapped") || lists.contains_key("mapped"),
            "the settings file {at}: not_mapped stands without mapped. It names folders inside \
             mapped ones"
        );
        if let Some(list) = [
            "open",
            "closed",
            "private",
            "secrets",
            "mapped",
            "not_mapped",
        ]
        .into_iter()
        .find(|list| lists.get(*list).is_some_and(serde_yaml::Value::is_null))
        {
            anyhow::bail!(
                "the settings file {at}: the list {list} has no value. Write its folders below it, \
                 or [] behind it for none"
            );
        }
        anyhow::ensure!(
            !lists
                .get("conversations")
                .is_some_and(serde_yaml::Value::is_null),
            "the settings file {at}: conversations has no value. It names one folder"
        );
    }
    let mut settings = match serde_yaml::from_str::<Settings>(text) {
        Ok(settings) => settings,
        Err(error) => {
            let line = error.location().map_or(String::new(), |place| {
                format!(" near line {}", place.line())
            });
            anyhow::bail!(
                "the settings file {at} does not parse{line}: it holds the lists \
                 open, closed, private, secrets, mapped and not_mapped, the folder \
                 conversations, and nothing else"
            );
        }
    };
    // The loop below wants a list for each. An absent `mapped` stays absent.
    let only_marked = settings.mapped.is_some();
    for (list, entries) in [
        ("open", &mut settings.open),
        ("closed", &mut settings.closed),
        ("private", &mut settings.private),
        ("mapped", settings.mapped.get_or_insert_default()),
        ("not_mapped", &mut settings.not_mapped),
    ] {
        for (index, entry) in entries.iter_mut().enumerate() {
            *entry = literal_path(entry).with_context(|| {
                let number = index + 1;
                format!("the settings file {at}: entry {number} of {list}")
            })?;
        }
    }
    if !only_marked {
        settings.mapped = None;
    }
    for (index, entry) in settings.secrets.iter_mut().enumerate() {
        let number = index + 1;
        *entry = literal_place(entry)
            .with_context(|| format!("the settings file {at}: entry {number} of secrets"))?;
    }
    if let Some(folder) = &mut settings.conversations {
        *folder = literal_place(folder)
            .with_context(|| format!("the settings file {at}: the folder conversations"))?;
    }
    Ok(settings)
}

/// [`literal_path`], which may also start at `/` or with `~/`. Joined to the home
/// folder, the result is the place.
fn literal_place(entry: &str) -> anyhow::Result<String> {
    match entry.strip_prefix('/') {
        Some(rest) => Ok(format!("/{}", literal_path(rest)?)),
        None => literal_path(entry.strip_prefix("~/").unwrap_or(entry)),
    }
}

/// The path that one entry names, with its backslashes taken out.
///
/// What a shell or a pattern would expand is refused. Taken as it stands, it
/// would match no folder, and the folder the user meant would be sent.
fn literal_path(entry: &str) -> anyhow::Result<String> {
    let entry = entry.strip_suffix('/').unwrap_or(entry);
    anyhow::ensure!(
        entry != "~" && !entry.starts_with("~/") && !entry.starts_with('$'),
        "a path starts below the home folder, as in Documents/letters. A name that \
         begins with ~ or $ is written with a backslash before it"
    );
    let mut path = String::new();
    let mut characters = entry.chars();
    while let Some(character) = characters.next() {
        if character == '\\' {
            let escaped = characters
                .next()
                .filter(|next| matches!(next, '\\' | '~' | '$') || PATTERN.contains(next));
            path.push(escaped.context(
                "a backslash stands only before one of \\ ~ $ * ? [ ] { }. A backslash \
                 in a name is written as two",
            )?);
            continue;
        }
        anyhow::ensure!(
            !PATTERN.contains(&character),
            "the lists hold no patterns. In a name, {character} is written with a \
             backslash before it"
        );
        path.push(character);
    }
    anyhow::ensure!(
        path.split('/').all(|part| !matches!(part, "" | "." | "..")),
        "it is not a path below the home folder, such as Documents/letters"
    );
    Ok(path)
}

/// Characters that patterns use.
const PATTERN: &[char] = &['*', '?', '[', ']', '{', '}'];

/// The folders that hold keys. With `mapped` none of them goes on the map, whatever
/// the lists say.
pub(crate) const KEY_FOLDERS: &[&str] = &[
    ".ssh",
    ".gnupg",
    ".aws",
    ".kube",
    ".password-store",
    ".local/share/keyrings",
    ".mozilla",
    ".config/hades",
    ".claude",
];

/// Whether the place is one of [`KEY_FOLDERS`] or inside one, by its names, at
/// whatever depth. Letter case is ignored, because some file systems ignore it.
/// The plans of `.claude` and the memory of a project are no such place.
pub(crate) fn holds_keys(place: &str) -> bool {
    let named: Vec<&str> = place.split('/').collect();
    let names: Vec<String> = named.iter().map(|name| name.to_ascii_lowercase()).collect();
    (0..names.len()).any(|at| {
        let rest = &names[at..];
        KEY_FOLDERS.iter().any(|folder| {
            let parts: Vec<&str> = folder.split('/').collect();
            if rest.len() < parts.len() || rest.iter().zip(&parts).any(|(a, b)| a != b) {
                return false;
            }
            // The exceptions are these very names, as a walk knows them by identity.
            *folder != ".claude" || claude_place(&named[at + parts.len()..]) != Place::On
        })
    })
}

/// What may go in of the place `below` a `.claude` folder, given by its names: the
/// plans and the memory of a project, and no more than the names on the way to a
/// memory. The one rule for the walk, the comparison, the gate and choose.
pub(crate) fn claude_place<S: AsRef<str>>(below: &[S]) -> Place {
    let names: Vec<&str> = below.iter().map(AsRef::as_ref).collect();
    match names[..] {
        ["plans", ..] | ["projects", _, "memory", ..] => Place::On,
        [] | ["projects"] | ["projects", _] => Place::Way,
        _ => Place::Off,
    }
}

/// The identities of the [`KEY_FOLDERS`] of `root`, with the folder's name in the
/// list: of each the folder at its place, and the one that its links lead to.
///
/// Only "not there" and "not a folder" say that there is none. A link that leads
/// nowhere is not there.
pub(crate) fn key_identities(root: &Path) -> anyhow::Result<Vec<(Identity, &'static str)>> {
    let mut found = Vec::new();
    for (folder, number) in KEY_FOLDERS.iter().zip(1..) {
        let refused =
            || format!("number {number} of the folders that hold keys cannot be looked at");
        if let Some((identity, _)) = folder_if_there(root, folder).with_context(refused)? {
            found.push((identity, *folder));
        }
        match std::fs::metadata(root.join(folder)) {
            Ok(meta) if meta.is_dir() => found.push((identity(&meta), *folder)),
            Ok(_) => {}
            Err(error)
                if matches!(error.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory) => {}
            Err(error) => return Err(error).with_context(refused),
        }
    }
    Ok(found)
}

/// Where a way down stands as to the key folders, known by identity.
#[derive(Debug, Default, Clone)]
pub(crate) struct KeyWay(
    /// The names below a folder with the identity of `.claude`.
    Option<Vec<String>>,
);

impl KeyWay {
    /// Goes into the folder `name`, and says what of it may go: all, only its name
    /// as on a way, or nothing.
    pub(crate) fn enter(
        &self,
        keys: &[Identity],
        claude: &[Identity],
        identity: Option<Identity>,
        name: &str,
    ) -> (Self, Place) {
        if identity.is_some_and(|identity| keys.contains(&identity)) {
            return (Self::default(), Place::Off);
        }
        if identity.is_some_and(|identity| claude.contains(&identity)) {
            return (Self(Some(Vec::new())), claude_place::<&str>(&[]));
        }
        let Some(mut below) = self.0.clone() else {
            return (Self::default(), Place::On);
        };
        below.push(name.to_owned());
        let place = claude_place(&below);
        (Self(Some(below)), place)
    }
}

/// What the lists `mapped` and `not_mapped` say of a folder. Without `mapped` every
/// folder is on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Place {
    /// It goes on the map, with its files.
    On,
    /// It has no mark and a folder below it has one: only the way down goes.
    Way,
    /// Not even its name goes.
    Off,
}

impl Settings {
    /// What the lists `mapped` and `not_mapped` say of the place `rel` below the home
    /// folder, which is `""` for that folder itself.
    ///
    /// The nearest folder at or above it that one of the two lists names decides, and
    /// with none it is off. A hidden folder takes no mark from above, and neither does
    /// one of [`Settings::disks_on_the_way`]. In both lists, a folder is off.
    pub(crate) fn place(&self, rel: &str) -> Place {
        let Some(mapped) = &self.mapped else {
            return Place::On;
        };
        let names = |list: &[String], path: &str| list.iter().any(|entry| entry == path);
        let mut on = false;
        let mut end = 0;
        for name in rel.split('/').filter(|name| !name.is_empty()) {
            end += usize::from(end > 0) + name.len();
            let path = &rel[..end];
            on &= !name.starts_with('.') && !names(&self.apart, path);
            if names(&self.not_mapped, path) {
                on = false;
            } else if names(mapped, path) {
                on = true;
            }
        }
        // A mark that may be set lies below `.claude`, and the way there is open.
        if on && !holds_keys(rel) {
            Place::On
        } else if self.marks_below(rel).next().is_some() {
            Place::Way
        } else {
            Place::Off
        }
    }

    /// Whether `mapped` names this very folder.
    pub(super) fn names_as_mapped(&self, rel: &str) -> bool {
        let mapped = self.mapped.iter().flatten();
        mapped.into_iter().any(|entry| entry == rel)
    }

    /// The marked folders below `rel` that count: not one in a folder that holds
    /// keys, not one that `not_mapped` names too,
    /// and none at or below a private one, because that would send the names of the
    /// way for a mark that `private` takes back.
    pub(super) fn marks_below<'a>(&'a self, rel: &'a str) -> impl Iterator<Item = &'a str> {
        let below = move |entry: &&String| {
            rel.is_empty()
                || entry
                    .strip_prefix(rel)
                    .is_some_and(|rest| rest.starts_with('/'))
        };
        let counts = |entry: &&String| {
            let private = |folder: &String| {
                let rest = entry.strip_prefix(folder.as_str());
                rest.is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
            };
            !self.not_mapped.contains(*entry)
                && !self.private.iter().any(private)
                && !holds_keys(entry)
        };
        let mapped = self.mapped.iter().flatten();
        mapped.filter(below).filter(counts).map(String::as_str)
    }

    /// Makes sure that each private and closed entry names a real folder below
    /// `root`, which is one a walk can meet, and gives their identities.
    ///
    /// An entry that names none hides nothing: it can be misspelled, or be in
    /// another Unicode form than the name on disk. So the run stops. The cost
    /// is that a folder which was deleted must be taken off its list.
    ///
    /// An open entry is not checked, because one that names nothing opens
    /// nothing.
    ///
    /// A private folder that the system will not show to this user has no
    /// identity here. The walk skips it by its name, before it looks at it.
    ///
    /// An entry of `not_mapped` that names a folder gives its identity, as a private
    /// one does. One in doubt is an error ([`Settings::not_mapped_in_doubt`]).
    pub(crate) fn check_folders(&self, root: &Path) -> anyhow::Result<Marked> {
        let mut marked = self.check_private_and_closed(root)?;
        self.mark_keys(root, &mut marked)?;
        let doubt = self.not_mapped_in_doubt(root);
        let doubt = doubt.context("the settings: an entry of not_mapped cannot be read")?;
        match doubt.first() {
            None => {}
            Some((index, Stale::Gone)) => anyhow::bail!(
                "the settings: entry {} of not_mapped is not there, and a marked folder above it \
                 is. It may have a new name, which would go on the map. Correct the entry, or \
                 take it off the list if the folder is gone",
                index + 1
            ),
            Some((index, Stale::Link)) => anyhow::bail!(
                "the settings: entry {} of not_mapped is a link. The entry must name the real \
                 folder, which would otherwise go on the map",
                index + 1
            ),
        }
        for (index, entry) in self.not_mapped.iter().enumerate() {
            let found = folder_if_there(root, entry).with_context(|| {
                let number = index + 1;
                format!("the settings: entry {number} of not_mapped cannot be read")
            })?;
            if let Some((identity, btime)) = found {
                marked.not_mapped.push(identity);
                marked.born.extend(btime.map(|btime| (identity, btime)));
            }
        }
        Ok(marked)
    }

    /// The entries of `not_mapped`, by their index, that may no longer name the
    /// folder that was meant, which would then go on the map.
    pub(crate) fn not_mapped_in_doubt(&self, root: &Path) -> io::Result<Vec<(usize, Stale)>> {
        let mut doubt = Vec::new();
        for (index, entry) in self.not_mapped.iter().enumerate() {
            // Any mark above: a renamed folder goes on the map through it. With
            // none of them there, there is nothing to hide.
            let mut marked = false;
            for mark in self.mapped.iter().flatten() {
                let rest = entry.strip_prefix(mark.as_str());
                let above = rest.is_some_and(|rest| rest.starts_with('/'));
                marked = marked || (above && folder_if_there(root, mark)?.is_some());
            }
            if marked && let Some(why) = doubt_at(root, entry)? {
                doubt.push((index, why));
            }
        }
        Ok(doubt)
    }

    /// The folders that are a mark, or on the way to one, and where another disk
    /// starts. `starts` says it of the folder at a place, and `None` where there is
    /// no folder.
    ///
    /// Such a folder takes no mark from above. With a mark of its own it is mapped,
    /// and above a mark only the way down goes there. If it stayed closed,
    /// `mapped: [a, a/disk/sub]` would take off what `[a/disk/sub]` maps: marking
    /// more must not remove rows. A folder on another disk with neither is found by
    /// the walk, which leaves no trace of it.
    pub(crate) fn separate_disks(&self, starts: &dyn Fn(&str) -> Option<bool>) -> Vec<String> {
        disks_among(self.marks_below(""), starts)
    }

    /// The settings with what the check of the folders found, which
    /// [`Settings::place`] and [`Settings::key_place`] then ask about.
    pub(crate) fn with_marked<'a>(&'a self, marked: &Marked) -> Cow<'a, Settings> {
        let same =
            self.apart == marked.apart && self.keys == marked.keys && self.claude == marked.claude;
        if same {
            return Cow::Borrowed(self);
        }
        Cow::Owned(Settings {
            apart: marked.apart.clone(),
            keys: marked.keys.clone(),
            claude: marked.claude.clone(),
            ..self.clone()
        })
    }

    /// What the identities of the key folders leave of a way down from the root, by
    /// the names and identities of the folders on it.
    pub(crate) fn key_place<'a>(
        &self,
        way: impl IntoIterator<Item = (&'a str, Option<Identity>)>,
    ) -> Place {
        let mut at = KeyWay::default();
        let mut place = Place::On;
        for (name, identity) in way {
            (at, place) = at.enter(&self.keys, &self.claude, identity, name);
            if place == Place::Off {
                break;
            }
        }
        place
    }

    /// Adds the key folders and `.claude` to what was found, with `mapped`.
    pub(crate) fn mark_keys(&self, root: &Path, marked: &mut Marked) -> anyhow::Result<()> {
        if self.mapped.is_none() {
            return Ok(());
        }
        for (identity, folder) in key_identities(root)? {
            let list = if folder == ".claude" {
                &mut marked.claude
            } else {
                &mut marked.keys
            };
            list.push(identity);
        }
        Ok(())
    }

    /// [`Settings::check_folders`] without the marks of the map and the key folders,
    /// which the reader of conversations does not look at.
    pub(crate) fn check_private_and_closed(&self, root: &Path) -> anyhow::Result<Marked> {
        let mut born = Vec::new();
        let mut identities = |list: &str, entries: &[String]| {
            let mut found = Vec::new();
            for (index, entry) in entries.iter().enumerate() {
                let place = || format!("the settings: entry {} of {list}", index + 1);
                let folder = real_folder(root, entry).with_context(place)?;
                match folder {
                    Folder::Seen(identity, btime) => {
                        found.push(identity);
                        born.extend(btime.map(|btime| (identity, btime)));
                    }
                    Folder::Refused(_) if list == "private" => {}
                    Folder::Refused(error) => {
                        return Err(error)
                            .with_context(|| format!("{} may not be looked at", place()));
                    }
                }
            }
            anyhow::Ok(found)
        };
        let closed = identities("closed", &self.closed)?;
        let private = identities("private", &self.private)?;
        Ok(Marked {
            closed,
            private,
            not_mapped: Vec::new(),
            keys: Vec::new(),
            claude: Vec::new(),
            apart: self.separate_disks(&|rel| starts_a_disk(root, rel)),
            born,
        })
    }
}

/// The device and inode of each folder that the settings name, in the order of
/// the entries. A private folder that may not be looked at is left out.
///
/// A name is not enough to know a folder by. A file system that ignores letter
/// case or Unicode form finds `Secret` under `secret`, and a bind mount shows
/// one folder under two names.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct Marked {
    pub(crate) closed: Vec<Identity>,
    pub(crate) private: Vec<Identity>,
    /// Of the entries of `not_mapped` that name a folder.
    pub(super) not_mapped: Vec<Identity>,
    /// See [`Settings::disks_on_the_way`].
    pub(crate) apart: Vec<String>,
    /// Of the key folders, with `mapped`: nothing of one goes, whatever else says
    /// so. A key folder can have a second name, by a link or a bind mount.
    pub(crate) keys: Vec<Identity>,
    /// Of `.claude`, of which the plans and the memory of a project may go.
    pub(crate) claude: Vec<Identity>,
    /// When these folders were made, where the file system says so. A disk gives the
    /// number of a deleted folder to a new one, and what the map holds of the old one
    /// must not be taken for what the new one hides (g13 step 3).
    pub(super) born: Vec<(Identity, String)>,
}

impl Marked {
    /// The identities of the private folders.
    pub(crate) fn private_identities(self) -> Vec<Identity> {
        self.private
    }
}

impl Marked {
    /// Whether a row with this identity and birth time is of a folder in `list`,
    /// which is one of the two above. In doubt it is.
    pub(super) fn holds(&self, list: &[Identity], of: Identity, btime: Option<&str>) -> bool {
        let another = |born: &str| btime.is_some_and(|btime| btime != born);
        let mut born = self.born.iter().filter(|(identity, _)| *identity == of);
        list.contains(&of) && !born.any(|(_, born)| another(born))
    }
}

/// Whether the folder at `path`, which a folder on the device `above` holds, starts
/// another disk.
pub(crate) fn starts_disk(path: &Path, dev: u64, above: u64) -> bool {
    // A test has one file system, and makes up where a second one starts.
    #[cfg(test)]
    if MADE_UP_DISKS
        .lock()
        .unwrap()
        .iter()
        .any(|disk| disk == path)
    {
        return true;
    }
    let _ = path;
    dev != above
}

#[cfg(test)]
static MADE_UP_DISKS: std::sync::Mutex<Vec<std::path::PathBuf>> = std::sync::Mutex::new(Vec::new());

/// Says that another disk starts at this folder.
#[cfg(test)]
pub(crate) fn made_up_disk(path: &Path) {
    let real = path.canonicalize().unwrap();
    MADE_UP_DISKS.lock().unwrap().push(real);
}

/// [`starts_disk`] for the folder at `rel` below `root`, and `None` where there is
/// no folder that this user can look at.
pub(crate) fn starts_a_disk(root: &Path, rel: &str) -> Option<bool> {
    let ((dev, _), _) = folder_if_there(root, rel).ok().flatten()?;
    let above = match rel.rsplit_once('/') {
        Some((above, _)) => folder_if_there(root, above).ok().flatten()?.0.0,
        None => root.metadata().ok()?.dev(),
    };
    Some(starts_disk(&root.join(rel), dev, above))
}

/// Of `places` and the folders above them, those where another disk starts. The one
/// function that says which folders are separate.
pub(crate) fn disks_among<'a>(
    places: impl Iterator<Item = &'a str>,
    starts: &dyn Fn(&str) -> Option<bool>,
) -> Vec<String> {
    let mut seen: HashMap<&str, Option<bool>> = HashMap::new();
    for place in places {
        let ends = place.match_indices('/').map(|(end, _)| end);
        for end in ends.chain([place.len()]) {
            let at = &place[..end];
            if seen.entry(at).or_insert_with(|| starts(at)).is_none() {
                break;
            }
        }
    }
    let disks = seen.into_iter().filter(|(_, starts)| *starts == Some(true));
    let mut found: Vec<String> = disks.map(|(place, _)| place.to_owned()).collect();
    found.sort();
    found
}

pub(crate) type Identity = (u64, u64);

/// The identity and birth time of the folder at `path` below `root`, reached without
/// a link. `None` when it names no folder that this user can look at.
pub(crate) fn folder_if_there(
    root: &Path,
    path: &str,
) -> io::Result<Option<(Identity, Option<String>)>> {
    let mut at = root.to_path_buf();
    let mut found = None;
    for part in path.split('/') {
        at.push(part);
        let meta = match at.symlink_metadata() {
            Ok(meta) => meta,
            Err(error)
                if matches!(
                    error.kind(),
                    ErrorKind::NotFound | ErrorKind::NotADirectory | ErrorKind::PermissionDenied
                ) =>
            {
                return Ok(None);
            }
            Err(error) => return Err(error),
        };
        if !meta.is_dir() {
            return Ok(None);
        }
        found = Some((identity(&meta), meta.created().ok().map(stamp)));
    }
    Ok(found)
}

/// Whether the folder at `path` below `root` may be there. One that the system
/// will not show to this user may be: the walk reaches the folder that refuses,
/// closes it as unreadable and keeps what is stored below it.
pub(super) fn may_be_there(root: &Path, path: &str) -> io::Result<bool> {
    let mut at = root.to_path_buf();
    for part in path.split('/') {
        at.push(part);
        match at.symlink_metadata() {
            Ok(meta) if !meta.is_dir() => return Ok(false),
            Ok(_) => {}
            Err(error) if error.kind() == ErrorKind::PermissionDenied => return Ok(true),
            Err(error)
                if matches!(error.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory) =>
            {
                return Ok(false);
            }
            Err(error) => return Err(error),
        }
    }
    Ok(true)
}

/// Why an entry of `not_mapped` may not name its folder any more.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Stale {
    Gone,
    /// A folder that was moved, with a link left in its place, is somewhere else
    /// under another name.
    Link,
}

/// What is at `path` below `root`, reached through real folders. A plain file is
/// there. So is what may not be looked at: nothing of it can be sent either.
fn doubt_at(root: &Path, path: &str) -> io::Result<Option<Stale>> {
    let mut at = root.to_path_buf();
    let mut parts = path.split('/').peekable();
    while let Some(part) = parts.next() {
        at.push(part);
        let last = parts.peek().is_none();
        match at.symlink_metadata() {
            Ok(meta) if last && meta.is_symlink() => return Ok(Some(Stale::Link)),
            Ok(meta) if !last && !meta.is_dir() => return Ok(Some(Stale::Gone)),
            Ok(_) => {}
            Err(error)
                if matches!(error.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory) =>
            {
                return Ok(Some(Stale::Gone));
            }
            Err(error) if error.kind() == ErrorKind::PermissionDenied => return Ok(None),
            Err(error) => return Err(error),
        }
    }
    Ok(None)
}

pub(crate) fn identity(meta: &Metadata) -> Identity {
    (meta.dev(), meta.ino())
}

/// Why a `.git` cannot be private or closed. Without it the walk would not
/// read `info/exclude`, and the names that file hides would be sent.
pub(super) const GIT_FOLDER: &str = "a repository's .git folder holds rules that hide other names. \
     List the folder that holds it";

/// What the settings' check finds at the path of an entry.
enum Folder {
    /// With its birth time.
    Seen(Identity, Option<String>),
    /// The system will not show the last part of the path to this user.
    Refused(io::Error),
}

/// Follows `path` from `root`, part by part. No link is taken, because the
/// walk takes none and would meet the folder under its real path.
///
/// An error gives the number of the part and not its name.
fn real_folder(root: &Path, path: &str) -> anyhow::Result<Folder> {
    let above = path.strip_suffix("/info").unwrap_or(path);
    anyhow::ensure!(above.rsplit('/').next() != Some(".git"), GIT_FOLDER);
    let mut at = root.to_path_buf();
    let mut found = None;
    let mut parts = path.split('/').zip(1..).peekable();
    while let Some((part, number)) = parts.next() {
        at.push(part);
        let part = format!("part {number} of its path");
        let meta = match at.symlink_metadata() {
            Ok(meta) => meta,
            Err(error) if error.kind() == ErrorKind::NotFound => anyhow::bail!(
                "{part} is not there. Correct the entry, or take it off the list if \
                 the folder is gone. What a run of `conversations` held back stays held back"
            ),
            Err(error) if error.kind() == ErrorKind::PermissionDenied && parts.peek().is_none() => {
                return Ok(Folder::Refused(error));
            }
            Err(error) => return Err(error).with_context(|| format!("{part} cannot be read")),
        };
        anyhow::ensure!(
            !meta.is_symlink(),
            "{part} is a link. The entry must name the real folder"
        );
        anyhow::ensure!(meta.is_dir(), "{part} is not a folder");
        found = Some((identity(&meta), meta.created().ok().map(stamp)));
    }
    found
        .map(|(identity, btime)| Folder::Seen(identity, btime))
        .context("it names no folder")
}

/// Why YAML would read a line otherwise than the person who wrote it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Doubt {
    /// `- Secret #1` is read as `Secret`.
    Comment,
    /// `- !old Secret` and `- &old Secret` are read as `Secret`. A `*` is
    /// refused with them: it stands for a value from another place.
    Mark(char),
    /// A name without quotes that goes on in this line. A quote mark in it opens
    /// no quote, so it would leave the lines behind it in doubt as well.
    GoesOn,
}

/// The number of the first line that YAML would cut a part off without a word,
/// and why. The wrong folder would be hidden.
///
/// It follows the text one character at a time and knows only this much of
/// YAML: where a value can begin, because a quote mark opens a quote only
/// there (`- Todd's #1` holds none), and where a quote ends. An unusual shape
/// of YAML can be refused for nothing. That costs a changed line, and the
/// other mistake would send a name.
fn doubtful_line(text: &str) -> Option<(usize, Doubt)> {
    let mut line = 1;
    let mut quote = None;
    let mut in_comment = false;
    let mut flow = 0_usize;
    // Of the line so far: a value can begin, the last thing was a quoted value,
    // and the last character was a space.
    let (mut fresh, mut after_quoted, mut spaced) = (true, false, true);
    // Where in its line a character stands, where the last line with something
    // on it began, and whether that line ended in a value without quotes.
    let (mut column, mut began, mut bare) = (0_usize, 0_usize, false);
    let mut first = true;
    let mut characters = text.chars().peekable();
    while let Some(character) = characters.next() {
        line += usize::from(character == '\n');
        if let Some(mark) = quote {
            if mark == '"' && character == '\\' {
                line += usize::from(characters.next() == Some('\n'));
            } else if character == mark && (mark == '"' || characters.next_if_eq(&mark).is_none()) {
                quote = None;
                (after_quoted, spaced) = (true, false);
            }
            continue;
        }
        // The line ends of YAML 1.1.
        if matches!(character, '\n' | '\r' | '\u{85}' | '\u{2028}' | '\u{2029}') {
            in_comment = false;
            (fresh, after_quoted, spaced) = (true, false, true);
            (column, first) = (0, true);
            continue;
        }
        column += 1;
        if in_comment {
            continue;
        }
        if character.is_whitespace() {
            spaced = true;
            continue;
        }
        if character == '#' && spaced {
            // Where a value can still begin, there is none to cut short.
            if !fresh && !after_quoted {
                return Some((line, Doubt::Comment));
            }
            in_comment = true;
            continue;
        }
        if first {
            // In a list of dashes it is the deeper indent that goes on, and in
            // brackets it is everything but the next comma or bracket.
            let goes_on = match flow {
                0 => column > began,
                _ => !matches!(character, ',' | ']' | '}'),
            };
            if bare && goes_on {
                return Some((line, Doubt::GoesOn));
            }
            (began, first) = (column, false);
        }
        bare = false;
        let ends_word = characters.peek().is_none_or(|next| next.is_whitespace());
        match character {
            '\'' | '"' if fresh => {
                quote = Some(character);
                fresh = false;
            }
            '!' | '&' | '*' if fresh => return Some((line, Doubt::Mark(character))),
            '-' | '?' if fresh && ends_word => {}
            // In a flow list a value can follow a quoted key without a space.
            ':' if ends_word || (flow > 0 && after_quoted) => fresh = true,
            '[' | '{' if fresh => flow += 1,
            ',' if flow > 0 => fresh = true,
            ']' | '}' if flow > 0 => {
                flow -= 1;
                fresh = false;
            }
            _ => (fresh, bare) = (false, true),
        }
        (after_quoted, spaced) = (false, false);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::super::MAX_READ;
    use super::super::testing::{Locked, in_time, is_superuser, make_pipe};
    use super::*;

    fn load(text: &str) -> anyhow::Result<Settings> {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("map.yaml");
        std::fs::write(&path, text).unwrap();
        load_settings(Some(&path))
    }

    #[test]
    fn no_settings_file_gives_the_empty_settings() {
        let settings = load_settings(None).unwrap();
        assert!(settings.open.is_empty());
        assert!(settings.closed.is_empty());
        assert!(settings.private.is_empty());
        // A person who has nothing to hide says so.
        assert!(load("private: []\n").unwrap().private.is_empty());
    }

    /// A file that is there was written for a reason. One that was cut short, or
    /// a list whose entries were lost, must not map everything.
    #[test]
    fn an_empty_file_or_a_list_without_a_value_stops_the_run() {
        for text in ["", "\n", "# private: [diary]\n", "{}\n", "---\n", "null\n"] {
            let error = load(text).expect_err(&format!("accepted {text:?}"));
            assert!(error.to_string().contains("lists nothing"), "{error:#}");
        }
        for text in [
            "private:\n",
            "closed: [a]\nprivate: ~\n",
            "private: # mine\n",
        ] {
            let error = load(text).expect_err(&format!("accepted {text:?}"));
            assert!(
                error.to_string().contains("private has no value"),
                "{error:#}"
            );
        }
    }

    #[test]
    fn the_two_entries_for_conversations_are_read() {
        let settings = load("secrets: [~/.config/app/token, /etc/app/key, notes/pin]\n").unwrap();
        assert_eq!(
            settings.secrets,
            [".config/app/token", "/etc/app/key", "notes/pin"]
        );
        assert_eq!(settings.conversations, None);
        let settings = load("private: []\nconversations: ~/.claude/projects/\n").unwrap();
        assert_eq!(settings.conversations.as_deref(), Some(".claude/projects"));
        for (text, told) in [
            ("secrets:\n", "the list secrets has no value"),
            (
                "private: []\nconversations:\n",
                "conversations has no value",
            ),
            ("secrets: [Diary/*]\n", "entry 1 of secrets"),
            (
                "private: []\nconversations: $HOME/Diary\n",
                "the folder conversations",
            ),
            ("conversations: [Diary]\n", "does not parse"),
        ] {
            let error = format!("{:#}", load(text).unwrap_err());
            assert!(error.contains(told) && !error.contains("Diary"), "{error}");
        }
    }

    /// `Diary` stands where a list belongs. It can be a private name.
    #[test]
    fn a_name_in_the_place_of_a_list_is_not_repeated() {
        for (text, told) in [
            ("private:\nDiary:\n", "the list private has no value"),
            ("closed: [a]\nDiary:\n", "does not parse"),
            ("Diary: [a]\n", "does not parse"),
        ] {
            let error = format!("{:#}", load(text).unwrap_err());
            assert!(error.contains(told) && !error.contains("Diary"), "{error}");
        }
    }

    /// Whoever can write it decides what is private.
    #[test]
    fn a_settings_file_that_others_can_write_stops_the_run() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("map.yaml");
        std::fs::write(&path, "private: [diary]\n").unwrap();
        for (mode, taken) in [
            (0o600, true),
            (0o644, true),
            (0o444, true),
            (0o664, false),
            (0o602, false),
        ] {
            std::fs::set_permissions(&path, PermissionsExt::from_mode(mode)).unwrap();
            let loaded = load_settings(Some(&path));
            assert_eq!(loaded.is_ok(), taken, "{mode:o}");
            if let Err(error) = loaded {
                assert!(format!("{error:#}").contains("writable by other users"));
            }
        }
    }

    #[test]
    fn a_settings_file_gives_its_three_lists() {
        let settings =
            load("open: [.config/app]\nclosed: [big/data]\nprivate: [diary/]\n").unwrap();
        assert_eq!(settings.open, [".config/app"]);
        assert_eq!(settings.closed, ["big/data"]);
        // Kept with its slash, the entry would match no folder and the name
        // would leave the machine.
        assert_eq!(settings.private, ["diary"]);
    }

    #[test]
    fn a_bad_settings_file_stops_the_run() {
        for text in [
            "privat: [diary]\n",
            "private: diary\n",
            "private: [diary\n",
            "closed: [a/../b]\n",
            "private: [../diary]\n",
            "private: [/diary]\n",
            "private: [./diary]\n",
            "private: [a//diary]\n",
            "private: ['']\n",
            "private: [/]\n",
        ] {
            assert!(load(text).is_err(), "accepted {text:?}");
        }
        let dir = tempfile::tempdir().unwrap();
        assert!(load_settings(Some(&dir.path().join("missing.yaml"))).is_err());
        assert!(load_settings(Some(dir.path())).is_err());
    }

    #[test]
    fn an_entry_that_a_shell_would_expand_stops_the_run() {
        for entry in [
            "~/Secret",
            "~",
            "$HOME/Secret",
            "Secret*",
            "Secre?",
            "[Ss]ecret",
            "{a,b}",
            r"a\b",
            r"Secret\",
        ] {
            for list in ["open", "closed", "private"] {
                let error = load(&format!("{list}: [fine, '{entry}']\n"))
                    .expect_err(&format!("accepted {entry} under {list}"));
                let error = format!("{error:#}");
                assert!(error.contains(&format!("entry 2 of {list}: ")), "{error}");
                // No entry goes into a message: see `load_settings`.
                assert!(!error.contains(&format!("'{entry}'")), "{error}");
            }
        }
    }

    #[test]
    fn a_backslash_gives_the_character_after_it() {
        let text = r"private: ['\[old\]', '\~', '\$x/a\*\?', '\{b\}\\', 'a~$']";
        let settings = load(text).unwrap();
        assert_eq!(settings.private, ["[old]", "~", "$x/a*?", r"{b}\", "a~$"]);
    }

    #[test]
    fn a_comment_after_a_value_that_is_not_quoted_stops_the_run() {
        for (text, line) in [
            ("private:\n- Secret #1\n", 2),
            ("private:\n- Todd's folder #1\n", 2),
            ("private:\n- Secret\t# mine\n", 2),
            ("# mine\n\nprivate: [Secret] # mine\n", 3),
            ("private: ['a', Secret #1\n]\n", 1),
            ("private:\n- 'a' b #1\n", 2),
            ("private:\n- 'it''s #1'\n- Secret #1\n", 3),
            ("# mine\rprivate: [Secret #1\r]", 1),
        ] {
            let error = load(text).expect_err(&format!("accepted {text:?}"));
            let error = format!("{error:#}");
            assert!(error.contains(&format!("line {line} ")), "{error}");
            assert!(error.contains("a line of its own"), "{error}");
        }
        // Nothing stands before the comment that it could cut short.
        let settings = load("private: # mine\n- Secret\nclosed: [ # mine\nb]\n").unwrap();
        assert_eq!(settings.private, ["Secret"]);
        assert_eq!(settings.closed, ["b"]);
        assert!(load("private:\n- #1\n").is_err(), "an entry of nothing");
        for (text, entries) in [
            ("private:\n- 'Secret #1'\n", ["Secret #1"].as_slice()),
            ("private:\n- \"Secret #1\" # mine\n", &["Secret #1"]),
            ("private:\n- 'it''s #1' # mine\n", &["it's #1"]),
            ("private: ['a #1', \"b #2\"]\n", &["a #1", "b #2"]),
            (
                "  # mine\nprivate:\n  # mine\n- C#\n- a#1\n",
                &["C#", "a#1"],
            ),
        ] {
            assert_eq!(load(text).unwrap().private, entries, "{text}");
        }
    }

    /// YAML takes each of these off the name behind it, and `Secret` can be a
    /// folder too.
    #[test]
    fn a_tag_an_anchor_or_an_alias_stops_the_run() {
        for (text, line) in [
            ("private:\n- !old Secret\n", 2),
            ("private:\n- &a Secret\n", 2),
            ("private:\n- !!str Secret\n", 2),
            ("private:\n-   !old Secret\n", 2),
            ("private:\n- &a Secret\nclosed:\n- *a\n", 2),
            ("private: [Fine, !old Secret]\n", 1),
            ("private: [&a Secret]\n", 1),
            ("private: !old [Secret]\n", 1),
            ("private: !old\n- Secret\n", 1),
            ("closed: []\n!x private: [Secret]\n", 2),
            ("!x\nprivate: [Secret]\n", 1),
            ("? private\n: - !old Secret\n", 2),
            ("{\"private\":[!old Secret]}\n", 1),
            ("{\"private\":!old [Secret]}\n", 1),
        ] {
            let error = load(text).expect_err(&format!("accepted {text:?}"));
            let error = format!("{error:#}");
            assert!(
                error.contains(&format!("line {line} ")),
                "{text:?}: {error}"
            );
            assert!(error.contains("in quotes"), "{error}");
        }
        for (text, entry) in [
            ("private: ['!old Secret']\n", "!old Secret"),
            ("private:\n- \"&a Secret\"\n", "&a Secret"),
            ("private:\n- Tom & Jerry\n", "Tom & Jerry"),
            ("private:\n- Secret!\n", "Secret!"),
            ("# !old & *\nprivate: [a!b]\n", "a!b"),
        ] {
            assert_eq!(load(text).unwrap().private, [entry], "{text}");
        }
    }

    /// `- Secret` and then `  'b` is one name, `Secret 'b`. Taken for a quote,
    /// its mark would hide the lines behind it from every check.
    #[test]
    fn a_name_that_goes_on_in_the_next_line_stops_the_run() {
        for (text, line) in [
            ("open:\n- a\n  'b\nprivate:\n- !old Secret\n", 3),
            ("open: [a\n 'b, c]\nprivate: [!old Secret]\n", 2),
            ("private:\n- My\n\n  Folder\n", 4),
            ("private:\n- >-\n  Secret\n", 3),
        ] {
            let error = load(text).expect_err(&format!("accepted {text:?}"));
            let error = format!("{error:#}");
            assert!(error.contains(&format!("line {line} goes on")), "{error}");
        }
        for text in [
            "open:\n- a\nprivate:\n- b\n",
            "open:\n    - a\nprivate:\n  - b\n",
            "private:\n  - 'b'\nopen:\n  - a\n",
            "private: [\n  b\n  ,\n]\nopen: [\n  a,\n]\n",
        ] {
            let settings = load(text).unwrap();
            let lists = (settings.open, settings.private);
            assert_eq!(lists, (vec!["a".to_owned()], vec!["b".to_owned()]));
        }
    }

    /// What YAML makes of a word that means something to it. Each is taken as
    /// the name that was written, or stops the run.
    #[test]
    fn yaml_changes_no_entry_without_a_word() {
        for (entry, name) in [
            ("yes", "yes"),
            ("2024", "2024"),
            ("1.0", "1.0"),
            ("null", "null"),
            ("' a '", " a "),
        ] {
            let settings = load(&format!("private: [{entry}]\n")).unwrap();
            assert_eq!(settings.private, [name]);
        }
        for text in [
            "private: [~]\n",
            "private: [[diary]]\n",
            "private: [a]\nprivate: [b]\n",
            "Private: [diary]\n",
            "private: [a]\n---\nprivate: [b]\n",
            "private: [a: b]\n",
        ] {
            assert!(load(text).is_err(), "accepted {text:?}");
        }
    }

    #[test]
    fn a_git_folder_cannot_be_private_or_closed() {
        let dir = tempfile::tempdir().unwrap();
        for folder in ["proj/.git/info", "proj/.git/hooks", "x.git", ".git"] {
            std::fs::create_dir_all(dir.path().join(folder)).unwrap();
        }
        let check = |entry: &str| {
            let entries = vec![entry.to_owned()];
            let private = Settings {
                private: entries.clone(),
                ..Settings::default()
            };
            let closed = Settings {
                closed: entries,
                ..Settings::default()
            };
            [private, closed].map(|settings| settings.check_folders(dir.path()))
        };
        for entry in ["proj/.git", ".git", "proj/.git/info"] {
            for result in check(entry) {
                let error = format!("{:#}", result.expect_err(entry));
                assert!(error.contains("the folder that holds it"), "{error}");
                assert!(!error.contains(&format!("'{entry}'")), "{error}");
            }
        }
        for entry in ["proj", "x.git", "proj/.git/hooks"] {
            assert!(check(entry).iter().all(Result::is_ok), "{entry}");
        }
    }

    #[test]
    fn the_check_gives_the_identity_of_each_folder() {
        let dir = tempfile::tempdir().unwrap();
        for folder in ["a/inner", "b"] {
            std::fs::create_dir_all(dir.path().join(folder)).unwrap();
        }
        let settings = Settings {
            closed: vec!["b".into()],
            private: vec!["a/inner".into(), "a".into()],
            ..Settings::default()
        };
        let of = |path: &str| identity(&std::fs::metadata(dir.path().join(path)).unwrap());
        let marked = settings.check_folders(dir.path()).unwrap();
        assert_eq!(marked.closed, [of("b")]);
        assert_eq!(marked.private, [of("a/inner"), of("a")]);
        for (identity, born) in &marked.born {
            assert!(marked.holds(&[*identity], *identity, Some(born)));
            assert!(marked.holds(&[*identity], *identity, None));
            let other = "1999-12-31T00:00:00.000000000Z";
            assert!(!marked.holds(&[*identity], *identity, Some(other)));
        }
    }

    /// A mount that this user may not look at, such as another user's FUSE
    /// mount. The walk skips a private name before it looks at it.
    #[test]
    fn a_private_folder_that_may_not_be_looked_at_is_taken_by_its_name() {
        if is_superuser() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("shut/mount/inner")).unwrap();
        std::fs::create_dir(dir.path().join("b")).unwrap();
        let of_b = identity(&std::fs::metadata(dir.path().join("b")).unwrap());
        let _locked = Locked::new(dir.path().join("shut"));
        let private = |entries: &[&str]| Settings {
            private: entries.iter().map(|entry| entry.to_string()).collect(),
            ..Settings::default()
        };
        let marked = private(&["shut/mount", "b"]).check_folders(dir.path());
        assert_eq!(marked.unwrap().private, [of_b]);
        // Only the last part: with a refused folder above it, nobody knows what
        // the rest names.
        let error = private(&["shut/mount/inner"]).check_folders(dir.path());
        assert!(format!("{:#}", error.unwrap_err()).contains("part 2 of its path cannot be read"));
        // The walk looks at a closed folder, so it must be one that can be.
        let closed = Settings {
            closed: vec!["shut/mount".into()],
            ..Settings::default()
        };
        assert!(closed.check_folders(dir.path()).is_err());
    }

    #[test]
    fn a_settings_file_over_the_limit_stops_the_run() {
        let limit = usize::try_from(MAX_READ).unwrap();
        let start = "private: []\n#";
        let text = |length: usize| format!("{start}{}", "#".repeat(length - start.len()));
        assert!(load(&text(limit)).is_ok());
        assert!(load(&text(limit + 1)).is_err());
    }

    #[test]
    fn a_pipe_as_the_settings_file_stops_the_run_and_does_not_hang() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("map.yaml");
        make_pipe(&path);
        assert!(in_time(move || load_settings(Some(&path)).is_err()));
    }

    #[test]
    fn a_settings_file_named_through_a_link_is_read() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("real"), "private: [diary]\n").unwrap();
        let link = dir.path().join("map.yaml");
        std::os::unix::fs::symlink("real", &link).unwrap();
        assert_eq!(load_settings(Some(&link)).unwrap().private, ["diary"]);
    }

    fn marks(mapped: &[&str], not_mapped: &[&str]) -> Settings {
        let list = |entries: &[&str]| entries.iter().map(|e| e.to_string()).collect();
        Settings {
            mapped: Some(list(mapped)),
            not_mapped: list(not_mapped),
            ..Settings::default()
        }
    }

    #[test]
    fn the_two_lists_of_marks_are_read_as_private_is() {
        let settings =
            load("mapped: [Documents/, '\\[old\\]']\nnot_mapped: [Documents/letters]\n").unwrap();
        assert_eq!(
            settings.mapped,
            Some(vec!["Documents".into(), "[old]".into()])
        );
        assert_eq!(settings.not_mapped, ["Documents/letters"]);
        assert_eq!(load("private: []\n").unwrap().mapped, None);
        for list in ["mapped", "not_mapped"] {
            for entry in ["~/Secret", "Secret*", "/Secret", "a/../Secret"] {
                let text = match list {
                    "mapped" => format!("mapped: [fine, '{entry}']\n"),
                    _ => format!("mapped: []\nnot_mapped: [fine, '{entry}']\n"),
                };
                let error = format!("{:#}", load(&text).expect_err(&text));
                assert!(error.contains(&format!("entry 2 of {list}: ")), "{error}");
                assert!(!error.contains("Secret"), "{error}");
            }
        }
        let error = format!("{:#}", load("mapped: [Secret #1]\n").unwrap_err());
        assert!(error.contains("a line of its own"), "{error}");
    }

    #[test]
    fn not_mapped_stands_only_beside_mapped() {
        for text in ["not_mapped: [Diary]\n", "private: []\nnot_mapped: []\n"] {
            let error = format!("{:#}", load(text).unwrap_err());
            assert!(
                error.contains("not_mapped") && error.contains("without"),
                "{error}"
            );
            assert!(!error.contains("Diary"), "{error}");
        }
    }

    #[test]
    fn mapped_without_a_value_stops_the_run_and_an_empty_list_maps_nothing() {
        for (list, before) in [("mapped", "private: []"), ("not_mapped", "mapped: []")] {
            let text = format!("{before}\n{list}:\n");
            let error = format!("{:#}", load(&text).unwrap_err());
            assert!(error.contains(&format!("{list} has no value")), "{error}");
        }
        let settings = load("mapped: []\n").unwrap();
        assert_eq!(settings.mapped, Some(Vec::new()));
        for place in ["", "a", "a/b"] {
            assert_eq!(settings.place(place), Place::Off, "{place}");
        }
    }

    #[test]
    fn without_mapped_every_folder_is_on() {
        let settings = Settings::default();
        for place in ["", "a", ".a", "a/.b/c"] {
            assert_eq!(settings.place(place), Place::On, "{place}");
        }
    }

    #[test]
    fn the_nearest_mark_decides_and_a_folder_above_one_is_the_way() {
        let settings = marks(&["a", "a/b/c", "d/e/f"], &["a/b"]);
        for (place, is) in [
            ("", Place::Way),
            ("a", Place::On),
            ("a/x/y", Place::On),
            ("ab", Place::Off),
            ("a/b", Place::Way),
            ("a/b/x", Place::Off),
            ("a/b/c", Place::On),
            ("a/b/c/d", Place::On),
            ("d", Place::Way),
            ("d/e", Place::Way),
            ("d/e/f", Place::On),
            ("d/x", Place::Off),
            ("x", Place::Off),
        ] {
            assert_eq!(settings.place(place), is, "{place}");
        }
    }

    #[test]
    fn a_hidden_folder_takes_no_mark_from_above() {
        let settings = marks(&["a", "a/.in/c", "a/.own", "d/.e/f"], &[]);
        for (place, is) in [
            ("a/.git", Place::Off),
            ("a/.git/hooks", Place::Off),
            ("a/x/.cache/y", Place::Off),
            ("a/.in", Place::Way),
            ("a/.in/c", Place::On),
            ("a/.in/c/d", Place::On),
            ("a/.in/c/.d", Place::Off),
            ("a/.own", Place::On),
            ("a/.own/x", Place::On),
            ("d/.e", Place::Way),
        ] {
            assert_eq!(settings.place(place), is, "{place}");
        }
    }

    /// A mark that a stronger list takes back makes no way down to it.
    #[test]
    fn a_mark_on_a_private_folder_or_on_one_that_is_not_mapped_shows_no_way() {
        let settings = Settings {
            private: vec!["d/diary".into()],
            ..marks(&["d/diary", "e/diary/in", "f/g"], &["f/g"])
        };
        for (place, is) in [
            ("d", Place::Off),
            ("e/diary", Place::Way),
            ("f", Place::Off),
        ] {
            assert_eq!(settings.place(place), is, "{place}");
        }
        let settings = Settings {
            private: vec!["e".into()],
            ..marks(&["e/diary/in"], &[])
        };
        assert_eq!(settings.place(""), Place::Off);
    }

    /// A folder that was renamed, or a mistyped entry, would go on the map under its
    /// marked parent.
    #[test]
    fn an_entry_of_not_mapped_that_names_no_folder_stops_the_run() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::create_dir_all(root.join("a/Secret")).unwrap();
        std::fs::create_dir_all(root.join("a/caf\u{e9}")).unwrap();
        std::fs::write(root.join("a/Secret/f.md"), "x").unwrap();
        std::os::unix::fs::symlink("Secret", root.join("a/link")).unwrap();
        let check = |mapped: &[&str], not_mapped: &[&str]| {
            marks(mapped, not_mapped).check_folders(root).map(|_| ())
        };
        for entry in [
            "a/Secret-old",
            "a/secret",
            "a/cafe\u{301}",
            "a/Secret/gone/deeper",
            "a/link/Secret",
            "a/Secret/f.md/Secret",
        ] {
            let error = check(&["a"], &["a/Secret", entry]).expect_err(entry);
            let error = format!("{error:#}");
            assert!(error.contains("entry 2 of not_mapped"), "{error}");
            assert!(error.contains("take it off"), "{error}");
            assert!(!error.to_lowercase().contains("secret"), "{error}");
        }
        for (mapped, not_mapped) in [
            // The marked folder above is gone too.
            (&["gone"][..], "gone/Secret"),
            // No mark above it.
            (&["a/Secret"], "b/Secret"),
            (&[], "Secret"),
            // A file stays here.
            (&["a"], "a/Secret/f.md"),
        ] {
            check(mapped, &[not_mapped]).expect(not_mapped);
        }
        // Renamed, `a/gone` goes on the map through the mark on `a`.
        let error = check(&["a", "a/gone"], &["a/gone/Secret"]).unwrap_err();
        assert!(format!("{error:#}").contains("entry 1 of not_mapped"));
        // A folder that was moved, with a link left in its place.
        let error = check(&["a"], &["a/link"]).unwrap_err();
        let error = format!("{error:#}");
        assert!(error.contains("entry 1 of not_mapped is a link"), "{error}");
        assert!(error.contains("the real folder"), "{error}");
    }

    /// With `mapped` no mark reaches a folder that holds keys, whoever wrote the file.
    #[test]
    fn a_key_folder_is_off_whatever_the_lists_say() {
        let lists = marks(
            &[
                ".local",
                ".config",
                ".ssh",
                ".ssh/sub",
                "Backups",
                "Backups/.AWS",
                ".claude/plans",
                ".claude/projects/p/memory",
            ],
            &[],
        );
        for (place, is) in [
            (".local", Place::On),
            (".local/share", Place::On),
            (".local/share/keyrings", Place::Off),
            (".local/share/keyrings/login", Place::Off),
            (".config/hades", Place::Off),
            (".config/fish", Place::On),
            (".ssh", Place::Off),
            (".ssh/sub", Place::Off),
            ("Backups/.AWS", Place::Off),
            (".claude", Place::Way),
            (".claude/plans", Place::On),
            (".claude/plans/old", Place::On),
            (".claude/projects", Place::Way),
            (".claude/projects/p", Place::Way),
            (".claude/projects/p/memory", Place::On),
            (".claude/projects/p/todos", Place::Off),
            (".claude/todos", Place::Off),
        ] {
            assert_eq!(lists.place(place), is, "{place}");
        }
        // Without `mapped` the lists are as before.
        assert_eq!(Settings::default().place(".ssh"), Place::On);
    }

    /// A key folder can be met under another name, through a bind mount.
    #[test]
    fn the_key_folders_are_known_by_their_identity_too() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join(".config/hades")).unwrap();
        std::fs::create_dir_all(dir.path().join(".ssh")).unwrap();
        let identities = [".ssh", ".config/hades"].map(|folder| {
            let found = folder_if_there(dir.path(), folder).unwrap();
            found.unwrap().0
        });
        let marked = marks(&["a"], &[]).check_folders(dir.path()).unwrap();
        for identity in identities {
            assert!(marked.keys.contains(&identity));
        }
        let marked = Settings::default().check_folders(dir.path()).unwrap();
        assert!(marked.keys.is_empty() && marked.claude.is_empty());
    }

    /// A stored map holds many places below the same folders, and each look is a few
    /// calls on the disk.
    #[test]
    fn each_folder_is_looked_at_once() {
        let asked = std::cell::RefCell::new(Vec::new());
        let starts = |rel: &str| {
            asked.borrow_mut().push(rel.to_owned());
            (rel != "a/gone").then_some(rel == "a/b")
        };
        let places = ["a/b/c", "a/b/d", "a/b", "a/gone/x", "a/gone/y"];
        assert_eq!(disks_among(places.into_iter(), &starts), ["a/b"]);
        let mut asked = asked.into_inner();
        asked.sort();
        assert_eq!(asked, ["a", "a/b", "a/b/c", "a/b/d", "a/gone"]);
    }

    /// A disk that a mark goes through takes no mark from above, so only the way goes.
    #[test]
    fn a_disk_on_the_way_to_a_mark_is_found() {
        let dir = tempfile::tempdir().unwrap();
        for folder in ["a/disk/sub/deep", "a/other", "b"] {
            std::fs::create_dir_all(dir.path().join(folder)).unwrap();
        }
        // `a/disk` and what it holds are on another disk than the rest.
        let starts = |rel: &str| Some(rel == "a/disk");
        let found = |mapped: &[&str], not_mapped: &[&str]| {
            marks(mapped, not_mapped).separate_disks(&starts)
        };
        assert_eq!(found(&["a", "a/disk/sub/deep"], &[]), ["a/disk"]);
        assert_eq!(found(&["a/disk/sub"], &[]), ["a/disk"]);
        // A mark on the disk itself counts as one above it does.
        assert_eq!(found(&["a", "a/disk"], &[]), ["a/disk"]);
        // Without a mark on it or below it, it is not asked about.
        for mapped in [&["a"][..], &["a/other", "b"]] {
            assert_eq!(found(mapped, &[]), Vec::<String>::new(), "{mapped:?}");
        }
        // A mark that counts for nothing opens no way.
        assert_eq!(
            found(&["a/disk/sub"], &["a/disk/sub"]),
            Vec::<String>::new()
        );
    }

    /// Only "not there" and "not a folder" say that there is no key folder.
    #[test]
    fn a_key_folder_that_cannot_be_looked_at_stops_the_run() {
        let dir = tempfile::tempdir().unwrap();
        let at = |path: &str| dir.path().join(path);
        std::fs::create_dir(at("a")).unwrap();
        std::fs::write(at("file"), "x").unwrap();
        std::os::unix::fs::symlink("nowhere", at(".ssh")).unwrap();
        std::os::unix::fs::symlink("file", at(".gnupg")).unwrap();
        std::os::unix::fs::symlink("file/below", at(".kube")).unwrap();
        marks(&["a"], &[]).check_folders(dir.path()).unwrap();
        std::os::unix::fs::symlink(".aws", at(".aws")).unwrap();
        let error = marks(&["a"], &[]).check_folders(dir.path()).unwrap_err();
        let error = format!("{error:#}");
        assert!(
            error.contains("number 3 of the folders that hold keys"),
            "{error}"
        );
        assert!(!error.contains("aws"), "{error}");
    }

    #[test]
    fn a_key_folder_in_other_letters_is_off_too() {
        let lists = marks(&[".Config", "a"], &[]);
        for place in [".Config/HADES", "a/.SSH", "a/.Claude"] {
            assert_eq!(lists.place(place), Place::Off, "{place}");
        }
    }

    /// Nothing of a folder that may not be looked into can be sent, so it leaves no
    /// doubt. One that holds a key folder does: its identity is not known.
    #[test]
    fn an_unreadable_folder_and_the_two_lists_that_hide() {
        if is_superuser() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("a/shut/x")).unwrap();
        {
            let _locked = Locked::new(dir.path().join("a/shut"));
            marks(&["a"], &["a/shut/x"])
                .check_folders(dir.path())
                .unwrap();
        }
        std::fs::create_dir(dir.path().join(".config")).unwrap();
        let _locked = Locked::new(dir.path().join(".config"));
        let error = marks(&["a"], &[]).check_folders(dir.path()).unwrap_err();
        assert!(
            format!("{error:#}").contains("number 8 of the folders"),
            "{error:#}"
        );
    }

    #[test]
    fn a_not_mapped_entry_through_a_link_stops_the_run() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("a/real/out")).unwrap();
        std::os::unix::fs::symlink("real", dir.path().join("a/way")).unwrap();
        let error = marks(&["a"], &["a/way/out"]).check_folders(dir.path());
        assert!(format!("{:#}", error.unwrap_err()).contains("entry 1 of not_mapped"));
    }

    /// The plans and the memory are these names and no others, by name as by identity.
    #[test]
    fn the_exceptions_of_claude_are_exact_names() {
        for place in [
            ".claude/Plans",
            ".claude/Projects/p/memory",
            ".claude/projects/p/Memory",
        ] {
            assert!(holds_keys(place), "{place}");
        }
        for place in [
            ".claude/plans",
            ".Claude/plans",
            ".claude/projects/P/memory",
        ] {
            assert!(!holds_keys(place), "{place}");
        }
    }

    /// The reader of conversations looks at private and closed entries only.
    #[test]
    fn a_key_folder_that_cannot_be_looked_at_stops_no_conversation() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("a")).unwrap();
        std::os::unix::fs::symlink(".aws", dir.path().join(".aws")).unwrap();
        let settings = marks(&["a"], &[]);
        assert!(settings.check_folders(dir.path()).is_err());
        crate::map::check_marked(&settings, dir.path()).unwrap();
    }
}
