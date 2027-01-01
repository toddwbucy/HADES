//! The marks of the folder screen: what they mean, and where they are held (g13).
//!
//! Map marks are the lists `mapped` and `not_mapped` of the settings file, because
//! they decide what leaves this computer. Embed marks are the stored choices of the
//! backend, so that the commands and the page show the same.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, DirBuilder, OpenOptions};
use std::io::Write as _;
use std::os::unix::fs::{DirBuilderExt as _, OpenOptionsExt as _, PermissionsExt as _};
use std::path::{Path, PathBuf};

use anyhow::Context;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::map::settings::{
    Identity, KEY_FOLDERS, Place, Settings, claude_place, folder_if_there, holds_keys,
    key_identities, parse_settings,
};
use crate::map::wire::ROOT_KEY;

/// What the page marks. A place is a path below the home folder, with `/`.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Marks {
    pub mapped: Vec<String>,
    pub not_mapped: Vec<String>,
    pub embedded: Vec<String>,
    pub not_embedded: Vec<String>,
}

impl Marks {
    pub fn lists(&self) -> [(&'static str, &[String]); 4] {
        [
            ("mapped", &self.mapped),
            ("not_mapped", &self.not_mapped),
            ("embedded", &self.embedded),
            ("not_embedded", &self.not_embedded),
        ]
    }
}

pub fn parent(place: &str) -> Option<&str> {
    place.rsplit_once('/').map(|(above, _)| above)
}

/// The place and every folder above it, the place first.
pub fn upwards(place: &str) -> impl Iterator<Item = &str> {
    std::iter::successors(Some(place), |at| parent(at))
}

/// Whether the last folder of the place takes nothing from above: a hidden one, and
/// one where another disk starts.
fn own(place: &str, apart: &HashSet<String>) -> bool {
    let name = place.rsplit('/').next().unwrap_or(place);
    name.starts_with('.') || apart.contains(place)
}

/// What the two lists of one kind of mark say of a place, as `folders-model.js` says
/// it: the nearest entry at or above it decides, and the search ends at a folder that
/// takes nothing from above.
pub fn chain(on: &[String], off: &[String], place: &str, apart: &HashSet<String>) -> bool {
    for at in upwards(place) {
        if off.iter().any(|entry| entry == at) {
            return false;
        }
        if on.iter().any(|entry| entry == at) {
            return true;
        }
        if own(at, apart) {
            break;
        }
    }
    false
}

/// The key folders of this home, by name and by device and inode: a link or a bind
/// mount shows one under another name.
pub struct Keys {
    home: PathBuf,
    folders: Vec<(Identity, &'static str)>,
}

impl Keys {
    pub fn of(home: &Path) -> anyhow::Result<Self> {
        Ok(Self {
            home: home.to_owned(),
            folders: key_identities(home)?,
        })
    }

    /// [`holds_keys`], and the same for a folder that is a key folder under another
    /// name.
    pub fn locks(&self, place: &str) -> bool {
        if holds_keys(place) {
            return true;
        }
        upwards(place).any(|at| {
            let Ok(Some((identity, _))) = folder_if_there(&self.home, at) else {
                return false;
            };
            let rest = &place[at.len()..];
            let mut known = self.folders.iter().filter(|(held, _)| *held == identity);
            known.any(|(_, name)| holds_keys(&format!("{name}{rest}")))
        })
    }

    /// Whether the place is locked only on the way to a folder of `.claude` that may
    /// be marked, so that the tree can be opened there. `.claude` is known by its
    /// name, and by identity also under another one.
    pub fn way_into_claude(&self, place: &str) -> bool {
        upwards(place).any(|at| {
            let (above, name) = at.rsplit_once('/').unwrap_or(("", at));
            let named = name == ".claude";
            let known = || {
                let Ok(Some((identity, _))) = folder_if_there(&self.home, at) else {
                    return false;
                };
                let claude =
                    |(held, name): &(Identity, &str)| *held == identity && *name == ".claude";
                self.folders.iter().any(claude)
            };
            if !(named || known()) || (!above.is_empty() && self.locks(above)) {
                return false;
            }
            let below: Vec<&str> = place[at.len()..]
                .split('/')
                .filter(|name| !name.is_empty())
                .collect();
            claude_place(&below) == Place::Way
        })
    }
}

/// The key folders that a mark of `mapped` reaches by their names, and that are real
/// folders. The walk leaves them out by itself. They get an entry of `not_mapped`,
/// so that one that is renamed stops the run.
///
/// A key folder whose first name is hidden is reached by no mark from above, so only
/// one that lies below a hidden folder is met here: `.local/share/keyrings` below a
/// mark on `.local`, and `.config/hades` below one on `.config`.
pub fn key_entries(home: &Path, mapped: &[String]) -> Vec<String> {
    let mut found = Vec::new();
    for mark in mapped {
        for folder in KEY_FOLDERS {
            for (split, _) in folder.match_indices('/') {
                let (head, tail) = (&folder[..split], &folder[split + 1..]);
                let ends = mark == head || mark.ends_with(&format!("/{head}"));
                let place = format!("{mark}/{tail}");
                let real = || matches!(folder_if_there(home, &place), Ok(Some(_)));
                if ends && !tail.starts_with('.') && real() && !found.contains(&place) {
                    found.push(place);
                }
            }
        }
    }
    found
}

/// An entry as it is written: the characters that patterns use have a backslash,
/// and the whole is a quoted text.
fn written(entry: &str) -> String {
    let mut literal = String::new();
    for (at, character) in entry.chars().enumerate() {
        let special = matches!(character, '\\' | '*' | '?' | '[' | ']' | '{' | '}');
        if special || (at == 0 && matches!(character, '~' | '$')) {
            literal.push('\\');
        }
        literal.push(character);
    }
    // A JSON text is a quoted text of YAML, but for some characters that JSON
    // leaves as they are and YAML takes only as escapes.
    let quoted = Value::String(literal).to_string();
    let mut out = String::new();
    for character in quoted.chars() {
        if character.is_control()
            || matches!(character, '\u{2028}' | '\u{2029}' | '\u{fffe}' | '\u{ffff}')
        {
            out.push_str(&format!("\\u{:04x}", u32::from(character)));
        } else {
            out.push(character);
        }
    }
    out
}

const BY_HAND: &str = "the settings file is written in a way that this page cannot change \
     without doubt. Change the lists mapped and not_mapped by hand: each entry on a line of \
     its own below its list, with no comment behind it";

/// Whether the value of an entry has a comment behind it, which would be lost.
fn has_comment(value: &str) -> bool {
    let mut characters = value.chars();
    let Some(quote @ ('"' | '\'')) = characters.next() else {
        return value.contains(" #");
    };
    let mut escaped = false;
    for character in characters.by_ref() {
        if escaped {
            escaped = false;
        } else if character == '\\' && quote == '"' {
            escaped = true;
        } else if character == quote {
            break;
        }
    }
    characters.as_str().contains('#')
}

/// The lines with this ending.
fn ended(lines: &[String], eol: &str) -> String {
    let line = |line: &String| format!("{}{eol}", line.trim_end_matches('\n'));
    lines.iter().map(line).collect()
}

/// The lines of one list put in place of those that `text` has.
fn with_list(text: &str, list: &str, entries: &[String]) -> anyhow::Result<String> {
    // New lines end as those of the file do.
    let eol = if text.contains("\r\n") { "\r\n" } else { "\n" };
    let lines: Vec<&str> = text.split_inclusive('\n').collect();
    let start = format!("{list}:");
    let Some(at) = lines.iter().position(|line| line.starts_with(&start)) else {
        // Absent and empty say the same of `not_mapped`.
        if entries.is_empty() && list != "mapped" {
            return Ok(text.to_owned());
        }
        let mut out = text.to_owned();
        if !out.is_empty() && !out.ends_with('\n') {
            out.push_str(eol);
        }
        out.push_str(&if entries.is_empty() {
            format!("{list}: []{eol}")
        } else {
            format!("{list}:{eol}{}", ended(entries, eol))
        });
        return Ok(out);
    };
    let behind = lines[at][start.len()..].trim();
    let (value, comment) = match behind.find('#') {
        Some(hash) => (behind[..hash].trim_end(), &behind[hash..]),
        None => (behind, ""),
    };
    // A value on the key's own line has to be a whole list.
    let inline = !value.is_empty();
    anyhow::ensure!(
        !inline || (value.starts_with('[') && value.ends_with(']')),
        BY_HAND
    );

    let mut kept: Vec<&str> = Vec::new();
    let mut first = None;
    let mut end = at + 1;
    while let Some(line) = lines.get(end) {
        let trimmed = line.trim();
        if !(trimmed.is_empty() || line.starts_with([' ', '\t', '-', '#'])) {
            break;
        }
        end += 1;
        if trimmed.is_empty() || trimmed.starts_with('#') {
            kept.push(line);
            continue;
        }
        anyhow::ensure!(!inline, BY_HAND);
        let value = trimmed.strip_prefix("- ").context(BY_HAND)?.trim_start();
        anyhow::ensure!(!has_comment(value), BY_HAND);
        first.get_or_insert(kept.len());
    }

    let mut out: String = lines[..at].concat();
    out.push_str(&start);
    if entries.is_empty() {
        out.push_str(" []");
    }
    if !comment.is_empty() {
        out.push(' ');
        out.push_str(comment);
    }
    out.push_str(eol);
    let first = first.unwrap_or(0);
    out.push_str(&kept[..first].concat());
    out.push_str(&ended(entries, eol));
    out.push_str(&kept[first..].concat());
    out.push_str(&lines[end..].concat());
    Ok(out)
}

/// The settings text `old` with the two lists replaced, and what it says. Every other
/// line stays byte for byte.
///
/// The result is read back and compared: a file that cannot be changed without doubt
/// is refused.
pub fn with_lists(
    old: &str,
    at: &Path,
    mapped: &[String],
    not_mapped: &[String],
) -> anyhow::Result<(String, Settings)> {
    let before = match old.is_empty() {
        true => Settings::default(),
        false => parse_settings(old, at)?,
    };
    let lines = |list: &[String]| -> Vec<String> {
        let line = |entry: &String| format!("- {}\n", written(entry));
        list.iter().map(line).collect()
    };
    let text = with_list(old, "mapped", &lines(mapped))?;
    let text = with_list(&text, "not_mapped", &lines(not_mapped))?;
    let settings = parse_settings(&text, at).ok().context(BY_HAND)?;
    let same = settings.open == before.open
        && settings.closed == before.closed
        && settings.private == before.private
        && settings.secrets == before.secrets
        && settings.conversations == before.conversations
        && settings.mapped.as_deref() == Some(mapped)
        && settings.not_mapped == not_mapped;
    anyhow::ensure!(same, BY_HAND);
    Ok((text, settings))
}

/// The settings file of this home.
pub fn settings_file(home: &Path) -> PathBuf {
    home.join(".config/hades/map.yaml")
}

/// The bytes of the settings file, and `None` when there is none. A link is refused.
pub fn read_file(home: &Path) -> anyhow::Result<Option<Vec<u8>>> {
    let path = settings_file(home);
    match path.symlink_metadata() {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error).context("the settings file cannot be looked at"),
        Ok(meta) => {
            anyhow::ensure!(
                meta.is_file(),
                "the settings file is a link or not a file. The page changes only a plain file"
            );
            fs::read(&path)
                .map(Some)
                .context("the settings file cannot be read")
        }
    }
}

/// Replaces the file by rename from one in the same folder, which only the user reads.
fn replace(path: &Path, bytes: &[u8]) -> anyhow::Result<()> {
    let name = path.file_name().and_then(|name| name.to_str());
    let name = name.context("the settings file has no name")?;
    let new = path.with_file_name(format!(".{name}.new-{:016x}", rand::random::<u64>()));
    let written = (|| {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&new)?;
        // Whatever the umask takes away.
        file.set_permissions(fs::Permissions::from_mode(0o600))?;
        file.write_all(bytes)?;
        file.sync_all()?;
        fs::rename(&new, path)
    })();
    if written.is_err() {
        let _ = fs::remove_file(&new);
    }
    written.context("the settings file cannot be written")
}

/// Writes the settings file, and keeps the former one beside it as `map.yaml.before`.
/// `old` is what the new text was made from.
pub fn save(home: &Path, old: Option<&[u8]>, new: &str) -> anyhow::Result<()> {
    anyhow::ensure!(
        read_file(home)?.as_deref() == old,
        "the settings file changed while it was being written"
    );
    if old == Some(new.as_bytes()) {
        return Ok(());
    }
    let path = settings_file(home);
    if let Some(folder) = path.parent() {
        DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(folder)
            .context("the folder of the settings file cannot be made")?;
    }
    if let Some(old) = old {
        replace(&path.with_file_name("map.yaml.before"), old)?;
    }
    replace(&path, new.as_bytes())
}

/// One stored choice, as `home_choose` lists it.
#[derive(Debug, Clone, Deserialize)]
pub struct Stated {
    pub node: String,
    pub rule: String,
    #[serde(default)]
    pub patterns: Vec<String>,
    /// `folder` or `file`, and absent for the home folder.
    #[serde(default)]
    pub kind: Option<String>,
}

#[derive(Debug, Clone, Default)]
struct Node {
    include: Option<Vec<String>>,
    exclude: Option<Vec<String>>,
    file: bool,
}

/// The stored choices by node.
#[derive(Debug, Clone, Default)]
pub struct Choices(BTreeMap<String, Node>);

/// New rules of nodes, `None` to take the choices of a node off.
pub type Changes = Vec<(String, Option<bool>)>;

impl Choices {
    pub fn new(stated: Vec<Stated>) -> Self {
        let mut nodes: BTreeMap<String, Node> = BTreeMap::new();
        for choice in stated {
            let node = nodes.entry(choice.node).or_default();
            node.file |= choice.kind.as_deref() == Some("file");
            let patterns = choice.patterns.iter().map(|p| p.to_lowercase()).collect();
            match choice.rule.as_str() {
                "exclude" => node.exclude = Some(patterns),
                _ => node.include = Some(patterns),
            }
        }
        Self(nodes)
    }

    /// Whether anything is chosen or left out at a node.
    pub fn has(&self, node: &str) -> bool {
        self.0.contains_key(node)
    }

    /// Whether the choice of a folder was made with a pattern. The page shows it and
    /// does not change it.
    pub fn typed(&self, node: &str) -> bool {
        self.0.get(node).is_some_and(|node| {
            [&node.include, &node.exclude]
                .iter()
                .any(|rule| rule.as_ref().is_some_and(|patterns| !patterns.is_empty()))
        })
    }

    /// What a choice without patterns says at a node.
    fn says(&self, node: &str) -> Option<bool> {
        let node = self.0.get(node)?;
        match (&node.exclude, &node.include) {
            (Some(_), _) => Some(false),
            (None, include) => include.as_ref().map(|_| true),
        }
    }

    /// How many choices there are, of which one map holds a limited number.
    pub fn count(&self) -> usize {
        let of =
            |node: &Node| usize::from(node.include.is_some()) + usize::from(node.exclude.is_some());
        self.0.values().map(of).sum()
    }

    pub fn any_include(&self) -> bool {
        self.0.values().any(|node| node.include.is_some())
    }

    /// Whether the file is chosen, by the rule of `home.choose`: the nearest place at
    /// or above it that has something to say about its name decides. `above` are the
    /// keys of the folders that hold it, nearest first.
    pub fn covers<'a>(
        &self,
        file: &'a str,
        name: &str,
        above: impl IntoIterator<Item = &'a str>,
    ) -> bool {
        let name: Vec<char> = name.to_lowercase().chars().collect();
        let applies = |patterns: &Vec<String>| {
            patterns.is_empty() || patterns.iter().any(|pattern| matches(pattern, &name))
        };
        let nodes = std::iter::once(file)
            .chain(above)
            .chain(std::iter::once(ROOT_KEY));
        for node in nodes.filter_map(|node| self.0.get(node)) {
            if node.exclude.as_ref().is_some_and(applies) {
                return false;
            }
            if let Some(include) = &node.include {
                return applies(include);
            }
        }
        false
    }

    /// Whether a folder is chosen, for some names at least. `way` are its key and
    /// those of the folders above it, nearest first.
    pub fn covers_folder<'a>(&self, way: impl IntoIterator<Item = &'a str>) -> bool {
        let nodes = way.into_iter().chain(std::iter::once(ROOT_KEY));
        for node in nodes.filter_map(|node| self.0.get(node)) {
            if node.exclude.as_ref().is_some_and(Vec::is_empty) {
                return false;
            }
            if node.include.is_some() {
                return true;
            }
        }
        false
    }

    /// The choices after these changes.
    pub fn after(&self, changes: &Changes) -> Self {
        let mut after = self.clone();
        for (node, rule) in changes {
            after.0.remove(node);
            if let Some(include) = rule {
                let mut set = Node::default();
                match include {
                    true => set.include = Some(Vec::new()),
                    false => set.exclude = Some(Vec::new()),
                }
                after.0.insert(node.clone(), set);
            }
        }
        after
    }

    /// The bodies of `home_choose` for these changes. One call takes 100 entries in
    /// both lists together, and removes before it sets.
    pub fn requests(&self, changes: &Changes) -> Vec<Value> {
        changes
            .chunks(50)
            .map(|some| {
                let remove: Vec<Value> = some
                    .iter()
                    .filter(|(node, _)| self.0.contains_key(node))
                    .map(|(node, _)| json!({"node": node}))
                    .collect();
                let set: Vec<Value> = some
                    .iter()
                    .filter_map(|(node, rule)| {
                        let rule = if (*rule)? { "include" } else { "exclude" };
                        Some(json!({"node": node, "rule": rule}))
                    })
                    .collect();
                json!({"remove": remove, "set": set})
            })
            .collect()
    }
}

/// `*` is any run of characters and `?` is one. Both sides are in lower case.
fn matches(pattern: &str, name: &[char]) -> bool {
    let pattern: Vec<char> = pattern.chars().collect();
    let (mut p, mut n, mut star) = (0, 0, None);
    while n < name.len() {
        match pattern.get(p) {
            Some('*') => {
                star = Some((p, n));
                p += 1;
            }
            Some(&character) if character == '?' || character == name[n] => {
                p += 1;
                n += 1;
            }
            _ => match star {
                Some((back, from)) => {
                    (p, n) = (back + 1, from + 1);
                    star = Some((back, from + 1));
                }
                None => return false,
            },
        }
    }
    pattern[p..].iter().all(|character| *character == '*')
}

/// What holds at a folder, as the choices at and above it say.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Cover {
    Yes,
    No,
    /// A choice by type: the marks do not say it.
    Typed,
}

impl Cover {
    fn of(yes: bool) -> Self {
        if yes { Self::Yes } else { Self::No }
    }
}

fn above(covers: &HashMap<&str, Cover>, place: &str, root: Cover) -> Cover {
    let mut up = upwards(place).skip(1);
    up.find_map(|at| covers.get(at).copied()).unwrap_or(root)
}

/// The Embed marks that the stored choices amount to. `folders` are the folders of
/// the map that are marked, by place, with their keys.
///
/// Gives `embedded`, `not_embedded` and the places whose choice was made by type.
pub fn from_choices(
    choices: &Choices,
    folders: &BTreeMap<String, String>,
    apart: &HashSet<String>,
) -> (Vec<String>, Vec<String>, Vec<String>) {
    let (mut on, mut off, mut by_type) = (Vec::new(), Vec::new(), Vec::new());
    let root_typed = choices.typed(ROOT_KEY);
    let root = match choices.says(ROOT_KEY) {
        _ if root_typed => Cover::Typed,
        yes => Cover::of(yes == Some(true)),
    };
    let mut covers: HashMap<&str, Cover> = HashMap::new();
    // By the order of the places, a folder comes before what it holds.
    for (place, key) in folders {
        let typed = choices.typed(key) || (root_typed && parent(place).is_none());
        let cover = match choices.says(key) {
            _ if typed => Cover::Typed,
            Some(yes) => Cover::of(yes),
            None => above(&covers, place, root),
        };
        covers.insert(place, cover);
        if typed {
            by_type.push(place.clone());
        } else if cover != Cover::Typed {
            let yes = cover == Cover::Yes;
            if chain(&on, &off, place, apart) != yes {
                let list = if yes { &mut on } else { &mut off };
                list.push(place.clone());
            }
        }
    }
    (on, off, by_type)
}

/// What has to change in the choices on folders so that they say what the marks
/// say. Choices on files stay, and so do choices by type on folders that are marked.
pub fn changes(
    choices: &Choices,
    folders: &BTreeMap<String, String>,
    marks: &Marks,
    apart: &HashSet<String>,
) -> Changes {
    let mut desired: BTreeMap<&str, bool> = BTreeMap::new();
    let root = match choices.typed(ROOT_KEY) {
        true => Cover::Typed,
        false => Cover::No,
    };
    let mut covers: HashMap<&str, Cover> = HashMap::new();
    // Where a choice by type that holds at a folder was made. "" is the home folder.
    let mut made: HashMap<&str, &str> = HashMap::new();
    for (place, key) in folders {
        let above_at = upwards(place)
            .skip(1)
            .find_map(|at| covers.get(at).map(|cover| (at, *cover)));
        let above = above_at.map_or(root, |(_, cover)| cover);
        let source = above_at.and_then(|(at, _)| made.get(at).copied());
        let source = source.unwrap_or("");
        let want = chain(&marks.embedded, &marks.not_embedded, place, apart);
        let named = |list: &[String]| list.iter().any(|entry| entry == place);
        // Below a choice by type only what the marks name is set.
        let rule = if choices.typed(key) {
            None
        } else if above == Cover::Typed {
            // A folder that takes nothing from above, and all below it, takes no
            // choice by type from there either.
            let shut = !want
                && upwards(place)
                    .take_while(|at| *at != source)
                    .any(|at| own(at, apart));
            (shut || named(&marks.embedded) || named(&marks.not_embedded)).then_some(want)
        } else {
            (want != (above == Cover::Yes)).then_some(want)
        };
        let cover = match rule {
            _ if choices.typed(key) => Cover::Typed,
            Some(yes) => Cover::of(yes),
            None => above,
        };
        covers.insert(place, cover);
        if cover == Cover::Typed {
            let from = if choices.typed(key) { place } else { source };
            made.insert(place, from);
        }
        if let Some(rule) = rule {
            desired.insert(key, rule);
        }
    }
    let marked: HashSet<&str> = folders.values().map(String::as_str).collect();
    let mut changes: Changes = choices
        .0
        .iter()
        .filter(|(node, held)| !held.file && !desired.contains_key(node.as_str()))
        // The choice by type of the home folder stays as it is.
        .filter(|(node, _)| {
            !choices.typed(node) || (node.as_str() != ROOT_KEY && !marked.contains(node.as_str()))
        })
        .map(|(node, _)| (node.clone(), None))
        .collect();
    changes.extend(
        desired
            .into_iter()
            .filter(|(node, rule)| choices.says(node) != Some(*rule))
            .map(|(node, rule)| (node.to_owned(), Some(rule))),
    );
    changes
}
