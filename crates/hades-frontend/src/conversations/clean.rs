//! Private paths and secrets out of a text, before anything else is done with it (g16).
//!
//! The order is fixed: private paths, the values of the secret files that the settings
//! name, known shapes, and long random strings beside a word such as `token`. This is a
//! net and not a promise: a password in plain words looks like any other word. Where a
//! rule is in doubt it takes out more than it must.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::ops::{AddAssign, Range};
use std::os::unix::fs::MetadataExt;
use std::path::{Component, Path, PathBuf};
use std::sync::{LazyLock, Mutex};

use anyhow::Context;
use base64::Engine;
use base64::engine::general_purpose::{STANDARD, STANDARD_NO_PAD, URL_SAFE_NO_PAD};
use regex::{Captures, Regex};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::map::settings::Settings;
use crate::mcp_client::{check_not_writable, check_owner, effective_user, read_checked};

/// A pattern of this file, made once.
macro_rules! pattern {
    ($text:expr) => {
        LazyLock::new(|| Regex::new($text).expect("a pattern of this file"))
    };
}

const REMOVED: &str = "[secret removed]";
const PRIVATE_FILE: &str = "[private file]";
/// A shorter value stands inside ordinary words, which would go with it.
const MIN_SECRET: usize = 8;
/// The most that is read of one secret file.
const MAX_SECRET_FILE: u64 = 64 * 1024;
/// How far behind its word a random string is looked for, in characters.
const NEAR: usize = 40;
/// The longest path that is looked for between quotes, as the system allows it.
const MAX_PATH: usize = 4096;
/// How many bytes beside a path are kept with it.
pub(crate) const AROUND_PATH: usize = 500;
/// How often the rules go over one text at the most.
const MAX_ROUNDS: u32 = 4;
/// Signs that quote a path or a value.
const MARKS: [char; 3] = ['"', '\'', '`'];

/// What was taken out of a text.
#[cfg_attr(test, derive(Debug))]
#[derive(Default, Clone)]
pub(crate) struct Finds {
    /// Values of the secret files.
    pub(crate) named: u64,
    pub(crate) shapes: u64,
    pub(crate) random: u64,
    pub(crate) private_paths: u64,
    /// The pieces of the cleaned text that hold a path. [`Cleaner::names_private`]
    /// says of each whether it names a folder that became private since. They stay on
    /// this computer.
    pub(crate) folders: BTreeSet<String>,
}

impl AddAssign for Finds {
    fn add_assign(&mut self, other: Self) {
        self.named += other.named;
        self.shapes += other.shapes;
        self.random += other.random;
        self.private_paths += other.private_paths;
        self.folders.extend(other.folders);
    }
}

/// What the settings took out of one text: places in it, and never what stood there. It
/// is kept, so that a secret that is rotated or a folder that is gone does not bring the
/// words back.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Cut {
    /// Hash over the length and what is left of the text. So it says nothing about what
    /// was taken out, also when that was the whole text.
    pub(crate) rest: String,
    /// Offset and length in bytes, in order.
    private: Vec<(usize, usize)>,
    secrets: Vec<(usize, usize)>,
}

impl Cut {
    /// `found` says of each place whether it is a private path. Places that overlap are
    /// one.
    fn new(text: &str, mut found: Vec<(Range<usize>, bool)>) -> Self {
        found.sort_by_key(|(place, _)| place.start);
        let mut whole: Vec<(Range<usize>, bool)> = Vec::new();
        for (place, private) in found {
            match whole.last_mut() {
                Some((last, is_private)) if place.start < last.end => {
                    last.end = last.end.max(place.end);
                    *is_private |= private;
                }
                _ => whole.push((place, private)),
            }
        }
        let mut cut = Self::default();
        for (place, private) in whole {
            let list = if private {
                &mut cut.private
            } else {
                &mut cut.secrets
            };
            list.push((place.start, place.len()));
        }
        if !cut.is_empty() {
            cut.rest = cut.rest_of(text).unwrap_or_default();
        }
        cut
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.private.is_empty() && self.secrets.is_empty()
    }

    fn places(&self) -> Vec<(Range<usize>, bool)> {
        let of = |list: &[(usize, usize)], private: bool| {
            let place = |&(at, length): &(usize, usize)| (at..at.saturating_add(length), private);
            list.iter().map(place).collect::<Vec<_>>()
        };
        let mut places = of(&self.private, true);
        places.extend(of(&self.secrets, false));
        places.sort_by_key(|(place, _)| place.start);
        places
    }

    /// The pieces between the places, or `None` when the text has no such places.
    fn pieces<'a>(&self, text: &'a str) -> Option<Vec<&'a str>> {
        let mut at = 0;
        let mut pieces = Vec::new();
        for (place, _) in self.places() {
            pieces.push(text.get(at..place.start)?);
            text.get(place.clone())?;
            at = place.end;
        }
        pieces.push(text.get(at..)?);
        Some(pieces)
    }

    fn rest_of(&self, text: &str) -> Option<String> {
        let mut hash = Sha256::new();
        hash.update(text.len().to_be_bytes());
        for piece in self.pieces(text)? {
            hash.update(piece.len().to_be_bytes());
            hash.update(piece);
        }
        Some(hash.finalize().iter().map(|b| format!("{b:02x}")).collect())
    }

    /// Whether this is about the text as it is now.
    pub(crate) fn fits(&self, text: &str) -> bool {
        self.rest_of(text).is_some_and(|rest| rest == self.rest)
    }

    fn apply(&self, text: &str) -> String {
        let mut left = String::with_capacity(text.len());
        let mut at = 0;
        for (place, private) in self.places() {
            left.push_str(&text[at..place.start]);
            left.push_str(if private { PRIVATE_FILE } else { REMOVED });
            at = place.end;
        }
        left.push_str(&text[at..]);
        left
    }
}

/// Holds the values of the secret files, in memory alone. So it has no `Debug`.
pub(crate) struct Cleaner {
    /// The home folder as it was given, and with its links followed.
    roots: Vec<PathBuf>,
    /// The same as a project folder of Claude Code is named: `-home-ann`.
    dashed: Vec<String>,
    private: Vec<String>,
    closed: Vec<String>,
    open: Vec<String>,
    /// A private or closed folder in one of its spellings.
    paths: Option<Regex>,
    /// A way below the home folder that goes up again on the way.
    detours: Regex,
    /// Every form of every value, the longest first.
    values: Vec<String>,
    /// Device and inode of the private and closed folders: a mount can show one of them
    /// at another place.
    marked: HashSet<(u64, u64)>,
    /// What [`Cleaner::is_marked_on_disk`] found, by folder.
    seen: Mutex<HashMap<PathBuf, bool>>,
}

impl Cleaner {
    /// Reads the secret files that the settings name. One that is not there or is in
    /// doubt stops the run, and an error names it by its number.
    pub(crate) fn new(root: &Path, settings: &Settings) -> anyhow::Result<Self> {
        let mut roots = vec![root.to_path_buf()];
        let real = crate::map::absolute(root)?;
        if real != root {
            roots.push(real);
        }
        let mut values = BTreeSet::new();
        for (index, entry) in settings.secrets.iter().enumerate() {
            let number = index + 1;
            let found = values_of(&root.join(entry))
                .with_context(|| format!("the settings: entry {number} of secrets"))?;
            values.extend(found.iter().flat_map(|value| forms(value)));
        }
        let mut values: Vec<String> = values.into_iter().collect();
        values.sort_by_key(|value| std::cmp::Reverse(value.len()));

        let dashed: Vec<String> = roots.iter().map(|root| dashes(root)).collect();
        let mut hidden: Vec<&String> = settings.private.iter().chain(&settings.closed).collect();
        hidden.sort_by_key(|entry| std::cmp::Reverse(entry.len()));
        let home = home_spellings(&roots);
        let paths = match hidden.is_empty() {
            true => None,
            false => {
                let below: Vec<String> = hidden.iter().map(|entry| spelling(entry)).collect();
                let below = below.join("|");
                let project: Vec<String> = dashed
                    .iter()
                    .flat_map(|root| hidden.iter().map(move |entry| (root, entry)))
                    .map(|(root, entry)| format!("{root}{}", dashes(&Path::new("/").join(entry))))
                    .collect();
                let project = project.join("|");
                Some(Regex::new(&format!(
                    r#"(?P<full>(?:{home}){SLASH}(?:{below}))|(?P<project>{project})|(?:(?:\.|[abciow])/(?:\\{{0,4}}["'])?)?(?P<bare>{below})"#
                ))?)
            }
        };
        let step = r#"(?:[^\s"'`<>|]|"[^"\r\n]*"|'[^'\r\n]*')"#;
        let detours = format!(r"(?:{home}){SLASH}{step}*?\.\.{step}*");
        let marked = settings.private.iter().chain(&settings.closed);
        let marked = marked.filter_map(|entry| root.join(entry).metadata().ok());
        let marked = marked.map(|meta| (meta.dev(), meta.ino())).collect();
        Ok(Self {
            roots,
            dashed,
            private: settings.private.clone(),
            closed: settings.closed.clone(),
            open: settings.open.clone(),
            paths,
            detours: Regex::new(&detours)?,
            values,
            marked,
            seen: Mutex::default(),
        })
    }

    /// The text without private paths and without the secrets that are recognized.
    #[cfg(test)]
    pub(crate) fn clean(&self, text: &str) -> (String, Finds) {
        let (text, finds, _) = self.clean_again(text, None);
        (text, finds)
    }

    /// The same with what an earlier run took out of this text, and what the settings
    /// take out of it by now. A `held` that does not fit the text counts for
    /// nothing here, so the caller leaves such a text out.
    pub(crate) fn clean_again(&self, text: &str, held: Option<&Cut>) -> (String, Finds, Cut) {
        let held = held.filter(|held| held.fits(text));
        let mut found = held.map(Cut::places).unwrap_or_default();
        found.extend(self.private_places(text).into_iter().map(|at| (at, true)));
        for value in &self.values {
            let places = text.match_indices(value.as_str());
            found.extend(places.map(|(at, value)| (at..at + value.len(), false)));
        }
        let mut cut = Cut::new(text, found);
        let mut rounds = 0;
        loop {
            rounds += 1;
            let (cleaned, mut finds, late) = self.without_shapes(cut.apply(text));
            finds.private_paths += cut.private.len() as u64;
            finds.named = cut.secrets.len() as u64;
            // A private path that stood alone only after something else went. Its place is
            // kept too, and the rules go over the text once more, so that the next run
            // comes to the same text.
            let mut more = cut.places();
            for name in &late {
                let places = text.match_indices(name.as_str());
                more.extend(places.map(|(at, name)| (at..at + name.len(), true)));
            }
            let more = Cut::new(text, more);
            if more == cut || rounds == MAX_ROUNDS {
                return (cleaned, finds, cut);
            }
            cut = more;
        }
    }

    /// What needs no settings, and the private paths that show only then: how many are in
    /// the finds, and their names are given back.
    fn without_shapes(&self, mut text: String) -> (String, Finds, Vec<String>) {
        let mut finds = Finds::default();
        for step in [
            without_known_shapes,
            without_values_below,
            without_keyed_values,
        ] {
            let count;
            (text, count) = step(&text);
            finds.shapes += count;
        }
        (text, finds.random) = without_random_strings(&text);
        let mut late = Vec::new();
        for _ in 0..2 {
            let places = self.private_places(&text);
            if places.is_empty() {
                break;
            }
            finds.private_paths += places.len() as u64;
            let names = places.iter().map(|place| &text[place.clone()]);
            let names = names.flat_map(|name| name.split(REMOVED));
            let names = names.flat_map(|name| name.split(PRIVATE_FILE));
            late.extend(
                names
                    .filter(|name| self.names_private(name))
                    .map(str::to_owned),
            );
            let places = places.into_iter().map(|place| (place, true)).collect();
            text = Cut::new(&text, places).apply(&text);
        }
        let pieces = self.pieces_with_a_path(&text);
        finds.folders = pieces.into_iter().map(|at| text[at].to_string()).collect();
        (text, finds, late)
    }

    /// Whether a text names a private or closed folder by one of its spellings.
    pub(crate) fn names_private(&self, text: &str) -> bool {
        !self.private_places(text).is_empty()
    }

    /// Whether nothing of a conversation in this folder is sent: the folder is private
    /// or closed, or it is hidden and the settings do not open it, as on the map. Where
    /// a link leads counts too. A folder outside the home folder is not withheld.
    pub(crate) fn is_withheld(&self, path: &Path) -> bool {
        if !path.is_absolute() {
            return true;
        }
        let real = crate::map::absolute(path).unwrap_or_else(|_| path.to_path_buf());
        let by_name = [straight(path), straight(&real)].iter().any(|path| {
            let below = self
                .roots
                .iter()
                .find_map(|root| path.strip_prefix(root).ok());
            below.is_some_and(|below| self.hides(below))
        });
        by_name || self.is_marked_on_disk(&real)
    }

    /// Whether this folder, or one above it, is a private or closed one under another
    /// name. The limit: a mount of a folder deeper inside is not seen.
    fn is_marked_on_disk(&self, path: &Path) -> bool {
        let Ok(mut seen) = self.seen.lock() else {
            return true;
        };
        path.ancestors().any(|at| {
            if let Some(known) = seen.get(at) {
                return *known;
            }
            let meta = at.metadata();
            let marked = meta.is_ok_and(|meta| self.marked.contains(&(meta.dev(), meta.ino())));
            seen.insert(at.to_path_buf(), marked);
            marked
        })
    }

    /// Whether the settings name this folder, or one above it, as private or closed.
    pub(crate) fn is_marked(&self, path: &Path) -> bool {
        let real = crate::map::absolute(path).unwrap_or_else(|_| path.to_path_buf());
        let by_name = [straight(path), straight(&real)].iter().any(|path| {
            let mut below = self
                .roots
                .iter()
                .filter_map(|root| path.strip_prefix(root).ok());
            below.any(|below| {
                let mut entries = self.private.iter().chain(&self.closed);
                entries.any(|entry| below.starts_with(entry))
            })
        });
        by_name || self.is_marked_on_disk(&real)
    }

    /// Whether this is the home folder itself.
    pub(crate) fn is_home(&self, path: &Path) -> bool {
        self.roots.contains(&straight(path))
    }

    fn hides(&self, below: &Path) -> bool {
        let named = |list: &[String], at: &str| list.iter().any(|entry| entry == at);
        let mut at = String::new();
        // Below a hidden folder only what the settings open is open.
        let mut hidden = false;
        for part in below.components() {
            let part = part.as_os_str().to_string_lossy();
            if !at.is_empty() {
                at.push('/');
            }
            at.push_str(&part);
            if named(&self.private, &at) || named(&self.closed, &at) {
                return true;
            }
            hidden = (hidden || part.starts_with('.')) && !named(&self.open, &at);
        }
        hidden
    }

    /// Where private paths stand in a text. They can overlap.
    fn private_places(&self, text: &str) -> Vec<Range<usize>> {
        let Some(paths) = &self.paths else {
            return Vec::new();
        };
        let mut found: Vec<Range<usize>> = Vec::new();
        let mut quotes = Quotes::default();
        for detour in self.detours.find_iter(text) {
            let spelled = detour.as_str().trim_end_matches(PATH_TAIL);
            if let Some(below) = self.leads_to_private(spelled) {
                let known = detour.start() + spelled.len();
                let open = quotes.at(text, known);
                found.push(detour.start()..end_of_path(text, detour.start(), known, open, below));
            }
        }
        let mut quotes = Quotes::default();
        let mut at = 0;
        while let Some(captures) = paths.captures_at(text, at) {
            let all = captures.get_match();
            if is_a_folder(text, &captures) {
                let open = quotes.at(text, all.end());
                at = end_of_path(text, all.start(), all.end(), open, false);
                found.push(all.start()..at);
            } else {
                at = all.start() + text[all.start()..].chars().next().map_or(1, char::len_utf8);
            }
        }
        found
    }

    /// Whether a way with `..` in it leads to a private folder, and then whether it goes
    /// on below that.
    fn leads_to_private(&self, spelled: &str) -> Option<bool> {
        let plain = spelled
            .replace(['\\', '"', '\''], "")
            .replace("%2F", "/")
            .replace("%2f", "/");
        let below = self
            .roots
            .iter()
            .find_map(|root| plain.strip_prefix(root.to_str()?))
            .or_else(|| plain.split_once('/').map(|(_, below)| below))?;
        let below = straight(&Path::new("/").join(below.trim_start_matches('/')));
        let below = below.strip_prefix("/").unwrap_or(&below);
        let mut hidden = self.private.iter().chain(&self.closed);
        let entry = hidden.find(|entry| below.starts_with(entry))?;
        Some(below != Path::new(entry))
    }

    /// Where a text holds a path, each time with the four words before and behind it: the
    /// name of a folder can hold spaces.
    pub(crate) fn pieces_with_a_path(&self, text: &str) -> Vec<Range<usize>> {
        const WORDS: usize = 4;
        let mut pieces: Vec<Range<usize>> = Vec::new();
        let mut line_start = 0;
        for line in text.split_inclusive('\n') {
            let mut words: Vec<Range<usize>> = Vec::new();
            let mut at = line_start;
            for word in line.trim_end_matches(['\r', '\n']).split(' ') {
                words.push(at..at + word.len());
                at += word.len() + 1;
            }
            let mut open: Option<Range<usize>> = None;
            for (index, place) in words.iter().enumerate() {
                let word = &text[place.clone()];
                let holds_one = word.contains(['/', '~'])
                    || word.contains("%2F")
                    || word.contains("%2f")
                    || self.dashed.iter().any(|root| word.contains(root));
                if !holds_one {
                    continue;
                }
                // A word can be as long as a file in base64.
                let around = widened(text, place, AROUND_PATH);
                let first = words[index.saturating_sub(WORDS)].start.max(around.start);
                let last = words[(index + WORDS).min(words.len() - 1)].end;
                let last = last.min(around.end);
                open = match open {
                    Some(open) if first <= open.end + 1 => Some(open.start..last),
                    done => {
                        pieces.extend(done);
                        Some(first..last)
                    }
                };
            }
            pieces.extend(open);
            line_start += line.len();
        }
        pieces
    }
}

/// A place with up to so many bytes more on both sides.
pub(crate) fn widened(text: &str, place: &Range<usize>, by: usize) -> Range<usize> {
    let mut start = place.start.saturating_sub(by);
    let mut end = (place.end + by).min(text.len());
    while !text.is_char_boundary(start) {
        start -= 1;
    }
    while !text.is_char_boundary(end) {
        end += 1;
    }
    start..end
}

/// Which quote is open at a place of a line. It goes through a text once, forward.
#[derive(Default)]
struct Quotes {
    at: usize,
    open: Option<Quote>,
    slashes: usize,
    before: Option<char>,
}

#[derive(Clone, Copy)]
struct Quote {
    sign: char,
    /// The backslashes before it, as in a text inside JSON.
    slashes: usize,
    at: usize,
}

impl Quotes {
    fn at(&mut self, text: &str, to: usize) -> Option<Quote> {
        while self.at < to {
            let Some(c) = text[self.at..].chars().next() else {
                break;
            };
            self.step(text, c);
        }
        self.open
    }

    /// Goes on by one character, and says whether it closed the open quote.
    fn step(&mut self, text: &str, c: char) -> bool {
        let at = self.at;
        self.at += c.len_utf8();
        if c == '\\' {
            self.slashes += 1;
            return false;
        }
        let slashes = std::mem::take(&mut self.slashes);
        let before = self.before.replace(c);
        if matches!(c, '\n' | '\r') {
            self.open = None;
            return false;
        }
        if !MARKS.contains(&c) {
            return false;
        }
        // In "Ann's" it is an apostrophe.
        let word = |c: Option<char>| c.is_some_and(char::is_alphanumeric);
        match self.open {
            Some(open) if open.sign == c && open.slashes == slashes => {
                let closes = c != '\'' || !word(text[self.at..].chars().next());
                if closes {
                    self.open = None;
                }
                closes
            }
            None if c != '\'' || !word(before) => {
                self.open = Some(Quote {
                    sign: c,
                    slashes,
                    at,
                });
                false
            }
            _ => false,
        }
    }
}

/// Signs at the end of a path that belong to the sentence.
const PATH_TAIL: [char; 11] = ['.', ',', ';', ':', '!', '?', ')', ']', '}', '*', '_'];

/// A slash as a path in a text can hold it: also doubled, JSON-escaped or URL-encoded,
/// and with the quotes of a shell beside it, as in `"$HOME"/'My Notes'`.
const SLASH: &str = r#"(?:(?:\\{0,4}["'])?(?:\\{0,4}/(?:\.?/)*|%2[Ff])(?:\\{0,4}["'])?)"#;

/// A path as Claude Code names a project's folder by it: with a dash for each
/// character that is no letter and no digit.
fn dashes(path: &Path) -> String {
    let path = path.to_string_lossy();
    let plain = |c: char| if c.is_ascii_alphanumeric() { c } else { '-' };
    path.chars().map(plain).collect()
}

/// The pattern of a path without its first slash, in each spelling of a name.
fn spelling(path: &str) -> String {
    let name = |name: &str| -> String {
        name.chars()
            .map(|c| match c {
                ' ' => r"(?:\\{0,4} |%20|\+|\\{1,4}u0020)".to_string(),
                c if c.is_alphanumeric() && c.is_ascii() => c.to_string(),
                c => {
                    let mut utf8 = [0; 4];
                    let bytes = c.encode_utf8(&mut utf8).bytes();
                    let encoded: String = bytes.map(|b| format!("%{b:02X}")).collect();
                    let plain = regex::escape(&c.to_string());
                    let mut units = [0; 2];
                    let units = c.encode_utf16(&mut units).iter();
                    let json: String = units.map(|u| format!(r"\\{{1,4}}u{u:04x}")).collect();
                    format!(r"(?:\\{{0,4}}{plain}|(?i:{encoded})|(?i:{json}))")
                }
            })
            .collect()
    };
    let parts: Vec<String> = path.split('/').map(name).collect();
    parts.join(SLASH)
}

/// The pattern of every way to write the home folder. Any variable counts as one: in
/// `$PWD/Secret` nobody can see where it leads.
fn home_spellings(roots: &[PathBuf]) -> String {
    let mut all = Vec::new();
    for root in roots {
        let root = root.to_string_lossy();
        all.push(format!(
            r"(?:\\{{0,4}}/(?:\.?/)*|%2[Ff]){}{}",
            // `tar` writes a path without its first slash.
            if root.matches('/').count() > 1 {
                "?"
            } else {
                ""
            },
            spelling(root.trim_matches('/'))
        ));
        if let Some(name) = root.rsplit('/').next().filter(|name| !name.is_empty()) {
            all.push(format!("~{}", spelling(name)));
        }
    }
    all.push(
        r"(?:~|%7[Ee])[+-]?|\$(?:env:)?[A-Za-z0-9_]+|\$\{[^{}\s]{0,80}\}|\$\([^()\r\n]{0,80}\)|`pwd`"
            .into(),
    );
    all.join("|")
}

/// Without `.` and `..`, by the words of the path alone.
fn straight(path: &Path) -> PathBuf {
    let mut straight = PathBuf::new();
    for part in path.components() {
        match part {
            Component::CurDir => {}
            Component::ParentDir => {
                straight.pop();
            }
            part => straight.push(part),
        }
    }
    straight
}

/// Whether a match of the path pattern is the folder, and no other with a like name.
fn is_a_folder(text: &str, found: &Captures) -> bool {
    let all = found.get_match();
    let behind = &text[all.end()..];
    let mut next = behind.chars();
    let first = next.next();
    if found.name("project").is_some() {
        return !first.is_some_and(char::is_alphanumeric);
    }
    // The end of an emphasis in Markdown.
    let emphasis = behind.trim_start_matches('_');
    let ends = emphasis.len() < behind.len()
        && !emphasis.starts_with(|c: char| c.is_alphanumeric() || c == '-');
    let goes_on = match first {
        Some('_') if ends => false,
        Some('.') => next.next().is_some_and(char::is_alphanumeric),
        Some(c) => c.is_alphanumeric() || matches!(c, '_' | '-'),
        None => false,
    };
    if goes_on {
        return false;
    }
    let Some(bare) = found.name("bare") else {
        return true;
    };
    // `Secret` alone is a word. With a slash behind it or in it, it is a path below the
    // home folder, unless another folder stands before it.
    let slash = |text: &str| slash_of(text) > 0;
    let quoted = behind.trim_start_matches('\\').strip_prefix(['"', '\'']);
    let before = text[..all.start()].trim_end_matches('_');
    let escape = ["\\n", "\\r", "\\t"]
        .iter()
        .any(|end| before.ends_with(end));
    // A removed line of a diff begins with a dash.
    let line = before.strip_suffix('-');
    let removed_line = line.is_some_and(|line| line.is_empty() || line.ends_with('\n'));
    let apart = |c: char| !c.is_alphanumeric() && !matches!(c, '_' | '-' | '.' | '/' | '~' | '\\');
    (bare.as_str().contains(['/', '%']) || slash(behind) || quoted.is_some_and(slash))
        && (escape || removed_line || before.chars().next_back().is_none_or(apart))
}

/// How long the slash is that a text begins with, and 0 when it begins with none.
fn slash_of(text: &str) -> usize {
    let bare = text.trim_start_matches('\\');
    if bare.starts_with('/') {
        text.len() - bare.trim_start_matches('/').len()
    } else if bare.len() == text.len() && (text.starts_with("%2F") || text.starts_with("%2f")) {
        3
    } else {
        0
    }
}

/// Where a path ends that begins at `start`, and of which `known` ends its folder, or a
/// name `below` it. `open` is the quote that is open there.
///
/// Between quotes it ends with them. Otherwise nobody can see where a name with spaces
/// ends, so what is below the folder goes to the end of the line, or to a sign that is
/// in no name.
fn end_of_path(text: &str, start: usize, known: usize, open: Option<Quote>, below: bool) -> usize {
    let mut at = known;
    if let Some(open) = open {
        let mut quotes = Quotes {
            at,
            open: Some(open),
            slashes: 0,
            before: None,
        };
        let limit = text.len().min(known + MAX_PATH);
        let mut closed = None;
        while quotes.at < limit && quotes.open.is_some() {
            let Some(c) = text[quotes.at..].chars().next() else {
                break;
            };
            if quotes.step(text, c) {
                closed = Some(quotes.at);
            }
        }
        if let Some(end) = closed {
            if slash_of(&text[end..]) == 0 {
                return match open.at >= start {
                    true => end,
                    false => end - open.sign.len_utf8() - open.slashes,
                };
            }
            at = end;
        }
    }
    let rest = &text[at..];
    if !below {
        let slash = slash_of(rest);
        let behind = rest[slash..].chars().next();
        let names_more = behind
            .is_some_and(|c| !c.is_whitespace() && !matches!(c, ')' | ']' | '}' | ',' | ';' | '`'));
        if slash == 0 || !names_more {
            return at + slash;
        }
    }
    let end = rest.find(['\n', '\r', '<', '>', '|', '`']);
    end.map_or(text.len(), |end| at + end)
}

/// The secrets of a file. Of each line that is no comment: the line, the value alone of
/// a line with a name and a value, with and without what can stand behind it, and the
/// password of an address. A line of another form gives each of its longer words too.
fn values_of(path: &Path) -> anyhow::Result<Vec<String>> {
    static NAMED: LazyLock<Regex> =
        pattern!(r#"^(?:\$env:)?["']?[A-Za-z_][A-Za-z0-9_. -]*["']?\s*(?::=|=>|[=:])\s*(.*)$"#);
    static ADDRESS: LazyLock<Regex> = pattern!(r#"://[^\s/:@"']*:([^\s"]+)@"#);
    // What announces a value of a later line.
    static EMPTY: LazyLock<Regex> = pattern!(r#"^(?:[|>][+-]?[0-9]?|""|'')?$"#);
    let check = |meta: &std::fs::Metadata| {
        check_owner(path, meta.uid(), effective_user())?;
        check_not_writable(path, meta, 0o600)
    };
    // The cause names the place, which can be private, so it is left out.
    let bytes = read_checked(path, MAX_SECRET_FILE, check).ok().flatten();
    let bytes = bytes.context(
        "it cannot be read. It needs to be a regular file of at most 64 KiB, owned by this \
         user or root, that no other user can write",
    )?;
    let text = String::from_utf8(bytes)
        .ok()
        .context("it is not UTF-8 text")?;
    let text = text.trim_start_matches('\u{feff}');
    let first = text.trim_start().lines().next().unwrap_or_default().trim();
    let is_section = |line: &str| {
        line.starts_with('[') && line.ends_with(']') && !line.contains(['"', '\'', ','])
    };
    anyhow::ensure!(
        !first.starts_with('{') && (!first.starts_with('[') || is_section(first) && first != "[]"),
        "it holds JSON. A secret file has one value on each line, or a name and a value"
    );
    let mut values: Vec<String> = Vec::new();
    let mut in_key = false;
    for (line, number) in text.lines().map(str::trim).zip(1..) {
        // The lines of a key are values. The last one can be short.
        if line.starts_with("-----") {
            in_key = line.contains("BEGIN");
            continue;
        }
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let bare = line.strip_prefix("- ").unwrap_or(line).trim_start();
        // What the line holds as its secrets. None of them may be short.
        let mut cores: Vec<String> = Vec::new();
        // Further values of the line. A short one is left, and no other.
        let mut listed: Vec<String> = Vec::new();
        let is_a_name = |value: &String| is_announcing(value);
        for found in ADDRESS.captures_iter(bare) {
            cores.push(found[1].to_string());
        }
        // The end of a base64 text looks like a name with nothing behind it.
        let named = NAMED
            .captures(bare)
            .and_then(|found| Some(found.get(1)?.as_str()))
            .filter(|value| value.is_empty() || !value.chars().all(|c| c == '='));
        let mut more: Vec<String> = vec![line.to_string(), bare.to_string()];
        match named {
            Some(value) if EMPTY.is_match(value) => {
                if !bare.ends_with('=') || names_a_secret(bare.trim_end_matches('=')) {
                    continue;
                }
                more.push(bare.trim_end_matches('=').to_string());
            }
            Some(value) => {
                let (core, quoted) = core_of(value);
                if !quoted {
                    more.extend(core.split_whitespace().map(str::to_string));
                }
                more.extend(core.split(':').map(str::to_string));
                let (named, others) = values_inside(value);
                anyhow::ensure!(!others.iter().any(is_a_name), "{}", names_only(number));
                cores.extend(named);
                listed = others;
                more.extend([value.to_string(), without_escapes(core)]);
                cores.push(core.to_string());
            }
            None => {
                let (core, _) = core_of(bare);
                // `machine h login ann password x`, and `host:port:database:user:password`.
                let mut words = core.split_whitespace();
                while let Some(word) = words.next() {
                    if is_announcing(word) {
                        cores.extend(words.next().map(str::to_string));
                    }
                }
                cores.push(core.to_string());
                more.extend(bare.split_whitespace().map(str::to_string));
                let parts = bare.split(|c: char| c.is_whitespace() || "=:,;\"'<>".contains(c));
                more.extend(parts.map(str::to_string));
            }
        }
        let fields: Vec<&str> = bare.split(':').collect();
        if let [_, port, _, _, password] = fields[..]
            && (port == "*" || port.parse::<u16>().is_ok())
        {
            cores.push(password.to_string());
        }
        let short = |value: &String| value.chars().count() < MIN_SECRET;
        if cores.iter().any(short) {
            if in_key || is_section(line) {
                continue;
            }
            anyhow::bail!(
                "line {number} holds a value of fewer than {MIN_SECRET} characters. It would \
                 be taken out of ordinary words too. A secret file holds secrets alone"
            );
        }
        anyhow::ensure!(!cores.iter().any(is_a_name), "{}", names_only(number));
        let decoded: Vec<String> = cores.iter().filter_map(|core| from_percent(core)).collect();
        // A word such as `password` has to stay: the rules behind this one look for it.
        more.retain(|value| !short(value) && !names_a_secret(value.trim_matches([':', '='])));
        // The name of a secret, such as `DB_PASSWORD`, has to stay too. But here it can be
        // the secret itself, so the line is refused and no value is left out in silence.
        listed.retain(|value| !short(value));
        anyhow::ensure!(
            !listed.iter().any(|value| has_the_form_of_a_name(value)),
            "{}",
            names_only(number)
        );
        values.extend(cores.into_iter().chain(decoded).chain(listed).chain(more));
    }
    anyhow::ensure!(!values.is_empty(), "it holds no value");
    Ok(values)
}

/// Why a line is refused whose value is a word such as `password`. That word is not in
/// the message, because it can be the secret.
fn names_only(number: usize) -> String {
    format!(
        "line {number} holds as its value a word that people write for a secret. Taken out of \
         ordinary text it would hide other secrets less well, so it cannot be protected. \
         Change that secret, or take the line out"
    )
}

/// The values inside a value: the ones behind a name such as `password` in a `DSN` or a
/// map, and then the elements of a list and what other names of the line hold.
fn values_inside(value: &str) -> (Vec<String>, Vec<String>) {
    static PAIR: LazyLock<Regex> = pattern!(
        r#"([A-Za-z_][A-Za-z0-9_.-]*)["']?\s*[=:]\s*(?:"([^"]+)"|'([^']+)'|([^\s;,&{}\[\]"']+))"#
    );
    let (mut named, mut others) = (Vec::new(), Vec::new());
    for pair in PAIR.captures_iter(value) {
        let one = (2..5).find_map(|at| pair.get(at)).map(|one| one.as_str());
        let one = one.unwrap_or_default().to_string();
        match names_a_secret(&pair[1]) {
            true => named.push(one),
            // `export A=x B=y` has values, and `host=x` in a `DSN` has none.
            false if pair[1].chars().all(|c| !c.is_lowercase()) => others.push(one),
            false => {}
        }
    }
    if let Some(list) = value.trim().strip_prefix('[') {
        let elements = list.split([',', ']']).map(|one| core_of(one).0.to_string());
        others.extend(elements);
    }
    (named, others)
}

/// A value without its quotes, or without the comment and the signs behind it, and
/// whether it had quotes.
fn core_of(value: &str) -> (&str, bool) {
    let value = value.trim_start_matches(['=', '>']).trim();
    if let Some(quote) = value.chars().next().filter(|c| MARKS.contains(c)) {
        let inner = &value[1..];
        let mut escaped = false;
        let end = inner.char_indices().find(|(_, c)| {
            let ends = *c == quote && !escaped;
            escaped = *c == '\\' && !escaped;
            ends
        });
        return (end.map_or(inner, |(end, _)| &inner[..end]), true);
    }
    let end = value
        .match_indices('#')
        .find(|(at, _)| value[..*at].ends_with(char::is_whitespace))
        .map_or(value.len(), |(at, _)| at);
    (value[..end].trim_end().trim_end_matches([';', ',']), false)
}

/// What a program reads where a backslash stands before a sign.
fn without_escapes(value: &str) -> String {
    let mut plain = String::with_capacity(value.len());
    let mut signs = value.chars();
    while let Some(c) = signs.next() {
        plain.push(match c {
            '\\' => signs.next().unwrap_or(c),
            c => c,
        });
    }
    plain
}

/// The text of a URL-encoded value, when it is one.
fn from_percent(value: &str) -> Option<String> {
    if !value.contains('%') {
        return None;
    }
    let mut bytes = Vec::new();
    let mut rest = value.as_bytes();
    while let [first, behind @ ..] = rest {
        let code = behind.get(..2).filter(|_| *first == b'%');
        let code = code.and_then(|code| std::str::from_utf8(code).ok());
        match code.and_then(|code| u8::from_str_radix(code, 16).ok()) {
            Some(byte) => {
                bytes.push(byte);
                rest = &behind[2..];
            }
            None => {
                bytes.push(*first);
                rest = behind;
            }
        }
    }
    let text = String::from_utf8(bytes).ok()?;
    (text.chars().count() >= MIN_SECRET).then_some(text)
}

/// Whether a word is no secret and says that the next one is.
fn is_announcing(word: &str) -> bool {
    static ALONE: LazyLock<Regex> = pattern!(
        r"^(?i)(?:pass|passwords?|passwd|passphrase|passcode|secrets?|tokens?|credentials?|authorization)[:=]?$"
    );
    ALONE.is_match(word)
}

/// Whether a word is a name such as `DB_PASSWORD`: letters alone, with a word of
/// [`WORD`] in it.
fn names_a_secret(name: &str) -> bool {
    static HAS: LazyLock<Regex> = pattern!(WORD);
    let letters = |c: char| c.is_ascii_alphabetic() || matches!(c, '_' | '-' | ' ' | '"' | '\'');
    is_announcing(name) || name.chars().all(letters) && HAS.is_match(name)
}

/// Whether a word has the form of the name of a secret, as `DB_PASSWORD` or `api_token`:
/// all capitals, or parts joined by `_`, with a secret word at its end.
fn has_the_form_of_a_name(word: &str) -> bool {
    static NAME: LazyLock<Regex> = pattern!(concat!(
        r"^(?:[A-Z0-9_]*(?:PASSWORD|PASSWD|PASSPHRASE|PASSCODE|SECRET|TOKEN|CREDENTIAL|_KEY",
        r"|APIKEY|PWD|_PSK|_PASS|_AUTH)S?",
        r"|(?:[A-Za-z0-9]+_)+(?i:password|passwd|passphrase|passcode|secret|token|credential",
        r"|key|pwd|psk|pass|auth)(?i:s)?)$",
    ));
    NAME.is_match(word)
}

/// A value as it is, as JSON, HTML, a shell and an address write it, in hexadecimal and in
/// base64, there also as the middle of a longer text.
fn forms(value: &str) -> BTreeSet<String> {
    let json = |text: &str| {
        let quoted = serde_json::Value::from(text).to_string();
        quoted[1..quoted.len() - 1].to_string()
    };
    let once = json(value);
    let ascii: String = once
        .chars()
        .map(|c| match c.is_ascii() {
            true => c.to_string(),
            false => {
                let mut units = [0; 2];
                let units = c.encode_utf16(&mut units).iter();
                units.map(|unit| format!("\\u{unit:04x}")).collect()
            }
        })
        .collect();
    let line = format!("{value}\n");
    let mut forms = BTreeSet::from([
        json(&once),
        once,
        ascii,
        percent(value, true),
        percent(value, false),
        percent(value, true).replace("%20", "+"),
        STANDARD.encode(value),
        STANDARD_NO_PAD.encode(value),
        URL_SAFE_NO_PAD.encode(value),
        // As `echo` writes it.
        STANDARD.encode(line),
    ]);
    let html = value
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;");
    for quote in ["&#39;", "&#x27;", "&apos;"] {
        forms.insert(html.replace('"', "&quot;").replace('\'', quote));
    }
    forms.insert(html);
    let escaped = |plain: fn(char) -> bool| -> String {
        let signs = value.chars().flat_map(|c| {
            let slash = (!plain(c)).then_some('\\');
            slash.into_iter().chain([c])
        });
        signs.collect()
    };
    forms.insert(escaped(|c| c.is_alphanumeric() || "_-./:=@%+,".contains(c)));
    forms.insert(escaped(|c| !"$`\"\\".contains(c)));
    forms.insert(value.replace('\'', "'\\''"));
    // As Go writes JSON.
    forms.insert(
        json(value)
            .replace('&', "\\u0026")
            .replace('<', "\\u003c")
            .replace('>', "\\u003e"),
    );
    let hex: String = value.bytes().map(|b| format!("{b:02x}")).collect();
    forms.insert(hex.to_uppercase());
    forms.insert(hex);
    // As in `Basic`, where a user name stands before it: three bytes give four signs, so
    // there are three ways to begin. The signs that hold bytes of others are left out.
    for before in 0..3_usize {
        let mut bytes = vec![0; before];
        bytes.extend(value.bytes());
        let whole = STANDARD_NO_PAD.encode(&bytes);
        let inner = &whole[(before * 8).div_ceil(6)..bytes.len() * 8 / 6];
        forms.insert(inner.replace('+', "-").replace('/', "_"));
        forms.insert(inner.to_string());
    }
    forms.insert(value.to_string());
    forms.retain(|form| form.chars().count() >= MIN_SECRET);
    forms
}

fn percent(value: &str, upper: bool) -> String {
    let encoded = |b: u8| match b {
        b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
            char::from(b).to_string()
        }
        _ if upper => format!("%{b:02X}"),
        _ => format!("%{b:02x}"),
    };
    value.bytes().map(encoded).collect()
}

/// Secrets that are known by their beginning, and the ones in an address, a header or the
/// call of a program.
fn without_known_shapes(text: &str) -> (String, u64) {
    // A word can stand right behind a URL-encoded sign or a JSON-escaped line end.
    const EDGE: &str = r"(?:\b|%[0-9A-Fa-f]{2}|\\[nrt])";
    /// One word of a command, or one text in quotes.
    const VALUE: &str = r#"(?:"[^"\r\n]*"|'[^'\r\n]*'|[^\s"'`;|&]+)"#;
    /// The rest of a command up to an option.
    const REST: &str = r"[^\r\n|;&]{0,80}?";
    static TOKENS: LazyLock<Regex> = pattern!(&format!(
        r"(?x)
        gh[opsur]_[A-Za-z0-9]{{16,}}
        | github_pat_[A-Za-z0-9_]{{16,}}
        | gl(?:pat|rt|dt|cbt|ptt|ft|soat|imt|agent|oas)-[A-Za-z0-9_.-]{{16,}}
        | xox[a-z]-[A-Za-z0-9-]{{10,}}
        | xapp-[A-Za-z0-9-]{{10,}}
        | hooks\.slack\.com/[a-z]+/[A-Za-z0-9/_-]{{10,}}
        | discord(?:app)?\.com/api/webhooks/[0-9]+/[A-Za-z0-9_-]+
        | hf_[A-Za-z0-9]{{16,}}
        | npm_[A-Za-z0-9]{{16,}}
        | pypi-[A-Za-z0-9_-]{{16,}}
        | rubygems_[A-Za-z0-9]{{16,}}
        | dckr_(?:pat|oat)_[A-Za-z0-9_-]{{16,}}
        | AIza[A-Za-z0-9_-]{{30,}}
        | ya29\.[A-Za-z0-9._-]{{16,}}
        | GOCSPX-[A-Za-z0-9_-]{{16,}}
        | {EDGE}1//0[A-Za-z0-9_-]{{20,}}
        | AGE-SECRET-KEY-1[A-Z0-9]{{16,}}
        | (?:AKIA|ASIA|ABIA|ACCA)[A-Z0-9]{{16}}
        | gl(?:sa|c)_[A-Za-z0-9_+/=-]{{16,}}
        | whsec_[A-Za-z0-9+/=_-]{{16,}}
        | tskey-[A-Za-z0-9-]{{10,}}
        | hv[sbr]\.[A-Za-z0-9_-]{{16,}}
        | do[opr]_v1_[A-Za-z0-9]{{16,}}
        | shp(?:at|ss|ca|pa)_[A-Za-z0-9]{{16,}}
        | sq0[a-z]{{3}}-[A-Za-z0-9_-]{{16,}}
        | sntry[su]_[A-Za-z0-9_+/=-]{{16,}}
        | pscale_[a-z]+_[A-Za-z0-9_.-]{{16,}}
        | lin_api_[A-Za-z0-9]{{16,}}
        | figd_[A-Za-z0-9_-]{{16,}}
        | PMAK-[A-Za-z0-9-]{{16,}}
        | nvapi-[A-Za-z0-9_-]{{16,}}
        | AT(?:ATT|BB|CTT)[A-Za-z0-9_=-]{{20,}}
        # A private key in base64.
        | LS0tLS1CRUdJTi[A-Za-z0-9+/=]{{16,}}
        | {EDGE}SG\.[A-Za-z0-9_-]{{16,}}\.[A-Za-z0-9_-]{{16,}}
        | {EDGE}(?:gsk|r8|ntn)_[A-Za-z0-9]{{16,}}
        | {EDGE}(?:xai|pplx)-[A-Za-z0-9_-]{{16,}}
        | {EDGE}(?:bot)?[0-9]{{8,10}}:AA[A-Za-z0-9_-]{{30,}}
        | {EDGE}[sr]k_(?:live|test)_[A-Za-z0-9]{{10,}}
        | {EDGE}sk-[A-Za-z0-9_-]{{16,}}
        | eyJ[A-Za-z0-9_-]{{8,}}\.[A-Za-z0-9_-]{{4,}}\.[A-Za-z0-9_-]*"
    ));
    static HEADER: LazyLock<Regex> = pattern!(concat!(
        r#"(?i)(?P<keep>authorization[*`"'\\]{0,4}[ \t]*[:=][ \t]*(?:\\?["'`])?)"#,
        r#"(?:(?:digest|aws4[a-z0-9-]*|hawk|oauth|signature)[ \t][^\r\n]*"#,
        r#"|(?:[a-z][a-z0-9-]*[ \t]+)?[^\s"'`\\]+)"#
    ));
    static SCHEME: LazyLock<Regex> =
        pattern!(r"^(?i)(?:bearer|basic|digest|token|apikey|negotiate|hawk|oauth|aws4)\b");
    static COOKIE: LazyLock<Regex> = pattern!(
        r#"(?i)(?P<keep>\b(?:set-)?cookie["'`]?[ \t]*:[ \t]*(?:\\?["'`])?)[^\s"'`=]+=[^\r\n"'`]*"#
    );
    static BEARER: LazyLock<Regex> =
        pattern!(r"(?i)(?P<keep>\bbearer[ \t]+)[A-Za-z0-9._~+/=-]{16,}");
    static USER_FLAG: LazyLock<Regex> = pattern!(concat!(
        r#"(?P<keep>(?:^|\s)(?:-u|--user|--proxy-user|--auth)[ =]?)"#,
        r#"(?:"[^"\r\n:]*:[^"\r\n]+"|'[^'\r\n:]*:[^'\r\n]+'|["']?[^\s"':]+:[^\s"']+)"#
    ));
    static QUERY: LazyLock<Regex> = pattern!(concat!(
        r#"(?i)(?P<keep>[?&](?:sig|signature|x-(?:amz|goog)-(?:signature|security-token))=)"#,
        r#"[^&\s"'`<>#]+"#
    ));
    static QUERY_KEY: LazyLock<Regex> =
        pattern!(r"(?i)(?P<keep>[?&](?:key|code|auth)=)[A-Za-z0-9_.%-]{16,}");
    // `mysql -p x` names a database, so there the value stands right behind the option.
    static ATTACHED: LazyLock<Regex> = pattern!(&format!(
        r"(?P<keep>\b(?:mysql|mariadb|7z)[a-z_-]*{REST}\s-p){VALUE}"
    ));
    static OPTION: LazyLock<Regex> = pattern!(&format!(
        r#"(?x)(?P<keep>
        \b(?:sshpass\s+-p\s*
        | (?:docker|podman|nerdctl|helm){REST}\slogin\b{REST}\s-p\s*
        | mongo[a-z]*{REST}\s-p\s+
        | redis-cli{REST}\s-a\s*
        | (?:un)?zip{REST}\s-P\s*
        | ldap[a-z]+{REST}\s-w\s*
        | (?:plink|pscp|psftp){REST}\s-pw\s+
        | smb[a-z]+{REST}\s-U\s*[^\s%]+%
        | htpasswd\s+(?:-[a-zA-Z]+\s+)*-[a-zA-Z]*b[a-zA-Z]*\s+\S+\s+\S+\s+
        | ssh-keygen{REST}\s-N\s*
        | openssl{REST}\s-[kK]\s+)
        | \s-pass(?:in|out)?\s+pass:
        | users["')]*\.(?:save|update|replace)\(["'][^"'\r\n]*["'],\s*
        ){VALUE}"#
    ));
    static IDENTIFIED: LazyLock<Regex> =
        pattern!(r#"(?i)(?P<keep>\bidentified\s+by\s+)(?:"[^"\r\n]*"|'[^'\r\n]*')"#);
    static BARE_LOGIN: LazyLock<Regex> = pattern!(
        r#"(?P<keep>\b[A-Za-z0-9._-]+:)[^\s@:/"'`<>]{6,}(?P<at>@[A-Za-z0-9][A-Za-z0-9.-]*)"#
    );
    /// What has to look like a secret too: `admin / x` behind a word such as `login`, a
    /// line of `.pgpass`, and a setting of a server.
    static PAIRED: LazyLock<Regex> = pattern!(concat!(
        r#"(?i)(?P<keep>\b(?:log-?ins?|credentials?|creds|account)\b[^\r\n/]{0,40}[\s"'`]"#,
        r#"[a-z0-9._@-]+["'`]?\s+/\s+["'`]?|\b[a-z0-9.*-]+:(?:[0-9]{2,5}|\*):[^\s:]+:[^\s:]+:"#,
        r#"|\b(?:requirepass|masterauth)\s+["']?)[^\s"'`]+"#
    ));
    /// "I wrote `x` into the file as the password".
    static BEFORE: LazyLock<Regex> = pattern!(&format!(
        r#"(?P<keep>(?:^|[\s"'`(]))[^\s"'`]*[0-9][^\s"'`]*(?P<at>["'`]?[^\r\n]{{0,60}}?\s(?i:as|for)\s+(?i:the|my|its|a)\s+(?:[a-z]+\s+)?{WORD})"#
    ));
    static PIPED: LazyLock<Regex> = pattern!(&format!(
        r"(?P<keep>\b(?:echo|printf)\s+(?:-n\s+)?)[^\r\n|]{{1,200}}?(?P<at>\s*\|\s*(?:(?:sudo\s+)?chpasswd|sudo{REST}\s-S|{REST}\s(?:--password-stdin|--with-token|--stdin))\b)"
    ));
    static TAG: LazyLock<Regex> = pattern!(&format!(
        r"(?P<keep><[^<>/\r\n]{{0,40}}{WORD}[^<>\r\n]{{0,40}}>)[^<\r\n]+(?P<at></)"
    ));
    // An address and nothing else. One that stands beside another value keeps nothing.
    static ADDRESS: LazyLock<Regex> = pattern!(r"^[A-Za-z][A-Za-z0-9+.-]*://\S*$");
    let (text, keys) = without_key_blocks(text);
    let (mut text, addresses) = without_logins(&text);
    let mut count = keys + addresses;
    let patterns = [
        &TOKENS,
        &HEADER,
        &COOKIE,
        &BEARER,
        &USER_FLAG,
        &QUERY,
        &QUERY_KEY,
        &ATTACHED,
        &OPTION,
        &PIPED,
        &TAG,
        &IDENTIFIED,
        &BARE_LOGIN,
        &PAIRED,
        &BEFORE,
    ];
    for pattern in patterns {
        let replaced = pattern.replace_all(&text, |found: &Captures| {
            let group = |name: &str| found.name(name).map_or("", |part| part.as_str());
            let (keep, at) = (group("keep"), group("at"));
            let value = &found[0][keep.len()..found[0].len() - at.len()];
            // What an earlier step took out is not counted twice, and an address behind
            // `-u` is no login.
            let is_address = ADDRESS.is_match(value.trim_matches(MARKS));
            let is_out = value.trim_start_matches(MARKS).starts_with("[secret");
            // `image:v1.2.3@sha256:…` has a version there.
            let is_version = std::ptr::eq(pattern, &BARE_LOGIN)
                && (at.starts_with("@sha") || !looks_secret(value, 6));
            let behind = &text[found.get_match().start() + keep.len()..];
            let is_none = match pattern {
                _ if [&PAIRED, &BEFORE]
                    .iter()
                    .any(|one| std::ptr::eq(pattern, *one)) =>
                {
                    !is_hidden_secret(value.trim_matches(MARKS))
                }
                _ if std::ptr::eq(pattern, &HEADER) => {
                    let scheme = SCHEME.find(value).map(|scheme| scheme.end());
                    scheme.map_or_else(|| is_said(first_line(behind)), |end| end == value.len())
                }
                _ if std::ptr::eq(pattern, &TAG) => is_said(value),
                _ => value.trim_matches(MARKS).is_empty(),
            };
            if is_out || is_version || is_none || is_address {
                return found[0].to_string();
            }
            count += 1;
            format!("{keep}{REMOVED}{at}")
        });
        text = replaced.into_owned();
    }
    (text, count)
}

/// Private keys, also in a quoted answer, with the lines that name their encryption, and
/// cut short.
fn without_key_blocks(text: &str) -> (String, u64) {
    static BEGIN: LazyLock<Regex> = pattern!(concat!(
        r"-----BEGIN [A-Z0-9 ]{0,40}PRIVATE KEY(?: BLOCK)?-----",
        r"|\bPrivate-Lines: [0-9]+"
    ));
    static END: LazyLock<Regex> = pattern!(r"-----END [A-Z0-9 ]{0,40}PRIVATE KEY(?: BLOCK)?-----");
    // Whole lines, and a last one that is short.
    static CUT: LazyLock<Regex> = pattern!(concat!(
        r#"^(?:(?:\s|\\[nr]|[>"'+,|]|[0-9]{1,6}[\t→:|])*(?:[A-Za-z][A-Za-z-]{2,20}: [^\r\n\\]*|[A-Za-z0-9+/=]{16,}))*"#,
        r#"(?:(?:\s|\\r)*(?:\n|\\n)(?:[ \t]*[0-9]{1,6}[\t→:|])?[ \t>"'+,|]*[A-Za-z0-9+/=]{1,15}[ \t.…]*(?:$|[\r\n\\"'`]))?"#
    ));
    let ends: Vec<Range<usize>> = END.find_iter(text).map(|end| end.range()).collect();
    let mut left = String::with_capacity(text.len());
    let (mut done, mut count) = (0, 0);
    for begin in BEGIN.find_iter(text) {
        if begin.start() < done {
            continue;
        }
        left.push_str(&text[done..begin.start()]);
        left.push_str(REMOVED);
        count += 1;
        let next = ends.partition_point(|end| end.start < begin.end());
        let whole = ends.get(next).filter(|_| begin.as_str().starts_with('-'));
        done = whole.map_or_else(
            || {
                let cut = CUT
                    .find(&text[begin.end()..])
                    .map_or("", |cut| cut.as_str());
                // The sign that ends the last line belongs to the text.
                let cut = cut.trim_end_matches(['\n', '\r', '\\', '"', '\'', '`']);
                begin.end() + cut.len()
            },
            |end| end.end,
        );
    }
    left.push_str(&text[done..]);
    (left, count)
}

/// The user and the password in an address: up to the last `@` of the word, because a
/// password can hold a slash or an `@` itself.
fn without_logins(text: &str) -> (String, u64) {
    static ADDRESS: LazyLock<Regex> = pattern!(
        r#"(?P<keep>[A-Za-z][A-Za-z0-9+.-]{0,30}:(?:\\?/){2})(?:(?P<user>[^\s/@:"'`<>]*):|[A-Za-z0-9_.~-]{16,}@)"#
    );
    // `example.com:8080/x@1` has a port and no password.
    static PORT: LazyLock<Regex> = pattern!(r"^[0-9]{1,5}(?:$|[/?#])");
    let mut left = String::with_capacity(text.len());
    let (mut done, mut at, mut count) = (0, 0, 0);
    // The word that was looked at last, and its last `@`.
    let (mut word_end, mut sign) = (0, None);
    while let Some(found) = ADDRESS.captures_at(text, at) {
        let all = found.get_match();
        let keep = found.name("keep").map_or(all.start(), |keep| keep.end());
        at = all.end();
        let end = match found.name("user") {
            None => all.end() - 1,
            Some(user) => {
                if at >= word_end {
                    let ends = |c: char| c.is_whitespace() || matches!(c, '"' | '`' | '<' | '>');
                    word_end = text[at..].find(ends).map_or(text.len(), |end| at + end);
                    sign = text[at..word_end].rfind('@').map(|sign| at + sign);
                }
                let port = !user.is_empty() && PORT.is_match(&text[at..word_end]);
                match sign.filter(|sign| *sign > at) {
                    Some(sign) if !port => sign,
                    _ => continue,
                }
            }
        };
        left.push_str(&text[done..keep]);
        left.push_str(REMOVED);
        count += 1;
        (done, at) = (end, end);
    }
    left.push_str(&text[done..]);
    (left, count)
}

/// The words that a secret stands behind.
const WORD: &str = concat!(
    r"(?i:(?:password|passwd|pass[ _-]?phrase|passcode|secret|token|api[ _-]?key|credential",
    r"|private[ _-]?key|access[ _-]?key|(?:encryption|signing|master|auth|account|shared)[ _-]?key",
    r"|(?:\b|_)(?:pwd|psk|pw\b)|_pass(?:\b|_)|_auth\b|(?-i:[a-z0-9]Pass(?:\b|[A-Z_])))",
    r"(?:s|key|value|id|hash)?",
    r"(?:(?-i:[A-Z][A-Za-z0-9]{0,40})|[_-][a-z0-9_-]{0,40}|[0-9]{0,4}))"
);

/// The secrets below a line that announces them, by their look alone: the word on the next
/// line, as after "The password is:", the values of a list, and the column of a table.
fn without_values_below(text: &str) -> (String, u64) {
    static NAME: LazyLock<Regex> = pattern!(&format!(r"{WORD}|\b(?i:pass|log-?ins?)\b"));
    static ENDS: LazyLock<Regex> = pattern!(&format!(
        r"(?:{WORD}(?:[ \t]+(?:is|was))?|:)[*`_]{{0,3}}\s*$"
    ));
    static ITEM: LazyLock<Regex> =
        pattern!(r"^[ \t>]*(?:[-*+•][ \t]|[0-9]{1,3}[.)][ \t]|[ \t]{2,}\S)");
    static RULE: LazyLock<Regex> = pattern!(r"^[ \t>]*(?:```.*|~~~.*|[=-]{3,})?\s*$");
    static TABLE: LazyLock<Regex> = pattern!(r"^[ \t>]*\|?[ \t]*:?-+:?[ \t]*\|[ \t|:-]*\s*$");
    #[derive(PartialEq)]
    enum Below {
        Nothing,
        /// The next line, or a list that begins there.
        Value,
        /// The next line, when it is one word: the line above only names a secret.
        Word,
        List,
        /// The columns of a table.
        Table(Vec<usize>),
    }
    let mut found: Vec<Range<usize>> = Vec::new();
    let mut below = Below::Nothing;
    let (mut at, mut before) = (0, "");
    for line in text.split_inclusive('\n') {
        let start = at;
        at += line.len();
        if TABLE.is_match(line) && before.contains('|') {
            let names = before.split('|').enumerate();
            let names = names.filter(|(_, name)| NAME.is_match(name));
            below = Below::Table(names.map(|(column, _)| column).collect());
            continue;
        }
        before = line;
        match &below {
            Below::Table(columns) if line.contains('|') => {
                let mut cell = start;
                for (column, one) in line.split('|').enumerate() {
                    if columns.contains(&column) {
                        found.extend(secret_words(one, cell, true));
                    }
                    cell += one.len() + 1;
                }
                continue;
            }
            Below::Value | Below::Word | Below::List if RULE.is_match(line) => continue,
            Below::Value | Below::List if ITEM.is_match(line) => {
                found.extend(secret_words(line, start, false));
                below = Below::List;
                continue;
            }
            Below::Value | Below::Word if line.split_whitespace().nth(1).is_none() => {
                found.extend(secret_words(line, start, false));
            }
            _ => {}
        }
        // A longer line is no heading.
        let names_one = line.len() < 200 && NAME.is_match(line);
        below = match names_one {
            true if ENDS.is_match(line) => Below::Value,
            true => Below::Word,
            false => Below::Nothing,
        };
    }
    let count = found.len() as u64;
    let mut left = String::with_capacity(text.len());
    let mut done = 0;
    for range in found {
        left.push_str(&text[done..range.start]);
        left.push_str(REMOVED);
        done = range.end;
    }
    left.push_str(&text[done..]);
    (left, count)
}

/// The words of a line or a cell that look like a secret. A word that fills a cell alone
/// can be a password in letters.
fn secret_words(line: &str, start: usize, cell: bool) -> Vec<Range<usize>> {
    static CALLED: LazyLock<Regex> = pattern!(r#"^[(*]*"[^"]*"(?:\.[A-Za-z_]|\[)"#);
    static LINK: LazyLock<Regex> =
        pattern!(r"^(?:!?\[[^\]]*\]\([^)]*\)|<?[A-Za-z][A-Za-z0-9+.-]*://)");
    let one = line.split_whitespace().count() == 1;
    let alone = cell && one;
    let mut found = Vec::new();
    let mut at = start;
    for word in line.split([' ', '\t', '\n', '\r']) {
        let signs = |c: char| MARKS.contains(&c) || matches!(c, '(' | '*');
        let bare = word.trim_start_matches(signs);
        // `NAME=value` in a list.
        let bare = bare
            .split_once('=')
            .map_or(bare, |(name, value)| match name.is_empty() {
                true => bare,
                false => value.trim_start_matches(signs),
            });
        let from = at + word.len() - bare.len();
        // A word for itself can be a password with a bracket in it.
        let whole = bare.trim_end_matches(MARKS);
        let is_code = MEMBER
            .captures(whole)
            .is_some_and(|member| is_code(whole, &member));
        // A link, an address or a text in quotes with a call behind it. One sign of these
        // alone can stand in a password.
        let is_other = LINK.is_match(whole) || CALLED.is_match(word);
        let has_bracket = whole.contains(['(', '[', '<']);
        if one && has_bracket && looks_secret(whole, 8) && !is_code && !is_other {
            found.push(from..from + whole.len());
            break;
        }
        let bare = bare.trim_end_matches(|c: char| signs(c) || PATH_TAIL.contains(&c));
        let is_word = alone && !is_quoted(word) && bare.len() >= 8 && !is_a_path(bare);
        if is_hidden_secret(bare) || is_word {
            found.push(from..from + bare.len());
        }
        at += word.len() + 1;
    }
    found
}

/// The value after a word such as `password`, with `:` or `=` between them, or behind
/// a flag such as `--token`.
///
/// "The password is x" and "the password for the test: x" count too, when the value is in
/// quotes or holds letters and digits.
fn without_keyed_values(text: &str) -> (String, u64) {
    static KEYED: LazyLock<Regex> = pattern!(&{
        let quote = r#"[*`"'\\\]]{0,4}"#;
        let sign = r"(?::=|=>|->|→|：|:|={1,3}|%3[DdAa]|\\u003[dDaA])\*{0,2}[ \t]*";
        let gap = concat!(
            r"(?:[ \t]+(?:for|of|to|on|in|from|at)\b[^\r\n:=]{0,60}",
            r"|[ \t]*\([^()\r\n]{0,60}\))"
        );
        // Without a sign, or with one that says little.
        let near = r"(?:\.[A-Za-z_]{1,20})?[ \t]*(?:\(|,|!=|\||–|—|-[ \t])?[ \t]*";
        [
            &format!(r#"(?:{WORD})["']?,?\s{{1,40}}["']?value["']?[ \t]*[:=][ \t]*"#),
            &format!(r"(?P<flag>(?:--|(?:^|\s)-)[A-Za-z0-9-]*(?:{WORD}|pass)[ \t]+)"),
            &format!(r"(?P<word>{WORD}){quote}[ \t]*{sign}"),
            r#"\b(?i:pass)["'`]?[ \t]*(?::=|=>|={1,3}|%3[Dd])[ \t]*"#,
            r#"(?:(?m:^)[ \t>]*(?:- )?pass|["']pass["'])[ \t]*:[ \t]*"#,
            &format!(
                r"(?P<weak>{WORD}|\b(?i:pass)\b){quote}(?:{gap}?(?:[ \t]+(?:is|was|are|now|has|been|set|reset|changed|should|must|be|to|of)\b){{1,4}}[ \t]*(?:{sign})?|{gap}?[ \t]*{sign})[ \t]*"
            ),
            &format!(r"(?P<near>{WORD}|\b(?i:pass)\b){quote}{near}"),
        ]
        .join("|")
    });
    // `password: str = "x"`
    static TYPED: LazyLock<Regex> = pattern!(r"^[ \t]*={1,3}[ \t]*");
    let mut left = String::with_capacity(text.len());
    let (mut done, mut at, mut count) = (0, 0, 0);
    let mut line = Line::default();
    while let Some(found) = KEYED.captures_at(text, at) {
        let all = found.get_match();
        let (start, open) = (all.start(), all.end());
        if text[..start].ends_with('[') && text[start - 1..].starts_with(REMOVED) {
            at = start - 1 + REMOVED.len();
            continue;
        }
        line.seek(text, open);
        let word = found.name("word").map_or("", |word| word.as_str());
        let before = text.get(line.start..start).unwrap_or("a");
        let is_mark = |c: char| {
            c.is_whitespace()
                || c.is_ascii_digit()
                || matches!(c, '-' | '*' | '>' | '#' | '_' | '|' | '.')
        };
        // Also "wifi password: correct horse" and `DB_PASSWORD: correct horse`, but then
        // what stands there must be words alone.
        let is_named = || {
            let mut words = before.split(is_mark).filter(|word| !word.is_empty());
            let is_word = |word: &str| word.chars().all(char::is_alphabetic);
            let rest = first_line(&text[open..line.end]);
            before.len() < 60
                && all.as_str().contains(':')
                && words.by_ref().take(3).all(is_word)
                && words.next().is_none()
                && rest
                    .split_whitespace()
                    .all(|word| is_word(word.trim_end_matches(PATH_TAIL)))
        };
        let alone = before.chars().all(is_mark) || is_named();
        // "Password: correct horse battery" is a line for itself.
        let lower = word.to_lowercase();
        let whole_line = alone
            && ["pass", "secret", "pwd", "pw"]
                .iter()
                .any(|w| lower.starts_with(w));
        let mut value = match found.name("weak") {
            Some(_)
                if !(is_quoted(&text[open..line.end]) && !names_whose(text, start, open))
                    && !looks_secret(&text[open..line.end], 6) =>
            {
                None
            }
            None if found.name("near").is_some() && !stands_near(text, open, line.end) => None,
            _ => value_at(text, open, &line, whole_line, found.name("flag").is_some()),
        };
        // The end of `password:` in a sentence, and not the begin of a value.
        let name = start - name_before(text, start).len();
        let mark = text[..name]
            .chars()
            .next_back()
            .filter(|c| MARKS.contains(c));
        let closes = |mark: char| !all.as_str().contains(mark) && text[open..].starts_with(mark);
        value = value.filter(|_| !mark.is_some_and(closes));
        value = value.and_then(|value| the_secret_in(text, value));
        let is_number = |value: &Range<usize>| {
            is_a_count(
                &name_before(text, start),
                all.as_str(),
                &text[value.clone()],
            )
        };
        value = value.filter(|value| !is_number(value));
        let Some(mut value) = value else {
            // What was passed over can hold another such word.
            at = start + text[start..].chars().next().map_or(1, char::len_utf8);
            continue;
        };
        loop {
            left.push_str(&text[done..value.start]);
            left.push_str(REMOVED);
            count += 1;
            done = value.end;
            let Some(typed) = TYPED.find(&text[done..]).filter(|_| !word.is_empty()) else {
                break;
            };
            line.seek(text, done + typed.end());
            let next = value_at(text, done + typed.end(), &line, false, false);
            match next.and_then(|next| the_secret_in(text, next)) {
                Some(next) => value = next,
                None => break,
            }
        }
        at = done;
    }
    left.push_str(&text[done..]);
    (left, count)
}

/// The line of a place. It goes through a text once, forward.
#[derive(Default)]
struct Line {
    start: usize,
    end: usize,
    is_known: bool,
}

impl Line {
    fn seek(&mut self, text: &str, at: usize) {
        if self.is_known && at <= self.end {
            return;
        }
        let begins = text[self.end..at].rfind(['\n', '\r']);
        self.start = begins.map_or(self.start, |begins| self.end + begins + 1);
        self.end = text[at..]
            .find(['\n', '\r'])
            .map_or(text.len(), |end| at + end);
        self.is_known = true;
    }
}

/// The rest of the name that stands right before a word: `max_` of `max_tokens`.
fn name_before(text: &str, at: usize) -> String {
    let before = text[..at].bytes().rev().take(40);
    let name = before.take_while(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'));
    let mut name: Vec<u8> = name.collect();
    name.reverse();
    String::from_utf8(name).unwrap_or_default()
}

/// A count of tokens is no secret: a small number behind a name such as `max_tokens`.
/// The words of the name count whole, so `admin_token` has no `min` in it.
fn is_a_count(before: &str, word: &str, value: &str) -> bool {
    const COUNTS: [&str; 25] = [
        "tokens", "count", "limit", "size", "budget", "usage", "used", "length", "len", "max",
        "min", "num", "total", "per", "window", "cost", "id", "start", "end", "offset", "index",
        "ttl", "floor", "timeout", "seconds",
    ];
    static NUMBER: LazyLock<Regex> = pattern!(r"^[~<>]*[0-9][0-9_,.]{0,9}[kKmM]?$");
    static PART: LazyLock<Regex> = pattern!(r"[A-Z]?[a-z]+|[A-Z]+");
    let name = format!("{before}{word}");
    let parts = PART
        .find_iter(&name)
        .map(|part| part.as_str().to_lowercase());
    let parts: Vec<String> = parts.collect();
    parts.iter().any(|part| part.starts_with("token"))
        && parts.iter().any(|part| COUNTS.contains(&part.as_str()))
        && NUMBER.is_match(value)
}

/// Whether "the token of `laptop`" says whose it is, and not what it is, as "set the
/// password to `x`" does.
fn names_whose(text: &str, start: usize, open: usize) -> bool {
    static WHOSE: LazyLock<Regex> = pattern!(r"(?i)\b(?:of|to)[ \t]*$");
    static SETS: LazyLock<Regex> = pattern!(r"(?i)\b(?:re)?(?:set|chang|be\b)");
    let from = widened(text, &(start..open), 30).start;
    WHOSE.is_match(&text[start..open]) && !SETS.is_match(&text[from..open])
}

fn is_quoted(text: &str) -> bool {
    text.trim_start_matches('\\').starts_with(MARKS)
}

/// Whether a text begins with a word that can be a secret and is hardly one of the
/// language: `least` characters or more, with letters and digits.
fn looks_secret(text: &str, least: usize) -> bool {
    let word = first_word(text, |_| false).trim_end_matches(PATH_TAIL);
    word.len() >= least
        && !word.starts_with(['/', '~', '.', '['])
        && word.contains(|c: char| c.is_alphabetic())
        && word.contains(|c: char| c.is_ascii_digit())
}

/// The beginning of a text up to a space or another sign that ends it.
fn first_word(text: &str, ends: fn(char) -> bool) -> &str {
    let word = first_until(text, char::is_whitespace);
    word.find(ends).map_or(word, |end| &word[..end])
}

/// The beginning of a text up to a sign. A longer one is not looked at whole: that is
/// done for each place in it.
fn first_until(text: &str, ends: fn(char) -> bool) -> &str {
    const MOST: usize = 200;
    let mut signs = text.char_indices().take(MOST);
    let end = signs.find(|(_, c)| ends(*c));
    match end.or_else(|| text.char_indices().nth(MOST)) {
        Some((end, _)) => &text[..end],
        None => text,
    }
}

/// The same for what stands behind a word such as `password` with no sign between them.
fn stands_near(text: &str, at: usize, line_end: usize) -> bool {
    let apart = |c: char| !c.is_alphanumeric() && !matches!(c, '_' | '/');
    let value = text[at..line_end].trim_start_matches(['\\', '"', '\'', '`']);
    let word = first_word(value, |c| MARKS.contains(&c));
    let is_pair = word.trim_end_matches('=').contains('=');
    text[..at].ends_with(apart) && !is_pair && looks_secret(word, 8)
}

/// Words that a sentence is made of, and answers such as `none`. A value is no sentence.
const SAID: [&str; 62] = [
    "a", "all", "an", "and", "are", "as", "at", "be", "because", "but", "by", "each", "every",
    "false", "for", "from", "has", "have", "how", "if", "in", "into", "is", "it", "its", "never",
    "no", "none", "not", "now", "null", "of", "off", "on", "one", "only", "or", "our", "out",
    "per", "read", "see", "so", "than", "that", "the", "their", "they", "this", "to", "true",
    "until", "via", "was", "we", "were", "when", "where", "which", "with", "yes", "you",
];

fn first_line(text: &str) -> &str {
    first_until(text, |c| matches!(c, '\n' | '\r'))
}

/// Whether the words behind a sign are said about the secret: they begin with a word
/// such as `the` or `not`, or are three or more with one of those among them.
fn is_said(text: &str) -> bool {
    static CLAUSE: LazyLock<Regex> = pattern!(r"[,;.](?:\s|$)|\s(?:#|//|\(|-|–|—)");
    let clause = CLAUSE.find(text).map_or(text, |end| &text[..end.start()]);
    let is_plain = |word: &str| {
        let word = word.trim_matches(|c: char| !c.is_alphanumeric());
        SAID.iter().any(|said| said.eq_ignore_ascii_case(word))
    };
    let mut words = clause.split_whitespace().take(20);
    words.next().is_some_and(is_plain)
        || clause.split_whitespace().nth(2).is_some() && words.any(is_plain)
}

/// Whether a word is put together of words and small numbers, such as `python3.11`,
/// `jina-v4` or `mcp.token`.
fn is_a_name(word: &str) -> bool {
    static PART: LazyLock<Regex> =
        pattern!(r"^(?:[A-Za-z]?[a-z]+[0-9]{0,3}|[A-Z]+[0-9]{0,3}|[0-9]+[a-z]{0,2})$");
    let mut parts = 0;
    let named = word
        .split(['-', '_', '.', ':', '/'])
        .filter(|part| !part.is_empty())
        .all(|part| {
            parts += 1;
            PART.is_match(part)
        });
    named && (parts > 1 || parts == 1 && !looks_secret(word, 8))
}

/// Whether a word is the path of a file: each name in it is an ordinary one.
fn is_a_path(word: &str) -> bool {
    static START: LazyLock<Regex> = pattern!(r"^(?:~|\.{1,2}|\$\{?[A-Z_]+\}?)?/");
    let word = word.trim_end_matches(PATH_TAIL);
    let is_relative = word.matches('/').count() > 1 && !word.contains("//");
    (START.is_match(word) || is_relative)
        && word
            .split('/')
            .skip(1)
            .all(|name| name.is_empty() || is_a_name(name))
}

/// Whether a word in a sentence or a list is a secret by its look: letters and digits,
/// and no name, no path, no commit id and nothing of a program.
fn is_hidden_secret(word: &str) -> bool {
    let is_id = word
        .bytes()
        .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase() || b == b'-');
    looks_secret(word, 8)
        && !is_id
        && !is_a_name(word)
        && !is_a_path(word)
        && !is_an_algorithm(word)
        && !word.contains(['(', '[', '<', '{'])
        && !word.contains("::")
}

/// A name of a program, with the bracket behind it.
static MEMBER: LazyLock<Regex> = pattern!(concat!(
    r"^[&*!]{0,2}(?P<name>[A-Za-z_][A-Za-z0-9_]*(?:(?:\.|::|->|\?\.)[A-Za-z_][A-Za-z0-9_]*)*)",
    r"(?:(?P<open>!?[(\[<])|$|[\s,;)?}])"
));

/// Whether what `member` found at the beginning of a text is an expression of a program,
/// and not a password with such signs in it, as `Winter(2026)!` or `Zebra.quartz`.
fn is_code(text: &str, member: &Captures) -> bool {
    const HOLDERS: [&str; 22] = [
        "app", "args", "cfg", "conf", "config", "context", "ctx", "data", "env", "opts", "options",
        "os", "params", "payload", "process", "req", "request", "res", "response", "self",
        "settings", "this",
    ];
    if let Some(open) = member.name("open") {
        let sign = open.as_str().chars().next_back().unwrap_or('(');
        let end = match sign {
            '(' => ')',
            '[' => ']',
            _ => '>',
        };
        let behind = &text[open.end()..];
        let mut depth = 1;
        let close = behind.char_indices().find(|(_, c)| {
            depth += i32::from(*c == sign) - i32::from(*c == end);
            depth == 0
        });
        return match close {
            None => behind.trim().is_empty(),
            Some((at, _)) => behind[at + 1..]
                .chars()
                .next()
                .is_none_or(|c| c.is_whitespace() || ";,).?".contains(c)),
        };
    }
    let mut parts = member["name"].split(['.', ':', '-', '>', '?']);
    let first = parts.next().unwrap_or_default();
    let last = parts.next_back();
    let holds = |part: &str| HOLDERS.contains(&part) || part == "std";
    last.is_some_and(|last| {
        holds(first) || names_a_secret(last) || text.trim_end().ends_with([';', ','])
    })
}

/// Whether a word is an algorithm and not a key, such as `ed25519` or `sha256-hashed`.
fn is_an_algorithm(word: &str) -> bool {
    const NAMES: [&str; 31] = [
        "aes128",
        "aes256",
        "argon2",
        "argon2i",
        "argon2id",
        "blake2b",
        "blake2s",
        "blake3",
        "chacha20",
        "curve25519",
        "ecdsa",
        "ed25519",
        "ed448",
        "eddsa",
        "es256",
        "hs256",
        "hs512",
        "md5",
        "pbkdf2",
        "poly1305",
        "rs256",
        "rsa2048",
        "rsa4096",
        "secp256k1",
        "secp256r1",
        "sha1",
        "sha256",
        "sha384",
        "sha512",
        "x25519",
        "x448",
    ];
    let word = word.trim_matches(|c: char| !c.is_alphanumeric());
    let mut parts = word.split(['-', '_', '/']);
    let first = parts.next().unwrap_or_default().to_lowercase();
    NAMES.contains(&&*first)
        && parts.all(|part| {
            NAMES.contains(&part) || part.len() <= 10 && part.chars().all(char::is_alphabetic)
        })
}

/// The secret in what stands at the place of a value, and `None` when it says something
/// about the secret: a sentence, a path, a variable, or an expression of a program. In a
/// sentence a word can still look like a secret, and a call can hold one in quotes.
fn the_secret_in(text: &str, value: Range<usize>) -> Option<Range<usize>> {
    static VARIABLE: LazyLock<Regex> = pattern!(
        r#"^(?:\$\{?[A-Z_][A-Z0-9_]*\}?|<[A-Za-z0-9 ._-]{1,40}>|\{\{?[A-Za-z_ .-]{0,40}\}\}?|FILE|PATH|[#?]{1,2}\})(?:$|[\s,;)\]\\"'])"#
    );
    static TYPE: LazyLock<Regex> = pattern!(
        r"^&?(?:Password|Token|Secret|String|string|str|bool|int|bytes|Path|PathBuf|SecretStr(?:ing)?|None|Some|Option)(?:$|[\s,;)=}<])"
    );
    static TYPED: LazyLock<Regex> = pattern!(r#"^[^=\r\n"']{1,60}=[ \t]*"#);
    let quote = text[..value.start]
        .chars()
        .next_back()
        .filter(|c| MARKS.contains(c));
    let whole = &text[value.clone()];
    if let Some(quote) = quote {
        let member = match quote {
            '`' => MEMBER.captures(whole),
            _ => None,
        };
        if let Some(member) = member.filter(|member| !looks_secret(&member["name"], 8)) {
            // Plainly a call. One can hold the secret in quotes.
            let is_call = whole.trim_end_matches(['?', ';']).ends_with(')');
            let open = member.name("open").filter(|open| open.as_str() == "(");
            if let Some(open) = open.filter(|_| is_call && is_code(whole, &member)) {
                let literal = literal_in_call(whole, open.end())?;
                return Some(value.start + literal.start..value.start + literal.end);
            }
            if whole.contains("::") && member["name"].len() == whole.len() {
                return None;
            }
        }
        let stays = is_a_path(whole) || VARIABLE.is_match(whole);
        return (!stays).then_some(value);
    }
    let rest = first_line(&text[value.start..]);
    // `Password::new("x")`
    if let Some(rest) = rest
        .strip_prefix(':')
        .filter(|_| text[..value.start].ends_with(':'))
    {
        let at = value.start + 1;
        let open = rest.find('(').map(|open| open + 1);
        let literal = literal_in_call(rest, open?)?;
        return Some(at + literal.start..at + literal.end);
    }
    let word = first_word(rest, |_| false);
    if VARIABLE.is_match(rest) || is_a_path(word) || is_an_algorithm(word) {
        return None;
    }
    if TYPE.is_match(rest) {
        let typed = TYPED.find(rest)?;
        let at = value.start + typed.end();
        // Not the whole line: a long one would be looked through for each type in it.
        let end = (value.start + rest.len()).max(at + end_of_word(first_line(&text[at..])));
        let line = Line {
            start: value.start,
            end,
            is_known: true,
        };
        return the_secret_in(text, value_at(text, at, &line, false, false)?);
    }
    if let Some(member) = MEMBER.captures(rest) {
        let name = &member["name"];
        let is_plain = !name
            .split(['.', ':', '-', '>', '?'])
            .any(|part| looks_secret(part, 8));
        if is_plain && is_code(rest, &member) {
            let open = member.name("open")?;
            return literal_in_call(rest, open.end())
                .map(|at| value.start + at.start..value.start + at.end);
        }
    }
    if whole.starts_with('[') || !is_said(rest) {
        return Some(value);
    }
    // The first word can be the value, with a sentence behind it.
    let first = rest[..end_of_word(rest)].trim_end_matches(PATH_TAIL);
    let is_word = |c: char| c.is_alphabetic() || matches!(c, '-' | '\'' | '’');
    if !first.chars().all(is_word) && !first.is_empty() {
        return Some(value.start..value.start + first.len());
    }
    let mut at = value.start;
    for word in rest.split(' ') {
        let bare = word.trim_start_matches(['"', '\'', '`', '(', '*']);
        let start = at + word.len() - bare.len();
        let bare = bare.trim_end_matches(PATH_TAIL).trim_end_matches(MARKS);
        if is_hidden_secret(bare) {
            return Some(start..start + bare.len());
        }
        at += word.len() + 1;
    }
    None
}

/// The first text in quotes between the brackets of a call that begin before `at`. The
/// name of a variable is none: `getenv("DB_PASSWORD")`.
fn literal_in_call(text: &str, at: usize) -> Option<Range<usize>> {
    let mut depth = 1;
    let mut skip = at;
    for (index, c) in text[at..].char_indices().map(|(index, c)| (at + index, c)) {
        match c {
            _ if index < skip => {}
            '(' | '[' | '<' => depth += 1,
            ')' | ']' | '>' if depth == 1 => return None,
            ')' | ']' | '>' => depth -= 1,
            '"' | '\'' => {
                let end = index + 1 + closing(&text[index + 1..], c)?;
                let literal = &text[index + 1..end];
                let is_index = text[..index].ends_with('[');
                if !(literal.is_empty()
                    || is_index
                    || names_a_secret(literal)
                    || is_a_path(literal))
                {
                    return Some(index + 1..end);
                }
                skip = end + 1;
            }
            _ => {}
        }
    }
    None
}

/// The value that begins at `at`, and `None` when there is none or it is out already.
fn value_at(
    text: &str,
    at: usize,
    line: &Line,
    whole_line: bool,
    flag: bool,
) -> Option<Range<usize>> {
    static BLOCK: LazyLock<Regex> = pattern!(r"^[|>][+-]?[0-9]?[+-]?\s*(?:#.*)?$");
    let rest = &text[at..];
    let before = line.start;
    let line = &text[at..line.end];
    let is_out = |value: &str| {
        [REMOVED, PRIVATE_FILE].iter().any(|out| {
            let behind = value.strip_prefix(out);
            behind.is_some_and(|behind| !behind.starts_with(|c: char| c.is_alphanumeric()))
        })
    };
    let taken = |start: usize, end: usize| {
        let none = start >= end || is_out(&text[start..end]);
        (!none).then_some(start..end)
    };
    // Not the whole line: a long one would be looked through for each value in it.
    if !line.contains(|c: char| !c.is_whitespace()) {
        return if flag {
            None
        } else {
            value_below(text, at + line.len())
        };
    }
    if !flag && line.len() < 100 && BLOCK.is_match(line) {
        return block_below(text, before, at + line.len());
    }
    let slashes = line.len() - line.trim_start_matches('\\').len();
    if let Some(quote) = line[slashes..].chars().next().filter(|c| MARKS.contains(c)) {
        let start = slashes + 1;
        let end = if slashes > 0 {
            line[start..].find(&line[..start]).map(|end| start + end)
        } else {
            closing(&line[start..], quote).map(|end| start + end)
        };
        let Some(end) = end else {
            // It can go on in the next lines.
            let mut lines = rest.split_inclusive('\n').take(20).map(str::len);
            let limit = lines.by_ref().sum::<usize>().min(line.len() + MAX_PATH);
            let limit = (0..=limit).rev().find(|at| rest.is_char_boundary(*at));
            let more = &rest[line.len()..limit.unwrap_or(line.len())];
            let end = match slashes {
                0 if quote != '`' => closing(more, quote).unwrap_or(0),
                _ => 0,
            };
            return taken(at + start, at + line.len() + end);
        };
        // A shell puts `'a'\''b'` together to one word.
        let tail = &line[(end + 1).min(line.len())..];
        let word = &tail[..end_of_word(tail)];
        let glued = slashes == 0
            && quote != '`'
            && word.starts_with(|c: char| c.is_alphanumeric() || "\"'\\$".contains(c))
            && word
                .trim_end_matches([',', ';', ')', ']', '}', '"', '\''])
                .len()
                > 1;
        return match glued {
            true => taken(at + start, at + end + 1 + word.len()),
            false => taken(at + start, at + end),
        };
    }
    if (flag && line.starts_with('-')) || is_out(line) {
        return None;
    }
    let ends = match line {
        _ if line.starts_with(REMOVED) => None,
        _ if line.starts_with('[') => Some(']'),
        _ if line.starts_with("$(") => Some(')'),
        _ => None,
    };
    if let Some(ends) = ends {
        let list = line.char_indices().take(2_000).find(|(_, c)| *c == ends);
        if let Some((end, _)) = list {
            return taken(at, at + end + 1);
        }
    }
    let word = &line[..end_of_word(line)];
    let is_short = || line.split_whitespace().nth(8).is_none();
    let value = match whole_line && is_short() {
        true => line.trim_end(),
        false => word,
    };
    let value = match value.starts_with(REMOVED) {
        // A known value with more behind it: the rest goes too.
        true => line,
        false => value,
    };
    let end = value.trim_end_matches([',', ';', ')', ']', '}', '"', '\'', '`', '\\']);
    // A value of such signs alone is taken as it stands.
    let end = if end.is_empty() { value } else { end };
    taken(at, at + end.len())
}

/// Where a quote ends that is open, without the ones behind a backslash.
fn closing(text: &str, quote: char) -> Option<usize> {
    let mut escaped = false;
    text.char_indices().find_map(|(index, c)| {
        let ends = c == quote && !escaped;
        escaped = c == '\\' && !escaped;
        ends.then_some(index)
    })
}

/// The end of the first word. A space behind a backslash belongs to it.
fn end_of_word(text: &str) -> usize {
    let mut escaped = false;
    let end = text.char_indices().find(|(_, c)| {
        let ends = c.is_whitespace() && !escaped;
        escaped = *c == '\\' && !escaped;
        ends
    });
    end.map_or(text.len(), |(end, _)| end)
}

/// The lines below a `|` or `>` of YAML that stand deeper than the line with the name,
/// which begins at `name`.
fn block_below(text: &str, name: usize, at: usize) -> Option<Range<usize>> {
    let indent = |line: &str| {
        let bare = line.trim_start_matches([' ', '\t', '>']);
        (!bare.trim().is_empty()).then_some(line.len() - bare.len())
    };
    let above = indent(&text[name..at]).unwrap_or(0);
    let mut value: Option<Range<usize>> = None;
    let mut start = at;
    for line in text[at..].split_inclusive('\n') {
        match indent(line) {
            None => {}
            Some(deep) if deep > above => {
                let end = start + line.trim_end().len();
                value = Some(value.map_or(start + deep, |value| value.start)..end);
            }
            Some(_) => break,
        }
        start += line.len();
    }
    value.or_else(|| value_below(text, at))
}

/// The value on the next line that is not empty, when that line is one word.
fn value_below(text: &str, at: usize) -> Option<Range<usize>> {
    let mut start = at;
    for line in text[at..].split_inclusive('\n').take(5) {
        let word = line.trim_start_matches([' ', '\t', '>']).trim();
        let word = word.strip_prefix("- ").unwrap_or(word).trim_start();
        let word = word.trim_matches(MARKS);
        if word.is_empty() || line.trim().starts_with("```") {
            start += line.len();
            continue;
        }
        let one = !word.contains(char::is_whitespace) && word.chars().count() >= 4;
        let start = start + line.find(word)?;
        return one.then_some(start..start + word.len());
    }
    None
}

/// A long string of mixed letters and digits, when a word such as `token` stands
/// shortly before it. Without that word it stays: commit ids and hashes look the same.
/// Those go only directly behind the word.
fn without_random_strings(text: &str) -> (String, u64) {
    static NEXT_TO: LazyLock<Regex> = pattern!(WORD);
    static LONG: LazyLock<Regex> = pattern!(r"[A-Za-z0-9_+=~/-]{20,}");
    static HASH: LazyLock<Regex> = pattern!(
        r"^(?i)(?:[0-9a-f]{40}|[0-9a-f]{64}|[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})$"
    );
    static BETWEEN: LazyLock<Regex> =
        pattern!(r#"^[\s"'`*:=(]*(?:(?:is|was|are|now)\b[\s"'`*:=(]*){0,2}$"#);
    let words: Vec<usize> = NEXT_TO
        .find_iter(text)
        .filter(|word| !text[word.end()..].starts_with(" removed]"))
        .map(|word| word.end())
        .collect();
    let mut count = 0;
    let mut one = |long: &str, start: usize| {
        let before = words.partition_point(|end| *end <= start);
        let between = before.checked_sub(1).map(|last| &text[words[last]..start]);
        // Bytes first: a long text is not counted again for each string in it.
        let near =
            between.filter(|between| between.len() <= NEAR * 4 && between.chars().count() <= NEAR);
        let goes = near.is_some_and(|between| match HASH.is_match(long) {
            true => BETWEEN.is_match(between),
            false => is_random(long),
        });
        count += u64::from(goes);
        goes
    };
    let replaced = LONG.replace_all(text, |found: &Captures| {
        let long = &found[0];
        let start = found.get(0).map_or(0, |all| all.start());
        if !long.contains('/') || is_no_path(long) {
            return match one(long, start) {
                true => REMOVED.to_string(),
                false => long.to_string(),
            };
        }
        // A path: each name for itself.
        let mut at = start;
        let names = long.split('/').map(|name| {
            let goes = name.len() >= 20 && one(name, at);
            at += name.len() + 1;
            if goes { REMOVED } else { name }
        });
        names.collect::<Vec<_>>().join("/")
    });
    (replaced.into_owned(), count)
}

/// Whether a string with slashes is base64 and no path: it holds capital letters, small
/// ones and digits, and no part of it is a word in small letters.
fn is_no_path(long: &str) -> bool {
    let word = |part: &str| part.len() >= 3 && part.bytes().all(|b| b.is_ascii_lowercase());
    let has = |test: fn(&u8) -> bool| long.as_bytes().iter().any(test);
    has(u8::is_ascii_uppercase)
        && has(u8::is_ascii_lowercase)
        && has(u8::is_ascii_digit)
        && !long.split(['/', '-', '_']).any(word)
}

/// Twenty letters and digits in a row with both among them, or capital letters, small
/// ones and digits together. A name with dashes is neither.
fn is_random(long: &str) -> bool {
    let has = |text: &str, test: fn(&char) -> bool| text.chars().any(|c| test(&c));
    let mixed = long.split(|c: char| !c.is_ascii_alphanumeric()).any(|run| {
        run.len() >= 20 && has(run, char::is_ascii_digit) && has(run, char::is_ascii_alphabetic)
    });
    let all = [
        char::is_ascii_digit,
        char::is_ascii_uppercase,
        char::is_ascii_lowercase,
    ];
    mixed || all.iter().all(|test| has(long, *test))
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::PermissionsExt;

    use super::*;

    const HOME: &str = "/home/ann";

    fn cleaner(settings: Settings) -> Cleaner {
        Cleaner::new(Path::new(HOME), &settings).unwrap()
    }

    fn plain() -> Cleaner {
        cleaner(Settings::default())
    }

    fn list(names: &[&str]) -> Vec<String> {
        names.iter().map(|name| name.to_string()).collect()
    }

    fn private(names: &[&str]) -> Cleaner {
        cleaner(Settings {
            private: list(names),
            ..Settings::default()
        })
    }

    /// A cleaner that knows the values of one secret file with this text.
    fn knowing(text: &str) -> anyhow::Result<Cleaner> {
        let home = tempfile::tempdir().unwrap();
        let file = home.path().join("token");
        std::fs::write(&file, text).unwrap();
        std::fs::set_permissions(&file, PermissionsExt::from_mode(0o600)).unwrap();
        let secrets = list(&["token"]);
        Cleaner::new(
            home.path(),
            &Settings {
                secrets,
                ..Settings::default()
            },
        )
    }

    /// Letters and digits that no scanner takes for a real key: made by a rule.
    fn made_up(length: usize) -> String {
        "a1b2c3d4e5f6g7h8i9j0"
            .chars()
            .cycle()
            .take(length)
            .collect()
    }

    #[test]
    fn a_named_secret_is_removed_in_every_form() {
        let secret = "made up/\"key\"+\\ü=7";
        let cleaner = knowing(&format!("{secret}\n")).unwrap();
        let json = serde_json::to_string(secret).unwrap();
        let twice = serde_json::to_string(&json).unwrap();
        let forms = [
            secret.to_string(),
            json.trim_matches('"').to_string(),
            twice.trim_matches('"').to_string(),
            percent(secret, true),
            percent(secret, false),
            STANDARD.encode(secret),
            URL_SAFE_NO_PAD.encode(secret),
        ];
        for form in forms {
            let (text, finds) = cleaner.clean(&format!("it is ({form}), I think"));
            assert!(finds.named >= 1, "{form}: {text}");
            for part in ["made", "key", "%22", "bWFkZS", "7"] {
                assert!(!text.contains(part), "{form}: {text}");
            }
            assert!(
                text.starts_with("it is (") && text.ends_with("), I think"),
                "{text}"
            );
        }
    }

    #[test]
    fn a_secret_file_with_name_and_value_lines_gives_each_value() {
        let text = "# two of them\nexport APP_ONE=\"value-number-one\"\n\ntwo: value-number-two\n\
                    a-bare-value==\n";
        let cleaner = knowing(text).unwrap();
        let said = "value-number-one, value-number-two, a-bare-value== and # two of them";
        let (text, finds) = cleaner.clean(said);
        assert_eq!(finds.named, 3);
        assert_eq!(
            text,
            "[secret removed], [secret removed], [secret removed] and # two of them"
        );
    }

    #[test]
    fn a_secret_file_that_cannot_be_read_stops_the_run() {
        let home = tempfile::tempdir().unwrap();
        let with = |name: &str| Settings {
            secrets: list(&[name]),
            ..Settings::default()
        };
        let new = |name: &str| Cleaner::new(home.path(), &with(name));
        assert!(new("gone").is_err());
        std::fs::create_dir(home.path().join("folder")).unwrap();
        assert!(new("folder").is_err());
        let file = home.path().join("open");
        std::fs::write(&file, "a-made-up-value").unwrap();
        for (mode, taken) in [(0o600, true), (0o640, true), (0o620, false), (0o602, false)] {
            std::fs::set_permissions(&file, PermissionsExt::from_mode(mode)).unwrap();
            assert_eq!(new("open").is_ok(), taken, "{mode:o}");
        }
        std::fs::set_permissions(&file, PermissionsExt::from_mode(0o600)).unwrap();
        for doubtful in ["", "# only a comment\n", "{\"token\": \"a-made-up-value\"}"] {
            std::fs::write(&file, doubtful).unwrap();
            assert!(new("open").is_err(), "{doubtful}");
        }
    }

    #[test]
    fn a_secret_shorter_than_eight_characters_stops_the_run() {
        for short in ["seven77\n", "PIN=1234\n", "a-made-up-value\nname: abc\n"] {
            assert!(knowing(short).is_err(), "{short}");
        }
        assert!(knowing("eight888").is_ok());
    }

    #[test]
    fn an_error_names_no_value() {
        for text in [
            "hunter2",
            "a-made-up-value\nPLANTED=hunter2",
            "{\"a\": \"hunter2\"}",
        ] {
            let error = format!("{:#}", knowing(text).err().unwrap());
            assert!(
                !error.contains("hunter2") && !error.contains("PLANTED"),
                "{error}"
            );
            assert!(error.contains("entry 1 of secrets"), "{error}");
        }
    }

    /// Each begins with `planted`-marked text, so a rest that stays is seen.
    #[test]
    fn known_shapes_go() {
        let key = made_up(40);
        let block = ["-----BEGIN OPENSSH ", "PRIVATE KEY-----"].concat();
        let end = ["-----END OPENSSH ", "PRIVATE KEY-----"].concat();
        let token = |head: &[&str]| format!("{}{key}", head.concat());
        let mut cases = vec![
            format!("{block}\n{key}\n{key}\n{end}"),
            format!("{block}\\n{key}\\n{key}\\n{end}"),
            // Cut short, as in a message that quotes the first lines.
            format!("{block}\n{key}\n{key}"),
            token(&["gh", "p_"]),
            token(&["gh", "s_"]),
            token(&["github", "_pat_"]),
            token(&["sk-", "ant-api03-"]),
            token(&["sk", "-"]),
            ["AK", "IA", "A1B2C3D4E5F6G7H8"].concat(),
            token(&["xo", "xb-1234-"]),
            token(&["h", "f_"]),
            token(&["gl", "pat-"]),
            ["ey", "J", &key, ".", "ey", "J", &key, ".", &key].concat(),
            token(&["AI", "za"]),
            token(&["np", "m_"]),
        ];
        cases.push(format!("%3D{}", token(&["sk", "-"])));
        cases.push(format!("\\n{}", token(&["sk", "-"])));
        for case in cases {
            let (text, finds) = plain().clean(&format!("see {case} there"));
            assert_eq!(text, "see [secret removed] there", "{case}");
            assert_eq!(finds.shapes, 1, "{case}");
        }
    }

    #[test]
    fn values_after_their_word_go() {
        for (said, left) in [
            ("Authorization: Bearer x", "Authorization: [secret removed]"),
            (
                "-H 'authorization: Basic YTpi' -v",
                "-H 'authorization: [secret removed]' -v",
            ),
            (
                "https://user:pass@host/x",
                "https://[secret removed]@host/x",
            ),
            (
                "postgres://u:p@ss@db:5432",
                "postgres://[secret removed]@db:5432",
            ),
            ("a password: x here", "a password: [secret removed]"),
            ("a password: x1 here", "a password: [secret removed] here"),
            (
                "Password: correct horse battery",
                "Password: [secret removed]",
            ),
            ("**Password:** `x y`", "**Password:** `[secret removed]`"),
            ("{\"token\": \"x\"}", "{\"token\": \"[secret removed]\"}"),
            (
                "{\\\"token\\\": \\\"x y\\\"}",
                "{\\\"token\\\": \\\"[secret removed]\\\"}",
            ),
            ("SECRET=x", "SECRET=[secret removed]"),
            (
                "export APP_API_KEY='x y'",
                "export APP_API_KEY='[secret removed]'",
            ),
            (
                "aws_secret_access_key = x",
                "aws_secret_access_key = [secret removed]",
            ),
            ("clientSecret: 'x\\'y'", "clientSecret: '[secret removed]'"),
            ("app --token x run", "app --token [secret removed] run"),
            ("curl -u ann:x host", "curl -u [secret removed] host"),
            (
                "the password:\nhunter2\nthanks",
                "the password:\n[secret removed]\nthanks",
            ),
            ("the token:\n\n`x-y-z`", "the token:\n\n`[secret removed]`"),
        ] {
            let (text, finds) = plain().clean(said);
            assert_eq!(text, left, "{said}");
            assert_eq!(finds.shapes, 1, "{said}");
        }
    }

    #[test]
    fn ordinary_text_stays() {
        let hex = |length: usize| {
            "0123456789abcdef"
                .chars()
                .cycle()
                .take(length)
                .collect::<String>()
        };
        let commit = hex(40);
        let sha = hex(64);
        let key = hex(32);
        let uuid = "3f8a1c5e-9b2d-4760-a1c3-e5f7092b4d68";
        for said in [
            format!("commit {commit} is in"),
            format!("sha256 {sha}"),
            format!("session {uuid}"),
            format!("the token expired after commit {commit} and {uuid}"),
            format!("the row {key} of the map"),
            "the token expired".into(),
            "password rules: eight characters".into(),
            "the secretary: Ann".into(),
            "tokenizer: jina, max_tokens: 4096".into(),
            "task-list-with-a-very-long-name-here".into(),
            "see https://example.com:8080/a?b=c and git@host:a/b".into(),
            "What is the password?\nIt is not written here.".into(),
            "a password: [secret removed]".into(),
        ] {
            let (text, finds) = plain().clean(&said);
            assert_eq!(text, said);
            assert_eq!(
                (finds.named, finds.shapes, finds.random),
                (0, 0, 0),
                "{said}"
            );
        }
    }

    #[test]
    fn a_long_random_string_goes_only_next_to_its_word() {
        let random = made_up(24);
        let (text, finds) = plain().clean(&format!("the token {random}, use it"));
        assert_eq!(text, "the token [secret removed], use it");
        assert_eq!(finds.shapes + finds.random, 1);
        let mixed = "aB3-xY9_qW2-eR5_tZ8-uI1";
        let (text, _) = plain().clean(&format!("api key {mixed}"));
        assert_eq!(text, "api key [secret removed]");
        let far = " and then we talked about something else entirely ";
        for said in [
            format!("the build {random} is done"),
            format!("the token{far}{random}"),
        ] {
            assert_eq!(plain().clean(&said).0, said);
        }
        // Directly behind the word also what looks like a hash.
        let commit = "0123456789abcdef0123456789abcdef01234567";
        let (text, _) = plain().clean(&format!("token={commit}"));
        assert_eq!(text, "token=[secret removed]");
    }

    #[test]
    fn a_private_path_goes_in_each_spelling() {
        let cleaner = private(&["Secret", "Work/My Notes"]);
        for path in [
            "/home/ann/Secret/x.md",
            "~/Secret/x.md",
            "$HOME/Secret/x.md",
            "${HOME}/Secret/x.md",
            "~ann/Secret/x.md",
            "Secret/x.md",
            "./Secret/x.md",
            "~/Secret",
            "~/Secret/",
            "/home/ann//Secret/a/b.md:12",
            "/home/ann/Work/../Secret/x.md",
            "file:///home/ann/Secret/x.md",
            "~/Secret/my tax 2025.pdf",
            "~/Secret/my\\ tax\\ 2025.pdf",
            "\\/home\\/ann\\/Secret\\/x.md",
            "Work/My Notes",
            "~/Work/My Notes/a.md",
            "~/Work/My\\ Notes/a.md",
            "/home/ann/Work/My%20Notes/a.md",
            "-home-ann-Secret/11.jsonl",
        ] {
            // Behind a path in the folder the line goes, behind the folder it stays.
            let is_folder =
                path.ends_with("Secret") || path.ends_with("Secret/") || path.ends_with("My Notes");
            for (before, after) in [("see ", " now"), ("see `", "` now"), ("(", ").")] {
                let (text, finds) = cleaner.clean(&format!("{before}{path}{after}"));
                let left = text.replace("file:", "");
                let stays = is_folder || before.ends_with('`');
                let after = if stays { after } else { "" };
                assert_eq!(left, format!("{before}[private file]{after}"), "{path}");
                assert_eq!(finds.private_paths, 1, "{path}");
            }
        }
        let (text, _) = cleaner.clean("cat \"~/Secret/no end here\" and go\nSecret/y.md");
        assert_eq!(text, "cat \"[private file]\" and go\n[private file]");
    }

    #[test]
    fn a_closed_folder_goes_as_a_private_one() {
        let cleaner = cleaner(Settings {
            closed: list(&["big"]),
            ..Settings::default()
        });
        assert_eq!(cleaner.clean("~/big/x.md").0, "[private file]");
    }

    #[test]
    fn a_folder_with_a_like_name_stays() {
        let cleaner = private(&["Secret"]);
        for said in [
            "~/Secrets2",
            "~/Secrets2/x.md",
            "/home/ann/Secret-old/x.md",
            "/home/ann/Secret.old",
            "~/MySecret/x.md",
            "other/Secret/x.md",
            "a Secret is told",
        ] {
            let (text, finds) = cleaner.clean(said);
            assert_eq!((text.as_str(), finds.private_paths), (said, 0));
        }
        assert_eq!(cleaner.clean("in ~/Secret.").0, "in [private file].");
    }

    #[test]
    fn a_file_name_alone_stays() {
        let (text, _) = private(&["Secret"]).clean("salary.md is long");
        assert_eq!(text, "salary.md is long");
    }

    #[test]
    fn a_long_text_is_cleaned_in_good_time() {
        let line = "a token and Secret/x and /home/ann/demo and more of these words\n";
        let text = line.repeat(1 << 14);
        let began = std::time::Instant::now();
        let (_, finds) = private(&["Secret"]).clean(&text);
        assert_eq!(finds.private_paths, 1 << 14);
        assert!(began.elapsed().as_secs() < 20, "{:?}", began.elapsed());
        eprintln!("{} bytes in {:?}", text.len(), began.elapsed());
    }

    /// What is looked at when a folder becomes private later.
    #[test]
    fn a_path_that_becomes_private_later_is_found_in_the_folders() {
        let said = "First this.\nSee ~/Work/My Notes/a.md and docs/b.md for it.\nNo path here.";
        let (text, finds) = plain().clean(said);
        assert_eq!(text, said);
        let named =
            |cleaner: &Cleaner| finds.folders.iter().any(|text| cleaner.names_private(text));
        assert!(named(&private(&["Work/My Notes"])));
        assert!(named(&private(&["Work"])));
        assert!(named(&private(&["docs"])));
        assert!(!named(&private(&["Other"])));
        assert!(!finds.folders.iter().any(|text| text.contains("No path")));
        // It holds no secret either.
        let (_, finds) = plain().clean("~/x/y password=planted");
        assert!(!format!("{:?}", finds.folders).contains("planted"));
    }

    #[test]
    fn a_conversation_is_withheld_by_its_folder() {
        let cleaner = cleaner(Settings {
            private: list(&["Secret"]),
            closed: list(&["big"]),
            open: list(&[".config/app"]),
            ..Settings::default()
        });
        for (path, withheld) in [
            ("/home/ann/Secret", true),
            ("/home/ann/Secret/a/b", true),
            ("/home/ann/demo/../Secret", true),
            ("/home/ann/big/x", true),
            ("/home/ann/.hidden/x", true),
            ("/home/ann/.config", true),
            ("/home/ann/.config/other", true),
            ("/home/ann/.config/app/x", false),
            ("/home/ann/.config/app/.git", true),
            ("/home/ann", false),
            ("/home/ann/Secrets2", false),
            ("/home/ann/demo/target", false),
            ("/tmp/x", false),
            ("demo", true),
        ] {
            assert_eq!(cleaner.is_withheld(Path::new(path)), withheld, "{path}");
        }
    }

    #[test]
    fn a_way_through_a_link_leads_to_the_private_folder() {
        let home = tempfile::tempdir().unwrap();
        std::fs::create_dir(home.path().join("Secret")).unwrap();
        std::os::unix::fs::symlink("Secret", home.path().join("short")).unwrap();
        let settings = Settings {
            private: list(&["Secret"]),
            ..Settings::default()
        };
        let cleaner = Cleaner::new(home.path(), &settings).unwrap();
        assert!(cleaner.is_withheld(&home.path().join("short/x")));
    }

    /// Each value of a file line, in a sentence that does not give it away.
    #[test]
    fn a_line_of_a_secret_file_gives_its_value_alone() {
        const VALUE: &str = "madeupvalue123";
        for line in [
            "DB_PASSWORD=madeupvalue123 # prod db",
            "A=\"madeupvalue123\" # prod",
            "export A='madeupvalue123';",
            "password: madeupvalue123   # c",
            "machine h login ann password madeupvalue123",
            // Relatives.
            "A=madeupvalue123;",
            "A = madeupvalue123,",
            "\"A\": \"madeupvalue123\",",
            "A := 'madeupvalue123'",
            "- A: madeupvalue123",
            "- madeupvalue123",
            "madeupvalue123 # prod",
            "madeupvalue123 ann",
            "ann madeupvalue123",
            "ann:madeupvalue123",
            "ann,madeupvalue123",
            "localhost:5432:db:ann:madeupvalue123",
            "postgres://ann:madeupvalue123@db/x",
            "URL=postgres://ann:madeupvalue123@db/x",
            "//registry.example/:_authToken=madeupvalue123",
            "Authorization: Bearer madeupvalue123",
            "set A=madeupvalue123",
            "setenv A madeupvalue123",
            "$env:A = \"madeupvalue123\"",
            "DB PASSWORD: madeupvalue123",
            "<password>madeupvalue123</password>",
            "[default]\naws_secret_access_key = madeupvalue123",
            "password: |\n  madeupvalue123",
            "A=\nB=madeupvalue123",
        ] {
            let cleaner = knowing(line).unwrap_or_else(|error| panic!("{line}: {error:#}"));
            let (text, finds) = cleaner.clean(&format!("it is {VALUE} ok"));
            assert_eq!(text, "it is [secret removed] ok", "{line}");
            assert_eq!(finds.named, 1, "{line}");
            // A word such as `password` still leads to what stands behind it.
            let (text, _) = cleaner.clean("password: hunter2 it is");
            assert!(!text.contains("hunter2"), "{line}: {text}");
        }
        // The value in quotes as a program reads it.
        let (text, _) = knowing(r#"A="made\"up$value""#)
            .unwrap()
            .clean("made\"up$value");
        assert_eq!(text, "[secret removed]");
        for short in [
            "PIN=1234 # my pin",
            "PIN=\"1234\" # it is long",
            "machine h login ann password abc12",
            "localhost:5432:db:ann:abc12",
            "URL=postgres://ann:abc12@db/x",
        ] {
            assert!(knowing(short).is_err(), "{short}");
        }
        // This word cannot be taken out, and nobody is to think that it is.
        for word in [
            "A=password",
            "A=\"password\" # prod",
            "A='password';",
            "export A=password",
            "machine h login ann password secret",
            "postgres://ann:password@db/x",
            "localhost:5432:db:ann:password",
            "A=[\"password\", \"madeupvalue123\"]",
            "password",
            "- password",
        ] {
            let Err(error) = knowing(&format!("B=madeupvalue123\n{word}")) else {
                panic!("{word}");
            };
            let error = format!("{error:#}");
            assert!(
                error.contains("entry 1 of secrets: line 2 holds"),
                "{error}"
            );
            assert!(
                !error.contains(word) && !error.contains("password"),
                "{error}"
            );
        }
    }

    #[test]
    fn a_named_secret_goes_in_the_forms_of_programs() {
        let secret = "made&up'<v>$alue 77";
        let cleaner = knowing(&format!("A={secret}\n")).unwrap();
        let basic = STANDARD.encode(format!("ann:{secret}"));
        let more = STANDARD.encode(format!("x{secret} and more"));
        for form in [
            "made&amp;up&#39;&lt;v&gt;$alue 77".to_string(),
            r"made\&up\'\<v\>\$alue\ 77".to_string(),
            secret.bytes().map(|b| format!("{b:02x}")).collect(),
        ] {
            assert_eq!(cleaner.clean(&form).0, REMOVED, "{form}");
        }
        for form in [basic, more] {
            let (text, _) = cleaner.clean(&form);
            assert!(text.contains(REMOVED) && text.len() < 40, "{text}");
        }
    }

    #[test]
    fn a_private_path_goes_with_the_quotes_of_a_shell() {
        let cleaner = private(&["Secret", "Documents/My Letters"]);
        for path in [
            "\"$HOME\"/Secret/tax.md",
            "\"${HOME}\"/Secret/tax.md",
            "\"/home/ann\"/Secret/tax.md",
            "~/'Secret'/tax.md",
            "~/Documents/'My Letters'/tax.md",
            "$PWD/Secret/tax.md",
            "~+/Secret/tax.md",
            // Relatives.
            "\"$HOME/Secret\"/tax.md",
            "\"$HOME/\"Secret/tax.md",
            "\\\"$HOME\\\"/Secret/tax.md",
            "${XDG_X:-/home/ann}/Secret/tax.md",
            "$(pwd)/Secret/tax.md",
            "\"$(pwd)\"/Secret/tax.md",
            "~-/Secret/tax.md",
            "%7E/Secret/tax.md",
            "'Secret'/tax.md",
            "\"Secret\"/tax.md",
            "./'Secret'/tax.md",
            "~/Documents/\"My Letters/tax.md\"",
            "~/'Secret/my tax.md'",
            "$PWD/../Secret/tax.md",
            "~/'x y'/../Secret/tax.md",
            // The emphasis of Markdown, and a diff.
            "_~/Secret/tax.md_",
            "__Secret/tax.md__",
            "**~/Secret/tax.md**",
            "a/Secret/tax.md",
            "b/Secret/tax.md",
        ] {
            let (text, finds) = cleaner.clean(&format!("see {path}"));
            assert!(text.contains(PRIVATE_FILE), "{path}: {text}");
            for word in ["Secret", "Letters", "tax"] {
                assert!(!text.contains(word), "{path}: {text}");
            }
            assert_eq!(finds.private_paths, 1, "{path}");
            assert!(cleaner.names_private(path), "{path}");
            // The same when it became private later.
            let (_, finds) = plain().clean(&format!("see {path}"));
            let mut kept = finds.folders.iter();
            assert!(kept.any(|text| cleaner.names_private(text)), "{path}");
        }
        assert_eq!(
            cleaner.clean("in _~/Secret_ now").0,
            "in _[private file]_ now"
        );
        for said in [
            "~/Secret_2/x",
            "data/Secret/x",
            "a \"Secret\" is told",
            "$HOME/demo/x",
            "MySecret/x",
        ] {
            assert_eq!(cleaner.clean(said).0, said);
        }
    }

    /// Nobody can see where such a name ends, so the line goes.
    #[test]
    fn a_private_path_with_spaces_goes_to_the_end_of_its_line() {
        let cleaner = private(&["Secret", "Documents/My Letters"]);
        for (said, left) in [
            (
                "~/Secret/Dr Smith cancer diagnosis and plan.pdf\nnext",
                "[private file]\nnext",
            ),
            (
                "~/Documents/My Letters/to the bank about my debt.txt",
                "[private file]",
            ),
            (
                "see ~/Secret/Divorce Lawyer Notes/ please",
                "see [private file]",
            ),
            ("~/Secret/Medical Records", "[private file]"),
            ("Secret/Ann's letter to Bob", "[private file]"),
            (
                "don't open ~/Secret/Ann's letter to Bob",
                "don't open [private file]",
            ),
            (
                "run `cat ~/Secret/my tax.md` now",
                "run `cat [private file]` now",
            ),
            ("\"cat ~/Secret/my tax\" now", "\"cat [private file]\" now"),
            ("'~/Secret/Ann's tax' now", "'[private file]' now"),
            ("~/Secret/my tax | wc", "[private file]| wc"),
            ("<a>~/Secret/my tax</a>", "<a>[private file]</a>"),
            (
                "{\\\"a\\\": \\\"~/Secret/my tax\\\", \\\"b\\\": 1}",
                "{\\\"a\\\": \\\"[private file]\\\", \\\"b\\\": 1}",
            ),
            // The folder itself names nothing in it.
            ("see ~/Secret and go", "see [private file] and go"),
            ("see ~/Secret/ and go", "see [private file] and go"),
        ] {
            assert_eq!(cleaner.clean(said).0, left, "{said}");
        }
    }

    #[test]
    fn a_private_folder_is_known_by_its_place_on_the_disk() {
        let home = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(home.path().join("Secret/a")).unwrap();
        let settings = Settings {
            private: list(&["Secret"]),
            ..Settings::default()
        };
        // The new name stands for a mount that shows the folder at another place.
        let cleaner = Cleaner::new(home.path(), &settings).unwrap();
        std::fs::rename(home.path().join("Secret"), home.path().join("other")).unwrap();
        for path in ["other", "other/a", "other/a/gone"] {
            assert!(cleaner.is_withheld(&home.path().join(path)), "{path}");
            assert!(cleaner.is_marked(&home.path().join(path)), "{path}");
        }
        assert!(!cleaner.is_withheld(home.path()));
    }

    /// Every one of them holds `Planted1x`, or a key that is made by a rule.
    #[test]
    fn more_shapes_go() {
        let key = made_up(40);
        let begin = ["-----BEGIN RSA ", "PRIVATE KEY-----"].concat();
        let end = ["-----END RSA ", "PRIVATE KEY-----"].concat();
        let hex = "0123456789abcdef0123456789abcdef01234567";
        let uuid = "3f8a1c5e-9b2d-4760-a1c3-e5f7092b4d68";
        let slashed = ["wJalrXUtnFE", "MI/K7MDENG/bPxRfiCY", "PLANTEDKEY"].concat();
        let mut cases: Vec<String> = [
            "DB_PASS=Planted1x",
            "SMTP_PASS: Planted1x",
            "export PASS=Planted1x",
            "MYSQL_PWD=Planted1x",
            "passwordConfirm=Planted1x",
            "amqp://ann:ab/Planted1x@host/v",
            "redis://:pa/Planted1x@cache:6379",
            "password: |\n  Planted1x\n  Planted1x and more\nnext: 1",
            "password: >-\n    Planted1x\nnext: 1",
            "https://h/?password%3DPlanted1x",
            "mysql -u ann -pPlanted1x db",
            "sshpass -p Planted1x ssh h",
            "curl -uann:Planted1x host",
            // Relatives.
            "dbPass: Planted1x",
            "  pass: Planted1x",
            "{user: 'ann', pass: 'Planted1x'}",
            "{\"pass\": \"Planted1x\"}",
            "PASS: Planted1x",
            "smtp_pass = 'Planted1x'",
            "passcode: Planted1x",
            "amqp://ann:a@b/Planted1x@host/v",
            "postgres://ann:it's/Planted1x@host",
            "> password: |\n>   Planted1x\n> next",
            "password: \"one\nPlanted1x\"",
            "password: str = \"Planted1x\"",
            "let token: &str = \"Planted1x\";",
            "config[\"password\"] = \"Planted1x\"",
            "passwords: [\"one\", \"Planted1x\"]",
            "password='one'\\''Planted1x'",
            "password=one\\ Planted1x",
            "password is: Planted1x",
            "the password is Planted1x now",
            "the password was `Planted-x`",
            "the password for ann: Planted1x",
            "the password (staging) = Planted1x",
            "password -> Planted1x",
            "<db-password>Planted1x</db-password>",
            "tool -password Planted1x",
            "sshpass -pPlanted1x ssh h",
            "mysqldump -p'Planted1x' db",
            "curl -u 'ann:one Planted1x' host",
            "docker login -u ann -p Planted1x host",
            "redis-cli -h c -a Planted1x",
            "unzip -P Planted1x a.zip",
            "openssl rsa -passin pass:Planted1x",
            "echo Planted1x | sudo -S ls",
            "Cookie: session=Planted1x; b=Planted1x",
            // An address beside a secret keeps nothing.
            "Cookie: session=Planted1x; return_to=https://app.example/a",
            "Set-Cookie: id=Planted1x; Path=/; Report=https://app.example",
            "Authorization: Digest username=\"a\", response=\"Planted1x\", uri=\"https://h/a\"",
            "Authorization: OAuth realm=\"https://h/\", oauth_signature=\"Planted1x\"",
            "curl -u 'ann:Planted1x https://h' host",
            "curl -u ann:Planted1x://a host",
            "sshpass -p 'Planted1x https://h' ssh h",
            "mysql -u ann -p'Planted1x https://h' db",
            "echo 'Planted1x https://h' | sudo -S ls",
            "CREATE USER a IDENTIFIED BY 'Planted1x https://h';",
            "<db-password>Planted1x https://h</db-password>",
            "https://h/a?sig=Planted1x&b=c",
            "_auth=Planted1x",
            "signing_key: Planted1x",
            "with password `Planted1x`",
            "my password (Planted1x) works",
            "password Planted1x",
            "password – Planted1x",
            "password != 'Planted1x'",
            "aws configure set aws_secret_access_key Planted1x",
            "ALTER USER ann WITH PASSWORD 'Planted1x';",
            "SET PASSWORD FOR a = PASSWORD('Planted1x')",
            "CREATE USER a IDENTIFIED BY 'Planted1x';",
            "set_password(\"Planted1x\")",
            "password.set('Planted1x')",
            "(\"password\", \"Planted1x\")",
            "| password | Planted1x |",
            "<add key=\"password\" value=\"Planted1x\"/>",
            "- name: DB_PASSWORD\n  value: Planted1x",
            "{\"name\": \"DB_PASSWORD\", \"value\": \"Planted1x\"}",
            "**Password**\nPlanted1x",
            "PASSWORD\n========\nPlanted1x",
            "password:\n- Planted1x",
            "PASS=$(echo Planted1x)",
            "http --auth ann:Planted1x h",
            "ann:Planted1x@db.example",
            // The value stands below.
            "The password is:\n\n```\nPlanted1x\n```\nnext",
            "Password for root:\nPlanted1x\nnext",
            "The new password is\nPlanted1x",
            "Here is the API key\n\n```\nPlanted1x\n```",
            "the password is in the box:\n```text\nPlanted1x\n```",
            "Your token (keep it safe):\n\n    Planted1x\nnext",
            "$ cat ~/.config/x/token\nPlanted1x",
            "I changed the passwords:\n- root: Planted1x\n- ann: `Planted2y`\nnext",
            "secrets:\n  db:\n    main: Planted1x\n  other: Planted2y\nnext: 1",
            "| user | password |\n|---|---|\n| root | Planted1x |\n| ann | `Planted2y` |\nnext",
            "| password | user |\n|:--|--:|\n| plantedword | root |",
            // A short name, and other ways to say it.
            "pw: Planted1x",
            "ADMIN_PW=Planted1x",
            "login is `admin` and pw `Planted1x`",
            "{\"pw\": \"Planted1x\"}",
            "tool --pw Planted1x",
            "set the password to Planted1x and go",
            "I changed the password to 'planted-x'.",
            "password set to 'planted-x'",
            "the password has been set to Planted1x",
            "password should be Planted1x",
            "with the password of Planted1x",
            "I made the account: admin / Planted1x",
            "credentials: `ann` / `Planted1x`",
            "I wrote `Planted1x` into /etc/x as the password.",
            "use Planted1x for the root password",
            // Programs.
            "htpasswd -b /etc/x ann Planted1x",
            "ssh-keygen -N 'Planted1x' -f id",
            "openssl enc -aes-256-cbc -k Planted1x",
            "requirepass Planted1x",
            "psk=\"Planted1x\"",
            "wifi-sec.psk Planted1x",
            "db.local:5432:app:ann:Planted1x",
            "db._users.save('ann', 'Planted1x')",
            // Beside a sentence or in a program.
            "Password: Planted1x for the test server, and it is new",
            "Password: we took Planted1x for now",
            "password = String::from(\"Planted1x\")",
            "write(\"ann\", &Password::new(\"Planted1x\"))",
            "password = getenv('DB_PASSWORD', 'Planted1x')",
            "password: Option<&str> = Some(\"Planted1x\")",
            "password: changeme-planted # not used in the lab",
            "admin_token: 48213planted",
            // A number before another sign is no port.
            "postgres://ann:2024!Planted1x@host/v",
            "postgres://ann:1234-Planted1x@host/v",
        ]
        .map(String::from)
        .to_vec();
        cases.extend([
            format!("1\t{begin}\n2\t{key}\n3\t{key}"),
            format!("     1→{begin}\n     2→{key}\n     3→{end}"),
            format!("tls.key: {}{key}", ["LS0tLS1", "CRUdJTi"].concat()),
            format!(
                "https://api.example/{}{key}/get",
                ["bot123456789", ":AA"].concat()
            ),
            format!("> {begin}\n> {key}\n> {key}\n> {end}"),
            format!("> {begin}\n> {key}\n> {key}"),
            format!("{begin}\nProc-Type: 4,ENCRYPTED\nDEK-Info: AES-128-CBC,{hex}\n\n{key}\n{end}"),
            format!("{begin}\nProc-Type: 4,ENCRYPTED\nDEK-Info: AES-128-CBC,{hex}\n\n{key}"),
            format!("{begin}\n{key}\na1b2c3"),
            format!("{begin}\\n{key}\\na1b2c3\\n"),
            format!("the secret is {slashed}"),
            format!("the token is {hex}"),
            format!("the token was `{hex}`"),
            format!("the token {hex}{}", &hex[..24]),
            format!("the token is {uuid}"),
        ]);
        for head in [
            ["ya", "29."],
            ["gl", "sa_"],
            ["wh", "sec_"],
            ["ts", "key-auth-"],
            ["gl", "rt-"],
            ["dckr", "_pat_"],
            ["hv", "s."],
            ["GOC", "SPX-"],
            ["shp", "at_"],
            ["dop", "_v1_"],
            ["gs", "k_"],
            ["nv", "api-"],
        ] {
            cases.push(format!("see {}{key} there", head.concat()));
        }
        for case in cases {
            let (text, finds) = plain().clean(&case);
            for word in [
                "lanted1x",
                "lanted2y",
                "lanted-x",
                "planted",
                "a1b2c3",
                "0123456789",
                "wJalr",
                "PLANTED",
                "3f8a1c",
            ] {
                assert!(!text.contains(word), "{case}\n-> {text}");
            }
            assert!(finds.shapes + finds.random >= 1, "{case}");
            for word in ["next", "ssh h", " db", " there"] {
                assert_eq!(
                    case.contains(word),
                    text.contains(word),
                    "{case}\n-> {text}"
                );
            }
        }
    }

    #[test]
    fn more_ordinary_text_stays() {
        let commit = "0123456789abcdef0123456789abcdef01234567";
        for said in [
            "max_tokens: 32,768 and token_count: 512".to_string(),
            "tokenCount = 512, max_token=4_096, tokens: 1.5k".into(),
            "\"token_start\": 0, \"token_end\": 512, --passage-tokens 512".into(),
            "https://example.com:8080/pkg@1.2 and http://h:80/a@b".into(),
            "all tests pass: none is left".into(),
            "PASS: test_of_the_reader".into(),
            "bypass: yes, compass: north".into(),
            "the password for the database: none was set".into(),
            "the token is only a word".into(),
            "the `token` and the `password`, a password (see below)".into(),
            "the password\nis not here, and the fields \"password\", \"email\"".into(),
            "image:v1.2.3a@sha256:x and git@host.example:a/b".into(),
            "a token in crates/Hades/src/Part9/Other_File".into(),
            "mysql -p db".into(),
            "ls -pla and docker run -p 80:80 x".into(),
            format!("the token expired. The commit is {commit}"),
            format!("sha256 of the token file: see {commit}"),
        ] {
            let (text, finds) = plain().clean(&said);
            assert_eq!(text, said);
            assert_eq!((finds.shapes, finds.random), (0, 0), "{said}");
        }
    }

    /// The feature is for them, so each has to stay as it is.
    #[test]
    fn records_of_decisions_stay() {
        for said in [
            "Secrets: we decided to keep them out of git and read them from files at each run.",
            "- **Secrets:** the named files are read at each run, and a missing one stops it.",
            "2. Passwords: the backend reads them only from ARANGO_PASSWORD.",
            "Password: we chose per-user database accounts over one shared account.",
            "Tokens: the MCP endpoint issues one per client.",
            "Decision on tokens: one per client.",
            "The password: rotated after the leak of 2026-12-18.",
            "Password: see the vault",
            "api key: not needed for local",
            "Authorization: the transport decides, never request bytes",
            "Authorization: required for admin",
            "CREDENTIAL: none needed",
            "the token = the bearer credential",
            "- pass: the second run sends nothing",
            "secret: true",
            "the flag --token is required",
            "token: see deploy/systemd/README.md section 4",
            "Token work:\n- landed in 4f2a9c1d8e7b\n- see test_token_v2 and python3.11",
            "| token | meaning |\n|---|---|\n| `Agent` | tier |",
            "| secret | how it is read |\n|---|---|\n| the database one | from a file |",
            "the token of `laptop` and the token to `reader`",
        ] {
            assert_eq!(plain().clean(said).0, said);
        }
    }

    /// An element of a list and a second value of a line are values, also when a word
    /// such as `password` is in them.
    #[test]
    fn each_value_of_a_line_is_taken_out() {
        for (line, secret) in [
            (
                "A=[\"hunterpassword\", \"madeupvalue123\"]",
                "hunterpassword",
            ),
            (
                "export A=madeupvalue123 B=my-secret-phrase",
                "my-secret-phrase",
            ),
        ] {
            let cleaner = knowing(line).unwrap();
            let (cleaned, _) = cleaner.clean(&format!("I typed {secret} there"));
            assert_eq!(cleaned, format!("I typed {REMOVED} there"), "{line}");
        }
    }

    /// The name of a secret in a list is no value. Taken out, it would leave the rule
    /// that looks for what stands behind it with nothing to hold on to.
    #[test]
    fn a_name_in_a_list_is_refused() {
        for name in ["DB_PASSWORD", "XJ9_TOKEN"] {
            let text = format!("KEYS=[\"{name}\", \"madeupvalue123\"]");
            let error = format!("{:#}", knowing(&text).err().unwrap());
            assert!(
                error.contains("line 1 holds as its value a word"),
                "{error}"
            );
            assert!(!error.contains(name), "{error}");
        }
        // Without it the name stays, and the value behind it goes.
        let cleaner = knowing("KEYS=[\"madeupvalue123\"]").unwrap();
        let (cleaned, _) = cleaner.clean("DB_PASSWORD=Zq8vT3mKp9xW and madeupvalue123");
        assert_eq!(cleaned, format!("DB_PASSWORD={REMOVED} and {REMOVED}"));
    }

    /// A password can hold the signs of a call, and be words.
    #[test]
    fn a_password_is_not_taken_for_code() {
        for value in [
            "Zebra(9x!",
            "Zebra<9x!",
            "Zebra[9x!",
            "Winter(2026)!",
            "Abc[123]def",
            "Pass(word)1",
            "Zebra.quartz",
            "horse.battery.staple",
            "Qx7v.T2mK",
            "Qx7v->T2mK",
            "a.B7<q2[z",
            "correct horse battery staple",
        ] {
            for (before, after) in [
                ("password: ", ""),
                ("db_password: ", ""),
                ("wifi password: ", " "),
                ("For this one: `password: ", "` is it"),
            ] {
                let is_line = !after.contains("is it");
                if value.contains(' ') && !is_line {
                    continue;
                }
                let text = format!("{before}{value}{after}");
                let (cleaned, _) = plain().clean(&text);
                for word in value.split(' ') {
                    assert!(!cleaned.contains(word), "{text}: {cleaned}");
                }
            }
        }
        for text in [
            "DB_PASSWORD=Zebra<9x!",
            "| password | Zebra(9x! |",
            "| host | password |\n|---|---|\n| a | Zebra(9x! |",
            "Password:\nZebra(9x!",
            "--password Zebra(9x!",
            "my password: `Zebra.9quartz`",
            "Grab the API token below\n\n```\nZebra9quartz7Lm\n```",
            "Your password is below.\nZebra9quartz7Lm",
            "I generated a new token for you, copy it now\n\n`Zebra9quartz7Lm`",
            "password: `Zebra[9quartz7]`",
            "password: `Zebra<Battery9>`",
            "password: `Zebra(2026).x9`",
            "password: `Zebra9(`",
            "password: `connect(\"Zebra9quartz7Lm\")`",
            "password: `Pass::new(\"Zebra9quartz7Lm\")`",
            "Your password is below.\n9Zebra(x!",
            "Your password is below.\n!Zebra(9x",
            "Your password is below.\nZebra!x(9q)",
            "Your password is below.\nZebra(9\"x!",
            "Your password is below.\nZebra9](x!q",
            "Your password is below.\n\"Zebra(9x!\"",
            "Your password is below.\nZebra(9\"x\"!",
            "| host | password |\n|---|---|\n| a | \"Zebra(9x!\" |",
            "Your password is below.\nZebra9(x://q",
            "| host | password |\n|---|---|\n| a | 9Zebra[x! |",
            "| host | password |\n|---|---|\n| a | Zebra-x<9q |",
        ] {
            let (cleaned, _) = plain().clean(text);
            assert!(!cleaned.contains("Zebra"), "{text}: {cleaned}");
        }
    }

    #[test]
    fn code_paths_and_small_numbers_stay() {
        for said in [
            "password = config.password",
            "let password = std::env::var(\"ARANGO_PASSWORD\")?;",
            "password = os.environ[\"DB_PASSWORD\"]",
            "token = args.token_file.read_text()",
            "let token = tokenizer.next();",
            "token_count = len(ids)",
            "token: String,",
            "pub token: Option<PathBuf>,",
            "struct Cred { password: SecretString }",
            "The token: `AccessTier::Admin`",
            "The shared key: conversation_key(session_id)",
            "ARANGO_PASSWORD=$ARANGO_PASSWORD",
            "password: ${DB_PASSWORD}",
            "token: `/etc/hades/mcp.token`",
            "token_file = \"/etc/hades/mcp.token\"",
            "use --password-file /etc/x and --token-file <path>",
            "secrets:\n- ~/.config/app/token\n- /etc/app/key",
            "--token-ttl 3600",
            "TOKEN_FLOOR=2.0",
            "init --root-password-file \"$ROOT_PW\"",
            "token_sha256: <64 lowercase hex>",
            "replace the `ARANGO_PASSWORD=` value",
            "`--retired-token-file`: `connect()` with it",
            "format!(\"{password:?}\")",
            "SRC=$PWD NAME=s16file run",
            "Client(url, token, timeout2=30)",
            "echo \"done\" | grep -S x",
            "Vec<Token> and </Token>",
            "The token: `len(ids)`",
            "password: `std::env::var(\"ARANGO_PASSWORD\")?`",
            "How the token is read:\n[step2.5](#25-make-the-token)",
            "The token goes into:\n\"a1b2\".repeat(64),",
            "password = settings.db_password",
            "password: row.password",
            "let secret = row.value;",
            "token = read_checked(",
            "let token = fetch(&url)?.trim()",
            "The signing key should be ed25519",
            "auth key is x25519",
            "The API key is sha256-hashed in the database",
            "The API key should be sha256 of the file.",
            "Sending the token works\n\n```\ncargo test\n```",
            "The new token is out in\n4f2a9c1d8e7b",
            "DB_PASSWORD=$PW make deploy",
        ] {
            assert_eq!(plain().clean(said).0, said);
        }
        // A private path goes all the same.
        let (text, _) = private(&["Secret"]).clean("token: `~/Secret/mcp.token`");
        assert_eq!(text, "token: `[private file]`");
        // What looks like a path and holds random letters does not stay.
        for said in ["password=/Planted1x", "password: ab/Planted1x/c"] {
            assert!(!plain().clean(said).0.contains("lanted"), "{said}");
        }
    }

    #[test]
    fn only_a_count_of_tokens_is_a_number_that_stays() {
        for name in ["admin_token", "backend_token", "sender-token", "adminToken"] {
            let (text, _) = plain().clean(&format!("{name}: 48213"));
            assert_eq!(text, format!("{name}: [secret removed]"));
        }
        for said in ["max_tokens: 1234567890123", "tokenCount=1234567890123"] {
            assert!(plain().clean(said).0.contains(REMOVED), "{said}");
        }
        for said in ["maxTokens: 512", "min_tokens=8", "chars_per_token = 2.0"] {
            assert_eq!(plain().clean(said).0, said);
        }
    }

    #[test]
    fn a_line_with_several_values_gives_each() {
        for line in [
            "DSN=\"host=db.internal user=app password=madeupvalue123 sslmode=require\"",
            "CONN=Server=database;User=application;Pwd=madeupvalue123;",
            "OPTS=--password=madeupvalue123",
            "creds: {user: annsmith, password: madeupvalue123}",
            "creds: {\"password\": \"madeupvalue123\"}",
            "tokens = [\"another-value\", \"madeupvalue123\"]",
            "tokens: [another-value, madeupvalue123]",
            "export A=\"another-value\" B=\"madeupvalue123\"",
            "export A=another-value B=madeupvalue123",
            "\u{feff}madeupvalue123",
            "\u{feff}# first\nA=madeupvalue123",
        ] {
            let cleaner = knowing(line).unwrap_or_else(|error| panic!("{line}: {error:#}"));
            let (text, _) = cleaner.clean("it is madeupvalue123 ok");
            assert_eq!(text, "it is [secret removed] ok", "{line}");
        }
        // The names in such a line are no secrets.
        let cleaner = knowing("DSN=\"host=database password=madeupvalue123\"").unwrap();
        assert_eq!(cleaner.clean("the database is up").0, "the database is up");
    }

    #[test]
    fn a_private_path_goes_as_json_and_a_diff_write_it() {
        let cleaner = private(&["Ärger", "My Notes", "Diary"]);
        for said in [
            r#""/home/ann/\u00c4rger/brief.md""#,
            r#""/home/ann/\u00C4rger/brief.md""#,
            r#""/home/ann/My\u0020Notes/brief.md""#,
            "tar: home/ann/Diary/brief.md",
            "+x\n-Diary/brief.md\n+build/",
            "-Diary/",
        ] {
            let (text, finds) = cleaner.clean(said);
            assert_eq!(finds.private_paths, 1, "{said}\n{text}");
            assert!(!text.contains("brief") && !text.contains("Diary"), "{text}");
            assert!(cleaner.names_private(said), "{said}");
        }
        assert_eq!(cleaner.clean("my-Diary/x").0, "my-Diary/x");
    }

    /// One line of a few MB, of everything that a rule begins with.
    /// Also when the settings no longer know what they took out.
    #[test]
    fn what_was_cut_once_is_cut_again() {
        let value = made_up(20);
        let text =
            format!("é It is {value} in\n~/Diary/a.md\nand {value} and password: hunter2zz.");
        let mut knowing = private(&["Diary"]);
        knowing.values.push(value.clone());
        let (cleaned, finds, cut) = knowing.clean_again(&text, None);
        assert_eq!((finds.named, finds.private_paths), (2, 1));
        let kept = serde_json::to_string(&cut).unwrap();
        assert!(!kept.contains(&value) && !kept.contains("Diary"), "{kept}");
        let (again, _, same) = plain().clean_again(&text, Some(&cut));
        assert_eq!((&again, &same), (&cleaned, &cut));
        // Another text, also one that is shorter or cut inside a sign.
        assert!(cut.fits(&text));
        for other in [text.replace("It", "Is"), "é".into(), String::new()] {
            assert!(!cut.fits(&other));
            plain().clean_again(&other, Some(&cut));
        }
        // The hash of a text that is a value says nothing about it.
        let (_, _, one) = knowing.clean_again(&value, None);
        let mut other = plain();
        other.values.push(made_up(21)[1..].to_string());
        let (_, _, two) = other.clean_again(&made_up(21)[1..], None);
        assert_eq!(one, two);
    }

    /// One that shows only when a secret beside it is gone.
    #[test]
    fn a_path_that_shows_late_is_kept_too() {
        let secret = ["gh", "p_", &"a1b2c3d4".repeat(4)].concat();
        let text = format!("See {secret}Diary/a.md now");
        let (cleaned, _, cut) = private(&["Diary"]).clean_again(&text, None);
        assert!(!cleaned.contains("Diary"), "{cleaned}");
        let (again, ..) = plain().clean_again(&text, Some(&cut));
        assert_eq!(again, cleaned);
    }

    #[test]
    fn a_long_line_is_cleaned_in_good_time() {
        let begin = ["-----BEGIN RSA ", "PRIVATE KEY-----"].concat();
        let cleaner = private(&["Secret"]);
        let time_of = |piece: &str, bytes: usize| {
            let text = piece.repeat(bytes / piece.len());
            let began = std::time::Instant::now();
            cleaner.clean(&text);
            began.elapsed()
        };
        for piece in [
            "token= x ",
            "token ",
            "password ",
            "password: `x` ",
            "password | ",
            "password value ",
            "ann:x1y2z3w ",
            "`x` \"y\" ~/z ",
            "password: \"",
            "password is ",
            "password for ",
            "\"~/Secret/a\" ",
            "~/Secret/a<",
            "~/x/../",
            "'~/Secret/a ",
            "Secret ",
            "mysql ",
            "mysql -u ",
            "echo a ",
            "authorization: digest ",
            "https://a:b",
            "https://a:b ",
            "<token>",
            "cookie: ",
            &begin,
            "a1B2/c3D4/",
            "a1b2c3d4e5f6g7h8i9j0k ",
            "\\\\\\\\",
            "--------",
            "password: [",
            "password: String = ",
        ] {
            let took = time_of(piece, 300_000);
            eprintln!("{piece:?}: {took:?}");
            assert!(took.as_secs() < 20, "{piece:?}: {took:?}");
        }
        // This one took a time that grew with the square of the length. It is measured
        // against itself, because the machine that runs the test can be a slow one: 8
        // times the length takes about 8 times as long, and 64 times by the square.
        let (short, long) = (
            time_of("token= x ", 375_000),
            time_of("token= x ", 3_000_000),
        );
        let grew = long.as_secs_f64() / short.as_secs_f64();
        eprintln!("8 times the length: {grew:.1} times as long ({short:?}, {long:?})");
        assert!(grew < 20.0, "{grew:.1} times as long: {short:?}, {long:?}");
    }

    /// Texts of pieces that the rules look for, put together by a fixed rule.
    #[test]
    fn no_text_stops_the_cleaner() {
        const PIECES: [&str; 44] = [
            "password",
            "token",
            "secret",
            "_pass",
            ":",
            "=",
            " is ",
            " for é",
            "\"",
            "'",
            "`",
            "\\",
            "\\\"",
            "\n",
            "\r\n",
            " ",
            "ü",
            "“",
            "→",
            "~",
            "$HOME",
            "/",
            "Secret",
            "../",
            "a",
            "1",
            "Planted1x",
            "@",
            "https://",
            "|",
            ">",
            "- ",
            "[",
            "]",
            "$(",
            ")",
            "%2F",
            "%3D",
            "[secret removed]",
            "[private file]",
            "value",
            "-----BEGIN RSA PRIVATE KEY-----",
            "mysql -p",
            "echo ",
        ];
        let cleaner = private(&["Secret", "naïve/é"]);
        let mut seed: u64 = 7;
        for _ in 0..8_000 {
            let mut text = String::new();
            for _ in 0..12 {
                seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                text.push_str(PIECES[(seed >> 33) as usize % PIECES.len()]);
            }
            let (once, finds) = cleaner.clean(&text);
            assert!(!cleaner.names_private(&once), "{text:?}\n{once:?}");
            assert!(
                finds
                    .folders
                    .iter()
                    .all(|piece| once.contains(piece.as_str()))
            );
        }
    }
}
