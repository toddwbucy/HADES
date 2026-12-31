//! Private paths and secrets out of a text, before anything else is done with it (g16).
//!
//! The order is fixed: private paths, the values of the secret files that the settings
//! name, known shapes, and long random strings beside a word such as `token`. This is a
//! net and not a promise: a password in plain words looks like any other word. Where a
//! rule is in doubt it takes out more than it must.

use std::collections::BTreeSet;
use std::ops::{AddAssign, Range};
use std::os::unix::fs::MetadataExt;
use std::path::{Component, Path, PathBuf};
use std::sync::LazyLock;

use anyhow::Context;
use base64::Engine;
use base64::engine::general_purpose::{STANDARD, STANDARD_NO_PAD, URL_SAFE_NO_PAD};
use regex::{Captures, Regex};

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
                    r"(?P<full>(?:{home}){SLASH}(?:{below}))|(?P<project>{project})|(?:\./)?(?P<bare>{below})"
                ))?)
            }
        };
        let detours = format!(r#"(?:{home}){SLASH}[^\s"'`<>|]*?\.\.[^\s"'`<>|]*"#);
        Ok(Self {
            roots,
            dashed,
            private: settings.private.clone(),
            closed: settings.closed.clone(),
            open: settings.open.clone(),
            paths,
            detours: Regex::new(&detours)?,
            values,
        })
    }

    /// The text without private paths and without the secrets that are recognized.
    pub(crate) fn clean(&self, text: &str) -> (String, Finds) {
        let mut finds = Finds::default();
        let (mut text, private_paths) = self.without_private(text);
        finds.private_paths = private_paths;
        for value in &self.values {
            let count = text.matches(value.as_str()).count() as u64;
            if count > 0 {
                finds.named += count;
                text = text.replace(value.as_str(), REMOVED);
            }
        }
        for step in [without_known_shapes, without_keyed_values] {
            let count;
            (text, count) = step(&text);
            finds.shapes += count;
        }
        (text, finds.random) = without_random_strings(&text);
        finds.folders = self.pieces_with_a_path(&text);
        (text, finds)
    }

    /// Whether a text names a private or closed folder by one of its spellings.
    pub(crate) fn names_private(&self, text: &str) -> bool {
        self.without_private(text).1 > 0
    }

    /// Whether nothing of a conversation in this folder is sent: the folder is private
    /// or closed, or it is hidden and the settings do not open it, as on the map. Where
    /// a link leads counts too. A folder outside the home folder is not withheld.
    pub(crate) fn is_withheld(&self, path: &Path) -> bool {
        if !path.is_absolute() {
            return true;
        }
        let real = crate::map::absolute(path).unwrap_or_else(|_| path.to_path_buf());
        [straight(path), straight(&real)].iter().any(|path| {
            let below = self
                .roots
                .iter()
                .find_map(|root| path.strip_prefix(root).ok());
            below.is_some_and(|below| self.hides(below))
        })
    }

    /// Whether the settings name this folder, or one above it, as private or closed.
    pub(crate) fn is_marked(&self, path: &Path) -> bool {
        let real = crate::map::absolute(path).unwrap_or_else(|_| path.to_path_buf());
        [straight(path), straight(&real)].iter().any(|path| {
            let mut below = self
                .roots
                .iter()
                .filter_map(|root| path.strip_prefix(root).ok());
            below.any(|below| {
                let mut entries = self.private.iter().chain(&self.closed);
                entries.any(|entry| below.starts_with(entry))
            })
        })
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

    fn without_private(&self, text: &str) -> (String, u64) {
        let Some(paths) = &self.paths else {
            return (text.to_string(), 0);
        };
        let mut found: Vec<Range<usize>> = Vec::new();
        for detour in self.detours.find_iter(text) {
            let spelled = detour.as_str().trim_end_matches(PATH_TAIL);
            if self.leads_to_private(spelled) {
                let known = detour.start() + spelled.len();
                found.push(detour.start()..end_of_path(text, detour.start(), known));
            }
        }
        let mut at = 0;
        while let Some(captures) = paths.captures_at(text, at) {
            let all = captures.get_match();
            if is_a_folder(text, &captures) {
                at = end_of_path(text, all.start(), all.end());
                found.push(all.start()..at);
            } else {
                at = all.start() + text[all.start()..].chars().next().map_or(1, char::len_utf8);
            }
        }
        found.sort_by_key(|range| range.start);
        let mut left = String::with_capacity(text.len());
        let (mut done, mut count) = (0, 0);
        for range in found {
            if range.start >= done {
                left.push_str(&text[done..range.start]);
                left.push_str(PRIVATE_FILE);
                count += 1;
            }
            done = done.max(range.end);
        }
        left.push_str(&text[done..]);
        (left, count)
    }

    fn leads_to_private(&self, spelled: &str) -> bool {
        let plain = spelled
            .replace('\\', "")
            .replace("%2F", "/")
            .replace("%2f", "/");
        let below = self
            .roots
            .iter()
            .find_map(|root| plain.strip_prefix(root.to_str()?))
            .or_else(|| plain.split_once('/').map(|(_, below)| below));
        let Some(below) = below else {
            return false;
        };
        let below = straight(&Path::new("/").join(below.trim_start_matches('/')));
        let hidden = [&self.private, &self.closed];
        let below = below.strip_prefix("/").unwrap_or(&below);
        let mut hidden = hidden.into_iter().flatten();
        hidden.any(|entry| below.starts_with(entry))
    }

    /// The pieces of a text that hold a path, each with the four words before and
    /// behind it: the name of a folder can hold spaces.
    fn pieces_with_a_path(&self, text: &str) -> BTreeSet<String> {
        const WORDS: usize = 4;
        let mut pieces = BTreeSet::new();
        for line in text.lines() {
            let words: Vec<&str> = line.split(' ').collect();
            let mut piece: Option<Range<usize>> = None;
            for (index, word) in words.iter().enumerate() {
                let holds_one = word.contains(['/', '~'])
                    || word.contains("%2F")
                    || word.contains("%2f")
                    || self.dashed.iter().any(|root| word.contains(root));
                if !holds_one {
                    continue;
                }
                let around = index.saturating_sub(WORDS)..(index + WORDS + 1).min(words.len());
                piece = match piece {
                    Some(open) if around.start <= open.end => Some(open.start..around.end),
                    Some(done) => {
                        pieces.insert(words[done].join(" "));
                        Some(around)
                    }
                    None => Some(around),
                };
            }
            pieces.extend(piece.map(|last| words[last].join(" ")));
        }
        pieces
    }
}

/// Signs at the end of a path that belong to the sentence.
const PATH_TAIL: [char; 11] = ['.', ',', ';', ':', '!', '?', ')', ']', '}', '*', '_'];

/// A slash as a path in a text can hold it: also doubled, JSON-escaped or URL-encoded.
const SLASH: &str = r"(?:\\{0,4}/(?:\.?/)*|%2[Ff])";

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
                ' ' => r"(?:\\{0,4} |%20|\+)".to_string(),
                c if c.is_alphanumeric() && c.is_ascii() => c.to_string(),
                c => {
                    let mut utf8 = [0; 4];
                    let bytes = c.encode_utf8(&mut utf8).bytes();
                    let encoded: String = bytes.map(|b| format!("%{b:02X}")).collect();
                    let plain = regex::escape(&c.to_string());
                    format!(r"(?:\\{{0,4}}{plain}|(?i:{encoded}))")
                }
            })
            .collect()
    };
    let parts: Vec<String> = path.split('/').map(name).collect();
    parts.join(SLASH)
}

/// The pattern of every way to write the home folder.
fn home_spellings(roots: &[PathBuf]) -> String {
    let mut all = Vec::new();
    for root in roots {
        let root = root.to_string_lossy();
        all.push(format!("{SLASH}{}", spelling(root.trim_matches('/'))));
        if let Some(name) = root.rsplit('/').next().filter(|name| !name.is_empty()) {
            all.push(format!("~{}", spelling(name)));
        }
    }
    all.push(r"~|\$HOME|\$\{HOME\}".into());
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
    let goes_on = match first {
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
    let slash = |text: &str| text.starts_with(['/', '\\']) || text.starts_with("%2");
    let before = &text[..all.start()];
    let escape = ["\\n", "\\r", "\\t"]
        .iter()
        .any(|end| before.ends_with(end));
    let apart = |c: char| !c.is_alphanumeric() && !matches!(c, '_' | '-' | '.' | '/' | '~' | '\\');
    (bare.as_str().contains(['/', '%']) || slash(behind))
        && (escape || before.chars().next_back().is_none_or(apart))
}

/// Where a path ends that begins at `start`, and of which `known` ends its folder.
///
/// Between quotes it ends with them. Otherwise at a space, and a name that ends in no
/// extension there goes on for up to four more words, if one of them has it.
fn end_of_path(text: &str, start: usize, known: usize) -> usize {
    static EXTENSION: LazyLock<Regex> = pattern!(r"\.[A-Za-z0-9]{1,8}(?::\d+)*$");
    const MARKS: [char; 3] = ['"', '\'', '`'];
    let line = text[known..]
        .find(['\n', '\r'])
        .map_or(text.len(), |end| known + end);
    let quote = text[..start].chars().next_back();
    if let Some(quote) = quote.filter(|c| MARKS.contains(c))
        && let Some(end) = text[known..line].find(quote)
    {
        return known + end;
    }
    // One word: up to a space without a backslash before it.
    let word = |from: usize| -> usize {
        let mut rest = text[from..line].char_indices().peekable();
        while let Some((at, c)) = rest.next() {
            match c {
                '\\' if rest.peek().is_some_and(|(_, next)| !MARKS.contains(next)) => {
                    rest.next();
                }
                '\\' | '<' | '>' | '|' => return from + at,
                c if c.is_whitespace() || MARKS.contains(&c) => return from + at,
                _ => {}
            }
        }
        line
    };
    let trimmed = |end: usize| known + text[known..end].trim_end_matches(PATH_TAIL).len();
    let mut at = word(known);
    let first = trimmed(at);
    if first <= known + 1 || EXTENSION.is_match(&text[known..first]) {
        return first;
    }
    for _ in 0..4 {
        if !text[at..line].starts_with(' ') {
            break;
        }
        at = word(at + 1);
        if EXTENSION.is_match(&text[known..trimmed(at)]) {
            return trimmed(at);
        }
    }
    first
}

/// The secrets of a file: each line that is no comment, and the value alone of a line
/// with a name and a value.
fn values_of(path: &Path) -> anyhow::Result<Vec<String>> {
    static NAMED: LazyLock<Regex> =
        pattern!(r"^(?:export\s+)?[A-Za-z_][A-Za-z0-9_.-]*\s*[=:]\s*(.+)$");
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
    anyhow::ensure!(
        !text.trim_start().starts_with(['{', '[']),
        "it holds JSON. A secret file has one value on each line, or a name and a value"
    );
    let mut values = Vec::new();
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
        let value = NAMED.captures(line).map(|found| {
            let value = found.get(1).map_or("", |value| value.as_str()).trim();
            let inner = ['"', '\'']
                .iter()
                .find_map(|quote| value.strip_prefix(*quote)?.strip_suffix(*quote));
            inner.unwrap_or(value)
        });
        // The end of a base64 text looks like a name with nothing behind it.
        let value = value.filter(|value| !value.chars().all(|c| c == '='));
        let short = value.unwrap_or(line).chars().count() < MIN_SECRET;
        if short && in_key {
            continue;
        }
        anyhow::ensure!(
            !short,
            "line {number} holds a value of fewer than {MIN_SECRET} characters. It would be \
             taken out of ordinary words too. A secret file holds secrets alone"
        );
        values.extend(value.map(str::to_string));
        values.push(line.to_string());
    }
    anyhow::ensure!(!values.is_empty(), "it holds no value");
    Ok(values)
}

/// A value as it is, JSON-escaped once and twice, URL-encoded and in base64.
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
    forms.insert(value.to_string());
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

/// Secrets that are known by their beginning, and the ones in an address or a header.
fn without_known_shapes(text: &str) -> (String, u64) {
    // A word can stand right behind a URL-encoded sign or a JSON-escaped line end.
    const EDGE: &str = r"(?:\b|%[0-9A-Fa-f]{2}|\\[nrt])";
    static KEY_BLOCK: LazyLock<Regex> = pattern!(concat!(
        r"(?s)-----BEGIN [A-Z0-9 ]{0,40}PRIVATE KEY(?: BLOCK)?-----",
        r"(?:.*?-----END [A-Z0-9 ]{0,40}PRIVATE KEY(?: BLOCK)?-----",
        r"|(?:(?:\s|\\[nr])*[A-Za-z0-9+/=]{16,})*)"
    ));
    static TOKENS: LazyLock<Regex> = pattern!(&format!(
        r"(?x)
        gh[opsur]_[A-Za-z0-9]{{16,}}
        | github_pat_[A-Za-z0-9_]{{16,}}
        | glpat-[A-Za-z0-9_-]{{16,}}
        | xox[a-z]-[A-Za-z0-9-]{{10,}}
        | xapp-[A-Za-z0-9-]{{10,}}
        | hf_[A-Za-z0-9]{{16,}}
        | npm_[A-Za-z0-9]{{16,}}
        | pypi-[A-Za-z0-9_-]{{16,}}
        | AIza[A-Za-z0-9_-]{{30,}}
        | AGE-SECRET-KEY-1[A-Z0-9]{{16,}}
        | (?:AKIA|ASIA)[A-Z0-9]{{16}}
        | {EDGE}[sr]k_(?:live|test)_[A-Za-z0-9]{{10,}}
        | {EDGE}sk-[A-Za-z0-9_-]{{16,}}
        | eyJ[A-Za-z0-9_-]{{8,}}\.[A-Za-z0-9_-]{{4,}}\.[A-Za-z0-9_-]*"
    ));
    static ADDRESS: LazyLock<Regex> = pattern!(concat!(
        r#"(?P<keep>[A-Za-z][A-Za-z0-9+.-]*:(?:\\?/){2})"#,
        r#"(?:[^\s/@:"'`<>]*:[^\s/"'`<>]+|[A-Za-z0-9_.~-]{16,})(?P<at>@)"#
    ));
    static HEADER: LazyLock<Regex> = pattern!(concat!(
        r#"(?i)(?P<keep>authorization[*`"'\\]{0,4}[ \t]*[:=][ \t]*(?:\\?["'`])?)"#,
        r#"(?:digest [^\r\n"'`]*"[^\r\n]*|(?:[a-z][a-z0-9-]*[ \t]+)?[^\s"'`\\]+)"#
    ));
    static BEARER: LazyLock<Regex> =
        pattern!(r"(?i)(?P<keep>\bbearer[ \t]+)[A-Za-z0-9._~+/=-]{16,}");
    static USER_FLAG: LazyLock<Regex> =
        pattern!(r#"(?P<keep>(?:^|\s)(?:-u|--user|--proxy-user)[ =]["']?)[^\s"':]+:[^\s"']+"#);
    let mut text = text.to_string();
    let mut count = 0;
    let patterns = [&KEY_BLOCK, &TOKENS, &ADDRESS, &HEADER, &BEARER, &USER_FLAG];
    for pattern in patterns {
        let replaced = pattern.replace_all(&text, |found: &Captures| {
            let group = |name: &str| found.name(name).map_or("", |part| part.as_str());
            let (keep, at) = (group("keep"), group("at"));
            // What an earlier step took out is not counted twice.
            if found[0][keep.len()..].starts_with(REMOVED.split(' ').next().unwrap_or(REMOVED)) {
                return found[0].to_string();
            }
            count += 1;
            format!("{keep}{REMOVED}{at}")
        });
        text = replaced.into_owned();
    }
    (text, count)
}

/// The words that a secret stands behind.
const WORD: &str = concat!(
    r"(?i:(?:password|passwd|passphrase|secret|token|api[ _-]?key|credential",
    r"|private[ _-]?key|access[ _-]?key|\bpwd)",
    r"(?:s|key|value|id|hash)?(?:[_-][a-z0-9_-]{0,40}|[0-9]{0,4}))"
);

/// The value after a word such as `password`, with `:` or `=` between them, or behind
/// a flag such as `--token`.
fn without_keyed_values(text: &str) -> (String, u64) {
    static KEYED: LazyLock<Regex> = pattern!(&format!(
        r#"(?P<flag>--[A-Za-z0-9-]*{WORD}[ \t]+)|(?P<word>{WORD})[*`"'\\]{{0,4}}[ \t]*(?::=|=>|:|={{1,3}})\*{{0,2}}[ \t]*"#
    ));
    let mut left = String::with_capacity(text.len());
    let (mut done, mut count) = (0, 0);
    while let Some(found) = KEYED.captures_at(text, done) {
        let (start, open) = found
            .get(0)
            .map_or((done, done), |all| (all.start(), all.end()));
        let word = found.name("word").map_or("", |word| word.as_str());
        let line_start = text[..start].rfind(['\n', '\r']).map_or(0, |end| end + 1);
        let alone = text[line_start..start]
            .chars()
            .all(|c| c.is_whitespace() || matches!(c, '-' | '*' | '>' | '#' | '_' | '|'));
        // "Password: correct horse battery" is a line for itself.
        let whole_line = alone && word.to_lowercase().starts_with("pass");
        let value = value_at(text, open, whole_line, found.name("flag").is_some());
        let value = value.filter(|value| {
            let value = &text[value.clone()];
            // A count of tokens is no secret.
            let counted = word.to_lowercase().ends_with("tokens")
                && value.chars().all(|c| c.is_ascii_digit() || c == '_');
            !counted
        });
        match value {
            Some(value) => {
                left.push_str(&text[done..value.start]);
                left.push_str(REMOVED);
                count += 1;
                done = value.end;
            }
            None => {
                left.push_str(&text[done..open]);
                done = open;
            }
        }
    }
    left.push_str(&text[done..]);
    (left, count)
}

/// The value that begins at `at`, and `None` when there is none or it is out already.
fn value_at(text: &str, at: usize, whole_line: bool, flag: bool) -> Option<Range<usize>> {
    const MARKS: [char; 3] = ['"', '\'', '`'];
    let rest = &text[at..];
    let line = &rest[..rest.find(['\n', '\r']).unwrap_or(rest.len())];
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
    if line.trim().is_empty() {
        return if flag {
            None
        } else {
            value_below(text, at + line.len())
        };
    }
    let slashes = line.len() - line.trim_start_matches('\\').len();
    if let Some(quote) = line[slashes..].chars().next().filter(|c| MARKS.contains(c)) {
        let start = slashes + 1;
        let end = if slashes > 0 {
            line[start..].find(&line[..start]).map(|end| start + end)
        } else {
            let mut escaped = false;
            line[start..].char_indices().find_map(|(index, c)| {
                let ends = c == quote && !escaped;
                escaped = c == '\\' && !escaped;
                ends.then_some(start + index)
            })
        };
        return taken(at + start, at + end.unwrap_or(line.len()));
    }
    if (flag && line.starts_with('-')) || is_out(line) {
        return None;
    }
    let word = line.split(char::is_whitespace).next().unwrap_or(line);
    let value = if whole_line { line.trim_end() } else { word };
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

/// The value on the next line that is not empty, when that line is one word.
fn value_below(text: &str, at: usize) -> Option<Range<usize>> {
    let mut start = at;
    for line in text[at..].split_inclusive('\n').take(5) {
        let word = line.trim().trim_matches(['`', '"', '\'']);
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
fn without_random_strings(text: &str) -> (String, u64) {
    static NEXT_TO: LazyLock<Regex> = pattern!(WORD);
    static LONG: LazyLock<Regex> = pattern!(r"[A-Za-z0-9_+=~-]{20,}");
    static UUID: LazyLock<Regex> = pattern!(r"^(?i)[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$");
    let words: Vec<usize> = NEXT_TO
        .find_iter(text)
        .filter(|word| !text[word.end()..].starts_with(" removed]"))
        .map(|word| word.end())
        .collect();
    let mut count = 0;
    let replaced = LONG.replace_all(text, |found: &Captures| {
        let long = &found[0];
        let start = found.get(0).map_or(0, |all| all.start());
        let before = words.partition_point(|end| *end <= start);
        let near = before > 0 && text[words[before - 1]..start].chars().count() <= NEAR;
        let hex = long.bytes().all(|b| b.is_ascii_hexdigit()) && matches!(long.len(), 40 | 64);
        if !near || hex || UUID.is_match(long) || !is_random(long) {
            return long.to_string();
        }
        count += 1;
        REMOVED.to_string()
    });
    (replaced.into_owned(), count)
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
            ("a password: x here", "a password: [secret removed] here"),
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
        let (text, finds) = plain().clean(&format!("the token is {random}, use it"));
        assert_eq!(text, "the token is [secret removed], use it");
        assert_eq!(finds.random, 1);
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
            for (before, after) in [("see ", " now"), ("see `", "` now"), ("(", ").")] {
                let (text, finds) = cleaner.clean(&format!("{before}{path}{after}"));
                let left = text.replace("file:", "");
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
}
