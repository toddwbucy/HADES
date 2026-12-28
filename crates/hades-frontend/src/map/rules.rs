//! The ignore rules of the map (g13 step 1): how the text of a rule file is
//! read, where git's global file is, and what the rules say of one entry.
//!
//! A rule that is accepted and then hides nothing sends a name that the user
//! meant to keep. So a line whose meaning is in doubt is not taken for a rule:
//! it is counted and told, or it stops the run.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use anyhow::Context;
use ignore::Match;
use ignore::gitignore::{Gitignore, GitignoreBuilder};

use super::read_configured;

/// Which program a rule file was written for. It decides how a line is read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Dialect {
    /// `.gitignore`, `.git/info/exclude` and git's global file.
    Git,
    /// `.ignore`, which has the crate's `{a,b}` alternatives.
    Ignore,
    /// `.hadesignore`, as `.ignore`, but a line that can hide nothing is
    /// refused: the file is there only to keep names in.
    Hadesignore,
}

/// The rules of one ignore file.
pub(super) struct Rules {
    pub(super) matcher: Gitignore,
    /// The numbers of the lines that were not taken for a rule.
    pub(super) left_out: Vec<u64>,
}

/// Git's global ignore file, and what its lookup met on the way.
pub(super) struct Global {
    pub(super) matcher: Gitignore,
    /// The file the rules came from.
    pub(super) place: PathBuf,
    pub(super) left_out: Vec<u64>,
    /// The config files that include others, which are not followed.
    pub(super) includes: Vec<PathBuf>,
}

impl Global {
    pub(super) fn none() -> Self {
        Self {
            matcher: Gitignore::empty(),
            place: PathBuf::new(),
            left_out: Vec::new(),
            includes: Vec::new(),
        }
    }
}

/// The rules of git's global ignore file, found from the values of `HOME`,
/// `XDG_CONFIG_HOME` and `GIT_CONFIG_GLOBAL`.
///
/// It is the file that `core.excludesFile` names in `$HOME/.gitconfig`, or
/// else in `$XDG_CONFIG_HOME/git/config`, or else
/// `$XDG_CONFIG_HOME/git/ignore`. When `GIT_CONFIG_GLOBAL` is set, git reads
/// that one config file in place of the two, and so does this. With an empty
/// value or `/dev/null` there is no config file.
///
/// The files are opened even when their folder is private, closed or hidden in
/// the map, as `.config` is by default. They decide what leaves the machine.
///
/// What cannot be read with certainty stops the run: a file that is there and
/// cannot be read, an `excludesFile` in doubt, or one that names no file. Only
/// the default place may be absent.
pub(super) fn global_rules(
    home: Option<&OsStr>,
    xdg: Option<&OsStr>,
    config: Option<&OsStr>,
) -> anyhow::Result<Global> {
    let set = |value: Option<&OsStr>| value.filter(|value| !value.is_empty()).map(PathBuf::from);
    let home = set(home);
    let xdg = set(xdg).or_else(|| home.as_ref().map(|home| home.join(".config")));
    let configs = match config {
        Some(path) if path.is_empty() || path == "/dev/null" => Vec::new(),
        Some(path) => {
            let path = PathBuf::from(path);
            anyhow::ensure!(
                path.is_absolute(),
                "GIT_CONFIG_GLOBAL holds a relative path, which names another file \
                 in each folder"
            );
            vec![path]
        }
        None => {
            let of_home = home.as_ref().map(|home| home.join(".gitconfig"));
            let of_xdg = xdg.as_ref().map(|xdg| xdg.join("git/config"));
            [of_home, of_xdg].into_iter().flatten().collect()
        }
    };

    let mut global = Global::none();
    let mut named = None;
    for path in configs {
        let Some(text) = read_configured(&path, |_| Ok(())).context("git's configuration")? else {
            continue;
        };
        let at = || format!("git's configuration {}", path.display());
        let config = read_git_config(&text).with_context(at)?;
        if config.includes {
            global.includes.push(path.clone());
        }
        let Some(value) = config.excludes else {
            continue;
        };
        let file = match value.strip_prefix("~/") {
            Some(rest) => home
                .as_ref()
                .context("excludesFile names a file below the home folder, and HOME is not set")
                .with_context(at)?
                .join(rest.trim_start_matches('/')),
            None => value.into(),
        };
        named = Some((file, path));
        // Git reads this file last, so its value wins over the next one's.
        break;
    }

    let (place, named_by) = match (named, xdg) {
        (Some((file, config)), _) => (file, Some(config)),
        (None, Some(xdg)) => (xdg.join("git/ignore"), None),
        (None, None) => return Ok(global),
    };
    let text = read_configured(&place, |_| Ok(())).context("git's global ignore file")?;
    let Some(text) = text else {
        if let Some(config) = named_by {
            anyhow::bail!(
                "git's global ignore file {} is not there, and excludesFile in {} names it",
                place.display(),
                config.display()
            );
        }
        return Ok(global);
    };
    let rules = parse_rules(&text, Dialect::Git, &[])
        .with_context(|| format!("git's global ignore file {}", place.display()))?;
    global.matcher = rules.matcher;
    global.left_out = rules.left_out;
    global.place = place;
    Ok(global)
}

/// What the lookup needs of one git config file.
#[derive(Debug, PartialEq, Eq)]
struct GitConfig {
    /// The last `excludesFile` of `[core]`, as it is written.
    excludes: Option<String>,
    /// Whether there is an `include` or `includeIf` section.
    includes: bool,
}

/// Reads one git config file for [`global_rules`].
///
/// It is not a parser of git's configuration. It knows as much as it takes to
/// say in which section a line is and whether the line goes on from the one
/// before. Every other line that holds the key stops the run.
fn read_git_config(text: &[u8]) -> anyhow::Result<GitConfig> {
    let text = text.strip_prefix(b"\xef\xbb\xbf").unwrap_or(text);
    let mut config = GitConfig {
        excludes: None,
        includes: false,
    };
    let mut core = false;
    let mut continued = false;
    let mut quoted = false;
    for (line, number) in text.split(|byte| *byte == b'\n').zip(1_u64..) {
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        let trimmed = line.trim_ascii();
        if !continued {
            if matches!(trimmed.first(), None | Some(b'#' | b';')) {
                continue;
            }
            if let Some(header) = trimmed.strip_prefix(b"[") {
                // A second header on the line leaves the section in doubt.
                core = header
                    .split_at_checked(b"core]".len())
                    .is_some_and(|(name, rest)| {
                        name.eq_ignore_ascii_case(b"core]") && !rest.contains(&b'[')
                    });
                config.includes |= holds(trimmed, b"[include");
            }
        }
        if holds(line, b"excludesfile") {
            let value = excludes_value(trimmed).filter(|_| core && !continued);
            config.excludes = Some(value.with_context(|| {
                format!(
                    "line {number} holds excludesFile in a form that is not read with \
                     certainty. It goes on a line of its own under [core], with a path \
                     that starts with / or ~/ and with no comment after it"
                )
            })?);
        }
        continued = goes_on(line, &mut quoted);
    }
    Ok(config)
}

/// Whether `word`, given in lower case, is in the line in any letter case.
fn holds(line: &[u8], word: &[u8]) -> bool {
    line.windows(word.len())
        .any(|window| window.eq_ignore_ascii_case(word))
}

/// The value of a line `excludesFile = value`, when there is one way to read
/// it: a plain value, or one in quotes, that is a path from `/` or `~/`.
fn excludes_value(line: &[u8]) -> Option<String> {
    let (key, value) = std::str::from_utf8(line).ok()?.split_once('=')?;
    if !key.trim_ascii().eq_ignore_ascii_case("excludesfile") {
        return None;
    }
    let value = value.trim_ascii();
    let value = match value.strip_prefix('"') {
        Some(rest) => rest
            .strip_suffix('"')
            .filter(|value| !value.contains(['"', '\\']))?,
        None => Some(value).filter(|value| !value.contains(['"', '\\', '#', ';']))?,
    };
    let certain = (value.starts_with('/') || value.starts_with("~/"))
        && !value.contains(|character: char| character.is_control());
    certain.then(|| value.to_owned())
}

/// Whether git reads the next line as part of this one: it ends in a backslash
/// that is not itself escaped and not in a comment. `quoted` is carried over.
fn goes_on(line: &[u8], quoted: &mut bool) -> bool {
    let mut bytes = line.iter();
    while let Some(byte) = bytes.next() {
        match byte {
            b'\\' => {
                if bytes.next().is_none() {
                    return true;
                }
            }
            b'"' => *quoted = !*quoted,
            b'#' | b';' if !*quoted => break,
            _ => {}
        }
    }
    *quoted = false;
    false
}

/// The ignore rules one folder adds to those above it.
pub(super) struct Level {
    pub(super) above: Option<Rc<Level>>,
    /// Where the part of a path that these rules match starts.
    pub(super) start: usize,
    /// Whether the folder holds an entry named `.git`, whatever it is. Git's
    /// rules count here and below, because that hides more.
    pub(super) repo: bool,
    /// Whether the folder is surely a repository of its own, so that git's
    /// rules from above end here. An empty `.git` in a downloaded folder must
    /// not switch them off.
    pub(super) border: bool,
    pub(super) hadesignore: Gitignore,
    pub(super) ignore: Gitignore,
    pub(super) gitignore: Gitignore,
    pub(super) exclude: Gitignore,
}

/// Whether the rules ignore an entry.
///
/// There are three kinds of rule file: `.hadesignore`, `.ignore`, and git's.
/// Each is decided on its own, the deepest folder first, and one that says
/// "ignored" is enough. So a `!` takes back only what its own kind hides, and
/// a planted `.ignore` cannot undo a `.gitignore`. The crate has one order for
/// all of them (`dir.rs:430`, `matched_ignore`), where it can.
pub(super) fn ignored(global: &Gitignore, rules: Option<&Level>, rel: &str, is_dir: bool) -> bool {
    let (mut hadesignore, mut ignore, mut gitignore, mut exclude) = (None, None, None, None);
    let mut by_global = false;
    let mut past_border = false;
    for level in std::iter::successors(rules, |level| level.above.as_deref()) {
        let below = &rel[level.start..];
        hadesignore = hadesignore.or_else(|| decide(&level.hadesignore, below, is_dir));
        ignore = ignore.or_else(|| decide(&level.ignore, below, is_dir));
        if past_border {
            continue;
        }
        gitignore = gitignore.or_else(|| decide(&level.gitignore, below, is_dir));
        exclude = exclude.or_else(|| decide(&level.exclude, below, is_dir));
        // The global file is git's, so it counts only in a repository, and
        // from the top of it. The crate matches it from the working directory
        // (`dir.rs:541`), where an anchored rule hides nothing. A `.git` that
        // is no border may not be the top, so the ones above count as well.
        by_global |= level.repo && decide(global, below, is_dir) == Some(true);
        past_border = level.border;
    }
    let git = gitignore.or(exclude).unwrap_or(by_global);
    hadesignore == Some(true) || ignore == Some(true) || git
}

/// Whether git's rules count in the folder with these rules.
pub(super) fn in_repo(rules: Option<&Level>) -> bool {
    std::iter::successors(rules, |level| level.above.as_deref()).any(|level| level.repo)
}

/// The rules in the text of one ignore file. A line that is not certain to
/// mean what it says is left out, and the others stand. `roots` are the paths
/// of the folder that is mapped.
///
/// The crate gets the lines and not the path. It would open the path a second
/// time, follow a link there, and wait on a pipe.
pub(super) fn parse_rules(
    bytes: &[u8],
    dialect: Dialect,
    roots: &[String],
) -> anyhow::Result<Rules> {
    // Paths are matched below the folder, so the matcher needs no root.
    let mut builder = GitignoreBuilder::new("");
    let mut left_out = Vec::new();
    let text = bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(bytes);
    for (line, number) in text.split(|byte| *byte == b'\n').zip(1_u64..) {
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        let parsed = std::str::from_utf8(line).is_ok_and(|line| {
            is_certain(line, dialect, roots)
                && match dialect {
                    Dialect::Git => builder.add_line(None, &with_plain_braces(line)),
                    Dialect::Ignore | Dialect::Hadesignore => builder.add_line(None, line),
                }
                .is_ok()
        });
        if !parsed {
            left_out.push(number);
        }
    }
    // The crate's own error would repeat the text of a rule.
    let matcher = builder.build().ok();
    Ok(Rules {
        matcher: matcher.context("its rules together are too large to be used")?,
        left_out,
    })
}

/// How deep the braces of one line may nest. `globset` 0.4.18 goes down one
/// call for each, so a line made for it overflows the stack, and that ends the
/// program without an error to catch.
const MAX_BRACE_DEPTH: usize = 8;

/// Whether the crate reads a line as the person who wrote it means it.
fn is_certain(line: &str, dialect: Dialect, roots: &[String]) -> bool {
    // In a comment too: a file in UTF-16, or with a carriage return alone as
    // its line end, can look like one long comment and hold rules.
    if line.contains(['\0', '\r']) {
        return false;
    }
    let end = line.trim_end_matches(' ');
    if line.starts_with('#') || end.is_empty() {
        return true;
    }
    // The crate cuts other white space off as well, and git does not.
    if end.ends_with(char::is_whitespace) || line.contains("[[:") {
        return false;
    }
    let mut depth = 0_usize;
    let mut last = Piece::Plain;
    for (piece, text) in pieces(line) {
        last = piece;
        match (piece, text) {
            // Git knows classes such as [:space:] and a backslash in a class.
            // `globset` takes both for the characters they are made of.
            (Piece::Class, _) if text.contains('\\') || text[1..].contains("[:") => return false,
            (Piece::Plain, "{") if dialect != Dialect::Git => {
                depth += 1;
                if depth > MAX_BRACE_DEPTH {
                    return false;
                }
            }
            (Piece::Plain, "}") => depth = depth.saturating_sub(1),
            _ => {}
        }
    }
    // An escaped backslash before a last space: the crate keeps the space, as
    // if it were the space that is escaped.
    if line.ends_with("\\ ") && last != Piece::Escaped {
        return false;
    }
    dialect != Dialect::Hadesignore || can_match(line, roots)
}

/// Whether a line of `.hadesignore` can match a path below its folder at all,
/// and holds nothing that a shell or a comment would explain.
fn can_match(line: &str, roots: &[String]) -> bool {
    let body = line.strip_prefix('!').unwrap_or(line);
    let body = if body.ends_with("\\ ") {
        body
    } else {
        body.trim_end_matches(' ')
    };
    if body.starts_with(char::is_whitespace) || body.starts_with("~/") || body.starts_with('$') {
        return false;
    }
    if is_quoted(body) || !alternatives_are_names(body) {
        return false;
    }
    // The path as it stands without its backslashes, a class as one character.
    let mut path = String::new();
    let mut after_space = false;
    for (piece, text) in pieces(body) {
        let plain = piece == Piece::Plain;
        if plain && after_space && text == "#" {
            return false;
        }
        after_space = plain && text.starts_with(char::is_whitespace);
        path.push_str(match piece {
            Piece::Plain => text,
            Piece::Escaped => &text[1..],
            Piece::Class => "[",
        });
    }
    let below_root = |root: &String| {
        path.strip_prefix(root.as_str())
            .is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
    };
    if roots.iter().any(below_root) {
        return false;
    }
    let path = path.strip_prefix('/').unwrap_or(&path);
    let path = path.strip_suffix('/').unwrap_or(path);
    path.split('/').all(|part| !matches!(part, "" | "." | ".."))
}

/// Whether a rule is a name in quotes, as the settings file has them. Here the
/// quotes would be a part of the name.
fn is_quoted(body: &str) -> bool {
    let name = body.strip_prefix('/').unwrap_or(body);
    let name = name.strip_suffix('/').unwrap_or(name);
    name.len() > 1
        && ['"', '\'']
            .iter()
            .any(|mark| name.starts_with(*mark) && name.ends_with(*mark))
}

/// Whether each alternative in the braces of a rule is a name, as it looks.
///
/// Three forms hide less than they say. A `/` inside the braces ties every
/// alternative to the rule file's own folder, or matches nothing. The crate
/// drops an empty alternative. White space beside a brace or a comma belongs
/// to the name.
fn alternatives_are_names(body: &str) -> bool {
    let mut depth = 0_usize;
    // Of the piece before: it opened an alternative, and it was white space.
    let (mut opened, mut spaced) = (false, false);
    for (piece, text) in pieces(body) {
        let plain = piece == Piece::Plain;
        let space = plain && text.starts_with(char::is_whitespace);
        let mark = plain && depth > 0 && matches!(text, "{" | "," | "}");
        let empty = opened && mark && text != "{";
        let slash = depth > 0 && piece != Piece::Class && text.ends_with('/');
        if slash || empty || (mark && spaced) || (opened && space) {
            return false;
        }
        opened = plain && (text == "{" || (mark && text == ","));
        spaced = space;
        match text {
            "{" if plain => depth += 1,
            "}" if plain => depth = depth.saturating_sub(1),
            _ => {}
        }
    }
    true
}

/// A line of git's files for the crate. Git has no alternatives: a brace there
/// is a character like any other.
fn with_plain_braces(line: &str) -> String {
    let mut plain = String::with_capacity(line.len());
    for (piece, text) in pieces(line) {
        if piece == Piece::Plain && matches!(text, "{" | "}") {
            plain.push('\\');
        }
        plain.push_str(text);
    }
    plain
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Piece {
    /// One character.
    Plain,
    /// A backslash and the character after it.
    Escaped,
    /// A whole `[...]`.
    Class,
}

/// Cuts a rule into its pieces, where `globset` 0.4.18 cuts it (`glob.rs:823`
/// and `glob.rs:962`): a `[` that nothing closes is a plain character, and so
/// is each one after it.
fn pieces(line: &str) -> impl Iterator<Item = (Piece, &str)> {
    let mut rest = line;
    let mut unclosed = false;
    std::iter::from_fn(move || {
        let first = rest.chars().next()?;
        let class = (first == '[' && !unclosed).then(|| class_length(rest));
        unclosed |= class == Some(None);
        let (piece, length) = match (first, class.flatten()) {
            (_, Some(length)) => (Piece::Class, length),
            ('\\', None) => {
                let next = rest[1..].chars().next();
                (Piece::Escaped, 1 + next.map_or(0, char::len_utf8))
            }
            _ => (Piece::Plain, first.len_utf8()),
        };
        let (text, after) = rest.split_at(length);
        rest = after;
        Some((piece, text))
    })
}

/// The length of the class that `text` starts with, if it is closed. A `]`
/// that comes first in it is one of its characters.
fn class_length(text: &str) -> Option<usize> {
    let mut start = 1;
    start += usize::from(text[start..].starts_with(['!', '^']));
    start += usize::from(text[start..].starts_with(']'));
    text[start..].find(']').map(|end| start + end + 1)
}

/// What one set of rules says: ignore, let back in, or nothing.
fn decide(rules: &Gitignore, path: impl AsRef<Path>, is_dir: bool) -> Option<bool> {
    match rules.matched(path, is_dir) {
        Match::None => None,
        Match::Ignore(_) => Some(true),
        Match::Whitelist(_) => Some(false),
    }
}

#[cfg(test)]
mod tests {
    use super::super::MAX_READ;
    use super::super::testing::{Locked, is_superuser, put};
    use super::*;
    use std::fs;

    const DIALECTS: [Dialect; 3] = [Dialect::Git, Dialect::Ignore, Dialect::Hadesignore];

    fn lookup(home: Option<&Path>, xdg: Option<&Path>) -> anyhow::Result<Global> {
        global_rules(home.map(Path::as_os_str), xdg.map(Path::as_os_str), None)
    }

    /// Whether git's global rules, looked up from these two folders, ignore a
    /// file named `x.tmp`.
    fn global_ignores(home: Option<&Path>, xdg: Option<&Path>) -> anyhow::Result<bool> {
        let global = lookup(home, xdg)?;
        Ok(decide(&global.matcher, "x.tmp", false) == Some(true))
    }

    /// The error with which the lookup stops when `.gitconfig` holds `text`.
    fn config_refusal(text: &[u8]) -> String {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(".gitconfig");
        fs::write(&path, text).unwrap();
        let shown = String::from_utf8_lossy(text);
        let error = lookup(Some(dir.path()), None)
            .err()
            .unwrap_or_else(|| panic!("accepted {shown:?}"));
        let error = format!("{error:#}");
        assert!(error.contains(path.to_str().unwrap()), "{error}");
        assert!(error.contains("excludesFile"), "{error}");
        error
    }

    /// Whether a file with this one line gives a rule that hides `path`.
    fn hides(line: &str, dialect: Dialect, path: &str, is_dir: bool) -> bool {
        let rules = parse_rules(line.as_bytes(), dialect, &[]).unwrap();
        decide(&rules.matcher, path, is_dir) == Some(true)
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
        put(&xdg, "none", "");
        let none = format!("[core]\nexcludesfile = {}\n", xdg.join("none").display());
        put(&xdg, "git/config", &none);
        assert!(global_ignores(Some(&home), Some(&xdg)).unwrap());
        fs::remove_file(home.join(".gitconfig")).unwrap();
        assert!(!global_ignores(Some(&home), Some(&xdg)).unwrap());
        put(
            &home,
            ".config/git/config",
            "[core]\nexcludesfile = ~/mine\n",
        );
        assert!(global_ignores(Some(&home), None).unwrap());
    }

    #[test]
    fn the_last_excludes_file_of_core_counts_and_its_path_is_whole() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        put(home, "first", "");
        for name in ["my rules", "a~b", "#1;", "mine"] {
            put(home, name, "*.tmp\n");
        }
        for config in [
            "[core]\nexcludesFile = ~/first\nexcludesFile = ~/mine\n",
            "[core]\nexcludesFile = ~/first\n[user]\nname = x\n[CORE]\nexcludesFile = ~/mine\n",
            "[core]\nexcludesFile = ~/my rules\n",
            "[core]\nexcludesFile = \"~/my rules\"\n",
            "[core]\nexcludesFile = ~/a~b\n",
            "[core]\nexcludesFile = \"~/#1;\"\n",
            "[core]\nexcludesFile = ~//mine\n",
            "[core] # mine\nexcludesFile = ~/mine\n",
            "\u{feff}[core]\nexcludesFile = ~/mine\n",
            "[core]\n# excludesFile = ~/first # old\n; excludesFile\nexcludesFile = ~/mine\n",
            // Not a header, because the line before goes on.
            "[core]\neditor = \"a \\\n[user]\"\nexcludesFile = ~/mine\n",
            // The comment takes the backslash, so the header is one.
            "[user]\nname = x # \\\n[core]\nexcludesFile = ~/mine\n",
        ] {
            put(home, ".gitconfig", config);
            assert!(global_ignores(Some(home), None).unwrap(), "{config}");
        }
    }

    #[test]
    fn an_excludes_file_in_doubt_stops_the_run() {
        for text in [
            "[core] excludesFile = ~/secret\n",
            "[core]\nexcludesFile = ~/secret # mine\n",
            "[core]\nexcludesFile = ~/secret ; mine\n",
            "[core]\nexcludesFile = \"~/secret\" # mine\n",
            "[core]\nexcludesFile = ~/secret\\\n/more\n",
            "[core]\nexcludesFile = \"~/se\\\\cret\"\n",
            "[core]\nexcludesFile = ~/\"secret\"\n",
            "[core]\nexcludesFile = ~someone/secret\n",
            "[core]\nexcludesFile = secret\n",
            "[core]\nexcludesFile = ~\n",
            "[core]\nexcludesFile =\n",
            "[core]\nexcludesFile = \"\"\n",
            "[core]\nexcludesFile = \"\n",
            "[core]\nexcludesFile\n",
            "excludesFile = ~/secret\n",
            "[user]\nexcludesFile = ~/secret\n",
            "[core \"x\"]\nexcludesFile = ~/secret\n",
            "[core] [user]\nexcludesFile = ~/secret\n",
            "[core]\neditor = x \\\nexcludesFile = ~/secret\n",
            // A later good line does not make up for a doubt.
            "[core]\nexcludesFile = secret\nexcludesFile = ~/secret\n",
        ] {
            let error = config_refusal(text.as_bytes());
            assert!(!error.contains("secret"), "{error}");
        }
        config_refusal(b"[core]\nEXCLUDESFILE = ~/\xff\n");
    }

    #[test]
    fn an_excludes_file_that_is_not_there_stops_the_run() {
        let error = config_refusal(b"[core]\nexcludesFile = ~/missing\n");
        assert!(error.contains("missing is not there"), "{error}");
    }

    #[test]
    fn an_excludes_file_below_the_home_needs_home() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "git/config", "[core]\nexcludesFile = ~/mine\n");
        let error = lookup(None, Some(dir.path())).err().expect("no HOME");
        let error = format!("{error:#}");
        assert!(error.contains("HOME is not set"), "{error}");
        assert!(error.contains("git/config"), "{error}");
    }

    #[test]
    fn git_config_global_takes_the_place_of_the_two_files() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path().join("home");
        put(&home, "theirs", "*.bak\n");
        put(&home, "mine", "*.tmp\n");
        put(&home, ".gitconfig", "[core]\nexcludesFile = ~/theirs\n");
        put(dir.path(), "other", "[core]\nexcludesFile = ~/mine\n");
        let ignores = |config: &OsStr| {
            let global = global_rules(Some(home.as_os_str()), None, Some(config)).unwrap();
            decide(&global.matcher, "x.tmp", false) == Some(true)
        };
        assert!(ignores(dir.path().join("other").as_os_str()));
        // With no config file the default place counts, as it does for git.
        put(&home, ".config/git/ignore", "*.tmp\n");
        assert!(ignores(OsStr::new("")));
        assert!(ignores(OsStr::new("/dev/null")));
        assert!(ignores(dir.path().join("missing").as_os_str()));
        let relative = Some(OsStr::new("other"));
        assert!(global_rules(Some(home.as_os_str()), None, relative).is_err());
    }

    #[test]
    fn a_config_file_with_an_include_is_named() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        for (text, told) in [
            ("[include]\npath = more\n", true),
            ("[includeIf \"gitdir:~/work/\"]\npath = more\n", true),
            ("[INCLUDE]\npath = more\n", true),
            ("# [include]\n[user]\nname = [include]\n", false),
        ] {
            put(home, ".gitconfig", text);
            let includes = lookup(Some(home), None).unwrap().includes;
            assert_eq!(includes.len(), usize::from(told), "{text}");
            assert!(includes.iter().all(|path| *path == home.join(".gitconfig")));
        }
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

    /// It asks the guard and never gives the deep line to the crate, which
    /// would end the test process and hide the failure.
    #[test]
    fn braces_that_nest_too_deep_are_not_parsed() {
        let nested = |depth: usize| format!("{}x{}", "{".repeat(depth), "}".repeat(depth));
        for dialect in [Dialect::Ignore, Dialect::Hadesignore] {
            assert!(is_certain(&nested(MAX_BRACE_DEPTH), dialect, &[]));
            assert!(!is_certain(&nested(MAX_BRACE_DEPTH + 1), dialect, &[]));
            assert!(!is_certain(&nested(100_000), dialect, &[]));
            // Side by side is not nested, and neither is a brace as a name.
            assert!(is_certain(&"{a,b}".repeat(20), dialect, &[]));
            assert!(is_certain(&"\\{".repeat(20), dialect, &[]));
        }
        // For git's files no brace that can nest is left.
        let plain = with_plain_braces(&nested(100_000));
        assert!(!pieces(&plain).any(|piece| matches!(piece, (Piece::Plain, "{" | "}"))));
    }

    #[test]
    fn a_brace_is_a_character_to_git_and_an_alternative_elsewhere() {
        for (line, name) in [
            ("{old}", "{old}"),
            ("a{b", "a{b"),
            ("a}b", "a}b"),
            ("\\{a,b\\}", "{a,b}"),
            ("[{]x", "{x"),
            ("[{x", "[{x"),
        ] {
            assert!(hides(line, Dialect::Git, name, false), "{line}");
        }
        assert!(!hides("[{]x", Dialect::Git, "\\x", false));
        assert!(!hides("{old,new}", Dialect::Git, "old", false));
        for dialect in [Dialect::Ignore, Dialect::Hadesignore] {
            assert!(hides("{old,new}", dialect, "old", false));
            let rules = parse_rules(b"a{b\n", dialect, &[]).unwrap();
            assert_eq!(rules.left_out, [1]);
        }
    }

    #[test]
    fn a_line_with_two_readings_is_left_out_of_every_rule_file() {
        for line in [
            "S\0e\0c\0",
            "#\0 \0",
            "Secret\rOther",
            "# mine\rSecret",
            "x[[:space:]]y",
            "x[^[:space:]]y",
            "x[a[:digit:]]y",
            "x[\\]]y",
            "x[a\\-z]y",
            "Secret\t",
            "Secret\t ",
            "Secret\u{a0}",
            "Secret\u{c}",
            "Secret\\\\ ",
            // F of the ruling: git honours it, and it is left out here.
            "Secret\\  ",
        ] {
            for dialect in DIALECTS {
                let text = format!("fine\n{line}\nalso\n");
                let rules = parse_rules(text.as_bytes(), dialect, &[]).unwrap();
                assert_eq!(rules.left_out, [2], "{line:?} for {dialect:?}");
                assert_eq!(decide(&rules.matcher, "also", false), Some(true));
            }
        }
        for line in [
            "",
            "   ",
            "# note\t",
            "Secret  ",
            "Secret\\ ",
            "[a-z]x",
            "x\r",
        ] {
            for dialect in DIALECTS {
                let rules = parse_rules(line.as_bytes(), dialect, &[]).unwrap();
                assert!(rules.left_out.is_empty(), "{line:?} for {dialect:?}");
            }
        }
    }

    #[test]
    fn alternatives_that_hide_less_than_they_say_are_not_parsed() {
        let left_out = |line: &str, dialect| {
            let rules = parse_rules(line.as_bytes(), dialect, &[]).unwrap();
            !rules.left_out.is_empty()
        };
        for line in [
            "{Secret/,Diary/}",
            "{/Secret,/Diary}",
            "{Secret,docs/Diary}",
            "{Secret,docs\\/Diary}",
            "{./Secret,x}",
            "{~/Secret,x}",
            "Secret{,s}/",
            "Secret{s,}/",
            "{a,,b}",
            "a{}",
            "{a,{b,}}",
            "{Secret, Diary}/",
            "{Secret ,Diary}/",
            "{ Secret,Diary}/",
            "{Secret,Diary }/",
            "{Secret,\tDiary}/",
            "!{Secret, Diary}/",
        ] {
            assert!(left_out(line, Dialect::Hadesignore), "accepted {line:?}");
            assert!(!left_out(line, Dialect::Git), "{line:?} for git");
        }
        for (line, path) in [
            ("Docs/{a,b}/", "Docs/b"),
            ("*.{doc,pdf}", "x.pdf"),
            ("{My Folder,b}", "My Folder"),
            ("My {a,b} x", "My b x"),
            ("{a,{b,c}d}", "cd"),
            ("{a,\\ b}", " b"),
            ("a, b", "a, b"),
        ] {
            assert!(!left_out(line, Dialect::Hadesignore), "refused {line:?}");
            assert!(hides(line, Dialect::Hadesignore, path, true), "{line:?}");
        }
    }

    /// The settings file asks for quotes, so they are a likely mistake here.
    #[test]
    fn a_quoted_name_in_a_hadesignore_is_not_parsed() {
        let left_out = |line: &str| {
            let rules = parse_rules(line.as_bytes(), Dialect::Hadesignore, &[]).unwrap();
            !rules.left_out.is_empty()
        };
        for line in [
            "\"My Folder\"/",
            "'Secret'/",
            "'Secret'",
            "/'Secret'",
            "!'Secret'",
            "\"Secret/\"",
            "'Secret'  ",
            "''",
        ] {
            assert!(left_out(line), "accepted {line:?}");
        }
        for (line, path) in [
            ("\\'Secret'", "'Secret'"),
            ("'Secret", "'Secret"),
            ("Todd's", "Todd's"),
            ("'a\"", "'a\""),
        ] {
            assert!(!left_out(line), "refused {line:?}");
            assert!(hides(line, Dialect::Hadesignore, path, true), "{line:?}");
        }
    }

    #[test]
    fn a_hadesignore_line_that_can_match_nothing_is_not_parsed() {
        let roots = ["/home/reader".to_owned()];
        let left_out = |line: &str, dialect| {
            let rules = parse_rules(line.as_bytes(), dialect, &roots).unwrap();
            !rules.left_out.is_empty()
        };
        for line in [
            "./Secret",
            "../Secret",
            "a/./Secret",
            "a/../Secret",
            "\\./Secret",
            "Secret/.",
            "Secret/. ",
            "//Secret",
            "a//Secret",
            "Secret//",
            "/",
            "!",
            "!./Secret",
            "~/Secret",
            "$HOME/Secret",
            "/home/reader/Secret",
            "/home/reader",
            "/home/reader/",
            " Secret",
            "\tSecret",
            "Secret # mine",
            "Secret\t# mine",
        ] {
            assert!(left_out(line, Dialect::Hadesignore), "accepted {line:?}");
            for dialect in [Dialect::Git, Dialect::Ignore] {
                assert!(!left_out(line, dialect), "{line:?} for {dialect:?}");
            }
        }
        for (line, path) in [
            ("/Secret/", "Secret"),
            ("a/b", "a/b"),
            ("**/b", "a/b"),
            (".x", ".x"),
            ("...", "..."),
            ("\\~/Secret", "~/Secret"),
            ("\\$x", "$x"),
            ("\\ Secret", " Secret"),
            ("Secret\\ # mine", "Secret # mine"),
            ("Secret \\# mine", "Secret # mine"),
            ("Secret#1", "Secret#1"),
            ("\\#1", "#1"),
            ("/home/readers", "home/readers"),
        ] {
            assert!(!left_out(line, Dialect::Hadesignore), "refused {line:?}");
            assert!(hides(line, Dialect::Hadesignore, path, true), "{line:?}");
        }
    }
}
