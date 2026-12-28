//! The user's settings for the map (g13 step 1). They stay on the machine,
//! because they decide what leaves it.

use std::fs::Metadata;
use std::io::{self, ErrorKind};
use std::os::unix::fs::MetadataExt;
use std::path::Path;

use anyhow::Context;
use serde::Deserialize;

use super::read_configured;

/// Folders by their path below the home folder, with `/` between the parts.
///
/// `private` wins over `closed`, and `closed` wins over `open`.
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
/// - A `.git` folder is not taken in `private` or `closed`, and neither is its
///   `info`. The folder that holds the `.git` is.
/// - A comment stands on a line of its own, or after a value in quotes. A name
///   with a space and `#` in it is written in quotes. So is one that begins with
///   `!` or `&`, which YAML reads as a mark and not as a part of the name.
///
/// The fields hold the paths with those backslashes taken out.
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Settings {
    /// Hidden folders to map all the same.
    pub open: Vec<String>,
    /// Folders to record as closed, with nothing from inside.
    pub closed: Vec<String>,
    /// Folders that leave no trace, not even their name.
    pub private: Vec<String>,
}

/// Reads the settings file, or gives the empty settings when none is named.
///
/// Every doubt is an error, so the run stops before anything is sent: a file
/// read wrongly could send the name of a folder that the user marked private.
///
/// An error names the entry it is about, and an entry of `private` by its
/// number alone: a timer's screen is a log, and a private name goes in none.
pub fn load_settings(path: Option<&Path>) -> anyhow::Result<Settings> {
    let Some(path) = path else {
        return Ok(Settings::default());
    };
    let at = path.display();
    let bytes = read_configured(path)
        .context("the settings file")?
        .with_context(|| format!("the settings file {at} is missing"))?;
    let text = String::from_utf8(bytes)
        .ok()
        .with_context(|| format!("the settings file {at} is not UTF-8 text"))?;
    match doubtful_line(&text) {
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
    // An `Option`, so that a file with only comments gives the empty settings.
    let mut settings = match serde_yaml::from_str::<Option<Settings>>(&text) {
        Ok(settings) => settings.unwrap_or_default(),
        Err(error) => {
            let line = error.location().map_or(String::new(), |place| {
                format!(" near line {}", place.line())
            });
            anyhow::bail!(
                "the settings file {at} does not parse{line}: it holds the lists \
                 open, closed and private, and nothing else"
            );
        }
    };
    for (list, entries) in [
        ("open", &mut settings.open),
        ("closed", &mut settings.closed),
        ("private", &mut settings.private),
    ] {
        for (index, entry) in entries.iter_mut().enumerate() {
            *entry = literal_path(entry).with_context(|| {
                let place = place_of(list, index, entry);
                format!("the settings file {at}: {place}")
            })?;
        }
    }
    Ok(settings)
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

/// How a message names an entry of a list. See [`load_settings`].
fn place_of(list: &str, index: usize, entry: &str) -> String {
    let number = index + 1;
    match list {
        "private" => format!("entry {number} of private"),
        _ => format!("entry {number} of {list} ('{entry}')"),
    }
}

/// A path as an entry must write it, for a message.
fn written(path: &str) -> String {
    let mut entry = String::new();
    if path == "~" || path.starts_with("~/") || path.starts_with('$') {
        entry.push('\\');
    }
    for character in path.chars() {
        if character == '\\' || PATTERN.contains(&character) {
            entry.push('\\');
        }
        entry.push(character);
    }
    entry
}

impl Settings {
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
    pub(super) fn check_folders(&self, root: &Path) -> anyhow::Result<Marked> {
        let identities = |list: &str, entries: &[String]| {
            let mut found = Vec::new();
            for (index, entry) in entries.iter().enumerate() {
                let private = list == "private";
                let place = || place_of(list, index, &written(entry));
                let folder = real_folder(root, entry, private)
                    .with_context(|| format!("the settings: {}", place()))?;
                match folder {
                    Folder::Seen(identity) => found.push(identity),
                    Folder::Refused(_) if private => {}
                    Folder::Refused(error) => {
                        return Err(error).with_context(|| {
                            format!("the settings: {} may not be looked at", place())
                        });
                    }
                }
            }
            anyhow::Ok(found)
        };
        // Private first: when a closed folder lies in a private one that is
        // missing, the error is then the one without a name.
        let private = identities("private", &self.private)?;
        let closed = identities("closed", &self.closed)?;
        Ok(Marked { closed, private })
    }
}

/// The device and inode of each folder that the settings name, in the order of
/// the entries. A private folder that may not be looked at is left out.
///
/// A name is not enough to know a folder by. A file system that ignores letter
/// case or Unicode form finds `Secret` under `secret`, and a bind mount shows
/// one folder under two names.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(super) struct Marked {
    pub(super) closed: Vec<Identity>,
    pub(super) private: Vec<Identity>,
}

pub(super) type Identity = (u64, u64);

pub(super) fn identity(meta: &Metadata) -> Identity {
    (meta.dev(), meta.ino())
}

/// Why a `.git` cannot be private or closed. Without it the walk would not
/// read `info/exclude`, and the names that file hides would be sent.
pub(super) const GIT_FOLDER: &str = "a repository's .git folder holds rules that hide other names. \
     List the folder that holds it";

/// What the settings' check finds at the path of an entry.
enum Folder {
    Seen(Identity),
    /// The system will not show the last part of the path to this user.
    Refused(io::Error),
}

/// Follows `path` from `root`, part by part. No link is taken, because the
/// walk takes none and would meet the folder under its real path.
///
/// An error about a private path gives the number of the part and not its name.
fn real_folder(root: &Path, path: &str, private: bool) -> anyhow::Result<Folder> {
    let above = path.strip_suffix("/info").unwrap_or(path);
    anyhow::ensure!(above.rsplit('/').next() != Some(".git"), GIT_FOLDER);
    let mut at = root.to_path_buf();
    let mut found = None;
    let mut parts = path.split('/').zip(1..).peekable();
    while let Some((part, number)) = parts.next() {
        at.push(part);
        let part = match private {
            true => format!("part {number} of its path"),
            false => format!("'{part}'"),
        };
        let meta = match at.symlink_metadata() {
            Ok(meta) => meta,
            Err(error) if error.kind() == ErrorKind::NotFound => anyhow::bail!(
                "{part} is not there. Correct the entry, or take it off the list if \
                 the folder is gone"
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
        found = Some(identity(&meta));
    }
    found.map(Folder::Seen).context("it names no folder")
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
        // A template with every line commented out asks for nothing either.
        assert!(load("# open: [.config]\n").unwrap().open.is_empty());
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
                let place = place_of(list, 1, entry);
                assert!(error.contains(&place), "{error}");
                // A private name goes into no message: see `load_settings`.
                let named = error.contains(&format!("('{entry}')"));
                assert_eq!(named, list != "private", "{error}");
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
            for (result, named) in check(entry).into_iter().zip([false, true]) {
                let error = format!("{:#}", result.expect_err(entry));
                assert!(error.contains("the folder that holds it"), "{error}");
                assert_eq!(error.contains(&format!("('{entry}')")), named, "{error}");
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
        let expected = Marked {
            closed: vec![of("b")],
            private: vec![of("a/inner"), of("a")],
        };
        assert_eq!(settings.check_folders(dir.path()).unwrap(), expected);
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
        assert!(load(&"#".repeat(limit)).is_ok());
        assert!(load(&"#".repeat(limit + 1)).is_err());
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
}
